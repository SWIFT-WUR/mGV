@kernel inbounds = true function surface_runoff_kernel!(
        surface_runoff,
        A_sat,
        soil_moisture,
        soil_moisture_max,
        b_i_grid,
        throughfall,
        cv_grid,
        AreaFract,
        cell_tiles,
        band
    )
    i = @index(Global, Linear)

    # Boundary check
    if i <= length(surface_runoff)

        # Constants
        eps = 1.0f-9
        one = 1.0f0
        zero = 0.0f0

        # --- 1. Topsoil Moisture (Sum Layers 1 + 2) ---
        # Load directly from global memory to register
        sm1 = soil_moisture[i, 1]
        sm2 = soil_moisture[i, 2]

        max1 = soil_moisture_max[i, 1]
        max2 = soil_moisture_max[i, 2]

        top_max = max1 + max2
        top_sm = min(sm1 + sm2, top_max) # Clamp inplace logic

        # --- 2. Infiltration Shape Parameter ---
        b = b_i_grid[i]

        # --- 3. A_sat (Saturated Area Fraction) ---
        # VIC/ARNO curve logic
        ratio = top_sm / max(top_max, eps)
        ratio = clamp(ratio, zero, one)

        # ex = b / (1 + b)
        ex_param = b / (one + b)

        # A_sat = 1 - (1 - ratio)^ex
        term_ratio = max(one - ratio, zero)
        asat_val = one - fastpow(term_ratio, ex_param)

        # Store A_sat
        A_sat[i] = asat_val

        # --- 4. Inflow Summation (Reduction) ---
        # Sum the throughfall of the tiles of the cell -> Scalar Inflow
        # We loop over the tiles manually to avoid allocating a reduction array
        inflow_sum = zero
        for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
            val = throughfall[t] * cv_grid[t] * AreaFract[band[t]]
            # Branchless NaN guard
            inflow_sum += ifelse(isnan(val), zero, val)
        end

        # --- 5. Runoff Calculation ---
        # Max Infiltration: (1 + b) * W_max
        max_infil = (one + b) * top_max

        # i_0 = max_infil * (1 - (1 - A_sat)^(1/b))
        term_asat = max(one - asat_val, zero)
        pow_b = one / max(b, eps)
        i_0 = max_infil * (one - fastpow(term_asat, pow_b))

        # --- 6. VIC Runoff Logic (Branchless Formulation) ---
        #
        # The VIC model partitions inflow into:
        #   1. Direct runoff from saturated areas
        #   2. Infiltration into unsaturated areas
        #   3. Additional runoff if infiltration exceeds soil capacity
        #
        # Variables:
        #   inflow_sum:     Total water entering the soil
        #   i_0:            Current maximum available infiltration capacity
        #   max_infil:      Absolute maximum infiltration capacity before saturation
        max_infil_safe = max(max_infil, eps)

        # Calculate runoff if the soil becomes FULLY saturated during this timestep
        runoff_full_sat = (inflow_sum - top_max) + top_sm

        # Calculate runoff if the soil is PARTIALLY saturated (follows non-linear ARNO curve)
        basis = max(one - (i_0 + inflow_sum) / max_infil_safe, zero)
        runoff_partial_sat = runoff_full_sat + (top_max * fastpow(basis, one + b))

        # Determine the physical state of the grid cell
        state_no_inflow = inflow_sum <= eps
        state_impervious = (!state_no_inflow) & (max_infil <= eps)
        state_fully_saturated = (!state_no_inflow) & (!state_impervious) & ((i_0 + inflow_sum) > max_infil)

        # Branchless selection of the correct runoff calculation
        # This replaces a slow 4-way if/elseif block, preventing warp divergence
        runoff = ifelse(
            state_no_inflow, zero,
            ifelse(
                state_impervious, inflow_sum,
                ifelse(state_fully_saturated, runoff_full_sat, runoff_partial_sat)
            )
        )

        # Final Clamp
        runoff = clamp(runoff, zero, inflow_sum)

        # Store Result
        surface_runoff[i] = runoff
    end
end

function calculate_surface_runoff!(
        surface_runoff, A_sat,
        throughfall,
        soil_moisture, soil_moisture_max,
        b_i, cv_grid, AreaFract, tiles::Tiles
    )

    kernel_launcher! = surface_runoff_kernel!(get_backend(surface_runoff))

    kernel_launcher!(
        surface_runoff, A_sat,
        soil_moisture, soil_moisture_max,
        b_i, throughfall, cv_grid, AreaFract,
        tiles.cell_tiles, tiles.band;
        ndrange = length(surface_runoff)
    )

    return nothing
end

function calculate_total_runoff!(total_runoff, surface_runoff, subsurface_runoff)

    @. total_runoff = surface_runoff + subsurface_runoff

    return nothing
end

function calculate_interlayer_drainage(Ksat, current_moist, max_moist, resid_moist, expt)
    EPS = 1.0f-6  # limit eps to 1e-6 as

    m = max(expt, 3.001f0)

    W_m = max(max_moist - resid_moist, EPS)
    W_a = max(current_moist - resid_moist, 0.0f0)

    F = clamp((W_a / W_m), 0.0f0, 1.0f0)

    # F^(1-m) computed as exp((1-m)*log F) so the exponent can be clamped
    #  before overflow, not after.
    exponent = (1.0f0 - m) * log(F)
    if exponent > 80.0f0  # term 1 will be too large to compute; interlayer drainage is 0
        return 0.0f0
    end

    term1 = exp(exponent)
    term2 = (Ksat / W_m) * (1.0f0 - m)

    inner = max(term1 - term2, EPS)
    W_new = W_m * fastpow(inner, 1.0f0 / (1.0f0 - m))

    Q12 = W_a - W_new
    return clamp(Q12, 0.0f0, W_a)
end

# Eq. 21a–21b (Liang 1994)
function calculate_baseflow(W, Wres, Wmax, Dsmax, Ds, Ws, cexp)
    EPS = 1.0f-9
    eff_max = max.(Wmax .- Wres, EPS)
    rel_moist = clamp.((W .- Wres) ./ eff_max, 0.0f0, 1.0f0)

    Ws_safe = max.(Ws, EPS)
    Ws_compl = max.(1.0f0 .- Ws, EPS)

    linear_coeff = (Dsmax .* Ds) ./ Ws_safe
    Qb_lin = linear_coeff .* rel_moist

    nonlin_amp = Dsmax .* (1.0f0 .- Ds ./ Ws_safe)
    nonlin_frac = max.(rel_moist .- Ws, 0.0f0) ./ Ws_compl
    Qb_nonlin = Qb_lin .+ nonlin_amp .* fastpow.(nonlin_frac, cexp)

    Qb = ifelse.(rel_moist .<= Ws, Qb_lin, Qb_nonlin)

    avail = max.(W .- Wres, 0.0f0)
    return clamp.(Qb, 0.0f0, avail)
end

# Fractional sub-daily state discretization of `runoff_drainage_kernel!`: hourly runoff
# sub-steps (RUNOFF_STEPS_PER_DAY = 24) of a daily model step (MODEL_STEPS_PER_DAY = 1).
# Each sub-step applies 1/RUNOFF_SUBSTEPS of the daily fluxes, so derive both from here.
const RUNOFF_SUBSTEPS = 24
const INV_RUNOFF_SUBSTEPS = 1.0f0 / RUNOFF_SUBSTEPS

"""
    runoff_substep(state, fluxes, params)

One runoff sub-step of `runoff_drainage_kernel!` for one cell: drain layer 1 into 2 and 2
into 3 (Liang 1994) and take baseflow from layer 3, all from the moisture at the start of
the sub-step, push excess moisture of layer 1 down, floor layers 2 and 3 at their residual
moisture, and spill excess moisture of layers 2 and 3 upwards. Returns the new state.

`state` is `(sm1, sm2, sm3, tot_spill_1, tot_drain_1, tot_drain_2, tot_baseflow)`: the
moisture of the 3 layers, and the spill out of layer 1, the drainage out of layers 1 and 2,
and the baseflow, summed over the sub-steps so far. `fluxes` holds the `inflow`, soil `evap`
and transpiration `t1`-`t3` of one sub-step; `params` the cell's soil and baseflow
parameters (see `runoff_drainage_kernel!`).
"""
@inline function runoff_substep(state, fluxes, params)
    sm1, sm2, sm3, tot_spill_1, tot_drain_1, tot_drain_2, tot_baseflow = state
    (; max1, max2, max3, res1, res2, res3, k1, k2, exp1, exp2, Dsmax, Ds, Ws, c_expt) = params
    inflow_sub, evap_sub = fluxes.inflow, fluxes.evap
    t1_sub, t2_sub, t3_sub = fluxes.t1, fluxes.t2, fluxes.t3
    zero = 0.0f0

    # Water arriving in this sub-step only drains in the next one
    dpot_1 = calculate_interlayer_drainage(k1 * INV_RUNOFF_SUBSTEPS, sm1 - evap_sub - t1_sub, max1, res1, exp1)
    dpot_2 = calculate_interlayer_drainage(k2 * INV_RUNOFF_SUBSTEPS, sm2 - t2_sub, max2, res2, exp2)
    base_pot = calculate_baseflow(sm3, res3, max3, Dsmax, Ds, Ws, c_expt)

    # ==================== LAYER 1 ====================
    eff_sm1 = max(sm1 + inflow_sub - evap_sub - t1_sub, zero)
    # Bound drainage dynamically across the fractional scalar
    d_1 = min(dpot_1, max(eff_sm1 - res1, zero))

    sm1 = sm1 + inflow_sub - (evap_sub + t1_sub) - d_1

    # Infiltrated water above the top layer's maximum seeps on down
    excess_1 = max(sm1 - max1, zero)
    sm1 -= excess_1
    d_1 += excess_1

    # ==================== LAYER 2 ====================
    eff_sm2 = max(sm2 + d_1 - t2_sub, zero)
    d_2 = min(dpot_2, max(eff_sm2 - res2, zero))

    sm2 = sm2 + d_1 - t2_sub - d_2

    # Q12[lindex] += (liq[lindex] + ice[lindex]) - resid_moist[lindex]  <- makes Q12 negative
    # liq[lindex] = resid_moist  <- clamps to resid
    # This negative Q12 flows into L3 as negative inflow (upward redistribution).
    if sm2 < res2
        deficit_2 = res2 - sm2
        d_2 = d_2 - deficit_2      # d_2 goes negative = upward flow from L3
        sm2 = res2
    end

    # ==================== LAYER 3 ====================
    sm3_avail = max(sm3 + d_2 - t3_sub, zero)
    b = min(base_pot * INV_RUNOFF_SUBSTEPS, max(sm3_avail - res3, zero))

    sm3 = sm3 + d_2 - t3_sub - b

    # Residual floor for L3
    # If baseflow caused L3 to go below resid, reduce baseflow to compensate.
    if sm3 < res3
        deficit_3 = res3 - sm3
        b = b - deficit_3         # reduce baseflow (can go negative)
        sm3 = res3
    end
    # VIC: negative baseflow -> reduce evap (layer[lindex].evap += baseflow[fidx])
    # then set baseflow = 0. We clamp b to 0 here.
    b = max(b, zero)

    # Upward Spill (Cascading vertically upwards)
    sp_3 = max(sm3 - max3, zero)
    sm3 -= sp_3
    sm2 += sp_3

    sp_2 = max(sm2 - max2, zero)
    sm2 -= sp_2
    sm1 += sp_2

    sp_1 = max(sm1 - max1, zero)
    sm1 -= sp_1

    tot_spill_1 += sp_1
    tot_drain_1 += d_1
    tot_drain_2 += d_2
    tot_baseflow += b
    return (sm1, sm2, sm3, tot_spill_1, tot_drain_1, tot_drain_2, tot_baseflow)
end

@kernel inbounds = true function runoff_drainage_kernel!(
        soil_moisture,          # (ncells, 3)
        subsurface_runoff,      # (ncells)
        surface_runoff,         # (ncells)
        interlayer_drainage,    # (ncells, 2)
        surface_inflow,         # (ncells)
        soil_evap,              # (ncells)
        transpiration,          # (ncells, nlayer)
        moisture_max,           # (ncells, 3)
        ksat,                   # (ncells, 3)
        resid_moisture,         # (ncells, 3)
        expt,                   # (ncells, 3)
        Dsmax, Ds, Ws, c_expt   # (ncells) Arrays
    )
    i = @index(Global, Linear)

    # Boundary check
    if i <= size(soil_moisture, 1)

        tiny = 1.0f-9
        zero = 0.0f0
        one = 1.0f0

        # Load values for this cell (i)
        max1, max2, max3 = moisture_max[i, 1], moisture_max[i, 2], moisture_max[i, 3]
        res1, res2, res3 = resid_moisture[i, 1], resid_moisture[i, 2], resid_moisture[i, 3]
        exp1, exp2 = expt[i, 1], expt[i, 2]
        k1, k2 = ksat[i, 1], ksat[i, 2]

        # Baseflow params
        _Dsmax = Dsmax[i]
        _Ds = Ds[i]
        _Ws = Ws[i]
        _c_expt = c_expt[i]

        # Load state
        sm1 = soil_moisture[i, 1]
        sm2 = soil_moisture[i, 2]
        sm3 = soil_moisture[i, 3]

        # Transpiration handling
        n_trans_layers = size(transpiration, 2)
        t1 = transpiration[i, 1]
        t2 = (n_trans_layers >= 2) ? transpiration[i, 2] : zero
        t3 = (n_trans_layers >= 3) ? transpiration[i, 3] : zero

        inflow = surface_inflow[i]
        evap = soil_evap[i]

        # Fluxes per sub-step (see `RUNOFF_SUBSTEPS`)
        fluxes = (
            inflow = inflow * INV_RUNOFF_SUBSTEPS,
            evap = evap * INV_RUNOFF_SUBSTEPS,
            t1 = t1 * INV_RUNOFF_SUBSTEPS,
            t2 = t2 * INV_RUNOFF_SUBSTEPS,
            t3 = t3 * INV_RUNOFF_SUBSTEPS,
        )
        params = (;
            max1, max2, max3, res1, res2, res3, k1, k2, exp1, exp2,
            Dsmax = _Dsmax, Ds = _Ds, Ws = _Ws, c_expt = _c_expt,
        )

        # Sub-steps, unrolled on the CPU backend (see `foldsteps`). The closure only
        # forwards, so that it can't box variables of the kernel by assigning them.
        init = (sm1, sm2, sm3, zero, zero, zero, zero)
        state = foldsteps(init, Val(RUNOFF_SUBSTEPS)) do _, s
            @inline
            runoff_substep(s, fluxes, params)
        end
        sm1, sm2, sm3, tot_spill_1, tot_drain_1, tot_drain_2, tot_baseflow = state

        surface_runoff[i] += tot_spill_1

        sm1_new = sm1
        sm2_new = sm2
        sm3_new = sm3
        drain_1 = tot_drain_1
        drain_2 = tot_drain_2
        runoff_val = tot_baseflow

        if sm3_new < res3
            shortage = res3 - sm3_new
            runoff_val -= shortage
            sm3_new = res3
        end

        runoff_val = max(runoff_val, zero)

        # ==================== WRITE BACK ====================
        soil_moisture[i, 1] = sm1_new
        soil_moisture[i, 2] = sm2_new
        soil_moisture[i, 3] = sm3_new

        interlayer_drainage[i, 1] = drain_1
        interlayer_drainage[i, 2] = drain_2

        subsurface_runoff[i] = runoff_val
    end
end

function solve_runoff_and_drainage!(
        soil_moisture, subsurface_runoff, surface_runoff, interlayer_drainage,
        surface_inflow, soil_evaporation, transpiration,
        soil_moisture_max, ksat, residual_moisture, expt,
        Dsmax, Ds, Ws, c_expt
    )
    kernel_launcher! = runoff_drainage_kernel!(get_backend(soil_moisture))

    kernel_launcher!(
        soil_moisture, subsurface_runoff, surface_runoff, interlayer_drainage,
        surface_inflow, soil_evaporation, transpiration,
        soil_moisture_max, ksat, residual_moisture, expt,
        Dsmax, Ds, Ws, c_expt;
        ndrange = length(surface_inflow)
    )

    return nothing
end

@kernel inbounds = true function infiltration_kernel!(
        infiltration, throughfall, surface_runoff, cv_grid, area_fraction, cell_tiles, band
    )
    i = @index(Global, Linear)

    if i <= length(infiltration)

        # 1. Initialize accumulator locally
        acc = -surface_runoff[i]

        # 2. Integrate all tiles (vegetation types and snow bands) of the cell.
        for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
            val = (
                throughfall[t] *
                    cv_grid[t] *
                    area_fraction[band[t]]
            )
            acc += ifelse(isnan(val), 0.0f0, val)
        end

        # 3. Write result
        infiltration[i] = acc
    end
end

function calculate_infiltration!(
        infiltration, throughfall, surface_runoff, cv_grid, area_fraction, tiles::Tiles
    )

    kernel! = infiltration_kernel!(get_backend(infiltration))

    # Launch kernel
    kernel!(
        infiltration, throughfall, surface_runoff, cv_grid, area_fraction,
        tiles.cell_tiles, tiles.band;
        ndrange = length(infiltration)
    )

    return nothing
end

function update_total_runoff!(model)
    (; surface_runoff, subsurface_runoff, total_runoff) = model.soil_variables

    if model.config.API.external_groundwater_routing
        # Subsurface runoff is handed to an external groundwater model through BMI
        #  (`land_subsurface__runoff`), so only surface runoff enters the routing.
        total_runoff .= surface_runoff
    else
        @. total_runoff = surface_runoff + subsurface_runoff
    end

    return nothing
end
