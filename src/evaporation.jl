"""
Share of the tile's vegetation buried under snow: the snow cover for low vegetation,
0 for overstory (tall vegetation stays above the snow).
"""
@inline buried_fraction(snow_cov, overstory) = ifelse(overstory < 0.5f0, snow_cov, 0.0f0)

function canopy_evap_physics(
        ws, max_ws, pot_evap, ra, rarc,
        prec, lai, tair, elev, rmin
    )

    # --- 1. Physics Calculations ---
    # Using your existing project functions
    slope = calculate_svp_slope(tair)
    latent_heat = calculate_latent_heat(tair)

    scale_height = calculate_scale_height(tair, elev)
    surface_pressure = 101325.0f0 * exp(-elev / scale_height)
    gamma_val = 1628.6f0 * surface_pressure / latent_heat

    # --- 2. Resistances ---
    rc = rmin / max(lai, 1.0f-6)
    inv_ra = 1.0f0 / max(ra, 1.0f-6)

    # --- 3. Denominators (Penman-Monteith) ---
    den_w = slope + gamma_val * (1.0f0 + rarc * inv_ra)
    den_rc = den_w + (gamma_val * rc * inv_ra)

    # Wet canopy: pot_evap without the canopy resistance rc, only the architectural resistance rarc
    E_p_wet = pot_evap * (den_rc / max(den_w, 1.0f-6))

    # --- 4. VIC Evaporative Scaling (Branchless) ---
    # The original VIC model uses conditional logic to evaluate if the canopy is fully wet or dry.
    # We replace that with a continuous mathematical formulation:
    #
    #   Wratio: Evaluates the current canopy water storage as a fraction of its maximum capacity.
    #           It is safely clamped between 0.0 (completely dry) and 1.0 (fully wet).
    #
    #   canopy_evap_star: Calculates the potential canopy evaporation scaled non-linearly
    #                     (to the 2/3rds power) based on how much water is currently present.
    # Leaves that can hold no water have none to evaporate
    Wratio = max_ws > 0.0f0 ? clamp(ws / max_ws, 0.0f0, 1.0f0) : 0.0f0

    canopy_evap_star = fastpow(Wratio, 2.0f0 / 3.0f0) * E_p_wet

    # --- 5. Fraction Calculation (f_n) ---
    # Determines what fraction of the timestep the canopy will be evaporating.
    # If the available water (storage + new precipitation) is less than the theoretical
    # evaporation amount (canopy_evap_star), the canopy will dry out partway through the timestep (f_n_val < 1.0).
    f_n_val = clamp((ws + prec) / max(canopy_evap_star, 1.0f-6), 0.0f0, 1.0f0)

    if canopy_evap_star <= 1.0f-6
        f_n_val = 1.0f0
    end

    # --- 6. Final Evaporation ---
    # The physical evaporation that occurs during the wet fraction of the timestep.
    evap = f_n_val * canopy_evap_star

    # Sanitize outputs to prevent NaN propagation
    if isnan(evap) | (abs(evap) > 1.0f15)
        evap = 0.0f0
    end

    return evap, f_n_val
end

function calculate_max_water_storage(lai, canopy_coverage, fillvalue_threshold)
    (; K_L) = Constants

    max_water_storage = ifelse(canopy_coverage > 1.0f-5, (K_L * lai) / canopy_coverage, 0.0f0)
    max_water_storage = ifelse(
        isnan(max_water_storage) | (abs(max_water_storage) > fillvalue_threshold),
        0.0f0,
        max_water_storage
    )
    return max_water_storage
end

@kernel inbounds = true function canopy_evaporation_kernel!(
        lai,
        canopy_coverage,
        fillvalue_threshold,
        maximum_water_storage,
        canopy_evaporation,
        wet_fraction,
        water_storage,
        potential_evaporation,
        aerodynamic_resistance,
        architectural_resistance,
        precipitation,
        air_temperature,
        elevation,
        minimum_resistance,
        overstory,
        snow_coverage,
        cell,
        veg,
        nveg
    )
    t = @index(Global, Linear)
    i = cell[t]

    lai_t = lai[t]

    max_ws = calculate_max_water_storage(lai_t, canopy_coverage[t], fillvalue_threshold)
    maximum_water_storage[t] = max_ws

    evap, wet_fraction[t] = canopy_evap_physics(
        water_storage[t],
        max_ws,
        potential_evaporation[t],
        aerodynamic_resistance[t],
        architectural_resistance[t],
        precipitation[i],
        lai_t,
        air_temperature[i],
        elevation[i],
        minimum_resistance[t]
    )
    # Leaves buried under snow do not evaporate (as VIC); overstory leaves still do
    buried_frac = buried_fraction(snow_coverage[t], overstory[t])
    # Bare soil (the last vegetation type) has no canopy
    canopy_evaporation[t] = ifelse(veg[t] == nveg, 0.0f0, evap * (1.0f0 - buried_frac))
end

function update_canopy_evaporation!(model::Model)
    (; air_temperature, precipitation) = model.forcing_variables
    (; elevation) = model.grid_parameters
    (; potential_evaporation, aerodynamic_resistance) = model.surface_energy_variables
    (; canopy_evaporation, wet_fraction, water_storage, maximum_water_storage) = model.canopy_variables
    (; lai, canopy_coverage, minimum_resistance, architectural_resistance, overstory) = model.vegetation_parameters
    snow_coverage = model.snow_variables.coverage
    (; tiles) = model

    # Per-tile state and vegetation parameters, per-cell forcings via `tiles.cell`
    canopy_evaporation_kernel!(get_backend(canopy_evaporation))(
        lai,
        canopy_coverage,
        model.config.fillvalue_threshold,
        maximum_water_storage,
        canopy_evaporation,
        wet_fraction,
        water_storage,
        potential_evaporation,
        aerodynamic_resistance,
        architectural_resistance,
        precipitation,
        air_temperature,
        elevation,
        minimum_resistance,
        overstory,
        snow_coverage,
        tiles.cell,
        tiles.veg,
        tiles.nveg,
        ndrange = size(canopy_evaporation)
    )
    return nothing
end

"""
Canopy resistance (s/m): `rmin` per leaf area, divided by stress factors between 0 and 1
for dry soil (`soil_moisture_factor`), cold (`tair`, °C) and dry air (`vpd`, Pa), so it
rises as they fall; multiplied by a sunlight factor of 1 or more (`net_short` against
`radiation_limit`, W/m²); and capped at `CANOPY_RSMAX`. The stomata close at a vapour pressure
deficit of `canopy_closure` (Pa), and the dry air factor never falls below
`canopy_vpd_min_factor` (both `[physics]` settings).
"""
function canopy_resistance(rmin, lai, soil_moisture_factor, tair, vpd, net_short, radiation_limit, canopy_closure, canopy_vpd_min_factor)
    (; CANOPY_RSMAX) = Constants
    sunlight_ratio = net_short / radiation_limit
    sunlight_factor = (1.0f0 + sunlight_ratio) / (sunlight_ratio + rmin / CANOPY_RSMAX)
    # Temperature factor (Wigmosta et al., 1994): 1 at 25 °C, 0 at 0 and 50 °C
    t_factor = max(1.0f0 - ((tair - 25.0f0) / 25.0f0)^2, 1.0f-10)
    vpd_factor = max(1.0f0 - vpd / canopy_closure, canopy_vpd_min_factor)
    return min(
        rmin / (lai * soil_moisture_factor * t_factor * vpd_factor) * sunlight_factor, CANOPY_RSMAX
    )
end

@kernel inbounds = true function transpiration_kernel!(
        # Outputs
        transpiration_full,
        transpiration_layers,
        # Inputs
        potential_evaporation,
        water_storage,
        max_water_storage,
        soil_moisture,
        soil_moisture_critical,
        wilting_point,
        root_gpu,
        cv_gpu,
        f_n,
        AreaFract,
        aerodynamic_resistance,
        architectural_resistance,
        minimum_resistance,
        radiation_limit,
        lai,
        canopy_coverage,
        albedo,
        shortwave_gpu,  # per cell: incoming shortwave radiation [W/m²]
        elevation,      # per cell [m]
        canopy_closure,  # vapour pressure deficit at which the stomata close [Pa]
        canopy_vpd_min_factor,  # smallest dry air factor [-]
        tair_gpu,    # per cell: air temperature [°C] (for Tfactor)
        vp_gpu,      # per cell: vapour pressure [kPa] (for VPDfactor)
        overstory,
        snow_coverage, # per tile: snow cover fraction [-] from the previous step
        cell,
        band,
        veg,
        nveg
    )
    t = @index(Global, Linear)

    # Boundary Check
    if t <= size(transpiration_full, 1)
        i = cell[t]

        # Constants
        EPS = 1.0f-9
        ZERO = 0.0f0
        ONE = 1.0f0
        (; G_COEFF, P_STD) = Constants

        # --- 1. SOIL STRESS (g1, g2) ---
        # Load Layer 1
        W1 = soil_moisture[i, 1]
        Wcr1 = soil_moisture_critical[i, 1]
        Wwp1 = wilting_point[i, 1]

        # Load Layer 2
        W2 = soil_moisture[i, 2]
        Wcr2 = soil_moisture_critical[i, 2]
        Wwp2 = wilting_point[i, 2]

        # g1 = clamp((W1 - Wwp1) / (Wcr1 - Wwp1 + EPS), 0, 1)
        g1 = clamp((W1 - Wwp1) / (Wcr1 - Wwp1 + EPS), ZERO, ONE)
        g2 = clamp((W2 - Wwp2) / (Wcr2 - Wwp2 + EPS), ZERO, ONE)

        # --- 2. VEGETATION TYPE OF THE TILE ---
        k = veg[t]
        b = band[t]

        # Load Root Fractions
        f1 = root_gpu[t, 1]
        f2 = root_gpu[t, 2]

        # Branchless root-fraction accumulation
        W_root_sum = ifelse(f1 > ZERO, W1, ZERO) + ifelse(f2 > ZERO, W2, ZERO)
        Wcr_root_sum = ifelse(f1 > ZERO, Wcr1, ZERO) + ifelse(f2 > ZERO, Wcr2, ZERO)

        share_moist = (W_root_sum >= Wcr_root_sum) & (W_root_sum > ZERO)

        moist1_wet = W1 >= Wcr1
        moist2_wet = W2 >= Wcr2

        # --- Canopy Wetness / Dry Time Factor ---
        ws = water_storage[t]
        max_ws = max_water_storage[t]
        cv = cv_gpu[t]
        fn_val = f_n[t]
        pe = potential_evaporation[t]

        term_inner = clamp(ws / max(max_ws, EPS), ZERO, ONE)
        dry_time_factor = clamp(ONE - fn_val * fastpow(term_inner, 2.0f0 / 3.0f0), ZERO, ONE)

        dry_time_factor = ifelse(k == nveg, ONE, dry_time_factor)

        # --- Penman-Monteith with the canopy resistance ---
        # Bare soil and vegetation without leaves do not transpire
        lai_t = lai[t]
        no_leaves = (k == nveg) | (lai_t == ZERO)

        tair_c_v = tair_gpu[i]
        rmin = minimum_resistance[t]
        ra = aerodynamic_resistance[t]
        slope = calculate_svp_slope(tair_c_v)
        elev = elevation[i]
        gamma = G_COEFF * P_STD * exp(-elev / calculate_scale_height(tair_c_v, elev)) /
            calculate_latent_heat(tair_c_v)
        # Penman-Monteith denominator: d0 + d1 * rc for canopy resistance rc
        d0 = slope + gamma * (ONE + architectural_resistance[t] / ra)
        d1 = gamma / ra
        # pe was computed with rc = rmin / LAI; only the denominator changes with rc
        pe_numerator = pe * (d0 + d1 * rmin / max(lai_t, 1.0f-6))

        vpd = calculate_vpd(tair_c_v, vp_gpu[i])
        net_short = (ONE - albedo[t]) * shortwave_gpu[i]
        # Leaf area of the vegetated part of the tile
        lai_local = lai_t / canopy_coverage[t]
        rc_moist = canopy_resistance(rmin, lai_local, ONE, tair_c_v, vpd, net_short, radiation_limit[t], canopy_closure, canopy_vpd_min_factor)
        rc1 = canopy_resistance(rmin, lai_local, g1, tair_c_v, vpd, net_short, radiation_limit[t], canopy_closure, canopy_vpd_min_factor)
        rc2 = canopy_resistance(rmin, lai_local, g2, tair_c_v, vpd, net_short, radiation_limit[t], canopy_closure, canopy_vpd_min_factor)

        # Moist root zone: one resistance without soil stress; dry: one per layer
        weight1 = ifelse(g1 > ZERO, f1 * pe_numerator / (d0 + d1 * rc1), ZERO)
        weight2 = ifelse(g2 > ZERO, f2 * pe_numerator / (d0 + d1 * rc2), ZERO)
        demand = ifelse(share_moist, pe_numerator / (d0 + d1 * rc_moist), weight1 + weight2)

        # --- low vegetation under the snowpack does not transpire (as VIC); overstory is not buried ---
        buried_frac = buried_fraction(snow_coverage[t], overstory[t])

        # --- Transpiration Calculation ---
        # Output aggregation in io_writer sums trans_val directly (no extra Cv weight).
        trans_val = clamp(cv * dry_time_factor * demand * (ONE - buried_frac), ZERO, Inf32)

        # =========================================================
        # --- Layer Apportionment (E1, E2) without branching ---
        # =========================================================
        # If moisture is limited in one layer, roots can pull from another.
        total_weight = weight1 + weight2 + EPS

        # Option A: Standard Weighted Apportionment
        # Used when moisture is severely limited (share_moist is false).
        # Demand is strictly partitioned by the available moisture weight.
        e1_weighted_demand = trans_val * (weight1 / total_weight)
        e2_weighted_demand = trans_val * (weight2 / total_weight)

        # Option B: Shared Moisture Apportionment (Roots redistribute uptake)
        # Used when at least one layer has sufficient moisture (above critical point).

        # 1. Base uptake demand under shared moisture:
        # If a layer is fully "wet", it fulfills its entire root fraction demand.
        # If a layer is "dry", it only fulfills a stress-reduced fraction.
        e1_shared_base = ifelse(moist1_wet, trans_val * f1, trans_val * g1 * f1)
        e2_shared_base = ifelse(moist2_wet, trans_val * f2, trans_val * g2 * f2)

        # 2. Calculate "Spare" ET demand:
        # This is the unmet demand from dry layers. Because roots are connected,
        # the plant will try to pull this missing water from the wet layers instead.
        spare_demand_from_1 = ifelse(moist1_wet, ZERO, trans_val * f1 * (ONE - g1))
        spare_demand_from_2 = ifelse(moist2_wet, ZERO, trans_val * f2 * (ONE - g2))
        total_spare_demand = spare_demand_from_1 + spare_demand_from_2

        # 3. Calculate wet-layer capacity to receive the spare demand
        # We identify which layers have surplus moisture capacity to fulfill the spare demand.
        wet_root_frac_sum = ifelse(moist1_wet, f1, ZERO) + ifelse(moist2_wet, f2, ZERO)
        can_distribute_spare = (total_spare_demand > ZERO) & (wet_root_frac_sum > ZERO)

        # 4. Add the redistributed spare demand back into the wet layers proportionately
        # The spare demand is sliced up according to the root mass present in the wet layers.
        spare_share_e1 = ifelse(moist1_wet & can_distribute_spare, total_spare_demand * (f1 / max(wet_root_frac_sum, EPS)), ZERO)
        spare_share_e2 = ifelse(moist2_wet & can_distribute_spare, total_spare_demand * (f2 / max(wet_root_frac_sum, EPS)), ZERO)

        e1_shared_total = e1_shared_base + spare_share_e1
        e2_shared_total = e2_shared_base + spare_share_e2

        # Finally, select between Option A and Option B seamlessly using a branchless ternary.
        # This eliminates massive GPU thread divergence caused by unpredictable if/else block stalling.
        e1_val = ifelse(share_moist, e1_shared_total, e1_weighted_demand)
        e2_val = ifelse(share_moist, e2_shared_total, e2_weighted_demand)

        trans_val = ifelse(no_leaves, ZERO, trans_val)
        e1_val = ifelse(no_leaves, ZERO, e1_val)
        e2_val = ifelse(no_leaves, ZERO, e2_val)

        # --- WRITE OUTPUTS ---
        transpiration_full[t] = trans_val

        # Layer distributed transpiration, weighted by the band area
        transpiration_layers[t, 1] = e1_val * AreaFract[b]
        transpiration_layers[t, 2] = e2_val * AreaFract[b]
    end
end


function update_transpiration!(model::Model)

    (; air_temperature, vapor_pressure, shortwave_down) = model.forcing_variables
    (; potential_evaporation, aerodynamic_resistance) = model.surface_energy_variables
    (;
        lai, canopy_coverage, albedo, minimum_resistance, architectural_resistance, radiation_limit,
    ) = model.vegetation_parameters
    (; elevation) = model.grid_parameters
    (; canopy_closure, canopy_vpd_min_factor) = model.config.physics
    (;
        water_storage, maximum_water_storage, transpiration,
        transpiration_layers, wet_fraction,
    ) = model.canopy_variables
    (; root_fraction, vegetation_fraction, overstory) = model.vegetation_parameters
    (; snow_band_area_fraction) = model.grid_parameters
    (; critical_moisture, wilting_point) = model.soil_parameters
    snow_coverage = model.snow_variables.coverage
    (; tiles) = model
    soil_moisture = model.soil_variables.moisture

    # 1. Configuration
    kernel_launcher! = transpiration_kernel!(get_backend(transpiration))

    # 2. Launch
    kernel_launcher!(
        transpiration,
        transpiration_layers,
        potential_evaporation,
        water_storage,
        maximum_water_storage,
        soil_moisture,
        critical_moisture,
        wilting_point,
        root_fraction,
        vegetation_fraction,
        wet_fraction,
        snow_band_area_fraction,
        aerodynamic_resistance,
        architectural_resistance,
        minimum_resistance,
        radiation_limit,
        lai,
        canopy_coverage,
        albedo,
        shortwave_down,
        elevation,
        canopy_closure,
        canopy_vpd_min_factor,
        air_temperature,
        vapor_pressure,
        overstory,
        snow_coverage,
        tiles.cell,
        tiles.band,
        tiles.veg,
        tiles.nveg;
        ndrange = size(transpiration, 1)
    )

    return nothing
end

@kernel inbounds = true function water_canopy_storage_kernel!(
        throughfall, water_storage,
        @Const(maximum_water_storage), canopy_evaporation,
        @Const(band_precipitation), @Const(canopy_coverage), @Const(band),
        @Const(overstory), @Const(snow_coverage),
        snow_storage, @Const(band_air_temperature), enable_snow
    )
    (; K_L, MIN_SNOW_ENERGY_BALANCE_MM) = Constants
    t = @index(Global, Linear)

    # Units: leaf water is in mm per canopy area; branch snow and throughfall are in mm per
    # tile area. Multiplying by `cover` converts the first to the second.
    cover = canopy_coverage[t]
    leaf_water = water_storage[t]
    leaf_capacity = maximum_water_storage[t]  # K_L * LAI / cover
    precip = band_precipitation[band[t]]
    buried_frac = buried_fraction(snow_coverage[t], overstory[t])

    # --- Snow on the branches of tall vegetation ---
    # It is stored per tile area: the amount does not change when the monthly canopy coverage does
    tair = band_air_temperature[band[t]]
    is_tall = enable_snow & (overstory[t] > 0.5f0)
    snowfall = ifelse(is_tall, precip * (1.0f0 - rain_fraction(tair)), 0.0f0)
    rain = precip - snowfall

    # The branches hold 0.5 mm per unit of leaf area below -3 °C, rising to 4 times that
    # above -1 °C, where the snow is sticky
    lai = leaf_capacity * cover / K_L
    stickiness = clamp(1.5f0 * tair + 5.5f0, 1.0f0, 4.0f0)
    snow_capacity = 0.5f0 * lai * stickiness

    # The fuller the branches, the smaller the share they catch of the snowfall on the canopy,
    # and never more than the room left
    branch_snow = snow_storage[t]
    empty_share = 1.0f0 - branch_snow / snow_capacity
    room = snow_capacity - branch_snow
    caught = empty_share * snowfall * cover
    caught = ifelse(snow_capacity > 0.0f0, max(min(caught, room), 0.0f0), 0.0f0)
    branch_snow += caught

    # On a day without snowfall, branch snow too thin for its own energy balance falls off
    too_thin = branch_snow < MIN_SNOW_ENERGY_BALANCE_MM * cover
    fallen = ifelse((snowfall == 0.0f0) & too_thin, branch_snow, 0.0f0)
    branch_snow -= fallen
    snow_storage[t] = branch_snow

    # Leaves that carry snow do not evaporate
    evap = ifelse(branch_snow > 0.0f0, 0.0f0, canopy_evaporation[t])
    canopy_evaporation[t] = evap

    # --- Leaves above the snowpack ---
    # Rain the leaves cannot hold drips off (per canopy area)
    drip = max(0.0f0, leaf_water + rain - evap - leaf_capacity)
    # Under the canopy: the drip and the snowfall, minus what the branches caught, plus what fell off
    under_canopy = (drip + snowfall) * cover - caught + fallen
    # Beside the canopy: all precipitation reaches the ground
    beside_canopy = precip * (1.0f0 - cover)
    throughfall_open = under_canopy + beside_canopy
    storage_open = clamp(leaf_water + rain - evap, 0.0f0, leaf_capacity)

    # --- Leaves buried in the snowpack ---
    # Nothing is caught: all precipitation and the leaf water go to the snowpack
    throughfall_buried = precip + leaf_water * cover

    throughfall[t] = (1.0f0 - buried_frac) * throughfall_open + buried_frac * throughfall_buried
    water_storage[t] = (1.0f0 - buried_frac) * storage_open
end

function update_water_canopy_storage!(model::Model)
    # Band-adjusted precipitation (Pfactor / AreaFract), not the grid-cell mean
    (; band_precipitation, band_air_temperature) = model.snow_variables
    (;
        water_storage, maximum_water_storage, throughfall, canopy_evaporation, snow_storage,
    ) = model.canopy_variables

    (; canopy_coverage, overstory) = model.vegetation_parameters
    snow_coverage = model.snow_variables.coverage

    water_canopy_storage_kernel!(get_backend(water_storage))(
        throughfall, water_storage,
        maximum_water_storage, canopy_evaporation,
        band_precipitation, canopy_coverage, model.tiles.band,
        overstory, snow_coverage,
        snow_storage, band_air_temperature, model.config.enable_snow;
        ndrange = size(water_storage)
    )
    return nothing
end

@kernel inbounds = true function total_evapotranspiration_kernel!(
        total_evapotranspiration, snow_sublimation,
        @Const(soil_evaporation), @Const(canopy_evaporation), @Const(transpiration),
        @Const(sublimation), @Const(canopy_sublimation), @Const(vegetation_fraction), @Const(canopy_coverage), @Const(AreaFract),
        @Const(cell_tiles), @Const(band)
    )
    i = @index(Global, Linear)

    # 1. Initialize with Soil Evaporation
    acc = soil_evaporation[i]

    # 2. Accumulate Vegetation Fluxes and snow sublimation
    acc_sub = 0.0f0
    for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
        acc += (
            canopy_evaporation[t] * vegetation_fraction[t] + transpiration[t]
        ) * canopy_coverage[t] * AreaFract[band[t]]
        # Snow sublimation on the ground and on the branches
        acc_sub += (sublimation[t] + canopy_sublimation[t]) * vegetation_fraction[t] * AreaFract[band[t]]
    end
    snow_sublimation[i] = acc_sub
    total_evapotranspiration[i] = acc + acc_sub
end

# Eq. (23): Total evapotranspiration
function update_total_evapotranspiration!(model)
    (; total_evapotranspiration, snow_sublimation) = model.surface_energy_variables
    (; transpiration, canopy_evaporation, canopy_sublimation) = model.canopy_variables
    soil_evaporation = model.soil_variables.evaporation
    (; sublimation) = model.snow_variables
    (; vegetation_fraction, canopy_coverage) = model.vegetation_parameters
    (; snow_band_area_fraction) = model.grid_parameters

    total_evapotranspiration_kernel!(get_backend(total_evapotranspiration))(
        total_evapotranspiration, snow_sublimation,
        soil_evaporation, canopy_evaporation, transpiration,
        sublimation, canopy_sublimation, vegetation_fraction, canopy_coverage, snow_band_area_fraction,
        model.tiles.cell_tiles, model.tiles.band;
        ndrange = size(total_evapotranspiration)
    )
    return nothing
end
