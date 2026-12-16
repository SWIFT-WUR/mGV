include("runoff.jl")

@kernel inbounds = true function soil_properties_kernel!(
        # Outputs
        bulk_dens_min, soil_dens_min, porosity,
        soil_moisture_max, soil_moisture_critical,
        field_capacity, wilting_point, residual_moisture,
        # Inputs
        @Const(bulk_dens), @Const(soil_dens), @Const(depth),
        @Const(Wcr), @Const(Wfc), @Const(Wpwp), @Const(residmoist),
        # Constants
        ORGANIC_FRAC, BULK_DENS_ORG, SOIL_DENS_ORG
    )
    i, k = @index(Global, NTuple)

    # 1. Mineral Densities
    bd_val = bulk_dens[i, k]
    sd_val = soil_dens[i, k]

    # We use the types passed in (FloatType) automatically
    bd_min = (bd_val - ORGANIC_FRAC * BULK_DENS_ORG) / (1 - ORGANIC_FRAC)
    sd_min = (sd_val - ORGANIC_FRAC * SOIL_DENS_ORG) / (1 - ORGANIC_FRAC)

    bulk_dens_min[i, k] = bd_min
    soil_dens_min[i, k] = sd_min

    # 2. Porosity
    p = 1 - (bd_val / sd_val)
    # Ensure 0 matches the array type to avoid type promotion issues
    p = max(p, zero(eltype(porosity)))
    porosity[i, k] = p

    # 3. Hydraulic Properties
    d = depth[i, k]

    w_max = d * p * 1000
    soil_moisture_max[i, k] = w_max

    # Fractions
    soil_moisture_critical[i, k] = Wcr[i, k] * w_max
    field_capacity[i, k] = Wfc[i, k] * w_max
    wilting_point[i, k] = Wpwp[i, k] * w_max

    residual_moisture[i, k] = residmoist[i, k] * d * 1000
end

"""
Some soil parameters are not precalculated in the parameter input data.
These need to be precalculated to model-compatible forms.
Most notably some parameters are denoted as fractions (e.g. [mm/mm]),
but are needed in absolute terms ([mm]).
"""
function derive_soil_parameters!(soil_parameters)
    (;
        # Outputs
        minimum_bulk_density, minimum_particle_density, porosity,
        maximum_moisture, critical_moisture,
        field_capacity, wilting_point,
        residual_moisture,
        # Inputs
        bulk_density, particle_density, depth,
        critical_moisture_fraction, # Wcr
        field_capacity_fraction, # Wfc
        wilting_point_fraction,  # Wpwp
        residual_moisture_fraction,  # resid_moist
    ) = soil_parameters
    (; ORGANIC_FRAC, BULK_DENS_ORG, SOIL_DENS_ORG) = Constants

    kernel_launcher! = soil_properties_kernel!(get_backend(bulk_density))

    return kernel_launcher!(
        minimum_bulk_density, minimum_particle_density, porosity,
        maximum_moisture, critical_moisture,
        field_capacity, wilting_point, residual_moisture,
        bulk_density, particle_density, depth,
        critical_moisture_fraction, field_capacity_fraction, wilting_point_fraction, residual_moisture_fraction,
        ORGANIC_FRAC, BULK_DENS_ORG, SOIL_DENS_ORG;
        ndrange = size(bulk_density)
    )

end

"""
NIJSSEN2001 BASEFLOW CONVERSION KERNEL
"""
@kernel inbounds = true function convert_nijssen2001_kernel!(Dsmax, Ds, Ws, @Const(c), @Const(max_moist))
    i = @index(Global, Linear)

    d1 = Ds[i]
    d2 = Dsmax[i]
    d3 = Ws[i]
    d4 = c[i]

    # VIC extracts ARNO limits strictly across the Layer 3 bound natively `options.Nlayer - 1`
    m_max = max_moist[i, 3]

    T = eltype(Dsmax)
    EPS = T(1.0e-9)

    if m_max > T(0) && d3 < m_max
        new_Dsmax = d2 * ((m_max - d3)^d4) + d1 * m_max
        new_Ds = (d1 * d3) / max(new_Dsmax, EPS)
        new_Ws = d3 / m_max

        Dsmax[i] = new_Dsmax
        Ds[i] = new_Ds
        Ws[i] = new_Ws
    end
end

function convert_nijssen2001_to_arno!(soil_parameters)
    (;
        nijssen_nonlin_reservoir, nijssen_lin_reservoir,
        moisture_depth_baseflow_transition, baseflow_curve_exp, maximum_moisture,
    ) = soil_parameters

    kernel_launcher! = convert_nijssen2001_kernel!(get_backend(nijssen_nonlin_reservoir))
    return kernel_launcher!(
        nijssen_nonlin_reservoir, nijssen_lin_reservoir, moisture_depth_baseflow_transition, baseflow_curve_exp, maximum_moisture;
        ndrange = size(nijssen_nonlin_reservoir)
    )
end

"""
ARNO soil evaporation scaling for the top soil layer.

Returns whether the top layer is saturated, and the evaporation scaling factor
beta.
"""
function arno_evaporation_beta(sm_top, sm_max_top, b_i)
    # 1. Calculate Max Infiltration
    max_infil = (1.0f0 + b_i) * sm_max_top

    # 2. Moisture Ratio
    # This fraction determines how full the theoretical soil column is.
    ratio = clamp(1.0f0 - sm_top / sm_max_top, 0.0f0, 1.0f0)

    # 3. Handle b_i == -1.0 case without explicit branching
    # In VIC, if the shape parameter b_i is exactly -1.0, it denotes a linear storage limit.
    ratio_adj = b_i == -1.0f0 ? ratio : fastpow(ratio, 1.0f0 / (b_i + 1.0f0))
    tmp = b_i == -1.0f0 ? max_infil : max_infil * (1.0f0 - ratio_adj)

    # 4. Saturation Check
    is_saturated = tmp >= max_infil

    # 5. ARNO Evaporation Logic
    # We replace the recursive if/else thresholds with branchless ternary expressions to compute the beta scaler.
    ratio_unsat = clamp(1.0f0 - (tmp / max_infil), 0.0f0, 1.0f0)

    ratio_powered = ratio_unsat > 0.0f0 ? fastpow(ratio_unsat, b_i) : 0.0f0
    as_val = 1.0f0 - ratio_powered
    ratio_beta = ratio_powered > 0.0f0 ? fastpow(ratio_powered, 1.0f0 / b_i) : 0.0f0

    # 6. Series Expansion for exact curve integration
    # 40 terms, unrolled on the CPU backend (see `foldsteps`)
    dummy, _ = foldsteps((1.0f0, ratio_beta), Val(40)) do k, (dummy, ratio_pow_term)
        @inline
        return (dummy + (b_i * ratio_pow_term) / (b_i + Float32(k)), ratio_pow_term * ratio_beta)
    end

    beta_asp = as_val + (1.0f0 - as_val) * (1.0f0 - ratio_beta) * dummy
    return is_saturated, beta_asp
end

@kernel inbounds = true function soil_evaporation_kernel!(
        soil_evap,
        @Const(soil_moisture), @Const(soil_moisture_max), @Const(residual_moisture),
        @Const(potential_evaporation), @Const(b_infilt), @Const(coverage), @Const(snow_coverage),
        @Const(cell)
    )
    t = @index(Global, Linear)
    i = cell[t]

    sm_top = soil_moisture[t, 1]
    is_saturated, beta_asp = arno_evaporation_beta(
        sm_top, soil_moisture_max[i, 1], b_infilt[i]
    )
    avail = max(sm_top - residual_moisture[i, 1], 0.0f0)

    # Per tile area: the potential rate, reduced by beta unless the top layer is saturated
    pe = potential_evaporation[t]
    esoil = is_saturated ? pe : pe * beta_asp
    # Only from the part of the tile without canopy
    esoil = esoil * (1.0f0 - coverage[t])
    # Snow seals the soil from the air
    esoil *= 1.0f0 - snow_coverage[t]

    # Cap at Available Moisture
    soil_evap[t] = clamp(esoil, 0.0f0, avail)
end

function calculate_soil_evaporation!(
        soil_evap,
        soil_moisture, soil_moisture_max, potential_evaporation,
        b_infilt_gpu, coverage_gpu, residual_moisture, snow_coverage, tiles::Tiles
    )
    # pe passed in is Step 2 (snow-blended) PE which captures snow energy effects.
    soil_evaporation_kernel!(get_backend(soil_evap))(
        soil_evap,
        soil_moisture, soil_moisture_max, residual_moisture,
        potential_evaporation, b_infilt_gpu, coverage_gpu, snow_coverage, tiles.cell;
        ndrange = size(soil_evap)
    )
    return nothing
end


"""Set each cell to the sum of its tiles, weighted by the fraction of the cell they cover."""
@kernel inbounds = true function tile_sum_kernel!(
        cell_values, @Const(tile_values), @Const(tile_fraction), @Const(cell_tiles)
    )
    i = @index(Global, Linear)
    for l in axes(cell_values, 2)
        acc = 0.0f0
        for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
            acc += tile_fraction[t] * tile_values[t, l]
        end
        cell_values[i, l] = acc
    end
end

"""Set the soil moisture and fluxes of the cells to the weighted sums of their tiles."""
function aggregate_soil!(model)
    soil = model.soil_variables
    kernel! = tile_sum_kernel!(get_backend(soil.moisture))
    for (cell_values, tile_values) in (
            soil.moisture => soil.tile_moisture,
            soil.evaporation => soil.tile_evaporation,
            soil.infiltration => soil.tile_infiltration,
            soil.surface_runoff => soil.tile_surface_runoff,
            soil.subsurface_runoff => soil.tile_subsurface_runoff,
            soil.interlayer_drainage => soil.tile_interlayer_drainage,
        )
        kernel!(
            cell_values, tile_values, model.vegetation_parameters.tile_fraction, model.tiles.cell_tiles;
            ndrange = size(cell_values, 1)
        )
    end
    return nothing
end

function update_soil!(model)
    (;
        tile_moisture, tile_evaporation, tile_surface_runoff, tile_subsurface_runoff,
        tile_infiltration, tile_interlayer_drainage,
    ) = model.soil_variables
    (;
        nijssen_infilt_b, residual_moisture, maximum_moisture,
        hydraulic_conductivity, campbell_n,
        nijssen_lin_reservoir, nijssen_nonlin_reservoir,
        moisture_depth_baseflow_transition, baseflow_curve_exp,
    ) = model.soil_parameters
    (; soil_potential_evaporation) = model.surface_energy_variables
    (; canopy_coverage) = model.vegetation_parameters
    (; throughfall, transpiration_layers) = model.canopy_variables
    (; tiles) = model
    snow_coverage = model.snow_variables.coverage
    # Water reaching the soil of each tile: rain and snowmelt, or the throughfall when snow is off
    soil_influx = model.config.enable_snow ? model.snow_variables.soil_influx : throughfall

    calculate_soil_evaporation!(
        tile_evaporation, tile_moisture, maximum_moisture, soil_potential_evaporation,  # Step 2 (snow-blended) PE
        nijssen_infilt_b, canopy_coverage, residual_moisture, snow_coverage, tiles
    )

    calculate_surface_runoff!(
        tile_surface_runoff, tile_infiltration,
        soil_influx, tile_moisture,
        maximum_moisture, nijssen_infilt_b, tiles
    )

    # Soil moisture update
    solve_runoff_and_drainage!(
        tile_moisture, tile_subsurface_runoff, tile_surface_runoff, tile_interlayer_drainage,
        tile_infiltration, tile_evaporation, transpiration_layers,
        maximum_moisture, hydraulic_conductivity, residual_moisture, campbell_n,
        nijssen_nonlin_reservoir, nijssen_lin_reservoir,
        moisture_depth_baseflow_transition, baseflow_curve_exp, tiles
    )

    aggregate_soil!(model)
    return nothing
end

"""
Pass a change in soil moisture that another model, such as MODFLOW, made to a cell on to the
tiles of that cell.

HYLA gives every tile (one vegetation type in one height band) its own soil column. Another
model sees only the cell value (`moisture`): the tiles added up, weighted by their area. When
it changes that value, this function changes the tiles so that they add up to the new value.
Water added: every tile fills the same share of its empty space. Water removed: every tile
loses the same share of its water. So no tile becomes fuller than full or emptier than empty.
"""
@kernel inbounds = true function divide_moisture_over_tiles_kernel!(
        tile_moisture, @Const(moisture), @Const(maximum_moisture), @Const(tile_fraction),
        @Const(cell_tiles)
    )
    i, layer = @index(Global, NTuple)
    tiles = cell_tiles[i]:(cell_tiles[i + 1] - 1)
    full = maximum_moisture[i, layer]
    target = clamp(moisture[i, layer], 0.0f0, full)  # a value outside empty to full counts as that limit
    current = 0.0f0  # water in the tiles, added up to the cell [mm]
    for t in tiles
        current += tile_fraction[t] * tile_moisture[t, layer]
    end

    if target > current  # water was added
        kept = (full - target) / (full - current)  # share of its empty space that every tile keeps
        for t in tiles
            tile_moisture[t, layer] = full - kept * (full - tile_moisture[t, layer])
        end
    elseif target < current  # water was removed
        kept = target / current  # share of its water that every tile keeps
        for t in tiles
            tile_moisture[t, layer] *= kept
        end
    end
end

"""
    divide_moisture_over_tiles!(model)

Call this after another model, such as a coupled groundwater model, has set the soil moisture
per cell (`soil_variables.moisture`). Without this call that value is lost: at the end of every
step HYLA sets each cell to the sum of its tiles, and the tiles never got the change.
`BMI.set_value` and `BMI.set_value_at_indices` call it.
"""
function divide_moisture_over_tiles!(model)
    (; tile_moisture, moisture) = model.soil_variables
    divide_moisture_over_tiles_kernel!(get_backend(moisture))(
        tile_moisture, moisture, model.soil_parameters.maximum_moisture,
        model.vegetation_parameters.tile_fraction, model.tiles.cell_tiles;
        ndrange = size(moisture)
    )
    return nothing
end

@kernel inbounds = true function soil_conductivity_kernel!(
        moist, ice, depth, soil_dens_min, bulk_dens_min, quartz, ORGANIC_FRAC, porosity, kappa, cell
    )
    (; KW, KI, KS_ORG, KDRY_ORG, MM_IN_M) = Constants

    t, l = @index(Global, NTuple)
    I = CartesianIndex(cell[t], l)

    # 1. Total and unfrozen water as volume fractions (moisture is in mm, liquid plus ice)
    water_fraction = moist[t, l] / (depth[I] * MM_IN_M)
    ice_fraction = ice[t, l] / (depth[I] * MM_IN_M)
    Wu = water_fraction - ice_fraction

    # 2. Dry conductivity (Kdry)
    # Formula: (0.135*bulk + 64.7) / (soil_dens - 0.947*bulk)
    Kdry_min = (0.135f0 * bulk_dens_min[I] + 64.7f0) / (soil_dens_min[I] - 0.947f0 * bulk_dens_min[I])
    Kdry = (1.0f0 - ORGANIC_FRAC) * Kdry_min + ORGANIC_FRAC * KDRY_ORG

    # 3. Fractional degree of saturation (Sr)
    Sr = ifelse(porosity[I] > 0.0f0, water_fraction / porosity[I], 0.0f0)

    # 4. Mineral soil conductivity (Ks_min)
    Ks_min = ifelse(
        quartz[I] < 0.2f0,
        fastpow(7.7f0, quartz[I]) * fastpow(3.0f0, 1.0f0 - quartz[I]),
        ifelse(
            quartz[I] <= 1.0f0,
            fastpow(7.7f0, quartz[I]) * fastpow(2.2f0, 1.0f0 - quartz[I]),
            0.0f0
        )
    )

    Ks = (1.0f0 - ORGANIC_FRAC) * Ks_min + ORGANIC_FRAC * KS_ORG

    # 5. Saturated conductivity (Ksat)
    Ksat = ifelse(
        Wu == water_fraction,
        fastpow(Ks, 1.0f0 - porosity[I]) * fastpow(KW, porosity[I]),
        fastpow(Ks, 1.0f0 - porosity[I]) * fastpow(KI, porosity[I] - Wu) * fastpow(KW, Wu)
    )

    # 6. Effective saturation parameter (Ke)
    Ke = ifelse(
        Wu == water_fraction,
        0.7f0 * fastlog10(max(Sr, 1.0f-10)) + 1.0f0,
        Sr
    )

    # 7. Final Kappa Calculation
    # If moist > 0, interpolate. Else Kdry.
    term_moist = (Ksat - Kdry) * Ke + Kdry
    kappa[t, l] = ifelse(
        moist[t, l] > 0.0f0,
        max(term_moist, Kdry),
        Kdry
    )
end

function update_soil_conductivity!(model)
    (; ORGANIC_FRAC) = Constants
    (; minimum_particle_density, minimum_bulk_density, quartz_content, porosity, depth) = model.soil_parameters
    (; tile_thermal_conductivity, tile_moisture, tile_ice) = model.soil_variables

    kernel = soil_conductivity_kernel!(get_backend(tile_moisture))

    kernel(
        tile_moisture,
        tile_ice,
        depth,
        minimum_particle_density,
        minimum_bulk_density,
        quartz_content,
        ORGANIC_FRAC,
        porosity,
        tile_thermal_conductivity,
        model.tiles.cell,
        ndrange = size(tile_moisture)
    )
    return nothing


end


"""
Volumetric heat capacity of the soil of every tile [J/(m³ K)]: the sum of its solids, water, ice and air.
"""
@kernel inbounds = true function soil_heat_capacity_kernel!(
        heat_capacity, @Const(moisture), @Const(ice),
        @Const(bulk_density), @Const(particle_density), @Const(depth), @Const(cell)
    )
    (; MM_IN_M, ORGANIC_FRAC) = Constants
    t, l = @index(Global, NTuple)
    i = cell[t]

    # Volume fractions; the moisture (mm) is liquid water plus ice
    solid_fraction = bulk_density[i, l] / particle_density[i, l]
    water_fraction = moisture[t, l] / (depth[i, l] * MM_IN_M)
    ice_fraction = ice[t, l] / (depth[i, l] * MM_IN_M)

    # The solids are mineral matter (share 1 - ORGANIC_FRAC) and organic matter (share ORGANIC_FRAC)
    # Constant values are volumetric heat capacities in J/m^3/K
    heat_capacity[t, l] = (
        2.0f6 * solid_fraction * (1.0f0 - ORGANIC_FRAC) +
            2.7f6 * solid_fraction * ORGANIC_FRAC +
            4.2f6 * (water_fraction - ice_fraction) +
            1.9f6 * ice_fraction +
            1.3f3 * (1.0f0 - (solid_fraction + water_fraction))
    )
end

function update_soil_volumetric_heat_capacity!(model)
    (; bulk_density, particle_density, depth) = model.soil_parameters
    (; tile_heat_capacity, tile_moisture, tile_ice) = model.soil_variables
    soil_heat_capacity_kernel!(get_backend(tile_moisture))(
        tile_heat_capacity, tile_moisture, tile_ice, bulk_density, particle_density, depth, model.tiles.cell;
        ndrange = size(tile_moisture)
    )
    return nothing
end


"""
Soil layer temperatures of the tiles from their two soil temperatures (surface and bottom of layer 1). Layer 1
gets their mean. Below it the temperature decays to the deep temperature (`average_temperature`) over
the damping depth (`column_depth`); layers 2 and 3 get the mean of that curve over their depth.
"""
@kernel inbounds = true function soil_layer_temperature_kernel!(
        temperature, @Const(node_temperature),
        @Const(depth), @Const(column_depth), @Const(average_temperature), @Const(cell)
    )
    t = @index(Global, Linear)
    i = cell[t]

    T_ground, T_lower = node_temperature[t, 1], node_temperature[t, 2]
    T_deep = average_temperature[i]
    damping_depth = column_depth[i]
    D_L2, D_L3 = depth[i, 2], depth[i, 3]

    temperature[t, 1] = 0.5f0 * (T_ground + T_lower)
    temperature[t, 2] = T_deep - (damping_depth / D_L2) * (T_lower - T_deep) * (exp(-D_L2 / damping_depth) - 1.0f0)
    temperature[t, 3] = T_deep - (damping_depth / D_L3) * (T_lower - T_deep) * (exp(-(D_L2 + D_L3) / damping_depth) - exp(-D_L2 / damping_depth))
end

function estimate_soil_layer_temperature!(model)
    (; tile_temperature, tile_node_temperature) = model.soil_variables
    (; depth, column_depth) = model.soil_parameters
    (; average_temperature) = model.grid_parameters
    soil_layer_temperature_kernel!(get_backend(tile_temperature))(
        tile_temperature, tile_node_temperature, depth, column_depth, average_temperature, model.tiles.cell;
        ndrange = size(tile_temperature, 1)
    )
    return nothing
end

"""
Set the surface temperature, ground heat flux, soil temperature and thermal conductivity of the
cells to the weighted sums of their tiles.
"""
function aggregate_soil_heat!(model)
    soil = model.soil_variables
    surface = model.surface_energy_variables
    kernel! = tile_sum_kernel!(get_backend(soil.temperature))
    for (cell_values, tile_values) in (
            surface.surface_temperature => surface.tile_surface_temperature,
            surface.ground_heat_flux => surface.tile_ground_heat_flux,
            soil.temperature => soil.tile_temperature,
            soil.thermal_conductivity => soil.tile_thermal_conductivity,
        )
        kernel!(
            cell_values, tile_values, model.vegetation_parameters.tile_fraction, model.tiles.cell_tiles;
            ndrange = size(cell_values, 1)
        )
    end
    return nothing
end
