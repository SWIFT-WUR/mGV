"""
Solve the energy balance of a tile for the temperature of its snow-free ground, and update its two soil
temperatures.

The soil has two temperatures: `T_ground` at its surface and `T_lower` at the bottom of layer 1. Below
layer 1 the temperature decays to `deep_temperature` over the depth `damping_depth`. The new `T_lower`
and the heat flux into the ground both change linearly with the new `T_ground`, so there is one unknown:
`T_lower = lower_slope * T_ground + lower_intercept` and `heat_flux = flux_slope * T_ground - flux_offset`.

Under snow, `T_ground` is calculated so that the heat flux through the snow equals that into the ground.
`surface_temperature` is set to the result of the energy balance without snow. It is used where the snow is
ignored: the net radiation for the potential evaporation, and the stability of the air in the aerodynamic resistance.
"""
@kernel inbounds = true function surface_temp_kernel!(
        surface_temperature, ground_heat_flux, node_temperature, albedo,
        swdown, lwdown, ra,
        soil_conductivity, soil_heat_capacity, soil_depth, damping_depth, deep_temperature,
        soil_evaporation, canopy_evaporation, transpiration, Ta, psurf,
        vegetation_fraction, cell, lai, canopy_coverage, radiation_attenuation,
        swe, snow_depth, snow_surface_temperature, delta_t
    )
    (;
        T_FREEZE, PA_PER_KPA, EMISSIVITY, SIGMA, RHO_W, MM_IN_M, C_P_AIR,
        SNOW_CONDUCTIVITY_COEFF, MIN_SNOW_ENERGY_BALANCE_MM,
    ) = Constants
    t = @index(Global)
    i = cell[t]

    # --- Empirical Newton-Raphson Constants ---
    Hvap_Tb = 2.26f6
    Tb = 373.15f0
    Tc = 647.096f0
    n_exp = 0.38f0
    denom_L = Tc - Tb

    # --- Atmospheric Calculations ---
    Ta_K = Ta[i] + T_FREEZE # Using T_FREEZE from PhysicalConstants

    # Air Density using PA_PER_KPA
    air_dens = 0.003486f0 * psurf[i] * PA_PER_KPA / (T_FREEZE + Ta[i])

    # --- Old temperatures [°C] ---
    T_ground_old = node_temperature[t, 1]  # ground surface
    T_lower_old = node_temperature[t, 2]   # bottom of layer 1
    T_deep = deep_temperature[i]           # deep soil, never changes

    # --- Bottom of layer 1: new temperature = lower_slope * T_ground + lower_intercept ---
    layer_depth = soil_depth[i, 1]  # thickness of layer 1 [m]
    # Share of the difference with T_deep that is lost in the first `layer_depth` below layer 1
    decayed_share = 1.0f0 - exp(-layer_depth / damping_depth[i])

    # Weighted mean of T_ground, T_lower_old and T_deep [weights in W/(m³ K)]
    weight_ground = soil_conductivity[t, 1] / (2.0f0 * layer_depth * layer_depth)                       # conduction in layer 1
    weight_old = soil_heat_capacity[t, 2] * damping_depth[i] * decayed_share / (layer_depth * delta_t)  # heat storage below layer 1
    weight_deep = soil_conductivity[t, 2] * decayed_share / (2.0f0 * layer_depth * layer_depth)         # conduction below layer 1
    weight_sum = weight_ground + weight_old + weight_deep

    lower_slope = weight_ground / weight_sum
    lower_intercept = (weight_old * T_lower_old + weight_deep * T_deep) / weight_sum

    # --- Ground surface: conduction into the soil [W/m²] = conduction_slope * T_ground - conduction_offset ---
    # Mean of the heat fluxes in layer 1 and below it, hence / 2
    layer_conductance = soil_conductivity[t, 1] / (2.0f0 * layer_depth)                 # layer 1
    deep_conductance = soil_conductivity[t, 2] * decayed_share / (2.0f0 * layer_depth)  # below layer 1

    conduction_slope = layer_conductance * (1.0f0 - lower_slope) + deep_conductance * lower_slope
    conduction_offset = (layer_conductance - deep_conductance) * lower_intercept + deep_conductance * T_deep

    # --- Layer 1: heat storage [W/m²] = storage_slope * T_ground - storage_offset ---
    # At the mean of T_ground and T_lower, hence / 2
    layer_storage = soil_heat_capacity[t, 1] * layer_depth / (2.0f0 * delta_t)

    storage_slope = layer_storage * (1.0f0 + lower_slope)
    storage_offset = layer_storage * (T_ground_old + T_lower_old - lower_intercept)

    # --- Ground surface: total heat flux (conduction + storage) ---
    under_snow = swe[t] > MIN_SNOW_ENERGY_BALANCE_MM  # thinner snow counts as snow-free ground
    # Without snow the canopy lets only a share of the conduction through (lai is per tile area, hence / coverage)
    coverage = canopy_coverage[t]
    transmission = coverage > 0.0f0 ?
        1.0f0 - coverage + coverage * exp(-radiation_attenuation[t] * lai[t] / coverage) : 1.0f0
    snowfree_slope = transmission * conduction_slope + storage_slope
    snowfree_offset = transmission * conduction_offset + storage_offset
    flux_slope = under_snow ? conduction_slope + storage_slope : snowfree_slope
    flux_offset = under_snow ? conduction_offset + storage_offset : snowfree_offset

    # Air resistance and storage using C_P_AIR
    z_a = 10.0f0
    air_storage = (air_dens * C_P_AIR * z_a) / (2.0f0 * delta_t)
    air_cond = air_dens * C_P_AIR / max(ra[t], 1.0f-3)

    term5 = air_storage * (surface_temperature[t] + T_FREEZE)

    # --- Energy Balance (RHS) ---
    # The ground absorbs all incoming longwave radiation
    RHS_const = (1.0f0 - albedo[t]) * swdown[i] + lwdown[i] + air_cond * Ta_K + term5 +
        (snowfree_offset + snowfree_slope * T_FREEZE)  # offset for a temperature in K
    LHS_coeff = snowfree_slope + air_cond + air_storage
    # Evaporation that cools this surface [mm per tile area]: the soil, and the wet leaves and transpiration on the canopy share.
    # `transpiration` is already multiplied by vegetation_fraction, hence the division. Snow sublimation is in the snow's own energy balance
    evaporation = soil_evaporation[t] +
        coverage * (canopy_evaporation[t] + transpiration[t] / vegetation_fraction[t])
    et_factor = evaporation / (delta_t * MM_IN_M)  # mm to m of water

    # --- Newton-Raphson Loop, unrolled on the CPU backend (see `foldsteps`) ---
    current_tsurf = foldsteps(surface_temperature[t], Val(3)) do _, current_tsurf
        @inline
        Tk = current_tsurf + T_FREEZE

        # Latent Heat of Vaporization using RHO_W
        term4 = RHO_W * calculate_latent_heat(current_tsurf) * et_factor

        # Function value using SIGMA
        f_val = (EMISSIVITY * SIGMA * (Tk^4) + LHS_coeff * Tk) - (RHS_const - term4)

        # Derivative
        if Tk < Tc
            ratio = max((Tc - Tk) / denom_L, 1.0f-6)
            lv_deriv = Hvap_Tb * n_exp * fastpow(ratio, n_exp - 1.0f0) * (-1.0f0 / denom_L)
        else
            lv_deriv = 0.0f0
        end

        df_val = 4.0f0 * EMISSIVITY * SIGMA * (Tk^3) + LHS_coeff - (RHO_W * lv_deriv * et_factor)

        # Step
        step = (abs(df_val) >= 1.0f-10) ? (f_val / df_val) : 0.0f0
        step = clamp(step, -10.0f0, 10.0f0)

        clamp(current_tsurf - step, -100.0f0, 100.0f0)
    end

    T_ground = (current_tsurf <= -99.0f0 || current_tsurf >= 99.0f0) ? 0.0f0 : current_tsurf
    surface_temperature[t] = T_ground

    if under_snow
        # --- Snowpack: how easily heat passes through it [W/(m² K)] ---
        snowpack_density = RHO_W * swe[t] / snow_depth[t]  # swe and snow_depth are both in mm
        snow_depth_m = snow_depth[t] / MM_IN_M
        snow_conductance = SNOW_CONDUCTIVITY_COEFF * snowpack_density^2 / snow_depth_m

        # --- Ground surface: temperature at which the heat flux through the snow equals that into the ground ---
        snow_slope = flux_slope + snow_conductance
        snow_offset = flux_offset + snow_conductance * snow_surface_temperature[t]
        T_ground = snow_offset / snow_slope
    end

    # --- Update the soil temperatures ---
    node_temperature[t, 1] = T_ground
    node_temperature[t, 2] = lower_slope * T_ground + lower_intercept
    ground_heat_flux[t] = flux_slope * T_ground - flux_offset
end

"""Compute the surface temperature, the ground heat flux and the soil temperatures of every tile."""
function update_surface_temperature!(model)

    (; tile_surface_temperature, tile_ground_heat_flux, ground_aerodynamic_resistance) = model.surface_energy_variables
    (; air_temperature, surface_pressure, shortwave_down, longwave_down) = model.forcing_variables
    (;
        tile_thermal_conductivity, tile_heat_capacity, tile_node_temperature, tile_evaporation,
    ) = model.soil_variables
    (; canopy_evaporation, transpiration) = model.canopy_variables
    (; depth, column_depth) = model.soil_parameters
    (; vegetation_fraction, lai, canopy_coverage, radiation_attenuation, albedo) = model.vegetation_parameters
    (; average_temperature) = model.grid_parameters

    kernel = surface_temp_kernel!(get_backend(tile_surface_temperature))

    return kernel(
        tile_surface_temperature,
        tile_ground_heat_flux,
        tile_node_temperature,
        albedo,
        shortwave_down,
        longwave_down,
        ground_aerodynamic_resistance,
        tile_thermal_conductivity,
        tile_heat_capacity,
        depth,
        column_depth,
        average_temperature,
        tile_evaporation,
        canopy_evaporation,
        transpiration,
        air_temperature,
        surface_pressure,
        vegetation_fraction,
        model.tiles.cell,
        lai,
        canopy_coverage,
        radiation_attenuation,
        model.snow_variables.snow_water_equivalent,
        model.snow_variables.depth,
        model.snow_variables.surface_temperature,
        Int32(model.clock.dt.value),
        ndrange = length(tile_surface_temperature)
    )
end
