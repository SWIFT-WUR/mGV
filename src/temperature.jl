"""
Solve the energy balance of the snow-free ground for its temperature, and update the two soil temperatures.

The soil has two temperatures: `T_ground` at its surface and `T_lower` at the bottom of layer 1. Below
layer 1 the temperature decays to `deep_temperature` over the depth `damping_depth`. The new `T_lower`
and the heat flux into the ground both change linearly with the new `T_ground`, so there is one unknown:
`T_lower = lower_slope * T_ground + lower_intercept` and `heat_flux = slope * T_ground - offset`.

Under snow, `T_ground` is calculated so that the heat flux through the snow equals that into the ground.
The soil gets the area-mean temperature of the snow-free and the snow-covered ground.
"""
@kernel inbounds = true function surface_temp_kernel!(
        tsurf_val, ground_heat_flux, node_temperature, albedo,
        swdown, lwdown, ra,
        soil_conductivity, soil_heat_capacity, soil_depth, damping_depth, deep_temperature,
        total_et_val, snow_sub, Ta, psurf,
        AreaFract, cv, cell_tiles, band, lai, canopy_coverage, radiation_attenuation,
        swe, snow_depth, snow_surface_temperature, delta_t
    )
    (;
        T_FREEZE, PA_PER_KPA, EMISSIVITY, SIGMA, RHO_W, MM_IN_M, C_P_AIR,
        SNOW_CONDUCTIVITY_COEFF, MIN_SNOW_ENERGY_BALANCE_MM,
    ) = Constants
    I = @index(Global)

    # --- Empirical Newton-Raphson Constants ---
    Hvap_Tb = 2.26f6
    Tb = 373.15f0
    Tc = 647.096f0
    n_exp = 0.38f0
    denom_L = Tc - Tb

    # --- Atmospheric Calculations ---
    Ta_K = Ta[I] + T_FREEZE # Using T_FREEZE from PhysicalConstants

    # Air Density using PA_PER_KPA
    air_dens = 0.003486f0 * psurf[I] * PA_PER_KPA / (T_FREEZE + Ta[I])

    # --- Old temperatures [°C] ---
    T_ground_old = node_temperature[I, 1]  # ground surface
    T_lower_old = node_temperature[I, 2]   # bottom of layer 1
    T_deep = deep_temperature[I]           # deep soil, never changes

    # --- Bottom of layer 1: new temperature = lower_slope * T_ground + lower_intercept ---
    layer_depth = soil_depth[I, 1]  # thickness of layer 1 [m]
    # Share of the difference with T_deep that is lost in the first `layer_depth` below layer 1
    decayed_share = 1.0f0 - exp(-layer_depth / damping_depth[I])

    # Weighted mean of T_ground, T_lower_old and T_deep [weights in W/(m³ K)]
    weight_ground = soil_conductivity[I, 1] / (2.0f0 * layer_depth * layer_depth)                       # conduction in layer 1
    weight_old = soil_heat_capacity[I, 2] * damping_depth[I] * decayed_share / (layer_depth * delta_t)  # heat storage below layer 1
    weight_deep = soil_conductivity[I, 2] * decayed_share / (2.0f0 * layer_depth * layer_depth)         # conduction below layer 1
    weight_sum = weight_ground + weight_old + weight_deep

    lower_slope = weight_ground / weight_sum
    lower_intercept = (weight_old * T_lower_old + weight_deep * T_deep) / weight_sum

    # --- Ground surface: conduction into the soil [W/m²] = conduction_slope * T_ground - conduction_offset ---
    # Mean of the heat fluxes in layer 1 and below it, hence / 2
    layer_conductance = soil_conductivity[I, 1] / (2.0f0 * layer_depth)                 # layer 1
    deep_conductance = soil_conductivity[I, 2] * decayed_share / (2.0f0 * layer_depth)  # below layer 1

    conduction_slope = layer_conductance * (1.0f0 - lower_slope) + deep_conductance * lower_slope
    conduction_offset = (layer_conductance - deep_conductance) * lower_intercept + deep_conductance * T_deep

    # --- Layer 1: heat storage [W/m²] = storage_slope * T_ground - storage_offset ---
    # At the mean of T_ground and T_lower, hence / 2
    layer_storage = soil_heat_capacity[I, 1] * layer_depth / (2.0f0 * delta_t)

    storage_slope = layer_storage * (1.0f0 + lower_slope)
    storage_offset = layer_storage * (T_ground_old + T_lower_old - lower_intercept)

    # --- Ground surface under snow: total heat flux (conduction + storage) ---
    under_snow_slope = conduction_slope + storage_slope
    under_snow_offset = conduction_offset + storage_offset

    # --- Plants and snow: sums over the tiles of the cell, weighted by their area ---
    canopy_transmission = 0.0f0      # all tiles: share of the conduction that the plants let through
    snow_fraction = 0.0f0            # tiles under snow: area
    snow_ground_temperature = 0.0f0  # tiles under snow: temperature of the ground surface
    snow_ground_heat_flux = 0.0f0    # tiles under snow: heat flux into the ground

    for t in cell_tiles[I]:(cell_tiles[I + 1] - 1)
        tile_share = AreaFract[band[t]] * cv[t]

        # Plants: they weaken the conduction into snow-free ground (lai is per tile area, hence / coverage)
        coverage = canopy_coverage[t]
        transmission = coverage > 0.0f0 ?
            1.0f0 - coverage + coverage * exp(-radiation_attenuation[t] * lai[t] / coverage) : 1.0f0
        canopy_transmission += tile_share * transmission

        # Snow: thinner snow counts as snow-free ground
        if swe[t] > MIN_SNOW_ENERGY_BALANCE_MM
            # Snowpack: how easily heat passes through it [W/(m² K)]
            snowpack_density = RHO_W * swe[t] / snow_depth[t]  # swe and snow_depth are both in mm
            snow_depth_m = snow_depth[t] / MM_IN_M
            snow_conductance = SNOW_CONDUCTIVITY_COEFF * snowpack_density^2 / snow_depth_m

            # Ground surface: temperature at which the heat flux through the snow equals that into the ground
            ground_temperature = (under_snow_offset + snow_conductance * snow_surface_temperature[t]) /
                (under_snow_slope + snow_conductance)
            heat_flux = under_snow_slope * ground_temperature - under_snow_offset

            snow_fraction += tile_share
            snow_ground_temperature += tile_share * ground_temperature
            snow_ground_heat_flux += tile_share * heat_flux
        end
    end

    # --- Snow-free ground surface: total heat flux (conduction + storage) ---
    snowfree_slope = canopy_transmission * conduction_slope + storage_slope
    snowfree_offset = canopy_transmission * conduction_offset + storage_offset

    # Air resistance and storage using C_P_AIR
    z_a = 10.0f0
    air_storage = (air_dens * C_P_AIR * z_a) / (2.0f0 * delta_t)
    air_cond = air_dens * C_P_AIR / max(ra[I], 1.0f-3)

    term5 = air_storage * (tsurf_val[I] + T_FREEZE)

    # --- Energy Balance (RHS) ---
    # Using EMISSIVITY and swdown/lwdown directly
    RHS_const = (1.0f0 - albedo[I]) * swdown[I] + EMISSIVITY * lwdown[I] + air_cond * Ta_K + term5 +
        (snowfree_offset + snowfree_slope * T_FREEZE)  # offset for a temperature in K
    LHS_coeff = snowfree_slope + air_cond + air_storage
    # Evaporation paid for by this surface; the snow's own heat balance pays for its sublimation
    et_factor = (total_et_val[I] - snow_sub[I]) / (delta_t * 1.0f3)

    # --- Newton-Raphson Loop ---
    current_tsurf = tsurf_val[I]

    for i in 1:3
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

        current_tsurf = clamp(current_tsurf - step, -100.0f0, 100.0f0)
    end

    tsurf_val[I] = (current_tsurf <= -99.0f0 || current_tsurf >= 99.0f0) ? 0.0f0 : current_tsurf

    # The soil gets the area-mean temperature of the snow-free and the snow-covered ground
    snowfree_fraction = 1.0f0 - snow_fraction
    snowfree_heat_flux = snowfree_slope * tsurf_val[I] - snowfree_offset
    T_ground = snowfree_fraction * tsurf_val[I] + snow_ground_temperature
    ground_heat_flux[I] = snowfree_fraction * snowfree_heat_flux + snow_ground_heat_flux
    node_temperature[I, 1] = T_ground
    node_temperature[I, 2] = lower_slope * T_ground + lower_intercept
end

"""
Compute the grid-cell albedo and effective aerodynamic resistance, weighted by
the snow band area fraction and vegetation fraction of every tile.
"""
@kernel inbounds = true function mean_albedo_resistance_kernel!(
        mean_albedo, ra_eff,
        @Const(AreaFract), @Const(cv), @Const(albedo), @Const(ra),
        @Const(cell_tiles), @Const(band)
    )
    i = @index(Global, Linear)

    acc_albedo = 0.0f0
    acc_ra_inv = 0.0f0
    for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
        w = AreaFract[band[t]] * cv[t]
        acc_albedo += w * albedo[t]
        acc_ra_inv += w / max(ra[t], 1.0f-9)
    end

    mean_albedo[i] = acc_albedo
    ra_eff[i] = 1.0f0 / max(acc_ra_inv, 1.0f-9)
end

"""
Compute the temperature of the snow-free ground, the ground heat flux and the two soil temperatures.
There is one ground temperature per cell: the albedo, air resistance, evaporation and canopy
transmission are means over all tiles, also the snow-covered ones.
"""
function update_surface_temperature!(model)

    (;
        surface_temperature, aerodynamic_resistance, total_evapotranspiration, snow_sublimation,
        mean_albedo, effective_aerodynamic_resistance, ground_heat_flux,
    ) = model.surface_energy_variables
    (; air_temperature, surface_pressure, shortwave_down, longwave_down) = model.forcing_variables
    (; thermal_conductivity, heat_capacity, node_temperature) = model.soil_variables
    (; depth, column_depth) = model.soil_parameters
    (; vegetation_fraction, lai, canopy_coverage, radiation_attenuation) = model.vegetation_parameters
    (; snow_band_area_fraction, average_temperature) = model.grid_parameters

    albedo = model.vegetation_parameters.albedo

    # 1. Calculate weighted albedo correctly across all tiles (Veg + Soil)
    # This ensures the bare soil albedo is included
    # 2. Calculate ra_eff correctly (Inverse weighted sum)
    mean_albedo_resistance_kernel!(get_backend(mean_albedo))(
        mean_albedo, effective_aerodynamic_resistance,
        snow_band_area_fraction, vegetation_fraction, albedo, aerodynamic_resistance,
        model.tiles.cell_tiles, model.tiles.band;
        ndrange = size(surface_temperature)
    )

    # 3. Call the kernel
    kernel = surface_temp_kernel!(get_backend(surface_temperature))

    return kernel(
        surface_temperature,
        ground_heat_flux,
        node_temperature,
        mean_albedo,
        shortwave_down,
        longwave_down,
        effective_aerodynamic_resistance,
        thermal_conductivity,
        heat_capacity,
        depth,
        column_depth,
        average_temperature,
        total_evapotranspiration,
        snow_sublimation,
        air_temperature,
        surface_pressure,
        snow_band_area_fraction,
        vegetation_fraction,
        model.tiles.cell_tiles,
        model.tiles.band,
        lai,
        canopy_coverage,
        radiation_attenuation,
        model.snow_variables.snow_water_equivalent,
        model.snow_variables.depth,
        model.snow_variables.surface_temperature,
        Int32(model.clock.dt.value),
        ndrange = length(surface_temperature)
    )
end
