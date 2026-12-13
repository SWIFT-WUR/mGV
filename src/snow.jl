using .Constants: SIGMA, NEW_SNOW_ALB, ALB_ACCUM_A, ALB_ACCUM_B, ALB_THAW_A, ALB_THAW_B, TRACESNOW_MM, NEW_SNOW_THRESH_MM, MAX_SURFACE_SWE_MM, LIQUID_WATER_CAP, VCPICE_WQ, SPECIFIC_HEAT_WATER, LATICE,
    K_L, EMISSIVITY, T_FREEZE, DAY_SEC, MIN_RAIN_TEMP, MAX_SNOW_TEMP,
    WIND_HEIGHT, DISPLACEMENT_HEIGHT_RATIO, G, RHO_W, MM_IN_M, NEW_SNOW_DENSITY, MAX_NEW_SNOW_DENSITY,
    MM_PER_INCH, IN_PER_M, COMPACTION_DEPTH, COMPACTION_EXP, MAX_DAILY_COMPACTION,
    SNOW_VISCOSITY, SNOW_VISCOSITY_TEMP, SNOW_VISCOSITY_DENSITY
struct SnowVariables{T <: AbstractVector, I <: AbstractVector, V <: AbstractVector}
    # Per tile (see `Tiles`)
    snow_water_equivalent::T
    surface_water::T
    snowpack_water::T
    depth::T
    albedo::T
    surface_temperature::T
    coverage::T
    melt::T               # snowmelt only (VIC OUT_SNOW_MELT)
    soil_influx::T        # water reaching the soil: pack drainage + rain on bare ground (VIC ppt)
    sublimation::T        # mm/day, negative for deposition
    last_snow::I          # days since last snowfall
    cold_content::T       # J/m² surface layer cold content
    pack_cold_content::T  # J/m² pack layer cold content (2-layer)
    melting_flag::I       # melt-season flag
    # coverage
    store::I                     # coverage state (1 = store)
    depth_distribution_slope::T  # (m)
    stored_swe::T                # stored SWE for coverage (mm)
    stored_coverage::T           # stored coverage fraction
    max_snow_depth::T            # max depth for coverage (m)

    # Per active snow band (aggregations across veg tiles, for soil input)
    aggregated_melt::V
    aggregated_rain::V
    infiltration::V  # precipitation/melt reaching soil surface (old name: PPT)

    # Forcings
    band_air_temperature::V
    band_precipitation::V
end

@adapt_structure SnowVariables

function SnowVariables(ntiles, nbands)
    snow_dims = (ntiles,)
    band_dims = (nbands,)  # aggregations over vegetation tiles

    return SnowVariables(
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Int32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Int32, snow_dims),
        zeros(Int32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, snow_dims),
        zeros(Float32, band_dims),
        zeros(Float32, band_dims),
        zeros(Float32, band_dims),
        zeros(Float32, band_dims),
        zeros(Float32, band_dims),
    )
end

# Solve surface energy balance via Newton-Raphson to find snow surface temp (max 0°C).
@inline function snow_surface_temp_nr(
        tsurf_init,   # Initial temperature guess from previous timestep [°C] (OldTSurf)
        Ta,           # Air temperature [°C]
        sw_in,        # Incoming shortwave radiation [W/m²]
        lw_in,        # Incoming longwave radiation [W/m²]
        albedo,       # Albedo of the snow surface [-]
        psurf,        # Surface atmospheric pressure [kPa]
        ra,           # Aerodynamic resistance [s/m]
        vp_air,       # Vapor pressure of the air [kPa]
        swe_surf_m    # Surface layer SWE [m] (for deltaCC thermal inertia)
    )
    # 1. Atmospheric Properties (Air Density & Specific Humidity)
    # Air density from ideal gas: ρ = P / (Rd * Tk)
    Ta_K = Ta + 273.15f0
    psurf_Pa = psurf * 1.0f3   # kPa → Pa
    rho_air = psurf_Pa / (287.0f0 * Ta_K)
    Cp_air = 1004.0f0
    ha = rho_air * Cp_air / max(ra, 1.0f0)   # Heat transfer coefficient [W/(m²·K)]

    # 2. Radiative Forcing Variables
    sw_net = sw_in * (1.0f0 - albedo)
    ps_eff = max(psurf_Pa, 5.0f4)   # Capped surface pressure [Pa]

    # Vapour pressure: cap EactAir at es(Ta) to match VPD=0 condensation suppression
    EactAir_raw = clamp(vp_air * 1.0f3, 0.0f0, 15.0f3)
    es_Ta = SVP_A * PA_PER_KPA * exp(SVP_B * Ta / max(SVP_C + Ta, 1.0f0))
    EactAir = min(EactAir_raw, es_Ta)  # [Pa]

    # 3. Latent Heat Parameters
    Ls_Ra = rho_air * LAT_SUB / max(ra, 1.0f0) * 0.622f0 / ps_eff  # [W/m²/Pa]
    es0 = SVP_A * PA_PER_KPA   # Saturation vapor pressure at 0°C [Pa]
    # At 0 °C the surface is wet and exchanges vapour with liquid water (heat of vaporization);
    # below 0 °C it exchanges vapour with ice (heat of sublimation)
    LE_0 = Ls_Ra * LAT_VAP / LAT_SUB * (es0 - EactAir)   # Latent energy at Ts=0°C (for melt energy)

    # 4. Energy Balance Formulation
    # Base RHS without LE term (LE will be in the residual):
    rhs_base = sw_net + lw_in + ha * Ta   # SW_net + LW_in + H_sens(Ta) [W/m²]

    # Melt energy is computed at Ts=0 using LE0 (standard convention)
    rhs_melt = rhs_base - LE_0

    # Longwave emission coefficient: SIGMA * epsilon_snow
    sig_eps = SIGMA * 0.97f0   # param.EMISS_SNOW = 0.97

    # 5. Newton-Raphson Solver
    # f(ts) = LW_out(ts) + h_sens(ts,Ta) + LE(min(ts,0)) - rhs_base = 0
    # 12 iterations, unrolled on the CPU backend (see `foldsteps`)
    ts = foldsteps(tsurf_init, Val(12)) do iteration, ts
        @inline
        Ts_K = ts + 273.15f0
        lw_out = sig_eps * @fastmath(Ts_K^4)
        h_sens = ha * ts

        # Compute LE at capped surface temp (snow surface can't be > 0°C)
        ts_cap = min(ts, 0.0f0)
        es_ts_cap = es0 * exp(SVP_ICE_B * ts_cap / max(SVP_ICE_C + ts_cap, 1.0f0))
        le_ts = Ls_Ra * (es_ts_cap - EactAir)

        # Objective function and derivative; sublimation takes energy from the surface
        f_val = lw_out + h_sens + le_ts - rhs_base
        dles_dts = SVP_ICE_B * es_ts_cap / max(SVP_ICE_C + ts_cap, 1.0f0)
        dle_dts = ifelse(ts < 0.0f0, Ls_Ra * dles_dts, 0.0f0)
        df_val = 4.0f0 * sig_eps * @fastmath(Ts_K^3) + ha + dle_dts

        # Step update with clamping for stability
        step = f_val / max(abs(df_val), 1.0f-6)
        step = clamp(step, -10.0f0, 10.0f0)
        return ts - step
    end
    ts = clamp(ts, -60.0f0, 50.0f0)

    # 6. Evaluate Melt Potential
    # Melt energy at Ts=0 (using LE at 0°C, per standard convention)
    Ts0_K = 273.15f0
    lw_out0 = sig_eps * @fastmath(Ts0_K^4)
    melt_energy_net = rhs_melt - lw_out0   # Melt energy using LE_0
    ts_melt = 0.0f0
    melt_heat_out = max(melt_energy_net, 0.0f0)

    # 7. Sublimation (negative: deposition) at the surface temperature [mm/day]
    ts_no_melt = min(ts, 0.0f0)
    is_melting = melt_energy_net > 0.0f0  # the balance at 0 °C decides
    es_no_melt = es0 * exp(SVP_ICE_B * ts_no_melt / max(SVP_ICE_C + ts_no_melt, 1.0f0))
    le_no_melt = Ls_Ra * (es_no_melt - EactAir)

    # 8. Merge Execution Paths
    final_ts = ifelse(is_melting, ts_melt, ts_no_melt)
    final_melt_energy = ifelse(is_melting, melt_heat_out, 0.0f0)
    sub_mass_mm = ifelse(is_melting, LE_0 / LAT_VAP, le_no_melt / LAT_SUB) * 86400.0f0

    return final_ts, final_melt_energy, sub_mass_mm
end

"""
Refreeze `water` (mm) with the cold content `cc` (J/m²) of its layer; return the refrozen
water, the water left and the cold content left, which is exactly 0 once it is used up.
"""
@inline function refreeze(water, cc)
    J_PER_MM = LATICE * RHO_W / 1.0f3
    need = max(-cc, 0.0f0) / J_PER_MM
    frozen = min(need, water)
    cc_left = ifelse(need <= water, 0.0f0, min(cc + frozen * J_PER_MM, 0.0f0))
    return frozen, water - frozen, cc_left
end

"""
Snow density (kg/m³) after one day of compaction (Bras, 1990). `depth` (m) and `swe` (mm) are from
the start of the day, `new_snow` (mm) fell today; `tair` and `tsnow` are air and snow temperature (°C).
"""
@inline function snow_density(depth, swe, new_snow, tair, tsnow)
    # New snow density (Bras eq. 6.2, air temperature in °F)
    tair_fahrenheit = tair * 1.8f0 + 32.0f0
    rho_new = ifelse(tair_fahrenheit > 0.0f0, NEW_SNOW_DENSITY + 1.0f3 * (tair_fahrenheit / 100.0f0)^2, NEW_SNOW_DENSITY)
    rho_new = min(rho_new, MAX_NEW_SNOW_DENSITY)

    # The new snow compacts the old pack (Bras p. 257, in inches) or starts a new one
    swe_m = swe / MM_IN_M  # snow water equivalent in m of water
    if new_snow > 0.0f0 && depth > 0.0f0
        d_in = depth * IN_PER_M
        compaction = (new_snow / MM_PER_INCH) * d_in / (swe_m * IN_PER_M) * (d_in / COMPACTION_DEPTH)^COMPACTION_EXP / IN_PER_M
        depth = depth - min(compaction, MAX_DAILY_COMPACTION * depth) + new_snow / rho_new
    elseif new_snow > 0.0f0
        depth = (swe_m + new_snow / MM_IN_M) / rho_new * RHO_W
    end
    swe_m += new_snow / MM_IN_M
    rho = RHO_W * swe_m / depth

    # Settling under the weight of half the pack, faster in warm snow (SNTHRM89)
    viscosity = SNOW_VISCOSITY * exp(-SNOW_VISCOSITY_TEMP * tsnow + SNOW_VISCOSITY_DENSITY * rho)
    settling = min(0.5f0 * G * RHO_W * swe_m / viscosity * depth * DAY_SEC, MAX_DAILY_COMPACTION * depth)
    return RHO_W * swe_m / (depth - settling)
end

"""Share of the precipitation that falls as rain: none below `MIN_RAIN_TEMP`, all above `MAX_SNOW_TEMP`."""
@inline rain_fraction(tair) = clamp((tair - MIN_RAIN_TEMP) / (MAX_SNOW_TEMP - MIN_RAIN_TEMP), 0.0f0, 1.0f0)

"""
Melt and sublimation of the snow on the branches of tall vegetation, per canopy area.

This calls `snow_surface_temp_nr`, the solver for the snowpack on the ground. Snow on
branches differs in two ways:
- It emits longwave from two faces, top and bottom; the solver assumes one. So we divide its
  whole energy balance by 2: the solver gets half the incoming radiation and half the exchange
  with the air (twice the resistance), finds the same temperature, and returns half the melt
  and vapour, which we double.
- Snow makes the canopy smoother, so its aerodynamic resistance is 10 times that of the
  canopy without snow.
"""
@kernel inbounds = true function canopy_snow_kernel!(
        snow_storage, water_storage, throughfall, canopy_sublimation,
        @Const(maximum_water_storage), @Const(canopy_coverage), @Const(radiation_attenuation),
        @Const(aerodynamic_resistance), @Const(snow_surface_temperature), @Const(surface_temperature),
        @Const(tair_band), @Const(swdown), @Const(lwdown), @Const(psurf), @Const(vp),
        @Const(cell), @Const(band)
    )
    t = @index(Global, Linear)
    i = cell[t]
    canopy_sublimation[t] = 0.0f0
    if snow_storage[t] > 0.0f0
        # Everything in this block is in mm per canopy area; `* cover` converts back to tile area
        cover = canopy_coverage[t]
        branch_snow = snow_storage[t] / cover
        leaf_water = water_storage[t]
        leaf_capacity = maximum_water_storage[t]
        tair = tair_band[band[t]]

        # Sunlight caught by the leaves; leaf_capacity / K_L is the leaf area per canopy area
        caught_share = 1.0f0 - exp(-radiation_attenuation[t] * leaf_capacity / K_L)
        shortwave = swdown[i] * caught_share
        # Longwave from the sky and from below: the snowpack or, without one, the ground
        has_snowpack = !isnan(snow_surface_temperature[t])
        temperature_below = ifelse(has_snowpack, snow_surface_temperature[t], surface_temperature[i])
        longwave = lwdown[i] + EMISSIVITY * SIGMA * (temperature_below + T_FREEZE)^4

        # Solve one side of the canopy: half the radiation and twice the resistance.
        # Snow smooths the canopy, which raises the resistance another 10 times
        first_guess = min(tair, 0.0f0)
        resistance = 2.0f0 * 10.0f0 * aerodynamic_resistance[t]
        _, melt_energy, vapour = snow_surface_temp_nr(
            first_guess, tair, 0.5f0 * shortwave, 0.5f0 * longwave, NEW_SNOW_ALB, psurf[i],
            resistance, vp[i], 0.0f0  # last: no surface layer, so no thermal inertia
        )
        # Both sides together
        melt_energy *= 2.0f0
        vapour *= 2.0f0

        if melt_energy > 0.0f0
            # Melting, at 0 °C: the leaf water evaporates, the melt fills the leaves and the rest drips
            vapour = min(vapour, leaf_water)
            melt = min(melt_energy * DAY_SEC / LATICE, branch_snow)  # W/m² to mm in a day
            drip = max(leaf_water - vapour + melt - leaf_capacity, 0.0f0)
            water_storage[t] = leaf_water - vapour + melt - drip
            snow_storage[t] = (branch_snow - melt) * cover
            throughfall[t] += drip * cover
        else
            # Frozen: the leaf water freezes onto the branch snow, which sublimates
            vapour = min(vapour, branch_snow + leaf_water)
            water_storage[t] = 0.0f0
            snow_storage[t] = (branch_snow + leaf_water - vapour) * cover
        end
        canopy_sublimation[t] = vapour * cover
    end
end

"""
Aerodynamic resistance (s/m) of the snow under a tall canopy: the wind of the trunk space,
with a log profile from 2 m down to the snow (roughness length `z0_snow`). `z0`, `d` and `n`
are the roughness length, displacement height and wind attenuation of the canopy.
"""
function under_canopy_resistance(z0, d, n, wind, z0_snow)
    h = d / DISPLACEMENT_HEIGHT_RATIO  # canopy height
    z_w = 1.5f0 * h - 0.5f0 * d   # top of the rough layer above the canopy
    trunk_height = 0.2f0 * h      # the same share of the canopy height for all forests
    # Wind at the canopy top and in the trunk space, as a share of the wind at `WIND_HEIGHT` above the canopy
    wind_top = (log((z_w - d) / z0) - 1.0f0 + (h - d) / (z_w - d)) / log((WIND_HEIGHT + z0) / z0)
    wind_trunk = wind_top * exp(n * (trunk_height / h - 1.0f0))
    # 0.16 is the von Kármán constant squared
    return log(2.0f0 / z0_snow + 1.0f0) * log(trunk_height / z0_snow) / (0.16f0 * wind_trunk * wind)
end

# Computing the daily mass and energy balance of the snowpack tiles.
@kernel inbounds = true function snow_dynamics_kernel!(
        # Snowpack state per tile (in/out)
        swe,                    # Snow water equivalent [mm]
        surf_water,             # Surface layer liquid water [mm]
        pack_water,             # Deep pack layer liquid water [mm]
        snow_depth,             # Snow depth [mm]
        snow_albedo,            # Surface albedo [-]
        snow_surf_temp,         # Snow surface temperature [°C]
        snow_coverage,          # Fractional snow coverage [-]
        melt_out,               # Snowmelt only [mm/day]
        soil_influx_out,        # Water reaching the soil: pack drainage + bare-ground rain [mm/day]
        sublimation_out,        # Sublimation, negative for deposition [mm/day]
        last_snow,              # Days since last significant snowfall [days]
        cold_content,           # Surface layer cold content [J/m²]
        pack_cold_content,      # Deep pack layer cold content (SWE > 125mm) [J/m²]
        melting_flag,           # Binary flag indicating active melting [-]
        store_snow,             # Sub-grid snow accumulation tracker
        snow_distrib_slope,     # Sub-grid distribution slope tracker
        store_swq,              # Tracked SWE for sub-grid distribution
        store_coverage,         # Tracked coverage for sub-grid distribution
        max_snow_depth,         # Maximum observed snow depth [m]

        # Atmospheric & Canopy Forcings
        @Const(throughfall_4d), # Throughfall from vegetation canopy [mm/day]
        @Const(tair_band),      # Air temperature at elevation band [°C]
        @Const(swdown_2d),      # Downwelling shortwave radiation [W/m²]
        @Const(lwdown_2d),      # Downwelling longwave radiation [W/m²]
        @Const(psurf_2d),       # Surface atmospheric pressure [kPa]
        @Const(vp_2d),          # Atmospheric vapor pressure [kPa]
        @Const(wind_2d),        # Wind speed [m/s]
        @Const(AreaFract),      # Elevation band area fractions [-]
        @Const(cv_4d),          # Vegetation cover fractions [-]
        @Const(annual_prec_2d), # Annual mean precipitation [mm/yr]

        # Temporal Context
        day_of_year,            # Current day of the year [1-366]
        @Const(latitude),       # Latitude of each cell [°N]

        # Tile layout
        @Const(cell), @Const(band),
        vegetation_parameters   # Canopy cover, leaf area and wind profile of each tile
    )
    t = @index(Global, Linear)
    i = cell[t]
    b = band[t]

    area = AreaFract[b]
    cv_wt = cv_4d[t]
    t_band = tair_band[b]
    tf_val = throughfall_4d[t]

    # Active mask for branchless execution
    active = (
        !isnan(area) & (area > 0.0f0) &
            !isnan(cv_wt) & (cv_wt > 0.0f0) &
            !isnan(t_band) & !isnan(tf_val)
    )

    # --------------------------------------------------------------------------
    # 0. Precipitation Partitioning
    # --------------------------------------------------------------------------
    t_avg = t_band
    rain_frac = rain_fraction(t_avg)
    p_snow = tf_val * (1.0f0 - rain_frac)
    p_rain = tf_val * rain_frac

    # --------------------------------------------------------------------------
    # 1. State Loading & Initialization
    # --------------------------------------------------------------------------
    current_swe = swe[t]
    c_surf_water = surf_water[t]
    c_pack_water = pack_water[t]

    old_coverage = snow_coverage[t]
    old_coverage = ifelse(isnan(old_coverage), 0.0f0, clamp(old_coverage, 0.0f0, 1.0f0))

    # Coverage instantly becomes 1.0 if it is snowing
    is_p_snow = p_snow > 0.0f0
    temp_coverage = ifelse(is_p_snow, 1.0f0, old_coverage)

    p_rain_snowpack = p_rain * temp_coverage
    p_rain_bare = p_rain * (1.0f0 - temp_coverage)

    old_depth_m = snow_depth[t] / 1.0f3

    current_cc = cold_content[t]
    prior_cc_orig = current_cc
    current_pcc = pack_cold_content[t]
    current_pcc = ifelse(isnan(current_pcc), 0.0f0, current_pcc)
    lsnow = last_snow[t]
    melt_flag = melting_flag[t]
    st_snow = store_snow[t]
    st_swq = store_swq[t]
    st_cov = store_coverage[t]
    dslope = snow_distrib_slope[t]
    mx_depth = max_snow_depth[t]

    sw_in = swdown_2d[i]
    lw_in = lwdown_2d[i]
    ps = psurf_2d[i]
    vp_air = vp_2d[i]
    wind = wind_2d[i]

    # Aerodynamic resistance: Wind-based log-law
    z0_snow = 0.0005f0
    ln_z_z0 = log((2.0f0 + z0_snow) / z0_snow)
    u_2m = max(wind, 0.1f0) * 0.8375f0  # Scale 10m → 2m
    ra = (ln_z_z0 * ln_z_z0) / (0.16f0 * u_2m)   # s/m, neutral stability
    ra = clamp(ra, 50.0f0, 300.0f0)        # Clip at bounds

    (;
        overstory, canopy_coverage, radiation_attenuation, lai,
        roughness_length, displacement_height, wind_attenuation,
    ) = vegetation_parameters
    # Under tall vegetation the snow is shaded, gets the longwave of the canopy (at air temperature)
    # and the weak wind of the trunk space
    if overstory[t] > 0.5f0
        c = canopy_coverage[t]
        # Sunlight through the gaps in the canopy and through its leaves
        sw_in *= c > 0.0f0 ? 1.0f0 - c + c * exp(-radiation_attenuation[t] * lai[t] / c) : 1.0f0
        lw_in = EMISSIVITY * SIGMA * (t_band + T_FREEZE)^4
        ra = under_canopy_resistance(
            roughness_length[t], displacement_height[t], wind_attenuation[t], max(wind, 0.1f0), z0_snow
        )
    end

    ann_prec = annual_prec_2d[i]
    max_distrib_slope = ifelse(isnan(ann_prec) | (ann_prec <= 0.0f0), 0.4, ann_prec / 5.0f2)

    # --------------------------------------------------------------------------
    # 2. Accumulation & Cold Content Dynamics
    # --------------------------------------------------------------------------
    old_swq_pre = current_swe
    current_swe += p_snow + p_rain_snowpack

    # Adjust effective snowfall temp for daily steps to retain nighttime cold
    DTR_HALF = 4.0f0
    sf_temp = min(t_avg - DTR_HALF, 0.0f0)
    sf_cc = ifelse(p_snow > 0.0f0, VCPICE_WQ * p_snow * sf_temp, 0.0f0)
    current_cc = min(current_cc + sf_cc, 0.0f0)

    # Add rain heat energy
    rain_heat = ifelse(
        (p_rain > 0.0f0) & (current_swe > 0.0f0) & (t_avg > 0.0f0),
        SPECIFIC_HEAT_WATER * p_rain * t_avg,  # rain in mm is kg/m²
        0.0f0
    )
    current_cc = min(current_cc + rain_heat, 0.0f0)

    # --------------------------------------------------------------------------
    # 3. Albedo Evolution
    # --------------------------------------------------------------------------
    is_trace = p_snow > NEW_SNOW_THRESH_MM
    has_swe = current_swe > 0.0f0

    # Counter reset on any meaningful snowfall
    lsnow = ifelse(is_trace, Int32(0), ifelse(has_swe, lsnow + Int32(1), Int32(0)))
    ls_f = Float32(lsnow)

    is_accum = (current_cc < 0.0f0) & (melt_flag == Int32(0))
    alb_a = ifelse(is_accum, ALB_ACCUM_A, ALB_THAW_A)
    alb_b = ifelse(is_accum, ALB_ACCUM_B, ALB_THAW_B)
    alb_age = NEW_SNOW_ALB * fastpow(alb_a, fastpow(ls_f, alb_b))

    # Albedo resets to max ONLY when new snow falls on a cold pack
    pack_is_cold = current_cc < 0.0f0
    is_new = is_trace & pack_is_cold
    alb = ifelse(is_new, NEW_SNOW_ALB, ifelse(has_swe, alb_age, NaN32))

    # --------------------------------------------------------------------------
    # 4. Seasonal Melting State Transition
    # --------------------------------------------------------------------------
    in_melt_season = ifelse(
        latitude[i] >= 0.0f0,
        (day_of_year > Int32(60)) & (day_of_year < Int32(273)),
        (day_of_year < Int32(60)) | (day_of_year > Int32(273))
    )

    MELT_RESET_THRESH_MM = 5.0f0
    CC_MELT_DEADBAND = 0.0f0
    flag_cond1 = (current_cc >= CC_MELT_DEADBAND) & in_melt_season

    # Snow_reset: THAW --> ACCUM only if snowfall AND pack is truly cold
    pack_is_cold_for_reset = current_cc < 0.0f0
    snow_reset = is_trace & (melt_flag == Int32(1)) & pack_is_cold_for_reset

    melt_flag = ifelse(
        has_swe,
        ifelse(snow_reset, Int32(0), ifelse(flag_cond1, Int32(1), melt_flag)),
        Int32(0)
    )

    # --------------------------------------------------------------------------
    # 5. Energy Balance & Melt Generation
    # --------------------------------------------------------------------------
    melt = 0.0f0
    prev_ts = snow_surf_temp[t]
    prev_ts = ifelse(isnan(prev_ts), 0.0f0, prev_ts)

    # Initial guess for the NR solver
    t_s = ifelse((prev_ts >= t_avg - 5.0f0) & (prev_ts <= 0.0f0), prev_ts, min(t_avg, 0.0f0))

    eff_alb = ifelse(isnan(alb), NEW_SNOW_ALB, alb)
    swe_surf_m_nr = min(current_swe / 1.0f3, MAX_SURFACE_SWE_MM / 1.0f3)

    ts_solved, melt_energy_at_zero, sub_mass_mm = snow_surface_temp_nr(t_s, t_avg, sw_in, lw_in, eff_alb, ps, ra, vp_air, swe_surf_m_nr)
    t_s = ifelse(has_swe, ts_solved, NaN32)

    melt_J = ifelse(has_swe & (melt_energy_at_zero > 0.0f0), melt_energy_at_zero * 86400.0f0, 0.0f0)

    # --------------------------------------------------------------------------
    # 5a. Satisfy Cold Content
    # --------------------------------------------------------------------------
    energy_needed_sfc = max(-current_cc, 0.0f0)
    melt_apply_sfc = min(melt_J, energy_needed_sfc)
    melt_J -= melt_apply_sfc
    current_cc = min(current_cc + melt_apply_sfc, 0.0f0)

    energy_needed_pack = max(-current_pcc, 0.0f0)
    melt_apply_pack = min(melt_J, energy_needed_pack)
    melt_J -= melt_apply_pack
    current_pcc = min(current_pcc + melt_apply_pack, 0.0f0)

    # --------------------------------------------------------------------------
    # 5b. Phase Change and Liquid Generation
    # --------------------------------------------------------------------------
    phase_melt = ifelse(has_swe & (melt_energy_at_zero > 0.0f0), melt_J / (LATICE * RHO_W) * 1.0f3, 0.0f0)

    # Clamp phase melt to available solid ice; rain on the pack is liquid, added below
    swe_ice = max(current_swe - p_rain_snowpack - c_surf_water - c_pack_water, 0.0f0)
    phase_melt = min(phase_melt, swe_ice)

    # Refreeze liquid if cold content wasn't fully satisfied (in mm, so no water goes negative)
    refreeze_surf_val, c_surf_water, current_cc = refreeze(c_surf_water, current_cc)
    refreeze_pack_val, c_pack_water, current_pcc = refreeze(c_pack_water, current_pcc)

    # Add new melt and rain to surface liquid storage
    c_surf_water += p_rain_snowpack + phase_melt

    # Melting snow exchanges vapour with its liquid water, cold snow with its ice
    sub_mass_mm = ifelse(has_swe, sub_mass_mm, 0.0f0)
    vapour_liquid = min(ifelse(melt_energy_at_zero > 0.0f0, sub_mass_mm, 0.0f0), c_surf_water)
    c_surf_water -= vapour_liquid

    # --------------------------------------------------------------------------
    # 5c. Pack Drainage
    # --------------------------------------------------------------------------
    # The ice left after melting holds the liquid water, so a melted-out pack drains fully
    ice_left = max(swe_ice - phase_melt, 0.0f0)
    swe_surf_m = min(ice_left / 1.0f3, MAX_SURFACE_SWE_MM / 1.0f3)
    swe_pack_m = max(ice_left / 1.0f3 - MAX_SURFACE_SWE_MM / 1.0f3, 0.0f0)

    max_liq_surf = LIQUID_WATER_CAP * (swe_surf_m * 1.0f3)
    surf_drain = max(c_surf_water - max_liq_surf, 0.0f0)
    c_surf_water -= surf_drain

    # Surface drainage feeds the deep pack
    c_pack_water += surf_drain

    # Pack layer refreeze
    refreeze_pack2_val, c_pack_water, current_pcc = refreeze(c_pack_water, current_pcc)

    # Pack layer outflow (Melt Runoff)
    max_liq_pack = LIQUID_WATER_CAP * (swe_pack_m * 1.0f3)
    pack_drain = max(c_pack_water - max_liq_pack, 0.0f0)
    c_pack_water -= pack_drain

    # Update SWE accounting for sublimation mass loss; refrozen water is ice again
    refrozen = refreeze_surf_val + refreeze_pack_val + refreeze_pack2_val
    ice_remaining = max(swe_ice + refrozen - phase_melt - (sub_mass_mm - vapour_liquid), 0.0f0)
    sub_actual = vapour_liquid + swe_ice + refrozen - phase_melt - ice_remaining
    current_swe = max(ice_remaining + c_surf_water + c_pack_water, 0.0f0)
    melt = pack_drain
    melt_out_val = pack_drain + p_rain_bare

    # --------------------------------------------------------------------------
    # 5d. Thermal Inertia State Updates
    # --------------------------------------------------------------------------
    swe_surf_m = min(current_swe / 1.0f3, MAX_SURFACE_SWE_MM / 1.0f3)
    swe_pack_m = max(current_swe / 1.0f3 - MAX_SURFACE_SWE_MM / 1.0f3, 0.0f0)

    cc_melt_branch = min(prior_cc_orig * 0.01f0, 0.0f0)
    pcc_melt_branch = ifelse(swe_pack_m > 0.0f0, VCPICE_WQ * (swe_pack_m * 1.0f3) * (t_s * 0.5f0), current_pcc)
    pcc_melt_branch = min(pcc_melt_branch, 0.0f0)
    ts_for_cc = t_s
    cc_nomelt_branch = min(VCPICE_WQ * (swe_surf_m * 1.0f3) * ts_for_cc, 0.0f0)
    pcc_nomelt_branch = current_pcc

    is_melting_step = melt > 0.0f0

    DEEP_SWE_MM = 100.0f0
    DTR_HALF_CC = 4.0f0
    sf_temp_night = min(t_avg - DTR_HALF_CC, 0.0f0)
    CC_MIN_T = -0.5f0
    cc_min_thin = VCPICE_WQ * (swe_surf_m * 1.0f3) * CC_MIN_T
    cc_melt_night = min(VCPICE_WQ * (swe_surf_m * 1.0f3) * sf_temp_night, cc_min_thin)

    f_deep = clamp(current_swe / DEEP_SWE_MM, 0.0f0, 1.0f0)
    cc_melt_physical = current_cc
    cc_melt_eff = f_deep * cc_melt_physical + (1.0f0 - f_deep) * cc_melt_night

    current_cc = ifelse(is_melting_step, cc_melt_eff, ifelse(t_s < 0.0f0, cc_nomelt_branch, current_cc))
    current_pcc = ifelse(is_melting_step, pcc_melt_branch, ifelse(t_s < 0.0f0, pcc_nomelt_branch, current_pcc))

    in_off_season = !in_melt_season
    cc_reset_flag = in_off_season & (current_cc < 0.0f0)
    melt_flag = ifelse(
        has_swe,
        ifelse(
            cc_reset_flag,
            Int32(0),
            ifelse(is_melting_step & in_melt_season & !snow_reset, Int32(1), melt_flag)
        ),
        Int32(0)
    )

    # --------------------------------------------------------------------------
    # 6. Physical Dimensions & Trace Pruning
    # --------------------------------------------------------------------------
    above_trace = current_swe >= TRACESNOW_MM
    current_swe = ifelse(above_trace, current_swe, 0.0f0)
    c_surf_water = ifelse(above_trace, c_surf_water, 0.0f0)
    c_pack_water = ifelse(above_trace, c_pack_water, 0.0f0)

    current_cc = ifelse(above_trace, current_cc, 0.0f0)
    current_pcc = ifelse(above_trace, current_pcc, 0.0f0)
    t_s = ifelse(above_trace, t_s, NaN32)

    # Coverage: binary model (options.SPATIAL_SNOW = false)
    new_coverage = ifelse(current_swe > TRACESNOW_MM, 1.0f0, 0.0f0)

    # --------------------------------------------------------------------------
    # 7. Write Result States
    # --------------------------------------------------------------------------
    swe[t] = ifelse(active, current_swe, 0.0f0)
    surf_water[t] = ifelse(active, ifelse(current_swe > 0.0f0, c_surf_water, 0.0f0), 0.0f0)
    pack_water[t] = ifelse(active, ifelse(current_swe > 0.0f0, c_pack_water, 0.0f0), 0.0f0)
    snow_albedo[t] = ifelse(active, ifelse((current_swe > 0.0f0) & !isnan(alb), alb, NaN32), NaN32)

    swe_surf_mm_out = min(current_swe, MAX_SURFACE_SWE_MM)
    t_s_out = ifelse(
        swe_surf_mm_out > 0.0f0,
        current_cc / (VCPICE_WQ * swe_surf_mm_out),
        0.0f0
    )
    t_s_out = min(t_s_out, 0.0f0)

    density = snow_density(old_depth_m, old_swq_pre, p_snow, t_avg, t_s_out)
    current_depth_m = (current_swe / 1.0f3) * (RHO_W / density)
    snow_depth[t] = ifelse(active, ifelse(current_swe > 0.0f0, current_depth_m * 1.0f3, 0.0f0), 0.0f0)
    snow_surf_temp[t] = ifelse(active, ifelse(current_swe > 0.0f0, t_s_out, NaN32), NaN32)
    snow_coverage[t] = ifelse(active, new_coverage, 0.0f0)
    melt_out[t] = ifelse(active, melt, 0.0f0)
    sublimation_out[t] = ifelse(active, sub_actual, 0.0f0)
    soil_influx_out[t] = ifelse(active, melt_out_val, 0.0f0)
    last_snow[t] = ifelse(active, ifelse(current_swe > 0.0f0, lsnow, Int32(0)), Int32(0))
    cold_content[t] = ifelse(active, ifelse(current_swe > 0.0f0, current_cc, 0.0f0), 0.0f0)
    pack_cold_content[t] = ifelse(active, ifelse(current_swe > 0.0f0, current_pcc, 0.0f0), 0.0f0)
    melting_flag[t] = ifelse(active, ifelse(current_swe > 0.0f0, melt_flag, Int32(0)), Int32(0))
    store_snow[t] = ifelse(active, ifelse(current_swe > 0.0f0, st_snow, Int32(0)), Int32(0))
    snow_distrib_slope[t] = ifelse(active, ifelse(current_swe > 0.0f0, dslope, 0.0f0), 0.0f0)
    store_swq[t] = ifelse(active, ifelse(current_swe > 0.0f0, st_swq, 0.0f0), 0.0f0)
    store_coverage[t] = ifelse(active, ifelse(current_swe > 0.0f0, st_cov, 0.0f0), 0.0f0)
    max_snow_depth[t] = ifelse(active, ifelse(current_swe > 0.0f0, mx_depth, 0.0f0), 0.0f0)

    nothing
end

# Wrapper to dispatch the `snow_dynamics_kernel!` across the GPU backend and sync.
function calculate_snow_dynamics!(
        swe_gpu, surf_water_gpu, pack_water_gpu, snow_depth_gpu, snow_albedo_gpu, snow_surf_temp_gpu,
        snow_coverage_gpu, snow_melt_gpu, soil_influx_gpu, sublimation_gpu,
        last_snow_gpu, cold_content_gpu, pack_cc_gpu, melting_flag_gpu,
        store_snow_gpu, snow_distrib_slope_gpu,
        store_swq_gpu, store_coverage_gpu, max_snow_depth_gpu,
        throughfall_4d, tair_3d, swdown_gpu, lwdown_gpu, psurf_gpu, vp_gpu, wind_gpu,
        AreaFract_gpu, cv_gpu, annual_prec_gpu,
        day_of_year::Int32, latitude, tiles::Tiles, vegetation_parameters
    )
    # Dispatch the compute kernel
    kernel! = snow_dynamics_kernel!(get_backend(swe_gpu))
    kernel!(
        swe_gpu, surf_water_gpu, pack_water_gpu, snow_depth_gpu, snow_albedo_gpu, snow_surf_temp_gpu,
        snow_coverage_gpu, snow_melt_gpu, soil_influx_gpu, sublimation_gpu,
        last_snow_gpu, cold_content_gpu, pack_cc_gpu, melting_flag_gpu,
        store_snow_gpu, snow_distrib_slope_gpu,
        store_swq_gpu, store_coverage_gpu, max_snow_depth_gpu,
        throughfall_4d, tair_3d, swdown_gpu, lwdown_gpu, psurf_gpu, vp_gpu, wind_gpu,
        AreaFract_gpu, cv_gpu, annual_prec_gpu,
        day_of_year, latitude, tiles.cell, tiles.band, vegetation_parameters;
        ndrange = size(swe_gpu)
    )
    return nothing
end

"""
Aggregate the per-tile soil influx over vegetation tiles (weighted by the
vegetation fraction) into the per-band melt and infiltration, and broadcast it
back to every vegetation tile of the throughfall.
"""
@kernel inbounds = true function aggregate_soil_influx_kernel!(
        aggregated_melt, infiltration, throughfall,
        @Const(soil_influx), @Const(cv), @Const(band_tiles)
    )
    j = @index(Global, Linear)
    tiles = band_tiles[j]:(band_tiles[j + 1] - 1)

    acc = 0.0f0
    for t in tiles
        influx = soil_influx[t] * cv[t]
        acc += ifelse(isnan(influx), 0.0f0, influx)
    end

    aggregated_melt[j] = acc
    infiltration[j] = acc
    for t in tiles
        throughfall[t] = acc
    end
end

"""Sum the throughfall over all tiles of the cell of each band."""
@kernel inbounds = true function cell_throughfall_kernel!(
        infiltration, @Const(throughfall), @Const(band_cell), @Const(cell_tiles)
    )
    j = @index(Global, Linear)
    i = band_cell[j]

    acc = 0.0f0
    for t in cell_tiles[i]:(cell_tiles[i + 1] - 1)
        acc += throughfall[t]
    end
    infiltration[j] = acc
end

function update_snow!(model)
    (; infiltration) = model.snow_variables
    (; throughfall) = model.canopy_variables
    (; tiles) = model

    if !model.config.enable_snow
        # no snow routine, update infiltration (ppt)
        cell_throughfall_kernel!(get_backend(infiltration))(
            infiltration, throughfall, tiles.band_cell, tiles.cell_tiles;
            ndrange = size(infiltration)
        )
        return nothing
    end

    (;
        snow_water_equivalent, surface_water, snowpack_water,
        depth, albedo, surface_temperature,
        coverage, melt, soil_influx, sublimation, last_snow, cold_content, pack_cold_content,
        melting_flag, store, depth_distribution_slope,
        stored_swe, stored_coverage, max_snow_depth,
        band_air_temperature, aggregated_melt,
    ) = model.snow_variables
    (;
        shortwave_down, longwave_down, surface_pressure,
        vapor_pressure, wind_speed,
    ) = model.forcing_variables
    (; snow_band_area_fraction, annual_precipitation, latitude) = model.grid_parameters
    (; vegetation_fraction, canopy_coverage, radiation_attenuation) = model.vegetation_parameters
    (; snow_storage, water_storage, canopy_sublimation, maximum_water_storage) = model.canopy_variables
    (; aerodynamic_resistance) = model.surface_energy_variables

    doy = Int32(dayofyear(model.clock.time))

    # The snow on the branches first, its drip falls on the snowpack
    canopy_snow_kernel!(get_backend(snow_storage))(
        snow_storage, water_storage, throughfall, canopy_sublimation,
        maximum_water_storage, canopy_coverage, radiation_attenuation,
        aerodynamic_resistance,
        surface_temperature, model.surface_energy_variables.surface_temperature,  # of the snowpack, of the ground
        band_air_temperature, shortwave_down, longwave_down, surface_pressure, vapor_pressure,
        tiles.cell, tiles.band;
        ndrange = size(snow_storage)
    )

    # Snow kernel: partitions throughfall[b,v] per tile internally
    calculate_snow_dynamics!(
        snow_water_equivalent, surface_water, snowpack_water, depth, albedo, surface_temperature,
        coverage, melt, soil_influx, sublimation, last_snow, cold_content, pack_cold_content,
        melting_flag, store, depth_distribution_slope,
        stored_swe, stored_coverage, max_snow_depth,
        throughfall, band_air_temperature,
        shortwave_down, longwave_down, surface_pressure, vapor_pressure, wind_speed,
        snow_band_area_fraction, vegetation_fraction, annual_precipitation,
        doy, latitude, tiles, model.vegetation_parameters
    )

    # Total per-band soil influx: pack drainage + rain on bare ground.
    # Also broadcast back to the per-tile throughfall for downstream soil/runoff modules
    # (they expect throughfall[b,v] = same water input for all veg tiles)
    aggregate_soil_influx_kernel!(get_backend(infiltration))(
        aggregated_melt, infiltration, throughfall,
        soil_influx, vegetation_fraction, tiles.band_tiles;
        ndrange = size(infiltration)
    )
    return nothing
end
