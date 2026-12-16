"""Surface energy variables per cell (`M`), and per tile (`T`, see `Tiles`)."""
struct SurfaceEnergyVariables{M <: AbstractVector, T <: AbstractVector}
    # State
    surface_temperature::M       # area-mean of `tile_surface_temperature`, for BMI only [°C]
    tile_surface_temperature::T  # of the ground surface of the tile, from its energy balance without snow [°C]

    # Fluxes
    net_radiation::T
    potential_evaporation::T
    soil_potential_evaporation::T
    total_evapotranspiration::M
    ground_heat_flux::M          # area-mean of `tile_ground_heat_flux`, for output and BMI [W/m²]
    tile_ground_heat_flux::T     # into the ground of the tile: conduction plus storage in layer 1 [W/m²]

    # Derived/intermediate
    aerodynamic_resistance::T         # between the vegetation (the soil on the bare tile) and the air: potential evaporation, transpiration, snow on the branches [s/m]
    ground_aerodynamic_resistance::T  # between the ground and the air: its sensible heat and the soil evaporation [s/m]

    # Errors
    energy_error::M
    water_error::M
end

@adapt_structure SurfaceEnergyVariables

function SurfaceEnergyVariables(grid_dims, tile_dims)
    return SurfaceEnergyVariables(
        zeros(Float32, grid_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, tile_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims)
    )
end

"""Canopy variables per tile (see `Tiles`)."""
struct CanopyVariables{T <: AbstractVector, M <: AbstractMatrix}
    # State
    water_storage::T
    snow_storage::T  # snow on the branches of tall vegetation, per tile area

    # Fluxes
    throughfall::T
    canopy_evaporation::T
    canopy_sublimation::T  # of the snow on the branches, per tile area
    transpiration::T
    transpiration_layers::M  # (ntiles, 2): the top two soil layers, the bottom one has no roots

    # Derived/intermediate
    maximum_water_storage::T
    wet_fraction::T
end

@adapt_structure CanopyVariables

function CanopyVariables(dims)
    return CanopyVariables(
        zeros(Float32, dims),
        zeros(Float32, dims),
        zeros(Float32, dims),
        zeros(Float32, dims),
        zeros(Float32, dims),
        zeros(Float32, dims),
        zeros(Float32, (dims..., 2)),
        zeros(Float32, dims),
        zeros(Float32, dims)
    )
end


struct SoilVariables{M <: AbstractVector, T <: AbstractArray}
    # State, per cell; `moisture`, `temperature` and the fluxes are sums over the tiles, weighted by `tile_fraction`
    moisture::T
    temperature::T
    ice_fraction::T

    # Fluxes
    evaporation::M
    infiltration::M
    surface_runoff::M
    subsurface_runoff::M
    total_runoff::M
    interlayer_drainage::T

    # Derived/intermediate
    thermal_conductivity::T

    # The soil column of each tile, per tile area
    tile_moisture::T
    tile_temperature::T           # of the three soil layers [°C]
    tile_node_temperature::T      # (ntiles, 2): ground surface and bottom of layer 1 [°C]
    tile_ice::T                   # frozen part of `tile_moisture` [mm]; zero without frozen soil
    tile_thermal_conductivity::T  # [W/(m K)]
    tile_heat_capacity::T         # volumetric [J/(m³ K)]
    tile_evaporation::M
    tile_infiltration::M
    tile_surface_runoff::M
    tile_subsurface_runoff::M
    tile_interlayer_drainage::T
end

@adapt_structure SoilVariables

function SoilVariables(grid_dims, soil_dims, ntiles)
    return SoilVariables(
        zeros(Float32, soil_dims),
        zeros(Float32, soil_dims),
        zeros(Float32, soil_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, grid_dims),
        zeros(Float32, (grid_dims[1], soil_dims[2] - 1)),
        zeros(Float32, soil_dims),
        zeros(Float32, (ntiles, soil_dims[2])),
        zeros(Float32, (ntiles, soil_dims[2])),
        zeros(Float32, (ntiles, 2)),
        zeros(Float32, (ntiles, soil_dims[2])),
        zeros(Float32, (ntiles, soil_dims[2])),
        zeros(Float32, (ntiles, soil_dims[2])),
        zeros(Float32, ntiles),
        zeros(Float32, ntiles),
        zeros(Float32, ntiles),
        zeros(Float32, ntiles),
        zeros(Float32, (ntiles, soil_dims[2] - 1))
    )
end

using .Constants: SVP_A, SVP_B, SVP_C, PA_PER_KPA, G_COEFF, LAT_VAP, LAT_SUB, LAT_VAP_SLOPE, SVP_ICE_B, SVP_ICE_C

"""
    calculate_svp(air_temperature)

Compute the saturation vapor pressure (kPa?) based on the air
temperature (°C).
"""
function calculate_svp(air_temperature)
    # 1. Tetens Equation (standard over water)
    svp = SVP_A * exp((SVP_B * air_temperature) / (SVP_C + air_temperature))

    # 2. Sub-zero correction (Murray 1967 / standard VIC logic)
    # Lower saturation vapor pressure over ice compared to water
    if air_temperature < 0.0f0
        svp = svp * (1.0f0 + 0.00972f0 * air_temperature + 0.000042f0 * air_temperature^2)
    end
    return svp
end

"""
    calculate_vpd(air_temperature, vapor_pressure)

Compute the vapor pressure deficit (Pa?) based on the air temperature (°C)
and actual vapor pressure (kPa?).
"""
function calculate_vpd(air_temperature, vapor_pressure)
    return max(
        calculate_svp(air_temperature) - vapor_pressure,
        0.0f0
    ) * PA_PER_KPA # [Pa]
end

"""
Compute the slope of the saturation vapor pressure curve.

Note: input temperature should be in degC
"""
function calculate_svp_slope(air_temperature)
    # Re-calculate SVP part locally (scalar)
    svp_part = SVP_A * exp((SVP_B * air_temperature) / (SVP_C + air_temperature))

    # Calculate Slope
    slope_kpa = (SVP_B * SVP_C * svp_part) / ((SVP_C + air_temperature)^2)

    svp_slope = slope_kpa * PA_PER_KPA # [Pa/°C]
    return svp_slope
end

"""
Psychrometric constant `gamma` [Pa/°C]: how much the vapour pressure of the air rises for each °C that
evaporation cools it. From the air pressure at the surface [kPa] and the latent heat of vaporisation
[J/kg]; `G_COEFF` is the specific heat of air divided by 0.622, the molecular weight of water over that of air.
"""
function calculate_gamma(surface_pressure, latent_heat)
    return G_COEFF * surface_pressure * PA_PER_KPA / latent_heat
end

"""
Compute the latent heat of vaporization (J/kg)

Note: input temperature should be in degC
"""
function calculate_latent_heat(air_temperature)
    return LAT_VAP - LAT_VAP_SLOPE * air_temperature # [K/kg]
end
