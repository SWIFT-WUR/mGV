struct GridParameters{M <: AbstractVector, B <: AbstractVector}
    # Static, per active cell
    longitude::M
    latitude::M
    elevation::M
    average_temperature::M
    annual_precipitation::M
    # Per active snow band, see `Tiles`
    snow_band_area_fraction::B
    snow_band_elevation::B
    snow_band_precipitation_factor::B
end

@adapt_structure GridParameters

"""Vegetation parameters per tile (see `Tiles`), and per root zone for `root_fraction`."""
struct VegetationParameters{T <: AbstractVector, M <: AbstractMatrix}
    # Static
    root_fraction::M
    vegetation_fraction::T
    tile_fraction::T  # share of the cell: vegetation fraction * area fraction of its snow band
    radiation_limit::T
    minimum_resistance::T
    architectural_resistance::T
    overstory::T  # 1 = tall vegetation (trees), 0 = low
    wind_attenuation::T  # decay of the wind speed down through the canopy [-]
    radiation_attenuation::T  # decay of the radiation through the canopy, per unit of leaf area [-]
    # Active monthly values
    displacement_height::T
    roughness_length::T
    lai::T
    albedo::T
    canopy_coverage::T
end

@adapt_structure VegetationParameters

struct SoilParameters{M <: AbstractVector, T <: AbstractArray}
    # Static soil and baseflow parameters
    hydraulic_conductivity::T
    depth::T
    initial_moisture::T
    maximum_moisture::T
    residual_moisture_fraction::T  # intermediary
    residual_moisture::T
    critical_moisture_fraction::T # intermediary
    critical_moisture::T
    field_capacity_fraction::T # intermediary
    field_capacity::T
    wilting_point_fraction::T # intermediary
    wilting_point::T
    quartz_content::T
    bare_roughness::M
    bulk_density::T
    minimum_bulk_density::T
    particle_density::T
    minimum_particle_density::T
    porosity::T
    campbell_n::T
    nijssen_infilt_b::M
    nijssen_lin_reservoir::M
    nijssen_nonlin_reservoir::M
    moisture_depth_baseflow_transition::M
    column_depth::M
    baseflow_curve_exp::M
end

@adapt_structure SoilParameters

"""
Full 12-month vegetation parameters, of size (ntiles, 12).

Due to storage constraints, storing all months of data on GPU uses too
much VRAM. Instead, copy over the active monthly values at the start of
each month.
"""
mutable struct MonthlyVegetationParameters{T <: AbstractMatrix}
    displacement_height::T
    roughness_length::T
    lai::T
    albedo::T
    canopy_coverage::T
    loaded_month::Int
end

"""Allocate the single-month device buffer matching a (ntiles, 12) field."""
function current_month_buffer(monthly_field::AbstractMatrix)
    return zeros(eltype(monthly_field), size(monthly_field, 1))
end

"""
    load_monthly_parameters!(veg_params, monthly, current_month, water_storage)

Copy `current_month`'s slice of every monthly vegetation parameter into the
single-month buffers held by `veg_params`. Returns immediately when the month
has not changed, so this costs one transfer per simulated month rather than
one per timestep.
"""
function load_monthly_parameters!(
        veg_params::VegetationParameters,
        monthly::MonthlyVegetationParameters,
        current_month::Integer,
        water_storage::AbstractVector,
    )
    current_month == monthly.loaded_month && return nothing
    # Leaf water is per canopy area: keep the water per tile area when the cover changes
    c = veg_params.canopy_coverage
    water_storage .*= c

    copy_month!(veg_params.displacement_height, monthly.displacement_height, current_month)
    copy_month!(veg_params.roughness_length, monthly.roughness_length, current_month)
    copy_month!(veg_params.lai, monthly.lai, current_month)
    copy_month!(veg_params.albedo, monthly.albedo, current_month)
    copy_month!(veg_params.canopy_coverage, monthly.canopy_coverage, current_month)
    water_storage ./= c

    monthly.loaded_month = current_month
    return nothing
end

"""
    copy_month!(dest, src, month)

Copy `src[:, month]` of a (ntiles, 12) host array into the (ntiles) buffer
`dest`. The month is contiguous in `src`, so it is copied directly with one
`copyto!`. This avoids the host temporary of slicing and the device temporary +
kernel of `dest[:] = ...`.
"""
function copy_month!(dest::AbstractVector, src::Matrix, month::Integer)
    n = size(src, 1)
    @assert length(dest) == n
    copyto!(dest, 1, src, (month - 1) * n + 1, n)
    return dest
end

"""Open a static input file: Zarr if `path` ends in ".zarr", NetCDF otherwise."""
open_param_source(path::AbstractString) =
    endswith(path, ".zarr") ? zopen(path) : NCDataset(path)

"""
Read one variable, from the land surface
parameter file or the routing parameter file into memory. For NetCDF, missing
values are replaced by `fallback` (e.g. 0 or NaN). Zarr stores are assumed to
have no missing values.
"""
readfull(ds::NCDataset, name::AbstractString, fallback) = nomissing(Array(ds[name]), fallback)
readfull(ds, name::AbstractString, fallback) = Array(ds[name])

close_param_source(ds::NCDataset) = close(ds)
close_param_source(ds) = nothing

"""
Read the parameters, and find the `Tiles` from the snow band area fraction and the
vegetation fraction. Returns the parameters and the tiles, all on the host.
"""
function read_parameters(config::Cfg, domain::Domain)
    ds_params = open_param_source(config.input.paths.input_param_file)
    # Read a gridded variable, and keep the active cells
    readcells(ds, name, fallback) = to_cells(domain, readfull(ds, name, fallback))

    area_fraction = readcells(ds_params, config.input.names.snow_band_area_fraction, 0.0)
    vegetation_fraction = readcells(ds_params, config.input.names.vegetation_fraction, 0.0)
    tiles = Tiles(area_fraction, vegetation_fraction)
    # Read a gridded variable, and keep the active bands (tiles)
    readbands(ds, name, fallback) = to_bands(tiles, readcells(ds, name, fallback))
    readtiles(ds, name, fallback) = to_tiles(tiles, readcells(ds, name, fallback))

    elevation = readcells(ds_params, config.input.names.elevation, 0.0)
    longitude, latitude = cell_coordinates(domain)
    grid_params = GridParameters(
        convert(typeof(elevation), longitude),
        convert(typeof(elevation), latitude),
        elevation,
        readcells(ds_params, config.input.names.average_temperature, 0.0),
        readcells(ds_params, config.input.names.annual_precipitation, 0.0),
        to_bands(tiles, area_fraction),
        readbands(ds_params, config.input.names.snow_band_elevation, 0.0),
        readbands(ds_params, config.input.names.snow_band_precipitation_factor, 0.0),
    )

    monthly_veg_params = MonthlyVegetationParameters(
        readtiles(ds_params, config.input.names.displacement_height, 0.0),
        readtiles(ds_params, config.input.names.roughness_length, 0.0),
        readtiles(ds_params, config.input.names.lai, 0.0),
        readtiles(ds_params, config.input.names.albedo, 0.0),
        readtiles(ds_params, config.input.names.canopy_coverage, 0.0),
        0,  # no month loaded yet
    )

    tile_vegetation_fraction = to_tiles(tiles, vegetation_fraction)
    veg_params = VegetationParameters(
        readtiles(ds_params, config.input.names.root_fraction, 0.0),
        tile_vegetation_fraction,
        tile_vegetation_fraction .* grid_params.snow_band_area_fraction[tiles.band],
        readtiles(ds_params, config.input.names.radiation_limit, 0.0),
        readtiles(ds_params, config.input.names.minimum_resistance, 0.0),
        readtiles(ds_params, config.input.names.architectural_resistance, 0.0),
        readtiles(ds_params, config.input.names.overstory, 0.0),
        readtiles(ds_params, config.input.names.wind_attenuation, 0.0),
        readtiles(ds_params, config.input.names.radiation_attenuation, 0.0),
        current_month_buffer(monthly_veg_params.displacement_height),
        current_month_buffer(monthly_veg_params.roughness_length),
        current_month_buffer(monthly_veg_params.lai),
        current_month_buffer(monthly_veg_params.albedo),
        current_month_buffer(monthly_veg_params.canopy_coverage),
    )

    bulk_density = readcells(ds_params, config.input.names.bulk_density, 0.0)

    # Quartz content can vary per dataset (e.g., per cell in global, per cell and layer in mekong), so we dynamically check and expand to layers if needed
    quartz_full = readcells(ds_params, config.input.names.quartz_content, 0.0)
    quartz_3d = if ndims(quartz_full) == 1
        repeat(quartz_full, 1, size(bulk_density, 2))
    else
        quartz_full
    end

    soil_params = SoilParameters(
        readcells(ds_params, config.input.names.hydraulic_conductivity, 0.0),
        readcells(ds_params, config.input.names.depth, 0.0),
        readcells(ds_params, config.input.names.initial_moisture, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),  # calculated later
        readcells(ds_params, config.input.names.residual_moisture_fraction, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),
        readcells(ds_params, config.input.names.critical_moisture_fraction, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),
        readcells(ds_params, config.input.names.field_capacity_fraction, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),
        readcells(ds_params, config.input.names.wilting_point_fraction, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),
        quartz_3d,
        readcells(ds_params, config.input.names.bare_roughness, 0.0),
        bulk_density,
        zeros(eltype(bulk_density), size(bulk_density)),  # calculated later
        readcells(ds_params, config.input.names.particle_density, 0.0),
        zeros(eltype(bulk_density), size(bulk_density)),
        zeros(eltype(bulk_density), size(bulk_density)),
        readcells(ds_params, config.input.names.campbell_n, 0.0),
        readcells(ds_params, config.input.names.nijssen_infilt_b, 0.0),
        readcells(ds_params, config.input.names.nijssen_lin_reservoir, 0.0),
        readcells(ds_params, config.input.names.nijssen_nonlin_reservoir, 0.0),
        readcells(ds_params, config.input.names.moisture_depth_baseflow_transition, 0.0),
        readcells(ds_params, config.input.names.column_depth, 0.0),
        readcells(ds_params, config.input.names.baseflow_curve_exp, 0.0)
    )
    close_param_source(ds_params)
    # expt = 3 + 2/lambda with lambda > 0 (Brooks-Corey), so it should be above 3
    all(>(3), soil_params.campbell_n) || error("Soil exponent `$(config.input.names.campbell_n)` must be above 3 in every grid cell and soil layer")
    return grid_params, veg_params, soil_params, monthly_veg_params, tiles
end
