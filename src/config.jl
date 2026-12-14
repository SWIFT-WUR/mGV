module Config

export load_config

using Configurations
using TOML

import ..output_variables
using ..Constants: CANOPY_CLOSURE, CANOPY_VPD_MIN_FACTOR


@option "paths" struct InputPaths
    input_param_file::String
    routing_param_file::String
    # One file or store with all forcing variables; the per-variable entries below
    # default to it, and override it when given.
    forcing_file::Union{Nothing, String} = nothing
    precipitation_file::String
    air_temperature_file::String
    wind_speed_file::String
    vapor_pressure_file::String
    shortwave_down_file::String
    longwave_down_file::String
    surface_pressure_file::String
end

@option "names" struct InputNames
    # Grid Parameters
    latitude::String = "lat"
    longitude::String = "lon"
    time::String = "time"
    run_cell::String = "run_cell"
    elevation::String = "elev"
    average_temperature::String = "avg_T"
    annual_precipitation::String = "annual_prec"
    snow_band_area_fraction::String = "AreaFract"
    snow_band_elevation::String = "elevation"
    snow_band_precipitation_factor::String = "Pfactor"

    # Vegetation
    #  (static)
    root_fraction::String = "root_fract"
    vegetation_fraction::String = "Cv"
    radiation_limit::String = "RGL"
    minimum_resistance::String = "rmin"
    architectural_resistance::String = "rarc"
    overstory::String = "overstory"
    wind_attenuation::String = "wind_atten"
    radiation_attenuation::String = "rad_atten"
    #  (active monthly vals)
    displacement_height::String = "displacement"
    roughness_length::String = "veg_rough"
    lai::String = "LAI"
    albedo::String = "albedo"
    canopy_coverage::String = "fcanopy"

    # Soil
    hydraulic_conductivity::String = "Ksat"
    depth::String = "depth"
    initial_moisture::String = "init_moist"
    maximum_moisture::String = "max_moist"
    residual_moisture_fraction::String = "resid_moist"
    critical_moisture_fraction::String = "Wcr_FRACT"
    field_capacity_fraction::String = "Wfc_FRACT"
    wilting_point_fraction::String = "Wpwp_FRACT"
    quartz_content::String = "quartz"
    bare_roughness::String = "rough"
    bulk_density::String = "bulk_density"
    particle_density::String = "soil_density"
    campbell_n::String = "expt"
    nijssen_infilt_b::String = "infilt"
    nijssen_lin_reservoir::String = "Ds"
    nijssen_nonlin_reservoir::String = "Dsmax"
    moisture_depth_baseflow_transition::String = "Ws"
    column_depth::String = "dp"
    baseflow_curve_exp::String = "c"

    # Forcing
    precipitation::String = "prec"
    air_temperature::String = "tair"
    wind_speed::String = "wind"
    vapor_pressure::String = "vp"
    shortwave_down::String = "swdown"
    longwave_down::String = "lwdown"
    surface_pressure::String = "psurf"
end

@option "input" struct InputCfg
    paths::InputPaths
    names::InputNames
end

@option "output" struct OutputCfg
    format::String = "zarr"
    dir::String
    file_prefix::String
    variables::Union{Nothing, Vector{String}} = nothing  # variables to write; nothing = all, [] = none
end

@option "API" struct APISection
    variables::Vector{String} = []
    # Set to `true` to exclude subsurface runoff (baseflow) from the total runoff
    #  that feeds the river routing. The subsurface runoff is then expected to be
    #  routed by an external groundwater model (e.g. MODFLOW) coupled via BMI.
    external_groundwater_routing::Bool = false
end

@option "physics" struct PhysicsCfg
    # Vapour pressure deficit at which the stomata close [Pa]
    canopy_closure::Float32 = CANOPY_CLOSURE
    # Smallest dry air factor: the stomata never close further [-]
    canopy_vpd_min_factor::Float32 = CANOPY_VPD_MIN_FACTOR
end

@option "config" struct Cfg
    enable_routing::Bool = true
    lat_var::String = "lat"
    lon_var::String = "lon"
    enable_snow::Bool = true
    fillvalue_threshold::Float32 = 1.0f15
    start_year::Int
    end_year::Int
    timestep::Int = 86400  # seconds
    input::InputCfg
    output::OutputCfg
    API::APISection = APISection()
    physics::PhysicsCfg = PhysicsCfg()
end

"""
Check that `path` is a Zarr store: a `.zarr` directory with Zarr metadata at its
root (`.zgroup` or `.zarray` for Zarr v2, `zarr.json` for v3).
"""
function validate_zarr_store(path)
    isdir(path) && endswith(path, ".zarr") || return false
    return any(isfile(joinpath(path, name)) for name in (".zgroup", ".zarray", "zarr.json"))
end

const FORCING_FILE_KEYS = [
    "precipitation_file",
    "air_temperature_file",
    "wind_speed_file",
    "vapor_pressure_file",
    "shortwave_down_file",
    "longwave_down_file",
    "surface_pressure_file",
]

"""
Use `forcing_file` for every forcing variable without its own file entry.
"""
function fill_forcing_paths!(paths)
    for key in FORCING_FILE_KEYS
        haskey(paths, key) && continue
        haskey(paths, "forcing_file") ||
            error("No input path for '$key': set it, or set 'forcing_file' for all forcing variables")
        paths[key] = paths["forcing_file"]
    end
    return paths
end

"""Validate the path of a file relative to the given directory."""
function validate_path(file, dir, years)
    file = abspath(joinpath(dir, file))
    for year_file in unique(replace(file, "{year}" => string(year)) for year in years)
        if !isfile(year_file) && !validate_zarr_store(year_file)
            error("Cannot find file or Zarr store '$year_file'")
        end
    end
    return file
end


function load_config(config_file)
    cfg_dict = TOML.parsefile(config_file)

    # Make all input paths absolute, make relative path abs to config.
    # The routing parameter file is only needed when routing is enabled, so do
    # not demand it otherwise -- a run with `enable_routing = false` should not
    # require a file it never opens.
    routing_enabled = get(cfg_dict, "enable_routing", true)
    years = cfg_dict["start_year"]:cfg_dict["end_year"]
    fill_forcing_paths!(cfg_dict["input"]["paths"])
    for (key, path) in cfg_dict["input"]["paths"]
        if key == "routing_param_file" && !routing_enabled
            continue
        end
        cfg_dict["input"]["paths"][key] = validate_path(path, dirname(config_file), years)
    end

    # Make output dir path absolute, relative to the config file location
    if !isabspath(cfg_dict["output"]["dir"])
        cfg_dict["output"]["dir"] =
            abspath(joinpath(dirname(config_file), cfg_dict["output"]["dir"]))
    end
    if !isdir(cfg_dict["output"]["dir"])
        error("Output directory '$(cfg_dict["output"]["dir"])' does not exist")
    end

    cfg = from_dict(Cfg, cfg_dict)
    validate_output_variables(cfg)
    validate_physics(cfg)
    return cfg
end

"""Throw an error unless the setting `name` is a finite number above zero."""
function check_positive(name, value)
    isfinite(value) && value > 0 || error("$name must be a finite number > 0, got $value")
    return nothing
end

"""Throw an error unless the setting `name` is a number from `low` to `high`."""
function check_range(name, value, low, high)
    low <= value <= high || error("$name must be a number from $low to $high, got $value")
    return nothing
end

# Range of `[physics].canopy_closure` [Pa] outside which a value is likely a mistake. Below
# 1000 Pa the stomata would close in the dryness of an ordinary day; a value in kPa ends up
# here. Above 12300 Pa, the saturation vapour pressure at 50 °C, where the temperature factor
# stops transpiration, the air can never be dry enough to close the stomata.
const CANOPY_CLOSURE_RANGE = (1000.0f0, 12300.0f0)

# Range of `[physics].canopy_vpd_min_factor` [-] outside which a value is likely a mistake.
# Measured stomatal conductance falls to about a third at a vapour pressure deficit of 3 kPa
# (Oren et al., 1999), common in dry regions, so a higher floor would block that stress; 0.3
# is a rounded bound, not a value taken from the literature.
const CANOPY_VPD_MIN_FACTOR_RANGE = (0.0f0, 0.3f0)

"""
Check the physical settings before the run starts: throw an error for values the model
cannot use, and warn about values that are valid but likely a mistake.
"""
function validate_physics(cfg::Cfg)
    check_positive("fillvalue_threshold", cfg.fillvalue_threshold)

    (; canopy_closure, canopy_vpd_min_factor) = cfg.physics
    check_positive("[physics].canopy_closure", canopy_closure)
    low, high = CANOPY_CLOSURE_RANGE
    low <= canopy_closure <= high || @warn "[physics].canopy_closure = $canopy_closure Pa is " *
        "outside the usual range $low to $high Pa; check that it is in Pa"

    # The dry air factor lies between 0 (stomata fully closed; the canopy resistance is then
    # capped at CANOPY_RSMAX) and 1 (fully open): below 0 the resistance would turn negative,
    # above 1 dry air would open the stomata further
    check_range("[physics].canopy_vpd_min_factor", canopy_vpd_min_factor, 0, 1)
    low, high = CANOPY_VPD_MIN_FACTOR_RANGE
    low <= canopy_vpd_min_factor <= high || @warn "[physics].canopy_vpd_min_factor = " *
        "$canopy_vpd_min_factor is outside the usual range $low to $high"
    return nothing
end

"""
Check the names in `[output].variables`: throw an error for unknown names, and warn about
variables that will not be written because the module they need is disabled.
"""
function validate_output_variables(cfg::Cfg)
    requested = cfg.output.variables
    isnothing(requested) && return nothing

    output_names(; kwargs...) = [meta.output_name for meta in values(output_variables(; kwargs...))]
    all_names = output_names()
    for name in requested
        name in all_names || error(
            "Unknown output variable '$name' in [output].variables. Valid names: " *
                join(all_names, ", ")
        )
    end

    for setting in (:enable_snow, :enable_routing)
        getfield(cfg, setting) && continue
        skipped = filter(!in(output_names(; setting => false)), requested)
        isempty(skipped) || @warn "Not writing $(join(skipped, ", ")), because $setting = false"
    end
    return nothing
end


end
