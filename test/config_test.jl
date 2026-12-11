using Test

using mGV
using TOML

"""
Load a copy of the Mekong config, written to a temporary directory, with the top-level
settings or sections in `kwargs` replaced.
"""
function load_test_config(; kwargs...)
    configs_dir = joinpath(@__DIR__, "../configs")
    cfg = TOML.parsefile(joinpath(configs_dir, "mekong_config.toml"))
    for (key, path) in cfg["input"]["paths"]
        cfg["input"]["paths"][key] = abspath(joinpath(configs_dir, path))
    end
    dir = mktempdir()
    cfg["output"]["dir"] = dir
    for (key, value) in kwargs
        cfg[string(key)] = value
    end
    config_file = joinpath(dir, "config.toml")
    open(io -> TOML.print(io, cfg), config_file, "w")
    return mGV.Config.load_config(config_file)
end

@testset "Physical settings are checked when loading the config" begin
    for value in (0.0, -4000.0, Inf)
        @test_throws r"canopy_closure must be a finite number > 0" load_test_config(
            physics = Dict("canopy_closure" => value)
        )
    end
    for value in (0.0, -1.0e15, Inf)
        @test_throws r"fillvalue_threshold must be a finite number > 0" load_test_config(
            fillvalue_threshold = value
        )
    end
    @test_logs (:warn, r"canopy_closure = 4.0 Pa is outside the usual range") load_test_config(
        physics = Dict("canopy_closure" => 4.0)
    )
    @test_logs load_test_config(physics = Dict("canopy_closure" => 4000.0))

    for value in (-0.1, 1.5, NaN)
        @test_throws r"canopy_vpd_min_factor must be a number from 0 to 1" load_test_config(
            physics = Dict("canopy_vpd_min_factor" => value)
        )
    end
    for value in (0.7, 1.0)
        @test_logs (:warn, r"canopy_vpd_min_factor = .* is outside the usual range") load_test_config(
            physics = Dict("canopy_vpd_min_factor" => value)
        )
    end
    for value in (0.0, 0.1, 0.3)
        cfg = @test_logs load_test_config(physics = Dict("canopy_vpd_min_factor" => value))
        @test cfg.physics.canopy_vpd_min_factor == Float32(value)
    end
end
