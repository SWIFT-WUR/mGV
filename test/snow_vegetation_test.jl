using Test
using mGV
using KernelAbstractions

# low vegetation (overstory = 0) buried by snow does
# not transpire, its leaves do not evaporate, and the water on its leaves falls through to
# the snowpack. Overstory (forests) stays above the snow and is not affected.

const SNOW_VEGETATION_CFG = joinpath(@__DIR__, "../configs/mekong_config.toml")

"""
Write a copy of the Mekong config next to the original (its paths are relative to it),
with the output in a temporary directory. Returns its path.
"""
function mekong_test_config()
    toml = replace(read(SNOW_VEGETATION_CFG, String), "../output_data/mekong/" => escape_string(mktempdir()))
    path, io = mktemp(dirname(SNOW_VEGETATION_CFG))
    write(io, toml)
    close(io)
    return path
end

@testset "buried_fraction" begin
    bf = mGV.buried_fraction
    # Low vegetation: buried by the snow cover
    @test bf(0.0f0, 0.0f0) == 0
    @test bf(1.0f0, 0.0f0) == 1
    @test bf(0.4f0, 0.0f0) == 0.4f0
    # Overstory: never buried
    @test bf(1.0f0, 1.0f0) == 0
end

@testset "Leaf water storage under snow (kernel)" begin
    # Three tiles in one band, all with the same leaves and precipitation:
    #   1: grass without snow, 2: grass under snow, 3: forest under snow
    c = fill(0.8f0, 3)               # canopy coverage
    mx = fill(0.5f0, 3)              # maximum leaf storage [mm per canopy area]
    w0 = fill(0.3f0, 3)              # leaf storage at the start of the step
    p = [2.0f0]                      # band precipitation [mm]
    band = Int32[1, 1, 1]
    overstory = [0.0f0, 0.0f0, 1.0f0]
    snow = [0.0f0, 1.0f0, 1.0f0]

    function run_storage(e)
        w = copy(w0)
        throughfall = zeros(Float32, 3)
        mGV.water_canopy_storage_kernel!(CPU())(
            throughfall, w, mx, e, p, c, band, overstory, snow,
            zeros(Float32, 3), [5.0f0], true; ndrange = 3  # no snow on the branches at 5 °C
        )
        return throughfall, w
    end

    # Without leaf evaporation: hand-computed values
    throughfall, w = run_storage(zeros(Float32, 3))
    @test w[1] ≈ 0.5                       # storage fills up
    @test throughfall[1] ≈ 1.84            # (2.3 - 0.5) * 0.8 + 2 * 0.2
    @test w[2] == 0                        # buried: storage empties
    @test throughfall[2] ≈ 2.24            # p + w * c = 2 + 0.3 * 0.8
    @test w[3] == w[1]                     # forest: as without snow
    @test throughfall[3] == throughfall[1]

    # Water balance: what falls through, plus the change in storage, plus the leaf
    # evaporation, is the precipitation (storage and evaporation per canopy area).
    # As in the model: buried leaves (tile 2) do not evaporate, and the evaporation does not
    # exceed the water available on the leaves (w + p = 2.3 here; 2.3 dries them out).
    for x in (0.0f0, 0.4f0, 2.3f0)
        e = [x, 0.0f0, x]
        throughfall, w = run_storage(e)
        for t in 1:3
            @test throughfall[t] + c[t] * (w[t] - w0[t] + e[t]) ≈ p[1] atol = 1.0f-5
        end
    end
end

@testset "Snow caught on the branches (kernel)" begin
    # One tile of tall vegetation: canopy coverage 0.8, leaf capacity 0.5 mm per canopy area,
    # so a leaf area index of 0.5 * 0.8 / K_L = 4. Branch snow and throughfall are per tile
    # area, leaf water and evaporation per canopy area.
    c = 0.8f0
    mx = 0.5f0
    w0 = 0.3f0
    function run_catch(; p, tair, held = 0.0f0, e = 0.0f0, overstory = 1.0f0, enable_snow = true)
        throughfall = zeros(Float32, 1)
        leaf_water = [w0]
        evaporation = [e]
        branch_snow = [held]
        mGV.water_canopy_storage_kernel!(CPU())(
            throughfall, leaf_water, [mx], evaporation, [p], [c], Int32[1], [overstory],
            [0.0f0], branch_snow, [tair], enable_snow; ndrange = 1
        )
        return (;
            throughfall = throughfall[1], leaf_water = leaf_water[1],
            evaporation = evaporation[1], branch_snow = branch_snow[1],
        )
    end

    @testset "empty branches catch the snowfall on the canopy" begin
        # At -5 °C the branches hold 0.5 mm per unit of leaf area: 2 mm
        r = run_catch(p = 2.0f0, tair = -5.0f0, e = 0.2f0)
        @test r.branch_snow ≈ 1.6        # all snowfall on the canopy: 2 * 0.8
        @test r.throughfall ≈ 0.4        # the snowfall beside the canopy: 2 * 0.2
        @test r.leaf_water ≈ w0          # no rain
        @test r.evaporation == 0         # leaves carrying snow do not evaporate
    end

    @testset "fuller branches catch a smaller share" begin
        # 1.5 of 2 mm held: a quarter of the snowfall on the canopy is caught, 0.4 mm
        r = run_catch(p = 2.0f0, tair = -5.0f0, held = 1.5f0)
        @test r.branch_snow ≈ 1.9
        @test r.throughfall ≈ 1.6        # 2 - 0.4
    end

    @testset "never more than the room left" begin
        # A quarter of 10 * 0.8 is 2 mm, but only 0.5 mm of room is left
        r = run_catch(p = 10.0f0, tair = -5.0f0, held = 1.5f0)
        @test r.branch_snow ≈ 2.0
        @test r.throughfall ≈ 9.5
    end

    @testset "sticky snow: the capacity rises from -3 °C to -1 °C" begin
        # Heavy snowfall fills the branches to their capacity: 2 mm at 1×, 8 mm at 4×
        @test run_catch(p = 20.0f0, tair = -5.0f0).branch_snow ≈ 2.0    # 1×
        @test run_catch(p = 20.0f0, tair = -2.0f0).branch_snow ≈ 5.0    # 2.5×
        @test run_catch(p = 20.0f0, tair = -0.75f0).branch_snow ≈ 8.0   # 4×
    end

    @testset "thin snow falls off on a day without snowfall" begin
        # Below 1 mm per canopy area (0.8 mm per tile area) the snow falls to the ground
        r = run_catch(p = 0.0f0, tair = -5.0f0, held = 0.5f0, e = 0.2f0)
        @test r.branch_snow == 0
        @test r.throughfall ≈ 0.5
        @test r.evaporation ≈ 0.2        # bare leaves evaporate again
        @test r.leaf_water ≈ 0.1
        # Thicker snow stays
        r = run_catch(p = 0.0f0, tair = -5.0f0, held = 1.0f0, e = 0.2f0)
        @test r.branch_snow ≈ 1.0
        @test r.throughfall == 0
        @test r.evaporation == 0
        # Thin snow stays on a day with snowfall
        @test run_catch(p = 0.5f0, tair = -5.0f0).branch_snow ≈ 0.4
    end

    @testset "no snow on the branches" begin
        # Rain
        @test run_catch(p = 2.0f0, tair = 5.0f0).branch_snow == 0
        # Short vegetation, or the snow model off: the leaves take the precipitation as rain
        for r in (
                run_catch(p = 2.0f0, tair = -5.0f0, overstory = 0.0f0),
                run_catch(p = 2.0f0, tair = -5.0f0, enable_snow = false),
            )
            @test r.branch_snow == 0
            @test r.leaf_water ≈ mx
            @test r.throughfall ≈ 1.84       # (0.3 + 2 - 0.5) * 0.8 + 2 * 0.2
        end
    end

    @testset "water balance" begin
        # Precipitation = throughfall + change in branch snow + (change in leaf water + evaporation) * c
        for p in (0.0f0, 0.5f0, 2.0f0, 10.0f0), tair in (-5.0f0, -0.75f0, 0.0f0, 5.0f0),
                held in (0.0f0, 0.5f0, 1.5f0), e in (0.0f0, 0.2f0)
            r = run_catch(; p, tair, held, e)
            @test r.throughfall + (r.branch_snow - held) + c * (r.leaf_water - w0 + r.evaporation) ≈ p atol = 1.0f-5
        end
    end
end

@testset "Melt and sublimation of the snow on the branches (kernel)" begin
    # One tile of tall vegetation, as above: coverage 0.8, leaf capacity 0.5 mm
    c = 0.8f0
    mx = 0.5f0
    w0 = 0.3f0
    warm = (; tair = 5.0f0, swdown = 400.0f0, lwdown = 320.0f0, vp = 0.8f0)    # melts
    cold = (; tair = -10.0f0, swdown = 50.0f0, lwdown = 200.0f0, vp = 0.1f0)   # dry air: sublimates
    function run_branch_snow(weather; held, snowpack_temperature = NaN32, ground_temperature = weather.tair)
        branch_snow = [held]
        leaf_water = [w0]
        throughfall = zeros(Float32, 1)
        sublimation = [99.0f0]   # must be reset
        mGV.canopy_snow_kernel!(CPU())(
            branch_snow, leaf_water, throughfall, sublimation,
            [mx], [c], [0.5f0], [50.0f0], [snowpack_temperature], [ground_temperature],
            [weather.tair], [weather.swdown], [weather.lwdown], [100.0f0], [weather.vp],
            Int32[1], Int32[1]; ndrange = 1
        )
        return (;
            branch_snow = branch_snow[1], leaf_water = leaf_water[1],
            throughfall = throughfall[1], sublimation = sublimation[1],
        )
    end
    # Branch snow and leaf water before = after + sublimation + drip, per tile area
    balanced(r, held) = isapprox(
        held + c * w0, r.branch_snow + c * r.leaf_water + r.sublimation + r.throughfall; atol = 1.0f-4
    )

    @testset "no branch snow: nothing happens" begin
        r = run_branch_snow(warm; held = 0.0f0)
        @test r.branch_snow == 0
        @test r.leaf_water == w0
        @test r.throughfall == 0
        @test r.sublimation == 0
    end

    @testset "warm: the snow melts into the leaves and drips" begin
        r = run_branch_snow(warm; held = 40.0f0)
        @test 0 < r.branch_snow < 40
        @test r.leaf_water ≈ mx          # the melt fills the leaves...
        @test r.throughfall > 0          # ...and the rest drips
        @test balanced(r, 40.0f0)
        # Little snow melts away completely
        r = run_branch_snow(warm; held = 0.8f0)
        @test r.branch_snow == 0
        @test balanced(r, 0.8f0)
    end

    @testset "cold: the leaf water freezes onto the snow, which sublimates" begin
        r = run_branch_snow(cold; held = 5.0f0)
        @test r.leaf_water == 0
        @test r.throughfall == 0
        @test r.sublimation > 0
        @test balanced(r, 5.0f0)
    end

    @testset "the longwave from below: the snowpack, or else the ground" begin
        on_snowpack = run_branch_snow(warm; held = 40.0f0, snowpack_temperature = -5.0f0, ground_temperature = 10.0f0)
        on_ground = run_branch_snow(warm; held = 40.0f0, ground_temperature = 10.0f0)
        @test on_ground.branch_snow < on_snowpack.branch_snow   # warm ground melts more
    end
end

@testset "Wind under the canopy" begin
    # A 20 m forest: displacement height 0.67 * 20, roughness length 2 m; snow roughness 0.5 mm
    d = mGV.DISPLACEMENT_HEIGHT_RATIO * 20.0f0
    z0 = 2.0f0
    z0_snow = 0.0005f0
    r(n, wind) = mGV.under_canopy_resistance(z0, d, n, wind, z0_snow)

    @test isfinite(r(0.5f0, 2.0f0)) && r(0.5f0, 2.0f0) > 0
    @test r(0.5f0, 4.0f0) ≈ r(0.5f0, 2.0f0) / 2     # inverse to the wind
    @test r(3.0f0, 2.0f0) > r(0.5f0, 2.0f0)         # a denser canopy slows the wind more
    # Slower than the same wind over open snow, with a log profile from 2 m
    @test r(0.5f0, 2.0f0) > log(2.0f0 / z0_snow + 1.0f0)^2 / (0.16f0 * 2.0f0)
end

@testset "Vegetation under snow (Mekong)" begin
    cfg = mekong_test_config()
    model = mGV.Model(cfg; backend = "cpu")
    try
        # Realistic soil moisture and leaf water
        for _ in 1:10
            mGV.update!(model)
        end

        veg = Array(model.tiles.veg)
        nveg = model.tiles.nveg
        overstory = Array(model.vegetation_parameters.overstory)

        @testset "overstory read from the parameter file" begin
            @test length(overstory) == mGV.ntiles(model.tiles)
            @test eltype(overstory) == eltype(model.vegetation_parameters.minimum_resistance)
            # In the Mekong file, the forest classes 1-5 are overstory
            @test all(overstory[veg .<= 5] .== 1)
            @test all(overstory[veg .> 5] .== 0)
        end

        cv = model.canopy_variables
        snow_cover = model.snow_variables.coverage
        cv.water_storage .= 0.5f0 .* cv.maximum_water_storage  # wet leaves
        w0 = copy(cv.water_storage)

        # Run the vegetation updates of one step with a given snow cover. update!
        # would recompute the snow cover (and Mekong has no snow), so call them directly.
        function vegetation_fluxes(cover)
            snow_cover .= cover
            cv.water_storage .= w0
            mGV.update_canopy_evaporation!(model)
            mGV.update_transpiration!(model)
            mGV.update_water_canopy_storage!(model)
            return (
                evaporation = Array(cv.canopy_evaporation),
                transpiration = Array(cv.transpiration),
                layers = Array(cv.transpiration_layers),
                storage = Array(cv.water_storage),
                throughfall = Array(cv.throughfall),
            )
        end

        free = vegetation_fluxes(0.0f0)
        buried = vegetation_fluxes(1.0f0)

        low = (overstory .== 0) .& (veg .< nveg)
        high = overstory .== 1
        bare = veg .== nveg

        @testset "the test is meaningful" begin
            @test any(free.transpiration[low] .> 0)
            @test any(free.evaporation[low] .> 0)
            @test any(high)
        end

        @testset "low vegetation under snow" begin
            @test all(buried.transpiration[low] .== 0)
            @test all(buried.layers[low, :] .== 0)
            @test all(buried.evaporation[low] .== 0)
            @test all(buried.storage[low] .== 0)
            # All precipitation and the water on the leaves fall through
            c = Array(model.vegetation_parameters.canopy_coverage)
            p = Array(model.snow_variables.band_precipitation)[Array(model.tiles.band)]
            @test buried.throughfall[low] ≈ p[low] .+ w0[low] .* c[low]
        end

        @testset "overstory under snow is not affected" begin
            for name in keys(free)
                @test getfield(buried, name)[high, :] == getfield(free, name)[high, :]
            end
        end

        @testset "bare soil" begin
            @test all(buried.transpiration[bare] .== 0)
            @test all(buried.evaporation[bare] .== 0)
        end

        @testset "a full step with snow stays finite" begin
            # A consistent snow state: Mekong has no snow, so the snow albedo and surface
            # temperature are NaN, and with a snow cover of 1 they would enter the
            # snow-blended net radiation and soil evaporation
            snow_cover .= 1.0f0
            model.snow_variables.albedo .= 0.8f0
            model.snow_variables.surface_temperature .= -1.0f0
            mGV.update!(model)
            @test all(isfinite, model.soil_variables.moisture)
            @test all(isfinite, model.surface_energy_variables.total_evapotranspiration)
            @test all(isfinite, model.surface_energy_variables.surface_temperature)
            @test all(isfinite, model.snow_variables.snow_water_equivalent)
        end
    finally
        mGV.finalize!(model)
        rm(cfg)
    end
end

@testset "Soil evaporation under snow (kernel)" begin
    # One cell, one band, three tiles with the same soil and vegetation.
    # The top layer is saturated, so the ARNO beta drops out and esoil = pe.
    sm = fill(30.0f0, 1, 3)    # top-layer moisture = max -> saturated
    sm_max = fill(30.0f0, 1, 3)
    resid = fill(2.0f0, 1, 3)
    b_infilt = [0.3f0]
    pe = fill(2.0f0, 3)        # potential evaporation per tile [mm]
    cv = fill(1.0f0 / 3, 3)    # vegetation fraction per tile
    c = fill(0.25f0, 3)       # canopy coverage
    area = [1.0f0]               # band area fraction
    band = Int32[1, 1, 1]
    cell_tiles = Int32[1, 4]        # cell 1 owns tiles 1:3

    function run(snow)
        out = zeros(Float32, 1)
        mGV.soil_evaporation_kernel!(CPU())(
            out, sm, sm_max, resid, pe, b_infilt, cv, c, area, snow,
            cell_tiles, band; ndrange = 1
        )
        return out[1]
    end

    per_tile = 2.0f0 * (1 - 0.25f0) * (1.0f0 / 3)   # pe * (1 - c) * cv * area = 0.5

    @test run(zeros(Float32, 3)) ≈ 3 * per_tile     # no snow anywhere
    @test run(Float32[0, 1, 0]) ≈ 2 * per_tile      # only the buried tile drops out
    @test run(ones(Float32, 3)) == 0                # all buried: no soil evaporation
end
