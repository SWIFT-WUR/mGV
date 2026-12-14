using Test
using Random
using Dates
using mGV

# Tests of the snow model (`update_snow!` in src/snow.jl)

"Energy released when 1 mm of water freezes [J/m²]."
const FREEZING_ENERGY_PER_MM = mGV.LATICE * mGV.RHO_W / 1.0f3

"Cold content [J/m²] of `swe` mm of snow at `temperature` °C."
cold_content_of(swe, temperature) = mGV.VCPICE_WQ * swe * temperature

"""
A model of `n` snowpacks, each in its own cell and elevation band, with only the parts
that `update_snow!` uses. Each value is one number for all snowpacks, or a list with one
value per snowpack.

`melting` is the model's melting flag: 0 for a snowpack still building up in winter, 1 for
one that has started to melt. The model gives a melting snowpack the lower albedo of
thawed snow, so a cold winter snowpack must have `melting = 0` (the default).
"""
function new_snowpacks(
        n = 1; swe = 0, surface_water = 0, pack_water = 0,
        cold_content = 0, pack_cold_content = 0, snow_cover = 1,
        depth = swe, albedo = 0.7, surface_temperature = 0, days_since_snowfall = 5,
        melting = 0, latitude = 35, annual_precipitation = 800,
    )
    numbers(value) = value isa AbstractVector ? Float32.(value) : fill(Float32(value), n)
    integers(value) = value isa AbstractVector ? Int32.(value) : fill(Int32(value), n)
    zero_numbers() = zeros(Float32, n)

    tiles = mGV.Tiles(ones(n, 1), ones(n, 1))  # one band and one vegetation tile per cell
    snow = mGV.SnowVariables(n, n)
    snow.snow_water_equivalent .= numbers(swe)
    snow.surface_water .= numbers(surface_water)
    snow.snowpack_water .= numbers(pack_water)
    snow.depth .= numbers(depth)  # [mm]
    snow.albedo .= numbers(albedo)
    snow.surface_temperature .= numbers(surface_temperature)
    snow.coverage .= numbers(snow_cover)
    snow.last_snow .= integers(days_since_snowfall)
    snow.cold_content .= numbers(cold_content)
    snow.pack_cold_content .= numbers(pack_cold_content)
    snow.melting_flag .= integers(melting)

    return (;
        config = (; enable_snow = true),
        clock = (; time = DateTime(2001, 1, 1)),
        tiles,
        snow_variables = snow,
        # No trees: nothing is held on a canopy and nothing shades the snow
        canopy_variables = (;
            throughfall = zero_numbers(), snow_storage = zero_numbers(), water_storage = zero_numbers(),
            canopy_sublimation = zero_numbers(), maximum_water_storage = zero_numbers(),
        ),
        surface_energy_variables = (; aerodynamic_resistance = zero_numbers(), surface_temperature = zero_numbers()),
        forcing_variables = mGV.ForcingVariables(
            precipitation = zero_numbers(), air_temperature = zero_numbers(),
            wind_speed = zero_numbers(), vapor_pressure = zero_numbers(),
            shortwave_down = zero_numbers(), longwave_down = zero_numbers(),
            surface_pressure = zero_numbers(),
        ),
        grid_parameters = (;
            snow_band_area_fraction = numbers(1),
            annual_precipitation = numbers(annual_precipitation),  # [mm]
            latitude = numbers(latitude),
        ),
        vegetation_parameters = (;
            vegetation_fraction = numbers(1), canopy_coverage = zero_numbers(), overstory = zero_numbers(),
            radiation_attenuation = zero_numbers(), lai = zero_numbers(), roughness_length = zero_numbers(),
            displacement_height = zero_numbers(), wind_attenuation = zero_numbers(),
        ),
    )
end

"""
Run the snow model for one day on the snowpacks of `model`, and return their state. Each
weather value is one number for all snowpacks, or a list with one value per snowpack.
"""
function simulate_day!(
        model; precipitation = 0, air_temperature = 0,
        sunlight = 250, sky_radiation = 300, air_pressure = 85, vapor_pressure = 0.6,
        wind_speed = 2, day_of_year = 120,
    )
    weather = model.forcing_variables
    model.canopy_variables.throughfall .= precipitation
    model.snow_variables.band_air_temperature .= air_temperature
    weather.shortwave_down .= sunlight
    weather.longwave_down .= sky_radiation
    weather.surface_pressure .= air_pressure
    weather.vapor_pressure .= vapor_pressure
    weather.wind_speed .= wind_speed
    model = merge(model, (; clock = (; time = DateTime(2001) + Day(day_of_year - 1))))

    mGV.update_snow!(model)
    return model.snow_variables
end

"The first snowpack, as single numbers instead of lists."
function first_snowpack(snow)
    names = fieldnames(typeof(snow))
    return NamedTuple{names}(first(getfield(snow, name)) for name in names)
end

@testset "Refreezing liquid water" begin
    # `refreeze(water, cold_content)` freezes liquid water (mm) with the cold content of its
    # snow layer (J/m², negative) and returns the water frozen, the water left and the cold
    # content left. Instead of exact answers for a few inputs, the rules of refreezing are
    # checked on many inputs: random amounts of water and cold, and the edge cases.
    random = Xoshiro(139)
    cases = [
        (20 * rand(random, Float32), -20 * rand(random, Float32) * FREEZING_ENERGY_PER_MM)
            for _ in 1:100_000
    ]
    append!(
        cases, [
            (0.0f0, -5 * FREEZING_ENERGY_PER_MM),  # no water
            (3.0f0, 0.0f0),                        # no cold: snow at 0 °C
            (0.0f0, 0.0f0),                        # neither
            (2.0f0, -2 * FREEZING_ENERGY_PER_MM),  # exactly enough cold for the water
        ]
    )

    # Rounding allowed in the two balances. Each Float32 operation rounds its result by at
    # most half a rounding step, `eps(Float32) / 2` times its size, so `operations` steps
    # on amounts no larger than `size` can be off by at most `operations / 2` such steps.
    # The final subtraction of the two sides of a balance is not counted: two Float32
    # numbers within a factor 2 of each other subtract exactly (Sterbenz's lemma), and
    # the two sides are nearly equal.
    rounding_limit(operations, size) = operations / 2 * eps(Float32) * size
    # Water: `water - frozen` in `refreeze` and `frozen + water_left` here, on amounts no
    # larger than the water
    WATER_OPERATIONS = 2
    # Energy, in mm of water: in `refreeze`, `-cc / J_PER_MM`, `frozen * J_PER_MM` and
    # `cc + frozen * J_PER_MM`; here, `cold_left - cold_content` and `/ FREEZING_ENERGY_PER_MM`.
    # The amounts are no larger than the water the cold could freeze
    ENERGY_OPERATIONS = 5

    # The number of cases that break each rule
    broken = Dict{String, Int}()
    for (water, cold_content) in cases
        frozen, water_left, cold_left = mGV.refreeze(water, cold_content)
        freezable = -cold_content / FREEZING_ENERGY_PER_MM  # water the cold could freeze [mm]
        rules = (
            "no negative water" => frozen >= 0 && water_left >= 0,
            "snow not above 0 °C" => cold_left <= 0,
            # frozen + left = water before
            "water is kept" => abs(frozen + water_left - water) <=
                rounding_limit(WATER_OPERATIONS, water),
            # freezing releases heat: the snow warms by exactly the energy of the water frozen
            "energy is kept" => abs((cold_left - cold_content) / FREEZING_ENERGY_PER_MM - frozen) <=
                rounding_limit(ENERGY_OPERATIONS, freezable),
            # freezing stops only when the water or the cold runs out
            "stops only when water or cold runs out" => water_left == 0 || cold_left == 0,
        )
        for (rule, holds) in rules
            holds || (broken[rule] = get(broken, rule, 0) + 1)
        end
    end
    @test broken == Dict{String, Int}()
end

"""
Weather of real days of the Indus example (forcing of 1979), one per test case: the
typical (median) day among those that fit the case, in cells with a mean January
temperature below -5 °C. Rounded for readability.
"""
const INDUS_WEATHER = (;
    rain_on_snow = (;
        # 1979-05-01, cell at 35.12 °N 69.96 °E; 10645 cell-days fit
        precipitation = 14.2, air_temperature = 1.6,
        sunlight = 345, sky_radiation = 256, air_pressure = 66.8,
        vapor_pressure = 0.62, wind_speed = 1.5, day_of_year = 121,
        latitude = 35.12, annual_precipitation = 734,
    ),
    cold_day = (;
        # 1979-02-11, cell at 34.79 °N 75.79 °E; 640806 cell-days fit
        precipitation = 0.0, air_temperature = -16.3,
        sunlight = 178, sky_radiation = 202, air_pressure = 59.9,
        vapor_pressure = 0.21, wind_speed = 0.7, day_of_year = 42,
        latitude = 34.79, annual_precipitation = 750,
    ),
    melt_day = (;
        # 1979-05-29, cell at 35.38 °N 69.21 °E; 392695 cell-days fit
        precipitation = 0.0, air_temperature = 8.1,
        sunlight = 342, sky_radiation = 239, air_pressure = 72.9,
        vapor_pressure = 0.6, wind_speed = 2.0, day_of_year = 149,
        latitude = 35.38, annual_precipitation = 476,
    ),
    snowfall = (;
        # 1979-03-20, cell at 35.62 °N 72.38 °E; 44717 cell-days fit
        precipitation = 12.3, air_temperature = -8.3,
        sunlight = 222, sky_radiation = 251, air_pressure = 62.1,
        vapor_pressure = 0.59, wind_speed = 0.7, day_of_year = 79,
        latitude = 35.62, annual_precipitation = 793,
    ),
    frost = (;
        # 1979-01-11, cell at 35.62 °N 70.88 °E; 182724 cell-days fit
        precipitation = 0.0, air_temperature = -19.9,
        sunlight = 136, sky_radiation = 192, air_pressure = 59.6,
        vapor_pressure = 0.18, wind_speed = 0.6, day_of_year = 11,
        latitude = 35.62, annual_precipitation = 377,
    ),
)

"""
Range (1st to 99th percentile) of each weather variable over all days of 1979 in the
Indus cells with a mean January temperature below -5 °C, and the fraction of days with
precipitation.
"""
const INDUS_WEATHER_RANGES = (;
    precipitation = (0, 51.6),  # on days with precipitation [mm]
    wet_day_fraction = 0.19,
    air_temperature = (-26.4, 23.6),
    sunlight = (96, 390),
    sky_radiation = (116, 348),
    air_pressure = (51.8, 87.0),
    vapor_pressure = (0.05, 1.41),
    wind_speed = (0.5, 4.9),
)

"""
Run one day of `weather`, an entry of `INDUS_WEATHER`, on new snowpacks made by
`new_snowpacks(n; snowpack...)` at the place of that weather. Returns the snowpacks.
"""
function simulate_indus_day(weather, n = 1; snowpack...)
    place = (; weather.latitude, weather.annual_precipitation)
    model = new_snowpacks(n; place..., snowpack...)
    return simulate_day!(model; Base.structdiff(weather, place)...)
end

"""
Number of arithmetic operations (+, -, *) on the path of the water through one day: about
36 in `snow_dynamics_kernel!` (src/snow.jl: splitting precipitation, adding it to the
snowpack, ice and liquid water, refreezing, melt, drainage, sublimation, the new snowpack
and the water to the soil) and 4 in `water_balance_error`. Counted by reading the code:
update it when steps are added to the kernel.
"""
const WATER_OPERATIONS = 40

"""
Water created (positive) or lost (negative) by the snow model on one day [mm]:
what is there after (snow, water sent to the soil, vapour sent to the air) minus what
was there before (snow, precipitation). It is 0 when no water is created or lost.
"""
water_balance_error(swe_before, precipitation, snow) =
    snow.snow_water_equivalent .+ snow.soil_influx .+ snow.sublimation .-
    (swe_before .+ precipitation)

"""
The largest water balance error [mm] that rounding can cause. The model keeps water in
Float32, and each operation rounds its result by at most half a rounding step,
`eps(Float32) / 2` times its size. No amount on the way is larger than all the water that
comes in: snow before, precipitation, and vapour condensing from the air (negative
sublimation; it can be far more than a thin snowpack). So `WATER_OPERATIONS` operations
can be off by at most `WATER_OPERATIONS / 2` steps of that size. A larger error is not
rounding: water is created or lost.
"""
water_tolerance(swe_before, precipitation, snow) =
    WATER_OPERATIONS / 2 * eps(Float32) .*
    (swe_before .+ precipitation .+ max.(.-snow.sublimation, 0))

"""
Water the model deletes on purpose [mm]. When less than `mGV.TRACESNOW_MM` of snow is
left at the end of a day, the model sets the snowpack to 0 without sending that water
anywhere ("Trace Pruning" in `snow_dynamics_kernel!`, src/snow.jl), so that cells do not
keep "ghost" snowpacks of a few thousandths of a mm. So a snowpack that ends the day with
no snow may have lost up to `TRACESNOW_MM`; one that ends the day with snow may not.
"""
pruned_water_limit(snow) = ifelse.(snow.snow_water_equivalent .== 0, mGV.TRACESNOW_MM, 0)

"""
For each snowpack: true if no water was created, and none was lost beyond rounding and
the trace of snow the model deletes on purpose (`pruned_water_limit`).
"""
function water_is_kept(swe_before, precipitation, snow)
    balance_error = water_balance_error(swe_before, precipitation, snow)
    rounding = water_tolerance(swe_before, precipitation, snow)
    created_water = balance_error .> rounding
    lost_water = balance_error .< .-(rounding .+ pruned_water_limit(snow))
    return .!(created_water .| lost_water)
end

@testset "Rain on a snowpack" begin
    # Rain on a melting snowpack either stays in the snowpack or drains to the soil,
    # never both: no water is created or lost
    weather = INDUS_WEATHER.rain_on_snow
    snowpack = first_snowpack(simulate_indus_day(weather; swe = 50, melting = 1))

    # This day drains water to the soil, so counting the rain twice would show
    @test snowpack.soil_influx > 0
    # The water balance
    @test water_is_kept(50, weather.precipitation, snowpack)
    # The ground is fully covered by snow: all water reaching the soil drains from the snowpack
    @test snowpack.soil_influx == snowpack.melt
    # The band holds only this snowpack: the band's water to the soil is this snowpack's
    @test snowpack.infiltration == snowpack.soil_influx
end

@testset "Refrozen water in the snowpack" begin
    # Liquid water in a cold snowpack refreezes as ice: nothing melts, and the SWE only
    # changes by the vapour exchange
    weather = INDUS_WEATHER.cold_day
    snow = simulate_indus_day(
        weather, 2;
        swe = [50, 200],  # the second one also has a pack layer
        surface_water = [1.5, 3.0],
        pack_water = [0, 2.0],
        cold_content = [cold_content_of(50, -10), cold_content_of(125, -10)],
        pack_cold_content = [0, cold_content_of(75, -10)],
    )
    @test all(snow.surface_water .== 0)
    @test all(snow.snowpack_water .== 0)
    @test all(snow.melt .== 0)
    @test all(water_is_kept([50, 200], weather.precipitation, snow))
end

@testset "Last day of melt" begin
    # When the last snow melts, no water is left behind, and the snow leaves as melt and
    # sublimation (negative when vapour condenses on the snow)
    weather = INDUS_WEATHER.melt_day
    for swe_before in (2.0f0, 0.02f0)
        snowpack = first_snowpack(simulate_indus_day(weather; swe = swe_before, melting = 1))
        @testset "$swe_before mm of snow" begin
            @test snowpack.snow_water_equivalent == 0
            @test snowpack.surface_water == 0
            @test snowpack.snowpack_water == 0
            @test water_is_kept(swe_before, weather.precipitation, snowpack)
            @test snowpack.soil_influx == snowpack.melt
            @test snowpack.depth == 0
        end
    end
end

@testset "Snowfall on a cold snowpack" begin
    # Snow falling on a cold snowpack stays in it: nothing melts or reaches the soil
    weather = INDUS_WEATHER.snowfall
    snowpack = first_snowpack(
        simulate_indus_day(weather; swe = 100, cold_content = cold_content_of(100, -8))
    )
    @test snowpack.melt == 0
    @test snowpack.soil_influx == 0
    @test snowpack.snow_water_equivalent > 100
    @test water_is_kept(100, weather.precipitation, snowpack)
end

@testset "Frost on a cold snowpack" begin
    # Air moister than saturation over ice, above a cold snowpack, deposits frost:
    # negative sublimation, and the SWE grows by as much without any precipitation
    weather = INDUS_WEATHER.frost
    snowpack = first_snowpack(
        simulate_indus_day(weather; swe = 50, cold_content = cold_content_of(50, -20))
    )
    @test snowpack.sublimation < 0
    @test snowpack.melt == 0
    @test water_is_kept(50, weather.precipitation, snowpack)
end

@testset "Snow density (VIC's compaction scheme)" begin
    # `snow_density(depth, swe, new_snow, tair, tsnow)`: depth [m] and SWE [mm] at the start of
    # the day, today's snowfall [mm], air and snow temperature [°C]. Returns kg/m³.
    density = mGV.snow_density

    @testset "the values of VIC's formulas" begin
        rtol = 1.0f-5

        # New snow on bare ground at -20 °C (below 0 °F): a new pack of 50 kg/m³, 0.2 m deep.
        # It settles 0.0166 m in the day under the weight of half its 10 mm
        @test density(0.0f0, 0.0f0, 10.0f0, -20.0f0, -20.0f0) ≈ 54.535773 rtol = rtol
        # 10 mm of new snow at -5 °C (102.9 kg/m³) on a pack of 100 mm, 0.4 m deep: it
        # compacts the pack by 0.0469 m and adds 0.0972 m; then all of it settles 0.0231 m
        @test density(0.4f0, 100.0f0, 10.0f0, -5.0f0, -5.0f0) ≈ 257.511225 rtol = rtol
        # The same pack without new snow: settling only, 0.0166 m
        @test density(0.4f0, 100.0f0, 0.0f0, -5.0f0, -5.0f0) ≈ 260.799229 rtol = rtol
        # 100 mm of new snow on 1 mm of snow, 0.01 m deep: the compaction (0.32 m) is capped
        # at 90 % of the depth, leaving 0.001 m under 2 m of new snow, which settles 1.664 m
        @test density(0.01f0, 1.0f0, 100.0f0, -20.0f0, -20.0f0) ≈ 299.891125 rtol = rtol
    end

    @testset "new snow: 50 kg/m³ below 0 °F, at most 400 kg/m³" begin
        # The air temperature only sets the density of the new snow
        on_a_pack(tair) = density(0.4f0, 100.0f0, 10.0f0, tair, -5.0f0)
        @test on_a_pack(-30.0f0) == on_a_pack(-20.0f0)   # both below 0 °F (-17.8 °C)
        @test on_a_pack(30.0f0) == on_a_pack(20.0f0)     # both above the cap
        @test on_a_pack(-5.0f0) > on_a_pack(-20.0f0)     # warmer new snow is denser
    end

    @testset "settling" begin
        # Without new snow, the pack only gets denser
        for (depth, swe) in ((0.4f0, 100.0f0), (0.05f0, 5.0f0), (2.0f0, 600.0f0))
            @test density(depth, swe, 0.0f0, -5.0f0, -5.0f0) > swe / depth  # kg/m³: mm / m
        end
        # Warm snow settles faster
        @test density(0.4f0, 100.0f0, 0.0f0, -5.0f0, -1.0f0) > density(0.4f0, 100.0f0, 0.0f0, -5.0f0, -10.0f0)
        # A heavier pack of the same density settles faster
        @test density(0.8f0, 200.0f0, 0.0f0, -5.0f0, -5.0f0) > density(0.4f0, 100.0f0, 0.0f0, -5.0f0, -5.0f0)
    end
end

@testset "Snow depth in the snow model" begin
    @testset "snowfall on bare ground" begin
        # Checks how the kernel uses `snow_density`, not the density values (those are checked
        # in "Snow density (VIC's compaction scheme)"): the expected depth is computed with
        # `snow_density` itself, so a wrong density would pass here. What it catches is a wrong
        # call: depth, SWE or snowfall in the wrong units or order, or a depth that is not the
        # SWE over the density of the day's snow at the end-of-day snow temperature
        weather = INDUS_WEATHER.snowfall
        snowpack = first_snowpack(simulate_indus_day(weather; swe = 0, depth = 0))
        @test snowpack.snow_water_equivalent > 0
        rho = mGV.snow_density(
            0.0f0, 0.0f0, Float32(weather.precipitation), Float32(weather.air_temperature),
            snowpack.surface_temperature,
        )
        @test snowpack.depth ≈ snowpack.snow_water_equivalent / rho * 1000  # mm
    end

    @testset "a cold pack settles day after day" begin
        # 100 mm at 250 kg/m³ on cold, dry days: the depth shrinks. This assumes the frost the
        # snow gains from the air adds less depth than settling takes away (estimated by hand:
        # about 0.16 % against 1.6 % of the depth a day)
        weather = INDUS_WEATHER.cold_day
        place = (; weather.latitude, weather.annual_precipitation)
        model = new_snowpacks(; place..., swe = 100, depth = 400, cold_content = cold_content_of(100, -10))
        depth = 400.0f0
        for day in 1:2
            snow = simulate_day!(model; Base.structdiff(weather, place)...)
            @test first(snow.depth) < depth
            depth = first(snow.depth)
        end
    end
end

"""
Two snowpacks made by `new_snowpacks(2; snowpack...)`, with the same snow and weather: the
first in the open, the second under a 20 m forest (canopy coverage 0.8, leaf area index 4).
"""
function open_and_forest_snowpacks(; snowpack...)
    model = new_snowpacks(2; snowpack...)
    forest = model.vegetation_parameters
    forest.overstory[2] = 1
    forest.canopy_coverage[2] = 0.8
    forest.radiation_attenuation[2] = 0.5
    forest.lai[2] = 4
    forest.roughness_length[2] = 2                                  # [m]
    forest.displacement_height[2] = mGV.DISPLACEMENT_HEIGHT_RATIO * 20  # [m]
    forest.wind_attenuation[2] = 0.5
    return model
end

@testset "Snow under a forest on a clear, cold night" begin
    # No sun and a cold, clear sky (emissivity about 0.6): in the open the snow radiates its
    # heat to the sky and cools well below the air. Under the forest it gets the longwave of
    # the canopy, at air temperature, instead, so it stays warmer.
    model = open_and_forest_snowpacks(
        swe = 100, cold_content = cold_content_of(100, -15), surface_temperature = -15,
    )
    snow = simulate_day!(
        model; air_temperature = -15, sunlight = 0, sky_radiation = 150,
        air_pressure = 60, vapor_pressure = 0.12, wind_speed = 2, day_of_year = 15,
    )
    # setup: nothing melts, so the surface temperature follows the energy balance
    @test all(snow.melt .== 0)
    @test snow.surface_temperature[1] < -15                        # open: colder than the air
    @test snow.surface_temperature[2] > snow.surface_temperature[1] # forest: warmer
    @test snow.cold_content[2] > snow.cold_content[1]
end

@testset "Snow under a forest on a sunny, mild day" begin
    # Strong sun on melting snow: the canopy shades the snow far more than its longwave
    # (at 3 °C, against a sky of 280 W/m²) and the air between the trunks warm it
    model = open_and_forest_snowpacks(swe = 100, melting = 1)
    snow = simulate_day!(
        model; air_temperature = 3, sunlight = 390, sky_radiation = 280,
        air_pressure = 70, vapor_pressure = 0.6, wind_speed = 2, day_of_year = 120,
    )
    # setup: the snow melts in the open and under the forest
    @test snow.snow_water_equivalent[1] < 100
    @test snow.snow_water_equivalent[2] < 100
    # Under the forest less melts
    @test snow.snow_water_equivalent[2] > snow.snow_water_equivalent[1]
end

@testset "Melting snow splits its energy between melt and vapour" begin
    seconds_per_day = 86_400
    vapour_energy(sublimation) = sublimation * mGV.LAT_VAP / seconds_per_day  # [W/m²]
    albedo, resistance, surface_swe = 0.6f0, 100.0f0, 0.05f0
    # Rounding allowed: per call, 2 operations in `snow_surface_temp_nr` for the melt
    # energy and 2 for the sublimation, then 3 here (× latent heat, / seconds, the sum);
    # 14 for both calls. (The latent heat flux both share is computed once, so its own
    # rounding is the same on both sides and cancels.) The final subtraction is exact (Sterbenz's lemma). No amount is
    # larger than the melt energy + the vapour energy + the radiation of snow at 0 °C.
    operations = 14
    rounding_limit(sizes...) = operations / 2 * eps(Float32) * maximum(sizes)
    snow_radiation_at_0C = mGV.SIGMA * 273.15f0^4  # [W/m²]

    for name in (:melt_day, :rain_on_snow)
        weather = INDUS_WEATHER[name]
        surface(vapor_pressure) = mGV.snow_surface_temp_nr(
            0.0f0, weather.air_temperature, weather.sunlight, weather.sky_radiation,
            albedo, weather.air_pressure, resistance, vapor_pressure, surface_swe,
        )
        @testset "$name" begin
            # The day's own humidity, and the moistest air of the Indus forcing (moister air
            # only adds energy, so if the day melts, the moist case melts too)
            moist = last(INDUS_WEATHER_RANGES.vapor_pressure)
            _, melt_day, sublimation_day = surface(weather.vapor_pressure)
            _, melt_moist, sublimation_moist = surface(moist)
            # setup: the surface melts in both, and energy really moved between them
            @test melt_day > 0 && melt_moist > 0
            @test sublimation_day != sublimation_moist
            total_day = melt_day + vapour_energy(sublimation_day)
            total_moist = melt_moist + vapour_energy(sublimation_moist)
            @test abs(total_day - total_moist) <= rounding_limit(
                melt_day + abs(vapour_energy(sublimation_day)) + snow_radiation_at_0C,
                melt_moist + abs(vapour_energy(sublimation_moist)) + snow_radiation_at_0C,
            )
        end
    end
end

@testset "Sublimation is counted once in the total evapotranspiration" begin
    # One cell of four tiles: two elevation bands (1/4 and 3/4 of the cell), each with two
    # vegetation types (1/2 each).
    tiles = mGV.Tiles([0.25 0.75], [0.5 0.5])
    share = [0.5 * 0.25, 0.5 * 0.25, 0.5 * 0.75, 0.5 * 0.75]  # each tile's share of the cell
    model = (;
        tiles,
        surface_energy_variables = (;
            total_evapotranspiration = zeros(Float32, 1), snow_sublimation = zeros(Float32, 1),
        ),
        soil_variables = (; evaporation = zeros(Float32, 1)),
        canopy_variables = (;
            transpiration = zeros(Float32, 4), canopy_evaporation = zeros(Float32, 4),
            canopy_sublimation = zeros(Float32, 4),  # no snow on branches
        ),
        snow_variables = (; sublimation = zeros(Float32, 4)),
        vegetation_parameters = (; vegetation_fraction = fill(0.5f0, 4), canopy_coverage = ones(Float32, 4)),
        grid_parameters = (; snow_band_area_fraction = Float32[0.25, 0.75]),
    )
    (; total_evapotranspiration, snow_sublimation) = model.surface_energy_variables
    @test sum(share) == 1

    # The same sublimation on every tile is the cell's sublimation: the shares add up to 1
    model.snow_variables.sublimation .= 2
    mGV.update_total_evapotranspiration!(model)
    @test snow_sublimation[1] == 2
    @test total_evapotranspiration[1] == 2

    # With the other evaporation, sublimation on one tile raises the total by exactly that
    # tile's share of it, and so does frost (negative sublimation) lower it
    model.soil_variables.evaporation .= 1
    model.canopy_variables.canopy_evaporation .= 0.5
    model.canopy_variables.transpiration .= 0.25
    model.snow_variables.sublimation .= 0
    mGV.update_total_evapotranspiration!(model)
    total_without_sublimation = total_evapotranspiration[1]
    for sublimation in (2, -2)  # vapour leaving the snow, frost
        model.snow_variables.sublimation .= [0, 0, sublimation, 0]
        mGV.update_total_evapotranspiration!(model)
        @test snow_sublimation[1] == sublimation * share[3]
        @test total_evapotranspiration[1] == total_without_sublimation + sublimation * share[3]
    end
end

@testset "Random snowpacks and weather over 60 days" begin
    # Over many random snowpacks and days of realistic weather: no negative water, no snow
    # above 0 °C, and the water balance closes
    n = 2_000
    random = Xoshiro(151)
    random_between(low, high) = low .+ (high - low) .* rand(random, Float32, n)

    swe = random_between(0, 300)
    surface_layer_swe = min.(swe, mGV.MAX_SURFACE_SWE_MM)
    pack_layer_swe = swe .- surface_layer_swe
    model = new_snowpacks(
        n;
        swe,
        surface_water = random_between(0, 1) .* mGV.LIQUID_WATER_CAP .* surface_layer_swe,
        pack_water = random_between(0, 1) .* mGV.LIQUID_WATER_CAP .* pack_layer_swe,
        cold_content = cold_content_of.(surface_layer_swe, random_between(-15, 0)),
        pack_cold_content = cold_content_of.(pack_layer_swe, random_between(-15, 0)),
        snow_cover = Float32.(swe .> 0),
    )

    # Random weather within the range of the Indus forcing (`INDUS_WEATHER_RANGES`)
    weather = INDUS_WEATHER_RANGES
    for day in 1:60
        swe_before = copy(model.snow_variables.snow_water_equivalent)
        wet_day = random_between(0, 1) .< weather.wet_day_fraction
        precipitation = random_between(weather.precipitation...) .* wet_day
        snow = simulate_day!(
            model;
            precipitation,
            air_temperature = random_between(weather.air_temperature...),
            sunlight = random_between(weather.sunlight...),
            sky_radiation = random_between(weather.sky_radiation...),
            air_pressure = random_between(weather.air_pressure...),
            vapor_pressure = random_between(weather.vapor_pressure...),
            wind_speed = random_between(weather.wind_speed...),
            day_of_year = mod1(60 + 2day, 365),
        )

        @test all(isfinite, snow.snow_water_equivalent) && all(isfinite, snow.melt)
        @test all(>=(0), snow.snow_water_equivalent)
        @test all(>=(0), snow.surface_water) && all(>=(0), snow.snowpack_water)
        @test all(<=(0), snow.cold_content) && all(<=(0), snow.pack_cold_content)
        # The water balance, for every snowpack
        @test all(water_is_kept(swe_before, precipitation, snow))
    end
end
