using Test
using Random
using mGV
using KernelAbstractions

# Tests of the snow model (`snow_dynamics_kernel!` in src/snow.jl)

"Energy released when 1 mm of water freezes [J/m²]."
const FREEZING_ENERGY_PER_MM = mGV.LATICE * mGV.RHOFW / 1.0f3

"Cold content [J/m²] of `swe` mm of snow at `temperature` °C."
cold_content_of(swe, temperature) = mGV.VCPICE_WQ * swe * temperature

"""
Starting state of `n` snowpacks. Each value is one number for all snowpacks, or a list
with one value per snowpack.
"""
function new_snowpacks(
        n = 1; swe = 0, surface_water = 0, pack_water = 0,
        cold_content = 0, pack_cold_content = 0, snow_cover = 1,
    )
    numbers(value) = value isa AbstractVector ? Float32.(value) : fill(Float32(value), n)
    integers(value) = fill(Int32(value), n)
    return (
        swe = numbers(swe),
        surface_water = numbers(surface_water),
        pack_water = numbers(pack_water),
        depth = numbers(swe),
        albedo = numbers(0.7),
        surface_temperature = numbers(0),
        snow_cover = numbers(snow_cover),
        melt = numbers(0),
        water_to_soil = numbers(0),
        days_since_snowfall = integers(5),
        cold_content = numbers(cold_content),
        pack_cold_content = numbers(pack_cold_content),
        melting = integers(1),
        store = integers(0),
        distribution_slope = numbers(0),
        stored_swe = numbers(0),
        stored_snow_cover = numbers(0),
        max_depth = numbers(0),
    )
end

"""
Run the snow model for one day on `snowpacks`, which it updates. Each weather value is one
number for all snowpacks, or a list with one value per snowpack.
"""
function simulate_day!(
        snowpacks; precipitation = 0, air_temperature = 0,
        sunlight = 250, sky_radiation = 300, air_pressure = 85, vapor_pressure = 0.6,
        wind_speed = 2, day_of_year = 120, latitude = 35,
    )
    n = length(snowpacks.swe)
    numbers(value) = value isa AbstractVector ? Float32.(value) : fill(Float32(value), n)
    own_cell_and_band = Int32.(1:n)  # each snowpack in its own cell and elevation band
    mGV.snow_dynamics_kernel!(CPU())(
        snowpacks...,
        numbers(precipitation), numbers(air_temperature),
        numbers(sunlight), numbers(sky_radiation), numbers(air_pressure),
        numbers(vapor_pressure), numbers(wind_speed),
        numbers(1),    # area fraction of the elevation band
        numbers(1),    # vegetation fraction of the snowpack
        numbers(800),  # annual precipitation [mm]
        Int32(day_of_year), numbers(latitude),
        own_cell_and_band, own_cell_and_band;
        ndrange = n,
    )
    return snowpacks
end

"The first snowpack, as single numbers instead of lists."
first_snowpack(snowpacks) = map(first, snowpacks)

@testset "Refreezing liquid water" begin
    # Refreezing never leaves negative water, and leaves a cold content of exactly 0
    # once it is used up

    # Snowpack at 0 °C: nothing freezes
    @test mGV.refreeze(2.0f0, 0.0f0) === (0.0f0, 2.0f0, 0.0f0)

    # More cold than water: all water freezes
    frozen, water_left, cold_left = mGV.refreeze(2.0f0, -10 * FREEZING_ENERGY_PER_MM)
    @test frozen == 2
    @test water_left === 0.0f0
    @test cold_left ≈ -8 * FREEZING_ENERGY_PER_MM

    # More water than cold: the cold content is used up
    frozen, water_left, cold_left = mGV.refreeze(10.0f0, -2 * FREEZING_ENERGY_PER_MM)
    @test frozen ≈ 2
    @test water_left ≈ 8
    @test cold_left === 0.0f0

    # Random amounts of water and cold
    random = Xoshiro(139)
    cases = [
        (20 * rand(random, Float32), -20 * rand(random, Float32) * FREEZING_ENERGY_PER_MM)
            for _ in 1:100_000
    ]
    failing_cases = filter(cases) do (water, cold_content)
        frozen, water_left, cold_left = mGV.refreeze(water, cold_content)
        !(water_left >= 0 && frozen >= 0 && cold_left <= 0 && frozen + water_left ≈ water)
    end
    @test isempty(failing_cases)
end

@testset "Rain on a snowpack is counted once" begin
    # Water balance with rain on snow: SWE before + rain = SWE after + melt
    snowpack = first_snowpack(
        simulate_day!(new_snowpacks(swe = 50); precipitation = 10, air_temperature = 5)
    )
    @test snowpack.melt > 0
    @test 0 < snowpack.swe < 60
    @test snowpack.swe + snowpack.melt ≈ 50 + 10 atol = 0.001
    @test snowpack.water_to_soil == snowpack.melt
end

@testset "Refrozen water stays in the snowpack" begin
    # Liquid water in a cold snowpack refreezes as ice, and the SWE stays the same
    snowpacks = new_snowpacks(
        2;
        swe = [50, 200],  # the second one also has a pack layer
        surface_water = [1.5, 3.0],
        pack_water = [0, 2.0],
        cold_content = [cold_content_of(50, -10), cold_content_of(125, -10)],
        pack_cold_content = [0, cold_content_of(75, -10)],
    )
    simulate_day!(
        snowpacks;
        air_temperature = -10, sunlight = 50, sky_radiation = 200,
        vapor_pressure = 10,  # saturated air, so hardly any snow evaporates
    )
    @test all(snowpacks.surface_water .== 0)
    @test all(snowpacks.pack_water .== 0)
    @test all(snowpacks.melt .== 0)
    @test snowpacks.swe ≈ [50, 200] atol = 0.01
end

@testset "Last day of melt" begin
    # When the last snow melts, no water is left behind and all of it is reported as melt
    for swe_before in (2.0f0, 0.02f0)
        snowpack = first_snowpack(
            simulate_day!(
                new_snowpacks(swe = swe_before);
                air_temperature = 15, sunlight = 350, sky_radiation = 350, vapor_pressure = 1.5,
            )
        )
        @testset "$swe_before mm of snow" begin
            @test snowpack.swe == 0
            @test snowpack.surface_water == 0
            @test snowpack.pack_water == 0
            @test snowpack.melt ≈ swe_before
            @test snowpack.water_to_soil ≈ swe_before
        end
    end
end

@testset "Random snowpacks and weather over 60 days" begin
    # Over many random snowpacks and days: no negative water, no snow above 0 °C, and no
    # water created
    n = 2_000
    random = Xoshiro(151)
    random_between(low, high) = low .+ (high - low) .* rand(random, Float32, n)

    swe = random_between(0, 300)
    surface_layer_swe = min.(swe, mGV.MAX_SURFACE_SWE_MM)
    pack_layer_swe = swe .- surface_layer_swe
    snowpacks = new_snowpacks(
        n;
        swe,
        surface_water = random_between(0, 1) .* mGV.LIQUID_WATER_CAP .* surface_layer_swe,
        pack_water = random_between(0, 1) .* mGV.LIQUID_WATER_CAP .* pack_layer_swe,
        cold_content = cold_content_of.(surface_layer_swe, random_between(-15, 0)),
        pack_cold_content = cold_content_of.(pack_layer_swe, random_between(-15, 0)),
        snow_cover = Float32.(swe .> 0),
    )

    for day in 1:60
        swe_before = copy(snowpacks.swe)
        precipitation = random_between(0, 20) .* (random_between(0, 1) .< 0.5)
        simulate_day!(
            snowpacks;
            precipitation,
            air_temperature = random_between(-15, 10),
            sunlight = random_between(0, 350),
            sky_radiation = random_between(200, 350),
            air_pressure = random_between(70, 100),
            vapor_pressure = random_between(0.1, 1.2),
            wind_speed = random_between(0.5, 8),
            day_of_year = mod1(60 + 2day, 365),
        )

        @test all(isfinite, snowpacks.swe) && all(isfinite, snowpacks.melt)
        @test all(>=(0), snowpacks.swe)
        @test all(>=(0), snowpacks.surface_water) && all(>=(0), snowpacks.pack_water)
        @test all(<=(0), snowpacks.cold_content) && all(<=(0), snowpacks.pack_cold_content)
        # Snow can evaporate, so water can only be lost, never created
        @test all(snowpacks.swe .+ snowpacks.melt .<= swe_before .+ precipitation .+ 0.001f0)
    end
end
