using Test
using Dates
using mGV

# Tests of the soil heat scheme (src/temperature.jl and src/soil.jl): how well the soil
# conducts and stores heat, the temperature of the ground with and without snow, and the
# temperatures of the soil layers. All inputs are made by hand; no input data is needed.
#
# The tests only use the model through `new_soil_cell` and `simulate_soil_day!`, except "Tiles do
# not affect each other's temperature", which also sets and reads the values of single tiles. If
# the model changes how it stores the soil temperatures, only these three need to change.
#
# The tolerances are 4 to 30 times the largest rounding error of the model (Float32) that was
# measured for the cases of each test, and far below the effect of a wrong formula.

"""
A model of one cell with three soil layers, with only the parts that the soil heat scheme uses.

The cell is divided into elevation bands (`band_area`) and vegetation types
(`vegetation_area`); both are shares that add up to 1. Every combination is a tile: first all
vegetation types of band 1, then those of band 2, and so on. `swe`, `snow_density` and
`snow_temperature` are one number for all tiles, or a list with one value per tile.

The soil is 60 % solid, so its pores are 40 % of its volume. `water_fraction` (liquid water
plus ice) and `ice_fraction` are shares of the soil volume. `water_fraction` is one number for
all layers, or a list with one value per layer; `ice_fraction` is the same in every layer.
"""
function new_soil_cell(;
        soil_temperature = 5, deep_temperature = 5,          # at the start, and far below the soil [°C]
        layer_depth = [0.1, 0.5, 1.5], damping_depth = 4,    # [m]
        water_fraction = 0.2, ice_fraction = 0,
        band_area = [1], vegetation_area = [1],
        swe = 0, snow_density = 200, snow_temperature = -10, # [mm], [kg/m³], [°C]
        canopy_coverage = 0, lai = 0,
    )
    tiles = mGV.Tiles(permutedims(band_area), permutedims(vegetation_area))
    n_tiles = length(tiles.cell)
    per_tile(value) = value isa AbstractVector ? Float32.(value) : fill(Float32(value), n_tiles)
    per_layer(value) = value isa AbstractVector ? Float32.(permutedims(value)) : fill(Float32(value), 1, 3)
    depth = per_layer(layer_depth)

    soil = mGV.SoilVariables(1, (1, 3), n_tiles)
    soil.tile_moisture .= per_layer(water_fraction) .* depth .* 1000  # [mm]
    soil.tile_ice .= per_layer(ice_fraction) .* depth .* 1000         # [mm]
    soil.tile_node_temperature .= soil_temperature

    surface = mGV.SurfaceEnergyVariables(1, n_tiles)
    surface.tile_surface_temperature .= soil_temperature
    surface.ground_aerodynamic_resistance .= 100  # [s/m]

    vegetation_fraction = Float32.(vegetation_area[tiles.veg])

    return (;
        clock = (; dt = Second(Day(1))),
        tiles,
        soil_variables = soil,
        surface_energy_variables = surface,
        canopy_variables = mGV.CanopyVariables((n_tiles,)),  # no evaporation
        soil_parameters = (;
            depth, column_depth = Float32[damping_depth],
            # Without organic matter, the mineral densities are those of the soil [kg/m³]
            bulk_density = per_layer(1500), minimum_bulk_density = per_layer(1500),
            particle_density = per_layer(2500), minimum_particle_density = per_layer(2500),
            porosity = per_layer(0.4), quartz_content = per_layer(0.5),
        ),
        vegetation_parameters = (;
            vegetation_fraction, tile_fraction = vegetation_fraction .* Float32.(band_area[tiles.band]),
            albedo = per_tile(0.2),
            canopy_coverage = per_tile(canopy_coverage), lai = per_tile(lai), radiation_attenuation = per_tile(0.5),
        ),
        grid_parameters = (; average_temperature = Float32[deep_temperature]),
        snow_variables = (;
            snow_water_equivalent = per_tile(swe),
            depth = per_tile(swe) ./ per_tile(snow_density) .* 1000,  # [mm]
            surface_temperature = per_tile(snow_temperature),
        ),
        forcing_variables = (;
            air_temperature = zeros(Float32, 1), surface_pressure = Float32[100],  # [°C], [kPa]
            shortwave_down = zeros(Float32, 1), longwave_down = zeros(Float32, 1),  # [W/m²]
        ),
    )
end

"""
Run the soil heat scheme for one day, without evaporation, and return the state of the soil.
Every tile has its own soil; the values are the means over the area of the cell:

  - `ground_temperature`, `lower_temperature`: at the ground surface and the bottom of layer 1 [°C]
  - `heat_flux`: heat going into the soil, positive downward [W/m²]
  - `layer_temperature` [°C], `conductivity` [W/(m K)] and `heat_capacity` [J/(m³ K)] of the layers
"""
function simulate_soil_day!(model; air_temperature = 0, sunlight = 0, sky_radiation = 300)
    weather = model.forcing_variables
    weather.air_temperature .= air_temperature
    weather.shortwave_down .= sunlight
    weather.longwave_down .= sky_radiation

    # The same order as in `update!`
    mGV.update_soil_conductivity!(model)
    mGV.update_soil_volumetric_heat_capacity!(model)
    mGV.update_surface_temperature!(model)
    mGV.estimate_soil_layer_temperature!(model)
    mGV.aggregate_soil_heat!(model)

    soil = model.soil_variables
    # The model has no cell values of these two
    cell_mean(tile_values) = vec(sum(model.vegetation_parameters.tile_fraction .* tile_values; dims = 1))
    ground_temperature, lower_temperature = cell_mean(soil.tile_node_temperature)
    return (;
        ground_temperature,
        lower_temperature,
        heat_flux = model.surface_energy_variables.ground_heat_flux[1],
        layer_temperature = vec(soil.temperature[1, :]),
        conductivity = vec(soil.thermal_conductivity[1, :]),
        heat_capacity = cell_mean(soil.tile_heat_capacity),
    )
end

"Longwave radiation that ground at `temperature` °C sends out [W/m²]."
ground_radiation(temperature) = 0.97 * 5.67e-8 * (temperature + 273.15)^4

@testset "Soil properties use the share of water in the soil" begin
    properties(; soil...) = simulate_soil_day!(new_soil_cell(; soil...))

    @testset "the thickness of a layer does not matter" begin
        # The layers hold 20, 100 and 300 mm of water, but all are equally wet
        for ice_fraction in (0, 0.05)
            soil = properties(; layer_depth = [0.1, 0.5, 1.5], water_fraction = 0.2, ice_fraction)
            @test soil.conductivity ≈ fill(soil.conductivity[1], 3)
            @test soil.heat_capacity ≈ fill(soil.heat_capacity[1], 3)
        end
    end

    @testset "values worked out by hand" begin
        # Heat capacity: the shares of solids (0.6), water, ice and air times 2.0e6, 4.2e6,
        # 1.9e6 and 1.3e3 J/(m³ K).
        # Conductivity: between that of dry soil, 267.2 / 1079.5 = 0.2475 W/(m K), and that of
        # saturated soil, at 1 + 0.7 log10(share of the pores filled), or with ice at that share.
        # Saturated: 4.1158^0.6 * 0.57^0.4 = 1.8665 W/(m K), with 4.1158 of the solids
        # (√(7.7 * 2.2): half quartz) and 0.57 of water
        rtol = 1.0e-6
        dry = properties(water_fraction = 0)
        @test dry.conductivity[1] ≈ 0.247522 rtol = rtol
        @test dry.heat_capacity[1] ≈ 1_200_520 rtol = rtol    # 0.6 solids, 0.4 air

        half_full = properties(water_fraction = 0.2)
        @test half_full.conductivity[1] ≈ 1.5253337 rtol = rtol
        @test half_full.heat_capacity[1] ≈ 2_040_260 rtol = rtol  # 0.6 solids, 0.2 water, 0.2 air

        saturated = properties(water_fraction = 0.4)
        @test saturated.conductivity[1] ≈ 1.8664827 rtol = rtol
        @test saturated.heat_capacity[1] ≈ 2_880_000 rtol = rtol  # 0.6 solids, 0.4 water

        # A quarter of the water is ice. The ice is part of `water_fraction`, so it replaces
        # liquid water and the share of air stays 0.2.
        # Saturated: 4.1158^0.6 * 2.2^0.25 * 0.57^0.15 = 2.6161 W/(m K)
        icy = properties(water_fraction = 0.2, ice_fraction = 0.05)
        @test icy.conductivity[1] ≈ 1.4318308 rtol = rtol
        @test icy.heat_capacity[1] ≈ 1_925_260 rtol = rtol  # 0.6 solids, 0.15 water, 0.05 ice, 0.2 air
    end
end

@testset "Ground in balance keeps its temperature" begin
    # Soil, air and deep soil have the same temperature, and the sky sends as much longwave
    # as the ground sends out: nothing can warm or cool the soil. If the ground absorbed only
    # 97 % of the longwave, it would lose about 10 W/m².
    for temperature in (-5, 0, 15), swe in (0, 100)
        swe > 0 && temperature > 0 && continue  # snow is never above 0 °C
        @testset "$temperature °C, $swe mm of snow" begin
            model = new_soil_cell(;
                soil_temperature = temperature, deep_temperature = temperature,
                swe, snow_temperature = temperature,
            )
            for day in 1:5
                soil = simulate_soil_day!(
                    model; air_temperature = temperature, sky_radiation = ground_radiation(temperature),
                )
                @test soil.ground_temperature ≈ temperature atol = 1.0e-4
                @test soil.lower_temperature ≈ temperature atol = 1.0e-4
                @test soil.layer_temperature ≈ fill(temperature, 3) atol = 2.0e-4
                @test soil.heat_flux ≈ 0 atol = 1.0e-3
            end
        end
    end

    @testset "out of balance: the ground follows the radiation" begin
        # 50 W/m² more or less than in balance, on soil of 5 °C. Heat going into the soil is positive
        day(extra) = simulate_soil_day!(
            new_soil_cell(soil_temperature = 5, deep_temperature = 5);
            air_temperature = 5, sky_radiation = ground_radiation(5) + extra,
        )
        warmed, cooled = day(50), day(-50)
        @test warmed.ground_temperature > warmed.lower_temperature > 5
        @test warmed.heat_flux > 0
        @test cooled.ground_temperature < cooled.lower_temperature < 5
        @test cooled.heat_flux < 0
    end
end

"""
Temperature at the bottom of layer 1 [°C] and heat flux into the soil [W/m², positive downward],
from VIC's formulas, written out separately from mGV in VIC's names and in Float64:

  - `T1`: `estimate_T1.c`
  - `grnd_flux` and `deltaH`: `func_surf_energy_bal.c`, with the options QUICK_FLUX and GF_410

`Ts` and `T1` are the temperatures of the ground surface and the bottom of layer 1, and `T2` is
the deep temperature. `surf_atten` is the share of the conduction that the plants let through.
"""
function vic_soil_heat(; Ts, Ts_old, T1_old, T2, kappa1, kappa2, Cs1, Cs2, D1, dp, surf_atten)
    delta_t = 86_400.0
    D2 = D1  # VIC looks as far below layer 1 as layer 1 is thick (calc_surf_energy_bal.c)

    C1 = Cs2 * dp / D2 * (1 - exp(-D2 / dp))
    C2 = -(1 - exp(D1 / dp)) * exp(-D2 / dp)
    C3 = kappa1 / D1 - kappa2 / D1 + kappa2 / D1 * exp(-D1 / dp)
    T1 = (
        kappa1 / 2 / D1 / D2 * Ts + C1 / delta_t * T1_old +
            (2 * C2 - 1 + exp(-D1 / dp)) * kappa2 / 2 / D1 / D2 * T2
    ) / (C1 / delta_t + kappa2 / D1 / D2 * C2 + C3 / 2 / D2)

    grnd_flux = surf_atten * (
        kappa1 / D1 * (T1 - Ts) + kappa2 / D2 * (1 - exp(-D1 / dp)) * (T2 - T1)
    ) / 2
    deltaH = Cs1 * ((Ts_old + T1_old) - (Ts + T1)) * D1 / delta_t / 2
    return T1, -(grnd_flux + deltaH)  # VIC counts heat going up as positive
end

@testset "Soil heat matches VIC" begin
    # For the ground temperature that the model finds, VIC's formulas must give the same
    # temperature at the bottom of layer 1 and the same heat flux. This does not check the
    # ground temperature itself.
    # The plants cover 0.6 of the ground, with a leaf area of 1.5 / 0.6 = 2.5 there. They
    # weaken the conduction into snow-free ground, but not under snow.
    plants = (; canopy_coverage = 0.6, lai = 1.5)
    surf_atten = 0.4 + 0.6 * exp(-0.5 * 2.5)
    deep_temperature, damping_depth = 8, 4

    for (name, cover, attenuation) in (
            ("bare soil", (;), 1),
            ("plants", plants, surf_atten),
            ("snow", (; swe = 50), 1),
            ("snow and plants", (; swe = 50, plants...), 1),
        )
        @testset "$name, layer 1 of $(layer_depth[1]) m" for layer_depth in ([0.1, 0.5, 1.5], [0.3, 0.3, 0.6])
            # Layers 1 and 2 are not equally wet, so mixing them up would show
            model = new_soil_cell(;
                soil_temperature = 2, deep_temperature, layer_depth, damping_depth,
                water_fraction = [0.3, 0.1, 0.2], cover...,
            )
            # A cold day, and then milder ones: each starts from the temperatures of the day before
            old = simulate_soil_day!(model; air_temperature = -5, sky_radiation = 220)
            for (air_temperature, sky_radiation) in ((0, 280), (10, 350), (-10, 200))
                new = simulate_soil_day!(model; air_temperature, sky_radiation)
                # setup: the two old temperatures differ, and so do the two layers
                @test abs(old.ground_temperature - old.lower_temperature) > 0.1
                @test new.conductivity[1] > 1.2 * new.conductivity[2]
                @test new.heat_capacity[1] > 1.2 * new.heat_capacity[2]

                T1, heat_flux = vic_soil_heat(;
                    Ts = Float64(new.ground_temperature), Ts_old = Float64(old.ground_temperature),
                    T1_old = Float64(old.lower_temperature), T2 = deep_temperature,
                    kappa1 = Float64(new.conductivity[1]), kappa2 = Float64(new.conductivity[2]),
                    Cs1 = Float64(new.heat_capacity[1]), Cs2 = Float64(new.heat_capacity[2]),
                    D1 = layer_depth[1], dp = damping_depth, surf_atten = attenuation,
                )
                @test new.lower_temperature ≈ T1 atol = 1.0e-5
                @test new.heat_flux ≈ heat_flux atol = 1.0e-4
                old = new
            end
        end
    end
end

@testset "Snow insulates the soil" begin
    # Snow of -10 °C on soil of 5 °C
    snow_temperature, soil_temperature = -10, 5
    under_snow(; swe, snow_density) = simulate_soil_day!(
        new_soil_cell(; soil_temperature, deep_temperature = 5, swe, snow_density, snow_temperature)
    )

    @testset "the heat through the snow goes into the soil" begin
        for swe in (5, 50, 300), snow_density in (100, 200, 400)
            soil = under_snow(; swe, snow_density)
            snow_depth = swe / snow_density  # [m]: mm of water is kg/m²
            conductance = 2.9302e-6 * snow_density^2 / snow_depth  # [W/(m² K)], as in VIC
            heat_through_snow = conductance * (snow_temperature - soil.ground_temperature)
            # setup: the soil loses heat, and the ground is between the snow and the soil
            @test soil.heat_flux < 0
            @test snow_temperature < soil.ground_temperature < soil_temperature
            @test soil.heat_flux ≈ heat_through_snow rtol = 1.0e-5
        end
    end

    @testset "deeper snow keeps the ground warmer" begin
        # 0.1, 0.5 and 1.5 m of snow of the same density
        soils = [under_snow(; swe, snow_density = 200) for swe in (20, 100, 300)]
        @test all(diff([soil.ground_temperature for soil in soils]) .> 0)
        # Less heat leaves the soil (negative: upward)
        @test all(diff([soil.heat_flux for soil in soils]) .> 0)
    end

    @testset "light snow keeps the ground warmer than dense snow" begin
        # 0.5 m of snow of 100 and of 400 kg/m³
        light = under_snow(swe = 50, snow_density = 100)
        dense = under_snow(swe = 200, snow_density = 400)
        @test light.ground_temperature > dense.ground_temperature
    end
end

@testset "Cells that are partly under snow" begin
    weather = (; air_temperature = -2, sunlight = 100, sky_radiation = 250)
    cell(; tiles_and_snow...) = simulate_soil_day!(
        new_soil_cell(; canopy_coverage = 0.5, lai = 1, tiles_and_snow...); weather...
    )
    snow_free = cell(swe = 0)
    snowy = cell(swe = 100)

    @testset "the area mean of snow-free and snow-covered ground" begin
        # setup: the two differ, so a wrong share would show
        @test abs(snow_free.ground_temperature - snowy.ground_temperature) > 1
        @test abs(snow_free.heat_flux - snowy.heat_flux) > 1

        # The tiles only differ in their snow. Two elevation bands (1/4 and 3/4 of the cell),
        # each with two vegetation types (2/5 and 3/5)
        band_area, vegetation_area = [0.25, 0.75], [0.4, 0.6]
        for (swe, snow_share) in (
                ([100, 0, 0, 0], 0.25 * 0.4),
                ([0, 0, 100, 100], 0.75),
                ([0, 100, 0, 100], 0.6),
                ([100, 100, 100, 100], 1),
            )
            mixed = cell(; band_area, vegetation_area, swe)
            for name in (:ground_temperature, :lower_temperature, :heat_flux)
                mean = snow_share * snowy[name] + (1 - snow_share) * snow_free[name]
                @test mixed[name] ≈ mean atol = 1.0e-5
            end
        end
    end

    @testset "snow of at most 1 mm counts as snow-free ground" begin
        thin_snow(swe) = cell(; swe, snow_density = 100)
        @test thin_snow(0.9) == snow_free
        @test thin_snow(1.0) == snow_free
        @test abs(thin_snow(1.1).ground_temperature - snow_free.ground_temperature) > 0.1
    end
end

@testset "Tiles do not affect each other's temperature" begin
    # Three tiles together in one cell, and each alone in a cell: trees, low plants and bare soil,
    # which also differ in their soil water, air resistance and evaporation
    vegetation_area = [0.5, 0.3, 0.2]
    tile_values = [
        (; canopy_coverage = 0.8, lai = 4.0, water_fraction = 0.1, resistance = 30, soil_evaporation = 0.5, leaf_evaporation = 1.0, transpiration = 3),
        (; canopy_coverage = 0.5, lai = 1.5, water_fraction = 0.2, resistance = 100, soil_evaporation = 1.0, leaf_evaporation = 0.5, transpiration = 1),
        (; canopy_coverage = 0.0, lai = 0.0, water_fraction = 0.3, resistance = 200, soil_evaporation = 1.5, leaf_evaporation = 0.0, transpiration = 0),
    ]

    "A cell with a tile for each of `values`, which cover the shares `area` and have `swe` mm of snow."
    function cell_with_tiles(values, area, swe)
        model = new_soil_cell(;
            vegetation_area = area, swe,
            canopy_coverage = [v.canopy_coverage for v in values], lai = [v.lai for v in values],
        )
        for (t, v) in enumerate(values)
            model.soil_variables.tile_moisture[t, :] .= v.water_fraction .* model.soil_parameters.depth[1, :] .* 1000
            model.surface_energy_variables.ground_aerodynamic_resistance[t] = v.resistance  # [s/m]
            # [mm/day]: from the soil per tile area, from the canopy per canopy area
            model.soil_variables.tile_evaporation[t] = v.soil_evaporation
            model.canopy_variables.canopy_evaporation[t] = v.leaf_evaporation
            # The model stores the transpiration multiplied by the vegetation fraction
            model.canopy_variables.transpiration[t] = v.transpiration * area[t]
        end
        return model
    end

    "A row per tile: surface and two soil temperatures, three layer temperatures [°C], and heat flux [W/m²]."
    tile_heat((; soil_variables, surface_energy_variables)) = hcat(
        surface_energy_variables.tile_surface_temperature, soil_variables.tile_node_temperature,
        soil_variables.tile_temperature, surface_energy_variables.tile_ground_heat_flux,
    )

    @testset "snow on the tiles: $swe mm" for swe in ([0, 0, 0], [0, 100, 0], [50, 0, 200])
        together = cell_with_tiles(tile_values, vegetation_area, swe)
        alone = [cell_with_tiles(tile_values[t:t], [1], swe[t:t]) for t in 1:3]
        differences = map(1:5) do day
            for model in (together, alone...)
                simulate_soil_day!(model; air_temperature = 5, sunlight = 150, sky_radiation = 300)
            end
            tile_heat(together) .- reduce(vcat, tile_heat.(alone))
        end
        # All values on all days. The CPU may round differently for another number of tiles
        @test maximum(abs.(reduce(vcat, differences))) < 1.0e-4
        # setup: the ground temperatures of the tiles do differ
        @test minimum(diff(sort(together.soil_variables.tile_node_temperature[:, 1]))) > 1
    end
end

@testset "Soil layer temperatures follow the temperature profile" begin
    # Layer 1: a straight line from the ground surface to the bottom of the layer. Below it
    # the difference with the deep temperature shrinks by a factor e every `damping_depth`.
    # The temperature of a layer is the mean of this profile over the layer, here the mean
    # of 10 000 points.
    deep_temperature, damping_depth = 8, 4
    for layer_depth in ([0.1, 0.5, 1.5], [0.3, 0.3, 0.6]), swe in (0, 100)
        soil = simulate_soil_day!(
            new_soil_cell(; soil_temperature = 2, deep_temperature, layer_depth, damping_depth, swe);
            air_temperature = -5, sky_radiation = 220,
        )
        (; ground_temperature, lower_temperature) = soil

        # `z`: the depth below layer 1 [m]
        profile(z) = deep_temperature + (lower_temperature - deep_temperature) * exp(-z / damping_depth)
        function layer_mean(top, bottom)
            n = 10_000
            return sum(profile(top + (bottom - top) * (k - 0.5) / n) for k in 1:n) / n
        end
        _, depth_2, depth_3 = layer_depth

        # setup: the surface, the bottom of layer 1 and the deep soil differ
        @test ground_temperature < lower_temperature < deep_temperature
        @test soil.layer_temperature[1] ≈ (ground_temperature + lower_temperature) / 2 atol = 1.0e-5
        @test soil.layer_temperature[2] ≈ layer_mean(0, depth_2) atol = 1.0e-5
        @test soil.layer_temperature[3] ≈ layer_mean(depth_2, depth_2 + depth_3) atol = 1.0e-5
    end
end
