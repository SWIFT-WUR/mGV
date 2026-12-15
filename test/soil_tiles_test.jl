using Test
using Random
using mGV

# Tests of the soil water of the tiles (#114, src/soil.jl, src/runoff.jl and the transpiration in
# src/evaporation.jl): every vegetation type in every elevation band has its own soil column, and
# the values of a cell are the sums over its tiles. All inputs are made by hand; no input data is
# needed.

"""
A model of `n` cells with three soil layers, with only the parts that the soil water uses.

Every cell has the same elevation bands (`band_area`) and vegetation types (`vegetation_area`);
both are shares that add up to 1. Every combination with an area is a tile: first all vegetation
types of band 1, then those of band 2, and so on. The last vegetation type is bare soil.

`canopy_coverage` and `lai` have one value per vegetation type. `filling` is the soil moisture
as a share of the maximum: one number, or a list with one value per tile. `soil` replaces soil
parameters, given per cell (and layer).
"""
function new_soil_model(
        n = 1; band_area = [1], vegetation_area = [0.5, 0.3, 0.2],
        canopy_coverage = [0.8, 0.5, 0], lai = [4, 1.5, 0],
        filling = 0.5, enable_snow = true, soil...
    )
    tiles = mGV.Tiles(repeat(permutedims(band_area), n), repeat(permutedims(vegetation_area), n))
    n_tiles = length(tiles.cell)
    per_tile(value) = fill(Float32(value), n_tiles)
    per_type(values) = Float32.(values[tiles.veg])
    per_cell(value) = fill(Float32(value), n)
    per_layer(values) = repeat(Float32.(permutedims(values)), n)

    soil_parameters = merge(
        (;
            # Layers of 0.1, 0.5 and 1.5 m, with pores in 40 % of the volume [mm]
            maximum_moisture = per_layer([40, 200, 600]), critical_moisture = per_layer([24, 120, 360]),
            wilting_point = per_layer([10, 50, 150]), residual_moisture = per_layer([4, 20, 60]),
            hydraulic_conductivity = per_layer([500, 500, 500]),  # [mm/day]
            campbell_n = per_layer([10, 10, 10]), nijssen_infilt_b = per_cell(0.2),
            # Baseflow: Dsmax [mm/day], Ds, Ws and c of the ARNO scheme
            nijssen_nonlin_reservoir = per_cell(10), nijssen_lin_reservoir = per_cell(0.1),
            moisture_depth_baseflow_transition = per_cell(0.8), baseflow_curve_exp = per_cell(2),
        ), values(soil)
    )

    soil_variables = mGV.SoilVariables((n,), (n, 3), n_tiles)
    soil_variables.tile_moisture .= filling .* soil_parameters.maximum_moisture[tiles.cell, :]

    vegetation_fraction = per_type(vegetation_area)
    band_fraction = repeat(Float32.(filter(>(0), band_area)), n)
    model = (;
        config = (; enable_snow, physics = (; canopy_closure = 4000.0f0, canopy_vpd_min_factor = 0.1f0)),
        tiles, soil_parameters, soil_variables,
        canopy_variables = mGV.CanopyVariables((n_tiles,)),  # dry leaves
        surface_energy_variables = mGV.SurfaceEnergyVariables((n,), (n_tiles,)),
        snow_variables = (; soil_influx = per_tile(0), coverage = per_tile(0), sublimation = per_tile(0)),
        vegetation_parameters = (;
            vegetation_fraction, tile_fraction = vegetation_fraction .* band_fraction[tiles.band],
            canopy_coverage = per_type(canopy_coverage), lai = per_type(lai), overstory = per_tile(0),
            root_fraction = repeat(Float32[0.4 0.6], n_tiles), albedo = per_tile(0.2),
            minimum_resistance = per_tile(100), architectural_resistance = per_tile(25), radiation_limit = per_tile(50),
        ),
        grid_parameters = (; snow_band_area_fraction = band_fraction, elevation = per_cell(500)),
        forcing_variables = (;
            air_temperature = per_cell(20), vapor_pressure = per_cell(1.2), shortwave_down = per_cell(250),
        ),
    )
    model.surface_energy_variables.aerodynamic_resistance .= 30  # [s/m]
    mGV.aggregate_soil!(model)
    return model
end

"""
Run the transpiration and the soil water for one day, and return the soil variables. `rain` is
the water that reaches the soil, and `evaporation_demand` the potential evaporation of plants and
soil [mm/day]: one number, or a list with one value per tile.
"""
function simulate_soil_water_day!(model; rain = 0, evaporation_demand = 5)
    # With the snow model, the water reaching the soil comes from the snow model; without it, it
    # is the throughfall. The other one gets a value that would show.
    used, unused = model.snow_variables.soil_influx, model.canopy_variables.throughfall
    model.config.enable_snow || ((used, unused) = (unused, used))
    used .= rain
    unused .= 1000
    model.surface_energy_variables.potential_evaporation .= evaporation_demand
    model.surface_energy_variables.soil_potential_evaporation .= evaporation_demand

    # The same order as in `update!`
    mGV.update_transpiration!(model)
    mGV.update_soil!(model)
    return model.soil_variables
end

"Each cell value, and the tile values that it is the sum of."
const CELL_AND_TILE_VALUES = (
    :moisture => :tile_moisture, :evaporation => :tile_evaporation,
    :infiltration => :tile_infiltration, :surface_runoff => :tile_surface_runoff,
    :subsurface_runoff => :tile_subsurface_runoff, :interlayer_drainage => :tile_interlayer_drainage,
)

@testset "Tiles do not affect each other" begin
    @testset "a tile in a mixed cell is the same as that tile alone in a cell" begin
        vegetation_area = [0.5, 0.3, 0.2]  # two types of plants, and bare soil
        filling, rain = [0.3, 0.9, 0.6], [0, 40, 10]
        mixed = new_soil_model(; vegetation_area, filling)
        alone = [new_soil_model(; vegetation_area = 1:3 .== type, filling = filling[type]) for type in 1:3]
        for day in 1:10
            soil = simulate_soil_water_day!(mixed; rain)
            for type in 1:3
                soil_alone = simulate_soil_water_day!(alone[type]; rain = rain[type])
                for (_, name) in CELL_AND_TILE_VALUES
                    # Not exactly equal: the CPU may round differently for another number of tiles
                    @test getfield(soil, name)[type, :] ≈ getfield(soil_alone, name)[1, :] atol = 1.0e-3  # [mm]
                end
            end
        end
        # setup: the tiles do differ
        @test allunique(round.(mixed.soil_variables.tile_moisture[:, 1]; digits = 1))
    end

    @testset "rain on one tile, snow model $(enable_snow ? "on" : "off")" for enable_snow in (true, false)
        dry = simulate_soil_water_day!(new_soil_model(; enable_snow))
        wet = simulate_soil_water_day!(new_soil_model(; enable_snow); rain = [0, 20, 0])
        added = vec(sum(wet.tile_moisture .- dry.tile_moisture; dims = 2))
        @test added[2] > 10
        @test added[[1, 3]] == [0, 0]
        @test wet.tile_infiltration[2] + wet.tile_surface_runoff[2] ≈ 20
        @test wet.tile_infiltration[[1, 3]] == [0, 0]
    end
end

@testset "Plants take water from their own soil" begin
    # Two equal types of plants and bare soil. The wilting point is at a filling of 0.25
    plants = (; canopy_coverage = [0.8, 0.8, 0], lai = [4, 4, 0])
    function transpiration_of_tiles(filling)
        model = new_soil_model(; plants..., filling)
        simulate_soil_water_day!(model)
        return vec(sum(model.canopy_variables.transpiration_layers; dims = 2))
    end
    wet_and_dry, dry_and_wet = transpiration_of_tiles([0.8, 0.25, 0.8]), transpiration_of_tiles([0.25, 0.8, 0.8])
    @test wet_and_dry[1] > 0.5
    @test wet_and_dry[2:3] == [0, 0]  # at the wilting point, and bare soil
    @test dry_and_wet[2] ≈ wet_and_dry[1]
    @test dry_and_wet[[1, 3]] == [0, 0]

    @testset "the soil loses what the cell transpires" begin
        # The plants differ, and one tile is dry enough for the two layers to share the demand
        band_area, vegetation_area = [0.25, 0.75], [0.5, 0.3, 0.2]
        model = new_soil_model(; band_area, vegetation_area, filling = [0.8, 0.35, 0.5, 0.5, 0.7, 0.9])
        simulate_soil_water_day!(model)
        area = vec(vegetation_area * band_area')
        uptake = sum(area .* vec(sum(model.canopy_variables.transpiration_layers; dims = 2)))
        # Nothing else evaporates: then the total is the transpiration
        model.soil_variables.evaporation .= 0
        mGV.update_total_evapotranspiration!(model)
        @test uptake > 0.5
        @test model.surface_energy_variables.total_evapotranspiration[1] ≈ uptake rtol = 1.0e-6
    end
end

@testset "Cell values are the area-weighted sums of the tiles" begin
    # Two bands and three vegetation types, all of different size
    band_area, vegetation_area = [0.25, 0.75], [0.5, 0.3, 0.2]
    model = new_soil_model(; band_area, vegetation_area, filling = [0.3, 0.5, 0.7, 0.9, 0.95, 0.6])
    soil = simulate_soil_water_day!(model; rain = [5, 10, 20, 40, 80, 60])
    area = vec(vegetation_area * band_area')
    @test sum(area) ≈ 1
    for (cell_name, tile_name) in CELL_AND_TILE_VALUES
        cell_value, tile_value = getfield(soil, cell_name), getfield(soil, tile_name)
        for layer in axes(tile_value, 2)
            @testset "$cell_name, layer $layer" begin
                @test cell_value[1, layer] ≈ sum(area .* tile_value[:, layer]) rtol = 1.0e-6
                # setup: the tiles differ, so a wrong weight would show
                @test maximum(tile_value[:, layer]) > 1.05 * minimum(tile_value[:, layer])
            end
        end
    end
end

@testset "Water balance of every tile over 60 days" begin
    # Random soils and weather: no tile gains or loses water, and the moisture stays between the
    # residual and the maximum. Layer 1 may end just below the residual (0.008 mm was measured):
    # when the soil evaporates all its available water, a little still drains on the same day.
    n = 500
    random = Xoshiro(114)
    random_between(low, high, size...) = low .+ (high - low) .* rand(random, Float32, size...)
    maximum_moisture = random_between(0.3f0, 0.5f0, n, 3) .* Float32[100 500 1500]  # [mm]
    n_tiles = 6n
    model = new_soil_model(
        n; band_area = [0.25, 0.75], filling = random_between(0.2f0, 1, n_tiles, 3),
        maximum_moisture,
        critical_moisture = random_between(0.5f0, 0.7f0, n, 3) .* maximum_moisture,
        wilting_point = random_between(0.2f0, 0.4f0, n, 3) .* maximum_moisture,
        residual_moisture = random_between(0, 0.15f0, n, 3) .* maximum_moisture,
        hydraulic_conductivity = random_between(50, 3000, n, 3), campbell_n = random_between(4, 20, n, 3),
        nijssen_infilt_b = random_between(0.01f0, 0.5f0, n), nijssen_nonlin_reservoir = random_between(1, 30, n),
    )
    (; tile_moisture, tile_evaporation, tile_surface_runoff, tile_subsurface_runoff) = model.soil_variables
    (; transpiration_layers) = model.canopy_variables
    residual = model.soil_parameters.residual_moisture[model.tiles.cell, :]
    full = maximum_moisture[model.tiles.cell, :]
    water(moisture) = vec(sum(Float64, moisture; dims = 2))

    largest_error = 0.0
    for day in 1:60
        before = water(tile_moisture)
        rain = random_between(0, 80, n_tiles) .* (rand(random, n_tiles) .< 0.3)
        simulate_soil_water_day!(model; rain, evaporation_demand = random_between(0, 10, n_tiles))
        lost = tile_evaporation .+ water(transpiration_layers) .+ tile_surface_runoff .+ tile_subsurface_runoff
        largest_error = max(largest_error, maximum(abs, water(tile_moisture) .- before .- (rain .- lost)))
        @test all(residual .- 0.05f0 .<= tile_moisture .<= full .+ 1.0f-3)  # [mm]
        # setup: all the fluxes take part
        @test all(flux -> any(>(0.1), flux), (tile_evaporation, transpiration_layers, tile_surface_runoff, tile_subsurface_runoff))
    end
    @test largest_error < 0.01  # [mm], 7 times the largest rounding error that was measured
end

@testset "Dividing the moisture of a cell over its tiles" begin
    # Two cells, each with three tiles that cover 0.5, 0.3 and 0.2 of it
    area = [0.5, 0.3, 0.2]
    filling = [0.2, 0.5, 0.9, 0.4, 0.4, 0.6]
    full = Float32[40 200 600]
    "Set layer 2 of cell 1 to `share` of the maximum, and return the moisture of the tiles before and after."
    function divide(share; filling = filling)
        model = new_soil_model(2; vegetation_area = area, filling)
        (; moisture, tile_moisture) = model.soil_variables
        before = copy(tile_moisture)
        moisture[1, 2] = share * full[2]
        mGV.divide_moisture_over_tiles!(model)
        # The other layers and the other cell do not change
        @test tile_moisture[:, [1, 3]] ≈ before[:, [1, 3]]
        @test tile_moisture[4:6, 2] ≈ before[4:6, 2]
        return before[1:3, 2], tile_moisture[1:3, 2]
    end
    current = sum(area .* filling[1:3])  # 0.43

    @testset "added water fills the same share of the empty space" begin
        before, after = divide(0.7)
        @test sum(area .* after) ≈ 0.7 * full[2] rtol = 1.0e-6
        filled = (after .- before) ./ (full[2] .- before)
        @test filled ≈ fill((0.7 - current) / (1 - current), 3)
    end
    @testset "removed water is the same share of the water" begin
        before, after = divide(0.2)
        @test sum(area .* after) ≈ 0.2 * full[2] rtol = 1.0e-6
        @test after ./ before ≈ fill(0.2 / current, 3)
    end
    @testset "a full, an empty and an unchanged cell" begin
        @test divide(1)[2] ≈ fill(full[2], 3)
        @test divide(0)[2] == zeros(3)
        before, after = divide(current)
        @test after ≈ before
    end
    @testset "starting from full or empty tiles" begin
        @test divide(0.5; filling = 1)[2] ≈ fill(0.5 * full[2], 3)
        @test divide(0.5; filling = 0)[2] ≈ fill(0.5 * full[2], 3)
    end
end
