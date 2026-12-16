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
        grid_parameters = (; snow_band_area_fraction = band_fraction),
        forcing_variables = (;
            air_temperature = per_cell(20), vapor_pressure = per_cell(1.2), shortwave_down = per_cell(250),
            surface_pressure = per_cell(95.6),  # [kPa], at about 500 m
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

const TILE_VALUES = (
    :tile_moisture, :tile_evaporation, :tile_infiltration,
    :tile_surface_runoff, :tile_subsurface_runoff, :tile_interlayer_drainage,
)
const CELL_VALUES = (
    :moisture, :evaporation, :infiltration,
    :surface_runoff, :subsurface_runoff, :interlayer_drainage,
)

"The soil variables `names` in one matrix: a row per tile (cell), a column per variable and layer."
as_matrix(soil, names) = reduce(hcat, [getfield(soil, name) for name in names])

@testset "Tiles do not affect each other" begin
    # Two types of plants and bare soil: together in one cell, and each alone in a cell
    vegetation_area, filling, rain = [0.5, 0.3, 0.2], [0.3, 0.9, 0.6], [0, 40, 10]
    mixed = new_soil_model(; vegetation_area, filling)
    alone = [new_soil_model(; vegetation_area = 1:3 .== type, filling = filling[type]) for type in 1:3]
    for day in 1:10
        simulate_soil_water_day!(mixed; rain)
        foreach((model, water) -> simulate_soil_water_day!(model; rain = water), alone, rain)
    end
    tiles_together = as_matrix(mixed.soil_variables, TILE_VALUES)
    tiles_alone = reduce(vcat, [as_matrix(model.soil_variables, TILE_VALUES) for model in alone])
    # Not exactly equal: the CPU may round differently for another number of tiles
    @test tiles_together ≈ tiles_alone atol = 1.0e-3  # [mm]
    @test allunique(round.(tiles_together[:, 1]; digits = 1))  # setup: the tiles do differ

    @testset "rain on one tile, snow model $(enable_snow ? "on" : "off")" for enable_snow in (true, false)
        soil = simulate_soil_water_day!(new_soil_model(; enable_snow); rain = [0, 20, 0])
        @test soil.tile_infiltration .+ soil.tile_surface_runoff ≈ [0, 20, 0]
    end
end

@testset "Plants take water from their own soil" begin
    "Water that the plants take from the soil of each tile [mm]."
    uptake(model) = vec(sum(model.canopy_variables.transpiration_layers; dims = 2))

    # Two equal types of plants and bare soil. The wilting point is at a filling of 0.25
    function uptake_for(filling)
        model = new_soil_model(; canopy_coverage = [0.8, 0.8, 0], lai = [4, 4, 0], filling)
        simulate_soil_water_day!(model)
        return uptake(model)
    end
    wet_and_dry = uptake_for([0.8, 0.25, 0.8])
    @test wet_and_dry[1] > 0.5
    @test wet_and_dry == [wet_and_dry[1], 0, 0]
    @test uptake_for([0.25, 0.8, 0.8]) ≈ [0, wet_and_dry[1], 0]

    # The soil loses what the cell transpires, also with different plants and two bands
    band_area, vegetation_area = [0.25, 0.75], [0.5, 0.3, 0.2]
    model = new_soil_model(; band_area, vegetation_area, filling = [0.8, 0.35, 0.5, 0.5, 0.7, 0.9])
    simulate_soil_water_day!(model)
    model.soil_variables.evaporation .= 0  # so that the total is only the transpiration
    mGV.update_total_evapotranspiration!(model)
    area = vec(vegetation_area * band_area')
    @test model.surface_energy_variables.total_evapotranspiration[1] ≈ sum(area .* uptake(model)) rtol = 1.0e-6
end

@testset "Cell values are the area-weighted sums of the tiles" begin
    # Two bands and three vegetation types, all of different size
    band_area, vegetation_area = [0.25, 0.75], [0.5, 0.3, 0.2]
    model = new_soil_model(; band_area, vegetation_area, filling = [0.3, 0.5, 0.7, 0.9, 0.95, 0.6])
    soil = simulate_soil_water_day!(model; rain = [5, 10, 20, 40, 80, 60])
    area = vec(vegetation_area * band_area')
    tiles, cell = as_matrix(soil, TILE_VALUES), as_matrix(soil, CELL_VALUES)
    @test all(isapprox.(cell, area' * tiles; rtol = 1.0e-6))
    # setup: the tiles differ in every variable, so a wrong weight would show
    @test all(maximum(tiles; dims = 1) .> 1.05 .* minimum(tiles; dims = 1))
end

@testset "Water balance of every tile over 60 days" begin
    # Random soils and weather: no tile gains or loses water, and the moisture stays between the
    # residual and the maximum
    n = 500
    n_tiles = 6n
    random = Xoshiro(114)
    random_between(low, high, size...) = low .+ (high - low) .* rand(random, Float32, size...)
    maximum_moisture = random_between(0.3f0, 0.5f0, n, 3) .* Float32[100 500 1500]  # [mm]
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

    balance_error, below_residual, above_maximum = 0.0, 0.0, 0.0  # the largest of all days [mm]
    largest_fluxes = zeros(4)
    for day in 1:60
        before = water(tile_moisture)
        rain = random_between(0, 80, n_tiles) .* (rand(random, n_tiles) .< 0.3)
        simulate_soil_water_day!(model; rain, evaporation_demand = random_between(0, 10, n_tiles))
        fluxes = hcat(tile_evaporation, water(transpiration_layers), tile_surface_runoff, tile_subsurface_runoff)
        change = water(tile_moisture) .- before
        balance_error = max(balance_error, maximum(abs, change .- (rain .- water(fluxes))))
        below_residual = max(below_residual, maximum(residual .- tile_moisture))
        above_maximum = max(above_maximum, maximum(tile_moisture .- full))
        largest_fluxes = max.(largest_fluxes, vec(maximum(fluxes; dims = 1)))
    end
    @test balance_error < 0.01  # 7 times the largest rounding error that was measured
    # Layer 1 may end just below the residual (0.008 mm was measured): when the soil evaporates
    # all its available water, a little still drains on the same day
    @test below_residual < 0.05
    @test above_maximum < 1.0e-3
    @test all(>(1), largest_fluxes)  # setup: all the fluxes take part
end

@testset "Dividing the moisture of a cell over its tiles: $name" for (name, filling, share) in (
        # filling: of the three tiles in layer 2 before, as a share of the maximum
        # share: the new moisture of the cell, which had 0.43 of the maximum in the first three
        ("water added", [0.2, 0.5, 0.9], 0.7), ("water removed", [0.2, 0.5, 0.9], 0.2),
        ("unchanged", [0.2, 0.5, 0.9], 0.43), ("from empty to full", [0, 0, 0], 1), ("from full to empty", [1, 1, 1], 0),
    )
    # Two equal cells. Only layer 2 of the first one gets a new value
    area, full = [0.5, 0.3, 0.2], 200
    model = new_soil_model(2; vegetation_area = area, filling = [filling; filling])
    (; moisture, tile_moisture) = model.soil_variables
    expected = Float64.(tile_moisture)
    current = sum(area .* filling)
    expected[1:3, 2] .= full .* if share > current
        filling .+ (1 .- filling) .* (share - current) / (1 - current)  # the same share of the empty space
    else
        filling .* share / current  # the same share of the water
    end
    moisture[1, 2] = share * full
    mGV.divide_moisture_over_tiles!(model)
    @test tile_moisture ≈ expected atol = 1.0e-3  # [mm]
end
