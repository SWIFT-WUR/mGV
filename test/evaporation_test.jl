using Test
using mGV
using KernelAbstractions

# Evaporation over forest (#159): the aerodynamic resistance of tall vegetation, the
# evaporation of water on the leaves, and the potential evaporation of the soil between
# the plants. Also the aerodynamic resistance of the ground (#172). All inputs are made by
# hand; no model or input data is needed.

"""
Aerodynamic resistance (s/m) of the overstory, `Ra[1]` in VIC's `CalcAerodynamic.c`,
written out separately from mGV in VIC's names and in Float64. `ref_height` is the
height of the wind forcing above the ground.
"""
function vic_overstory_resistance(Z0_Upper, d_Upper, n, U, ref_height)
    K2 = 0.4^2
    Height = d_Upper / 0.67  # calc_veg_height
    Zw = 1.5 * Height - 0.5 * d_Upper
    Ra = log((ref_height - d_Upper) / Z0_Upper) / K2 *
        (
        Height / (n * (Zw - d_Upper)) * (exp(n * (1 - (d_Upper + Z0_Upper) / Height)) - 1) +
            (Zw - Height) / (Zw - d_Upper) +
            log((ref_height - d_Upper) / (Zw - d_Upper))
    )
    return Ra / U
end

@testset "Aerodynamic resistance of tall vegetation matches VIC" begin
    n = 0.5f0  # an input of the formula here, not a parameter value
    for height in (15.0f0, 20.0f0, 30.0f0), wind in (1.0f0, 4.0f0)
        d = 0.67f0 * height
        z0 = 0.123f0 * height
        # VIC takes the wind 10 m above the canopy when the displacement height is 10 m or more
        ref_height = Float64(d) + 10 + Float64(z0)
        expected = vic_overstory_resistance(Float64(z0), Float64(d), Float64(n), Float64(wind), ref_height)
        @test mGV.overstory_resistance(z0, d, n, wind) ≈ expected rtol = 1.0e-6
    end

    # A fixed value, in case the reference above and the model change together
    @test mGV.overstory_resistance(2.46f0, 13.4f0, n, 1.0f0) ≈ 10.1794 rtol = 1.0e-3

    # The resistance is inversely proportional to the wind speed
    @test mGV.overstory_resistance(2.46f0, 13.4f0, n, 4.0f0) ≈
        mGV.overstory_resistance(2.46f0, 13.4f0, n, 1.0f0) / 4 rtol = 1.0e-6
end

"""
The largest relative error of the elements of `values`. Unlike `≈` on arrays, an error in a small
element counts as much as one in a large element.
"""
largest_error(values, expected) = maximum(abs.(values ./ expected .- 1))

"""
Aerodynamic resistance (s/m) between the ground and the air, `Ra_used[0]` in VIC's
`func_surf_energy_bal.c`, written out separately from mGV in VIC's names and in Float64. The
share `fcanopy` of the ground is under the vegetation, the rest is soil with roughness `rough`.

mGV differs from VIC on purpose in two ways, and the reference follows mGV there:
  - the displacement height is 0.67 of the vegetation height, where `CalcAerodynamic.c` has 0.63
  - the wind is measured 10 m above the canopy over all tall vegetation, where VIC does this
    only for a displacement height of 10 m or more
The soil has no displacement height; in VIC it is 0.67 / 0.123 times its roughness (5 mm).
"""
function vic_ground_resistance(Z0, d, overstory, rough, fcanopy, TSurf, Tair, wind)
    # CalcAerodynamic.c: wind at 2 m, and resistance in neutral air
    function calc_aerodynamic(Z0, d, ref_height, wind)
        wind_2m = wind * log((2 + Z0) / Z0) / log((ref_height - d) / Z0)
        Z = 2 + (1 / 0.67 - 1) * d
        resistance = log(Z / Z0) * log(Z / (0.1 * Z0)) / 0.4^2 / wind
        return wind_2m, resistance
    end

    # StabilityCorrection.c
    function stability_correction(Z, d, Wind, Z0)
        TMean = (TSurf + Tair) / 2 + 273.15
        Ri = 9.81 * (Tair - TSurf) * (Z - d) / (TMean * Wind^2)
        RiLimit = (Tair + 273.15) / (TMean * (log((Z - d) / Z0) + 5))
        Ri = min(Ri, RiLimit)
        return Ri > 0 ? (1 - Ri / 0.2)^2 : sqrt(1 - 16 * max(Ri, -0.5))
    end

    # Under the vegetation; for trees the stability is that of the 2 m above the soil
    ref_height = overstory ? d + 10 + Z0 : 10
    U, Ra = calc_aerodynamic(Z0, d, ref_height, wind)
    Ra_veg = Ra / (overstory ? stability_correction(2, 0, U, rough) : stability_correction(ref_height, d, U, Z0))

    # The soil in the gaps, with the wind that the vegetation slowed down
    U_bare, Ra_bare = calc_aerodynamic(rough, 0, 10, U)
    Ra_bare /= stability_correction(10, 0, U_bare, rough)

    return 1 / (fcanopy / Ra_veg + (1 - fcanopy) / Ra_bare)
end

@testset "Aerodynamic resistance of the ground matches VIC" begin
    soil_roughness = 0.001f0
    tair = 15.0f0
    # The roughness length and displacement height of vegetation in the input data [m]
    @testset "$name" for (name, z0, d, is_tall) in (
            ("bare soil", soil_roughness, 0.0f0, false),
            ("grass", 0.0615f0, 0.335f0, false),
            ("crops", 0.246f0, 1.34f0, false),
            ("shrubs", 0.615f0, 3.35f0, false),
            ("larch", 1.845f0, 10.05f0, true),
            ("forest", 3.69f0, 20.1f0, true),
        )
        # Colder ground (stable air), equal temperatures (neutral) and warmer ground (unstable),
        # up to where the Richardson number reaches its limits
        cases = [
            (coverage, tair + warmer, tair, wind)
                for coverage in (0.0f0, 0.3f0, 0.7f0, 1.0f0),
                warmer in (-20, -5, -1, 0, 1, 5, 20),
                wind in (0.1f0, 1.0f0, 3.0f0, 10.0f0)
        ]
        resistance = [mGV.ground_resistance(z0, d, is_tall, soil_roughness, case...) for case in cases]
        expected = [
            vic_ground_resistance(Float64(z0), Float64(d), is_tall, Float64(soil_roughness), Float64.(case)...)
                for case in cases
        ]
        # The largest rounding error of these cases is 3.8e-7
        @test largest_error(resistance, expected) < 5.0e-6
    end

    # A fixed value, in case the reference above and the model change together
    @test mGV.ground_resistance(0.246f0, 1.34f0, false, soil_roughness, 1.0f0, 10.0f0, tair, 3.0f0) ≈
        137.61 rtol = 1.0e-3
end

@testset "Canopy cover and the resistance of the ground" begin
    # Crops, with the ground 5 °C colder than the air
    crops(coverage; soil_roughness = 0.001f0) =
        mGV.ground_resistance(0.246f0, 1.34f0, false, soil_roughness, coverage, 10.0f0, 15.0f0, 3.0f0)
    no_cover, full_cover = crops(0.0f0), crops(1.0f0)
    @test no_cover > 4 * full_cover  # setup: the two differ, so a wrong average would show

    # Without gaps in the canopy, the roughness of the soil does not matter
    @test crops(1.0f0; soil_roughness = 0.01f0) == full_cover
    @test !(crops(0.5f0; soil_roughness = 0.01f0) ≈ crops(0.5f0))

    # The conductances (1 / resistance) are averaged, not the resistances
    coverage = [0.25f0, 0.5f0, 0.75f0]
    conductance = coverage ./ full_cover .+ (1 .- coverage) ./ no_cover
    @test largest_error(1 ./ crops.(coverage), conductance) < 1.0e-6
end

@testset "Every tile gets its own aerodynamic resistances (kernel)" begin
    # One cell, three tiles; the first two have the same roughness and displacement height:
    #   1: tall vegetation (overstory), 2: low vegetation, 3: bare soil
    z0 = [0.615f0, 0.615f0, 0.0f0]
    d = [3.35f0, 3.35f0, 0.0f0]
    overstory = [1.0f0, 0.0f0, 0.0f0]
    n = fill(0.5f0, 3)
    bare_roughness = [0.01f0]
    tsurf = [15.0f0, 10.0f0, 13.0f0]  # per tile
    tair = [12.0f0]
    wind = [3.0f0]
    cell = Int32[1, 1, 1]
    veg = Int32[1, 2, 3]
    nveg = 3  # the last vegetation type is bare soil

    coverage = [0.7f0, 0.4f0, 0.0f0]  # only used by the ground resistance
    ra = zeros(Float32, 3)
    ground_ra = zeros(Float32, 3)
    mGV.aerodynamic_resistance_kernel!(CPU())(
        ra, ground_ra, z0, d, bare_roughness, overstory, n, coverage, tsurf, tair, wind, cell, veg, nveg; ndrange = 3
    )

    @test ra[1] ≈ mGV.overstory_resistance(z0[1], d[1], n[1], wind[1]) rtol = 1.0e-6
    # The log law with stability correction, with the floors and bounds of the kernel
    (; WIND_HEIGHT, VON_KARMAN, G, T_FREEZE, RI_CR) = mGV.Constants
    @test ra[2] ≈ mGV.aerodynamic_kernel(
        z0[2], d[2], tsurf[2], tair[1], wind[1], WIND_HEIGHT, VON_KARMAN, G, T_FREEZE, RI_CR,
        1.0f-3, 1.0f-2, 0.1f0, 9.901f-5, 1.0f0, 1.0f5
    ) rtol = 1.0e-6
    @test !(ra[1] ≈ ra[2])  # the test is meaningful: the two formulas differ here

    # The ground: the bare soil tile has the roughness of the soil
    ground_z0 = [z0[1], z0[2], bare_roughness[1]]
    expected(t; is_tall = t == 1, coverage = coverage[t], tsurf = tsurf[t]) = mGV.ground_resistance(
        ground_z0[t], d[t], is_tall, bare_roughness[1], coverage, tsurf, tair[1], wind[1]
    )
    @test largest_error(ground_ra, expected.(1:3)) < 1.0e-6
    # The test is meaningful: one value of the other tile already gives another resistance
    mixed_up = [
        expected(1; is_tall = false) expected(1; coverage = coverage[2]) expected(1; tsurf = tsurf[2])
        expected(2; is_tall = true) expected(2; coverage = coverage[1]) expected(2; tsurf = tsurf[1])
    ]
    @test minimum(abs.(mixed_up ./ expected.(1:2) .- 1)) > 0.1
end

@testset "The psychrometric constant follows the air pressure" begin
    # 1013 / 0.622 * pressure [Pa] / latent heat, worked out by hand for 0 °C (2.501e6 J/kg):
    # at sea level, and at about 5500 m where the pressure is half of that
    @test mGV.calculate_gamma.([101.325f0, 50.0f0], 2.501f6) ≈ [65.981, 32.559] rtol = 2.0e-5
end

"""
Potential evaporation (mm/day) of one vegetated tile in one cell, from
`potential_evaporation_kernel!`. Resistances in s/m, `lai` per tile area, radiation in W/m².
"""
function tile_potential_evaporation(;
        for_soil = false, rmin = 100.0f0, rarc = 25.0f0, ra = 30.0f0, lai = 3.0f0,
        coverage = 0.8f0, rad_atten = 0.5f0, radiation = 150.0f0,
    )
    pe = zeros(Float32, 1)
    mGV.potential_evaporation_kernel!(CPU())(
        pe,
        [20.0f0],   # air temperature [°C]
        [95.0f0],   # surface pressure [kPa]
        [1.2f0],    # vapour pressure [kPa], below saturation at 20 °C
        [radiation], [ra], [rarc], [rmin], [lai], [coverage], [rad_atten],
        for_soil,
        Int32[1, 2],  # cell 1 has tile 1
        Int32[1],     # vegetation type
        2;            # nveg: the tile is not bare soil
        ndrange = 1
    )
    return pe[1]
end

@testset "Water on the leaves evaporates with the architectural resistance counted once" begin
    ra, rarc, rmin, lai = 30.0f0, 25.0f0, 100.0f0, 3.0f0
    # Potential evaporation with the canopy resistance (what canopy_evap_physics gets), and
    # without it: VIC's penman(ra, rc = 0, rarc) for wet leaves
    pe_rc = tile_potential_evaporation(; rmin, rarc, ra, lai)
    pe_wet = tile_potential_evaporation(; rmin = 0.0f0, rarc, ra, lai)
    @test pe_wet > pe_rc > 0  # the test is meaningful

    # Full leaves and plenty of rain: the leaves evaporate the whole step at the wet rate.
    # Counting rarc a second time, as ra / (ra + rarc), would give 0.55 of it.
    evap, wet_fraction = mGV.canopy_evap_physics(
        1.0f0, 1.0f0, pe_rc, ra, rarc, 1000.0f0, lai, 20.0f0, 95.0f0, rmin
    )
    @test wet_fraction == 1
    @test evap ≈ pe_wet rtol = 1.0e-6
end

@testset "Potential evaporation of the soil between the plants (kernel)" begin
    @testset "no canopy resistance and an architectural resistance of 100 s/m" begin
        soil = tile_potential_evaporation(; for_soil = true, coverage = 0.0f0)
        # The same as vegetation without canopy resistance (rmin = 0) and rarc = 100 s/m
        vegetation = tile_potential_evaporation(; rmin = 0.0f0, rarc = 100.0f0, coverage = 0.0f0)
        @test soil ≈ vegetation rtol = 1.0e-6
    end

    @testset "only the radiation through the canopy" begin
        c, lai, k, radiation = 0.6f0, 2.4f0, 0.5f0, 150.0f0
        # The share through the gaps and through the leaves; LAI per canopy area is 2.4 / 0.6 = 4
        through = 1 - c + c * exp(-k * lai / c)
        soil = tile_potential_evaporation(; for_soil = true, coverage = c, lai, rad_atten = k, radiation)
        # The same as soil with no canopy, given the radiation that comes through
        no_canopy = tile_potential_evaporation(; for_soil = true, coverage = 0.0f0, lai, radiation = through * radiation)
        @test soil ≈ no_canopy rtol = 1.0e-6
        # The test is meaningful: the full radiation gives more
        @test tile_potential_evaporation(; for_soil = true, coverage = 0.0f0, lai, radiation) > 1.1 * soil
    end

    @testset "the vegetation keeps the canopy resistance and the full radiation" begin
        with_canopy = tile_potential_evaporation(; coverage = 0.6f0, rad_atten = 0.5f0)
        without_canopy = tile_potential_evaporation(; coverage = 0.0f0, rad_atten = 0.0f0)
        @test with_canopy == without_canopy
        @test with_canopy < tile_potential_evaporation(; rmin = 0.0f0)  # the canopy resistance counts
    end

    @testset "vegetation without leaves evaporates as bare soil" begin
        soil = tile_potential_evaporation(; for_soil = true, coverage = 0.0f0)
        # The smallest and largest architectural resistance of leafless plants in the Mekong data [s/m]
        rarc = [2.0f0, 50.0f0]
        without_leaves = [tile_potential_evaporation(; lai = 0.0f0, rarc = r) for r in rarc]
        @test without_leaves ≈ [soil, soil] rtol = 1.0e-6
        # The test is meaningful: with their own resistance, these plants would evaporate more
        own_resistance = [tile_potential_evaporation(; rmin = 0.0f0, rarc = r) for r in rarc]
        @test all(own_resistance .> 1.3 * soil)
        # With leaves, the resistance of the plant does count
        @test tile_potential_evaporation(; rarc = 2.0f0) > 1.3 * tile_potential_evaporation(; rarc = 50.0f0)
    end
end
