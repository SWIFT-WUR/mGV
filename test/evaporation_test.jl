using Test
using mGV
using KernelAbstractions

# Evaporation over forest (#159): the aerodynamic resistance of tall vegetation, the
# evaporation of water on the leaves, and the potential evaporation of the soil between
# the plants. All inputs are made by hand; no model or input data is needed.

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

@testset "Only tall vegetation gets the overstory resistance (kernel)" begin
    # One cell, two tiles with the same roughness and displacement height:
    #   1: tall vegetation (overstory), 2: low vegetation
    z0 = fill(2.46f0, 2)
    d = fill(13.4f0, 2)
    overstory = [1.0f0, 0.0f0]
    n = fill(0.5f0, 2)
    bare_roughness = [0.01f0]
    tsurf = fill(15.0f0, 2)  # per tile
    tair = [12.0f0]
    wind = [3.0f0]
    cell = Int32[1, 1]
    veg = Int32[1, 2]
    nveg = 3  # neither tile is bare soil

    coverage = zeros(Float32, 2)  # only used by the ground resistance
    ra = zeros(Float32, 2)
    ground_ra = zeros(Float32, 2)
    mGV.aerodynamic_resistance_kernel!(CPU())(
        ra, ground_ra, z0, d, bare_roughness, overstory, n, coverage, tsurf, tair, wind, cell, veg, nveg; ndrange = 2
    )

    @test ra[1] ≈ mGV.overstory_resistance(z0[1], d[1], n[1], wind[1]) rtol = 1.0e-6
    # The log law with stability correction, with the floors and bounds of the kernel
    (; WIND_HEIGHT, VON_KARMAN, G, T_FREEZE, RI_CR) = mGV.Constants
    @test ra[2] ≈ mGV.aerodynamic_kernel(
        z0[2], d[2], tsurf[2], tair[1], wind[1], WIND_HEIGHT, VON_KARMAN, G, T_FREEZE, RI_CR,
        1.0f-3, 1.0f-2, 0.1f0, 9.901f-5, 1.0f0, 1.0f5
    ) rtol = 1.0e-6
    @test !(ra[1] ≈ ra[2])  # the test is meaningful: the two formulas differ here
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
        [500.0f0],  # elevation [m]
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
        1.0f0, 1.0f0, pe_rc, ra, rarc, 1000.0f0, lai, 20.0f0, 500.0f0, rmin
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
end
