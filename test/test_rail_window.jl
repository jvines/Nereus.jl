# A Gaussian prior truncated far in its own tail ("positive", [0, 1e10]) has no
# wall at that bound. Measured over the full [0, 1e10], the rail checks' 1%
# margin was 10⁸, so HIP 7143's astrometry-only fit (0.9.20) failed prior_rail
# on "P_k1: median railed at lower bound (median 36.36, bound 0.0)" and the
# same for M_pri at 1.298. `rail_window` gives the prior's bulk and its walls.
using Test, Nereus, Random, MCMCChains
const NK = Nereus

_rw_check(r) = only(c for c in r.checks if c.name === :prior_rail)

@testset "rail_window" begin
    # far-tail guards: no wall, bulk of ±6σ
    lo, hi, wl, wh = rail_window(NormalPrior(36.36, 0.5, 0.0, 1e10))
    @test !wl && !wh && lo ≈ 36.36 - 3 && hi ≈ 36.36 + 3
    # a Gaussian against its physical floor: the bound is a wall
    lo, hi, wl, wh = rail_window(NormalPrior(0.05, 0.1, 0.0, 1.0))
    @test wl && !wh && lo == 0.0 && hi ≈ 0.65
    @test rail_window(NormalPrior(0.5, 0.1, 0.0, 1.0)) == (0.0, 1.0, true, true)
    # an untruncated Gaussian: its bulk, no walls
    @test rail_window(NormalPrior(1.0, 2.0))[3:4] == (false, false)
    # anything else: its own bounds, both walls
    @test rail_window(UniformPrior(6.0, 24.0)) == (6.0, 24.0, true, true)
    @test rail_window(LogUniformPrior(0.1, 3000.0)) == (0.1, 3000.0, true, true)
    # a sampled window replaces the bounds
    @test rail_window(UniformPrior(0.0, 2pi), -1.0pi, 1.0pi) == (-1.0pi, 1.0pi, true, true)
end

@testset "fit_health: a far-tail bound is not a rail" begin
    rng = MersenneTwister(3)
    arr = zeros(2000, 2, 4)
    for k in 1:4
        arr[:, 1, k] .= 36.36 .+ 0.5 .* randn(rng, 2000)      # P on N(36.36, 0.5)
        arr[:, 2, k] .= 1.298 .+ 0.09 .* randn(rng, 2000)     # M_pri on N(1.3, 0.09)
    end
    ch = Chains(arr, [:P_k1, :M_pri])
    pri = Dict(:P_k1 => NormalPrior(36.36, 0.5, 0.0, 1e10),
               :M_pri => NormalPrior(1.3, 0.09, 0.0, 1e6))
    # what the runner passed until now: the bounds, every side a wall
    old = assess_fit(ch; prior_bounds = Dict(k => bounds(v) for (k, v) in pri))
    @test _rw_check(old).status === :fail
    # (P_k1's lower bound is also its physical floor, so the floor exemption
    # caught it -- and named a 36 d period "at a physical floor of 0")
    @test occursin("M_pri: median railed at lower bound", _rw_check(old).message)
    # the runner now: the bulk and the walls
    w = Dict(k => rail_window(v) for (k, v) in pri)
    r = assess_fit(ch; prior_bounds = Dict(k => v[1:2] for (k, v) in w),
                   walls = Dict(k => v[3:4] for (k, v) in w))
    @test _rw_check(r).status === :ok
    @test !occursin("P_k1", _rw_check(r).message) && !occursin("M_pri", _rw_check(r).message)

    # A wall still rails: a draw piled at a Gaussian's NONZERO bound inside its bulk.
    arr = zeros(2000, 1, 4)
    for k in 1:4
        arr[:, 1, k] .= 0.3 .+ abs.(0.002 .* randn(rng, 2000))
    end
    pe = NormalPrior(0.35, 0.1, 0.3, 1.0)
    lo, hi, wl, wh = rail_window(pe)
    r = assess_fit(Chains(arr, [:P_k1]); prior_bounds = Dict(:P_k1 => (lo, hi)),
                   walls = Dict(:P_k1 => (wl, wh)))
    @test _rw_check(r).status === :fail
end

@testset "science tables: a far-tail bound is not a rail" begin
    lo, hi, wl, wh = rail_window(NormalPrior(36.36, 0.5, 0.0, 1e10))
    @test NK._railed((34.9, 37.8), 0.0, 1e10) == (true, "lower")       # before
    @test NK._railed((34.9, 37.8), lo, hi; walls = (wl, wh)) == (false, "")
    lo, hi, wl, wh = rail_window(NormalPrior(0.35, 0.1, 0.3, 1.0))
    @test NK._railed((0.3, 0.31), lo, hi; walls = (wl, wh)) == (true, "lower")
end
