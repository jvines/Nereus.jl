# Three findings from 24-rung TIC 275647095 joint fits (pt_emcee, adapt_ladder):
#  1. the adaptive ladder never equalised: pt_emcee moved its rungs on the swap
#     acceptance of the adaptation window's LAST step alone, with the Vousden
#     update; the hottest pair swapped at 0.003 through burn-in and sampling.
#     It now counts the whole window and uses the barrier update by default, as
#     transdim_pt_emcee does (src/samplers/ladder_adapt.jl).
#  2. the reported swap rates counted from step 1, so fit_health's
#     tempering_ladder judged the ladder the draws were taken with by burn-in
#     swaps on other rungs. They now count the kept draws (pt_emcee,
#     transdim_pt_emcee, pt_whitening).
#  3. a posterior at a physical floor of 0 (a dilution at 0.003 on U(0, 1), a
#     circular fit's b_k1) failed prior_rail. A floor of 0 is a value the
#     quantity takes: fit_health, the science tables and the MAP agree now.
using Test, Nereus, Random, Statistics, MCMCChains
const NK = Nereus

_fh_check(r, k) = only(c for c in r.checks if c.name === k)

@testset "kept-draw swap counts" begin
    acc = [50.0, 10.0]; prop = [100, 100]
    @test NK._swap_phase(acc, prop, [0.0, 0.0], [0, 0]) === (acc, prop)
    @test NK._swap_phase(acc, prop, [5.0, 1.0], [10, 10]) == ([5.0, 1.0], [10, 10])
    @test NK._swap_rates([5.0, 0.0], [10, 0]) == [0.5, 0.0]

    # A checkpoint from before the counts existed: rebuilt from the per-step
    # history, rows b_end + 1 : step0, each step proposing n swaps per pair.
    hist = [0.1 0.9; 0.2 0.8; 0.3 0.7; 0.5 0.5]
    a = zeros(2); p = zeros(Int, 2)
    NK._swap_kept_restore!(a, p, (; accept_swap = [1.0, 1.0]), hist, 2, 4, 20)
    @test p == [40, 40]
    @test a ≈ [(0.3 + 0.5) * 20, (0.7 + 0.5) * 20]
    NK._swap_kept_restore!(a, p, (; accept_swap_s = [3.0, 4.0], propose_swap_s = [7, 7]),
                           hist, 2, 4, 20)
    @test a == [3.0, 4.0] && p == [7, 7]
end

Random.seed!(7)
const _KS_N = 60
const _KS_T0 = 2_460_000.0
const _KS_T = _KS_T0 .+ sort!(400 .* rand(_KS_N))
const _KS_RV = 40.0 .* sin.(2π .* (_KS_T .- _KS_T0) ./ 4.23) .+ 1.5 .* randn(_KS_N)
_ks_target() = build_target(
    planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(10.0, 90.0),
                    sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                    Mo = UniformPrior(0.0, 2pi)),),
    rv = (SIM = (data = (t = _KS_T, rv = _KS_RV, rv_err = fill(1.5, _KS_N)),
                 sigma = LogUniformPrior(0.5, 10.0)),))

@testset "pt_emcee: reported swaps are the kept draws'" begin
    nb = 200
    tg = _ks_target()
    r = sample_pt_emcee(tg, tg.data; n_temps = 6, n_walkers = 20, n_steps = 400,
                        n_burnin = nb, seed = 3, adapt_ladder = true,
                        show_progress = false, bridge_headline = false)
    S = r.ladder.swap_rate
    @test vec(mean(S[(nb + 1):end, :]; dims = 1)) ≈ r.acceptance_swap atol = 1e-12
    # and not the whole run's, which includes the adaptation
    @test !(vec(mean(S; dims = 1)) ≈ r.acceptance_swap)
end

@testset "pt_emcee: the adaptive ladder equalises the swaps" begin
    # A ladder down to β = 1e-7 on 60 points: geometric spacing leaves the hot
    # pairs, where log L spans ~10⁵, swapping far below the cold ones.
    nb = 1500
    run(adapt; method = :barrier) = (tg = _ks_target();
        sample_pt_emcee(tg, tg.data; n_temps = 8, n_walkers = 24, n_steps = nb + 300,
                        n_burnin = nb, seed = 5, beta_min = 1e-7, adapt_ladder = adapt,
                        ladder_adapt_method = method,
                        show_progress = false, bridge_headline = false))
    fixed = run(false); adapted = run(true)
    sf, sa = fixed.acceptance_swap, adapted.acceptance_swap
    @test minimum(sa) > minimum(sf)
    @test maximum(sa) - minimum(sa) < maximum(sf) - minimum(sf)
    @test minimum(sa) > 0.5 * mean(sa)
    @test adapted.betas[1] == 1.0 && adapted.betas[end] == fixed.betas[end]
    @test issorted(adapted.betas; rev = true)
    @test_throws ArgumentError run(true; method = :nope)
end

@testset "a physical floor of 0 is a value, not a rail" begin
    @test at_physical_floor("b_k1", 0.0)
    @test at_physical_floor("dilution_TESS_Sector_99_S99", 0.0)
    @test at_physical_floor("e_k2", 0.0)
    @test !at_physical_floor("b_k1", 0.1)              # the user's bound: checked
    @test !at_physical_floor("offset_TESS", 0.0)       # no physical floor
    @test !at_physical_floor("gamma_HARPS", 0.0)

    rng = MersenneTwister(5)
    arr = zeros(2000, 2, 4)
    for k in 1:4
        arr[:, 1, k] .= abs.(0.004 .* randn(rng, 2000))   # dilution piled at 0
        arr[:, 2, k] .= abs.(0.05 .* randn(rng, 2000))    # b near 0: >5% within 1%
    end
    ch = Chains(arr, [:dilution_TESS_Sector_99_S99, :b_k1])
    pb = Dict(:dilution_TESS_Sector_99_S99 => (0.0, 1.0), :b_k1 => (0.0, 1.0))
    rail = _fh_check(assess_fit(ch; prior_bounds = pb), :prior_rail)
    @test rail.status === :ok
    @test occursin("physical floor", rail.message)
    @test occursin("b_k1", rail.message) && occursin("dilution_TESS_Sector_99_S99", rail.message)

    # The same draws against a lower bound the user chose are a rail.
    arr2 = copy(arr); arr2[:, 2, :] .+= 0.1
    ch2 = Chains(arr2, [:dilution_TESS_Sector_99_S99, :b_k1])
    pb2 = Dict(:dilution_TESS_Sector_99_S99 => (0.0, 1.0), :b_k1 => (0.1, 1.0))
    rail2 = _fh_check(assess_fit(ch2; prior_bounds = pb2), :prior_rail)
    @test rail2.status === :fail
    @test occursin("b_k1", rail2.message)
    @test occursin("physical floor", rail2.message)     # the dilution still named
    # The upper bound is still a rail.
    arr3 = copy(arr); arr3[:, 2, :] .= 1 .- arr[:, 2, :]
    rail3 = _fh_check(assess_fit(Chains(arr3, [:dilution_TESS_Sector_99_S99, :b_k1]);
                                 prior_bounds = pb), :prior_rail)
    @test rail3.status === :fail

    # The science tables' flag agrees.
    @test NK._railed([0.0, 0.3], 0.0, 1.0; floor_ok = true) == (false, "")
    @test NK._railed([0.0, 0.3], 0.0, 1.0) == (true, "lower")
end

include(joinpath(@__DIR__, "fixtures", "easy_rv_target.jl"))
@testset "pt_emcee: adapt_ladder default adapts the built ladder only" begin
    # Short burn-in: enough for the barrier update to move the rungs.
    run(; kw...) = (tg = _ks_target();
        sample_pt_emcee(tg, tg.data; n_temps = 5, n_walkers = 16, n_steps = 150,
                        n_burnin = 100, seed = 3, beta_min = 1e-4,
                        show_progress = false, bridge_headline = false, kw...))
    geo = [1e-4^(i / 4) for i in 0:4]
    @test run().betas != geo                                   # default: adapted
    @test run(adapt_ladder = false).betas == geo
    mine = [1.0, 0.5, 0.1, 0.01, 1e-4]
    @test run(betas = mine).betas == mine                      # explicit betas kept
    @test run(betas = mine, adapt_ladder = true).betas != mine
end
