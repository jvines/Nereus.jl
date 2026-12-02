# A burn-in that leaves nothing to record is refused up front, naming the
# sampler and both values, instead of failing in the summary with an empty-data
# error from `quantile` (src/samplers/burnin_check.jl).
using Test
using Nereus
using Random

Random.seed!(5)
const _BG_N = 20
const _BG_TREL = sort!(100 .* rand(_BG_N))
const _BG_T = _BG_TREL .+ 2_460_000.0     # full BJD_TDB
const _BG_RV = 30.0 .* sin.(2π .* _BG_TREL ./ 4.23) .+ randn(_BG_N)
const _BG_TG = build_target(
    planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(10.0, 90.0),
                    sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                    Mo = UniformPrior(0.0, 2pi)),),
    rv = (SIM = (data = (t = _BG_T, rv = _BG_RV, rv_err = fill(1.5, _BG_N)),
                 sigma = LogUniformPrior(0.5, 10.0)),))

function _bg_msg(f)
    err = try f(); nothing catch e; e end
    return err isa ArgumentError ? err.msg : err
end

@testset "burn-in guard" begin
    # pt_emcee: the default burn-in (2000) against n_steps = 1500, the report.
    m = _bg_msg(() -> sample_pt_emcee(_BG_TG, _BG_TG.data; n_steps = 1500,
                                      n_temps = 2, n_walkers = 12, show_progress = false))
    @test m isa String && occursin("pt_emcee", m) && occursin("2000", m) && occursin("1500", m)
    @test _bg_msg(() -> sample_pt_emcee(_BG_TG, _BG_TG.data; n_steps = 100, n_burnin = 100,
                                        n_temps = 2, n_walkers = 12, show_progress = false)) isa String
    # Thinning that leaves no recorded step.
    @test _bg_msg(() -> sample_pt_emcee(_BG_TG, _BG_TG.data; n_steps = 110, n_burnin = 100,
                                        thin = 20, n_temps = 2, n_walkers = 12,
                                        show_progress = false)) isa String

    m = _bg_msg(() -> sample_transdim_pt_emcee(_BG_TG, _BG_TG.data;
            td = TransDimConfig(max_kplanet = 2), n_steps = 1500, n_temps = 2,
            n_walkers = 12, show_progress = false))
    @test m isa String && occursin("transdim_pt_emcee", m) && occursin("1500", m)

    m = _bg_msg(() -> sample_pt_whitening(_BG_TG, _BG_TG.data; n_steps = 300, n_burnin = 500,
                                          n_temps = 2, n_walkers = 12, show_progress = false))
    @test m isa String && occursin("pt_whitening", m) && occursin("500", m)

    # ensemble: n_burnin counts saved (thinned) draws.
    m = _bg_msg(() -> sample_ensemble(_BG_TG; n_steps = 200, n_burnin = 100, thinning = 2,
                                      show_progress = false))
    @test m isa String && occursin("ensemble", m) && occursin("100", m)
    @test _bg_msg(() -> sample_ensemble(_BG_TG; n_steps = 500, n_burnin = 1000,
                                        show_progress = false)) isa String

    # ess: n_samples counts the draws after the burn-in, so only n_samples < 1 is empty.
    m = _bg_msg(() -> sample_ess(_BG_TG, _BG_TG.data; n_samples = 0, n_burnin = 10))
    @test m isa String && occursin("ess", m) && occursin("n_samples = 0", m)

    # nuts: the warm start's pt_emcee pre-search.
    m = _bg_msg(() -> sample_nuts(_BG_TG; warm_steps = 100, warm_burnin = 200,
                                  n_chains = 1, n_warmup = 10, n_samples = 10, progress = false))
    @test m isa String && occursin("nuts", m) && occursin("200", m)
end
