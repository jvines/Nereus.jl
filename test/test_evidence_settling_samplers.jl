# The half-run settling check in every tempering sampler besides pt_emcee
# (test_evidence_settling.jl): trans-dim pt_emcee, pt_whitening, pt_hmc and
# sample_pt. Each keeps the tempered value it quotes from the first and the
# second half of its recorded steps (`EvidenceReport.halves`) and refuses the
# tempered stack when they differ by more than `TEMPERED_SETTLE_TOL`; trans-dim
# pt_emcee's `convergence_stop` also waits for them on a ladder to β = 0.
#
# Small fits that do settle: the halves are there and agree, and the run's own
# quotability verdict follows them. The same report with its halves pulled
# apart is refused through the path that sampler uses.
using Test, Nereus, Random, Serialization
using Nereus: TransDimConfig, reset_transdim_caches!, TEMPERED_SETTLE_TOL, _with_halves,
              _result_tempered_quotable, _evidence_halves, _pt_hmc_tempered_ok

const _ESS_N = 40
const _ESS_T, _ESS_RV = let rng = MersenneTwister(20261202)
    t0 = sort!(300 .* rand(rng, _ESS_N))
    t0 .+ 2_460_000.0, 30.0 .* sin.(2π .* t0 ./ 5.1) .+ 2.0 .* randn(rng, _ESS_N)
end

_ess_target(; ecc = true) = build_target(
    planets = (b = (P = LogUniformPrior(4.9, 5.3), K = LogUniformPrior(1.0, 90.0),
                    sesinw = ecc ? UniformPrior(-1.0, 1.0) : 0.1,
                    secosw = ecc ? UniformPrior(-1.0, 1.0) : 0.1,
                    Mo = UniformPrior(0.0, 2pi)),),
    rv = (SIM = (data = (t = _ESS_T, rv = _ESS_RV, rv_err = fill(2.0, _ESS_N)),
                 sigma = LogUniformPrior(0.5, 5.0)),))

const _ESS_BETAS = vcat(10 .^ range(0, -6; length = 11), 0.0)

# The halves exist; and the run's verdict refuses exactly when they disagree
# (or for one of the ladder's own reasons, which come first).
function _ess_check_halves(h, ok, why)
    @test all(isfinite, h)
    settled = abs(h[2] - h[1]) <= TEMPERED_SETTLE_TOL
    @test ok == settled || occursin("swapped", why) || occursin("finite", why)
    ladder = occursin("swapped", why) || occursin("finite", why)
    (settled || ladder) || @test occursin("still settling", why)
end

# A result with the same report but its halves `gap` apart.
_ess_pulled(rep, gap) = _with_halves(rep, (rep.hybrid[1] - gap, rep.hybrid[1]))

@testset "settling check in every tempering sampler" begin
    @testset "transdim_pt_emcee" begin
        reset_transdim_caches!()
        tg = _ess_target()
        r = sample_transdim_pt_emcee(tg, tg.data; td = TransDimConfig(max_kplanet = 1),
                                     betas = _ESS_BETAS, n_temps = length(_ESS_BETAS),
                                     n_walkers = 32, n_burnin = 400, n_steps = 2400,
                                     seed = 5, show_progress = false,
                                     convergence_stop = true, rhat_threshold = 1.1,
                                     tail_ess_threshold = 50, n_converged_checks = 2,
                                     diag_every = 200)
        h = r.evidence_report.halves
        _ess_check_halves(h, _result_tempered_quotable(r)...)
        r.stop.stopped == "converged" && @test abs(h[2] - h[1]) <= TEMPERED_SETTLE_TOL
        bad = (betas = r.betas, acceptance_swap = fill(0.5, length(r.betas) - 1),
               evidence_report = _ess_pulled(r.evidence_report, 3.0))
        ok, why = _result_tempered_quotable(bad)
        @test !ok && occursin("still settling", why)
    end

    @testset "pt_whitening" begin
        tg = _ess_target()
        betas = vcat(10 .^ range(0, -6; length = 25), 0.0)
        r = sample_pt_whitening(tg, tg.data; betas, n_temps = length(betas), n_walkers = 32,
                                n_burnin = 400, n_steps = 1600, seed = 5,
                                show_progress = false)
        h = r.evidence.halves
        _ess_check_halves(h, _result_tempered_quotable(r)...)
        # Swap rates that pass, so the verdict turns on the halves alone.
        bad = (betas = r.betas, acceptance_swap = fill(0.5, length(r.betas) - 1),
               evidence = _ess_pulled(r.evidence, 3.0))
        ok, why = _result_tempered_quotable(bad)
        @test !ok && occursin("still settling", why)
    end

    @testset "pt_hmc" begin
        ch, lz, rep, ev = sample_pt_hmc(_ess_target(ecc = false); n_temps = 6,
                                        n_walkers_per_temp = 2, n_sweeps = 200,
                                        n_warmup = 60, n_pilot = 12, seed = 11,
                                        progress = false)
        h = rep.halves
        @test all(isfinite, h)
        # pt_hmc quotes SS+, and its halves are SS+ too.
        @test abs((h[1] + h[2]) / 2 - rep.ss_plus[1]) < 3.0
        ok, why = _pt_hmc_tempered_ok(rep, ev.betas, ev.swap_acc, 0.05)
        _ess_check_halves(h, ok, why)
        ok, why = _pt_hmc_tempered_ok(_with_halves(rep, (h[2] - 3.0, h[2])),
                                      ev.betas, ev.swap_acc, 0.0)
        @test !ok && occursin("still settling", why)
    end

    @testset "sample_pt" begin
        tg = _ess_target()
        path = joinpath(mktempdir(), "pt.jls")
        chains, lz = sample_pt(tg; n_rounds = 8, n_chains = 8, seed = 3,
                               show_report = false, checkpoint = path)
        @test size(chains, 1) > 0
        # The blocks the halves come from go into the checkpoint, so a resumed
        # run keeps them; there are enough of them to split.
        st = open(deserialize, path).state
        @test hasproperty(st, :evidence_blocks)
        eb = st.evidence_blocks
        @test length(eb.acc) >= 4
        @test sum(a.n[1] for a in eb.acc) == st.evidence.n[1]
        betas = [((i - 1) / 7)^2 for i in 1:8]       # sample_pt's ladder, 8 chains
        h = _evidence_halves(eb, 0, betas; est = :ti_plus)
        @test all(isfinite, h)
        # Unsettled halves (TI+, as sample_pt quotes) refuse the ladder.
        ok, why = Nereus._tempered_quotable(betas, fill(0.5, 7); halves = (h[2] - 3.0, h[2]))
        @test !ok && occursin("still settling", why)
    end

    @testset "_evidence_halves: estimator choice" begin
        @test_throws ArgumentError _evidence_halves(Nereus.EvidenceBlocks(1), 0,
                                                    [1.0, 0.0]; est = :ti)
    end
end
