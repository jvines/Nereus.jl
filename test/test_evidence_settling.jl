# Tempered reporting flags settling; the convergence-stop policy is unchanged.
#
# On HD 32564 (HARPS, five Keplerians, 39 rungs to β = 0, pt_emcee) the β = 1
# chain passed R-hat after 2250 recorded steps and `convergence_stop` ended the
# run while the rungs at β ≈ 0.1-0.3 were still climbing: H+ read 5 below bridge,
# and the first and second halves of the recorded steps read 1.8 apart. The run
# keeps H+ from each half (`_evidence_halves`), `_tempered_quotable` flags a
# ladder whose halves disagree by more than `TEMPERED_SETTLE_TOL`, and
# `convergence_stop` waits for them on a ladder that reaches β = 0.
#
# Exact tempered draws (the Gaussian in a box of test_evidence_gaussian.jl) give
# the settled case; the same draws with the middle rungs' log L pulled down in
# the first half of the blocks, as walkers that have not yet climbed into the
# mode would read, give the unsettled one.
using Test, Nereus, Random
using Nereus: EvidenceAccumulator, EvidenceBlocks, update_evidence!, hybrid_evidence,
              _evidence_halves, _evidence_from, _tempered_quotable, _tempered_settled,
              _result_tempered_quotable, _with_halves, TEMPERED_SETTLE_TOL

function _es_coord(rng, β, L)
    β == 0 && return L * (2rand(rng) - 1)
    σ = 1 / sqrt(β)
    if σ <= L
        while true
            z = σ * randn(rng); abs(z) <= L && return z
        end
    else
        while true
            u = L * (2rand(rng) - 1); rand(rng) <= exp(-u^2 / (2σ^2)) && return u
        end
    end
end

# Blocks of `len` steps, `nb` of them, recording from step 1. `pull(t, b)` is
# added to rung t's log L in block b.
function _es_blocks(betas; nb = 40, len = 50, d = 2, L = 10.0, seed = 1,
                    pull = (t, b) -> 0.0)
    rng = MersenneTwister(seed)
    eb = EvidenceBlocks(len, Int[], EvidenceAccumulator[])
    logL = zeros(length(betas))
    for b in 1:nb
        push!(eb.start, 1 + (b - 1) * len)
        push!(eb.acc, EvidenceAccumulator(length(betas)))
        for _ in 1:len
            for (t, β) in enumerate(betas)
                r2 = sum(_es_coord(rng, β, L)^2 for _ in 1:d)
                logL[t] = -r2 / 2 - d / 2 * log(2π) + pull(t, b)
            end
            update_evidence!(eb.acc[end], logL, betas)
        end
    end
    return eb
end

const _ES_BETAS = vcat(10 .^ range(0, -4; length = 15), 0.0)
const _ES_TRUTH = -2 * log(20.0)

@testset "tempered evidence while the rungs settle" begin
    @testset "the rule" begin
        @test _tempered_settled((NaN, NaN)) == (true, "")
        @test _tempered_settled((-10.0, -10.0 + TEMPERED_SETTLE_TOL / 2))[1]
        ok, why = _tempered_settled((-464.3, -462.5))
        @test !ok && occursin("still settling", why) && occursin("1.8", why)
        sw = fill(0.5, length(_ES_BETAS) - 1)
        @test _tempered_quotable(_ES_BETAS, sw)[1]
        @test _tempered_quotable(_ES_BETAS, sw; halves = (-6.0, -6.2))[1]
        ok, why = _tempered_quotable(_ES_BETAS, sw; halves = (-8.0, -6.0))
        @test ok && occursin("still settling", why)
        # The ladder checks still come first.
        ok, why = _tempered_quotable(_ES_BETAS[1:end-1], sw[1:end-1]; halves = (-8.0, -6.0))
        @test ok && occursin("still settling",why)
    end

    @testset "settled: the halves agree with each other and the truth" begin
        eb = _es_blocks(_ES_BETAS)
        h = _evidence_halves(eb, 1, _ES_BETAS)
        @test all(isfinite, h)
        @test abs(h[2] - h[1]) < TEMPERED_SETTLE_TOL / 2
        @test all(abs.(h .- _ES_TRUTH) .< 0.5)
        # The whole run is the run's own accumulator, not the halves combined.
        full = hybrid_evidence(_evidence_from(eb, 1, length(_ES_BETAS)), _ES_BETAS)[1]
        @test abs(full - _ES_TRUTH) < 0.5
        # Blocks before `from` are left out; fewer than four blocks give no halves.
        @test _evidence_halves(eb, eb.start[end - 2], _ES_BETAS) === (NaN, NaN)
        @test all(isfinite, _evidence_halves(eb, eb.start[11], _ES_BETAS))
    end

    @testset "unsettled: the middle rungs still climbing in the first half" begin
        mid = findall(β -> 1e-3 < β < 0.5, _ES_BETAS)
        pull = (t, b) -> (t in mid && b <= 20) ? -10.0 * (21 - b) / 20 : 0.0
        eb = _es_blocks(_ES_BETAS; pull)
        h = _evidence_halves(eb, 1, _ES_BETAS)
        @test h[2] - h[1] > TEMPERED_SETTLE_TOL      # low first, as on HD 32564
        @test abs(h[2] - _ES_TRUTH) < 0.5
        sw = fill(0.5, length(_ES_BETAS) - 1)
        ok, why = _tempered_quotable(_ES_BETAS, sw; halves = h)
        @test ok && occursin("still settling", why)

        # Through a result, as the summary and fit_health read it.
        rep = _with_halves(Nereus.evidence_report(_evidence_from(eb, 1, length(_ES_BETAS)),
                                                  _ES_BETAS), h)
        res = (betas = _ES_BETAS, acceptance_swap = sw, evidence = rep)
        ok, why = _result_tempered_quotable(res)
        @test ok && occursin("still settling", why)
        ev = Nereus._evidence_summary(res, -1.0)
        @test haskey(ev,"ss") && occursin("still settling",ev["tempered_check"]["why"])
        # A report without halves (the other samplers) is judged as before.
        old = Nereus.EvidenceReport(rep.ti, rep.ti_plus, rep.ss_plus, rep.hybrid,
                                    rep.hybrid_beta_star)
        @test old.halves === (NaN, NaN)
        @test _result_tempered_quotable((betas = _ES_BETAS, acceptance_swap = sw,
                                         evidence = old))[1]
    end

    @testset "pt_emcee keeps the halves and gates convergence_stop on them" begin
        Random.seed!(20261201)
        n = 40
        t0 = sort!(300 .* rand(n))
        t = t0 .+ 2_460_000.0   # full BJD_TDB
        rv = 30.0 .* sin.(2π .* t0 ./ 5.1) .+ 2.0 .* randn(n)
        tg = build_target(
            planets = (b = (P = LogUniformPrior(4.9, 5.3), K = LogUniformPrior(1.0, 90.0),
                            sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                            Mo = UniformPrior(0.0, 2pi)),),
            rv = (SIM = (data = (t = t, rv = rv, rv_err = fill(2.0, n)),
                         sigma = LogUniformPrior(0.5, 5.0)),))
        betas = vcat(10 .^ range(0, -6; length = 11), 0.0)
        r = sample_pt_emcee(tg, tg.data; betas, n_temps = length(betas), n_walkers = 24, n_burnin = 400,
                            n_steps = 2400, seed = 5, show_progress = false,
                            bridge_headline = false, convergence_stop = true,
                            rhat_threshold = 1.05, tail_ess_threshold = 100,
                            n_converged_checks = 2, diag_every = 200)
        h = r.evidence.halves
        @test all(isfinite, h)
        if r.stop.stopped == "converged"
            @test abs(h[2] - h[1]) <= TEMPERED_SETTLE_TOL
        end
        ok, why = _result_tempered_quotable(r)
        @test ok
        abs(h[2]-h[1]) <= TEMPERED_SETTLE_TOL || @test occursin("still settling",why)
    end
end
