# transit_init: walkers of a joint fit start at the BLS solution of the light
# curve, not at prior draws that miss a narrow transit basin.
#
# The light curve copies the situation it was written for (CoRoT-7 b, CoRoT
# LRa01): windows of ±0.15 d round 60 transits of a 1.3 d planet, a shallow
# box (8e-4 at 4e-4 per point), and a period prior (σ = 2e-3 d, a joint fit's
# widened ephemeris) 100 times wider than the light curve's own constraint,
# with φ_c uniform.

using Nereus
using Nereus: NormalPrior, UniformPrior
using Random
using Statistics
using Test

const _TI_P = 1.3
const _TI_TC = 2_459_000.5
const _TI_DEPTH = 8e-4
const _TI_DUR = 0.08

function _ti_lc(; depth = _TI_DEPTH, seed = 3)
    rng = MersenneTwister(seed)
    t = Float64[]
    for n in 0:59
        append!(t, _TI_TC + n * _TI_P .+ collect(-0.15:(10 / 1440):0.15))
    end
    f = 1.0 .+ 4e-4 .* randn(rng, length(t))
    for i in eachindex(t)
        ph = t[i] - _TI_TC; ph -= _TI_P * round(ph / _TI_P)
        abs(ph) < _TI_DUR / 2 && (f[i] -= depth)
    end
    return Dict("CoRoT" => (t = t, flux = f, flux_err = fill(4e-4, length(t))))
end

_ti_pri() = Dict{String,Any}("P_k1" => NormalPrior(_TI_P + 1e-3, 2e-3, _TI_P - 0.05, _TI_P + 0.05),
                             "rr_k1" => UniformPrior(0.005, 0.5))

_ti_target(lc = _ti_lc()) =
    Nereus._target_from([Dict{String,Any}("source" => "PM", "data" => lc)], 1;
                        priors = _ti_pri(), time_anchor = :phic, M_s = 1.0, R_s = 1.0)

# Distance in days from the transit times of a (P, Tc) to the true ones, at the
# middle of the light curve.
function _ti_tc_err(P, Tc)
    tm = _TI_TC + 30 * _TI_P
    a = Tc + P * round((tm - Tc) / P)
    return abs(a - tm)
end

# Match the transit cycle at the middle, then track that same ephemeris over
# all 60 observed transits. Its timing error is linear in epoch, so the first
# and last epochs bound the error throughout the light curve.
function _ti_baseline_err(P, Tc)
    tm = _TI_TC + 30 * _TI_P
    a = Tc + P * round((tm - Tc) / P)
    offset = a - tm
    drift = P - _TI_P
    return max(abs(offset - 30 * drift), abs(offset + 29 * drift))
end

@testset "transit_init" begin
    tg = _ti_target()
    @test tg.params.config.parametrization.time === :phic

    @testset "plan: the BLS solution of the light curve" begin
        plan = Nereus.transit_init_plan(tg.params, tg.data)
        @test length(plan) == 1
        p = plan[1]
        @test p.k == 1 && p.time === :phic
        @test abs(p.P - _TI_P) < 2e-5               # the prior's σ is 2e-3
        @test _ti_tc_err(p.P, p.Tc) < 0.01           # the transit lasts 0.08 d
        @test abs(p.rr - sqrt(_TI_DEPTH)) / sqrt(_TI_DEPTH) < 0.3
        @test p.snr > 7
        @test p.pos_r > 0
    end

    @testset "draws: every start in the transit basin, inside the prior" begin
        plan = Nereus.transit_init_plan(tg.params, tg.data)
        pri = tg.params.layout.unfrozen_priors
        p = plan[1]
        tref = tg.params.config.parametrization.t_ref_c
        rng = MersenneTwister(7)
        errs = Float64[]
        jitters = Float64[]
        jpos = findfirst(==("jitter_CoRoT"), tg.params.layout.unfrozen_names)
        @test jpos !== nothing
        @test pri[jpos].dist isa Nereus.HalfCauchy
        scale = median(tg.data.flux_err)
        @test pri[jpos].dist.scale ≈ scale
        for _ in 1:200
            x = Nereus._draw_from_prior(tg, rng)
            jitter = x[jpos]
            Nereus._transit_init_draw!(x, plan, pri, rng)
            @test x[jpos] === jitter
            push!(jitters, jitter)
            P = x[p.pos_P]; phic = x[p.pos_t]
            lo, hi = Nereus.bounds(pri[p.pos_t])
            @test lo <= phic <= hi
            push!(errs, _ti_tc_err(P, Nereus.phic_to_tc(phic, P, tref)))
        end
        @test maximum(errs) < _TI_DUR / 2
        @test 0.5 * scale < median(jitters) < 2 * scale
        # Prior draws, for contrast: most miss the transit entirely.
        rng = MersenneTwister(7)
        miss = count(1:200) do _
            x = Nereus._draw_from_prior(tg, rng)
            _ti_tc_err(x[p.pos_P], Nereus.phic_to_tc(x[p.pos_t], x[p.pos_P], tref)) > _TI_DUR / 2
        end
        @test miss > 150
    end

    @testset "no transit, no RV-only planet: no start" begin
        flat = _ti_lc(; depth = 0.0)
        tf = _ti_target(flat)
        plan = @test_logs (:warn, r"transit_init: no transit") match_mode = :any Nereus.transit_init_plan(tf.params, tf.data)
        @test isempty(plan)
        rv = Nereus._target_from([Dict{String,Any}("source" => "RV",
                                   "data" => Dict("H" => (t = collect(0.0:1.0:30.0) .+ _TI_TC,
                                                          rv = zeros(31), rv_err = ones(31))))], 1;
                                 priors = Dict{String,Any}("P_k1" => UniformPrior(2.0, 5.0)))
        @test isempty(Nereus.transit_init_plan(rv.params, rv.data))
    end

    @testset "ephemeris basin includes the full baseline" begin
        # This ephemeris matches the middle exactly but misses the first and
        # last transits: a midpoint-only check cannot detect its period drift.
        drifting_P = _TI_P + _TI_DUR / 30
        middle_Tc = _TI_TC + 30 * _TI_P
        @test _ti_tc_err(drifting_P, middle_Tc) == 0.0
        @test _ti_baseline_err(drifting_P, middle_Tc) > _TI_DUR / 2
    end

    @testset "pt_emcee: walkers start and stay on the transit" begin
        kw = (n_temps = 4, n_walkers = 32, n_steps = 300, n_burnin = 150, thin = 1,
              seed = 11, show_progress = false)
        r = sample_pt_emcee(tg, tg.data; kw..., transit_init = true)
        ch = r.chains
        P = vec(Array(ch[:P_k1])); phic = vec(Array(ch[:phic_k1]))
        tref = tg.params.config.parametrization.t_ref_c
        Tc = [Nereus.phic_to_tc(phic[i], P[i], tref) for i in eachindex(P)]
        e = [_ti_tc_err(P[i], Tc[i]) for i in eachindex(P)]
        baseline_e = [_ti_baseline_err(P[i], Tc[i]) for i in eachindex(P)]
        # The physical transit fit stays inside every observed transit.
        @test quantile(baseline_e, 0.95) < _TI_DUR / 2
        # Period uncertainty stays below one observing cadence of accumulated
        # timing error across the full baseline.
        cadence = median(diff(tg.data.t_phot))
        baseline = last(tg.data.t_phot) - first(tg.data.t_phot)
        @test quantile(abs.(P .- _TI_P), 0.95) * baseline / _TI_P < cadence
        @test quantile(e, 0.95) < _TI_DUR / 2
    end
end
