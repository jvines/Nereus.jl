using Test, Nereus, Random, Statistics, Serialization
using Nereus: Theta, TransDimState, period_jump_plan

function _tdpj_target(; max_k = 1, eccentric = false, shared = false, trap = false,
                        period_ranges = fill((5.0, 400.0), max_k))
    rng = MersenneTwister(73344)
    t = 2_460_000.0 .+ sort!(600.0 .* rand(rng, 80))
    rv = 6.0 .* cos.(2π .* (t .- 2_460_000.0) ./ 41.7 .+ 0.7) .+
         2.0 .* randn(rng, 80)
    # `trap`: a weaker 120 d signal, so one planet at 120 d is a real
    # secondary mode (ln L about 135 below the 41.7 d mode).
    trap && (rv .+= 3.0 .* cos.(2π .* (t .- 2_460_000.0) ./ 120.0 .+ 1.9))
    data = Data(t_rv = t, rv = rv, rv_err = fill(2.0, 80),
                rv_inst = shared ? repeat(1:2; inner = 40) : ones(Int, 80))
    priors = Dict{String,PriorSpec}()
    for k in 1:max_k
        priors["P_k$k"] = LogUniformPrior(period_ranges[k]...)
        priors["K_k$k"] = LogUniformPrior(0.5, 20.0)
        priors["Mo_k$k"] = UniformPrior(0.0, 2π)
        priors["sesinw_k$k"] = eccentric ? UniformPrior(-1.0, 1.0) : FixedPrior(0.0)
        priors["secosw_k$k"] = eccentric ? UniformPrior(-1.0, 1.0) : FixedPrior(0.0)
    end
    for name in (shared ? ["A+B"] : ["A"])
        priors["gamma_$name"] = UniformPrior(-100.0, 100.0)
    end
    for name in (shared ? ["A", "B"] : ["A"])
        priors["sigma_$name"] = FixedPrior(0.0)
    end
    params = Params(; max_kplanet = max_k, planet_modes = fill(RV_ONLY, max_k),
        data, instruments = InstrumentConfig(rv = shared ? ["A", "B"] : ["A"]),
        priors, M_s = 1.0, stability = :none,
        parametrization = Nereus.ParametrizationConfig(time = :Mo),
        sharing = shared ? Dict(:gamma => [["A", "B"]]) :
                           Dict{Symbol,Vector{Vector{String}}}())
    return NereusTarget(params, data)
end

_tdpj_config(n = 1) = TransDimConfig(; max_kplanet = n,
    birth_strategies = [PriorBirth()], birth_weights = [1.0])
_tdpj_run(tg; kw...) = Nereus.sample_transdim_pt_emcee(tg, tg.data; kw...)

@testset "transdim period jump: likelihood off preserves the prior" begin
    # Disjoint period ranges per slot, as in the HD 73344 set-up (and in
    # test_transdim_likelihood_off.jl): each active slot's period then has its
    # own log-uniform prior exactly.
    ranges = [(5.0, 40.0), (50.0, 400.0)]
    tg = _tdpj_target(max_k = 2, eccentric = true, period_ranges = ranges)
    r = _tdpj_run(tg; td = _tdpj_config(2), period_jump_prob = 0.5,
        likelihood_off = true, n_temps = 2, n_walkers = 32,
        n_steps = 8000, n_burnin = 1000, thin = 2, seed = 11,
        prune_stranded = false, show_progress = false)
    col(n) = vec(Array(r.chains[Symbol(n)]))
    k = col("n_planets")
    # Distinct slots: each is on independently with odds q/(1-q) = 1 times the
    # fraction π/4 of the (sesinw, secosw) square inside the unit disk, so
    # p(k) is binomial, ∝ (1, 2s, s²) with s = π/4.
    s = π / 4
    prior = [1, 2s, s^2] ./ (1 + 2s + s^2)
    for n in 0:2
        @test isapprox(mean(k .== n), prior[n + 1]; atol = 0.02)
    end
    for slot in 1:2
        lo, hi = ranges[slot]
        active = col("planet_active_$slot") .> 0.5
        u = log.(col("P_k$slot")[active] ./ lo) ./ log(hi / lo)
        @test length(u) > 1000
        for q in (0.1, 0.5, 0.9)
            @test isapprox(quantile(u, q), q; atol = 0.03)
        end
        @test sum(r.period_jump_proposed[:, slot]) > 0
        @test sum(r.period_jump_accepted[:, slot]) > 0
    end
end

@testset "transdim period jump: offset map reverses" begin
    for shared in (false, true)
        tg = _tdpj_target(; shared)
        th = Theta{Float64}(tg.params; td = TransDimState(max_planets = 1))
        Nereus.activate_planet!(th.td, 1)
        Nereus.set_param!(th, "P_k1", 120.0)
        Nereus.set_param!(th, "K_k1", 6.0)
        Nereus.set_param!(th, "Mo_k1", 0.7)
        plan = period_jump_plan(tg.params, tg.data) # no setup: harmonic kernel
        before = copy(th.values)
        # Choose two seeded harmonic draws whose ratios are inverses.
        r1 = MersenneTwister(17)
        probe = copy(r1)
        ratio = Nereus.ALIAS_RATIOS[rand(probe, 1:length(Nereus.ALIAS_RATIOS))]
        reverse_seed = findfirst(1:1000) do seed
            rng = MersenneTwister(seed)
            Nereus.ALIAS_RATIOS[rand(rng, 1:length(Nereus.ALIAS_RATIOS))] == inv(ratio)
        end
        @test reverse_seed !== nothing
        rv0, _ = Nereus.rv_predictions(th, tg.data)
        lq1 = Nereus._td_period_jump_propose!(th, 1, plan, tg.data, r1, true)
        rv1, _ = Nereus.rv_predictions(th, tg.data)
        @test abs(mean(rv1 .- rv0)) < 1e-12
        lq2 = Nereus._td_period_jump_propose!(th, 1, plan, tg.data,
                                            MersenneTwister(reverse_seed), true)
        gamma = unique(tg.params.layout.systemic.rv_gamma)
        @test isapprox(th.values[gamma], before[gamma]; atol = 1e-12, rtol = 0)
        @test th.values[tg.params.layout.planet_blocks[1].P] ≈ 120.0 atol = 1e-12
        @test lq1 + lq2 ≈ 0.0 atol = 1e-12
    end
end

@testset "transdim period jump: per-slot active cold reference" begin
    tg = _tdpj_target(max_k = 2, period_ranges = [(5.0, 30.0), (30.0, 400.0)])
    L = tg.params.layout; uf = L.unfrozen_idx
    ref = Theta{Float64}(tg.params; td = TransDimState(max_planets = 2))
    Nereus.set_unfrozen!(ref, Float64[Nereus.prior_centre(ps) for ps in L.unfrozen_priors])
    states = [TransDimState(max_planets = 2) for t in 1:2, w in 1:3]
    Nereus.activate_planet!(states[1, 1], 1)
    Nereus.activate_planet!(states[1, 1], 2)
    Nereus.activate_planet!(states[1, 2], 2)
    Nereus.activate_planet!(states[1, 3], 1)
    Nereus.activate_planet!(states[2, 3], 2) # hotter best walker is ignored
    x = reshape(repeat(ref.values[uf], 6), length(uf), 3, 2)
    x = permutedims(x, (3, 2, 1))
    dP = findfirst(==(L.planet_blocks[1].P), uf)
    x[1, 1, dP] = 15.0
    x[1, 3, dP] = 20.0
    lp = zeros(2, 3); ll = [1.0 2.0 100.0; 200.0 300.0 400.0]
    plan = period_jump_plan(tg.params, tg.data)
    Nereus._td_period_jump_refresh!(plan, ref, x, states, lp, ll, uf, tg.data)
    for (i, k) in enumerate(plan.planets)
        @test plan.setups[i] !== nothing
        @test plan.setups[i].log_x_min ≈ log(k == 1 ? 5.0 : 30.0)
        @test plan.setups[i].log_x_max ≈ log(k == 1 ? 30.0 : 400.0)
        best = k == 1 ? 3 : 2
        Nereus.copy_into!(ref.td, states[1, best])
        Nereus.set_unfrozen!(ref, view(x, 1, best, :))
        @test Nereus.content_hash(plan.setups[i]) ==
              Nereus.content_hash(Nereus._period_jump_setup(ref, k, tg.data))
    end
    saved = plan.setups[2]
    Nereus.deactivate_planet!(states[1, 1], 2)
    Nereus.deactivate_planet!(states[1, 2], 2)
    Nereus._td_period_jump_refresh!(plan, ref, x, states, lp, ll, uf, tg.data)
    @test plan.setups[2] === saved # no active cold walker: retain fixed setup
    @test Nereus._period_jump_refresh_due(101, 100)
    @test !Nereus._period_jump_refresh_due(151, 100)
end

@testset "transdim period jump: shifted offsets cannot be held" begin
    tg = _tdpj_target()
    kw = (td = _tdpj_config(1),
        n_temps = 1, n_walkers = 16, n_steps = 40, n_burnin = 20,
        burnin_hold = Dict("gamma_A" => 0.0), show_progress = false)
    @test_throws ArgumentError _tdpj_run(tg; kw..., period_jump_prob = 0.1)
    # Without the offset map, the period jump leaves the held gamma alone.
    mktempdir() do dir
        path = joinpath(dir, "held_gamma.jls")
        tg = _tdpj_target()
        _tdpj_run(tg; kw..., period_jump_prob = 0.1, offset_shift = false,
                  checkpoint = path, n_steps = 1)
        ck = open(deserialize, path)
        d = findfirst(==("gamma_A"), tg.params.layout.unfrozen_names)
        @test all(iszero, ck.state.state[:, :, d])
    end
end

@testset "transdim period jump: raw caches and active-set gating" begin
    tg = _tdpj_target(max_k = 2)
    L = tg.params.layout; uf = L.unfrozen_idx; nd = length(uf)
    th = Theta{Float64}(tg.params; td = TransDimState(max_planets = 2))
    Nereus.set_unfrozen!(th, Float64[Nereus.prior_centre(ps) for ps in L.unfrozen_priors])
    states = [TransDimState(max_planets = 2) for t in 1:2, w in 1:2]
    Nereus.activate_planet!(states[1, 1], 1)
    Nereus.activate_planet!(states[2, 1], 2)
    x = permutedims(reshape(repeat(th.values[uf], 4), nd, 2, 2), (3, 2, 1))
    for t in 1:2, w in 1:2, k in 1:2
        x[t, w, findfirst(==(L.planet_blocks[k].P), uf)] = 120.0
    end
    # A known raw target: log-uniform P and a nonconstant likelihood. This
    # detects stale cache writes and an erroneous extra flat-scale Jacobian.
    evalx(buf, t, w, slot) = (
        -sum(log(buf[findfirst(==(L.planet_blocks[k].P), uf)])
             for k in 1:2 if states[t, w].planet_active[k]; init = 0.0),
        -0.001 * sum(abs2, buf))
    lp = zeros(2, 2); ll = zeros(2, 2)
    for t in 1:2, w in 1:2
        lp[t, w], ll[t, w] = evalx(view(x, t, w, :), t, w, 1)
    end
    before = copy(x)
    pr = [Threads.Atomic{Int}(0) for _ in 1:2, _ in 1:2]
    ac = [Threads.Atomic{Int}(0) for _ in 1:2, _ in 1:2]
    plan = period_jump_plan(tg.params, tg.data) # harmonic proposal only
    rngs = [MersenneTwister(i) for i in 1:4]
    scratch = [th]; bufs = [zeros(nd)]
    for _ in 1:40
        Nereus._td_period_jump_sweep!(evalx, x, states, lp, ll, [1.0, 0.0],
            plan, tg.data, 1.0, rngs, bufs, scratch, uf, true, pr, ac)
        for t in 1:2, w in 1:2
            a, b = evalx(view(x, t, w, :), t, w, 1)
            @test lp[t, w] == a && ll[t, w] == b
        end
    end
    @test [p[] for p in pr] == [40 0; 0 40]
    @test sum(a[] for a in ac) > 0
    # At β=0 the log-uniform prior exactly cancels the harmonic Jacobian.
    @test ac[2, 2][] == 40
    @test x[:, 2, :] == before[:, 2, :] # walkers with no active planets
    for (t, inactive) in ((1, 2), (2, 1)), s in Nereus.planet_slot_indices(L.planet_blocks[inactive])
        d = findfirst(==(s), uf)
        d === nothing && continue
        @test x[t, 1, d] == before[t, 1, d]
    end
    @test states[1, 1].planet_active == [true, false]
    @test states[2, 1].planet_active == [false, true]
end

# Seed the full sampler through its checkpoint, as test_pt_emcee_stray_reset
# does. Both cases start every rung and walker in the same wrong period mode.
function _tdpj_seed_wrong!(path, prob, kw)
    tg = _tdpj_target(trap = true)
    _tdpj_run(tg; kw..., period_jump_prob = prob, n_steps = 1, checkpoint = path)
    ck = open(deserialize, path); s = ck.state
    th = Theta{Float64}(tg.params; td = TransDimState(max_planets = 1))
    strategy = Nereus.MoMSBirth(tg.params; rng = MersenneTwister(1))
    L = tg.params.layout; rng = MersenneTwister(120)
    for t in axes(s.state, 1), w in axes(s.state, 2)
        Nereus.activate_planet!(s.td_states[t, w], 1)
        Nereus.copy_into!(th.td, s.td_states[t, w])
        Nereus.set_unfrozen!(th, view(s.state, t, w, :))
        Nereus.set_param!(th, "P_k1", 120.0 + 0.02 * randn(rng))
        Nereus.set_param!(th, "K_k1", 3.0 + 0.1 * randn(rng))
        Nereus.set_param!(th, "Mo_k1", 0.7 + 0.01 * randn(rng))
        Nereus.set_param!(th, "gamma_A", 0.1 * randn(rng))
        s.state[t, w, :] .= th.values[L.unfrozen_idx]
        s.logπ[t, w] = Nereus.spike_slab_log_prior(th, strategy, kw.inclusion_prior)
        s.logL[t, w] = Nereus.rv_log_likelihood(th, tg.data)
    end
    @test all(abs.(s.state[:, :, findfirst(==("P_k1"), L.unfrozen_names)] .- 120) .< 0.1)
    # Discard the original prior-start proposal. The next burn-in refresh
    # builds the residual from these explicit starting positions.
    hasproperty(s, :pj_setups) && fill!(s.pj_setups, nothing)
    open(io -> serialize(io, ck), path, "w")
end

@testset "transdim period jump: escapes a wrong period mode" begin
    # Isolate within-model recovery: no death/birth escape route from the
    # one-planet P=120 starts (a real secondary mode). Variable-k invariance is tested above.
    td = TransDimConfig(max_kplanet = 1, transdim_fraction = 0.0,
        birth_strategies = [PriorBirth()], birth_weights = [1.0])
    kw = (td = td, inclusion_prior = 1.0 - 1e-12,
        n_temps = 2, betas = [1.0, 0.8], n_walkers = 24, n_burnin = 800,
        seed = 41, adapt_ladder = false, prune_stranded = false, show_progress = false)
    mktempdir() do dir
        fractions = Float64[]
        for prob in (0.1, 0.0)
            path = joinpath(dir, "wrong_$prob.jls")
            _tdpj_seed_wrong!(path, prob, kw)
            r = _tdpj_run(_tdpj_target(trap = true); kw..., period_jump_prob = prob,
                          n_steps = 1200, checkpoint = path, resume = true)
            @test mean(vec(Array(r.chains[:n_planets])) .== 1) > 0.999
            @test sum(r.planet_birth_proposed) == sum(r.planet_death_proposed) == 0
            P = vec(Array(r.chains[:P_k1]))
            push!(fractions, mean(abs.(P ./ 41.7 .- 1.0) .< 0.01))
            @test (sum(r.period_jump_proposed) > 0) == (prob > 0)
        end
        @test fractions[1] > 0.95
        @test fractions[2] < 0.9
    end
end

@testset "transdim period jump: runner defaults, overrides and validation" begin
    kw = Dict{String,Any}("n_temps" => 1, "n_walkers" => 16, "n_steps" => 50,
        "n_burnin" => 20, "show_progress" => false, "likelihood_off" => true,
        "checkpoint" => nothing, "stop_file" => nothing, "prune_stranded" => false)
    function dispatch(extra)
        tg = _tdpj_target()
        cfg = Dict("output_dir" => "unused", "transdim" => Dict("max_kplanet" => 1,
            "birth_strategies" => ["PriorBirth"], "birth_weights" => [1.0]),
            "sampler" => Dict("name" => "transdim_pt_emcee", "kwargs" => merge(kw, extra)))
        Nereus._dispatch_sampler(cfg, tg, tg.data, 17)
    end
    a = dispatch(Dict()); b = dispatch(Dict("period_jump_prob" => 0.1))
    off = dispatch(Dict("period_jump_prob" => 0))
    @test isequal(Array(a.chains), Array(b.chains))
    @test a.period_jump_proposed == b.period_jump_proposed
    @test sum(a.period_jump_proposed) > 0
    @test sum(off.period_jump_proposed) == 0
    tg = _tdpj_target()
    # run_job's documented transdim_fraction default is 0.3 (the API's is 0.2).
    direct = _tdpj_run(tg; td = TransDimConfig(; max_kplanet = 1, transdim_fraction = 0.3,
                          birth_strategies = [PriorBirth()], birth_weights = [1.0]),
                      seed = 17, period_jump_prob = 0,
                      (Symbol(k) => v for (k, v) in kw)...)
    @test isequal(Array(off.chains), Array(direct.chains))
    for bad in (-0.1, 1.1, Inf, NaN)
        @test_throws ArgumentError dispatch(Dict("period_jump_prob" => bad))
    end
end

@testset "transdim period jump: checkpoint continuation and identity" begin
    kw = (td = _tdpj_config(), n_temps = 2, n_walkers = 16, n_burnin = 60,
        period_jump_prob = 0.5, seed = 91, show_progress = false, prune_stranded = false)
    full = _tdpj_run(_tdpj_target(); kw..., n_steps = 120)
    mktempdir() do dir
        path = joinpath(dir, "period_jump.jls")
        _tdpj_run(_tdpj_target(); kw..., n_steps = 35, checkpoint = path)
        _tdpj_run(_tdpj_target(); kw..., n_steps = 85, checkpoint = path, resume = true)
        resumed = _tdpj_run(_tdpj_target(); kw..., n_steps = 120, checkpoint = path, resume = true)
        @test isequal(Array(full.chains), Array(resumed.chains))
        @test full.n_evals == resumed.n_evals
        @test full.period_jump_proposed == resumed.period_jump_proposed
        @test full.period_jump_accepted == resumed.period_jump_accepted
        @test_throws ArgumentError _tdpj_run(_tdpj_target(); kw..., n_steps = 140,
            checkpoint = path, resume = true, period_jump_prob = 0)
    end
end
