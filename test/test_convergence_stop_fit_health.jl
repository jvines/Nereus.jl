using Test, Nereus, Random, MCMCChains

_convcheck(r) = only(c for c in r.checks if c.name === :convergence)

@testset "convergence_stop uses fit-health reporting draws" begin
    target = build_target(planets = (b = (P = UniformPrior(1.0, 20.0),
                                          K = FixedPrior(1.0),
                                          sesinw = FixedPrior(0.0),
                                          secosw = FixedPrior(0.0),
                                          Mo = FixedPrior(0.0)),),
                          rv = (SIM = (data = (t = [2460000.0, 2460001.0],
                                              rv = [0.0, 0.0], rv_err = [1.0, 1.0]),
                                       sigma = UniformPrior(0.0, 10.0)),))
    p = target.params
    cols = Symbol.(p.layout.unfrozen_names)
    nw, ns = 8, 1000
    rng = MersenneTwister(120)
    X = randn(rng, nw * ns, length(cols)) .* 0.1 .+ 5
    sci = findfirst(==(:P_k1), cols)
    nuisance = findfirst(==(:sigma_SIM), cols)
    @test sci !== nothing && nuisance !== nothing
    # Perfectly mixed science, but the noise scale changes halfway through.
    X[1:(nw * ns ÷ 2), nuisance] .+= 3
    lp = zeros(size(X, 1))
    old = Nereus._pt_convergence(X, size(X, 1), nw, [sci])
    @test old.max_rhat < 1.05 && old.min_tail > 200
    ch = Chains(Nereus._draws_finalize_cube(X, lp, size(X, 1), 0, nw), [cols; :lp])
    health = _convcheck(assess_fit(ch; ensemble = true))
    @test health.status === :fail
    gate = Nereus._stop_fit_convergence(X, lp, size(X, 1), nw, p;
                                       rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test gate.status === health.status
    @test gate.message == health.message

    # The reporting window is all retained draws, including pre-resume history.
    cut = nw * ns ÷ 2
    tail = Nereus._stop_fit_convergence(X, lp, size(X, 1), nw, p;
                trim_rows = cut, rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test tail.status === :ok
    flat = Nereus._stop_fit_convergence(X, lp, size(X, 1), nw, p;
                flat = true, rhat_threshold = 1.05, tail_ess_threshold = 200)
    flathealth = _convcheck(assess_fit(Chains(hcat(X, lp), [cols; :lp]); ensemble = true))
    @test flat.status === flathealth.status === :fail
    @test flat.message == flathealth.message
end

@testset "gate canonicalizes angles without changing sampler state" begin
    tg = build_target(planets = (b = (P = 5.0, K = 1.0, sesinw = 0.0,
                                      secosw = 0.0, Mo = UniformPrior(0.0, 2pi)),),
                      rv = (SIM = (data = (t = [2460000.0, 2460001.0], rv = [0.0, 0.0],
                                           rv_err = [1.0, 1.0]), sigma = 1.0),))
    p = tg.params; nw = 8; ns = 1000
    cols = Symbol.(p.layout.unfrozen_names)
    X = 0.1 .* randn(MersenneTwister(121), nw * ns, length(cols))
    j = findfirst(==(:Mo_k1), cols)
    X[:, j] .= mod.(X[:, j], 2pi)
    lp = zeros(size(X, 1)); before = copy(X)
    wins = Nereus.circular_windows(p); axis = copy(p.layout.spin_axis)
    gate = Nereus._stop_fit_convergence(X, lp, size(X, 1), nw, p;
                        rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test gate.status === :ok
    @test X == before
    @test Nereus.circular_windows(p) == wins
    @test p.layout.spin_axis == axis
    ch = Chains(Nereus._draws_finalize_cube(X, lp, size(X, 1), 0, nw), [cols; :lp])
    Nereus.recenter_circular!(ch, deepcopy(p))
    @test gate.message == _convcheck(assess_fit(ch; ensemble = true)).message
end

_cs_gaussian() = build_target(
    planets = (b = (P = 5.0, K = 0.0, sesinw = 0.0, secosw = 0.0, Mo = 0.0),),
    rv = (SIM = (data = (t = [2460000.0, 2460001.0, 2460002.0],
                         rv = [-0.5, 0.0, 0.5], rv_err = ones(3)),
                 gamma = NormalPrior(0.0, 3.0), sigma = 0.0),))

@testset "a gate-stopped run passes post-run fit health, including resume" begin
    for engine in (:pt_emcee, :transdim_pt_emcee)
        function run(; kw...)
            tg = _cs_gaussian()
            opts = (; n_temps = 1, n_walkers = 8, n_burnin = 100, n_steps = 2000,
                     thin = 3, diag_every = 60, seed = 122, show_progress = false,
                     trim_burnin = true,
                     convergence_stop = true, rhat_threshold = 1.05,
                     tail_ess_threshold = 200, n_converged_checks = 2)
            r = engine === :pt_emcee ?
                sample_pt_emcee(tg, tg.data; opts..., kw...) :
                sample_transdim_pt_emcee(tg, tg.data;
                    td = TransDimConfig(max_kplanet = 1), opts..., kw...)
            return tg, r
        end
        tg, r = run()
        @test r.stop.stopped == "converged"
        @test 100 < r.stop.step < 2000
        cfg = Dict("sampler" => Dict("name" => String(engine), "kwargs" =>
                    Dict("convergence_stop" => true, "rhat_threshold" => 1.05,
                         "tail_ess_threshold" => 200)))
        s = Dict{String,Any}()
        Nereus.recenter_circular!(r.chains, tg.params)
        Nereus._run_fit_health!(cfg, r.chains, tg.params, s)
        @test s["fit_health"]["checks"]["convergence"]["status"] == "ok"
        @test _convcheck(assess_fit(r.chains; ensemble = true)).status === :ok
        reported = Nereus.convergence_report(r.chains, size(r.chains, 3) > 1 ? size(r.chains, 3) : 8;
                                       model_params = tg.params, io = devnull)
        s["run_info"] = Dict("convergence" => Dict{String,Any}("assessed" => true, "pass" => reported.pass))
        Nereus._finalize_run_reporting!(s, r.chains, tg.params, r;
                                        cfg, engine = String(engine), n_walkers = 8)
        @test s["fit_health"]["converged"] === true
        @test s["fit_health"]["checks"]["convergence"]["status"] == "ok"
        for split in (139, r.stop.step - 60)
            mktempdir() do dir
                path = joinpath(dir, "resume.jls")
                run(n_steps = split, checkpoint = path)
                resumed_tg, resumed = run(checkpoint = path, resume = true)
                @test resumed.stop.stopped == "converged"
                @test resumed.stop.step == r.stop.step
                @test resumed.chains.value.data == r.chains.value.data
                s2 = Dict{String,Any}()
                Nereus._run_fit_health!(cfg, resumed.chains, resumed_tg.params, s2)
                @test s2["fit_health"]["checks"]["convergence"]["status"] == "ok"
            end
        end
        _, a = run(n_steps = 220, convergence_stop = false)
        _, b = run(n_steps = 220, convergence_stop = false, diag_every = 15)
        @test a.chains.value.data == b.chains.value.data
        @test a.stop.stopped == b.stop.stopped == "steps"
    end
end

@testset "shared occupancy masks and thresholds" begin
    data = Data(; t_rv = [2460000.0, 2460001.0], rv = zeros(2), rv_err = ones(2))
    p = Params(; max_kplanet = 1, planet_modes = [RV_ONLY], data,
               instruments = InstrumentConfig(rv = ["SIM"]), M_s = 1.0,
               noise_models = NoiseModel[ErrorScale()], transdim_noise = true)
    cols = [Symbol.(p.layout.unfrozen_names); :n_planets; :planet_active_1; :noise_active_1]
    nw = max(8, 2length(p.layout.unfrozen_names) + 2); n = 1000nw
    X = 5 .+ 0.1 .* randn(MersenneTwister(123), n, length(cols))
    ip = findfirst(==(:planet_active_1), cols)
    inoise = findfirst(==(:noise_active_1), cols)
    lp = zeros(n)
    cfg = Dict("sampler" => Dict("name" => "transdim_pt_emcee", "kwargs" =>
                 Dict("n_walkers" => nw, "convergence_stop" => true, "rhat_threshold" => 1.05,
                      "tail_ess_threshold" => 200)))
    for fraction in (0.0, 0.04, 0.10, 1.0)
        X .= 5 .+ 0.1 .* randn(MersenneTwister(123), n, length(cols))
        # Parked values are deliberately corrupt and must not be assessed.
        on = falses(n); on[1:round(Int, n * fraction)] .= true
        X[:, ip] .= on; X[:, inoise] .= on
        X[:, findfirst(==(:n_planets), cols)] .= on
        for (j, nm) in enumerate(cols)
            if occursin(r"_k1$", String(nm)) || startswith(String(nm), "errscale_")
                X[.!on, j] .= -1e6
            end
        end
        ch = Chains(hcat(X, lp), [cols; :lp])
        s = Dict{String,Any}()
        Nereus._run_fit_health!(cfg, ch, deepcopy(p), s)
        gate = Nereus._stop_fit_convergence(X, lp, n, nw, p;
                    flat = true, col_names = cols, rhat_threshold = 1.05,
                    tail_ess_threshold = 200)
        @test String(gate.status) == s["fit_health"]["checks"]["convergence"]["status"]
        @test gate.message == s["fit_health"]["checks"]["convergence"]["message"]
    end
    @test Nereus._stop_fit_limits(3.0, 10) == (rhat_max = 1.05, ess_min = 200)
    @test Nereus._stop_fit_limits(1.001, 1000.5) == (rhat_max = 1.001, ess_min = 1000.5)
    @test Nereus._fit_health_limits(Dict()) == (rhat_max = 1.05, ess_min = 200)
    @test Nereus._fit_health_limits(Dict("sampler" => Dict("kwargs" =>
        Dict("convergence_stop" => false, "rhat_threshold" => 1.001)))) ==
        (rhat_max = 1.05, ess_min = 200)
end

@testset "flat-chain ensemble splitting catches the recorded false positive" begin
    # The real failure was in science columns: the per-walker split-Rhat passed
    # at 1.04454, but flat-chain fit health found sesinw, b and rr above 1.05.
    # Equal distributions in both halves hide a quarter-to-quarter shift from
    # the former gate. Fit health's ensemble split sees those shorter windows.
    tg = _cs_gaussian(); p = tg.params
    cols = Symbol.(p.layout.unfrozen_names)
    nw, ns = 16, 1000
    X = randn(MersenneTwister(124), nw * ns, length(cols))
    for step in 1:ns
        offset = isodd(cld(step, ns ÷ 4)) ? 1.0 : -1.0
        X[((step - 1) * nw + 1):(step * nw), 1] .+= offset
    end
    lp = zeros(size(X, 1))
    old = Nereus._td_convergence(X, size(X, 1), nw, cols, cols, p)
    @test old !== nothing
    @test old[2] < 1.05 && old[4] > 10
    health = _convcheck(assess_fit(Chains(hcat(X, lp), [cols; :lp]); ensemble = true))
    @test health.status === :fail
    @test any(last(d) > 1.05 for d in health.details)
    gate = Nereus._stop_fit_convergence(X, lp, size(X, 1), nw, p;
                flat = true, col_names = cols, rhat_threshold = 1.05,
                tail_ess_threshold = 10)
    @test gate.status === health.status
    @test gate.message == health.message
end

@testset "derived density columns use the reporting parameter set" begin
    tg = Nereus._target_from([Dict{String,Any}("source" => "PM", "data" =>
        Dict("TESS" => (t = [2459000.0, 2459000.1, 2459000.2],
                         flux = ones(3), flux_err = fill(0.001, 3))))], 1;
        M_s = 1.0, R_s = 1.0)
    p = tg.params
    @test Nereus.density_active(p)
    cols = Symbol.(p.layout.unfrozen_names)
    nw = 8; n = 8000
    rng = MersenneTwister(125)
    X = zeros(n, length(cols))
    for (j, nm) in enumerate(cols)
        # Stay near a circular transiting orbit, with every sampled column free.
        center = startswith(String(nm), "eta_") ? 0.0 :
                 startswith(String(nm), "rr_") ? 0.1 :
                 startswith(String(nm), "P_") ? 5.0 : 0.5
        X[:, j] .= center .+ 0.001 .* randn(rng, n)
    end
    lp = zeros(n)
    ch = Chains(Nereus._draws_finalize_cube(X, lp, n, 0, nw), [cols; :lp])
    ch = Nereus.with_density_columns(ch, p)
    @test length(names(ch)) > length(cols) + 1
    Nereus.recenter_circular!(ch, deepcopy(p))
    health = _convcheck(assess_fit(ch; ensemble = true))
    gate = Nereus._stop_fit_convergence(X, lp, n, nw, p;
                    rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test gate.status === health.status
    @test gate.message == health.message
end


@testset "checkpoint passes belong to the same convergence policy" begin
    legacy = (; conv_run = 99)
    @test Nereus._stop_fit_resume(legacy, 1.05, 200) == 0
    saved = Nereus._stop_fit_checkpoint(true, 2, 1.05, 200)
    @test Nereus._stop_fit_resume(saved, 1.05, 200) == 2
    @test Nereus._stop_fit_resume(saved, 1.01, 200) == 0
    @test Nereus._stop_fit_checkpoint(false, 2, 1.05, 200) == (;)
    @test_throws ArgumentError Nereus._stop_fit_limits(NaN, 200)
    @test_throws ArgumentError Nereus._stop_fit_limits(1.05, NaN)
end

@testset "a nonzero burn-in trim selects the same reporting window" begin
    tg = _cs_gaussian(); p = tg.params
    cols = Symbol.(p.layout.unfrozen_names)
    nw, ns = 8, 1000
    X = randn(MersenneTwister(126), nw * ns, length(cols))
    lp = zeros(nw * ns)
    X[1:(250nw), :] .+= 5
    lp[1:(250nw)] .= -100
    rec, cut = Nereus._pt_trim("pt_emcee", X, lp, nw, length(cols);
        trim = true, cuts = nothing, n_burnin_used = 100, thin = 3,
        extend = false, circ = Int[], names = p.layout.unfrozen_names,
        show_progress = false)
    @test rec.applied && cut > 0
    untrimmed = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
                            rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test untrimmed.status === :fail
    gate = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
        trim_rows = cut * nw, rhat_threshold = 1.05, tail_ess_threshold = 200)
    ch = Chains(Nereus._draws_finalize_cube(X, lp, length(lp), cut * nw, nw), [cols; :lp])
    health = _convcheck(assess_fit(ch; ensemble = true))
    @test gate.status === health.status === :ok
    @test gate.message == health.message
end

@testset "a successful stop survives the final convergence aggregation" begin
    tg = _cs_gaussian(); p = tg.params
    cols = Symbol.(p.layout.unfrozen_names)
    nw, ns = 8, 1000
    X = randn(MersenneTwister(127), nw * ns, length(cols))
    # Flattening interleaves a stable mixture; separate walkers remain in
    # disjoint modes. The final run verdict checks both representations.
    for w in 1:nw
        X[w:nw:end, 1] .+= isodd(w) ? 5 : -5
    end
    lp = zeros(size(X, 1))
    own = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
        flat = true, rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test own.status === :ok
    gate = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
        flat = true, check_reporting = true, rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test gate.status === :fail
    @test occursin("R-hat/ESS gate", gate.message)
    ch = Chains(hcat(X, lp), [cols; :lp])
    rep = Nereus.convergence_report(ch, nw; model_params = p, io = devnull)
    s = Dict{String,Any}("run_info" => Dict("convergence" =>
            Dict{String,Any}("assessed" => true, "pass" => rep.pass)),
        "fit_health" => Dict{String,Any}("checks" => Dict("convergence" =>
            Dict("status" => "ok", "message" => own.message))))
    Nereus._apply_convergence_verdict!(s)
    @test String(gate.status) == s["fit_health"]["checks"]["convergence"]["status"]
end
