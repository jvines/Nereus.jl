# model_stats: ln L_max, k, n, BIC, AIC, χ² per channel and in total, and the
# evidence beside them (src/diagnostics/model_stats.jl). Hand-built chains, so
# the numbers are checked against hand computations at the reported draw, not
# against a sampler's convergence.

using Nereus, Test, Random, MCMCChains, Statistics
using Nereus: Theta, set_param!, rv_predictions, phot_predictions,
              compute_model_stats, model_log_likelihood

# A chain over `names` with each column `centre .+ spread .* randn`.
function _ms_chain(rng, names, centre::AbstractDict; n = 200, spread = 1e-3, extra = Dict())
    cols = vcat(Symbol.(names), collect(keys(extra)))
    arr = zeros(n, length(cols), 1)
    for (j, nm) in enumerate(cols)
        if haskey(extra, nm)
            arr[:, j, 1] .= extra[nm]
        else
            arr[:, j, 1] .= centre[String(nm)] .+ spread .* randn(rng, n)
        end
    end
    return Chains(arr, cols)
end

# Theta of chain row `i` (one chain).
function _ms_theta(chains, params, i)
    th = Theta{Float64}(params)
    for nm in params.layout.unfrozen_names
        set_param!(th, nm, chains[Symbol(nm)].data[i, 1])
    end
    return th
end

function _rv_setup(; seed = 42, n_obs = 60, offset = 0.0, kw...)
    rng = MersenneTwister(seed)
    t = sort!(120.0 .* rand(rng, n_obs))
    err = fill(1.0, n_obs)
    data0 = Data(; t_rv = t .+ 2_460_000.0, rv = zeros(n_obs), rv_err = err, rv_inst = ones(Int, n_obs))
    mk(d) = Params(; parametrization = ParametrizationConfig(; time = :Mo, kw...),
                   max_kplanet = 1, planet_modes = [RV_ONLY],
                   instruments = InstrumentConfig(rv = ["SIM"]), data = d, M_s = 1.0)
    p0 = mk(data0)
    truth = Dict("P_k1" => 20.0, "K_k1" => 5.0, "sesinw_k1" => sqrt(0.1) * sin(1.0),
                 "secosw_k1" => sqrt(0.1) * cos(1.0), "Mo_k1" => 0.7,
                 "gamma_SIM" => 0.0, "sigma_SIM" => 0.5)
    th = Theta{Float64}(p0)
    for (k, v) in truth
        haskey(p0.layout.name_to_idx, k) && set_param!(th, k, v)
    end
    clean, _ = rv_predictions(th, data0)
    data = Data(; t_rv = t .+ 2_460_000.0, rv = clean .+ offset .+ sqrt(1.25) .* randn(rng, n_obs),
                rv_err = err, rv_inst = ones(Int, n_obs))
    return rng, mk(data), data, truth
end

# Σ −½ (r²/v + ln 2πv) and Σ r²/v at `th`, by hand.
function _hand_rv(th, data)
    preds, vars = rv_predictions(th, data)
    r = data.rv .- preds
    return sum(@. -0.5 * (r^2 / vars + log(2π * vars))), sum(r .^ 2 ./ vars)
end

@testset "model_stats: RV-only fit, BIC/AIC/χ² by hand at the reported draw" begin
    rng, params, data, truth = _rv_setup()
    chains = _ms_chain(rng, params.layout.unfrozen_names, truth; spread = 2e-3)
    ms = compute_model_stats(chains, data, params)

    i = ms["draw"]["index"]
    th = _ms_theta(chains, params, i)
    ll, chi2 = _hand_rv(th, data)
    n, k = length(data.rv), 7
    @test ms["k"] == k
    @test sort(ms["free_parameters"]) == sort(params.layout.unfrozen_names)
    @test ms["n"] == n
    @test ms["ln_L_max"] ≈ ll rtol = 1e-12
    @test ms["ln_L_max"] ≈ model_log_likelihood(th, data) rtol = 1e-12
    # the maximum over every draw (a 200-draw chain: all of them are scored)
    @test ms["draw"]["n_evaluated"] == 200
    @test ms["ln_L_max"] ≈ maximum(_hand_rv(_ms_theta(chains, params, j), data)[1]
                                   for j in 1:200) rtol = 1e-12
    @test ms["BIC"] ≈ k * log(n) - 2ll rtol = 1e-12
    @test ms["AIC"] ≈ 2k - 2ll rtol = 1e-12
    @test ms["chi2"] ≈ chi2 rtol = 1e-12
    @test ms["dof"] == n - k
    @test ms["red_chi2"] ≈ chi2 / (n - k) rtol = 1e-12
    c = ms["channels"]["rv/SIM"]
    @test c["n"] == n
    @test c["chi2"] ≈ chi2 rtol = 1e-12
    @test c["red_chi2"] ≈ chi2 / (n - 2) rtol = 1e-12        # PPC's per-instrument dof
    @test 0.5 < ms["red_chi2"] < 1.6
    # no evidence passed: said so, not NaN
    @test ms["ln_Z"] === nothing
    @test haskey(ms["reasons"], "ln_Z")
    @test !haskey(ms, "winning_model")

    # PPC and model_stats agree: one routine. A constant chain puts PPC's median
    # model on the same draw.
    cc = _ms_chain(rng, params.layout.unfrozen_names,
                   Dict(nm => chains[Symbol(nm)].data[i, 1] for nm in params.layout.unfrozen_names);
                   n = 20, spread = 0.0)
    ppc = posterior_predictive_check(cc, params, data; n_draws = 20, pgram = false, acf = false)
    ms2 = compute_model_stats(cc, data, params)
    @test ppc.rv_chi2_per_inst[1] ≈ ms2["channels"]["rv/SIM"]["chi2"] rtol = 1e-12
    @test ppc.summary["rv_red_chi2_per_inst"]["SIM"] ≈
          ms2["channels"]["rv/SIM"]["red_chi2"] rtol = 1e-12

    # the evidence, passed through with its reliability flag
    ms3 = compute_model_stats(chains, data, params; log_evidence = -123.4,
                              log_evidence_err = 0.2, evidence_reliable = false,
                              evidence_method = "bridge")
    @test ms3["ln_Z"] == -123.4 && ms3["ln_Z_err"] == 0.2
    @test ms3["evidence_reliable"] === false && ms3["ln_Z_method"] == "bridge"
    @test !haskey(ms3["reasons"], "ln_Z")
    # NaN evidence is no evidence
    @test compute_model_stats(chains, data, params; log_evidence = NaN)["ln_Z"] === nothing
end

@testset "model_stats: external priors are not likelihood" begin
    rng, params, data, truth = _rv_setup()
    pe = Params(; parametrization = ParametrizationConfig(; time = :Mo),
                max_kplanet = 1, planet_modes = [RV_ONLY],
                instruments = InstrumentConfig(rv = ["SIM"]), data = data, M_s = 1.0,
                external_priors = [ExternalPrior(:ecc, BetaPrior(0.867, 3.03), true)])
    th = Theta{Float64}(pe)
    for (k, v) in truth; set_param!(th, k, v); end
    ll, _ = _hand_rv(th, data)
    @test model_log_likelihood(th, data) ≈ ll rtol = 1e-12
    @test Nereus.rv_log_likelihood(th, data) != ll        # the prior rides on it
end

@testset "model_stats: marginalize_gamma -- χ² about the conditional γ̂" begin
    rng, params, data, truth = _rv_setup(; offset = 40.0, marginalize_gamma = true)
    @test !("gamma_SIM" in params.layout.unfrozen_names)
    c = filter(p -> haskey(params.layout.name_to_idx, p.first), truth)
    chains = _ms_chain(rng, params.layout.unfrozen_names, c; n = 50)
    ms = compute_model_stats(chains, data, params)
    th = _ms_theta(chains, params, ms["draw"]["index"])
    preds, vars = rv_predictions(th, data)
    r = data.rv .- preds
    γ̂ = sum(r ./ vars) / sum(1 ./ vars)
    @test γ̂ ≈ 40.0 atol = 1.0
    ch = ms["channels"]["rv/SIM"]
    @test ch["chi2"] ≈ sum((r .- γ̂) .^ 2 ./ vars) rtol = 1e-10
    @test ch["n_marginalized"] == 1
    @test ms["k"] == 6
    @test ms["dof"] == 60 - 6 - 1
    @test 0.5 < ms["red_chi2"] < 1.6      # 40 m/s of offset would read ~ 1000
    # PPC reads the same residual
    ppc = posterior_predictive_check(chains, params, data; n_draws = 20, pgram = false, acf = false)
    @test ppc.summary["rv_red_chi2_median_model"] < 2
end

@testset "model_stats: GP channel -- χ² on GP-detrended residuals" begin
    rng = MersenneTwister(3)
    n = 80
    t = sort!(60.0 .* rand(rng, n))
    rv = 4.0 .* sin.(2π .* t ./ 9.0) .+ randn(rng, n)
    data = Data(; t_rv = t .+ 2_460_000.0, rv = rv, rv_err = fill(1.0, n), rv_inst = ones(Int, n))
    sho = CeleriteSHO()
    params = Params(; parametrization = ParametrizationConfig(; time = :Mo),
                    max_kplanet = 0, planet_modes = PlanetDataSources[],
                    instruments = InstrumentConfig(rv = ["SIM"]), data = data,
                    noise_models = NoiseModel[sho])
    centre = Dict(nm => 0.0 for nm in params.layout.unfrozen_names)
    centre["sigma_SIM"] = 0.1
    centre["gp_log_S0"] = log(4.0); centre["gp_log_Q"] = log(5.0)
    centre["gp_log_omega0"] = log(2π / 9.0)
    @test issubset(keys(centre), params.layout.unfrozen_names)
    chains = _ms_chain(rng, params.layout.unfrozen_names, centre; n = 10, spread = 0.0)
    ms = compute_model_stats(chains, data, params)
    th = _ms_theta(chains, params, ms["draw"]["index"])
    preds, vars = rv_predictions(th, data)
    r = data.rv .- preds
    # the GP's conditional mean, from a dense kernel: r − K (K + D)⁻¹ r
    K = zeros(n, n)
    Nereus._add_gp_cov!(K, th, sho, t)
    rd = r .- K * ((K + Nereus.Diagonal(vars)) \ r)
    c = ms["channels"]["rv/SIM"]
    @test c["chi2"] ≈ sum(rd .^ 2 ./ vars) rtol = 1e-6
    @test c["chi2"] < 0.5 * sum(r .^ 2 ./ vars)            # the signal is not white scatter
    @test ms["k"] == length(params.layout.unfrozen_names)
    @test ms["ln_L_max"] ≈ Nereus.rv_log_likelihood(th, data) rtol = 1e-12
    ppc = posterior_predictive_check(chains, params, data; n_draws = 10, pgram = false, acf = false)
    @test ppc.rv_chi2_per_inst[1] ≈ c["chi2"] rtol = 1e-10
end

@testset "model_stats: Student-t channel -- χ² skipped with a reason" begin
    rng, _, data, truth = _rv_setup()
    params = Params(; parametrization = ParametrizationConfig(; time = :Mo),
                    max_kplanet = 1, planet_modes = [RV_ONLY],
                    instruments = InstrumentConfig(rv = ["SIM"]), data = data, M_s = 1.0,
                    noise_models = NoiseModel[Nereus.StudentT()])
    c = merge(truth, Dict("studentt_nu" => 5.0))
    chains = _ms_chain(rng, params.layout.unfrozen_names, c; n = 20)
    ms = compute_model_stats(chains, data, params)
    ch = ms["channels"]["rv/SIM"]
    @test ch["chi2"] === nothing && occursin("Student-t", ch["reason"])
    @test ms["chi2"] === nothing && haskey(ms["reasons"], "chi2")
    @test ms["BIC"] isa Float64 && isfinite(ms["BIC"])       # ln L is still a likelihood
end

@testset "model_stats: joint RV + photometry -- n per channel" begin
    rng = MersenneTwister(9)
    P0, T0 = 3.11, 2_460_000.0 + 1.2
    tp = collect(range(2_460_000.0, 2_460_012.0; length = 900))
    trv = 2_460_000.0 .+ sort!(30.0 .* rand(rng, 25))
    tg0 = build_target(
        planets = (b = (P = UniformPrior(P0 - 0.05, P0 + 0.05),
                        Tc = UniformPrior(T0 - 0.05, T0 + 0.05),
                        K = UniformPrior(0.0, 50.0),
                        b = UniformPrior(0.0, 0.9), rr = UniformPrior(0.01, 0.2),
                        sesinw = 0.0, secosw = 0.0),),
        rv = (HARPS = (data = (t = trv, rv = zeros(25), rv_err = fill(2.0, 25)),),),
        phot = (TESS = (data = (t = tp, flux = ones(900), flux_err = fill(3e-4, 900)),),),
        M_s = 1.0, R_s = 1.0)
    truth = Dict("P_k1" => P0, "Tc_k1" => T0, "K_k1" => 20.0, "b_k1" => 0.3,
                 "rr_k1" => 0.06)
    th = Theta{Float64}(tg0.params)
    for nm in tg0.params.layout.unfrozen_names
        set_param!(th, nm, get(truth, nm, 0.0))
    end
    rvc, _ = rv_predictions(th, tg0.data)
    fc, _ = phot_predictions(th, tg0.data)
    tg = build_target(
        planets = (b = (P = UniformPrior(P0 - 0.05, P0 + 0.05),
                        Tc = UniformPrior(T0 - 0.05, T0 + 0.05),
                        K = UniformPrior(0.0, 50.0),
                        b = UniformPrior(0.0, 0.9), rr = UniformPrior(0.01, 0.2),
                        sesinw = 0.0, secosw = 0.0),),
        rv = (HARPS = (data = (t = trv, rv = rvc .+ 2 .* randn(rng, 25),
                               rv_err = fill(2.0, 25)),),),
        phot = (TESS = (data = (t = tp, flux = fc .+ 3e-4 .* randn(rng, 900),
                                flux_err = fill(3e-4, 900)),),),
        M_s = 1.0, R_s = 1.0)
    params, data = tg.params, tg.data
    centre = Dict(nm => get(truth, nm, 0.0) for nm in params.layout.unfrozen_names)
    chains = _ms_chain(rng, params.layout.unfrozen_names, centre; n = 30, spread = 1e-6)
    ms = compute_model_stats(chains, data, params)
    @test ms["channels"]["rv/HARPS"]["n"] == 25
    @test ms["channels"]["phot/TESS"]["n"] == 900
    @test ms["n"] == 925
    th = _ms_theta(chains, params, ms["draw"]["index"])
    pp, pv = phot_predictions(th, data)
    @test ms["channels"]["phot/TESS"]["chi2"] ≈ sum((data.flux .- pp) .^ 2 ./ pv) rtol = 1e-10
    @test ms["channels"]["phot/TESS"]["red_chi2"] ≈
          ms["channels"]["phot/TESS"]["chi2"] / (900 - 3) rtol = 1e-12
    @test ms["ln_L_max"] ≈ Nereus.rv_log_likelihood(th, data) +
                           Nereus.transit_log_likelihood(th, data) rtol = 1e-10
    k = ms["k"]
    @test ms["BIC"] ≈ k * log(925) - 2 * ms["ln_L_max"] rtol = 1e-12
    @test ms["chi2"] ≈ ms["channels"]["rv/HARPS"]["chi2"] + ms["channels"]["phot/TESS"]["chi2"]
    @test ms["dof"] == 925 - k
end

@testset "model_stats: trans-dim -- k counts the winning model's active slots" begin
    rng, _, data, truth = _rv_setup()
    params = Params(; parametrization = ParametrizationConfig(; time = :Mo),
                    max_kplanet = 2, planet_modes = [RV_ONLY, RV_ONLY],
                    instruments = InstrumentConfig(rv = ["SIM"]), data = data, M_s = 1.0)
    centre = Dict(nm => get(truth, nm, 0.0) for nm in params.layout.unfrozen_names)
    centre["P_k2"] = 50.0; centre["K_k2"] = 1.0
    n = 120
    np = [i <= 90 ? 1.0 : 2.0 for i in 1:n]           # the winning model: one planet
    chains = _ms_chain(rng, params.layout.unfrozen_names, centre; n,
                       extra = Dict(:n_planets => np, :planet_active_1 => ones(n),
                                    :planet_active_2 => np .- 1))
    ms = compute_model_stats(chains, data, params)
    @test ms["winning_model"]["n_planets"] == 1
    @test ms["winning_model"]["planet_slots"] == [1]
    @test ms["k"] == length(params.layout.unfrozen_names) - 5
    @test !any(endswith("_k2"), ms["free_parameters"])
    @test ms["draw"]["n_winning_draws"] == 90
    @test ms["draw"]["index"] <= 90
    flat, _ = Nereus._flatten_chains(chains)
    th = Nereus._theta_from_row(flat, ms["draw"]["index"], params)
    @test Nereus.planet_indices(th) == [1]
    @test ms["ln_L_max"] ≈ _hand_rv(th, data)[1] rtol = 1e-12
    @test ms["BIC"] ≈ ms["k"] * log(60) - 2 * ms["ln_L_max"] rtol = 1e-12
end

@testset "model_stats: run_job writes the block, run_info and model_stats.dat" begin
    rng = MersenneTwister(11)
    n = 40
    t = sort(2459000.0 .+ 300 .* rand(rng, n))
    out = mktempdir()
    cfg = Dict{String, Any}(
        "seed" => 3, "output_dir" => out,
        "star" => Dict("M_s" => 1.0, "R_s" => 1.0),
        "model" => Dict("max_kplanet" => 0, "planet_modes" => String[]),
        "priors" => Dict{String, Any}(),
        "data" => Dict("rv" => Dict("values" => Dict(
            "bjd" => t, "rv" => 3.0 .* randn(rng, n), "rv_err" => fill(3.0, n),
            "instrument" => fill("A", n)))),
        "sampler" => Dict("name" => "pt_emcee",
            "kwargs" => Dict("n_temps" => 2, "n_walkers" => 16, "n_steps" => 60,
                             "n_burnin" => 20, "show_progress" => false)),
        "output" => Dict("plots" => String[], "ppc" => false,
                         "detection_limits" => false, "loo" => false,
                         "show_progress" => false, "model_stats_max_draws" => 300))
    s = Nereus.run_job(cfg)
    @test s["status"] == "ok"
    ms = s["model_stats"]
    @test s["run_info"]["model_stats"] === ms
    @test ms["k"] == 2 && ms["n"] == n
    @test ms["free_parameters"] == ["gamma_A", "sigma_A"] ||
          sort(ms["free_parameters"]) == ["gamma_A", "sigma_A"]
    @test ms["draw"]["n_evaluated"] <= 300
    @test isfinite(ms["BIC"]) && ms["BIC"] ≈ 2 * log(n) - 2 * ms["ln_L_max"]
    lz = s["log_z"]
    if lz isa Real && isfinite(lz)
        @test ms["ln_Z"] == lz
        @test ms["evidence_reliable"] === get(s, "evidence_reliable", nothing)
    else
        @test ms["ln_Z"] === nothing && haskey(ms["reasons"], "ln_Z")
    end
    f = joinpath(out, "model_stats.dat")
    @test isfile(f)
    txt = read(f, String)
    @test occursin("BIC", txt) && occursin("rv/A", txt)
    # and the JSON on disk carries it
    @test occursin("\"model_stats\"", read(joinpath(out, "summary.json"), String))
end

@testset "model_stats: relative astrometry -- the likelihood's own χ²" begin
    rel = Dict("values" => Dict("t" => [58768.0, 58800.0, 59100.0],
                                "ra_off" => [100.9, 99.0, 95.0],
                                "dec_off" => [-55.3, -57.0, -60.0],
                                "ra_err" => [1.0, 1.1, 1.2], "dec_err" => [0.9, 1.0, 1.1],
                                "corr" => [0.3, -0.2, 0.0], "planet_idx" => [1, 1, 1]))
    rv = Dict("source" => "RV", "data" => Dict("RV" => (t = [58000.0, 58100.0, 58200.0, 58300.0] .+ 2_400_000.5,
                                                     rv = [0.0, 1.0, 2.0, 2.5],
                                                     rv_err = [1.0, 1.0, 1.0, 1.0])))
    priors = Dict("plx" => Dict("type" => "normal", "mu" => 13.7, "sigma" => 0.03),
                  "M_pri" => Dict("type" => "normal", "mu" => 1.5, "sigma" => 0.04))
    tgt = Nereus._target_from([rv, Dict("source" => "AS", "relast" => rel)], 1; priors)
    params, data = tgt.params, tgt.data
    th = Theta{Float64}(params)
    vals = Dict("P_k1" => 3000.0, "K_k1" => 1.0, "M_pri" => 1.5, "plx" => 13.7,
                "inc_k1" => 1.0, "Omega_k1" => 2.0, "Mo_k1" => 0.3, "phic_k1" => 0.3)
    for nm in params.layout.unfrozen_names
        set_param!(th, nm, get(vals, nm, 0.1))
    end
    s = Dict{String, Any}()
    ll = Nereus.relastrom_log_likelihood(th, data; sink = s)
    @test ll === Nereus.relastrom_log_likelihood(th, data)      # the sink changes nothing
    ra = data.relastrom
    logdet = sum(@. 2 * log(ra.ra_err * ra.dec_err) + log(1 - ra.corr^2))
    @test s["n"] == 6
    @test s["chi2"] ≈ -2 * (ll + 3 * log(2π)) - logdet rtol = 1e-10
    centre = Dict(nm => th.values[params.layout.name_to_idx[nm]]
                  for nm in params.layout.unfrozen_names)
    chains = _ms_chain(MersenneTwister(1), params.layout.unfrozen_names, centre;
                       n = 5, spread = 0.0)
    ms = compute_model_stats(chains, data, params)
    @test ms["channels"]["relastrom"]["n"] == 6
    @test ms["channels"]["relastrom"]["chi2"] ≈ s["chi2"] rtol = 1e-10
    @test ms["n"] == 6 + 4
end

@testset "model_stats: why there is no ln Z" begin
    @test Nereus._no_evidence_reason(Dict{String, Any}()) ==
          "this engine produced no evidence estimate"
    @test occursin("no quotable",
                   Nereus._no_evidence_reason(Dict{String, Any}("evidence" => Dict("ti" => 1))))
    s = Dict{String, Any}("run_info" => Dict("transdim" => Dict(
        "mixture_evidence" => Dict("available" => false, "reason" => "why not"))))
    @test Nereus._no_evidence_reason(s) == "why not"
    rng, params, data, truth = _rv_setup()
    chains = _ms_chain(rng, params.layout.unfrozen_names, truth; n = 10)
    ms = compute_model_stats(chains, data, params; evidence_reason = "the engine has none")
    @test ms["ln_Z"] === nothing && ms["reasons"]["ln_Z"] == "the engine has none"
end
