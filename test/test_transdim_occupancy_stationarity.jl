using Test, Nereus, Random, Statistics, MCMCChains

_tdcheck(r) = only(c for c in r.checks if c.name === :occupancy_stationarity)
_tdconv(r) = only(c for c in r.checks if c.name === :convergence)

# Flat ensembles record row (step-1)*nw + walker, not contiguous walker traces.
function _tdocc_fixture(p1, p2; ns = 4000, nw = 16, seed = 732)
    rng = MersenneTwister(seed)
    k = [rand(rng) < (s <= ns ÷ 2 ? p1 : p2) ? 2 : 1 for s in 1:ns, w in 1:nw]
    x = randn(rng, ns * nw)
    flat = Chains(hcat(x, vec(permutedims(k))), [:x, :n_planets])
    native = Chains(cat(reshape(permutedims(reshape(x, nw, ns)), ns, 1, nw),
                        reshape(k, ns, 1, nw); dims = 2), [:x, :n_planets])
    return flat, native, k
end

@testset "trans-dim occupancy stationarity" begin
    @testset "old screen passes moving occupancy" begin
        ch, native, k = _tdocc_fixture(0.8, 0.4)
        old = transdim_k_report(round.(Int, vec(permutedims(k))), 2; n_walkers = 16)
        @test transdim_occupancy_health(old["per_k"], 16)["ok"]
        @test Nereus._check_convergence(ch, [:x]; ensemble = true, ess_min = 200, rhat_max = 1.05).status === :fail
        # Continuous parameters alone are well mixed.
        @test _tdconv(assess_fit(ch[:, [:x], :]; ensemble = true)).status === :ok
        a = assess_fit(ch; ensemble = true, n_walkers = 16, max_k = 2)
        b = assess_fit(native; ensemble = true, max_k = 2)
        @test _tdconv(a).status === :fail
        @test _tdcheck(a).status === :fail
        @test _tdcheck(a).details == _tdcheck(b).details
        @test occursin("run longer", _tdcheck(a).message)
    end

    @testset "stationary; unvisited counts are explicit" begin
        ch, _, _ = _tdocc_fixture(0.4, 0.4)
        r = assess_fit(ch; ensemble = true, n_walkers = 16, max_k = 3)
        @test _tdconv(r).status === :ok
        @test _tdcheck(r).status === :ok
        @test occursin("unvisited", _tdcheck(r).message)
        @test Dict(_tdcheck(r).details)["k=0.n_draws"] == 0
        @test Dict(_tdcheck(r).details)["k=3.n_draws"] == 0
    end

    @testset "seeded k=2 rare-k drift fails ln B even below R-hat limit" begin
        # ln B(2:1) = log(p2/p1) + 16 + log(2), ignoring the constant slab term.
        # This mimics a k=2 seed relaxing toward a much lower forward-run ln B.
        ch, _, k = _tdocc_fixture(0.999, 0.996; ns = 12000)
        old = transdim_k_report(round.(Int, vec(permutedims(k))), 2; n_walkers = 16)
        @test transdim_occupancy_health(old["per_k"], 16)["ok"]   # k=1 < old 1% floor
        r = assess_fit(ch; ensemble = true, n_walkers = 16, max_k = 2)
        d = Dict(_tdcheck(r).details)
        @test d["k=1.rhat"] < 1.05
        @test d["ln_ratio=2:1.difference_sigma"] > 3
        @test _tdconv(r).status === :fail
    end

    @testset "frozen walkers contribute between-walker variance" begin
        k = repeat([1, 1, 2, 2], 1000)
        ch = Chains(hcat(randn(MersenneTwister(5), 4000), k), [:x, :n_planets])
        r = assess_fit(ch; ensemble = true, n_walkers = 4)
        @test _tdcheck(r).status === :fail
        @test isinf(Dict(_tdcheck(r).details)["k=1.rhat"])
    end

    @testset "a count missing in one half cannot yield a stable ratio" begin
        ch, _, _ = _tdocc_fixture(1.0, 0.8)
        r = assess_fit(ch; ensemble = true, n_walkers = 16)
        @test _tdcheck(r).status === :fail
        @test occursin("one half", _tdcheck(r).message)
    end

    @testset "noise menu state indicators" begin
        ch, _, k = _tdocc_fixture(0.8, 0.3)
        noise = Chains(hcat(vec(Array(ch[:, [:x], :])), vec(permutedims(k .== 2))),
                       [:x, :noise_active_1])
        r = assess_fit(noise; ensemble = true, n_walkers = 16)
        @test _tdcheck(r).status === :fail
        @test Dict(_tdcheck(r).details)["noise_active_1.rhat"] > 1.05
    end
end

@testset "occupancy drift blocks the shared stop and summary verdict" begin
    p = Params(; max_kplanet = 2, planet_modes = [RV_ONLY, RV_ONLY],
        data = Data(; t_rv = [2460000.0, 2460001.0], rv = zeros(2), rv_err = ones(2)),
        instruments = InstrumentConfig(rv = ["SIM"]), M_s = 1.0)
    nw = max(16, 2length(p.layout.unfrozen_names) + 2)
    ch, _, k = _tdocc_fixture(0.999, 0.996; nw, ns = 8000)
    cols = [Symbol.(p.layout.unfrozen_names); :n_planets; :planet_active_1; :planet_active_2]
    rng = MersenneTwister(32)
    X = 5 .+ 0.1randn(rng, length(k), length(cols))
    X[:, end-2] .= vec(permutedims(k))
    X[:, end-1] .= 1
    X[:, end] .= vec(permutedims(k .== 2))
    lp = zeros(length(k))
    gate = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
        flat = true, col_names = cols, rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test gate.status === :fail
    @test occursin("occupancy", gate.message)
    cfg = Dict("sampler" => Dict("name" => "transdim_pt_emcee", "kwargs" =>
        Dict("n_walkers" => nw, "convergence_stop" => true,
             "rhat_threshold" => 1.05, "tail_ess_threshold" => 200)))
    summary = Dict{String,Any}()
    Nereus._run_fit_health!(cfg, Chains(hcat(X, lp), [cols; :lp]), p, summary)
    @test summary["fit_health"]["checks"]["occupancy_stationarity"]["status"] == "fail"
    @test haskey(summary["fit_health"]["checks"]["occupancy_stationarity"], "details")
    Nereus._apply_convergence_verdict!(summary)
    @test summary["converged"] === false
    @test summary["fit_health"]["converged"] === false
    _, _, stationary = _tdocc_fixture(0.4, 0.4; nw, ns = 8000)
    X[:, end-2] .= vec(permutedims(stationary))
    X[:, end] .= vec(permutedims(stationary .== 2))
    settled = Nereus._stop_fit_convergence(X, lp, length(lp), nw, p;
        flat = true, col_names = cols, rhat_threshold = 1.05, tail_ess_threshold = 200)
    @test settled.status === :ok
end

@testset "reported ln B halves, thresholds and invalid layouts" begin
    ch, _, k = _tdocc_fixture(0.4, 0.4)
    np = round.(Int, vec(permutedims(k)))
    a = transdim_k_report(np, 2; n_walkers = 16)
    b = transdim_k_report(np, 2; n_walkers = 16, inclusion_prior = 0.2)
    ra = a["ln_bayes_factor_adjacent"][2]
    rb = b["ln_bayes_factor_adjacent"][2]
    @test ra["halves_difference"] == rb["halves_difference"]
    @test ra["halves_difference_se"] == rb["halves_difference_se"]
    @test rb["ln_bayes_factor_first_half"] ≈
        ra["ln_bayes_factor_first_half"] + ra["ln_prior_ratio"] - rb["ln_prior_ratio"]
    @test a["ln_bayes_factor_adjacent"][1]["stationary"] === nothing
    @test !a["ln_bayes_factor_adjacent"][1]["reliable"]
    meta = MCMCChains.setinfo(ch, (; n_walkers = 16))
    cfg = Dict("sampler" => Dict("name" => "transdim_pt_emcee", "kwargs" =>
        Dict("convergence_stop" => true, "rhat_threshold" => 1.001)))
    s = Dict{String,Any}()
    Nereus._transdim_k_summary!(s, meta, nothing, nothing; cfg, engine = "transdim_pt_emcee")
    td = s["run_info"]["transdim"]
    @test td["n_walkers"] == 16
    @test td["occupancy_stationarity"]["details"]["rhat_max"] == 1.001
    bad = Dict{String,Any}()
    Nereus._transdim_k_summary!(bad, ch, nothing, nothing;
        engine = "transdim_pt_emcee", n_walkers = 15)
    Nereus._apply_convergence_verdict!(bad)
    @test bad["converged"] === false
end

@testset "occupancy checkpoint policy is isolated from fixed dimension" begin
    old = Nereus._stop_fit_checkpoint(true, 2, 1.05, 200)
    @test Nereus._stop_fit_resume(old, 1.05, 200) == 2
    @test Nereus._stop_fit_resume(old, 1.05, 200;
        policy = :fit_health_occupancy_v2) == 0
    new = Nereus._stop_fit_checkpoint(true, 1, 1.05, 200;
        policy = :fit_health_occupancy_v2)
    @test Nereus._stop_fit_resume(new, 1.05, 200;
        policy = :fit_health_occupancy_v2) == 1
end

@testset "opposing walker drift cannot cancel" begin
    nw, ns = 100, 1000
    k = [isodd(s) ? 1 : 2 for s in 1:ns, w in 1:nw]
    k[1:500, 1] .= 1; k[501:end, 1] .= 2
    k[1:500, 2] .= 2; k[501:end, 2] .= 1
    c = Nereus._occupancy_stationarity(k, [])
    d = Dict(c.details)
    @test d["k=1.rhat"] < 1.05
    @test d["ln_ratio=2:1.difference"] == 0
    @test isinf(d["k=1.max_walker_rhat"])
    @test c.status === :fail
end

@testset "flat ensemble metadata and fixed-dimension bookkeeping" begin
    k = repeat([1, 1, 2, 2], 1000)
    ch = Chains(hcat(randn(MersenneTwister(50), 4000), k), [:x, :n_planets])
    @test _tdcheck(assess_fit(ch; ensemble = true)).status === :fail
    meta = MCMCChains.setinfo(ch, (; n_walkers = 4))
    @test isinf(Dict(_tdcheck(assess_fit(meta; ensemble = true)).details)["k=1.rhat"])
    fixed = Chains(hcat(randn(MersenneTwister(51), 4000), ones(4000)), [:x, :n_planets])
    a = assess_fit(fixed; ensemble = true)
    b = assess_fit(fixed[:, [:x], :]; ensemble = true)
    @test !any(c -> c.name === :occupancy_stationarity, a.checks)
    @test [(c.name, c.status, c.message, c.details) for c in a.checks] ==
          [(c.name, c.status, c.message, c.details) for c in b.checks]
end

@testset "noise-only summary uses stationarity without fit health" begin
    ch, _, k = _tdocc_fixture(0.8, 0.3)
    noise = Chains(hcat(vec(Array(ch[:, [:x], :])), ones(length(k)),
                        vec(permutedims(k .== 2))), [:x, :n_planets, :noise_active_1])
    summary = Dict{String,Any}()
    cfg = Dict("transdim" => Dict("planets" => false))
    Nereus._transdim_k_summary!(summary, noise, nothing, nothing;
        cfg, engine = "transdim_pt_emcee", n_walkers = 16)
    Nereus._apply_convergence_verdict!(summary)
    @test summary["converged"] === false
    @test summary["run_info"]["transdim"]["occupancy_stationarity"]["status"] == "fail"
end
