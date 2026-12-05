using Test
using Random
using Statistics
using LinearAlgebra
using Serialization
using Nereus

@testset "transdim_pt_emcee informed strategy mixture" begin
    # Empty lists are also supported by the mixture helper: no informed share,
    # with the sampler's native MoMS as the blind fallback.
    mix(strategies, weights; fraction = nothing) = Nereus._td_birth_mix(
        (; birth_strategies = Nereus.BirthStrategy[strategies...],
           birth_weights = Float64[weights...]), fraction)

    blind, bw, f, informed, iw = mix([], [])
    @test isempty(blind) && isempty(bw) && f == 0.0
    @test Nereus._pick_blind_birth(blind, bw, :moms, MersenneTwister(1)) === :moms

    blind, bw, f, informed, iw = mix([PriorBirth()], [1.0])
    @test only(blind) isa PriorBirth
    @test bw == [1.0] && f == 0.0

    blind, bw, f, informed, iw = mix([InformedBirth()], [1.0])
    @test isempty(blind) && isempty(bw) && f == 1.0
    @test only(informed) isa InformedBirth
    @test iw == [1.0]

    blind, bw, f, informed, iw = mix([PriorBirth(), InformedBirth()], [0.8, 0.2])
    @test only(blind) isa PriorBirth
    @test bw == [1.0] && f ≈ 0.2
    @test only(informed) isa InformedBirth
    @test iw == [1.0]

    blind, bw, f, informed, iw = mix([JointInformedBirth()], [1.0])
    @test isempty(blind) && f == 1.0
    @test only(informed) isa JointInformedBirth
    @test iw == [1.0]

    strategies = [PriorBirth(), InformedBirth(), JointInformedBirth()]
    blind, bw, f, informed, iw = mix(strategies, [0.2, 0.2, 0.6])
    @test f ≈ 0.8
    @test informed[1] === strategies[2] && informed[2] === strategies[3]
    @test iw ≈ [0.25, 0.75]
    rng = MersenneTwister(312)
    @test abs(mean(Nereus._pick_informed_birth(informed, iw, rng) isa InformedBirth
                   for _ in 1:10_000) - 0.25) < 0.02
    overridden = mix(strategies, [0.2, 0.2, 0.6]; fraction = 0.1)
    @test overridden[3] == 0.1 && overridden[5] ≈ iw
    # The public kwarg can enable RV-only informed proposals on an explicitly
    # blind config, and can disable an explicitly informed config.
    override_blind = mix([PriorBirth()], [1.0]; fraction = 0.4)
    @test override_blind[3] == 0.4
    @test only(override_blind[4]) isa InformedBirth
    @test mix([InformedBirth()], [1.0]; fraction = 0.0)[3] == 0.0
    for bad in (-0.1, 1.1, NaN, Inf)
        @test_throws ArgumentError mix([PriorBirth()], [1.0]; fraction = bad)
    end
    # Zero-weight strategies must never be selected or normalised by zero.
    b, w, f, inf, iw = mix(strategies, [1.0, 0.0, 0.0])
    @test f == 0.0 && all(isfinite, w) && all(isfinite, iw)
    b, w, f, inf, iw = mix(strategies, [0.0, 1.0, 0.0])
    @test isempty(b) && f == 1.0 && only(inf) isa InformedBirth
end

@testset "runner informed mixture defaults and validation" begin
    build(td) = Nereus._build_transdim(merge(Dict{String,Any}("max_kplanet" => 2), td))
    default = build(Dict())
    direct = TransDimConfig(max_kplanet = 2)
    for td in (default, direct)
        @test td.birth_strategies[1] isa PriorBirth
        @test td.birth_strategies[2] isa InformedBirth
        @test td.birth_weights == [0.5, 0.5]
        @test Nereus._td_birth_mix(td, nothing)[3] == 0.5
    end
    weighted = build(Dict("informed_weight" => 0.2))
    @test weighted.birth_weights ≈ [0.8, 0.2]
    @test Nereus._td_birth_mix(weighted, nothing)[3] ≈ 0.2
    @test Nereus._td_birth_mix(weighted, 0.7)[3] == 0.7
    prior = build(Dict("birth_strategies" => ["PriorBirth"], "informed_weight" => 0.9))
    @test only(prior.birth_strategies) isa PriorBirth
    @test prior.birth_weights == [1.0]
    explicit = build(Dict("birth_strategies" => ["PriorBirth", "JointInformedBirth"],
                          "birth_weights" => [0.7, 0.3], "informed_weight" => 0.9))
    @test explicit.birth_weights == [0.7, 0.3]
    @test explicit.birth_strategies[2] isa JointInformedBirth

    # A complete, in-memory job exercises schema validation without running it.
    cfg = Dict{String,Any}(
        "output_dir" => "unused", "sampler" => Dict("name" => "transdim_pt_emcee"),
        "model" => Dict("max_kplanet" => 2),
        "data" => Dict("rv" => Dict("values" => Dict(
            "bjd" => [0.0, 1.0], "rv" => [0.0, 0.0],
            "rv_err" => [2.0, 2.0], "instrument" => ["SIM", "SIM"]))))
    for good in (0, 0.2, 1)
        td = Dict("max_kplanet" => 2, "informed_weight" => good)
        @test Nereus._validate_config(merge(cfg, Dict("transdim" => td))) === nothing
        @test Nereus._td_birth_mix(build(td), nothing)[3] ≈ good
    end
    for bad in (-0.1, 1.1, NaN, Inf, "0.2", true, nothing)
        td = Dict("max_kplanet" => 2, "informed_weight" => bad)
        @test_throws ArgumentError build(td)
        @test_throws ArgumentError Nereus._validate_config(merge(cfg, Dict("transdim" => td)))
    end
    # Runner weights and the strategy families are part of checkpoint identity.
    @test Nereus._pt_td_key(default) != Nereus._pt_td_key(weighted)
    @test Nereus._pt_td_key(default) != Nereus._pt_td_key(explicit)
end

@testset "RV-only informed births reuse peaks with photometry and long-baseline RVs" begin
    reset_transdim_caches!()
    rng = MersenneTwister(73344)
    n = 300
    t = sort!(30 * 365.25 .* rand(rng, n))
    inst = repeat(1:3; inner = 100)
    offsets = [-20.0, 5.0, 30.0]
    rv = offsets[inst] .+ 6.0 .* sin.(2π .* t ./ 65.9) .+ 2 .* randn(rng, n)
    tphot = collect(range(0.0, 80.0; length = 100))
    data = Data(t_rv = t, rv = rv, rv_err = fill(2.0, n), rv_inst = inst,
                t_phot = tphot, flux = ones(100), flux_err = fill(0.001, 100))
    params = Params(max_kplanet = 1, planet_modes = [RV_ONLY], data = data,
        instruments = InstrumentConfig(rv = ["A", "B", "C"], pm = ["TESS"]),
        M_s = 1.0, stability = :none,
        priors = Dict{String,PriorSpec}("P_k1" => LogUniformPrior(2.0, 300.0),
                                       "K_k1" => UniformPrior(0.01, 20.0)))
    theta = Nereus.Theta{Float64}(params; td = Nereus.TransDimState(max_planets = 1))
    config = TransDimConfig(max_kplanet = 1,
        birth_strategies = [InformedBirth()], birth_weights = [1.0])
    _, _, _, informed, iw = Nereus._td_birth_mix(config, nothing)
    strategy = Nereus._pick_informed_birth(informed, iw, rng)
    @test strategy isa InformedBirth
    sig = Nereus._active_set_signature(theta, objectid(rng))
    born, lqb = theta, -Inf
    for _ in 1:100
        born, lqb = Nereus.propose_planet_birth(theta, rng, strategy; data)
        isfinite(lqb) && break
    end
    @test isfinite(lqb) && born.td.n_planets_active == 1
    cache = Nereus._PEAK_CACHES[sig]
    @test !isempty(cache.periods) && 0 <= cache.calls_since_update < 100
    @test !haskey(Nereus._BLS_CACHES, sig)
    peaks = cache.periods
    # Even an overdue cache is read as-is for a death's reverse density.
    cache.calls_since_update = Nereus.INFORMED_CACHE_INTERVAL
    for _ in 1:4
        dead, lqd = Nereus.propose_planet_death(born, rng, strategy; data)
        @test dead.td.n_planets_active == 0
        @test lqd ≈ -lqb atol = 1e-10
        @test Nereus._PEAK_CACHES[sig] === cache
        @test cache.periods === peaks
        @test cache.calls_since_update == Nereus.INFORMED_CACHE_INTERVAL
    end
    # The next birth, rather than a reverse-density read, refreshes it.
    Nereus.propose_planet_birth(theta, rng, strategy; data)
    @test cache.calls_since_update == 0
    @test cache.periods !== peaks
    # A death may reach a state with no cache yet. It builds once and stores
    # that entry, so another reverse-density read reuses the same peaks.
    reset_transdim_caches!()
    _, lqd = Nereus.propose_planet_death(born, rng, strategy; data)
    @test isfinite(lqd)
    cache = Nereus._PEAK_CACHES[sig]
    peaks = cache.periods
    _, lqd2 = Nereus.propose_planet_death(born, rng, strategy; data)
    @test lqd2 == lqd && cache.periods === peaks && cache.calls_since_update == 0
    @test isempty(Nereus._BLS_CACHES)
    reset_transdim_caches!()
end

@testset "sampler routes RV-only informed moves with photometry" begin
    reset_transdim_caches!()
    rng = MersenneTwister(3731)
    t = sort!(80 .* rand(rng, 24))
    data = Data(t_rv = t, rv = 5 .* sin.(2π .* t ./ 7.3) .+ randn(rng, 24),
        rv_err = ones(24), t_phot = collect(range(0.0, 80.0; length = 80)),
        flux = ones(80), flux_err = fill(0.001, 80))
    params = Params(max_kplanet = 1, planet_modes = [RV_ONLY], data = data,
        instruments = InstrumentConfig(rv = ["SIM"], pm = ["TESS"]),
        M_s = 1.0, stability = :none,
        priors = Dict{String,PriorSpec}("P_k1" => LogUniformPrior(2.0, 30.0),
                                       "K_k1" => UniformPrior(0.01, 10.0)))
    config(strategy) = TransDimConfig(max_kplanet = 1, transdim_fraction = 1.0,
        birth_strategies = [strategy], birth_weights = [1.0])
    kw = (; n_temps = 2, betas = [1.0, 0.2], n_walkers = 12, n_steps = 12,
           n_burnin = 4, adapt_ladder = false, seed = 11, show_progress = false)
    mktempdir() do dir
        path = joinpath(dir, "informed_mix.jls")
        r = sample_transdim_pt_emcee(NereusTarget(params, data), data;
            td = config(InformedBirth()), checkpoint = path, kw...)
        @test sum(r.planet_birth_proposed) > 0 && sum(r.planet_death_proposed) > 0
        contexts = open(deserialize, path).state.birth_proposals
        @test all(c -> c.frozen, contexts)
        @test any(c -> !isempty(c.entries), contexts)
        @test all(c -> all(key -> first(key) === :ls, keys(c.entries)), contexts)
        # Same informed share, different strategy: the checkpoint must refuse it,
        # including when the data would let JointInformedBirth run BLS.
        err = try
            sample_transdim_pt_emcee(NereusTarget(params, data), data;
                td = config(JointInformedBirth()), checkpoint = path, resume = true, kw...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("birth_mix", err.msg)
    end
    reset_transdim_caches!()
end

@testset "default informed mixture recovers a modest RV planet" begin
    reset_transdim_caches!()
    rng = MersenneTwister(20261204)
    n, sigma, period = 60, 2.0, 37.3
    expected_lnB, occam = 20.0, 18.4
    K = sqrt(4 * sigma^2 * (expected_lnB + occam) / n)  # 3.2 m/s
    # SNR design estimate: N*K^2/(4*sigma^2) = 38.4, minus an approximate
    # Occam penalty of 18.4 gives ln B ≈ 20. Bridge evidence is not evaluated.
    # Two observing seasons retain the ~400 d baseline and resolve the period
    # more tightly than uniformly scattered epochs at the same signal SNR.
    t = sort!(vcat(100 .* rand(rng, n ÷ 2), 300 .+ 100 .* rand(rng, n ÷ 2)))
    phase = 2π .* t ./ period
    signal = K .* sin.(phase)
    # Condition seeded Gaussian noise on zero projection onto the local
    # circular-orbit derivatives (offset, amplitude, phase, frequency and the
    # two eccentricity directions). Set its RMS to sigma. The resulting noise
    # is correlated with fixed norm; it makes the injected model stationary
    # in the local likelihood for this controlled mode-recovery test.
    X = hcat(ones(n), sin.(phase), cos.(phase), (t .- mean(t)) .* cos.(phase),
             sin.(2 .* phase), cos.(2 .* phase))
    noise = randn(rng, n)
    noise .-= X * (X \ noise)
    noise .*= sigma / sqrt(mean(abs2, noise))
    rv = signal .+ noise
    data = Data(t_rv = t, rv = rv, rv_err = fill(sigma, n), rv_inst = ones(Int, n))
    priors = Dict{String,PriorSpec}(
        "gamma_SIM" => UniformPrior(-10.0, 10.0), "sigma_SIM" => FixedPrior(0.0))
    for k in 1:2
        priors["P_k$k"] = LogUniformPrior(2.0, 300.0)
        priors["K_k$k"] = UniformPrior(0.0, 10.0)
    end
    params = Params(max_kplanet = 2, planet_modes = [RV_ONLY, RV_ONLY],
        instruments = InstrumentConfig(rv = ["SIM"]), data = data,
        M_s = 1.0, stability = :none, priors = priors)
    r = sample_transdim_pt_emcee(NereusTarget(params, data), data;
        td = TransDimConfig(max_kplanet = 2), n_temps = 4, n_walkers = 32,
        n_steps = 4000, n_burnin = 1500, thin = 2, seed = 373,
        show_progress = false)
    # r.chains holds the cold rung; count a detection in either active slot.
    # The window is 2%: the period posterior itself reaches about 1.5% (36.7 to
    # 37.9 d); the nearest aliases are much further away.
    holding = falses(length(vec(Array(r.chains[:n_planets]))))
    for k in 1:2
        on = vec(Array(r.chains[Symbol("planet_active_$k")])) .> 0.5
        periods = vec(Array(r.chains[Symbol("P_k$k")]))
        holding .|= on .& (abs.(periods .- period) ./ period .< 0.02)
    end
    @test mean(holding) > 0.95
    reset_transdim_caches!()
end
