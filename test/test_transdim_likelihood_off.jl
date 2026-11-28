# With the likelihood off, transdim_pt_emcee must sample the prior.
#
# The planet-set and noise-state occupancies of the cold chain and the marginals
# of every active planet slot are then known exactly, which tests every
# trans-dimensional move at once: the birth and death densities of each birth
# strategy (MoMS and the data-informed births, which run only at β > 0.3, so a
# ladder at β = 0 never exercises them), the e < 1 cut of the
# (√e sin ω, √e cos ω) prior, and the noise switches. Each planet slot has its own
# period prior, so the slots are independent and each is on with prior odds
# c p / (1 - p), with p = 1/2 and c = π/4, the share of the square with e < 1.
# The noise states the exclusion group allows (each member alone, or none) are
# equally probable at inclusion prior 1/2.
using Test
using Random
using Statistics
using Nereus
using Nereus: Params, Data, InstrumentConfig, NereusTarget, TransDimConfig,
              default_noise_menu

@testset "transdim_pt_emcee with the likelihood off samples the prior" begin
    rng = MersenneTwister(20261129)
    N, SIG = 80, 1.0
    t = sort(rand(rng, N)) .* 200.0
    act = 4.0 .* sin.(2π .* t ./ 11.0)
    # a real 5.3 d planet, so the informed births have peaks to propose from
    rv = 8.0 .* sin.(2π .* t ./ 5.3) .+ act .+ SIG .* randn(rng, N)
    bis = 0.5 .* act .+ 0.3 .* randn(rng, N)
    data = Data(t_rv = t, rv = rv, rv_err = fill(SIG, N), rv_inst = ones(Int, N),
                indicators = Dict("bis" => bis),
                indicator_errs = Dict("bis" => fill(0.3, N)))
    menu = default_noise_menu(data)
    params = Params(; max_kplanet = 2, planet_modes = [RV_ONLY, RV_ONLY],
        instruments = InstrumentConfig(rv = ["I1"]), data = data, M_s = 1.0,
        priors = Dict{String,PriorSpec}(
            "P_k1" => UniformPrior(2.0, 10.0),
            "P_k2" => UniformPrior(12.0, 80.0),
            "K_k1" => UniformPrior(0.0, 30.0),
            "K_k2" => UniformPrior(0.0, 30.0),
            "gamma_I1" => UniformPrior(-40.0, 40.0),
            "sigma_I1" => LogUniformPrior(0.05, 12.0)),
        noise_models = menu.noise_models, transdim_noise = true, stability = :none)
    # The birth strategies of `td` are used (they were ignored, and every run
    # drew MoMS or informed births half and half): each mixture must sample the
    # prior, and different mixtures must give different chains.
    @testset "birth mixture from td" begin
        mix(s, w) = Nereus._td_birth_mix(TransDimConfig(; max_kplanet = 1,
            birth_strategies = s, birth_weights = w), nothing)
        b, w, f = mix(Nereus.BirthStrategy[PriorBirth(), InformedBirth()], [0.3, 0.7])
        @test f ≈ 0.7 && length(b) == 1 && b[1] isa PriorBirth && w == [1.0]
        b, w, f = mix(Nereus.BirthStrategy[PriorBirth()], [1.0])
        @test f == 0.0 && b[1] isa PriorBirth
        b, w, f = mix(Nereus.BirthStrategy[Nereus.MoMSBirth(params)], [1.0])
        @test f == 0.0 && b[1] === Nereus.MoMSBirth
        @test Nereus._pick_blind_birth(b, w, :moms, MersenneTwister(1)) === :moms
        @test Nereus._pick_blind_birth(Any[], Float64[], :moms, MersenneTwister(1)) === :moms
        @test Nereus._td_birth_mix(TransDimConfig(; max_kplanet = 1,
            birth_strategies = Nereus.BirthStrategy[PriorBirth(), InformedBirth()],
            birth_weights = [0.3, 0.7]), 0.2)[3] == 0.2
        @test_throws ArgumentError Nereus._td_birth_mix(TransDimConfig(; max_kplanet = 1,
            birth_strategies = Nereus.BirthStrategy[Nereus.DonorBirth()],
            birth_weights = [1.0]), nothing)
    end
    runs = Dict{String,Any}()
    # The period jump of active slots must leave the prior invariant too.
    for (name, bs, bw, pj) in (("prior+informed", Nereus.BirthStrategy[PriorBirth(), InformedBirth()], [0.3, 0.7], 0.0),
                               ("prior only", Nereus.BirthStrategy[PriorBirth()], [1.0], 0.0),
                               ("prior+informed, period jump", Nereus.BirthStrategy[PriorBirth(), InformedBirth()], [0.3, 0.7], 0.3))
    @testset "$name" begin
    td = TransDimConfig(; max_kplanet = 2, planets = true, noise = true,
                          toggleable = menu.toggleable,
                          noise_exclusion_groups = menu.exclusion_groups,
                          birth_strategies = bs, birth_weights = bw)
    r = Nereus.sample_transdim_pt_emcee(NereusTarget(params, data), data; td = td,
            n_temps = 3, n_walkers = 32, n_steps = 6000, n_burnin = 1000, thin = 2,
            seed = 11, likelihood_off = true, period_jump_prob = pj, show_progress = false)
    ch = r.chains; runs[name] = ch
    col(n) = vec(Array(ch[Symbol(n)]))
    a1, a2 = col("planet_active_1") .> 0.5, col("planet_active_2") .> 0.5
    c = π / 4; z = (1 + c)^2
    @testset "planet sets" begin
        for (m, e) in ((.!a1 .& .!a2, 1 / z), (a1 .& .!a2, c / z),
                       (.!a1 .& a2, c / z), (a1 .& a2, c^2 / z))
            @test isapprox(mean(m), e; atol = 0.02)
        end
    end
    @testset "noise states" begin
        tog = [findfirst(==(m), menu.noise_models) for m in menu.toggleable]
        on = hcat([col("noise_active_$j") .> 0.5 for j in tog]...)
        k = length(tog) + 1
        @test all(sum(on; dims = 2) .<= 1)
        for j in eachindex(tog)
            @test isapprox(mean(on[:, j]), 1 / k; atol = 0.02)
        end
        @test isapprox(mean(vec(sum(on; dims = 2)) .== 0), 1 / k; atol = 0.02)
    end
    @testset "slot marginals" begin
        for (k, a, lo, hi) in ((1, a1, 2.0, 10.0), (2, a2, 12.0, 80.0))
            P = col("P_k$k")[a]; K = col("K_k$k")[a]
            e = col("sesinw_k$k")[a] .^ 2 .+ col("secosw_k$k")[a] .^ 2
            for q in (0.1, 0.5, 0.9)
                @test isapprox(quantile(P, q), lo + q * (hi - lo); atol = 0.03 * (hi - lo))
                @test isapprox(quantile(K, q), 30q; atol = 0.03 * 30)
                @test isapprox(quantile(e, q), q; atol = 0.03)   # e uniform on [0, 1)
            end
        end
    end
    end
    end
    @test vec(Array(runs["prior+informed"][:P_k2])) != vec(Array(runs["prior only"][:P_k2]))
end
