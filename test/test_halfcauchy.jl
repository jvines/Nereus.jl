using Nereus, Test, Distributions, Random, Statistics, ForwardDiff

@testset "half-Cauchy density and transform" begin
    @test isdefined(Nereus, :HalfCauchyPrior)
    if isdefined(Nereus, :HalfCauchyPrior)
        for upper in (0.5, 20.0, 2000.0)
            p = HalfCauchyPrior(2.0, upper)
            pp = Nereus.pack_priors([p])
            # Midpoint integration in x, resolving the scale even for a wide cap.
            n = 200_000
            dx = upper / n
            @test sum(exp(logpdf(p, (i - 0.5) * dx)) * dx for i in 1:n) ≈ 1 atol=2e-7
            for u in (0.0, 0.01, 0.25, 0.5, 0.9, 0.999, 1.0)
                x = quantile(p, u)
                @test cdf(p, x) ≈ u atol=1e-14
                @test Nereus.eval_packed_logpdf(x, pp, 1) ≈ logpdf(p, x)
                if 0 < u < 1
                    @test ForwardDiff.derivative(v -> quantile(p, v), u) ≈ exp(-logpdf(p, x)) rtol=1e-10
                end
            end
            for x in (0.1, min(0.3, upper / 2))
                h = 1e-6
                fd = (logpdf(p, x + h) - logpdf(p, x - h)) / (2h)
                @test ForwardDiff.derivative(v -> logpdf(p, v), x) ≈ fd atol=1e-8
                @test Distributions.gradlogpdf(p.dist, x) ≈ fd atol=1e-8
                @test ForwardDiff.derivative(v -> Nereus.eval_packed_logpdf(v, pp, 1), x) ≈ fd atol=1e-8
            end
            @test logpdf(p, -0.1) == -Inf
            @test logpdf(p, nextfloat(upper)) == -Inf
            @test bounds(p) == (0.0, upper)
            @test quantile(p, 0.0) == 0.0
            @test quantile(p, 1.0) == upper
            q = Nereus.prior_from_dict(Nereus.prior_to_dict(p))
            @test logpdf(q, 0.2) == logpdf(p, 0.2)
            fam, pars = Nereus._prior_family(p.dist)
            @test fam == "half_cauchy" && pars["scale"] == 2.0
        end
        p = HalfCauchyPrior(2.0)
        @test bounds(p) == (0.0, Inf)
        @test quantile(p, 0.5) ≈ 2.0
        @test quantile(p, 1.0) == Inf
        @test logpdf(p, 2.0) ≈ -log(2π)
        rng = MersenneTwister(11)
        @test median([rand(rng, HalfCauchyPrior(2.0, 2000.0)) for _ in 1:20_000]) ≈ 2.0 rtol=0.04
        for args in ((0.0,), (-1.0,), (Inf,), (NaN,), (1.0, 0.0), (1.0, -1.0), (1.0, NaN))
            @test_throws ArgumentError HalfCauchyPrior(args...)
        end
    end
end

@testset "jitter defaults and walker starts" begin
    if isdefined(Nereus, :HalfCauchyPrior)
        d = Data(t_rv = 2_458_000.0 .+ (1:8), rv = 10 .* sin.(2π .* (1:8) ./ 3.2), rv_err = fill(2.0, 8),
                 t_phot = 2_458_000.0 .+ (1:8), flux = ones(8), flux_err = fill(0.002, 8),
                 indicators = Dict("bis" => collect(1.0:8.0)),
                 indicator_errs = Dict("bis" => fill(0.2, 8)))
        ic = InstrumentConfig(rv = ["X"], pm = ["TESS"], as = ["GPI"])
        p = Params(max_kplanet = 0, planet_modes = typeof(RV_ONLY)[], instruments = ic, data = d, stability = :none)
        for (name, scale, upper) in (("sigma_X", 2.0, 2.0e4), ("jitter_TESS", 0.002, 0.1),
                                    ("sigma_as_GPI", 1.0, 1000.0))
            pr = p.config.priors[name]
            @test pr.dist isa Nereus.HalfCauchy
            @test pr.dist.scale == scale
            @test bounds(pr) == (0.0, upper)
        end
        rel = RelAstromData(t = [57000.0, 57001.0], ra_off = zeros(2), dec_off = zeros(2),
                           ra_err = [0.0001, 0.0003], dec_err = [0.0002, 0.0004])
        pr = Nereus.default_priors(p.config, Data(relastrom = rel))["sigma_as_GPI"]
        @test pr.dist isa Nereus.HalfCauchy
        @test pr.dist.scale ≈ median([rel.ra_err; rel.dec_err])
        @test bounds(pr) == (0.0, 1000 * pr.dist.scale)
        # The actual walker path, including informed initialization, retains prior draws.
        pi = Params(max_kplanet = 1, planet_modes = [RV_ONLY], instruments = ic,
                    data = d, stability = :none,
                    parametrization = ParametrizationConfig(time = :Mo),
                    priors = Dict("P_k1" => UniformPrior(2.5, 4.0),
                                  "K_k1" => UniformPrior(0.0, 30.0)))
        target = NereusTarget(pi, d; unconstrained = false)
        rng = MersenneTwister(23)
        pos = findfirst(==("sigma_X"), pi.layout.unfrozen_names)
        @test Nereus._prior_widths(pi.layout)[pos] == 2.0
        plan = Nereus.informed_init_plan(pi, d)
        @test !isempty(plan.setups) && any(!isnothing, plan.setups)
        draws = Float64[]
        for _ in 1:5000
            x = Nereus._draw_from_prior(target, rng)
            th = Theta(pi); set_unfrozen!(th, x)
            Nereus._informed_init_draw!(th, plan, d, rng)
            @test get_param(th, "sigma_X") == x[pos]
            push!(draws, x[pos])
        end
        @test median(draws) ≈ quantile(p.config.priors["sigma_X"], 0.5) rtol=0.06
        @test median(draws) ≈ 2.0 rtol=0.1
        block = Nereus._prior_block(p)["sigma_X"]
        @test block["type"] == "HalfCauchyPrior" && block["scale"] == 2.0
        iad = IADData(t = collect(57000.0:57007.0), abscissa = zeros(8),
                      abscissa_err = [fill(2.0, 4); fill(0.0002, 4)],
                      psi = collect(0.0:0.3:2.1), inst = [fill(1, 4); fill(2, 4)])
        pa = Params(max_kplanet = 0, planet_modes = typeof(RV_ONLY)[],
                    instruments = InstrumentConfig(iad = ["Hipparcos", "GaiaDR4"]),
                    data = Data(iad = iad), stability = :none)
        for (name, scale) in (("Hipparcos", 2.0), ("GaiaDR4", 0.0002))
            pr = pa.config.priors["sigma_iad_$name"]
            @test pr.dist isa Nereus.HalfCauchy
            @test pr.dist.scale == scale
            @test bounds(pr) == (0.0, 1000 * scale)
            @test isfinite(logpdf(pr, 100 * scale))
        end
        # Every astrometric instrument, including configured channels without data.
        for scale in (0.0002, 0.02, 2.0)
            rel = RelAstromData(t = [57000.0, 57001.0], ra_off = zeros(2), dec_off = zeros(2),
                               ra_err = fill(scale, 2), dec_err = fill(3 * scale, 2))
            ast = Params(max_kplanet = 0, planet_modes = typeof(RV_ONLY)[],
                         instruments = InstrumentConfig(as = ["GPI", "Other"]),
                         data = Data(relastrom = rel), stability = :none)
            for (name, knee) in (("sigma_as_GPI", 2 * scale),
                                 ("sigma_as_Other", 1.0))
                pr = ast.config.priors[name]
                @test pr.dist isa Nereus.HalfCauchy
                @test pr.dist.scale ≈ knee
                @test bounds(pr) == (0.0, 1000 * pr.dist.scale)
                @test isfinite(logpdf(pr, 100 * pr.dist.scale))
            end
        end
        fallback = Nereus.default_priors(pa.config, d)
        for name in ("Hipparcos", "GaiaDR4")
            pr = fallback["sigma_iad_$name"]
            @test pr.dist.scale == 1.0
            @test bounds(pr) == (0.0, 1000.0)
        end
        override = UniformPrior(0.0, 4.0)
        po = Params(max_kplanet = 0, planet_modes = typeof(RV_ONLY)[], instruments = ic, data = d, stability = :none,
                    priors = Dict("sigma_X" => override))
        @test po.config.priors["sigma_X"] === override
        dic = Dict{String,PriorSpec}()
        Nereus._default_noise_priors!(dic, ActivityJitter(indicator = "bis"), ic, d, 10.0, 1.0)
        @test dic["jit_base_bis_X"].dist isa Nereus.HalfCauchy
        @test dic["jit_base_bis_X"].dist.scale == 2.0
        @test bounds(dic["jit_base_bis_X"]) == (0.0, 2.0e4)
        for kernel in (:white, :qp)
            Nereus._default_noise_priors!(dic, IndicatorFloor(channels = [:bis], kernel = kernel), ic, d, 10.0, 1.0)
            nm = kernel == :white ? "ind_floor_bis" : "ind_floor_bis_jit"
            @test dic[nm].dist isa Nereus.HalfCauchy
            @test dic[nm].dist.scale == median(d.indicator_errs["bis"])
        end
        Nereus._default_noise_priors!(dic, ActivityGP(channels = [:bis]), ic, d, 10.0, 1.0)
        @test dic["gp_act_jit_bis"].dist isa Nereus.HalfCauchy
        @test dic["gp_act_jit_bis"].dist.scale == median(d.indicator_errs["bis"])
        @test Nereus._tt_jitter_prior(TransitTimeSet[], 1).dist isa Nereus.HalfCauchy
    end
end

@testset "half-Cauchy config aliases" begin
    for name in ("halfcauchy", "HalfCauchyPrior", "half_cauchy")
        @test Nereus.is_prior_name(name)
        if Nereus.is_prior_name(name)
            p = Nereus._as_prior(Dict("type" => name, "scale" => 2.0, "upper" => 20.0))
            q = Nereus._build_priors(Dict("sigma_X" => Dict("type" => name, "args" => [2.0, 20.0])))["sigma_X"]
            @test logpdf(p, 1.0) == logpdf(q, 1.0)
            @test bounds(Nereus._as_prior(Dict("type" => name, "scale" => 2.0))) == (0.0, Inf)
        end
    end
end

@testset "CCF jitter scales use each epoch or the shared errors" begin
    v = collect(-10.0:10.0)
    y = 1 .- 0.2 .* exp.(-v.^2 ./ 8)
    for shared in (false, true)
        s = CCFSet(t = [2458000.0, 2458001.0], v = [v, v], ccf = [y, y],
                   err = [fill(0.01, 21), fill(0.03, 21)],
                   components = [CCFComponent("A")], tag = "X",
                   jitter = shared ? :shared : :per_epoch)
        dic = Dict{String,PriorSpec}()
        Nereus._default_ccf_priors!(dic, s)
        if shared
            pr = dic["ccf_jit_X"]
            @test pr.dist isa Nereus.HalfCauchy
            @test pr.dist.scale ≈ median(vcat(s.err...))
        else
            for i in eachindex(s.err)
                pr = dic["ccf_jit_X_$(s.labels[i])"]
                @test pr.dist isa Nereus.HalfCauchy
                @test pr.dist.scale ≈ median(s.err[i])
            end
        end
    end
end
