using Test, Nereus, LinearAlgebra, MCMCChains, ForwardDiff

@testset "AS_ONLY companion" begin
    scans(t; sigma = 0.001) = IADData(
        t = t, abscissa = zeros(length(t)), abscissa_err = fill(sigma, length(t)),
        psi = mod.(2π .* (1:length(t)) ./ sqrt(2), 2π),
        parallax_factor = sin.(2π .* (t .- t[1]) ./ 365.25),
        pm_factor = (t .- sum(t) / length(t)) ./ 365.25,
        abscissa_kind = :absolute)
    gaia = scans(collect(range(2_456_900.0, 2_460_000.0; length = 120)))
    hip = scans(collect(range(2_447_850.0, 2_448_950.0; length = 60)); sigma = 0.5)
    iad = merge_iad(hip, gaia)
    gost = GOSTData(t = gaia.t, psi = gaia.psi, parallax_factor = gaia.parallax_factor)
    rel = RelAstromData(t = gaia.t[1:20:end], ra_off = zeros(6), dec_off = zeros(6),
                       ra_err = ones(6), dec_err = ones(6))
    hgca = HGCAData(epochs = mjd_to_bjd.(mjd_epochs((1991.25, 2004.6, 2016.0))),
        pmra = (0.0, 0.0, 0.0), pmdec = (0.0, 0.0, 0.0),
        sigma_pmra = (0.1, 0.1, 0.1), sigma_pmdec = (0.1, 0.1, 0.1),
        plx = 100.0, plx_err = 0.1, hip_id = 1)
    g23h = G23HData(epochs = mjd_to_bjd.(mjd_epochs((1991.25, 2004.6, 2015.5, 2015.75, 2016.0))),
        pmra = ntuple(_ -> 0.0, 5), pmdec = ntuple(_ -> 0.0, 5),
        cov = Matrix(Diagonal(fill(0.01, 10))), plx = 100.0, plx_err = 0.1, hip_id = 1)
    dr3 = GaiaDR3Data(params = (0.0, 0.0, 100.0, 0.0, 0.0),
                      cov = Matrix(Diagonal(fill(0.01, 5))), t_ref = mjd_to_bjd(jyear_to_mjd(2016.0)))
    function dataset(; astrom = (; iad = iad), phot = false)
        t = collect(range(2_457_000.0, 2_460_000.0; length = 30))
        Data(; t_rv = t, rv = zeros(30), rv_err = ones(30),
             t_phot = phot ? t : Float64[], flux = phot ? ones(30) : Float64[],
             flux_err = phot ? fill(0.001, 30) : Float64[], astrom...)
    end
    function setup(modes, data; mass = :K_driven, ew = :sesinw, light = nothing, priors = nothing)
        params = Params(max_kplanet = length(modes), planet_modes = modes,
            parametrization = ParametrizationConfig(time = :Mo, mass = mass, ew = ew),
            instruments = InstrumentConfig(rv = ["X"], pm = isempty(data.t_phot) ? String[] : ["T"]),
            data = data, M_s = 1.0, R_s = 1.0, stability = :none,
            companion_light = light, priors = priors)
        th = Theta(params)
        # Start every nuisance slot at an interior prior value.
        set_unfrozen!(th, [Nereus.prior_transform(0.5, p) for p in params.layout.unfrozen_priors])
        for k in eachindex(modes)
            set_param!(th, mass === :a_driven ? "a_k$k" : "P_k$k", mass === :a_driven ? 2.25 : 1237.0)
            set_param!(th, mass === :K_driven ? "K_k$k" : "M_sec_k$k", mass === :K_driven ? 4.0 : 0.2)
            if ew === :sesinw
                set_param!(th, "sesinw_k$k", 0.3); set_param!(th, "secosw_k$k", 0.4)
            elseif ew === :esinw
                set_param!(th, "esinw_k$k", 0.3); set_param!(th, "ecosw_k$k", 0.4)
            else
                set_param!(th, "ecc_k$k", 0.25); set_param!(th, "w_k$k", 0.5)
            end
            set_param!(th, "Mo_k$k", 1.0)
            if has_as(modes[k]) && !has_pm(modes[k])
                set_param!(th, "inc_k$k", 1.0); set_param!(th, "Omega_k$k", 2.0)
            elseif has_as(modes[k])
                set_param!(th, "Omega_k$k", 2.0)
            end
        end
        set_param!(th, "n_p", length(modes))
        haskey(params.layout.name_to_idx, "plx") && set_param!(th, "plx", 100.0)
        return params, th
    end
    samebits(a::AbstractArray, b::AbstractArray) =
        size(a) == size(b) && reinterpret(UInt64, vec(a)) == reinterpret(UInt64, vec(b))
    samebits(a::Float64, b::Float64) = reinterpret(UInt64, a) == reinterpret(UInt64, b)

    @testset "K is a mass scale, not an RV or transit signal" begin
        d = dataset(phot = true)
        p, th = setup([RVPMAS, AS_ONLY], d)
        p0, th0 = setup([RVPMAS], d)
        for name in p0.layout.names
            set_param!(th0, name, th.values[p.layout.name_to_idx[name]])
        end
        set_param!(th0, "n_p", 1)
        # Change the implied RV amplitude substantially; it must never be added.
        for K in (4.0, 180.0)
            set_param!(th, "K_k2", K)
            pred, var = rv_predictions(th, d)
            pred0, var0 = rv_predictions(th0, d)
            @test samebits(pred, pred0)
            @test samebits(var, var0)
            @test samebits(Nereus._rv_log_likelihood_core(th, d), Nereus._rv_log_likelihood_core(th0, d))
            @test samebits(phot_predictions(th, d)[1], phot_predictions(th0, d)[1])
            @test Nereus.compute_rv_model_planet(th, d, d.t_rv, 2) == zeros(length(d.t_rv))
            @test samebits(Nereus.compute_rv_model_on_grid(th, d, d.t_rv),
                           Nereus.compute_rv_model_on_grid(th0, d, d.t_rv))
        end
        @test has_K(p.layout.planet_blocks[2])
        @test has_AS(p.layout.planet_blocks[2])
        @test !has_rv(AS_ONLY) && !has_pm(AS_ONLY) && has_as(AS_ONLY)
        @test !has_geometry(p.layout.planet_blocks[2])
        @test 2 ∉ Nereus.period_jump_plan(p, d).planets
        @test any(f -> f.planet == 2, Nereus.node_flips(p, d))
    end

    @testset "identical astrometry, priors and derived outputs to RVAS" begin
        # Both missions, all catalogue PM terms, the joint IAD/DR3 constraint,
        # relative astrometry, and every mass/light parametrization.
        payloads = ((; iad = gaia), (; iad = hip), (; iad = iad),
                    (; hgca = hgca), (; hgca = hgca, gost = gost, hip_scans = hip),
                    (; g23h = g23h), (; g23h = g23h, gost = gost, hip_scans = hip),
                    (; iad = hip, gost = gost, gaia_dr3 = dr3),
                    (; iad = iad, relastrom = rel))
        for payload in payloads, mass in (:K_driven, :M_sec_driven, :a_driven), light in (:dark, :ms, 0.02)
            d = dataset(astrom = payload)
            pa, a = setup([AS_ONLY], d; mass = mass, light = light)
            pr, r = setup([RVAS], d; mass = mass, light = light)
            @test pa.layout.names == pr.layout.names
            @test samebits(a.values, r.values)
            @test pa.config.priors == pr.config.priors
            @test isfinite(astrom_log_likelihood(a, d))
            @test samebits(astrom_log_likelihood(a, d), astrom_log_likelihood(r, d))
            @test samebits(planet_K(a, 1), planet_K(r, 1))
            @test Nereus.run_fingerprint(pa, d).model != Nereus.run_fingerprint(pr, d).model
            chain(th) = Chains(reshape(th.values[th.params.layout.unfrozen_idx], 1, :, 1),
                               Symbol.(th.params.layout.unfrozen_names))
            da = only(compute_derived(chain(a), pa; M_s = 1.0)).values
            dr = only(compute_derived(chain(r), pr; M_s = 1.0)).values
            @test keys(da) == keys(dr)
            for key in keys(da)
                @test samebits(da[key], dr[key])
            end
            rows, _ = mass === :K_driven ? Nereus.science_fitted(chain(a), pa) :
                Nereus.science_derived(chain(a), pa; M_s = 1.0, sigma_M_s = 0.0)
            @test Dict(rows)["K_k1"]["label"] == "implied K"
            if mass === :K_driven
                @test occursin("implied", string(Nereus._sci_label("K_k1", pa)))
                @test !occursin("implied", string(Nereus._sci_label("K_k1", pr)))
            end
        end
    end

    @testset "astrometric eccentricity has the same physical domain without RV" begin
        function seat_e!(th, k, e)
            block = th.params.layout.planet_blocks[k]
            ew = th.params.config.parametrization.ew
            if ew === :ew
                th.values[block.e1], th.values[block.e2] = e, 0.0
            elseif e == 1.0
                th.values[block.e1], th.values[block.e2] = 1.0, 0.0
            else
                v = ew === :sesinw ? sqrt(e / 2) : e / sqrt(2)
                th.values[block.e1], th.values[block.e2] = v, v
            end
            return th
        end
        payloads = ((; iad = gaia), (; iad = hip), (; iad = iad),
                    (; hgca = hgca), (; hgca = hgca, gost = gost, hip_scans = hip),
                    (; g23h = g23h), (; g23h = g23h, gost = gost, hip_scans = hip),
                    (; iad = hip, gost = gost, gaia_dr3 = dr3),
                    (; iad = iad, relastrom = rel))
        for payload in payloads, mass in (:K_driven, :M_sec_driven, :a_driven),
            ew in (:sesinw, :esinw, :ew)
            d = dataset(astrom = payload)
            p, th = setup([AS_ONLY], d; mass, ew)
            ws = Nereus.PTWorkspace(p, 1; n_obs = length(d.t_rv))
            target = NereusTarget(p, d; unconstrained = false)
            for e in (ew === :ew ? (1.0, 1.2, NaN, -0.1) : (1.0, 1.2, NaN))
                seat_e!(th, 1, e)
                @test astrom_log_likelihood(th, d) == -Inf
                @test rv_log_likelihood(th, d) == -Inf
                @test rv_log_likelihood(th, d, ws) == -Inf
                @test target(th.values[p.layout.unfrozen_idx]) == -Inf
            end
            # A guard must not turn a nearly parabolic bound orbit into a cut.
            seat_e!(th, 1, 1 - 1e-6)
            pr, reference = setup([RVAS], d; mass, ew)
            seat_e!(reference, 1, 1 - 1e-6)
            @test isfinite(astrom_log_likelihood(th, d))
            @test samebits(astrom_log_likelihood(th, d), astrom_log_likelihood(reference, d))
            @test p.config.priors == pr.config.priors
        end

        d = dataset()
        p, th = setup([AS_ONLY, AS_ONLY], d)
        th.td = TransDimState(max_planets = 2)
        activate_planet!(th.td, 1)
        seat_e!(th, 2, NaN)  # Parked trans-dimensional slots carry arbitrary values.
        @test isfinite(astrom_log_likelihood(th, d))
        @test isfinite(rv_log_likelihood(th, d))
        th.td.as_active[1] = false
        seat_e!(th, 1, 1.2)
        @test astrom_log_likelihood(th, d) == -Inf
        @test rv_log_likelihood(th, d) == -Inf
        @test astrom_log_likelihood(th, dataset(astrom = (;))) == 0.0

        # The rejection keeps the likelihood's element type under autodiff.
        dual = Theta{ForwardDiff.Dual{Nothing, Float64, 1}}(p, th.values; td = th.td)
        rejected = astrom_log_likelihood(dual, d)
        @test rejected isa eltype(dual.values)
        @test ForwardDiff.value(rejected) == -Inf
        @test all(iszero, ForwardDiff.partials(rejected))
    end

    @testset "checkpoints distinguish the bound-orbit astrometric domain" begin
        d = dataset()
        p, _ = setup([AS_ONLY], d)
        fp = Nereus.run_fingerprint(p, d; seed = 7)
        @test get(fp, :astrom_bound_orbits, nothing) === 1
        without_domain(f) = (; (k => v for (k, v) in pairs(f)
                                if k !== :astrom_bound_orbits)...)
        legacy = without_domain(fp)
        cached = (; step = 11, logL = [123.0])
        mktempdir() do dir
            path = joinpath(dir, "checkpoint.jls")
            Nereus.write_checkpoint(path, "pt_emcee", legacy, cached)
            err = try
                Nereus.read_checkpoint(path, "pt_emcee", fp)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            if err isa ArgumentError
                @test occursin("astrom_bound_orbits", sprint(showerror, err))
            end
            Nereus.write_checkpoint(path, "pt_emcee", fp, cached)
            @test isequal(Nereus.read_checkpoint(path, "pt_emcee", fp), cached)

            # The RV decode already rejected invalid e in ordinary joint fits;
            # their historical fingerprints must remain compatible.
            for mode in (RVAS, RVPMAS)
                dr = dataset(phot = mode == RVPMAS)
                pr, _ = setup([mode], dr)
                rfp = Nereus.run_fingerprint(pr, dr; seed = 7)
                @test !haskey(rfp, :astrom_bound_orbits)
                Nereus.write_checkpoint(path, "pt_emcee", without_domain(rfp), cached)
                @test isequal(Nereus.read_checkpoint(path, "pt_emcee", rfp), cached)
            end
        end

        # Without RV observations even an RVAS slot bypassed the RV decode.
        da = Data(iad = iad)
        pa, _ = setup([RVAS], da)
        @test get(Nereus.run_fingerprint(pa, da), :astrom_bound_orbits, nothing) === 1
        # No astrometry means no change to this likelihood's support. Neither
        # does astrometry without an astrometric companion (the single-star fit).
        @test !haskey(Nereus.run_fingerprint(p, dataset(astrom = (;))), :astrom_bound_orbits)
        p0 = Params(max_kplanet = 0, planet_modes = PlanetDataSources[],
                    data = da, M_s = 1.0, stability = :none)
        @test !haskey(Nereus.run_fingerprint(p0, da), :astrom_bound_orbits)
    end

    @testset "job config and missing absolute astrometry" begin
        cfg = Dict("model" => Dict("max_kplanet" => 2, "planet_modes" => ["RVPMAS", "AS_ONLY"]))
        star = Nereus._build_star(Dict("M_s" => 1.0, "R_s" => 1.0))
        p, _, _ = Nereus._build_model(cfg, dataset(phot = true), star, ["X"], ["T"])
        @test p.config.planet_modes == [RVPMAS, AS_ONLY]
        @test "AS_ONLY" in Nereus._KNOWN_PLANET_MODES
        # Each measured absolute-astrometry family can support the mode.
        for payload in ((; iad = gaia), (; iad = hip), (; hgca = hgca),
                        (; g23h = g23h))
            accepted, _, _ = Nereus._build_model(cfg, dataset(astrom = payload, phot = true),
                                                star, ["X"], ["T"])
            @test accepted.config.planet_modes == [RVPMAS, AS_ONLY]
        end
        for payload in ((;), (; relastrom = rel), (; gost = gost), (; hip_scans = hip),
                        (; gaia_dr3 = dr3), (; gaia_dr3 = dr3, gost = gost))
            d = dataset(astrom = payload, phot = true)
            err = try
                Nereus._build_model(cfg, d, star, ["X"], ["T"])
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("AS_ONLY", sprint(showerror, err))
            @test occursin("absolute astrometry", sprint(showerror, err))
            @test_throws ArgumentError setup([AS_ONLY], d)
        end
    end

    @testset "epoch-only synthetic MAP recovery" begin
        # P and K close to the candidate outer companion. Eccentricity, phase,
        # stellar mass and parallax are fixed; P, K, inc and Omega are recovered.
        # Noiseless abscissae keep the tolerance deterministic.
        priors = Dict{String, PriorSpec}(
            "P_k1" => UniformPrior(900.0, 1600.0), "K_k1" => UniformPrior(1.0, 10.0),
            "inc_k1" => UniformPrior(0.6, 1.5), "Omega_k1" => UniformPrior(1.5, 2.8),
            "sesinw_k1" => FixedPrior(0.3), "secosw_k1" => FixedPrior(0.4),
            "Mo_k1" => FixedPrior(1.0), "plx" => FixedPrior(100.0),
            "gamma_X" => FixedPrior(0.0), "sigma_X" => FixedPrior(0.0))
        d = dataset(astrom = (; iad = gaia))
        _, gen = setup([RVAS], d; priors = priors)
        _, orbs, ms = Nereus._iad_active_orbits(gen, 1.0, 100.0, d.t_ref)
        for j in eachindex(gaia.t)
            gaia.abscissa[j] = Nereus.along_scan_projection(
                Nereus.star_reflex_offset(orbs[1], gaia.t[j], ms[1])..., gaia.psi[j]) +
                100.0 * gaia.parallax_factor[j] + 1.3 * sin(gaia.psi[j]) - 0.7 * cos(gaia.psi[j]) +
                40.0 * sin(gaia.psi[j]) * gaia.pm_factor[j] - 25.0 * cos(gaia.psi[j]) * gaia.pm_factor[j]
        end
        p, th = setup([AS_ONLY], d; priors = priors)
        init = Dict("P_k1" => 1190.0, "K_k1" => 5.0, "inc_k1" => 1.1, "Omega_k1" => 2.2)
        result = sample_map(NereusTarget(p, d; unconstrained = false);
            init = [init[nm] for nm in p.layout.unfrozen_names], n_starts = 1, maxiter = 1000)
        @test isfinite(result.log_posterior)
        @test !result.railed
        recovered = Dict(result.param_names .=> result.x_map)
        @test recovered["P_k1"] ≈ 1237.0 rtol = 0.005
        @test recovered["K_k1"] ≈ 4.0 rtol = 0.01
        @test recovered["inc_k1"] ≈ 1.0 atol = 0.01
        @test recovered["Omega_k1"] ≈ 2.0 atol = 0.01
    end
end
