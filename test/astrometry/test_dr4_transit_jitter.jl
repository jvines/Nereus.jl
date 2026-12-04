using Test, Nereus, LinearAlgebra, Random, Statistics, ForwardDiff
import Distributions
import Optim

const _TJ_ORB = (P = 730.5, e = 0.3, ω = 0.5, Ω = 1.2, i = 1.0,
                 M = 1.0, M_sec = 0.05, tp = 57100.0, plx = 20.0)

function _tj_iad(; n_tr = 40, n_ccd = 9, shared = 0.0, seed = 918, dr4 = true)
    rng = MersenneTwister(seed)
    o = _TJ_ORB
    orb = Nereus.build_orbit(o.P, o.e, o.ω, o.Ω, o.i, o.M, o.M_sec, o.tp, o.plx)
    t = Float64[]; a = Float64[]; psi = Float64[]; pf = Float64[]; pm = Float64[]
    for k in 1:n_tr
        tk = 57000.0 + 2400 * (k - 0.5) / n_tr
        ψ0 = 2π * rand(rng)
        common = shared * randn(rng)
        for c in 1:n_ccd
            tj = tk + (c - 1) * 5 / 86400
            ψ = ψ0 + (c - 1) * 3.6e-6
            p = sin(2π * (tj - 57000) / 365.25 - ψ)
            μ = (tj - 58200) / 365.25
            ra, de = Nereus.star_reflex_offset(orb, tj, o.M_sec)
            push!(t, tj); push!(psi, ψ); push!(pf, p); push!(pm, μ)
            push!(a, (ra + 0.3 + 0.2μ) * sin(ψ) +
                     (de - 0.4 - 0.1μ) * cos(ψ) + o.plx * p + common + 0.13 * randn(rng))
        end
    end
    IADData(; t, abscissa = a, abscissa_err = fill(0.13, length(t)), psi,
            parallax_factor = pf, pm_factor = pm, dr4)
end

function _tj_setup(iad; kwargs...)
    d = Data(; iad)
    o = _TJ_ORB
    priors = Dict{String, PriorSpec}(
        "n_p" => FixedPrior(1), "M_pri" => FixedPrior(o.M), "plx" => FixedPrior(o.plx),
        "a_k1" => LogUniformPrior(0.5, 10.0), "M_sec_k1" => UniformPrior(0.001, 0.2),
        "sesinw_k1" => FixedPrior(sqrt(o.e) * sin(o.ω)),
        "secosw_k1" => FixedPrior(sqrt(o.e) * cos(o.ω)),
        "inc_k1" => FixedPrior(o.i), "Omega_k1" => FixedPrior(o.Ω),
        "Mo_k1" => UniformPrior(0.0, 2π))
    names = ["G$m" for m in 1:n_iad_inst(iad)]
    p = Params(max_kplanet = 1, planet_modes = [AS_ONLY], data = d,
        instruments = InstrumentConfig(iad = names), stability = :none,
        M_s = o.M, companion_light = :dark, priors = priors,
        parametrization = ParametrizationConfig(time = :Mo, mass = :a_driven); kwargs...)
    th = Theta(p)
    set_param!(th, "a_k1", ((o.M + o.M_sec) * (o.P / Nereus.KEPLER_YEAR_DAYS)^2)^(1/3))
    set_param!(th, "M_sec_k1", o.M_sec)
    set_param!(th, "Mo_k1", mod(2π * (d.t_ref - mjd_to_bjd(o.tp)) / o.P, 2π))
    for name in names
        set_param!(th, "sigma_iad_$name", 0.0)
    end
    d, p, th
end

# Independent full covariance and GLS marginal, using the same nuisance
# design but no rank-one identities or production accumulation helpers.
function _tj_dense(th, d)
    iad = d.iad
    n = n_iad(iad); nq = Nereus._iad_n_q(n_iad_inst(iad))
    X = zeros(n, nq)
    pos = Nereus._iad_pos_cols(n_iad_inst(iad))
    C = Matrix(Diagonal([iad.abscissa_err[j]^2 + iad_jitter(th, iad.inst[j])^2 for j in 1:n]))
    for j in 1:n
        m = iad.inst[j]; s, c = sincos(iad.psi[j]); pm = iad.pm_factor[j]
        X[j, pos[m]] = s; X[j, pos[m] + 1] = c
        X[j, 3] = s * pm; X[j, 4] = c * pm
    end
    for g in Nereus._iad_fov_transits(iad)
        C[g, g] .+= Nereus.dr4_transit_jitter(th, iad.inst[first(g)])^2
    end
    r = zeros(n)
    _, orbs, ms = Nereus._iad_active_orbits(th, astrom_M_pri(th), astrom_plx(th), d.t_ref)
    Nereus._iad_residuals!(r, iad, orbs, ms, astrom_plx(th))
    F = cholesky(Symmetric(C)); A = X' * (F \ X); v = X' * (F \ r)
    q = A \ v; oc = r - X * q
    ll = -0.5 * (dot(oc, F \ oc) + logdet(F) + logdet(Symmetric(A)) + (n - nq) * log(2π))
    ll, dot(oc, F \ oc)
end

@testset "DR4 per-transit correlated jitter" begin
    iad = _tj_iad()
    @testset "exact block likelihood and dense GLS marginal" begin
        # Heteroscedastic blocks, including a singleton and mixed missions.
        hip = _tj_iad(n_tr = 12, n_ccd = 1, dr4 = false, seed = 6)
        hetero = IADData(t = iad.t, abscissa = iad.abscissa,
            abscissa_err = [0.09 + 0.01 * mod(j - 1, 9) for j in eachindex(iad.t)],
            psi = iad.psi, parallax_factor = iad.parallax_factor, pm_factor = iad.pm_factor, dr4 = true)
        mixed = merge_iad(hip, hetero)
        d, p, th = _tj_setup(mixed; dr4_transit_jitter = true)
        @test mixed.dr4 == [false, true]
        @test Nereus.dr4_transit_jitter(th, 1) === 0.0
        @test !("sigma_dr4_transit_G1" in p.layout.names)
        @test "sigma_dr4_transit_G2" in p.layout.names
        for st in (0.0, 0.13, 0.8, 2.0), sc in (0.0, 0.17)
            set_param!(th, "sigma_dr4_transit_G2", st)
            set_param!(th, "sigma_iad_G2", sc)
            @test iad_log_likelihood(th, d) ≈ first(_tj_dense(th, d)) atol = 1e-10 rtol = 0
        end
        # A block with no catalogue design isolates the normalized Gaussian.
        for n in (1, 4, 9), split_scans in (false, true)
            e = n == 1 ? [0.13] : collect(range(0.09, 0.3; length = n))
            z = n == 1 ? [-0.3] : collect(range(-0.3, 0.7; length = n))
            b = IADData(t = 57000 .+ (0:n-1) .* 5 ./ 86400,
                abscissa = z, abscissa_err = e,
                psi = split_scans ? collect(0:n-1) .* 0.01 : zeros(n), dr4 = true)
            A = zeros(4, 4); v = zeros(4)
            rw, ld = Nereus._iad_normal_equations!(A, v, b, z, b.pm_factor, [1], [0.17^2], [0.8^2])
            C = Matrix(Diagonal(e.^2 .+ 0.17^2))
            for block in Nereus._iad_fov_transits(b); C[block, block] .+= 0.8^2; end
            F = cholesky(Symmetric(C))
            @test -rw/2 - ld - n/2*log(2π) ≈
                  -dot(z, F \ z)/2 - logdet(F)/2 - n/2*log(2π) atol = 1e-10 rtol = 0
        end
    end

    @testset "zero and off preserve the original path exactly" begin
        d0, p0, th0 = _tj_setup(iad)
        df, pf, thf = _tj_setup(iad; dr4_transit_jitter = false)
        d1, p1, th1 = _tj_setup(iad; dr4_transit_jitter = true)
        @test p0.layout.names == pf.layout.names
        @test th0.values == thf.values
        target0 = NereusTarget(p0, d0; unconstrained = false)
        @test Nereus._draw_from_prior(target0, MersenneTwister(3)) ==
              Nereus._draw_from_prior(target0, MersenneTwister(3); transit_jitter_start = true)
        @test !any(startswith("sigma_dr4_transit"), p0.layout.names)
        for sc in (0.0, 0.23)
            for th in (th0, thf, th1); set_param!(th, "sigma_iad_G1", sc); end
            set_param!(th1, "sigma_dr4_transit", 0.0)
            @test iad_log_likelihood(thf, df) === iad_log_likelihood(th0, d0)
            @test iad_log_likelihood(th1, d1) === iad_log_likelihood(th0, d0)
        end
        @test Nereus.run_fingerprint(p0, d0) == Nereus.run_fingerprint(pf, df)
        @test Nereus.run_fingerprint(p0, d0) != Nereus.run_fingerprint(p1, d1)
        @test Nereus._hash_skip(pf.config, :dr4_transit_jitter)
        @test Nereus._hash_skip(iad, :dr4)
        # The joint IAD + Gaia catalogue likelihood also retains its old bits.
        g = GOSTData(t = iad.t[1:9:end], psi = iad.psi[1:9:end],
                     parallax_factor = iad.parallax_factor[1:9:end])
        gaia = GaiaDR3Data(params = (0.0, 0.0, _TJ_ORB.plx, 0.2, -0.1),
            cov = Matrix(Diagonal(fill(0.1^2, 5))), t_ref = jyear_to_mjd(2016.0))
        dj = Data(iad = iad, gost = g, gaia_dr3 = gaia, t_ref = d0.t_ref)
        @test iad_log_likelihood(th1, dj) === iad_log_likelihood(th0, dj)
        set_param!(th1, "sigma_dr4_transit", 0.8)
        @test isfinite(iad_log_likelihood(th1, dj))
    end

    @testset "prior, provenance, gradients, diagnostics and summaries" begin
        d, p, th = _tj_setup(iad; dr4_transit_jitter = true)
        name = "sigma_dr4_transit"
        pr = p.config.priors[name]
        @test pr.dist isa Nereus.HalfCauchy
        @test pr.dist.scale == 0.13 && pr.hi == 130.0
        @test name in Nereus.jitter_names(p)
        @test Nereus.sci_param_unit(name, p) == ("mas", false)
        target = NereusTarget(p, d; unconstrained = false)
        jstart = findfirst(==(name), p.layout.unfrozen_names)
        starts = [Nereus._draw_from_prior(target, MersenneTwister(s); transit_jitter_start = true)[jstart] for s in 1:8]
        @test all(x -> 0.13 * exp(-0.1) <= x <= 0.13 * exp(0.1), starts)
        @test length(unique(starts)) == length(starts)
        @test iad_for_inst(iad, 1).dr4 == [true]
        @test bin_transits(iad; verbose = false)[1].dr4 == [true]
        @test clip_transit_outliers(iad; verbose = false)[1].dr4 == [true]
        set_param!(th, name, 0.8)
        fit = Nereus._iad_oc(th, d)
        @test fit.σ ≈ fill(sqrt(0.13^2 + 0.8^2), n_iad(iad))
        np = Nereus._iad_normal_points(d.iad, fit.oc, 0.01; σ = fit.σ, theta = th)
        @test np.σ ≈ fill(sqrt(0.13^2 / 9 + 0.8^2), length(np.σ))
        @test sum(fit.chi2) ≈ last(_tj_dense(th, d)) atol = 1e-10
        per = Nereus._iad_chi2_per_inst(th, d, p)
        @test sum(first(v) for v in values(per)) ≈ last(_tj_dense(th, d)) atol = 1e-10
        summary = Nereus._dr4_transit_jitter_summary(p, d; theta = th)
        @test summary["enabled"] === true
        @test summary["datasets"][1]["sigma_transit_mas"] == 0.8
        f = x -> iad_log_likelihood(Theta(p, x), d)
        g = ForwardDiff.gradient(f, th.values)
        @test all(isfinite, g)
        j = p.layout.name_to_idx[name]; h = 1e-6
        xp = copy(th.values); xm = copy(th.values); xp[j] += h; xm[j] -= h
        @test g[j] ≈ (f(xp) - f(xm)) / (2h) rtol = 1e-5 atol = 1e-5
    end

    @testset "synthetic MAP: 0.8 mas common, 0.13 mas white, orbit recovery" begin
        d, p, th = _tj_setup(_tj_iad(n_tr = 240, shared = 0.8); dr4_transit_jitter = true)
        o = _TJ_ORB
        phase0 = th.values[p.layout.name_to_idx["Mo_k1"]]
        # Fit mass, period, phase and both noise amplitudes together. Other
        # orbital elements and parallax have fixed priors in this experiment.
        function objective(x)
            mass, period, phase, st, sc = exp(x[1]), exp(x[2]), x[3], exp(x[4]), exp(x[5])
            set_param!(th, "a_k1", ((o.M + mass) * (period / Nereus.KEPLER_YEAR_DAYS)^2)^(1/3))
            set_param!(th, "M_sec_k1", mass); set_param!(th, "Mo_k1", phase)
            set_param!(th, "sigma_dr4_transit", st); set_param!(th, "sigma_iad_G1", sc)
            # MAP in the physical parameter measure: no log-coordinate Jacobian.
            -(iad_log_likelihood(th, d) + Nereus.log_prior(th))
        end
        x0 = [log(0.045), log(700.0), phase0 + 0.1, log(0.6), log(0.03)]
        # An explicit initial simplex: Optim's default one made Nelder-Mead stop
        # before its first iteration here.
        result = Optim.optimize(objective, x0,
            Optim.NelderMead(; initial_simplex = Optim.AffineSimplexer(a = 0.05, b = 0.3)),
            Optim.Options(iterations = 3000))
        @test Optim.converged(result)
        x = Optim.minimizer(result)
        @test abs(exp(x[4]) / 0.8 - 1) < 0.2
        @test abs(exp(x[1]) / o.M_sec - 1) < 0.1
        @test abs(exp(x[2]) / o.P - 1) < 0.03
        @test abs(rem2pi(x[3] - phase0, RoundNearest)) < 0.1
        @test exp(x[5]) < 0.05
    end

    @testset "job and typed configuration, multiple DR4 sets, no CCD jitter" begin
        cfg = Dict{String, Any}("model" => Dict("max_kplanet" => 0,
            "planet_modes" => String[], "dr4_transit_jitter" => true))
        d = Data(; iad)
        p, _, _ = Nereus._build_model(cfg, d, Nereus._build_star(Dict()),
                                     String[], String[], String[], ["G"])
        @test "sigma_dr4_transit" in p.layout.names
        typed = Nereus._target_from([Dict{String, Any}("source" => "AS", "iad" => iad)], 1;
                                    dr4_transit_jitter = true)
        @test "sigma_dr4_transit" in typed.params.layout.names
        two = merge_iad(iad, _tj_iad(n_tr = 12, seed = 7))
        dd = Data(iad = two)
        pp = Params(max_kplanet = 0, planet_modes = PlanetDataSources[], data = dd,
            dr4_transit_jitter = true, stability = :none)
        @test all(n -> n in pp.layout.names, ["sigma_dr4_transit_IAD1", "sigma_dr4_transit_IAD2"])
        @test !any(startswith("sigma_iad_"), pp.layout.names)
        @test Nereus.without_density_reparam(pp, dd).config.dr4_transit_jitter
        # Provenance affects the enabled fingerprint even if the slot names
        # and priors coincide (the datum may have been constructed manually).
        @test haskey(Nereus.run_fingerprint(pp, dd), :dr4_transit_instruments)
        vals = Dict("t" => iad.t, "abscissa" => iad.abscissa,
            "abscissa_err" => iad.abscissa_err, "psi" => iad.psi,
            "parallax_factor" => iad.parallax_factor, "pm_factor" => iad.pm_factor, "dr4" => true)
        @test Nereus._parse_iad_block(Dict("values" => vals)).dr4 == [true]
    end
end
