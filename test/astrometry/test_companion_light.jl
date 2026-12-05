# The photocentre of a luminous single-lined companion (`CompanionLight`).
#
# Absolute astrometry sees the photocentre, on a_rel (B − β), B = M2/(M1+M2),
# β = L2/(L1+L2) in G; the RVs see the primary, on a_rel B. With the companion
# treated as dark, a stellar companion's astrometric orbit is too large for
# its RV, and a joint fit shrinks K: HIP 54104 (G5V + 0.45 M☉, ΔG ≈ 4.3) came
# out 9σ low, K = 7048 ± 11 m/s against 7145 m/s from the RVs alone.
#
# Pinned here: the relation in G, β = 0 reproducing the dark likelihood to the
# last bit (planets and brown dwarfs unchanged under the default), the
# photocentre amplitude a_rel (B − β) with the RV untouched, a joint profile
# that recovers K for a luminous companion where the dark model biases it, the
# config surface, the derived β / ΔG, and the checkpoint fingerprint.

using Nereus, Test, Random, MCMCChains
using Nereus: IADData
using ForwardDiff: derivative

const _M1, _PLX = 0.97, 15.0

# RV + Gaia-like epoch astrometry of a P = 1200 d companion, generated with the
# photocentre of `light_gen` (`CompanionLight` mode) and fitted with
# `companion_light`. Noiseless unless `noise`.
function _binary_target(; M_sec = 0.45, light_gen = :ms, companion_light = nothing,
                          σ_rv = 50.0, σ_as = 0.03, noise = false, seed = 3,
                          e_sw = 0.3, e_cw = 0.4, inc = 1.0, P = 1200.0)
    rng = MersenneTwister(seed)
    truth = Dict("P_k1" => P, "M_sec_k1" => M_sec, "sesinw_k1" => e_sw,
                 "secosw_k1" => e_cw, "inc_k1" => inc, "Omega_k1" => 2.0,
                 "Mo_k1" => 1.0, "plx" => _PLX)
    n_rv, n_as = 15, 200
    t_rv = sort(2_455_000.0 .+ 3000 .* rand(rng, n_rv))
    t_as = sort(2_457_000.0 .+ 1800 .* rand(rng, n_as))
    psi = 2π .* rand(rng, n_as)
    plxf = sin.(2π .* (t_as .- 2_457_000.0) ./ 365.25 .- psi)
    pmf = (t_as .- 2_457_388.5) ./ 365.25
    pl = (P = LogUniformPrior(100.0, 5000.0), M_sec = LogUniformPrior(0.001, 1.5),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi), Mo = UniformPrior(0.0, 2pi))
    mk(rvv, ab, cl) = build_target(
        M_pri = _M1, planets = (b = pl,),
        rv = (X = (data = (t = t_rv, rv = rvv, rv_err = fill(σ_rv, n_rv)),
                   sigma = 0.0, gamma = 0.0),),
        iad = IADData(t = t_as, abscissa = ab, abscissa_err = fill(σ_as, n_as),
                      psi = psi, parallax_factor = plxf, pm_factor = pmf,
                      inst = ones(Int, n_as), ref_params = [ntuple(_ -> 0.0, 5)],
                      abscissa_kind = [:absolute]),
        iad_names = String[], plx = NormalPrior(_PLX, 0.02), M_s = _M1,
        companion_light = cl)
    # Generate with the generating light model, at the truth.
    gen = mk(zeros(n_rv), zeros(n_as), light_gen)
    θg = Theta{Float64}(gen.params)
    for (k, v) in truth
        set_param!(θg, k, v)
    end
    rv = first(Nereus.rv_predictions(θg, gen.data)) .+ (noise ? σ_rv .* randn(rng, n_rv) : 0.0)
    _, orbs, Ms = Nereus._iad_active_orbits(θg, _M1, _PLX, gen.data.t_ref)
    ab = [Nereus.along_scan_projection(
              Nereus.star_reflex_offset(orbs[1], t_as[j], Ms[1])..., psi[j]) +
          _PLX * plxf[j] + 1.3 * sin(psi[j]) - 0.7 * cos(psi[j]) +
          40.0 * sin(psi[j]) * pmf[j] - 25.0 * cos(psi[j]) * pmf[j] +
          (noise ? σ_as * randn(rng) : 0.0) for j in 1:n_as]
    target = mk(rv, ab, companion_light)
    θ = Theta{Float64}(target.params)
    for (k, v) in truth
        set_param!(θ, k, v)
    end
    return target, θ, truth
end

_ll(θ, target) = Nereus.rv_log_likelihood(θ, target.data)

# Profile the joint log-likelihood over M_sec (P and the angles at the truth):
# K follows M_sec through the mass function, the astrometric orbit through B.
function _profile_msec(target, θ; grid = 0.36:0.0005:0.50)
    lls = map(grid) do m
        set_param!(θ, "M_sec_k1", m)
        _ll(θ, target)
    end
    m_best = grid[argmax(lls)]
    set_param!(θ, "M_sec_k1", m_best)
    return m_best, planet_K(θ, 1)
end

@testset "luminous companion photocentre" begin

    @testset "main-sequence relation in G" begin
        ms = [0.08, 0.1, 0.2, 0.45, 0.7, 0.97, 1.0, 1.3, 2.0, 4.0]
        mg = ms_abs_G.(ms)
        @test issorted(mg; rev = true)
        @test ms_abs_G(1.0) ≈ 4.635                  # G2V
        @test ms_abs_G(0.98) ≈ 4.801                 # G5V
        # HIP 54104: G5V + 0.45 M☉ gives ΔG ≈ 4.3, β ≈ 0.02.
        dG = ms_abs_G(0.45) - ms_abs_G(0.97)
        @test 4.2 < dG < 4.45
        @test 0.015 < light_fraction(dG) < 0.022
        @test light_fraction(0.0) == 0.5
        # beyond the table: extended, still monotonic and finite
        @test isfinite(ms_abs_G(8.0)) && ms_abs_G(8.0) < ms_abs_G(5.4)
    end

    @testset "β = 0 is the dark likelihood, to the last bit" begin
        target_d, θd, _ = _binary_target(companion_light = :dark)
        target_0, θ0, _ = _binary_target(companion_light = Dict("k1" => Dict("beta" => 0.0)))
        @test _ll(θd, target_d) === _ll(θ0, target_0)
        # Dark: the reflex mass is the companion mass itself, as before.
        _, _, Ms = Nereus._iad_active_orbits(θd, _M1, _PLX, target_d.data.t_ref)
        @test Ms[1] === planet_M_sec(θd, 1)
        # A planet and a brown dwarf under the default (:ms) are dark.
        for m in (0.001, 0.05, 0.079)
            tp, θp, _ = _binary_target(M_sec = m, light_gen = :dark)
            tq, θq, _ = _binary_target(M_sec = m, light_gen = :dark,
                                       companion_light = :dark)
            @test tp.params.config.companion_light[1].mode === :ms
            @test companion_beta(θp, 1, _M1, m) === 0.0
            @test _ll(θp, tp) === _ll(θq, tq)
        end
    end

    @testset "photocentre on a_rel (B − β); the RV is the primary's" begin
        # circular, face-on: the reflex is a circle of radius a ϖ (B − β)
        tm, θm, _ = _binary_target(e_sw = 0.0, e_cw = 0.0, inc = 0.0)
        td, θd, _ = _binary_target(e_sw = 0.0, e_cw = 0.0, inc = 0.0,
                                   companion_light = :dark)
        a = planet_a(θm, 1); M2 = planet_M_sec(θm, 1)
        B = M2 / (_M1 + M2)
        β = companion_beta(θm, 1, _M1, M2)
        @test 0.015 < β < 0.022
        @test companion_dG(θm, 1, _M1, M2) ≈ ms_abs_G(M2) - ms_abs_G(_M1)
        orb, Meff = Nereus._planet_orbit(θm, 1, _M1, _PLX, tm.data.t_ref)
        @test Meff ≈ photocentre_mass(M2, _M1, β)
        for t in (2_457_000.0, 2_457_333.0, 2_457_777.0)
            @test hypot(star_reflex_offset(orb, t, Meff)...) ≈ a * _PLX * (B - β) rtol = 1e-9
            orb_d, Md = Nereus._planet_orbit(θd, 1, _M1, _PLX, td.data.t_ref)
            @test hypot(star_reflex_offset(orb_d, t, Md)...) ≈ a * _PLX * B rtol = 1e-9
            # the relative orbit is the same orbit
            @test all(relastrom_offset(orb, t) .≈ relastrom_offset(orb_d, t))
        end
        # RV: same K, same predicted velocities
        @test planet_K(θm, 1) === planet_K(θd, 1)
        @test first(Nereus.rv_predictions(θm, tm.data)) == first(Nereus.rv_predictions(θd, td.data))
        # a fixed β and a fixed ΔG do what they say
        tb, θb, _ = _binary_target(companion_light = Dict("k1" => Dict("beta" => 0.1)))
        @test companion_beta(θb, 1, _M1, M2) == 0.1
        tg, θg, _ = _binary_target(companion_light = Dict("k1" => Dict("dG" => 2.5)))
        @test companion_beta(θg, 1, _M1, M2) ≈ 1 / (1 + 10.0)
    end

    @testset "K recovered for a luminous companion; the dark model biases it" begin
        target_m, θm, truth = _binary_target()
        K_true = planet_K(θm, 1)
        m_ms, K_ms = _profile_msec(target_m, θm)
        @test abs(m_ms - truth["M_sec_k1"]) <= 0.0005
        @test abs(K_ms - K_true) / K_true < 2e-3
        target_d, θd, _ = _binary_target(companion_light = :dark)
        m_dk, K_dk = _profile_msec(target_d, θd)
        @test m_dk < truth["M_sec_k1"] - 0.02          # dark: too small an orbit
        @test (K_true - K_dk) / K_true > 0.02           # and K pulled low
        # with noise the luminous model still sits on the truth
        target_n, θn, _ = _binary_target(noise = true)
        m_n, K_n = _profile_msec(target_n, θn)
        @test abs(K_n - K_true) / K_true < 5e-3
    end

    @testset "sampled β and ΔG" begin
        tf, θf, _ = _binary_target(companion_light = Dict("k1" => Dict("beta" => "free")))
        @test "beta_G_k1" in tf.params.layout.unfrozen_names
        @test tf.params.config.priors["beta_G_k1"] == UniformPrior(0.0, 0.5)
        tx, θx, _ = _binary_target(companion_light = Dict("k1" => Dict("beta" => 0.07)))
        set_param!(θf, "beta_G_k1", 0.07)
        @test _ll(θf, tf) ≈ _ll(θx, tx) rtol = 1e-12
        tg, θg, _ = _binary_target(companion_light = [Dict("dG" => "free")])
        @test "dG_k1" in tg.params.layout.unfrozen_names
        set_param!(θg, "dG_k1", 3.0)
        @test companion_beta(θg, 1, _M1, 0.45) ≈ light_fraction(3.0)
        # a gradient flows through a sampled β
        d = derivative(b -> (θd = Theta{typeof(b)}(tf.params);
                             θd.values .= θf.values; set_param!(θd, "beta_G_k1", b);
                             Nereus.rv_log_likelihood(θd, tf.data)), 0.05)
        @test isfinite(d) && d != 0
    end

    @testset "config surface" begin
        modes = [RVAS, RV_ONLY]
        cl = resolve_companion_light(nothing, modes)
        @test cl[1].mode === :ms && cl[2].mode === :dark
        @test all(c -> c.mode === :dark, resolve_companion_light("dark", modes))
        @test resolve_companion_light(Dict(:k1 => 0.03), modes)[1] ==
              CompanionLight(:beta; value = 0.03)
        @test resolve_companion_light(Dict("1" => Dict("delta_G" => 4.3)), modes)[1] ==
              CompanionLight(:dG; value = 4.3)
        @test resolve_companion_light(Dict("k1" => Dict("mode" => "ms", "min_mass" => 0.1)),
                                      modes)[1].min_mass == 0.1
        @test_throws ArgumentError resolve_companion_light(Dict("k2" => "ms"), modes)
        @test_throws ArgumentError resolve_companion_light(Dict("k3" => "ms"), modes)
        @test_throws ArgumentError resolve_companion_light("bright", modes)
        @test_throws ArgumentError resolve_companion_light(Dict("k1" => Dict("beta" => 1.2)), modes)
        @test_throws ArgumentError resolve_companion_light([:ms], modes)
        # an SB2 keeps its own f_light
        @test resolve_companion_light(nothing, [BINARY])[1].mode === :dark
        # the job validator reports a bad block instead of throwing later
        cfg = Dict("model" => Dict("max_kplanet" => 1, "planet_modes" => ["RVAS"],
                                   "companion_light" => Dict("k1" => "bright")))
        err = try Nereus._validate_config(cfg); nothing catch e; e end
        @test err isa ArgumentError && occursin("model.companion_light", err.msg)
    end

    @testset "derived β, ΔG and photocentre orbit" begin
        target, θ, truth = _binary_target()
        nm = target.params.layout.unfrozen_names
        arr = zeros(4, length(nm) + 1, 1)
        for i in 1:4, (j, x) in enumerate(nm)
            arr[i, j, 1] = θ.values[target.params.layout.name_to_idx[x]]
        end
        chains = Chains(arr, vcat(Symbol.(nm), :lp))
        d = only(compute_derived(chains, target.params; M_s = _M1)).values
        @test all(d["beta_G"] .≈ companion_beta(θ, 1, _M1, truth["M_sec_k1"]))
        @test all(d["dG"] .≈ ms_abs_G(0.45) - ms_abs_G(_M1))
        B = 0.45 / (_M1 + 0.45)
        @test all(d["alpha_phot"] .≈ d["alpha_rel"] .* (B .- d["beta_G"]))
        @test Nereus.derived_unit("dG") == "mag"
        # a planet: nothing added
        tp, θp, _ = _binary_target(M_sec = 0.002, light_gen = :dark)
        arr2 = zeros(2, length(nm) + 1, 1)
        for i in 1:2, (j, x) in enumerate(nm)
            arr2[i, j, 1] = θp.values[tp.params.layout.name_to_idx[x]]
        end
        dp = only(compute_derived(Chains(arr2, vcat(Symbol.(nm), :lp)), tp.params;
                                  M_s = _M1)).values
        @test !haskey(dp, "beta_G")
    end

    @testset "checkpoint fingerprint" begin
        target_d, _, _ = _binary_target(companion_light = :dark)
        target_m, _, _ = _binary_target()
        # all dark is the model before the option: its field is not hashed
        @test Nereus._hash_skip(target_d.params.config, :companion_light)
        @test !Nereus._hash_skip(target_m.params.config, :companion_light)
        @test Nereus.content_hash(target_d.params.config) !=
              Nereus.content_hash(target_m.params.config)
    end
end
