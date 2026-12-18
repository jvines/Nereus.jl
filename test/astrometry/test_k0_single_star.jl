# The K = 0 single-star astrometric model.
#
# With no astrometric planet (max_kplanet = 0, or every planet RV-only) the
# intermediate astrometry -- Hipparcos IAD, Gaia DR4 epoch astrometry -- is
# still fitted: zero reflex, the same sampled parallax, the same marginalised
# zero points and shared proper motion, the same `sigma_iad_*` jitters as with
# a companion. So ln Z(K = 0) and ln Z(K = 1) differ only by the orbit:
#
#   1. a K = 0 config with IAD + Gaia DR4 epoch astrometry + RVs (Gaia RVS
#      among them) builds from the K = 1 priors (plx and M_pri included), and
#      its ln L at given single-star parameters is the K = 1 ln L at M_sec → 0;
#   2. on single-star data, ln Z(K = 0) ≥ ln Z(K = 1);
#   3. an RV-only planet adds no reflex to the astrometry, and leaves the other
#      planets' reflex and the single-star terms as they are.

using Random: MersenneTwister

const _K0 = (plx = 12.0, pm = (35.0, -20.0), M_pri = 1.2,
             t_hip = 48_348.5625,     # J1991.25, MJD
             t_gaia = 57_388.5)       # J2016.0, MJD

# Hipparcos-like abscissae (instrument 1) and Gaia DR4-like epoch astrometry
# (instrument 2, transits of a few CCDs), absolute, on MJD. The star moves with
# the proper motion `pm` (mas/yr) from J2000 and wobbles with parallax `plx`;
# `orb` adds a companion's reflex.
function _k0_iad(rng; plx = _K0.plx, pm = _K0.pm, orb = nothing, M_sec = 0.0)
    function one(ts, σ, t_epoch)
        n = length(ts)
        psi = 2π .* rand(rng, n)
        pf = sin.(2π .* (ts .- t_epoch) ./ 365.25 .- psi)
        a = similar(ts)
        for j in 1:n
            yr = (ts[j] - 51_544.5) / 365.25
            Δα, Δδ = pm[1] * yr, pm[2] * yr
            if orb !== nothing
                ra, de = Nereus.star_reflex_offset(orb, ts[j], M_sec)
                Δα += ra; Δδ += de
            end
            a[j] = Δα * sin(psi[j]) + Δδ * cos(psi[j]) + plx * pf[j] + σ * randn(rng)
        end
        return IADData(t = ts, abscissa = a, abscissa_err = fill(σ, n), psi = psi,
                       parallax_factor = pf, pm_factor = (ts .- t_epoch) ./ 365.25)
    end
    t_h = sort(_K0.t_hip - 500.0 .+ 1100.0 .* rand(rng, 60))
    t_g = Float64[]
    for k in 1:30
        tk = 56_900.0 + 1000.0 * (k - 0.5) / 30
        append!(t_g, tk .+ (0:3) .* (5.0 / 86400))
    end
    return merge_iad(one(t_h, 1.0, _K0.t_hip), one(t_g, 0.1, _K0.t_gaia))
end

# RVs on full BJD: a ground instrument and the Gaia RVS epoch RVs.
function _k0_rvs(rng; orb_rv = nothing)
    t1 = sort(2_454_000.0 .+ 5000.0 .* rand(rng, 30))
    t2 = sort(2_456_900.0 .+ 1000.0 .* rand(rng, 12))
    t = vcat(t1, t2)
    err = vcat(fill(5.0, 30), fill(400.0, 12))
    rv = err .* randn(rng, length(t)) .+ vcat(fill(-1500.0, 30), fill(-1200.0, 12))
    orb_rv === nothing || (rv .+= orb_rv.(t))
    return t, rv, err, vcat(fill(1, 30), fill(2, 12))
end

function _k0_data(; seed = 3, orb = nothing, M_sec = 0.0, orb_rv = nothing)
    rng = MersenneTwister(seed)
    iad = _k0_iad(rng; orb, M_sec)
    t, rv, err, inst = _k0_rvs(rng; orb_rv)
    return Data(; t_rv = t, rv = rv, rv_err = err, rv_inst = inst, iad = iad)
end

const _K0_INST = InstrumentConfig(rv = ["FEROS", "Gaia"], iad = ["", "GaiaDR4"])

# The system priors a K = 1 job config carries, plx and M_pri among them.
_k0_system_priors() = Dict{String, PriorSpec}(
    "plx" => NormalPrior(_K0.plx, 0.5),
    "M_pri" => NormalPrior(_K0.M_pri, 0.05),
    "gamma_FEROS" => UniformPrior(-3000.0, 0.0),
    "gamma_Gaia" => UniformPrior(-3000.0, 0.0),
    "sigma_FEROS" => LogUniformPrior(0.1, 100.0),
    "sigma_Gaia" => LogUniformPrior(0.1, 2000.0),
    "sigma_iad_GaiaDR4" => ModJeffreysPrior(0.05, 1.0))

_k0_planet_priors(k; mode_as = true) = Dict{String, PriorSpec}(
    "a_k$k" => LogUniformPrior(1.0, 6.0),
    "M_sec_k$k" => LogUniformPrior(0.01, 0.3),
    "sesinw_k$k" => FixedPrior(0.0), "secosw_k$k" => FixedPrior(0.0),
    "Mo_k$k" => UniformPrior(0.0, 2π),
    (mode_as ? ("inc_k$k" => SinePrior(), "Omega_k$k" => UniformPrior(0.0, 2π)) : ())...)

function _k0_params(data, modes; priors = _k0_system_priors(), M_s = _K0.M_pri,
                    instruments = _K0_INST)
    K = length(modes)
    pri = copy(priors)
    for k in 1:K
        merge!(pri, _k0_planet_priors(k; mode_as = has_as(modes[k])))
    end
    K > 0 && (pri["n_p"] = FixedPrior(Float64(K)))
    return Params(max_kplanet = K, planet_modes = modes, instruments = instruments,
                  data = data, stability = :none, M_s = M_s,
                  parametrization = ParametrizationConfig(time = :Mo, mass = :a_driven),
                  priors = pri)
end

function _k0_set_system!(th)
    set_param!(th, "plx", 11.8)
    set_param!(th, "gamma_FEROS", -1499.0); set_param!(th, "gamma_Gaia", -1210.0)
    set_param!(th, "sigma_FEROS", 2.0); set_param!(th, "sigma_Gaia", 50.0)
    set_param!(th, "sigma_iad_GaiaDR4", 0.07)
    return th
end

function _k0_set_planet!(th, k; a = 3.0, M_sec = 0.05, Mo = 1.1, inc = 0.9, Ω = 2.0)
    set_param!(th, "a_k$k", a); set_param!(th, "M_sec_k$k", M_sec)
    set_param!(th, "Mo_k$k", Mo)
    if "inc_k$k" in th.params.layout.names
        set_param!(th, "inc_k$k", inc); set_param!(th, "Omega_k$k", Ω)
    end
    return th
end

_k0_ll(th, data) = Nereus.rv_log_likelihood(th, data)   # RV + astrometry + the rest

@testset "K = 0 single-star astrometric model" begin
    data = _k0_data()

    @testset "K = 0 builds from the K = 1 priors; plx sampled, M_pri dropped" begin
        p0 = @test_logs (:info, r"`M_pri` prior is ignored") match_mode = :any _k0_params(
            data, PlanetDataSources[])
        @test "plx" in p0.layout.names
        @test !("M_pri" in p0.layout.names)
        @test "sigma_iad_GaiaDR4" in p0.layout.names
        @test p0.layout.systemic.plx != 0 && p0.layout.systemic.m_pri == 0
        @test "plx" in p0.layout.unfrozen_names
        # The default prior set gives K = 0 a plx prior too, so a config with
        # no priors at all builds.
        pd = Params(max_kplanet = 0, planet_modes = PlanetDataSources[],
                    instruments = _K0_INST, data = data, stability = :none)
        @test "plx" in pd.layout.names
        # ... and the target runs: finite log-density at a prior draw.
        tgt = NereusTarget(p0, data; unconstrained = false)
        th = _k0_set_system!(Theta(p0))
        @test isfinite(_k0_ll(th, data))
        # No stellar mass at all is fine at K = 0: nothing scales a reflex.
        pn = _k0_params(data, PlanetDataSources[]; M_s = NaN)
        @test isfinite(astrom_log_likelihood(_k0_set_system!(Theta(pn)), data))
        # Without intermediate astrometry there is no parallax to sample, and a
        # plx prior is dropped like M_pri.
        d_rv = Data(; t_rv = data.t_rv, rv = data.rv, rv_err = data.rv_err,
                    rv_inst = data.rv_inst)
        p_rv = _k0_params(d_rv, PlanetDataSources[];
                          instruments = InstrumentConfig(rv = ["FEROS", "Gaia"]),
                          priors = filter(kv -> kv[1] != "sigma_iad_GaiaDR4",
                                          _k0_system_priors()))
        @test !("plx" in p_rv.layout.names)
        # Params built before the data cannot know the slot is needed; the
        # target says so instead of fitting the abscissae at ϖ = 0.
        p_nodata = Params(max_kplanet = 0, planet_modes = PlanetDataSources[],
                          instruments = _K0_INST, stability = :none,
                          priors = filter(kv -> kv[1] != "plx", _k0_system_priors()))
        @test_throws r"no `plx` slot" NereusTarget(p_nodata, data)
    end

    @testset "ln L(K = 0) = ln L(K = 1) at M_sec → 0" begin
        p0 = _k0_params(data, PlanetDataSources[])
        p1 = _k0_params(data, [RVAS])
        th0 = _k0_set_system!(Theta(p0))
        th1 = _k0_set_planet!(_k0_set_system!(Theta(p1)), 1; M_sec = 1e-12)
        set_param!(th1, "n_p", 1)
        set_param!(th1, "M_pri", _K0.M_pri)
        ll0 = _k0_ll(th0, data)
        ll1 = _k0_ll(th1, data)
        @test isfinite(ll0)
        # The tolerance is the conditioning of the marginalised χ², not a model
        # difference: rᵀWr is ~1e10 here (abscissae of ~1000 mas, the proper
        # motion over 25 yr, against σ = 0.1 mas) and χ²_min ~ 1e2 is what is left
        # after vᵀA⁻¹v cancels it, so an ulp of difference in r (the K = 1 path
        # adds a 1e-11 mas reflex before the parallax term) shows at ~1e-7.
        tol = 1e-5
        @test ll1 ≈ ll0 atol = tol
        # Channel by channel: the astrometry alone, and the IAD term.
        @test astrom_log_likelihood(th1, data) ≈ astrom_log_likelihood(th0, data) atol = tol
        @test iad_log_likelihood(th1, data) ≈ iad_log_likelihood(th0, data) atol = tol
        # The parallax is live at K = 0: moving it moves ln L, through the
        # parallactic wobble the K = 1 model reads in the same way.
        set_param!(th0, "plx", 12.3); set_param!(th1, "plx", 12.3)
        @test iad_log_likelihood(th0, data) != ll0
        @test iad_log_likelihood(th1, data) ≈ iad_log_likelihood(th0, data) atol = tol
        # A massive companion is a different model, not the same one.
        _k0_set_planet!(th1, 1; M_sec = 0.1)
        @test iad_log_likelihood(th1, data) < iad_log_likelihood(th0, data) - 10
    end

    @testset "RV-only planets: no reflex, same single-star terms" begin
        # All planets RV-only: the astrometry is exactly the K = 0 model.
        p0 = _k0_params(data, PlanetDataSources[])
        pr = _k0_params(data, [RV_ONLY])
        # M_pri is sampled under its prior: under mass = :a_driven the RV-only
        # planet's period comes from a and M★ (`needs_mpri_slot`). It scales no
        # reflex, so the astrometry is still the single star's.
        @test "plx" in pr.layout.names && "M_pri" in pr.layout.unfrozen_names
        th0 = _k0_set_system!(Theta(p0))
        thr = _k0_set_planet!(_k0_set_system!(Theta(pr)), 1; M_sec = 0.1)
        set_param!(thr, "M_pri", _K0.M_pri)
        set_param!(thr, "n_p", 1)
        @test astrom_log_likelihood(thr, data) == astrom_log_likelihood(th0, data)
        # An RV-only planet beside an astrometric one: the astrometry sees the
        # astrometric planet's reflex and nothing from the RV-only one.
        p1  = _k0_params(data, [RVAS])
        p1r = _k0_params(data, [RVAS, RV_ONLY])
        th1 = _k0_set_planet!(_k0_set_system!(Theta(p1)), 1; M_sec = 0.08)
        th2 = _k0_set_planet!(_k0_set_planet!(_k0_set_system!(Theta(p1r)), 1; M_sec = 0.08),
                              2; a = 1.5, M_sec = 0.2, Mo = 0.3)
        set_param!(th1, "n_p", 1); set_param!(th2, "n_p", 2)
        set_param!(th1, "M_pri", _K0.M_pri); set_param!(th2, "M_pri", _K0.M_pri)
        @test astrom_log_likelihood(th2, data) == astrom_log_likelihood(th1, data)
    end

    @testset "single-star data: ln Z(K = 0) ≥ ln Z(K = 1)" begin
        p0 = _k0_params(data, PlanetDataSources[])
        p1 = _k0_params(data, [RVAS])
        t0 = NereusTarget(p0, data)
        t1 = NereusTarget(p1, data)
        _, lz0, err0 = sample_nested(t0, data; n_live = 150, dlogz = 0.5,
                                     proposal = :rwalk, parallel = false, seed = 1,
                                     show_progress = false)
        _, lz1, err1 = sample_nested(t1, data; n_live = 150, dlogz = 0.5,
                                     proposal = :rwalk, parallel = false, seed = 1,
                                     show_progress = false)
        @info "K = 0 vs K = 1 evidence on single-star data" lz0 err0 lz1 err1
        @test isfinite(lz0) && isfinite(lz1)
        @test lz0 >= lz1
    end
end
