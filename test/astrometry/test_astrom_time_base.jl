# RVs beside astrometry under one periastron time. Nereus has one time format,
# full BJD_TDB: RVs given in MJD are converted on read (`time_format = "mjd"`),
# the astrometric products (IAD, HGCA, relAST; MJD by construction) go to BJD
# inside `Data`, and Tp is shared by every channel on that axis. Before, a
# full-JD Tp handed to MJD astrometry put the astrometric epochs ~2.4e6 d
# (hundreds of orbits) away, and the period posterior of an RV + astrometry fit
# broke into a comb with teeth P²/2.4e6 d apart (~20 d at P ~ 6900 d).

using Random

@testset "astrometry and RVs on one BJD axis (BJD vs MJD RVs, Mo and Tp anchors)" begin
    JD = 2_400_000.5
    rng = MersenneTwister(11)
    t_mjd = sort(55_300.0 .+ 5_900.0 .* rand(rng, 40))
    rv = 300.0 .* sin.(2π .* t_mjd ./ 6_900.0)
    rv_err = fill(8.0, length(t_mjd))
    relast = RelAstromData(t = [58_768.02], ra_off = [37.5], dec_off = [-108.8],
                           ra_err = [0.5], dec_err = [1.1], corr = [-0.6])
    hgca = HGCAData(epochs = mjd_epochs((1991.25, 2004.6, 2016.0)),
                    pmra = (5.0, 4.0, 3.0), pmdec = (-3.0, -2.5, -2.0),
                    sigma_pmra = (0.05, 0.05, 0.05), sigma_pmdec = (0.05, 0.05, 0.05),
                    plx = 13.7, plx_err = 0.03, hip_id = 1)
    n_iad = 60
    t_iad = sort(47_900.0 .+ 1_100.0 .* rand(rng, n_iad))
    iad = IADData(t = t_iad, abscissa = 2.0 .* randn(rng, n_iad),
                  abscissa_err = fill(0.5, n_iad), psi = 2π .* rand(rng, n_iad),
                  parallax_factor = 2 .* rand(rng, n_iad) .- 1,
                  pm_factor = (t_iad .- 48_349.0) ./ 365.25)
    # the same RVs, given in MJD (declared) and in full BJD
    data_mjd = Data(t_rv = to_bjd(t_mjd, "mjd"), rv = rv, rv_err = rv_err,
                    relastrom = relast, hgca = hgca, iad = iad)
    data_jd  = Data(t_rv = t_mjd .+ JD, rv = rv, rv_err = rv_err,
                    relastrom = relast, hgca = hgca, iad = iad)
    @test data_jd.t_ref ≈ data_mjd.t_ref rtol = 1e-15
    @test data_jd.t_ref > 2.0e6
    @test data_jd.relastrom.t ≈ [58_768.02 + JD]
    @test data_jd.iad.t ≈ t_iad .+ JD
    @test collect(data_jd.hgca.epochs) ≈ collect(hgca.epochs) .+ JD
    # MJD RVs left undeclared beside astrometry: refused, not guessed
    @test_throws ArgumentError Data(t_rv = t_mjd, rv = rv, rv_err = rv_err,
                                    relastrom = relast, hgca = hgca, iad = iad)

    function _theta(data, time, Pd)
        p = Params(parametrization = ParametrizationConfig(time = time, mass = :a_driven),
                   max_kplanet = 1, planet_modes = [RVAS],
                   instruments = InstrumentConfig(rv = ["RV"], pm = String[]),
                   data = data, stability = :none, M_s = 1.5)
        th = Theta(p)
        set_param!(th, "n_p", 1)
        set_param!(th, "a_k1", cbrt(1.7 * (Pd / Nereus.KEPLER_YEAR_DAYS)^2))
        set_param!(th, "M_sec_k1", 0.2)
        set_param!(th, "sesinw_k1", 0.5); set_param!(th, "secosw_k1", -0.56)
        set_param!(th, "inc_k1", deg2rad(124)); set_param!(th, "Omega_k1", 1.0)
        set_param!(th, "plx", 13.7); set_param!(th, "sigma_RV", 1.0)
        return th
    end

    for Pd in (6_838.6, 6_858.4, 6_896.6)
        # :Mo is measured from t_ref (full BJD in both): one Mo, one orbit
        th_m = _theta(data_mjd, :Mo, Pd); set_param!(th_m, "Mo_k1", 4.24)
        th_j = _theta(data_jd,  :Mo, Pd); set_param!(th_j, "Mo_k1", 4.24)
        @test astrom_log_likelihood(th_j, data_jd) ≈
              astrom_log_likelihood(th_m, data_mjd) rtol = 1e-12
        @test rv_log_likelihood(th_j, data_jd) ≈ rv_log_likelihood(th_m, data_mjd) rtol = 1e-12
        # :Tp is sampled on full BJD for every channel
        tp_m = _theta(data_mjd, :Tp, Pd); set_param!(tp_m, "Tp_k1", 53_007.0 + JD)
        tp_j = _theta(data_jd,  :Tp, Pd); set_param!(tp_j, "Tp_k1", 53_007.0 + JD)
        @test astrom_log_likelihood(tp_j, data_jd) ≈
              astrom_log_likelihood(tp_m, data_mjd) rtol = 1e-12
        # Tp and Mo describe the same orbit: the Mo draw's Tp gives its lnL
        e, ω = planet_e_w(th_j, 1)
        tp_from_mo = anchor_to_tp(:Mo, 4.24, planet_P(th_j, 1), e, ω, data_jd.t_ref, NaN)
        @test tp_from_mo > 2.0e6
        tp_eq = _theta(data_jd, :Tp, Pd); set_param!(tp_eq, "Tp_k1", tp_from_mo)
        @test astrom_log_likelihood(tp_eq, data_jd) ≈
              astrom_log_likelihood(th_j, data_jd) rtol = 1e-9
        # the derived sky separation at a BJD epoch
        s_m = Nereus._sep_pa(1, data_mjd.t_ref, 58_768.02 + JD)(th_m)
        s_j = Nereus._sep_pa(1, data_jd.t_ref, 58_768.02 + JD)(th_j)
        @test s_j[1] ≈ s_m[1] rtol = 1e-12
        @test s_j[2] ≈ s_m[2] atol = 1e-12
    end
end
