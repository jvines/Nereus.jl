# RVs in full BJD next to astrometry in MJD. One orbit is shared across
# channels and the time anchor decodes to a periastron time on the RVs' base;
# the astrometry has to see that time on its own MJD. Handed a full-JD Tp, the
# astrometric epochs sat ~2.4e6 d (hundreds of orbits) before it, and the
# period posterior of an RV + astrometry fit broke into a comb with teeth
# P²/2.4e6 d apart (~20 d at P ~ 6900 d), one of them a hard-looking edge.

using Random

@testset "astrometry on MJD beside full-BJD RVs" begin
    @test astrom_time_offset(2_457_666.78) == 2_400_000.5
    @test astrom_time_offset(57_666.28) == 0.0
    @test astrom_time(2_458_768.52) ≈ 58_768.02
    @test astrom_time(58_768.02) == 58_768.02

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
    data_mjd = Data(t_rv = t_mjd, rv = rv, rv_err = rv_err,
                    relastrom = relast, hgca = hgca, iad = iad)
    data_jd  = Data(t_rv = t_mjd .+ JD, rv = rv, rv_err = rv_err,
                    relastrom = relast, hgca = hgca, iad = iad)
    @test data_jd.t_ref ≈ data_mjd.t_ref + JD

    function _theta(data, time, Pd)
        p = Params(parametrization = ParametrizationConfig(time = time, mass = :a_driven),
                   max_kplanet = 1, planet_modes = [RVAS],
                   instruments = InstrumentConfig(rv = ["RV"], pm = String[]),
                   data = data, stability = :none, M_s = 1.5)
        th = Theta(p)
        set_param!(th, "n_p", 1)
        # a for the wanted period at M_pri + M_sec = 1.7 M_sun
        set_param!(th, "a_k1", cbrt(1.7 * (Pd / Nereus.KEPLER_YEAR_DAYS)^2))
        set_param!(th, "M_sec_k1", 0.2)
        set_param!(th, "sesinw_k1", 0.5); set_param!(th, "secosw_k1", -0.56)
        set_param!(th, "inc_k1", deg2rad(124)); set_param!(th, "Omega_k1", 1.0)
        set_param!(th, "plx", 13.7); set_param!(th, "sigma_RV", 1.0)
        return th
    end

    for Pd in (6_838.6, 6_858.4, 6_896.6)
        # :Mo is measured from t_ref, which moves with the RVs: one Mo, one orbit.
        th_m = _theta(data_mjd, :Mo, Pd); set_param!(th_m, "Mo_k1", 4.24)
        th_j = _theta(data_jd,  :Mo, Pd); set_param!(th_j, "Mo_k1", 4.24)
        @test astrom_log_likelihood(th_j, data_jd) ≈
              astrom_log_likelihood(th_m, data_mjd) rtol = 1e-7
        @test rv_log_likelihood(th_j, data_jd) ≈ rv_log_likelihood(th_m, data_mjd) rtol = 1e-7
        # :Tp is sampled on the RVs' base.
        tp_m = _theta(data_mjd, :Tp, Pd); set_param!(tp_m, "Tp_k1", 53_007.0)
        tp_j = _theta(data_jd,  :Tp, Pd); set_param!(tp_j, "Tp_k1", 53_007.0 + JD)
        @test astrom_log_likelihood(tp_j, data_jd) ≈
              astrom_log_likelihood(tp_m, data_mjd) rtol = 1e-7
        # The derived sky separation at an epoch given in either base.
        s_m = Nereus._sep_pa(1, data_mjd.t_ref, 58_768.02)(th_m)
        s_j = Nereus._sep_pa(1, data_jd.t_ref, 58_768.02 + JD)(th_j)
        @test s_j[1] ≈ s_m[1] rtol = 1e-7
        @test s_j[2] ≈ s_m[2] atol = 1e-7
    end
end
