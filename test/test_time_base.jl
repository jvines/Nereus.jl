# One time format in Nereus: full BJD_TDB. Every reader converts on read from
# a declared (or header-given, or mission-given) format and refuses a time
# whose base it cannot tell; the astrometric products (MJD by construction) go
# to BJD inside `Data`. A full-BJD and an MJD/BTJD copy of one data set must be
# the same fit to the last digit.
#
# The bug this guards: RVs in full BJD next to astrometry in MJD under one
# periastron time put the astrometric epochs ~2.4e6 d (hundreds of orbits)
# away, and the period posterior of an RV + astrometry fit broke into a comb
# with teeth P^2/2.4e6 d apart (~20 d at P ~ 6900 d).

using Random
using FITSIO

const _JD = 2_400_000.5
const _TJD = 2_457_000.0

@testset "time base: one format, full BJD_TDB" begin

    @testset "to_bjd and its refusals" begin
        @test to_bjd([2_459_000.5]) == [2_459_000.5]
        @test to_bjd([59_000.0], "mjd") == [2_459_000.5]
        @test to_bjd([59_000.5], "rjd") == [2_459_000.5]
        @test to_bjd([2_000.5], "btjd") == [2_459_000.5]
        @test to_bjd([2_000.5], "BTJD") == [2_459_000.5]
        @test to_bjd([1_000.0], "bkjd") == [2_455_833.0]
        @test to_bjd([2_000.5]; source = "TESS") == [2_459_000.5]
        @test to_bjd([1_000.0]; source = "Kepler") == [2_455_833.0]
        # undeclared, ambiguous: refused, never guessed
        @test_throws ArgumentError to_bjd([59_000.0])
        @test_throws ArgumentError to_bjd([2_000.5])
        @test_throws ArgumentError to_bjd([2_000.5]; source = "NGTS")
        @test_throws ArgumentError to_bjd([59_000.0]; source = "TESS")   # not BTJD values
        @test_throws ArgumentError to_bjd([1.0, 2.0], "parsecs")
        @test_throws ArgumentError to_bjd([2_459_000.5], "mjd")            # declared wrong
        @test_throws ArgumentError to_bjd([2_455_000.0], "hjd_utc")       # no RA/Dec
        @test_throws ArgumentError require_bjd([59_000.0])
        @test mjd_to_bjd(58_768.02) ≈ 2_458_768.52
        @test mjd_to_bjd(2_458_768.52) == 2_458_768.52
        @test_throws ArgumentError mjd_to_bjd(12.0)
        # time priors quoted on another base convert on read (location only)
        pr = Nereus._build_priors(Dict(
            "Tc_k1" => Dict("type" => "normal", "args" => [2_000.5, 0.01], "time_format" => "btjd"),
            "Tp_k1" => Dict("type" => "uniform", "args" => [59_000.0, 59_100.0], "time_format" => "mjd")))
        @test Nereus.prior_transform(0.5, pr["Tc_k1"]) ≈ 2_459_000.5
        @test Nereus.bounds(pr["Tp_k1"]) == (2_459_000.5, 2_459_100.5)
        @test_throws ArgumentError Nereus._build_priors(Dict("Tc_k1" => Dict("type" => "normal",
            "args" => [55_000.0, 0.01], "time_format" => "hjd_utc")))   # HJD: no position
        @test tcb_to_tdb(2_457_388.5) - 2_457_388.5 ≈ -(1.550519768e-8 * (2_457_388.5 - 2_443_144.5003725) + 6.55e-5 / 86400) atol = 1e-9
        @test 19.0 < (2_457_388.5 - tcb_to_tdb(2_457_388.5)) * 86400 < 21.0
    end

    @testset "HJD -> BJD_TDB against astropy (< 0.1 s)" begin
        # astropy 7: Time(hjd, utc|tdb, geocentre) - light_travel_time(heliocentric),
        # iterated, then .tdb + light_travel_time(barycentric), builtin ephemeris.
        ref = [
            (101.287155, -16.716116, 2448500.25, 2448500.0 + 0.2506792363701895, 2448500.0 + 0.2500058262572732),
            (101.287155, -16.716116, 2455317.84985, 2455318.0 - 0.14937000547497148, 2455318.0 - 0.15013604121323837),
            (101.287155, -16.716116, 2459000.5, 2459001.0 - 0.49916367543720536, 2459001.0 - 0.49996442698090976),
            (101.287155, -16.716116, 2461195.75768, 2461196.0 - 0.24154075803512354, 2461196.0 - 0.24234150825016842),
            (325.5, -63.3, 2448500.25, 2448500.0 + 0.25067190113326504, 2448500.0 + 0.24999849103836433),
            (325.5, -63.3, 2455317.84985, 2455318.0 - 0.14940023164431535, 2455318.0 - 0.15016626741325603),
            (325.5, -63.3, 2459000.5, 2459001.0 - 0.49923416586628777, 2459000.0 + 0.4999650825889672),
            (325.5, -63.3, 2461195.75768, 2461196.0 - 0.24150564177102593, 2461196.0 - 0.24230639199279091),
        ]
        for (ra, dec, hjd, b_utc, b_tdb) in ref
            @test abs(hjd_to_bjd(hjd, ra, dec; scale = :utc) - b_utc) * 86400 < 0.1
            @test abs(hjd_to_bjd(hjd, ra, dec; scale = :tdb) - b_tdb) * 86400 < 0.1
            @test only(to_bjd([hjd], "hjd_utc"; ra, dec)) == hjd_to_bjd(hjd, ra, dec)
        end
    end

    # ---- one data set, three ways in --------------------------------------
    rng = MersenneTwister(11)
    t_rv = sort(2_455_300.0 .+ 5_900.0 .* rand(rng, 30))        # BJD
    rv = 300.0 .* sin.(2π .* t_rv ./ 6_900.0) .+ 20 .* sin.(2π .* t_rv ./ 3.1)
    t_ph = collect(2_459_000.0:0.01:2_459_012.0)                 # BJD, a TESS-like sector
    flux = 1 .+ 1e-4 .* randn(rng, length(t_ph))
    relast_t = 58_768.02                                         # MJD by construction
    n_iad = 40
    t_iad = sort(47_900.0 .+ 1_100.0 .* rand(rng, n_iad))
    iad_vals = Dict{String, Any}("t" => t_iad, "abscissa" => 2.0 .* randn(rng, n_iad),
        "abscissa_err" => fill(0.5, n_iad), "psi" => 2π .* rand(rng, n_iad),
        "parallax_factor" => 2 .* rand(rng, n_iad) .- 1,
        "pm_factor" => (t_iad .- 48_349.0) ./ 365.25)
    relast = Dict{String, Any}("values" => Dict{String, Any}("t" => [relast_t],
        "ra_off" => [37.5], "dec_off" => [-108.8], "ra_err" => [0.5],
        "dec_err" => [1.1], "corr" => [-0.6], "planet_idx" => [2]))

    # the light curve as a TESS FITS product: BTJD with its header
    fits_path = joinpath(mktempdir(), "lc.fits")
    FITS(fits_path, "w") do f
        write(f, Float32[0.0])
        hdr = FITSHeader(["TIMEREF", "TIMESYS", "BJDREFI", "BJDREFF", "TIMEUNIT"],
                         Any["SOLARSYSTEM", "TDB", 2457000, 0.0, "d"],
                         ["", "", "", "", ""])
        write(f, ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR"],
              Any[t_ph .- _TJD, flux, fill(1e-4, length(t_ph))]; header = hdr)
    end
    lc_fits = load_lightcurve_fits(fits_path; normalize = false)

    rvblock(t, fmt) = (d = Dict{String, Any}("values" => Dict{String, Any}("bjd" => t,
        "rv" => rv, "rv_err" => fill(5.0, length(t)), "instrument" => fill("S", length(t))));
        fmt === nothing || (d["time_format"] = fmt); d)
    phblock(t; kw...) = merge(Dict{String, Any}("values" => Dict{String, Any}("bjd" => t,
        "flux" => flux, "flux_err" => fill(1e-4, length(t)))),
        Dict{String, Any}(String(k) => v for (k, v) in kw))
    dcfg(rvb, phb) = Dict{String, Any}("rv" => rvb, "transit_photometry" => [phb],
        "relastrom" => relast, "iad" => Dict{String, Any}("values" => iad_vals))

    variants = [
        "full BJD"            => dcfg(rvblock(t_rv, nothing), phblock(t_ph)),
        "MJD + BTJD declared" => dcfg(rvblock(t_rv .- _JD, "mjd"),
                                      phblock(t_ph .- _TJD; time_format = "btjd")),
        "BTJD RVs + TESS LC"  => dcfg(rvblock(t_rv .- _TJD, "btjd"),
                                      phblock(t_ph .- _TJD; instrument = "TESS")),
        "TESS FITS header"    => dcfg(rvblock(t_rv, nothing), phblock(lc_fits.t)),
    ]
    model = Dict{String, Any}("model" => Dict{String, Any}("max_kplanet" => 2,
        "planet_modes" => ["RVPM", "RVAS"],
        "parametrization" => Dict{String, Any}("mass" => "a_driven", "time" => "Mo",
                                                "density" => "rho_star")),
        "priors" => Dict{String, Any}("M_pri" => Dict("type" => "fixed", "args" => [1.5]),
            "sigma_S" => Dict("type" => "fixed", "args" => [1.0])))

    lls = Float64[]; datas = Data[]; tps = Float64[]
    for (name, cfg) in variants
        data, rvn, pmn, asn, iadn, _ = Nereus._build_data(cfg)
        p, _, _ = Nereus._build_model(model, data, Nereus._build_star(Dict("M_s" => 1.5, "R_s" => 1.6)),
                                      rvn, pmn, asn, iadn)
        th = Theta(p)
        x = [Nereus.prior_transform(0.30 + 0.01i, ps) for (i, ps) in enumerate(p.layout.unfrozen_priors)]   # a_k2 > a_k1: planets ordered by period
        set_unfrozen!(th, x)
        ll = rv_log_likelihood(th, data) + transit_log_likelihood(th, data) +
             astrom_log_likelihood(th, data)
        @test isfinite(ll)
        push!(lls, ll); push!(datas, data)
        e1, w1 = planet_e_w(th, 1)
        push!(tps, anchor_to_tp(p.config.parametrization.time, planet_time_anchor(th, 1),
                                planet_P(th, 1), e1, w1, data.t_ref,
                                p.config.parametrization.t_ref_c))
    end
    @testset "every way in: the same data, the same lnL" begin
        for (i, d) in enumerate(datas)
            @test d.t_rv ≈ datas[1].t_rv rtol = 1e-14
            @test d.t_phot ≈ datas[1].t_phot rtol = 1e-14
            @test d.t_ref ≈ datas[1].t_ref rtol = 1e-14
            @test lls[i] ≈ lls[1] rtol = 1e-9
            @test tps[i] ≈ tps[1] rtol = 1e-14   # derived Tp, full BJD
        end
        d = datas[1]
        @test all(>(2.0e6), d.t_rv) && all(>(2.0e6), d.t_phot)
        # the astrometry is stored on full BJD
        @test d.relastrom.t ≈ [relast_t + _JD]
        @test d.iad.t ≈ t_iad .+ _JD
        @test d.t_ref > 2.0e6
        @test tps[1] > 2.0e6
    end

    @testset "HJD RVs with the target position: the BJD fit" begin
        ra, dec = 101.287155, -16.716116
        h = t_rv .- 3.0 / 86400                       # an HJD_UTC series
        b = hjd_to_bjd(h, ra, dec)
        star = Dict{String, Any}("ra" => ra, "dec" => dec)
        cfg_h = dcfg(rvblock(h, "hjd_utc"), phblock(t_ph))
        cfg_b = dcfg(rvblock(b, nothing), phblock(t_ph))
        rh = Nereus._build_data(cfg_h; star = star)
        rb = Nereus._build_data(cfg_b; star = star)
        dh, db = rh[1], rb[1]
        @test dh.t_rv == db.t_rv
        lnl(r) = begin
            d = r[1]
            p, _, _ = Nereus._build_model(model, d, Nereus._build_star(Dict("M_s" => 1.5, "R_s" => 1.6)),
                                          r[2], r[3], r[4], r[5])
            th = Theta(p)
            set_unfrozen!(th, [Nereus.prior_transform(0.30 + 0.01i, ps) for (i, ps) in enumerate(p.layout.unfrozen_priors)])
            rv_log_likelihood(th, d) + transit_log_likelihood(th, d) + astrom_log_likelihood(th, d)
        end
        @test isfinite(lnl(rb))
        @test lnl(rh) == lnl(rb)
        # no position: refused
        @test_throws ArgumentError Nereus._build_data(cfg_h)
    end

    @testset "astrometric products go to BJD in Data" begin
        hg = HGCAData(epochs = mjd_epochs((1991.25, 2004.6, 2016.0)),
                      pmra = (5.0, 4.0, 3.0), pmdec = (-3.0, -2.5, -2.0),
                      sigma_pmra = (0.05, 0.05, 0.05), sigma_pmdec = (0.05, 0.05, 0.05),
                      plx = 13.7, plx_err = 0.03, hip_id = 1)
        d = Data(t_rv = t_rv, rv = rv, rv_err = fill(5.0, length(t_rv)), hgca = hg)
        @test collect(d.hgca.epochs) ≈ collect(hg.epochs) .+ _JD
        @test collect(d.hgca.epochs_ra) ≈ collect(hg.epochs_ra) .+ _JD
        # idempotent: a second pass leaves BJD alone
        @test Nereus.astrom_to_bjd(d.hgca).epochs == d.hgca.epochs
    end

    @testset "refusals" begin
        # RVs not on full BJD beside astrometry
        @test_throws ArgumentError Data(t_rv = t_rv .- _JD, rv = rv,
            rv_err = fill(5.0, length(t_rv)),
            relastrom = RelAstromData(t = [relast_t], ra_off = [1.0], dec_off = [1.0],
                                      ra_err = [1.0], dec_err = [1.0]))
        # full-BJD RVs beside BTJD photometry
        @test_throws ArgumentError Data(t_rv = t_rv, rv = rv, rv_err = fill(5.0, length(t_rv)),
            t_phot = t_ph .- _TJD, flux = flux, flux_err = fill(1e-4, length(t_ph)))
        # undeclared reduced times on every reader
        @test_throws ArgumentError Nereus._build_data(dcfg(rvblock(t_rv .- _JD, nothing),
                                                           phblock(t_ph)))
        @test_throws ArgumentError Nereus._build_data(dcfg(rvblock(t_rv, nothing),
                                                           phblock(t_ph .- _TJD)))
        @test_throws ArgumentError Nereus._build_data(dcfg(rvblock(t_rv, nothing),
                                    phblock(t_ph .- _TJD; instrument = "NGTS")))
        @test_throws ArgumentError build_target(M_pri = 1.0,
            rv = (S = (data = (t = t_rv .- _JD, rv = rv, rv_err = fill(5.0, length(t_rv))),),))
        @test_throws ArgumentError load_lightcurve_fits(let p = joinpath(mktempdir(), "x.fits")
            FITS(p, "w") do f
                write(f, Float32[0.0])
                write(f, ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR"],
                      Any[t_ph .- _TJD, flux, fill(1e-4, length(t_ph))])
            end
            p
        end; normalize = false)
        # a time prior on another base
        data = first(Nereus._build_data(variants[1][2]))
        @test_throws ArgumentError Params(max_kplanet = 1, planet_modes = [RV_ONLY],
            instruments = InstrumentConfig(rv = ["S"], pm = ["TESS"]), data = data,
            parametrization = ParametrizationConfig(time = :Tc), stability = :none,
            priors = Dict{String, PriorSpec}("Tc_k1" => NormalPrior(2_000.0, 0.01)))
    end

    @testset "typed fits take a declared format" begin
        pl = (b = (P = UniformPrior(5.0, 20.0), K = UniformPrior(0.0, 100.0)),)
        a = build_target(M_pri = 1.0, planets = pl, rv = (S = (data = (t = t_rv, rv = rv,
                         rv_err = fill(5.0, length(t_rv))),),))
        b = build_target(M_pri = 1.0, planets = pl, rv = (S = (data = (t = t_rv .- _JD, rv = rv,
                         rv_err = fill(5.0, length(t_rv))), time_format = "mjd"),))
        @test b.data.t_rv ≈ a.data.t_rv rtol = 1e-14
        # a TESS light curve in BTJD (instrument name = mission), and a declared one
        sp = (data = (t = t_ph .- _TJD, flux = flux, flux_err = fill(1e-4, length(t_ph))),)
        @test Nereus._spec_bjd(sp, sp.data, "TESS", nothing, nothing, "phot.TESS") ≈ t_ph rtol = 1e-14
        @test_throws ArgumentError Nereus._spec_bjd(sp, sp.data, "NGTS", nothing, nothing, "phot.NGTS")
        sq = (data = sp.data, time_format = "btjd")
        @test Nereus._spec_bjd(sq, sq.data, "NGTS", nothing, nothing, "phot.NGTS") ≈ t_ph rtol = 1e-14
    end

    @testset "anchor_to_tp_rel: Tp from t_ref, without the absolute Tp" begin
        # The RV likelihood takes M = 2π((t - t_ref) - (Tp - t_ref))/P: no term of
        # size ~2.46e6 d, so ForwardDiff and ReverseDiff agree to the ulp of the
        # data span (test_nuts_reversediff.jl runs NUTS on both).
        t_ref, t_ref_c, P, e, w = 2_460_050.123456789, 2_460_047.5, 4.23, 0.4, 1.0
        for (time, ta) in ((:Mo, 0.3), (:Tp, 2_460_049.1), (:Tc, 2_460_051.7), (:phic, -0.8))
            rel = Nereus.anchor_to_tp_rel(time, ta, P, e, w, t_ref, t_ref_c)
            ab  = anchor_to_tp(time, ta, P, e, w, t_ref, t_ref_c)
            @test rel ≈ ab - t_ref atol = 1e-8
            # Of the size of the data span, not of the BJD.
            @test abs(rel) < 10P
        end
        @test_throws ArgumentError Nereus.anchor_to_tp_rel(:phic, 0.1, P, e, w, t_ref, NaN)
        @test_throws ArgumentError Nereus.anchor_to_tp_rel(:bogus, 0.1, P, e, w, t_ref, t_ref_c)
        # Mo: -Mo P/2π, with no t_ref in it.
        @test Nereus.anchor_to_tp_rel(:Mo, 0.3, P, e, w, t_ref, t_ref_c) == -0.3 * P / 2π
    end
end
