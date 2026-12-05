using Test, Nereus, JSON3, MCMCChains

@testset "Kempton et al. 2018 metrics" begin
    # Table 1 radius bins; extend the final factor above 10 Earth radii.
    for (r, s) in ((1.49, 0.190), (1.5, 1.26), (2.75, 1.28),
                   (4.0, 1.15), (10.0, 1.15), (12.0, 1.15))
        @test Nereus.tsm(r, 1., 1., 1., 0.) ≈ s * r^3
    end
    # Table 2 uses the separate small-temperate calibration 0.167.
    # Convert its TRAPPIST-1f reference to the standard rocky factor 0.190.
    teq = 278.6 * 0.36^0.25
    # R_star is rounded to two decimals in the paper (4% tolerance).
    @test Nereus.tsm(1.05, 0.69, 0.12, teq, 11.35) ≈ 23.3 * 0.190 / 0.167 rtol=0.04
    # Section 3.2: GJ 1132b normalization, with the adopted Dittmann et al.
    # radius ratio, a/R_star and T_eff; 2MASS Ks = 8.322.
    td = 1.10 * Nereus.equilibrium_temperature(3270., 16.54)
    rj = 0.0455 * Nereus._RS / Nereus._RJ
    @test Nereus.esm(td, 3270., rj, 1., 8.322) ≈ 7.5 rtol=0.01
end

@testset "2MASS target lookup and cache" begin
    body(rows) = JSON3.write((; data=rows))
    calls = String[]
    http(url, q) = begin
        push!(calls, q)
        occursin("tmass_original", q) && return body([[42, "01234567+0123456", 8.2, 7.7, 0.02, 0.03]])
        occursin("CONTAINS", q) && return body([[42]])
        return body([["Gaia DR3 42"]])
    end
    boom(args...) = error("offline transport")
    mktempdir() do dir
        f(; kw...) = Nereus.fetch_2mass_photometry(; cache_dir=dir, http_get=http, kw...)
        p = f(gaia_id="Gaia DR3 42", name="ignored")
        @test p.J_mag == 8.2 && p.K_mag == 7.7 && p.source_id == 42
        @test p.designation == "01234567+0123456"
        @test length(calls) == 1
        @test occursin("tmass_psc_xsc_join", only(calls))
        @test Nereus.fetch_2mass_photometry(; gaia_id=42, cache_dir=dir,
                                           http_get=boom, offline=true) == p
        @test f(hip_id=1).source_id == 42
        @test any(q -> occursin("HIP 1", q), calls)
        @test f(name="HD123").source_id == 42
        @test f(ra_deg=10., dec_deg=-20.).source_id == 42
        @test_throws Exception f(gaia_id=43, offline=true)
        @test_throws Exception f(gaia_id=42, force_refetch=true,
                                 http_get=boom)
        @test_throws Exception Nereus.fetch_2mass_photometry(; gaia_id=99,
            cache_dir=dir, http_get=(a...)->body([]))
        @test_throws Exception Nereus.fetch_2mass_photometry(; ra_deg=11., dec_deg=20.,
            cache_dir=dir, http_get=(a...)->body([[42], [43]]))
        @test_throws Exception Nereus.fetch_2mass_photometry(; gaia_id=99,
            cache_dir=dir, http_get=(a...)->body([[99, "one", 1., 2., .1, .1],
                                                [99, "two", 3., 4., .1, .1]]))
        # A supplied band always wins; only the missing band uses the catalogue.
        r = Nereus._resolve_metric_photometry(9., nothing; gaia_id=42, cache_dir=dir,
                                              http_get=boom, offline=true)
        @test r.J_mag == 9. && r.K_mag == 7.7
        @test r.provenance["J_mag"]["source"] == "user"
        @test r.provenance["K_mag"]["source"] == "2MASS"
        @test Nereus._resolve_metric_photometry(9., 8.; http_get=boom).K_mag == 8.
        @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus._resolve_metric_photometry(
            nothing, nothing; gaia_id=43, cache_dir=dir, offline=true, http_get=boom)
        @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus._resolve_metric_photometry(
            nothing, nothing; gaia_id=44, cache_dir=dir, http_get=(a...)->error("failed"))
        # Null uncertainties flag upper limits. Retain the measured band and
        # skip only the unavailable metric; the partial result is cached too.
        partial = @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus._resolve_metric_photometry(
            nothing, nothing; gaia_id=45, cache_dir=dir,
            http_get=(a...)->body([[45, "partial", 8., 7., nothing, .02]]))
        @test partial.J_mag === nothing && partial.K_mag == 7.
        @test haskey(partial.provenance, "lookup_error")
        @test Nereus.fetch_2mass_photometry(; gaia_id=45, cache_dir=dir,
            http_get=boom, offline=true).J_mag === nothing
        # Reverse override: a supplied Ks survives even if catalogue Ks differs.
        @test Nereus._resolve_metric_photometry(nothing, 9.; gaia_id=42,
            cache_dir=dir, offline=true).K_mag == 9.
        withenv("NEREUS_OFFLINE"=>"true") do
            touched = Ref(false)
            @test_throws Exception Nereus.fetch_2mass_photometry(; gaia_id=46,
                cache_dir=dir, http_get=(a...)->(touched[]=true; error("network touched")))
            @test !touched[]
            @test Nereus._build_star(Dict()).photometry_offline
        end
    end
end

@testset "metric identity reaches both API routes" begin
    star, rest = Nereus._split_star_kwargs((; gaia_id=42, name="HD123", hip_id=1,
        ra_deg=10., dec_deg=-20., photometry_offline=true, T_eff=5800., stability=:none))
    @test star[:gaia_id] == rest.gaia_id == 42
    @test star[:name] == rest.name == "HD123"
    @test !hasproperty(rest, :hip_id) && !hasproperty(rest, :photometry_offline)
    @test rest.stability == :none
    st = Nereus._build_star(star)
    kw = Nereus._star_science_kwargs(st)
    @test kw.photometry_offline && kw.hip_id == 1 && kw.ra_deg == 10.
    @test all(k -> k in Nereus._CFG_STAR_KW,
              (:gaia_id, :name, :hip_id, :ra_deg, :dec_deg, :photometry_offline))
    data = (; hgca=(; hip_id=1), g23h=nothing)
    @test Nereus._metric_identity(; data).hip_id == 1
    @test Nereus._metric_identity(; name="explicit", data).hip_id === nothing
    dr4 = Dict("gaia_dr4"=>Dict("dr3_source_id"=>42, "source_id"=>99))
    @test Nereus._metric_identity(; specs=(dr4,)).gaia_id == 42
    @test Nereus._metric_identity(; gaia_id=12, specs=(dr4,)).gaia_id == 12
    @test Nereus._metric_identity(; specs=(Dict("iad"=>[
        Dict("catalogue"=>"hipparcos", "hip"=>1)]),)).hip_id == 1
    @test Nereus._metric_identity(; specs=(Dict("gost"=>
        Dict("ra_deg"=>10., "dec_deg"=>-20.)),)).ra_deg == 10.
    # A DR4 source_id must never be interpreted as a DR3 source_id.
    @test Nereus._metric_identity(; specs=(Dict("gaia_dr4"=>
        Dict("source_id"=>99)),)).gaia_id === nothing
end

function _metric_fixture(nplanets=1)
    priors = Dict{String,PriorSpec}()
    for k in 1:nplanets
        priors["P_k$k"] = UniformPrior(2.9,3.1)
        priors["Tc_k$k"] = UniformPrior(0.9,1.1)
    end
    p = Params(; max_kplanet=nplanets, planet_modes=fill(RVPM,nplanets), M_s=1., R_s=1.,
        stability=:none, instruments=InstrumentConfig(rv=["H"], pm=["T"]),
        priors,
        parametrization=ParametrizationConfig(; time=:Tc))
    val = Dict("P_k1"=>3., "Tc_k1"=>1., "K_k1"=>10.,
               "sesinw_k1"=>0., "secosw_k1"=>0., "rr_k1"=>0.1, "b_k1"=>0.2)
    nm = p.layout.unfrozen_names
    ch = Chains(hcat((fill(get(val, replace(k,r"_k\d+$"=>"_k1"), 0.1), 20) for k in nm)...), Symbol.(nm))
    return p, ch
end

@testset "zero-albedo metrics reach standard tables and JSON" begin
    p, ch = _metric_fixture()
    d0 = only(compute_derived(ch, p; M_s=1., R_s=1., T_eff=5800.,
                             J_mag=8., K_mag=7., Ab=0.)).values
    d3 = only(compute_derived(ch, p; M_s=1., R_s=1., T_eff=5800.,
                             J_mag=8., K_mag=7., Ab=0.3)).values
    @test d3["Teq"] ≈ d0["Teq"] .* 0.7^0.25
    @test d3["TSM"] ≈ d0["TSM"]
    @test d3["ESM"] ≈ d0["ESM"]
    mktempdir() do dir
        withenv("NEREUS_DATA_CACHE"=>joinpath(dir, "cache")) do
            Nereus.fetch_2mass_photometry(; gaia_id=42,
                http_get=(a...)->JSON3.write((; data=[[42, "target", 8., 7., 0.02, 0.03]])))
            data = Data(; t_rv=[2459000.,2459001.], rv=[0.,1.], rv_err=[1.,1.])
            s = Nereus.science_summary(dir, ch, p, data; M_s=1., R_s=1.,
                T_eff=5800., sigma_M_s=0., sigma_R_s=0., sigma_T_eff=0.,
                gaia_id=42, photometry_offline=true)
            pars = s["derived"]["parameters"]
            @test pars["TSM_k1"]["unit"] == pars["ESM_k1"]["unit"] == ""
            @test pars["TSM_k1"]["value"] ≈ first(d0["TSM"])
            @test pars["ESM_k1"]["value"] ≈ first(d0["ESM"])
            @test s["run_info"]["photometry"]["J_mag"]["source"] == "2MASS"
            @test JSON3.read(JSON3.write(s))["derived"]["parameters"]["TSM_k1"]["unit"] == ""
            @test occursin("TSM", read(joinpath(dir,"tables","derived.dat"), String))
            @test occursin("\\mathrm{ESM}", read(joinpath(dir,"tables","derived.tex"), String))
            st = Nereus._build_star(Dict("M_s"=>1., "R_s"=>1., "T_eff"=>5800.,
                "gaia_id"=>42, "J_mag"=>9., "photometry_offline"=>true))
            resolved = Nereus._resolve_photometry_star(st, p, data)
            @test resolved.J_mag == 9. && resolved.K_mag == 7.
            @test resolved.photometry["J_mag"]["source"] == "user"
            inferred = Nereus._resolve_photometry_star(merge(st,(; gaia_id=nothing)),p,data;
                specs=(Dict("gaia_dr4"=>Dict("dr3_source_id"=>42)),))
            @test inferred.K_mag == 7.
            @test inferred.photometry["K_mag"]["source_id"] == 42
            broken_specs = (Dict("gost"=>Dict("values"=>Dict(), "ra_deg"=>"ignored metadata",
                                              "dec_deg"=>-20.)),)
            manual = merge(st,(; gaia_id=nothing,K_mag=7.))
            @test_logs Nereus._resolve_photometry_star(manual,p,data; specs=broken_specs)
            broken = @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus._resolve_photometry_star(
                merge(manual,(; K_mag=nothing)),p,data; specs=broken_specs)
            @test broken.J_mag == 9. && broken.K_mag === nothing
            st_bad = merge(st, (; gaia_id=43, J_mag=nothing))
            failed = @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus._resolve_photometry_star(st_bad, p, data)
            # The pre-resolution's failure provenance reaches science output:
            # no second request/warning, no fit error and neither metric.
            sf = @test_logs Nereus.science_summary(joinpath(dir,"failed"), ch, p, data;
                                                    Nereus._star_science_kwargs(failed)...)
            @test !haskey(sf["derived"]["parameters"], "TSM_k1")
            @test !haskey(sf["derived"]["parameters"], "ESM_k1")
            @test haskey(sf["run_info"]["photometry"], "lookup_error")
            p2, ch2 = _metric_fixture(2)
            sf2 = @test_logs (:warn, r"TSM/ESM.*2MASS") Nereus.science_summary(
                joinpath(dir,"two_planets"),ch2,p2,data; M_s=1.,R_s=1.,T_eff=5800.,
                gaia_id=43,photometry_offline=true)
            @test haskey(sf2["derived"]["parameters"], "radius_jup_k2")
            @test !haskey(sf2["derived"]["parameters"], "ESM_k2")
            uncertain, _ = Nereus.science_derived(ch, p; M_s=1., R_s=1., T_eff=5800.,
                J_mag=8., K_mag=7., sigma_M_s=0., sigma_R_s=.1, sigma_T_eff=100.)
            ue = Dict(uncertain)
            @test ue["TSM_k1"]["err_lo"] > 0
            @test ue["ESM_k1"]["err_hi"] > 0
        end
    end
end
