# The released Gaia DR4 DataLink products, as the archive serves them
# (BINARY2 VOTables, one source per file): epoch astrometry and single-lined
# RVS epoch parameters for Gaia DR4 6837758363830179328 (HIP 107122). The
# per-source constants (source_id, solution_id, ra0, dec0) are table PARAMs in
# these files, not columns.

using Nereus, Test, Statistics

const _DR4REL_DIR = joinpath(@__DIR__, "..", "data", "gaia_dr4")
const _DR4REL_SID = 6837758363830179328
const _DR4REL_AST = joinpath(_DR4REL_DIR, "EPOCH_ASTROMETRY-Gaia_DR4_$(_DR4REL_SID).xml")
const _DR4REL_RV  = joinpath(_DR4REL_DIR, "EPOCH_PARAMETERS_RVS_SINGLE-Gaia_DR4_$(_DR4REL_SID).xml")

@testset "Gaia DR4 released DataLink products" begin
    @testset "DataLink links answer: #this rows with a direct access_url" begin
        body = read(joinpath(_DR4REL_DIR, "DATALINK_LINKS-Gaia_DR4_$(_DR4REL_SID).xml"))
        prods, errs = discover_gaia_dr4_products(body, _DR4REL_SID)
        @test isempty(errs) && length(prods) == 13
        kinds = Set(p.kind for p in prods)
        @test "EPOCH_ASTROMETRY" in kinds && "EPOCH_PARAMETERS_RVS_SINGLE" in kinds
        a = only(filter(p -> p.kind == "EPOCH_ASTROMETRY", prods))
        @test isempty(a.params)
        @test a.url == "https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+$(_DR4REL_SID)" *
                       "&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&LINKING_PARAMETER=SOURCE_ID"
        # the direct request the fetch builds is that same URL
        d = first(Nereus._gaia_direct_products(GaiaArchive(), _DR4REL_SID, :epoch_astrometry))
        @test d.url == first(split(a.url, '?'))
        @test Dict(d.params) == Dict(Nereus._url_query(a.url))   # "+" and "%20" alike
        @test [p.kind for p in Nereus._gaia_direct_products(GaiaArchive(), _DR4REL_SID, :epoch_rv)] ==
              ["EPOCH_PARAMETERS_RVS_SINGLE"]
        @test Nereus._gaia_purpose(a.kind) == (:epoch_astrometry, 1)
    end

    @testset "epoch astrometry (PARAM-held source_id / ra0 / dec0)" begin
        cols, nrows = Nereus._decode_gaia_epoch(_DR4REL_AST)
        @test nrows == 96
        @test all(==(_DR4REL_SID), cols[:source_id])
        @test cols[:ra0][1] ≈ 325.4948042941807 && cols[:dec0][1] ≈ -17.221523291873478

        all_src = read_gaia_epoch_votable(_DR4REL_AST)
        @test collect(keys(all_src)) == [_DR4REL_SID]
        s = read_gaia_epoch_votable(_DR4REL_AST, _DR4REL_SID)
        @test s.source_id == _DR4REL_SID
        @test s.ra0 ≈ 325.4948042941807 && s.dec0 ≈ -17.221523291873478
        iad = s.iad
        @test iad.dr4 == [true]
        @test 300 < length(iad.t) <= 96 * 9        # used AL CCD transits (<= 9 AF CCDs each)
        @test all(isfinite, iad.t) && all(isfinite, iad.abscissa)
        @test all(isfinite, iad.psi) && all(isfinite, iad.parallax_factor)
        @test all(>(0), iad.abscissa_err)
        @test 56800 < minimum(iad.t) && maximum(iad.t) < 60450       # 2014-07 .. 2025-01
        @test maximum(iad.t) - minimum(iad.t) > 3 * 365.25
        @test all(abs.(iad.pm_factor) .< 6)                           # years from J2017.5
    end

    @testset "epoch RVs (EPOCH_PARAMETERS_RVS_SINGLE)" begin
        r = read_gaia_epoch_rv(_DR4REL_RV, _DR4REL_SID)
        @test r.n_rows == 36
        @test 10 <= length(r.bjd) <= 36
        @test all(isfinite, r.bjd) && issorted(r.bjd)
        @test all(2456800 .< r.bjd .< 2460450)
        @test all(isfinite, r.rv)
        @test -86e3 < median(r.rv) < -76e3                            # about -81 km/s
        @test all(>(0), r.rv_err) && all(r.rv_err .< 10e3)
        # obs_time_rv is already barycentric (DR4 docs 25.18.2): for a transit seen
        # by both instruments it sits a constant ~59 s (the AF -> RVS crossing)
        # after the astrometry's barycentric time, obs_time_tcb + obs_time_bary_corr.
        # Adding obs_time_bary_corr again would scatter that by the Roemer delay.
        ca, _ = Nereus._decode_gaia_epoch(_DR4REL_AST)
        tb = Dict(Int64(ca[:transit_id][i]) =>
                  (mean(Float64.(collect(ca[:obs_time_tcb][i]))) + Float64(ca[:obs_time_bary_corr][i])) / 86400e9
                  for i in eachindex(ca[:transit_id]) if !isempty(ca[:obs_time_tcb][i]))
        Δ = Float64[]
        for (k, id) in enumerate(r.transit_id)
            haskey(tb, id) || continue
            jd_tcb = 2455197.5 + tb[id]
            jd_tdb = jd_tcb - 1.550519768e-8 * (jd_tcb - 2443144.5003725) - 6.55e-5 / 86400
            push!(Δ, (r.bjd[k] - jd_tdb) * 86400)
        end
        @test length(Δ) >= 30
        @test all(50 .< Δ .< 70)
        @test maximum(Δ) - minimum(Δ) < 10
        # another star's id finds nothing in a one-source file
        @test isempty(read_gaia_epoch_rv(_DR4REL_RV, _DR4REL_SID + 1).bjd)
    end
end
