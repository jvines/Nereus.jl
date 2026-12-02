# The Gaia DR4 runtime fetch against the live ESA data server. Off unless
# NEREUS_LIVE_GAIA_DR4=1 (it needs the network and the archive to be up; under
# load the server takes 40+ s per product); anonymous, or logged in when
# GAIA_USER / GAIA_PASSWORD are set.
#
# Target: Gaia DR4 6837758363830179328, whose released products are the
# fixtures of test_gaia_dr4_release_fixtures.jl, so the fetched bytes are checked
# against that copy.

using Nereus, Test, Statistics

if get(ENV, "NEREUS_LIVE_GAIA_DR4", "") != "1"
    @testset "Gaia DR4 live archive (skipped: set NEREUS_LIVE_GAIA_DR4=1)" begin
        @test true
    end
else
    @testset "Gaia DR4 live archive" begin
        mktempdir() do dir
            sid = 6837758363830179328
            fx = joinpath(@__DIR__, "..", "data", "gaia_dr4")
            ep = fetch_gaia_dr4_epoch(; source_id = sid, cache_dir = dir, offline = false)
            @info "live Gaia DR4" ep ep.provenance
            @test ep.source_id == sid
            @test ep.provenance["products"]["epoch_astrometry"]["kind"] == "EPOCH_ASTROMETRY"
            @test ep.provenance["products"]["epoch_rv"]["kind"] == "EPOCH_PARAMETERS_RVS_SINGLE"

            # epoch astrometry, against the released copy of the same star
            iad = ep.astrometry.iad
            ref = read_gaia_epoch_votable(joinpath(fx, "EPOCH_ASTROMETRY-Gaia_DR4_$sid.xml"), sid).iad
            @test iad.t == ref.t && iad.abscissa == ref.abscissa

            # epoch RVs, about -81 km/s
            rv = ep.rv
            rref = read_gaia_epoch_rv(joinpath(fx, "EPOCH_PARAMETERS_RVS_SINGLE-Gaia_DR4_$sid.xml"), sid)
            @test rv.bjd == rref.bjd && rv.rv == rref.rv
            @test -86e3 < median(rv.rv) < -76e3

            # the cache serves an offline rerun
            ep2 = fetch_gaia_dr4_epoch(; source_id = sid, cache_dir = dir, offline = true)
            @test ep2.rv.bjd == rv.bjd && ep2.astrometry.iad.abscissa == iad.abscissa
        end
    end
end
