# The Gaia DR4 runtime fetch against the live ESA archive. Off unless
# NEREUS_LIVE_GAIA_DR4=1 (it needs the network and the archive to be up);
# anonymous, or logged in when GAIA_USER / GAIA_PASSWORD are set.
#
# Target: HD 114762 (Gaia DR3 3937211745905473024), bright enough for epoch
# RVs and one of the June 2026 pre-release epoch-astrometry sources, so the
# released product can be checked against that copy.

using Nereus, Test, Statistics

if get(ENV, "NEREUS_LIVE_GAIA_DR4", "") != "1"
    @testset "Gaia DR4 live archive (skipped: set NEREUS_LIVE_GAIA_DR4=1)" begin
        @test true
    end
else
    @testset "Gaia DR4 live archive" begin
        mktempdir() do dir
            dr3 = 3937211745905473024
            ep = fetch_gaia_dr4_epoch(; dr3_source_id = dr3, cache_dir = dir)
            @info "live Gaia DR4" ep ep.provenance
            @test ep.source_id > 0 && ep.dr3_source_id == dr3

            # epoch astrometry, against the pre-release copy of the same star
            iad = ep.astrometry.iad
            pre = read_gaia_epoch_votable(fetch_gaia_dr4_prerelease(), dr3).iad
            @test length(iad.t) > 300
            @test abs(length(iad.t) - length(pre.t)) < 0.25 * length(pre.t)
            @test 56800 < minimum(iad.t) && maximum(iad.t) < 59000      # 2014-07 .. 2020-01
            @test all(isfinite, iad.abscissa) && all(>(0), iad.abscissa_err)

            # epoch RVs: HD 114762 sits near +49 km/s with K ~ 0.6 km/s
            rv = ep.rv
            @test length(rv.bjd) >= 10
            @test 40e3 < median(rv.rv) < 60e3
            @test all(2456800 .< rv.bjd .< 2459000)
            @test all(0 .< rv.rv_err .< 10e3)

            # the RV time convention: obs_time_rv is at Gaia (the barycentric
            # correction is added), so for a transit seen by both instruments it
            # lies within the ~1 min AF->RVS crossing of the astrometry's own
            # time at Gaia, not up to +-8 min (the Roemer delay) away.
            sha_a = ep.provenance["products"]["epoch_astrometry"]["sha256"]
            sha_r = ep.provenance["products"]["epoch_rv"]["sha256"]
            ca = Nereus._decode_gaia_epoch(only(Nereus._gaia_votables(
                     Nereus._gaia_cache_get(dir, sha_a))))[1]
            ta = Dict(Int64(ca[:transit_id][i]) => mean(Float64.(collect(ca[:obs_time_tcb][i]))) / 86400e9
                      for i in eachindex(ca[:transit_id]) if !isempty(ca[:obs_time_tcb][i]))
            tr = only(filter(t -> haskey(t, "obs_time_rv"),
                             reduce(vcat, [first(Nereus.read_votable(d)) for d in
                                    Nereus._gaia_votables(Nereus._gaia_cache_get(dir, sha_r))])))
            Δ = Float64[]; bc = Float64[]
            for (k, tid) in enumerate(Nereus._vocol(tr, "transit_id"))
                (tid === missing || !haskey(ta, Int64(tid))) && continue
                push!(Δ, (Nereus._rv_f(Nereus._vocol(tr, "obs_time_rv")[k]) - ta[Int64(tid)]) * 86400)
                push!(bc, Nereus._rv_f(Nereus._vocol(tr, "obs_time_bary_corr", fill(0, tr.nrows))[k]) * 1e-9)
            end
            @info "RV vs astrometry transit times (s)" n = length(Δ) median_abs_dt = median(abs.(Δ)) median_abs_bary = median(abs.(bc))
            @test length(Δ) >= 5
            @test median(abs.(Δ)) < 120

            # the cache serves an offline rerun
            ep2 = fetch_gaia_dr4_epoch(; dr3_source_id = dr3, cache_dir = dir, offline = true)
            @test ep2.rv.bjd == rv.bjd && ep2.astrometry.iad.abscissa == iad.abscissa
        end
    end
end
