using Test, Nereus, LinearAlgebra

@testset "ESA 1997 IAD and reduction selection" begin
    fixture = joinpath(@__DIR__, "..", "fixtures", "hipframe", "H107122-1997.html")
    @test isdefined(Nereus, :_parse_esa1997_iad)
    if isdefined(Nereus, :_parse_esa1997_iad)
        d = Nereus._parse_esa1997_iad(fixture; hip_id=107122)
        @test d.ref_params == [(0.0, 0.0, 13.89, 230.97, 55.29)]
        @test d.abscissa_kind == [:residual]
        @test all(isfinite, d.abscissa)
        @test all(>(0), d.abscissa_err)
        # First FAST/NDAC pair from ESA, including IA10 correlation.
        C = [2.16^2 0.6*2.16*2.33; 0.6*2.16*2.33 2.33^2]
        w = (C \ ones(2)); w ./= sum(w)
        @test d.abscissa[1] ≈ dot(w, [-1.74, 0.47])
        @test d.abscissa_err[1]^2 ≈ dot(w, C*w)
        @test d.hip_id == [107122]
        @test d.hip_reduction == [:esa1997]
        @test fetch_hip_iad(107122;reduction="1997",iad_1997_path=fixture,verbose=false).abscissa == d.abscissa
        @test Nereus._parse_iad_block(Dict("hip_id"=>107122,"iad_1997_path"=>fixture);hip_reduction="1997").abscissa == d.abscissa
        @test first(Nereus._resolve_iad(Dict("catalogue"=>"hipparcos","hip"=>107122,"iad_1997_path"=>fixture);hip_reduction="1997")).abscissa == d.abscissa
        mktempdir() do cache

            mkpath(joinpath(cache, "ESA1997"))
            cp(fixture, joinpath(cache, "ESA1997", "H107122.html"))
            cached = fetch_hip_iad(107122; reduction="1997", cache_dir=cache, verbose=false)
            @test cached.abscissa == d.abscissa
            @test_throws ArgumentError fetch_hip_iad(107122; reduction="bad", cache_dir=cache)
            hip2 = joinpath(@__DIR__,"..","fixtures","hipframe","H107122-2007.d")
            mkpath(joinpath(cache,"ResRec_JavaTool_2014","H107"))
            cp(hip2,joinpath(cache,"ResRec_JavaTool_2014","H107","H107122.d"))
            composite=fetch_hip_iad(107122; reduction="composite",cache_dir=cache,verbose=false)
            @test composite.likelihood_weight == [0.4,0.6]
            @test composite.hip_reduction == [:vanleeuwen2007,:esa1997]
            for scans in (cached,composite)
                data=Data(;iad=scans)
                params=Params(; max_kplanet=0,planet_modes=PlanetDataSources[],data,
                    instruments=InstrumentConfig(),M_s=1.0,stability=:none,
                    priors=Dict("plx"=>FixedPrior(13.89),"M_pri"=>FixedPrior(1.0)))
                theta=Theta(params); set_param!(theta,"plx",13.89)
                actual=Nereus.iad_log_likelihood(theta,data)
                @test isfinite(actual)
                # Independent dense weighted design checks powers and all
                # conditional normalization constants before integration.
                d=data.iad; n=n_iad(d); ni=n_iad_inst(d); nq=2+2ni
                X=zeros(n,nq)
                for j in 1:n
                    m=d.inst[j]; col=m==1 ? 1 : 2m+1
                    X[j,col]=sin(d.psi[j]); X[j,col+1]=cos(d.psi[j])
                    X[j,3]=sin(d.psi[j])*d.pm_factor[j]
                    X[j,4]=cos(d.psi[j])*d.pm_factor[j]
                end
                r=zeros(n)
                _,orbs,ms=Nereus._iad_active_orbits(theta,1.0,13.89,data.t_ref)
                Nereus._iad_residuals!(r,d,orbs,ms,13.89)
                powers=d.likelihood_weight[d.inst]
                W=Diagonal(powers ./ d.abscissa_err.^2)
                A=X'*W*X; q=A\(X'*W*r); oc=r-X*q
                reference=-dot(oc,W*oc)/2-dot(powers,log.(d.abscissa_err))-
                    logdet(Symmetric(A))/2-(sum(powers)-nq)*log(2pi)/2
                @test actual ≈ reference atol=1e-7 rtol=0
                @test data.iad.hip_id == scans.hip_id # BJD conversion
                one=Nereus.iad_for_inst(scans,1)
                @test one.likelihood_weight == [scans.likelihood_weight[1]]
                @test first(bin_transits(scans;verbose=false)).hip_id == scans.hip_id
            end
        end
    end
end
