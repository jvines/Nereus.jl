using Test, Nereus, LinearAlgebra, Random, ForwardDiff

@testset "Hipparcos frame-offset API" begin
    @test isdefined(Nereus, :HipFrameOffset)
    @test isdefined(Nereus, :hip_frame_prior)
end

if isdefined(Nereus, :HipFrameOffset)
    function _frame_iad(; spin=[0.13,-0.24], dr4=true, hip=true)
        rng = MersenneTwister(1997)
        parts = IADData[]
        for (k, epoch) in enumerate((1991.25, 2017.5))
            τ = collect(range(-1.4, 1.4; length=120))
            ψ = 2π .* rand(rng, length(τ))
            pm = [20.0,-8.0] + (k == 1 ? spin : zeros(2))
            pf = sin.(2π .* τ .- ψ)
            a = (pm[1]*sin.(ψ) + pm[2]*cos.(ψ)).*τ + 10pf
            push!(parts, IADData(; t=jyear_to_mjd.(epoch .+ τ), abscissa=a,
                abscissa_err=fill(0.01, length(τ)), psi=ψ,
                parallax_factor=pf, pm_factor=τ, dr4=k==2 && dr4,
                hip_id=k==1 && hip ? 107122 : 0,
                hip_reduction=k==1 && hip ? :vanleeuwen2007 : :unknown))
        end
        return merge_iad(parts)
    end

    function _frame_theta(data)
        params = Params(; max_kplanet=0, planet_modes=PlanetDataSources[], data,
            instruments=InstrumentConfig(), M_s=1.0, stability=:none,
            priors=Dict("plx"=>FixedPrior(10.0), "M_pri"=>FixedPrior(1.0)))
        th = Theta(params); set_param!(th, "plx", 10.0)
        return th
    end

    @testset "Single star: spin is absorbed by the Gaussian nuisance" begin
        spin = [0.13,-0.24]
        iad = _frame_iad(;spin)
        on = Data(;iad, hip_frame_offset=(mean_pmra=spin[1], mean_pmdec=spin[2], cov=[0.04 0.012; 0.012 0.09]))
        off = Data(;iad, hip_frame_offset=false)
        th = _frame_theta(on)
        sink = Dict{String,Any}()
        @test isfinite(Nereus.iad_log_likelihood(th,on;sink))
        @test sink["hip_frame_offset"] ≈ spin atol=1e-9
        @test sink["shared_pm"] ≈ [20.0,-8.0] atol=1e-8
        @test norm(sink["hip_gaia_delta_pm"]) < 1e-8
        # Measured PM difference after removal of the fitted frame nuisance.
        plain = Dict{String,Any}()
        @test isfinite(Nereus.iad_log_likelihood(th,off;sink=plain))
        @test plain["hip_gaia_delta_pm"] ≈ spin atol=1e-8
        @info "Synthetic Hip–Gaia delta-PM (mas/yr)" on=sink["hip_gaia_delta_pm"] off=plain["hip_gaia_delta_pm"] nuisance=sink["hip_frame_offset"]
        # Finite zero-mean prior shrinks the solution by about 2e-5 mas/yr.
        wide=Data(;iad,hip_frame_offset=true)
        ws=Dict{String,Any}()
        @test isfinite(Nereus.iad_log_likelihood(th,wide;sink=ws))
        @test ws["hip_frame_offset"] ≈ spin atol=3e-5
        @test norm(ws["hip_gaia_delta_pm"]) < 3e-5
        @info "Default-prior synthetic recovery" offset=ws["hip_frame_offset"] delta=ws["hip_gaia_delta_pm"]
        fit = Nereus._iad_frame_fit(th, on)

        # Independent dense marginalization: integrate the Gaussian nuisance
        # into C = D + H Σ H', then integrate only the flat shared solution.
        X, H, r, D = fit.X, fit.H, fit.raw_residual, Diagonal(fill(0.01^2,240))
        C = D + H*on.hip_frame_offset.cov*H'
        y = r - H*spin
        A = X'*(C\X); v = X'*(C\y)
        ref = -0.5*(dot(y,C\y)-dot(v,A\v)) - 0.5*logdet(C) -
              0.5*logdet(A) - 0.5*(240-size(X,2))*log(2π)
        @test Nereus.iad_log_likelihood(th,on) ≈ ref atol=1e-6
        # A displaced, correlated prior must also give the dense answer,
        # including the non-zero mean penalty (the spin is no longer at μ).
        shifted=Data(;iad,hip_frame_offset=(mean_pmra=-0.1,mean_pmdec=0.2,cov=[0.04 0.012;0.012 0.09]))
        y=r-H*shifted.hip_frame_offset.mu
        v=X'*(C\y)
        ref2=-0.5*(dot(y,C\y)-dot(v,A\v))-0.5*logdet(C)-
            0.5*logdet(A)-0.5*(240-size(X,2))*log(2π)
        @test Nereus.iad_log_likelihood(th,shifted) ≈ ref2 atol=1e-6
        # The nuisance is integrated, so it adds no sampled coordinates.
        @test length(th.values) == length(_frame_theta(off).values)
        function ll_plx(x)
            dual=Theta{typeof(x)}(th.params,th.values)
            set_param!(dual,"plx",x)
            Nereus.iad_log_likelihood(dual,shifted)
        end
        ad=ForwardDiff.derivative(ll_plx,10.01)
        fd=(ll_plx(10.01001)-ll_plx(10.00999))/0.00002
        @test isfinite(ad) && isapprox(ad,fd;rtol=1e-3,atol=1e-2)
    end

    @testset "Default off: joint/nonjoint likelihoods and seeded chains" begin
        for iad in (_frame_iad(), _frame_iad(;dr4=false), _frame_iad(;hip=false))
            a = Data(;iad)
            b = Data(;iad,hip_frame_offset=false)
            @test a.hip_frame_offset === nothing
            th = _frame_theta(a)
            @test isequal(Nereus.iad_log_likelihood(th,a),Nereus.iad_log_likelihood(th,b))
            # A seeded Metropolis chain over the sampled parallax uses the
            # real likelihood; identical decisions require identical bits.
            function chain(d)
                rng=MersenneTwister(42); x=10.0; out=Float64[]
                set_param!(th,"plx",x); ll=Nereus.iad_log_likelihood(th,d)
                for _ in 1:100
                    y=x+0.001randn(rng); set_param!(th,"plx",y)
                    ly=Nereus.iad_log_likelihood(th,d)
                    if log(rand(rng)) < ly-ll; x=y; ll=ly; end
                    push!(out,x)
                end
                out
            end
            @test isequal(chain(a),chain(b))
        end
    end

    @testset "Job config routes an explicit prior and preserves mission tags" begin
        iad=_frame_iad()
        blocks=Any[]
        for m in 1:2
            d=iad_for_inst(iad,m)
            push!(blocks,Dict("instrument"=>"Frame$m","jitter"=>false,
                "values"=>Dict("t"=>d.t,"abscissa"=>d.abscissa,
                    "abscissa_err"=>d.abscissa_err,"psi"=>d.psi,
                    "parallax_factor"=>d.parallax_factor,"pm_factor"=>d.pm_factor,
                    "hip_id"=>d.hip_id[1],"dr4"=>d.dr4[1])))
        end
        astro=Dict("hip_frame_offset"=>Dict("mean_pmra"=>0.13,"mean_pmdec"=>-0.24,"cov"=>[[0.04,0.012],[0.012,0.09]]))
        data=first(Nereus._build_data(Dict("iad"=>blocks);astrometry=astro))
        @test data.hip_frame_offset.mu == [0.13,-0.24]
        @test data.iad.hip_id == [107122,0]
        @test data.iad.dr4 == [false,true]
        @test Data(;iad).hip_frame_offset === nothing
        @test Data(;iad,hip_frame_offset=true).hip_frame_offset.cov == [0.25^2 0; 0 0.25^2]
        @test_throws ArgumentError Nereus._hip_reduction("2008")
        @test_throws ArgumentError Nereus._validate_hip_frame_spec("invalid")
    end
end

@testset "Input-driven spin projection and covariance" begin
    omega=[0.12,-0.23,0.34]
    C=[0.04 0.01 0;0.01 0.09 -0.02;0 -0.02 0.16]
    for (ra,dec) in ((0.,0.),(90.,0.),(37.,-52.),(215.,71.),(13.,90.),(42.,-90.))
        a,d=deg2rad.((ra,dec))
        r=[cos(d)*cos(a),cos(d)*sin(a),sin(d)]
        east=[-sin(a),cos(a),0.]; north=[-sin(d)*cos(a),-sin(d)*sin(a),cos(d)]
        expected=[dot(cross(omega,r),east),dot(cross(omega,r),north)]
        # Independent Cartesian cross products for all coefficient derivatives.
        B=hcat(([dot(cross(e,r),east),dot(cross(e,r),north)] for e in eachcol(Matrix{Float64}(I,3,3)))...)
        prior=Nereus.hip_frame_prior((model=(epsilon0=[4.,5.,6.],omega=omega,cov=C),);ra_deg=ra,dec_deg=dec)
        @test prior.mu ≈ expected atol=1e-15
        @test prior.cov ≈ B*C*B' atol=1e-15
        sigma=Nereus.hip_frame_prior((model=(omega=omega,sigma=[0.2,0.3]),);ra_deg=ra,dec_deg=dec)
        @test sigma.cov ≈ [0.04 0;0 0.09]
    end
    @test Nereus.hip_frame_prior(true).mu == [0.,0.]
    @test Nereus.hip_frame_prior(false) === nothing
    @test_throws ArgumentError Nereus.hip_frame_prior("hgca")
    @test_throws ArgumentError Nereus.hip_frame_prior((model=(omega=omega,),))
    @test_throws ArgumentError Nereus.hip_frame_prior((mean_pmra=0.,mean_pmdec=0.,cov=[1 2;2 1]))
end

@testset "Mignard–Klioner complex VSH coefficients" begin
    # S_10 = sqrt(3/(8pi)) cos(delta) e_delta; T_20 =
    # sqrt(15/(8pi)) sin(delta) cos(delta) e_alpha.
    terms=[(kind="s",l=1,m=0,re=0.3),(kind="t",l=2,m=0,re=-0.2)]
    for (ra,dec) in ((0.,0.),(73.,-31.),(170.,63.),(17.,90.))
        d=deg2rad(dec)
        p=Nereus.hip_frame_prior((model=(omega=zeros(3),vsh=(terms=terms,),sigma=0.25),);ra_deg=ra,dec_deg=dec)
        @test p.mu ≈ [-0.2sqrt(15/(8pi))*sin(d)*cos(d),0.3sqrt(3/(8pi))*cos(d)] atol=1e-14
    end
    # Complex m=1: S_11 from Y_11=-sqrt(3/8pi) cos(d) exp(i*a).
    a=0.7; d=-0.4; z=0.2-0.3im
    S=sqrt(3/(16pi))*exp(im*a).*[-im,sin(d)]
    term=(kind="s",l=1,m=1,re=real(z),im=imag(z))
    p=Nereus.hip_frame_prior((model=(vsh=(terms=[term],),sigma=0.25),);ra_deg=rad2deg(a),dec_deg=rad2deg(d))
    @test p.mu ≈ 2real.(z.*S) atol=1e-14
    # Covariance order: omega x,y,z then real/imag of each term in input order.
    C=Matrix{Float64}(I,5,5)*0.01
    p=Nereus.hip_frame_prior((model=(vsh=(terms=[term],),cov=C),);ra_deg=rad2deg(a),dec_deg=rad2deg(d))
    B=hcat(Nereus._hip_spin_projection(rad2deg(a),rad2deg(d)),2real.(S),-2imag.(S))
    @test p.cov ≈ B*C*B' atol=1e-14
end

@testset "Default-off checkpoints and global job coordinates" begin
    iad=_frame_iad(); off=Data(;iad); on=Data(;iad,hip_frame_offset=true)
    @test Nereus._hash_skip(off,:hip_frame_offset)
    @test !Nereus._hash_skip(on,:hip_frame_offset)
    @test Nereus._hash_skip(iad,:hip_id)
    @test Nereus._hash_skip(iad,:hip_reduction)
    @test Nereus._hash_skip(iad,:likelihood_weight)
    th=_frame_theta(off)
    @test Nereus.run_fingerprint(th.params,off) != Nereus.run_fingerprint(th.params,on)
    blocks=Any[]
    for m in 1:2
        d=iad_for_inst(iad,m)
        push!(blocks,Dict("jitter"=>false,"values"=>Dict("t"=>d.t,"abscissa"=>d.abscissa,
            "abscissa_err"=>d.abscissa_err,"psi"=>d.psi,"parallax_factor"=>d.parallax_factor,
            "pm_factor"=>d.pm_factor,"hip_id"=>d.hip_id[1],"dr4"=>d.dr4[1])))
    end
    astro=Dict("hip_frame_offset"=>Dict("model"=>Dict("omega"=>[0.,0.,0.2],"sigma"=>0.25)))
    d=first(Nereus._build_data(Dict("iad"=>blocks);star=Dict("ra_deg"=>30.,"dec_deg"=>60.),astrometry=astro))
    @test d.hip_frame_offset.mu ≈ [0.1,0.0]
    @test_throws ArgumentError Nereus._build_data(Dict("iad"=>blocks);astrometry=astro)
end

@testset "Public fitting wrappers retain global model coordinates" begin
    spec=(model=(omega=[0.,0.,0.2],sigma=0.25),)
    star,rest=Nereus._split_star_kwargs((ra_deg=30.,dec_deg=60.,hip_frame_offset=spec))
    @test rest.ra_deg == star[:ra_deg] == 30.
    @test rest.dec_deg == star[:dec_deg] == 60.
    # The exact routing used by fit_astrometry and fit_joint before _finish.
    tgt=Nereus._target_from([Dict("source"=>"AS","iad"=>_frame_iad())],
        (b=(a=FixedPrior(1.),M_sec=FixedPrior(0.001)),);
        priors=Dict("plx"=>FixedPrior(10.),"M_pri"=>FixedPrior(1.)),rest...)
    @test tgt.data.hip_frame_offset.mu ≈ [0.1,0.0]
end

@testset "Composite + frame prior + correlated DR4 noise: dense reference" begin
    base=_frame_iad()
    h=iad_for_inst(base,1); g=iad_for_inst(base,2)
    h2=Nereus._with_fields(h,:likelihood_weight=>[0.4])
    h1=Nereus._with_fields(h,:likelihood_weight=>[0.6],:hip_reduction=>[:esa1997])
    gaia=IADData(t=repeat(g.t;inner=2),abscissa=repeat(g.abscissa;inner=2),
        abscissa_err=repeat(g.abscissa_err;inner=2),psi=repeat(g.psi;inner=2),
        parallax_factor=repeat(g.parallax_factor;inner=2),pm_factor=repeat(g.pm_factor;inner=2),dr4=true)
    d=Data(iad=merge_iad(h2,h1,gaia),hip_frame_offset=(mean_pmra=0.1,mean_pmdec=-0.1,cov=[0.04 0.012;0.012 0.09]))
    p=Params(max_kplanet=0,planet_modes=PlanetDataSources[],data=d,
        instruments=InstrumentConfig(iad=["H2","H1","G"]),dr4_transit_jitter=true,
        M_s=1.0,stability=:none,priors=Dict("plx"=>FixedPrior(10.),"M_pri"=>FixedPrior(1.)))
    th=Theta(p); set_param!(th,"plx",10.)
    for (name,sigma) in zip(("H2","H1","G"),(0.025,0.035,0.04))
        set_param!(th,"sigma_iad_$name",sigma)
    end
    set_param!(th,"sigma_dr4_transit_G",0.08)
    iad=d.iad; n=n_iad(iad); X=zeros(n,8); H=zeros(n,2)
    for j in 1:n
        m=iad.inst[j]; col=m==1 ? 1 : 2m+1
        s,c=sin(iad.psi[j]),cos(iad.psi[j]); t=iad.pm_factor[j]
        X[j,col]=s; X[j,col+1]=c; X[j,3]=s*t; X[j,4]=c*t
        if m<=2; H[j,1]=s*t; H[j,2]=c*t; end
    end
    r=zeros(n); _,orbs,ms=Nereus._iad_active_orbits(th,1.,10.,d.t_ref)
    Nereus._iad_residuals!(r,iad,orbs,ms,10.)
    noise=zeros(n,n); weighted_logdet=0.; neff=0.
    for block in Nereus._iad_fov_transits(iad)
        m=iad.inst[first(block)]; power=iad.likelihood_weight[m]
        C=Matrix(Diagonal(iad.abscissa_err[block].^2 .+ iad_jitter(th,m)^2))
        C .+= Nereus.dr4_transit_jitter(th,m)^2
        noise[block,block]=C/power
        weighted_logdet+=power*logdet(Symmetric(C)); neff+=power*length(block)
    end
    adjust=(logdet(Symmetric(noise))-weighted_logdet+(n-neff)*log(2pi))/2
    F=cholesky(Symmetric(noise+H*d.hip_frame_offset.cov*H'))
    y=r-H*d.hip_frame_offset.mu; A=cholesky(Symmetric(X'*(F\X)))
    q=A\(X'*(F\y)); oc=y-X*q
    reference=-dot(oc,F\oc)/2-logdet(F)/2-logdet(A)/2-(n-8)*log(2pi)/2+adjust
    @test Nereus.iad_log_likelihood(th,d) ≈ reference atol=1e-6 rtol=0
end
