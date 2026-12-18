using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra
include(joinpath(@__DIR__,"fixtures","posterior_noise_wide.jl"))
let previous_blas_threads=BLAS.get_num_threads()
BLAS.set_num_threads(1)
try
@testset "wide transit posterior noise step allocations" begin
 p,data,td,sources=_nsp_wide_fixture()
 @test length(p.layout.unfrozen_names)>=45
 costs=Float64[]
 for posterior in (false,true)
  stamps=Dict{Int,Int64}(); bytes=Ref{Int64}(0)
  observer(event,theta,lp,ll,beta,step,planet)=if event==:draw && !haskey(stamps,step)
   Base.gc_bytes(bytes); stamps[step]=bytes[]; nothing
  end
  r=_nsp_wide_run(p,data,td,sources,3,posterior;observer)
  posterior && @test sum(r.noise_swaps.posterior_proposed)>0
  push!(costs,stamps[3]-stamps[2])
  println("STEP posterior=",posterior," bytes=",last(costs)); flush(stdout)
 end
 @test costs[2] < 8costs[1]
end

@testset "pruned lattice preserves dense Gaussian density bits" begin
    rng=MersenneTwister(98331)
    for d in (3,32), seed in 1:8
        A=randn(rng,d,d); C=A*A'+I
        C[1,:].*=.003; C[:,1].*=.003
        c=MvNormal(zeros(d),Symmetric(C))
        y=.1randn(rng,d); y[1]*=.001; W=[1,2,3]; N=collect(4:d)
        conditional=C[W,W]; mu=zeros(d)
        if !isempty(N)
            gain=C[W,N]/Symmetric(C[N,N])
            conditional-=gain*C[N,W]; mu[W].=gain*y[N]
        end
        pt=Nereus.PackedTransforms(fill(Nereus.TRANSFORM_IDENTITY,d),zeros(d),fill(2π,d))
        g=Nereus._posterior_lattice_geometry(pt,W,conditional)
        sigma=sqrt(maximum(eigvals(Symmetric(conditional)))*(1+1e-10))
        expected=Nereus._posterior_lattice_logpdf(c,y,W,mu,fill(2π,3),sigma)
        actual=Nereus._posterior_sparse_lattice_logpdf(c,y,W,mu,fill(2π,3),sigma,
            g,Distributions.mvnormal_c0(c))
        @test reinterpret(UInt64,actual)==reinterpret(UInt64,expected)
        streamed=Nereus._posterior_lattice_streaming_logpdf(c,y,W,mu,fill(2π,3),sigma,
            Distributions.mvnormal_c0(c))
        @test reinterpret(UInt64,streamed)==reinterpret(UInt64,expected)
    end
end

@testset "bounded sequential fold preserves logsumexp bits" begin
    rng=MersenneTwister(8113)
    proved=0
    for n in (8,257,4097,100_000), scale in (1.,100.,10_000.)
        terms=scale.*randn(rng,n)
        cut=maximum(terms)-1024.
        indices=findall(>=(cut),terms)
        value=Nereus._posterior_lattice_fold(indices,terms[indices],n,cut)
        if value!==nothing
            @test reinterpret(UInt64,value)==reinterpret(UInt64,Nereus.LogExpFunctions.logsumexp(terms))
            proved+=1
        end
    end
    @test proved>=10
    @test Nereus._posterior_lattice_count([1:4,1:8],4096)==32
    @test Nereus._posterior_lattice_count([1:typemax(Int),1:2],4096)===nothing
end

@testset "prepared pair marginals are frozen and preserve draws" begin
    p,data,td,sources=_nsp_wide_fixture()
    raw=Nereus._fit_noise_state_posteriors(p,td,sources)
    cached=[q===nothing ? nothing : Nereus._PosteriorNoiseProposal(q.slots,q.owner,q.density) for q in raw]
    varying=TransDimConfig(max_kplanet=3,noise=true,toggleable=td.toggleable,
        noise_exclusion_groups=td.noise_exclusion_groups)
    fingerprint=Nereus.content_hash(raw)
    Nereus._prepare_noise_state_posteriors!(cached,varying)
    @test Nereus.content_hash(cached)==fingerprint
    bytes=Base.summarysize(cached)
    th=Nereus.Theta{Float64}(p;td=TransDimState(max_planets=3,n_noise=4))
    Nereus.set_unfrozen!(th,[Nereus.quantile(pr,.5) for pr in p.layout.unfrozen_priors])
    for mask in 0:7, start in 1:3
        th.td.planet_active.=[!iszero(mask & (1<<(k-1))) for k in 1:3]
        th.td.n_planets_active=count(th.td.planet_active)
        th.td.noise_active.=[j==start || j==4 for j in 1:4]
        a=MersenneTwister(119+mask); b=copy(a)
        x,qx=Nereus.propose_noise_swap_posterior(th,a,td.toggleable,td.toggleable,raw)
        y,qy=Nereus.propose_noise_swap_posterior(th,b,td.toggleable,td.toggleable,cached)
        @test reinterpret(UInt64,x.values)==reinterpret(UInt64,y.values)
        @test reinterpret(UInt64,qx)==reinterpret(UInt64,qy)
        @test rand(a)==rand(b)
    end
    @test Base.summarysize(cached)==bytes
    extra=[q===nothing ? nothing : Nereus._PosteriorNoiseProposal(q.slots,q.owner,q.density) for q in raw]
    more_slots=TransDimConfig(max_kplanet=8,noise=true,toggleable=td.toggleable,
        noise_exclusion_groups=td.noise_exclusion_groups)
    Nereus._prepare_noise_state_posteriors!(extra,more_slots)
    @test all(q===nothing || length(q.active)<=8 for q in extra)
end

finally
    BLAS.set_num_threads(previous_blas_threads)
end
end
