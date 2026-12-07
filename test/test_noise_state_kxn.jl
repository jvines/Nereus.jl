using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra, MCMCChains, Serialization
include(joinpath(@__DIR__,"fixtures","posterior_noise_kxn.jl"))

@testset "posterior noise menu regressions" begin
@testset "explicit noise posterior config route" begin
    th,data,td,sources=_nsp_kxn_fixture()
    models=th.params.config.noise_models
    base=Dict("max_kplanet"=>3,"toggleable"=>[1,2],"noise_exclusion_groups"=>[[1,2]])
    explicit=merge(base,Dict("noise_state_posterior"=>sources,"noise_state_posterior_weight"=>.8))
    # Exercise the JSON parser used by job configs as well as dictionary input.
    cfg=Nereus.JSON3.read(Nereus.JSON3.write(explicit))
    built=Nereus._build_transdim(cfg;noise_models=models,params=th.params)
    @test built.noise_state_posterior !== nothing
    @test built.noise_state_posterior_weight==.8
    if built.noise_state_posterior !== nothing
        @test all(!isnothing,Nereus._fit_noise_state_posteriors(th.params,built,built.noise_state_posterior))
    end
    job=Dict("output_dir"=>"unused","data"=>Dict("rv"=>Dict("csv"=>"unused.csv")),
        "model"=>Dict("max_kplanet"=>3),"sampler"=>Dict("name"=>"transdim_pt_emcee"),
        "noise_models"=>[Dict("kind"=>"ErrorScale"),Dict("kind"=>"StudentT")],"transdim"=>explicit)
    @test isnothing(Nereus._validate_config(job))
    applied=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=built,likelihood_off=true,n_temps=1,n_walkers=24,n_steps=32,n_burnin=0,seed=221,
        noise_state_swap=false,noise_swap_rate=1.,show_progress=false,
        prune_stranded=false,adapt_ladder=false,period_jump_prob=0.,n_birth_tries=1,n_birth_refine=0)
    @test sum(applied.noise_swaps.posterior_proposed)>0
    @test sum(applied.noise_swaps.posterior_accepted)>0
    menu=(toggleable=models,exclusion_groups=[models])
    for (menu_key,td_key,value) in (("state_posterior","noise_state_posterior",sources),
                                   ("state_posterior_weight","noise_state_posterior_weight",.7))
        @test_throws ArgumentError Nereus._build_transdim(Dict("max_kplanet"=>3,td_key=>value);
            menu,noise_models=models,menu_cfg=Dict(menu_key=>value))
        job=Dict("output_dir"=>"unused","data"=>Dict("rv"=>Dict("csv"=>"unused.csv")),
            "model"=>Dict("max_kplanet"=>3),"sampler"=>Dict("name"=>"transdim_pt_emcee"),
            "noise_menu"=>Dict(menu_key=>value),"transdim"=>Dict("max_kplanet"=>3,td_key=>value))
        err=try; Nereus._validate_config(job); ""; catch e; sprint(showerror,e); end
        @test occursin("set noise_menu.$menu_key or transdim.$td_key, not both",err)
    end
    bad=Nereus._build_transdim(merge(base,Dict("noise_state_posterior"=>Dict("bad"=>first(values(sources)))));
        noise_models=models)
    @test_throws ArgumentError Nereus._fit_noise_state_posteriors(th.params,bad,bad.noise_state_posterior)
    @test_throws ArgumentError Nereus._build_transdim(merge(base,Dict("noise_state_posterior_weight"=>1.1));noise_models=models)
end

@testset "k x noise pair coverage and exact marginal balance" begin
    for coverage in ((1,2),(1,1),(0,2),(2,2))
        th,data,td,sources=_nsp_kxn_fixture(;coverage)
        p=th.params; models=p.config.noise_models
        props=Nereus._fit_noise_state_posteriors(p,td,sources)
        for j in 1:2, k in 1:3
            @test (p.layout.name_to_idx["K_k$k"] in props[j].slots)==(k<=coverage[j])
        end
        for active in ([true,true,true],[true,false,true],[false,true,false],[false,false,false])
            th.td.planet_active.=active
            th.td.n_planets_active=count(active)
            for start in 1:2
                th.td.noise_active.=(1:2).==start
                # Independently form the expected marginal from Gaussian component submatrices.
                marginals=map(props) do prop
                    keep=findall(i->prop.owner[i]==0 ||
                        (active[prop.owner[i]] && prop.owner[i]<=minimum(coverage)),eachindex(prop.slots))
                    q=prop.density; t=q.transform
                    pt=Nereus.PackedTransforms(t.type_ids[keep],t.lowers[keep],t.uppers[keep])
                    cs=MvNormal[MvNormal(mean(c)[keep],Symmetric(Matrix(cov(c))[keep,keep])) for c in q.components]
                    Nereus._PosteriorNoiseProposal(prop.slots[keep],prop.owner[keep],
                        Nereus._PosteriorSlotProposal(pt,q.wrapped[keep],q.centers[keep],cs,q.weights))
                end
                y,ratio=Nereus.propose_noise_swap_posterior(th,MersenneTwister(84),models,models,props)
                incoming=3-start
                @test isfinite(ratio)
                qa=Nereus.noise_state_logq(marginals[start],th.values)
                qb=Nereus.noise_state_logq(marginals[incoming],y.values)
                @test ratio ≈ qa-qb atol=1e-11
                untouched=setdiff(eachindex(th.values),marginals[incoming].slots)
                @test reinterpret(UInt64,y.values[untouched])==reinterpret(UInt64,th.values[untouched])
                # The reverse really redraws exactly the same shared planet space.
                z,reverse=Nereus.propose_noise_swap_posterior(y,MersenneTwister(85),models,models,props)
                @test isfinite(reverse)
                untouched_reverse=setdiff(eachindex(th.values),marginals[start].slots)
                @test z.values[untouched_reverse]==y.values[untouched_reverse]
                @test reverse ≈ qb-Nereus.noise_state_logq(marginals[start],z.values) atol=1e-11
                lp(x)=Nereus.spike_slab_log_prior(x,Nereus.MoMSBirth(p),.4)
                alpha=lp(y)-lp(th)+ratio
                @test lp(th)+qb+min(0.,alpha) ≈ lp(y)+qa+min(0.,-alpha) atol=1e-10
                for marginal in marginals
                    v=copy(th.values); v[p.layout.name_to_idx["sigma_A"]]=0.
                    @test Nereus.noise_state_logq(marginal,v)==-Inf
                    v[p.layout.name_to_idx["sigma_A"]]=3.
                    @test Nereus.noise_state_logq(marginal,v)==-Inf
                end
            end
        end
    end
end

@testset "fixed chain column formats and incomplete planet blocks" begin
    th,data,td,sources=_nsp_kxn_fixture(;coverage=(2,2))
    labels=Nereus._noise_selection_labels(th.params.config.noise_models,1:2)
    original=copy(sources[labels[1]])
    # A partial slot is omitted as a whole; missing nuisance columns still fail.
    delete!(sources[labels[1]],"Mo_k2")
    columns=sources[labels[2]]; ns=sort!(collect(keys(columns)))
    sources[labels[2]]=Chains(reshape(hcat([columns[n] for n in ns]...),400,length(ns),1),Symbol.(ns))
    props=Nereus._fit_noise_state_posteriors(th.params,td,sources)
    @test !(2 in props[1].owner)
    @test 2 in props[2].owner
    a,b=Nereus._noise_state_pair(props[1],props[2],th.td)
    @test !(2 in a.owner) && !(2 in b.owner)
    delete!(sources[labels[1]],"sigma_A")
    @test_throws ArgumentError Nereus._fit_noise_state_posteriors(th.params,td,sources)
    sources[labels[1]]=Dict(Symbol(k)=>v for (k,v) in original)
    props=Nereus._fit_noise_state_posteriors(th.params,td,sources)
    @test all(q->2 in q.owner,props)
end

@testset "k x noise likelihood-off joint prior" begin
    r=_nsp_kxn_sample(;steps=6000)
    @test sum(r.noise_swaps.posterior_proposed)>100
    @test sum(r.noise_swaps.posterior_accepted)>50
    a=Nereus._draws(r.chains,:noise_active_1); b=Nereus._draws(r.chains,:noise_active_2)
    k=Nereus._draws(r.chains,:n_planets)
    # Period ordering supplies 1/k!; the noise exclusion group has three equal states.
    prior=Nereus.transdim_k_prior(3;inclusion_prior=.4)
    for count in 0:3, noise in (a,b,1 .- a .- b)
        expected=prior[count+1]/3
        @test abs(mean((k.==count).*noise)-expected)<.02
    end
end

@testset "k x noise one versus four threads" begin
    mktempdir() do dir
        results=[]
        for nt in (1,4)
            out=joinpath(dir,"$nt.jls")
            script=joinpath(@__DIR__,"fixtures","posterior_noise_kxn_threads.jl")
            cmd=`$(Base.julia_cmd()) --startup-file=no --threads=$nt --project=$(Base.active_project()) $script $out`
            @test success(pipeline(cmd;stdout=stdout,stderr=stderr))
            push!(results,open(deserialize,out))
        end
        @test reinterpret(UInt64,vec(results[1][1]))==reinterpret(UInt64,vec(results[2][1]))
        @test results[1][2:end]==results[2][2:end]
    end
end
end
