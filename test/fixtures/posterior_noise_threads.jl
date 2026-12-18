using Nereus, Random, Statistics, Distributions, LinearAlgebra, Serialization, Logging
include("posterior_noise.jl")
BLAS.set_num_threads(1)
function snapshots()
    th,data,sources,_=_nsp_fixture()
    nms=th.params.config.noise_models
    result=[]
    for initial in (nothing,"GP-Rot","AD","none",Dict("1"=>"AD"))
        td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,
            noise_exclusion_groups=[nms],noise_init_state=initial)
        seen=Vector{Tuple{Float64,Vector{Bool}}}(); lk=ReentrantLock()
        observer(event,theta,lp,ll,beta,step,planet)=event==:initial ? lock(lk) do
            push!(seen,(beta,collect(theta.td.noise_active))); nothing
        end : nothing
        kw=(;td,n_temps=3,n_walkers=16,n_burnin=16,seed=139,
            show_progress=false,prune_stranded=false,adapt_ladder=false,
            noise_state_swap=false,noise_state_posterior=sources,
            noise_state_posterior_weight=.7,n_birth_tries=1,n_birth_refine=0,
            period_jump_prob=0.,move_log="all")
        target=NereusTarget(th.params,data)
        r=sample_transdim_pt_emcee(target,data;kw...,n_steps=64,_state_observer=observer)
        if initial === nothing
            mktempdir() do dir
                ck=joinpath(dir,"checkpoint.jls")
                sample_transdim_pt_emcee(target,data;kw...,n_steps=32,checkpoint=ck,checkpoint_interval=0.)
                resumed=sample_transdim_pt_emcee(target,data;kw...,n_steps=64,checkpoint=ck,resume=true)
                @assert reinterpret(UInt64,vec(Array(r.chains)))==reinterpret(UInt64,vec(Array(resumed.chains)))
                @assert r.noise_swaps==resumed.noise_swaps
                @assert collect(r.transdim_moves)==collect(resumed.transdim_moves)
            end
        end
        @assert length(seen)==3*16
        if initial !== nothing
            want=initial=="GP-Rot" ? [true,false] : initial=="none" ? [false,false] : [false,true]
            @assert all(x->x[2]==want,seen)
            @assert length(unique(first.(seen)))==3
        end
        push!(result,(Array(r.chains),r.noise_swaps,collect(r.transdim_moves)))
    end
    return result
end
if abspath(PROGRAM_FILE)==@__FILE__
    r=with_logger(NullLogger()) do; snapshots(); end
    serialize(ARGS[1],r)
end
