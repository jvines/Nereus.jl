using Nereus, Random, Statistics, Distributions, LinearAlgebra, Serialization, Logging
include("posterior_noise.jl")
BLAS.set_num_threads(1)
r=with_logger(NullLogger()) do
    th,data,_,_=_nsp_fixture(); nms=th.params.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,noise_exclusion_groups=[nms])
    results=[]
    for state_swap in (false,true)
        r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td,n_temps=2,n_walkers=16,n_steps=96,n_burnin=32,seed=439,
            noise_state_swap=state_swap,noise_state_seed_steps=50,noise_state_min_draws=30,
            show_progress=false,prune_stranded=false,adapt_ladder=false,
            n_birth_tries=1,n_birth_refine=0,period_jump_prob=0.,move_log="all")
        push!(results,(Array(r.chains),collect(r.transdim_moves)))
    end
    results
end
serialize(ARGS[1],r)
