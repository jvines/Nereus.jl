# Fixed chains cover k1 or k1:k2, while the menu can activate three slots.
function _nsp_kxn_fixture(;coverage=(1,2))
    rng=MersenneTwister(663)
    data=Data(t_rv=collect(0.:15.),rv=zeros(16),rv_err=ones(16))
    models=NoiseModel[ErrorScale(),StudentT()]
    priors=Dict{String,PriorSpec}("gamma_A"=>UniformPrior(-2.,2.),
        "sigma_A"=>UniformPrior(.01,2.),"errscale_A"=>UniformPrior(.5,1.5),
        "studentt_nu"=>UniformPrior(3.,10.))
    for k in 1:3
        merge!(priors,Dict("P_k$k"=>UniformPrior(3.,20.),"K_k$k"=>UniformPrior(.1,4.),
            "Mo_k$k"=>UniformPrior(0.,2π),"sesinw_k$k"=>FixedPrior(0.),
            "secosw_k$k"=>FixedPrior(0.)))
    end
    p=Params(;max_kplanet=3,planet_modes=fill(RV_ONLY,3),data,
        instruments=InstrumentConfig(rv=["A"]),noise_models=models,transdim_noise=true,
        priors,stability=:none,parametrization=Nereus.ParametrizationConfig(time=:Mo))
    td=TransDimConfig(max_kplanet=3,noise=true,toggleable=models,noise_exclusion_groups=[models])
    th=Nereus.Theta{Float64}(p;td=TransDimState(max_planets=3,n_noise=2))
    Nereus.set_unfrozen!(th,[Nereus.quantile(pr,.5) for pr in p.layout.unfrozen_priors])
    for k in 1:3
        Nereus.activate_planet!(th.td,k)
        Nereus.set_param!(th,"P_k$k",4.0*k)
    end
    th.td.noise_active.=[true,false]
    toggle=[1,2]; labels=Nereus._noise_selection_labels(models,toggle)
    shared=Nereus.noise_state_group_slots(p,toggle,toggle)
    sources=Dict{String,Any}()
    for j in toggle
        ids=sort!(unique!([shared[j]; [i for k in 1:coverage[j]
            for i in Nereus.planet_slot_indices(p.layout.planet_blocks[k]) if i in p.layout.unfrozen_idx]]))
        sources[labels[j]]=Dict(p.layout.names[i]=>[
            Nereus.quantile(p.config.priors[p.layout.names[i]],.2+.6rand(rng)) for _ in 1:400] for i in ids)
    end
    return th,data,td,sources
end

function _nsp_kxn_sample(;steps=96,posterior=true,weight=.7)
    th,data,td,sources=_nsp_kxn_fixture()
    return sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td,likelihood_off=true,noise_state_posterior=posterior ? sources : nothing,
        noise_state_posterior_weight=weight,n_temps=2,n_walkers=24,
        n_steps=steps,n_burnin=32,seed=8831,show_progress=false,prune_stranded=false,
        adapt_ladder=false,noise_state_swap=false,noise_swap_rate=.5,
        inclusion_prior=.4,n_birth_tries=1,n_birth_refine=0,period_jump_prob=0.,move_log="all")
end
