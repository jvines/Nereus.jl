using Nereus, Random, Statistics, Distributions, LinearAlgebra, Test
function _nsp_wide_fixture()
 rng=MersenneTwister(9041)
 t=collect(range(0.,20.;length=24)); tp=collect(range(0.,8.;length=256))
 data=Data(t_rv=t,rv=zeros(length(t)),rv_err=ones(length(t)),
  t_phot=tp,flux=ones(length(tp)),flux_err=fill(.01,length(tp)),
  indicators=Dict(c=>sin.(t) for c in ("bis","fwhm","halpha")),
  indicator_errs=Dict(c=>fill(.3,length(t)) for c in ("bis","fwhm","halpha")))
 models=NoiseModel[ErrorScale(),CeleriteRotation(),ActivityGP(channels=[:bis,:fwhm,:halpha]),
  IndicatorFloor(channels=[:bis,:fwhm,:halpha],kernel=:qp)]
 priors=Dict{String,PriorSpec}("sigma_A"=>UniformPrior(.2,2.),
  "gamma_A"=>UniformPrior(-2.,2.))
 for model in models, name in Nereus.noise_param_names(model,InstrumentConfig(rv=["A"],pm=["T"]))
  priors[name]=UniformPrior(.5,1.5)
 end
 for k in 1:3
  priors["P_k$k"]=UniformPrior(2.8k,3.2k)
  priors["K_k$k"]=UniformPrior(.1,2.)
  priors["Mo_k$k"]=UniformPrior(0.,2π)
  priors["sesinw_k$k"]=UniformPrior(-.1,.1)
  priors["secosw_k$k"]=UniformPrior(-.1,.1)
  priors["b_k$k"]=UniformPrior(.1,.3)
  priors["rr_k$k"]=UniformPrior(.01,.03)
 end
 p=Params(;max_kplanet=3,planet_modes=fill(RVPM,3),data,
  instruments=InstrumentConfig(rv=["A"],pm=["T"]),noise_models=models,
  transdim_noise=true,priors,stability=:none,M_s=1.,R_s=1.,
  parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
 toggle=models[1:3]
 td=TransDimConfig(max_kplanet=3,planets=false,noise=true,toggleable=toggle,
  noise_exclusion_groups=[toggle],noise_init_state="GP-Rot",transdim_fraction=1.)
 # Wide fixed tables, a narrow first phase, broader remaining phases and an
 # always-on floor exercise both image periodization and high-dimensional q.
 sources=Dict{String,Any}()
 for (j,label) in enumerate(("ErrScale","GP-Rot","AGP"))
  sources[label]=Dict(n=>[Nereus.quantile(pr,.3+.4rand(rng)) for _ in 1:240]
   for (n,pr) in zip(p.layout.unfrozen_names,p.layout.unfrozen_priors))
 end
 for columns in values(sources)
  columns["Mo_k1"]=mod.(π .+ .03randn(rng,240),2π)
 end
 return p,data,td,sources
end
function _nsp_wide_run(p,data,td,sources,nsteps,posterior; observer=nothing)
 sample_transdim_pt_emcee(NereusTarget(p,data),data;td,
  noise_state_posterior=posterior ? sources : nothing,
  noise_state_posterior_weight=1.,noise_state_swap=false,noise_swap_rate=1.,
  inclusion_prior=.99,n_temps=2,n_walkers=16,n_steps=nsteps,n_burnin=0,thin=1,
  seed=841,_state_observer=observer,show_progress=false,prune_stranded=false,adapt_ladder=false,
  n_noise_bridge=1,n_noise_relax=0,n_birth_tries=1,n_birth_refine=0,
  period_jump_prob=0.,de_move=false,move_log="all")
end
