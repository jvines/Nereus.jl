using Test, Nereus
@testset "noise-only zero-slot runs have no planet transition obligation" begin
    data=Data(t_rv=collect(0.:7.),rv=zeros(8),rv_err=ones(8))
    models=NoiseModel[ErrorScale(),StudentT()]
    p=Params(;max_kplanet=0,planet_modes=typeof(RV_ONLY)[],data,instruments=InstrumentConfig(rv=["A"]),
        noise_models=models,transdim_noise=true,stability=:none,
        priors=Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.),"sigma_A"=>UniformPrior(.01,2.)))
    td=TransDimConfig(max_kplanet=0,noise=true,toggleable=models,noise_exclusion_groups=[models])
    r=sample_transdim_pt_emcee(NereusTarget(p,data),data;
        td,likelihood_off=true,n_temps=1,n_walkers=16,n_steps=96,n_burnin=16,
        seed=98,show_progress=false,prune_stranded=false,adapt_ladder=false,
        noise_state_swap=false,period_jump_prob=0.)
    counts=Nereus.transdim_move_counts(r)
    @test counts["planet_switch"]["cold_proposed"]==0
    @test counts["planet_switch"]["cold_accepted"]==0
    @test counts["noise_switch"]["cold_proposed"]>0
    @test counts["noise_switch"]["cold_accepted"]>0
    @test Nereus._check_discrete_transitions(counts).status==:ok
end
