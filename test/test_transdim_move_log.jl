using Test, Nereus, Random, Serialization, MCMCChains
isdefined(@__MODULE__, :_easy_rv_cfg) || include(joinpath(@__DIR__,"fixtures","easy_rv_target.jl"))

@testset "move log setting is declared" begin
    @test :move_log in Base.kwarg_decl(first(methods(sample_transdim_pt_emcee)))
end

function _ml_target()
    data = Data(t_rv=collect(0.:10.), rv=zeros(11), rv_err=ones(11))
    priors = Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.), "sigma_A"=>FixedPrior(0.),
        "P_k1"=>FixedPrior(5.), "K_k1"=>UniformPrior(0.,1.),
        "Mo_k1"=>FixedPrior(0.), "sesinw_k1"=>FixedPrior(0.), "secosw_k1"=>FixedPrior(0.))
    params = Params(;max_kplanet=1, planet_modes=[RV_ONLY], data, priors,
        instruments=InstrumentConfig(rv=["A"]), stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Mo))
    return NereusTarget(params,data), data
end
function _ml_run(n=160; kw...)
    reset_transdim_caches!()
    target,data = _ml_target()
    sample_transdim_pt_emcee(target,data;
        td=TransDimConfig(max_kplanet=1,transdim_fraction=1.,birth_strategies=[PriorBirth()],birth_weights=[1.]),
        likelihood_off=true,n_temps=3,betas=[1.,0.5,0.],n_walkers=16,
        n_steps=n,n_burnin=20,seed=73344,show_progress=false,
        prune_stranded=false,adapt_ladder=false,period_jump_prob=0.,n_birth_tries=3,kw...)
end
_ml_bits(r) = reinterpret(UInt64,vec(Array(r.chains)))

@testset "cold/all/none preserve draws and BSM" begin
    full = _ml_run(;move_log="all")
    cold = _ml_run()
    none = _ml_run(;move_log="none")
    @test !isempty(cold.transdim_moves)
    @test all(m->m.beta==1.,cold.transdim_moves)
    @test collect(cold.transdim_moves) == filter(m->m.beta==1.,full.transdim_moves)
    @test any(m->m.beta!=1.,full.transdim_moves)
    @test isempty(none.transdim_moves)
    @test _ml_bits(full) == _ml_bits(cold) == _ml_bits(none)
    @test transdim_bsm(cold.transdim_moves,0;prior_odds=1.) ==
          transdim_bsm(full.transdim_moves,0;prior_odds=1.)
    @test_throws ArgumentError _ml_run(;move_log="typo")
    mktempdir() do dir
        ck = joinpath(dir,"none.jls")
        _ml_run(;checkpoint=ck,move_log="none")
        @test !ispath(ck * ".moves.csv")
    end
end

@testset "bounded buffer, checkpoint independent of move history, resume rollback" begin
    mktempdir() do dir
        paths = [joinpath(dir,"$mode.jls") for mode in ("all","cold","none")]
        runs = [_ml_run(400;checkpoint=path,move_log=mode) for (mode,path) in zip(("all","cold","none"),paths)]
        for (r,path) in zip(runs,paths)
            ck = open(deserialize,path).state
            @test !hasproperty(ck,:move_logs)
            @test !hasproperty(ck,:transdim_moves)
            # One step, including all multi-try birth rows, is the absolute cap.
            if !isempty(r.transdim_moves)
                @test r.transdim_moves.max_buffer_rows <= 3*16*4
                @test Base.summarysize(r.transdim_moves) < 2048
            end
        end
        @test maximum(filesize.(paths))-minimum(filesize.(paths)) < 1024
        short = joinpath(dir,"resume.jls")
        _ml_run(80;checkpoint=short,move_log="all")
        saved = read(short)
        _ml_run(120;checkpoint=short,resume=true,move_log="all")
        # Model a kill after CSV append but before checkpoint replacement,
        # including a torn final row. The checkpoint still points to step 80.
        write(short,saved)
        open(short * ".moves.csv","a") do io
            write(io,"121,1,1,1.0,par")
        end
        resumed = _ml_run(400;checkpoint=short,resume=true,move_log="all")
        @test _ml_bits(resumed) == _ml_bits(runs[1])
        @test collect(resumed.transdim_moves) == collect(runs[1].transdim_moves)
        again = _ml_run(400;checkpoint=short,resume=true,move_log="all")
        @test again.n_evals == resumed.n_evals
        @test collect(again.transdim_moves) == collect(resumed.transdim_moves)
        # A final checkpoint can re-finish even if the optional log is lost.
        rm(short * ".moves.csv")
        recovered = _ml_run(400;checkpoint=short,resume=true,move_log="none")
        @test _ml_bits(recovered) == _ml_bits(resumed)
    end
end

@testset "legacy checkpoint histories migrate without altering chains" begin
    mktempdir() do dir
        ck = joinpath(dir,"legacy.jls")
        initial = _ml_run(80;checkpoint=ck,move_log="all")
        payload = open(deserialize,ck)
        logs = [Nereus.TransDimMove[] for _ in 1:48]
        for m in initial.transdim_moves
            push!(logs[(m.temperature-1)*16+m.walker],m)
        end
        oldstate = merge(Base.structdiff(payload.state,(;move_log=nothing)),(;move_logs=logs))
        open(io->serialize(io,merge(payload,(;state=oldstate))),ck,"w")
        rm(ck * ".moves.csv")
        resumed = _ml_run(160;checkpoint=ck,resume=true)
        full = _ml_run(160)
        @test _ml_bits(resumed) == _ml_bits(full)
        @test collect(resumed.transdim_moves) == collect(full.transdim_moves)
        @test !hasproperty(open(deserialize,ck).state,:move_logs)
    end
end

@testset "interrupt view retains the committed checkpoint CSV boundary" begin
    mktempdir() do dir
        path = joinpath(dir,"state.jls")
        writer = Nereus._transdim_move_writer("all",path,nothing)
        rows = [[Nereus.TransDimMove(s,1,1,1.,false,:birth,0,1,1.,true,1.)] for s in 1:3]
        for row in rows
            Nereus._flush_transdim_moves!(writer,[row])
        end
        saved = Nereus._transdim_move_checkpoint(writer)
        open(writer.path,"a") do io
            write(io,"4,1,1,1.0,part")
        end
        Nereus._rollback_transdim_moves!(writer,2)
        @test length(Nereus._finish_transdim_moves(writer,2,0)) == 2
        @test filesize(writer.path)>saved.bytes
        # The surviving checkpoint may include step 3 even though the graceful
        # interrupted result discarded it. Resume must still find its bytes.
        resumed = Nereus._transdim_move_writer("all",path,(;move_log=saved))
        @test resumed.nrows == 3
        @test filesize(writer.path) == saved.bytes
        @test length(Nereus._finish_transdim_moves(resumed,3,0)) == 3
    end
end

@testset "atomic chain replacement and post-sampling failure recovery" begin
    mktempdir() do dir
        ck = joinpath(dir,"state.jls")
        r = _ml_run(;checkpoint=ck)
        target,data = _ml_target()
        path = joinpath(dir,"chains.nc")
        save_chains(path,r.chains,target.params;data)
        good = read(path)
        # A NetCDF failure after creating/writing the temporary dataset must
        # also preserve the old result (duplicate lp variable).
        layout_names = target.params.layout.unfrozen_names
        original = layout_names[1]
        layout_names[1] = "lp"
        try
            @test_throws Exception save_chains(path,r.chains,target.params;data)
            @test read(path) == good
        finally
            layout_names[1] = original
        end
        @test_throws ErrorException Nereus._atomic_output(path) do tmp
            write(tmp,"partial NetCDF")
            error("injected write failure")
        end
        @test read(path) == good
        # Fail the move CSV after the chains have been saved.
        block = joinpath(dir,"blocked.csv")
        mkdir(block)
        @test_throws Exception save_transdim_moves(block,r.transdim_moves)
        loaded = first(load_chains(path))
        @test all(n->Array(loaded[n])==Array(r.chains[n]),names(r.chains))
        # No new sampler step is allowed during output-only recovery.
        Nereus._STEP_HOOK[] = (step,sc)->error("unexpected resampling")
        try
            recovered = _ml_run(;checkpoint=ck,resume=true)
            @test _ml_bits(recovered) == _ml_bits(r)
            save_chains(path,recovered.chains,target.params;data)
            csv = save_transdim_moves(joinpath(dir,"moves.csv"),recovered.transdim_moves)
            @test Nereus._load_transdim_moves(csv) == collect(r.transdim_moves)
        finally
            Nereus._STEP_HOOK[] = nothing
        end
        @test isempty(filter(n->startswith(n,"jl_"),readdir(dir)))
    end
end

@testset "job log configuration and chain-first re-finish" begin
    mktempdir() do dir
        cfg = _easy_rv_cfg()
        cfg["output_dir"] = dir
        cfg["transdim"] = Dict("max_kplanet"=>1,"move_log"=>"all")
        cfg["sampler"] = Dict("name"=>"transdim_pt_emcee","kwargs"=>Dict{String,Any}(
            "n_steps"=>40,"n_burnin"=>10,"n_temps"=>2,"n_walkers"=>16,
            "likelihood_off"=>true,"show_progress"=>false,"period_jump_prob"=>0.,
            "prune_stranded"=>false,"n_birth_tries"=>1,"adapt_ladder"=>false))
        # The raw stream is separate; fail only the final export.
        block = joinpath(dir,"transdim_moves.csv")
        mkdir(block)
        @test_throws Exception Nereus.run_job(cfg)
        failed = Nereus.JSON3.read(read(joinpath(dir,"summary.json"),String))
        @test failed["status"] == "failed"
        path = joinpath(dir,"chains.nc")
        @test isfile(path) && filesize(path)>48
        chain,_ = load_chains(path)
        checkpoint = joinpath(dir,"transdim_pt_emcee_state.jls")
        @test open(deserialize,checkpoint).state.step == 40
        rm(block)
        cfg["sampler"]["kwargs"]["resume"] = true
        Nereus._STEP_HOOK[] = (step,sc)->error("unexpected resampling")
        try
            finished = Nereus.run_job(cfg)
            @test finished["status"] == "ok"
        finally
            Nereus._STEP_HOOK[] = nothing
        end
        @test reinterpret(UInt64,vec(Array(first(load_chains(path))))) ==
              reinterpret(UInt64,vec(Array(chain)))
        @test any(m->m.beta!=1.,Nereus._load_transdim_moves(block))
        # Config none creates neither raw nor final CSV in a fresh output dir.
        cfg["output_dir"] = joinpath(dir,"none")
        cfg["transdim"]["move_log"] = "none"
        cfg["sampler"]["kwargs"]["resume"] = false
        @test Nereus.run_job(cfg)["status"] == "ok"
        @test !ispath(joinpath(cfg["output_dir"],"transdim_moves.csv"))
        @test !ispath(joinpath(cfg["output_dir"],"transdim_pt_emcee_state.jls.moves.csv"))
    end
end

@testset "streaming inspection closes descriptors and reduces sequentially" begin
    r = _ml_run()
    log = r.transdim_moves
    expected = sum(m.acceptance for m in log)
    @test sum(m->m.acceptance,log) == expected
    @test map(m->m.step,log) == [m.step for m in log]
    if Sys.islinux()
        # Warm up before measuring to exclude unrelated lazy Julia startup IO.
        any(_->true,log)
        n = length(readdir("/proc/self/fd"))
        for _ in 1:30
            @test any(_->true,log)
            for m in log
                break
            end
        end
        @test length(readdir("/proc/self/fd")) == n
    end
end
