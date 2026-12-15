using Test, Nereus, Serialization, Random, JSON3
include(joinpath(@__DIR__, "fixtures", "signal_checkpoint.jl"))

# Startup/compilation is outside the shutdown deadline. The ready file is
# written at a complete sampler step, with the sampler paused at that boundary.
function _signal_child(script, dir)
    log = joinpath(dir, "child.log")
    project = dirname(@__DIR__)
    # macOS Julia <= 1.13 also monitors signals through kqueue; workers there
    # must leave signal ownership to Nereus. Linux exercises default startup.
    mode = Sys.isapple() ? ["--handle-signals=no"] : String[]
    cache_args = _signal_cache_args()
    cmd = `$(Base.julia_cmd()) $cache_args --startup-file=no --project=$project --threads=2 $mode $script`
    io = open(log, "w")
    p = run(pipeline(cmd; stdout = io, stderr = io); wait = false)
    close(io)
    return p, log
end

function _signal_wait(p, predicate; seconds = _SIGNAL_STARTUP_TIMEOUT)
    timedwait(() -> predicate() || process_exited(p), seconds; pollint = 0.01)
    return predicate()
end

@testset "signal subprocess cache compatibility" begin
    @test _signal_cache_args(v"1.10.10") == String[]
    @test _signal_cache_args(v"1.11.0") == ["--compiled-modules=existing"]
    @test _signal_cache_args() == (VERSION >= v"1.11" ? ["--compiled-modules=existing"] : String[])
end

@testset "checkpoint trajectory comparisons retain sampler state" begin
    a = (step = 5, rng = [1, 2], conv_run = 3, burn_rhat_str = "1.0", burn_ess_str = "80")
    display = merge(a, (burn_rhat_str = "1.1", burn_ess_str = "70"))
    @test _signal_resume_state("pt_emcee", a) == _signal_resume_state("pt_emcee", display)
    @test _signal_resume_state("ensemble", a) != _signal_resume_state("ensemble", display)
    for changed in ((step = 6,), (rng = [1, 3],), (conv_run = 4,))
        @test _signal_resume_state("pt_emcee", a) != _signal_resume_state("pt_emcee", merge(a, changed))
    end
    metric = Nereus.AdvancedHMC.DiagEuclideanMetric([1.0, 2.0])
    metric._temp .= 3.0
    scratch = deepcopy(metric)
    scratch._temp .= 9.0
    @test _signal_without_timing(metric) == _signal_without_timing(scratch)
    mass = deepcopy(metric)
    mass.M⁻¹[1] += 0.25
    @test _signal_without_timing(metric) != _signal_without_timing(mass)
    root_mass = deepcopy(metric)
    root_mass.sqrtM⁻¹[1] += 0.25
    @test _signal_without_timing(metric) != _signal_without_timing(root_mass)

    ws = (transit_Ps = [1.0], stab_sma = [2.0], rwm_sigmas = [3.0],
          rwm_attempts = [4], rwm_accepts = [2], rv_vel_cache = [5.0;;])
    chain = (step = 8, rng = [1, 2], n_evals = 9, ws = ws)
    state(c) = _signal_resume_state("rjmcmc", (; chains = [c]))
    scratch_ws = merge(ws, (transit_Ps = [9.0], stab_sma = [8.0]))
    @test state(chain) == state(merge(chain, (; ws = scratch_ws)))
    for change in ((rwm_sigmas = [4.0],), (rwm_attempts = [5],),
                   (rwm_accepts = [3],), (rv_vel_cache = [6.0;;],))
        @test state(chain) != state(merge(chain, (; ws = merge(ws, change))))
    end
    for change in ((step = 9,), (rng = [1, 3],), (n_evals = 10,))
        @test state(chain) != state(merge(chain, change))
    end

    mktempdir() do dir
        a, b = joinpath(dir, "a"), joinpath(dir, "b")
        write(a, zeros(UInt8, 16)); write(b, zeros(UInt8, 24))
        descriptor(p) = (; storage = :ptmem_matrix_v1, path = p, nrows = 2, ncols = 1)
        @test _signal_without_timing(descriptor(a)) == _signal_without_timing(descriptor(b))
        write(b, ones(UInt8, 24))
        @test _signal_without_timing(descriptor(a)) != _signal_without_timing(descriptor(b))
    end

end

@testset "signal checkpoints" begin
    if Sys.isunix()
        engines = ("pt_emcee", "transdim_pt_emcee", "pt_whitening", "ensemble",
                   "ess", "nuts", "pt_hmc", "moms", "rjmcmc", "pt")
        selected = split(get(ENV, "NEREUS_SIGNAL_ENGINES", join(engines, ',')), ',')
        @assert all(in(engines), selected) "unknown NEREUS_SIGNAL_ENGINES entry"
        engines = filter(in(selected), engines)
        for engine in engines
            @testset "$engine" begin
                mktempdir() do dir
                    # More chains than a single task, including shared-file
                    # (NUTS/RJ) and per-chain-file (ensemble/ESS/MoMS) writers.
                    nc = engine in ("ensemble", "nuts", "moms", "rjmcmc") ? 2 : 1
                    full_path = joinpath(dir, "full.jls")
                    expected = _signal_draws(_signal_run(engine, full_path; n_chains = nc))
                    full_state = _signal_checkpoint_hashes(engine, full_path, nc)
                    cases = [(Base.SIGTERM, 5, false),
                             (Base.SIGINT, engine == "pt_hmc" ? 10 : 70, false)]
                    if engine in ("ensemble", "moms", "rjmcmc")
                        # Chain 1 has reserved warmup's re-cut at 60 while
                        # chain 2 is still completing 59. A stop must keep
                        # both in the pooled re-cut, then save both at 60.
                        push!(cases, (Base.SIGTERM, 59, true))
                    end
                    for (sig, at, skew) in cases
                        # PT has 126 iterations; SIGINT lands inside a round.
                        path = joinpath(dir, "state$(sig)_$(at).jls")
                        ready = path * ".ready"
                        script = path * ".jl"
                        hook = if skew
                            """
                            Nereus._CHECKPOINT_STEP_HOOK[] = (step, chain, group) -> begin
                                if chain == 2 && step == 59
                                    while lock(() -> group.next[1] < 60, group.lock)
                                        sleep(0.001)
                                    end
                                    write($(repr(ready)), string(step))
                                    while !Nereus._checkpoint_signal_pending()
                                        sleep(0.001)
                                    end
                                end
                            end
                            """
                        else
                            """
                            Nereus._CHECKPOINT_STEP_HOOK[] = step -> begin
                                if step >= $at && !Nereus._checkpoint_signal_pending()
                                    write($(repr(ready)), string(step))
                                    while !Nereus._checkpoint_signal_pending()
                                        sleep(0.001)
                                    end
                                end
                            end
                            """
                        end
                        write(script, """
                            include($(repr(joinpath(@__DIR__, "fixtures", "signal_checkpoint.jl"))))
                            $hook
                            _signal_run($(repr(engine)), $(repr(path)); n_chains = $nc)
                            """)
                        p, log = _signal_child(script, dir)
                        try
                            @test _signal_wait(p, () -> isfile(ready))
                            if isfile(ready) && !process_exited(p)
                                kill(p, sig)
                                @test timedwait(() -> process_exited(p), 10; pollint = 0.01) == :ok
                            end
                            if process_exited(p)
                                wait(p)
                                @test (p.exitcode, p.termsignal) == (128 + sig, 0)
                                @test occursin(r"STOPPED_BY_SIGNAL checkpoint written at step \d+", read(log, String))
                                if skew
                                    @test count("checkpoint written at step 60", read(log, String)) == 2
                                end
                                if engine == "pt_emcee"
                                    lines = JSON3.read.(readlines(path * ".jsonl"))
                                    @test any(x -> x.final && x.step == parse(Int, read(ready, String)), lines)
                                end
                                actual = _signal_draws(_signal_run(engine, path; resume = true, n_chains = nc))
                                @test isequal(actual, expected)
                                @test _signal_checkpoint_hashes(engine, path, nc) == full_state
                            end
                        finally
                            if !process_exited(p)
                                kill(p, Base.SIGKILL)  # only the child this test started
                                wait(p)
                            end
                        end
                    end
                end
            end
        end
    end
end

@testset "interrupted checkpoint publication" begin
    if Sys.isunix()
        mktempdir() do dir
            path = joinpath(dir, "state.jls")
            Nereus.write_checkpoint(path, "test", (;), (; step = 3))
            previous = read(path)
            ready = joinpath(dir, "serializing")
            script = joinpath(dir, "writer.jl")
            write(script, """
                using Nereus, Serialization
                struct SlowCheckpointPayload end
                function Serialization.serialize(s::Serialization.AbstractSerializer, ::SlowCheckpointPayload)
                    write(s.io, UInt8[1, 2, 3])
                    write($(repr(ready)), "ready")
                    while true
                        sleep(0.01)
                    end
                end
                Nereus.write_checkpoint($(repr(path)), "test", (;), (; step = 4, payload = SlowCheckpointPayload()))
                """)
            p, _ = _signal_child(script, dir)
            try
                @test _signal_wait(p, () -> isfile(ready))
                @test read(path) == previous
            finally
                process_exited(p) || kill(p, Base.SIGKILL)
                wait(p)
            end
            @test read(path) == previous
            @test Nereus.read_checkpoint(path, "test", (;)).step == 3
        end
    end
end

@testset "checkpoint writer failure keeps previous state" begin
    mktempdir() do dir
        path = joinpath(dir, "state.jls")
        Nereus.write_checkpoint(path, "test", (;), (; step = 1))
        previous = read(path)
        @test_throws ErrorException Nereus.write_checkpoint(path, "test", (;),
            (; step = 2, payload = _SignalSerializationFailure()))
        @test read(path) == previous
        @test readdir(dir) == ["state.jls"]
        # POSIX rename refuses a directory destination, without removing it.
        if Sys.isunix()
            dest = joinpath(dir, "directory")
            mkdir(dest)
            marker = joinpath(dest, "keep")
            write(marker, "original")
            @test_throws SystemError Nereus.write_checkpoint(dest, "test", (;), (; step = 2))
            @test read(marker, String) == "original"
            @test sort(readdir(dir)) == ["directory", "state.jls"]
        end
    end
end

@testset "signal scope restores caller state" begin
    if Sys.isunix()
        actions() = map((Base.SIGTERM, Base.SIGINT)) do sig
            buf = zeros(UInt64, 32)
            @test ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), sig, C_NULL, buf) == 0
            # Linux's sigset_t has padding the kernel does not write. Compare
            # handler, effective mask, flags and active restorer, not padding.
            _signal_action_fields(buf)
        end
        mask() = begin
            buf = zeros(UInt64, 16)
            @test ccall(:pthread_sigmask, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                        Sys.islinux() ? 2 : 3, C_NULL, buf) == 0
            buf[1]
        end
        previous = actions()
        previous_mask = mask()
        sticky = current_task().sticky
        @test Nereus._checkpoint_signal_begin(nothing) === nothing
        scope = Nereus._checkpoint_signal_begin("unused.jls")
        try
            @test !Nereus._checkpoint_signal_pending()
            # A process-directed SIGINT reaches the libc handler, never Julia.
            @test ccall(:kill, Cint, (Cint, Cint), getpid(), Base.SIGINT) == 0
            t0 = time()
            while !Nereus._checkpoint_signal_pending() && time() - t0 < 10
                sleep(0.01)
            end
            @test Nereus._CHECKPOINT_SIGNAL[] == Base.SIGINT
        finally
            Nereus._checkpoint_signal_end(scope)
        end
        @test actions() == previous
        @test mask() == previous_mask
        @test current_task().sticky == sticky
        @test !Nereus._checkpoint_signal_pending()
    end
end

# Signals that land while the GC stops the world must not run Julia code in
# signal context: a Julia handler deadlocked or died by SIGSEGV here.
@testset "signal storm during allocation-heavy sampling" begin
    mktempdir() do dir
        done = joinpath(dir, "done")
        script = joinpath(dir, "storm.jl")
        write(script, """
            using Nereus
            scope = Nereus._checkpoint_signal_begin("unused.jls")
            write($(repr(joinpath(dir, "ready"))), "1")
            t0 = time()
            work() = (s = 0.0; while time() - t0 < 6
                v = [rand(100) for _ in 1:200]; s += sum(sum, v); end; s)
            ts = [Threads.@spawn work() for _ in 1:Threads.nthreads()]
            work(); foreach(wait, ts)
            println("PENDING ", Nereus._checkpoint_signal_pending(), " ", Nereus._CHECKPOINT_SIGNAL[])
            write($(repr(done)), "1")
            sleep(0.5)
            Nereus._checkpoint_signal_end(scope)
            """)
        p, log = _signal_child(script, dir)
        try
            @test _signal_wait(p, () -> isfile(joinpath(dir, "ready")))
            n = 0
            t0 = time()
            while !isfile(done) && !process_exited(p) && time() - t0 < 120
                kill(p, Base.SIGINT)
                n += 1
                sleep(0.0005)
            end
            @test n > 100
            @test timedwait(() -> process_exited(p), 30; pollint = 0.01) == :ok
            if process_exited(p)
                wait(p)
                @test (p.exitcode, p.termsignal) == (0, 0)
                @test occursin("PENDING true $(Int(Base.SIGINT))", read(log, String))
            end
        finally
            process_exited(p) || kill(p, Base.SIGKILL)
        end
    end
end
