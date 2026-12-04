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
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=2 $mode $script`
    io = open(log, "w")
    p = run(pipeline(cmd; stdout = io, stderr = io); wait = false)
    close(io)
    return p, log
end

function _signal_wait(p, predicate; seconds = 180)
    timedwait(() -> predicate() || process_exited(p), seconds; pollint = 0.01)
    return predicate()
end

@testset "signal checkpoints" begin
    if Sys.isunix()
        engines = ("pt_emcee", "transdim_pt_emcee", "pt_whitening", "ensemble",
                   "ess", "nuts", "pt_hmc", "moms", "rjmcmc", "pt")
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
                                @test p.exitcode == 128 + sig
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
            # handler, effective mask, flags and restorer, not padding bytes.
            Sys.islinux() ? (buf[1], buf[2], reinterpret(UInt32, buf)[35], buf[19]) :
                            (buf[1], buf[2])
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
            Nereus._checkpoint_signal_handler(Cint(0))
            @test (@allocated Nereus._checkpoint_signal_handler(Cint(0))) == 0
        finally
            Nereus._checkpoint_signal_end(scope)
        end
        @test actions() == previous
        @test mask() == previous_mask
        @test current_task().sticky == sticky
        @test !Nereus._checkpoint_signal_pending()
    end
end
