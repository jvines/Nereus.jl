using Test, Nereus, Serialization, Random
@isdefined(_signal_run) || include(joinpath(@__DIR__, "fixtures", "signal_checkpoint.jl"))

_signal_lifecycle_group(group) =
    get(ENV, "NEREUS_SIGNAL_LIFECYCLE_GROUP", "all") in ("all", group)

function _signal_lifecycle_child(script, dir; handle_signals = !Sys.isapple())
    log = joinpath(dir, "child.log")
    project = dirname(@__DIR__)
    mode = handle_signals ? "yes" : "no"
    cache_args = _signal_cache_args()
    cmd = `$(Base.julia_cmd()) $cache_args --startup-file=no --project=$project --threads=2 --handle-signals=$mode $script`
    io = open(log, "w")
    p = try
        run(pipeline(cmd; stdout = io, stderr = io); wait = false)
    finally
        close(io)
    end
    return p, log
end

function _signal_lifecycle_wait(p, predicate; seconds = _SIGNAL_STARTUP_TIMEOUT)
    timedwait(() -> predicate() || process_exited(p), seconds; pollint = 0.01)
    return predicate()
end

# The child's exit code, and when it is not the checkpoint stop's, how the
# child ended: a process killed by a signal reports exit code 0 and the signal
# separately, and an empty log means it never reached Julia's own reporting.
function _signal_child_exit(p, log)
    p.termsignal == 0 && p.exitcode >= 128 && return p.exitcode
    @warn "signal child did not stop at a checkpoint" exitcode = p.exitcode termsignal = p.termsignal log = read(log, String)
    return p.exitcode
end

function _signal_lifecycle_cleanup(p)
    process_exited(p) || kill(p, Base.SIGKILL)
    wait(p) # only the subprocess created by this test
end

function _signal_lifecycle_actions()
    map((Base.SIGTERM, Base.SIGINT)) do sig
        buf = zeros(UInt64, 32)
        @test ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                    sig, C_NULL, buf) == 0
        _signal_action_fields(buf)
    end
end

function _signal_lifecycle_mask()
    buf = zeros(UInt64, 16)
    @test ccall(:pthread_sigmask, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                Sys.islinux() ? 2 : 3, C_NULL, buf) == 0
    return buf[1]
end

@testset "one checkpoint signal owner" begin
    if Sys.isunix() && _signal_lifecycle_group("ownership")
        if Sys.islinux()
            action = zeros(UInt64, 32)
            action[19] = 0x1234
            @test _signal_action_fields(action)[4] === nothing
            reinterpret(UInt32, action)[35] = 0x04000000 # SA_RESTORER
            @test _signal_action_fields(action)[4] == 0x1234
        end
        previous_actions = _signal_lifecycle_actions()
        previous_mask = _signal_lifecycle_mask()
        previous_sticky = current_task().sticky
        owner = Nereus._checkpoint_signal_begin("owner.jls")
        try
            owner_actions = _signal_lifecycle_actions()
            owner_mask = _signal_lifecycle_mask()
            owner_users = Nereus._CHECKPOINT_SIGNAL_USERS[]
            # A second scope cannot promise a checkpoint before the first
            # owner exits the process. Refuse it before changing dispositions,
            # masks or ownership, even when both scopes run on one OS thread.
            second = nothing
            err = try
                second = Nereus._checkpoint_signal_begin("other.jls")
                nothing
            catch e
                e
            end
            try
                @test err isa ArgumentError
                @test err isa ArgumentError && occursin("already", sprint(showerror, err))
                @test _signal_lifecycle_actions() == owner_actions
                @test _signal_lifecycle_mask() == owner_mask
                @test Nereus._CHECKPOINT_SIGNAL_USERS[] == owner_users
                @test !Nereus._checkpoint_signal_pending()
            finally
                # The old implementation grants this scope; release it so a
                # failing regression cannot poison the rest of the suite.
                second === nothing || Nereus._checkpoint_signal_end(second)
            end
            contender = Threads.@spawn begin
                before = _signal_lifecycle_mask()
                sticky = current_task().sticky
                granted = nothing
                rejected = try
                    granted = Nereus._checkpoint_signal_begin("worker.jls")
                    nothing
                catch e
                    e
                end
                try
                    @test rejected isa ArgumentError
                    @test _signal_lifecycle_mask() == before
                    @test current_task().sticky == sticky
                    @test Nereus._CHECKPOINT_SIGNAL_USERS[] == owner_users
                finally
                    granted === nothing || Nereus._checkpoint_signal_end(granted)
                end
            end
            fetch(contender)
            @test _signal_lifecycle_actions() == owner_actions
            @test _signal_lifecycle_mask() == owner_mask
        finally
            Nereus._checkpoint_signal_end(owner)
        end
        @test _signal_lifecycle_actions() == previous_actions
        @test _signal_lifecycle_mask() == previous_mask
        @test current_task().sticky == previous_sticky
        @test Nereus._CHECKPOINT_SIGNAL_USERS[] == 0
        worker = Threads.@spawn begin
            current_task().sticky = true
            before_mask = _signal_lifecycle_mask()
            before_sticky = current_task().sticky
            on_main = Threads.threadid() == 1
            scope = Nereus._checkpoint_signal_begin("worker_owner.jls")
            try
                @test on_main || !Sys.islinux() || _signal_lifecycle_mask() == before_mask
            finally
                Nereus._checkpoint_signal_end(scope)
            end
            @test _signal_lifecycle_mask() == before_mask
            @test current_task().sticky == before_sticky
        end
        fetch(worker)
        @test _signal_lifecycle_actions() == previous_actions
        @test _signal_lifecycle_mask() == previous_mask
        @test Nereus._CHECKPOINT_SIGNAL_USERS[] == 0
        @testset "finished peers do not extend a live chain's stop" begin
            previous_signal = Nereus._CHECKPOINT_SIGNAL[]
            try
                # A resumed peer has already completed every iteration.
                group = Nereus._CheckpointStopGroup([120, 5], 120)
                @test group.next == [0, 6]
                Nereus._CHECKPOINT_SIGNAL[] = Cint(Base.SIGTERM)
                @test !Nereus._checkpoint_signal_at_boundary(group, 2, 5)
                @test group.target == 6
                @test Nereus._checkpoint_signal_at_boundary(group, 2, 6)

                # A running peer finishes before the straggler sees a signal.
                Nereus._CHECKPOINT_SIGNAL[] = 0
                group = Nereus._CheckpointStopGroup([119, 4], 120)
                @test !Nereus._checkpoint_signal_at_boundary(group, 1, 120)
                @test group.next == [0, 5]
                @test !Nereus._checkpoint_signal_at_boundary(group, 1, 120)
                @test group.next[1] == 0
                Nereus._CHECKPOINT_SIGNAL[] = Cint(Base.SIGTERM)
                @test Nereus._checkpoint_signal_at_boundary(group, 2, 5)
                @test group.target == 5

                # No reservation remains when the final peer finishes.
                group = Nereus._CheckpointStopGroup([120, 120], 120)
                @test Nereus._checkpoint_signal_at_boundary(group, 2, 120)
                @test group.target == 120
                @test group.next == [0, 0]
            finally
                Nereus._CHECKPOINT_SIGNAL[] = previous_signal
            end
        end
    end
end

@testset "checkpoint signal delivery through native entry points" begin
    if Sys.isunix() && _signal_lifecycle_group("native")
        fixture = joinpath(@__DIR__, "fixtures", "signal_checkpoint.jl")
        mktempdir() do dir
            full = joinpath(dir, "reference", "state.jls")
            expected = _signal_draws(_signal_run("ensemble", full))
            expected_state = _signal_checkpoint_hashes("ensemble", full, 1)
            job_full = joinpath(dir, "job_reference", "state.jls")
            @test _signal_job(job_full)["status"] == "ok"
            job_state = _signal_checkpoint_hashes("ensemble", job_full, 1)
            # The Linux daemon uses default Julia startup and runs requests in
            # @async. macOS retains the documented --handle-signals=no startup
            # because its kqueue listener observes signals independently. The
            # worker case pins execution away from thread 1; the legacy embedded
            # case preserves its explicit no-handler startup.
            for entry in ("worker", "daemon", "run_job", "embedded_options")
                for sig in (Base.SIGTERM, Base.SIGINT)
                    @testset "$entry signal $sig" begin
                        case_dir = joinpath(dir, "$(entry)_$(sig)")
                        mkpath(case_dir)
                        path = joinpath(case_dir, "state.jls")
                        ready = path * ".ready"
                        script = path * ".jl"
                        run_code = if entry == "worker"
                            """
                            task = Task(() -> _signal_run("ensemble", $(repr(path))))
                            task.sticky = true
                            @assert ccall(:jl_set_task_tid, Cint, (Any, Cint), task, 1) == 1
                            schedule(task)
                            fetch(task)
                            """
                        elseif entry == "daemon"
                            "fetch(@async _signal_run(\"ensemble\", $(repr(path))))"
                        elseif entry == "run_job"
                            "_signal_job($(repr(path)))"
                        else
                            """
                            ENV["PYTHON_JULIACALL_HANDLE_SIGNALS"] = "no"
                            _signal_run("ensemble", $(repr(path)))
                            """
                        end
                        write(script, """
                            include($(repr(fixture)))
                            Nereus._CHECKPOINT_STEP_HOOK[] = step -> begin
                                if step == 5 && !Nereus._checkpoint_signal_pending()
                                    write($(repr(ready)), string(Threads.threadid()))
                                    while !Nereus._checkpoint_signal_pending()
                                        sleep(0.001)
                                    end
                                end
                            end
                            $run_code
                            """)
                        p, log = _signal_lifecycle_child(script, case_dir;
                            handle_signals = !Sys.isapple() && entry != "embedded_options")
                        try
                            @test _signal_lifecycle_wait(p, () -> isfile(ready))
                            if isfile(ready) && !process_exited(p)
                                entry == "worker" && @test parse(Int, read(ready, String)) == 2
                                kill(p, sig)
                                @test timedwait(() -> process_exited(p), 10; pollint = 0.01) == :ok
                            end
                            if process_exited(p)
                                wait(p)
                                @test _signal_child_exit(p, log) == 128 + sig
                                @test occursin("STOPPED_BY_SIGNAL checkpoint written at step 5",
                                               read(log, String))
                                @test isfile(path)
                                if isfile(path)
                                    @test open(deserialize, path).state.step == 5
                                    if entry == "run_job"
                                        @test _signal_job(path; resume = true)["status"] == "ok"
                                        @test _signal_checkpoint_hashes("ensemble", path, 1) == job_state
                                    else
                                        actual = _signal_draws(_signal_run("ensemble", path; resume = true))
                                        @test isequal(actual, expected)
                                        @test _signal_checkpoint_hashes("ensemble", path, 1) == expected_state
                                    end
                                end
                            end
                        finally
                            _signal_lifecycle_cleanup(p)
                        end
                    end
                end
            end
        end
    end
end

@testset "NUTS signal while another chain waits at a re-cut" begin
    if Sys.isunix() && _signal_lifecycle_group("nuts_recut")
        mktempdir() do dir
            full = joinpath(dir, "reference.jls")
            expected = _signal_draws(_signal_run("nuts", full; n_chains = 2, n_warmup = 200))
            expected_state = _signal_checkpoint_hashes("nuts", full, 2)
            path = joinpath(dir, "state.jls")
            ready = path * ".ready"
            script = path * ".jl"
            write(script, """
                include($(repr(joinpath(@__DIR__, "fixtures", "signal_checkpoint.jl"))))
                Nereus._CHECKPOINT_STEP_HOOK[] = (step, chain, cs) -> begin
                    if chain == 1 && cs !== nothing && step == first(cs.marks) - 1
                        # Chain 2 is already waiting for chain 1 at the re-cut.
                        while !lock(() -> !isempty(cs.rc.rv.payloads), cs.rc.rv.cond)
                            sleep(0.001)
                        end
                        write($(repr(ready)), string(step))
                        while !Nereus._checkpoint_signal_pending()
                            sleep(0.001)
                        end
                    end
                end
                _signal_run("nuts", $(repr(path)); n_chains = 2, n_warmup = 200)
                """)
            p, log = _signal_lifecycle_child(script, dir)
            try
                @test _signal_lifecycle_wait(p, () -> isfile(ready))
                if isfile(ready) && !process_exited(p)
                    kill(p, Base.SIGTERM)
                    @test timedwait(() -> process_exited(p), 10; pollint = 0.01) == :ok
                end
                if process_exited(p)
                    wait(p)
                    @test _signal_child_exit(p, log) == 143
                    @test occursin("STOPPED_BY_SIGNAL checkpoint written", read(log, String))
                    @test isfile(path)
                    if isfile(path) && isfile(ready)
                        before = parse(Int, read(ready, String))
                        snaps = open(deserialize, path).state.chains
                        @test [s.step for s in snaps] == [before, before + 1]
                        @test all(s -> s.circ.recut_at == 0, snaps)
                        actual = _signal_draws(_signal_run("nuts", path; resume = true,
                                                           n_chains = 2, n_warmup = 200))
                        @test isequal(actual, expected)
                        @test _signal_checkpoint_hashes("nuts", path, 2) == expected_state
                    end
                end
            finally
                _signal_lifecycle_cleanup(p)
            end
        end
    end
end

@testset "PT-HMC checkpoints partial warmup" begin
    if Sys.isunix() && _signal_lifecycle_group("warmup")
        mktempdir() do dir
            full = joinpath(dir, "reference.jls")
            expected = _signal_draws(_signal_run("pt_hmc", full))
            expected_state = _signal_checkpoint_hashes("pt_hmc", full, 1)
            for (sig, finished_peer) in ((Base.SIGTERM, false), (Base.SIGINT, false),
                                         (Base.SIGTERM, true))
                @testset "signal $sig finished_peer=$finished_peer" begin
                    case_dir = joinpath(dir, "warmup_$(sig)_$(finished_peer)")
                    mkpath(case_dir)
                    path = joinpath(case_dir, "state.jls")
                    ready = path * ".ready"
                    script = path * ".jl"
                    hook = if finished_peer
                        """
                        (step, chain, context, group) -> begin
                            # Every shared re-cut is before warmup step 60.
                            # Hold chain 2 at 90 until chain 1 has finished 120
                            # and its reservation has been retired under lock.
                            if context === :pt_hmc_warmup && chain == 2 && step == 90
                                while !lock(() -> group.next[1] == 0, group.lock)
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
                        (step, chain, context) -> begin
                            if context === :pt_hmc_warmup && step == 5 &&
                                    !Nereus._checkpoint_signal_pending()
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
                        Nereus._CHECKPOINT_STEP_HOOK[] = $hook
                        _signal_run("pt_hmc", $(repr(path)))
                        """)
                    p, log = _signal_lifecycle_child(script, case_dir)
                    try
                        @test _signal_lifecycle_wait(p, () -> isfile(ready))
                        if isfile(ready) && !process_exited(p)
                            kill(p, sig)
                            @test timedwait(() -> process_exited(p), 10; pollint = 0.01) == :ok
                        end
                        if process_exited(p)
                            wait(p)
                            @test _signal_child_exit(p, log) == 128 + sig
                            @test occursin("STOPPED_BY_SIGNAL checkpoint written", read(log, String))
                            @test isfile(path)
                            if isfile(path)
                                envelope = open(deserialize, path)
                                core = envelope.state.core
                                @test hasproperty(core, :warmup)
                                if hasproperty(core, :warmup)
                                    if finished_peer
                                        @test [s.step for s in core.warmup] == [120, 90]
                                    else
                                        @test all(s -> 0 < s.step < 120, core.warmup)
                                    end
                                    @test core.advancedhmc == string(pkgversion(Nereus.AdvancedHMC))
                                    if sig == Base.SIGTERM && !finished_peer
                                        bad = joinpath(case_dir, "other_version.jls")
                                        changed = merge(core, (; advancedhmc = "0.0.0"))
                                        Nereus.write_checkpoint(bad, "pt_hmc", envelope.fingerprint,
                                            merge(envelope.state, (; core = changed)))
                                        err = try
                                            _signal_run("pt_hmc", bad; resume = true)
                                            nothing
                                        catch e
                                            e
                                        end
                                        @test err isa ArgumentError
                                        @test err isa ArgumentError && occursin("AdvancedHMC", err.msg)
                                    end
                                    actual = _signal_draws(_signal_run("pt_hmc", path; resume = true))
                                    @test isequal(actual, expected)
                                    @test _signal_checkpoint_hashes("pt_hmc", path, 1) == expected_state
                                end
                            end
                        end
                    finally
                        _signal_lifecycle_cleanup(p)
                    end
                end
            end
        end
    end
end
