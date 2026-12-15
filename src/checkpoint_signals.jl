# Signal callbacks only publish an integer. Checkpoint IO, logging, task joins
# and exit all happen in ordinary Julia code at a complete sampler boundary.
const _CHECKPOINT_SIGNAL = Threads.Atomic{Cint}(0)
const _CHECKPOINT_SIGNAL_LOCK = ReentrantLock()
const _CHECKPOINT_SIGNAL_USERS = Ref(0)
const _CHECKPOINT_SIGNAL_HANDLER = Ref{Ptr{Cvoid}}(C_NULL)
const _CHECKPOINT_STEP_HOOK = Ref{Union{Nothing,Function}}(nothing)

# The OS handler is libc's own `sigignore`: on SIGTERM/SIGINT it sets that
# signal's disposition to SIG_IGN, nothing else. No Julia code runs in signal
# context: a Julia @cfunction entered there must pass a GC safepoint, and a
# signal landing while the GC stops the world left thread 1 waiting for the GC
# from inside the handler (deadlock) or killed the process by SIGSEGV with no
# output. Sampler boundaries read the dispositions back (two sigaction calls).
_checkpoint_signal_handler_ptr() = cglobal(:sigignore)

const _SIG_IGN = Ptr{Cvoid}(1)

function _checkpoint_signal_ignored(sig)
    act = zeros(UInt64, 32)
    ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), sig, C_NULL, act) == 0 ||
        return false
    # sa_handler is the first field of struct sigaction on glibc and Darwin.
    return reinterpret(Ptr{Cvoid}, act[1]) == _SIG_IGN
end

struct _CheckpointSignalStop <: Exception
    signal::Cint
end

# Opaque, aligned storage: struct sigaction is 152 bytes on 64-bit glibc and
# 16 bytes on Darwin; sigset_t is at most 128 bytes on these platforms. Keeping
# the complete action preserves Julia's flags/mask, not just sa_handler.
const _CHECKPOINT_OLD_ACTIONS = [zeros(UInt64, 32), zeros(UInt64, 32)]

# Linux delivers process-directed signals to the main OS thread when it is
# unblocked. Unblocking only a sampler's worker leaves Julia's sigwait listener
# able to consume SIGTERM first. Marshal the mask changes to thread 1 even when
# a watchdog or another task runs the sampler. Pin only this short helper task;
# the sampling task keeps its original scheduling policy.
function _checkpoint_signal_thread(f)
    Sys.islinux() || return f()
    if Threads.threadid() == 1
        caller = current_task()
        sticky = caller.sticky
        caller.sticky = true
        try
            return f()
        finally
            caller.sticky = sticky
        end
    end
    task = Task(f)
    task.sticky = true
    ccall(:jl_set_task_tid, Cint, (Any, Cint), task, 0) == 1 ||
        error("could not schedule checkpoint signal ownership on thread 1")
    schedule(task)
    return fetch(task)
end

function _checkpoint_signal_begin(checkpoint)
    (checkpoint === nothing || !Sys.isunix()) && return nothing
    task = current_task()
    sticky = task.sticky
    return lock(_CHECKPOINT_SIGNAL_LOCK) do
        # Exiting for one sampler cannot guarantee a checkpoint for another
        # independent sampler. Reject overlap before touching either thread's
        # mask, task policy, signal flag or process-wide dispositions.
        _CHECKPOINT_SIGNAL_USERS[] == 0 || throw(ArgumentError(
            "a checkpointing sampler already owns process signals; " *
            "run independent samplers in separate processes"))
        Sys.islinux() || (task.sticky = true)
        try
            oldmask = _checkpoint_signal_thread() do
                mask = zeros(UInt64, 16)
                oldmask = similar(mask)
                saved_actions = false
                try
                    _CHECKPOINT_SIGNAL[] = 0
                    handler = _checkpoint_signal_handler_ptr()
                    _CHECKPOINT_SIGNAL_HANDLER[] = handler
                    # Capture BOTH complete actions before changing either one.
                    for (i, sig) in enumerate((Base.SIGTERM, Base.SIGINT))
                        Base.systemerror("sigaction", ccall(:sigaction, Cint,
                            (Cint, Ptr{Cvoid}, Ptr{Cvoid}), sig, C_NULL,
                            _CHECKPOINT_OLD_ACTIONS[i]) != 0)
                    end
                    saved_actions = true
                    for sig in (Base.SIGTERM, Base.SIGINT)
                        previous = ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), sig, handler)
                        Base.systemerror("signal", previous == Ptr{Cvoid}(typemax(UInt)))
                    end
                    ccall(:sigemptyset, Cint, (Ptr{Cvoid},), mask)
                    for sig in (Base.SIGTERM, Base.SIGINT)
                        ccall(:sigaddset, Cint, (Ptr{Cvoid}, Cint), mask, sig)
                    end
                    rc = ccall(:pthread_sigmask, Cint,
                        (Cint, Ptr{Cvoid}, Ptr{Cvoid}), Sys.islinux() ? 1 : 2, mask, oldmask)
                    rc == 0 || error("pthread_sigmask failed with error $rc")
                    return oldmask
                catch
                    saved_actions && _checkpoint_restore_actions!()
                    rethrow()
                end
            end
            _CHECKPOINT_SIGNAL_USERS[] = 1
            return (; oldmask, sticky, task)
        catch
            task.sticky = sticky
            rethrow()
        end
    end
end

function _checkpoint_restore_actions!()
    for (i, sig) in enumerate((Base.SIGTERM, Base.SIGINT))
        ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
              sig, _CHECKPOINT_OLD_ACTIONS[i], C_NULL)
    end
    return nothing
end

function _checkpoint_signal_end(scope)
    scope === nothing && return nothing
    lock(_CHECKPOINT_SIGNAL_LOCK) do
        _checkpoint_signal_thread() do
            # Restore the same OS thread's mask before restoring Julia's
            # dispositions. A worker's own mask was never changed on Linux.
            rc = ccall(:pthread_sigmask, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                       Sys.islinux() ? 2 : 3, scope.oldmask, C_NULL)
            rc == 0 || error("pthread_sigmask failed with error $rc")
            _checkpoint_restore_actions!()
            _CHECKPOINT_SIGNAL[] = 0
        end
        _CHECKPOINT_SIGNAL_USERS[] = 0
    end
    scope.task.sticky = scope.sticky
    return nothing
end

# Only while Nereus owns the dispositions does SIG_IGN mean "a signal came":
# outside that window it may be the user's own choice.
function _checkpoint_signal_pending()
    _CHECKPOINT_SIGNAL[] != 0 && return true
    _CHECKPOINT_SIGNAL_USERS[] == 0 && return false
    for sig in (Base.SIGTERM, Base.SIGINT)
        if _checkpoint_signal_ignored(sig)
            Threads.atomic_cas!(_CHECKPOINT_SIGNAL, Cint(0), Cint(sig))
            return true
        end
    end
    return false
end

# Chains that share adaptive circular charts must not leave a re-cut while
# another participant is still approaching it. Reserve each chain's next
# iteration under one lock; the first signal observer chooses the furthest
# reserved iteration as the common stop. Zero marks a finished chain: it has
# passed every shared re-cut and must not extend a live chain's stop target.
# Nobody reserves past that target.
# This leaves the normal pooled re-cuts and their RNG consumption unchanged.
mutable struct _CheckpointStopGroup
    lock::ReentrantLock
    next::Vector{Int}
    limit::Int
    target::Int
end
_CheckpointStopGroup(steps, limit::Int) =
    _CheckpointStopGroup(ReentrantLock(), Int[st >= limit ? 0 : st + 1 for st in steps], limit, 0)

_checkpoint_signal_at_boundary(::Nothing, chain, step) = _checkpoint_signal_pending()
function _checkpoint_signal_at_boundary(group::_CheckpointStopGroup, chain, step)
    lock(group.lock) do
        step >= group.limit && (group.next[chain] = 0)
        stop = false
        if _checkpoint_signal_pending()
            if group.target == 0
                reserved = maximum(group.next)
                group.target = reserved == 0 ? step : reserved
            end
            stop = step >= group.target
        end
        !stop && step < group.limit && (group.next[chain] = step + 1)
        return stop
    end
end

function _checkpoint_stop_requested(checkpoint, step, group = nothing, chain = 1;
                                    hook_context = group)
    checkpoint === nothing && return false
    hook = _CHECKPOINT_STEP_HOOK[]
    if hook !== nothing
        applicable(hook, step, chain, hook_context) ? hook(step, chain, hook_context) : hook(step)
    end
    return _checkpoint_signal_at_boundary(group, chain, step)
end

# Called only after THIS step's normal checkpoint has been published. Do not
# reread the flag after an unforced write: a signal could arrive after the
# loop decided not to checkpoint, leaving no current checkpoint to announce.
function _checkpoint_stop!(stop::Bool, step, pb = nothing)
    stop || return nothing
    pb === nothing || finish!(pb)
    println(stderr, "STOPPED_BY_SIGNAL checkpoint written at step $step")
    flush(stdout)
    flush(stderr)
    throw(_CheckpointSignalStop(_CHECKPOINT_SIGNAL[]))
end

# Wait for every chain even when one stops first. Their finally blocks release
# circular-chart rendezvous, and every live chain gets to publish its own state
# before the sampler's outer scope converts the stop into a process exit.
function _checkpoint_fetch(tasks)
    for task in tasks
        try
            wait(task)
        catch err
            err isa TaskFailedException || rethrow()
        end
    end
    failures = Exception[]
    for task in tasks
        istaskfailed(task) || continue
        for (err, _) in Base.current_exceptions(task)
            push!(failures, err)
        end
    end
    # A genuine sampling/IO error takes precedence over a simultaneous stop.
    for err in failures
        err isa _CheckpointSignalStop || throw(err)
    end
    isempty(failures) || throw(first(failures))
    return map(fetch, tasks)
end

# Wrap the original function body without a closure or changing its signature:
# runner dispatch discovers supported keywords with Base.kwarg_decl.
macro checkpoint_signals(args...)
    def = args[end]
    path = length(args) == 1 ? :checkpoint : args[1]
    @assert def.head == Symbol("function")
    signature, body = def.args
    scope = gensym(:signal_scope)
    err = gensym(:signal_error)
    wrapped = quote
        $scope = _checkpoint_signal_begin($path)
        try
            $body
        catch $err
            if $err isa _CheckpointSignalStop
                flush(stdout)
                flush(stderr)
                exit(128 + Int($err.signal))
            end
            rethrow()
        finally
            _checkpoint_signal_end($scope)
        end
    end
    return esc(:(Base.@__doc__ $(Expr(Symbol("function"), signature, wrapped))))
end
