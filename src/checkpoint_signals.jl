# Signal callbacks only publish an integer. Checkpoint IO, logging, task joins
# and exit all happen in ordinary Julia code at a complete sampler boundary.
const _CHECKPOINT_SIGNAL = Threads.Atomic{Cint}(0)
const _CHECKPOINT_SIGNAL_LOCK = ReentrantLock()
const _CHECKPOINT_SIGNAL_USERS = Ref(0)
const _CHECKPOINT_SIGNAL_HANDLER = Ref{Ptr{Cvoid}}(C_NULL)
const _CHECKPOINT_STEP_HOOK = Ref{Union{Nothing,Function}}(nothing)

function _checkpoint_signal_handler(sig::Cint)::Cvoid
    Threads.atomic_cas!(_CHECKPOINT_SIGNAL, Cint(0), sig)
    return nothing
end

struct _CheckpointSignalStop <: Exception
    signal::Cint
end

# Opaque, aligned storage: struct sigaction is 152 bytes on 64-bit glibc and
# 16 bytes on Darwin; sigset_t is at most 128 bytes on these platforms. Keeping
# the complete action preserves Julia's flags/mask, not just sa_handler.
const _CHECKPOINT_OLD_ACTIONS = [zeros(UInt64, 32), zeros(UInt64, 32)]

function _checkpoint_signal_begin(checkpoint)
    (checkpoint === nothing || !Sys.isunix()) && return nothing
    task = current_task()
    sticky = task.sticky
    # pthread signal masks belong to OS threads. Keep this scope on its owner
    # even while waiting for parallel chains, then restore the caller's policy.
    task.sticky = true
    mask = zeros(UInt64, 16)
    oldmask = similar(mask)
    unblock = Sys.islinux() ? 1 : 2
    lock(_CHECKPOINT_SIGNAL_LOCK) do
        saved_actions = false
        try
            if _CHECKPOINT_SIGNAL_USERS[] == 0
                _CHECKPOINT_SIGNAL[] = 0
                # Compile/warm the callback before a signal can enter it.
                _checkpoint_signal_handler(Cint(0))
                handler = @cfunction(_checkpoint_signal_handler, Cvoid, (Cint,))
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
            end
            # Julia normally blocks these signals for its sigwait thread.
            # A native handler also needs an unblocked Julia thread (Linux).
            ccall(:sigemptyset, Cint, (Ptr{Cvoid},), mask)
            for sig in (Base.SIGTERM, Base.SIGINT)
                ccall(:sigaddset, Cint, (Ptr{Cvoid}, Cint), mask, sig)
            end
            rc = ccall(:pthread_sigmask, Cint,
                (Cint, Ptr{Cvoid}, Ptr{Cvoid}), unblock, mask, oldmask)
            rc == 0 || error("pthread_sigmask failed with error $rc")
            _CHECKPOINT_SIGNAL_USERS[] += 1
        catch
            if saved_actions
                _checkpoint_restore_actions!()
            end
            task.sticky = sticky
            rethrow()
        end
    end
    return (; oldmask, sticky, task)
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
        # Block again BEFORE restoring Julia's handlers.
        ccall(:pthread_sigmask, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
              Sys.islinux() ? 2 : 3, scope.oldmask, C_NULL)
        _CHECKPOINT_SIGNAL_USERS[] -= 1
        if _CHECKPOINT_SIGNAL_USERS[] == 0
            _checkpoint_restore_actions!()
            _CHECKPOINT_SIGNAL[] = 0
        end
    end
    scope.task.sticky = scope.sticky
    return nothing
end

_checkpoint_signal_pending() = _CHECKPOINT_SIGNAL[] != 0

# Chains that share adaptive circular charts must not leave a re-cut while
# another participant is still approaching it. Reserve each chain's next
# iteration under one lock; the first signal observer chooses the furthest
# reserved iteration as the common stop. Nobody reserves past that target.
# This leaves the normal pooled re-cuts and their RNG consumption unchanged.
mutable struct _CheckpointStopGroup
    lock::ReentrantLock
    next::Vector{Int}
    limit::Int
    target::Int
end
_CheckpointStopGroup(steps, limit::Int) =
    _CheckpointStopGroup(ReentrantLock(), Int[min(st + 1, limit) for st in steps], limit, 0)

_checkpoint_signal_at_boundary(::Nothing, chain, step) = _checkpoint_signal_pending()
function _checkpoint_signal_at_boundary(group::_CheckpointStopGroup, chain, step)
    lock(group.lock) do
        stop = false
        if _checkpoint_signal_pending()
            group.target == 0 && (group.target = maximum(group.next))
            stop = step >= group.target
        end
        stop || (group.next[chain] = min(step + 1, group.limit))
        return stop
    end
end

function _checkpoint_stop_requested(checkpoint, step, group = nothing, chain = 1)
    checkpoint === nothing && return false
    hook = _CHECKPOINT_STEP_HOOK[]
    if hook !== nothing
        applicable(hook, step, chain, group) ? hook(step, chain, group) : hook(step)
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
