"""One attempted planet move. `k_after` is the proposed count, even if rejected."""
struct TransDimMove
    step::Int
    temperature::Int
    walker::Int
    beta::Float64
    burnin::Bool
    move::Symbol
    k_before::Int
    k_after::Int
    acceptance::Float64
    accepted::Bool
    selection_probability::Float64
end

function _transdim_move(step,t,w,beta,burnin,birth,k,K,logalpha,accepted)
    pb,pd=_birth_death_probs(k,K)
    a=isnan(logalpha) ? 0. : exp(min(0.,logalpha))
    return TransDimMove(step,t,w,beta,burnin,birth ? :birth : :death,
        k,k+(birth ? 1 : -1),a,accepted,birth ? pb : pd)
end

const _TRANSDIM_MOVE_HEADER = "step,temperature,walker,beta,burnin,move,k_before,k_after,acceptance,accepted,selection_probability"

_write_transdim_move(io,m) = println(io,join((m.step,m.temperature,m.walker,m.beta,
    m.burnin,m.move,m.k_before,m.k_after,m.acceptance,m.accepted,m.selection_probability),','))

function _parse_transdim_move(line)
    r = split(line,',')
    length(r)==11 || throw(ArgumentError("incomplete transdim move CSV row"))
    return TransDimMove(parse(Int,r[1]),parse(Int,r[2]),parse(Int,r[3]),parse(Float64,r[4]),
        parse(Bool,r[5]),Symbol(r[6]),parse(Int,r[7]),parse(Int,r[8]),parse(Float64,r[9]),
        parse(Bool,r[10]),parse(Float64,r[11]))
end

_move_burnin(m,b) = TransDimMove(m.step,m.temperature,m.walker,m.beta,
    m.burnin || m.step<=b,m.move,m.k_before,m.k_after,m.acceptance,m.accepted,m.selection_probability)

"""A streaming, file-backed snapshot of a run's moves; `collect` explicitly loads it."""
struct TransDimMoveLog <: AbstractVector{TransDimMove}
    path::String
    nrows::Int
    burnin_end::Int
    max_buffer_rows::Int
end
Base.size(log::TransDimMoveLog) = (log.nrows,)
Base.IndexStyle(::Type{TransDimMoveLog}) = IndexLinear()
const _TRANSDIM_READ_BLOCK_ROWS = 256

# Close each input block before yielding. Early `any`, `break`, predicate
# failures and unequal comparisons must not leave a descriptor waiting for GC.
function _read_transdim_move_block!(log,rows,nread,offset)
    empty!(rows)
    open(log.path,"r") do io
        if offset==0
            readline(io)==_TRANSDIM_MOVE_HEADER || error("unrecognized transdim move CSV columns")
        else
            seek(io,offset)
        end
        for _ in 1:min(_TRANSDIM_READ_BLOCK_ROWS,log.nrows-nread)
            push!(rows,_move_burnin(_parse_transdim_move(readline(io)),log.burnin_end))
        end
        offset = position(io)
    end
    return rows,1,nread+length(rows),offset
end
function Base.iterate(log::TransDimMoveLog)
    isempty(log) && return nothing
    return iterate(log,_read_transdim_move_block!(log,TransDimMove[],0,0))
end
function Base.iterate(log::TransDimMoveLog,state)
    rows,i,nread,offset = state
    if i>length(rows)
        nread==log.nrows && return nothing
        rows,i,nread,offset = _read_transdim_move_block!(log,rows,nread,offset)
    end
    return rows[i],(rows,i+1,nread,offset)
end
function Base.getindex(log::TransDimMoveLog,i::Int)
    checkbounds(log,i)
    open(log.path,"r") do io
        readline(io)
        for _ in 1:(i-1)
            readline(io)
        end
        return _move_burnin(_parse_transdim_move(readline(io)),log.burnin_end)
    end
end
# Generic array filter/equality index repeatedly; sequential iteration keeps
# disk-backed histories linear in time and avoids an all-history allocation.
Base.filter(f,log::TransDimMoveLog) = [m for m in log if f(m)]
Base.collect(log::TransDimMoveLog) = [m for m in log]
Base.copy(log::TransDimMoveLog) = collect(log)
Base.map(f,log::TransDimMoveLog) = [f(m) for m in log]
Base.mapreduce(f,op,log::TransDimMoveLog;kw...) = mapreduce(f,op,(m for m in log);kw...)
Base.:(==)(a::TransDimMoveLog,b::TransDimMoveLog) =
    length(a)==length(b) && all(x==y for (x,y) in zip(a,b))

mutable struct _TransDimMoveWriter
    mode::Symbol
    path::Union{Nothing,String}
    nrows::Int
    bytes::Int
    max_buffer_rows::Int
end
_log_transdim_move(mode,beta) = mode===:all || (mode===:cold && beta==1.)

function _transdim_move_writer(mode,checkpoint,ck)
    mode = Symbol(mode)
    mode in (:cold,:all,:none) || throw(ArgumentError("move_log must be cold, all or none"))
    mode===:none && return _TransDimMoveWriter(mode,nothing,0,0,0)
    path = checkpoint===nothing ? tempname(;cleanup=true) : abspath(checkpoint * ".moves.csv")
    mkpath(dirname(path))
    saved = ck===nothing || !hasproperty(ck,:move_log) ? nothing : ck.move_log
    if saved!==nothing
        saved.mode==mode || throw(ArgumentError(
            "resume needs move_log=$(saved.mode), or none to recover chains without the log"))
        isfile(path) && filesize(path)>=saved.bytes || throw(ArgumentError(
            "move log $path is missing or shorter than its checkpoint; use move_log=none to recover chains"))
        # The byte boundary was recorded only AFTER a complete block closed.
        # Also drops a torn row or any whole steps appended after the checkpoint.
        open(path,"r+") do io
            truncate(io,saved.bytes)
        end
        return _TransDimMoveWriter(mode,path,saved.nrows,saved.bytes,0)
    end
    open(path,"w") do io
        println(io,_TRANSDIM_MOVE_HEADER)
    end
    writer = _TransDimMoveWriter(mode,path,0,filesize(path),0)
    if ck!==nothing && hasproperty(ck,:move_logs)
        # Migrate old checkpoints without concatenating/sorting their potentially
        # multi-GB histories. Task histories are already sorted by step.
        indices = ones(Int,length(ck.move_logs))
        open(path,"a") do io
            for step in 1:ck.step, j in eachindex(indices)
                rows = ck.move_logs[j]
                while indices[j]<=length(rows) && rows[indices[j]].step<=step
                    m = rows[indices[j]]
                    if _log_transdim_move(mode,m.beta)
                        _write_transdim_move(io,m)
                        writer.nrows+=1
                    end
                    indices[j]+=1
                end
            end
        end
        writer.bytes = filesize(path)
    elseif ck!==nothing && ck.step>0
        @warn "checkpoint predates move logging; the move CSV starts at the resumed step" step=ck.step
    end
    return writer
end

function _flush_transdim_moves!(writer,logs)
    n = sum(length,logs)
    writer.max_buffer_rows = max(writer.max_buffer_rows,n)
    n==0 && return nothing
    open(writer.path,"a") do io
        # Tasks are temperature-major, walker-minor. Within-task trial order is
        # stable, matching the old final sort by (step,temperature,walker).
        for rows in logs
            for m in rows
                _write_transdim_move(io,m)
            end
            empty!(rows)
        end
    end
    writer.nrows+=n
    writer.bytes = filesize(writer.path)
    return nothing
end
_transdim_move_checkpoint(writer) = (;mode=writer.mode,nrows=writer.nrows,bytes=writer.bytes)

# Only the asynchronous interrupt path needs a scan. Limit the returned view,
# but retain the raw file: a checkpoint for the interrupted step might already
# have committed. Its byte boundary must remain available for the next resume.
function _rollback_transdim_moves!(writer,n_done)
    writer.path===nothing && return nothing
    nrows = 0
    open(writer.path,"r") do io
        readline(io)
        boundary = position(io)
        while !eof(io)
            m = try
                _parse_transdim_move(readline(io))
            catch err
                err isa ArgumentError || rethrow()
                break  # an interrupt can tear the final appended row
            end
            m.step>n_done && break
            nrows+=1
            boundary = position(io)
        end
        writer.bytes = boundary
    end
    writer.nrows = nrows
    return nothing
end

"""Atomically write birth/death attempts, including zero-probability rejections."""
function save_transdim_moves(path::AbstractString, moves)
    _atomic_output(path) do tmp
        open(tmp,"w") do io
            println(io,_TRANSDIM_MOVE_HEADER)
            for m in moves
                _write_transdim_move(io,m)
            end
        end
    end
    return path
end

function _load_transdim_moves(path)
    open(path,"r") do io
        readline(io)==_TRANSDIM_MOVE_HEADER || throw(ArgumentError("unrecognized transdim move CSV columns"))
        return [_parse_transdim_move(line) for line in eachline(io)]
    end
end

"""
    transdim_bsm(moves_or_csv, k; prior_odds, temperature=1, nbatches=20)

BSM acceptance-probability estimate of ln B(k+1:k). `prior_odds` is P(k+1)/P(k)
under the evidence convention being compared (include ordering/slab masses;
see `transdim_k_prior`). Direction-selection probabilities are in the log.
Only post-burn-in proposals at the requested temperature with beta exactly 1
are used. All attempts from either source count enter the denominator, including
deaths into other edges; this is essential with multiple model orders.

`se` is a temporal batch delta-method Monte Carlo standard error, including
cross-walker covariance. Use batches longer than the mixing time and inspect
stability versus `nbatches`. An unvisited direction or zero flux gives NaN/Inf,
never a spurious finite evidence/error. This estimator cannot recover unsampled
conditional-posterior tails or cure a nonstationary run.
"""
function transdim_bsm(moves, k::Integer; prior_odds::Real,
        temperature::Int=1, nbatches::Int=20)
    isfinite(prior_odds) && prior_odds>0 || throw(ArgumentError("prior_odds must be finite and positive"))
    nbatches>=2 || throw(ArgumentError("nbatches must be >= 2"))
    rows=moves isa AbstractString ? _load_transdim_moves(moves) : moves
    rows=filter(m->!m.burnin && m.temperature==temperature && m.beta==1. &&
        m.k_before in (k,k+1),rows)
    b=filter(m->m.k_before==k,rows); d=filter(m->m.k_before==k+1,rows)
    # Average zero-padded acceptance over ALL attempts from each source k;
    # this includes the probability of selecting the birth/death direction.
    birth(m)=m.move===:birth && m.k_after==k+1 ? m.acceptance : 0.
    death(m)=m.move===:death && m.k_after==k ? m.acceptance : 0.
    # Planet-move selection has the same probability at either endpoint and
    # cancels. Direction selection remains in these zero-padded averages.
    sb=sum(birth,b;init=0.); sd=sum(death,d;init=0.)
    if isempty(b) || isempty(d) || sb<=0 || sd<=0
        return (; lnB=NaN,se=Inf,n_birth=length(b),n_death=length(d),
            mean_birth=isempty(b) ? NaN : sb/length(b),mean_death=isempty(d) ? NaN : sd/length(d),batches=0)
    end
    lnB=log(sb/length(b))-log(sd/length(d))-log(prior_odds)
    steps=sort!(unique(m.step for m in rows)); B=min(nbatches,length(steps))
    influence=zeros(B)
    if B>=2
        for m in rows
            j=min(B,1+(searchsortedfirst(steps,m.step)-1)*B÷length(steps))
            influence[j] += m.k_before==k ? birth(m)/sb-1/length(b) :
                -death(m)/sd+1/length(d)
        end
    end
    se=B>=2 ? sqrt(B/(B-1)*sum(abs2,influence)) : Inf
    return (;lnB,se,n_birth=length(b),n_death=length(d),mean_birth=sb/length(b),
        mean_death=sd/length(d),batches=B)
end

# Match the final retained chain after extended/trimmed burn-in, and discard
# partial-step records if an interrupt rolls the last sampler step back.
function _finish_transdim_moves(writer::_TransDimMoveWriter,n_done,burnin_end)
    writer.path===nothing && return TransDimMove[]
    # The interrupt path already limited nrows; no scan, sort or full copy.
    return TransDimMoveLog(writer.path,writer.nrows,burnin_end,writer.max_buffer_rows)
end
