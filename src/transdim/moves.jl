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

"""Write all birth/death attempts, including zero-probability rejections."""
function save_transdim_moves(path::AbstractString, moves)
    open(path,"w") do io
        println(io,"step,temperature,walker,beta,burnin,move,k_before,k_after,acceptance,accepted,selection_probability")
        for m in moves
            println(io,join((m.step,m.temperature,m.walker,m.beta,m.burnin,m.move,
                m.k_before,m.k_after,m.acceptance,m.accepted,m.selection_probability),','))
        end
    end
    return path
end

function _load_transdim_moves(path)
    raw,header=DelimitedFiles.readdlm(path,',';header=true)
    String.(vec(header)) == ["step","temperature","walker","beta","burnin","move",
        "k_before","k_after","acceptance","accepted","selection_probability"] ||
        throw(ArgumentError("unrecognized transdim move CSV columns"))
    asbool(x)=x==true || x==1 || x=="true"
    return [TransDimMove(Int(r[1]),Int(r[2]),Int(r[3]),Float64(r[4]),asbool(r[5]),
        Symbol(r[6]),Int(r[7]),Int(r[8]),Float64(r[9]),asbool(r[10]),Float64(r[11]))
        for r in eachrow(raw)]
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
function _finish_transdim_moves(logs,n_done,burnin_end)
    moves=TransDimMove[]
    for rows in logs, m in rows
        m.step<=n_done || continue
        burnin=m.burnin || m.step<=burnin_end
        push!(moves,TransDimMove(m.step,m.temperature,m.walker,m.beta,burnin,m.move,
            m.k_before,m.k_after,m.acceptance,m.accepted,m.selection_probability))
    end
    return sort!(moves;by=m->(m.step,m.temperature,m.walker))
end
