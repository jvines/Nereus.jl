# Fixed, externally trained pseudo-priors. No training or adaptation in a run.
using LinearAlgebra, Statistics
import LogExpFunctions

struct _PosteriorSlotProposal
    transform::PackedTransforms
    wrapped::BitVector
    centers::Vector{Float64}
    components::Vector{MvNormal}
    weights::Vector{Float64}
    conditional_gains::Vector{Matrix{Float64}}
    conditional_sd::Vector{Vector{Float64}}
    conditional_envelope_sd::Vector{Float64}
end

function _PosteriorSlotProposal(pt,wrapped,centers,components,weights)
    W=findall(wrapped); N=findall(.!wrapped); d=length(wrapped)
    gains=Matrix{Float64}[]; sds=Vector{Float64}[]; envelope=Float64[]
    for c in components
        C=Matrix(cov(c)); gain=zeros(d,d); sd=sqrt.(diag(C))
        conditional=C[W,W]
        if !isempty(W) && !isempty(N)
            A=C[W,N]/Symmetric(C[N,N])
            gain[W,N].=A
            conditional-=A*C[N,W]
            sd[W].=sqrt.(max.(diag(conditional),0.))
        end
        # A spherical Gaussian envelope bounds the correlated lattice tails.
        variance=isempty(W) ? 0. : maximum(eigvals(Symmetric(conditional)))
        push!(envelope,sqrt(max(0.,variance)*(1+1e-10)))
        push!(gains,gain); push!(sds,sd)
    end
    return _PosteriorSlotProposal(pt,wrapped,centers,components,weights,gains,sds,envelope)
end

"""
    PosteriorInformedBirth(params, draws; mapping=Dict(), max_components=4,
                            inflate=1.15, tail_weight=0.05, tail_scale=3.0,
                            nuisance=nothing, death_posterior=nothing)

Fit a frozen Gaussian mixture to fixed-k posterior draws. `draws` maps planet
slot numbers to a Chains, a dictionary of equal-length draw columns, or a path
(`chains.nc`, JSON draw columns/`{"draws": ...}`, or a headered CSV). `mapping`
maps destination parameter names to source column names. All unfrozen parameters
of a supplied slot are required, in the model's internal parameterization.
Interchangeable slots pool their training draws and share one density; other
slots fall back to the prior. BIC selects the component count, capped by
`max_components`. Covariance inflation and a broad Gaussian mixture cover tails.
The proposal is normalized on the product prior support, including wrapped
angles. Physical cuts (e.g. e < 1) are ordinary MH rejections, never redraws.
With `death_posterior`, the birth mixture also draws a declared nuisance block;
the paired death independently draws that block from the lower-k posterior.
`nuisance="jitter"` (also the default with `death_posterior`) selects all unfrozen
jitters; an explicit name list can include offsets and trend. Both sources use
`mapping`. Ratios include both normalized densities and their Jacobians.
"""
struct PosteriorInformedBirth <: BirthStrategy
    proposals::Vector{Union{Nothing,_PosteriorSlotProposal}}
    parameter_names::Vector{String}
    nuisance_indices::Vector{Int}
    death_proposals::Vector{Union{Nothing,_PosteriorSlotProposal}}
end

function _posterior_columns(source)
    source isa AbstractString || return source
    path = String(source)
    isfile(path) || throw(ArgumentError("birth posterior file does not exist: $path"))
    if endswith(lowercase(path), ".nc")
        return first(load_chains(path))
    elseif endswith(lowercase(path), ".json")
        obj = JSON3.read(read(path, String))
        return _has(obj, :draws) ? _get(obj, :draws) : obj
    else
        raw, header = DelimitedFiles.readdlm(path, ','; header=true)
        return Dict(String(header[j]) => Float64.(raw[:,j]) for j in axes(raw,2))
    end
end
_posterior_column(source::MCMCChains.Chains, name) = _draws(source, name)
function _posterior_column(source, name)
    haskey(source, name) && return Float64.(source[name])
    haskey(source, Symbol(name)) && return Float64.(source[Symbol(name)])
    throw(ArgumentError("birth posterior is missing draw column $name (summary quantiles are not draws)"))
end

# Stable even for adjacent floating-point endpoints or enormous prior spans.
_posterior_logratio(a,b) = a < 2b ? log1p((a-b)/b) : log(a)-log(b)

function _posterior_logjac(x,pt)
    lj=0.
    for j in eachindex(x)
        lo,hi,tid=pt.lowers[j],pt.uppers[j],pt.type_ids[j]
        v=x[j]
        if tid==TRANSFORM_LOGIT
            lj+=log(v-lo)+log(hi-v)-log(hi-lo)
        elseif tid==TRANSFORM_LOGLOGIT
            lj+=log(v)+log(_posterior_logratio(v,lo))+log(_posterior_logratio(hi,v))-
                log(_posterior_logratio(hi,lo))
        elseif tid==TRANSFORM_LOG
            lj+=log(v-lo)
        end
    end
    return lj
end

# The exact (unclamped) version of the sampler's coordinate maps. Clamping a
# logit would create an unscored atom at the endpoints. Endpoints have zero q.
function _posterior_forward(x, pt)
    y = similar(x, Float64)
    for j in eachindex(x)
        lo, hi, tid = pt.lowers[j], pt.uppers[j], pt.type_ids[j]
        v = x[j]
        if tid == TRANSFORM_LOGIT
            lo < v < hi || return nothing
            y[j] = log(v-lo)-log(hi-v)
        elseif tid == TRANSFORM_LOGLOGIT
            lo < v < hi || return nothing
            y[j] = log(_posterior_logratio(v,lo))-log(_posterior_logratio(hi,v))
        elseif tid == TRANSFORM_LOG
            v > lo || return nothing
            y[j] = log(v-lo)
        else
            y[j] = v
        end
    end
    return all(isfinite,y) ? y : nothing
end

function _posterior_em(X, k, phase)
    n,d = size(X)
    # Deterministic, spaced seeds along the leading principal direction.
    C = Matrix(cov(X)); C += 1e-5I
    projection = X * eigen(Symmetric(C)).vectors[:,end]
    order = sortperm(projection)
    means = [vec(X[order[clamp(round(Int,(h-0.5+phase)*n/k),1,n)],:]) for h in 1:k]
    comps = [MvNormal(m,Symmetric(C)) for m in means]
    weights = fill(1/k,k)
    resp = zeros(n,k); previous = -Inf
    ll = -Inf
    for _ in 1:100
        ll = 0.
        for i in 1:n
            for h in 1:k
                resp[i,h] = log(weights[h])+logpdf(comps[h],view(X,i,:))
            end
            z = LogExpFunctions.logsumexp(view(resp,i,:))
            ll += z
            resp[i,:] .= exp.(resp[i,:].-z)
        end
        abs(ll-previous) < 1e-7*(1+abs(ll)) && break
        previous = ll
        for h in 1:k
            mass = sum(view(resp,:,h))
            mass > d+1 || return nothing
            weights[h] = mass/n
            mu = vec(sum(X .* view(resp,:,h);dims=1))./mass
            delta = X .- mu'
            Ch = delta'*(delta .* view(resp,:,h))./mass + 1e-5I
            comps[h] = MvNormal(mu,Symmetric(Ch))
        end
    end
    npar = k*(d+d*(d+1)/2)+k-1
    return (-2ll+npar*log(n),comps,weights)
end

function _fit_posterior_slot(X, pt, wrapped; max_components, inflate, tail_weight, tail_scale)
    n,d = size(X)
    n >= max(20,4d) || throw(ArgumentError("birth posterior needs at least $(max(20,4d)) draws"))
    centers = zeros(d)
    for j in 1:d
        wrapped[j] || continue
        lo,hi = pt.lowers[j],pt.uppers[j]
        period = hi-lo
        centers[j] = lo + mod(angle(mean(exp.(2π*im .* (X[:,j].-lo)./period))),2π)*period/(2π)
        X[:,j] .= centers[j] .+ mod.(X[:,j].-centers[j].+period/2,period).-period/2
    end
    Y = Matrix{Float64}(undef,n,d)
    for i in 1:n
        y = _posterior_forward(view(X,i,:),pt)
        y === nothing && throw(ArgumentError("birth posterior has nonfinite or out-of-support draws"))
        Y[i,:] .= y
    end
    # Bound fit cost without consuming the sampler's RNG.
    Y = Y[unique(round.(Int,range(1,n;length=min(n,5000)))),:]
    location = vec(mean(Y;dims=1)); scale = max.(vec(std(Y;dims=1)),1e-6)
    Z = (Y .- location')./scale'
    best = nothing
    for k in 1:min(max_components,max(1,size(Z,1)÷max(20,4d))), phase in (0.,0.2)
        fit = _posterior_em(Z,k,phase)
        fit === nothing && continue
        (best === nothing || fit[1] < best[1]) && (best=fit)
    end
    best === nothing && error("could not fit birth posterior")
    components = MvNormal[]; weights = Float64[]
    for (c,w) in zip(best[2],best[3])
        mu = location+scale.*mean(c)
        C = Diagonal(scale)*cov(c)*Diagonal(scale)*inflate^2
        push!(components,MvNormal(mu,Symmetric(C))); push!(weights,(1-tail_weight)*w)
        if tail_weight > 0
            push!(components,MvNormal(mu,Symmetric(C*tail_scale^2))); push!(weights,tail_weight*w)
        end
    end
    return _PosteriorSlotProposal(pt,wrapped,centers,components,weights./sum(weights))
end

function PosteriorInformedBirth(params::Params, draws::AbstractDict;
        mapping=Dict(), max_components::Int=4, inflate::Real=1.15,
        tail_weight::Real=0.05, tail_scale::Real=3., nuisance=nothing,
        death_posterior=nothing)
    1 <= max_components <= 16 || throw(ArgumentError("max_components must be in 1:16"))
    isfinite(inflate) && inflate >= 1 || throw(ArgumentError("inflate must be finite and >= 1"))
    0 <= tail_weight < 1 || throw(ArgumentError("tail_weight must be in [0,1)"))
    isfinite(tail_scale) && tail_scale >= 1 || throw(ArgumentError("tail_scale must be finite and >= 1"))
    layout=params.layout; allpt=build_transform(params)
    nuisance === nothing && death_posterior !== nothing && (nuisance="jitter")
    nuisance !== nothing && death_posterior === nothing && throw(ArgumentError(
        "a birth nuisance block requires death_posterior"))
    names = nuisance === nothing ? String[] : nuisance == "jitter" ?
        filter(n->n in jitter_names(params),layout.unfrozen_names) :
        nuisance isa AbstractVector ? String.(nuisance) : throw(ArgumentError(
            "nuisance must be jitter or a list of parameter names"))
    length(unique(names)) == length(names) || throw(ArgumentError("duplicate nuisance names"))
    nuisance_ids=Int[]
    planet_ids=Set(vcat([planet_slot_indices(b) for b in layout.planet_blocks]...))
    for name in names
        i=get(layout.name_to_idx,name,0)
        i in layout.unfrozen_idx || throw(ArgumentError("nuisance $name is unknown or frozen"))
        i in planet_ids && throw(ArgumentError("nuisance $name is a planet coordinate"))
        push!(nuisance_ids,i)
    end
    sort!(nuisance_ids)
    death_posterior !== nothing && isempty(nuisance_ids) && throw(ArgumentError(
        "death_posterior requires a nonempty unfrozen nuisance block"))
    # The sampler unifies circular charts before forming birth groups. A reused
    # target can therefore gain interchangeable slots. Pool those fits now,
    # without changing the caller's model or its default sampling stream.
    canonical=Params(params.config,deepcopy(layout))
    unify_circular_groups!(canonical,circular_groups(canonical;permutable=true))
    groups=birth_group_keys(canonical)
    K=length(layout.planet_blocks)
    props=Union{Nothing,_PosteriorSlotProposal}[nothing for _ in 1:K]
    deaths=Union{Nothing,_PosteriorSlotProposal}[nothing for _ in 1:K]
    training=Dict{Int,Matrix{Float64}}()
    for (key,source) in pairs(draws)
        k = key isa Integer ? Int(key) : parse(Int,String(key))
        1 <= k <= K || throw(ArgumentError("invalid birth posterior slot $k"))
        ids=[i for i in planet_slot_indices(layout.planet_blocks[k]) if i in layout.unfrozen_idx]
        append!(ids,nuisance_ids)
        isempty(ids) && throw(ArgumentError("birth posterior slot $k has no unfrozen parameters"))
        columns=_posterior_columns(source)
        cols=[_posterior_column(columns,get(mapping,layout.names[i],layout.names[i])) for i in ids]
        length(unique(length.(cols)))==1 || throw(ArgumentError("birth posterior columns have unequal lengths"))
        training[k]=hcat(cols...)
    end
    isempty(training) && throw(ArgumentError("birth posterior draws cannot be empty"))
    for group in unique(groups)
        members=findall(==(group),groups)
        supplied=filter(k->haskey(training,k),members)
        isempty(supplied) && continue
        k=first(members)
        uf=[findfirst(==(i),layout.unfrozen_idx) for i in planet_slot_indices(layout.planet_blocks[k]) if i in layout.unfrozen_idx]
        append!(uf,[findfirst(==(i),layout.unfrozen_idx) for i in nuisance_ids])
        pt=PackedTransforms(allpt.type_ids[uf],allpt.lowers[uf],allpt.uppers[uf])
        wrapped=BitVector(is_wrapped(layout.unfrozen_priors[i]) ||
            is_circular(layout.unfrozen_names[i],layout.unfrozen_priors[i],params.config) for i in uf)
        for j in eachindex(uf)
            if wrapped[j]
                pt.type_ids[j]=TRANSFORM_IDENTITY
                lo,hi=bounds(layout.unfrozen_priors[uf[j]])
                isapprox(hi-lo,2π;rtol=16eps(Float64),atol=0.) || throw(ArgumentError(
                    "posterior birth circular support must span exactly 2pi"))
                pt.lowers[j]=lo; pt.uppers[j]=hi
            end
        end
        any(i -> !wrapped[i] && pt.type_ids[i]==TRANSFORM_IDENTITY &&
            isfinite(last(bounds(layout.unfrozen_priors[uf[i]]))),eachindex(uf)) &&
            throw(ArgumentError("upper-only prior support is not supported by the sampler transforms"))
        p=_fit_posterior_slot(vcat([training[j] for j in supplied]...),pt,wrapped;
            max_components,inflate,tail_weight,tail_scale)
        for j in members
            props[j]=p
        end
    end
    if !isempty(nuisance_ids)
        uf=[findfirst(==(i),layout.unfrozen_idx) for i in nuisance_ids]
        pt=PackedTransforms(allpt.type_ids[uf],allpt.lowers[uf],allpt.uppers[uf])
        any(j->pt.type_ids[j]==TRANSFORM_IDENTITY &&
            isfinite(last(bounds(layout.unfrozen_priors[uf[j]]))),eachindex(uf)) &&
            throw(ArgumentError("upper-only nuisance support is not supported by the sampler transforms"))
        columns=_posterior_columns(death_posterior)
        cols=[_posterior_column(columns,get(mapping,layout.names[i],layout.names[i])) for i in nuisance_ids]
        length(unique(length.(cols)))==1 || throw(ArgumentError("death posterior columns have unequal lengths"))
        p=_fit_posterior_slot(hcat(cols...),pt,falses(length(uf));
            max_components,inflate,tail_weight,tail_scale)
        for k in eachindex(props)
            props[k]===nothing || (deaths[k]=p)
        end
    end
    return PosteriorInformedBirth(props,copy(layout.names),nuisance_ids,deaths)
end

# Periodize the full multivariate density, preserving correlations. Single
# wrapped coordinates use the conditional Normal image sum. For several angles,
# an adaptive rectangle is certified by a pointwise bound on ALL omitted images;
# a small integrated tail mass alone does not bound the reverse log density.
function _posterior_lattice_logpdf(c,y,W,mu,periods,sigma)
    peak=copy(y); peak[W].=mu[W]
    logpeak=logpdf(c,peak)
    radius=10.
    while true
        ranges=[floor(Int,(mu[j]-y[j]-radius*sigma)/T):ceil(Int,(mu[j]-y[j]+radius*sigma)/T)
                for (j,T) in zip(W,periods)]
        z=copy(y); terms=Float64[]
        for point in Iterators.product(ranges...)
            for (h,j) in enumerate(W)
                z[j]=y[j]+periods[h]*point[h]
            end
            push!(terms,logpdf(c,z))
        end
        value=LogExpFunctions.logsumexp(terms)
        # exp(-||z-mu||²/(2 sigma²)) envelopes exp(-Mahalanobis²/2),
        # since sigma² bounds the largest conditional covariance eigenvalue.
        # Each 1D lattice tail is bounded by its first term plus the Gaussian
        # integral beyond it. A union bound then covers the omitted rectangle.
        total=Float64[]; tail=Float64[]
        for (h,j) in enumerate(W)
            T=periods[h]; r=ranges[h]
            inside=LogExpFunctions.logsumexp(-0.5*((y[j]+T*n-mu[j])/sigma)^2 for n in r)
            gaps=((mu[j]-y[j]-T*(first(r)-1))/sigma,
                  (y[j]+T*(last(r)+1)-mu[j])/sigma)
            outside=LogExpFunctions.logsumexp(LogExpFunctions.logaddexp(-0.5*g^2,
                log(sigma/T)+0.5log(2π)+logccdf(Normal(),g)) for g in gaps)
            push!(tail,outside)
            push!(total,LogExpFunctions.logaddexp(inside,outside))
        end
        bound=logpeak+LogExpFunctions.logsumexp(tail[h]+sum(total)-total[h] for h in eachindex(W))
        bound <= value+log(eps(Float64)/8) && return value
        radius*=2
        isfinite(radius) || error("wrapped Gaussian image sum did not converge")
    end
end

function _posterior_logpdf(p::_PosteriorSlotProposal, x)
    y=_posterior_forward(x,p.transform)
    y===nothing && return -Inf
    if !any(p.wrapped)
        return LogExpFunctions.logsumexp(log(w)+logpdf(c,y) for (c,w) in zip(p.components,p.weights)) -
            _posterior_logjac(x,p.transform)
    end
    W=findall(p.wrapped)
    periods=p.transform.uppers[W]-p.transform.lowers[W]
    terms=Float64[]
    for (h,(c,w)) in enumerate(zip(p.components,p.weights))
        mu=mean(c)+p.conditional_gains[h]*(y-mean(c))
        value=if length(W)==1
            j=only(W); T=only(periods)
            center=round(Int,(mu[j]-y[j])/T)
            n=max(1,ceil(Int,10p.conditional_sd[h][j]/T))
            z=copy(y); images=Float64[]
            for image in (center-n):(center+n)
                z[j]=y[j]+T*image
                push!(images,logpdf(c,z))
            end
            LogExpFunctions.logsumexp(images)
        else
            _posterior_lattice_logpdf(c,y,W,mu,periods,p.conditional_envelope_sd[h])
        end
        push!(terms,log(w)+value)
    end
    return LogExpFunctions.logsumexp(terms)-_posterior_logjac(x,p.transform)
end

function _posterior_slot_log_q(theta, k, vals, strategy::PosteriorInformedBirth)
    p=strategy.proposals[k]; block=theta.params.layout.planet_blocks[k]
    p===nothing && return _prior_slot_log_q(theta,block,vals)
    ids=[i for i in planet_slot_indices(block) if i in theta.params.layout.unfrozen_idx]
    append!(ids,strategy.nuisance_indices)
    return _posterior_logpdf(p,vals[ids])
end

_birth_nuisance_ids(s,k) = Int[]
_birth_nuisance_ids(s::PosteriorInformedBirth,k) =
    s.proposals[k]===nothing ? Int[] : s.nuisance_indices

function _posterior_draw(p, rng)
    h=searchsortedfirst(cumsum(p.weights),rand(rng))
    y=rand(rng,p.components[min(h,length(p.weights))])
    return transform_inverse(y,p.transform)
end

function _death_nuisance_log_q(theta,k,vals,s::PosteriorInformedBirth)
    p=s.death_proposals[k]
    return p===nothing ? 0. : _posterior_logpdf(p,vals[s.nuisance_indices])
end
_death_nuisance_log_q(theta,k,vals,s) = 0.

function propose_planet_birth(theta::Theta{T}, rng::AbstractRNG, strategy::PosteriorInformedBirth;
        data=nothing, population=nothing, scratch=nothing, proposal_cache=nothing) where T
    strategy.parameter_names==theta.params.layout.names || throw(ArgumentError("birth posterior parameter layout differs"))
    candidates=group_first_inactive(theta.td,birth_group_keys(theta.params))
    isempty(candidates) && return theta,convert(T,-Inf)
    k=rand(rng,candidates); block=theta.params.layout.planet_blocks[k]
    vals=copy(theta.values); p=strategy.proposals[k]
    if p===nothing
        lq=_prior_planet_draw!(vals,theta,block,rng)
    else
        h=searchsortedfirst(cumsum(p.weights),rand(rng))
        y=rand(rng,p.components[min(h,length(p.weights))])
        x=transform_inverse(y,p.transform)
        ids=[i for i in planet_slot_indices(block) if i in theta.params.layout.unfrozen_idx]
        append!(ids,strategy.nuisance_indices)
        for j in eachindex(x)
            if p.wrapped[j]
                u=findfirst(==(ids[j]),theta.params.layout.unfrozen_idx)
                lo,hi=bounds(theta.params.layout.unfrozen_priors[u])
                x[j]=circular_relabel(x[j],lo,hi)
            end
        end
        vals[ids].=x
        lq=_posterior_logpdf(p,x)
        isfinite(lq) || return theta,convert(T,-Inf)
    end
    td=copy(theta.td); activate_planet!(td,k)
    born=Theta{T}(theta.params,vals;td)
    n=theta.td.n_planets_active; K=length(td.planet_active)
    pb,_=_birth_death_probs(n,K); _,pd=_birth_death_probs(n+1,K)
    ratio=log(pd)-log(n+1)-log(pb)+log(length(candidates))-lq
    strategy.death_proposals[k]===nothing ||
        (ratio+=_death_nuisance_log_q(theta,k,theta.values,strategy))
    _sort_group_periods!(born)
    if scratch!==nothing
        scratch.values.=born.values; copy_into!(scratch.td,born.td); born=scratch
    end
    return born,convert(T,ratio)
end

function propose_planet_death(theta::Theta{T},rng::AbstractRNG,strategy::PosteriorInformedBirth;
        data=nothing,population=nothing,scratch=nothing,proposal_cache=nothing) where T
    strategy.parameter_names==theta.params.layout.names || throw(ArgumentError("birth posterior parameter layout differs"))
    n=theta.td.n_planets_active; n>0 || return theta,convert(T,-Inf)
    k=rand(rng,active_planets(theta.td))
    lq=_posterior_slot_log_q(theta,k,theta.values,strategy)
    td=copy(theta.td); deactivate_planet!(td,k)
    dead=Theta{T}(theta.params,copy(theta.values);td)
    p=strategy.death_proposals[k]
    if p!==nothing
        x=_posterior_draw(p,rng)
        dead.values[strategy.nuisance_indices].=x
        ld=_posterior_logpdf(p,x)
        isfinite(ld) || return theta,convert(T,-Inf)
        lq-=ld
    end
    K=length(td.planet_active); _,pd=_birth_death_probs(n,K); pb,_=_birth_death_probs(n-1,K)
    G=length(group_first_inactive(td,birth_group_keys(theta.params)))
    ratio=log(pb)+log(n)-log(pd)-log(G)+lq
    if scratch!==nothing
        scratch.values.=dead.values; copy_into!(scratch.td,dead.td); dead=scratch
    end
    return dead,convert(T,ratio)
end

# Evaluate configured components on the SAME birth path. Used only by the
# posterior opt-in sampler path; old strategy selection/RNG streams are intact.
function _birth_component_log_q(theta,k,vals,s::PriorBirth,data,rng,cache)
    return _prior_slot_log_q(theta,theta.params.layout.planet_blocks[k],vals)
end
_birth_component_log_q(theta,k,vals,s::PosteriorInformedBirth,data,rng,cache) =
    _posterior_slot_log_q(theta,k,vals,s)
function _birth_component_log_q(theta,k,vals,s::Union{InformedBirth,JointInformedBirth},data,rng,cache)
    isempty(data.t_rv) && s isa InformedBirth &&
        return _prior_slot_log_q(theta,theta.params.layout.planet_blocks[k],vals)
    return _informed_reverse_log_q(theta,k,vals,data,rng,s isa JointInformedBirth;proposal_cache=cache)
end
function _birth_component_log_q(theta,k,vals,s::MoMSBirth,data,rng,cache)
    # MoMS explicitly rejects a birth with no unfrozen slot coordinates.
    isempty(s.slot_indices[k]) && return -Inf
    layout=theta.params.layout; lq=0.
    for (j,u) in enumerate(s.slot_indices[k])
        x=Float64(vals[layout.unfrozen_idx[u]])
        lo,hi=bounds(layout.unfrozen_priors[u])
        lo<=x<=hi || return -Inf
        mu,sigma=s.off_values[k][j],s.scales[k][j]
        lq+=logpdf(Normal(mu,sigma),x)+_moms_log_retry_factor(mu,sigma,lo,hi)
    end
    return lq
end

function _posterior_mix_ratio(lo,hi,k,do_birth,blind,bw,f,informed,iw,moms,data,rng,cache,beta;
        chosen_strategy=nothing)
    f=beta>0.3 ? f : 0.
    vals=hi.values
    # The newborn may have been inserted into a different ordered slot. The
    # low-state slot chooses the group; remap only values, in positional order.
    if do_birth
        newborn=_newborn_slot(lo,hi,k)
        if newborn!=k
            vals=copy(hi.values)
            a=planet_slot_indices(lo.params.layout.planet_blocks[k])
            b=planet_slot_indices(lo.params.layout.planet_blocks[newborn])
            vals[a].=hi.values[b]
        end
    end
    terms=Float64[]
    # Holding a coordinate fixed is a delta measure, not a continuous density
    # that can be added to a strategy replacing that coordinate. Marginalize
    # only over identical blocks, in both directions with the same weights.
    # Keep the original slot-only arithmetic when no joint fit is configured.
    joint=chosen_strategy!==nothing && (any(s->!isempty(_birth_nuisance_ids(s,k)),blind))
    block=joint ? _birth_nuisance_ids(chosen_strategy,k) : Int[]
    reverse_terms=Float64[]
    function component(s,lw)
        joint && _birth_nuisance_ids(s,k)!=block && return
        push!(terms,lw+_birth_component_log_q(lo,k,vals,s,data,rng,cache))
        joint && push!(reverse_terms,lw+_death_nuisance_log_q(lo,k,lo.values,s))
    end
    if f<1
        if isempty(blind)
            component(moms,log1p(-f))
        else
            for (s,w) in zip(blind,bw)
                s===MoMSBirth && (s=moms)
                component(s,log1p(-f)+log(w))
            end
        end
    end
    if f>0
        for (s,w) in zip(informed,iw)
            component(s,log(f)+log(w))
        end
    end
    lq=LogExpFunctions.logsumexp(terms)
    n=lo.td.n_planets_active; K=length(lo.td.planet_active)
    pb,_=_birth_death_probs(n,K); _,pd=_birth_death_probs(n+1,K)
    G=length(group_first_inactive(lo.td,birth_group_keys(lo.params)))
    r=log(pd)-log(n+1)-log(pb)+log(G)-lq
    joint && (r+=LogExpFunctions.logsumexp(reverse_terms))
    return do_birth ? r : -r
end
