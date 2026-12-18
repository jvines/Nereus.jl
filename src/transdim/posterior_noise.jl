# Frozen fixed-fit pseudo-priors for joint noise/planet state switches.
# Fits and pair marginals are frozen before sampling and shared by all walkers.
include("posterior_lattice.jl")

struct _PreparedNoiseDensity
    wrapped::Vector{Int}
    periods::Vector{Float64}
    normalizers::Vector{Float64}
    cumulative_weights::Vector{Float64}
    lattice::Vector{Union{Nothing,_PosteriorLatticeGeometry}}
end

function _PreparedNoiseDensity(q::_PosteriorSlotProposal)
    W=findall(q.wrapped); N=findall(.!q.wrapped)
    geometry=Union{Nothing,_PosteriorLatticeGeometry}[]
    for (h,c) in enumerate(q.components)
        C=Matrix(cov(c)); conditional=C[W,W]
        isempty(W) || isempty(N) || (conditional-=q.conditional_gains[h][W,N]*C[N,W])
        push!(geometry,_posterior_lattice_geometry(q.transform,W,conditional))
    end
    return _PreparedNoiseDensity(W,q.transform.uppers[W]-q.transform.lowers[W],
        Distributions.mvnormal_c0.(q.components),cumsum(q.weights),geometry)
end

struct _PosteriorNoiseProposal
    slots::Vector{Int}
    owner::Vector{Int}
    density::Union{Nothing,_PosteriorSlotProposal}
    prepared::Union{Nothing,_PreparedNoiseDensity}
    active::Dict{Tuple{Vararg{Bool}},_PosteriorNoiseProposal}
    pairs::IdDict{_PosteriorNoiseProposal,Tuple{_PosteriorNoiseProposal,_PosteriorNoiseProposal}}
end

_PosteriorNoiseProposal(slots,owner,density)=_PosteriorNoiseProposal(slots,owner,density,
    density===nothing ? nothing : _PreparedNoiseDensity(density),
    Dict{Tuple{Vararg{Bool}},_PosteriorNoiseProposal}(),
    IdDict{_PosteriorNoiseProposal,Tuple{_PosteriorNoiseProposal,_PosteriorNoiseProposal}}())

function _noise_initial_members(td::TransDimConfig, models)
    spec=td.noise_init_state
    spec === nothing && return Dict{Int,Int}()
    td.noise || throw(ArgumentError("noise_init_state requires noise switching"))
    groups=td.noise_exclusion_groups
    indices=Int[findfirst(==(m),models) for m in td.toggleable]
    reported=_noise_selection_labels(models,indices)
    labels=[String[reported[findfirst(==(m),models)] for m in g] for g in groups]
    valid=join(["$i: " * join([l; "none"],", ") for (i,l) in enumerate(labels)],"; ")
    err(msg)=throw(ArgumentError("noise_init_state: $msg; valid labels by group: $valid"))
    isempty(groups) && err("requires noise_exclusion_groups")
    if spec isa AbstractString
        matches=spec=="none" ? collect(eachindex(groups)) : findall(l->spec in l,labels)
        length(groups)==1 && (matches=[1])
        length(matches)==1 || err("label $(repr(spec)) must identify exactly one group")
        spec=Dict(only(matches)=>spec)
    end
    spec isa AbstractDict || err("expected a member label or an object keyed by group index")
    out=Dict{Int,Int}()
    for (key,label) in pairs(spec)
        gi=tryparse(Int,string(key))
        gi !== nothing && 1<=gi<=length(groups) || err("unknown group $(repr(key))")
        haskey(out,gi) && err("duplicate group $gi")
        label isa AbstractString || err("group $gi needs a member label or none")
        if label=="none"
            out[gi]=0
        else
            js=findall(==(label),labels[gi])
            length(js)==1 || err("label $(repr(label)) is unknown or ambiguous in group $gi")
            out[gi]=something(findfirst(==(groups[gi][only(js)]),models),0)
            out[gi]>0 || err("group member is absent from model list")
        end
    end
    return out
end

"""
    _fit_noise_state_posteriors(params, td, sources)

Fit fixed per-member mixtures with the PosteriorInformedBirth coordinate maps,
normalized wrapped densities and exact product-support transformations. `sources`
is a mapping from summary model labels to fixed-fit draw columns or chain paths.
The group's own/shared state block is required. A planet slot is fitted only
when its unfrozen coordinates are all present in that member's fixed chain.
At use time both fits are marginalized onto the active planet slots covered by
both members of the selected pair, plus their own/shared noise state blocks.
"""
function _fit_noise_state_posteriors(params,td,sources)
    models=params.config.noise_models
    props=Union{Nothing,_PosteriorNoiseProposal}[nothing for _ in models]
    sources === nothing && return props
    sources isa AbstractDict || throw(ArgumentError("noise state_posterior must be a member-to-chains object"))
    toggle=Int[findfirst(==(m),models) for m in td.toggleable]
    labels=_noise_selection_labels(models,toggle)
    layout=params.layout; allpt=build_transform(params)
    owners=Dict(i=>k for (k,b) in enumerate(layout.planet_blocks) for i in planet_slot_indices(b))
    planet=sort!([i for i in keys(owners) if i in layout.unfrozen_idx])
    for (label,source) in pairs(sources)
        matches=filter(j->labels[j]==String(label),toggle)
        length(matches)==1 || throw(ArgumentError("unknown or ambiguous state_posterior member $label; valid labels: $(join([labels[j] for j in toggle],", "))"))
        j=only(matches)
        gs=findall(g->models[j] in g,td.noise_exclusion_groups)
        length(gs)==1 || throw(ArgumentError("state_posterior member $label must belong to exactly one exclusion group"))
        members=Int[findfirst(==(m),models) for m in td.noise_exclusion_groups[only(gs)]]
        columns=_posterior_columns(source)
        hascolumn(name)=columns isa MCMCChains.Chains ? Symbol(name) in names(columns,:parameters) :
            haskey(columns,name) || haskey(columns,Symbol(name))
        covered=Set(k for k in unique(collect(values(owners))) if
            all(i->hascolumn(layout.names[i]),filter(i->owners[i]==k,planet)))
        ids=sort!(unique!([noise_state_group_slots(params,members,toggle)[j];
            filter(i->owners[i] in covered,planet)]))
        if isempty(ids)
            props[j]=_PosteriorNoiseProposal(Int[],Int[],nothing)
            continue
        end
        uf=Int[findfirst(==(i),layout.unfrozen_idx) for i in ids]
        pt=PackedTransforms(copy(allpt.type_ids[uf]),copy(allpt.lowers[uf]),copy(allpt.uppers[uf]))
        wrapped=BitVector(is_wrapped(layout.unfrozen_priors[u]) ||
            is_circular(layout.unfrozen_names[u],layout.unfrozen_priors[u],params.config) for u in uf)
        for a in eachindex(uf)
            lo,hi=bounds(layout.unfrozen_priors[uf[a]])
            if wrapped[a]
                isapprox(hi-lo,2π;rtol=16eps(Float64),atol=0.) || throw(ArgumentError("state posterior circular support must span exactly 2pi"))
                # A fixed circular chart makes the fitted content/fingerprint
                # independent of burn-in or reporting recharting on a reused target.
                pt.type_ids[a]=TRANSFORM_IDENTITY; pt.lowers[a]=0.; pt.uppers[a]=2π
            elseif pt.type_ids[a]==TRANSFORM_IDENTITY && isfinite(hi)
                throw(ArgumentError("upper-only state posterior support is unsupported"))
            end
        end
        cols=[_posterior_column(columns,layout.names[i]) for i in ids]
        length(unique(length.(cols)))==1 || throw(ArgumentError("state posterior columns have unequal lengths"))
        p=_fit_posterior_slot(hcat(cols...),pt,wrapped;
            max_components=4,inflate=1.15,tail_weight=0.05,tail_scale=3.)
        props[j]=_PosteriorNoiseProposal(ids,[get(owners,i,0) for i in ids],p)
    end
    return props
end

_noise_posterior_mask(p::_PosteriorNoiseProposal,td)=
    Tuple(td.planet_active[k] for k in p.owner if k>0)

function _noise_posterior_active(p::_PosteriorNoiseProposal,td,covered=nothing)
    if covered===nothing && !isempty(p.active)
        cached=get(p.active,_noise_posterior_mask(p,td),nothing)
        cached===nothing || return cached
    end
    keep=findall(k->k==0 || (td.planet_active[k] && (covered===nothing || k in covered)),p.owner)
    length(keep)==length(p.slots) && return p
    isempty(keep) && return _PosteriorNoiseProposal(Int[],Int[],nothing)
    q=p.density; t=q.transform
    pt=PackedTransforms(t.type_ids[keep],t.lowers[keep],t.uppers[keep])
    cs=MvNormal[MvNormal(mean(c)[keep],Symmetric(Matrix(cov(c))[keep,keep])) for c in q.components]
    density=_PosteriorSlotProposal(pt,q.wrapped[keep],q.centers[keep],cs,q.weights)
    return _PosteriorNoiseProposal(p.slots[keep],p.owner[keep],density)
end

function _noise_state_pair(pA::_PosteriorNoiseProposal,pB::_PosteriorNoiseProposal,td)
    if all(k->k==0 || td.planet_active[k],pA.owner) &&
       all(k->k==0 || td.planet_active[k],pB.owner)
        cached=get(pA.pairs,pB,nothing)
        cached===nothing || return cached
    end
    # Symmetric in A and B: neither direction may redraw a planet that the
    # other member's chain does not cover. Marginalize each Gaussian component,
    # preserving weights, exact support maps, Jacobians and wrapped densities.
    covered=intersect(Set(pA.owner),Set(pB.owner))
    return _noise_posterior_active(pA,td,covered),_noise_posterior_active(pB,td,covered)
end

# Build exactly the same two-stage marginals as the original proposal: first
# remove inactive planets, then restrict to the pair's common covered planets.
# No RNG is used and none of these dictionaries is written during sampling.
function _prepare_noise_state_posteriors!(props,td)
    all(isnothing,props) && return props
    K=td.max_kplanet
    owners=Int[]
    for p in props
        p===nothing || append!(owners,filter(>(0),p.owner))
    end
    sort!(unique!(owners))
    # Uncovered slots cannot affect any marginal. Do not enumerate their bits
    # or retain duplicate fits when the menu allows more planets than its files.
    masks=td.planets ? Iterators.product(ntuple(_->(false,true),length(owners))...) :
        (Tuple(trues(length(owners))),)
    state=TransDimState(max_planets=K)
    for mask in masks
        state.planet_active[owners].=mask
        state.n_planets_active=count(mask)
        active=[p===nothing ? nothing : _noise_posterior_active(p,state) for p in props]
        for j in eachindex(props)
            props[j]===nothing && continue
            props[j].active[_noise_posterior_mask(props[j],state)]=active[j]
        end
        for a in eachindex(active), b in a+1:length(active)
            pA=active[a]; pB=active[b]
            (pA===nothing || pB===nothing) && continue
            pair=_noise_state_pair(pA,pB,state)
            pA.pairs[pB]=pair
            pB.pairs[pA]=reverse(pair)
        end
    end
    return props
end

function _noise_posterior_logpdf(q::_PosteriorSlotProposal,p::_PreparedNoiseDensity,x)
    # The zero/one-angle paths are already small; keep their arithmetic intact.
    length(p.wrapped)>1 || return _posterior_logpdf(q,x)
    y=_posterior_forward(x,q.transform)
    y===nothing && return -Inf
    terms=Float64[]
    for (h,(c,w)) in enumerate(zip(q.components,q.weights))
        mu=mean(c)+q.conditional_gains[h]*(y-mean(c))
        g=p.lattice[h]
        value=g===nothing ?
            _posterior_lattice_streaming_logpdf(c,y,p.wrapped,mu,p.periods,
                q.conditional_envelope_sd[h],p.normalizers[h]) :
            _posterior_sparse_lattice_logpdf(c,y,p.wrapped,mu,p.periods,
                q.conditional_envelope_sd[h],g,p.normalizers[h])
        push!(terms,log(w)+value)
    end
    return LogExpFunctions.logsumexp(terms)-_posterior_logjac(x,q.transform)
end
noise_state_logq(p::_PosteriorNoiseProposal,vals::AbstractVector)=
    p.density===nothing ? 0. : _noise_posterior_logpdf(p.density,p.prepared,vals[p.slots])
function noise_state_draw!(vals::AbstractVector,p::_PosteriorNoiseProposal,rng::AbstractRNG)
    p.density===nothing && return 0.
    h=searchsortedfirst(p.prepared.cumulative_weights,rand(rng))
    y=rand(rng,p.density.components[min(h,length(p.density.weights))])
    x=transform_inverse(y,p.density.transform)
    for j in eachindex(x)
        p.density.wrapped[j] || continue
        x[j]=circular_relabel(x[j],p.density.transform.lowers[j],p.density.transform.uppers[j])
    end
    vals[p.slots].=x
    return _noise_posterior_logpdf(p.density,p.prepared,x)
end
function propose_noise_swap_posterior(theta,rng,group,toggleable,props)
    active=[p===nothing ? nothing : _noise_posterior_active(p,theta.td) for p in props]
    candidate,ratio=propose_noise_swap_state(theta,rng,group,toggleable,active)
    isfinite(ratio) || return candidate,ratio
    incoming=findfirst(j->candidate.td.noise_active[j] && !theta.td.noise_active[j],eachindex(active))
    outgoing=findfirst(j->theta.td.noise_active[j] && !candidate.td.noise_active[j],eachindex(active))
    _,p=_noise_state_pair(active[outgoing],active[incoming],theta.td)
    layout=theta.params.layout
    changed=false; oldq=0.
    if p.density !== nothing
        for a in eachindex(p.slots)
            p.density.wrapped[a] || continue
            slot=p.slots[a]; uf=findfirst(==(slot),layout.unfrozen_idx)
            lo,hi=bounds(layout.unfrozen_priors[uf])
            v=circular_relabel(candidate.values[slot],lo,hi)
            if !isequal(v,candidate.values[slot]) && !changed
                oldq=noise_state_logq(p,candidate.values)
                changed=true
            end
            candidate.values[slot]=v
        end
    end
    # Burn-in can move circular charts after fitting. The periodized frozen
    # density is unchanged, but the returned coordinates must use today's chart.
    # An unchanged vector gave exactly oldq-oldq in the original expression.
    changed || return candidate,ratio+0.
    return candidate,ratio+(oldq-noise_state_logq(p,candidate.values))
end
