# Frozen fixed-fit pseudo-priors for joint noise/planet state switches.
# Every marginal is built locally: shared mixture fits are never mutated.
struct _PosteriorNoiseProposal
    slots::Vector{Int}
    owner::Vector{Int}
    density::Union{Nothing,_PosteriorSlotProposal}
end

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

function _noise_posterior_active(p::_PosteriorNoiseProposal,td,covered=nothing)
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
    # Symmetric in A and B: neither direction may redraw a planet that the
    # other member's chain does not cover. Marginalize each Gaussian component,
    # preserving weights, exact support maps, Jacobians and wrapped densities.
    covered=intersect(Set(pA.owner),Set(pB.owner))
    return _noise_posterior_active(pA,td,covered),_noise_posterior_active(pB,td,covered)
end
noise_state_logq(p::_PosteriorNoiseProposal,vals::AbstractVector)=
    p.density===nothing ? 0. : _posterior_logpdf(p.density,vals[p.slots])
function noise_state_draw!(vals::AbstractVector,p::_PosteriorNoiseProposal,rng::AbstractRNG)
    p.density===nothing && return 0.
    x=_posterior_draw(p.density,rng)
    for j in eachindex(x)
        p.density.wrapped[j] || continue
        x[j]=circular_relabel(x[j],p.density.transform.lowers[j],p.density.transform.uppers[j])
    end
    vals[p.slots].=x
    return _posterior_logpdf(p.density,x)
end
function propose_noise_swap_posterior(theta,rng,group,toggleable,props)
    active=[p===nothing ? nothing : _noise_posterior_active(p,theta.td) for p in props]
    candidate,ratio=propose_noise_swap_state(theta,rng,group,toggleable,active)
    isfinite(ratio) || return candidate,ratio
    incoming=findfirst(j->candidate.td.noise_active[j] && !theta.td.noise_active[j],eachindex(active))
    outgoing=findfirst(j->theta.td.noise_active[j] && !candidate.td.noise_active[j],eachindex(active))
    _,p=_noise_state_pair(active[outgoing],active[incoming],theta.td)
    oldq=noise_state_logq(p,candidate.values)
    layout=theta.params.layout
    if p.density !== nothing
        for a in eachindex(p.slots)
            p.density.wrapped[a] || continue
            slot=p.slots[a]; uf=findfirst(==(slot),layout.unfrozen_idx)
            lo,hi=bounds(layout.unfrozen_priors[uf])
            candidate.values[slot]=circular_relabel(candidate.values[slot],lo,hi)
        end
    end
    # Burn-in can move circular charts after fitting. The periodized frozen
    # density is unchanged, but the returned coordinates must use today's chart.
    return candidate,ratio+(oldq-noise_state_logq(p,candidate.values))
end
