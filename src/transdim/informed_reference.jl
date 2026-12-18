# Fixed informed-birth proposals. No input is read from a sampling walker.
# The marker and both peak caches live in _InformedProposalCache.entries so
# the existing checkpoint owns the complete proposal, including empty results.
_fixed_informed_context(ctx) = ctx !== nothing && haskey(ctx.entries, :reference)

function _informed_context_spec(option)
    option === nothing && return nothing
    option in (:burnin, "burnin") && return nothing
    option in (:reference, "reference") && return (mode=:reference,)
    (option isa NamedTuple || option isa AbstractDict) || throw(ArgumentError(
        "informed_context must be nothing, :burnin, :reference, (periods=[...],), or (reference=path,)"))
    d = Dict(String(k)=>v for (k,v) in pairs(option))
    length(d) == 1 || throw(ArgumentError("informed_context needs exactly one of periods or reference"))
    if haskey(d,"periods")
        ps = d["periods"]
        ps isa AbstractVector && !isempty(ps) && all(p->p isa Real && isfinite(p) && p>0,ps) ||
            throw(ArgumentError("informed_context.periods must be a nonempty list of finite positive periods in days"))
        return (mode=:periods, periods=unique(Float64.(ps)))
    elseif haskey(d,"reference")
        source=d["reference"]
        point = source isa AbstractString ? JSON3.read(read(source,String),Dict{String,Any}) : source
        (point isa NamedTuple || point isa AbstractDict) || throw(ArgumentError(
            "informed_context.reference must be a JSON path or a fixed-k summary with k and map"))
        point=Dict(String(k)=>v for (k,v) in pairs(point))
        k=get(point,"k",nothing); vals=get(point,"map",nothing)
        k isa Integer && k>=0 && (vals isa AbstractDict || vals isa NamedTuple) || throw(ArgumentError(
            "fixed-k reference summary requires integer k >= 0 and map={parameter: physical_value}"))
        all(v->v isa Real && isfinite(v),values(vals)) || throw(ArgumentError("reference MAP values must be finite numbers"))
        return (mode=:summary, k=Int(k), point=Dict(String(n)=>Float64(v) for (n,v) in pairs(vals)))
    end
    throw(ArgumentError("unknown informed_context option; use periods or reference"))
end

# Copy all modelling choices, but remove the extra planet blocks from the MAP
# likelihood and parameter space. Never alter the sampling model or its charts.
function _informed_reference_params(params, data, k)
    c=deepcopy(params.config)
    c=ParamsConfig((n===:max_kplanet ? k :
                    n===:parametrization ? _with_density(c.parametrization,:rho_star) :
                    n===:planet_modes ? c.planet_modes[1:k] :
                    n===:companion_light ? c.companion_light[1:k] :
                    n===:tt_jitter ? filter(<=(k),c.tt_jitter) :
                    n in (:ttv_n_transits,:ttv_epochs) ? filter(p->p.first<=k,getfield(c,n)) :
                    n===:priors ? Dict{String,PriorSpec}() : getfield(c,n)
                    for n in fieldnames(ParamsConfig))...)
    # The reduced model can also lose system slots (limb darkening, stellar
    # mass, RM, companion light). Let its layout determine all retained names.
    merge!(c.priors,default_priors(c,data))
    allowed=Set(_build_layout(c;data).names)
    merge!(c.priors,Dict(n=>p for (n,p) in params.config.priors if n in allowed && n != "n_p"))
    return Params(c,_build_layout(c;data))
end

function _informed_reference_theta(target, spec, seed; max_kplanet=target.params.config.max_kplanet)
    params=target.params; max_k=params.config.max_kplanet
    k=spec.mode===:summary ? spec.k : max(0,max_kplanet-1)
    k<=max_k || throw(ArgumentError("reference k=$k exceeds max_kplanet=$max_k"))
    td=TransDimState(max_planets=max_k,n_noise=length(params.config.noise_models))
    for j in 1:k; activate_planet!(td,j); end
    fill!(td.noise_active,true)
    ref=Theta{Float64}(params;td)
    ref.values[params.layout.n_p_idx]=k
    # Inactive values are irrelevant, but give the period map finite centres.
    set_unfrozen!(ref,Float64[prior_centre(p) for p in params.layout.unfrozen_priors])
    point=Dict{String,Float64}()
    rd=Data((n===:transit_times ? filter(s->s.planet<=k,target.data.transit_times) :
             n===:ccf ? filter(s->all(c->c.planet<=k,s.components),target.data.ccf) :
             getfield(target.data,n) for n in fieldnames(Data))...)
    rp=_informed_reference_params(params,rd,k)
    if spec.mode===:summary
        point=spec.point
        allowed=Set(rp.layout.names)
        all(in(allowed),keys(point)) || throw(ArgumentError("reference MAP contains unknown or inactive-slot parameters"))
        for n in rp.layout.unfrozen_names
            haskey(point,n) || throw(ArgumentError("reference MAP is missing $n"))
        end
    elseif !isempty(rp.layout.unfrozen_names)
        mt=NereusTarget(rp,rd;unconstrained=true)
        # A separate stream: do not reuse the walker's prior-initialization
        # random sequence inside the multistart reference fit.
        map_seed=Int(_walker_seed(seed,8,1) % UInt64(typemax(Int)))
        result=sample_map(mt;seed=map_seed)
        point=Dict(zip(rp.layout.unfrozen_names,result.x_map))
        result.railed && @warn "informed reference MAP is railed; proposal remains exact, but may mix poorly" parameters=result.railed_params
    end
    for (n,v) in point
        slot=findfirst(==(n),params.layout.names)
        pos=findfirst(==(slot),params.layout.unfrozen_idx)
        if pos===nothing
            v==ref.values[slot] || throw(ArgumentError("reference MAP $n=$v disagrees with the fixed sampling value $(ref.values[slot])"))
            continue
        end
        prior=params.layout.unfrozen_priors[pos]
        if pos in seam_indices(params)
            v=circular_relabel(v,bounds(prior)...)
        end
        isfinite(logpdf(prior,v)) || throw(ArgumentError("reference MAP $n=$v is outside the sampling prior"))
        ref.values[slot]=v
    end
    # Validate joint physical support too: separate coordinate priors do not
    # enforce e<1, transit geometry or positive combined masses.
    valid=try
        check=Theta{Float64}(rp)
        x=Float64[ref.values[params.layout.name_to_idx[n]] for n in rp.layout.unfrozen_names]
        circular_relabel_point!(x,rp)
        set_unfrozen!(check,x)
        isfinite(log_prior(check)) && isfinite(rv_log_likelihood(check,rd)) &&
            isfinite(transit_log_likelihood(check,rd))
    catch err
        err isa InterruptException && rethrow()
        false
    end
    valid || throw(ArgumentError("reference MAP is outside the model's physical support"))
    return ref,k
end

function _build_fixed_informed_context(target, data, spec; seed=1, joint=false,
        max_kplanet=target.params.config.max_kplanet)
    spec===nothing && return nothing
    params=target.params
    # A supplied period list needs no optimiser. Its amplitude/phase kernels
    # are estimated once against median-centred data with no planets removed.
    if spec.mode===:periods
        ref=Theta{Float64}(params;td=TransDimState(max_planets=params.config.max_kplanet,
            n_noise=length(params.config.noise_models)))
        set_unfrozen!(ref,Float64[prior_centre(p) for p in params.layout.unfrozen_priors])
        k=0
        ref.values[params.layout.n_p_idx]=0
        residuals=isempty(data.t_rv) ? Float64[] : _compute_rv_residuals(ref,data)
    else
        ref,k=_informed_reference_theta(target,spec,seed;max_kplanet)
        residuals=isempty(data.t_rv) ? Float64[] : data.rv .- first(rv_predictions(ref,data))
    end
    ranges=Tuple{Float64,Float64}[]
    for b in params.layout.planet_blocks[1:max_kplanet]
        pos=findfirst(==(b.P),params.layout.unfrozen_idx)
        pos===nothing && continue
        lo,hi=bounds(params.layout.unfrozen_priors[pos])
        m=_period_slot_map(ref,b,ref.values)
        _,_,(pl,ph)=_slot_period_range(m,lo,hi)
        (isfinite(pl) && isfinite(ph) && 0<ph && pl<ph) || throw(ArgumentError(
            "fixed informed context requires finite, nonempty period search bounds"))
        max(0.1,pl)<ph && push!(ranges,(max(0.1,Float64(pl)),Float64(ph)))
    end
    ls=PeakCache(); bls=BLSCache()
    if spec.mode===:periods
        ls.periods=copy(spec.periods)
        ls.weights=fill(1/length(ls.periods),length(ls.periods))
        for P in ls.periods
            K,M=isempty(residuals) ? (0.,0.) : _estimate_K_phase(data.t_rv,residuals,1/P,data.t_ref;σ=data.rv_err)
            push!(ls.K_est,K); push!(ls.Mo_est,M)
        end
    elseif !isempty(ranges) && !isempty(residuals)
        # One peak search per distinct prior range; a narrow slot cannot lose
        # its signal to peaks in another slot's wider range.
        for (lo,hi) in unique(ranges)
            ps,ws,ks,ms=_find_peaks(data.t_rv,residuals,lo,hi;t_ref=data.t_ref,σ=data.rv_err)
            for i in eachindex(ps)
                any(p->isapprox(p,ps[i];rtol=1e-8),ls.periods) && continue
                push!(ls.periods,ps[i]); push!(ls.weights,ws[i])
                push!(ls.K_est,ks[i]); push!(ls.Mo_est,ms[i])
            end
        end
        isempty(ls.weights) || (ls.weights ./= sum(ls.weights))
    end
    if joint && spec.mode!==:periods && !isempty(ranges) && !isempty(data.t_phot)
        lo=minimum(first,ranges); hi=maximum(last,ranges)
        bls.periods,bls.weights,bls.depths,bls.t0s,bls.durs=
            _bls_peaks_filtered(ref,data,lo,hi,bls)
    end
    ls.log_periods=log.(ls.periods); ls.calls_since_update=0
    bls.log_periods=log.(bls.periods); bls.calls_since_update=0
    active_names=_reference_active_names(params,k)
    audit=Dict{String,Any}("mode"=>String(spec.mode),"reference_k"=>k,
        "map"=>Dict(n=>ref.values[i] for (i,n) in enumerate(params.layout.names)
            if n in active_names),
        "periods"=>copy(ls.periods),"weights"=>copy(ls.weights),
        "K_est"=>copy(ls.K_est),"Mo_est"=>copy(ls.Mo_est),
        "bls_periods"=>copy(bls.periods),"bls_weights"=>copy(bls.weights),
        "bls_depths"=>copy(bls.depths),"bls_t0s"=>copy(bls.t0s),"bls_durations"=>copy(bls.durs))
    return _InformedProposalCache(Dict{Any,Any}(:reference=>audit,:ls=>ls,:bls=>bls),true)
end

function _reference_active_names(params,k)
    inactive=Set(i for b in params.layout.planet_blocks[(k+1):end] for i in planet_slot_indices(b))
    return Set(n for (i,n) in enumerate(params.layout.names) if !(i in inactive))
end
