# Shared state-exploration evidence for reporting and convergence_stop.
export discrete_state_health, cross_seed_agreement

function _discrete_verdict(c, key)
    p = get(c, "cold_proposed", 0); a = get(c, "cold_accepted", 0)
    P = get(c, "proposed_per_rung", nothing)
    A = get(c, "accepted_per_rung", nothing)
    starts = get(c, "start_states", nothing)
    initial = starts === nothing ? String[] : unique(string.(reduce(vcat, starts; init=Any[])))
    occupancy = get(c, "occupancy", Dict{String,Any}())
    final = get(c, "final_states", String[])
    winner = isempty(occupancy) ? (isempty(final) ? nothing : string(first(final))) :
        string(first(sort!(collect(keys(occupancy)); by=k -> (-occupancy[k], string(k)))))
    arrivals = get(c, "swap_arrivals", Dict{String,Any}())
    hot = A === nothing ? 0 : sum(A[2:end])
    # No production proposals for a disabled variable: do not assess it.
    enabled = get(c, "enabled", p > 0 || (P !== nothing && sum(P) > 0))
    enabled || return nothing
    left = get(c, "left_start", nothing)
    if (A !== nothing && sum(A) == 0 && a == 0 && get(c,"rung_history_complete",true)) || left === false
        verdict = "stuck"
        reason = left === false ? "walkers never left their initial states anywhere in the ladder" :
            "no accepted state switches at any rung"
    elseif a > 0
        verdict = "mixing"
        reason = "accepted $a / $p cold state switches; no minimum acceptance-rate requirement"
    elseif !isempty(initial) && winner !== nothing && !(winner in initial) && hot > 0 &&
           (get(arrivals, winner, 0) > 0 || get(c,"inferred_swap_route",false))
        verdict = "decisive"
        reason = "cold dominant state $winner differs from all initial states $(join(initial, ", ")); $hot hot switches"
        reason *= get(c,"swap_evidence", "recorded") == "inferred" ?
            "; swap route inferred from summary counters and connected ladder (arrival count unavailable)" :
            "; $(arrivals[winner]) recorded swap arrivals in that state"
    else
        verdict = "unverified"
        instruction = key == "planet_switch" ? "run a seed started at another k and compare occupancy" :
            "run a seed started in another state (noise_init_state) and compare occupancy"
        reason = "zero β=1 acceptance; the cold state retains its start or its start/swap route is not verified; $instruction"
    end
    return merge(Dict{String,Any}(c), Dict{String,Any}("verdict"=>verdict,
        "status"=>verdict in ("mixing", "decisive") ? "ok" : "fail",
        "reason"=>reason, "dominant_state"=>winner, "initial_states"=>initial))
end

function _discrete_transition_report(counts)
    states = Dict{String,Any}()
    if counts !== nothing
        for key in ("noise_switch", "planet_switch")
            c = get(counts, key, nothing)
            c === nothing && continue
            r = _discrete_verdict(c, key)
            r === nothing || (states[key] = r)
        end
    end
    return _discrete_report(states)
end

function _discrete_report(states)
    status = all(c["status"] == "ok" for c in values(states)) ? "ok" : "fail"
    verdicts = [c["verdict"] for c in values(states)]
    verdict = "stuck" in verdicts ? "stuck" : "unverified" in verdicts ? "unverified" :
              "decisive" in verdicts ? "decisive" : "mixing"
    reason = join(["$k: $(states[k]["verdict"]) — $(states[k]["reason"])" for k in sort!(collect(keys(states)))], "; ")
    return Dict{String,Any}("status"=>status, "verdict"=>verdict, "states"=>states, "reason"=>reason)
end

function _check_discrete_transitions(counts)
    r = _discrete_transition_report(counts)
    isempty(r["states"]) && return nothing
    details = Pair{String,Float64}[]
    for (key,c) in r["states"]
        for field in ("cold_proposed", "cold_accepted")
            push!(details, "$key.$field"=>Float64(get(c,field,0)))
        end
        for field in ("proposed_per_rung", "accepted_per_rung")
            for (i,n) in enumerate(get(c,field,Int[]))
                push!(details,"$key.$field.$i"=>Float64(n))
            end
        end
    end
    return FitHealthCheck(:discrete_transitions, Symbol(r["status"]), r["reason"], details)
end

# Cold occupancies with uncertainty from time batches, pooling all walkers.
function _discrete_occupancy(M)
    ns, nw = size(M); nb = isqrt(ns)
    occ = Dict{String,Float64}(); se = Dict{String,Float64}()
    for state in unique(M)
        q = count(==(state), M) / length(M)
        batchvar = nb >= 8 ? var([count(==(state), view(M, (fld((b-1)*ns,nb)+1):fld(b*ns,nb), :)) /
            (nw*(fld(b*ns,nb)-fld((b-1)*ns,nb))) for b in 1:nb]) / nb : 0.0
        occ[string(state)] = q
        se[string(state)] = sqrt(max(batchvar, q*(1-q)/ns, 1/ns^2))
    end
    return (; occupancy=occ, occupancy_se=se, n_samples=ns)
end

_td_noise_label(s, labels, idx) = join((labels[i] for i in idx if s.noise_active[i]), "+") |> x -> isempty(x) ? "none" : x
_td_state_label(s, key, labels, idx) = key == "planet_switch" ? string(s.n_planets_active) : _td_noise_label(s, labels, idx)

# Called only at diagnostic/finalization boundaries; it consumes no RNG values.
function _td_discrete_counts(td_states, initial, left, arrivals, labels, idx,
                             noiseP, noiseA, planetP, planetA, cold; planets=true, noise=true)
    nt, nw = size(td_states)
    out = Dict{String,Any}()
    for (key,P,A,on,ci,support) in (("noise_switch",noiseP,noiseA,noise,1,sort!([collect(values(labels)); "none"])),
                                   ("planet_switch",planetP,planetA,planets,3,nothing))
        on || continue
        starts = initial === nothing ? nothing :
            [[_td_state_label(initial[t,w],key,labels,idx) for w in 1:nw] for t in 1:nt]
        out[key] = Dict{String,Any}("enabled"=>true, "cold_proposed"=>cold[ci],
            "cold_accepted"=>cold[ci+1], "proposed_per_rung"=>Int.(P),
            "accepted_per_rung"=>Int.(A), "start_states"=>starts,
            "final_states"=>[_td_state_label(td_states[1,w],key,labels,idx) for w in 1:nw],
            "left_start"=>get(left,key,nothing), "swap_arrivals"=>deepcopy(arrivals[key]),
            "swap_evidence"=>"recorded", "support"=>support,
            "rung_history_complete"=>initial !== nothing,
            "counter_windows"=>"cold: production; per rung and swap arrivals: full run including burn-in")
    end
    return out
end

function _discrete_chain_counts(counts, chains; n_walkers=nothing)
    counts === nothing && hasproperty(chains.info,:discrete_counts) && (counts=chains.info.discrete_counts)
    counts === nothing && return nothing
    out = Dict{String,Any}(string(k)=>(v isa AbstractDict ?
        Dict{String,Any}(string(f)=>deepcopy(x) for (f,x) in v) : deepcopy(v)) for (k,v) in counts)
    hasproperty(chains.info,:n_walkers) && n_walkers === nothing && (n_walkers=chains.info.n_walkers)
    nc = size(chains,3)
    nc == 1 && (n_walkers === nothing || size(chains,1)%n_walkers!=0) && return out
    bywalker(p) = _k_by_walker(round.(Int,_draws(chains,p)), nc, n_walkers)
    cols = names(chains,:parameters)
    if haskey(out,"planet_switch") && :n_planets in cols
        M = string.(round.(Int,bywalker(:n_planets)))
        merge!(out["planet_switch"], Dict(string(k)=>v for (k,v) in pairs(_discrete_occupancy(M))))
    end
    if haskey(out,"noise_switch") && hasproperty(chains.info,:discrete_noise_labels)
        labels = chains.info.discrete_noise_labels
        noises = filter(p->startswith(String(p),"noise_active_"), cols)
        if !isempty(noises)
            mats = [bywalker(p) for p in noises]
            M = [begin
                active = [labels[j] for j in eachindex(mats) if mats[j][s,w] > .5]
                isempty(active) ? "none" : join(active,"+")
            end for s in axes(first(mats),1), w in axes(first(mats),2)]
            merge!(out["noise_switch"], Dict(string(k)=>v for (k,v) in pairs(_discrete_occupancy(M))))
        end
    end
    return out
end

function _state_summary_input(input; config=nothing)
    input isa AbstractDict && return input, config
    path = abspath(input)
    if isdir(path)
        path = isfile(joinpath(path,"summary.json")) ? joinpath(path,"summary.json") : joinpath(path,"out","summary.json")
    end
    summary = JSON3.read(read(path,String), Dict{String,Any})
    if config === nothing
        candidates = [joinpath(dirname(path),"config.json"), joinpath(dirname(dirname(path)),"config.json")]
        cp = get(summary,"config_path", "")
        isempty(cp) || pushfirst!(candidates, isabspath(cp) ? cp : joinpath(dirname(path),cp))
        found = findfirst(isfile,candidates)
        found === nothing || (config=JSON3.read(read(candidates[found],String), Dict{String,Any}))
    end
    return summary, config
end

# The start state a configured noise init state fixes for every walker at every
# temperature, as [[label]], or `nothing` when no single complete exclusive
# group is configured or the label is unknown. Second value: complete group.
function _configured_noise_start(cfg, tc, menu, occ)
    start = get(tc,"noise_init_state",get(menu,"init_state",nothing))
    # A scalar can initialize only ONE of several groups. Marginal
    # member weights represent joint states only for a complete group.
    groups = get(tc,"noise_exclusion_groups",Any[])
    toggle = get(tc,"toggleable",Any[])
    # A server-built `noise_menu` writes no groups to config.json. Its
    # members form ONE exclusive group unless include_nightly adds the
    # NightlyOffset, which sits in groups of its own (default_noise_menu).
    has_menu = cfg !== nothing && haskey(cfg,"noise_menu") && cfg["noise_menu"] isa AbstractDict
    complete_group = if has_menu && isempty(groups)
        get(menu,"include_nightly",false) !== true && !isempty(occ)
    else
        length(groups)==1 && !isempty(toggle) &&
            Set(string.(only(groups)))==Set(string.(toggle))
    end
    start_label = start isa AbstractString ? start :
        start isa AbstractDict && length(start)==1 ? get(start,"1",get(start,1,nothing)) : nothing
    valid_start = start_label isa AbstractString && (start_label=="none" || haskey(occ,start_label))
    return (complete_group && valid_start ? [[String(start_label)]] : nothing), complete_group
end

function _summary_discrete_counts(s, cfg)
    dg = get(s,"diagnostics",Dict()); td = get(get(s,"run_info",Dict()),"transdim",Dict())
    counts = Dict{String,Any}(string(k)=>deepcopy(v) for (k,v) in
        get(dg,"k_transitions",get(td,"k_transitions",Dict{String,Any}())))
    ns = get(dg,"noise_swaps",Dict())
    # New summaries already contain the complete evidence, including actual starts.
    haskey(ns,"discrete_counts") && merge!(counts,deepcopy(ns["discrete_counts"]))
    tc = cfg === nothing ? Dict() : get(cfg,"transdim",Dict())
    tc isa AbstractDict || (tc=Dict())
    menu = cfg === nothing ? Dict() : get(cfg,"noise_menu",Dict())
    menu isa AbstractDict || (menu=Dict())
    n = max(1, get(s,"n_draws_kept",get(td,"n_draws",1)) ÷ max(1,get(td,"n_walkers",1)))
    for key in ("noise_switch","planet_switch")
        c = get(counts,key,nothing)
        c === nothing && continue
        c = Dict{String,Any}(string(k)=>deepcopy(v) for (k,v) in c)
        counts[key] = c
        if get(c,"start_states",nothing) !== nothing
            continue
        elseif haskey(get(ns,"discrete_counts",Dict()),key)
            # Recorded counts without starts: a run resumed from a checkpoint
            # that predates the start record. The configured init state put
            # every walker at every temperature in that state, so it is the start.
            if key == "noise_switch"
                occ = Dict(string(k)=>v["occupancy"] for (k,v) in get(get(s,"model_selection",Dict()),"noise_models",Dict()))
                c["start_states"] = _configured_noise_start(cfg, tc, menu, occ)[1]
            end
            continue
        end
        if key == "noise_switch"
            P = get(dg,"noise_td_proposed",nothing); A = get(dg,"noise_td_accepted",nothing)
            if P === nothing || A === nothing
                kernels = [k for k in ("stale","state","posterior") if haskey(ns,"$(k)_proposed") && haskey(ns,"$(k)_accepted")]
                P = isempty(kernels) ? nothing : sum(ns["$(k)_proposed"] for k in kernels)
                A = isempty(kernels) ? nothing : sum(ns["$(k)_accepted"] for k in kernels)
            end
            c["kernel_counts"] = deepcopy(ns)
            occ = Dict(string(k)=>v["occupancy"] for (k,v) in get(get(s,"model_selection",Dict()),"noise_models",Dict()))
            starts, complete_group = _configured_noise_start(cfg, tc, menu, occ)
            c["marginal_occupancy"] = copy(occ)
            if complete_group
                occ["none"] = max(0.0,1-sum(values(occ)))
            else
                empty!(occ)
            end
            support = complete_group ? sort!(collect(keys(occ))) : nothing
        else
            get(tc,"planets",true) === false && (delete!(counts,key); continue)
            P = get(dg,"planet_birth_proposed",Int[]) + get(dg,"planet_death_proposed",Int[])
            A = get(dg,"planet_birth_accepted",Int[]) + get(dg,"planet_death_accepted",Int[])
            isempty(P) && (P=nothing; A=nothing)
            occ = get(td,"occupancy",Dict())
            starts = nothing # Random initial k cannot be reconstructed from a production trace.
            support = nothing
        end
        P === nothing || (c["proposed_per_rung"]=P; c["accepted_per_rung"]=A)
        c["counter_windows"]="cold: production; per rung: full run including burn-in"
        c["start_states"]=starts; c["occupancy"]=occ; c["n_samples"]=n; c["support"]=support
        winner = isempty(occ) ? nothing : first(sort!(collect(keys(occ));by=k->(-occ[k],string(k))))
        # Aggregate occupancy establishes a dominant state, not the final
        # individual walker states of a legacy run.
        c["final_states"] = String[]
        c["final_state_evidence"] = "not recorded; dominant state derived from occupancy"
        swaps = get(dg,"acceptance_swap",get(get(s,"sampler",Dict()),"acceptance_swap",Float64[]))
        inferred = get(c,"cold_accepted",0)==0 && A !== nothing && sum(A[2:end])>0 &&
            !isempty(swaps) && all(>(0),swaps) && starts !== nothing && winner != only(only(starts))
        c["swap_arrivals"] = Dict{String,Int}()
        c["inferred_swap_route"] = inferred
        c["swap_acceptance_per_link"] = swaps
        c["swap_evidence"]="inferred"
    end
    return counts
end

"""
    discrete_state_health(summary_or_run; config=nothing)

Evaluate noise/k exploration from summary counters, starts and swap evidence,
without loading chains. A directory may contain summary.json or out/summary.json.
Legacy summaries use an adjacent config.json when initial states were not saved.
Returns a dictionary with status, verdict, reason and per-state evidence. This
checks discrete exploration only; occupancy/continuous health remains independent.
"""
function discrete_state_health(input; config=nothing)
    s,cfg = _state_summary_input(input;config)
    return _discrete_transition_report(_summary_discrete_counts(s,cfg))
end

"""
    cross_seed_agreement(summary_paths_or_run_dirs; nsigma=3.0)

Compare occupancies of runs with different initial states using combined
batch-means/binomial errors. Returns pass, comparisons (with numbers), and runs
(with discrete verdicts). Only unverified runs with an agreeing decisive/mixing
companion can be upgraded. Stuck runs and other fit-health failures are not
cleared. Inputs may also be summary dictionaries; files are never modified.
"""
function cross_seed_agreement(inputs; nsigma::Real=3.0)
    isfinite(nsigma) && nsigma>0 || throw(ArgumentError("nsigma must be finite and positive"))
    parsed = [_state_summary_input(s) for s in inputs]
    runs = [discrete_state_health(s;config=cfg) for (s,cfg) in parsed]
    occupancy_failures = Dict{String,Any}[]
    for (i,(s,_)) in enumerate(parsed)
        checks = get(get(s,"fit_health",Dict()),"checks",Dict())
        td = get(get(s,"run_info",Dict()),"transdim",Dict())
        for check in (get(checks,"occupancy_stationarity",nothing),get(td,"occupancy_stationarity",nothing))
            check isa AbstractDict && get(check,"status","")=="fail" || continue
            push!(occupancy_failures,Dict("run"=>i,"reason"=>get(check,"message","occupancy stationarity failed")))
            break
        end
    end
    comparisons = Dict{String,Any}[]
    supported = Set{Tuple{Int,String}}()
    covered = Set{Tuple{Int,String}}()
    for i in eachindex(runs), j in (i+1):length(runs)
        for key in intersect(keys(runs[i]["states"]),keys(runs[j]["states"]))
            a=runs[i]["states"][key]; b=runs[j]["states"][key]
            ia=a["initial_states"]; ib=b["initial_states"]
            (isempty(ia) || isempty(ib) || !isdisjoint(ia,ib)) && continue
            oa=get(a,"occupancy",Dict()); ob=get(b,"occupancy",Dict())
            (isempty(oa) || isempty(ob)) && continue
            sa=get(a,"support",nothing); sb=get(b,"support",nothing)
            compatible=sa===nothing || sb===nothing || sa==sb
            pairpass=compatible
            for state in sort!(collect(union(keys(oa),keys(ob))))
                pa=get(oa,state,0.0); pb=get(ob,state,0.0)
                na=max(1,get(a,"n_samples",1)); nb=max(1,get(b,"n_samples",1))
                sea=max(get(get(a,"occupancy_se",Dict()),state,0.0),sqrt(pa*(1-pa)/na),1/na)
                seb=max(get(get(b,"occupancy_se",Dict()),state,0.0),sqrt(pb*(1-pb)/nb),1/nb)
                se=hypot(sea,seb); delta=abs(pa-pb)
                pass=compatible && delta<=nsigma*se
                pairpass &= pass
                push!(comparisons,Dict("run_a"=>i,"run_b"=>j,"variable"=>key,"state"=>state,
                    "occupancy_a"=>pa,"occupancy_b"=>pb,"se_a"=>sea,"se_b"=>seb,
                    "n_samples_a"=>na,"n_samples_b"=>nb,"difference"=>delta,
                    "combined_se"=>se,"threshold"=>nsigma*se,"pass"=>pass))
            end
            push!(covered,(i,key),(j,key))
            if pairpass
                b["verdict"] in ("decisive","mixing") && push!(supported,(i,key))
                a["verdict"] in ("decisive","mixing") && push!(supported,(j,key))
            end
        end
    end
    agreement = !isempty(comparisons) && all(c["pass"] for c in comparisons) && isempty(occupancy_failures)
    if agreement
        for (i,key) in supported
            c=runs[i]["states"][key]
            c["verdict"]=="unverified" || continue
            c["original_verdict"]="unverified"; c["verdict"]="decisive"; c["status"]="ok"
            c["reason"]="verified by cross-seed occupancy agreement from a different initial state within $nsigma combined standard errors"
        end
    end
    runs=[_discrete_report(r["states"]) for r in runs]
    pass=agreement && all(r["status"]=="ok" for r in runs)
    return Dict("pass"=>pass,"status"=>pass ? "ok" : "fail","nsigma"=>nsigma,
        "reason"=>pass ? "different starts agree within occupancy error" :
            "occupancy disagreement, stuck/unverified run, or missing different-start comparison",
        "comparisons"=>comparisons,"runs"=>runs,"occupancy_failures"=>occupancy_failures)
end
