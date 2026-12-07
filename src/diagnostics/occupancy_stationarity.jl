# Stationarity of discrete model weights. Unlike active-parameter masks, these
# indicators retain every draw and every walker, including frozen walkers.
using Statistics: var

const _OCCUPANCY_HALVES_NSIGMA = 3.0

# Classical split R-hat is sufficient for binary indicators (rank transforms
# are affine on their two values). Keep zero-variance walkers in W AND B.
function _occupancy_rhat(ind::AbstractMatrix)
    n, nw = size(ind)
    h = n ÷ 2
    h >= 2 || return Inf
    means = Float64[]
    variances = Float64[]
    for w in 1:nw, rows in (1:h, (n - h + 1):n)
        x = view(ind, rows, w)
        push!(means, mean(x))
        push!(variances, var(x; corrected = true))
    end
    W = mean(variances)
    B_over_n = var(means; corrected = true)
    W == 0 && return B_over_n == 0 ? 1.0 : Inf
    return sqrt((h - 1) / h + B_over_n / W)
end

# Delta-method variance of log(p_hi/p_lo) from nonoverlapping time batches.
# Average ALL walkers together within each batch: treating correlated walkers
# as independent replicates would understate the error. sqrt(n_steps) batch
# lengths grow with the run; require at least eight batches in EACH half.
function _occupancy_logratio_half(M, hi, lo)
    n, nw = size(M)
    nb = isqrt(n)
    nb >= 8 || return nothing
    ph = count(==(hi), M) / length(M)
    pl = count(==(lo), M) / length(M)
    (ph > 0 && pl > 0) || return nothing
    influence = Vector{Float64}(undef, nb)
    for b in 1:nb
        rows = (fld((b - 1) * n, nb) + 1):fld(b * n, nb)
        batch = view(M, rows, :)
        influence[b] = (count(==(hi), batch) / ph - count(==(lo), batch) / pl) / length(batch)
    end
    return (; log_ratio = log(ph / pl), variance = var(influence; corrected = true) / nb,
              n_batches = nb)
end

function _occupancy_stationarity(k, noise; max_k = nothing,
                                 rhat_max = _FIT_HEALTH_LIMITS.rhat_max)
    details = Pair{String, Float64}["rhat_max" => rhat_max,
        "halves_nsigma_max" => _OCCUPANCY_HALVES_NSIGMA]
    problems = String[]
    unvisited = String[]
    function indicator!(label, ind)
        cnt = count(ind)
        push!(details, "$label.n_draws" => Float64(cnt))
        rh = _occupancy_rhat(ind)
        push!(details, "$label.rhat" => rh)
        walker_rhat = maximum(w -> _occupancy_rhat(view(ind, :, w:w)), axes(ind, 2))
        push!(details, "$label.max_walker_rhat" => walker_rhat)
        # Compare each walker with the others using time-batch uncertainty.
        # A binomial floor also handles constant batches without pseudocounts.
        n,nw=size(ind); nb=isqrt(n)
        if nw>1 && nb>=8
            batches=[mean(view(ind,(fld((b-1)*n,nb)+1):fld(b*n,nb),w))
                     for b in 1:nb,w in 1:nw]
            for w in 1:nw
                own=view(batches,:,w)
                rest=(vec(sum(batches;dims=2)).-own)./(nw-1)
                delta=abs(mean(own)-mean(rest))
                pooled=mean(ind)
                variance=max(var(own)/nb+var(rest)/nb,
                    pooled*(1-pooled)/n*(1+1/(nw-1)),1/n^2)
                z=delta/sqrt(variance)
                if z>4
                    push!(problems,"$label walker $w occupancy differs from the other walkers by $(round(z;digits=2)) batch-means/binomial standard errors > 4")
                end
            end
        end
        cnt == 0 && push!(unvisited, label)
        if !isfinite(rh) || rh > rhat_max
            push!(problems, "$label split/between-walker R-hat=$(round(rh; digits = 4)) > $rhat_max (or undefined)")
        end
        if !isfinite(walker_rhat) || walker_rhat > rhat_max
            push!(problems, "$label worst per-walker split R-hat=$(round(walker_rhat; digits = 4)) > $rhat_max (or undefined)")
        end
    end
    if k !== nothing
        K = max_k === nothing ? maximum(k) : max(Int(max_k), maximum(k))
        for j in 0:K
            indicator!("k=$j", k .== j)
        end
        n = size(k, 1)
        h = n ÷ 2
        for lo in 0:(K - 1)
            hi = lo + 1
            # No pseudocounts: an unvisited model gives a bound, not a measured
            # ln B. It must not manufacture either a stable or infinite ratio.
            (any(==(lo), k) && any(==(hi), k)) || continue
            label = "ln_ratio=$hi:$lo"
            a = _occupancy_logratio_half(view(k, 1:h, :), hi, lo)
            b = _occupancy_logratio_half(view(k, (n - h + 1):n, :), hi, lo)
            if a === nothing || b === nothing
                push!(problems, "$label cannot be assessed: missing count in one half or fewer than 8 time batches per half")
                continue
            end
            se = sqrt(a.variance + b.variance)
            delta = b.log_ratio - a.log_ratio
            z = se > 0 ? abs(delta) / se : (delta == 0 ? 0.0 : Inf)
            append!(details, ["$label.first_half" => a.log_ratio,
                "$label.second_half" => b.log_ratio, "$label.difference" => delta,
                "$label.difference_se" => se, "$label.difference_sigma" => z,
                "$label.batches_per_half" => Float64(a.n_batches)])
            if !isfinite(z) || z > _OCCUPANCY_HALVES_NSIGMA
                push!(problems, "$label halves $(round(a.log_ratio; digits = 4)) → $(round(b.log_ratio; digits = 4)); |Δ|=$(round(abs(delta); digits = 4)), batch-means SE=$(round(se; digits = 4)) ($(round(z; digits = 2))σ > $(_OCCUPANCY_HALVES_NSIGMA)σ)")
            end
        end
    end
    for (label, ind) in noise
        indicator!(label, ind)
    end
    note = isempty(unvisited) ? "" : "; unvisited: " * join(unvisited, ", ") *
        " (weights/adjacent ln B unestimated; no pseudocounts)"
    msg = isempty(problems) ?
        "occupancy stationarity screen passed: indicator split/between-walker R-hat ≤ $rhat_max; measured adjacent log p(k) ratio halves agree within $(_OCCUPANCY_HALVES_NSIGMA) batch-means standard errors" :
        "NOT converged: model occupancy is moving or insufficiently mixed — " * join(problems, "; ") *
        ". Continue sampling (run longer), inspect per-walker k/noise traces, and compare independent starts before quoting model weights or ln B"
    return FitHealthCheck(:occupancy_stationarity, isempty(problems) ? :ok : :fail,
                          msg * note, details)
end

function _check_occupancy_stationarity(chains; n_walkers = nothing, max_k = nothing,
                                      ensemble = false, check_occupancy = nothing,
                                      rhat_max = _FIT_HEALTH_LIMITS.rhat_max)
    check_occupancy === false && return nothing
    cols = names(chains, :parameters)
    noises = filter(p -> startswith(String(p), "noise_active_"), cols)
    (:n_planets in cols || !isempty(noises)) || return nothing
    n_walkers === nothing && hasproperty(chains.info, :n_walkers) &&
        (n_walkers = chains.info.n_walkers)
    # Fixed PT also emits a constant n_planets column. Without an explicit
    # trans-dim request/layout, that bookkeeping alone must not change its
    # historical health screen. Real flat trans-dim ensembles carry metadata.
    if check_occupancy === nothing && n_walkers === nothing && isempty(noises)
        np = _draws(chains, :n_planets)
        (isempty(np) || all(==(first(np)), np)) && return nothing
    end
    nc = size(chains, 3)
    max_k === nothing && (max_k = count(p -> startswith(String(p), "planet_active_"), cols))
    if ensemble && nc == 1 && n_walkers === nothing
        return FitHealthCheck(:occupancy_stationarity, :fail,
            "NOT converged: occupancy needs per-walker traces; supply n_walkers for this flat ensemble")
    end
    if nc == 1 && n_walkers !== nothing &&
       (n_walkers < 1 || size(chains, 1) % n_walkers != 0)
        return FitHealthCheck(:occupancy_stationarity, :fail,
            "NOT converged: occupancy walker layout is invalid; supply the recorded n_walkers")
    end
    bywalker(p) = _k_by_walker(round.(Int, _draws(chains, p)), nc, n_walkers)
    k = :n_planets in cols ? bywalker(:n_planets) : nothing
    noise = [String(p) => (bywalker(p) .== 1) for p in noises]
    return _occupancy_stationarity(k, noise; max_k, rhat_max)
end

# Preserve the parameter-only result bit for bit for fixed-dimensional chains.
function _with_occupancy_convergence(health, occupancy)
    (occupancy === nothing || occupancy.status === :ok) && return health
    return FitHealthCheck(:convergence, :fail,
        (health.status === :ok ? "" : health.message * "; ") * occupancy.message,
        [health.details; occupancy.details])
end

_occupancy_check_dict(c) = Dict{String, Any}("status" => String(c.status),
    "message" => c.message, "details" => Dict(c.details))

# The runner knows whether a constant k is a fixed model or a trans-dim run
# that stayed in one state. Unordered nested resamples have no time axis.
function _occupancy_request(cfg, engine)
    engine == "daedalus" && return false
    engine in ("transdim_pt_emcee", "rjmcmc", "moms") && return true
    td = cfg isa AbstractDict ? _get(cfg, :transdim; default = nothing) : nothing
    return td !== nothing && td !== false ? true : nothing
end

# Zero accepts fail as soon as a cold proposal has been made. With >=1000
# cold proposals, rates below 0.001 fail too. Report raw counts, never rounding.
function _check_discrete_transitions(counts)
    counts === nothing && return nothing
    problems=String[]; details=Pair{String,Float64}[]
    for key in ("noise_switch","noise_state_switch","planet_switch")
        c=get(counts,key,nothing)
        c === nothing && continue
        p=get(c,"cold_proposed",0); a=get(c,"cold_accepted",0)
        append!(details,["$key.cold_proposed"=>Float64(p),"$key.cold_accepted"=>Float64(a)])
        p>0 && (a==0 || (p>=1000 && a/p<0.001)) && push!(problems,
            "$key β=1 accepted $a / $p proposals (minimum rate 0.001 after 1000 proposals)")
    end
    isempty(details) && return nothing
    return FitHealthCheck(:discrete_transitions,isempty(problems) ? :ok : :fail,
        isempty(problems) ? "cold model-transition acceptance screen passed" :
            "NOT converged: " * join(problems,"; "),details)
end

function _with_discrete_convergence(health,counts)
    c=_check_discrete_transitions(counts)
    return _with_occupancy_convergence(health,c)
end
