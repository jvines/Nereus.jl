# Reddemcee-style evidence estimators for PT.
#
# Three estimators, all driven by per-temperature accumulators populated
# by `_sample_pt_transdim`. Refs:
#
#   Peña & Jenkins 2026, A&A 706 A323 ("Closing the evidence gap:
#   reddemcee"), arXiv:2509.24870. Equations cited below.
#
# - ti_plus     : Curvature-aware TI. PCHIP-interpolate ⟨log L⟩(β) on the
#                 PT inverse-temperature ladder and integrate the smooth
#                 curve analytically over each Hermite segment. Estimate
#                 discretization error by Richardson-extrapolating on a
#                 coarse ladder (every other β).
#
# - ss_plus     : Geometric-bridge stepping stones (Eq. 22). At pair
#                 (k, k+1) with Δβ = β_{k+1} - β_k:
#                   r_k = E_{β_k}[L^{Δβ/2}] / E_{β_{k+1}}[L^{-Δβ/2}]
#                 Both expectations are streamed via logsumexp; halving
#                 the exponent reduces variance vs the one-leg standard SS.
#
# - hybrid      : H+ (Eq. 23-24). Find β* = first interior knot where
#                 the integrand satisfies 2 U_k ≥ U_{k+1} (rectangular
#                 area dominates triangular). Use TI+ on [0, β*] and
#                 SS+ on [β*, 1] and add.
#
# All three operate on an `EvidenceAccumulator` that the sampler updates
# once per (post-warmup) iteration. Memory cost: O(n_chains), bounded independently
# of n_iter (at most 128 chronological batches).

"""
    EvidenceAccumulator

Per-inverse-temperature accumulators for reddemcee-style log-Z estimators.
Memory is O(n_chains), independent of iteration count.

Fields:
- `n`           : per-β count of accumulated samples
- `sum_logL`    : per-β running sum of `log L` → mean from this and n
- `sum_logL2`   : per-β running sum of `(log L)^2` → variance from these
- `ss_lse_fwd`  : per-pair running logsumexp of  Δβ_k/2 · log L_k (chain k)
- `ss_lse_bwd`  : per-pair running logsumexp of −Δβ_k/2 · log L_{k+1} (chain k+1)
- `started`     : whether any update has been made (prevents 0/0)
"""
mutable struct EvidenceAccumulator
    n::Vector{Int}
    sum_logL::Vector{Float64}
    sum_logL2::Vector{Float64}
    ss_lse_fwd::Vector{Float64}
    ss_lse_bwd::Vector{Float64}
    started::Bool
    n_nonfinite::Vector{Int}      # dropped draws per rung — see update_evidence!
    ss_lse::Vector{Float64}       # ordinary SS, expectation at the hotter rung
    head_origin::Float64         # origin for stable hottest-rung centered powers
    head_sums::Vector{Float64}    # sums of (log L - origin)^j, j = 1:4
    head_n::Int
    head_lse::Float64         # log sum exp(-beta_min * log L), remainder check
    n_updates::Int
    blocks::Vector{EvidenceAccumulator} # bounded chronological batch summaries
    block_size::Int
    keep_blocks::Bool
end

function EvidenceAccumulator(n_chains::Int; keep_blocks::Bool = true)
    n_pairs = max(0, n_chains - 1)
    return EvidenceAccumulator(
        zeros(Int, n_chains),
        zeros(Float64, n_chains),
        zeros(Float64, n_chains),
        fill(-Inf, n_pairs),
        fill(-Inf, n_pairs),
        false,
        zeros(Int, n_chains),
        fill(-Inf, n_pairs), NaN, zeros(4), 0, -Inf, 0,
        EvidenceAccumulator[], 32, keep_blocks,
    )
end

# Explicit versioned payloads keep checkpoint field additions from changing
# Julia's implicit struct layout. Read the original seven-field PT payload too;
# its missing evidence statistics cannot be reconstructed from sums of log L.
function Serialization.serialize(s::Serialization.AbstractSerializer, a::EvidenceAccumulator)
    Serialization.serialize_cycle(s,a) && return
    Serialization.serialize_type(s,EvidenceAccumulator,true)
    fields = (;(f=>getfield(a,f) for f in fieldnames(EvidenceAccumulator))...)
    Serialization.serialize(s,(;version=2,fields))
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{EvidenceAccumulator})
    a = EvidenceAccumulator(0)
    Serialization.deserialize_cycle(s,a)
    payload = Serialization.deserialize(s)
    if payload isa NamedTuple && get(payload,:version,0)==2
        for f in fieldnames(EvidenceAccumulator)
            setfield!(a,f,getproperty(payload.fields,f))
        end
    elseif payload isa Vector{Int}
        # Pre-head accumulator: n, sum_logL, sum_logL2, forward/backward sums,
        # started, n_nonfinite. Restore sampling state without inventing moments.
        a.n = payload
        for f in (:sum_logL,:sum_logL2,:ss_lse_fwd,:ss_lse_bwd,:started,:n_nonfinite)
            setfield!(a,f,Serialization.deserialize(s))
        end
        a.ss_lse = fill(a.started ? NaN : -Inf,max(0,length(a.n)-1))
        a.head_n = a.started ? -1 : 0
        a.head_lse = a.started ? NaN : -Inf
        a.n_updates = maximum(a.n;init=0)
    else
        throw(ArgumentError("unsupported PT evidence checkpoint payload"))
    end
    a
end

"""Numerically stable log(exp(a) + exp(b)) — defensive against -Inf."""
@inline function _logaddexp(a::Float64, b::Float64)
    a == -Inf && return b
    b == -Inf && return a
    m = max(a, b)
    return m + log1p(exp(-abs(a - b)))
end

"""
    update_evidence!(acc, log_L_per_chain, betas)

Streaming update. `log_L_per_chain[k]` is the current log-likelihood of
the replica at temperature `betas[k]`. Call once per iteration after
warmup.
"""
function update_evidence!(acc::EvidenceAccumulator,
                          log_L_per_chain::AbstractVector{<:Real},
                          betas::AbstractVector{<:Real})
    n_chains = length(betas)
    @assert length(log_L_per_chain) == n_chains
    acc.started = true
    acc.n_updates += 1
    if !isempty(betas)
        hot = argmin(betas)
        L = Float64(log_L_per_chain[hot])
        if isfinite(L) && acc.head_n >= 0
            acc.head_n == 0 && (acc.head_origin = L)
            x = L - acc.head_origin
            acc.head_n += 1
            acc.head_lse = _logaddexp(acc.head_lse,-Float64(betas[hot])*L)
            xp = x
            for j in 1:4
                acc.head_sums[j] += xp
                xp *= x
            end
        end
    end
    @inbounds for k in 1:n_chains
        L = Float64(log_L_per_chain[k])
        # SKIP non-finite draws. A single -Inf (a replica seeded or pushed out of
        # support) otherwise lands in sum_logL and makes that rung's mean -Inf for
        # the rest of the run, which propagates to TI/TI+/SS+/H+ as -Inf or NaN.
        # Counting it in acc.n as well would bias the mean toward the rejected
        # region, so the draw is dropped from both and tallied separately.
        if isfinite(L)
            acc.n[k]         += 1
            acc.sum_logL[k]  += L
            acc.sum_logL2[k] += L * L
        else
            acc.n_nonfinite[k] += 1
        end
    end
    # The stepping-stone sums drop the same draws, so each still matches the
    # count `ss_plus` divides it by (acc.n of its rung). Kept, a -Inf log L
    # makes ±Δβ/2 · log L = +Inf on one side of the pair, whichever way the
    # ladder runs, and the second such draw turns the sum NaN.
    @inbounds for k in 1:(n_chains - 1)
        hot = betas[k] < betas[k+1] ? k : k+1
        Lhot = Float64(log_L_per_chain[hot])
        isfinite(Lhot) && (acc.ss_lse[k] = _logaddexp(acc.ss_lse[k],
                                            abs(betas[k+1]-betas[k])*Lhot))
        dβ_half = (betas[k+1] - betas[k]) / 2
        L_k     = Float64(log_L_per_chain[k])
        L_k1    = Float64(log_L_per_chain[k+1])
        isfinite(L_k) &&
            (acc.ss_lse_fwd[k] = _logaddexp(acc.ss_lse_fwd[k],  dβ_half * L_k))
        isfinite(L_k1) &&
            (acc.ss_lse_bwd[k] = _logaddexp(acc.ss_lse_bwd[k], -dβ_half * L_k1))
    end
    if acc.keep_blocks
        if isempty(acc.blocks) || acc.blocks[end].n_updates >= acc.block_size
            _compact_evidence_blocks!(acc; limit = 127)
            push!(acc.blocks, EvidenceAccumulator(n_chains; keep_blocks = false))
        end
        update_evidence!(acc.blocks[end], log_L_per_chain, betas)
    end
    return acc
end

# Merge sufficient statistics without replaying draws or touching any RNG.
function _merge_evidence!(out::EvidenceAccumulator, a::EvidenceAccumulator)
    if a.head_n < 0 || out.head_n < 0
        out.head_n = -1
    elseif a.head_n > 0
        out.head_n == 0 && (out.head_origin = a.head_origin)
        δ = a.head_origin - out.head_origin
        for j in 1:4
            out.head_sums[j] += a.head_n*δ^j +
                sum(binomial(j,k)*δ^(j-k)*a.head_sums[k] for k in 1:j)
        end
        out.head_n += a.head_n
    end
    out.head_lse = _logaddexp(out.head_lse,a.head_lse)
    out.n .+= a.n
    out.sum_logL .+= a.sum_logL
    out.sum_logL2 .+= a.sum_logL2
    out.n_nonfinite .+= a.n_nonfinite
    out.ss_lse .= _logaddexp.(out.ss_lse, a.ss_lse)
    out.ss_lse_fwd .= _logaddexp.(out.ss_lse_fwd, a.ss_lse_fwd)
    out.ss_lse_bwd .= _logaddexp.(out.ss_lse_bwd, a.ss_lse_bwd)
    out.started |= a.started
    out.n_updates += a.n_updates
    out
end

function _compact_evidence_blocks!(acc; limit = 128)
    while length(acc.blocks) > limit
        b = EvidenceAccumulator[]
        for i in 1:2:length(acc.blocks)
            a = acc.blocks[i]
            i < length(acc.blocks) && _merge_evidence!(a, acc.blocks[i+1])
            push!(b,a)
        end
        acc.blocks = b
        acc.block_size *= 2
    end
end

# Weighted batch-means SE. Equal batches give std(batch means)/sqrt(n_batch).
# Growing batches retain serial and between-walker dependence in recording order.
function _batch_se(values, counts)
    length(values) >= 2 || return Inf
    w = counts ./ sum(counts)
    μ = sum(w .* values)
    sqrt(sum(w.^2 .* (values .- μ).^2) / (1-sum(abs2,w)))
end

function _head_cumulants(acc)
    acc.head_n > 0 || return fill(NaN,4)
    r = acc.head_sums ./ acc.head_n
    μ = r[1]
    v = max(0.0, r[2]-μ^2)
    [acc.head_origin+μ, v, r[3]-3μ*r[2]+2μ^3,
     r[4]-4μ*r[3]+6μ^2*r[2]-3μ^4-3v^2]
end

const _ZERO_HEAD = (log_z=0.0, se=0.0, beta_min=0.0, order=0,
                    method="none", upper_bound=0.0, omitted_term=0.0, mc_se=0.0, why="")

function _head_expansion(β::Real, κ, errors; remainder_check=NaN, remainder_se=0.0)
    β == 0 && return _ZERO_HEAD
    terms = [β*κ[1], -β^2*κ[2]/2, β^3*κ[3]/6, -β^4*κ[4]/24]
    ses = abs.([β, β^2/2, β^3/6, β^4/24] .* errors)
    upper = terms[1]
    if !all(isfinite,terms)
        return (log_z=NaN, se=Inf, beta_min=Float64(β), order=0, method="invalid",
                upper_bound=upper, omitted_term=Inf, mc_se=Inf,
                why="non-finite hottest-rung cumulants")
    end
    # Ignore fluctuations below the MC resolution when checking decrease.
    decreasing = all(abs(terms[j+1]) <= abs(terms[j]) + ses[j]+ses[j+1] for j in 2:3)
    order = 3
    for j in 1:2
        if abs(terms[j+1]) <= sum(ses[1:j])
            order = j
            break
        end
    end
    value = sum(terms[1:order])
    mc = sum(ses[1:3])
    omitted = abs(terms[order+1])
    # Use the observed correction ratios as a remainder estimate, not a
    # rigorous bound on unobserved cumulants. tempered_head also checks the
    # complete empirical reverse-weight transform to catch vanishing cumulants.
    ratio = abs(terms[3]) > 0 ? (4/3)*abs(terms[4]/terms[3]) : 0.0
    if decreasing && ratio < 1
        omitted /= 1-ratio
    elseif omitted > mc
        decreasing = false
    end
    if !decreasing || value > upper
        return (log_z=upper, se=Inf, beta_min=Float64(β), order=1,
                method="monotonicity_bound", upper_bound=upper,
                omitted_term=Inf, mc_se=ses[1],
                why="head expansion is not decreasing or violates monotonicity; " *
                    "using the one-sided head <= beta_min * mean(log L) bound; " *
                    "no finite lower bound is available, so the head error is unbounded")
    end
    why = ""
    if isfinite(remainder_check)
        residual = abs(value-remainder_check)
        residual > max(omitted,mc) && (why = "head truncation error enlarged by the empirical reverse-weight check")
        omitted = max(omitted,residual)
        mc = max(mc,remainder_se)
    end
    omitted += 16eps(Float64)*max(abs(value),abs(upper))
    (log_z=value, se=mc+omitted, beta_min=Float64(β), order=order,
     method="cumulant", upper_bound=upper, omitted_term=omitted, mc_se=mc, why=why)
end

function tempered_head(acc::EvidenceAccumulator, betas)
    isempty(betas) && return _head_expansion(NaN, fill(NaN,4), fill(Inf,4))
    β = minimum(betas)
    if acc.head_n < 0
        why = "legacy checkpoint lacks hottest-rung cumulants and ordinary SS statistics; " *
              "ordinary SS is unavailable"
        β == 0 && return merge(_ZERO_HEAD,(;why))
        hot = argmin(betas)
        upper = β*acc.sum_logL[hot]/max(1,acc.n[hot])
        return (log_z=upper,se=Inf,beta_min=Float64(β),order=1,
                method="monotonicity_bound",upper_bound=upper,
                omitted_term=Inf,mc_se=Inf,why=why * "; using the one-sided head bound with unbounded error")
    end
    β == 0 && return _ZERO_HEAD
    κ = _head_cumulants(acc)
    batches = filter(b -> b.head_n > 0, acc.blocks)
    # Delta-method influence functions of mean, variance and third cumulant.
    influences = [Float64[] for _ in 1:4]
    for b in batches
        δ = b.head_origin-κ[1]
        r = b.head_sums ./ b.head_n
        c = [δ^j + sum(binomial(j,k)*δ^(j-k)*r[k] for k in 1:j) for j in 1:4]
        push!(influences[1], c[1])
        push!(influences[2], c[2]-κ[2])
        push!(influences[3], c[3]-κ[3]-3κ[2]*c[1])
        push!(influences[4], c[4]-3κ[2]^2-κ[4]-4κ[3]*c[1]-6κ[2]*(c[2]-κ[2]))
    end
    errors = [_batch_se(v,[b.head_n for b in batches]) for v in influences]
    reverse = -(acc.head_lse-log(max(1,acc.head_n)))
    reverse_influence = [exp(b.head_lse-log(b.head_n)-acc.head_lse+log(acc.head_n))-1
                         for b in batches]
    reverse_se = _batch_se(reverse_influence,[b.head_n for b in batches])
    _head_expansion(β,κ,errors;remainder_check=reverse,remainder_se=reverse_se)
end

# Delta-method SE for the whole stepping-stone sum. Batch influences retain
# cross-stone covariance (each rung participates in two SS+ ratios).
function _stone_se(acc, betas; geometric=false)
    acc.head_n < 0 && return Inf  # legacy history lacks chronological batches
    vals = Float64[]; counts = Int[]
    for b in acc.blocks
        all(>(0),b.n) || continue
        v = 0.0
        for k in 1:length(betas)-1
            if geometric
                v += exp(b.ss_lse_fwd[k]-log(b.n[k])-acc.ss_lse_fwd[k]+log(acc.n[k])) -
                     exp(b.ss_lse_bwd[k]-log(b.n[k+1])-acc.ss_lse_bwd[k]+log(acc.n[k+1]))
            else
                hot = betas[k] < betas[k+1] ? k : k+1
                v += exp(b.ss_lse[k]-log(b.n[hot])-acc.ss_lse[k]+log(acc.n[hot]))-1
            end
        end
        push!(vals,v); push!(counts,b.n_updates)
    end
    _batch_se(vals,counts)
end

function stepping_stone(acc::EvidenceAccumulator, betas; include_head=true)
    length(betas) >= 2 && acc.started || return (NaN,Inf)
    z = sum(acc.ss_lse[k]-log(max(1,acc.n[betas[k]<betas[k+1] ? k : k+1]))
            for k in 1:length(betas)-1)
    h = include_head ? tempered_head(acc,betas) : _ZERO_HEAD
    (z+h.log_z, _stone_se(acc,betas)+h.se)
end

# ---------------------------------------------------------------------
# Standard TI (trapezoidal) — kept as a reference / sanity check.
# ---------------------------------------------------------------------

"""
    ti_trapezoidal(mean_logL, betas) -> log_Z

Standard thermodynamic integration with the trapezoidal rule (reddemcee
Eq. 5). Used as the baseline and as the building block for H+ when
applied to a sub-range.
"""
function ti_trapezoidal(mean_logL::AbstractVector{<:Real},
                          betas::AbstractVector{<:Real})
    n = length(betas)
    n < 2 && return 0.0
    @assert length(mean_logL) == n
    # See _pchip_integral: integrate ascending in β so logZ has the right
    # sign for the DESCENDING PT ladder (β: 1→0).
    b = betas; m = mean_logL
    if betas[1] > betas[end]
        p = sortperm(collect(Float64, betas))
        b = collect(Float64, betas)[p]; m = collect(Float64, mean_logL)[p]
    end
    log_z = 0.0
    @inbounds for k in 1:(n - 1)
        dβ = b[k+1] - b[k]
        log_z += dβ * (m[k] + m[k+1]) / 2
    end
    return log_z
end

# ---------------------------------------------------------------------
# PCHIP — monotonicity-preserving cubic Hermite (Fritsch & Carlson 1980).
# We need the analytic integral over each segment, not pointwise values,
# so we implement the slope rule and the closed-form Hermite integral
# directly instead of pulling in Interpolations.jl. ~30 LOC.
# ---------------------------------------------------------------------

"""
    _pchip_derivatives(x, y) -> derivs

Compute Fritsch-Carlson monotonic Hermite derivatives at each knot.
Equivalent to scipy's `PchipInterpolator`. Output has same length as x.
"""
function _pchip_derivatives(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    @assert n == length(y) && n ≥ 2
    d = zeros(Float64, n)
    if n == 2
        d[1] = d[2] = (y[2] - y[1]) / (x[2] - x[1])
        return d
    end
    h = [x[k+1] - x[k]      for k in 1:(n-1)]
    Δ = [(y[k+1] - y[k]) / h[k] for k in 1:(n-1)]
    # Interior knots: Brodlie / Fritsch-Carlson weighted harmonic mean.
    for k in 2:(n-1)
        if Δ[k-1] * Δ[k] > 0
            w1 = 2*h[k] + h[k-1]
            w2 = h[k]   + 2*h[k-1]
            d[k] = (w1 + w2) / (w1/Δ[k-1] + w2/Δ[k])
        else
            d[k] = 0.0  # local extremum: zero slope preserves monotonicity
        end
    end
    # Endpoints: 3-point one-sided formula, clipped for monotonicity.
    d[1] = ((2*h[1] + h[2]) * Δ[1] - h[1] * Δ[2]) / (h[1] + h[2])
    if sign(d[1]) != sign(Δ[1])
        d[1] = 0.0
    elseif sign(Δ[1]) != sign(Δ[2]) && abs(d[1]) > 3*abs(Δ[1])
        d[1] = 3 * Δ[1]
    end
    d[n] = ((2*h[n-1] + h[n-2]) * Δ[n-1] - h[n-1] * Δ[n-2]) / (h[n-1] + h[n-2])
    if sign(d[n]) != sign(Δ[n-1])
        d[n] = 0.0
    elseif sign(Δ[n-2]) != sign(Δ[n-1]) && abs(d[n]) > 3*abs(Δ[n-1])
        d[n] = 3 * Δ[n-1]
    end
    return d
end

"""
    _pchip_integral(x, y) -> ∫ y dx

Closed-form integral of the PCHIP interpolant from x[1] to x[end].
Each cubic Hermite piece on [x_k, x_{k+1}] with values y_k, y_{k+1}
and derivatives d_k, d_{k+1} integrates to:

    ∫ p(s) ds = (h/2)(y_k + y_{k+1}) + (h²/12)(d_k − d_{k+1})

where h = x_{k+1} − x_k. This is exact for the cubic Hermite.
"""
function _pchip_integral(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    n < 2 && return 0.0
    # ∫⟨logL⟩dβ is defined from β=0 to β=1. The PT ladder is stored
    # DESCENDING (β: 1→0, cold→hot), so integrating in array order yields
    # ∫₁⁰ = −logZ. Sort ascending so the result is +logZ regardless of
    # ladder direction — the sign-flip bug: sample_pt_emcee reported −logZ,
    # inverting every model-comparison Bayes factor (caught by toy-Z gate
    # vs nested sampling, 2026-06-13).
    if x[1] > x[end]
        p = sortperm(collect(Float64, x))
        x = collect(Float64, x)[p]; y = collect(Float64, y)[p]
    end
    d = _pchip_derivatives(x, y)
    I = 0.0
    @inbounds for k in 1:(n-1)
        h = x[k+1] - x[k]
        I += (h / 2) * (y[k] + y[k+1]) + (h^2 / 12) * (d[k] - d[k+1])
    end
    return I
end

# ---------------------------------------------------------------------
# TI+ — curvature-aware TI with discretization error estimate.
# ---------------------------------------------------------------------

"""
    ti_plus(acc, betas) -> (log_Z, σ_Z)

Curvature-aware TI (reddemcee §2; arXiv:2509.24870).

- Interpolate ⟨log L⟩(β) with PCHIP and integrate analytically over each
  segment. This is the "TI+" estimator.
- Discretization error σ_D: redo on a coarse ladder (every other β) and
  take |Z_fine − Z_coarse| as the systematic component.
- Statistical error σ_S: trapezoidal-weighted sum of per-β chain SE on
  ⟨log L⟩_β. Assumes independence between chains (conservative).
- Total: σ_Z = √(σ_D² + σ_S²).
"""
function ti_plus(acc::EvidenceAccumulator, betas::AbstractVector{<:Real}; include_head=true)
    n = length(betas)
    n < 2 && return (0.0, 0.0)
    acc.started || return (0.0, Inf)

    mean_logL = [acc.sum_logL[k] / max(1, acc.n[k]) for k in 1:n]
    var_logL  = [max(0.0,
                     acc.sum_logL2[k] / max(1, acc.n[k]) - mean_logL[k]^2)
                  for k in 1:n]

    # Fine-grid PCHIP integral
    log_Z_fine = _pchip_integral(collect(Float64, betas), mean_logL)

    # Coarse-grid PCHIP integral (every other knot, anchored at endpoints)
    if n ≥ 5
        coarse_idx = 1:2:n
        if last(coarse_idx) != n
            coarse_idx = vcat(collect(coarse_idx), [n])
        end
        β_c = [Float64(betas[i]) for i in coarse_idx]
        m_c = [mean_logL[i] for i in coarse_idx]
        log_Z_coarse = _pchip_integral(β_c, m_c)
        σ_D = abs(log_Z_fine - log_Z_coarse)
    else
        σ_D = 0.0
    end

    # Per-β chain SE on ⟨log L⟩_β: σ²_⟨L⟩ ≈ Var(log L) / n.
    # Propagate through trapezoidal weights (PCHIP is local so the
    # trapezoidal-weight bound is a good approximation).
    σ_S_sq = 0.0
    @inbounds for k in 1:n
        w  = 0.0
        if k == 1
            w = (betas[2] - betas[1]) / 2
        elseif k == n
            w = (betas[n] - betas[n-1]) / 2
        else
            w = (betas[k+1] - betas[k-1]) / 2
        end
        σ_S_sq += w^2 * (var_logL[k] / max(1, acc.n[k]))
    end
    σ_S = sqrt(σ_S_sq)

    h = include_head ? tempered_head(acc,betas) : _ZERO_HEAD
    return (log_Z_fine+h.log_z, sqrt(σ_D^2+σ_S^2)+h.se)
end

# ---------------------------------------------------------------------
# SS+ — geometric-bridge stepping stones (Eq. 22).
# ---------------------------------------------------------------------

"""
    ss_plus(acc, betas) -> (log_Z, σ_Z)

Geometric-bridge stepping-stones estimator (reddemcee Eq. 22).

For each adjacent pair (β_k, β_{k+1}) with Δβ = β_{k+1} − β_k:

    log r_k = log E_{β_k}[L^{Δβ/2}]  −  log E_{β_{k+1}}[L^{−Δβ/2}]

Each expectation is a logsumexp/n which the accumulator already streams.
Halving the exponent (vs the one-leg standard SS) reduces variance when
adjacent temperatures are well separated.

Uncertainty uses chronological batch influence functions of the whole SS+
sum, retaining cross-stone covariance and serial dependence. The shared
hottest-rung head and its error are included unless `include_head=false`.
"""
function ss_plus(acc::EvidenceAccumulator, betas::AbstractVector{<:Real}; include_head=true)
    n = length(betas)
    n < 2 && return (0.0, 0.0)
    acc.started || return (0.0, Inf)
    log_Z = 0.0
    @inbounds for k in 1:(n-1)
        log_n_k  = log(max(1, acc.n[k]))
        log_n_k1 = log(max(1, acc.n[k+1]))
        log_r_k  = (acc.ss_lse_fwd[k] - log_n_k) -
                   (acc.ss_lse_bwd[k] - log_n_k1)
        log_Z += log_r_k
    end
    # Σ log r_k = log[Z(β_n)/Z(β_1)]. For the DESCENDING PT ladder
    # (β_1=1, β_n→0) that is log[1/Z] = −logZ; negate to recover +logZ
    # (the same sign-flip the TI integrators carry — see _pchip_integral).
    betas[1] > betas[end] && (log_Z = -log_Z)
    h = include_head ? tempered_head(acc,betas) : _ZERO_HEAD
    return (log_Z+h.log_z, _stone_se(acc,betas; geometric=true)+h.se)
end

# ---------------------------------------------------------------------
# H+ — hybrid TI on [0, β*] + SS on [β*, 1] (Eq. 23-24).
# ---------------------------------------------------------------------

"""
    hybrid_evidence(acc, betas) -> (log_Z, σ_Z, β_star)

Hybrid TI+ ⊕ SS+ estimator (reddemcee Eq. 23-24).

Selection rule for β*: walk the temperatures k = 1 … n−1 and stop at
the first interior k where the integrand satisfies

    2 ⟨log L⟩_k ≥ ⟨log L⟩_{k+1}

(rectangle dominates triangle — TI's quadrature error explodes past
this knot, so switch to SS for the high-β tail). If no such k exists,
fall back to pure TI+.
"""
function hybrid_evidence(acc::EvidenceAccumulator,
                          betas::AbstractVector{<:Real})
    n = length(betas)
    n < 3 && return (ti_plus(acc, betas)..., 0.0)
    mean_logL = [acc.sum_logL[k] / max(1, acc.n[k]) for k in 1:n]

    k_star = nothing
    for k in 1:(n-1)
        if 2 * mean_logL[k] ≥ mean_logL[k+1]
            k_star = k
            break
        end
    end
    if k_star === nothing
        # No crossover knot found: H+ is not a hybrid here, it IS ti_plus. It is
        # returned with beta_star = 1.0 so a caller can tell. The mirror case --
        # k_star == 1, where H+ degenerates to pure ss_plus and comes back
        # numerically identical to SS+ -- is handled below; when H+ and SS+ print
        # the same number to the last digit that is what happened, and they are
        # one estimator, not two agreeing ones.
        Z, σ = ti_plus(acc, betas)
        return (Z, σ, 1.0)
    end

    # TI+ on [β_1, β_{k_star}] using a sliced accumulator copy
    if k_star == 1
        log_Z_ti = 0.0
        σ_ti     = 0.0
    else
        acc_lo = EvidenceAccumulator(k_star)
        acc_lo.n           = acc.n[1:k_star]
        acc_lo.sum_logL    = acc.sum_logL[1:k_star]
        acc_lo.sum_logL2   = acc.sum_logL2[1:k_star]
        acc_lo.ss_lse_fwd  = acc.ss_lse_fwd[1:(k_star-1)]
        acc_lo.ss_lse_bwd  = acc.ss_lse_bwd[1:(k_star-1)]
        acc_lo.started     = acc.started
        log_Z_ti, σ_ti = ti_plus(acc_lo, betas[1:k_star]; include_head=false)
    end

    # SS+ on [β_{k_star}, β_n]
    n_hi = n - k_star + 1
    acc_hi = EvidenceAccumulator(n_hi)
    acc_hi.n          = acc.n[k_star:n]
    acc_hi.sum_logL   = acc.sum_logL[k_star:n]
    acc_hi.sum_logL2  = acc.sum_logL2[k_star:n]
    acc_hi.ss_lse_fwd = acc.ss_lse_fwd[k_star:(n-1)]
    acc_hi.ss_lse_bwd = acc.ss_lse_bwd[k_star:(n-1)]
    acc_hi.started    = acc.started
    acc_hi.head_n     = acc.head_n < 0 ? -1 : 0
    for b in acc.blocks
        push!(acc_hi.blocks, _evidence_slice(b,k_star:n))
    end
    log_Z_ss, σ_ss = ss_plus(acc_hi, betas[k_star:n]; include_head=false)

    h = tempered_head(acc,betas)
    log_Z = log_Z_ti + log_Z_ss + h.log_z
    σ_Z   = sqrt(σ_ti^2 + σ_ss^2) + h.se
    return (log_Z, σ_Z, Float64(betas[k_star]))
end

function _evidence_slice(a, idx)
    b = EvidenceAccumulator(length(idx); keep_blocks=false)
    b.n = a.n[idx]; b.sum_logL = a.sum_logL[idx]; b.sum_logL2 = a.sum_logL2[idx]
    pairs = first(idx):last(idx)-1
    b.ss_lse = a.ss_lse[pairs]
    b.ss_lse_fwd = a.ss_lse_fwd[pairs]; b.ss_lse_bwd = a.ss_lse_bwd[pairs]
    b.started = a.started; b.n_updates = a.n_updates
    b.head_n = a.head_n < 0 ? -1 : 0
    b
end

"""
    EvidenceReport

Bundle of all three reddemcee estimators returned alongside the chain.
Fields hold `(log_Z, σ_Z)` pairs except `hybrid_beta_star` which is
the H+ knot location.
"""
struct EvidenceReport
    ti::Tuple{Float64, Float64}         # trapezoidal TI baseline
    ti_plus::Tuple{Float64, Float64}    # PCHIP TI with Richardson error
    ss_plus::Tuple{Float64, Float64}    # geometric-bridge SS
    hybrid::Tuple{Float64, Float64}     # H+
    hybrid_beta_star::Float64
    # The tempered value the sampler quotes (H+; SS+ for pt_hmc, TI+ for
    # sample_pt) from the first and from the second half of the recorded steps
    # (`_evidence_halves`), (NaN, NaN) when the run did not keep them. A gap
    # between the two means the rungs were still settling while the sums were
    # taken; reporting flags it, while convergence_stop still waits for settling.
    halves::Tuple{Float64, Float64}
    ss::Tuple{Float64, Float64}
    head::typeof(_ZERO_HEAD)
    bridge_se::Float64
end

EvidenceReport(ti, ti_plus, ss_plus, hybrid, hybrid_beta_star) =
    EvidenceReport(ti, ti_plus, ss_plus, hybrid, hybrid_beta_star, (NaN, NaN))
EvidenceReport(ti, ti_plus, ss_plus, hybrid, hybrid_beta_star, halves) =
    EvidenceReport(ti, ti_plus, ss_plus, hybrid, hybrid_beta_star, halves,
                   (NaN,NaN), _ZERO_HEAD, NaN)

# The same report with the two half-run values attached.
_with_halves(r::EvidenceReport, h::Tuple{<:Real, <:Real}) =
    EvidenceReport(r.ti, r.ti_plus, r.ss_plus, r.hybrid, r.hybrid_beta_star,
                   (Float64(h[1]), Float64(h[2])), r.ss, r.head, r.bridge_se)

_with_bridge_se(r::EvidenceReport, se::Real) =
    EvidenceReport(r.ti,r.ti_plus,r.ss_plus,r.hybrid,r.hybrid_beta_star,r.halves,
                   r.ss,r.head,Float64(se))

"""
    evidence_report(acc::EvidenceAccumulator, betas) -> EvidenceReport

Bundle the four β-path evidence estimators accumulated over a tempering
ladder into one result: `ti`, `ti_plus`, `ss_plus` and `hybrid`, each a
`(log_Z, sigma)` tuple, plus `hybrid_beta_star`, the knot where H+ switches
from TI+ to SS+.

`acc` is the [`EvidenceAccumulator`](@ref) filled during the run; `betas`
is the inverse-temperature ladder it was filled against.

!!! warning "Agreement between these four is not a check"
    All four read the same shared `mean_logL` array, so a bias in
    `<log L>` at any rung appears identically in every one of them. On a
    measured run the four agreed to 2.6 in ln Z while all being wrong by 147 in ln Z. Corroborate against an estimator that does not temper --
    [`bridge_evidence`](@ref), [`reference_path_evidence`](@ref) or
    [`mode_laplace_evidence`](@ref) -- before quoting a number.

See the evidence guide for which estimator to report per sampler.
"""
function evidence_report(acc::EvidenceAccumulator, betas::AbstractVector{<:Real})
    n = length(betas)
    mean_logL = [acc.sum_logL[k] / max(1, acc.n[k]) for k in 1:n]
    head = tempered_head(acc,betas)
    ti0 = (ti_trapezoidal(mean_logL, betas)+head.log_z, head.se)
    tip = ti_plus(acc, betas)
    ssp = ss_plus(acc, betas)
    h_Z, h_σ, β_star = hybrid_evidence(acc, betas)
    return EvidenceReport(ti0,tip,ssp,(h_Z,h_σ),β_star,(NaN,NaN),
                          stepping_stone(acc,betas),head,NaN)
end

function Base.show(io::IO, r::EvidenceReport)
    @printf(io, "EvidenceReport:\n")
    @printf(io, "  SS                = %12.4f ± %.4f\n", r.ss[1], r.ss[2])
    @printf(io, "  head              = %12.4f ± %.4f\n", r.head.log_z, r.head.se)
    @printf(io, "  TI  (trapezoidal) = %12.4f\n", r.ti[1])
    @printf(io, "  TI+ (PCHIP)       = %12.4f ± %.4f\n", r.ti_plus[1], r.ti_plus[2])
    @printf(io, "  SS+ (geom-bridge) = %12.4f ± %.4f\n", r.ss_plus[1], r.ss_plus[2])
    @printf(io, "  H+  (β* = %.3f)   = %12.4f ± %.4f\n",
             r.hybrid_beta_star, r.hybrid[1], r.hybrid[2])
end

# Shared input and mixing diagnostics. A positive endpoint is supported by
# tempered_head; it is never itself a reason to refuse the estimate.
function _tempered_quotable(βs::AbstractVector, swap_acc::AbstractVector;
                            swap_min::Real = 0.05,
                            halves::Tuple{<:Real, <:Real} = (NaN, NaN),
                            settle_tol::Real = TEMPERED_SETTLE_TOL)
    isempty(βs) && return (false, "there is no ladder")
    length(βs) >= 2 || return (false, "the ladder has one rung")
    all(isfinite,βs) || return (false,"the ladder has non-finite values")
    all(β -> 0 <= β <= 1,βs) || return (false,"the ladder is outside [0, 1]")
    maximum(βs) == 1 || return (false,"the ladder does not reach beta = 1")
    d = diff(βs)
    (all(>(0),d) || all(<(0),d)) || return (false,"the ladder is not strictly monotonic")
    length(swap_acc) == length(βs) - 1 ||
        return (false, "there are no swap rates for the ladder")
    all(x -> isfinite(x) && 0 <= x <= 1,swap_acc) ||
        return (false,"the swap rates are non-finite or outside [0, 1]")
    warnings = String[]
    k = argmin(swap_acc)
    swap_acc[k] >= swap_min || push!(warnings,
        "rungs beta = $(round(βs[k],sigdigits=3)) and " *
        "$(round(βs[k+1],sigdigits=3)) swapped " *
        "$(round(100swap_acc[k],digits=1))% of the time; check overlap")
    ok, why = _tempered_settled(halves;tol=settle_tol)
    ok || push!(warnings,why)
    return (true,join(warnings,"; "))
end

"""
    TEMPERED_SETTLE_TOL

Largest gap, in ln Z, allowed between the tempered evidence (H+) from the first
and from the second half of the recorded steps. Past it the rungs were still
settling while the evidence sums were taken, and reporting flags it;
`convergence_stop` keeps a ladder that reaches
β = 0 running until the halves agree.

Measured on HD 32564 (HARPS, five Keplerians, 39 rungs to β = 0, nereus 0.9.14):
the β = 1 chain passed R-hat after 2250 recorded steps and `convergence_stop`
ended the run, while the rungs at β ≈ 0.1-0.3 were still climbing (⟨ln L⟩ at
β = 0.24 rose by 13 over those steps). H+ read −463.4 against bridge −458.45,
and −464.3 / −462.5 from the two halves.
"""
const TEMPERED_SETTLE_TOL = 1.0

# Whether the two half-run tempered values agree: `(ok, why)`. Unknown halves
# (NaN) pass, as they did before the halves were kept.
function _tempered_settled(halves::Tuple{<:Real, <:Real}; tol::Real = TEMPERED_SETTLE_TOL)
    a, b = halves
    (isfinite(a) && isfinite(b)) || return (true, "")
    d = b - a
    abs(d) <= tol && return (true, "")
    return (false, "the rungs were still settling while the evidence was summed: " *
                   "the second half of the recorded steps reads ln Z " *
                   "$(round(d, digits = 2)) from the first " *
                   "($(round(a, digits = 2)) then $(round(b, digits = 2)); " *
                   "tolerance $(tol)); run longer (n_steps, or n_burnin)")
end

"""
    SWAP_ACCEPT_WARN_BELOW

Adjacent-rung swap acceptance under which a tempered ladder is considered
broken (the threshold documented in the quickstart).
"""
const SWAP_ACCEPT_WARN_BELOW = 0.01

"""
    _warn_min_swap(who, βs, swap_acc)

One `@warn` when the smallest adjacent swap acceptance is below
[`SWAP_ACCEPT_WARN_BELOW`](@ref), naming the pair of rungs and suggesting more
temperatures. Warning only: it never alters the sampling. Returns whether it
warned.
"""
function _warn_min_swap(who::AbstractString, βs::AbstractVector, swap_acc::AbstractVector)
    (isempty(swap_acc) || length(swap_acc) != length(βs) - 1) && return false
    ok = findall(isfinite, swap_acc)      # a pair never attempted has no rate
    isempty(ok) && return false
    k = ok[argmin(swap_acc[ok])]
    r = swap_acc[k]
    r < SWAP_ACCEPT_WARN_BELOW || return false
    @warn "$who: the minimum adjacent swap acceptance is " *
          "$(round(100 * r, digits = 2))% (< $(100 * SWAP_ACCEPT_WARN_BELOW)%), " *
          "between rungs $k and $(k + 1) (β = $(round(βs[k], sigdigits = 3)) and " *
          "$(round(βs[k + 1], sigdigits = 3))). Replica exchange is effectively " *
          "off across that gap, so the chains below it may not mix with the cold " *
          "chain. Use more temperatures (a larger `n_temps` / `n_chains`)."
    return true
end


# mode-Laplace is a Gaussian approximation at the posterior mode. It is reported
# beside bridge sampling, never in its place, and its distance from bridge is
# recorded (`mode_laplace_check.minus_bridge`). This warns only when that
# distance in ln Z is past `multimodal_tol` (and bridge's standard error + 1):
# there a single Gaussian reference may be missing modes, and that is worth
# checking. Below it the gap is Laplace's own non-Gaussian bias and says nothing
# about the run: since mode-Laplace moved to the unconstrained density it sits
# within Δln Z = 0.25 of bridge on an RV + Hipparcos-IAD companion (e fixed at
# i = 5 and 89.5 deg, and e free), 5.5 above on 51 Peg (converged, 15 000
# steps), and 1.8 to 4.7 off on the five converged fits of the tutorial, where a
# warning at bridge's error + 1 fired on four of them. Returns whether it
# warned.
function _warn_laplace_vs_bridge(who::AbstractString, laplace::Real, bridge::Real,
                                 bridge_se::Real; multimodal_tol::Real = 20.0)
    (isfinite(laplace) && isfinite(bridge)) || return false
    tol = (isfinite(bridge_se) ? Float64(bridge_se) : 0.0) + 1.0
    d = Float64(laplace - bridge)
    abs(d) > max(tol, Float64(multimodal_tol)) || return false
    @warn "$who: mode-Laplace, a Gaussian approximation at the posterior mode, " *
          "differs from bridge sampling by Δln Z = $(round(d, digits = 2)). A gap this large can " *
          "mean a multimodal posterior that a single Gaussian reference does not " *
          "cover, and bridge's overlap will not say so: check the posterior before " *
          "quoting bridge. log_evidence is the bridge value." laplace bridge bridge_se
    return true
end
