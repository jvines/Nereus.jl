# Bayesian detection limits from a posterior chain.
#
# Slice the (P_k<i>, K_k<i>) marginal in log-spaced period bins; take
# the K upper credible limit per bin → K_lim(P) curve. The natural
# Bayesian counterpart to injection-recovery completeness: "given my
# data and priors, what K could I have detected at this period?"
#
# Only meaningful for chains that explore the full prior range in P —
# EMPEROR-style prior-seeded pt_emcee is the canonical input. Other
# samplers (NUTS / NS / NF-PT) concentrate around modes and would
# produce biased limits. We don't gatekeep but warn when the chain
# coverage is narrow.

using Statistics: quantile

# =====================================================================
# Result struct
# =====================================================================

"""
    DetectionLimitResult

Output of [`detection_limits`](@ref). Carries the K upper credible
limit curve in log-spaced P bins, plus per-bin sample counts so the
caller can spot bins that were undersampled.

Fields:
- `P_centers::Vector{Float64}` — geometric midpoint of each bin (days)
- `P_edges::Vector{Float64}` — bin edges (`length = n_bins + 1`)
- `K_limit::Vector{Float64}` — K upper limit at `confidence` per bin (m/s); `NaN` for bins with too few draws
- `n_in_bin::Vector{Int}` — number of posterior draws in each bin
- `confidence::Float64` — quantile level used (e.g., `0.95`)
- `planet_index::Int` — planet slot the (P, K) marginal was taken from
- `prior_P_lo`, `prior_P_hi` — period prior bounds (for coverage diagnostics)
- `M_limit_95`, `M_limit_997` — true companion-mass upper limits in Jupiter
  masses for astrometric slots, or `nothing` without astrometry; `NaN` in
  bins with fewer than `min_samples_per_bin` valid mass draws
- `n_mass_in_bin` — valid positive true-mass draws per period bin
- `P_samples`, `M_samples` — active, valid posterior period (days) and true
  mass (Jupiter masses) draws, retained for the mass-plot overlay
- `min_samples_per_bin` — minimum occupancy required for a limit
- `K_is_implied::Bool` — `true` for AS_ONLY: K is an implied RV
  semi-amplitude that sets the mass scale, with no contribution to RVs
"""
struct DetectionLimitResult
    P_centers::Vector{Float64}
    P_edges::Vector{Float64}
    K_limit::Vector{Float64}
    n_in_bin::Vector{Int}
    confidence::Float64
    planet_index::Int
    prior_P_lo::Float64
    prior_P_hi::Float64
    M_limit_95::Union{Nothing, Vector{Float64}}
    M_limit_997::Union{Nothing, Vector{Float64}}
    n_mass_in_bin::Vector{Int}
    P_samples::Vector{Float64}
    M_samples::Vector{Float64}
    min_samples_per_bin::Int
    K_is_implied::Bool
end

# Preserve the original K-only construction API.
DetectionLimitResult(P, edges, K, counts, confidence, planet, lo, hi) =
    DetectionLimitResult(P, edges, K, counts, confidence, planet, lo, hi,
                         nothing, nothing, zeros(Int, length(P)),
                         Float64[], Float64[], 10)

# Results constructed without a planet mode retain the historical RV meaning.
DetectionLimitResult(P, edges, K, counts, confidence, planet, lo, hi,
                     M95, M997, mass_counts, P_samples, M_samples, min_samples) =
    DetectionLimitResult(P, edges, K, counts, confidence, planet, lo, hi,
                         M95, M997, mass_counts, P_samples, M_samples, min_samples, false)

_detection_K_quantity(res) = hasproperty(res, :K_is_implied) && res.K_is_implied ?
    "implied RV semi-amplitude" : "RV semi-amplitude"

# =====================================================================
# Top-level API
# =====================================================================

"""
    detection_limits(chains, params;
                     planet=1, P_min=nothing, P_max=nothing,
                     n_bins=30, confidence=0.95,
                     min_samples_per_bin=10) -> DetectionLimitResult

Compute the Bayesian K upper-limit curve `K_lim(P)` from a posterior
chain. For each log-spaced P-bin, takes the `confidence`-quantile of
the K marginal as the upper credible limit, conditional on the period bin,
data, model and priors. This is a posterior constraint, not an
injection-recovery completeness measurement.

For astrometric slots (including `RVAS` and `AS_ONLY`), also computes the
95% and 99.7% TRUE companion-mass limits in Jupiter masses. Mass is decoded
with the model's exact `planet_M_sec` accessor, including each draw's host
mass and inclination; no low-mass approximation or photocentre mass is used.

The input chain must span the prior on P meaningfully for this to be
honest — EMPEROR-style prior-seeded pt_emcee
([Vousden+ 2016](https://ui.adsabs.harvard.edu/abs/2016MNRAS.455.1919V/abstract))
is the canonical input. NUTS / NS / NF-PT chains concentrate around
modes and would give biased limits; the function emits a warning when
the central 98% of the chain's P draws covers less than 10% of the prior range.

Trans-dim chains are handled: draws where `n_planets < planet` are
masked out so only samples where this planet is active contribute.
"""
function detection_limits(chains, params::Params;
                           planet::Int = 1,
                           P_min::Union{Nothing, Real} = nothing,
                           P_max::Union{Nothing, Real} = nothing,
                           n_bins::Int = 30,
                           confidence::Real = 0.95,
                           min_samples_per_bin::Int = 10)
    planet >= 1 || throw(ArgumentError("planet must be ≥ 1"))
    0.5 < confidence < 1.0 ||
        throw(ArgumentError("confidence must be in (0.5, 1.0)"))
    n_bins >= 4 || throw(ArgumentError("n_bins must be ≥ 4"))
    min_samples_per_bin >= 1 ||
        throw(ArgumentError("min_samples_per_bin must be ≥ 1"))

    cv = _detection_coverage(chains, params, planet)
    P_vals, K_vals = cv.P, cv.K
    lo_prior, hi_prior = cv.prior_lo, cv.prior_hi

    P_min_eff = Float64(P_min === nothing ? lo_prior : P_min)
    P_max_eff = Float64(P_max === nothing ? hi_prior : P_max)
    (P_min_eff > 0 && P_max_eff > P_min_eff) ||
        throw(ArgumentError("require 0 < P_min < P_max"))

    if cv.coverage < _DETECTION_MIN_COVERAGE
        @warn ("detection_limits: central 98% of the chain P draws covers " *
                "$(round(100 * cv.coverage; digits = 1))% " *
                "of the prior range — limits will only be honest inside that. " *
                "EMPEROR-style prior-seeded pt_emcee is recommended.")
    end

    # Log-spaced bins.
    edges = exp.(range(log(P_min_eff), log(P_max_eff); length = n_bins + 1))
    centers = sqrt.(edges[1:end-1] .* edges[2:end])

    K_lim   = fill(NaN, n_bins)
    counts  = zeros(Int, n_bins)
    mass_draws = if has_AS(params.layout.planet_blocks[planet])
        first(_per_draw(th -> (Float64(planet_M_sec(th, planet)) * MSUN_PER_MJUP,),
                        chains, params, planet, Val(1)))[cv.active]
    else
        nothing
    end
    M95 = mass_draws === nothing ? nothing : fill(NaN, n_bins)
    M997 = mass_draws === nothing ? nothing : fill(NaN, n_bins)
    mass_counts = zeros(Int, n_bins)
    good_mass = mass_draws === nothing ? falses(length(P_vals)) :
                isfinite.(mass_draws) .& (mass_draws .> 0) .&
                isfinite.(P_vals) .& (P_vals .> 0)
    @inbounds for b in 1:n_bins
        lo, hi = edges[b], edges[b+1]
        # Right-open, except for the very last bin (closed on both ends).
        if b == n_bins
            mask = (P_vals .>= lo) .& (P_vals .<= hi)
        else
            mask = (P_vals .>= lo) .& (P_vals .< hi)
        end
        n = count(mask)
        counts[b] = n
        if n >= min_samples_per_bin
            K_lim[b] = quantile(K_vals[mask], Float64(confidence))
        end
        if mass_draws !== nothing
            mass_mask = mask .& good_mass
            mass_counts[b] = count(mass_mask)
            if mass_counts[b] >= min_samples_per_bin
                M95[b], M997[b] = quantile(mass_draws[mass_mask], [0.95, 0.997])
            end
        end
    end

    return DetectionLimitResult(
        collect(Float64, centers), collect(Float64, edges),
        K_lim, counts, Float64(confidence), planet,
        Float64(lo_prior), Float64(hi_prior),
        M95, M997, mass_counts, P_vals[good_mass],
        mass_draws === nothing ? Float64[] : mass_draws[good_mass],
        min_samples_per_bin, params.config.planet_modes[planet] == AS_ONLY,
    )
end

# =====================================================================
# Helper
# =====================================================================

# A chain whose period draws span less than this share of the prior's log range
# has found the planet rather than explored the prior, and its K quantiles per
# period bin are not detection limits outside that sliver.
const _DETECTION_MIN_COVERAGE = 0.1

# The draws of `planet` that detection limits read, the period prior's bounds,
# and the share of the prior's log range the central 98% of the draws spans (1
# when the prior has no width to compare against). Not min to max: a million
# draws of a sharp period put their extremes at ±5σ, and that range alone came
# to 10% of the bracketed prior of an RV-detected hot Jupiter.
function _detection_coverage(chains, params::Params, planet::Int)
    P_name = "P_k$planet"
    P_vals, K_vals = _planet_P_K_draws(chains, params, planet)

    # Trans-dim: keep the draws in which slot `planet` is live -- from
    # `planet_active_<k>`, not `n_planets ≥ k`, which after a death mid-list
    # keeps a parked slot's values and drops live ones.
    tdc = _td_cols(chains, params)
    active = trues(length(P_vals))
    if tdc !== nothing
        active = planet <= length(tdc.planet) ? tdc.planet[planet] :
                                                falses(length(P_vals))
        P_vals = P_vals[active]
        K_vals = K_vals[active]
    end

    isempty(P_vals) &&
        throw(ArgumentError("no posterior draws with planet $planet active"))

    # Period prior bounds — used as default bin range and for the
    # coverage warning.
    # The prior bounds the SAMPLED period only; under :a_driven the P_k slot
    # holds a, and a fixed period has no prior.
    prior_P = params.config.parametrization.mass === :a_driven ? nothing :
              _prior_for(params, P_name)
    lo_prior, hi_prior = prior_P === nothing ?
        (minimum(P_vals), maximum(P_vals)) :
        bounds(prior_P)

    span_log_prior = log(hi_prior / lo_prior)
    coverage = span_log_prior > 0 ?
        log(quantile(P_vals, 0.99) / quantile(P_vals, 0.01)) / span_log_prior : 1.0
    return (; P = P_vals, K = K_vals, prior_lo = Float64(lo_prior),
              prior_hi = Float64(hi_prior), coverage = Float64(coverage), active)
end

# (P [days], K [m/s]) of `planet` for every draw, from the model's own
# accessors `planet_P` / `planet_K`. A parametrization that does not sample one
# of them (K under :M_sec_driven and :a_driven, P under :a_driven) derives it
# exactly as the likelihood does; a sampled column is used as is. A fixed
# quantity is read from the Theta's fixed value, so it needs no chain column.
function _planet_P_K_draws(chains, params::Params, planet::Int)
    planet <= params.config.max_kplanet ||
        throw(ArgumentError("planet $planet exceeds max_kplanet"))
    blk = params.layout.planet_blocks[planet]
    is_sb2(blk) && throw(ArgumentError(
        "planet $planet is a binary orbit with two amplitudes, K_A and K_B, not one K"))
    has_K(blk) || throw(ArgumentError(
        "planet $planet has no RV amplitude (photometry only)"))
    mass = params.config.parametrization.mass
    chain_names = Set(string.(names(chains, :parameters)))
    P_name, K_name = "P_k$planet", "K_k$planet"
    P_direct = mass !== :a_driven && P_name in chain_names
    K_direct = mass === :K_driven && K_name in chain_names
    if P_direct && K_direct
        return Float64.(_draws(chains, Symbol(P_name))),
               Float64.(_draws(chains, Symbol(K_name)))
    end
    P_vals, K_vals = _per_draw(
        th -> (Float64(planet_P(th, planet)), Float64(planet_K(th, planet))),
        chains, params, planet, Val(2))
    P_direct && (P_vals = Float64.(_draws(chains, Symbol(P_name))))
    all(isnan, K_vals) &&
        throw(ArgumentError("cannot derive K for planet $planet from this chain " *
                            "(no K or M_sec column, or the planet has no RV amplitude)"))
    return P_vals, K_vals
end

function _prior_for(params::Params, name::AbstractString)
    idx = findfirst(==(name), params.layout.unfrozen_names)
    idx === nothing && return nothing
    return params.layout.unfrozen_priors[idx]
end

# =====================================================================
# Detectability: what the data could actually have found
# =====================================================================
#
# `detection_limits` above reports posterior quantiles — a statement about
# what the data DO say. Detectability is the complementary question: at a
# given period and companion mass, could this data set have told a companion
# apart from pure noise at all? Each posterior draw already answers it: it is
# a trial companion with a period, a mass, an orientation and a phase, and its
# likelihood can be compared with the same model carrying NO companion. The
# fraction of draws in a (P, M) cell that clear the threshold is the detection
# probability there, with phase and inclination marginalised by the sampling.
#
# The mass axis is the TRUE mass when the planet block carries an inclination
# (astrometry present), and M sin i otherwise. That distinction is the whole
# point of adding astrometry: RV alone can never detect a face-on companion,
# however massive, so its true-mass detectability saturates while a joint fit's
# does not.

"""
    DetectabilityResult

Output of [`detectability`](@ref).

Fields:
- `P_centers`, `P_edges` — period bins (days)
- `M_centers`, `M_edges` — companion-mass bins (M_sun)
- `fraction::Matrix{Float64}` — detection probability per `(P, M)` cell,
  `NaN` where the chain put fewer than `min_samples` draws
- `M50::Vector{Float64}` — mass at which the probability crosses 0.5 in each
  period bin (M_sun); `NaN` if the crossing is outside the sampled masses
- `threshold::Float64` — Δχ² a draw must beat the no-companion model by
- `quantity::Symbol` — `:mass` (true mass) or `:msini`
- `loglike_null::Float64` — best no-companion log-likelihood found
- `planet_index::Int`
"""
struct DetectabilityResult
    P_centers::Vector{Float64}
    P_edges::Vector{Float64}
    M_centers::Vector{Float64}
    M_edges::Vector{Float64}
    fraction::Matrix{Float64}
    M50::Vector{Float64}
    threshold::Float64
    quantity::Symbol
    loglike_null::Float64
    planet_index::Int
end

_total_loglike(theta, data) =
    _rv_log_likelihood_core(theta, data) +
    (has_astrometry(data) ? astrom_log_likelihood(theta, data) : zero(eltype(theta.values)))

"""
    detectability(chains, params, data; planet=1, threshold=25.0,
                  n_P_bins=18, n_M_bins=28, min_samples=8,
                  P_min=nothing, P_max=nothing,
                  M_min=nothing, M_max=nothing) -> DetectabilityResult

Detection probability over the `(period, companion mass)` plane, computed from
the posterior draws and the likelihood of a no-companion ("pure noise") model.

A draw counts as detectable when `2 (lnL_draw − lnL_null) > threshold`; the
default `threshold = 25` is 5σ. `lnL_null` is the best likelihood obtained by
zeroing planet `planet`'s mass across the draws, which keeps every nuisance at
a value the chain actually visited.

The mass axis is the true mass where the block has an inclination and `M sin i`
otherwise; `res.quantity` records which. Mass-parametrised chains
(`M_sec_k…`) and `K`-parametrised chains are both accepted — `K` is converted
with [`msec_from_K`](@ref).

!!! note "What the map is, and is not"
    The reference is the best no-companion likelihood **among the draws'
    own nuisance values** — no re-optimisation. Two consequences worth
    keeping in mind:

    * On data that contain a real signal, the null is a poor fit by
      construction, so even small companions at the signal's period beat it.
      The map then shows that signal's footprint, which is a statement about
      THIS data set, not survey completeness. For completeness in the
      injection-recovery sense (Cumming et al. 2008) inject into residuals.
    * The null is only as good as the jitter and offsets the chain visited.
      A chain that never samples inflated jitter cannot absorb the signal
      into the noise model, which pushes the whole map up.
"""
function detectability(chains, params::Params, data;
                        planet::Int = 1,
                        threshold::Real = 25.0,
                        n_P_bins::Int = 18,
                        n_M_bins::Int = 28,
                        min_samples::Int = 8,
                        P_min::Union{Nothing, Real} = nothing,
                        P_max::Union{Nothing, Real} = nothing,
                        M_min::Union{Nothing, Real} = nothing,
                        M_max::Union{Nothing, Real} = nothing)
    planet >= 1 || throw(ArgumentError("planet must be ≥ 1"))
    threshold > 0 || throw(ArgumentError("threshold must be > 0"))
    n_P_bins >= 3 && n_M_bins >= 3 ||
        throw(ArgumentError("need at least 3 bins per axis"))

    names_ = params.layout.unfrozen_names
    # Pull every column BY NAME: MCMCChains keeps its own parameter ordering,
    # which need not match `layout.unfrozen_names`. Indexing positionally here
    # silently pairs each value with the wrong parameter.
    chain_names = Set(string.(names(chains, :parameters)))
    cols = Dict{String, Vector{Float64}}()
    for nm in names_
        s = string(nm)
        s in chain_names || continue
        cols[s] = Float64.(_draws(chains, Symbol(s)))
    end
    isempty(cols) && throw(ArgumentError("no fitted parameter of `params` is in the chain"))
    n_draw = length(first(values(cols)))
    n_draw > 0 || throw(ArgumentError("chain has no draws"))

    M_name = "M_sec_k$planet"
    K_name = "K_k$planet"
    (haskey(cols, M_name) || haskey(cols, K_name)) ||
        throw(ArgumentError("chain has neither $M_name nor $K_name"))
    amp_name = haskey(cols, M_name) ? M_name : K_name

    block = params.layout.planet_blocks[planet]
    has_inc = try
        _planet_inc(block, Theta(params)); true
    catch
        false
    end

    theta = Theta(params)
    apply! = (i, amp) -> begin
        for (s, v) in cols
            set_param!(theta, s, s == amp_name && amp !== nothing ? amp : v[i])
        end
    end

    # Per-draw likelihood, and the same draw with the companion removed.
    ll = Vector{Float64}(undef, n_draw)
    ll0 = Vector{Float64}(undef, n_draw)
    zero_amp = amp_name == K_name ? 1e-6 : 1e-12        # m/s, or M_sun
    mass = Vector{Float64}(undef, n_draw)
    P = Vector{Float64}(undef, n_draw)
    for i in 1:n_draw
        apply!(i, nothing)
        ll[i] = _total_loglike(theta, data)
        e1, _ = planet_e_w(theta, planet)
        P[i] = planet_P(theta, planet)      # derived under :a_driven, fixed if not sampled
        sin_i = has_inc ? sin(planet_inc(theta, planet)) : 1.0
        mass[i] = amp_name == K_name ?
            msec_from_K(cols[K_name][i], P[i], e1, sin_i, params.config.M_s) :
            cols[M_name][i]
        apply!(i, zero_amp)                              # same nuisances, no companion
        ll0[i] = _total_loglike(theta, data)
    end
    loglike_null = maximum(ll0)

    # Mass axis: true mass, or M sin i when there is no inclination to use.
    quantity = has_inc ? :mass : :msini

    P_lo = Float64(P_min === nothing ? minimum(P) : P_min)
    P_hi = Float64(P_max === nothing ? maximum(P) : P_max)
    M_lo = Float64(M_min === nothing ? max(minimum(mass), 1e-9) : M_min)
    M_hi = Float64(M_max === nothing ? maximum(mass) : M_max)
    # A chain can legitimately hold one period (period pinned by a transit
    # ephemeris) or one mass; widen by 1% rather than refusing to bin.
    P_hi > P_lo || ((P_lo, P_hi) = (0.99 * P_lo, 1.01 * P_hi))
    M_hi > M_lo || ((M_lo, M_hi) = (0.99 * M_lo, 1.01 * M_hi))
    (P_lo > 0 && M_lo > 0 && P_hi > P_lo && M_hi > M_lo) ||
        throw(ArgumentError("degenerate binning range: P ∈ [$P_lo, $P_hi], " *
                            "M ∈ [$M_lo, $M_hi] — need positive, non-empty ranges"))

    P_edges = exp.(range(log(P_lo), log(P_hi); length = n_P_bins + 1))
    M_edges = exp.(range(log(M_lo), log(M_hi); length = n_M_bins + 1))
    P_centers = sqrt.(P_edges[1:end-1] .* P_edges[2:end])
    M_centers = sqrt.(M_edges[1:end-1] .* M_edges[2:end])

    detected = @. 2 * (ll - loglike_null) > threshold
    fraction = fill(NaN, n_P_bins, n_M_bins)
    for a in 1:n_P_bins, b in 1:n_M_bins
        hiP = a == n_P_bins ? P .<= P_edges[a+1] : P .< P_edges[a+1]
        hiM = b == n_M_bins ? mass .<= M_edges[b+1] : mass .< M_edges[b+1]
        sel = (P .>= P_edges[a]) .& hiP .& (mass .>= M_edges[b]) .& hiM
        n = count(sel)
        n >= min_samples && (fraction[a, b] = count(detected .& sel) / n)
    end

    M50 = fill(NaN, n_P_bins)
    for a in 1:n_P_bins
        for b in 2:n_M_bins
            f1, f2 = fraction[a, b-1], fraction[a, b]
            (isfinite(f1) && isfinite(f2)) || continue
            if f1 < 0.5 <= f2
                w = (0.5 - f1) / (f2 - f1)
                M50[a] = exp((1 - w) * log(M_centers[b-1]) + w * log(M_centers[b]))
                break
            end
        end
    end

    return DetectabilityResult(collect(P_centers), collect(P_edges),
                               collect(M_centers), collect(M_edges),
                               fraction, M50, Float64(threshold), quantity,
                               loglike_null, planet)
end
