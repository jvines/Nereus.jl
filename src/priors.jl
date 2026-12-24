# Prior distributions for Nereus.
#
# Design principles (hard rules, not negotiable):
#
#   1. EVERY PRIOR STORES EXPLICIT (lo, hi) BOUNDS.
#      `PriorSpec` always carries `(lo, hi)` fields so downstream code can
#      query the hard support without introspecting wrapper types like
#      `Truncated{Normal{Float64}}`. For genuinely-unbounded priors
#      (e.g. a plain Normal) the bounds are `(-Inf, Inf)`; the caller
#      must handle infinite endpoints (clip u before `quantile`, etc.).
#
#      Bounded forms of Normal are built with `NormalPrior(μ, σ, lo, hi)`
#      which uses `truncated(Normal, lo, hi)` internally. Unbounded form
#      `NormalPrior(μ, σ)` is permitted and returns a raw Normal with
#      `(-Inf, Inf)` bounds.
#
#   2. BUILT ON Distributions.jl.
#      The actual math (logpdf, quantile, cdf, rand) is delegated to
#      Distributions.jl wherever possible. Nereus wraps with a thin
#      `PriorSpec{D}` struct that adds explicit bounds storage and the
#      `is_fixed` marker. Only genuinely non-standard distributions
#      (`ModJeffreys`, `Fixed`) are implemented in this file.
#
#   3. CONFIGURABLE PER PARAMETER.
#      Each sampled or derived parameter can have its own `PriorSpec`.
#      The association from parameter name to prior lives in the model
#      layer (`model.jl` / `parameters.jl`), not here. This file defines
#      the distribution types and their arithmetic only.
#
#   4. FIXED PARAMETERS ARE PRIORS TOO.
#      A parameter held fixed at a value is represented as a
#      `PriorSpec{Fixed}`. It contributes 0 to the log-prior and returns
#      its fixed value trivially from `quantile()` and `rand()`. The model
#      layer checks `is_fixed(ps)` to decide whether the parameter enters
#      the sampler vector.
#
#   5. AUTODIFF COMPATIBLE.
#      `logpdf(ps, x)` must work when `x` is a `ForwardDiff.Dual`,
#      `Enzyme.Duplicated`, etc. Distributions.jl handles this for
#      standard distributions via ChainRules. Our custom `ModJeffreys` is
#      generic over `Real` so Dual types trace through.
#
#   6. INTERNAL vs EXTERNAL IS A MODEL-LEVEL CONCEPT.
#      astroEMPEROR distinguishes "internal" priors (acting on sampled
#      parameters) from "external" priors (acting on derived quantities
#      like eccentricity when sampling in sesinw). Both are evaluated
#      with `logpdf(ps, value)` — the only difference is *where*
#      `value` comes from (direct sample vs model computation). The
#      distinction lives in `model.jl`, not here.
#
# Public API:
#   - `AbstractPrior` — abstract supertype
#   - `PriorSpec{D}` — wrapper: (distribution, lo, hi)
#   - `Fixed{T}` — marker for non-sampled parameters
#   - `ModJeffreys{T}` — Gregory 2005 modified Jeffreys distribution
#   - Constructors: `UniformPrior`, `NormalPrior`, `LogUniformPrior`,
#     `BetaPrior`, `ModJeffreysPrior`, `FixedPrior`
#   - Methods: `logpdf`, `quantile`, `cdf`, `rand`, `bounds`,
#     `is_fixed`, `fixed_value`, `prior_transform`, `in_support`
#   - Serialization: `prior_to_dict`, `prior_from_dict`

using Distributions
using Random
import Distributions: logpdf, quantile, cdf, pdf, rand, minimum, maximum,
                      insupport, params
import Base: rand

# =====================================================================
# Abstract supertype
# =====================================================================

"""
    AbstractPrior

Root type for all Nereus priors. Every concrete subtype stores whatever
it needs internally and implements the interface methods: `logpdf`,
`quantile`, `cdf`, `rand`, `bounds`, `is_fixed`, `prior_transform`.
"""
abstract type AbstractPrior end

# =====================================================================
# HalfCauchy — zero-centred positive scale with a heavy tail
# =====================================================================

"""
    HalfCauchy(scale, upper=Inf)

Half-Cauchy distribution on `[0, upper]`. The density is
`1 / (scale * atan(upper / scale) * (1 + (x / scale)^2))`.
`scale` must be finite and positive; `upper` must be positive.
"""
struct HalfCauchy{T<:Real} <: ContinuousUnivariateDistribution
    scale::T
    upper::T
    function HalfCauchy{T}(scale::T, upper::T) where {T<:Real}
        isfinite(scale) && scale > 0 || throw(ArgumentError("HalfCauchy requires finite scale > 0"))
        upper > 0 || throw(ArgumentError("HalfCauchy requires upper > 0"))
        new{T}(scale, upper)
    end
end

function HalfCauchy(scale::Real, upper::Real=Inf)
    s, u = promote(float(scale), float(upper))
    return HalfCauchy{typeof(s)}(s, u)
end

Distributions.minimum(d::HalfCauchy{T}) where {T} = zero(T)
Distributions.maximum(d::HalfCauchy) = d.upper
Distributions.params(d::HalfCauchy) = (d.scale, d.upper)
Base.eltype(::Type{HalfCauchy{T}}) where {T} = T
Distributions.insupport(d::HalfCauchy, x::Real) = 0 <= x <= d.upper

# Both branches avoid squaring a large ratio, including in the packed AD path.
@inline function _halfcauchy_logpdf(x::Real, scale::Real, upper::Real)
    0 <= x <= upper || return oftype(float(x), -Inf)
    shape = x <= scale ? -log(scale) - log1p((x / scale)^2) :
                        log(scale) - 2log(x) - log1p((scale / x)^2)
    return shape - log(atan(upper, scale))
end

Distributions.logpdf(d::HalfCauchy, x::Real) = _halfcauchy_logpdf(x, d.scale, d.upper)
function Distributions.gradlogpdf(d::HalfCauchy, x::Real)
    insupport(d, x) || return oftype(float(x), NaN)
    return x <= d.scale ? -2(x / d.scale) / (d.scale * (1 + (x / d.scale)^2)) :
                         -2 / (x * (1 + (d.scale / x)^2))
end
function Distributions.cdf(d::HalfCauchy, x::Real)
    x <= 0 && return zero(float(x))
    x >= d.upper && return one(float(x))
    return atan(x, d.scale) / atan(d.upper, d.scale)
end
function Distributions.quantile(d::HalfCauchy, u::Real)
    u <= 0 && return zero(float(u))
    u >= 1 && return oftype(float(u), d.upper)
    return min(d.upper, d.scale * tan(u * atan(d.upper, d.scale)))
end
Base.rand(rng::AbstractRNG, d::HalfCauchy) = quantile(d, rand(rng))

# =====================================================================
# ModJeffreys — Gregory 2005 modified Jeffreys (proper Distribution)
# =====================================================================

"""
    ModJeffreys(knee, upper)

Modified Jeffreys distribution (Gregory 2005). Probability density on
`[0, upper]`:

    p(x) ∝ 1 / (x + knee)

Reduces to a flat prior for `x ≪ knee` and Jeffreys `1/x` for
`x ≫ knee`, with smooth interpolation across the knee. Commonly used
for hyperparameters that can be zero (e.g. RV jitter where "no extra
jitter" is a legitimate posterior mode).

# Fields
- `knee::T` : knee location, must be `> 0`.
- `upper::T`: upper bound, must be `> knee`.
"""
struct ModJeffreys{T<:Real} <: ContinuousUnivariateDistribution
    knee::T
    upper::T

    function ModJeffreys{T}(knee::T, upper::T) where {T<:Real}
        knee > 0 || throw(ArgumentError("ModJeffreys requires knee > 0"))
        upper > knee || throw(ArgumentError("ModJeffreys requires upper > knee"))
        return new{T}(knee, upper)
    end
end

ModJeffreys(knee::Real, upper::Real) = begin
    T = promote_type(typeof(knee), typeof(upper), Float64)
    ModJeffreys{T}(T(knee), T(upper))
end

Distributions.minimum(d::ModJeffreys{T}) where {T} = zero(T)
Distributions.maximum(d::ModJeffreys{T}) where {T} = d.upper
Distributions.params(d::ModJeffreys) = (d.knee, d.upper)
Base.eltype(::Type{ModJeffreys{T}}) where {T} = T

# Normalisation constant: ∫₀^upper 1/(x+knee) dx = log((knee+upper)/knee)
# _modjeffreys_log_norm: log of the normalisation constant ∫₀^upper 1/(x+k) dx.
# norm = log((k+upper)/k), so log(norm) = log(log((k+upper)/k)).
@inline _modjeffreys_norm(d::ModJeffreys) = log((d.knee + d.upper) / d.knee)
@inline _modjeffreys_log_norm(d::ModJeffreys) = log(_modjeffreys_norm(d))

function Distributions.logpdf(d::ModJeffreys, x::Real)
    if x < 0 || x > d.upper
        return oftype(float(x), -Inf)
    end
    # p(x) = 1/((x+k) * norm) where norm = log((k+upper)/k)
    # logpdf = -log(x+k) - log(norm)
    return -log(x + d.knee) - _modjeffreys_log_norm(d)
end

function Distributions.cdf(d::ModJeffreys, x::Real)
    if x <= 0
        return zero(float(x))
    elseif x >= d.upper
        return one(float(x))
    end
    return log((x + d.knee) / d.knee) / _modjeffreys_norm(d)
end

function Distributions.quantile(d::ModJeffreys, u::Real)
    # CDF: u = log((x+k)/k) / norm  where norm = log((k+upper)/k)
    # ⇒  (x+k)/k = exp(u * norm)
    # ⇒  x = k * (exp(u * norm) - 1)
    if u <= 0
        return zero(float(u))
    elseif u >= 1
        return oftype(float(u), d.upper)
    end
    norm = _modjeffreys_norm(d)
    return d.knee * (exp(u * norm) - 1)
end

Base.rand(rng::AbstractRNG, d::ModJeffreys) = quantile(d, rand(rng))

Distributions.insupport(d::ModJeffreys, x::Real) = (x >= 0) && (x <= d.upper)

# =====================================================================
# Sine — isotropic-orbit inclination prior on [0, π]
# =====================================================================

"""
    Sine()

Sine distribution on `[0, π]` with PDF `p(i) = sin(i)/2`. Equivalent
to a uniform prior on `cos(i) ∈ [-1, 1]` — i.e. the assumption that
orbital orientations are isotropic in 3-D space.

Use this prior for inclination in any astrometric or direct-imaging
fit. Without it (e.g. `Uniform(0, π)` on i directly), the chain can
escape into face-on (i ≈ 0 or π) modes where M_sec sin i is satisfied
by huge M_sec × tiny sin i — physically degenerate but numerically
allowed. EMPEROR II uses this prior; orvara uses the equivalent
sin(i) penalty in its log-prior.
"""
struct Sine <: ContinuousUnivariateDistribution end

Distributions.minimum(::Sine) = 0.0
Distributions.maximum(::Sine) = π
Distributions.params(::Sine) = ()
Base.eltype(::Type{Sine}) = Float64

function Distributions.logpdf(::Sine, x::Real)
    if x < 0 || x > π
        return oftype(float(x), -Inf)
    end
    return log(sin(x) / 2)
end

# CDF: F(i) = ∫₀ⁱ sin(t)/2 dt = (1 − cos i)/2
function Distributions.cdf(::Sine, x::Real)
    if x <= 0
        return zero(float(x))
    elseif x >= π
        return one(float(x))
    end
    return (1 - cos(x)) / 2
end

# Inverse CDF: i = acos(1 − 2u)
function Distributions.quantile(::Sine, u::Real)
    if u <= 0
        return zero(float(u))
    elseif u >= 1
        return oftype(float(u), π)
    end
    return acos(1 - 2 * u)
end

Base.rand(rng::AbstractRNG, d::Sine) = quantile(d, rand(rng))
Distributions.insupport(::Sine, x::Real) = (x >= 0) && (x <= π)

# =====================================================================
# WrappedUniform — uniform on a circle, on one chart of it
# =====================================================================

"""
    WrappedUniform(lo, hi)

Uniform distribution on a CIRCLE of circumference `hi - lo`, charted on
`[lo, hi]`: density `1/(hi - lo)` on the chart and zero outside it, the same
density as `Uniform(lo, hi)`. Under a periodic likelihood it is a full-circle
angle (src/circular.jl): the samplers move its chart's seam to the emptiest
arc of the posterior, so the seam is never where the posterior is, and the
draws are reported in one contiguous window.

It used to take every finite value, with no wall at all. A density periodic
over the whole line is improper, and under parallel tempering that is fatal:
the rungs near β = 0 sample the prior, the affine stretch move spreads an
ensemble on a flat direction geometrically, and the swaps carry the spread to
β = 1. Measured on an RM obliquity fit with `lambda_k1` under
`WrappedUniformPrior(-π, π)` (`pt_emcee`, 8 rungs × 32 walkers, 3000 steps):
λ reached ±1.6e12 rad in the hot rungs and 1.6e10 rad in the recorded cold
chain, 88% of the cold draws sat outside the chart, every stretch move that
paired walkers in different periods proposed a random angle, and the live
R-hat on λ was 1.48 (1.12 even unwrapped). Re-wrapping each walker into the
chart instead is not a valid MCMC move for an affine ensemble (the stretch
move's reverse proposal then lands a period away). On one chart the target
is proper, and the posterior on the circle is the same.

`quantile`, `rand` and `cdf` act on the chart, so nested samplers and prior
draws start inside it. Only correct for a parameter the likelihood reads
PERIODICALLY (through sin/cos); see `WrappedUniformPrior`.
"""
struct WrappedUniform <: ContinuousUnivariateDistribution
    lo::Float64
    hi::Float64
    function WrappedUniform(lo::Real, hi::Real)
        lo < hi || throw(ArgumentError("WrappedUniform requires lo < hi"))
        return new(Float64(lo), Float64(hi))
    end
end

Distributions.minimum(d::WrappedUniform) = d.lo
Distributions.maximum(d::WrappedUniform) = d.hi
Distributions.params(d::WrappedUniform) = (d.lo, d.hi)
Base.eltype(::Type{WrappedUniform}) = Float64
Distributions.logpdf(d::WrappedUniform, x::Real) =
    d.lo <= x <= d.hi ? -log(d.hi - d.lo) * one(float(x)) : oftype(float(x), -Inf)
Distributions.cdf(d::WrappedUniform, x::Real) =
    clamp((x - d.lo) / (d.hi - d.lo), zero(float(x)), one(float(x)))
Distributions.quantile(d::WrappedUniform, u::Real) = d.lo + (d.hi - d.lo) * u
Base.rand(rng::AbstractRNG, d::WrappedUniform) = quantile(d, rand(rng))
Distributions.insupport(d::WrappedUniform, x::Real) = d.lo <= x <= d.hi

# =====================================================================
# WrappedSine — the isotropic inclination prior on a circle
# =====================================================================

"""
    fold_inclination(x) -> i ∈ [0, π]

The physical inclination of a sampled value `x`: `|x|` reduced to `[0, π]`
through `x ≡ x + 2π` and `x ≡ -x`. A value already in `[0, π]` is returned
untouched, bit for bit, so an inclination sampled under a bounded prior reads
exactly as before.

Every likelihood sees the orbit through `planet_inc`, which returns this: RVs
through `|K|` (or `M_sec sin i`, with `sin(fold(x)) = |sin x|`), transits
through `cos i`, astrometry through the sky projection. `x` and `-x`, and
`x + 2πn`, are therefore one orbit, which is what lets the inclination be
sampled on a circle ([`WrappedSine`](@ref)).

Generic over `Real`: it is on the AD path (ForwardDiff, ReverseDiff, Enzyme),
and uses only `abs`, comparisons and `mod`, like `kepler_solve`'s fold.
"""
@inline function fold_inclination(x::Real)
    y = abs(x)
    y <= π && return y
    two_π = oftype(y, 2π)
    y = mod(y, two_π)
    return y <= π ? y : two_π - y
end

const _WRAPPED_SINE_LO = -π / 2
const _WRAPPED_SINE_HI = 3π / 2

"""
    WrappedSine(lo = -π/2, hi = lo + 2π)

The isotropic inclination prior `sin(i)/2` on `[0, π]`, lifted to a CIRCLE of
circumference 2π: density `|sin x|/4` on the chart `[lo, hi]`, which covers
the circle once. Folded to `[0, π]` with [`fold_inclination`](@ref), it is
exactly `sin(i)/2` again -- the two representatives `x` and `2π - x` (or
`-x`) of each inclination carry half of its mass each.

This is what a Sine prior on an orbital inclination `inc_k<N>` becomes in the
layout the samplers evaluate (`config.priors` keeps `SinePrior()` as the user
wrote it). Under the bounded `Sine` the samplers met a wall at `i = π` (and
`0`): the logit transform sent it to `y = ±∞`, the ensemble walkers piled
against it, and a near-face-on retrograde orbit was reported as railed. Every
likelihood reads the inclination through `planet_inc`, which folds, so on the
circle a walker passes through `i = π` into the mirror representative.

The chart is a window on the circle, like a full-circle angle's: the density
is 2π-periodic, so where its seam sits changes nothing but the walls, and the
samplers move it to where the posterior and its mirror image are thinnest
(src/circular.jl). It starts at `[-π/2, 3π/2]`, centred on the physical half
`[0, π]`, whose edges are the mirror image of `i = 90°`: right for a face-on
or inclined orbit, and moved to a pole for an edge-on one, whose mirror mode
those edges would cut. The default chart's median is `π/2`, so code that parks
a walker at the prior median lands on the prior's mode.

The density is zero outside the chart, as `WrappedUniform`'s is, because the
periodic density on the whole line is improper: a parallel-tempering rung
near β = 0 samples the prior, and there an ensemble spread over every period
of it without bound -- inclination draws from -4.7e3 to 2.1e4 rad in a 1500
step `pt_emcee` run -- and the swaps carried them to β = 1. On one chart the
target is proper, and the folded posterior is the same.

`quantile`, `cdf` and `rand` act on the chart, with `quantile` the exact
inverse of `cdf` there, so nested samplers and prior draws start inside it.
"""
struct WrappedSine <: ContinuousUnivariateDistribution
    lo::Float64
    hi::Float64
end
WrappedSine() = WrappedSine(_WRAPPED_SINE_LO, _WRAPPED_SINE_HI)

Distributions.minimum(d::WrappedSine) = d.lo
Distributions.maximum(d::WrappedSine) = d.hi
Distributions.params(::WrappedSine) = ()
Base.eltype(::Type{WrappedSine}) = Float64
Distributions.logpdf(d::WrappedSine, x::Real) =
    d.lo <= x <= d.hi ?
        log(abs(sin(x))) - log(oftype(float(x), 4)) : oftype(float(x), -Inf)

# The CDF on the reference chart [-π/2, 3π/2], ∫_{-π/2}^x |sin t|/4 dt: a
# quarter of the mass on [-π/2, 0], half on [0, π], a quarter on [π, 3π/2].
function _wrapped_sine_cdf0(x::Real)
    if x <= _WRAPPED_SINE_LO
        return zero(float(x))
    elseif x >= _WRAPPED_SINE_HI
        return one(float(x))
    elseif x <= 0
        return cos(x) / 4
    elseif x <= π
        return (2 - cos(x)) / 4
    end
    return 1 + cos(x) / 4
end

# Its inverse, piece by piece. On the middle half it is `Sine`'s acos(1 - 2u')
# at u' = 2u - 1/2.
function _wrapped_sine_quantile0(u::Real)
    if u <= 0
        return oftype(float(u), _WRAPPED_SINE_LO)
    elseif u >= 1
        return oftype(float(u), _WRAPPED_SINE_HI)
    elseif u <= 0.25
        return -acos(4 * u)
    elseif u <= 0.75
        return acos(2 - 4 * u)
    end
    return oftype(float(u), 2π) - acos(4 * u - 4)
end

# A polar chart [lo, hi] (hi = lo + 2π) carries one unit of a 2π-periodic
# density. `cdf0` / `q0` are that density's CDF and its inverse on the
# reference chart [-π/2, 3π/2]; `_polar_cum` sums it over the line (one unit per
# period), and the chart's CDF is its increase from `lo`. On the reference
# chart both reduce to `cdf0` and `q0`, to the bit.
@inline function _polar_cum(cdf0, x::Real)
    k = floor((x - _WRAPPED_SINE_LO) / oftype(float(x), 2π))
    k == 0 && return cdf0(x)
    return k + cdf0(x - oftype(float(x), 2π) * k)
end

function _polar_cdf(cdf0, lo::Real, hi::Real, x::Real)
    x <= lo && return zero(float(x))
    x >= hi && return one(float(x))
    return clamp(_polar_cum(cdf0, x) - _polar_cum(cdf0, lo), zero(float(x)), one(float(x)))
end

function _polar_quantile(q0, cdf0, lo::Real, hi::Real, u::Real)
    u <= 0 && return oftype(float(u), lo)
    u >= 1 && return oftype(float(u), hi)
    v = _polar_cum(cdf0, lo) + u
    k = floor(v)
    x = k == 0 ? q0(v) : q0(v - k) + oftype(float(u), 2π) * k
    return clamp(x, oftype(float(u), lo), oftype(float(u), hi))
end

Distributions.cdf(d::WrappedSine, x::Real) =
    _polar_cdf(_wrapped_sine_cdf0, d.lo, d.hi, x)
Distributions.quantile(d::WrappedSine, u::Real) =
    _polar_quantile(_wrapped_sine_quantile0, _wrapped_sine_cdf0, d.lo, d.hi, u)

Base.rand(rng::AbstractRNG, d::WrappedSine) = quantile(d, rand(rng))
Distributions.insupport(d::WrappedSine, x::Real) = d.lo <= x <= d.hi

# =====================================================================
# Fixed — marker for non-sampled parameters
# =====================================================================

"""
    Fixed(value)

Marker type for a parameter held fixed at `value`. Not a distribution —
wrapped in `PriorSpec{Fixed{T}}` for API uniformity with sampled priors.
Fixed parameters contribute 0 to the total log-prior (they are not
random) and are not passed to the sampler.
"""
struct Fixed{T<:Real}
    value::T
end

# =====================================================================
# PriorSpec — the Nereus-level wrapper
# =====================================================================

"""
    PriorSpec{D}

Wraps a distribution or `Fixed` marker together with explicit hard
bounds `(lo, hi)`. All Nereus priors are of this type.

# Fields
- `dist::D` : underlying distribution or `Fixed` marker.
- `lo::Float64` : hard lower bound.
- `hi::Float64` : hard upper bound.

Store bounds explicitly (rather than introspecting `D`) so the sampler
layer can query `bounds(ps)` without having to case-split on wrapper
types like `Truncated{Normal{Float64}}`.
"""
struct PriorSpec{D} <: AbstractPrior
    dist::D
    lo::Float64
    hi::Float64

    function PriorSpec(dist::D, lo::Real, hi::Real) where {D}
        lo <= hi || throw(ArgumentError(
            "PriorSpec requires lo ≤ hi (got lo=$lo, hi=$hi)"))
        return new{D}(dist, Float64(lo), Float64(hi))
    end
end

# ---------------------------------------------------------------------
# Constructors for standard priors
# ---------------------------------------------------------------------

"""
    UniformPrior(lo, hi)

Uniform prior on `[lo, hi]`. Requires `lo < hi`.
"""
function UniformPrior(lo::Real, hi::Real)
    lo < hi || throw(ArgumentError("UniformPrior requires lo < hi"))
    return PriorSpec(Uniform(lo, hi), lo, hi)
end

"""
    NormalPrior(μ, σ, lo, hi)
    NormalPrior(μ, σ)

Normal prior with mean `μ` and standard deviation `σ`.

The four-argument form truncates to `[lo, hi]` via
`truncated(Normal(μ, σ), lo, hi)`. The two-argument form returns an
unbounded Normal with `(-Inf, Inf)` bounds — perfectly valid for priors
on unconstrained quantities (e.g. systemic velocity, offsets) but
requires the sampler stack to handle infinite endpoints. In particular,
nested samplers must clip `u` away from `0` and `1` before calling
`quantile`, since `quantile(Normal(μ,σ), 0) = -Inf`.
"""
function NormalPrior(μ::Real, σ::Real, lo::Real, hi::Real)
    σ > 0 || throw(ArgumentError("NormalPrior requires σ > 0"))
    lo < hi || throw(ArgumentError("NormalPrior requires lo < hi"))
    return PriorSpec(truncated(Normal(μ, σ), lo, hi), lo, hi)
end

function NormalPrior(μ::Real, σ::Real)
    σ > 0 || throw(ArgumentError("NormalPrior requires σ > 0"))
    return PriorSpec(Normal(μ, σ), -Inf, Inf)
end

"""
    WrappedUniformPrior(lo, hi)

Uniform prior on a circle of circumference `2π`, charted on `[lo, hi]`. Use it
for an angle the likelihood reads only periodically -- the sky-projected
obliquity `lambda_k<k>` is the case it exists for. The span must be one full
period, `2π`, or the density would not be periodic.

It is sampled exactly as a `UniformPrior` over one period of a full-circle
angle is (src/circular.jl): the density is zero outside the chart, which keeps
every tempered rung proper (see `WrappedUniform` for what happened without),
and the samplers move the chart's seam to the emptiest arc of the posterior.
`bounds` returns the current chart, which is where prior draws and
nested-sampling transforms land and where the reported draws are relabelled.
"""
function WrappedUniformPrior(lo::Real, hi::Real)
    lo < hi || throw(ArgumentError("WrappedUniformPrior requires lo < hi"))
    isapprox(hi - lo, 2π; rtol = 1e-4) || throw(ArgumentError(
        "WrappedUniformPrior must span exactly one period (2π); got $(hi - lo). " *
        "A wrapped prior over a different span is not periodic."))
    return PriorSpec(WrappedUniform(lo, hi), lo, hi)
end

"""
    WrappedSinePrior(lo = -π/2, hi = lo + 2π)

[`WrappedSine`](@ref) with its chart `[lo, hi]` as the bounds: the isotropic
inclination prior on a circle, with no wall at `0` or `π`. Not something to
write in a config: the layout builds it from a `SinePrior()` on an orbital or
stellar inclination (see [`SinePrior`](@ref), [`polar_lift`](@ref)), on the
default chart, and the samplers move the chart (`set_circular_window!`).
"""
WrappedSinePrior(lo::Real = _WRAPPED_SINE_LO, hi::Real = lo + 2π) =
    PriorSpec(WrappedSine(Float64(lo), Float64(hi)), lo, hi)

# =====================================================================
# PolarFold — any prior on a polar angle [0, π], lifted to the circle
# =====================================================================

"""
    PolarFold(base, lo = -π/2, hi = lo + 2π)

The prior `base` (a `PriorSpec` on exactly `[0, π]`) of a POLAR angle -- an
inclination, orbital or stellar -- lifted to a circle of circumference 2π:
density `p(fold_inclination(x))/2` on the chart `[lo, hi]`, zero outside it.
Folded to `[0, π]` it is exactly `base` again: the two representatives `x`
and `-x` (or `2π - x`) of each inclination carry half of its mass each.
[`WrappedSine`](@ref) is the case `base = SinePrior()`, kept as its own type.

A polar angle's `[0, π]` has no edge a posterior can rail against: 0 and π are
the poles, and a sampler passing through one comes out on the other side of
it. Under `base` itself the samplers met walls there. This is only correct for
a parameter every likelihood reads through `fold_inclination`, where `x`,
`-x` and `x + 2π` are one configuration; the layout lifts only those
(`polar_lift`). The density is 2π-periodic, so the chart is a window the
samplers move, as for [`WrappedSine`](@ref); it starts at `[-π/2, 3π/2]`.
"""
struct PolarFold{P} <: ContinuousUnivariateDistribution
    base::P
    lo::Float64
    hi::Float64
end
PolarFold(base) = PolarFold(base, _WRAPPED_SINE_LO, _WRAPPED_SINE_HI)

Distributions.minimum(d::PolarFold) = d.lo
Distributions.maximum(d::PolarFold) = d.hi
Base.eltype(::Type{<:PolarFold}) = Float64
Distributions.logpdf(d::PolarFold, x::Real) =
    d.lo <= x <= d.hi ?
        logpdf(d.base, fold_inclination(x)) - log(oftype(float(x), 2)) :
        oftype(float(x), -Inf)

# The CDF on the reference chart [-π/2, 3π/2] from the base CDF F on [0, π]:
# the mirror quarter [-π/2, 0] holds (F(π/2) - F(-x))/2, the physical half
# [0, π] F/2 on top, and the mirror quarter [π, 3π/2] the rest.
function _polar_fold_cdf0(d::PolarFold, x::Real)
    x <= _WRAPPED_SINE_LO && return zero(float(x))
    x >= _WRAPPED_SINE_HI && return one(float(x))
    Fh = cdf(d.base, π / 2)
    x <= 0 && return (Fh - cdf(d.base, -x)) / 2
    x <= π && return (Fh + cdf(d.base, x)) / 2
    return Fh / 2 + 1 - cdf(d.base, 2π - x) / 2
end

function _polar_fold_quantile0(d::PolarFold, u::Real)
    u <= 0 && return oftype(float(u), _WRAPPED_SINE_LO)
    u >= 1 && return oftype(float(u), _WRAPPED_SINE_HI)
    Fh = cdf(d.base, π / 2)
    a = Fh / 2
    u <= a && return -quantile(d.base, clamp(Fh - 2u, 0, 1))
    u <= a + 0.5 && return quantile(d.base, clamp(2u - Fh, 0, 1))
    return oftype(float(u), 2π) - quantile(d.base, clamp(Fh + 2 - 2u, 0, 1))
end

Distributions.cdf(d::PolarFold, x::Real) =
    _polar_cdf(y -> _polar_fold_cdf0(d, y), d.lo, d.hi, x)
Distributions.quantile(d::PolarFold, u::Real) =
    _polar_quantile(v -> _polar_fold_quantile0(d, v), y -> _polar_fold_cdf0(d, y),
                    d.lo, d.hi, u)

Base.rand(rng::AbstractRNG, d::PolarFold) = quantile(d, rand(rng))
Distributions.insupport(d::PolarFold, x::Real) = d.lo <= x <= d.hi

"""
    PolarFoldPrior(base::PriorSpec; lo = -π/2, hi = lo + 2π)

[`PolarFold`](@ref) of `base` on the chart `[lo, hi]`, which are the bounds. A
`SinePrior` lifts to [`WrappedSinePrior`](@ref). Not something to write in a
config: the layout builds it on the default chart (see [`polar_lift`](@ref)),
and the samplers move the chart.
"""
function PolarFoldPrior(base::PriorSpec; lo::Real = _WRAPPED_SINE_LO,
                        hi::Real = lo + 2π)
    _spans_polar(base) || throw(ArgumentError(
        "PolarFoldPrior needs a prior on exactly [0, π]; got [$(base.lo), $(base.hi)]"))
    base.dist isa Sine && return WrappedSinePrior(lo, hi)
    return PriorSpec(PolarFold(base, Float64(lo), Float64(hi)), lo, hi)
end

# A prior whose support is the whole polar range [0, π] (to the span tolerance
# of a full-circle window), of a type `pack_priors` packs exactly.
_spans_polar(ps::PriorSpec) =
    (ps.dist isa Sine || ps.dist isa Distributions.Uniform ||
     ps.dist isa Distributions.Truncated{<:Distributions.Normal}) &&
    abs(ps.lo) <= 1e-4 * π && abs(ps.hi - π) <= 1e-4 * π

"""
    polar_lift(ps::PriorSpec) -> PriorSpec

The prior the samplers evaluate for a polar angle whose user prior is `ps`:
[`PolarFoldPrior`](@ref) when `ps` covers exactly `[0, π]` (Sine, Uniform or
a Normal truncated there), `ps` itself otherwise. A prior on a sub-range
(`UniformPrior(0, π/2)`, a Normal truncated inside `[0, π]`) is the user's
choice: its edges are walls the user drew, and they stay.
"""
polar_lift(ps::PriorSpec) = _spans_polar(ps) ? PolarFoldPrior(ps) : ps

# =====================================================================
# WrappedPushforward — a prior over one or more periods, read on the circle
# =====================================================================

const _PUSH_NORMAL  = 1
const _PUSH_UNIFORM = 2

"""
    WrappedPushforward

The prior a user wrote for a full-circle angle, pushed forward onto the circle:
density `p̃(θ) = Σₙ p(θ + 2πn)` over one period, charted on `[lo, hi]` (zero
outside the chart). The likelihood reads the angle periodically, so what the
data constrain is `θ mod 2π`, and `p̃` is exactly the prior that `p` puts on it:
the posterior on the circle and the evidence are the same as for `p` on the
line. On one chart, with the seam moved off the posterior like any full-circle
angle (src/circular.jl), nothing is left to rail against:

* a Normal `N(μ, σ)`, untruncated or truncated to `[blo, bhi]` with
  `bhi - blo ≥ 2π`, becomes the wrapped normal (each term kept only where
  `p` has support). Truncated to exactly one period, that is the periodic
  extension of the truncated Normal. On the line a Normal on an angle put a
  wall at its truncation (`±π`), or, untruncated, split a posterior near
  `μ ± π` into two copies a period apart;
* a Uniform over more than one period becomes `#{n : θ + 2πn ∈ [blo, bhi]} /
  (bhi - blo)`: uniform when the span is a whole number of periods, a step
  otherwise.

`ref` is the lower edge of the window the draws are reported in (the user's
own window when it was one period, else `μ - π`, or for a Uniform the period
centred in `[blo, bhi]`). Built by the layout
(`circular_lift`), never written in a config.
"""
struct WrappedPushforward <: ContinuousUnivariateDistribution
    kind::Int
    μ::Float64
    σ::Float64
    blo::Float64
    bhi::Float64
    logZ::Float64
    ref::Float64
    lo::Float64
    hi::Float64
end

Distributions.minimum(d::WrappedPushforward) = d.lo
Distributions.maximum(d::WrappedPushforward) = d.hi
Base.eltype(::Type{WrappedPushforward}) = Float64

"""
    wrapped_push_logpdf(x, kind, μ, σ, blo, bhi, logZ) -> Real

`log p̃(x)` of a [`WrappedPushforward`](@ref) at any finite `x` (periodic, no
chart check). Generic over `Real` (ForwardDiff, ReverseDiff, Enzyme): the
terms that enter are picked by `floor`/`ceil` on the value, the sum is a
log-sum-exp of differentiable terms.
"""
@inline function wrapped_push_logpdf(x::Real, kind::Int, μ::Float64, σ::Float64,
                                     blo::Float64, bhi::Float64, logZ::Float64)
    two_π = 2π
    if kind == _PUSH_UNIFORM
        c = floor(Int, (bhi - x) / two_π) - ceil(Int, (blo - x) / two_π) + 1
        return c > 0 ? (log(c) - log(bhi - blo)) * one(float(x)) :
                       oftype(float(x), -Inf)
    end
    # Normal: the representatives within 12σ of μ, inside [blo, bhi].
    nc = floor(Int, (μ - x) / two_π + 0.5)
    M = min(ceil(Int, 12σ / two_π) + 1, 64)
    nlo, nhi = nc - M, nc + M
    isfinite(blo) && (nlo = max(nlo, ceil(Int, (blo - x) / two_π)))
    isfinite(bhi) && (nhi = min(nhi, floor(Int, (bhi - x) / two_π)))
    if nlo > nhi
        # Nothing within 12σ of μ: the admissible representative nearest μ,
        # alone (the others are smaller by more than e^-72).
        n = nc
        isfinite(blo) && (n = max(n, ceil(Int, (blo - x) / two_π)))
        isfinite(bhi) && (n = min(n, floor(Int, (bhi - x) / two_π)))
        z = (x + two_π * n - μ) / σ
        return -z * z / 2 - log(σ) - log(two_π) / 2 - logZ
    end
    m = oftype(float(x), -Inf)
    for n in nlo:nhi
        z = (x + two_π * n - μ) / σ
        m = max(m, -z * z / 2)
    end
    s = zero(m)
    for n in nlo:nhi
        z = (x + two_π * n - μ) / σ
        s += exp(-z * z / 2 - m)
    end
    return m + log(s) - log(σ) - log(two_π) / 2 - logZ
end

Distributions.logpdf(d::WrappedPushforward, x::Real) =
    d.lo <= x <= d.hi ?
        wrapped_push_logpdf(x, d.kind, d.μ, d.σ, d.blo, d.bhi, d.logZ) :
        oftype(float(x), -Inf)

# Base mass of [a, b] ∩ [blo, bhi], normalised.
function _push_mass(d::WrappedPushforward, a::Real, b::Real)
    a, b = max(a, d.blo), min(b, d.bhi)
    b <= a && return 0.0
    d.kind == _PUSH_UNIFORM && return (b - a) / (d.bhi - d.blo)
    N = Distributions.Normal(d.μ, d.σ)
    return exp(Distributions.logdiffcdf(N, b, a) - d.logZ)
end

# The periods n whose copy [lo + 2πn, hi + 2πn] of the chart can hold mass.
function _push_periods(d::WrappedPushforward)
    L = d.kind == _PUSH_NORMAL ? max(d.blo, d.μ - 40d.σ) : d.blo
    U = d.kind == _PUSH_NORMAL ? min(d.bhi, d.μ + 40d.σ) : d.bhi
    return floor(Int, (L - d.hi) / 2π):ceil(Int, (U - d.lo) / 2π)
end

function Distributions.cdf(d::WrappedPushforward, x::Real)
    x <= d.lo && return 0.0
    x >= d.hi && return 1.0
    s = 0.0
    for n in _push_periods(d)
        s += _push_mass(d, d.lo + 2π * n, x + 2π * n)
    end
    return clamp(s, 0.0, 1.0)
end

# Bisection on the chart: prior draws and nested-sampling transforms only.
function Distributions.quantile(d::WrappedPushforward, u::Real)
    u <= 0 && return d.lo
    u >= 1 && return d.hi
    a, b = d.lo, d.hi
    for _ in 1:80
        m = (a + b) / 2
        cdf(d, m) < u ? (a = m) : (b = m)
    end
    return (a + b) / 2
end

Base.rand(rng::AbstractRNG, d::WrappedPushforward) = quantile(d, rand(rng))
Distributions.insupport(d::WrappedPushforward, x::Real) = d.lo <= x <= d.hi

# The same pushforward on another chart [lo, hi] (src/circular.jl moves it).
_rechart(d::WrappedPushforward, lo::Real, hi::Real) =
    WrappedPushforward(d.kind, d.μ, d.σ, d.blo, d.bhi, d.logZ, d.ref,
                       Float64(lo), Float64(hi))

"""
    circular_lift(ps::PriorSpec) -> PriorSpec

The prior the samplers evaluate for a full-circle angle (one the likelihood
reads periodically) whose user prior is `ps`:

* a Uniform over exactly one period, or a `WrappedUniformPrior`: `ps` itself;
* a Uniform over more than one period, or a Normal whose support covers at
  least one period (untruncated, or truncated to `bhi - blo ≥ 2π`): its
  [`WrappedPushforward`](@ref) on one period -- charted on `[μ - π, μ + π]`
  for a Normal (unless it was truncated to exactly one period, which is kept
  as the chart), on `[blo, blo + 2π]` for a Uniform;
* anything else -- an arc shorter than a period, a prior of another family --
  `ps` itself: its walls are the user's.
"""
function circular_lift(ps::PriorSpec)
    d = ps.dist
    span = ps.hi - ps.lo
    tol = 1e-4 * 2π
    if d isa Distributions.Uniform
        span > 2π + tol || return ps
        # Charted on the period centred in the user's range: U(-2π, 2π) is
        # reported on [-π, π), and a value written inside the middle period
        # of the range is on the chart as written.
        lo = (ps.lo + ps.hi) / 2 - π
        return PriorSpec(WrappedPushforward(_PUSH_UNIFORM, NaN, NaN, ps.lo, ps.hi,
                                            0.0, lo, lo, lo + 2π),
                         lo, lo + 2π)
    end
    N = d isa Distributions.Normal ? d :
        d isa Distributions.Truncated{<:Distributions.Normal} ? d.untruncated : nothing
    N === nothing && return ps
    span >= 2π - tol || return ps
    μ, σ = Float64(N.μ), Float64(N.σ)
    logZ = isfinite(ps.lo) || isfinite(ps.hi) ?
           Float64(Distributions.logdiffcdf(N, ps.hi, ps.lo)) : 0.0
    one_period = abs(span - 2π) <= tol
    lo = one_period ? ps.lo : μ - π
    hi = one_period ? ps.hi : μ + π
    return PriorSpec(WrappedPushforward(_PUSH_NORMAL, μ, σ, ps.lo, ps.hi, logZ,
                                        lo, lo, hi), lo, hi)
end

"""
    is_wrapped(ps) -> Bool

`true` for a prior the samplers move on the line with no logit (identity
transform): a polar angle lifted to its circle, [`WrappedSinePrior`](@ref) or
[`PolarFoldPrior`](@ref), whose support is the chart `[-π/2, 3π/2]` with the
poles `0` and `π` inside it. A `WrappedUniformPrior` is not: it is a chart of
a circle like a full-circle `UniformPrior`, walled at its seam, which the
samplers move (src/circular.jl), and a logit serves it as it does the Uniform.
"""
is_wrapped(ps::PriorSpec) = is_cyclic_inclination(ps)

"""
    is_cyclic_inclination(ps) -> Bool

`true` for a polar angle sampled on a circle -- a [`WrappedSinePrior`](@ref)
or [`PolarFoldPrior`](@ref): an orbital or stellar inclination read through
[`fold_inclination`](@ref) and reported folded to `[0, π]`.
"""
is_cyclic_inclination(ps::PriorSpec) = ps.dist isa WrappedSine || ps.dist isa PolarFold

"""
    SinePrior()

Isotropic inclination prior: `p(i) = sin(i)/2` on `[0, π]`. Equivalent
to uniform-in-cos(i). Required for any orbit fit where inclination is
a sampled parameter — without it the chain can escape into face-on
(i ≈ 0) modes where huge M_sec × tiny sin i degenerately satisfies
the RV mass function.

On an inclination -- orbital (`inc_k<N>`) or stellar (`i_star`) -- the
samplers do not see the bounded `[0, π]` version: the layout carries the same prior on a circle,
[`WrappedSinePrior`](@ref), with density `|sin x|/4` and no wall at `0` or
`π`. The inclination is periodic there because every likelihood reads it
through [`fold_inclination`](@ref) -- `x`, `-x` and `x + 2π` are one orbit --
and folded to `[0, π]` it is exactly `sin(i)/2` again. The draws are folded
before anything reads them, so chains, tables and plots report
`i ∈ [0, π]`, and a posterior near `0` or `π` (face-on, retrograde) is not a
rail. `config.priors` keeps `SinePrior()` as written. A Uniform or truncated
Normal on all of `[0, π]` is lifted the same way (`PolarFoldPrior`).
"""
SinePrior() = PriorSpec(Sine(), 0.0, π)

"""
    LogUniformPrior(lo, hi)

Log-uniform (Jeffreys) prior on `[lo, hi]`. Requires `lo > 0`.
Density `p(x) ∝ 1/x`. Use this for strictly-positive scale parameters
(periods, amplitudes, jitter) where you want prior mass per decade
rather than per unit.
"""
function LogUniformPrior(lo::Real, hi::Real)
    lo > 0 || throw(ArgumentError("LogUniformPrior requires lo > 0"))
    lo < hi || throw(ArgumentError("LogUniformPrior requires lo < hi"))
    return PriorSpec(LogUniform(lo, hi), lo, hi)
end

"""
    BetaPrior(a, b; lo=0.0, hi=1.0)

Beta(`a`, `b`) distribution, optionally affine-scaled to `[lo, hi]`.
Useful for eccentricity priors following Kipping 2013 (Beta(0.867, 3.03)
on `[0, 1]`) and for any parameter with natural bounded support.
"""
function BetaPrior(a::Real, b::Real; lo::Real=0.0, hi::Real=1.0)
    a > 0 || throw(ArgumentError("BetaPrior requires a > 0"))
    b > 0 || throw(ArgumentError("BetaPrior requires b > 0"))
    lo < hi || throw(ArgumentError("BetaPrior requires lo < hi"))
    base = Beta(a, b)
    dist = (lo == 0.0 && hi == 1.0) ? base : (lo + (hi - lo) * base)
    return PriorSpec(dist, lo, hi)
end

"""
    ModJeffreysPrior(knee, upper)

Modified Jeffreys prior (Gregory 2005) on `[0, upper]`, density
`∝ 1/(x + knee)`. For `x ≪ knee` behaves as flat, for `x ≫ knee` as
Jeffreys `1/x`. Good choice for hyperparameters that can legitimately
be zero (jitter, extra scatter, activity amplitudes).
"""
function ModJeffreysPrior(knee::Real, upper::Real)
    return PriorSpec(ModJeffreys(knee, upper), 0.0, upper)
end

"""
    HalfCauchyPrior(scale, upper=Inf)

Half-Cauchy prior on `[0, upper]`, normalised for the truncation. Its mode
is zero and its untruncated median is `scale`. Jitter defaults use the
median formal uncertainty as `scale`, with upper bounds of 2e4 m/s for RVs
and 1000 times the scale for astrometry.
"""
HalfCauchyPrior(scale::Real, upper::Real=Inf) = PriorSpec(HalfCauchy(scale, upper), 0.0, upper)

"""
    FixedPrior(value)

Parameter held fixed at `value`. Not sampled — contributes 0 to the
total log-prior.
"""
function FixedPrior(value::Real)
    return PriorSpec(Fixed(Float64(value)), Float64(value), Float64(value))
end

# ---------------------------------------------------------------------
# Prior names: the spellings a config or a prior dict may use
# ---------------------------------------------------------------------

"""
    PRIOR_ALIASES

Every accepted spelling of a prior's `type`, keyed by canonical name. The
`run_job` config (`{"type": …, "args": […]}`) and the prior dicts of the
`fit_*` API and the Python client (`{"type": …, "mu": …, "sigma": …}`) both
resolve names through it, so `"gaussian"`, `"norm"`, `"Normal"` and
`"NormalPrior"` are the same prior.

Matching ignores case, spaces, `_`, `-`, `.` and a trailing `prior`:
`"log_uniform"`, `"Log-Uniform"` and `"LogUniformPrior"` are all `loguniform`.
"""
const PRIOR_ALIASES = (
    uniform        = ("uniform", "unif", "flat", "box", "boxcar", "tophat"),
    normal         = ("normal", "norm", "gaussian", "gauss"),
    truncnorm      = ("truncnorm", "truncnormal", "truncatednormal",
                      "truncatednorm", "truncgauss", "truncgaussian",
                      "truncatedgaussian"),
    loguniform     = ("loguniform", "logunif", "logflat", "jeffreys", "jeffrey",
                      "reciprocal"),
    modjeffreys    = ("modjeffreys", "modjeffrey", "modifiedjeffreys",
                      "modifiedjeffrey"),
    halfcauchy     = ("halfcauchy",),
    fixed          = ("fixed", "fix", "pinned", "delta", "deltafunction",
                      "dirac", "constant"),
    sine           = ("sine", "sin", "sini", "isotropic"),
    beta           = ("beta",),
    wrappeduniform = ("wrappeduniform", "wrapped", "circularuniform",
                      "periodicuniform"),
)

function _prior_key(name)
    k = replace(lowercase(strip(string(name))), r"[\s_\-.]" => "")
    return endswith(k, "prior") ? String(chop(k; tail = 5)) : k
end

const _PRIOR_BY_ALIAS = Dict{String, Symbol}(
    a => c for (c, as) in pairs(PRIOR_ALIASES) for a in as)

"`true` when `name` is any spelling in `PRIOR_ALIASES`."
is_prior_name(name) = haskey(_PRIOR_BY_ALIAS, _prior_key(name))

"The canonical prior names, comma-separated, for error messages."
prior_names() = join(keys(PRIOR_ALIASES), ", ")

"""
    canonical_prior(name) -> Symbol

The canonical name (`:uniform`, `:normal`, `:truncnorm`, …) of any spelling in
`PRIOR_ALIASES`. An unknown name throws an `ArgumentError` that lists every
accepted spelling.
"""
function canonical_prior(name)
    c = get(_PRIOR_BY_ALIAS, _prior_key(name), nothing)
    c === nothing || return c
    table = join(("  $c: " * join(as, ", ") for (c, as) in pairs(PRIOR_ALIASES)),
                 "\n")
    throw(ArgumentError(
        "unknown prior type $(repr(string(name))). Accepted names (case, " *
        "spaces, `_`, `-` and a trailing `Prior` are ignored):\n" * table))
end

# ---------------------------------------------------------------------
# Interface methods
# ---------------------------------------------------------------------

"""
    bounds(ps) -> (lo, hi)

Hard lower and upper bounds of the prior.
"""
bounds(ps::PriorSpec) = (ps.lo, ps.hi)

"""
    log_scale_shift(ps) -> Union{Float64, Nothing}

The `s` for which the prior is flat, or nearly so, in `log(x + s)`: `0` for
`LogUniformPrior`, the knee for `ModJeffreysPrior`. `nothing` for every other
prior, which is measured linearly.

"Within 1% of a bound" means 1% of the prior's range on that scale. Measured
linearly, 1% of LogUniform(0.1, 3000) is 30 d, so every period under 30 d read as
railed at the 0.1 d floor.
"""
log_scale_shift(ps::PriorSpec) = _log_scale_shift(ps.dist)
_log_scale_shift(::LogUniform) = 0.0
_log_scale_shift(d::ModJeffreys) = Float64(d.knee)
_log_scale_shift(_) = nothing

"""
    is_fixed(ps) -> Bool

`true` iff the parameter is held fixed (wraps `Fixed`).
"""
is_fixed(::PriorSpec{<:Fixed}) = true
is_fixed(::PriorSpec) = false

"""
    fixed_value(ps) -> value

Return the fixed value. Errors if `ps` is not a fixed prior.
"""
fixed_value(ps::PriorSpec{<:Fixed}) = ps.dist.value
fixed_value(ps::PriorSpec) = throw(ArgumentError("fixed_value called on non-fixed prior"))

"""
    in_support(ps, x) -> Bool

`true` iff `x` is within the hard bounds of the prior.
"""
in_support(ps::PriorSpec, x::Real) = ps.lo <= x <= ps.hi

# --- logpdf ----------------------------------------------------------

"""
    logpdf(ps::PriorSpec, x) -> log p(x)

Log prior density at `x`. Returns `-Inf` if `x` is outside the hard
bounds. For fixed priors, returns `0.0` (the fixed parameter contributes
nothing to the log-prior sum).
"""
function Distributions.logpdf(ps::PriorSpec{<:Fixed}, x::Real)
    # Fixed params contribute nothing to the log-prior sum. We don't
    # check `x == ps.dist.value` because in practice `logpdf` is never
    # called on a fixed prior by the sampler (fixed params are not in
    # the sampling vector). If it is called diagnostically, returning
    # 0.0 is the correct "no contribution" answer.
    return zero(float(x))
end

function Distributions.logpdf(ps::PriorSpec, x::Real)
    if !in_support(ps, x)
        return oftype(float(x), -Inf)
    end
    return logpdf(ps.dist, x)
end

# --- quantile --------------------------------------------------------

"""
    quantile(ps::PriorSpec, u)

Inverse CDF at `u ∈ [0, 1]`. Used for nested-sampling / Pigeons prior
transforms. For fixed priors always returns the fixed value regardless
of `u`.
"""
function Distributions.quantile(ps::PriorSpec{<:Fixed}, u::Real)
    return oftype(float(u), ps.dist.value)
end

function Distributions.quantile(ps::PriorSpec, u::Real)
    return quantile(ps.dist, u)
end

# Alias matching the nested-sampling convention.
"""
    prior_transform(u, ps) -> x

Transform a uniform sample `u ∈ [0, 1]` to a prior sample `x`. Alias for
`quantile(ps, u)` under the nested-sampling convention.
"""
prior_transform(u::Real, ps::PriorSpec) = quantile(ps, u)

# --- cdf -------------------------------------------------------------

function Distributions.cdf(ps::PriorSpec{<:Fixed}, x::Real)
    return x < ps.dist.value ? zero(float(x)) : one(float(x))
end

function Distributions.cdf(ps::PriorSpec, x::Real)
    if x <= ps.lo
        return zero(float(x))
    elseif x >= ps.hi
        return one(float(x))
    end
    return cdf(ps.dist, x)
end

# --- rand ------------------------------------------------------------

function Base.rand(rng::AbstractRNG, ps::PriorSpec{<:Fixed})
    return ps.dist.value
end

function Base.rand(rng::AbstractRNG, ps::PriorSpec)
    return rand(rng, ps.dist)
end

# Default RNG variant
Base.rand(ps::PriorSpec) = rand(Random.default_rng(), ps)

# =====================================================================
# Batch / collection operations
# =====================================================================

"""
    logpdf_sum(priors, values) -> Float64

Sum of `logpdf(p, v)` over paired `priors` and `values`. Both arguments
must support `eachindex` and have matching lengths. Short-circuits to
`-Inf` on the first out-of-support value for speed.
"""
function logpdf_sum(priors, values)
    n = length(priors)
    n == length(values) || throw(ArgumentError(
        "priors length ($n) must match values length ($(length(values)))"))
    total = zero(eltype(values))
    @inbounds for i in 1:n
        lp = logpdf(priors[i], values[i])
        if lp == -Inf
            return oftype(total, -Inf)
        end
        total += lp
    end
    return total
end

"""
    prior_transform!(dst, us, priors)

In-place prior transform: `dst[i] = quantile(priors[i], us[i])`.
Used by nested samplers that work in the unit hypercube and need to
map each coordinate through its parameter's prior.
"""
function prior_transform!(dst::AbstractVector, us::AbstractVector, priors)
    @assert length(dst) == length(us) == length(priors)
    @inbounds for i in eachindex(dst)
        dst[i] = quantile(priors[i], us[i])
    end
    return dst
end

# =====================================================================
# Physical validation
# =====================================================================
#
# A prior attached to a specific parameter must not permit unphysical
# values. For example, an eccentricity prior must not allow e < 0, and
# a fixed eccentricity of -1 is absurd. This section provides:
#
#   - `PHYSICAL_BOUNDS` : registry mapping parameter base names to their
#     physical ranges (a hard requirement from the physics of the
#     model, not a choice).
#   - `extract_base_name(param_name)` : strip mode prefix and instrument
#     / planet / order suffix from a full parameter name to find its
#     base-name key in `PHYSICAL_BOUNDS`.
#   - `physical_bounds(param_name)` : look up the physical range, or
#     `(-Inf, Inf)` for unknown parameters.
#   - `validate_physical(param_name, ps)` : assert that a prior is
#     physically consistent; throws `ArgumentError` on violation.
#
# Callers (typically the model layer at prior-registration time) are
# expected to invoke `validate_physical` before accepting a user-
# supplied prior. Unknown parameter names pass through silently — this
# function is strict only for parameters whose physics we know.
#
# Parameter-name conventions (astroEMPEROR-compatible):
#   - Planet params:  `P_k1`, `K_k2`, `ecc_k3`, `sesinw_k1`, `b_k2`, …
#   - RV instrument:  `gamma_HARPS`, `sigma_HARPS`
#   - PM instrument:  `offset_TESS`, `jitter_TESS`, `dilution_TESS`
#   - GP:             `rv-GP-tau_HARPS`, `pm-GP-S0`, `pm-GP-Q_TESS`
#   - ARMA:           `rv-phi_1,HARPS`, `pm-omega_2,TESS`
#   - LD groups:      `q1_TESS,TESS2`
#   - Activity:       `C_0,HARPS`
#   - Acceleration:   `acc_1`, `acc_2`
#   - Trends:         `trend_1,TESS`
#
# The mode prefix `rv-` or `pm-` is stripped first; then we split on
# the first `_` and take the head as the base name. This gives us
# `GP-tau`, `phi`, `q1`, etc.

"""
    PHYSICAL_BOUNDS :: Dict{String, Tuple{Float64,Float64}}

Registry of hard physical bounds per parameter base name. Priors on a
parameter must not extend beyond these bounds. Values are `(min, max)`
inclusive.

The physics encoded here is not negotiable — these bounds come from
the definitions of the quantities themselves (eccentricity ∈ [0, 1),
impact parameter ≥ 0, stellar density > 0, etc.). Parameters not in
this registry are treated as unrestricted and pass validation silently.
"""
const PHYSICAL_BOUNDS = Dict{String, Tuple{Float64, Float64}}(
    # --- Orbital ---
    "P"       => (0.0, Inf),       # Period [days]
    "K"       => (0.0, Inf),       # RV semi-amplitude [m/s]
    "e"       => (0.0, 1.0),       # Eccentricity (open upper end in practice)
    "ecc"     => (0.0, 1.0),       # astroEMPEROR alias for e
    "w"       => (-2π, 2π),        # Argument of periastron [rad]; periodic
    "Mo"      => (-2π, 2π),        # Mean anomaly [rad]
    "phic"    => (-2π, 2π),        # Transit phase 2π(Tc − t_ref_c)/P [rad]
    "sesinw"  => (-1.0, 1.0),      # √e sin ω
    "secosw"  => (-1.0, 1.0),      # √e cos ω
    "esinw"   => (-1.0, 1.0),      # e sin ω
    "ecosw"   => (-1.0, 1.0),      # e cos ω
    "Tp"      => (-Inf, Inf),      # Time of periastron [JD]
    "Tc"      => (-Inf, Inf),      # Time of transit center [JD]
    "TM"      => (-Inf, Inf),      # astroEMPEROR time parameter [JD]
    # --- Transit geometry ---
    "b"       => (0.0, 2.0),       # Impact parameter (allow grazing)
    "rr"      => (0.0, 1.0),       # Rp/Rs (user can narrow further)
    "r1"      => (0.0, 1.0),       # Espinoza 2018 r1
    "r2"      => (0.0, 1.0),       # Espinoza 2018 r2
    "a"       => (0.0, Inf),       # Semi-major axis (a/Rs or AU)
    "rho_s"   => (0.0, Inf),       # Stellar density [ρ☉] (multi-seg base)
    "inc"     => (0.0, Float64(π)), # Inclination [rad]
    "q1"      => (0.0, 1.0),       # Kipping LD
    "q2"      => (0.0, 1.0),       # Kipping LD
    # --- RV instrumental ---
    "gamma"   => (-Inf, Inf),      # Systemic velocity
    "sigma"   => (0.0, Inf),       # RV white-noise jitter
    "acc"     => (-Inf, Inf),      # Acceleration coefficient
    # --- Photometry instrumental ---
    "offset"  => (-Inf, Inf),      # Flux offset
    "jitter"  => (0.0, Inf),       # Flux white-noise jitter
    "dilution" => (0.0, 1.0),      # Transit dilution factor
    "trend"   => (-Inf, Inf),      # Polynomial trend coefficient
    # --- Activity ---
    "C"       => (-Inf, Inf),      # Activity-indicator coefficient
    # --- GP hyperparameters (amplitudes / timescales strictly positive) ---
    "GP-a"      => (0.0, Inf),     # Rotation / Matern / Exp amplitude
    "GP-tau"    => (0.0, Inf),     # Decay timescale
    "GP-p"      => (0.0, Inf),     # Rotation period
    "GP-f"      => (-Inf, Inf),    # Factor (log)
    "GP-taue"   => (0.0, Inf),     # Exp timescale
    "GP-taum"   => (0.0, Inf),     # Matern timescale
    "GP-S0"     => (0.0, Inf),     # SHO power
    "GP-omega0" => (0.0, Inf),     # SHO frequency
    "GP-Q"      => (0.0, Inf),     # SHO quality factor
    # --- ARMA (permissive; real constraints are stationarity) ---
    "phi"     => (-1.0, 1.0),
    "alpha"   => (-Inf, Inf),
    "omega"   => (-1.0, 1.0),
    "beta"    => (-Inf, Inf),
)

# Multi-segment base names — parameter names whose "base" contains an
# underscore and therefore should NOT be split at the first `_`. Any
# parameter name that equals one of these, or starts with it followed by
# a suffix separator (`_`, `,`, `k1`...), is recognised as that base.
#
# Keep this list tiny. Adding a new multi-segment base should be a
# deliberate architectural choice, not a dumping ground.
const _MULTI_SEGMENT_BASES = ("rho_s",)

"""
    extract_base_name(param_name::AbstractString) -> String

Extract the physics base name from a full parameter name.

Strips a leading `"rv-"` / `"pm-"` mode prefix if present, recognises
a small set of multi-segment base names (currently `"rho_s"`), and
otherwise returns everything before the first underscore.

# Examples
```
julia> extract_base_name("P_k1")
"P"

julia> extract_base_name("ecc_k3")
"ecc"

julia> extract_base_name("gamma_HARPS")
"gamma"

julia> extract_base_name("rv-GP-tau_HARPS")
"GP-tau"

julia> extract_base_name("pm-GP-p")
"GP-p"

julia> extract_base_name("C_0,HARPS")
"C"

julia> extract_base_name("rho_s")
"rho_s"
```
"""
function extract_base_name(param_name::AbstractString)
    s = param_name
    # Strip mode prefix `rv-` or `pm-`.
    if length(s) >= 3 && (SubString(s, 1, 3) == "rv-" || SubString(s, 1, 3) == "pm-")
        s = SubString(s, 4)
    end
    # Check multi-segment bases first — they take precedence over the
    # "split at first underscore" rule.
    for base in _MULTI_SEGMENT_BASES
        if s == base
            return base
        end
        # Match the base followed by a legal suffix separator so that
        # `rho_s_HARPS` (if it ever existed) matches but `rho_star` does
        # not.
        n = length(base)
        if length(s) > n + 1 && SubString(s, 1, n) == base
            sep = s[n+1]
            if sep == '_' || sep == ','
                return base
            end
        end
    end
    # Default: split on first underscore.
    idx = findfirst('_', s)
    if idx === nothing
        return String(s)
    end
    return String(SubString(s, 1, prevind(s, idx)))
end

"""
    physical_bounds(param_name) -> (min, max)

Look up the physical bounds for a parameter. Returns `(-Inf, Inf)` for
unknown parameters (no restriction).
"""
function physical_bounds(param_name::AbstractString)
    base = extract_base_name(param_name)
    return get(PHYSICAL_BOUNDS, base, (-Inf, Inf))
end

"""
    at_physical_floor(param_name, lo) -> Bool

Whether a prior's lower bound `lo` is the parameter's physical floor of zero
(`PHYSICAL_BOUNDS`): b ≥ 0, e ≥ 0, K ≥ 0, Rp/R★ ≥ 0, dilution ≥ 0, a GP
amplitude ≥ 0, ... A posterior piled there is at a value the quantity takes (a
central transit, a circular orbit, an undiluted light curve, no signal), not
held by the prior, so no rail check flags it: fit_health's `prior_rail`, the
science tables' `railed`, as the MAP's `railed` already did not
(src/samplers/map.jl). A nonzero lower bound is the user's choice and stays
checked. TIC 275647095: a dilution at 0.003 on U(0, 1) and a circular fit's
b_k1 with 25% of its draws within 1% of 0 each failed the fit's health.
"""
function at_physical_floor(param_name::AbstractString, lo::Real)
    plo = physical_bounds(param_name)[1]
    return plo == 0 && lo == 0
end

"""
    rail_window(ps, lo = bounds(ps)[1], hi = bounds(ps)[2]) -> (lo_eff, hi_eff, wall_lo, wall_hi)

The part of `[lo, hi]` a prior puts its mass on, and which of `lo`, `hi` are
walls a posterior can rail against. A Gaussian truncated far in its own tail
(`N(83.6, 0.04)` on `[0, 1e10]`, the usual "positive" guard) has no wall at a
bound past 6σ of its mean: the prior's own fall-off, not the bound, ends the
range. The rail checks (fit_health's `prior_rail`, the science tables,
the MAP) measure their margin on `[lo_eff, hi_eff]` and test only a side
that is a wall. Measured on the full `[0, 1e10]`, a 1% margin was 10⁸, so a
period at 36.4 d and an M₁ at 1.30 M☉ "railed at lower bound 0.0" (HIP 7143,
astrometry-only, 0.9.20). Every other prior: `(lo, hi, true, true)`.
"""
function rail_window(ps::PriorSpec, lo::Real = ps.lo, hi::Real = ps.hi)
    d = ps.dist
    g = d isa Distributions.Truncated{<:Distributions.Normal} ? d.untruncated :
        d isa Distributions.Normal ? d : nothing
    g === nothing && return (float(lo), float(hi), true, true)
    blo, bhi = g.μ - 6g.σ, g.μ + 6g.σ
    return (max(float(lo), blo), min(float(hi), bhi), lo >= blo, hi <= bhi)
end
rail_window(ps, lo, hi) = (float(lo), float(hi), true, true)

"""
    validate_physical(param_name::AbstractString, ps::PriorSpec)

Assert that `ps` is physically consistent with the named parameter.
Throws `ArgumentError` if:

  - The prior is a `FixedPrior` whose fixed value lies outside the
    physical range.
  - The prior's hard lower bound is below the physical minimum, or
    its upper bound is above the physical maximum.

Unknown parameter names pass through without error. Returns `nothing`
on success.

Call this at prior-registration time in the model layer — typically
just after the user hands us a `Dict{String,PriorSpec}` mapping
parameter names to priors.
"""
function validate_physical(param_name::AbstractString, ps::PriorSpec)
    base = extract_base_name(param_name)
    haskey(PHYSICAL_BOUNDS, base) || return nothing   # unknown: pass through

    phys_lo, phys_hi = PHYSICAL_BOUNDS[base]

    if is_fixed(ps)
        v = fixed_value(ps)
        if v < phys_lo || v > phys_hi
            throw(ArgumentError(
                "Fixed prior value $v for parameter '$param_name' " *
                "(base '$base') is outside physical range " *
                "[$phys_lo, $phys_hi]"))
        end
        return nothing
    end

    # A Normal on a full-circle angle is a density on the circle (its
    # pushforward, `circular_lift`): the likelihood is periodic, so its
    # infinite tails reach no state outside the circle. Only a hard bound
    # beyond the range -- a window in degrees, say -- is an error.
    if base in ("w", "Mo", "phic") && ps.dist isa Distributions.Normal
        return nothing
    end

    # For non-fixed priors, require the stored bounds to be a subset
    # of the physical range. Allow a tiny numerical slop at the
    # boundary so that e.g. `UniformPrior(0, 1)` passes for `e` even
    # though `1.0` is technically at the open upper end.
    slop = 16 * eps(Float64)

    if ps.lo < phys_lo - slop
        throw(ArgumentError(
            "Prior lower bound $(ps.lo) for parameter '$param_name' " *
            "(base '$base') is below physical minimum $phys_lo"))
    end
    if ps.hi > phys_hi + slop
        throw(ArgumentError(
            "Prior upper bound $(ps.hi) for parameter '$param_name' " *
            "(base '$base') is above physical maximum $phys_hi"))
    end
    return nothing
end

# =====================================================================
# Serialization (for NetCDF metadata / Python worker interchange)
# =====================================================================

"""
    prior_to_dict(ps::PriorSpec) -> Dict{String,Any}

Serialize a `PriorSpec` to a plain dict suitable for NetCDF metadata or
JSON interchange with the Python worker. The dict always contains a
`"type"` key identifying the prior class plus that class's
hyperparameters and the bounds.
"""
function prior_to_dict(ps::PriorSpec)
    d = ps.dist
    out = Dict{String,Any}("lo" => ps.lo, "hi" => ps.hi)

    if d isa Fixed
        out["type"] = "Fixed"
        out["value"] = d.value
    elseif d isa Uniform
        out["type"] = "Uniform"
    elseif d isa WrappedUniform
        out["type"] = "WrappedUniform"
    elseif d isa WrappedSine
        out["type"] = "WrappedSine"
    elseif d isa PolarFold
        out["type"] = "PolarFold"
        out["base"] = prior_to_dict(d.base)
    elseif d isa WrappedPushforward
        out["type"] = "WrappedPushforward"
        out["kind"] = d.kind == _PUSH_NORMAL ? "normal" : "uniform"
        out["mu"], out["sigma"] = d.μ, d.σ
        out["blo"], out["bhi"], out["ref"] = d.blo, d.bhi, d.ref
    elseif d isa Sine
        out["type"] = "Sine"
    elseif d isa LogUniform
        out["type"] = "LogUniform"
    elseif d isa Truncated{<:Normal}
        out["type"] = "Normal"
        out["mu"] = d.untruncated.μ
        out["sigma"] = d.untruncated.σ
    elseif d isa Normal
        out["type"] = "Normal"
        out["mu"], out["sigma"] = d.μ, d.σ
    elseif d isa Beta
        out["type"] = "Beta"
        out["a"] = d.α
        out["b"] = d.β
    elseif d isa HalfCauchy
        out["type"] = "HalfCauchy"
        out["scale"] = d.scale
        out["upper"] = isfinite(d.upper) ? d.upper : nothing
    elseif d isa ModJeffreys
        out["type"] = "ModJeffreys"
        out["knee"] = d.knee
        out["upper"] = d.upper
    else
        # Affine-scaled Beta or similar — try to detect
        out["type"] = "Unknown"
        out["julia_type"] = string(typeof(d))
    end
    return out
end

"""
    prior_from_dict(d::AbstractDict) -> PriorSpec

Reconstruct a `PriorSpec` from a dict produced by `prior_to_dict`.
Dispatches on the `"type"` key.
"""
function prior_from_dict(d::AbstractDict)
    t = d["type"]
    if t == "Fixed"
        return FixedPrior(d["value"])
    elseif t == "Uniform"
        return UniformPrior(d["lo"], d["hi"])
    elseif t == "WrappedUniform"
        return WrappedUniformPrior(d["lo"], d["hi"])
    elseif t == "WrappedSine"
        # The chart (`lo`, `hi`): the samplers move it (src/circular.jl).
        return haskey(d, "lo") ? WrappedSinePrior(d["lo"], d["hi"]) : WrappedSinePrior()
    elseif t == "PolarFold"
        base = prior_from_dict(d["base"])
        return haskey(d, "lo") ? PolarFoldPrior(base; lo = d["lo"], hi = d["hi"]) :
                                 PolarFoldPrior(base)
    elseif t == "WrappedPushforward"
        k = d["kind"] == "normal" ? _PUSH_NORMAL : _PUSH_UNIFORM
        blo, bhi = Float64(d["blo"]), Float64(d["bhi"])
        logZ = k == _PUSH_NORMAL && (isfinite(blo) || isfinite(bhi)) ?
            Float64(Distributions.logdiffcdf(Distributions.Normal(d["mu"], d["sigma"]), bhi, blo)) : 0.0
        return PriorSpec(WrappedPushforward(k, d["mu"], d["sigma"], blo, bhi, logZ,
                                            d["ref"], d["lo"], d["hi"]), d["lo"], d["hi"])
    elseif t == "Sine"
        return SinePrior()
    elseif t == "LogUniform"
        return LogUniformPrior(d["lo"], d["hi"])
    elseif t == "Normal"
        # An untruncated Normal is written with infinite (or, from JSON, null)
        # bounds; it is read back untruncated.
        lo = get(d, "lo", nothing); hi = get(d, "hi", nothing)
        lo = lo === nothing ? -Inf : Float64(lo)
        hi = hi === nothing ? Inf : Float64(hi)
        isfinite(lo) || isfinite(hi) || return NormalPrior(d["mu"], d["sigma"])
        return NormalPrior(d["mu"], d["sigma"], lo, hi)
    elseif t == "Beta"
        lo = get(d, "lo", 0.0)
        hi = get(d, "hi", 1.0)
        return BetaPrior(d["a"], d["b"]; lo=lo, hi=hi)
    elseif t == "HalfCauchy"
        upper = get(d, "upper", nothing)
        return HalfCauchyPrior(d["scale"], upper === nothing ? Inf : upper)
    elseif t == "ModJeffreys"
        return ModJeffreysPrior(d["knee"], d["upper"])
    else
        throw(ArgumentError("Unknown prior type in dict: $t"))
    end
end
