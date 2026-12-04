# Theta — runtime parameter state.
#
# Holds a mutable `Vector{T}` of parameter values, where `T` is the
# element type (`Float64` for vanilla sampling, a `ForwardDiff.Dual`
# or `Enzyme.Duplicated` element for autodiff-based samplers). The
# back-reference to `Params` gives accessors O(1) access to the
# precomputed layout metadata (`PlanetBlock` subtype per planet, the
# `SystemicIndices` for instrument parameters, the parallel
# `unfrozen_priors` for `log_prior` evaluation).
#
# Design decisions locked in here (see `soft-herding-torvalds.md`):
#
# 1. **Parametric on element type `T`.** `Theta{T<:Real}` means the
#    same struct definition and accessors serve both Float64 sampling
#    and autodiff gradient passes. Constructing a `Theta{Dual{…}}` and
#    passing a Dual vector through `set_unfrozen!` now preserves the
#    Dual through to `log_prior` and into the downstream physics —
#    HMC/NUTS will flow gradients correctly.
#
# 2. **`set_unfrozen!` requires exact element type match.** No silent
#    narrowing from Dual to Float64. A dispatch error is infinitely
#    better than a silently wrong gradient. The autodiff wrapper
#    constructs `Theta{T}(params)` with the matching sampler vector
#    type up front.
#
# 3. **`log_prior` reads `params.layout.unfrozen_priors` directly.**
#    No dict lookup, no per-iteration name resolution. The parallel
#    `unfrozen_priors` vector was precomputed at `Params` construction.
#    The handful of concrete `PriorSpec{D}` subtypes inside the vector
#    Union-split cleanly.
#
# 4. **Hot-path accessors dispatch on `PlanetBlock` subtype.**
#    `planet_K` on an `RVOnlyBlock` or `RVPMBlock` reads the `.K`
#    field; on a `PMOnlyBlock` the block has no `K` field, so the
#    method is not defined for it — a type error is raised instead of
#    a runtime sentinel check. Same for `planet_b_rr` on RV-only
#    planets.
#
# 5. **`n_p` reads `params.layout.n_p_idx`.** No magic slot-1 hardcoded
#    in the accessor.

# =====================================================================
# Theta struct
# =====================================================================

"""
    Theta{T<:Real}

Runtime parameter state for a Nereus model. Parametric on element
type `T`:

- `Theta{Float64}` for vanilla (non-autodiff) sampling
- `Theta{ForwardDiff.Dual{Tag,V,N}}` for forward-mode autodiff gradients
- Any other `T <: Real` as long as Distributions.jl's `logpdf` and
  the orbit physics functions accept it

Construct via:

- `Theta(params)` — defaults to `Theta{Float64}`
- `Theta{T}(params)` — allocates with element type `T`
- `Theta{T}(params, values)` — explicit initial values, checked length
- `Theta(params, values)` — infers `T` from `eltype(values)`

Frozen slots are initialized from `params.layout.frozen_values` at
construction (cast to `T` via `convert`). Unfrozen slots start at
zero.
"""
mutable struct Theta{T<:Real}
    values::Vector{T}
    params::Params
    td::Union{TransDimState, Nothing}
end

# Construct a Theta{T} with allocated values vector, frozen slots
# populated, unfrozen slots zero.
function Theta{T}(params::Params; td::Union{TransDimState, Nothing}=nothing) where {T<:Real}
    n = n_total(params)
    values = zeros(T, n)
    layout = params.layout
    @inbounds for (idx, v) in zip(layout.frozen_idx, layout.frozen_values)
        values[idx] = convert(T, v)
    end
    return Theta{T}(values, params, td)
end

# Default element type is Float64.
Theta(params::Params; td::Union{TransDimState, Nothing}=nothing) =
    Theta{Float64}(params; td=td)

# Construct from an explicit values vector. Length is checked.
# Frozen slots are overwritten from the values arg (useful for loading
# a saved state; caller's responsibility to ensure consistency).
function Theta{T}(params::Params, values::AbstractVector;
                  td::Union{TransDimState, Nothing}=nothing) where {T<:Real}
    length(values) == n_total(params) || throw(ArgumentError(
        "values length $(length(values)) does not match params n_total " *
        "$(n_total(params))"))
    v = Vector{T}(undef, length(values))
    @inbounds for i in eachindex(values)
        v[i] = convert(T, values[i])
    end
    return Theta{T}(v, params, td)
end

# Infer T from the values vector's eltype.
Theta(params::Params, values::AbstractVector{T};
      td::Union{TransDimState, Nothing}=nothing) where {T<:Real} =
    Theta{T}(params, values; td=td)

# =====================================================================
# Size / introspection
# =====================================================================

Base.length(theta::Theta)  = length(theta.values)
Base.eltype(::Theta{T}) where {T} = T
n_total(theta::Theta)      = length(theta.values)
n_unfrozen(theta::Theta)   = length(theta.params.layout.unfrozen_idx)
n_frozen(theta::Theta)     = length(theta.params.layout.frozen_idx)

# =====================================================================
# Sampler interface: set/get unfrozen subset
# =====================================================================

"""
    set_unfrozen!(theta::Theta{T}, x::AbstractVector{T}) where {T}

Write the unfrozen subset of `theta.values` from the sampler vector
`x`. `x` must have length `n_unfrozen(theta)` **and exact element type
`T`** — the method signature requires it. The exact-type requirement
is deliberate: silently narrowing `Dual` to `Float64` would destroy
gradient information. If you want to pass a different element type,
construct a `Theta{eltype(x)}` first.

Returns `theta` for chaining.
"""
function set_unfrozen!(theta::Theta{T}, x::AbstractVector) where {T}
    unfrozen = theta.params.layout.unfrozen_idx
    length(x) == length(unfrozen) || throw(ArgumentError(
        "x length $(length(x)) does not match n_unfrozen " *
        "$(length(unfrozen))"))
    @inbounds for i in eachindex(unfrozen)
        theta.values[unfrozen[i]] = convert(T, x[i])
    end
    return theta
end

"""
    unfrozen_values(theta) -> Vector{T}

Return a fresh vector containing the current values of the unfrozen
slots, in the same order as `params.layout.unfrozen_names`. Allocates.
Use for diagnostics and warm-start, not the hot path.
"""
function unfrozen_values(theta::Theta{T}) where {T}
    unfrozen = theta.params.layout.unfrozen_idx
    out = Vector{T}(undef, length(unfrozen))
    @inbounds for i in eachindex(unfrozen)
        out[i] = theta.values[unfrozen[i]]
    end
    return out
end

"""
    unfrozen_values!(dst, theta)

In-place version: write current unfrozen values into `dst`. `dst`
must have length `n_unfrozen(theta)`.
"""
function unfrozen_values!(dst::AbstractVector, theta::Theta)
    unfrozen = theta.params.layout.unfrozen_idx
    length(dst) == length(unfrozen) || throw(ArgumentError(
        "dst length does not match n_unfrozen"))
    @inbounds for i in eachindex(unfrozen)
        dst[i] = theta.values[unfrozen[i]]
    end
    return dst
end

# =====================================================================
# Name-based access (config / diagnostic path, NOT hot path)
# =====================================================================

"""
    get_param(theta, name) -> value

Read a parameter by full name. Dict lookup. Use for config,
diagnostics, or one-off access — the hot path uses block accessors.
"""
function get_param(theta::Theta, name::AbstractString)
    idx = theta.params.layout.name_to_idx[name]
    d = theta.params.layout.density
    # A coordinate the photo-eccentric reparametrization derives: its value at
    # the sampled point, not the slot's stale contents.
    if d.mode !== :none && idx in d.derived && _density_sampled_ok(theta)
        density_physical!(theta)
    end
    return theta.values[idx]
end

"""
    set_param!(theta, name, value)

Write a parameter by full name. Dict lookup. For config and
diagnostics only.
"""
function set_param!(theta::Theta, name::AbstractString, value::Real)
    idx = theta.params.layout.name_to_idx[name]
    d = theta.params.layout.density
    # Under the photo-eccentric reparametrization a coordinate it derives (ρ★,
    # the e-coordinates of an η planet) is written as the physical coordinate
    # it is: the sampled ρ_circ / η follow it, the other derived coordinates
    # held (taken from the sampled point when that is one, else from their
    # slots, so a physical point can be written name by name, in layout order).
    # A sampled slot is written as is.
    if d.mode !== :none && idx in d.derived
        _density_sampled_ok(theta) && density_physical!(theta)
        theta.values[idx] = value
        density_from_physical!(theta)
        return theta
    end
    theta.values[idx] = value
    return theta
end

# =====================================================================
# Hot-path block accessors
# =====================================================================
#
# These functions dispatch on the concrete `PlanetBlock` subtype,
# which is resolved via Union-splitting (only 3 concrete types).
# Accessing an absent parameter is a method-error at runtime — there
# is no field on the block to read, so the call cannot compile.

"""
    planet_P(theta, k) -> value

Orbital period of planet `k`, in days. Valid for any planet block.

Under `:K_driven` and `:M_sec_driven`, reads the sampled `P_kN` slot
directly. Under `:a_driven`, the slot holds `a` (AU); P is derived
from Kepler's third law `P²[yr] = a³[AU] / M_total[M_sun]` using the
sampled or fixed M_pri and the per-planet M_sec.
"""
@inline function planet_P(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    if theta.params.config.parametrization.mass === :a_driven
        a = theta.values[block.P]    # slot holds a, in AU
        M_pri = astrom_M_pri(theta)
        M_sec = theta.values[block.K]  # slot holds M_sec under :a_driven
        # Kepler 3rd: P² = a³ / M_total (in solar/AU/yr units), so the year is
        # the one that makes it exact — see KEPLER_YEAR_DAYS, not the Julian year.
        P_yr = sqrt(a^3 / max(M_pri + M_sec, oftype(a, 1e-12)))
        return P_yr * oftype(P_yr, KEPLER_YEAR_DAYS)
    else
        return theta.values[block.P]
    end
end

"""
    planet_a(theta, k) -> a (AU)

Orbital semi-major axis (relative separation) of planet `k`, in AU.
Under `:a_driven`, returns the sampled slot directly. Otherwise
derives via Kepler's third law from `planet_P` and the total mass.
"""
@inline function planet_a(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    if theta.params.config.parametrization.mass === :a_driven
        return theta.values[block.P]   # slot holds a
    else
        P_d   = theta.values[block.P]
        M_pri = astrom_M_pri(theta)
        M_sec = planet_M_sec(theta, k)
        P_yr  = P_d / oftype(P_d, KEPLER_YEAR_DAYS)
        return cbrt((M_pri + M_sec) * P_yr * P_yr)
    end
end

"""
    planet_K(theta, k) -> value

RV semi-amplitude of planet `k`, in m/s.

In `:K_driven` mass parametrization (default), reads the sampled
`K_kN` slot directly. In `:M_sec_driven` mode the slot holds `M_sec`
in M_sun; K is then derived from the standard RV mass function:

    K^3 = (2πG / P) · (M_sec sin i)^3 / (M_pri + M_sec)^2 / (1 - e²)^(3/2)

via the bidirectional helper `_K_from_msec`. ForwardDiff propagates
through the derivation cleanly.
"""
@inline planet_K(theta::Theta, k::Int) =
    _planet_K(theta.params.layout.planet_blocks[k], theta, k)

@inline _planet_K(::PMOnlyBlock, ::Theta, ::Int) =
    throw(ArgumentError("planet has no K — PMOnlyBlock"))
@inline _planet_K(::SB2Block, ::Theta, ::Int) =
    throw(ArgumentError("SB2Block has two amplitudes K_A and K_B, not a " *
                        "single K — use planet_K_A / planet_K_B"))
@inline function _planet_K(block::Union{RVOnlyBlock, RVPMBlock, RVASBlock, RVPMASBlock},
                            theta::Theta, k::Int)
    if theta.params.config.parametrization.mass === :K_driven
        return theta.values[block.K]
    else  # :M_sec_driven or :a_driven — slot holds M_sec, derive K
        M_sec = theta.values[block.K]
        return _planet_K_from_msec(theta, k, M_sec)
    end
end

# Internal: K from (M_sec, P, e, sin i, M_pri). Pure math, no Theta
# accessor recursion. Used by planet_K under :M_sec_driven and by RV
# likelihood paths that need K.
@inline function _planet_K_from_msec(theta::Theta, k::Int, M_sec)
    P    = planet_P(theta, k)
    e, _ = planet_e_w(theta, k)
    M_pri = astrom_M_pri(theta)
    block = theta.params.layout.planet_blocks[k]
    # If the block doesn't carry inclination, fall back to edge-on
    # (sin i = 1) — corresponds to RVOnlyBlock / RVPMBlock without
    # astrometry. In those cases there is no astrometric constraint
    # on i, and K samples M_sec sin i; we report K as if sin i = 1
    # (i.e. the minimum mass form).
    sin_i = if block isa Union{RVASBlock, RVPMASBlock}
        sin(_planet_inc(block, theta))
    else
        one(M_sec)
    end
    one_minus_e2 = max(1 - e * e, zero(e))
    F = oftype(M_sec, _F_M_FACTOR)
    f_M = M_sec^3 * sin_i^3 / (M_pri + M_sec)^2
    K3 = f_M / (P * one_minus_e2^(3/2) * F)
    return cbrt(K3)
end

# Mass-function constant in Nereus units: K^3 [m³/s³] · P [days] ·
# (1−e²)^(3/2) → f_M [M_sun]. Defined ONCE, in astrometry/projection.jl,
# as _SEC_PER_DAY / (2π · G · M_sun). Do not re-declare it here: a second
# `const` in this file is a redefinition whose winner depends on include
# order, and the literal that used to sit here (1.0367e-16) disagreed with
# the computed value by 0.083%.

"""
    planet_K_A(theta, k) -> value

Primary RV semi-amplitude `K_A` (m/s) of the SB2 binary block `k`.
Applied to `rv_comp == 1` (primary) points. Sampled directly,
independent of the global mass parametrization — the SB2 binary always
carries two explicit amplitudes so the mass ratio `q = K_A/K_B` is
constrained by the data, not a mass-function assumption.
"""
@inline function planet_K_A(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    block isa SB2Block || throw(ArgumentError(
        "planet_K_A is only defined for the SB2 binary block (got $(typeof(block)))"))
    return theta.values[block.KA]
end

"""
    planet_K_B(theta, k) -> value

Secondary RV semi-amplitude `K_B` (m/s) of the SB2 binary block `k`.
Applied *anti-phase* (`−K_B`) to `rv_comp == 2` (secondary) points.
See `planet_K_A`.
"""
@inline function planet_K_B(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    block isa SB2Block || throw(ArgumentError(
        "planet_K_B is only defined for the SB2 binary block (got $(typeof(block)))"))
    return theta.values[block.KB]
end

"""
    planet_e_w(theta, k) -> (e, ω)

Eccentricity and argument of periastron, decoded from whatever
parametrization is in use (`:sesinw`, `:esinw`, or `:ew`), or for a planet
sampling `eta_k` under the photo-eccentric reparametrization from its
(ρ_circ, η) at the model's ρ★ (`DensityReparam`).
"""
@inline function planet_e_w(theta::Theta, k::Int)
    _is_eta_planet(theta.params.layout.density, k) && return _eta_planet_e_w(theta, k)
    block = theta.params.layout.planet_blocks[k]
    x1 = theta.values[block.e1]
    x2 = theta.values[block.e2]
    ew = theta.params.config.parametrization.ew
    if ew === :sesinw
        return sesinw_to_ew(x1, x2)
    elseif ew === :esinw
        return esinw_to_ew(x1, x2)
    else  # :ew
        return (x1, x2)
    end
end

"""
    planet_time_anchor(theta, k) -> value

The raw time-anchor parameter for planet `k`. Meaning depends on
`parametrization.time` (`:Mo`, `:Tp`, `:Tc` or `:phic`); `anchor_to_tp` and
`anchor_to_tc` convert it.
"""
@inline function planet_time_anchor(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    return theta.values[block.t]
end

"""
    planet_b_rr(theta, k) -> (b_or_r1, rr_or_r2)

Transit geometry parameters for planet `k`. Only valid for
`PMOnlyBlock` and `RVPMBlock`; calling on an `RVOnlyBlock` raises
`ArgumentError`.

Under `parametrization.geom = :b_rr` the values are `(b, rr)`;
under `:r1r2` they are `(r1, r2)`. Conversion helpers live in
`orbit.jl` / `transit.jl`.
"""
@inline planet_b_rr(theta::Theta, k::Int) =
    _planet_b_rr(theta.params.layout.planet_blocks[k], theta)

@inline _planet_b_rr(block::PMOnlyBlock, theta::Theta) =
    (theta.values[block.b], theta.values[block.r])
@inline _planet_b_rr(block::RVPMBlock, theta::Theta) =
    (theta.values[block.b], theta.values[block.r])
@inline _planet_b_rr(block::RVPMASBlock, theta::Theta) =
    (theta.values[block.b], theta.values[block.r])
@inline _planet_b_rr(::RVOnlyBlock, ::Theta) =
    throw(ArgumentError("planet has no transit geometry — RVOnlyBlock"))
@inline _planet_b_rr(::RVASBlock, ::Theta) =
    throw(ArgumentError("planet has no transit geometry — RVASBlock"))

# =====================================================================
# Astrometry accessors (RVASBlock, RVPMASBlock)
# =====================================================================

"""
    planet_inc(theta, k) -> i

Orbital inclination of planet `k` in radians, in `[0, π]`.

- For `RVASBlock` (and an astrometric `SB2Block`): the sampled `inc` slot
  folded with [`fold_inclination`](@ref), `|x|` reduced through `x ≡ x + 2π`.
  The slot is sampled on a circle under a Sine prior (`WrappedSinePrior`), so
  `x`, `-x` and `x + 2π` must be one orbit for every likelihood; this accessor
  is what makes them one. A value in `[0, π]` is returned bit for bit.
- For `RVPMASBlock`: **derived** from the transit impact parameter `b`
  via the geometric relation
  `cos i = b · (1 + e sin ω) / ((a/R★) · (1 − e²))`. The arccos
  argument is clamped to `[-1, 1]` to avoid domain errors at the
  numerical edge.

Raises `ArgumentError` for the non-AS block types.
"""
@inline planet_inc(theta::Theta, k::Int) =
    _planet_inc(theta.params.layout.planet_blocks[k], theta)

@inline _planet_inc(block::RVASBlock, theta::Theta) =
    fold_inclination(theta.values[block.inc])
@inline _planet_inc(block::SB2Block, theta::Theta) =
    fold_inclination(theta.values[block.inc])

# RVPMASBlock: i is derived from b, not sampled. cos i comes out of
# `planet_geometry`, which solves it together with a/R★ and the companion mass
# (a/R★ carries the planet through M★ + M_p, the mass function carries sin i).
@inline function _planet_inc(block::RVPMASBlock, theta::Theta)
    # The period slot holds a under :a_driven, so the period comes from
    # planet_P whenever the block can be located.
    k_blk = findfirst(b -> b === block, theta.params.layout.planet_blocks)
    P = k_blk === nothing ? theta.values[block.P] : planet_P(theta, k_blk)
    a_Rs, _, cos_i = _planet_geometry(block, theta, k_blk === nothing ? 0 : k_blk, P)
    if isnan(a_Rs)
        throw(ArgumentError(
            "RVPMASBlock requires either parametrization.use_rho_s=true " *
            "or finite (M_s, R_s) in config to derive inclination from b"))
    end
    return acos(cos_i)
end

# Internal: pull e from the planet block without going through the
# generic `planet_e_w(theta, k)` (which would re-resolve the block via
# `theta.params.layout.planet_blocks[k]`). We already have the block.
@inline function _ecc_from_block(block::PlanetBlock, theta::Theta)
    x1 = theta.values[block.e1]
    x2 = theta.values[block.e2]
    ew = theta.params.config.parametrization.ew
    if ew === :sesinw
        return x1 * x1 + x2 * x2          # e = se² + sc²
    elseif ew === :esinw
        return sqrt(x1 * x1 + x2 * x2)    # e = √(es² + ec²)
    else  # :ew
        return x1
    end
end

@inline function _sinw_from_block(block::PlanetBlock, theta::Theta)
    x1 = theta.values[block.e1]
    x2 = theta.values[block.e2]
    ew = theta.params.config.parametrization.ew
    if ew === :sesinw
        # sesinw = √e sin ω, secosw = √e cos ω → sin ω = se / √(se²+sc²)
        denom = sqrt(x1 * x1 + x2 * x2)
        return iszero(denom) ? zero(x1) : x1 / denom
    elseif ew === :esinw
        # esinw = e sin ω, ecosw = e cos ω
        denom = sqrt(x1 * x1 + x2 * x2)
        return iszero(denom) ? zero(x1) : x1 / denom
    else  # :ew — x2 is ω directly
        return sin(x2)
    end
end

@inline _planet_inc(::RVOnlyBlock, ::Theta) =
    throw(ArgumentError("planet has no inc — RVOnlyBlock (no astrometry)"))
@inline _planet_inc(::PMOnlyBlock, ::Theta) =
    throw(ArgumentError("planet has no inc — PMOnlyBlock (no astrometry)"))
@inline _planet_inc(::RVPMBlock, ::Theta) =
    throw(ArgumentError("planet has no inc — RVPMBlock (no astrometry)"))

"""
    planet_Omega(theta, k) -> Ω

Longitude of ascending node of planet `k` in radians. Same domain as
`planet_inc`.
"""
@inline planet_Omega(theta::Theta, k::Int) =
    _planet_Omega(theta.params.layout.planet_blocks[k], theta)

@inline _planet_Omega(block::RVASBlock,   theta::Theta) = theta.values[block.Omega]
@inline _planet_Omega(block::RVPMASBlock, theta::Theta) = theta.values[block.Omega]
@inline _planet_Omega(block::SB2Block,    theta::Theta) = theta.values[block.Omega]
@inline _planet_Omega(::RVOnlyBlock, ::Theta) =
    throw(ArgumentError("planet has no Omega — RVOnlyBlock (no astrometry)"))
@inline _planet_Omega(::PMOnlyBlock, ::Theta) =
    throw(ArgumentError("planet has no Omega — PMOnlyBlock (no astrometry)"))
@inline _planet_Omega(::RVPMBlock, ::Theta) =
    throw(ArgumentError("planet has no Omega — RVPMBlock (no astrometry)"))

"""
    astrom_plx(theta) -> plx (mas)

System parallax slot. Returns `0.0` if astrometry is not configured
(systemic.plx slot index is 0). Hot-path callers should check for the
0-slot via `theta.params.layout.systemic.plx == 0` before invoking.
"""
@inline function astrom_plx(theta::Theta{T}) where {T}
    idx = theta.params.layout.systemic.plx
    idx == 0 && return zero(T)
    return theta.values[idx]
end

"""
    astrom_M_pri(theta) -> M_pri (M_sun)

Primary (host) mass slot. Returns `theta.params.config.M_s` if
astrometry is not configured (so existing fixed-mass code paths still
work). When astrometry is on, the slot exists in the layout and can
be either sampled (Gaussian prior) or frozen (FixedPrior).
"""
@inline function astrom_M_pri(theta::Theta{T}) where {T}
    idx = theta.params.layout.systemic.m_pri
    idx == 0 && return convert(T, theta.params.config.M_s)
    return theta.values[idx]
end

"""
    system_vsini(theta) -> V·sin(i_*) (m/s)

Stellar projected rotation. Returns `0.0` if no planet has RM enabled
(slot index is 0). Used by the Hirano+ 2011 RM model.
"""
@inline function system_vsini(theta::Theta{T}) where {T}
    idx = theta.params.layout.systemic.v_sin_i_star
    idx == 0 && return zero(T)
    return theta.values[idx]
end

"""
    system_i_star(theta) -> i_* (rad), in [0, π]

Stellar inclination, 90° = equator-on: the sampled `i_star` slot folded with
[`fold_inclination`](@ref), `|x|` reduced through `x ≡ x + 2π`. The slot is a
polar angle sampled on its circle under a prior on the whole of `[0, π]`
(`polar_lift`), so `x`, `-x` and `x + 2π` must be one star for every model;
this accessor, the only reader of the slot, is what makes them one. A value
in `[0, π]` is returned bit for bit. Returns `π/2` when the slot is absent,
which makes the gravity-darkened model reduce to the standard one for any
code path that asks without a `:GD` planet present.
"""
@inline function system_i_star(theta::Theta{T}) where {T}
    idx = theta.params.layout.systemic.i_star
    idx == 0 && return T(π / 2)
    return fold_inclination(theta.values[idx])
end

"""
    system_gd_beta(theta, ins_idx) -> β_eff

Effective gravity-darkening exponent for photometric instrument `ins_idx`, in
I ∝ g^{4β_eff}. Returns `0.25` (bolometric von Zeipel) when the slot is absent.
Per instrument because gravity darkening is chromatic — see `gd_beta_band`.
"""
@inline function system_gd_beta(theta::Theta{T}, ins_idx::Int) where {T}
    gb = theta.params.layout.systemic.gd_beta
    (isempty(gb) || ins_idx > length(gb) || gb[ins_idx] == 0) && return T(0.25)
    return theta.values[gb[ins_idx]]
end

"""
    system_f_light(theta) -> f_light

Secondary light fraction `f_light = L_B/(L_A+L_B)` in the ASTROMETRIC
band, for the luminous-companion photocenter correction of an SB2
binary. Returns `0.0` (dark companion — the reflex needs no correction)
when the slot is absent (no astrometric SB2 binary).
"""
@inline function system_f_light(theta::Theta{T}) where {T}
    idx = theta.params.layout.systemic.f_light
    idx == 0 && return zero(T)
    return theta.values[idx]
end

"""
    planet_lambda(theta, k) -> λ_k (rad)

Sky-projected obliquity of planet `k`, angle between the projected
stellar spin axis and the projected orbit normal. Looked up by name
from the layout — only present when planet `k` has the `RM` source.
"""
@inline function planet_lambda(theta::Theta{T}, k::Int) where {T}
    name = "lambda_k$k"
    idx = get(theta.params.layout.name_to_idx, name, 0)
    idx == 0 && throw(ArgumentError(
        "planet $k has no λ slot (RM not enabled). Add :RM to its " *
        "PlanetDataSources, e.g. RVPM_RM."))
    return theta.values[idx]
end

"""
    planet_M_sec(theta, k) -> M_sec (M_sun)

Companion mass of planet `k`, in solar masses.

In `:M_sec_driven` mass parametrization, reads the sampled `M_sec_kN`
slot directly. In `:K_driven` mode (default) the slot holds K (m/s);
M_sec is derived by inverting the RV mass function via the
`msec_from_K` helper in `astrometry/projection.jl`.

ForwardDiff-clean.
"""
@inline planet_M_sec(theta::Theta, k::Int) =
    _planet_M_sec(theta.params.layout.planet_blocks[k], theta, k)

@inline _planet_M_sec(::PMOnlyBlock, ::Theta, ::Int) =
    throw(ArgumentError("planet has no M_sec — PMOnlyBlock"))
@inline function _planet_M_sec(block::Union{RVOnlyBlock, RVPMBlock, RVASBlock, RVPMASBlock},
                                theta::Theta, k::Int)
    mass_mode = theta.params.config.parametrization.mass
    if mass_mode === :M_sec_driven || mass_mode === :a_driven
        return theta.values[block.K]   # slot holds M_sec
    else  # :K_driven — slot holds K, derive M_sec
        K     = theta.values[block.K]
        P     = planet_P(theta, k)
        e, _  = planet_e_w(theta, k)
        M_pri = astrom_M_pri(theta)
        if block isa RVPMBlock
            # Transit geometry fixes sin i: mass and inclination solved together
            # with a/R★ (`planet_geometry`). Without stellar information for
            # a/R★ the transit says nothing, and this is the minimum mass.
            _, q, _ = _planet_geometry(block, theta, k, P)
            isnan(q) || return q * M_pri
            return msec_from_K(K, P, e, one(K), M_pri)
        end
        sin_i = if block isa RVASBlock || block isa RVPMASBlock
            sin(_planet_inc(block, theta))
        else
            one(K)   # edge-on assumption (no astrometry → no i constraint)
        end
        return msec_from_K(K, P, e, sin_i, M_pri)
    end
end

# SB2 double-lined binary: BOTH masses are fully determined by the two
# amplitudes + inclination — M_pri is NOT an independent input (using the
# SB1 mass function `msec_from_K(K_A, …, M_pri)` gives an inconsistent
# reflex). From the standard SB2 relations (F = 1/(2πG) in Nereus units):
#   M_total sin³i = F (K_A+K_B)³ P (1−e²)^1.5
#   M_A = M_total · K_B/(K_A+K_B),   M_B = M_total · K_A/(K_A+K_B)
# so M_B/M_total = K_A/(K_A+K_B) = f_mass reproduces the RV amplitudes.
# Edge-on fallback for the RV-only binary (inc slot == 0), which never
# reaches the astrometry path.
@inline function _sb2_masses(theta::Theta, k::Int)
    block = theta.params.layout.planet_blocks[k]
    K_A = theta.values[block.KA]; K_B = theta.values[block.KB]
    P   = planet_P(theta, k)
    e, _ = planet_e_w(theta, k)
    sin_i = block.inc == 0 ? one(K_A) : sin(_planet_inc(block, theta))
    Ksum = K_A + K_B
    omE  = max(1 - e * e, zero(e))^(3/2)
    Mtot_sini3 = _F_M_FACTOR * Ksum^3 * P * omE
    s3   = max(sin_i^3, eps(typeof(sin_i)))
    Mtot = Mtot_sini3 / s3
    return (Mtot * K_B / Ksum, Mtot * K_A / Ksum)   # (M_A, M_B)
end

@inline function _planet_M_sec(block::SB2Block, theta::Theta, k::Int)
    _, M_B = _sb2_masses(theta, k)
    return M_B
end

# =====================================================================
# n_p (active planet count) accessors
# =====================================================================

"""
    n_p(theta) -> Int

Number of currently active planets. Reads the slot at
`params.layout.n_p_idx` and floors to an integer, clamping to
`[0, max_kplanet]`. Works for both fixed-N (`n_p` is frozen) and
trans-dim (`n_p` is sampled as a continuous value).
"""
@inline function n_p(theta::Theta)
    # Trans-dim: active count from mask
    if theta.td !== nothing
        return theta.td.n_planets_active
    end
    # Fixed-dim: read from slot
    idx = theta.params.layout.n_p_idx
    raw = theta.values[idx]
    k = floor(Int, raw)
    if k < 0
        return 0
    elseif k > theta.params.config.max_kplanet
        return theta.params.config.max_kplanet
    end
    return k
end

"""
    planet_indices(theta) -> iterator

Return an iterator over active planet indices. In fixed-dim mode,
returns `1:n_p(theta)`. In trans-dim mode, returns the active mask
indices (may be non-contiguous).
"""
@inline function planet_indices(theta::Theta)
    if theta.td !== nothing
        return active_planets(theta.td)
    end
    return 1:n_p(theta)
end

"""
    set_n_p!(theta, k::Integer)

Set the active planet count directly. Clamps to `[0, max_kplanet]`.
"""
function set_n_p!(theta::Theta, k::Integer)
    mkp = theta.params.config.max_kplanet
    clamped = clamp(k, 0, mkp)
    theta.values[theta.params.layout.n_p_idx] =
        convert(eltype(theta), clamped)
    return theta
end

"""
    is_noise_model_active(theta, idx) -> Bool

Check if noise model at index `idx` is active. Always true in
fixed-dim mode. In trans-dim mode, checks the noise_active mask.
"""
@inline function is_noise_model_active(theta::Theta, idx::Int)
    theta.td === nothing && return true
    # Trans-dim noise sampling may be off (td.noise_active is empty even
    # when noise_models are present). Treat untracked indices as active.
    idx > length(theta.td.noise_active) && return true
    return is_noise_active(theta.td, idx)
end

# =====================================================================
# RV systemic accessors
# =====================================================================

"""
    rv_gamma(theta, ins_idx) -> Real

Systemic RV offset gamma for RV instrument `ins_idx`.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline rv_gamma(theta::Theta, ins_idx::Int) =
    theta.values[theta.params.layout.systemic.rv_gamma[ins_idx]]

"""
    rv_sigma(theta, ins_idx) -> Real

RV jitter sigma for RV instrument `ins_idx`, added in quadrature to
the reported uncertainties.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline rv_sigma(theta::Theta, ins_idx::Int) =
    theta.values[theta.params.layout.systemic.rv_sigma[ins_idx]]

"""
    as_jitter(theta, ins_idx) -> Real

Additive astrometric jitter (mas) for relative-astrometry imager
`ins_idx`, added in quadrature to that imager's reported uncertainties.

Returns exactly `0` when no astrometric instruments were configured, which
is the default: astrometry then uses the reported errors verbatim and the
likelihood is unchanged, down to the last bit (no `sqrt(sigma^2 + 0^2)`
round-trip).
"""
@inline function as_jitter(theta::Theta{T}, ins_idx::Int) where {T<:Real}
    slots = theta.params.layout.systemic.as_jitter
    (ins_idx < 1 || ins_idx > length(slots)) && return zero(T)
    slot = slots[ins_idx]
    slot == 0 && return zero(T)
    return theta.values[slot]
end

"""Shared DR4 along-scan transit jitter (mas), zero without a slot."""
@inline function dr4_transit_jitter(theta::Theta{T}, ins_idx::Int) where {T<:Real}
    slots = theta.params.layout.systemic.dr4_transit_jitter
    1 <= ins_idx <= length(slots) || return zero(T)
    idx = slots[ins_idx]
    return idx == 0 ? zero(T) : theta.values[idx]
end

"""
    iad_jitter(theta, ins_idx) -> Real

Additive along-scan CCD jitter (mas) for intermediate-astrometry instrument
`ins_idx`. Exactly zero for an instrument without a `sigma_iad_<name>` slot.
"""
@inline function iad_jitter(theta::Theta{T}, ins_idx::Int) where {T<:Real}
    slots = theta.params.layout.systemic.iad_jitter
    (ins_idx < 1 || ins_idx > length(slots)) && return zero(T)
    slot = slots[ins_idx]
    slot == 0 && return zero(T)
    return theta.values[slot]
end

"""
    tt_jitter_value(theta, k) -> Real

The jitter (days) of planet `k`'s measured transit times, added in quadrature
to their `tc_err`: `s_i² = tc_err_i² + σ_tt,k²`. Exactly `0` for a planet
without a `sigma_tt_k<k>` slot, the default.
"""
@inline function tt_jitter_value(theta::Theta{T}, k::Int) where {T<:Real}
    slots = theta.params.layout.systemic.tt_jitter
    (k < 1 || k > length(slots)) && return zero(T)
    slot = slots[k]
    slot == 0 && return zero(T)
    return theta.values[slot]
end

# =====================================================================
# RV trend accessors
# =====================================================================

"""
    rv_dvdt(theta) -> Real

Linear RV trend coefficient dv/dt (a long-period companion or
instrumental drift).

Reads the fitted value straight out of `theta` by slot index.
"""
@inline function rv_dvdt(theta::Theta)
    idx = theta.params.layout.systemic.dvdt
    return theta.values[idx]
end

"""
    rv_d2vdt2(theta) -> Real

Quadratic RV trend coefficient d2v/dt2.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline function rv_d2vdt2(theta::Theta)
    idx = theta.params.layout.systemic.d2vdt2
    return theta.values[idx]
end

"""
    rv_trend_coeffs(theta) -> (dvdt, d2vdt2)

The RV trend coefficients the likelihood uses: `dvdt` (m/s/day) when
`trend_order >= 1` and `d2vdt2` (m/s/day²) when `trend_order >= 2`, zero
otherwise.
"""
@inline function rv_trend_coeffs(theta::Theta{T}) where {T}
    order = theta.params.config.trend_order
    return (order >= 1 ? rv_dvdt(theta) : zero(T),
            order >= 2 ? rv_d2vdt2(theta) : zero(T))
end

# `base + dvdt·dt + d2vdt2·dt²`, dt = t − t_ref: the trend term of the RV mean,
# in the one order of operations every likelihood path and every plotted curve
# uses (`base` is γ, or zero where γ is added later or marginalized).
@inline _rv_trend_term(base, dvdt, curv, dt) = base + dvdt * dt + curv * dt * dt

"""
    rv_trend(theta, data, t) -> Vector

The RV trend `dvdt·(t − t_ref) + d2vdt2·(t − t_ref)²` at times `t`, with the
likelihood's `t_ref` (`data.t_ref`). Zero for `trend_order = 0`.
"""
function rv_trend(theta::Theta, data, t::AbstractVector)
    dvdt, curv = rv_trend_coeffs(theta)
    t_ref = data.t_ref
    return [_rv_trend_term(zero(dvdt), dvdt, curv, ti - t_ref) for ti in t]
end

# =====================================================================
# PM systemic accessors
# =====================================================================

"""
    pm_offset(theta, ins_idx) -> Real

Photometric baseline flux offset for photometry instrument `ins_idx`.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline pm_offset(theta::Theta, ins_idx::Int) =
    theta.values[theta.params.layout.systemic.pm_offset[ins_idx]]

"""
    pm_jitter(theta, ins_idx) -> Real

Photometric jitter for instrument `ins_idx`, added in quadrature to the
reported flux uncertainties.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline pm_jitter(theta::Theta, ins_idx::Int) =
    theta.values[theta.params.layout.systemic.pm_jitter[ins_idx]]

"""
    pm_dilution(theta, ins_idx) -> Real

Third-light dilution factor for photometry instrument `ins_idx` -- the
contaminating flux fraction that shallows the observed transit depth.

Reads the fitted value straight out of `theta` by slot index.
"""
@inline pm_dilution(theta::Theta, ins_idx::Int) =
    theta.values[theta.params.layout.systemic.pm_dilution[ins_idx]]

# Photometric baseline-trend coefficients for instrument `ins_idx` — the slot
# index vector [c1, …, c_order] (empty when phot_trend_order == 0).
@inline pm_trend_slots(theta::Theta, ins_idx::Int) =
    theta.params.layout.systemic.pm_trend[ins_idx]

# p-th trend coefficient value (1-based); zero past the configured order.
@inline function pm_trend_coef(theta::Theta{T}, ins_idx::Int, p::Int) where {T}
    slots = theta.params.layout.systemic.pm_trend[ins_idx]
    p <= length(slots) ? theta.values[slots[p]] : zero(T)
end

# =====================================================================
# a/R★ accessor
# =====================================================================

"""
    a_Rs_slot(theta, k) -> Int

Index of planet `k`'s sampled `a_Rs_k<k>` slot, or `0` when a/R★ is not sampled
directly (`parametrization.sample_a_Rs` off, or a planet without transit
geometry).
"""
@inline function a_Rs_slot(theta::Theta, k::Int)
    v = theta.params.layout.systemic.a_Rs
    return (isempty(v) || k > length(v)) ? 0 : v[k]
end

"""
    planet_a_Rs(theta, k, P) -> a/R★

Scaled semi-major axis of planet `k` at period `P`: first element of
[`planet_geometry`](@ref). `NaN` when no stellar information is available.
"""
@inline planet_a_Rs(theta::Theta, k::Int, P) = first(planet_geometry(theta, k, P))

"""
    planet_geometry(theta, k, P) -> (a_Rs, q, cos_i)

Scaled semi-major axis `a/R★`, companion mass ratio `q = M_p / M★` and `cos i` of
planet `k` at period `P`, with the mass in Kepler's third law and the mass
function both exact (no `M_p << M★`).

`a/R★` comes from the first source that exists: the sampled `a_Rs_k<k>` slot
(`sample_a_Rs`; taken as final), the shared density `rho_s` (`use_rho_s`),
or `(M★, R★)` through Kepler III. The last two are the value for a massless
companion times `(1 + q)^{1/3}`:

    (a/R★)³ = G ρ★ P² (1 + q) / (3π)  =  G M★ (1 + q) P² / (4π² R★³).

`M★` is `astrom_M_pri(theta)`: the sampled `M_pri` slot, else `config.M_s`; for
a `rho_s` model with neither, ρ★ R★³ if `config.R_s` is set. This is the same
`M★` the RV mass function uses (`planet_M_sec`), so the transit and the RV
agree on the star.

`q` is determinable only when the planet has transit geometry AND an RV
amplitude (`RVPMBlock`, `RVPMASBlock`). Under `:K_driven` it is solved with the
inclination implied by `b` and `a/R★` ([`coupled_geometry`](@ref)); under
`:M_sec_driven` / `:a_driven` it is the sampled `M_sec / M★` and `a/R★` follows
directly. A transit-only planet has no mass to insert (`q = 0`): the light curve
then measures `ρ★ (1 + q)`, not `ρ★`.

`cos_i` is `b (1 + e sin ω) / ((a/R★)(1 − e²))` clamped to `[-1, 1]`, `NaN`
for a planet without transit geometry.
"""
@inline planet_geometry(theta::Theta, k::Int, P) =
    _planet_geometry(theta.params.layout.planet_blocks[k], theta, k, P)

# Host mass [M_sun] for the mass-bearing part of the geometry; NaN if unknown.
@inline function _geometry_M_pri(theta::Theta{T}) where {T}
    cfg = theta.params.config
    M = astrom_M_pri(theta)
    if isnan(M) && cfg.parametrization.use_rho_s && !isnan(cfg.R_s) && cfg.R_s > 0
        rho = _rho_star(theta)
        M = rho * T(RHO_SUN_CGS) * (4 * T(π) / 3) * (cfg.R_s * T(R_SUN_CM))^3 / T(M_SUN_G)
    end
    return M
end

@inline function _geometry_b(block, theta::Theta)
    b_raw  = theta.values[block.b]
    rr_raw = theta.values[block.r]
    return theta.params.config.parametrization.geom === :r1r2 ?
           b_raw * (1 - rr_raw) / 2 : b_raw
end

function _planet_geometry(block::PlanetBlock, theta::Theta{T}, k::Int, P) where {T}
    cfg = theta.params.config
    parametrization = cfg.parametrization
    nan = convert(T, NaN)
    ai = (k == 0 || isempty(theta.params.layout.systemic.a_Rs) ||
          k > length(theta.params.layout.systemic.a_Rs)) ? 0 :
         theta.params.layout.systemic.a_Rs[k]
    scale = true
    if ai > 0
        a0 = theta.values[ai]
        scale = false
    elseif parametrization.use_rho_s
        a0 = rho_s_to_a_Rs(_rho_star(theta), P)
    else
        M_pri = astrom_M_pri(theta)
        R_s = cfg.R_s
        (!isnan(M_pri) && !isnan(R_s) && R_s > 0) || return (nan, nan, nan)
        P_s = P * T(86400.0)
        a0 = cbrt(T(GM_SUN_CGS) * M_pri * P_s^2 / (4 * T(π)^2)) / (R_s * T(R_SUN_CM))
    end

    (block isa Union{PMOnlyBlock, RVPMBlock, RVPMASBlock}) ||
        return (a0, zero(T), nan)
    b = _geometry_b(block, theta)
    e, sinw = _is_eta_planet(theta.params.layout.density, k) ?
              _eta_planet_e_sinw(theta, k) :
              (_ecc_from_block(block, theta), _sinw_from_block(block, theta))
    M_pri = _geometry_M_pri(theta)

    if block isa PMOnlyBlock || isnan(M_pri)
        a, q, ci = coupled_geometry(a0, b, e, sinw, zero(T), one(T); scale_a = scale)
        return (a, q, ci)
    end
    mode = parametrization.mass
    if mode === :K_driven
        f = mass_function(max(theta.values[block.K], zero(T)), P, e)
        return coupled_geometry(a0, b, e, sinw, f, M_pri; scale_a = scale)
    else   # :M_sec_driven / :a_driven: the slot holds M_sec
        q = theta.values[block.K] / M_pri
        a = scale ? a0 * cbrt(1 + q) : a0
        ci = clamp(b * (1 + e * sinw) / (a * (1 - e * e)), -one(T), one(T))
        return (a, q, ci)
    end
end

# =====================================================================
# rho_s accessor
# =====================================================================

"""
    rho_s(theta) -> value

Shared stellar density. Errors if `parametrization.use_rho_s` is
false (in which case the slot does not exist in the layout). Under the
photo-eccentric reparametrization's `:anchor` mode it is derived from the
anchor planet's ρ_circ and (e, ω) (`_rho_star`).
"""
@inline function rho_s(theta::Theta)
    idx = theta.params.layout.systemic.rho_s
    idx == 0 && throw(ArgumentError(
        "rho_s is not in use (parametrization.use_rho_s == false)"))
    return _rho_star(theta)
end

# =====================================================================
# Log-prior evaluation
# =====================================================================

"""
    log_prior(theta) -> value

Sum of log-priors over all unfrozen slots. Frozen slots contribute
zero. Returns `-Inf` (appropriately typed) as soon as any unfrozen
value is out of its prior's support.

Uses the precomputed `params.layout.unfrozen_priors` vector — no
dict lookup, no name resolution in the loop. This is the type-stable
hot path that autodiff gradients flow through.

The return type tracks `eltype(theta)` — for a `Theta{Dual{…}}`
the output is a `Dual`, for `Theta{Float64}` it's a `Float64`.

Under the photo-eccentric reparametrization the sampled `rho_circ_k` / `eta_k`
slots carry surrogate priors, and `density_logprior_correction` turns their sum
into the model's prior on ρ★ and (e, ω) carried through the map: the prior, and
so the posterior, of the physical coordinates is the one the model states.
"""
function log_prior(theta::Theta{T}) where {T}
    if theta.td === nothing
        # Fixed-dim: evaluate all unfrozen priors (hot path, Enzyme-compatible)
        lp = log_prior_packed(
            theta.values,
            theta.params.layout.unfrozen_idx,
            theta.params.layout.packed_priors,
        )
        theta.params.layout.density.mode === :none && return lp
        isfinite(lp) || return lp
        return lp + density_logprior_correction(theta)
    else
        # Trans-dim: skip priors for inactive planet/noise slots
        return _log_prior_transdim(theta)
    end
end

"""
    _log_prior_transdim(theta) -> T

Log-prior that skips parameters belonging to inactive planets and
noise models. Builds a skip-set from the TransDimState, then
evaluates packed priors only for active slots.
"""
function _log_prior_transdim(theta::Theta{T}) where {T}
    layout = theta.params.layout
    packed = layout.packed_priors
    skip_slots = _inactive_td_slots(theta)

    # Evaluate priors, skipping inactive slots
    total = zero(T)
    unfrozen_idx = layout.unfrozen_idx
    @inbounds for i in eachindex(unfrozen_idx)
        slot = unfrozen_idx[i]
        slot in skip_slots && continue
        x = theta.values[slot]
        tid = packed.type_ids[i]
        lp = eval_packed_logpdf(x, packed, i)
        if !isfinite(lp)
            return convert(T, -Inf)
        end
        total += lp
    end
    return total
end

"""
    _inactive_td_slots(theta) -> Set{Int}

The theta slots of the parameters a trans-dim state switches off: those of
every inactive planet slot and every inactive noise model. Empty for a
fixed-dimension `theta`. The one definition of the parameters a draw's model
does not have: `_log_prior_transdim` leaves them out of the prior and
`model_stats` out of the free-parameter count `k`.
"""
function _inactive_td_slots(theta::Theta)
    layout = theta.params.layout
    td = theta.td
    td === nothing && return Set{Int}()
    # Build set of theta-slot indices to skip (inactive planets)
    skip_slots = Set{Int}()
    for k in 1:length(td.planet_active)
        if !td.planet_active[k]
            for idx in planet_slot_indices(layout.planet_blocks[k])
                push!(skip_slots, idx)
            end
        end
    end

    # Build set of noise param slot indices to skip (inactive noise)
    # Noise params are named and indexed via the layout. We need to
    # identify which unfrozen indices belong to inactive noise models.
    noise_models = theta.params.config.noise_models
    if !isempty(noise_models)
        nm_instruments = theta.params.config.instruments
        slot_offset = 0
        # When trans-dim noise sampling is OFF (td.noise == false),
        # `td.noise_active` is an empty BitVector — we must treat
        # ALL noise models as active and not skip any of their slots.
        n_noise_tracked = length(td.noise_active)
        for (nm_idx, nm) in enumerate(noise_models)
            nm_names = noise_param_names(nm, nm_instruments)
            inactive = nm_idx <= n_noise_tracked && !is_noise_active(td, nm_idx)
            if inactive
                for name in nm_names
                    if haskey(layout.name_to_idx, name)
                        push!(skip_slots, layout.name_to_idx[name])
                    end
                end
            end
        end
    end

    return skip_slots
end

"""
    require_a_Rs_source(params, data)

Throw an `ArgumentError` when a planet with transit geometry has nothing to set
its a/R★: no sampled `a_Rs` slot, no stellar density (`use_rho_s`), and no
`(M★, R★)` (`M_s` or a sampled `M_pri`, with `R_s`). Its a/R★ would be NaN for
every draw, the transit model cannot be evaluated, and the fit would not be one.
Called where a target is built (`build_target`, the `run_job` config builder).
"""
function require_a_Rs_source(params::Params, data::Data)
    isempty(data.t_phot) && return nothing     # a/R★ is read by photometry only
    cfg = params.config
    cfg.parametrization.use_rho_s && return nothing
    sys = params.layout.systemic
    has_M = sys.m_pri != 0 || !isnan(cfg.M_s)
    has_R = !isnan(cfg.R_s) && cfg.R_s > 0
    for (k, block) in enumerate(params.layout.planet_blocks)
        has_geometry(block) || continue
        (!isempty(sys.a_Rs) && k <= length(sys.a_Rs) && sys.a_Rs[k] > 0) && continue
        (has_M && has_R) && continue
        throw(ArgumentError(
            "planet $k transits but nothing sets its a/R★, so the transit model " *
            "cannot be evaluated (a/R★ would be NaN for every draw). Supply one: " *
            "stellar mass and radius (`M_s` and `R_s`, a `star` block in a run_job " *
            "config), or the stellar density (`use_rho_s = true`, with a `rho_s` " *
            "prior), or sample a/R★ directly (`sample_a_Rs`)."))
    end
    return nothing
end
