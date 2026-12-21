# Model configuration: Params, parametrization, planet data sources,
# and the derived parameter layout.
#
# Architectural notes (see plan doc `soft-herding-torvalds.md`):
#
# 1. Planets are described by a `PlanetDataSources` set, not a fixed
#    enum, so RV / PM / (future) TTV / astrometry compose cleanly.
#    Factory constants `RV_ONLY`, `PM_ONLY`, `RVPM` preserve the
#    ergonomic short names the user was already writing.
#
# 2. `PlanetBlock` is now an abstract type with one concrete subtype
#    per meaningful slot shape (`RVOnlyBlock`, `PMOnlyBlock`,
#    `RVPMBlock`). No more `0`-sentinel fields — absent slots are
#    absent from the type. Hot-path accessors dispatch on the subtype
#    and Union-split cleanly (only 3 concrete types).
#
# 3. `Params` is split into `ParamsConfig` (user-facing inputs,
#    immutable intent) and `ParamsLayout` (derived indices, precomputed
#    parallel prior vector, frozen/unfrozen partition). `Params` is a
#    thin wrapper over both. This makes layout logic testable in
#    isolation and enforces the config/layout separation in the type.
#
# 4. `ParamsLayout.unfrozen_priors::Vector{PriorSpec}` is a parallel
#    vector to `unfrozen_idx`. The hot-path `log_prior` iterates over
#    both and eliminates the former dict lookup, which was boxing every
#    `PriorSpec{D}` into an `Any` and killing autodiff specialization.
#
# 5. `n_p_idx::Int` makes the slot-1 convention a typed field. Callers
#    read `layout.n_p_idx` instead of hardcoding `1`.
#
# Scope note: supports planets + RV/PM instruments + shared `rho_s`.
# GP, ARMA, activity indicators, LD groups, acceleration, trends — all
# still deferred. Hooks in `SystemicIndices` are ready for them.

# =====================================================================
# PlanetDataSources — composable set of data types a planet contributes
# =====================================================================

# Canonical source symbols. Future extensions (TTV, astrometry, RV line
# profile variation, …) are added as new symbols without any file-wide
# refactor.
const RV_SOURCE     = :RV
const PM_SOURCE     = :PM
const AS_SOURCE     = :AS    # absolute + relative astrometry (HGCA, RelAstromData, …)
const RM_SOURCE     = :RM    # Rossiter-McLaughlin in-transit RV anomaly (Hirano+ 2011)
const RM_R_SOURCE   = :RM_R  # Reloaded Rossiter-McLaughlin (Cegla+ 2016)
const RM_A_SOURCE   = :RM_A  # ARoME CCF-Gaussian-fit RM (Boué+ 2013, Eq. 15)
const GD_SOURCE     = :GD    # gravity-darkened transit (von Zeipel; Barnes 2009)
const DT_SOURCE     = :DT    # Doppler tomography: λ and v sin i from the planet's
                             # shadow in the line profiles, with no RV anomaly
const TTV_SOURCE    = :TTV   # per-transit free time offsets (TTV-A)
const TTV_NB_SOURCE = :TTV_NB # N-body-predicted TTVs (TTV-C, TTVFaster)
"""
    SB_SOURCE

Data-source flag for an **SB2 double-lined binary orbit**: one Keplerian
carrying two RV semi-amplitudes (`K_A` for the primary, anti-phase `K_B`
for the secondary) plus luminous-companion photocenter astrometry.

Kept distinct from a planet on purpose -- period ordering, stability
checks and RM counting all skip an SB2 component. Use it through
[`BINARY`](@ref) or [`BINARY_RV`](@ref).
"""
const SB_SOURCE     = :SB    # SB2 binary orbit — two RV amplitudes (K_A primary,
                             # anti-phase K_B secondary) + luminous-companion
                             # photocenter astrometry. Distinct from a planet so
                             # period-ordering/stability/RM-counting skip it.

"""
    PlanetDataSources(sources::Symbol...)

Set of data types a planet contributes to. Replaces the old
`PlanetMode` enum — composable, so adding TTV / astrometry later is
additive with no refactor.

Use the factory constants `RV_ONLY`, `PM_ONLY`, `RVPM` for the common
cases, or construct directly:

```
PlanetDataSources(:RV, :PM)     # ≡ RVPM
PlanetDataSources(:RV)          # ≡ RV_ONLY
```

Membership tests use `in`:

```
:RV in planet_modes[k]          # true if planet k has RV data
```
"""
struct PlanetDataSources
    sources::Set{Symbol}
end

PlanetDataSources(sources::Symbol...) = PlanetDataSources(Set{Symbol}(sources))

Base.in(s::Symbol, p::PlanetDataSources) = s in p.sources
Base.:(==)(a::PlanetDataSources, b::PlanetDataSources) = a.sources == b.sources
Base.hash(p::PlanetDataSources, h::UInt) = hash(p.sources, h)
Base.length(p::PlanetDataSources) = length(p.sources)
Base.isempty(p::PlanetDataSources) = isempty(p.sources)

function Base.show(io::IO, p::PlanetDataSources)
    s = sort!(collect(p.sources))
    print(io, "PlanetDataSources(", join((":" * string(x) for x in s), ", "), ")")
end

# Factory constants. These are PlanetDataSources, NOT enum values, but
# they satisfy the same user-facing role — callers that wrote
# `planet_modes=[RVPM, RV_ONLY]` keep working unchanged.
"""
    RV_ONLY :: PlanetDataSources

Planet model driven by:

  - radial velocities

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RV_ONLY = PlanetDataSources(RV_SOURCE)
"""
    PM_ONLY :: PlanetDataSources

Planet model driven by:

  - transit photometry

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const PM_ONLY = PlanetDataSources(PM_SOURCE)
"""
    RVPM :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM    = PlanetDataSources(RV_SOURCE, PM_SOURCE)
"""
    RVAS :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - astrometry (absolute + relative)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVAS    = PlanetDataSources(RV_SOURCE, AS_SOURCE)
"""
    AS_ONLY :: PlanetDataSources

Companion constrained by absolute astrometry (and relative astrometry when
provided), with no RV or transit contribution. Uses the same `RVASBlock`,
orbital parametrization, priors and photocentre model as `RVAS`. Its `K_k<k>`
is an implied RV semi-amplitude that still sets the companion mass.
"""
const AS_ONLY = PlanetDataSources(AS_SOURCE)
"""
    RVPMAS :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS  = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE)
# RM variants — Rossiter-McLaughlin requires both RV and PM (need a
# transit window + in-transit RV observations).
"""
    RVPM_RM :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - the Rossiter-McLaughlin anomaly (Hirano+ 2011)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_RM   = PlanetDataSources(RV_SOURCE, PM_SOURCE, RM_SOURCE)
"""
    RVPMAS_RM :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)
  - the Rossiter-McLaughlin anomaly (Hirano+ 2011)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS_RM = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE, RM_SOURCE)
# Reloaded RM (Cegla+ 2016) — same lambda/v_sin_i_star slots as Hirano,
# but the in-transit RV anomaly is computed by intensity-weighted
# integration over the planet's sky-plane disk (more accurate at high
# rr or high impact parameter; reduces to Hirano in the small-planet
# limit).
"""
    RVPM_RM_R :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - the reloaded Rossiter-McLaughlin anomaly (Cegla+ 2016)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_RM_R   = PlanetDataSources(RV_SOURCE, PM_SOURCE, RM_R_SOURCE)
"""
    RVPMAS_RM_R :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)
  - the reloaded Rossiter-McLaughlin anomaly (Cegla+ 2016)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS_RM_R = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE, RM_R_SOURCE)

# ARoME CCF formulation (Boué+ 2013 Eq. 15) — the RM anomaly a Gaussian fit to a
# CCF actually measures. Adds two system-level line-width parameters,
# `sigma_ccf` (out-of-transit CCF Gaussian dispersion) and `beta_p` (sub-planet
# line width). Prefer this over RVPM_RM whenever v·sin i ≳ β_p.
"""
    RVPM_RM_A :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - the ARoME CCF Rossiter-McLaughlin anomaly (Boue+ 2013)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_RM_A   = PlanetDataSources(RV_SOURCE, PM_SOURCE, RM_A_SOURCE)
"""
    RVPMAS_RM_A :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)
  - the ARoME CCF Rossiter-McLaughlin anomaly (Boue+ 2013)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS_RM_A = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE, RM_A_SOURCE)

# Gravity-darkened transit (von Zeipel 1924; Barnes 2009). A rotating star is
# oblate and hotter at the pole, so a transiting planet crosses regions of
# different surface brightness and the light curve becomes ASYMMETRIC. The
# asymmetry depends on lambda AND on the stellar inclination i_star SEPARATELY --
# which is the point: an RM or a Doppler tomogram gives only lambda, so the TRUE
# 3-D obliquity psi is otherwise unreachable without a rotation period.
#
# Reuses the RM slots: `lambda_k$k` and `v_sin_i_star` mean the same thing here,
# so RM (or tomography) and gravity darkening constrain the SAME lambda jointly.
# Adds exactly one parameter, `i_star`, because the rotation rate is not free:
#     v_eq = v_sin_i_star / sin(i_star)  ->  omega = v_eq / v_crit
# Low i_star therefore means a fast rotator seen pole-on and STRONG darkening,
# which is what makes this a measurement of i_star rather than a degeneracy.
"""
    RVPM_GD :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - a gravity-darkened transit (Barnes 2009)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_GD    = PlanetDataSources(RV_SOURCE, PM_SOURCE, GD_SOURCE)
"""
    RVPM_RM_GD :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - the Rossiter-McLaughlin anomaly (Hirano+ 2011)
  - a gravity-darkened transit (Barnes 2009)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_RM_GD = PlanetDataSources(RV_SOURCE, PM_SOURCE, RM_SOURCE, GD_SOURCE)
"""
    PM_GD :: PlanetDataSources

Planet model driven by:

  - transit photometry
  - a gravity-darkened transit (Barnes 2009)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const PM_GD      = PlanetDataSources(PM_SOURCE, GD_SOURCE)
"""
    PM_DT :: PlanetDataSources

Planet model driven by:

  - the transit geometry (impact parameter, radius ratio, a/R★), and
  - Doppler tomography: the planet's shadow in the stellar line profiles.

The mode of a Doppler-shadow fit WITHOUT velocities: it carries `lambda_k`
and `v_sin_i_star` (which the tomographic likelihood reads) but no `K`, no
RM-anomaly line widths and no RV instruments. The transit term is zero when
there is no photometry, so the geometry is set by its priors. With RM
velocities as well, use `RVPM_RM_A` (or another `*_RM*` mode) instead: the
tomogram reads the same λ slot either way.

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const PM_DT      = PlanetDataSources(PM_SOURCE, DT_SOURCE)
# TTV variants — per-transit free time offsets. Requires PM (need
# transit observations to fit transit-time offsets against).
"""
    RVPM_TTV :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - per-transit free timing offsets (TTV-A)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_TTV     = PlanetDataSources(RV_SOURCE, PM_SOURCE, TTV_SOURCE)
"""
    RVPMAS_TTV :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)
  - per-transit free timing offsets (TTV-A)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS_TTV   = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE, TTV_SOURCE)
"""
    RVPM_RM_TTV :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - the Rossiter-McLaughlin anomaly (Hirano+ 2011)
  - per-transit free timing offsets (TTV-A)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_RM_TTV  = PlanetDataSources(RV_SOURCE, PM_SOURCE, RM_SOURCE, TTV_SOURCE)
"""
    PM_TTV :: PlanetDataSources

Planet model driven by:

  - transit photometry
  - per-transit free timing offsets (TTV-A)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const PM_TTV       = PlanetDataSources(PM_SOURCE, TTV_SOURCE)
# TTV-C (N-body via TTVFaster). Same shape as TTV_SOURCE downstream,
# but δts are PREDICTED at each likelihood eval from the mutual
# gravitational interaction (Agol & Deck 2016, 1st order in e).
# No per-transit free parameters — `ttv_n_transits[k]` only sizes the
# predicted-Tc grid. Needs ≥ 2 planets carrying :TTV_NB for any signal;
# otherwise the prediction collapses to zero.
"""
    RVPM_TTV_NB :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - N-body-predicted TTVs (TTV-C, TTVFaster)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPM_TTV_NB    = PlanetDataSources(RV_SOURCE, PM_SOURCE, TTV_NB_SOURCE)
"""
    RVPMAS_TTV_NB :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - transit photometry
  - astrometry (absolute + relative)
  - N-body-predicted TTVs (TTV-C, TTVFaster)

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const RVPMAS_TTV_NB  = PlanetDataSources(RV_SOURCE, PM_SOURCE, AS_SOURCE, TTV_NB_SOURCE)
"""
    PM_TTV_NB :: PlanetDataSources

Planet model driven by:

  - transit photometry
  - N-body-predicted TTVs (TTV-C, TTVFaster)

Not exported, and refused by `Params`: the N-body TTVs need the planet's mass,
which comes from its RV semi-amplitude, so without RV the planet is massless. Use
RVPM_TTV_NB, or PM_TTV with free per-transit offsets.
"""
const PM_TTV_NB      = PlanetDataSources(PM_SOURCE, TTV_NB_SOURCE)

# SB2 double-lined binary orbit (companion star). RV in BOTH components + the
# photocenter astrometry; no transit (the binary doesn't eclipse — only the
# circumprimary planet transits, as its own RVPM*/RM block).
"""
    BINARY :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - astrometry (absolute + relative)
  - an SB2 double-lined binary orbit

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const BINARY    = PlanetDataSources(RV_SOURCE, AS_SOURCE, SB_SOURCE)
"""
    BINARY_RV :: PlanetDataSources

Planet model driven by:

  - radial velocities
  - an SB2 double-lined binary orbit

Pass through `planet_modes=` to state which observables constrain a
given planet; the set decides which parameter block is built for it.
"""
const BINARY_RV = PlanetDataSources(RV_SOURCE, SB_SOURCE)   # RV-only SB2 (no astrometry)

"""
    has_rv(modes::PlanetDataSources) -> Bool
    has_pm(modes::PlanetDataSources) -> Bool
    has_as(modes::PlanetDataSources) -> Bool

Convenience predicates. Equivalent to `:RV in modes` / `:PM in modes`
/ `:AS in modes`.
"""
@inline has_rv(modes::PlanetDataSources) = RV_SOURCE in modes
"""
    has_pm(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes transit photometry.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_pm(modes::PlanetDataSources) = PM_SOURCE in modes
"""
    has_as(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes astrometry.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_as(modes::PlanetDataSources) = AS_SOURCE in modes
"""
    has_rm(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes the Hirano+ 2011 Rossiter-McLaughlin anomaly.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_rm(modes::PlanetDataSources) = RM_SOURCE in modes
"""
    has_rm_r(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes the reloaded (Cegla+ 2016) Rossiter-McLaughlin anomaly.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_rm_r(modes::PlanetDataSources) = RM_R_SOURCE in modes
"""
    has_rm_a(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes the ARoME (Boue+ 2013) Rossiter-McLaughlin anomaly.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_rm_a(modes::PlanetDataSources) = RM_A_SOURCE in modes
"""
    has_any_rm(modes::PlanetDataSources) -> Bool

Whether ANY Rossiter-McLaughlin formulation is active -- Hirano,
reloaded (Cegla+ 2016) or ARoME (Boue+ 2013).

Use this rather than testing the three separately when the question is
"does this planet carry RM parameters at all".
"""
@inline has_any_rm(modes::PlanetDataSources) =
    has_rm(modes) || has_rm_r(modes) || has_rm_a(modes)
@inline has_gd(modes::PlanetDataSources) = GD_SOURCE in modes
"""
    has_dt(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes Doppler tomography (`:DT`).
"""
@inline has_dt(modes::PlanetDataSources) = DT_SOURCE in modes
"""
    has_obliquity(modes::PlanetDataSources) -> Bool

Whether the planet carries a sky-projected obliquity `lambda_k` -- through an
RM anomaly, Doppler tomography or gravity darkening. These all read the SAME
λ slot and the same `v_sin_i_star`, which is what makes a joint fit joint.
"""
@inline has_obliquity(modes::PlanetDataSources) =
    has_any_rm(modes) || has_gd(modes) || has_dt(modes)
"""
    has_ttv(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes per-transit free timing offsets (TTV-A).

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_ttv(modes::PlanetDataSources) = TTV_SOURCE in modes
"""
    has_ttv_nb(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes N-body-predicted TTVs (TTV-C).

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_ttv_nb(modes::PlanetDataSources) = TTV_NB_SOURCE in modes
"""
    has_sb(modes::PlanetDataSources) -> Bool

Whether this planet's data-source set includes an SB2 double-lined binary orbit.

See [`PlanetDataSources`](@ref) for the set itself and the named
combinations (`RVPM`, `RVPMAS_RM`, ...) that build one.
"""
@inline has_sb(modes::PlanetDataSources) = SB_SOURCE in modes   # SB2 binary orbit

# =====================================================================
# ParametrizationConfig
# =====================================================================

"""
    ParametrizationConfig(; ew=:sesinw, time=:auto, geom=:b_rr, use_rho_s=false,
                            mass=:K_driven, t_ref_c=NaN)

Choices for how orbital parameters are parametrized in the sampler.

# Fields
- `ew::Symbol`        : one of `:sesinw`, `:esinw`, `:ew`
- `time::Symbol`      : one of `:phic`, `:Mo`, `:Tp`, `:Tc`, or `:auto` (the
                         default), which `Params` resolves when it is built
                         (`resolve_time_anchor`): the anchor the priors name
                         (an `Mo_k1` prior → `:Mo`), else `:phic`. A `Params`
                         never holds `:auto`.
                         `:phic` samples the transit phase
                         φ_c = 2π (Tc − t_ref_c) / P, Tc on a circle: one
                         period wide at every P, and pinned by the transit like
                         Tc (see `phic_to_tc`). It is the default because at
                         low e it is the mean longitude (φ_c = π/2 − λ at
                         e = 0), which the data pin; Mo is λ − ω, and ω is
                         free there, so (Mo, √e sin ω, √e cos ω) is a thin
                         ridge the samplers mix along badly, biasing e. For
                         fixed (P, e, ω) the map Mo → φ_c is a shift, so a
                         uniform φ_c is the same prior as a uniform Mo.
                         With `obs_prior = true` `:auto` resolves to `:Mo`
                         (see `obs_prior`).
- `obs_prior::Bool`   : the O'Neil (2019) observation-based prior for
                         relative astrometry. It is a density in
                         (P, e, Tp) over ONE fixed period of Tp (orbitize!'s
                         τ ∈ [0, 1)) and is not periodic in Tp. `:Mo` spans
                         such a window, Tp ∈ (t_ref − P, t_ref]; the `:phic`
                         window in Tp moves with (e, ω), which would reweight
                         the prior by ω. So when `time` is not given and
                         `obs_prior` is on, the anchor is `:Mo`.
- `t_ref_c::Float64`  : the epoch φ_c is measured from. `NaN` (the default)
                         is filled in by `Params` from the data: the median
                         photometric time, else `data.t_ref` (see
                         `phic_reference_epoch`). Read only under `:phic`.
- `geom::Symbol`      : one of `:b_rr`, `:r1r2`
- `use_rho_s::Bool`   : if `true`, a shared stellar density parameter
                         replaces per-planet `a_kN`
- `sample_a_Rs::Bool` : if `true`, every planet with transit geometry gets
                         its own sampled scaled semi-major axis `a_Rs_k<k>`
                         (a/R★), and a/R★ is read from it rather than derived
                         from `rho_s` or `M_s, R_s`. The parametrization of an
                         obliquity fit with a published a/R★: its Gaussian prior
                         goes on the quantity it was measured as, with no
                         stellar-density proxy. Mutually exclusive with
                         `use_rho_s`.
- `density::Symbol`   : `:rho_circ` (the default) or `:rho_star`. Under
                         `:rho_circ` every planet with transit photometry and a
                         free eccentricity samples the circular-equivalent
                         density its transit duration measures,
                         ρ_circ = ρ★ g³, g = (1 + e sin ω)/√(1 − e²)
                         (`rho_circ_k<k>`), in place of the stellar density or of
                         one eccentricity coordinate: the duration fixes ρ★ g³,
                         so in (ρ★, e, ω) the posterior is a thin curved sheet
                         reaching high e, which the samplers cross slowly; in
                         ρ_circ it lies along an axis. ρ★ and (e, ω) become
                         derived, the Jacobian keeps their prior exactly, and the
                         posterior is unchanged (see `DensityReparam`). It is
                         inert for a model with no such planet. `:rho_star`
                         samples ρ★ and (e, ω) as before.
- `mass::Symbol`      : one of `:K_driven` (default — sample RV semi-
                         amplitude K, derive M_sec via mass function),
                         `:M_sec_driven` (sample M_sec directly, derive
                         K — recommended for joint RV + astrom), or
                         `:a_driven` (sample (a, M_sec), derive P via
                         Kepler's 3rd law and K via mass function —
                         orvara's convention, best for visual orbits).

| mode             | `block.P` slot | `block.K` slot |
|------------------|----------------|----------------|
| `:K_driven`      | P (days)       | K (m/s)        |
| `:M_sec_driven`  | P (days)       | M_sec (M_sun)  |
| `:a_driven`      | a (AU)         | M_sec (M_sun)  |

The accessors `planet_P`, `planet_K`, `planet_M_sec`, `planet_a` decode
the slots regardless of mode and derive missing quantities on the fly
(Kepler's third law and the RV mass function). All decoders are
ForwardDiff-clean.
"""
struct ParametrizationConfig
    ew::Symbol
    time::Symbol
    geom::Symbol
    use_rho_s::Bool
    mass::Symbol
    obs_prior::Bool   # O'Neil 2019 observation-based prior on (P, e, t_p)
    # Analytically marginalize the per-instrument RV systemic offset γ
    # (orvara's approach). Because γ enters the RV model linearly
    # (pred = γ + Keplerian + trend), the likelihood is Gaussian in γ
    # and the per-instrument γ can be integrated in closed form at FIXED
    # jitter σ. When `true`, the `gamma_*` slots are frozen out of the
    # sampled set (fewer free dims, cleaner mixing/evidence) and the RV
    # likelihood uses the γ-marginalized path. White-noise only — see
    # `_rv_ll_gamma_marginalized`.
    marginalize_gamma::Bool
    # Sample a/R★ per transiting planet (`a_Rs_k<k>`) instead of deriving it
    # from rho_s or (M_s, R_s). See the docstring.
    sample_a_Rs::Bool
    # Epoch the transit phase φ_c is measured from (time = :phic). NaN until
    # `Params` fills it in from the data.
    t_ref_c::Float64
    # :rho_circ -- a transiting planet with a free eccentricity samples the
    # circular-equivalent density ρ★ g³ its transit measures; :rho_star -- ρ★ and
    # (e, ω) as sampled before. See the docstring and `DensityReparam`.
    density::Symbol
end

function ParametrizationConfig(; ew::Symbol=:sesinw,
                                time::Union{Symbol,Nothing}=:auto,
                                geom::Symbol=:b_rr, use_rho_s::Bool=false,
                                mass::Symbol=:K_driven,
                                obs_prior::Bool=false,
                                marginalize_gamma::Bool=false,
                                sample_a_Rs::Bool=false,
                                t_ref_c::Real=NaN,
                                density::Union{Symbol,AbstractString}=:rho_circ)
    density = Symbol(density)
    density in (:rho_circ, :rho_star) || throw(ArgumentError(
        "density must be :rho_circ (sample the circular-equivalent density a " *
        "transit measures) or :rho_star (sample ρ★ and e, ω); got :$density"))
    time === nothing && (time = :auto)
    ew in (:sesinw, :esinw, :ew) ||
        throw(ArgumentError("ew must be :sesinw, :esinw, or :ew; got :$ew"))
    time in (:Mo, :Tp, :Tc, :phic, :auto) ||
        throw(ArgumentError("time must be :Mo, :Tp, :Tc, :phic or :auto; got :$time"))
    (isnan(t_ref_c) || isfinite(t_ref_c)) ||
        throw(ArgumentError("t_ref_c must be finite, or NaN to take it from the data"))
    geom in (:b_rr, :r1r2) ||
        throw(ArgumentError("geom must be :b_rr or :r1r2; got :$geom"))
    mass in (:K_driven, :M_sec_driven, :a_driven) ||
        throw(ArgumentError("mass must be :K_driven, :M_sec_driven, or :a_driven; got :$mass"))
    (use_rho_s && sample_a_Rs) && throw(ArgumentError(
        "use_rho_s and sample_a_Rs are mutually exclusive: a/R★ is either derived " *
        "from the stellar density or sampled directly, not both"))
    return ParametrizationConfig(ew, time, geom, use_rho_s, mass, obs_prior,
                                 marginalize_gamma, sample_a_Rs, Float64(t_ref_c),
                                 density)
end

"""
    default_time_anchor(; obs_prior=false) -> Symbol

The time anchor a fit gets when none is given and its priors name none:
`:phic`, the transit phase, except `:Mo` under the O'Neil `obs_prior`.
`resolve_time_anchor` (so `Params`, run_job and the `fit_*` functions) and
`build_target` all take it from here. See `ParametrizationConfig` for why.
"""
default_time_anchor(; obs_prior::Bool = false) = obs_prior ? :Mo : :phic

"""
    time_anchor_named(names) -> Union{Symbol, Nothing}

The time anchor a set of parameter names declares: `:Mo`, `:Tp`, `:Tc` or
`:phic` when the names carry `<anchor>_k<n>` for exactly one of them, `nothing`
when none does. Where no `time` is given, a model whose priors name an anchor
samples that anchor, as `build_target` does with a planet block's names, so a
setup written with `Mo_k1` priors keeps sampling Mo. Names of two anchors
throw: one model samples one.
"""
function time_anchor_named(names)
    found = Set{Symbol}()
    for n in names
        m = match(r"^(Mo|Tp|Tc|phic)_k\d+$", String(n))
        m === nothing || push!(found, Symbol(m.captures[1]))
    end
    isempty(found) && return nothing
    length(found) == 1 && return only(found)
    throw(ArgumentError(
        "the priors name more than one time anchor (" *
        join(sort!(String.(collect(found))), ", ") * "); a model samples one. " *
        "Set the parametrization's `time`, and give priors to that anchor only."))
end

"""
    phic_reference_epoch(data) -> Float64

The epoch the transit phase φ_c (`time = :phic`) is measured from when
`t_ref_c` is not given: the photometric times averaged with weights 1/σ², σ
each point's quoted flux error. If a transit is equally likely at any time,
that is the epoch where Tc is least correlated with P, so P and φ_c sample as
near-independent coordinates. Points without a finite positive error are left
out; if none has one, it is the median photometric time. If that epoch falls
in a gap, more than `PHIC_EPOCH_GAP_TOL` (1 d) from every photometric time it
was taken from, it is moved to the nearest one: an epoch with no data near it
leaves P and φ_c tied along narrow ridges where an ensemble stalls on
long-period aliases (TIC 275647095: the mean sat 53 d from any point and walkers
settled on 7×–35× the 17.06 d period). Without photometry
but with measured transit times (`data.transit_times`) it is their mean
weighted by 1/tc_err², every planet's points in the likelihood together, by the
same reasoning: for `tc = T0 + P·n` the weighted least-squares T0 and P are
uncorrelated at the weighted mean epoch. With neither it is `data.t_ref`.

The median of the times, used before, follows wherever the densest light
curves are. On a P = 9.48 d planet with 11 light curves over ten years, the
recent 200 s TESS sectors put it 1170 d after the epoch that decorrelates P
and Tc, and the converged posterior had corr(P, φ_c) = 0.61; the weighted mean
gives 0.14. What remains came from a light curve taken on a transit, which a
pre-fit weight cannot know about.
"""
function phic_reference_epoch(data)
    t = data.t_phot
    isempty(t) && return _tt_reference_epoch(data)
    σ = data.flux_err
    ok = isfinite.(t) .& isfinite.(σ) .& (σ .> 0)
    any(ok) || return _epoch_onto_data(Float64(median(t)), Float64.(t))
    tok = Float64.(t[ok])
    t0 = tok[1]                             # average offsets: BJDs lose digits
    w = 1 ./ Float64.(σ[ok]) .^ 2
    return _epoch_onto_data(t0 + sum(w .* (tok .- t0)) / sum(w), tok)
end

# `te` itself when a time in `ts` lies within PHIC_EPOCH_GAP_TOL of it, else the
# nearest time in `ts`. In a gap between light curves the epoch is a poor one to
# sample from: with no transit near it, P and φ_c are tied along narrow oblique
# ridges and an ensemble started from prior draws stalls on long-period aliases.
# The nearest data time keeps most of the decorrelation the weighted mean buys.
function _epoch_onto_data(te::Float64, ts::AbstractVector{Float64})
    isfinite(te) || return te
    best = te; dbest = Inf
    for s in ts
        d = abs(s - te)
        d < dbest && ((best, dbest) = (s, d))
    end
    return dbest <= PHIC_EPOCH_GAP_TOL ? te : best
end

# How far (days) the weighted-mean φ_c epoch may sit from the nearest
# photometric time before `phic_reference_epoch` moves it onto the data.
const PHIC_EPOCH_GAP_TOL = 1.0

"""
    resolve_time_anchor(pc, priors) -> ParametrizationConfig

`pc` with `time = :auto` replaced by the anchor the model samples: the one
`priors` name (`time_anchor_named`; two different ones throw), else
`default_time_anchor(; obs_prior = pc.obs_prior)`. An explicit anchor is kept
as given. `Params` calls it before anything else, so a `Params` -- and the
checkpoint fingerprint and equality built from it -- holds the anchor actually
sampled, never `:auto`.
"""
function resolve_time_anchor(pc::ParametrizationConfig, priors)
    pc.time === :auto || return pc
    named = priors === nothing ? nothing : time_anchor_named(keys(priors))
    time = named === nothing ? default_time_anchor(; obs_prior = pc.obs_prior) : named
    return ParametrizationConfig(pc.ew, time, pc.geom, pc.use_rho_s, pc.mass,
                                 pc.obs_prior, pc.marginalize_gamma,
                                 pc.sample_a_Rs, pc.t_ref_c, pc.density)
end

# phic_reference_epoch without photometry: the 1/tc_err²-weighted mean of the
# measured transit times in the likelihood, else `data.t_ref`.
function _tt_reference_epoch(data)
    sets = hasproperty(data, :transit_times) ? data.transit_times : TransitTimeSet[]
    t = reduce(vcat, (s.tc[s.used] for s in sets); init = Float64[])
    isempty(t) && return Float64(data.t_ref)
    σ = reduce(vcat, (s.tc_err[s.used] for s in sets); init = Float64[])
    w = 1 ./ σ .^ 2
    t0 = t[1]                               # average offsets: BJDs lose digits
    return t0 + sum(w .* (t .- t0)) / sum(w)
end

# The same parametrization with the φ_c epoch filled in.
function _with_t_ref_c(pc::ParametrizationConfig, t_ref_c::Real)
    return ParametrizationConfig(pc.ew, pc.time, pc.geom, pc.use_rho_s, pc.mass,
                                 pc.obs_prior, pc.marginalize_gamma,
                                 pc.sample_a_Rs, Float64(t_ref_c), pc.density)
end

# The same parametrization with another `density`.
function _with_density(pc::ParametrizationConfig, density::Symbol)
    return ParametrizationConfig(pc.ew, pc.time, pc.geom, pc.use_rho_s, pc.mass,
                                 pc.obs_prior, pc.marginalize_gamma,
                                 pc.sample_a_Rs, pc.t_ref_c, density)
end

# =====================================================================
# InstrumentConfig
# =====================================================================

"""
    InstrumentConfig(rv_names, pm_names)
    InstrumentConfig(; rv=String[], pm=String[], as=String[], iad=String[])

Names of RV, photometric and astrometric instruments. Instrument indices
throughout the code refer to positions in these vectors (1-based). The
names are used only for building parameter names like `gamma_HARPS` — the
physics operates purely on integer indices.

`as` names the RELATIVE-astrometry imagers, indexed by
`RelAstromData.inst`. Each gets a `sigma_as_<name>` jitter added in
quadrature to that imager's reported uncertainties. Leave it empty (the
default) and no astrometric jitter slot is allocated at all, so an
existing relative-astrometry fit is untouched.

Two imagers of the same companion are two `as` names and ONE planet index:
GPI and SPHERE have different astrometric error budgets, and a shared
jitter lets whichever is better absorb the other's systematics.

`iad` does the same for the INTERMEDIATE-astrometry instruments (Hipparcos
IAD, Gaia DR4 epoch astrometry), indexed by `IADData.inst`: entry `m` names
instrument `m`, and a non-empty name allocates a `sigma_iad_<name>` jitter
(mas) added in quadrature to that instrument's abscissa errors. It is
opt-in PER INSTRUMENT, so an empty string leaves instrument `m` on its
reported errors — `iad = ["", "GaiaDR4"]` jitters the Gaia abscissae of a
Hipparcos + Gaia fit and not the Hipparcos ones. Empty (the default)
allocates nothing, and the IAD likelihood is the unjittered one bit for bit.
When it is non-empty it must have one entry per instrument in `data.iad`.
"""
struct InstrumentConfig
    rv_names::Vector{String}
    pm_names::Vector{String}
    as_names::Vector{String}
    iad_names::Vector{String}
end

InstrumentConfig(; rv=String[], pm=String[], as=String[], iad=String[]) =
    InstrumentConfig(rv, pm, as, iad)
# Positional forms kept for callers predating astrometric instruments
# (e.g. `InstrumentConfig(String[], ["TESS"])`) and IAD jitter.
InstrumentConfig(rv_names, pm_names) = InstrumentConfig(rv_names, pm_names, String[])
InstrumentConfig(rv_names, pm_names, as_names) =
    InstrumentConfig(rv_names, pm_names, as_names, String[])

"""
    n_rv_instruments(ic::InstrumentConfig) -> Int

Number of distinct RV instruments in the configuration -- the count of
per-instrument offset/jitter slot pairs the layout allocates.
"""
n_rv_instruments(ic::InstrumentConfig) = length(ic.rv_names)
"""
    n_pm_instruments(ic::InstrumentConfig) -> Int

Number of distinct photometry instruments in the configuration -- the
count of per-instrument baseline/jitter/dilution slots allocated.
"""
n_pm_instruments(ic::InstrumentConfig) = length(ic.pm_names)
"""
    n_as_instruments(ic::InstrumentConfig) -> Int

Number of distinct relative-astrometry imagers -- the count of
per-instrument jitter slots the layout allocates.
"""
n_as_instruments(ic::InstrumentConfig) = length(ic.as_names)
"""
    n_iad_jitters(ic::InstrumentConfig) -> Int

Number of intermediate-astrometry instruments that carry a `sigma_iad_<name>`
jitter -- the non-empty entries of `ic.iad_names`.
"""
n_iad_jitters(ic::InstrumentConfig) = count(!isempty, ic.iad_names)

# =====================================================================
# PlanetBlock — abstract + concrete per-mode subtypes
# =====================================================================
#
# The old one-size `PlanetBlock` used `0` as a sentinel for "absent slot"
# (e.g., `K = 0` for PM-only planets). The mode-specific subtypes below
# encode presence/absence in the type itself, so:
#
#   - Hot-path accessors dispatch on subtype — zero runtime cost after
#     Union-splitting (3 concrete types, well within the compiler's
#     Union-splitting budget).
#   - Reading an absent slot is a type error caught at compile time
#     (`(::PMOnlyBlock).K` doesn't exist), not a runtime `== 0` check.
#   - New subtypes for new data sources (TTV, astrometry) drop in
#     additively.

"""
    PlanetBlock

Abstract supertype for per-planet parameter index blocks. Concrete
subtypes are `RVOnlyBlock`, `PMOnlyBlock`, and `RVPMBlock`. Each stores
integer indices into `Theta.values` for the parameters that exist
under that planet's data-source set. Absent parameters are absent from
the type, not set to a sentinel.

# Field vocabulary

All subtypes share a common vocabulary for field names. The fields are
parametrization-agnostic *slot indices* — they tell you **where** to
find each parameter in `theta.values`, not **what** that parameter
means. The meaning is resolved by reading `params.config.parametrization`
and applying the appropriate conversion (see the hot-path accessors
`planet_P`, `planet_K`, `planet_e_w`, `planet_time_anchor`,
`planet_b_rr` in `parameters.jl`).

- **`P`**  — orbital period slot. Always present on every block subtype.
- **`K`**  — RV semi-amplitude slot. Present on `RVOnlyBlock` and
             `RVPMBlock`; absent on `PMOnlyBlock` (the planet does not
             contribute to RV, so there is nothing to constrain K).
- **`e1`** — **first eccentricity slot.** Its meaning depends on
             `parametrization.ew`:
             - `:sesinw` → `√e sin ω`
             - `:esinw`  → `e sin ω`
             - `:ew`     → `e` (eccentricity directly)
- **`e2`** — **second eccentricity slot.** Paired with `e1`:
             - `:sesinw` → `√e cos ω`
             - `:esinw`  → `e cos ω`
             - `:ew`     → `ω` (argument of periastron)
- **`t`**  — **time-anchor slot.** Its meaning depends on
             `parametrization.time`:
             - `:phic` (default) → transit phase `2π (Tc − t_ref_c) / P` (rad)
             - `:Mo` → `M₀`, mean anomaly at the reference epoch (rad)
             - `:Tp` → time of periastron passage (same units as data)
             - `:Tc` → time of transit center
- **`b`**  — **transit geometry slot 1.** Present on `PMOnlyBlock` and
             `RVPMBlock`; absent on `RVOnlyBlock` (no transit to fit).
             Meaning depends on `parametrization.geom`:
             - `:b_rr` → `b` (impact parameter, 0 = central transit)
             - `:r1r2` → `r₁` (Espinoza 2018 reparametrization)
- **`r`**  — **transit geometry slot 2.** Paired with `b`:
             - `:b_rr` → `Rp/Rs` (radius ratio)
             - `:r1r2` → `r₂` (Espinoza 2018)

The hot-path accessors decode these slots automatically. Use them
instead of reading fields directly unless you know exactly what
parametrization is in effect.
"""
abstract type PlanetBlock end

"""
    RVOnlyBlock(P, K, e1, e2, t)

Index block for a planet that contributes only to the RV likelihood.
No transit geometry slots — this planet has no photometric data.

# Fields
- `P::Int`  : orbital period slot
- `K::Int`  : RV semi-amplitude slot
- `e1::Int` : first eccentricity slot (`√e sin ω`, `e sin ω`, or `e`)
- `e2::Int` : second eccentricity slot (`√e cos ω`, `e cos ω`, or `ω`)
- `t::Int`  : time anchor slot (`M₀`, `Tp`, or `Tc`)

See `PlanetBlock` for the full field vocabulary.
"""
struct RVOnlyBlock <: PlanetBlock
    P::Int
    K::Int
    e1::Int
    e2::Int
    t::Int
end

"""
    PMOnlyBlock(P, e1, e2, t, b, r)

Index block for a planet that contributes only to the photometric
(transit) likelihood. No RV semi-amplitude — this planet has no radial
velocity data.

# Fields
- `P::Int`  : orbital period slot
- `e1::Int` : first eccentricity slot (`√e sin ω`, `e sin ω`, or `e`)
- `e2::Int` : second eccentricity slot (`√e cos ω`, `e cos ω`, or `ω`)
- `t::Int`  : time anchor slot (`M₀`, `Tp`, or `Tc`)
- `b::Int`  : transit geometry slot 1 (`b` or `r₁`)
- `r::Int`  : transit geometry slot 2 (`Rp/Rs` or `r₂`)

See `PlanetBlock` for the full field vocabulary.
"""
struct PMOnlyBlock <: PlanetBlock
    P::Int
    e1::Int
    e2::Int
    t::Int
    b::Int
    r::Int
end

"""
    RVPMBlock(P, K, e1, e2, t, b, r)

Index block for a planet that contributes to both RV and transit
likelihoods. Has all seven slots.

# Fields
- `P::Int`  : orbital period slot
- `K::Int`  : RV semi-amplitude slot
- `e1::Int` : first eccentricity slot (`√e sin ω`, `e sin ω`, or `e`)
- `e2::Int` : second eccentricity slot (`√e cos ω`, `e cos ω`, or `ω`)
- `t::Int`  : time anchor slot (`M₀`, `Tp`, or `Tc`)
- `b::Int`  : transit geometry slot 1 (`b` or `r₁`)
- `r::Int`  : transit geometry slot 2 (`Rp/Rs` or `r₂`)

See `PlanetBlock` for the full field vocabulary.
"""
struct RVPMBlock <: PlanetBlock
    P::Int
    K::Int
    e1::Int
    e2::Int
    t::Int
    b::Int
    r::Int
end

"""
    RVASBlock(P, K, e1, e2, t, inc, Omega)

Index block for an RVAS or AS_ONLY companion (no transit). Same as
`RVOnlyBlock` plus two astrometry slots:

- `inc::Int`   : orbit inclination slot (rad)
- `Omega::Int` : longitude of the node slot (rad), orvara's convention (see
  [`build_orbit`](@ref)): paired with the star's ω★ it is the position angle of
  the node where the COMPANION moves toward the observer. The receding-node Ω
  of orbitize!, Octofitter and Exo-Striker's default is this Ω + 180°.

Inclination is sampled with a `Sine(0, π)` prior (isotropic in
cos i) by default, matching EMPEROR II. Omega is uniform on [0, 2π).

The companion mass `M_sec` is *derived* from `(K, P, e, sin i, M_pri)`
via the standard RV mass function — there is no `M_sec` slot in this
block. (The `:M_sec_driven` parametrization, where M_sec is sampled
directly and K is derived, is a future extension that introduces a
separate block subtype.)
"""
struct RVASBlock <: PlanetBlock
    P::Int
    K::Int
    e1::Int
    e2::Int
    t::Int
    inc::Int
    Omega::Int
end

"""
    RVPMASBlock(P, K, e1, e2, t, b, r, Omega)

Index block for the full triple-data planet (RV + transit + astrometry).
Same as `RVPMBlock` plus the astrometric `Omega` slot.

Inclination is **not** sampled for this block: it is derived from the
sampled transit impact parameter `b` via

    cos i = b · (1 + e sin ω) / ((a/R★) · (1 − e²))

with `a/R★` obtained from `rho_s` (when
`parametrization.use_rho_s == true`) or from `M_s, R_s, P` via
Kepler's third law otherwise. This eliminates the spurious likelihood
ridge that arises when transit and astrometry pull `i` to inconsistent
values through independently sampled `b` and `inc`.

The inclination is read out via `planet_inc(theta, k)` — the accessor
returns the derived value transparently.
"""
struct RVPMASBlock <: PlanetBlock
    P::Int
    K::Int
    e1::Int
    e2::Int
    t::Int
    b::Int
    r::Int
    Omega::Int
end

"""
    SB2Block(P, KA, KB, e1, e2, t, inc, Omega)

Index block for the **SB2 double-lined binary orbit** — a single
Keplerian carrying *two* RV semi-amplitudes: `K_A` (primary, applied to
`rv_comp == 1` points) and `K_B` (secondary, applied *anti-phase* to
`rv_comp == 2` points). The mass ratio `q = K_A / K_B = M_B / M_A` is a
*derived* quantity, never a sampled slot.

# Fields
- `P::Int`     : orbital period slot
- `KA::Int`    : primary RV semi-amplitude `K_A` slot (m/s)
- `KB::Int`    : secondary RV semi-amplitude `K_B` slot (m/s)
- `e1::Int`    : first eccentricity slot (`√e sin ω`, `e sin ω`, or `e`)
- `e2::Int`    : second eccentricity slot (`√e cos ω`, `e cos ω`, or `ω`)
- `t::Int`     : time anchor slot (`M₀`, `Tp`, or `Tc`)
- `inc::Int`   : binary inclination slot (rad); `0` when RV-only (no astrometry)
- `Omega::Int` : longitude of the node slot (rad), orvara's convention as in
  `RVASBlock`; `0` when RV-only

For the RV-only binary (`BINARY_RV = (:RV, :SB)`) `inc` and `Omega` are
`0` sentinels — no astrometry geometry is allocated. For the full
`BINARY = (:RV, :AS, :SB)` they index the two absolute-astrometry
orientation slots, reused from the RVAS companion-orbit geometry. A
luminous secondary's photocenter is handled separately via the
system-level `f_light` term (see astrometry projection).
"""
struct SB2Block <: PlanetBlock
    P::Int
    KA::Int
    KB::Int
    e1::Int
    e2::Int
    t::Int
    inc::Int
    Omega::Int
end

# Predicate helpers for hot-path dispatch.
"""
    has_K(block) -> Bool

Whether this planet's parameter block carries an RV semi-amplitude `K`.

This describes the mass scale, not an RV contribution: `AS_ONLY` also carries
K. Use `has_rv(config.planet_modes[k])` when constructing RV signals.

False for a photometry-only block, which constrains geometry but no RV
reflex. Dispatches on the block type, so it answers what was actually
allocated rather than what the data-source set requested.
"""
@inline has_K(::RVOnlyBlock)  = true
@inline has_K(::RVPMBlock)    = true
@inline has_K(::PMOnlyBlock)  = false
@inline has_K(::RVASBlock)    = true
@inline has_K(::RVPMASBlock)  = true
@inline has_K(::SB2Block)     = true

"""
    has_geometry(block) -> Bool

Whether this planet's parameter block carries transit geometry --
radius ratio, impact parameter, and the rest of the transit shape.

True only for blocks fed by photometry; an RV-only or RV+astrometry
block has an orbit but no transit, so there is no geometry to fit.
"""
@inline has_geometry(::PMOnlyBlock) = true
@inline has_geometry(::RVPMBlock)   = true
@inline has_geometry(::RVOnlyBlock) = false
@inline has_geometry(::RVASBlock)   = false
@inline has_geometry(::RVPMASBlock) = true
@inline has_geometry(::SB2Block)    = false

"""
    is_sb2(block::PlanetBlock) -> Bool

True for the SB2 binary orbit block. Used to (a) gate the K_A/K_B
two-channel RV contribution and (b) EXCLUDE the binary from the
planet-only hard priors (period ordering, dynamical stability, the
per-planet eccentricity prior) — a stellar binary is not
interchangeable with the circumprimary planets.
"""
@inline is_sb2(::PlanetBlock) = false
@inline is_sb2(::SB2Block)    = true

"""
    has_AS(block::PlanetBlock) -> Bool

True if the planet contributes astrometric data (relative or absolute).
Used by `astrom_log_likelihood` to skip purely-RV/PM companions.
"""
@inline has_AS(::RVOnlyBlock)  = false
@inline has_AS(::PMOnlyBlock)  = false
@inline has_AS(::RVPMBlock)    = false
@inline has_AS(::RVASBlock)    = true
@inline has_AS(::RVPMASBlock)  = true
# Value-based: the RV-only binary (BINARY_RV) carries `Omega == 0`
# sentinels and contributes no astrometry; the full BINARY allocates
# real inc/Omega slots (> 0) and does.
@inline has_AS(b::SB2Block)    = b.Omega != 0

# =====================================================================
# SystemicIndices — hooks for instrument/noise parameter indices
# =====================================================================

"""
    SystemicIndices

Precomputed indices for systemic (non-planet) parameters. Built once
at layout construction; read in the hot path to access gamma/sigma/
offset/jitter/dilution/rho_s slots.

# Fields
- `rv_gamma::Vector{Int}`  : one entry per RV instrument
- `rv_sigma::Vector{Int}`  : one entry per RV instrument
- `pm_offset::Vector{Int}` : one entry per PM instrument
- `pm_jitter::Vector{Int}` : one entry per PM instrument
- `pm_dilution::Vector{Int}` : one entry per PM instrument
- `as_jitter::Vector{Int}` : one entry per astrometric (relative-astrometry)
                             instrument; empty when none are configured
- `iad_jitter::Vector{Int}` : one entry per intermediate-astrometry
                             instrument (`IADData.inst`), `0` for one without
                             a jitter; empty when none are configured
- `rho_s::Int`             : shared stellar-density slot, or `0` if unused
- `tt_jitter::Vector{Int}` : one entry per planet, the slot of its transit-time
                             jitter `sigma_tt_k<k>`, `0` for none; empty when no
                             planet has one

Future extensions (GP kernels, ARMA, activity, LD groups, acceleration,
trends) add further fields here.
"""
struct SystemicIndices
    rv_gamma::Vector{Int}
    rv_sigma::Vector{Int}
    pm_offset::Vector{Int}
    pm_jitter::Vector{Int}
    pm_dilution::Vector{Int}
    pm_trend::Vector{Vector{Int}}  # per PM instrument: [c1_slot, …, c_order_slot]
                                    # for the photometric baseline polynomial;
                                    # empty when phot_trend_order == 0
    ld_q1::Vector{Int}     # one per PM instrument (shared groups → same slot)
    ld_q2::Vector{Int}     # one per PM instrument (shared groups → same slot)
    as_jitter::Vector{Int} # one per relative-astrometry imager. Additive jitter
                            # in mas, sigma^2 -> sigma^2 + s_m^2. EMPTY unless the
                            # user names astrometric instruments, so astrometry
                            # that does not ask for it keeps using the reported
                            # uncertainties verbatim — and keeps its old numbers.
    iad_jitter::Vector{Int} # one per intermediate-astrometry instrument
                            # (`IADData.inst`), 0 where that instrument has no
                            # jitter. Additive in mas, sigma^2 -> sigma^2 + s_m^2.
                            # EMPTY unless the user opts an instrument in; while
                            # it is empty `iad_log_likelihood` takes the cached-
                            # weight path and its numbers are unchanged.
    dr4_transit_jitter::Vector{Int} # DR4 shared-transit jitter, 0 for other missions
    rho_s::Int      # 0 if not used
    dvdt::Int       # 0 if not used (linear RV trend)
    d2vdt2::Int     # 0 if not used (quadratic RV trend)
    plx::Int        # 0 if no astrometry; system parallax (mas)
    m_pri::Int      # 0 if no astrometry; primary (host) mass (M_sun)
    v_sin_i_star::Int  # 0 if no planet has RM or GD; stellar V·sin(i_*) [m/s]
    i_star::Int        # 0 unless a planet uses :GD; stellar inclination [rad].
                       # Shared with nothing else. Together with v_sin_i_star it
                       # fixes v_eq = v_sin_i_star/sin(i_star) and hence the
                       # oblateness, so the gravity-darkening amplitude is NOT a
                       # free scale -- it is set by i_star.
    gd_beta::Vector{Int}  # one per PM instrument; all 0 unless a planet uses :GD.
                       # EFFECTIVE gravity-darkening exponent for that BANDPASS, in
                       # I ∝ g^{4β_eff}. Per band because gravity darkening is
                       # chromatic: the surface temperature contrast is bolometric
                       # (T ∝ g^β, β = 0.25 radiative), but a filter samples
                       # dlnB_λ/dlnT, which for a 7400 K star is ~2.7 in the TESS
                       # band and ~3.6 in g' -- not 4. Treating every band as
                       # bolometric overstates the TESS signal by ~33% and would
                       # bias i_star high. `gd_beta_band` computes the right value;
                       # the default is bolometric (0.25), i.e. the old behaviour.
                       # FIXED, not sampled: it is a property of the envelope and
                       # the filter, and a free one soaks up the i_star signal.
    # Doppler tomography, one entry per residual map in `data.tomo`. Empty
    # when no tomography is supplied.
    #
    # alpha is the shadow amplitude and is PER NIGHT, not shared: it absorbs
    # the per-instrument CCF normalisation, which differs between a DRS CCF and
    # a mask-CCF and cannot be assumed common. sigma_line is the local line
    # width, also per night, because it depends on the instrumental profile.
    #
    # Both are nuisance parameters of the MEASUREMENT, not of the star — the
    # obliquity lives in `lambda_k` and the rotation in `v_sin_i_star`, shared
    # with the RM velocities. That sharing is the whole point of a joint fit.
    tomo_alpha::Vector{Int}
    tomo_sigma_line::Vector{Int}
    # Velocity-axis correlation length of the residual map [km/s]. INSTRUMENTAL:
    # the CCF is oversampled and smoothed by the instrumental profile, so
    # neighbouring velocity bins are correlated whatever the star is doing.
    # Not a competing physical hypothesis, which is why it stays a fitted
    # nuisance while the TIME axis is the menu's to choose.
    tomo_ell_v::Vector{Int}
    rm_sigma_ccf::Int  # 0 unless a planet uses the ARoME CCF kernel (:RM_A);
                       # dispersion of the Gaussian fitted to the OUT-OF-TRANSIT
                       # CCF [m/s]. Measure it from the data — do not derive it
                       # from v·sin i (Boué+2013 Eq. 15).
    rm_beta_p::Int     # 0 unless :RM_A; sub-planet (local) line-profile
                       # dispersion [m/s] = intrinsic width ⊗ instrumental profile
    f_light::Int       # 0 unless an SB2 binary has astrometry; secondary
                       # light fraction L_B/(L_A+L_B) in the ASTROMETRIC band,
                       # for the luminous-companion photocenter correction.
    # --- obliquity options (see `ObliquityConfig`) ---------------------
    a_Rs::Vector{Int}  # one per planet; the `a_Rs_k<k>` slot under
                       # `parametrization.sample_a_Rs`, else 0
    tomo_jit::Vector{Int}  # one per residual map: the white-noise σ_n of
                       # Σ_n = K_t ⊗ K_v + σ_n² I, in units of the map
    ld_u1_spec::Int    # 0 unless `ObliquityConfig.spec_ld`: quadratic
    ld_u2_spec::Int    # limb darkening of the SPECTROSCOPIC band, read by
                       # the RM anomaly and the Doppler shadow
    tt_jitter::Vector{Int}  # one per planet: the `sigma_tt_k<k>` slot of planet
                       # k's measured transit times (days, added in quadrature
                       # to tc_err), 0 for none. EMPTY unless some planet asks
                       # for one (`ParamsConfig.tt_jitter`).
    ccf::Vector{CCFIndices}  # one per `data.ccf` set (src/ccf_data.jl); EMPTY
                       # unless CCF profiles are given
end

# =====================================================================
# ExternalPrior — priors on derived (non-sampled) quantities
# =====================================================================

"""
    JointNormalPrior(names, mean, cov)

A correlated Gaussian prior over several SAMPLED parameters, e.g. a previous
posterior's mean and covariance over `P_k1, K_k1, sesinw_k1, secosw_k1,
phic_k1`. Give it to a model as `ExternalPrior(JointNormalPrior(...))`, or in a
job config as a `model.external_priors` entry with `quantity = "joint_normal"`.

It REPLACES the listed parameters' own priors rather than multiplying them: the
term added to the log-density is `log N(x; mean, cov)` minus the parameters'
marginal log-priors, so the prior the model states on them is the Gaussian,
restricted to their prior bounds, and the evidence stays that of a normalised
prior. Keep those bounds wide enough to hold the Gaussian, or its mass outside
them is lost. Engines that draw from the marginal priors (nested sampling, prior
starts) see the Gaussian through the likelihood, as every external prior does.

A full-circle angle in `names` (Mo, φ_c, Ω, ...) enters through its residual
wrapped into (−π, π]: a wrapped normal, exact for σ ≪ 2π, and independent of
where the angle's window was re-charted during the run.

`names` must be distinct sampled parameters of the model (checked when the model
is built); `cov` must be symmetric positive-definite.
"""
mutable struct JointNormalPrior
    names::Vector{String}
    mean::Vector{Float64}
    cov::Matrix{Float64}
    prec::Matrix{Float64}      # cov⁻¹
    lognorm::Float64           # −½ log det cov − (d/2) log 2π
    wrap::Vector{Bool}         # full-circle angle: residual wrapped into (−π, π]
end

function JointNormalPrior(names, mean, cov)
    nm = String[String(n) for n in names]
    μ  = Float64[Float64(m) for m in mean]
    Σ  = Matrix{Float64}(cov)
    d  = length(nm)
    d >= 1 || throw(ArgumentError("JointNormalPrior needs at least one parameter name"))
    allunique(nm) || throw(ArgumentError("JointNormalPrior: repeated names in $(nm)"))
    length(μ) == d || throw(ArgumentError(
        "JointNormalPrior: $(d) names but $(length(μ)) mean entries"))
    size(Σ) == (d, d) || throw(ArgumentError(
        "JointNormalPrior: $(d) names but a $(size(Σ, 1))×$(size(Σ, 2)) covariance"))
    all(isfinite, μ) && all(isfinite, Σ) || throw(ArgumentError(
        "JointNormalPrior: mean and covariance must be finite"))
    sc = maximum(abs, Σ)
    maximum(abs, Σ .- Σ') <= 1e-10 * sc || throw(ArgumentError(
        "JointNormalPrior: the covariance is not symmetric"))
    S = LinearAlgebra.Symmetric((Σ .+ Σ') ./ 2)
    F = LinearAlgebra.cholesky(S; check = false)
    LinearAlgebra.issuccess(F) || throw(ArgumentError(
        "JointNormalPrior: the covariance is not positive-definite"))
    prec = Matrix(inv(F))
    prec = (prec .+ prec') ./ 2
    lognorm = -LinearAlgebra.logdet(F) / 2 - d / 2 * log(2π)
    return JointNormalPrior(nm, μ, Matrix(S), prec, lognorm, fill(false, d))
end

"""
    ExternalPrior

A prior on a derived quantity (not a direct sampled parameter). Evaluated
in the likelihood after orbital parameters are decoded.

Implements the "external prior" concept from priors.jl design note #6:
the prior acts on a value computed from sampled parameters (e.g.,
eccentricity derived from √e sin ω / √e cos ω).

# Supported quantities
- `:joint_normal` — a correlated Gaussian over several sampled parameters
  ([`JointNormalPrior`](@ref)); build it with `ExternalPrior(JointNormalPrior(...))`
- `:ecc`   — eccentricity (per-planet, evaluated for each active planet)
- `:rho_s` — stellar density in SOLAR units, ρ★/ρ☉ with ρ☉ = `RHO_SUN_CGS` ≈ 1.4098 g/cm³, as
  `rho_s` is sampled (global, evaluated once)
- `:K`     — the primary's RV semi-amplitude K₁ in m/s (per planet), as `planet_K`
  derives it from M₂, M₁, P, e and sin i under `:M_sec_driven` / `:a_driven`. A
  published spectroscopic K₁ sets the mass function of an astrometry-only fit
  (Gaia DR4 epochs, no RVs), where M₁ and M₂ are otherwise degenerate along the
  photocentre amplitude. Refused under `:K_driven` and on an SB2 block, where K is
  sampled: put its prior in `priors`.
- `:q`     — the mass ratio q = M₂/M₁ = K₁/K₂ (per planet): `planet_M_sec / M_pri`,
  or `K_A / K_B` on an SB2 block. A published SB2 orbit's q, without the RVs.

# Fields
- `quantity::Symbol`  — which derived quantity
- `prior::PriorSpec`  — the prior distribution (reuses existing prior system)
- `per_planet::Bool`  — `true` for per-planet quantities (:ecc, :K, :q), `false` for global (:rho_s)
- `planet::Int`       — the one planet a per-planet prior acts on; 0 (default) for every planet

# Examples
```julia
ExternalPrior(:ecc,   BetaPrior(0.867, 3.03), true)   # Kipping 2013
ExternalPrior(:rho_s, NormalPrior(1.4, 0.1),  false)   # ρ★ = 1.4 ± 0.1 ρ☉
ExternalPrior(:K, NormalPrior(21.3, 0.4, 0.0, Inf), true, 1)   # K₁ of companion 1
```
"""
struct ExternalPrior
    quantity::Symbol
    prior::Union{PriorSpec, JointNormalPrior}
    per_planet::Bool
    planet::Int
end

ExternalPrior(q::Symbol, prior, per_planet::Bool) = ExternalPrior(q, prior, per_planet, 0)
ExternalPrior(jp::JointNormalPrior) = ExternalPrior(:joint_normal, jp, false, 0)

const _VALID_EXTERNAL_QUANTITIES = (:ecc, :rho_s, :joint_normal, :K, :q)

# =====================================================================
# CompanionLight — the light of a single-lined astrometric companion
# =====================================================================

# Default mass (M_sun) below which a `:ms` companion is dark: the hydrogen-
# burning limit. Brown dwarfs and planets contribute no light in G.
const COMPANION_LIGHT_MIN_MASS = 0.08

"""
    CompanionLight(mode; value = NaN, min_mass = COMPANION_LIGHT_MIN_MASS)

How much light companion `k` of a SINGLE-LINED astrometric orbit (`RVAS`, `AS_ONLY`,
`RVPMAS`, …) adds in the astrometric band, i.e. how far it moves the
photocentre. Absolute astrometry (Gaia DR4 epoch astrometry, Hipparcos IAD,
HGCA, G23H / DR2–DR3 proper motions) measures the PHOTOCENTRE, whose orbit
about the barycentre has semi-major axis `a_rel (B − β)`, with
`B = M_sec/(M_pri+M_sec)` the mass fraction and `β = L_sec/(L_pri+L_sec)` the
light fraction in the band. The primary's own orbit, which the RVs measure, is
`a_rel B`. Every absolute-astrometry reflex of the companion is therefore
scaled by `(B − β)/B`; the RV and the RELATIVE astrometry of the companion
(which measures `a_rel` itself) are not.

Modes:
- `:ms` (default) — β from a main-sequence mass–luminosity relation in Gaia
  G (`ms_abs_G`, the Pecaut & Mamajek dwarf sequence), both stars on it:
  `β = 1/(1 + 10^{0.4 ΔG})`, `ΔG = M_G(M_sec) − M_G(M_pri)`. Derived from the
  sampled masses at every evaluation. Below `min_mass` (default 0.08 M☉) the
  companion is dark (β = 0), so planets and brown dwarfs are unchanged.
- `:dark` — β = 0, the photocentre is the primary (the behaviour before this
  option existed).
- `:beta` — β fixed at `value`.
- `:dG` — ΔG (companion minus primary, mag) fixed at `value`.
- `:free_beta` — β sampled as `beta_G_k<k>` (default prior U(0, 0.5)).
- `:free_dG` — ΔG sampled as `dG_k<k>` (default prior U(0, 15)).

The Hipparcos Hp band is taken equal to G: both are broad optical bands, and
one β serves every absolute-astrometry likelihood. For an FGK + M pair the
light ratio in Hp differs from G by a few tenths of a magnitude in ΔG, a
change of tens of per cent of an already small β.

SB2 binaries (`BINARY`) carry their own system-level `f_light` and ignore this.
"""
struct CompanionLight
    mode::Symbol
    value::Float64
    min_mass::Float64
end

const _COMPANION_LIGHT_MODES = (:ms, :dark, :beta, :dG, :free_beta, :free_dG)

function CompanionLight(mode::Symbol; value::Real = NaN,
                        min_mass::Real = COMPANION_LIGHT_MIN_MASS)
    mode in _COMPANION_LIGHT_MODES || throw(ArgumentError(
        "unknown companion_light mode :$mode (known: $(join(_COMPANION_LIGHT_MODES, ", ")))"))
    if mode === :beta
        (isfinite(value) && 0 <= value < 1) || throw(ArgumentError(
            "companion_light :beta needs a light fraction in [0, 1); got $value"))
    elseif mode === :dG
        isfinite(value) || throw(ArgumentError(
            "companion_light :dG needs a finite magnitude difference; got $value"))
    end
    (isfinite(min_mass) && min_mass >= 0) || throw(ArgumentError(
        "companion_light min_mass must be ≥ 0; got $min_mass"))
    return CompanionLight(mode, Float64(value), Float64(min_mass))
end

const COMPANION_DARK = CompanionLight(:dark, NaN, COMPANION_LIGHT_MIN_MASS)
const COMPANION_MS   = CompanionLight(:ms, NaN, COMPANION_LIGHT_MIN_MASS)

"""
    companion_light_slot(spec, k) -> String or nothing

Name of the sampled light parameter of companion `k` under `spec`
(`beta_G_k<k>` or `dG_k<k>`), or `nothing` when β is not sampled.
"""
companion_light_slot(c::CompanionLight, k::Integer) =
    c.mode === :free_beta ? "beta_G_k$k" :
    c.mode === :free_dG   ? "dG_k$k" : nothing

# =====================================================================
# ObliquityConfig — options of the RM / Doppler-tomography model
# =====================================================================

# Default floor (m/s) on the derived ARoME β_p; see `ObliquityConfig`.
const DEFAULT_BETA_P_FLOOR = 2000.0

"""
    ObliquityConfig(; sigma0, beta_p_floor, occultation, spec_ld, shared_alpha)

Model options for the obliquity observables -- the RM anomaly in the
velocities and the Doppler shadow in the line profiles. The defaults
reproduce the model as it was before these options existed, so a `Params`
built without one is unchanged; `obliquity_params` sets the standard
configuration (see `docs/src/obliquity.md`).

# Fields
- `sigma0::Dict{String,Float64}` -- the MEASURED dispersion σ₀ (m/s) of a
  Gaussian fitted to each RV instrument's out-of-transit CCF, keyed by RV
  instrument name (one RM night is one instrument). When given, the ARoME
  kernel uses each night's own σ₀ and DERIVES the sub-planet width,
  `β_p² = σ₀² − (0.5503 v sin i)²`, at every evaluation; `sigma_ccf` and
  `beta_p` are then not parameters. Without it (empty, the old behaviour) the
  two widths are single free parameters shared by every night, which lets
  the ARoME prefactor rescale the anomaly -- a free RM amplitude. Must cover
  every RV instrument when non-empty.
- `beta_p_floor::Float64` -- lower limit (m/s) on the derived `β_p`:
  `β_p = sqrt(max(σ₀² − (0.5503 v sin i)², floor²))`. Default
  `DEFAULT_BETA_P_FLOOR` = 2 km/s: β_p is the width of the local line,
  instrumental plus thermal broadening, which no spectrograph and no A-F star
  brings below about 2 km/s, so the floor keeps β_p physical where v sin i
  approaches σ₀/0.5503 instead of letting it reach 0. Only used with `sigma0`.
- `occultation::Symbol` -- the occulted flux fraction `f` of the RM anomaly.
  `:disc` (default): the exact overlap of the planet's disc with the
  limb-darkened star, nonzero from first to fourth contact. `:point`: the
  planet as a point, `f = (R_p/R★)² I(μ)/⟨I⟩` at its centre, zero unless the
  centre is on the disc. The tomographic shadow uses the disc overlap.
- `spec_ld::Bool` -- allocate the quadratic limb-darkening pair of the
  spectroscopic band, `u1_spec` and `u2_spec`, read by the RM anomaly and the
  shadow. Without it (default) both read the first photometric instrument's
  pair, or a uniform disc when there is none.
- `shared_alpha::Bool` -- one shadow amplitude `tomo_alpha` for every residual
  map instead of `tomo_alpha_<tag>` per night.
"""
struct ObliquityConfig
    sigma0::Dict{String,Float64}
    beta_p_floor::Float64
    occultation::Symbol
    spec_ld::Bool
    shared_alpha::Bool
    function ObliquityConfig(sigma0, beta_p_floor, occultation, spec_ld, shared_alpha)
        occultation in (:disc, :point) || throw(ArgumentError(
            "ObliquityConfig.occultation must be :disc or :point; got :$occultation"))
        beta_p_floor >= 0 || throw(ArgumentError(
            "ObliquityConfig.beta_p_floor must be >= 0; got $beta_p_floor"))
        for (k, v) in sigma0
            (isfinite(v) && v > 0) || throw(ArgumentError(
                "ObliquityConfig.sigma0[\"$k\"] must be a positive width in m/s; got $v"))
        end
        return new(Dict{String,Float64}(sigma0), Float64(beta_p_floor), occultation,
                   spec_ld, shared_alpha)
    end
end

ObliquityConfig(; sigma0 = Dict{String,Float64}(), beta_p_floor::Real = DEFAULT_BETA_P_FLOOR,
                  occultation::Symbol = :disc, spec_ld::Bool = false,
                  shared_alpha::Bool = false) =
    ObliquityConfig(Dict{String,Float64}(String(k) => Float64(v) for (k, v) in sigma0),
                    beta_p_floor, occultation, spec_ld, shared_alpha)

"`true` when `o` is the default `ObliquityConfig()` (the pre-option model)."
is_default_obliquity(o::ObliquityConfig) =
    isempty(o.sigma0) && o.beta_p_floor == DEFAULT_BETA_P_FLOOR && o.occultation === :disc &&
    !o.spec_ld && !o.shared_alpha

# =====================================================================
# ParamsConfig — immutable user-facing inputs
# =====================================================================

"""
    ParamsConfig

User-facing configuration for a Nereus model. Constructed once by
the user (typically via the `Params(; …)` constructor, which wraps
this) and treated as immutable afterward.

# Fields
- `max_kplanet::Int`
- `parametrization::ParametrizationConfig`
- `planet_modes::Vector{PlanetDataSources}`
- `instruments::InstrumentConfig`
- `priors::Dict{String, PriorSpec}`
- `stability::Symbol` — `:none`, `:amd`, or `:gladman`; hard prior rejecting unstable multi-planet configs
- `M_s::Float64` — stellar mass (M_sun); required for stability checks and derived quantities; `NaN` = unknown
- `R_s::Float64` — stellar radius (R_sun); required for transit a/R* when not using rho_s; `NaN` = unknown
- `external_priors::Vector{ExternalPrior}` — priors on derived quantities (ecc, rho_s, etc.)
- `sharing::Dict{Symbol, Vector{Vector{String}}}` — instrument parameter sharing groups
- `phot_trend_order::Int`, `phot_trend_orders::Dict{String, Int}` — order of the
  photometric baseline polynomial: `phot_trend_orders[name]` for a PM instrument
  listed there, `phot_trend_order` for the rest. Each trend is evaluated in the time
  of its own offset group, centred on the group's mean time and scaled to its half
  span (`_phot_trend_norm`).

The `priors` dict is the friendly user API. The hot-path sampler code
does not read from it — see `ParamsLayout.unfrozen_priors`.

The `sharing` dict maps parameter categories to instrument groups:
```julia
sharing = Dict(
    :sigma => [["HARPS_DRS", "HARPS_SERVAL"]],  # share jitter
    :ld    => [["TESS", "K2"]],                  # share LD
)
```
Valid categories: `:sigma`, `:gamma`, `:pm_jitter`, `:pm_offset`, `:pm_dilution`, `:ld`.
Instruments not in any group keep their own parameter slot.
"""
struct ParamsConfig
    max_kplanet::Int
    parametrization::ParametrizationConfig
    planet_modes::Vector{PlanetDataSources}
    instruments::InstrumentConfig
    priors::Dict{String, PriorSpec}
    trend_order::Int  # 0=none, 1=linear (dvdt), 2=+quadratic (d2vdt2) — RV γ trend
    phot_trend_order::Int  # 0=none, 1=linear, 2=quadratic — per-instrument
                           # photometric baseline polynomial (in normalized time)
    noise_models::Vector{NoiseModel}
    stability::Symbol  # :none, :amd, :gladman
    M_s::Float64       # stellar mass (M_sun); NaN = unknown (stability skipped)
    R_s::Float64       # stellar radius (R_sun); NaN = unknown
    external_priors::Vector{ExternalPrior}
    sharing::Dict{Symbol, Vector{Vector{String}}}
    # Per-planet TTV transit count: planet_k → N (number of free
    # per-transit time offsets to allocate). Only consulted for planets
    # with :TTV in their PlanetDataSources. Defaults to empty. A planet in
    # `ttv_epochs` has its list's length here.
    ttv_n_transits::Dict{Int, Int}
    # TTV-NB backend selector — `:ttvfaster` (perturbative 1st-order
    # series, default) or `:nbody` (full ODE integration via
    # NbodyGradient.jl). Only consulted when `:TTV_NB` planet modes are
    # active. Use `:nbody` for high-mass / high-e / strongly-resonant
    # systems where TTVFaster breaks down.
    ttv_backend::Symbol
    # RM / Doppler-tomography model options. `ObliquityConfig()` is the
    # pre-option model; see its docstring.
    obliquity::ObliquityConfig
    # Planets whose measured transit times (`data.transit_times`) carry a
    # `sigma_tt_k<p>` jitter, sorted. Empty by default: no slot is allocated
    # and the transit-time likelihood uses the quoted errors as they are.
    tt_jitter::Vector{Int}
    # The transits that carry the free offsets of a `:TTV` planet, when they
    # are listed (`Params(; ttv_epochs)`): planet_k → sorted transit numbers
    # counted from its first observed transit, slot I holding `epochs[I]`. A
    # planet not in it, with `ttv_n_transits[k] = N`, has transits 0..N−1.
    # Empty by default.
    ttv_epochs::Dict{Int, Vector{Int}}
    # Per-instrument photometric trend orders (PM instrument name → 0, 1 or 2),
    # overriding `phot_trend_order` for the instruments listed. Empty by default:
    # every instrument then takes `phot_trend_order`.
    phot_trend_orders::Dict{String, Int}
    # Per planet slot: the light the companion adds to the absolute-astrometry
    # photocentre (`CompanionLight`). Length `max_kplanet`; `COMPANION_DARK`
    # for a slot without single-lined astrometry. `default_companion_light`
    # when not given.
    companion_light::Vector{CompanionLight}
    dr4_transit_jitter::Bool
end

# Positional configuration from before the opt-in DR4 transit noise model.
ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
             trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
             external_priors, sharing, ttv_n_transits, ttv_backend,
             obliquity::ObliquityConfig, tt_jitter::AbstractVector{<:Integer},
             ttv_epochs::AbstractDict, phot_trend_orders::AbstractDict,
             companion_light::Vector{CompanionLight}) =
    ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
                 trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
                 external_priors, sharing, ttv_n_transits, ttv_backend, obliquity,
                 Vector{Int}(tt_jitter), Dict{Int, Vector{Int}}(ttv_epochs),
                 Dict{String, Int}(phot_trend_orders), companion_light, false)

# A single IAD data set has the short public name. Merged missions retain one
# slot per DR4 instrument, even when its white CCD jitter is disabled.
function _dr4_transit_name(config::ParamsConfig, m::Int, n_inst::Int)
    n_inst == 1 && return "sigma_dr4_transit"
    labels = config.instruments.iad_names
    label = m <= length(labels) && !isempty(labels[m]) ? labels[m] : "IAD$m"
    return "sigma_dr4_transit_$label"
end

"""
    default_companion_light(planet_modes) -> Vector{CompanionLight}

The light model of each planet slot when none is given: `:ms` (main-sequence
light above 0.08 M☉, dark below) for every single-lined slot with astrometry,
`:dark` for the rest (no astrometry, or an SB2 with its own `f_light`).
"""
default_companion_light(planet_modes) =
    CompanionLight[(has_as(m) && !has_sb(m)) ? COMPANION_MS : COMPANION_DARK
                   for m in planet_modes]

# The positional form from before `companion_light`: the default light model.
ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
             trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
             external_priors, sharing, ttv_n_transits, ttv_backend,
             obliquity::ObliquityConfig, tt_jitter::AbstractVector{<:Integer},
             ttv_epochs::AbstractDict, phot_trend_orders::AbstractDict) =
    ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
                 trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
                 external_priors, sharing, ttv_n_transits, ttv_backend, obliquity,
                 Vector{Int}(tt_jitter), Dict{Int, Vector{Int}}(ttv_epochs),
                 Dict{String, Int}(phot_trend_orders),
                 default_companion_light(planet_modes))

# The positional form from before `phot_trend_orders`: one order for every
# photometric instrument.
ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
             trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
             external_priors, sharing, ttv_n_transits, ttv_backend,
             obliquity::ObliquityConfig, tt_jitter::AbstractVector{<:Integer},
             ttv_epochs::AbstractDict) =
    ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
                 trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
                 external_priors, sharing, ttv_n_transits, ttv_backend, obliquity,
                 Vector{Int}(tt_jitter), Dict{Int, Vector{Int}}(ttv_epochs),
                 Dict{String, Int}())

"""
    phot_trend_order_of(config, name) -> Int

The photometric baseline trend order of PM instrument `name`:
`config.phot_trend_orders[name]` when listed, else `config.phot_trend_order`.
"""
phot_trend_order_of(config::ParamsConfig, name::AbstractString) =
    get(config.phot_trend_orders, String(name), config.phot_trend_order)

"""
    phot_trend_active(config) -> Bool

Whether any photometric instrument carries a baseline trend.
"""
phot_trend_active(config::ParamsConfig) =
    config.phot_trend_order > 0 || any(>(0), values(config.phot_trend_orders))

# The positional form from before `tt_jitter`: no transit-time jitter.
ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
             trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
             external_priors, sharing, ttv_n_transits, ttv_backend,
             obliquity::ObliquityConfig) =
    ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
                 trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
                 external_priors, sharing, ttv_n_transits, ttv_backend, obliquity,
                 Int[])
# The positional form from before `ttv_epochs`: offsets on transits 0..N−1.
ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
             trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
             external_priors, sharing, ttv_n_transits, ttv_backend,
             obliquity::ObliquityConfig, tt_jitter::AbstractVector{<:Integer}) =
    ParamsConfig(max_kplanet, parametrization, planet_modes, instruments, priors,
                 trend_order, phot_trend_order, noise_models, stability, M_s, R_s,
                 external_priors, sharing, ttv_n_transits, ttv_backend, obliquity,
                 Vector{Int}(tt_jitter), Dict{Int, Vector{Int}}())

const _VALID_SHARING_CATEGORIES = (
    :sigma, :gamma,                          # RV
    :pm_jitter, :pm_offset, :pm_dilution,    # PM
    :ld,                                      # LD (q1/q2 pair)
    :as_jitter,                               # relative astrometry
)

const _RV_SHARING_CATEGORIES = (:sigma, :gamma)
const _PM_SHARING_CATEGORIES = (:pm_jitter, :pm_offset, :pm_dilution, :ld)
const _AS_SHARING_CATEGORIES = (:as_jitter,)

# =====================================================================
# DensityReparam — the photo-eccentric reparametrization of a layout
# =====================================================================

"""
    DensityReparam

How a layout samples the stellar density and the eccentricities of its
transiting planets under `density = :rho_circ` (`ParametrizationConfig`).

A transit fixes its duration, and with it the circular-equivalent density

    ρ_circ = ρ★ g³,   g = (1 + e sin ω) / √(1 − e²)

(Kipping 2010; Dawson & Johnson 2012): a circular orbit of density ρ_circ makes
the same transit as (ρ★, e, ω), to first order in the ingress. In (ρ★, e, ω) the
posterior is a thin sheet along that curve, reaching high e. `rho_circ_k<k>`,
the circular-equivalent density of planet k (solar units, log-uniform scale like
`rho_s`), takes the place of one coordinate, so the sheet lies along an axis:

  * `mode = :anchor` (the density `rho_s` is sampled): the first eligible planet,
    `anchor`, samples ρ_circ in place of ρ★; its own e-coordinates stay, and
    ρ★ = ρ_circ / g³ is derived.
  * every other eligible planet (all of them under `mode = :given`, where ρ★ is
    fixed, or the function M★ / R★³ of the host mass, sampled or not, and the
    fixed radius) samples (ρ_circ,k, η_k) in place of its two e-coordinates:
    at the model's ρ★, g = (ρ_circ,k/ρ★)^{1/3}, and the orbits with that g fill
    the ellipse of the (e cos ω, e sin ω) disc

        x = A cos η,  y = y₀ + B sin η,
        A = g/√(1+g²),  B = g²/(1+g²),  y₀ = −1/(1+g²),

    on which √(1 − e²) = g (1 + sin η)/(1 + g²). These ellipses fill the open
    disc, one per g, all touching the circle e = 1 at η = −π/2, so (g, η) with
    η ∈ (−π/2, 3π/2) is a bijection onto e < 1: no quadratic in e, no choice
    of root. |∂(x, y)/∂(g, η)| = g² (1 + sin η)² / (1 + g²)^{5/2}. When the
    planet's e-prior stops at e_max < 1, η is sampled on the arc about π/2
    that holds e ≤ e_max at every g (`_density_eta_range`).

The old coordinates (`rho_s`, the e-coordinates of the η planets) stay layout
slots, read through the accessors (`planet_e_w`, `stellar_density`) but never
sampled: `derived`. The prior is the one the model states on them, carried
through the Jacobian, so the posterior is the same distribution; the samplers
see the sampled slots under a proper surrogate (log-uniform ρ_circ, uniform η)
and `density_logprior_correction` adds the difference.

`G` bounds g to [1/G, G], which excludes orbits with e within ~1/G² of 1 (an
old-prior mass of about 3/(4G²) under a uniform e). `NO_DENSITY_REPARAM` is the
inert plan.
"""
struct DensityReparam
    mode::Symbol                  # :none, :anchor or :given
    anchor::Int                   # :anchor -- the planet whose ρ_circ replaces ρ★
    rho_circ::Vector{Int}         # per planet: slot of rho_circ_k<k>, 0 for none
    eta::Vector{Int}              # per planet: slot of eta_k<k>, 0 for none
    derived::Vector{Int}          # the slots now derived, in layout order
    derived_priors::PackedPriors  # their priors, parallel to `derived`
    derived_specs::Vector{PriorSpec}  # the same priors, unpacked (quantiles)
    old_e::Vector{NTuple{2,Int}}  # per planet: positions in `derived` of e1, e2
    old_rho::Int                  # position in `derived` of rho_s (:anchor), else 0
    rho_slot::Int                 # the rho_s slot, 0 for none
    lnorm::Vector{Float64}        # per planet: log log(hi/lo) of its ρ_circ box, plus
                                  # log of its η interval's width (η planets)
    G::Float64                    # g ∈ [1/G, G]
end

const NO_DENSITY_REPARAM = DensityReparam(:none, 0, Int[], Int[], Int[],
    PackedPriors(Int[], zeros(0, 5), Float64[], Float64[]), PriorSpec[],
    NTuple{2,Int}[], 0, 0, Float64[], 0.0)

# =====================================================================
# ParamsLayout — derived layout, built once from ParamsConfig
# =====================================================================

"""
    ParamsLayout

Derived parameter layout: the full ordered name list, the name→index
map, per-planet block indices, per-instrument systemic indices, the
frozen/unfrozen partition, and a parallel vector of priors for the
unfrozen slots.

Built by `_build_layout(config::ParamsConfig)` — pure function of the
config, testable in isolation.

# Fields
- `names::Vector{String}`            : ordered list of all theta slots
- `name_to_idx::Dict{String,Int}`    : name → slot index
- `n_total::Int`                     : length of the theta vector
- `n_p_idx::Int`                     : slot index of the `n_p` parameter
- `unfrozen_idx::Vector{Int}`        : slot indices that are sampled
- `unfrozen_names::Vector{String}`   : names of unfrozen params (parallel)
- `unfrozen_priors::Vector{PriorSpec}` : priors of unfrozen params (parallel)
- `frozen_idx::Vector{Int}`          : slot indices held fixed
- `frozen_values::Vector{Float64}`   : fixed values (parallel to frozen_idx)
- `planet_blocks::Vector{PlanetBlock}` : per-planet block, concrete subtype
- `systemic::SystemicIndices`        : instrument + rho_s indices
- `density::DensityReparam`          : the slots of the photo-eccentric
                                       reparametrization; the slots it derives
                                       are neither frozen nor unfrozen
"""
struct ParamsLayout
    names::Vector{String}
    name_to_idx::Dict{String, Int}
    n_total::Int
    n_p_idx::Int

    unfrozen_idx::Vector{Int}
    unfrozen_names::Vector{String}
    unfrozen_priors::Vector{PriorSpec}
    frozen_idx::Vector{Int}
    frozen_values::Vector{Float64}

    planet_blocks::Vector{PlanetBlock}
    systemic::SystemicIndices
    packed_priors::PackedPriors   # type-stable prior eval for Enzyme
    # The axis n of the stellar spin-flip canonicalisation (src/circular.jl,
    # `spin_flip`): of (i★, λ) and (π - i★, λ + π) the representative with
    # s·n ≥ 0 is reported. Mutable contents; (0, 0, 1) = i★ ≤ π/2.
    spin_axis::Vector{Float64}
    # The photo-eccentric reparametrization (`density = :rho_circ`), or
    # NO_DENSITY_REPARAM. See `DensityReparam`.
    density::DensityReparam
end

# =====================================================================
# Params — thin wrapper over config + layout
# =====================================================================

"""
    Params

Aggregate model object: immutable `ParamsConfig` plus derived
`ParamsLayout`. All hot-path code reads from `params.layout`.
The config is available for serialization, introspection, and
reconstruction.

Construct via the keyword constructor `Params(; priors, max_kplanet,
…)` — it validates inputs, builds the layout, and returns a fully
populated `Params`.
"""
struct Params
    config::ParamsConfig
    layout::ParamsLayout
end

"""
    jitter_names(params) -> Set{String}

Every white-noise jitter term in the layout -- a variance added in quadrature to
the reported errors, physically ≥ 0: the per-instrument RV `sigma_<inst>`,
photometric `jitter_<label>`, relative-astrometry `sigma_as_<imager>`,
intermediate-astrometry `sigma_iad_<instrument>`, transit-time
`sigma_tt_k<planet>` and CCF `ccf_jit_*` slots,
and the noise models' `jit_base_*`, `gp_act_jit_*` and `IndicatorFloor`'s floor
(`ind_floor_<ch>` under its default `:white` kernel, `ind_floor_<ch>_jit` under
`:qp`). Not jitter despite the names: `jit_act_*` (a signed activity slope), the
line widths `sigma_ccf` / `sigma_line_*`, and `NightlyOffset`'s `night_sigma_*`
(the scale of grouped per-night offsets, not white noise).

A jitter can be zero: the reported errors may already account for all the
scatter. A posterior at its lower bound is then a legitimate value, never a
pathology, so no rail check flags the LOWER bound of these -- fit_health's
`prior_rail`, the science tables' `railed`, the MAP's `railed`. The upper bound
still is: a jitter railing high is a prior truncating a real noise excess. Measured: every
default fit of an easy 12.3 d RV target, 14 seeds of 14, printed "FIT HEALTH:
FAIL -- DO NOT TRUST THIS POSTERIOR" for `sigma_HARPS` sitting at 0.
"""
function jitter_names(params::Params)
    L = params.layout
    S = L.systemic
    out = Set{String}(L.names[i] for i in vcat(S.rv_sigma, S.pm_jitter, S.as_jitter,
                                                S.iad_jitter, S.dr4_transit_jitter, S.tt_jitter,
                                                (ix.jit for ix in S.ccf)...)
                      if i > 0)
    for n in L.names
        (startswith(n, "jit_base_") || startswith(n, "gp_act_jit_") ||
         (startswith(n, "ind_floor_") && endswith(n, "_jit"))) && push!(out, n)
    end
    # The :white floor is a bare `ind_floor_<ch>`, which no pattern tells apart
    # from the :qp hyperparameters (`ind_floor_period`, ...): take it from the model.
    for m in params.config.noise_models
        (m isa IndicatorFloor && m.kernel === :white) || continue
        for ch in m.channels
            n = "ind_floor_$(ch)"
            haskey(L.name_to_idx, n) && push!(out, n)
        end
    end
    return out
end

# ---------------------------------------------------------------------
# Layout construction (pure function of the config)
# ---------------------------------------------------------------------

"""
    _planet_param_names(pc, modes, k) -> Vector{String}

Build the ordered list of parameter names for planet `k` given the
parametrization and data-source set. Called by `_build_layout` — the
block subtype is chosen from `modes` after the names are appended to
the global list so the block's field indices can be read back from the
offset.

Internal helper.
"""
function _planet_param_names(pc::ParametrizationConfig,
                              modes::PlanetDataSources, k::Int;
                              n_ttv::Int = 0)
    suffix = "_k$k"
    names = String[]

    # First slot: P (days) under :K_driven and :M_sec_driven, or a (AU)
    # under :a_driven. Stored in `block.P` regardless.
    if pc.mass === :a_driven
        push!(names, "a" * suffix)
    else
        push!(names, "P" * suffix)
    end

    # Second slot (RV or AS_ONLY): K (m/s) under :K_driven, M_sec (M_sun)
    # under :M_sec_driven and :a_driven. Stored in `block.K` regardless.
    #
    # SB2 binary: TWO amplitude slots K_A, K_B (m/s) — always sampled
    # directly (K_driven-style), independent of the global mass
    # parametrization, since the two amplitudes ARE the observables that
    # pin the mass ratio q = K_A/K_B.
    if has_sb(modes)
        push!(names, "K_A" * suffix)
        push!(names, "K_B" * suffix)
    elseif has_rv(modes) || modes == AS_ONLY
        if pc.mass === :K_driven
            push!(names, "K" * suffix)
        else
            push!(names, "M_sec" * suffix)
        end
    end

    # Eccentricity pair (always two slots — parametrization names them).
    if pc.ew === :sesinw
        push!(names, "sesinw" * suffix)
        push!(names, "secosw" * suffix)
    elseif pc.ew === :esinw
        push!(names, "esinw" * suffix)
        push!(names, "ecosw" * suffix)
    else  # :ew
        push!(names, "ecc" * suffix)
        push!(names, "w" * suffix)
    end

    # Time anchor (always one slot).
    push!(names, String(pc.time) * suffix)

    # Transit geometry, only if the planet contributes to PM.
    if has_pm(modes)
        if pc.geom === :b_rr
            push!(names, "b" * suffix)
            push!(names, "rr" * suffix)
        else  # :r1r2
            push!(names, "r1" * suffix)
            push!(names, "r2" * suffix)
        end
    end

    # Astrometry: orbit inclination and longitude of ascending node.
    # For RVPMAS planets (RV + PM + AS) inclination is derived from the
    # transit impact parameter `b` — only `Omega` enters the layout.
    if has_as(modes)
        if !(has_rv(modes) && has_pm(modes))
            push!(names, "inc" * suffix)
        end
        push!(names, "Omega" * suffix)
    end

    # Sky-projected obliquity λ, per planet. Needed by the Rossiter-McLaughlin
    # models (Hirano+ 2011 / Cegla+ 2016 Reloaded / ARoME) AND by gravity
    # darkening, which measures the same angle from the light-curve asymmetry --
    # so a :GD planet must get the slot even with no RM data, or the two could
    # not be fitted against a shared λ.
    if has_obliquity(modes)
        push!(names, "lambda" * suffix)
    end

    # TTV: per-transit free time offsets. Number of slots set by
    # `n_ttv` (allocated from `config.ttv_n_transits[k]`).
    if has_ttv(modes) && n_ttv > 0
        for i in 1:n_ttv
            push!(names, "ttv" * suffix * "_t$i")
        end
    end

    return names
end

"""
    _make_block(modes, start) -> PlanetBlock

Build the concrete `PlanetBlock` subtype for a planet given its data
sources and the starting slot offset (the index of its P slot in the
global names vector). Slot order matches `_planet_param_names`.

Internal helper. Throws if `modes` is empty (a planet with no data is
a user error).
"""
function _make_block(modes::PlanetDataSources, start::Int)
    isempty(modes) && throw(ArgumentError(
        "planet has empty PlanetDataSources — at least one source required"))

    # SB2 binary FIRST — must precede the rv/pm/as chain below. A
    # BINARY = (:RV, :AS, :SB) set has rv && as, which would otherwise
    # fall through to the `rv && as` branch and build an RVASBlock that
    # silently misreads the K_B slot as `inc` (wrong physics, no error).
    if has_sb(modes)
        has_rv(modes) || throw(ArgumentError(
            "SB2 (:SB) requires RV — got modes=$(modes)"))
        has_pm(modes) && throw(ArgumentError(
            "SB2 + transiting-binary (:PM on the binary) is not supported — " *
            "the circumprimary transiting planet is a SEPARATE block; got modes=$(modes)"))
        if has_as(modes)
            # BINARY: [P, K_A, K_B, e1, e2, t, inc, Omega]
            return SB2Block(start, start+1, start+2, start+3, start+4,
                            start+5, start+6, start+7)
        else
            # BINARY_RV: [P, K_A, K_B, e1, e2, t] — no astrometry slots
            # (inc/Omega = 0 sentinels).
            return SB2Block(start, start+1, start+2, start+3, start+4,
                            start+5, 0, 0)
        end
    end

    rv = has_rv(modes)
    pm = has_pm(modes)
    as = has_as(modes)

    # AS_ONLY shares RVAS's mass/orientation slots. PM+AS without RV still
    # needs a separate transit/mass layout and is not supported.
    if as && !rv && modes != AS_ONLY
        throw(ArgumentError(
            "astrometry without RV supports AS_ONLY only — got modes=$(modes). " *
            "PM+AS without RV is not supported."))
    end

    if rv && pm && as
        # RVPMAS: [P, K, e1, e2, t, b, r, Omega]
        # Inclination is *derived* from b (transit impact parameter), not
        # sampled — see RVPMASBlock docstring for the relation.
        return RVPMASBlock(start, start+1, start+2, start+3, start+4,
                           start+5, start+6, start+7)
    elseif (rv && as) || modes == AS_ONLY
        # RVAS / AS_ONLY: [P, K, e1, e2, t, inc, Omega]
        return RVASBlock(start, start+1, start+2, start+3, start+4,
                         start+5, start+6)
    elseif rv && pm
        # RVPM: [P, K, e1, e2, t, b, r]
        return RVPMBlock(start, start + 1, start + 2, start + 3,
                         start + 4, start + 5, start + 6)
    elseif rv
        # RV only: [P, K, e1, e2, t]
        return RVOnlyBlock(start, start + 1, start + 2, start + 3, start + 4)
    else  # pm only
        # PM only: [P, e1, e2, t, b, r]
        return PMOnlyBlock(start, start + 1, start + 2, start + 3,
                           start + 4, start + 5)
    end
end

# The refusal for transit times on a planet whose model has no transit.
function _tt_mode_error(k::Int, modes::PlanetDataSources)
    rv = has_rv(modes)
    fix = rv ? "Set its planet_mode to one with a transit: RVPM (RV + transit), or " *
               "RVPM_TTV / RVPM_TTV_NB for TTVs; without RV, PM_ONLY or PM_TTV." :
               "Set its planet_mode to PM_ONLY (linear ephemeris) or PM_TTV (free " *
               "per-transit offsets); N-body TTVs (RVPM_TTV_NB) need RV for the " *
               "masses."
    return "transit times are given for planet $k, whose model ($(modes)) has no " *
           "transit, so it predicts no mid-transit times. $fix A planet with :PM " *
           "needs no photometry: its mid-transit times come from its period, time " *
           "anchor and orbit."
end

"""
    _instrument_groups(ins_names, category_groups) -> Vector{Tuple{String, Vector{Int}}}

Resolve sharing groups for a parameter category. Returns `(group_label, [ins_indices])`
pairs covering all instruments exactly once.

When `category_groups` is `nothing` (no sharing), each instrument is its own group.
Otherwise, instruments listed in the same inner vector share one parameter slot.
Unlisted instruments get singleton groups.

Group labels join instrument names with `+`: `["HARPS_DRS", "SERVAL"]` → `"HARPS_DRS+SERVAL"`.
"""
function _instrument_groups(ins_names::Vector{String},
                             category_groups::Union{Nothing, Vector{Vector{String}}})
    n = length(ins_names)
    if category_groups === nothing || isempty(category_groups)
        return [(ins_names[i], [i]) for i in 1:n]
    end

    name_to_idx = Dict(ins_names[i] => i for i in 1:n)
    assigned = falses(n)
    result = Tuple{String, Vector{Int}}[]

    for group in category_groups
        indices = Int[]
        for gname in group
            idx = get(name_to_idx, gname, nothing)
            idx === nothing && throw(ArgumentError(
                "unknown instrument '$gname' in sharing group"))
            assigned[idx] && throw(ArgumentError(
                "instrument '$gname' appears in multiple sharing groups " *
                "for the same category"))
            assigned[idx] = true
            push!(indices, idx)
        end
        push!(result, (join(group, "+"), indices))
    end

    # Unassigned instruments become singleton groups
    for i in 1:n
        assigned[i] && continue
        push!(result, (ins_names[i], [i]))
    end

    return result
end

"""
    needs_plx_slot(config, data) -> Bool

Whether the layout samples the parallax `plx`: when some planet has
astrometry, or when `data` carries intermediate astrometry (Hipparcos IAD,
Gaia DR4 epoch astrometry). The second case is the single-star astrometric
model of a K = 0 fit, or of one whose planets are all RV-only: the abscissae
are fitted with zero reflex and the same sampled parallax and marginalised
position and proper motion as with a companion, so ln Z(K = 0) and
ln Z(K = 1) differ only by the orbit. HGCA, G23H and relative astrometry read
the parallax only through a reflex, so without an astrometric planet they need
no slot. `data === nothing` (a layout built before the data) cannot tell; a
target built later on IAD data refuses a layout without the slot
(`NereusTarget`).
"""
function needs_plx_slot(config, data)
    any(has_as(m) for m in config.planet_modes) && return true
    data === nothing && return false
    return data.iad !== nothing && n_iad(data.iad) > 0
end

"""
    reads_primary_mass(config) -> Bool

Whether the likelihood reads the primary mass M★ even without an astrometric
planet: under `mass = :a_driven` (P from a through Kepler's third law) and
`:M_sec_driven` (K from M_sec through the mass function) every RV planet does.
Under `:K_driven` an RV-only model reads it nowhere; only derived masses do.
"""
reads_primary_mass(config) =
    config.max_kplanet > 0 &&
    config.parametrization.mass in (:a_driven, :M_sec_driven)

"""
    needs_mpri_slot(config) -> Bool

Whether the layout carries an `M_pri` slot. Always with an astrometric planet
(it scales the reflex). Without one, when the likelihood reads M★
([`reads_primary_mass`](@ref)) and the priors give `M_pri`: that prior is then
sampled (or held, if fixed) instead of M★ being pinned at `M_s`.
"""
needs_mpri_slot(config) =
    any(has_as(m) for m in config.planet_modes) ||
    (reads_primary_mass(config) && haskey(config.priors, "M_pri"))


"""
    _build_layout(config::ParamsConfig) -> ParamsLayout

Compute the full parameter layout from an immutable `ParamsConfig`.
Pure — same input always produces the same output. Validates that
every slot in the layout has a prior, no extra prior keys are present
(typo detection), and every prior passes `validate_physical`.

This function is the one-stop layout builder. All the indexing
invariants (slot 1 = `n_p`, planet blocks in order, systemic after)
live here.
"""
function _build_layout(config::ParamsConfig; data::Union{Data, Nothing}=nothing)
    names = String[]

    # --- Slot 1: n_p -------------------------------------------------
    push!(names, "n_p")
    n_p_idx = 1  # typed invariant; consumers read this field

    # --- Planet blocks -----------------------------------------------
    planet_blocks = Vector{PlanetBlock}(undef, config.max_kplanet)
    for k in 1:config.max_kplanet
        modes = config.planet_modes[k]
        n_ttv_k = has_ttv(modes) ? get(config.ttv_n_transits, k, 0) : 0
        pnames = _planet_param_names(config.parametrization, modes, k;
                                       n_ttv = n_ttv_k)
        start = length(names) + 1
        append!(names, pnames)
        planet_blocks[k] = _make_block(modes, start)
    end

    # --- Systemic block (with sharing support) -------------------------
    sh = config.sharing
    rv_names = config.instruments.rv_names
    n_rv = length(rv_names)

    rv_gamma = zeros(Int, n_rv)
    gamma_groups = _instrument_groups(rv_names, get(sh, :gamma, nothing))
    for (label, idxs) in gamma_groups
        push!(names, "gamma_$label")
        slot = length(names)
        for idx in idxs
            rv_gamma[idx] = slot
        end
    end

    rv_sigma = zeros(Int, n_rv)
    sigma_groups = _instrument_groups(rv_names, get(sh, :sigma, nothing))
    for (label, idxs) in sigma_groups
        push!(names, "sigma_$label")
        slot = length(names)
        for idx in idxs
            rv_sigma[idx] = slot
        end
    end

    # Relative-astrometry imagers. Allocated BEFORE the photometry block so
    # the parameter order stays grouped by data kind; empty by default, in
    # which case not a single name is pushed and every existing layout is
    # byte-for-byte what it was.
    as_names = config.instruments.as_names
    n_as = length(as_names)
    as_jitter = zeros(Int, n_as)
    if n_as > 0 && data !== nothing && data.relastrom !== nothing
        n_data_as = maximum(data.relastrom.inst)
        n_data_as <= n_as || throw(ArgumentError(
            "relative astrometry references imager $n_data_as but only " *
            "$n_as astrometric instrument name(s) are configured " *
            "($(as_names)). Those epochs would silently get no jitter."))
    end
    if n_as > 0
        as_groups = _instrument_groups(as_names, get(sh, :as_jitter, nothing))
        for (label, idxs) in as_groups
            push!(names, "sigma_as_$label")
            slot = length(names)
            for idx in idxs
                as_jitter[idx] = slot
            end
        end
    end

    # Intermediate-astrometry instruments (Hipparcos IAD, Gaia DR4 epoch
    # astrometry), opt-in per instrument: `iad_names[m]` names instrument m of
    # `IADData.inst`, and an empty name means "reported errors, no jitter".
    # Nothing is pushed unless some name is non-empty, so every existing layout
    # is unchanged. No sharing category: a jitter is one instrument's error
    # budget, and Hipparcos and Gaia have nothing in common to share.
    iad_names = config.instruments.iad_names
    n_iad_named = length(iad_names)
    iad_jitter = zeros(Int, n_iad_named)
    if any(!isempty, iad_names)
        if data !== nothing
            data.iad === nothing && throw(ArgumentError(
                "an intermediate-astrometry jitter is configured " *
                "($(filter(!isempty, iad_names))) but the data has no IAD"))
            n_inst = n_iad_inst(data.iad)
            n_iad_named == n_inst || throw(ArgumentError(
                "instruments.iad has $n_iad_named entr$(n_iad_named == 1 ? "y" : "ies") " *
                "($(iad_names)) but the IAD data has $n_inst instrument(s). It is " *
                "positional -- entry m is IADData instrument m -- so give one per " *
                "instrument, \"\" for those without a jitter."))
        end
        for (m, label) in enumerate(iad_names)
            isempty(label) && continue
            push!(names, "sigma_iad_$label")
            iad_jitter[m] = length(names)
        end
    end

    dr4_transit_jitter = Int[]
    if config.dr4_transit_jitter && data !== nothing && data.iad !== nothing
        ni = n_iad_inst(data.iad)
        dr4_transit_jitter = zeros(Int, ni)
        for m in 1:ni
            data.iad.dr4[m] || continue
            push!(names, _dr4_transit_name(config, m, ni))
            dr4_transit_jitter[m] = length(names)
        end
    end

    # Measured transit times: each set's planet must exist and must be one whose
    # model predicts mid-transit times -- a transiting one, with :PM. An RV-only
    # (or RV+AS, SB2) planet has no transit in the model, so nothing to compare
    # a mid-time against.
    if data !== nothing
        for s in data.transit_times
            k = s.planet
            k <= config.max_kplanet || throw(ArgumentError(
                "transit times are given for planet $k, but the model has " *
                "$(config.max_kplanet) planet(s). Fix the set's `planet` (1-based) " *
                "or raise max_kplanet."))
            has_pm(config.planet_modes[k]) || throw(ArgumentError(
                _tt_mode_error(k, config.planet_modes[k])))
        end
    end
    # Their jitters: one `sigma_tt_k<k>` per planet that asks for one. Nothing
    # is pushed otherwise, so every layout without one is unchanged.
    tt_jitter = isempty(config.tt_jitter) ? Int[] : zeros(Int, config.max_kplanet)
    for k in config.tt_jitter
        1 <= k <= config.max_kplanet || throw(ArgumentError(
            "tt_jitter names planet $k, but the model has $(config.max_kplanet) " *
            "planet(s)"))
        if data !== nothing
            any(s -> s.planet == k, data.transit_times) || throw(ArgumentError(
                "a transit-time jitter is configured for planet $k, which has no " *
                "transit times in the data; drop it from tt_jitter"))
        end
        push!(names, "sigma_tt_k$k")
        tt_jitter[k] = length(names)
    end

    pm_names = config.instruments.pm_names
    n_pm = length(pm_names)

    pm_offset = zeros(Int, n_pm)
    offset_groups = _instrument_groups(pm_names, get(sh, :pm_offset, nothing))
    for (label, idxs) in offset_groups
        push!(names, "offset_$label")
        slot = length(names)
        for idx in idxs
            pm_offset[idx] = slot
        end
    end

    pm_jitter = zeros(Int, n_pm)
    jitter_groups = _instrument_groups(pm_names, get(sh, :pm_jitter, nothing))
    for (label, idxs) in jitter_groups
        push!(names, "jitter_$label")
        slot = length(names)
        for idx in idxs
            pm_jitter[idx] = slot
        end
    end

    pm_dilution = zeros(Int, n_pm)
    dilution_groups = _instrument_groups(pm_names, get(sh, :pm_dilution, nothing))
    for (label, idxs) in dilution_groups
        push!(names, "dilution_$label")
        slot = length(names)
        for idx in idxs
            pm_dilution[idx] = slot
        end
    end

    # Per-instrument photometric baseline trend: a polynomial continuum
    # 1 + offset + Σ_{p=1}^order c_p·x^p (x = the group's own normalized time,
    # `_phot_trend_norm`). Coefficients share the OFFSET grouping (one continuum
    # per instrument group), so the instruments of a group must agree on the
    # order (`phot_trend_order_of`). order==0 ⇒ pm_trend stays empty ⇒ identity
    # continuum.
    pm_trend = [Int[] for _ in 1:n_pm]
    if phot_trend_active(config)
        for (label, idxs) in offset_groups
            ords = unique(phot_trend_order_of(config, pm_names[i]) for i in idxs)
            length(ords) == 1 || throw(ArgumentError(
                "the instruments of offset group `$label` " *
                "($(join(pm_names[idxs], ", "))) share one baseline trend, so they " *
                "need the same phot_trend_order; got $(join(ords, ", "))"))
            order = only(ords)
            order >= 1 || continue
            slots = Int[]
            for p in 1:order
                push!(names, "phot_c$(p)_$label")
                push!(slots, length(names))
                if !haskey(config.priors, "phot_c$(p)_$label")
                    config.priors["phot_c$(p)_$label"] =
                        NormalPrior(0.0, 0.05, -0.5, 0.5)
                end
            end
            for idx in idxs
                pm_trend[idx] = slots
            end
        end
    end

    # Limb darkening: one (q1, q2) pair per LD group
    ld_q1 = zeros(Int, n_pm)
    ld_q2 = zeros(Int, n_pm)
    has_transit_planets = any(has_pm(m) for m in config.planet_modes)
    if has_transit_planets
        ld_groups = _instrument_groups(pm_names, get(sh, :ld, nothing))
        for (label, idxs) in ld_groups
            push!(names, "q1_$label")
            q1_slot = length(names)
            push!(names, "q2_$label")
            q2_slot = length(names)
            for idx in idxs
                ld_q1[idx] = q1_slot
                ld_q2[idx] = q2_slot
            end
            if !haskey(config.priors, "q1_$label")
                config.priors["q1_$label"] = UniformPrior(0.0, 1.0)
            end
            if !haskey(config.priors, "q2_$label")
                config.priors["q2_$label"] = UniformPrior(0.0, 1.0)
            end
        end
    end

    rho_s_idx = 0
    if config.parametrization.use_rho_s
        push!(names, "rho_s")
        rho_s_idx = length(names)
    end

    # Per-planet a/R★ when it is sampled directly (`sample_a_Rs`). Only for
    # planets with transit geometry -- the others have no a/R★ to read.
    a_Rs_idx = zeros(Int, config.max_kplanet)
    if config.parametrization.sample_a_Rs
        for k in 1:config.max_kplanet
            has_pm(config.planet_modes[k]) || continue
            push!(names, "a_Rs_k$k")
            a_Rs_idx[k] = length(names)
        end
    end

    # The photo-eccentric reparametrization (`density = :rho_circ`): the
    # sampled `rho_circ_k<k>` / `eta_k<k>` slots, here beside the density, and
    # the slots they derive (src/density.jl). Their surrogate priors go into
    # `config.priors` like the limb-darkening defaults above.
    dslots = _density_slots!(names, config, planet_blocks, rho_s_idx)

    dvdt_idx = 0
    d2vdt2_idx = 0
    if config.trend_order >= 1
        push!(names, "dvdt")
        dvdt_idx = length(names)
    end
    if config.trend_order >= 2
        push!(names, "d2vdt2")
        d2vdt2_idx = length(names)
    end

    # Parallax + primary-mass slots. The parallax is there whenever the
    # astrometric likelihood reads it: with an astrometric planet, and with
    # intermediate astrometry even when no planet has AS (K = 0, or every planet
    # RV-only). The IAD abscissae carry the parallactic wobble whatever the
    # orbit, so the single-star model -- zero reflex, the same sampled ϖ and the
    # same marginalised position/proper motion -- needs it as much as K = 1
    # does; without the slot ϖ would silently read as 0. M_pri exists with an
    # astrometric planet, and in an RV-only model whose likelihood reads M★ when
    # the priors give it (`needs_mpri_slot`).
    plx_idx = 0
    m_pri_idx = 0
    if needs_plx_slot(config, data)
        push!(names, "plx")
        plx_idx = length(names)
    end
    if needs_mpri_slot(config)
        push!(names, "M_pri")
        m_pri_idx = length(names)
    end

    # Rossiter-McLaughlin: system-level V·sin(i_*), shared across any
    # planet with RM enabled. Added once.
    v_sin_i_star_idx = 0
    if any(has_obliquity(m) for m in config.planet_modes)
        push!(names, "v_sin_i_star")
        v_sin_i_star_idx = length(names)
    end

    # Gravity darkening: one stellar inclination for the system, and one
    # effective exponent per photometric band (the effect is chromatic).
    i_star_idx = 0
    gd_beta_idx = zeros(Int, n_pm)
    if any(has_gd(m) for m in config.planet_modes)
        push!(names, "i_star")
        i_star_idx = length(names)
        for (ix, nm_pm) in enumerate(pm_names)
            push!(names, "gd_beta_$nm_pm")
            gd_beta_idx[ix] = length(names)
            if !haskey(config.priors, "gd_beta_$nm_pm")
                config.priors["gd_beta_$nm_pm"] = FixedPrior(0.25)
            end
        end
    end

    # ARoME CCF kernel (Boué+2013 Eq. 15) needs the two line widths that decide
    # how much of the flux-weighted anomaly a Gaussian CCF fit actually recovers.
    # Only allocated when some planet asks for :RM_A.
    rm_sigma_ccf_idx = 0
    rm_beta_p_idx = 0
    obl = config.obliquity
    any_arome = any(m -> has_rm_a(m) && has_rv(m), config.planet_modes)
    if !isempty(obl.sigma0)
        any_arome || throw(ArgumentError(
            "ObliquityConfig.sigma0 is given, but no planet uses the ARoME RM " *
            "kernel (an RV mode with :RM_A, e.g. RVPM_RM_A), so nothing would read it"))
        missing_s0 = setdiff(config.instruments.rv_names, keys(obl.sigma0))
        isempty(missing_s0) || throw(ArgumentError(
            "ObliquityConfig.sigma0 must give the measured CCF width of EVERY RV " *
            "instrument once it is used; missing: $(join(missing_s0, ", ")). The " *
            "ARoME anomaly of an in-transit point needs its night's σ0."))
        extra_s0 = setdiff(keys(obl.sigma0), config.instruments.rv_names)
        isempty(extra_s0) || throw(ArgumentError(
            "ObliquityConfig.sigma0 names instruments that are not RV instruments: " *
            "$(join(sort!(collect(extra_s0)), ", ")) (RV instruments: " *
            "$(join(config.instruments.rv_names, ", ")))"))
    end
    # The two shared ARoME widths are parameters only when the per-night σ0
    # are not given: with them, β_p is derived and σ0 is data.
    if any_arome && isempty(obl.sigma0)
        push!(names, "sigma_ccf")
        rm_sigma_ccf_idx = length(names)
        push!(names, "beta_p")
        rm_beta_p_idx = length(names)
    end

    # Doppler tomography: per-night shadow amplitude and local line width.
    # Named by the night's tag so a fit with CORALIE + HARPS + PFS maps is
    # readable in the chain rather than tomo_alpha_1..3.
    n_tomo = data === nothing ? 0 : length(data.tomo)
    tomo_alpha_idx = zeros(Int, n_tomo)
    tomo_sigma_line_idx = zeros(Int, n_tomo)
    tomo_ell_v_idx = zeros(Int, n_tomo)
    tomo_jit_idx = zeros(Int, n_tomo)
    if n_tomo > 0
        tags = [nt.tag for nt in data.tomo]
        length(unique(tags)) == n_tomo || throw(ArgumentError(
            "residual-map tags must be unique; got $(tags). They name the per-night " *
            "parameters, which would otherwise collide"))
    end
    # SHARED amplitude: one `tomo_alpha` read by every map. It makes "no
    # shadow" the single point alpha = 0, which is what a Savage-Dickey
    # detection statistic needs (see `shadow_bayes_factor`).
    if obl.shared_alpha && n_tomo > 0
        push!(names, "tomo_alpha")
        fill!(tomo_alpha_idx, length(names))
    end
    for j in 1:n_tomo
        tag = data.tomo[j].tag
        if !obl.shared_alpha
            push!(names, "tomo_alpha_$(tag)");  tomo_alpha_idx[j] = length(names)
        end
        push!(names, "tomo_sigma_line_$(tag)"); tomo_sigma_line_idx[j] = length(names)
        push!(names, "tomo_ell_v_$(tag)");      tomo_ell_v_idx[j] = length(names)
        push!(names, "tomo_jit_$(tag)");        tomo_jit_idx[j] = length(names)
    end

    # Limb darkening of the spectroscopic band (RM anomaly + shadow).
    ld_u1_spec_idx = 0
    ld_u2_spec_idx = 0
    if obl.spec_ld
        push!(names, "u1_spec"); ld_u1_spec_idx = length(names)
        push!(names, "u2_spec"); ld_u2_spec_idx = length(names)
    end

    # CCF line components (src/ccf_data.jl), one block per set, named by its
    # tag. Nothing is pushed without `data.ccf`.
    ccf_idx = CCFIndices[]
    if data !== nothing
        for s in data.ccf
            for c in s.components
                c.planet <= config.max_kplanet || throw(ArgumentError(
                    "CCF set \"$(s.tag)\", component \"$(c.name)\" follows planet " *
                    "$(c.planet), but the model has $(config.max_kplanet) planet(s)"))
            end
            push!(ccf_idx, _push_ccf_slots!(names, s, config.priors))
        end
    end

    # Luminous-companion photocenter: system-level secondary light
    # fraction f_light = L_B/(L_A+L_B) in the ASTROMETRIC band. Only when
    # an SB2 binary ALSO has astrometry (dark-companion astrometry needs
    # no correction; RV-only SB2 has no photocenter).
    f_light_idx = 0
    if any(m -> has_sb(m) && has_as(m), config.planet_modes)
        push!(names, "f_light")
        f_light_idx = length(names)
    end
    # Single-lined luminous companion with a SAMPLED light (`CompanionLight`
    # :free_beta / :free_dG): its `beta_G_k<k>` or `dG_k<k>` slot. Read by
    # name (`companion_beta`), so the layout carries no index for it.
    for (k, cl) in enumerate(config.companion_light)
        slot = companion_light_slot(cl, k)
        slot === nothing || push!(names, slot)
    end

    systemic = SystemicIndices(rv_gamma, rv_sigma,
                               pm_offset, pm_jitter, pm_dilution, pm_trend,
                               ld_q1, ld_q2, as_jitter, iad_jitter, dr4_transit_jitter,
                               rho_s_idx, dvdt_idx, d2vdt2_idx,
                               plx_idx, m_pri_idx, v_sin_i_star_idx, i_star_idx,
                               gd_beta_idx,
                               tomo_alpha_idx, tomo_sigma_line_idx, tomo_ell_v_idx,
                               rm_sigma_ccf_idx, rm_beta_p_idx, f_light_idx,
                               a_Rs_idx, tomo_jit_idx, ld_u1_spec_idx, ld_u2_spec_idx,
                               tt_jitter, ccf_idx)

    # --- Noise model parameters ---------------------------------------
    for nm in config.noise_models
        nm_names = noise_param_names(nm, config.instruments; data=data)
        append!(names, nm_names)
    end
    # A :tomo-channel model scoped with `instruments` covers the residual maps
    # NAMED there. A name that is not a map's tag would leave its kernel read by
    # no map at all -- the map silently white -- so it is an error.
    if data !== nothing
        tomo_tags = Set(nt.tag for nt in data.tomo)
        for nm in config.noise_models
            (nm isa CovarianceNoise && noise_channel(nm) === :tomo) || continue
            bad = setdiff(noise_instruments(nm), tomo_tags)
            isempty(bad) || throw(ArgumentError(
                "$(nameof(typeof(nm)))(channel = :tomo) names residual maps " *
                "$(collect(bad)) that are not in the data (maps: " *
                "$(join(sort!(collect(tomo_tags)), ", ")))"))
        end
    end

    # Layout names must be globally unique. A duplicate silently collapses in
    # `name_to_idx` below (overwrite) and only surfaces much later as a NetCDF
    # `defVar` -42 ("name in use") when writing chains.nc — by then the whole
    # fit is lost. Fail here with an actionable message. Realistic source: two
    # noise models generating the same param (e.g. two ActivityJitter with the
    # same `indicator` on one instrument).
    if length(unique(names)) != length(names)
        seen = Set{String}(); dups = String[]
        for n in names
            (n in seen) ? push!(dups, n) : push!(seen, n)
        end
        throw(ArgumentError(
            "Duplicate parameter name(s) in the model layout: " *
            join(sort(unique(dups)), ", ") * ". Two noise models likely " *
            "generate the same parameter — e.g. two ActivityJitter models " *
            "with the same `indicator` on the same instrument. Give them " *
            "distinct indicators, scope them to different instruments, or " *
            "drop the duplicate."))
    end

    # --- Name → index map --------------------------------------------
    name_to_idx = Dict{String, Int}()
    for (i, n) in enumerate(names)
        name_to_idx[n] = i
    end
    n_total_ = length(names)

    # --- Validate priors cover the layout ----------------------------
    missing_priors = String[]
    for n in names
        haskey(config.priors, n) || push!(missing_priors, n)
    end
    if !isempty(missing_priors)
        throw(ArgumentError(
            "Missing priors for parameters: " * join(missing_priors, ", ")))
    end

    extra_priors = String[]
    for k in keys(config.priors)
        haskey(name_to_idx, k) || push!(extra_priors, k)
    end
    if !isempty(extra_priors)
        # A prior on another time anchor's slot is not a typo: say which anchor
        # this model samples, now that the default is not the one it names.
        anchors = filter(k -> occursin(r"^(Mo|Tp|Tc|phic)_k\d+$", k), extra_priors)
        hint = isempty(anchors) ? "" :
            ". " * join(anchors, ", ") * " belong" * (length(anchors) == 1 ? "s" : "") *
            " to another time anchor: this model samples time = " *
            ":$(config.parametrization.time). Set the parametrization's `time` to " *
            "the anchor the priors name, or give the prior to " *
            "$(config.parametrization.time)_k<n>"
        throw(ArgumentError(
            "Unknown parameter names in priors dict (typos?): " *
            join(extra_priors, ", ") * hint))
    end

    # --- Physical validation for each prior --------------------------
    for (name, ps) in config.priors
        validate_physical(name, ps)
    end

    # --- Frozen / unfrozen partition + parallel priors vector --------
    unfrozen_idx    = Int[]
    unfrozen_names  = String[]
    unfrozen_priors = PriorSpec[]
    frozen_idx      = Int[]
    frozen_values   = Float64[]

    # Angles are sampled on their circles (src/circular.jl); `config.priors`
    # keeps every prior as the user wrote it.
    #   * Polar angles -- the orbital inclinations `planet_inc` reads and the
    #     stellar inclination `system_i_star` reads, both through
    #     `fold_inclination` -- under a prior on the whole of [0, π] are lifted
    #     to their circle (`polar_lift`): 0 and π are poles, not walls.
    #   * Full-circle angles the likelihood reads periodically (`periodic_angle`)
    #     under a prior covering a period or more are pushed forward onto one
    #     period (`circular_lift`), a chart whose seam the samplers move.
    # A prior on a narrower range keeps its walls: those are the user's.
    polar = _polar_angle_slots(planet_blocks, systemic)

    # The prior each slot is sampled under, as the layout uses it.
    _layout_prior(i, name, ps) = i in polar ? polar_lift(ps) :
                                 periodic_angle(name, config) ? circular_lift(ps) : ps

    derived = Set(dslots.derived)
    for (i, name) in enumerate(names)
        # A coordinate the reparametrization derives is neither sampled nor
        # held: the accessors compute it from the sampled slots.
        i in derived && continue
        ps = config.priors[name]
        if is_fixed(ps)
            push!(frozen_idx, i)
            push!(frozen_values, fixed_value(ps))
        else
            push!(unfrozen_idx, i)
            push!(unfrozen_names, name)
            push!(unfrozen_priors, _layout_prior(i, name, ps))
        end
    end

    # Build type-stable packed priors for Enzyme-compatible evaluation.
    packed = pack_priors(unfrozen_priors)

    # The derived coordinates keep the prior the model states on them, as the
    # layout would sample them under it: that is the prior carried through.
    density = _density_plan(dslots, PriorSpec[_layout_prior(i, names[i], config.priors[names[i]])
                                              for i in dslots.derived])

    return ParamsLayout(
        names, name_to_idx, n_total_, n_p_idx,
        unfrozen_idx, unfrozen_names, unfrozen_priors,
        frozen_idx, frozen_values,
        planet_blocks, systemic, packed, [0.0, 0.0, 1.0], density,
    )
end

"""
    _orbital_inclination_slots(planet_blocks) -> Set{Int}

Theta slots holding a sampled orbital inclination `inc_k<N>`: the `inc` of an
`RVASBlock` or of an astrometric `SB2Block`, the slots `planet_inc` reads (and
folds). An `RVPMASBlock` derives i from the impact parameter and has none; the
stellar inclination `i_star` is not a planet slot.
"""
_orbital_inclination_slots(planet_blocks) =
    Set{Int}(b.inc for b in planet_blocks
             if (b isa RVASBlock || b isa SB2Block) && b.inc > 0)

"""
    _polar_angle_slots(planet_blocks, systemic) -> Set{Int}

Theta slots of the polar angles read through `fold_inclination`: the orbital
inclinations (`_orbital_inclination_slots`) and the stellar inclination
`i_star`, read by `system_i_star` (gravity darkening; the only reader).
"""
function _polar_angle_slots(planet_blocks, systemic)
    s = _orbital_inclination_slots(planet_blocks)
    systemic.i_star > 0 && push!(s, systemic.i_star)
    return s
end

# Public Params constructor is in params_constructor.jl (loaded after
# data.jl and default_priors.jl to resolve dependencies).

# ---------------------------------------------------------------------
# Introspection helpers — all delegate to the layout
# ---------------------------------------------------------------------

"""
    n_total(params) -> Int

Total number of parameter slots (frozen + unfrozen).
"""
n_total(params::Params) = params.layout.n_total

"""
    n_unfrozen(params) -> Int

Number of parameters actively sampled.
"""
n_unfrozen(params::Params) = length(params.layout.unfrozen_idx)

"""
    n_frozen(params) -> Int

Number of parameters held fixed.
"""
n_frozen(params::Params) = length(params.layout.frozen_idx)

"""
    param_index(params, name) -> Int

Slot index of a named parameter. Throws `KeyError` if unknown.
"""
param_index(params::Params, name::AbstractString) =
    params.layout.name_to_idx[name]
