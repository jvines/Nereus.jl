# Data models

Nereus organises all observations through a single immutable struct
`Data` that holds the RV channel, the photometric channel, activity
indicator time series, and (optionally) one or more astrometry
products. Every sampler, likelihood, and plotting function reads from a
`Data` value.

There are two ways to build a `Data`:

1. **Julia API** — call the `Data(; ...)` keyword constructor and the
   astrometry sub-constructors directly. Covered below.
2. **`run_job` JSON/Dict config** — pass a `data` block to
   `Nereus.run_job`; the runner's `_build_data` translates it into a
   `Data` for you. This is the production path (exoautomata, Docker,
   `juliacall`). The block schema is documented in
   [The `data` config block](#The-data-config-block) and the canonical
   reference is [`docs/JOB_CONFIG.md`](../JOB_CONFIG.md) /
   `src/runner.jl`.

Both paths produce the *same* `Data` struct, so the field semantics
below apply regardless of how you constructed it.

## The `Data` struct

```julia
Data(;
    t_rv = Float64[], rv = Float64[], rv_err = Float64[], rv_inst = nothing,
    t_ref = nothing,
    indicators = nothing, indicator_errs = nothing,
    t_phot = Float64[], flux = Float64[], flux_err = Float64[],
    phot_inst = nothing, exposure_times = Float64[],
    relastrom = nothing, hgca = nothing, iad = nothing,
    gost = nothing, g23h = nothing, gaia_dr3 = nothing,
    hip_scans = nothing, transit_times = TransitTimeSet[],
)
```

At least one observation channel must be non-empty (RV *or*
photometry *or* astrometry *or* transit times), otherwise the constructor throws
`ArgumentError`. It validates lengths, positivity of every error bar,
1-based `rv_inst`/`phot_inst` indices, and indicator/indicator-error
length consistency.

| Field | Type | Meaning |
|---|---|---|
| `t_rv`, `rv`, `rv_err` | `Vector{Float64}` | Time, value, uncertainty per RV observation. Units are the user's choice but must match the RV-prior scales (typically days / m·s⁻¹). |
| `rv_inst` | `Vector{Int}` | 1-based instrument index per RV point. Must match the ordering in `InstrumentConfig.rv`. Defaults to all-ones (single-instrument). |
| `rv_comp` | `Vector{Int}` | Stellar **component** each RV point measures, for **SB2 double-lined** fits: `1` = primary (A), `2` = secondary (B). Orthogonal to `rv_inst` (γ/σ/activity stay per-spectrograph; the barycentric γ is shared across A and B). Defaults to all-ones (the normal single-star case). Used only by the `BINARY`/`BINARY_RV` modes. |
| `t_ref` | `Float64` | Reference epoch for the `M₀`/`Tp` time anchors. Defaults to `median(t_rv)`; falls back to `median(t_phot)`, then to the median of the measured transit times, then to an astrometry epoch (IAD → GOST → relAST → HGCA midpoint → G23H DR2 epoch → Gaia DR3 `t_ref`) when RVs and photometry are absent. |
| `indicators` | `Dict{String, Vector{Float64}}` | Activity indicator time series (BIS, CCF FWHM, S-index, Hα, log R′<sub>HK</sub>, CRX, …), one entry per indicator name. Each length must match `rv`. Consumed by `ActivityDecorrelation` and `ActivityGP`. |
| `indicator_errs` | `Dict{String, Vector{Float64}}` | Per-indicator 1σ uncertainty. Only present for indicators where errors were supplied (entry key must have a matching `indicators` entry). **Required by `ActivityGP`** and any Rajpaul-style multivariate-GP indicator likelihood; ignored by `ActivityDecorrelation`. Entries must be strictly positive. See [The indicator-error convention](#The-indicator-error-convention). |
| `indicator_derivs` | `Dict{String, Vector{Float64}}` | Per-instrument finite-difference time derivatives of each indicator. **Auto-computed** by the constructor (NaN-safe central differences, one-sided at endpoints, per instrument). Used by `ActivityDecorrelation(derivative=true, derivative_method=:finite_diff)`; the default `:gp` uses the analytic derivative of the indicator's GP smooth instead (FF′ term, [Aigrain+ 2012](https://ui.adsabs.harvard.edu/abs/2012MNRAS.419.3147A/abstract)). Not a constructor argument. |
| `t_phot`, `flux`, `flux_err` | `Vector{Float64}` | Photometry analogue of the RV channel. `flux` is normalised to ~1.0 out of transit. |
| `phot_inst` | `Vector{Int}` | 1-based photometric instrument/sector index. Defaults to all-ones. |
| `exposure_times` | `Vector{Float64}` | Per-cadence exposure time **in days** (same units as `t_phot`). Empty ⇒ instantaneous model evaluation (no finite-exposure supersampling). When present, length must match `t_phot`. |
| `relastrom` | `Union{Nothing, RelAstromData}` | Relative astrometry (RA/Dec offsets per epoch) — direct-imaging companions. |
| `hgca` | `Union{Nothing, HGCAData}` | Hipparcos–Gaia Catalogue of Accelerations row (Brandt 2018, 2021). Auto-stage with `fetch_hgca(hip_id)`. The **validated** Hipparcos–Gaia path (recovers the orvara orbit on HD 159062). |
| `iad` | `Union{Nothing, IADData}` | Along-scan Intermediate Astrometric Data. Auto-stage Hipparcos with `fetch_hip_iad(hip_id)`; **Gaia DR4 epoch astrometry** loads into the *same* channel via `read_gaia_epoch_votable` / `fetch_gaia_dr4_prerelease`, or fetched at run time from the ESA archive with `fetch_gaia_dr4_epoch` (`data.gaia_dr4` in a job; [Gaia DR4 epoch data](gaia_dr4.md)) (see below). Constrains the epoch abscissae; the Hip+Gaia IAD joint additionally needs `gaia_dr3` (implemented, not yet validated). |
| `gost` | `Union{Nothing, GOSTData}` | Gaia scanning law from the GOST tool (predicted scan epochs + angles). **Without it**, an `hgca`/`g23h` Gaia epoch is averaged over a stratified-jittered nominal scan grid (one deterministic epoch per 5 d bin; a strictly uniform grid aliases periods near 5/n d into a spurious proper motion) across the release's observing window (DR3 2014-07-25 to 2017-05-28; DR2 to 2016-05-23) rather than the instantaneous reflex, and `Data` logs an `@info`; GOST gives the exact scan law. Auto-stage with `fetch_gost(ra, dec)`. **Auxiliary, not a standalone measurement** — GOST only window-averages (Mode B) the Gaia epoch(s) of a paired `hgca`/`gaia_dr3`/`g23h` (a five-parameter fit through the transits inside the release window); supplied alone (or only with `iad`) it is inert and the constructor warns. |
| `g23h` | `Union{Nothing, G23HData}` | G23H five-PM Gaia DR2/DR3 + Hipparcos joint product (Thompson+ 2026, arXiv:2602.00235). |
| `gaia_dr3` | `Union{Nothing, GaiaDR3Data}` | Gaia DR3 5-parameter astrometric solution. |
| `transit_times` | `Vector{TransitTimeSet}` | Measured mid-transit times, one `TransitTimeSet` per planet (`planet`, integer `epoch` labels, `tc` in BJD_TDB, `tc_err` 1σ days, `source`, a `use` mask, `exclude_sources`, an optional reference ephemeris kept for provenance, and `jitter`). An independent Gaussian term per planet against the model's own transit times (`transit_times_log_likelihood`); the planet's mode must contain `PM`. See the `transit_times` subsection of [The `data` config block](#The-data-config-block) below. |
| `hip_scans` | `Union{Nothing, IADData}` | The Hipparcos scan geometry (epochs, scan angles, parallax factors, abscissa errors) the HGCA / G23H **Hipparcos epoch** is fitted through, as the catalogue measured it. Resolved by the constructor: `iad` when it holds at least five scans inside `HIPPARCOS_WINDOW` (a fit with Hipparcos IAD uses the very same scans), else the `hip_scans` keyword (e.g. `fetch_hip_iad(hip_id)`), else `nothing`, with a warning that the Hipparcos epoch is then modelled as the instantaneous reflex. An `iad` and a `hip_scans` with different Hipparcos scans are refused. Never enters the likelihood on its own. `run_job` and the `fit_*` entry points fetch it by the catalogue row's `hip_id` (see `data.hip_scans` below). |

Helper accessors:
- `n_rv(data)`, `n_phot(data)`, `n_transit_times(data)` (points in the
  likelihood), `transit_time_set(data, k)` (defined on `Data`); `n_relast`,
  `n_iad`, `n_gost`, `n_g23h` are defined on the respective astrometry
  structs.
- `has_astrometry(data)` — true if any of the six astrometry payloads
  is non-`nothing`.

!!! note "Thin container by design"
    `Data` carries no loaders, detrenders, or reducers (spec decision
    D5). A Python sidecar in the ecosystem handles data discovery, BJD
    conversion, detrending, outlier rejection, and instrument-specific
    systematics, then hands Nereus plain numeric arrays with integer
    instrument indices. The convenience loaders in this package
    (`load_*`, `fetch_*`) are thin parsers around already-published
    text/FITS/CSV products, not pipeline stages.

## Time base: full BJD_TDB

Nereus has one time format: full BJD_TDB. Every time that enters a fit is
full BJD_TDB or is converted to it on read, and every output (chains, derived
Tp and transit times, tables, plots) is in it. One periastron time serves every
channel; there are no per-channel offsets.

- **Astrometric products** (`IADData`, `GOSTData`, `HGCAData`, `G23HData`,
  `RelAstromData`, `GaiaDR3Data`) are built in MJD, as published; `Data`
  stores them on full BJD (MJD + 2400000.5). Gaia times (epoch astrometry,
  GOST, epoch RVs) also go TCB -> TDB (`tcb_to_tdb`, IAU 2006 B3).
- **RVs, photometry, transit times, CCF epochs, RM nights, tomography** must be
  full BJD_TDB, or declare their unit with `time_format`:
  `bjd`/`bjd_tdb`, `mjd` (+2400000.5), `rjd` (+2400000), `btjd` (TESS,
  +2457000), `bkjd` (Kepler/K2, +2454833), `hjd_utc`/`hjd_tdb`. A
  `source`/`instrument` of TESS, Kepler or K2 reads reduced values as that
  mission's time. `load_lightcurve_fits` reads the base from the FITS header
  (`TIMEREF`, `TIMESYS`, `BJDREFI + BJDREFF`; `TIMEREF = HELIOCEN` is HJD).
- **HJD** (e.g. NGTS) is converted to BJD_TDB with `hjd_to_bjd`: the
  heliocentric correction is undone, the barycentric one applied, and UTC goes
  to TDB through AstroTime's leap-second table. It needs the target position:
  the job's `star` block `ra`/`dec` (degrees), or `build_target(ra =, dec =)`.
  It agrees with astropy to well below 0.1 s.
- **Time priors** (`Tp_k`, `Tc_k`) and `t_ref_c` are full BJD_TDB; in a job
  config a prior may carry `"time_format"` and its location arguments are
  converted on read.
- A time whose base cannot be told (undeclared values below 2e6) is refused
  with an `ArgumentError`, never guessed: MJD and RJD differ by half a day and
  BTJD and BKJD overlap. `Data` refuses channels on different bases.

## RV format

Single-instrument fit:

```julia
data = Data(; t_rv = bjd, rv = rv, rv_err = err)
```

Multi-instrument — pass an integer index per epoch:

```julia
inst_names = ["HARPS_PRE", "HARPS_POST", "FEROS"]
inst_map   = Dict(name => i for (i, name) in enumerate(inst_names))
rv_inst    = [inst_map[s] for s in inst_str_per_epoch]

data = Data(; t_rv = bjd, rv = rv, rv_err = err, rv_inst = rv_inst)
ic   = InstrumentConfig(rv = inst_names)
```

The integer-index convention scales linearly with the number of
instruments and avoids string comparisons in the likelihood hot path.

## Indicators

For activity decorrelation, attach indicator time series whose length
matches `rv`:

```julia
data = Data(;
    t_rv = bjd, rv = rv, rv_err = err, rv_inst = rv_inst,
    indicators = Dict(
        "bisector_span" => bis_per_epoch,
        "halpha"        => halpha_per_epoch,
    ),
)
```

The constructor auto-computes `indicator_derivs` (per-instrument
central differences with one-sided endpoints), so
`ActivityDecorrelation(indicators = ["bisector_span"], derivative = true)`
works out of the box. See [Noise models](noise_models.md).

### Indicators are normalised by default

```julia
Data(; ..., normalize_indicators = true)     # the default
```

Each indicator is **median-subtracted and divided by its RMS, per
instrument**, before the derivatives are built. This is the
[Vines et al. 2023](https://ui.adsabs.harvard.edu/abs/2023MNRAS.518.1935V/abstract)
Table 7 convention, and it is the default because it is what makes an
`ActivityDecorrelation` coefficient mean anything.

Two consequences worth knowing:

- **A decorrelation coefficient `C_<ind>_<inst>` is in m/s per RMS of the
  indicator**, not per raw unit. That is what makes coefficients comparable
  across indicators measured in different units, and across instruments whose
  pipelines scale an indicator differently.
- **The coefficient prior means the same thing for every indicator.** Without
  normalisation a prior wide enough for a BIS in m/s is absurd for a
  dimensionless S-index, and no single default can serve both.

Set `normalize_indicators = false` to keep raw units — in which case you must
set the coefficient priors yourself, per indicator, in the indicator's own
units.

### The indicator-error convention

`ActivityDecorrelation` only needs the indicator *values*. The
multivariate-GP activity model `ActivityGP` (a single latent GP `G(t)`
driving BIS/FWHM/logR′<sub>HK</sub>/Hα through channel couplings,
Rajpaul-style) treats the indicators as a **data block with its own
noise**, so it additionally requires a per-indicator 1σ error array.
Pass them via `indicator_errs`:

```julia
data = Data(;
    t_rv = bjd, rv = rv, rv_err = err, rv_inst = rv_inst,
    indicators = Dict(
        "bis"  => bis,
        "fwhm" => fwhm,
    ),
    indicator_errs = Dict(
        "bis"  => bis_err,
        "fwhm" => fwhm_err,
    ),
)
```

Rules enforced by the constructor (`src/data.jl`):
- Every key in `indicator_errs` must have a matching key in
  `indicators` (a lone `<name>_err` with no `<name>` value is an error).
- Each error array length must equal `n_rv`.
- Every error entry must be strictly positive.

If you only supply errors for *some* indicators, that's fine — the
`indicator_errs` dict simply omits the ones you left out. `ActivityGP`
will only run over the channels for which both values **and** errors are
present.

## Photometry format

```julia
data = Data(;
    # ... RV fields ...
    t_phot         = times,
    flux           = normalized_flux,
    flux_err       = flux_uncertainty,
    phot_inst      = ones(Int, length(times)),  # 1 instrument
    exposure_times = fill(120/86_400, length(times)),  # 120 s, in days (optional)
)
```

Multi-sector / multi-instrument photometry uses the same integer-index
convention. Each photometric instrument can have its own
limb-darkening parameters (`q1`, `q2`), jitter (`jitter_<INST>`), and
offset (`offset_<INST>`) — auto-generated by [Priors](priors.md).

`exposure_times` (in **days**) enable finite-exposure supersampling of
the transit model: a cadence longer than 3 min is integrated over its
exposure with about one sub-sample per minute (at most 30); one of 3 min
or less is evaluated at its mid-time. Leave them empty to evaluate the
model instantaneously at each cadence.

Photometry must be normalised to ~1.0 (out-of-transit baseline);
Nereus's transit model expects `flux ≈ 1` between transits.

For long, multi-sector LCs that need detrending before fitting, see
[Preprocessing](preprocessing.md).

## Rossiter–McLaughlin (RV + transit)

When a planet's mode includes an RM source (see the modes below),
Nereus adds the Rossiter–McLaughlin RV anomaly to the orbit-only RV
prediction. The model is the leading-order Hirano+ 2011 analytic form
(`RVPM_RM`/`RVPMAS_RM`) or the disk-integrated Reloaded form (Cegla+
2016, `RVPM_RM_R`/`RVPMAS_RM_R`); see `src/rm.jl`.

The RM term lives in the **RV channel** — there is no separate dataset
to attach. You enable it through the planet mode and two extra
parameters:

- **Planet modes** (`model.planet_modes`): `RVPM_RM`, `RVPMAS_RM`,
  `RVPM_RM_R`, `RVPMAS_RM_R`. All require a PM (transit) source by
  construction.
- **`v_sin_i_star`** — system-level stellar projected rotation
  V·sin(i⋆) in **m/s**. One per fit; added automatically when any
  planet has an RM mode. Default prior `LogUniform(500, 100000)` m/s
  (`src/default_priors.jl`).
- **`lambda_k<k>`** — sky-projected stellar obliquity λ for planet `k`
  in **radians**. One per RM-enabled planet. Default prior
  `Uniform(-π, π)`.

The RM contribution is now folded into `rv_predictions`
(`src/likelihood.jl`), so the posterior-predictive checks, residuals,
and every RV plot are RM-consistent. The dedicated diagnostic is the
`rm_anomaly` plot (`plot_rm`).

## Astrometry

Nereus supports six astrometric data products. Construct each with its
own keyword constructor and pass it into `Data(; ...)`. See
[Worked examples](examples.md) for end-to-end recipes. All angles are
in radians, separations/offsets in mas, PMs in mas/yr, epochs in **MJD** as
published; `Data` puts them on full BJD_TDB (see Time base above).

### `RelAstromData` — Direct-imaging companions

Tangent-plane offsets `(ΔRA·cos δ, Δδ)` of the companion relative to
the host, in mas. Each epoch binds to a planet index `k`.

```julia
relast = RelAstromData(;
    t          = epochs_mjd,    # MJD
    ra_off     = ra_offsets,    # ΔRA·cosδ (mas)
    dec_off    = dec_offsets,   # Δδ (mas)
    ra_err     = ra_errs,       # 1σ (mas)
    dec_err    = dec_errs,      # 1σ (mas)
    corr       = nothing,       # per-epoch RA–Dec correlation ∈ [-1,1]; default 0
    planet_idx = nothing,       # 1-based planet index per epoch; default all-ones
)
data = Data(; relastrom = relast)
```

### `HGCAData` — Hipparcos–Gaia accelerations

A single Brandt HGCA row: three calibrated proper-motion vectors at the
Hipparcos (~1991.25), Hipparcos→Gaia long-baseline, and Gaia (~2016.0)
epochs, each with a 2×2 within-epoch RA–Dec covariance.

```julia
hgca = HGCAData(;
    epochs          = mjd_epochs((1991.25, 2004.6, 2016.0)),  # decimal-year → MJD
    pmra            = (pmra_hip, pmra_hg, pmra_gaia),         # mas/yr
    pmdec           = (pmdec_hip, pmdec_hg, pmdec_gaia),      # mas/yr
    sigma_pmra      = (σ_hip, σ_hg, σ_gaia),                  # mas/yr
    sigma_pmdec     = (σ_hip, σ_hg, σ_gaia),                  # mas/yr
    corr_pmra_pmdec = (ρ_hip, ρ_hg, ρ_gaia),                 # within-epoch ρ ∈ (-1,1); default 0
    plx             = parallax_mas,
    plx_err         = parallax_err_mas,
    hip_id          = 27321,
)
data = Data(; hgca = hgca)
```

Loader for the HGCA FITS catalogue:

```julia
hgca = load_hgca_row("HGCA_vEDR3.fits", 27321)   # (fits_path, hip_id)
```

The loader carries the catalogue's **per-coordinate central epochs**
(`epoch_ra_hip`, `epoch_dec_hip`, `epoch_ra_gaia`, `epoch_dec_gaia`) as
`epochs_ra` / `epochs_dec` (Hipparcos, HG midpoint, Gaia; MJD). They differ
between coordinates by up to 1.2 yr at Hipparcos and 1.3 yr at Gaia, and each
coordinate's position is modelled at its own epoch. Built by hand, both default
to `epochs`.

!!! note "Each HGCA quantity is modelled as the catalogue measured it"
    - **Hipparcos PM**: a weighted five-parameter fit (scan angles, parallax
      factors, 1/σ² from the abscissa errors) through the Hipparcos scans
      inside `HIPPARCOS_WINDOW`, the reduction Brandt 2021 / orvara apply.
      The scans are `data.hip_scans` (see `Data`); the 2007 reduction stands
      in for the catalogue's 60/40 blend of the 1997 and 2007 ones.
    - **Gaia PM**: the same fit through the GOST transits inside
      `GAIA_DR3_WINDOW`.
    - **Hipparcos–Gaia PM**: the scaled positional difference
      `(pos_Gaia − pos_Hip)/(t_Gaia − t_Hip)` per coordinate, each position
      from its mission's fit at that coordinate's central epoch (Brandt 2021
      Eq. 1): the **mean** reflex velocity over the ~25 yr baseline, so the
      inferred mass is right even when the period is comparable to the
      baseline (e.g. HD 4747 B, P≈33 yr — validated against orvara).

    Without scan geometry (`data.hip_scans === nothing`, with a warning) the
    Hipparcos epoch falls back to the instantaneous reflex at the Hipparcos
    epochs. Without GOST the Gaia epoch is instead averaged over a uniform
    nominal scan grid across the release's window (5 d bins; see `gost`). For
    a period of a few years the instantaneous fallback is wrong by far more than the
    catalogue errors.

### `IADData` — Hipparcos along-scan

Per-transit along-scan abscissa residuals + scan angles. Each
measurement constrains the orbit's projection onto its own scan
direction; the variety of scan angles ψ across the mission supplies the
2-D information.

```julia
iad = IADData(;
    t               = transit_epochs_mjd,
    abscissa        = along_scan_residual_mas,
    abscissa_err    = along_scan_err_mas,       # 1σ, > 0
    psi             = scan_angle_rad,           # along-scan direction angle
    parallax_factor = nothing,                  # optional; default zeros
    pm_factor       = nothing,                  # optional; default zeros
)
data = Data(; iad = iad)
```

**Auto-fetch** the van Leeuwen 2007 IAD for a HIP source — downloads
the 350 MB ESA bundle once, then caches per-source (instant on repeat).
The bundle is fetched from an unmodified copy attached to the Nereus GitHub
release `data-hipparcos2-iad` first and from ESA second (ESA's server neither
resumes nor reliably finishes the transfer); either copy is accepted only if
its SHA-256 matches:

```julia
iad = fetch_hip_iad(27321; verbose = false)
```

Cache layout (`$NEREUS_DATA_CACHE` or `~/.nereus/`):
`IAD/ResRec_JavaTool_2014.zip` (full bundle) and the extracted
`IAD/ResRec_JavaTool_2014/H273/H027321.d`. Pass
`force_redownload = true` to refresh. The `_parse_van_leeuwen_iad`
parser drops scans flagged rejected (`SRES < 0`) and sets
`psi = atan2(CPSI, SPSI)`. It keeps every source's catalogue solution
(header line 11) as its reference. For a 7- or 9-parameter solution, whose
residuals are against the full solution, it adds the catalogue
acceleration (and jerk) back along scan. Every source's abscissae are then
O−C against its five-parameter sky path, and an orbit fit sees the
curvature the catalogue found.

There is also a `load_hip_iad(path; ...)` loader for the 6-column
synthetic IAD format (distinct from the bundle's `IORB EPOCH PARF CPSI
SPSI RES SRES` layout).

### Gaia DR4 epoch astrometry → `IADData`

Gaia DR4 (release 2 Dec 2026) publishes per-CCD **along-scan (AL) epoch
astrometry**: for each field-of-view transit, the AL centroid position
`centroid_pos_al` (mas) of the source relative to a reference point,
together with the scan position angle and the AL parallax factor. The AL
abscissa model is *identical* in structure to the Hipparcos IAD model that
`IADData` + `iad_log_likelihood` already implement (design vector
`(sinψ, cosψ, plx_factor, sinψ·Δt, cosψ·Δt)`, with the five astrometric
parameters marginalised analytically). So a DR4 source drops straight into
the existing likelihood — **no new likelihood code**; the only new piece is
a reader.

```julia
# Fetch + read the June-2026 pre-release bundle (12 illustrative sources,
# incl. the orbital systems HD 114762, Gaia-4, Gaia BH3):
path = fetch_gaia_dr4_prerelease()             # cached VOTable path
sources = read_gaia_epoch_votable(path)        # Dict{Int64, GaiaEpochSource}
src = read_gaia_epoch_votable(path, 3937211745905473024)   # one source (HD 114762)

# GaiaEpochSource fields: source_id, ra0, dec0, g_mag, iad::IADData
data = Data(; iad = src.iad)                   # → the standard IAD path
```

`read_gaia_epoch_votable` reads the VOTable column by column from its own
FIELD declarations (TABLEDATA, BINARY or BINARY2; the pre-release's
variable-length per-CCD arrays and the DR4 data model's fixed `[10]` arrays
alike), from a path or the bytes of a product; it keeps the
`used_by_agis_al == true` abscissae, converts times to MJD on TDB (TCB -> TDB,
barycentric-corrected; full BJD_TDB in `Data`) and Δt to Julian years relative to the DR4 reference
epoch J2017.5, and returns an `IADData` with `psi = deg2rad(scan_pos_angle)`,
`parallax_factor = parallax_factor_al`, `pm_factor = Δt[yr]`. Validated to
sub-mas against ESA's `gaiasupdate` reference across all 12 pre-release
sources, and via orbit recovery (Gaia-4 b from epoch astrometry alone; the
HD 114762 b sin *i* break from joint RV + DR4 astrometry). For an *orbital*
source the AGIS `agis_source_excess_noise` reflects the unmodelled orbit
itself (it is the signal, not measurement noise) and is deliberately **not**
folded into `abscissa_err`.

#### Hipparcos–Gaia proper-motion frame offset

Joint Hipparcos IAD + Gaia DR4 fits share physical proper motion and parallax,
with separate position origins. A relative frame spin can mimic an orbital
proper-motion change. The **opt-in** `hip_frame_offset` adds a two-component
Gaussian nuisance only to explicitly tagged Hipparcos rows (`hip_id > 0`),
when DR4 rows are present. It is analytically integrated, including the prior
normalization and covariance; it adds no sampled coordinates. Absent or `false`
uses the original likelihood arithmetic and parameter layout, preserving chains
bit for bit. Generic IAD is never identified as Hipparcos by name or epoch.

```julia
data = Data(; iad=merge_iad(hip, gaia.iad), hip_frame_offset=true)
# true: zero mean, diagonal covariance 0.25^2 I (mas/yr)^2.
# Explicit per-star prior, with covariance in (mas/yr)^2:
data = Data(; iad=merge_iad(hip, gaia.iad), hip_frame_offset=(
    mean_pmra=0.1, mean_pmdec=-0.2, cov=[0.04 0.01; 0.01 0.09]))
# Global model: target coordinates in ICRS degrees are required.
data = Data(; iad=merge_iad(hip, gaia.iad), ra_deg=325.493, dec_deg=-17.222,
    hip_frame_offset=(model=(epsilon0=[0.,0.,0.], omega=[0.1,0.2,-0.1],
                            sigma=[0.25,0.25]),))
```

The supplied mean is **raw Hipparcos minus DR4**, ordered `(Δμα*, Δμδ)` in
mas/yr. The along-scan Hipparcos model receives
`pm_factor * (sinpsi * Δμα* + cospsi * Δμδ)`; DR4 receives zero. Thus a
positive injected Hipparcos slope requires a positive nuisance mean. To
correct measured Hipparcos PMs into the DR4 frame, subtract this mean.

For right-handed equatorial axes (X at α=δ=0, Y at α=90°,δ=0, Z north),
`r=(cosδ cosα, cosδ sinα, sinδ)`, `eα=(-sinα,cosα,0)` and
`eδ=(-sinδ cosα,-sinδ sinα,cosδ)`. The input spin defines the **active**
field `Δμ=ω×r`, projected as

```math
\begin{pmatrix}\Delta\mu_{\alpha *}\\\Delta\mu_\delta\end{pmatrix}
= B\omega,\qquad
B=\begin{pmatrix}
-\sin\delta\cos\alpha & -\sin\delta\sin\alpha & \cos\delta\\
\sin\alpha & -\cos\alpha & 0
\end{pmatrix}.
```

For example, positive ωZ produces positive `Δμα*=ωZ cosδ`. Published
passive frame rotations or correction-to-add vectors must be converted to
this explicitly defined raw-minus-DR4 sign. See the frame-rotator discussion
in [Lindegren et al. (2018), §5.1](https://doi.org/10.1051/0004-6361/201832727)
and the bright-frame discussion in
[Lindegren et al. (2021), §4.5](https://doi.org/10.1051/0004-6361/202039709).
`epsilon0` (three mas components, default zero) describes the constant
orientation at a reference epoch: positions would receive `epsilon0×r`.
It contributes **no PM for a pure spin**. This likelihood has independent
position origins, which absorb it; it is validated but not applied. No
reference epoch or orientation covariance is needed by this PM-only model.

`true` (or an empty object) uses the Hipparcos–ICRS spin tolerance,
0.25 mas/yr per local axis. It is a tolerance prior, not a measured DR4
calibration. No HGCA/EDR3 correction is loaded or hard-coded. EDR3's bright
frame was anchored to Hipparcos (Lindegren et al. 2021); its calibrations
cannot be transported to the DR4/ICRF3 joint model. A future Hipparcos × DR4
research calibration can supply the per-star or coefficient inputs above.

##### Optional VSH field and coefficient covariance

`model.vsh.terms` is an ordered list, e.g.
`[{"kind":"t","l":2,"m":1,"re":0.02,"im":-0.01}]`.
Degrees `1 ≤ l ≤ 10` and orders `0 ≤ m ≤ l` are supported; absent terms
are zero. `kind` is `"t"` (toroidal) or `"s"` (spheroidal). For `m=0`
only `re` is used and `im` must be zero. All coefficients are mas/yr.
Degree-one toroidal terms already describe a spin: normally use `omega`
for those and start additional toroidal terms at degree two.

The complex convention is [Mignard & Klioner (2012), Eqs. (7)–(10), (30)](https://arxiv.org/abs/1207.0025):
`Y_lm=N_lm P_l^m(sinδ) exp(imα)`, with the Condon–Shortley phase included
in `P_l^m`, `N_lm=sqrt((2l+1)/(4π) * (l-m)!/(l+m)!)`. In local components,

```math
S_{lm}=\frac{(\partial_\alpha Y_{lm}/\cos\delta,\ \partial_\delta Y_{lm})}{\sqrt{l(l+1)}},\qquad
T_{lm}=\frac{(\partial_\delta Y_{lm},\ -\partial_\alpha Y_{lm}/\cos\delta)}{\sqrt{l(l+1)}}.
```

Each complex harmonic has unit integrated squared norm over solid angle.
The real field adds `c_l0 V_l0` for m=0 and
`2 Re(c_lm V_lm) = 2 re Re(V_lm) - 2 im Im(V_lm)` for m>0.
There is no extra √2 real-harmonic normalization. Pole values use analytic
limits in the tangent basis at the supplied RA.

`model.cov` is the coefficient covariance in this order: `omega[X,Y,Z]`,
then each listed term's `re`, followed by `im` if m>0, in input list order.
The spin slots remain present even when `omega` is omitted (zero). For a
spin alone this is 3×3. With design matrix `J=[B,VSH columns]`, the local
prior is `mean=J*c`, `cov=J*C_coeff*J'`, including cross-correlations.
The coefficient covariance may be positive semidefinite; its projection
must be positive definite. Alternatively `model.sigma` supplies a positive
scalar or `[sigma_pmra,sigma_pmdec]` directly in local mas/yr. Supply exactly
one of `cov` and `sigma`. `epsilon0` has no slots in the PM covariance.

#### Selecting the Hipparcos reduction

`fetch_hip_iad(hip; reduction="2007")` retains the existing default.
`reduction="1997"` fetches ESA's original per-star HTML record from
`https://hipparcos-tools.cosmos.esa.int/cgi-bin/HIPcatalogueSearch.pl?hipiId=<HIP>`
and caches the validated response in `IAD/ESA1997/H<HIP>.html`. The service
was machine-retrievable for HIP 107122 during validation, but availability
is external. `iad_1997_path="/path/H107122.html"` reads a local record
instead, without network or cache writes. This keyword also works with
`reduction="composite"`; job `data.iad` blocks and Julia catalogue specs
accept the same `iad_1997_path` key.

Accepted FAST/NDAC pairs are merged with IA10 covariance using
`w=C⁻¹1/(1'C⁻¹1)`, weighted residual/design derivatives and variance
`w'Cw` (ESA SP-1200 Vol. 3 Eq. 17.11). Rejected lowercase rows are discarded;
singletons are retained. A single effective angle/time is recovered from the
weighted derivatives (van Leeuwen & Evans 1998, Eqs. 11–12). FAST/NDAC
angles differ slightly, so that effective scan is an approximation. Only
5-parameter and stochastic (`5`/`X`) solutions are supported; other types
need absent DMSA terms and fail explicitly.

`reduction="composite"` uses **60% 1997 / 40% 2007** at IAD level:
`L_1997^0.6 × L_2007^0.4`, weighting the entire conditional log likelihood,
including its Gaussian normalization, before integrating shared parameters.
The reductions have separate position origins and jitter slots suffixed
`_1997`/`_2007`, shared physical PM/parallax, and a shared frame nuisance
when enabled. This is a fractional-likelihood approximation inspired by
HGCA's use of both reductions, not its arithmetic catalogue combination:
weighted precisions enter here, inter-reduction correlations are unavailable,
and no HGCA error floor or calibration is applied. Evidence belongs to this
fractional model. The requested 60/40 ordering is explicit and is not inferred
from an HGCA edition.

`fit_astrometry` / `fit_joint` accept `hip_reduction`, `hip_frame_offset`,
`ra_deg`, `dec_deg`; `build_target` uses its existing `ra`, `dec` coordinates.
Constructed IAD must already contain the chosen reduction.
[JOB_CONFIG.md](../JOB_CONFIG.md) documents the top-level `astrometry` block.

### `GOSTData` — Gaia scanning law

Predicted scan epochs and angles from the Gaia Observation Forecast
Tool. GOST is a *prediction* (no measurement); it forward-models the
orbit's projection onto each transit's scan direction.

```julia
gost = GOSTData(;
    t               = transit_epochs_mjd,
    psi             = scan_angle_rad,
    parallax_factor = nothing,   # optional; default zeros
    along_scan_pos  = nothing,   # optional; default zeros
)
data = Data(; gost = gost)
```

**Auto-fetch** by name (Simbad-resolved) or by ICRS coordinates —
replays the GOST JSP form and caches the per-query CSV under
`GOST/<query-hash>.csv`:

```julia
gost = fetch_gost("eps Eri"; verbose = false)             # by name
gost = fetch_gost(53.232665, -9.458250; verbose = false)  # by RA, Dec (deg)
```

`from`/`to` bound the prediction window and must lie inside GOST's
queryable interval (advances each Gaia release; the fetcher surfaces
the server's bounds on an out-of-range request). `force_refetch = true`
re-runs the query. There is also a `load_gost(path; ...)` loader for an
already-downloaded GOST CSV.

The plan can run past the data releases (the default fetch goes to 2025),
but each Gaia-epoch model fits only the transits inside its own release's
window: `GAIA_DR3_WINDOW` (2014-07-25 to 2017-05-28) for the HGCA Gaia epoch,
the G23H DR3 epoch and a Gaia DR3 five-parameter solution, `GAIA_DR2_WINDOW`
(to 2016-05-23) for the G23H DR2 epoch. Transits outside are ignored, and
`Data` refuses a plan with fewer than five inside the window a paired
product needs.

### Gaia DR3 parallax at runtime

The astrometric fits need no parallax
typed in: `fetch_gaia_parallax(source_id)` or `fetch_gaia_parallax("HIP 103836")`
returns `(source_id, plx, plx_err, release, name)` in mas (raw DR3 value, no
zero-point correction), cached under `gaia/`. In a job (or `fit_astrometry` /
`fit_joint`) set `star.gaia_id` (or `gaia_id=`) / `star.name` (`name=`) and the
value becomes the default `plx` prior.

### `G23HData` — Gaia DR2/DR3 + Hipparcos joint product

The Thompson+ 2026 G23H successor to HGCA EDR3: **five** PM
measurements (Hip, Hip→Gaia, DR2, DR3−DR2, DR3) with a full **10×10**
covariance (the DR2↔DR3 4×4 cross-block is populated because they share
transits).

```julia
g23h = G23HData(;
    epochs  = mjd_epochs((1991.25, 2004.6, 2015.5, 2015.75, 2016.0)),
    pmra    = (pmra_1, …, pmra_5),     # mas/yr
    pmdec   = (pmdec_1, …, pmdec_5),   # mas/yr
    cov     = cov10x10,                # symmetric pos-def, ordering
                                       # [pmra_1, pmdec_1, …, pmra_5, pmdec_5]
    plx     = parallax_mas,
    plx_err = parallax_err_mas,
    hip_id  = 18599,
    # the catalogue's central epochs per coordinate (MJD); default `epochs`
    epochs_ra  = mjd_epochs((ra_hip, ra_hg, ra_dr2, ra_dr32, ra_dr3)),
    epochs_dec = mjd_epochs((dec_hip, dec_hg, dec_dr2, dec_dr32, dec_dr3)),
)
data = Data(; g23h = g23h, gost = gost, hip_scans = fetch_hip_iad(18599))
```

What the likelihood models for each, per coordinate, following Thompson+ 2026
and Octofitter's G23H implementation:

| # | quantity | model |
|---|---|---|
| 1 | Hipparcos PM | five-parameter fit through the Hipparcos scans in `HIPPARCOS_WINDOW` (`data.hip_scans`) |
| 2 | Hip→Gaia | `(pos_DR3(t_dr3) − pos_Hip(t_hip)) / (t_dr3 − t_hip)` |
| 3 | DR2 PM | five-parameter fit through the GOST transits in `GAIA_DR2_WINDOW` |
| 4 | DR3 − DR2 | `(pos_DR3(t_dr3) − pos_DR2(t_dr2)) / (t_dr3 − t_dr2)` |
| 5 | DR3 PM | five-parameter fit through the GOST transits in `GAIA_DR3_WINDOW` |

Every position is the fit's at that coordinate's central epoch, and every
divisor the difference of those epochs (0.5 yr between the nominal J2016.0 and
J2015.5). Without `hip_scans` (warned) the Hipparcos fit falls back to the instantaneous
reflex at its epochs; without `gost` the Gaia fits use the nominal window average. #2 and #4 stay positional differences.

The caller assembles the 10×10 covariance (typically in the Python
sidecar reading the published catalog). UEVA, Hipparcos-IAD-jitter, and
Gaia-RV-variability terms of the full Thompson+ 2026 likelihood are not
in this Phase-1 type.

### `GaiaDR3Data` — DR3 5-parameter solution

```julia
g3 = GaiaDR3Data(;
    params = (α₀, δ₀, ϖ, μα*, μδ),   # offsets from catalog ref pos; (mas, mas, mas, mas/yr, mas/yr)
    cov    = cov5x5,                  # symmetric pos-def, ordered to match params
    t_ref  = jyear_to_mjd(2016.0),    # DR3 ref epoch (MJD 57388.0)
)
data = Data(; gaia_dr3 = g3)
```

`α₀`/`δ₀` are *offsets* from the catalog reference position (set to 0
for "PM + parallax only, no position-shift constraint"), which keeps
the joint refit well-conditioned. Pairs with `GOSTData` (the predicted
scan plan) and `IADData` to form the htof-equivalent joint
Hipparcos+Gaia likelihood. The `load_gaia_dr3` loader accepts either a
CSV path or a `(ra, dec, source_id)`-style spec.

### Epoch helpers

```julia
jyear_to_mjd(1991.25)                         # decimal Julian year → MJD
mjd_epochs((1991.25, 2004.6, 2016.0))         # tuple form (HGCA: 3, G23H: 5)
```

### orvara compatibility shims

```julia
rv_data     = load_orvara_rv("HIP27321.rv")
relast_data = load_orvara_relast("HIP27321.astro")
```

Parse orvara-format RV (`HIP000000.rv`) and relative-astrometry
(`HIP000000.astro`) text files.

## The `data` config block

When you drive Nereus through `Nereus.run_job(cfg)` (the production
entry point — see [`docs/JOB_CONFIG.md`]), the `cfg["data"]` block is
translated into a `Data` by `_build_data` (`src/runner.jl`). At least
one of `rv`, `transit_photometry`, `iad`, `gost`, `hgca`, `relastrom`,
`gaia_dr3`, `transit_times` must be present (`rm_nights` and `tomography`
for an obliquity fit).

### `rv` — inline values

```jsonc
"data": {
  "rv": {
    "values": {
      "bjd":        [...],
      "rv":         [...],
      "rv_err":     [...],
      "instrument": ["HARPS", "HARPS", "FEROS", ...],
      // --- optional activity indicators (any extra key) ---
      "bis":      [...],
      "bis_err":  [...],     // <name>_err → indicator error for "bis"
      "fwhm":     [...],
      "fwhm_err": [...]
    }
  }
}
```

`bjd`, `rv`, `rv_err`, `instrument` are required. **Any other key is an
activity indicator.** The runner splits them by the `<name>_err`
convention (`_split_indicator_errs`): a key ending in `_err` whose base
`<name>` is *also* present becomes that indicator's 1σ error; a lone
`<name>_err` (no matching `<name>`) is treated as an indicator value in
its own right. Instrument indices are derived from the sorted unique
instrument strings.

### `rv` — CSV

```jsonc
"data": {
  "rv": {
    "csv":            "/path/rv.csv",
    "time_col":       "bjd",          // default "bjd"
    "rv_col":         "rv",           // default "rv"
    "err_col":        "rv_err",       // default "rv_err"
    "inst_col":       "instrument",   // default "instrument"
    "indicator_cols": ["bis", "fwhm"] // default []  (these become indicators)
  }
}
```

For each `c` in `indicator_cols`, if the CSV also has a column
`"<c>_err"` it is loaded as that indicator's error (required by
`ActivityGP`); columns without a matching `_err` simply have no error.

### `transit_photometry` — list of light curves

```jsonc
"data": {
  "transit_photometry": [
    { "values": { "bjd": [...], "flux": [...], "flux_err": [...] },
      "instrument": "TESS_S39", "exposure_time": 120 },
    { "csv": "/path/lc.csv", "time_col": "bjd", "flux_col": "flux",
      "err_col": "flux_err", "instrument": "K2", "exposure_time": 1765 }
  ]
}
```

Each entry is one instrument/sector. `instrument` defaults to `"TESS"`;
`exposure_time` is in **seconds** (default `120` = TESS 2-min) and is
converted internally to per-cadence `exposure_times` in days. Instrument
indices are derived from the sorted unique instrument names across all
LCs.

### `iad` — auto-fetch or inline

```jsonc
"iad": { "hip_id": 27321 }            // auto-fetch via fetch_hip_iad
// OR
"iad": { "values": { "t": [...], "abscissa": [...], "abscissa_err": [...],
                     "psi": [...], "parallax_factor": [...], "pm_factor": [...] } }
```

### `gost` — auto-fetch or inline

```jsonc
"gost": { "ra_deg": 53.23, "dec_deg": -9.46,
          "from": "2014-07-26T00:00:00", "to": "2025-01-15T00:00:00" }
// OR
"gost": { "values": { "t": [...], "psi": [...], "parallax_factor": [...] } }
```

`from`/`to` default to the current GOST window.

### `hgca` — catalogue row or inline 3-epoch

```jsonc
"hgca": { "hip_id": 27321 }                                   // auto-fetch + cache HGCA_vEDR3.fits
// OR
"hgca": { "fits": "/path/HGCA_vEDR3.fits", "hip_id": 27321 }  // a local copy
// OR
"hgca": { "values": { "t": [e1,e2,e3], "pmra": [...], "pmdec": [...],
                      "cov_ep": [ [[...],[...]], ... ],  // three 2×2 matrices
                      "plx": ..., "plx_err": ..., "hip_id": 27321 } }
```

Inline `values` need exactly three epochs (Hipparcos, HG, Gaia). Optional
`epochs_ra` / `epochs_dec` (three each, MJD) give the catalogue's
per-coordinate central epochs; both default to `t`. The catalogue forms read
them from the row.

### `hip_scans` — Hipparcos scan geometry for the HGCA Hipparcos epoch

```jsonc
// absent (default): automatic — with an `hgca` block and no Hipparcos IAD in
// `iad`, fetch the Hipparcos scans by the row's hip_id (`fetch_hip_iad`,
// cached; a ~350 MB bundle on first use)
"hip_scans": false                         // none: instantaneous Hipparcos epoch, warned
"hip_scans": { "hip_id": 27321 }           // that star's scans
"hip_scans": { "values": { "t": [...], "psi": [...],
                           "parallax_factor": [...], "abscissa_err": [...] } }
```

With Hipparcos IAD in `iad` nothing is fetched: the HGCA Hipparcos epoch is
fitted through the IAD's own scans. A failed fetch stops the job and names
`hip_scans: false` as the way to proceed without the scans. The `fit_*`
entry points take the same forms as `hip_scans` (`fit_astrometry`) or a
channel's `"hip_scans"` key.

### `relastrom` — CSV or inline

```jsonc
"relastrom": { "csv": "/path/relast.csv" }
// OR
"relastrom": { "values": { "t": [...], "ra_off": [...], "dec_off": [...],
                           "ra_err": [...], "dec_err": [...],
                           "planet_idx": [...] } }  // planet_idx optional, default 1s
```

### `gaia_dr3`

```jsonc
"gaia_dr3": { "params": [α₀, δ₀, ϖ, μα*, μδ], "cov": [[...],...], "t_ref": 57388.0 }
```

All three keys are required.

### `transit_times` — measured mid-transit times

Published mid-transit times, a list of
per-planet blocks:

```jsonc
"transit_times": [
  { "planet": 1, "name": "WASP-12 b", "time_system": "BJD_TDB",
    "values": { "epoch": [0, 1, 870], "tc": [...], "tc_err": [...],
                "source": ["ETD:123", "EXOCLOCK:9", "TESS:S45"] },
    "reference_ephemeris": { "t0": 2457010.512, "period": 1.0914203, "epoch_zero": 0 } }
]
```

`time_system` must be `BJD_TDB`; the arrays must have one entry per transit;
`tc_err > 0`; the planet must exist and its mode contain `PM` (`PM_ONLY`,
`RVPM`, `PM_TTV`, `RVPM_TTV_NB`, …). The epochs are labels: the likelihood numbers
transits from the model's own transit time and never reads the reference
ephemeris. Transit times may be the only data. Optional keys: `values.use`,
`exclude_sources`, `jitter` (adds `sigma_tt_k<planet>`, days, LogUniform prior)
and `photometry_overlap` (`"drop"`, the default, leaves out a transit time whose
transit is in the fitted photometry; `"keep"`). A `*_TTV` planet (`PM_TTV`, …)
with transit times and neither `model.ttv_n_transits` nor `model.ttv_epochs`
gets one free offset per observed transit, on the transits of its transit times
(and of its photometry); `model.ttv_epochs` lists them by hand, counted from
the planet's first observed transit. The full reference, including the
`summary.json` blocks, is in `docs/JOB_CONFIG.md`.

From Julia:

```julia
tt = TransitTimeSet(; planet = 1, epoch = ep, tc = tc, tc_err = tc_err,
                    source = src)
data = Data(; transit_times = [tt])
params = Params(; max_kplanet = 1, planet_modes = [PM_ONLY], data = data,
                instruments = InstrumentConfig())
```

## External convenience loaders

For TESS and Vizier-published RVs, two convenience loaders bypass the
manual `readdlm` boilerplate:

```julia
# TESS LC CSV (bjd, flux, flux_err; NaN-stripped, normalised to 1) →
# NamedTuple (t, flux, flux_err). Optional `trim_window = (t_lo, t_hi)`.
lc = load_tess_lc("tess_lc.csv")
data = Data(; t_phot = lc.t, flux = lc.flux, flux_err = lc.flux_err)

# Vizier / paper-release RV CSV → NamedTuple
# (t, rv, rv_err, rv_inst, instruments). Default columns bjd,rv,rv_err,inst;
# override with `t_col`/`rv_col`/`err_col`/`inst_col` Symbol kwargs
# (pass `inst_col = nothing` for a single-instrument file).
r = load_vizier_rv("vizier_table.csv")
data = Data(; t_rv = r.t, rv = r.rv, rv_err = r.rv_err, rv_inst = r.rv_inst)
```

For pipeline-style multi-sector light-curve cleaning before fitting,
see [Preprocessing](preprocessing.md) — the production path passes raw
TESS data through `mask_transits` + `find_segments` + `detrend_gp` (or
`detrend_notch`) and lands in `save_lightcurve`'s normalised CSV
format, which the example RVPM scripts (`test/fit_HD18599_RVPM_*`) read
directly.
</content>
</invoke>
