# Plotting

Nereus's plotting layer is built on CairoMakie with a consistent
theme (`nereus_theme()`) across all figures. Every function returns
the `Figure` object (so you can tweak in REPL) AND saves to disk if
you pass an `output` directory (or, for some plotters, a `filename`).

PNG is always written; pass `save_pdf=true` for a publication-ready
PDF companion. Nereus is on version `0.9.0`.

## Driving plots from `run_job`

In a production pipeline you almost never call the plotters directly —
you list them in `cfg.output.plots` and let
[`Nereus.run_job`](../JOB_CONFIG.md) dispatch them. The plot surface is the
set of names in `_KNOWN_PLOTS` (`src/runner.jl`); anything else is a
schema error. Every plot is **data-aware**: each one silently no-ops
(returns `nothing`, nothing written) if the data/fit it needs is
absent, so you can list a superset and only the applicable figures get
produced.

```jsonc
"output": {
  "plots": [
    "rv_timeseries", "rv_components", "rv_phasefold", "rv_activity_corr",
    "pm_timeseries", "pm_phasefold", "transit_overlay",
    "rm_anomaly", "ttv_oc",
    "orbit_skyplane", "relastrom_timeseries", "relastrom_residuals",
    "hgca_pm_residuals", "g23h_residuals", "iad_residuals",
    "epoch_astrometry_orbit", "astrometry_model", "pm_anomaly",
    "rv_phasefold_astrom_sky",
    "activity_gp_latent", "activity_gp_decomposition",
    "corner", "trace", "histograms", "posteriors",
    "transdim_occupancy",
    "ladder_rates", "beta_ladder"
  ],
  "plot_kwargs": { "bf_cutoff": 10.0, "subtract_gp": true },
  "save_pdf": false
}
```

### The full `_KNOWN_PLOTS` surface

| name | needs | function | output (under `<out_dir>/plots/`) |
|------|-------|----------|-----------------------------------|
| `rv_timeseries`            | RV data                         | `plot_rv_timeseries`            | `models/rv_timeseries.png` |
| `rv_components`            | RV data                         | `plot_rv_components`            | `models/rv_components.png` |
| `rv_phasefold`             | RV data                         | `plot_rv_phasefold` (per planet)| `models/RV_phasefold_K*.png` |
| `pm_timeseries`            | photometry                      | `plot_pm_timeseries` (per inst) | `models/pm_timeseries_*.png` |
| `pm_phasefold`             | photometry                      | `plot_pm_phasefold` (per planet)| `models/Transit_phasefold_K*_*.png` |
| `transit_overlay`          | photometry                      | `plot_transit_overlay_fit`      | `models/transit_overlay_K*.png` |
| `rm_anomaly`               | a planet with an `*_RM` mode    | `plot_rm`                       | `models/rm_anomaly_K*.png` |
| `ttv_oc`                   | photometry                      | `plot_ttv_oc`                   | `models/ttv_oc.png` |
| `orbit_skyplane`           | `data.relastrom`                | `plot_orbit_skyplane` (per planet)| `models/orbit_skyplane_K*.png` |
| `relastrom_timeseries`     | `data.relastrom`                | `plot_relastrom_timeseries`     | `models/relastrom_timeseries_K*.png` |
| `relastrom_residuals`      | `data.relastrom`                | `plot_relastrom_residuals`      | `models/relastrom_residuals_K*.png` |
| `iad_residuals`            | `data.iad`                      | `plot_iad_residuals`            | `models/iad_residuals.png` |
| `epoch_astrometry_orbit`   | `data.iad`                      | `plot_epoch_astrometry_orbit` (per planet)| `models/epoch_astrometry_orbit_K*.png` |
| `astrometry_model`         | `data.iad`                      | `plot_astrometry_model` (per planet)| `models/astrometry_model_K*.png` (combined + one per panel) |
| `hgca_pm_residuals`        | `data.hgca`                     | `plot_pm_residuals` (per planet)| `models/hgca_pm_residuals_K*.png` |
| `g23h_residuals`           | `data.g23h`                     | `plot_g23h_residuals`           | `models/g23h_residuals.png` |
| `pm_anomaly`               | `data.gost`                     | `plot_pm_anomaly` (per planet)  | `models/pm_anomaly_K*.png` |
| `rv_phasefold_astrom_sky`  | RV **and** `data.iad`           | `plot_rv_phasefold_astrom_sky` (per planet)| `models/rv_phasefold_astrom_sky_K*.png` (+ `_<mission>` zoom) |
| `activity_gp_latent`       | an `ActivityGP` noise model     | `plot_activity_gp_latent`       | `activity_gp_latent.png` |
| `activity_gp_decomposition`| an `ActivityGP` noise model     | `plot_activity_gp_decomposition`| `activity_gp_decomposition.png` |
| `corner`                   | any chain                       | `plot_corners`                  | `corner_K*.png` (one per planet), `corner_noise.png` |
| `trace`                    | any chain                       | `plot_trace`                    | `traces/*.png` |
| `histograms`               | any chain                       | `plot_histograms`               | `histograms/*.png` |
| `posteriors`               | any chain                       | `plot_posteriors`               | `posteriors/*.png` |
| `posteriors_raw`           | `:lp` column                    | `plot_posteriors_raw`           | `posteriors/raw/*.png` |
| `posteriors_parameters`    | `:lp` column                    | `plot_posteriors_parameters`    | `posteriors/parameters/*.png` |
| `posteriors_histograms`    | any chain                       | `plot_posteriors_histograms`    | `posteriors/histograms/*.png` |
| `traces_grouped`           | any chain                       | `plot_traces_grouped`           | `traces/*.png` |
| `transdim_occupancy`       | `:n_planets` column (trans-dim) | `plot_transdim_occupancy`       | `transdim/occupancy.png` |
| `ladder_rates`             | a ladder history (`pt_emcee`, `transdim_pt_emcee`) | `plot_ladder_rates`  | `betas/rates.png` |
| `beta_ladder`              | a ladder history (`pt_emcee`, `transdim_pt_emcee`) | `plot_beta_ladder`   | `betas/beta_ladder.png` |
| `auto`                     | —                               | data-driven selection (below)   | (union of the above) |

!!! note "Empty `plots` makes nothing"
    If `output.plots` is omitted or empty, **no figures are produced**.
    There is no implicit auto-selection — list `"auto"` (or explicit
    names) to get plots.

### `plot_kwargs` and `save_pdf`

`output.plot_kwargs` is a single dict shared by *every* plotter, so any
keyword a plotter accepts is settable there (`bf_cutoff`,
`subtract_gp`, `n_draws`, `credmass`, `figsize`, `normal_point_gap`,
`robust_ylim`, …).
Each plotter receives only the keys it accepts: `n_draws` reaches
`orbit_skyplane` and is withheld from `iad_residuals`, which does not
take it. (It used to be splatted whole, and one key a plotter lacked made
that plotter throw and its figure vanish.) A key that no figure rendered
in the run accepts — misspelt, or meant for a plot that was not drawn —
is reported in one warning after plotting.

`output.save_pdf` (top-level) is the single toggle for PDF companions:
when `true`, every plot writes a `.pdf` next to its `.png`. An explicit
`plot_kwargs.save_pdf` overrides it per-run. Default is PNG only.

### Font sizes

Text sizes are set per part of the figure, in points:

| key              | sets                                                         | default |
|------------------|--------------------------------------------------------------|---------|
| `labelsize`      | axis and colorbar labels, the shared y label of a stack      | 22      |
| `ticklabelsize`  | tick labels of axes and colorbars                            | 20      |
| `legendsize`     | legend entries and legend titles                             | 11–18, by figure |
| `titlesize`      | axis titles                                                  | 22      |
| `annotationsize` | text inside a panel: panel tags, peak and FAP labels, transit numbers, statistics boxes | 11–22, by figure |

In a job config they go in `output.plot_kwargs`
(`"plot_kwargs": {"labelsize": 28, "ticklabelsize": 24}`) and apply to every
figure the run draws, `ppc.png` and `detection_limits.png` included. Every
exported `plot_*` function takes them as keywords, and `with_fontsizes` sets
them for a block of calls:

```julia
plot_rv_phasefold(chains, params, data; labelsize = 28, legendsize = 18)
with_fontsizes(labelsize = 28, annotationsize = 18) do
    plot_corner(chains, params; output = "out")
    plot_orbit_skyplane(chains, params, data; output = "out")
end
```

A part not set keeps the figure's own size. A size that is not a positive
number is refused (a job config fails validation before sampling). In Python
the same five are keywords of every `fit_*` and `replot`.

`transdim_occupancy` and the `posteriors_*`/`traces_grouped` plots only
honour `save_pdf`; `ttv_oc` also honours an explicit
`plot_kwargs.planet_b_k`.

**Reference model.** Every overlay, residual and O−C figure draws the
**maximum-log-posterior draw** of the relevant pool (the EMPEROR
best-fit convention), never per-parameter posterior medians, which are
not a model on the posterior ridge (circular angles, `sesinw/secosw`,
correlated `rho_s/b/rr`). On a **trans-dim** chain each draw carries its
own active set (`planet_active_<k>`, `noise_active_<j>`): a slot that is
parked in a draw is neither drawn nor subtracted, per-planet figures and
bands use only the draws in which that planet exists, and a slot that is
never active produces no figure (and no `summary["plots"]` entry).

### `"auto"` — data-driven selection

`"auto"` builds the plot set from what's actually in `data`/`params`
(each individual plot still no-ops if its slice is missing).
The selection logic (`_dispatch_plot(..., "auto", ...)`):

- Always: `corner`, `posteriors_raw`, `posteriors_parameters`,
  `posteriors_histograms`, `traces_grouped`.
- the engine returned a ladder history (`pt_emcee`, `transdim_pt_emcee`) →
  `ladder_rates`, `beta_ladder`.
- `:n_planets` column present → `transdim_occupancy`.
- RV data present → `rv_timeseries`, `rv_phasefold`.
- An RV instrument carries activity indicators (BIS, FWHM, S-index, …) →
  `rv_activity_corr`: the RV and the RV residuals against each indicator, one
  figure per instrument (`models/RV_activity_corr_<instrument>.png`), each
  panel with its weighted linear fit, 68/95/99.7% bands and Pearson r
  (`plot_rv_activity_corr`).
- RV data **and** (≥ 2 planets **or** a smooth-activity noise model —
  `ActivityGP` / `CovarianceNoise` GP) → `rv_components`.
- Photometry present → `pm_timeseries`, `pm_phasefold`, `ttv_oc`,
  `transit_overlay`.
- `data.relastrom` → `orbit_skyplane`, `relastrom_timeseries`,
  `relastrom_residuals`.
- `data.iad` → `iad_residuals`, `epoch_astrometry_orbit`, `astrometry_model`;
  `data.hgca` → `hgca_pm_residuals`;
  `data.g23h` → `g23h_residuals`; `data.gost` → `pm_anomaly`.
- RV **and** IAD → `rv_phasefold_astrom_sky`.
- any `*_RM` planet mode → `rm_anomaly`.
- any `ActivityGP` noise model → `activity_gp_latent`,
  `activity_gp_decomposition`.

PPC (`ppc.png`/`ppc.json`), detection limits
(`detection_limits.png`/`.nc`), and LOO/WAIC are **separate**
`output` toggles, not entries in `plots` — see [`run_job`](../JOB_CONFIG.md).

---

## RV channel

Every RV figure — time series, components, phase-fold, and the SB2 time
series and binary fold — frames every point it draws, with its error
bar, in both the data and the residual panel. A point the model misses
stretches the axis rather than leaving the frame. `robust_ylim=true`
(in a config, `"output": {"plot_kwargs": {"robust_ylim": true}}`) zooms
instead: quantiles of the data on a dense series, every point but
5-robust-sigma outliers on a sparse one (≤ 50 points), and on a fold
the model curve and binned points as well; a point outside the zoom
falls outside the axes.

### `plot_rv_timeseries(chains, params, data; output, fmt, save_pdf, figsize, bf_cutoff, show_keplerian, show_gp, show_total, show_activity, decompose, robust_ylim)`

RV observations over time with the best-fit model overlay and a
data-minus-model residual panel (3:1 data/residual layout).
Multi-instrument data shown with per-instrument colours/markers.

The model is conditioned on the **winning** model: for trans-dim
chains only samples with `N_p == modal_np` and the modal noise-active
pattern are used. Within that, the EMPEROR "best-fit cluster" is kept
(samples within `ln(bf_cutoff)` of max `lp`; default `bf_cutoff=10`,
Jeffreys "strong"), and the reference curve is the max-`lp` consistent
θ. The `show_*` toggles add/hide the Keplerian, GP, activity, and Total
overlays; `decompose=true` switches to the component-decomposition view
(see `plot_rv_components`).

```julia
plot_rv_timeseries(chains, params, data; output = "results/")
```

Writes `models/rv_timeseries.png` into `output`. Pass `output=nothing`
to skip saving.

!!! note "SB2 double-lined fits"
    When the data carry a secondary component (`rv_comp == 2`),
    `plot_rv_timeseries` / `plot_rv_components` (and `run_job`'s
    `rv_timeseries` / `rv_components`) automatically route to a
    **component-coloured** rendering (primary = cyan, secondary =
    magenta on the `:cool` map) that overlays **both** total curves —
    primary (γ + K_A + planet) and secondary (γ − K_B). Saved as
    `models/rv_sb2_timeseries.png`. Likewise `plot_rv_phasefold` on the
    binary slot draws the classic **double-lined** fold (primary +K_A vs
    secondary −K_B, crossing at γ; `models/rv_sb2_binary_fold_K<k>.png`),
    and on a circumprimary planet slot folds only the primary points.

### `plot_rv_components(chains, params, data; output, fmt, save_pdf, figsize, bf_cutoff, show_keplerian, show_gp, show_total, show_activity, robust_ylim)`

**RV component decomposition** time-series (new). Draws the raw
(γ-subtracted) RV with each Keplerian, the activity model, and their
Total as separate dense curves, plus a `data − Total` residual panel.
Distinct from `plot_rv_timeseries` (which is the
activity-decorrelated view): this one keeps the raw data and exposes
the model pieces. The activity curve is the GP/AGP latent in
identified m s⁻¹ on the real data (an `ActivityDecorrelation` model
contributes no time-only curve). Short-period Keplerians read as a
fast comb here by construction — their shape is the phase-fold's job.
Internally calls `plot_rv_timeseries(...; decompose=true)`.

Writes `models/rv_components.png`.

### `plot_rv_phasefold(chains, params, data; planet, output, fmt, save_pdf, figsize, n_draws, bf_cutoff, credmass, subtract_gp, robust_ylim)`

RV data phase-folded on one planet's period, all other Keplerians
subtracted. Points are colour-coded by observation time (`:cool`
colormap) with a colorbar; matches EMPEROR's `paint_fold_rv`
(default `n_draws=20000` distinct model/CI draws). `credmass` (default `0.85`)
sets the credible-band mass; `subtract_gp=true` removes the GP/activity
contribution. Phase 0 is the conjunction of the max-lp draw of the
credible region, and the black line is that draw's Keplerian, the model the
points are de-trended with and the residuals are computed against. The
1/2/3σ shaded regions summarize periastron-registered orbit shapes (all pool
draws when fewer than 20000). They are empirical posterior shape intervals,
not physical-epoch posterior predictive intervals. Let `Tp_ref` be the reference
periastron nearest `t0`, and `Tp_draw` the draw's periastron nearest that event.
At reference epoch `t = t0 + phase * P_ref`, evaluate the draw at
`t + Tp_draw - Tp_ref`. Equivalently translate its plotted periastron by
`Tp_ref - Tp_draw`; retain its own period, eccentricity, omega and amplitude.
This global translation removes periastron timing scatter without locking
conjunction or apastron longitude. It preserves broad-omega shape scatter
without either the conjunction wall or the apastron smear. When the reference
and every retained draw have `e < 0.1`, keep physical epochs instead: periastron
is undefined at zero eccentricity and an unconstrained omega must not broaden
a well-determined conjunction. Mixed-e pools use the same periastron
registration for every draw, without an abrupt per-draw cutoff.

Take the empirical 15.87–84.13%, 2.28–97.72% and 0.13–99.87% intervals of
these registered curves, with their empirical median. The intervals are not
expanded to contain the max-lp line: a particular joint posterior mode need
not lie inside every pointwise interval. Data folding, nuisance subtraction
and residuals continue to use the unmodified reference model. Time-series
bands retain physical-epoch timing uncertainty.

Every draw is sampled independently at 1441 points spaced by 0.25 degrees in
true anomaly, then interpolated periodically in mean-anomaly phase. Thus
at least 721 native points resolve each passage from −90 to +90 degrees,
regardless of eccentricity or timing. The shared display grid retains the
1000 uniform phases and the reference's eccentric grid, plus an `asinh` time
grid around the registered periastron. Its scale is the pool's shortest
`P_draw * (1-e_draw)^(3/2) / (2pi * sqrt(1+e_draw))`; logarithmic spacing
resolves both the narrowest core and wider wings. At most 8193 extra display
points are added for this mesh, which wraps across the phase seam. Repeated
passages from shorter draw periods get a further mesh over their full phase
span, with at most 8193 points (18827 total with the reference grid); the native sampling
bound holds independently of this cap. Quantiles use 128-column chunks,
avoiding a draws-by-display-grid matrix.

The transit/PM fold and the RV panel of `rv_phasefold_astrom_sky` use the same
periastron convention. Transit curves retain exposure integration and have
the baseline trend removed; their displayed median is inside the intervals.
Astrometric time-series and sky-orbit traces retain their physical epochs.

When the period posterior of the credible draws is multimodal, the band is made of the line's period mode
only; the fraction used and the other modes go to the run log and to
`summary.json` (`fold_band_mode`). The y-range holds every point
with its error bar, the model line and the binned points, never the CI bands;
`robust_ylim=true` zooms on the signal instead (see the start of this
section).

For trans-dim chains a requested `planet > modal_np` is **not** in the
winning model, so it's skipped with a warning.

`run_job` loops `k = 1:max_kplanet`, writing `models/RV_phasefold_K<k>.png`.

---

## Photometry channel

### `plot_pm_timeseries(chains, params, data; output, fmt, save_pdf, figsize)`

Transit photometry over time with the best-fit (max-lp) transit model and a
`data − model` residual panel (in ppm), **one figure per instrument**
(`models/pm_timeseries_<inst>.png`). Density-aware marker alpha keeps
the dips visible even on dense (>20 000-point) TESS baselines. Y-axes
are snugged to the actual data range so transits don't get swallowed by
white space. The model is drawn as a small-marker "model trail" at the
data cadences (line overlays collapse to pixel-wide fence bars over a
long span of short transits).

### `plot_pm_phasefold(chains, params, data; planet, output, fmt, save_pdf, figsize, n_bins, credmass, phase_window)`

Transit data phase-folded on one planet's period, best-fit (max-lp)
transit model overlaid, with a residual panel. `phase_window` defaults to
`(-0.025, 0.025)` — right for short-period hot-Jupiter / sub-Neptune
transits; widen for long-duration or grazing transits. `n_bins` (auto
if `nothing`) controls the binned overlay; `credmass` (default `0.85`)
the band. `run_job` loops planets → `models/Transit_phasefold_K<k>_*.png`.

### `plot_transit_overlay_fit(chains, params, data; planet, half_window, min_pts, output, fmt, save_pdf)`

**Per-transit light-curve gallery** (new). One panel per individual
transit of the transiting planet, each showing that transit's
photometry plus the best-fit (max-lp) transit model, with x = hours
from `Tc`. This is per-transit QC: it catches a single bad transit
(spot crossing, partial/grazing, systematic) that the stacked
phase-fold averages away. `planet` defaults to the first transiting
planet (`has_pm` mode); `half_window=0.18` days sets the per-panel
zoom; transits with fewer than `min_pts=5` points are dropped.

Writes `models/transit_overlay_K<k>.png`.

---

## Rossiter-McLaughlin

### `plot_rm(chains, params, data; planet, output, fmt, save_pdf, figsize, bf_cutoff, n_draws)`

**RM in-transit RV anomaly** (new) for a fit that includes the
Rossiter-McLaughlin model (`src/rm.jl`, Hirano+ 2011). Requires a
planet whose data-source mode carries RM — one of `RVPM_RM`,
`RVPMAS_RM`, `RVPM_RM_R`, `RVPMAS_RM_R` (the `*_RM_R` variants treat
the RM/transit on a separate reduction). It picks the first
RM-enabled planet (override with `planet`) and throws if none.

The RM model adds two fit parameters:
`v_sin_i_star` (stellar projected rotation, **m s⁻¹**;
default prior `LogUniform(500, 100000)`) and one
`lambda_k<k>` per RM planet (sky-projected obliquity λ, **rad**;
default prior `Uniform(-π, π)`).

The plot:

- **Top**: RV with the Keplerian + systemic removed (= RM signal +
  noise), folded on the RM planet and zoomed to the transit window
  (x = hours from mid-transit), with the posterior RM model curve and a
  1/2/3σ band from `n_draws=400` posterior draws. The amplitude is set
  by `v·sin i_*`; the shape encodes λ.
- **Bottom**: residual after the *full* model (RM included).

The RM-free baseline is the same θ with `v_sin_i_star = 0`, so it falls
straight out of `rv_predictions`. Because `rv_predictions` now includes
the RM term (`src/likelihood.jl`), the PPC, residuals, and all RV plots
are RM-consistent for these fits.

Writes `models/rm_anomaly_K<k>.png`.

---

## Astrometry channel

Every astrometric angle axis (sky-plane offsets, separations, abscissa
residuals, O−C, proper-motion panels) is drawn from data in mas (mas/yr) but
read in the unit its extent calls for: when the largest absolute axis limit of
a group is under 1 mas the tick labels show μas (μas/yr) and the axis label
says so. Axes that show one quantity (a sky panel's x and y, the RA and Dec
proper-motion panels, the panels of the IAD-residual figure) share a unit; the
O−C strips of different missions each choose their own. Position angles
(degrees) and time axes are untouched.

### `plot_orbit_skyplane(chains, params, data; n_draws, planet_idx, output, fmt, save_pdf, figsize, bf_cutoff)`

Sky-plane `(ΔRA·cos δ, Δδ)` overlay of the relative-astrometry data
with the best-fit (max-lp) orbit and an optional faint fan of `n_draws`
posterior-sampled orbits (`n_draws=0` ⇒ no fan, the default). The host
star sits at the origin (star glyph); periastron (red diamond) is
annotated; the x-axis is reversed (north up, east left). `bf_cutoff`
default `5.0`. No-ops if `data.relastrom` is `nothing`.
A companion with no relAST rows (e.g. an RV + IAD planet) is drawn as the
**stellar reflex orbit** about the barycentre, the quantity the epoch astrometry
measures, read in μas when it is under 1 mas.

### `plot_relastrom_timeseries(chains, params, data; n_draws, planet_idx, output, fmt, save_pdf, figsize, bf_cutoff)`

Two-panel **separation ρ [mas or μas]** (top) and **PA [deg]** (bottom) vs MJD
— the canonical companion to `plot_orbit_skyplane`'s sky map for
visual-orbit papers. Observed epochs with errorbars from RA/Dec error
propagation (including correlation); best-fit (max-lp) orbit as a solid
line plus `n_draws=100` faint posterior-fan draws. No-op if
`data.relastrom` is `nothing` (or no epochs for `planet_idx`).

### `plot_relastrom_residuals(chains, params, data; planet_idx, output, fmt, save_pdf, figsize, bf_cutoff)`

`(Δρ, ΔPA)` residual diagnostic — `Δρ = ρ_obs − ρ_med` [mas or μas] (top) and
`ΔPA = PA_obs − PA_med` [deg, wrapped to (−180, 180]] (bottom) vs MJD,
using the best-fit (max-lp) orbit. Errorbars from per-epoch RA/Dec
propagation; dashed zero reference per panel.

### `plot_iad_residuals(chains, params, data; output, fmt, save_pdf, figsize, bf_cutoff)`

Two-panel along-scan residual diagnostic for **IAD** data (Hipparcos,
Gaia DR4 epoch astrometry). Per transit `j`, the residual is
`abscissa_j − Δη_orbit_j(θ) − ϖ(θ)·f_ϖ,j − Xⱼᵀ q_opt` at the best-fit
(max-lp) draw `θ`: `Δη_orbit_j` sums every active astrometric companion's
along-scan reflex and `q_opt` is the catalogue correction (per-instrument
zero point, shared proper motion) the marginalisation fits — computed by
`iad_log_likelihood`'s own helpers, so the annotated χ²/N is exactly
`χ²_min / N`. Per-transit σⱼ as errorbars. Top: residual vs ψ (scan PA,
rad); bottom: residual vs MJD. No-op (empty `Figure`) if `data.iad` is
`nothing` or has no more transits than the marginalisation has
parameters (4 for one instrument).

### `plot_astrometry_model(chains, params, data; planet_idx, output, fmt, save_pdf, figsize, panels, orbit_frame, bf_cutoff, normal_point_gap, psi_tol, n_track, mission_names)`

The reflex orbit against the epoch astrometry of **every mission** in
`data.iad` — astroEMPEROR's `astrometry_model` figure, with the intermediate
astrometric data in place of its Gaia DR2/DR3 catalogue positions and GOST
model, since Nereus fits the IAD of both missions directly.

- **(a)** the orbit about the barycentre (`+`), every mission's abscissae as
  **binned lines** along their scan axes, periastron, the sense of motion,
  and a dashed box marking the frame of (b). Framed on the **orbit**: a
  square `orbit_frame` (default `1.5`) orbit extents on a side, never wider
  than the abscissae need. Lines of a mission that does not resolve the orbit
  — Hipparcos, usually — run off the edge;
- **(b)** the same, zoomed on the mission that resolves the orbit best (the
  smallest binned errors — Gaia when present) and showing only that mission.
  Omitted when there is a single mission;
- one panel per mission: along-scan O−C against epoch (yr), individual
  abscissae in grey, binned ones on top, χ²/N over the abscissae.

An abscissa is one-dimensional, so it is drawn as the line it is: along
`u = (sin ψ, cos ψ)`, ±1σ long, centred at the model position plus its O−C
along `u`, with a dashed connector to that model position. Abscissae are
binned first: consecutive transits of one mission within `normal_point_gap`
days (default `0.01`) whose scan angles agree within `psi_tol` rad (default
`0.02`). That is one line per Gaia field-of-view transit and one per
Hipparcos satellite orbit.

Missions are named from their epochs (before J2000 → Hipparcos, mid-2014 on
→ Gaia); pass `mission_names` to override. The draw and the O−C are those
of `plot_epoch_astrometry_orbit` below — max-lp draw, the likelihood's own
residuals with every other active companion subtracted. On a non-detection
the orbit is far smaller than the abscissa errors and the lines of (a) all
pass near the barycentre.

Writes `models/astrometry_model_K<k>.png`, and with `panels = true` (the
default) each panel as its own figure beside it: `..._sky.png`,
`..._sky_<mission>.png` (the zoom) and `..._oc_<mission>.png`. Set
`"plot_kwargs": {"panels": false}` for the combined figure alone.

### `plot_epoch_astrometry_orbit(chains, params, data; planet_idx, output, fmt, save_pdf, figsize, orbit_frame, bf_cutoff, normal_point_gap, psi_tol, n_track, mission_names)`

The sky-plane orbit of an **IAD / Gaia DR4 epoch-astrometry** target with
every mission's abscissae on it — the figure `plot_orbit_skyplane` cannot
draw for 1-D data — and below it the along-scan O−C against **orbital phase**
(0 = periastron), one strip per mission.

It is the same scene `plot_astrometry_model` draws, drawn by the same
routines: its sky panel **is** that figure's panel (a). Same max-lp draw, same
binning, same line and marker for an abscissa, same mission colours, same
frame. Each abscissa is placed at the model position plus its along-scan O−C,
`P = M(t) + (O−C)·(sin ψ, cos ψ)` (Sahlmann et al. 2011, Fig. 20; Holl et al.
2023, Figs. 12-16), and drawn as a ±1σ line along the scan axis with a dashed
connector from the model position. The two figures differ only in what the
O−C is plotted against: epoch there, which separates the missions; orbital
phase here, which shows whether the residuals follow the orbit.

Each strip shows the mission's individual abscissae in grey, the binned ones
with their error bars, and χ²/N over the abscissae. The O−C are the
likelihood's: every other active companion's reflex and the sampled parallax
are subtracted and the catalogue solution marginalised by the same helpers
`iad_log_likelihood` uses, so that χ²/N is exactly `χ²_min / N` for the
mission. Across the scan the lines sit on the model by construction: scatter
about the ellipse is information, agreement across it is not. Empty `Figure`
when there is no IAD or the planet has no astrometric orbit.

### `plot_pm_residuals(chains, params, data; planet_idx, output, fmt, save_pdf, figsize, bf_cutoff)`

**HGCA** proper-motion residuals at the three catalogue epochs
(Hipparcos / Hipparcos–Gaia / Gaia): `Δμ = μ_obs − μ_model − μ_b` in α*
(top) and δ (bottom) vs MJD with per-epoch 1σ, and the marginalized χ².
`μ_model` is the likelihood's own (`_hgca_model_pm`: every active
companion; the Hipparcos and Gaia epochs as five-parameter fits through
the Hipparcos scans and the DR3 GOST window, the Hipparcos–Gaia epoch as the
positional difference between them, the mean reflex velocity over the
baseline) at the best-fit (max-lp) draw; `μ_b` is marginalized as in
`hgca_log_likelihood`, so the χ² is the fit's.
Requires `data.hgca`. Dispatched as the `hgca_pm_residuals` plot,
written `models/hgca_pm_residuals_K<k>.png`.

### `plot_g23h_residuals(chains, params, data; output, fmt, save_pdf, figsize, bf_cutoff)`

Per-epoch PM residuals for **G23H** ([Thompson+ 2026](https://ui.adsabs.harvard.edu/abs/2026arXiv260200235T/abstract)) catalog data —
five epochs (Hip, HG long-baseline, Gaia DR2, DR3−DR2, DR3).
`Δμ_α* = μ_α*_obs − μ_α*_model − μ_b` (top) and `Δμ_δ` (bottom) vs MJD
(mas/yr or μas/yr). The model PM is the likelihood's own (`_g23h_model_pm`: every
active companion; Hipparcos, DR2 and DR3 as fits through the Hipparcos
scans and the GOST windows, Hip→Gaia and DR3−DR2 as positional differences
between those fits) at the
best-fit (max-lp) draw, and `μ_b` is marginalized under the full 10×10
covariance as in `g23h_log_likelihood`; errorbars from its diagonal.
Requires `data.g23h`.

### `plot_pm_anomaly(chains, params, data; n_draws, planet_idx, output, fmt, save_pdf, figsize, bf_cutoff)`

Two-panel reflex proper-motion trajectory across the **GOST** scan
window: `μ_α*_reflex(t)` (top) and `μ_δ_reflex(t)` (bottom) vs MJD
(mas/yr or μas/yr). Best-fit (max-lp) curve in black and the 16-84% band of
`n_draws=80` posterior draws in orchid — both the summed reflex of every
companion the likelihood couples to the astrometry. HGCA / G23H observed
points overlaid at their tabulated epochs as `μ_obs − μ_b`, with `μ_b` the
barycentric PM each likelihood marginalizes (not the catalogue's
Hipparcos–Gaia PM, which carries the mean reflex over the baseline), next
to open markers for the likelihood's model at the same epochs — the
Hipparcos–Gaia epoch is a baseline-mean reflex and the Gaia epoch a
GOST-window average, neither a point on the instantaneous curve.
Gaia DR2 and DR3 as GOST projects them: the reflex PM each release's
five-parameter solution absorbs, fitted through the scans inside that
release's window only (DR2 2014-07-25 to 2016-05-23, DR3 to 2017-05-28; a
GOST scan plan runs to the end of the mission). A circle at J2015.5 and a
square at J2016.0, each in its own colour from `cool_pastel(2)`, at the
best-fit draw with the 16-84% of the posterior draws as the bar. Each
release's window is shaded in its colour, and every planned scan is rugged
along the bottom of both panels.
Requires `data.gost`.

### `plot_rv_phasefold_astrom_sky(chains, params, data; planet_idx, color_by, n_draws, output, fmt, save_pdf, figsize, ...)`

Per astrometric companion `k` of an RV + epoch-astrometry (IAD) fit.
Top: the `plot_rv_phasefold` fold of companion `k` (other signals
subtracted, 1/2/3σ bands and median of `n_draws = 2500` draws, residuals).
Bottom: the sky-plane orbit with every mission's binned abscissae, i.e. the
`astrometry_model_K<k>_sky` panel, drawn by the same code.
`color_by` picks the RV point colouring: `:instrument` (default; pastel
`cool` samples, one per instrument, with a legend) or `:bjd` (the `cool`
colormap over the observation BJD, with a colorbar). In a job config set it in
`output.plot_kwargs` (`"color_by": "bjd"`); `plot_rv_phasefold` takes the same
option, so it applies to the plain RV fold too. Writes
`models/rv_phasefold_astrom_sky_K<k>.png` and, with two or more missions,
`models/rv_phasefold_astrom_sky_K<k>_<mission>.png` with the sky panel zoomed
on the most precise mission.

---

## Activity GP

These render only when an `ActivityGP` noise model is in the fit.
Driving `ActivityGP` from `run_job` needs both the model entry and the
indicator data with errors (see below).

### `plot_activity_gp_latent(chains, params, data; filename, save_pdf, n_draws, t_pred, figsize, rng)`

Latent activity-process figure: the posterior over `G(t)` (mean line +
1/2/3σ band) on a dense prediction grid, via `activity_gp_predict`.
`n_draws=100`, default grid auto (`t_pred=nothing`). Throws
`ArgumentError` if no `ActivityGP` is configured. `run_job` writes
`activity_gp_latent.png` (top-level under `plots/`, not `models/`).

### `plot_activity_gp_decomposition(chains, params, data; filename, save_pdf, n_draws, figsize, rng)`

Two-panel RV activity decomposition:

- **Top**: per-instrument RV scatter + the inferred activity
  contribution `Vc·G(t) + Vr·dG/dt(t)` as a 1/2/3σ band (propagated
  per draw, then quantiled — quantile of a product ≠ product of
  quantiles).
- **Bottom**: activity-corrected RV residual `rv − ⟨activity⟩` with the
  quadrature-summed measurement + activity uncertainty. What's left
  should be noise plus any Keplerian that survives activity removal.

Calls `activity_gp_decompose_rv` / `activity_gp_predict`. `run_job`
writes `activity_gp_decomposition.png`.

#### Configuring `ActivityGP` (and its indicator data)

In `cfg.model.noise_models`, add:

```jsonc
{ "kind": "ActivityGP",
  "instruments": ["HARPS"],
  "kwargs": { "channels": ["bis", "fwhm"], "use_derivative": true } }
```

`channels` is symbolised automatically; `use_derivative=true` adds the
FF′-style `dG/dt` term. `ActivityGP` **requires the indicator
errors** — supply them as:

- **inline RV `values` block**: add `<name>` and `<name>_err` arrays
  next to the RV columns, e.g. `"bis"`, `"bis_err"`, `"fwhm"`,
  `"fwhm_err"`. A lone `<name>_err` (no matching `<name>`) is treated
  as a value, not an error.
- **CSV RV block**: list the indicator columns in `indicator_cols` and
  provide a matching `<col>_err` column for each.

---

## Diagnostics

### `plot_trace(chains, params; output, fmt, save_pdf)`

One panel per unfrozen parameter, chain trace vs iteration (one trace
per walker overlaid for ensemble chains). Constant (zero-variance)
columns are skipped automatically with an info log — common for NS
top-N-by-weight chains where a parameter lands on a prior bound. Writes
`traces/*.png`.

### `plot_histograms(chains, params; output, n_bins=nothing, save_pdf)`

Per-parameter posterior histograms over the central 0.5–99.5% quantile range,
with Freedman–Diaconis bins (at most 200 by default; `n_bins` overrides the count).
Positive ranges spanning more than two decades use log bins and density per
log₁₀ unit. The KDE uses all draws and is scaled by total/retained draw count to
match the bars' density, without reflection at the plot edges. Its Gaussian kernel has one bandwidth, half the bin width. Positive linear
binning and direct Gaussian convolution within eight bandwidths avoid FFT
aliasing and negative ringing from distant tails. Angles use the science tables'
degree units. A stats box reports `median`, `+(84%−50%)`,
`−(50%−16%)`, with the clipped count annotated. Writes `histograms/*.png`.

### `plot_posteriors(chains, params; output, save_pdf)`

Composite figure: histograms + KDE overlays for every unfrozen
parameter, arranged in a grid. Writes `posteriors/*.png`.

### `plot_corners(chains, params; output, fmt, save_pdf, density, max_draws)`

What the `corner` plot kind draws: one corner per planet slot, of that
planet's parameters (including its `rho_circ_k<k>` / `eta_k<k>` when the
model is parametrized with `ParametrizationConfig(density = :rho_circ)`, the
default, and its λ or a/R★ when sampled), written to
`corner_K<k>.png`, and one of the noise model — instrument jitters, GP
hyperparameters and every other noise-model parameter — written to
`corner_noise.png`. Offsets, trends, stellar and limb-darkening parameters
and per-transit TTV shifts are in no corner (they are in the traces,
histograms and tables). On a trans-dimensional chain a planet's corner uses
only the draws in which that planet is live, and a slot that is never live
gets no corner; when noise models are toggled, the noise corner uses the
draws of the most frequent on/off pattern. A group with fewer than two
parameters (a single jitter, say) has no panel and writes no file. Returns
the figures by name (`"corner_K1"`, …, `"corner_noise"`).

The `density` keyword of `plot_corners` is the 2-D panel style (`:hexbin`, the
default, or `:scatter`, as in `plot_corner`); it is unrelated to the `density`
option of `ParametrizationConfig`.

There is no all-parameter corner in `run_job`: its n² panels were most of
the plotting stage's memory.

### `plot_corner(chains, params; params_to_plot, output, fmt, save_pdf, draws, stem)`

Corner plot via PairPlots.jl of an explicit selection: pass
`params_to_plot::Vector{String}` (omit for every reported parameter — the
full n² corner). Hexbin density under PairPlots' contours; each axis is
labelled with the symbol and unit, and angles are drawn in degrees.
`draws` restricts it to those flat draws; `stem` names the file
(default `corner.png`).

```julia
plot_corner(chains, params;
    params_to_plot = ["K_k1", "sesinw_k1", "secosw_k1",
                       "gp_sigma", "gp_period", "gp_Q0"],
    output = "results/")
```

### astroEMPEROR-style posterior gallery

These four take only `output` + `save_pdf` from the dispatcher and
write into per-group subfolders (`planet`, instrument, noise, …).

- `plot_posteriors_raw` — one `lp`-vs-parameter skyline per sampled
  param: discarded draws (cyan), HPD draws (pink), a purple median
  vline and a red max-`lp` vline. **Requires an `:lp` column.** →
  `posteriors/raw/*.png`.
- `plot_posteriors_parameters` — HPD-only skyline (all points cyan)
  with median + max vlines. **Requires `:lp`.** →
  `posteriors/parameters/*.png`.
- `plot_posteriors_histograms` — HPD-region histogram per param with a
  fitted normal and distribution moments (mean, std, skew, kurtosis)
  annotated (`emperors_canvas` style). → `posteriors/histograms/*.png`.
- `plot_traces_grouped` — traces grouped into one wide multi-panel
  figure per group (per planet: P/K/sesinw/secosw/Mo stacked; instrument
  γ/jitter; noise-model params; other nuisance). De-interleaves walkers
  via `n_walkers`. → `traces/*.png`.

### `plot_ladder_rates(result; output, fmt, save_pdf, figsize, window)`

What the temperature ladder did over the run, against step on a log
axis — the `rates` figure astroEMPEROR draws from a reddemcee run. Unlike
every figure above it is drawn from the **sampler result**, not the
chains: `sample_pt_emcee` and `sample_transdim_pt_emcee` return a
`ladder::LadderHistory` holding, for every step, the ladder, the swap
acceptance between each pair of adjacent rungs, and the swap mean
distance. Three panels, one line per rung, cold to hot:

- `T` — the temperatures `1/β`. Flat unless the run adapted its ladder
  (`adapt_ladder`), and then they move only during burn-in.
- `T_swap` — fraction of swap proposals accepted per pair. A pair that
  sinks to zero has stopped exchanging; the run-total
  `acceptance_swap` averages that away.
- `SMD` — swap mean distance: how far, in prior widths, a swap proposal
  moves a walker on average, a rejected one counting as zero. A pair can
  accept often and carry nothing, when both rungs hold the same states.

`window` (default 25) is a trailing running mean; `window = 1` plots
every step as recorded. → `betas/rates.png`.

### `plot_beta_ladder(result; output, fmt, save_pdf, figsize)`

The thermodynamic-integration integrand: `⟨log L⟩` per rung against `β`,
the area to zero shaded. The annotation gives TI+ — the integral of the
plotted curve — and, when it is a different number, the evidence the run
actually reports (for `pt_emcee` usually bridge). A large gap between
the two is the phase-transition signature. → `betas/beta_ladder.png`.

```julia
res = sample_pt_emcee(target, target.data; n_temps = 12, adapt_ladder = true)
plot_ladder_rates(res; output = "out/plots")
plot_beta_ladder(res;  output = "out/plots")
res.ladder.swap_rate        # (n_steps, n_temps - 1), if you want the numbers
```

### `plot_transdim_occupancy(chains, params; td, noise_labels, max_kplanet, output, fmt, save_pdf, figsize)`

Three-panel trans-dimensional summary (only when `:n_planets` is in the
chain):

1. planet-count occupancy — `P(Nₚ = k | D)` bars, `k = 0 … max_kplanet`;
2. noise-model occupancy — marginal `P(model active | D)` for each
   toggleable noise model (needs `td` for the labels);
3. `Nₚ` trace — to eyeball whether the sampler actually jumps dimension
   vs sticking.

Bars use one pastel `:cool` colour; the noise-state raster has an Off/On
colorbar. `run_job` writes `transdim/occupancy.png`
(only `save_pdf` is forwarded from `plot_kwargs`).

!!! warning "Occupancy is model selection, not averaging"
    `transdim_occupancy` shows `P(M | D)` — model **selection**. It is
    not Bayesian model averaging; nothing is averaged over models.

---

## TTV diagrams

### `plot_ttv_oc(chains, data, params; planet_a_k, planet_b_k, tcs_predicted, filename, half_window, ngrid, n_envelope_draws, seed, kwargs...)`

End-to-end O−C diagram. Combines per-transit photometric `Tc`
measurements (profiled at the best-fit draw via
`measure_per_transit_tcs`) with a TTVFaster N-body envelope from
posterior draws (`ttvc_envelope`, median line + 16/84 band) in one
call.

- `planet_a_k=1` — transiting planet whose `Tc`s are measured.
- `planet_b_k=2` — perturber (non-transiting allowed). **Set to `0` to
  skip the N-body envelope and plot the data-only O−C** (measured `Tc`
  vs the linear ephemeris).
- `tcs_predicted` — linear-ephemeris grid; if `nothing`, built from the
  best-fit draw's `P_k<a>` / `Tc_k<a>`.

In `run_job`, `ttv_oc` defaults `planet_b_k = 2` when
`max_kplanet ≥ 2`, else `planet_b_k = 0` — so a **single-planet** fit
renders the data-only O−C rather than failing. An explicit
`plot_kwargs.planet_b_k` still wins. Writes `models/ttv_oc.png`.

```julia
plot_ttv_oc(chains, data, params;
    planet_a_k = 1, planet_b_k = 2,
    filename = "ttv_oc.png",
    half_window = 0.5, n_envelope_draws = 200)
```

### `plot_ttv_diagram` / `plot_ttv_diagram_multipanel`

Lower-level O−C builders if you already have per-transit
`(δt, σ_lo, σ_hi)` vectors.

---

## Theme

`nereus_theme()` returns the Makie theme used everywhere. Override
colours or fonts by composing on top:

```julia
with_theme(merge(nereus_theme(), Theme(fontsize = 18))) do
    plot_rv_timeseries(chains, params, data; output = "results/")
end
```

The default `pm_marker` colour is Tableau cyan (`#17becf`); the
Nereus palette (`NEREUS_COLORS`) defines `post`, `model`, `ci`,
`zero_line`, `hist_face`, and per-instrument cycling colours. The
Nereus colormap (`NEREUS_CMAP = :cool`) is used for every
time/phase-coded scatter.

---

## Preprocessing & detection diagnostics (called directly)

These are not part of the `run_job` plot surface — call them yourself
while building a pipeline. They take a `filename` (or `output`) +
`save_pdf`.

### `plot_detrending(t, flux, flux_err, result; output, …)`

Diagnostic for the [preprocessing](preprocessing.md) detrender: raw
flux + trend overlay (in-transit markers hollow) over the cleaned
residual.

### `plot_transit_phasefold(t, result; sector_id, sector_names, min_snr, xwin, output)`

Phase-folds the [`find_transits`](preprocessing.md) detrended LC at
every significant candidate period — one glued panel per candidate
(shared phase axis, zoomed to `±xwin`, transit at 0), each with a
binned-mean overlay, the duration window, an in-panel `P`/SNR label,
and robust y-zoom. Multiple sectors are colour-coded. `min_snr`
tightens the candidate set at plot time. Writes PNG + PDF by default
(dense scatter rasterized).

```julia
res = find_transits(t, flux, flux_err; detrend = :notch)
plot_transit_phasefold(t, res; sector_id = sid,
    sector_names = ["S02","S03","S29","S30","S96","S97"],
    output = "figs/hd18599_phasefold")
```

### Periodograms (pre-fit RV detection)

Paper-quality plots for `find_rv_planets` output ([Vines+ 2023](https://ui.adsabs.harvard.edu/abs/2023MNRAS.518.2627V/abstract)
Fig 7 style: short glued panels, shared "Power" y-label, four FAP
horizontal lines with distinct B&W-safe linestyles, peak labels in
days).

- `plot_periodogram(pgram; filename, channel_label, show_faps, max_peak_labels)` —
  single-panel for any `Periodogram` subtype (`GLSPgram`, `BGLSPgram`,
  `SBGLSPgram`, `L1Pgram`); x-axis `log₁₀(Frequency(1/d))`.
- `plot_periodograms_stacked(set::PgramSet; series_order, panel_height, …)` —
  stacked RV / indicator / window-function panels with shared x-axis
  (window panel suppresses FAP lines and peak labels).
- `plot_sbgls_heatmap(pgram::SBGLSPgram; filename, max_peak_labels)` —
  `(frequency, N-obs)` heatmap of a stacked-BGLS scan; real planets
  brighten as data accumulate, aliases/activity wax and wane
  (Mortier & Collier Cameron 2017).
- `plot_gls_sectors_stacked(set::GLSSectorSet; filename, save_pdf, panel_height, …)` —
  stacked photometric-rotation GLS for [`gls_rotation`](preprocessing.md):
  one glued panel per sector, a Stitched panel, then the sampling Window.

```julia
plot_periodograms_stacked(set;
    filename       = "rv_pgrams.png",
    series_order   = ["BIS", "S-index", "FWHM"],
    panel_height   = 130,
    max_peak_labels = 3,
    fap_cutoff     = 0.1)
```

### Rotation period (ACF / PACF)

- `plot_acf(result; filename, show_pacf=true, max_peak_labels)` —
  two-panel ACF + PACF for a single-sector `find_rotation_period`
  result (statsmodels-style stems, 95% confidence band, chosen `P_rot`
  marked). `show_pacf=false` ⇒ ACF only.
- `plot_acf_sectors(res; filename, save_pdf, max_lag)` /
  `plot_pacf_sectors(res; …)` — stacked per-sector ACF (resp. PACF) for
  [`find_rotation_period_sectors`](preprocessing.md); `plot_pacf_sectors`
  needs `method=:both`/`:pacf` in the finder.

```julia
rot = find_rotation_period_sectors(t, flux, flux_err; sector_id = sid,
    sector_names = ["S02", "…"], method = :both, max_period = 15.0)
plot_acf_sectors(rot;  filename = "figs/acf_sectors.png",  save_pdf = true)
plot_pacf_sectors(rot; filename = "figs/pacf_sectors.png", save_pdf = true)
```

### Detection limits

`plot_detection_limits(res; filename, save_pdf)` renders the Bayesian
`K_lim(P)` upper-limit curve from `detection_limits(...)`. In `run_job`
this is wired through the `output.detection_limits*` toggles (default
ON for PT samplers), not the `plots` list — see [`run_job`](../JOB_CONFIG.md).

---

## Custom / composed figures

All plot functions return their `Figure`, so you can save in
non-default formats or compose multi-panel publication figures:

```julia
fig_rv = plot_rv_timeseries(chains, params, data; output = nothing)
fig_pm = plot_pm_timeseries(chains, params, data; output = nothing)
save("paper_figure.pdf", vbox(fig_rv, fig_pm))
```
