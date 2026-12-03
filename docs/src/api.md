# The `fit_*` API

The highest-level way to use Nereus: **one function per technique**, each
taking data in its natural shape and returning the same result triple. No
`Data` construction, no `Params`, no `build_target`, no sampler selection
unless you want it.

```julia
using Nereus

res = fit_rv(Dict("HARPS" => (t = bjd, rv = rv, rv_err = err)); planets = 2)

res.chains                  # MCMCChains.Chains (or nothing, for point estimators)
res.log_z                   # marginal likelihood
res.summary["params"]       # per-parameter medians and credible intervals
res.summary["derived"]      # masses, radii, separations — physical units
```

Everything below composes down onto the same machinery documented in
[Parametrisations](parametrizations.md) and [Samplers](samplers.md). Use this
page when you want a fit; use those when you want to control the model.

The other two routes into Nereus are [`build_target`](quickstart.md) (build the
target yourself, call a sampler directly) and [`run_job`](examples.md) (a single
JSON/Dict config, for pipelines and non-Julia callers). They are three
interfaces to one engine, not three engines.

## Atmospheric spectroscopy metrics

The standard derived tables and `summary.json` include dimensionless `TSM_k<n>`
and `ESM_k<n>` when the required planetary and stellar quantities are available.
TSM needs mass, radius, stellar radius and effective temperature, and ESM needs
radius, stellar radius and effective temperature; both need the orbital separation.
Missing J / Ks magnitudes are fetched from the Gaia DR3–2MASS crossmatch.
Pass `gaia_id`, `name`, `hip_id`, or `ra_deg` and `dec_deg` to identify the star
(in that order of preference). Coordinates are ICRS degrees at the Gaia DR3
epoch, J2016.0, and must have a unique match within 1 arcsec. An HGCA/G23H
Hipparcos ID already present in the data, an IAD HIP reference, a Gaia DR4
block's explicit `dr3_source_id`, or GOST coordinates supply a fallback when
no star identity is given. For a high proper-motion target, prefer an ID;
coordinate-only matching does not propagate the input position between epochs.

`J_mag` and `K_mag` override catalogue values independently. Results are cached
under `NEREUS_DATA_CACHE/gaia` (default `~/.nereus/gaia`), including name and
coordinate resolutions. `photometry_offline=true` restricts this lookup to the
cache; its default follows `NEREUS_OFFLINE`. A failed, ambiguous or incomplete lookup produces one warning and omits
the metrics whose required magnitude is unavailable; the fit continues.
`run_info.photometry` records each magnitude's value and source (`user` or
`2MASS`), Gaia source ID, 2MASS designation and any lookup failure.

Following [Kempton et al. (2018)](https://arxiv.org/abs/1805.03671), the metrics
use the zero-albedo, full-redistribution temperature, independently of `Ab` for
the displayed `Teq`. TSM uses radius-bin factors 0.190, 1.26, 1.28 and 1.15 at
1.5, 2.75 and 4 Earth radii; Nereus extends 1.15 above 10 Earth radii. ESM uses
the 7.5 μm Planck ratio, `T_day = 1.10 Teq`, the squared radius ratio and
`4.29e6 * 10^(-K_mag/5)`. Magnitudes are held fixed; the stellar uncertainties
already propagated by the derived table also reach these metrics.

The same keywords pass through astronereus `fit_*` calls. Read the results as
`result.derived["TSM_k1"]` and `result.derived["ESM_k1"]`, with provenance in
`result.raw["run_info"]["photometry"]`. These additions retain Python API v4.

---

## The eight entry points

| function | technique | needs |
|---|---|---|
| `fit_rv` | radial velocities alone | RV |
| `fit_transit` | transit photometry alone | photometry |
| `fit_astrometry` | absolute and/or relative astrometry, no RV | IAD / HGCA / GOST / relative |
| `fit_joint` | several techniques simultaneously | two or more channels |
| `fit_rm` | Rossiter–McLaughlin | RV **and** photometry |
| `fit_ttv` | transit timing variations | photometry or measured times |
| `fit_binary` | spectroscopic binary (SB1 / SB2) | RV |
| `fit_tomography` | Doppler tomography | line profiles |

`fit_rm`, `fit_ttv` and `fit_binary` route through the config layer rather than
`build_target`, because RM, TTV and SB2 are not expressible as `build_target`
keywords. That is an implementation detail: the signatures stay
technique-shaped and you never see a config. Besides their own arguments they
take the star's keywords (`M_s`, `R_s`, `T_eff`, `J_mag`, `K_mag`, `Ab`,
`sigma_M_s`, `sigma_R_s`, `sigma_T_eff`), `stability`, `phot_trend_order`,
`sharing`, `ttv_backend`, `time_anchor` and `parametrization`, and put them in
the config; any other keyword is refused with a pointer to `run_job`. `priors`
is `nothing` or a dict of prior objects (or job-config prior dicts). `fit_rm`
uses the default time anchor, φ_c, unless `time_anchor` or a prior names
another.

`fit_tomography` is not a sampler at all — see [Obliquity](obliquity.md).

---

## Data goes in per instrument, always

Every entry point takes a **per-instrument mapping**, never flat columns:

```julia
fit_rv(Dict("HARPS" => (t = bjd, rv = rv, rv_err = err)))
fit_rv(Dict("HARPS" => (...), "HIRES" => (...)); planets = 2)

fit_transit(Dict("TESS" => (t = bjd, flux = f, flux_err = ferr)))
```

This is not ceremony. The instrument name is what the offset (`gamma_<ins>`)
and jitter (`sigma_<ins>`) terms are keyed on, so there is no unnamed form —
a flat vector of RVs from three spectrographs is not a well-posed fit. Passing
bare vectors is rejected with a message naming the fields it wanted.

Required fields: `(:t, :rv, :rv_err)` for RV, `(:t, :flux, :flux_err)` for
photometry. `NamedTuple` or `Dict` both work.

> **Split by provenance, not just by instrument.** The same spectrograph
> reduced by two pipelines should be two entries. Offsets and jitter differ
> between reductions, and merging them silently averages that away.

---

## `planets` — an integer, or a range

```julia
fit_rv(rv; planets = 2)            # fixed dimension: exactly 2 planets
fit_rv(rv; planets = 0:4)          # trans-dimensional: model selection over count
```

An integer builds that many identical default blocks. A range hands the
problem to the trans-dimensional layer, which sets `max_kplanet` and the
occupancy prior — see [Trans-dimensional](transdim.md). Note a range needs a
trans-dim engine (`transdim_pt_emcee`, `rjmcmc`, `moms`) to mean anything.

**The default priors come from your data, not from constants.** For RV,
`default_rv_planet` takes the period from twice the median cadence up to three
baselines, and the semi-amplitude from 0.1 m/s to ten times the RV scatter:

```julia
default_rv_planet(t, rv)      # -> (P, K, sesinw, secosw) priors
default_astrom_planet()       # -> (a, M_sec, sesinw, secosw, inc, Omega)
```

Neither names a time anchor: the fit's `time_anchor` does (default the
transit phase `phic`, on `U(−π, π)`; `"Mo"`, `"Tp"` or `"Tc"` on request), and
its default prior comes with it.

You should still look at them. A data-derived prior is a sane starting point,
not a considered one — and on a short baseline the upper period bound is
doing real work.

To override, pass a `NamedTuple` of blocks directly instead of an integer, in
exactly the form [`build_target`](quickstart.md) takes:

```julia
fit_rv(rv; planets = (k1 = (P = NormalPrior(4.1375, 0.001),
                            K = LogUniformPrior(1.0, 30.0),
                            sesinw = UniformPrior(-1, 1),
                            secosw = UniformPrior(-1, 1),
                            phic   = UniformPrior(-pi, pi)),))
```

---

## Choosing an engine

```julia
fit_rv(rv; engine = "pt")                                   # by name
fit_rv(rv; engine = Dict("engine" => "pt_emcee",
                         "options" => Dict("n_temps" => 16,
                                           "n_walkers" => 40)))
```

`ENGINES` is the whole table — seventeen samplers, one line each:

```
pt              pt_hmc         pt_whitening   pt_emcee
transdim_pt_emcee               nested         nested_ins     nested_dynamic
moms            daedalus       rjmcmc         nuts           map
smc             ensemble       ess            pa
```

**The engine is the only algorithm selector.** How a sampler is *started* is one
of its options, not a separate entry in that table: a Pathfinder warm start is
`pt` with `init_strategy = "pathfinder"` (`n_pathfinder_runs`,
`n_pathfinder_draws` tune it), not an engine of its own.

```julia
fit_rv(rv; engine = Dict("engine" => "pt",
                         "options" => Dict("init_strategy" => "pathfinder")))
```

`pt_emcee` takes `init_strategy` too (`"prior"`, the default, `"pathfinder"`
or `"map_scatter"`), but seeding an ensemble from one basin is how
[Samplers](samplers.md) gets a wrong orbit with pristine diagnostics: keep it
at `"prior"` unless the posterior is known to be unimodal. A value a sampler
does not implement is an error, not the default.

Two behaviours worth relying on:

- **An unknown engine name is an error that lists the valid ones.**
- **An option the sampler does not accept is an error, not a silent no-op.**
  A typo'd `n_round` that quietly does nothing is how you lose a day, so
  `run_engine` checks the option names against the sampler's actual keyword
  list and refuses unknown ones, naming what it does accept.

`run_engine(target, spec)` is the same dispatcher if you already have a target.

Which sampler to pick is [Samplers](samplers.md); the short version is that
`pt` is the right default, `transdim_pt_emcee` is the workhorse for model
selection, and nested sampling wants good priors.

## `Stopping`

Uniform across engines, separate from sampler-specific knobs:

```julia
Stopping(; max_seconds = nothing, max_evals = nothing,
           ess_min = nothing, rhat_max = nothing,
           logz_tol = nothing, check_every = nothing)
```

Pass it as `stopping=` to any `fit_rv`, `fit_transit`, `fit_astrometry` or
`fit_joint`. Each field becomes the engine's own option, and a field an engine
cannot honour is an `ArgumentError` that names the engines that can:

| field | engine option | engines |
|---|---|---|
| `max_seconds` | `max_seconds` | `pt_emcee`, `transdim_pt_emcee` |
| `max_evals` | `max_evals` | `pt_emcee`, `transdim_pt_emcee` |
| `rhat_max` | `rhat_threshold` (and `convergence_stop = true`) | `pt_emcee`, `transdim_pt_emcee` |
| `ess_min` | `tail_ess_threshold` (and `convergence_stop = true`) | `pt_emcee`, `transdim_pt_emcee` |
| `check_every` | `diag_every` (steps between diagnostics) | `pt_emcee`, `transdim_pt_emcee` |
| `logz_tol` | `dlogz` (`dlogz_batch` for `nested_dynamic`) | `nested`, `nested_ins`, `daedalus`, `nested_dynamic` |

A field given together with the engine option it maps to, with a different
value, is an error. The summary's `"stopped"` says how a run ended; see
[Stopping a run early](samplers.md#Stopping-a-run-early).

---

## What comes back

Every entry point returns `(; chains, log_z, summary)`.

`summary` is a plain `Dict{String,Any}`, JSON-able, with:

| key | contents |
|---|---|
| `"op"` | which entry point ran |
| `"status"` | `"ok"`, or `"railed"` — see below |
| `"log_z"` | marginal likelihood (`NaN` where the engine gives none) |
| `"elapsed_sec"` | wall time |
| `"stopped"` | how the sampler ended: `"steps"`, `"converged"`, `"interrupted"`, `"requested"`, `"max_seconds"` or `"max_evals"` (PT ensembles; with `"stopped_at_step"`, `"n_steps"`, `"n_draws_kept"` and, when a stop file was watched, `"stop_file"`) |
| `"params"` | per-parameter median and credible intervals |
| `"derived"` | physical quantities — masses, radii, separations, equilibrium temperatures |
| `"output_dir"` | present when you passed one |

`chains` is `nothing` for point estimators (`map`) and for `fit_tomography`.
Engine-specific extras (acceptance rates, occupancy, evidence breakdowns) are
merged in on top.

**The railed-MAP guard.** If the MAP lands against a prior bound, `status`
becomes `"railed"` and `"error"` names the offending parameters. That is a
**failed fit reported as a failure**, not a result with a caveat — a posterior
pressed against a bound is telling you the bound is wrong, and the median it
reports is meaningless. Do not read past it. Two exceptions: a full-circle
angle (its bounds are a seam, not an edge) and a jitter at its lower bound (a
jitter can be zero; see `jitter_names`).

**Saving.** Pass `output_dir` and the chains are written to `chains.nc`
alongside the data and evidence, ready to reload for plotting without
refitting. See [Diagnostics & I/O](diagnostics.md).

---

## Astrometry references

`IADData` does not cross a socket well — it is a struct of parallel arrays plus
scan geometry, and shipping it as JSON is both enormous and a second copy of
the reader's conventions waiting to drift. So `fit_astrometry` accepts a
**reference** and resolves it server-side with the same code path a Julia user
would call:

```julia
fit_astrometry(iad = Dict("catalogue" => "gaia_dr4",
                          "source_id" => 1457486023639239296),
               priors = Dict(
                   "plx"   => Dict("type" => "normal", "mu" => 13.628, "sigma" => 0.021),
                   "M_pri" => Dict("type" => "fixed",  "value" => 0.644)))

fit_astrometry(iad = Dict("catalogue" => "hipparcos", "hip" => 27321))
```

Supported catalogues are `gaia_dr4` (also `gaia_epoch`, `dr4`) and
`hipparcos` (also `hip`, `iad`). A `gaia_dr4` reference is fetched from the
ESA archive and cached ([Gaia DR4 epoch data](gaia_dr4.md)); a `"path"` key, or
`NEREUS_GAIA_DR4_XML`, reads a local file instead (a path that is not a file is
an error), and `"release" => "prerelease"` reads the June 2026 pre-release. `resolve_astrometry(spec)` does this standalone,
and passing an `IADData` straight through works too.

Two per-instrument options ride on the same reference. `"jitter"` (default
`true`) gives that instrument a `sigma_iad_<name>` along-scan jitter (mas);
`"jitter" => false` opts it out. A raw `IADData` gets `IAD` (or `IAD1`,
`IAD2`, ... when several are merged). `"clip_outliers" => true`, off by default, (or a number of σ) runs
`clip_transit_outliers` on it, which drops CCD abscissae that disagree
with their own field-of-view transit and reports them in the result's
`iad_outliers`. `<name>` is `GaiaDR4_<source_id>` / `HIP<hip>`, or the spec's
`"instrument"`:

```julia
fit_astrometry(iad = Dict("catalogue" => "gaia_dr4", "source_id" => 1457486023639239296,
                          "instrument" => "DR4",
                          "clip_outliers" => true))      # → sigma_iad_DR4
```

From the prior, a jitter as large as the reflex is the cheaper way up the
likelihood, and a fit can settle there instead of on the orbit (HD 114762, RV +
DR4). The PT ensemble engines (`pt_emcee`, `transdim_pt_emcee`,
`pt_whitening`) therefore hold every `sigma_iad_<name>` at 0 for at least the
first half of burn-in, which is the unjittered fit, and let it go once that fit
has stopped climbing; the engine option
`burnin_hold = false` turns that off (`burnin_hold` in `docs/JOB_CONFIG.md`).

> **Always give `fit_astrometry` an informative parallax.** The abscissae
> constrain the product a₀ ∝ M_sec·ϖ and are blind to its factorisation, so
> the parallax prior *is* the mass scale. The default without one is four
> decades wide, which is no scale at all. See
> [Data models](data.md) and [the solution ladder](solution_ladder.md).

---

## Worked shapes

**Multi-instrument RV, two planets, explicit sampler:**

```julia
res = fit_rv(Dict("HARPS" => (t = t1, rv = v1, rv_err = e1),
                  "HIRES" => (t = t2, rv = v2, rv_err = e2));
             planets = 2, trend_order = 1,
             engine = Dict("engine" => "pt", "options" => Dict("n_rounds" => 12)),
             output_dir = "out/two_planet")
```

**Trans-dimensional search with a noise menu:**

```julia
res = fit_rv(rv; planets = 0:4,
             noise = default_noise_menu(data).noise_models,
             engine = "transdim_pt_emcee")
```

**Joint RV + astrometry — the `M sin i` → `M` break:**

```julia
res = fit_joint(Dict("source" => "RV", "data" => rv),
                Dict("source" => "AS", "iad" => iad,
                     "parallax" => NormalPrior(25.36, 0.30), "m_pri" => 0.83);
                planets = 1)
```

`fit_joint` requires two or more channels on purpose: for a single technique
the dedicated entry point has a clearer signature and better defaults.

**Rossiter–McLaughlin, ARoME kernel:**

```julia
res = fit_rm(rv = rv, phot = phot, flavour = :arome,
             star = Dict("M_s" => 1.1, "R_s" => 1.3))
```

**Doppler tomography:**

```julia
r = fit_tomography(nights; P = 2.83, a_Rs = 5.6, inc = 1.48,
                   vsini = 95.0, T14 = 0.16)
r.summary["lambda_deg"], r.summary["p_value"]
```

---

## Where to go next

- [Quick start](quickstart.md) — `build_target` + a sampler, the level below this one
- [Worked examples](examples.md) — the `run_job` config route, ten complete fits
- [Samplers](samplers.md) — what the seventeen engines are and when to use each
- [Obliquity](obliquity.md) — RM flavours and Doppler tomography in detail
- [Data models](data.md) — the astrometry containers and the Gaia DR4 reader
- [Solution ladder](solution_ladder.md) — 5p/7p/9p model selection on epoch astrometry
