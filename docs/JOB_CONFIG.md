# Nereus job config

A single JSON file (or an in-memory `Dict`) fully describes a Nereus fit.
`Nereus.run_job` is the one canonical entry point — the Dockerised batch
workers, the Python (`juliacall`) callers, and the CLI all go through it.
This page is the authoritative schema reference; it is meant to be enough to
wire Nereus into a production pipeline (exoautomata) without reading the
Julia source. Every field, option, sampler, noise model, and plot named here
exists in `src/runner.jl` (and the modules it dispatches into).

Run via:

```bash
julia --project=/path/to/Nereus.jl \
      -e 'using Nereus; Nereus.run_job(ARGS[1])' \
      /work/in/config.json
```

Two call forms (`src/runner.jl:10-12`):

```julia
run_job("/path/to/config.json")   # reads + parses JSON from disk
run_job(config::AbstractDict)      # accepts a pre-built dict, arrays inline
```

Both write `summary.json`, `chains.nc`, and the plot tree into `output_dir`
**and** return the `summary` dict, so `juliacall` callers can skip disk
entirely. Keys may be JSON strings or Julia `Symbol`s interchangeably
(`_has`/`_get`, `src/runner.jl:239-250`).

Outputs land in `output_dir/`:

```
output_dir/
├── chains.nc                  # MCMCChains NetCDF (always)
├── summary.json               # machine-readable contract (always)
├── progress.jsonl             # pt_emcee: one JSON line per convergence check, during the run
├── ppc.png / ppc.json         # posterior predictive check (default on)
├── detection_limits.png       # K_lim(P) curve (PT samplers, when P explored its prior)
├── detection_limits_mass.png  # true-mass 95%/99.7% limits for an astrometric slot (M_J)
├── detection_limits.nc        # per-bin K/mass arrays sidecar
├── tables/                    # science tables (fitted/derived, multi-format)
│   ├── fitted.{json,csv,ecsv,dat,tex}
│   └── derived.{json,csv,ecsv,dat,tex}
└── plots/                     # all figures (configurable)
    ├── corner_K<k>.png        # one corner per planet slot (its parameters)
    ├── corner_noise.png       # one corner of the noise model (jitters, GP hyperparameters, …)
    ├── models/                # rv_timeseries, pm_phasefold, rm_anomaly, …
    ├── posteriors/            # raw/, parameters/, histograms/
    ├── traces/
    └── transdim/occupancy.png
```

There is no single `corner.png`: the `corner` plot kind writes one corner per
planet and one for the noise model. A group with fewer than two parameters gets
no corner, per-transit TTV shifts are in none, and on a trans-dimensional chain
a planet's corner holds only the draws in which it is live.

`run_job` exits 0 on success. Any uncaught exception during the fit writes
`{"status":"failed","error":…,"traceback":…}` to `summary.json` **and**
rethrows (non-zero exit) so the dispatcher can pick it up
(`src/runner.jl:218-225`). The auxiliary stages (PPC, detection limits, LOO,
fit-health) are **fail-soft**: they record a `"failed"`/`"skipped"` entry in
the summary and never abort the job.

> **Version**: `version` is a free-form label, not a schema number. The runner
> does not validate it and echoes it as `summary.config_version` (default `"1.0"`).
> The Nereus release that wrote a run is in `summary.provenance.nereus_version`.

---

## Job kinds

For joint Hipparcos IAD / Gaia DR4 data, the top-level `astrometry` block
controls reduction and the optional proper-motion frame nuisance:

```json
"astrometry": {
  "hip_reduction": "2007",
  "hip_frame_offset": true
}
```

`hip_frame_offset` is **false/absent by default** (bitwise legacy chains).
`true` uses a zero-mean Gaussian with 0.25 mas/yr per-axis sigma. A per-star
prior is `{"mean_pmra":0.1,"mean_pmdec":-0.2,"cov":[[0.04,0.01],[0.01,0.09]]}`;
these numbers are illustrative inputs, not a calibration. The mean is raw
Hipparcos minus DR4 in `(μα*, μδ)`, mas/yr, covariance in (mas/yr)². The
nuisance is added only to Hipparcos rows, analytically integrated with its
normalization, and adds no chain coordinates.

A global input can instead be
`{"model":{"epsilon0":[0,0,0],"omega":[0.1,0.2,-0.1],"sigma":[0.25,0.25]}}`.
Set `star.ra_deg` and `star.dec_deg` (ICRS degrees; `ra`/`dec` aliases also
work). `omega` defines the active field `ω×r` in mas/yr; constant `epsilon0`
is absorbed by position origins and does not affect PM. Replace `sigma`
with `cov` for a coefficient covariance (3×3 for spin alone). Optional
`model.vsh.terms` uses ordered `{kind,l,m,re,im}` entries, degrees 1–10.
See the [data guide](src/data.md#hipparcosgaia-proper-motion-frame-offset)
for equations, signs, VSH normalization and covariance ordering. No HGCA or
EDR3 frame calibration is automatically used.

`hip_reduction` is `"2007"` (default), `"1997"`, or `"composite"` and applies
to Hipparcos `data.iad` blocks. ESA 1997 records are fetched and cached;
`"iad_1997_path":"/path/H107122.html"` in that data block provides a local
record. Only 5/X solutions are supported. Composite uses
`L_1997^0.6 L_2007^0.4` before marginalization, with separate position origins
and `_1997`/`_2007` jitter names, shared PM/parallax and one frame nuisance.
It approximates combining the reductions; it does not reproduce HGCA's
catalogue covariance combination or inter-reduction correlations.

By default a config describes a **fit**: `run_job` builds the model from
`data`/`model`/`priors` and runs the sampler in `sampler`. That is everything
documented below.

An **obliquity fit** (RM velocities, the Doppler shadow, or both) is a fit
like any other: its RM nights and line-profile stacks are the `data` blocks
`rm_nights` and `tomography`, and a `model.obliquity` block (in place of
`max_kplanet` / `planet_modes`) states the fit kind and the model options. It
runs through the same samplers, checkpoints and resumes the same way, and
writes the same `chains.nc` and `summary.json`. The schema, the standard
priors and a complete example are in
[docs/src/obliquity_jobs.md](src/obliquity_jobs.md).

One alternative kind exists:

### `"kind": "tomography"`

Doppler tomography — recover the sky-projected obliquity λ from the planet's
shadow in the stellar line profile. It is dispatched **before** the normal
config validation, because it is not a sampler job and has none of the fields
that validation requires. There is no TOMO source flag and no tomographic
likelihood: the estimator is a matched filter over λ against the shadow track
predicted by the transit geometry, with significance from a null distribution
built by scrambling the in-transit frames. It therefore takes **no `sampler`
block** — passing an engine is a category error.

```jsonc
{
  "kind": "tomography",
  "output_dir": "/work/out",               // REQUIRED
  "orbit": {                               // REQUIRED; all but vsys are mandatory
    "P":     2.827969,                     // days
    "a_Rs":  6.8103,
    "inc":   1.4598,                       // RADIANS
    "vsini": 25.862,                       // km/s
    "T14":   0.10917,                      // days; sets which frames are in transit
    "vsys":  18.93                         // km/s (default 0.0)
  },
  "nights": [                              // REQUIRED; one entry per transit night
    {
      "profiles": [[...], [...]],          // n_time x n_velocity, list of rows
      "vgrid":    [...],                   // km/s, length n_velocity
      "times":    [...],                   // length n_time
      "Tc":       2460500.50000,           // THIS night's own measured mid-transit
      "bervs":    [...]                    // km/s; required for pooling across weeks
    }
  ],
  "options": { "n_null": 300, "n_lambda": 721 }
}
```

Two traps worth stating plainly, both of which silently destroy the signal
rather than erroring:

* **`Tc` is per night, not per system.** Pooling several transits folded on a
  single ephemeris smears the shadow away.
* **Every night's profiles must share a sign convention.** A DRS CCF is a dip
  (`ccf/continuum`) while a mask-CCF built by accumulating line depth peaks;
  mixing the two makes one night subtract from the others. Convert dips with
  `(continuum - ccf)/continuum` before pooling.

Returns the usual `summary.json` in `output_dir`, with `lambda_rad`,
`lambda_deg`, `score`, `p_value`, `n_nights`, `n_null`, and the full
`lambda_scan_deg` / `lambda_scan_score` arrays so the landscape can be plotted
rather than a single number trusted.

---

## Schema

```jsonc
{
  "version": "1.0",                      // echoed to summary.config_version (default "1.0")
  "seed":   42,                            // RNG seed; controls every sampler (default 1)
  "output_dir": "/work/out",               // REQUIRED
  "n_threads": null,                       // logged only; actual threading honours
                                           //   JULIA_NUM_THREADS (src/runner.jl:82-85)
  "timeout_sec": 3600,                     // optional wall-clock watchdog (see below)
  "stop_file": "/work/out/STOP",           // optional; a file whose appearance ends pt_emcee /
                                           //   transdim_pt_emcee at the last recorded step (see below)

  // ---- Star (NamedTuple; src/runner.jl:1016-1040) --------------------
  "star": {
    "M_s": 1.02,                           // M_sun. Needed for stability != none,
                                           //   astrometry, RM modes, and derived masses
    "R_s": null,                           // R_sun. Needed for transit fits + RM modes
    "T_eff": null,                         // K. Drives T_eq / insolation / TSM / ESM in `derived`
    "J_mag": null, "K_mag": null,          // 2MASS J / Ks; explicit values override catalogue lookup
    "photometry_offline": false,           // cached 2MASS only when true; default inherits NEREUS_OFFLINE
    "hip_id": null,                        // optional target identity for 2MASS lookup
    "ra_deg": null, "dec_deg": null,       // Gaia DR3-epoch ICRS degrees; unique match within 1 arcsec
    "Ab": 0.3,                             // Bond albedo (default 0.3), for T_eq
    // 1σ uncertainties of M_s, R_s, T_eff. The derived table draws the star
    // per posterior sample from these, so they are IN the derived error bars
    // (masses, radii, densities, a, T_eq, ...). One left out is ASSUMED --
    // 10% of M_s, 5% of R_s, 150 K -- and flagged in run_info.stellar:
    //   "M_s": {"value": 1.02, "sigma": 0.05, "assumed": false}
    // Must be finite and >= 0; 0 holds that quantity fixed.
    "sigma_M_s": null,                     // M_sun
    "sigma_R_s": null,                     // R_sun
    "sigma_T_eff": null,                   // K
    // Optional inputs to derived rows (see "derived" below). `distance_pc` (pc) and
    // `trend_sep_arcsec` (imaging separation, arcsec) give the Torres (1999) RV-trend
    // bound `trend_Mc_min_torres`. `separation_epoch` is the epoch (same time system as
    // the data) at which `sep_mas_k<n>` is evaluated; default is the
    // data's reference epoch (`data.t_ref`, the median RV epoch).
    "distance_pc": null, "trend_sep_arcsec": null, "separation_epoch": null,
    // Gaia DR3 parallax at runtime, for the default `plx` prior of an
    // astrometric fit. `gaia_id`: the DR3 source_id (integer, digits, or
    // "Gaia DR3 <id>"). `name`: a Simbad-resolvable name, mapped to its DR3
    // source_id (`gaia_id` wins if both are given). Queried only when a
    // planet has astrometry AND `priors.plx` is absent; a failed query stops
    // the job. Prior: Gaussian at the raw DR3 parallax (no zero-point
    // correction), +-10 sigma truncated, ahead of the HGCA/G23H value.
    // Recorded in summary.star.gaia. Cached under $NEREUS_DATA_CACHE/gaia.
    "gaia_id": null,
    "name": null                          // also used to resolve missing J / Ks
  },

  // ---- Time base -----------------------------------------------------
  // Every time is full BJD_TDB. A data block or a Tp/Tc prior given on
  // another base declares it: "time_format": "mjd" | "rjd" | "btjd" | "bkjd"
  // | "hjd_utc" | "hjd_tdb" (HJD needs "star": {"ra": deg, "dec": deg}).
  // A photometry block with "instrument"/"source" TESS, Kepler or K2 reads
  // reduced values as that mission's time. Undeclared reduced times are refused.
  // ---- Data (at least ONE of these; src/runner.jl:574-663) ----------
  "data": {
    "t_ref": 2459000.0,                    // optional, full BJD_TDB: the epoch the Mo / Tp anchors and
                                           //   the RV trend are measured from. Omit it for the median
                                           //   data time (RV, else photometry, else astrometry). Set it
                                           //   to carry Mo priors from one data set's posterior to
                                           //   another's, where the median epoch differs. phic has its
                                           //   own epoch, model.parametrization.t_ref_c.
    "rv": {                                // omit for transit-only / astrometry-only
      // EITHER a CSV file …
      "csv": "/work/in/rvs.csv",
      "time_col":  "bjd",                  // default "bjd"
      "rv_col":    "rv",                   // default "rv"
      "err_col":   "rv_err",               // default "rv_err"
      "inst_col":  "instrument",           // default "instrument"
      "indicator_cols": ["bis", "fwhm"]    // optional activity indicators; a matching
                                           //   "<col>_err" column (e.g. bis_err) is read
                                           //   as that indicator's 1σ (ActivityGP needs it)
      // … OR an inline `values` block (mutually exclusive with `csv`):
      // "values": {
      //   "bjd": [...], "rv": [...], "rv_err": [...], "instrument": ["HARPS", ...],
      //   "bis": [...], "bis_err": [...],   // any extra key is an indicator;
      //   "fwhm": [...], "fwhm_err": [...]  //   "<name>_err" w/ matching "<name>" = its error
      // }
    },

    "transit_photometry": [                // list of per-instrument light curves
      {
        "csv": "/work/in/sector33.csv",
        "time_col":   "bjd",               // default "bjd"
        "flux_col":   "flux",              // default "flux"
        "err_col":    "flux_err",          // default "flux_err"
        "instrument": "TESS_S33",          // default "TESS"
        "exposure_time": 120.0             // SECONDS (default 120 = TESS 2-min); used for
                                           //   finite-exposure supersampling
        // OR inline: "values": { "bjd": [...], "flux": [...], "flux_err": [...] }
      }
    ],

    "iad":  { "hip_id": 24205 },           // Hipparcos IAD: hip_id auto-fetch OR `values`
    "gost": {                              // Gaia GOST scan plan: ra/dec auto-fetch OR `values`
      "ra_deg":  86.5735,
      "dec_deg":  1.2117,
      "from": "2014-07-26T00:00:00",       // default 2014-07-26 (Gaia start)
      "to":   "2025-01-15T00:00:00"
    },
    "hgca":      { "fits": "/work/in/HGCA_vEDR3.fits", "hip_id": 24205 },  // Brandt eDR3 HGCA, OR `hip_id` alone, OR `values`
    // "hip_scans": false,             // Hipparcos scans of the HGCA Hipparcos epoch: default fetched by hip_id; false = instantaneous
    "relastrom": { "csv": "/work/in/relastrom.csv" },             // direct-imaging, OR `values`
    "gaia_dr3":  { "params": [86.5, 1.2, 35.2, 12.1, -5.4],       // [α, δ, ϖ, μα*, μδ]
                   "cov": [[/* 5×5 */]], "t_ref": 2016.0 },
    "gaia_dr4":  { "dr3_source_id": 3937211745905473024,          // OR "source_id" (DR4); fetched + cached at run time
                   "epoch_astrometry": true, "epoch_rv": true },  // see docs/src/gaia_dr4.md
                                         // "local_dir" / "epoch_astrometry_path" / "epoch_rv_path": local files, no network

    "transit_times": [                     // measured mid-transit times, one block per planet
      {
        "planet": 1,                       // 1-based slot; its mode must contain PM
        "name": "WASP-12 b",               // optional label
        "time_system": "BJD_TDB",          // REQUIRED; anything else is refused
        "values": {
          "epoch":  [0, 1, 2, 870],        // integer cycle labels (only differences are read)
          "tc":     [2457010.512, 2457011.603, 2457012.694, 2457958.007],   // BJD_TDB
          "tc_err": [0.0003, 0.0004, 0.0003, 0.0002],                       // days, 1σ, > 0
          "source": ["ETD:123", "ETD:124", "EXOCLOCK:9", "TESS:S45"],
          "use":    [true, true, true, true]      // optional per-point mask
        },
        "reference_ephemeris": { "t0": 2457010.512, "period": 1.0914203, "epoch_zero": 0 },
                                           // or null; provenance only, never read by the fit
        "exclude_sources": ["ETD"],        // optional: drops "ETD" and every "ETD:..." point
        "jitter": false,                   // optional: true adds sigma_tt_k<planet> (days)
        "photometry_overlap": "drop"       // optional: "drop" (default) | "keep"
      }
    ]
  },

  // ---- Model (src/runner.jl:1079-1216) -------------------------------
  "model": {
    "max_kplanet": 2,                      // REQUIRED. Max planet slots
    // planet_modes: one entry per slot (default = max_kplanet × "RV_ONLY").
    // VALID modes (src/runner.jl:276-286,1061-1077):
    //   RV_ONLY        — RV only
    //   PM_ONLY        — transit photometry only
    //   RVPM           — RV + photometry
    //   RVAS           — RV + astrometry
    //   AS_ONLY        — astrometry only; implied K sets mass, zero RV/transit contribution
    //   RVPMAS         — RV + photometry + astrometry
    //   RVPM_RM        — RVPM + Rossiter-McLaughlin (Hirano+ 2011)   [adds v_sin_i_star, lambda_k<k>]
    //   RVPMAS_RM      — RVPMAS + RM (Hirano)
    //   RVPM_RM_R      — RVPM + Reloaded RM (Cegla+ 2016)            [same params; accurate at high rr]
    //   RVPMAS_RM_R    — RVPMAS + Reloaded RM
    //   RVPM_TTV       — RVPM + free per-transit TTV offsets (ttv_k<k>_t<i>)
    //   RVPMAS_TTV     — RVPMAS + free TTV offsets
    //   PM_TTV         — photometry-only + free TTV offsets
    //   RVPM_RM_TTV    — RVPM + RM + free TTV offsets
    //   RVPM_TTV_NB    — RVPM + N-body-predicted TTVs (no free offsets; ≥2 NB planets)
    //   RVPMAS_TTV_NB  — RVPMAS + N-body-predicted TTVs
    //   BINARY_RV      — SB2 double-lined binary orbit, RV only              [slots K_A_k<k>, K_B_k<k>]
    //   BINARY         — SB2 double-lined binary + astrometry (absolute masses) [+ inc_k<k>, Omega_k<k>, f_light]
    //   See "SB2 double-lined binaries" below for the component RV column + derived masses.
    "planet_modes": ["RV_ONLY", "RVAS"],

    "parametrization": {                   // src/runner.jl: _KNOWN_PARAMETRIZATIONS, _build_model
      "mass": "K_driven",                  // K_driven | M_sec_driven | a_driven
      "time": "phic",                      // phic (default) | Mo | Tp | Tc. Tp/Tc: keep the prior within one period.
                                           //   phic: transit phase 2π(Tc − t_ref_c)/P, one period at
                                           //   every P; Tc, Tp and Mo (Mo_deg) are reported as derived
                                           //   quantities. The default because Mo has a low-e ridge
                                           //   with ω (the data pin λ = Mo + ω) that biases e; φ_c is
                                           //   π/2 − λ there. Same posterior: uniform φ_c ≡ uniform Mo.
                                           //   Omitted with priors on one anchor (e.g. Mo_k1): that anchor.
      "t_ref_c": 2459000.0,                // phic only: the epoch φ_c is measured from. Omit it to
                                           //   use the 1/σ²-weighted mean photometric time, moved to the nearest
                                           //   photometric time if it is >1 d from all of them (else data t_ref)
      "ew":   "sesinw",                    // sesinw | ew
      "geom": "b_rr",                      // b_rr only. The library also has :r1r2 (Julia API), which
                                           //   run_job's validation does not accept; "b_r" passes the
                                           //   validation but ParametrizationConfig rejects it.
      "density": "rho_circ",               // rho_circ (default) | rho_star. A transiting planet with a free
                                           //   eccentricity samples rho_circ_k<k> = ρ⋆·g³,
                                           //   g = (1 + e sin ω)/√(1 − e²), the density its transit
                                           //   measures, and ρ⋆ or (e, ω) become derived; same posterior
                                           //   (see parametrizations.md). "rho_star" samples ρ⋆ and (e, ω)
                                           //   as before. Inert with no such planet. pt, transdim_pt_emcee,
                                           //   moms, daedalus, rjmcmc and ess run in ρ⋆ / (e, ω) whatever
                                           //   this says, and their chains carry those columns.
      "marginalize_gamma": false,          // analytic γ marginalisation (default false)
      "use_rho_s": false                   // sample stellar density ρ⋆ instead of deriving
                                           //   a/R★ from M_s×R_s (default false). ρ⋆ is what
                                           //   transits actually constrain — the standard
                                           //   transit parametrization. ρ⋆ is in SOLAR units
                                           //   (ρ⋆/ρ☉, ρ☉ = 1.4098 g/cm³, from the nominal M☉ and R☉), as are its prior
                                           //   and the fitted table's `rho_s` (unit "rho_sun");
                                           //   the derived `rho_star_transit_k<n>` is g/cm³.
                                           //   Enabling auto-adds a
                                           //   LogUniform(0.001,100) ρ⋆ prior; override with
                                           //   an informative one via external_priors
                                           //   ExternalPrior(:rho_s, NormalPrior(...), false)
    },

    "trend_order": 0,                      // RV systemic γ trend: 0 | 1 | 2 (src/runner.jl:433-437,1167)
    "phot_trend_order": 0,                 // photometric baseline order: 0 | 1 | 2 for every
                                           //   instrument, or {"PEST": 1, "TESS": 0} per instrument
                                           //   (unlisted: none) → params phot_c<p>_<inst>; x is
                                           //   each offset group's own time, scaled to [-1, 1]
    "stability": "none",                   // none | amd | gladman | mardling_aarseth | ma01
    // companion_light: light of a single-lined astrometric companion in the photocentre
    //   (absolute astrometry only; see "Luminous single-lined companions" below).
    //   "ms" (default) | "dark" | one entry per planet | {"k1": entry}; entry =
    //   "ms" | "dark" | {"beta": 0.02} | {"dG": 4.3} | {"beta": "free"} | {"dG": "free"}
    //   | {"mode": "ms", "min_mass": 0.08}
    "companion_light": "ms",
    "dr4_transit_jitter": false,           // opt-in shared along-scan offset per DR4 FoV transit (mas)
    // sharing: instruments (series) that share ONE parameter. See "Shared parameters" below.
    "sharing": { "sigma": [["FEROS_EXPRESS", "FEROS_EXPRESS_2022"]] },

    // ttv_backend: consulted only for *_TTV_NB modes (src/runner.jl:1195-1198)
    "ttv_backend": "ttvfaster",            // ttvfaster (default) | nbody
                                           //   ttvfaster: Agol & Deck 2016 1st-order, autodiff-clean
                                           //   nbody:     NbodyGradient.jl (AHL21); strips Duals →
                                           //              use a gradient-free sampler
    // ttv_n_transits / ttv_epochs: the free per-transit offsets of *_TTV modes
    //   (see "Free TTV offsets" below). Keys are 1-based planet indices as
    //   strings. Transits are numbered from planet k's first observed one (0),
    //   under every time anchor.
    //   ttv_n_transits: N → ttv_k<k>_t1..tN on transits 0..N−1.
    //   ttv_epochs: a strictly increasing list → ttv_k<k>_t<I> on transit
    //     list[I]; every other transit has no offset. For sparse transit times.
    //   One key per planet (both is an error); an empty dict names no planet.
    //   A *_TTV planet named by neither gets one offset per observed transit
    //   when it has transit times, and none (a linear ephemeris, with a
    //   warning) when it has photometry only.
    "ttv_n_transits": { "1": 30 },
    "ttv_epochs": { "2": [0, 17, 18, 412, 2950] },

    // ---- external_priors: priors on DERIVED (non-sampled) quantities ----
    // `priors` above keys on sampled slots; these act on values computed FROM
    // them, so they cannot be expressed there.
    //   quantity: "ecc"    — eccentricity, per planet
    //             "rho_s"  — stellar density, global
    //             "K"      — K₁ in m/s, per planet, derived from M₂, M₁, P, e and
    //                        sin i under mass = "M_sec_driven" / "a_driven" (refused
    //                        under K_driven, where K_k<k> is sampled: use `priors`).
    //                        A published K₁ sets the mass function of a Gaia-epoch,
    //                        astrometry-only fit, where M₁ and M₂ are otherwise
    //                        degenerate along the photocentre amplitude.
    //             "q"      — mass ratio M₂/M₁ (= K₁/K₂), per planet; K_A/K_B on an SB2
    //   per_planet defaults from the quantity (true for ecc, K and q, false for
    //   rho_s); "planet": k restricts a per-planet prior to planet k (default all).
    // The ecc prior is not cosmetic on a sparse, activity-contaminated RV:
    // uniform sesinw/secosw implies p(e) ∝ e, which rails e → 1.
    //             "joint_normal" — a correlated Gaussian over SAMPLED parameters,
    //               e.g. a previous posterior's mean and covariance. `cov` is a list
    //               of rows. It REPLACES the listed parameters' own priors (their
    //               marginal log-priors are subtracted), so keep their prior bounds
    //               wide enough to hold it. A full-circle angle (Mo, phic, Omega) enters
    //               through its residual wrapped into (−π, π]. The names must be
    //               sampled parameters of the model, each in at most one joint prior.
    "external_priors": [
      { "quantity": "ecc",
        "prior": { "type": "NormalPrior", "args": [0.0, 0.3] },
        "per_planet": true },
      { "quantity": "K", "planet": 1,
        "prior": { "type": "NormalPrior", "args": [21.3, 0.4, 0.0, 1e4] } },
      { "quantity": "q", "planet": 1,
        "prior": { "type": "NormalPrior", "args": [0.62, 0.02, 0.0, 1.0] } },
      { "quantity": "joint_normal",
        "names": ["P_k1", "K_k1", "sesinw_k1", "secosw_k1", "phic_k1"],
        "mean":  [360.2, 41.3, 0.12, -0.31, 1.05],
        "cov":   [[0.25, 0.01, 0.0,    0.0,     0.0  ],
                  [0.01, 0.64, 0.0,    0.0,     0.0  ],
                  [0.0,  0.0,  0.0025, 0.0,     0.0  ],
                  [0.0,  0.0,  0.0,    0.0016, -0.0019],
                  [0.0,  0.0,  0.0,   -0.0019,  0.0036]] }
    ]
  },

  // ---- Priors — per-parameter overrides (src/runner.jl:1244-1252) ---
  // Keys are Nereus parameter names; anything not listed gets its default prior.
  //   Per-planet:  P_k1, K_k1, sesinw_k1/secosw_k1 (or e_k1/w_k1), Tp_k1/Tc_k1/Mo_k1/phic_k1,
  //                b_k1, rr_k1, inc_k1, Omega_k1, M_sec_k1, a_k1, …
  //   RM:          v_sin_i_star (m/s; default LogUniformPrior(500,100000)),
  //                lambda_k1 (rad; default UniformPrior(-π, π))   — src/default_priors.jl:447,487
  //   Systemic:    plx, M_pri, trend_1, trend_2
  //                M_pri exists with an astrometric planet, and in an RV-only model under
  //                mass = a_driven or M_sec_driven when a prior on it is given (the
  //                likelihood reads M★ there). Under K_driven an RV-only model does not
  //                read it: the prior is dropped with a warning, and derived masses use
  //                star.M_s ± star.sigma_M_s.
  //   Per-instrument: gamma_<inst>, jitter_<inst>, offset_<inst>, … (suffix = instrument name)
  // VALID prior types (src/priors.jl:458-474, src/runner.jl:1230-1240): the constructor
  //   names UniformPrior, LogUniformPrior, ModJeffreysPrior, HalfCauchyPrior, NormalPrior, FixedPrior,
  //   SinePrior, BetaPrior, WrappedUniformPrior, or any alias, case- and separator-
  //   insensitive: "normal" | "gaussian" | "norm", "uniform" | "flat", "log_uniform" |
  //   "halfcauchy" / "half_cauchy" (args [scale] or [scale, upper]),
  //   "jeffreys", "truncnorm" (args [mu, sigma, lo, hi]), "fixed" | "dirac", ...
  //   Full table: docs/src/priors.md, "Prior names".
  "priors": {
    "P_k1":         { "type": "LogUniformPrior",  "args": [1.0, 1000.0] },
    "K_k1":         { "type": "ModJeffreysPrior", "args": [1.0, 1000.0] },
    "plx":          { "type": "NormalPrior",      "args": [35.25, 1.02, 5.0, 70.0] },
    "v_sin_i_star": { "type": "LogUniformPrior",  "args": [500.0, 50000.0] },
    "M_pri":        { "type": "FixedPrior",       "args": [1.02] }
  },

  // ---- Noise models (src/runner.jl:1265-1351) -----------------------
  // VALID kinds (src/runner.jl:303,1266-1286):
  //   CeleriteRotation, CeleriteSHO, CeleriteRotationFM17  — celerite GPs (channel + instruments)
  //   ActivityDecorrelation                                — linear indicator decorrelation (MeanModifier)
  //   ARModel, MAModel                                     — autoregressive / moving-average noise (channel)
  //   ActivityJitter                                       — extra activity jitter term (MeanModifier)
  //   ActivityGP                                           — joint RV+indicator GP (channels)
  //   IndicatorFloor                                       — always-on floor on the indicator
  //     channels (channels + kernel: "white" | "qp"). REQUIRED for a fair fixed-config
  //     comparison between a mean model (AD) and ActivityGP: the GP scores the indicator
  //     channels and a mean model does not, so without a floor the two log Z values are
  //     computed on different data and are not comparable.
  //   ErrorScale, NightlyOffset, HarmonicBlock, StudentT, MaternGP
  // `channel`/`instruments` are injected ONLY into constructors that accept them;
  // a non-"rv" `channel` or an `instruments` list on a model that has no such
  // field (ErrorScale, ActivityDecorrelation, ActivityJitter, ...) is a hard
  // error, as is an instrument the model's channel does not have. On "phot" the
  // GPs (CeleriteSHO, CeleriteRotation[FM17], MaternGP; global, or per light
  // curve via `instruments`), NightlyOffset, HarmonicBlock, ARModel/MAModel and
  // StudentT act; ErrorScale is RV only.
  // `label` (optional, unique string): a name `transdim.toggleable` and
  // `transdim.noise_exclusion_groups` can use instead of the 1-based index.
  "noise_models": [
    { "kind": "CeleriteRotation", "channel": "rv", "instruments": [], "kwargs": {} },
    { "kind": "ActivityDecorrelation", "channel": "rv",
      "instruments": ["HARPS"], "kwargs": { "indicators": ["bis"] } },
    // ActivityGP: needs per-indicator errors in the rv data (bis_err/fwhm_err).
    { "kind": "ActivityGP", "instruments": ["HARPS", "FEROS"],
      "kwargs": { "channels": ["bis", "fwhm"], "use_derivative": true } }
  ],

  // ---- Noise menu (ALTERNATIVE to noise_models; src/runner.jl) -------
  // Server-built default noise menu for trans-dim NOISE-MODEL SELECTION.
  // Mutually exclusive with `noise_models`: the menu BUILDS the model list
  // (ErrorScale + CeleriteRotation + ActivityDecorrelation(lin) + ActivityGP
  // + always-on IndicatorFloor) AND the single exclusion group (white XOR
  // correlated XOR decorrelation — one winner), and wires
  // `transdim.toggleable` / `transdim.noise_exclusion_groups` automatically.
  // For any other menu (e.g. a per-light-curve photometric one) list the
  // models in `noise_models` and reference them from `transdim` (below).
  //
  // `indicators` — WHICH activity channels the menu's indicator-driven
  //   members (AD / ActivityGP / IndicatorFloor) use. Default: every
  //   indicator channel present in the RV data block. Not every indicator
  //   correlates with the RVs on every target, and a non-correlating
  //   channel is pure leak surface — a near-commensurate indicator (e.g.
  //   BIS at P_rot/2 ≈ P_orb) can absorb planet amplitude through its
  //   regression coefficient (measured on HD 18599: 4 m/s of planet-phase
  //   power in the AD term, K biased 11 → 8.8). FRONTEND: render as a
  //   per-channel multi-select over the channels uploaded with the RV data;
  //   send the checked subset here. Channels must be a subset of the data's
  //   indicator columns (hard error otherwise).
  //
  // Optional include_* toggles (default false) admit extra menu members:
  // include_matern, include_studentt, include_harmonic, include_ad_ffprime,
  // include_nightly. `include_activity_gp` (default TRUE) drops the joint
  // RV+indicator GP when false — REQUIRED for single-channel selections
  // where the channel carries power near the orbital period: the AGP latent
  // is only as constrained as the channel set, and on one contaminated
  // channel it absorbs the planet (HD 18599 bis-only: AGP occupancy 1.0,
  // K 11 -> 4.2). FRONTEND: when exactly one indicator is checked, surface
  // this toggle (or default it off) with that warning.
  //
  // Requires: a `transdim` block (max_kplanet etc.) and a trans-dim
  // sampler. `transdim.noise` defaults to true when this block is present.
  // `transdim.toggleable`/`noise_exclusion_groups` must NOT be set.
  "noise_menu": {
    "indicators": ["bis"]              // e.g. BIS-only decorrelation
    // "include_studentt": false, ...
  },

  // ---- Sampler (src/runner.jl:1452-1606) ----------------------------
  // VALID names (src/runner.jl:315):
  //   pt_emcee, transdim_pt_emcee, pt, rjmcmc, moms, daedalus,
  //   nested, nested_ins, nested_dynamic, pa, smc, pt_whitening,
  //   nuts, pt_hmc, ofti
  // There is no `pt_warm` and no `backend` kwarg: the Pathfinder warm start
  // is `pt` + `init_strategy: "pathfinder"` (see "sampler" below).
  // Trans-dim model selection (transdim_pt_emcee/rjmcmc/moms/daedalus) REQUIRES
  // a top-level `transdim` block (src/runner.jl:316-317,526-528).
  // kwargs that the sampler doesn't declare → hard error (src/runner.jl:1425-1439,1477-1483).
  // String kwarg values are coerced to Julia Symbols (bounds/proposal/… ; 1405-1407).
  "sampler": {
    "name": "transdim_pt_emcee",
    "kwargs": {
      "n_temps":   12,
      "n_walkers": 100,
      "n_steps":   5000,
      "n_burnin":  1500,
      "adapt_ladder": true
    }
  },

  // ---- Trans-dim (REQUIRED iff sampler ∈ {transdim_pt_emcee, rjmcmc,
  //      moms, daedalus}; src/runner.jl:1608-1668) ---------------------
  "transdim": {
    "max_kplanet": 2,                      // REQUIRED
    // Without birth_strategies: PriorBirth + RV-only InformedBirth.
    "informed_weight": 0.5,                // number in [0,1]; only used without birth_strategies
    "offset_shift": true,                  // bool; preserve weighted RV means on planet birth/death (transdim_pt_emcee)
    "move_log": "cold",                   // cold (beta=1, default) | all | none; transdim_pt_emcee only
    // Explicit birth_strategies override that default mixture:
    //   PriorBirth | InformedBirth | JointInformedBirth | DonorBirth | MoMSBirth
    "birth_strategies": ["PriorBirth", "InformedBirth"],
    "birth_weights":    [0.5, 0.5],        // must match birth_strategies length; sum to 1
    // Optional fixed-k posterior strategy (explicitly include it in birth_strategies):
    // "birth_strategies": ["PriorBirth", "PosteriorInformedBirth"],
    // "birth_weights": [0.1, 0.9],
    // "birth_posterior": {"2": "fixed_k2/chains.nc"},
    // "birth_posterior_mapping": {"P_k2": "P_k2", "K_k2": "K_k2", "Tp_k2": "Tp_k2"},
    "transdim_fraction": 0.3,              // fraction of steps that jump dimension (default 0.3)
    "planets": true,                       // toggle planet-count dimension (default true)
    "noise":   false,                      // toggle noise-model dimension (default false)
    "toggleable": [],                      // noise_models entries that switch on/off, by
                                           //   1-based index or `label`; the rest are always on
    "noise_exclusion_groups": []           // arrays of toggleable entries (index or label);
                                           //   at most one of each group is active at a time
  },
  // InformedBirth uses RV residual Lomb–Scargle peaks, including in joint
  // RV + photometry fits. Only an explicit JointInformedBirth uses BLS too.
  // transdim_pt_emcee runs informed moves only at beta > 0.3; the blind
  // strategies (or native MoMS when none are listed) serve hotter rungs.
  // sampler.kwargs.informed_birth_fraction overrides the informed share,
  // preserving relative weights if both informed types are listed.
  // `noise` defaults to true when `toggleable` is non-empty. An index out of
  // range, an unknown label, a group member that is not toggleable or a group
  // of fewer than 2 is a validation error. Two models the likelihood cannot
  // score together (two GPs on the same instrument, an additive covariance
  // beside an instrument-restricted GP) must both be toggleable and share a group.
  //
  // Example: a per-light-curve photometric menu, white | Matern | SHO on each
  // of two light curves (white = both GPs off; jitter_<lc> is always on):
  //   "noise_models": [
  //     {"kind": "MaternGP",    "channel": "phot", "instruments": ["TESS"], "label": "tess_mat"},
  //     {"kind": "CeleriteSHO", "channel": "phot", "instruments": ["TESS"], "label": "tess_sho"},
  //     {"kind": "MaternGP",    "channel": "phot", "instruments": ["LCO"],  "label": "lco_mat"},
  //     {"kind": "CeleriteSHO", "channel": "phot", "instruments": ["LCO"],  "label": "lco_sho"}],
  //   "transdim": {"max_kplanet": 1, "planets": false,
  //     "toggleable": ["tess_mat", "tess_sho", "lco_mat", "lco_sho"],
  //     "noise_exclusion_groups": [["tess_mat", "tess_sho"], ["lco_mat", "lco_sho"]]}
  // summary.json's model_selection.noise_models then holds the occupancy of
  // "GP-Matern[TESS]", "GP-SHO[TESS]", "GP-Matern[LCO]" and "GP-SHO[LCO]".

  // ---- Output (src/runner.jl:1793-2208,2214-2483) -------------------
  "output": {
    "save_chains":  true,                  // chains.nc
    "save_summary": true,                  // summary.json
    "save_pdf":     false,                 // emit a .pdf next to every .png (global toggle)
    "bin_plots":    false,                 // display binning of the RV/transit phase folds; default OFF = every point drawn
    "bin_target":   15,                    // points per phase bin when bin_plots is true (default 15; RV fold 12)
    "bin_gap":      0.01,                  // epoch-astrometry normal-point gap (days): one line per Gaia FoV transit / Hipparcos orbit (default 0.01); 0 = every abscissa
    "instrument_names": {},                // legend name per RV or relative-astrometry instrument key, e.g. {"FEROS_EXPRESS": "FEROS"}; default: the key (the Gaia RVS epoch RVs: "Gaia")
    "gaia_rv_alpha": null,                 // opacity of the Gaia RVS markers in the RV plots (error bars at half), e.g. 0.5; unset: opaque like every instrument
    "astrometry_names": {},                // legend name per astrometry mission, e.g. {"Gaia": "Gaia epoch astrometry"}; default: "Hipparcos IAD", "Gaia epoch astrometry"

    // VALID plot names (src/runner.jl:321-336, _KNOWN_PLOTS). Each no-ops when
    // its required data/model is absent.
    "plots": [
      // RV
      "rv_timeseries",        // full RV model over time
      "rv_components",        // RV model DECOMPOSITION (Keplerian/GP/trend pieces)
      "rv_phasefold",         // per-planet phase fold
      "rv_activity_corr",     // RV and residuals vs each activity indicator (only with indicators)
      // Photometry
      "pm_timeseries",
      "pm_phasefold",
      "transit_overlay",      // per-transit QC gallery (plot_transit_overlay_fit)
      "ttv_oc",               // O−C; data-only (planet_b_k=0) for single-planet fits
      // Rossiter-McLaughlin
      "rm_anomaly",           // in-transit RM RV anomaly (plot_rm); only for *_RM modes
      // Astrometry
      "orbit_skyplane", "relastrom_timeseries", "relastrom_residuals",
      "hgca_pm_residuals", "g23h_residuals", "iad_residuals",
      "epoch_astrometry_orbit", "astrometry_model", "pm_anomaly",
      "rv_phasefold_astrom_sky",
      // ActivityGP
      "activity_gp_latent", "activity_gp_decomposition",   // only when an ActivityGP is configured
      // Diagnostics
      "corner", "trace", "histograms", "posteriors",
      "transdim_occupancy",   // only when chain has :n_planets
      "posteriors_raw", "posteriors_parameters", "posteriors_histograms",
      "traces_grouped",
      "ladder_rates", "beta_ladder",   // only for pt_emcee / transdim_pt_emcee (T, swap rate, SMD vs step; E[log L] vs beta)
      // OR a single "auto" — picks every applicable plot from the data + model present
      "auto"
    ],
    "plot_kwargs": {                       // shared; each plotter gets the keys it accepts
      "bf_cutoff": 10.0,                   // best-fit cluster filter: lp within ln(bf_cutoff) of max
      "labelsize": 22,                     // font sizes (points), every figure incl. ppc and
      "ticklabelsize": 20,                 // detection limits: axis/colorbar labels, tick labels,
      "legendsize": 14,                    // legends, axis titles, in-panel text. A part left out
      "titlesize": 22,                     // keeps the figure's own size (legends and in-panel
      "annotationsize": 16,                // text vary by figure). docs/src/plotting.md "Font sizes"
      "subtract_gp": true,
      "inst_palette": "cool",              // RV fold + time series instrument colors: "cool" (pastel
                                           // cool samples) or "classical" (categorical:
                                           // Okabe-Ito, then 8 more; wraps past 16)
      "instrument_labels": {               // panel text of the transit time series and phase
        "TESS_Sector_5_S5_QLP": "TESS S5"  // folds, by photometric instrument key; a key not
      }                                    // listed shows as given
    },

    // Posterior predictive checks — default ON; emits ppc.png + ppc.json. RV/phot only.
    "ppc":           true,
    "ppc_n_draws":   500,

    // Bayesian K upper-limit curve K_lim(P). Default ON for PT samplers
    // (pt_emcee/transdim_pt_emcee/pt) when the central 98% of the planet's
    // period draws spans at least 10% of its prior's log range, OFF otherwise:
    // a narrow-period posterior is recorded as "skipped" in summary.json.
    // Set true/false to
    // force. Select the companion slot with detection_limits_planet. Astrometric
    // slots also emit detection_limits_mass.png: true mass (M_J), 95% and 99.7%.
    // AS_ONLY needs no RV data. Per-bin K/mass arrays go to detection_limits.nc.
    // save_pdf=true emits matching K/mass PDFs.
    "detection_limits":            true,
    "detection_limits_n_bins":     30,
    "detection_limits_confidence": 0.95,
    "detection_limits_planet":     1,

    // PSIS-LOO + WAIC via chain replay. Default ON; sampler-agnostic.
    // Exact Gaussian leave-one-out under correlated noise (GPs, HarmonicBlock,
    // NightlyOffset, MA); skipped for the joint ActivityGP, or when a dense
    // covariance solve would exceed loo_max_dense_obs points.
    "loo":          true,
    "loo_n_draws":  500,
    "loo_max_dense_obs": 2000,

    // Post-fit "silently-wrong" guard (disjoint modes / railed bounds /
    // corrupt log-post). Default ON; never aborts the run.
    "fit_health":   true
  }
}
```

---

## Field reference notes

### `version`, `seed`, `output_dir`, `n_threads`, `timeout_sec`
- `output_dir` is the only top-level **required** key (besides the `data` /
  `model` / `sampler` blocks). `mkpath`'d on entry (`src/runner.jl:72-73`).
- `seed` (default `1`) seeds every sampler **and** the PPC / LOO RNGs, so the
  same config + seed reproduces the run.
- `n_threads` is **advisory only** — it is logged but actual threading honours
  `JULIA_NUM_THREADS` (`src/runner.jl:82-85`).
- `timeout_sec` arms a wall-clock watchdog: the sampler runs on a spawned task
  polled every second; on budget overrun a `JobTimeoutError` is thrown and the
  job ends with `status="failed"` (`src/runner.jl:1371-1418`). **Ignored under
  `juliacall`** (the GIL deadlocks the watchdog) — enforce the timeout on the
  Python side there.

### `stop_file`
A path watched while the sampler runs (`pt_emcee`, `transdim_pt_emcee`).
Default `<output_dir>/STOP`. When the file appears after burn-in, the sampler
ends production at the last fully recorded step and the job finishes normally
(chains, plots, tables, summary), printing
`stopping early: stop requested at step N/M (K draws kept)` on stdout. Before
the end of burn-in there are no draws to keep and the job fails with an error
saying so. The file is looked for about every 5 s of wall clock and at every
diagnostic (`sampler.kwargs.diag_every`), never per step, and is never deleted
by Nereus. Naming `stop_file` with a sampler that cannot stop early is an
error. `summary.json` records how the run ended: `"stopped"` (`"steps"`,
`"converged"`, `"interrupted"`, `"requested"`, `"max_seconds"`, `"max_evals"`),
`"stopped_at_step"`, `"n_steps"`, `"n_draws_kept"` and `"stop_file"`. The same
sampler also takes `max_seconds`, `max_evals` and, for `transdim_pt_emcee`,
`convergence_stop` with its thresholds, in `sampler.kwargs`.

### `data`
The `data` block must contain at least one of `rv`, `transit_photometry`,
`iad`, `gost`, `hgca`, `relastrom`, `gaia_dr3`, `gaia_dr4`, `rm_nights`, `tomography`,
`transit_times`, `ccf` (`_validate_config`). `rm_nights` and `tomography` belong to an
obliquity fit and need a `model.obliquity` block — see
[obliquity_jobs.md](src/obliquity_jobs.md). `transit_times` alone is a complete
fit (a linear or TTV ephemeris from published mid-times).

- **`rv`** — `csv` (column-named) or inline `values`. Inline `values` requires
  `bjd`, `rv`, `rv_err`, `instrument`; any other key is an activity indicator.
  A `<name>_err` key whose base `<name>` is also present is read as that
  indicator's 1σ (`_split_indicator_errs`, `src/runner.jl:725-738`); a lone
  `<name>_err` is itself an indicator value. For the CSV form, indicator errors
  come from a `<col>_err` column when present (`src/runner.jl:793-798`).
  **ActivityGP requires these indicator errors.**
  An optional reserved **`component`** (alias **`star`**) column tags each RV by
  stellar component for SB2 double-lined fits — `1`/`A`/`primary` (default) or
  `2`/`B`/`secondary` (`_rv_component_code`). It is NOT an indicator. Absent ⇒
  all-primary (the normal single-star case). CSV form: `comp_col` (default
  `"component"`). See "SB2 double-lined binaries" below.
- **`transit_photometry`** — a list; each LC has its own `instrument` and
  `exposure_time` (seconds; stored per-cadence in days, `src/runner.jl:838-844`).
  Instrument names are sorted-unique → integer indices.
- **`iad`** — `hip_id` (auto-fetches the Hipparcos IAD bundle), `source_id`
  (Gaia DR4 epoch astrometry, fetched from the archive like `gaia_dr4`; `path`
  or `NEREUS_GAIA_DR4_XML` reads a local VOTable, `release: "prerelease"` the
  June 2026 pre-release) or `values`
  (`t`, `abscissa`, `abscissa_err`, `psi`, `parallax_factor`, `pm_factor`).
  Two keys per block. `"jitter"` (default `true`) gives each IAD instrument
  its own `sigma_iad_<name>` along-scan jitter (mas, added in
  quadrature to that instrument's abscissa errors; default prior
  half-Cauchy with scale equal to the median reported error, capped at 1000×);
  `"jitter": false` opts that instrument out. `"clip_outliers"` (opt-in,
  off by default): `true` (or a number of σ, default 5) drops the CCD abscissae
  that disagree with the other CCDs of their own field-of-view transit
  (`clip_transit_outliers`) — model-independent, so it cannot touch an orbit
  signal. `"bin_transits"` (opt-in) then replaces the CCDs of each Gaia field-of-view
  transit by one inverse-variance-weighted abscissa (`bin_transits`), and
  `"clip_transits"` (opt-in, `true` = 5σ or a number) drops whole transits that
  deviate from a no-orbit five-parameter solution by more than that many robust
  (MAD) σ (`clip_outlier_transits`; a model clip, so check it against the orbit).
  `"exclude_transits"` (Gaia DR4 only) lists archive `transit_id`s to drop whole,
  before the other steps.
  What they dropped or binned is in `summary.json` as `iad_outliers`. `<name>` is
  the block's `instrument`, else `HIP<hip_id>` / `GaiaDR4_<source_id>`.
  A jitter as large as the reflex is a second mode, "noise instead of orbit",
  and from the prior it is the cheaper way up: on HD 114762 (RV + DR4) every
  pt_emcee run drawn from the prior ended there, Δln p = 470-970 below an orbit
  no walker found. So the PT ensemble samplers (`pt_emcee`,
  `transdim_pt_emcee`, `pt_whitening`) hold every `sigma_iad_<name>` at 0 for
  at least the first half of burn-in, where the likelihood is the unjittered
  one, until that fit stops climbing, then draw it from its prior walker by
  walker (`sampler.kwargs.burnin_hold`, below).
  Other samplers do not; start them from the unjittered fit (`init`).
- **`gost`** — `{ra_deg, dec_deg, from?, to?}` (auto-fetches the Gaia GOST scan
  plan) or `values` (`t`, `psi`, `parallax_factor`). **GOST is an AUXILIARY,
  not a standalone measurement** — `gost_log_likelihood` returns 0; GOST only
  does anything when it window-averages (Mode B) the Gaia epoch of a paired
  `hgca` / `gaia_dr3` / `g23h`. Supplied alone — or only with `iad` (whose Gaia
  joint requires `gaia_dr3`) — it is INERT, and the `Data` constructor warns.
- **`hgca`** — `hip_id` (auto-fetches + caches the Brandt eDR3 `HGCA_vEDR3.fits`
  and pulls the row — the VALIDATED Hipparcos–Gaia path, recovers the orvara
  orbit on HD 159062), or `{fits, hip_id}` for a local copy of the catalogue, or `values`
  (exactly 3 epochs: `t`, `pmra`, `pmdec`, `cov_ep`, plus `plx`, `plx_err`,
  `hip_id`, and optionally the per-coordinate central epochs `epochs_ra` /
  `epochs_dec`). Pair with `gost` for the Gaia epoch (a fit through the DR3
  window). The Hipparcos epoch is a fit through the Hipparcos scans:
  Hipparcos IAD in `iad` if present, else fetched by `hip_id` (see
  `hip_scans`).
- **`hip_scans`** — the Hipparcos scan geometry of the HGCA Hipparcos epoch.
  Absent: automatic (the IAD's scans, else fetched by the `hgca` row's
  `hip_id`; ~350 MB bundle on first use, then cached). `false`: none, and the
  Hipparcos epoch is the instantaneous reflex (warned). `{hip_id}` or `values`
  (`t`, `psi`, `parallax_factor`, `abscissa_err`).
- **`relastrom`** — `{csv}` or `values` (`t`, `ra_off`, `dec_off`, `ra_err`,
  `dec_err`, `corr?`, `planet_idx?`, `instrument?`). `instrument` is
  an optional string **per row**, for example `["SPHERE", "NACO", "SPHERE"]`.
  It identifies separate series in every relative-astrometry plot. Display
  names use `output.instrument_names`, just as RV instruments do:
  `{"SPHERE":"VLT/SPHERE", "NACO":"VLT/NACO"}`. An omitted column or an
  empty string is labelled "Relative astrometry". Keys are retained in
  checkpoint fingerprints, summary provenance and saved-chain inputs.
  A headered tangent-plane CSV accepts the same columns (offsets/errors in
  mas); legacy whitespace orvara files remain supported. To name instruments
  in an orvara file, add `instrument` as the eighth column of its commented
  header (`# Date Sep Err_sep PA Err_PA Corr_Sep_PA PlanetID instrument`)
  and give one whitespace-delimited key per row; an omitted key is unnamed.
  Example:

  ```json
  "relastrom": {"values": {
    "t": [58000, 58500], "ra_off": [100, 98], "dec_off": [-40, -42],
    "ra_err": [0.5, 0.7], "dec_err": [0.5, 0.7],
    "instrument": ["SPHERE", "NACO"]
  }}
  ```

  Row-level names are metadata: they do not change the likelihood, priors or
  numeric `inst` jitter groups. The existing **block-level** `instrument` key
  still names an astrometric jitter group; it is distinct from
  `values.instrument`. Existing unnamed inputs retain their numeric behavior.
- **`gaia_dr3`** — `{params:[α,δ,ϖ,μα*,μδ], cov:5×5, t_ref}`.
- **`gaia_dr4`** — Gaia DR4 epoch astrometry and/or epoch RVs of one star,
  fetched from the ESA archive at run time (TAP + DataLink) and cached
  content-addressed for offline reruns: `source_id` (DR4) or `dr3_source_id`
  (mapped through `gaiadr4.dr3_neighbourhood`; none or several counterparts is
  an error), `epoch_astrometry` / `epoch_rv` (default `true`). The astrometry
  is one more IAD instrument (`GaiaDR4_<source_id>`, or `instrument`; `jitter`
  and `clip_outliers` as for `iad`), the RVs one more RV instrument
  (`Gaia`, or `rv_instrument`) with its own offset and jitter. Also
  `drop_rv_outliers`, `offline`, `refresh`, `cache_dir`, `data_structure`.
  Local files instead of the archive (never contacted then): `local_dir`,
  `epoch_astrometry_path`, `epoch_rv_path`, `manifest`.
  `GAIA_USER` / `GAIA_PASSWORD` log in to the archive. Full description:
  [gaia_dr4.md](src/gaia_dr4.md).
- **`transit_times`** — measured mid-transit times: a list
  of per-planet blocks (schema above). See "Transit times" below.
- **`ccf`** — CCF profiles fitted as Gaussian line components, static or tied
  to a planet's orbit: one block or a list (one per instrument). Alone it is a
  complete fit; with other data it shares their orbit. Schema, parameters,
  default priors and worked examples: [ccf.md](src/ccf.md).

### Transit times (`data.transit_times`)

Each block holds one planet's mid-transit times; several planets give several
blocks, one per planet (a second block for the same planet is refused: merge
them).

**Validation** (all errors name the block and what to change):
- `time_system` must be `"BJD_TDB"`; anything else is refused, not converted.
- `values.epoch`, `values.tc`, `values.tc_err` are required, and they and the
  optional `values.source` / `values.use` must have the same length.
- `tc` finite; `tc_err` finite and > 0 (days, 1σ); `epoch` integers.
- `planet` is 1-based and must exist (`≤ model.max_kplanet`).
- The planet's mode must predict a mid-transit time, i.e. contain `PM`:
  `PM_ONLY`, `RVPM`, `PM_TTV`, `RVPM_TTV`, `RVPM_TTV_NB`, … An
  `RV_ONLY` planet (the default when `planet_modes` is omitted) is refused
  with the mode to set instead (`RV_ONLY` → `RVPM`; no planet modes → `PM_ONLY`).
  A `PM` mode needs no photometry: without it the impact parameter and radius
  ratio are constrained by their priors only.
- The epochs must agree with the times: a point more than a quarter period from
  the least-squares ephemeris through the points (three or more distinct
  epochs) is refused as mislabelled, naming its epoch and source.
- `reference_ephemeris` (`{t0, period, epoch_zero}` or `null`) needs a finite
  `t0` and `period > 0`. It is kept for provenance and for reporting the
  posterior ephemeris at its `epoch_zero`; the likelihood never reads it.

**Likelihood.** An independent Gaussian term per planet,
`ln L_tt = −½ Σ [(tc_i − T(n_i))²/s_i² + ln(2π s_i²)]`, `s_i² = tc_err_i² +
σ_tt²`, added to the total beside the astrometry. `T(n)` is the model's own
mid-transit time (inferior conjunction, true anomaly `f = π/2 − ω`) computed
from the planet's orbit as the photometry computes it, so it is correct under
every time anchor (`phic`, `Tc`, `Mo`, `Tp`) and at any eccentricity:
- linear / Keplerian modes (`PM_ONLY`, `RVPM`, …): `T(n) = Tc + n·P` (Nereus has
  no dP/dN parameter, so there is no quadratic term);
- `:TTV` modes: plus the free offset of that transit, as in the photometry, or
  none when no slot holds it (see "Free TTV offsets" below);
- `:TTV_NB` modes: plus the N-body offset from the same solver the photometric
  TTV path uses (TTVFaster, or NbodyGradient under `ttv_backend: "nbody"`),
  integrated over the photometry and the transit times together.

The epoch labels are matched to the model's transits once per planet and
evaluation: the point nearest the model's Tc goes to its nearest predicted
conjunction, and every point is then transit `epoch + Δ`. A point more than
`P/4` from its transit means the labels and the model disagree on which transit
it is, and ln L = −Inf, so a period that would re-count the cycles between the
points (an alias) is refused rather than fitted.

**Photometry overlap.** A transit that is also in the fitted
`transit_photometry` would be counted twice. For a planet whose mode contains
`PM`, a transit time with a photometric cadence within `min(0.5 d, P/10)` of it
is left out of the likelihood, with a warning listing the epochs, and reported
with `excluded: "photometry_overlap"`. Set `"photometry_overlap": "keep"` on the
block when those times were measured from other data than this photometry.

**Excluding points.** `values.use[i] = false` or a source matched by
`exclude_sources` (an exact match, or the entry followed by `:`) leaves a point
out of the likelihood. Excluded points are still reported in `summary.json`,
with their model time and residual.

**Jitter.** `"jitter": true` adds `sigma_tt_k<planet>` (days) in quadrature to
`tc_err`. Off by default. The default is a half-Cauchy with scale equal to
the median used `tc_err`, from zero up to 10 × the larger of that median and
the RMS about the least-squares ephemeris. Override it in `priors` like any parameter.

**Defaults it informs.** With transit times, the default period prior of that
planet is LogUniform over the least-squares period ± max(P/span, 10 σ_P)
(span in cycles); its free TTV offsets (`:TTV` modes) default to
Normal(0, 5 × max(RMS about that ephemeris, median tc_err)) bounded at ±P/4,
in place of Normal(0, 1 d) bounded at ±10 d, under which nearly every draw
puts some transit more than P/4 from its point; the default Tc window covers
the transit times, and the φ_c
reference epoch (`t_ref_c`, `parametrization.time = "phic"`) is the
1/tc_err²-weighted mean of the transit times when there is no photometry. With
photometry, both stay as they were.

**Engines.** Every engine that evaluates the RV likelihood gets the term.
`ad_backend = :Enzyme` refuses a target with transit times (it would drop the
term); use ForwardDiff.

### Free TTV offsets (`model.ttv_n_transits`, `model.ttv_epochs`)

A `*_TTV` planet (`PM_TTV`, `RVPM_TTV`, …) fits a free time offset
`ttv_k<k>_t<I>` on each of a chosen set of transits, in the photometry and the
transit times alike; every other transit sits on the linear ephemeris.

**Numbering.** Transits are counted from the planet's first observed transit,
0: the transit of the earliest photometric cadence or measured transit time
that lies within a quarter period of a predicted centre
(`|frac((t − Tc)/P)| < 1/4`). Transit times sit at centres and count at once.
It is found again at every evaluation, so a transit keeps its slot whatever Tc
a draw has, under every time anchor. A light curve cropped to ±P/2 around its
transits starts half a period from one, and that cadence does not count: the
next one in the window does.

**Keys** (per planet, as strings):
- `ttv_n_transits: {"1": N}` — slots on transits 0..N−1.
- `ttv_epochs: {"1": [e1, e2, …]}` — slots on the transits listed, strictly
  increasing and ≥ 0: `ttv_k1_t<I>` is transit `e_I`. Tens of transit times
  over thousands of epochs need tens of slots, not thousands.
- `ttv_n_transits = N` is `ttv_epochs = [0, …, N−1]` and gives the same fit.
  Naming one planet in both is an error. An empty dict names no planet.

**Default.** A `*_TTV` planet that neither key names:
- with transit times: one slot per observed transit, those of its transit times
  in the likelihood and, with photometry, each transit with a cadence within a
  quarter period of its centre, placed by the transit times' least-squares
  ephemeris. One Info line says how many and where they came from.
- with photometry only: no slots, so a linear ephemeris, with a warning naming
  both keys. `fit_ttv` refuses this case instead.

`summary.json` lists each slot's transit in `ttv_slots` (below), and the fitted
tables carry it as `epoch` (JSON, `.dat`, `.tex`, ECSV meta); corner and trace
labels show it.

### `model.planet_modes` and Rossiter-McLaughlin
- One mode per planet slot. The `*_RM` / `*_RM_R` modes add the in-transit RM
  RV anomaly to **`rv_predictions`** itself (`src/likelihood.jl:1773,1808`),
  so PPC, residuals, and all RV plots are RM-consistent. They introduce two
  parameters: **`v_sin_i_star`** (stellar V·sin i*, m/s) and **`lambda_k<k>`**
  (sky-projected obliquity λ, rad) — defaults `LogUniformPrior(500, 100000)`
  and `UniformPrior(-π, π)` (`src/default_priors.jl:447,487`). RM modes require
  `M_s` and `R_s`; a missing stellar pair silently skips the RM term rather than
  poisoning predictions (`src/rm.jl:319`, `src/likelihood.jl:1771-1774`).
- `*_RM` is Hirano+ 2011 (analytic, fast); `*_RM_R` is the Reloaded RM of
  Cegla+ 2016 (numerical disk integration, accurate at large `rr`).

### SB2 double-lined binaries (`BINARY` / `BINARY_RV`)
An unresolved SB2 (double-lined CCF → two RV sets) is fit as ONE Keplerian
carrying **two amplitudes**: `K_A_k<k>` (primary, applied to `component==1`
points) and `K_B_k<k>` (secondary, applied ANTI-PHASE to `component==2`). Set
one planet slot's mode to `BINARY_RV` (RV only) or `BINARY` (+ absolute
astrometry). A **circumprimary planet** is a SEPARATE slot (e.g. `RV_ONLY` /
`RVPM`); its signal is present only in the primary's lines (`component==1`).

- **Data:** tag each RV with the `component` column (`1`/`A` vs `2`/`B`). The
  barycentric `gamma_<inst>` is SHARED across A and B (component is orthogonal
  to instrument). Both components of one epoch usually appear as two rows.
- **Priors auto-generated:** `K_A_k<k>`, `K_B_k<k>` (broad `ModJeffreys`); for
  `BINARY`, `inc_k<k>` (`Sine`), `Omega_k<k>` (`Uniform 0..2π`), and the
  system-level **`f_light`** = L_B/(L_A+L_B) in the astrometric band
  (`Uniform 0..0.5`) — the luminous-companion photocenter correction, which
  scales the reflex by `(1 − f_light/f_mass)`, `f_mass = K_A/(K_A+K_B)`.
  Constrain `f_light` from the CCF flux ratio when known.
- **Transit dilution:** for a transiting circumprimary planet (`RVPM`), the
  per-instrument `dilution_<inst>` prior auto-frees to `Uniform(0, 0.9)` when
  an SB2 binary is present (else it stays fixed at 0) — the transit is diluted
  by star B's constant light. This is the transit-band twin of `f_light`
  (separate params because L_B/L_A is wavelength-dependent).
- **Derived masses** (in the `derived` table, block `binary_<k>`): mass ratio
  `mass_ratio_q = K_A/K_B = M_B/M_A`, minimum masses `M_A_sini3`/`M_B_sini3`,
  and — for `BINARY` — absolute `M_A`/`M_B` and `inc_deg`.
- **Plots:** `rv_timeseries`/`rv_components` render component-colored with both
  the primary and secondary model curves; `rv_phasefold` on the binary slot is
  the classic double-lined fold (primary +K_A vs secondary −K_B), and on a
  planet slot is primary-only. `M_pri` is vestigial for a pure SB2 (M_A is
  derived from the two amplitudes).

### Astrometry-only companions (`AS_ONLY`)

`model.planet_modes = ["RVPMAS", "AS_ONLY"]` fits a transiting RV planet and an
astrometric companion whose contribution to the RV and transit models is exactly
zero. `AS_ONLY` has the same orbital slots, default priors, mass parametrizations,
derived masses/separations and astrometric plots as `RVAS`. Under `K_driven`,
`K_k<k>` remains the mass scale and is reported as **implied K**; the RVs do not
constrain that companion's K. It uses every applicable absolute-astrometry term
(Gaia DR4 epochs, Hipparcos IAD, HGCA, G23H / DR2–DR3 proper motions and the joint IAD/Gaia
catalogue constraint), plus relative astrometry when supplied. Its RV phase-fold
plots are skipped.

An `AS_ONLY` slot requires measured absolute astrometry: a nonempty `iad`, `hgca` or
`g23h` payload. A `gaia_dr4` fetch supplies the `iad` channel.
Relative astrometry, `gost`, `hip_scans` and a standalone `gaia_dr3` constraint
are insufficient; scan geometry is not a measurement and the Gaia catalogue
constraint is scored only together with IAD and GOST. `companion_light` applies to `AS_ONLY` exactly as below.

### Companion sensitivity limits (`output.detection_limits`)

For a transiting inner planet and an outer-companion sensitivity calculation,
select the outer slot explicitly:

```json
"output": {
  "detection_limits": true,
  "detection_limits_planet": 2,
  "detection_limits_n_bins": 30,
  "detection_limits_confidence": 0.95,
  "save_pdf": true
}
```

The selected astrometric slot (`RVAS`, `AS_ONLY`, or another single-lined AS
mode) gets a true-mass limit in Jupiter masses alongside the retained K limit.
`detection_limits_mass.png` and `.pdf` show the 95% and 99.7% posterior mass
quantiles per log-period bin, posterior samples in pastel cool colours, and
shading above the 99.7% curve. Empty or undersampled bins remain gaps.
`detection_limits.png` / `.pdf` retain K; `detection_limits_confidence` controls
that curve. `detection_limits.nc` stores the K/mass curves and bin counts.

These are conditional posterior credible upper limits under the chosen priors
and photocentre model. A sensitivity curve does not establish an outer-companion
detection or injection-recovery completeness. Check posterior coverage across
the period range and the sample count in each bin. For the LTT 9779 paper's
long-period comparison, use the same broad outer priors in the `AS_ONLY` and
`RVAS` fits: `P_k2 ~ LogUniformPrior(2, 1e6)` days and
`K_k2 ~ LogUniformPrior(0.1, 3e4)` m/s, with the inner planet unchanged.

### Luminous single-lined companions (`model.companion_light`)

Absolute astrometry (Gaia DR4 epoch astrometry, Hipparcos IAD, HGCA, G23H and
the DR2/DR3 proper motions) measures the **photocentre**. For a companion of
mass fraction `B = M_sec/(M_pri+M_sec)` and light fraction
`β = L_sec/(L_pri+L_sec)` in the astrometric band, the photocentre orbits on
`a_rel (B − β)`; the primary, which the RVs follow, on `a_rel B`. A stellar
companion treated as dark therefore has too large an astrometric orbit for its
RV, and a joint fit pulls K low (HIP 54104, G5V + 0.45 M☉, ΔG ≈ 4.3: 9σ).

Every single-lined astrometric slot (`RVAS`, `AS_ONLY`, `RVPMAS`, …) scales its
absolute-astrometry reflex by `(B − β)/B`. The RV is the primary's and the
**relative** astrometry of the companion (which measures `a_rel`) is not scaled.

- `"ms"` (default): β from the Pecaut & Mamajek (2013; Mamajek 2022.04.16)
  mean dwarf sequence in Gaia G, both stars on it,
  `β = 1/(1 + 10^(0.4 ΔG))`, `ΔG = M_G(M_sec) − M_G(M_pri)`, derived from the
  sampled masses at every step. Below `min_mass` (default 0.08 M☉) β = 0, so
  planets and brown dwarfs are unchanged to the last bit.
- `"dark"`: β = 0, the behaviour before this option.
- `{"beta": x}` / `{"dG": x}`: β, or ΔG (companion − primary, mag), fixed.
- `{"beta": "free"}` / `{"dG": "free"}`: sampled as `beta_G_k<k>`
  (`Uniform 0..0.5`) or `dG_k<k>` (`Uniform 0..15`); override in `priors`.
- Hipparcos Hp is taken equal to G: one β serves every absolute-astrometry
  likelihood (both are broad optical bands; for FGK + M, ΔG and ΔHp differ by a
  few tenths of a magnitude).
- SB2 binaries (`BINARY`) use their own `f_light` and ignore this.
- **Derived:** when β > 0, the derived table carries `beta_G_k<k>` (light
  fraction), `dG_k<k>` (mag) and `alpha_phot_k<k>` (mas), the photocentre
  semi-major axis `a ϖ (B − β)`, the one comparable with Gaia's a0.
  `alpha_star_k<k>` stays the primary's orbit.
- A checkpoint written before this option resumes only if every slot is
  `"dark"` or has no single-lined astrometry: `"ms"` changes the model.

### Correlated Gaia DR4 transit jitter (`model.dr4_transit_jitter`)

Set `"dr4_transit_jitter": true` in `model` to fit a shared along-scan
calibration offset for each Gaia field-of-view transit. The offset is
integrated out exactly; one additional standard deviation is sampled per
DR4 data set, in mas. For one IAD instrument its parameter is
`sigma_dr4_transit`; with merged instruments it is
`sigma_dr4_transit_<instrument>` (or `sigma_dr4_transit_IAD<index>` when
that instrument has no white-jitter name). Each transit has covariance

```text
C = diag(abscissa_err² + sigma_iad_<instrument>²) + sigma_dr4_transit² · 1 1ᵀ
```

The existing `sigma_iad_<instrument>` remains independent per-CCD noise;
`jitter: false` disables that white term while allowing the shared term.
The block likelihood and catalogue-solution marginalization use
Sherman–Morrison and the matrix determinant lemma, without dense CCD
covariance matrices. Transits are exactly the groups used by `bin_transits`:
contiguous epoch groups within one instrument, with agreeing scan angles.
Singletons work as one-measurement blocks. Hipparcos receives no new parameter.

The default prior is `HalfCauchyPrior(knee, 1000*knee)`, where `knee` is the
DR4 data set's median formal abscissa error. A `priors` entry with the
parameter's name overrides it. Prior-initialized ensemble walkers start
within `exp(±0.1)` of the half-Cauchy scale, keeping a small spread across
walkers. Other prior families and explicit starts retain their usual behavior.

Gaia epoch loaders mark DR4 provenance automatically. For manually constructed
epoch data use `IADData(..., dr4 = true)` (a per-instrument boolean vector
for merged data), or `data.iad.values.dr4: true` for inline job data.
Merging, clipping, selecting an instrument and `bin_transits` preserve it.
Use unbinned CCDs to distinguish white CCD noise from shared transit noise;
on already binned singletons only their combined variance is identifiable.

Residual error bars include the marginal CCD variance; displayed normal
points and residual/PPC χ² use the block covariance. `summary.json` includes
a `dr4_transit_jitter` block with the enabled flag, parameter names, counts,
prior scales and values at the plotted posterior draw. Fitted posterior
summaries also carry these parameters in mas. Checkpoints fingerprint the
enabled model and DR4 instrument mask. The default is `false`: parameter
layout, likelihood arithmetic and checkpoint fingerprints are unchanged.
At exactly zero shared jitter the enabled likelihood takes the original path.

### Default jitter priors

Every additive jitter uses `HalfCauchyPrior(scale, upper)`, with its mode at
zero and a heavy `1/x²` tail. `scale` is the data set's median formal error;
shared parameters pool the errors of their instruments. Explicit `priors`
entries override defaults. RV and astrometric caps allow large excess scatter
while the half-Cauchy shape concentrates walker starts near zero:

| Jitter | Scale | Upper |
|---|---|---|
| RV `sigma_<inst>` | median `rv_err` (m/s) | `2e4` for every series, including Gaia RVS |
| Relative astrometry `sigma_as_<inst>` | median RA/Dec error (mas) | `1000·scale` |
| Hipparcos / Gaia DR4 `sigma_iad_<inst>` | median abscissa error (mas) | `1000·scale` |
| Gaia DR4 shared `sigma_dr4_transit[_<inst>]` (opt-in) | median abscissa error (mas) | `1000·scale` |
| Photometry `jitter_<inst>` | median `flux_err` | `0.1` |
| Transit timing `sigma_tt_k<k>` | median used `tc_err` (days) | `10·max(scale, ephemeris RMS)` |
| CCF `ccf_jit_<tag>[_<epoch>]` | median normalized pixel error, per epoch or pooled when shared | existing cap: max(1, 10·scatter) when normalized, else 10·scatter |
| Tomography `tomo_jit_<tag>` | upper / 1000 (no formal-error field) | 1 for map scatter below 1, otherwise 10·scatter |
| Activity jitter `jit_base_<ind>_<inst>` | median `rv_err` (m/s) | `2e4` |
| Activity GP `gp_act_jit_<ch>` | median indicator error | `30·scale` |
| Indicator floor `ind_floor_<ch>` / `ind_floor_<ch>_jit` | median indicator error | `20·spread` / `5·spread` |

CCF without formal errors uses upper / 1000. The obliquity wrapper uses
the same RV cap of `2e4` m/s and the median formal error as its scale.
Without formal errors, nominal scales are 5 m/s (RV), 1 mas (astrometry),
`1e-4` (flux), `1e-3` d (transit timing, capped at 1 d), or one tenth of the
indicator's robust spread. A half-Cauchy configured with only `[scale]`
is unbounded. Prior-drawn walkers use the same normalised quantile transform,
with median near `scale` for a wide cap; informed initialization preserves
these jitter draws. The IAD burn-in hold described above still applies.

### `model.sharing` — shared jitter, offset, limb darkening

`{category: [[series, ...], ...]}`. The series in one inner list share one
parameter; a series in no list keeps its own. Categories: `sigma` (RV jitter),
`gamma` (RV offset), `ld` (limb darkening), `pm_jitter`, `pm_offset`,
`pm_dilution`, `as_jitter`.

Several RV series of one instrument differ in zero point but not in noise, and
one or two points cannot constrain a jitter of their own. Share the jitter and
keep the offsets:

```json
"sharing": { "sigma": [["FEROS_EXPRESS", "FEROS_EXPRESS_2022", "FEROS_EXPRESS_2026"]] }
```

This gives one parameter `sigma_FEROS_EXPRESS+FEROS_EXPRESS_2022+FEROS_EXPRESS_2026`
(the names joined with `+`) and the three offsets `gamma_FEROS_EXPRESS`,
`gamma_FEROS_EXPRESS_2022`, `gamma_FEROS_EXPRESS_2026`. Prior overrides in
`priors` use that group name. The parameter is an ordinary slot, so every
sampler, trans-dim, checkpoint/resume and the plots handle it with no further
option; `rv_timeseries` draws each series with its own offset and the group's
jitter. An unknown series, or one in two groups of the same category, is an
error.

### `model.stability`
`none | amd | gladman | mardling_aarseth | ma01`. The default remains `none`.
`ma01` is an alias for `mardling_aarseth`, with identical prior and reporting.
AMD/Gladman use minimum RV masses and need `M_s`.

`mardling_aarseth` is a per-draw hard hierarchical-triple prior for multiple
companions, including stellar-mass RV + astrometric companions. Bodies are
sorted by period; every adjacent active pair is checked using the sampled
true `M_sec_kN` and `M_pri` (fixed `M_s` when there is no primary-mass slot).
The model derives the same true masses in `M_sec_driven`, `a_driven`, and
`K_driven` with inclination; it never substitutes `msini`. Without an
inclination constraint, the existing RV mass-function convention is edge-on.
The criterion applies equally to dark and luminous companions: companion light
affects photocentre astrometry, while stability uses the sampled true masses.

For inner body k, `M_in = M_pri + Σ(j≤k) M_j`. Kepler III gives `a_in` from
`P_k, M_in` and the Jacobi `a_out` from `P_(k+1), M_in + M_(k+1)`, using the
repository's Kepler year and nominal solar GM. With `q_out = M_(k+1)/M_in`, require

```text
a_out/a_in > 2.8 (1+q_out)^(2/5) (1+e_out)^(2/5)
                (1-e_out)^(-6/5) (1 - 0.3 i_mut/180°)
a_in (1+e_in) < a_out (1-e_out)
```

The first inequality is [Mardling & Aarseth (2001), MNRAS 321, 398,
eq. 90](https://doi.org/10.1046/j.1365-8711.2001.03974.x), rewritten from
outer pericentre to semi-major axis. The second is an additional non-crossing
requirement. There is no near-resonance exemption. Violations return `−Inf`.
The mutual inclination uses both inclinations and the astrometric nodes Ω:
`cos i_mut = cos i_in cos i_out + sin i_in sin i_out cos(Ω_in−Ω_out)`.
If either node is unavailable (e.g. RV-only), use the prescribed coplanar
fallback `i_mut = 0`; construction emits one warning for that model.

Derived tables and the summary report unitless `stab_ma_ratio_k1k2` margins
for each adjacent pair, `(a_out/a_in)/critical`; a margin above one is
necessary, together with non-crossing. Inactive/non-adjacent pairs have NaN
per-draw margins and are excluded from their summaries. Fit health reports
the pair minima and violation counts. Walker initialization rejects invalid
draws and fails clearly if it cannot find finite starts.
Use `ForwardDiff` for gradient samplers: the Enzyme RV-only target refuses
this prior. The RV-observable-only `check_stability` API also refuses this
mode because its arguments cannot supply the true masses and geometry.
As at the existing stability gates, transit-only and SB2 binary blocks are
excluded; the stellar-companion use case here uses the single-lined `RVAS`
mass slots.

### Activity indicators — scaling

Indicators supplied through `data.rv.indicators` are **normalised at `Data`
construction**: per instrument, the median is subtracted and the result divided
by its RMS. This is the convention of Vines et al. 2023 (MNRAS 518, 2627),
Table 7 footnote — *"Activity indices were mean subtracted and normalized to
their RMS"* — and it is the default. Pass raw values; no pre-scaling is needed
or wanted. `normalize_indicators=false` on the Julia `Data` constructor disables
it for a caller who has already scaled them.

It matters because `ActivityDecorrelation` adds `C * indicator` to the RV
prediction using the raw value, so without normalisation `C` carries each
channel's units and one coefficient prior means a different thing on every
instrument. Measured on HD 18599, scaling each indicator to its instrument's RV
amplitude instead of its own RMS moved the recovered semi-amplitude from
11.9 m/s to 5.9 — it let a 7-point instrument's regression absorb the planet.
With unit-RMS regressors `C` is simply the m/s amplitude of the activity term
and is comparable across instruments and channels.

**The coefficient bound is a science choice.** Where an indicator is nearly
degenerate with the orbital period — BIS sits at P_rot/2 ~ P_orb on HD 18599 —
a coefficient free to reach the measured indicator-RV slope will absorb the
planet rather than the activity. The default prior is deliberately permissive
(see `_default_noise_priors!`); supply an explicit `C_<indicator>_<instrument>`
prior when that degeneracy is present.

### `noise_models`
- `channel` (default `"rv"`) and `instruments` (default `[]`) are injected
  **only** into constructors that accept them: celerite GPs take both;
  `ARModel`/`MAModel` take `channel`; `ActivityGP` takes `channels`;
  `ActivityDecorrelation`/`ActivityJitter` (mean modifiers) take neither
  (`src/runner.jl:1289-1297,1339-1342`).
- `kwargs.channels` (for `ActivityGP`) are symbolised, and any vector-valued
  kwarg is narrowed from a `JSON3.Array` (`src/runner.jl:1310-1332`).
- `validate_noise_models` runs a cross-model consistency check (per-instrument
  exclusivity, AR/MA conflicts, channel validity); violations surface as
  `status="failed"` (`src/runner.jl:1349`).

### `sampler`

`sampler.kwargs.init` is accepted by `pt_emcee`, `ensemble`, `ess`, `nuts`,
`map`, and `pt`. A positional vector must contain exactly one value per free
(unfrozen) parameter, in `target.params.layout.unfrozen_names` order. A size
mismatch is rejected when the job's model is loaded, before the sampler starts;
the error gives the supplied and expected counts and the ordered names. Removing
a data channel or freezing a parameter can change this order and count.

Prefer a JSON object to avoid positional shifts:

```json
"sampler": {
  "name": "pt_emcee",
  "kwargs": {"init": {"P_k1": 12.3, "K_k1": 20.0, "gamma_HARPS": 0.0}}
}
```

Keys must name unfrozen parameters of the loaded model. Unknown names (including
frozen parameters) are errors, with the valid names listed. Each supplied value
must be a finite number inside that parameter's prior support; an invalid value
is an error naming the parameter. Missing names are filled using a seeded normal
prior initialization, and the filled names and values are logged. ESS uses its
normal prior midpoint center instead. Named values are always in physical,
bounded coordinates; MAP converts them to its sampling coordinates internally.
Circular angles are relabelled into the model's current equivalent window before
support validation, including when reusing a target from an earlier fit.
Existing positional inputs retain their sampler's coordinate convention (MAP's
vector is unconstrained when the target is transformed).

`pt_emcee` and `ensemble` also accept a matrix with one walker per row and one
free parameter per column (JSON arrays of rows). The number of rows must match
the sampler's effective walker count. PT retains its existing **parameters ×
chains** matrix convention, including a Pathfinder result's `.draws` matrix in
Julia. Each matrix's parameter axis is checked against the same ordered free
names. Samplers without an `init` keyword, including `transdim_pt_emcee` and the
nested samplers, reject it rather than ignore it.

- Trans-dim model-selection samplers (`transdim_pt_emcee`, `rjmcmc`, `moms`,
  `daedalus`) require a top-level `transdim` block. `pt` does not require one: if
  a `transdim` block is present it is built and forwarded as `td` (a trans-dim run),
  otherwise the run is fixed-dim (`src/runner.jl:1496-1497,1504-1512`). With no
  `sampler.name` the default is `transdim_pt_emcee` when a `transdim` block is
  present, else `pt_emcee` (`src/runner.jl:1453-1461`).
- **The Pathfinder warm start is a `pt` kwarg, not a sampler.** There is no
  `pt_warm` name: it was never a sampler, only a Pathfinder draw followed by a
  delegation to `pt` or `pt_emcee`. Its two honest replacements are
  `{"name": "pt_emcee"}` (what the old pt_emcee path did — prior-dispersed
  walkers, no Pathfinder at all) and `{"name": "pt", "kwargs":
  {"init_strategy": "pathfinder"}}` (the Pathfinder-seeded PT). `init_strategy`
  is `"prior"` (default) or `"pathfinder"`; the warm start is sized by
  `n_pathfinder_runs` (default 16) and `n_pathfinder_draws` (default 0 =
  `max(2*n_chains, 200)`), both ignored under `"prior"`
  (`src/samplers/pt.jl`).
- **`backend` is gone from every sampler.** It conflated an implementation
  swap with the algorithm choice; `sampler.name` is now the only algorithm
  selector. The Pigeons implementation of PT survives as `_sample_pt_pigeons`
  for cross-checks only — it is not a sampler name and cannot be reached from
  a job config.
- Evidence is surfaced as `summary.log_z` per sampler: PT-family and the nested
  family return real `log_evidence`; `rjmcmc`/`moms`/`nuts`/`ofti`/`ensemble`/`ess`
  have no evidence estimator, so `log_z` is `null` in `summary.json` (the
  summary `run_job` returns in memory keeps the `NaN`). Every non-finite number
  in `summary.json` is written as `null`, not `NaN` or `Infinity`, so strict
  JSON parsers read it. `nested_ins` reports the INS estimate,
  `nested_dynamic` the dynamic-NS estimate, `daedalus` its nested evidence.
- **Which evidence `log_z` is, for the tempered samplers** (`pt_emcee`,
  `pt_hmc` and the other fixed-dimension fits that carry a `summary.evidence`
  block; a chain whose planet count or noise models vary, as in
  `transdim_pt_emcee`, is not re-selected and keeps its sampler's own value):
  1. **Bridge sampling** on the cold chain, when it is usable: worst R-hat
     ≤ 1.1 and the least ESS reaches the floor the reference density needs
     (`_bridge_guard`). A chain that fails the guard records why in
     `summary.evidence.bridge_not_reported`.
  2. Otherwise the **tempered** estimate (H+ for `pt_emcee`), when it is
     quotable (positive `beta_min` is supported with a hottest-rung cumulant
     head correction) and lies within `laplace_switch_tol`
     (default 50 in ln Z) of the mode-Laplace value.
  3. Otherwise **mode-Laplace**, with a warning. `log_z` is `NaN` (`null` on
     disk) only when none of the three is available.
  `summary.evidence.reported` names the one used (`"bridge"`, `"hybrid"`,
  `"ti_plus"`, `"ss_plus"`, `"mode_laplace"`, `"nested"`, `"none"`). The nested
  family reports its own evidence and is not re-selected.
- **Tempered evidence fields:** `summary.evidence.ss` holds ordinary SS
  (`log_z`, `se`) beside bridge. `head` records its `[0, beta_min]` correction
  (`log_z`, `se`, `beta_min`, `order`, `method`, `upper_bound`, `omitted_term`,
  `mc_se`). TI, TI+, SS+ and hybrid include this same head once.
  `ss_minus_bridge` records `delta_log_z`, combined `se` and signed `sigma`.
  `bridge_se` preserves the sampler's bridge error. `tempered_check` explains
  invalid inputs or a nondecreasing head expansion. In the latter case SS is
  still quoted with a one-sided monotonicity bound and unbounded head error
  (`Inf` in memory, `null` on disk). No β = 0 rung or additional prior draws
  are required. See the [evidence guide](src/evidence.md).
- **`burnin_hold`** (`pt_emcee`, `transdim_pt_emcee`, `pt_whitening`) —
  parameters held at one value, shared by every walker of every rung, for at
  least the first `burnin_hold_frac` (default 0.5) of burn-in, then until the
  β = 1 rung stops climbing (its median log L rising by less than d/2 over 50
  steps; three quarters of burn-in at the latest), then drawn from their
  priors walker by walker. Released while the fit without them still climbs,
  a jitter takes up the misfit: on HD 114762 RV + Hipparcos + DR4 one seed,
  released at half of burn-in Δln p = 3300 below the top of the held fit, lost
  the orbit and did not converge. Absent (or `true`): every IAD jitter
  `sigma_iad_<name>` at 0 (see `iad` above), nothing for a model without one,
  so those runs are unchanged. `false` holds nothing; an object
  `{"<param>": value}` holds those instead (not a full-circle angle, nor a
  coordinate the node flip, the λ slide or a trans-dim move changes). The
  stretch move leaves a coordinate every walker shares where it is, so the
  held phase is the fit without that parameter. Burn-in only: the recorded
  chain is ordinary MCMC (`src/samplers/burnin_hold.jl`).
- **`extend_burnin`** (`pt_emcee`, `transdim_pt_emcee`, `ensemble`; default
  `false`) — `true` tests at `n_burnin` whether the β = 1 rung is still split
  between modes (the stranded-walker pruning's own pass would move one of its
  walkers) and, while it is, runs burn-in on in 50-step pruning passes;
  recording starts after the first check that finds the rung in one mode. The
  extension comes out of `n_steps`, so such a run records fewer draws; a run in
  one mode at `n_burnin` draws exactly what it does without the option.
  **`max_burnin`** caps it (default, or `null`: `n_burnin` plus half of the
  steps after it). Still split at the cap, the run records anyway and warns with
  the split it measured, the parameter that separates the modes, and what to do.
  `summary.json` records `"n_burnin_used"`, the step recording started after
  (`n_burnin` unless the extension ran on); `"n_draws_kept"` counts from there.
  Needs `prune_stranded` (on by default). See `src/samplers/burnin_extend.jl`.
- **`informed_init`** (`pt_emcee`, `pt_whitening`, `pt` without planet births;
  default `false`) — `true` starts every walker's planets from the residual
  periodogram, as a trans-dim informed birth proposes one: each planet's period
  from a mixture over the peaks of the RV residual after the other planets and
  the yearly / daily aliases of the strongest, K and the time anchor from the
  peak's least-squares sinusoid. Needs no `init` and `init_strategy` `"prior"`.
  Use it with `period_jump_prob`: walkers spread over several peaks leave the
  ensemble multimodal, where its local moves stall.
- **`transit_init`** (`pt_emcee`, `transdim_pt_emcee`; default `false`) — `true` starts every walker's
  transiting planets (transit geometry slots, a sampled period, time anchor `phic` or `Tc`) at the box
  least-squares solution of the photometry within their period prior: P, the time anchor and Rp/R★ = √depth
  (`geom = "b_rr"`), scattered by the search's resolution; the rest from the prior. Use it when the period prior is
  wide against what the light curve measures (a joint fit that widens a published ephemeris so the transits in the
  fit set it): prior draws then start outside the transit basin and settle in local modes. Only where the walkers
  start changes. A planet whose best peak has BLS SNR < 7 keeps its prior draws, with a warning.
- **`period_jump_prob`** (same samplers; default `0.0`) — per walker, step and
  planet, the probability of a period jump: an independence draw of the
  planet's (P, K, time anchor) from that mixture, or its period times a harmonic
  ratio, accepted with the tempered Metropolis-Hastings ratio, so the posterior
  is unchanged while a planet can cross between a period and its alias. `0.05`
  to `0.1` is a reasonable rate; each proposal costs one likelihood evaluation.
  Both options off draw exactly what the samplers drew before. See
  `src/samplers/period_jump.jl` and the sampler docs.
- **`trim_burnin`** (`pt_emcee`, `transdim_pt_emcee`, `pt_whitening`,
  `ensemble`; default `false`) — every run tests whether its β = 1 walkers were
  still settling into the main mode during the recorded run: a walker settles
  from the start of recording until the first recorded step at which most of
  its draws in a window of up to 51 recorded steps sit within the
  stranded-walker pruning's allowance of the best walker's median over the
  last tenth of the run. Off, a run that finds walkers crossing over warns
  with the recorded step they reached the mode by and the fixes: this option,
  `n_burnin` at least that step, or `extend_burnin`. `true` drops the recorded
  steps up to that point (rounded up to the next 50-step block for the tempered
  samplers; `ensemble` counts saved draws and drops every chain's alike) and
  reports the rest as the run: draws, diagnostics, the evidence and the
  evidence-selection rule, and `"n_burnin_used"`, which counts the dropped
  steps. Nothing is dropped, with a warning, when walkers still out of the main
  mode at the end of the run were never in it (a split run; the warning names
  the parameter that separates the modes), or when the cut would leave fewer
  than a quarter of the recorded steps. Time a walker spends below after it
  first reached the main mode, however long and however late, is posterior
  mass: it never sets the cut and gets no warning. Modes within the allowance
  of each other are not settling either. `transdim_pt_emcee` compares each
  model only with itself: each draw is held against the band of the model it
  is in, a walker settles until its first entry into any model's band, and a
  birth after that into another model's tail sets no cut. The run's checkpoint
  is not changed: a finished run resumed
  at the same `n_steps` with the option on trims on resume. Runs after an
  extended burn-in, on what was recorded. See `src/samplers/burnin_trim.jl`.
- **`progress.jsonl`** (`pt_emcee`): `run_job` passes
  `progress_log = output_dir/progress.jsonl` (`src/runner.jl:1987-1990`), as
  it passes the checkpoint `<name>_state.jls`. One JSON object per line at
  every convergence check, burn-in included (every `diag_every` steps, default
  `max(200, n_steps ÷ 40)`), and one at the end (`"final": true`), so a long
  run can be followed while it runs: `step`, `phase` (`"burn"`/`"sample"`),
  `elapsed_s`, `eta_s`, `steps_per_s`, `acc`, `beta1_acc`, `swap_acc` per
  adjacent pair with `swap_mean`/`swap_min`/`swap_worst_pair`, the cold rung's
  `lp_median`/`lp_max`, and per science parameter `rhat`, `bulk_ess` and
  `tail_ess` with `rhat_max`/`rhat_worst` and `tail_ess_min`/`tail_ess_worst`.
  During burn-in the diagnostics come from a rolling window of recent
  cold-rung steps, afterwards from every kept draw (`diag_window` says which
  steps). A resumed job appends to the file. `"progress_log": null` in
  `sampler.kwargs` turns it off and a path puts it elsewhere; the full list of
  keys is in the `sample_pt_emcee` docstring.
- Unknown kwargs are rejected with an actionable error listing the valid set
  (`src/runner.jl:1425-1439,1466-1475`); every JSON-string kwarg value is coerced to a Julia
  `Symbol` so `"multi"`, `"rslice"`, `"stretch"`, etc. work as expected.

### `output` plots
- `auto` expands to the applicable set from the data + model present
  (`src/runner.jl:1760-1791`): always the posterior/trace/corner family; RV →
  `rv_timeseries`+`rv_phasefold` (+`rv_activity_corr` when indicators are present; +`rv_components` when ≥2 planets or a GP/AGP);
  photometry → `pm_*`+`ttv_oc`+`transit_overlay`; transit times → `ttv_oc`;
  astrometry → the astrometry
  plots; any `*_RM` mode → `rm_anomaly`; an ActivityGP → `activity_gp_latent`
  + `activity_gp_decomposition`; a `:n_planets` chain → `transdim_occupancy`;
  an engine that records a ladder history (`pt_emcee`, `transdim_pt_emcee`) →
  `ladder_rates` + `beta_ladder`.
- Individual plots are fail-soft (a failing plotter logs a warning and is
  skipped, `src/runner.jl:1854-1856`).
- `ttv_oc` renders for single-planet fits too — it shows the data-only O−C
  (measured per-transit `Tc` vs the linear ephemeris) via `planet_b_k=0`; with
  ≥2 planets it defaults to the perturber-driven envelope (`planet_b_k=2`,
  `src/runner.jl:2076-2102`). With `data.transit_times` it draws the planet's
  measured transit times (the points in the likelihood, with their `tc_err`)
  against the linear ephemeris, and needs no photometry; it picks the first
  `PM` planet with transit times. With photometry as well, the two kinds of
  point get their own marker and a legend.

---

## summary.json (output contract)

`run_job` always returns / writes a `summary` dict. There is no unconditioned
`params` block (`src/runner.jl:2735-2739`) — the authoritative, model-conditioned
numbers live under `fitted` / `derived`
(from `science_summary`, `src/science_tables.jl:680-749`).

`TSM_k<n>` and `ESM_k<n>` are dimensionless standard derived rows whenever
the required planet and stellar quantities are known. Missing `star.J_mag` /
`star.K_mag` are filled from 2MASS J / Ks, matched by Gaia DR3 ID, name, HIP,
or a unique source within 1 arcsec of the supplied coordinates. Explicit
magnitudes take precedence per band. Existing HGCA/G23H or IAD HIP references,
Gaia DR4 blocks' explicit `dr3_source_id`, and GOST coordinates supply fallback
identities. No DR4 ID is treated as a DR3 ID; supply an ID for high proper-motion
targets because coordinate matching does not propagate positions between epochs.
Catalogue magnitudes and target
resolutions share the existing Gaia JSON cache. `star.photometry_offline=true`
uses cached data only. An unavailable or ambiguous lookup warns once, records
`lookup_error` in the photometry provenance and skips the affected metric.

The metrics follow [Kempton et al. (2018)](https://arxiv.org/abs/1805.03671):
zero-albedo equilibrium temperature with full redistribution, independent of
the displayed `Teq`'s `star.Ab`; ESM uses `T_day = 1.10 Teq`. TSM uses factors
0.190, 1.26, 1.28 and 1.15 across the 1.5, 2.75 and 4 Earth-radius boundaries,
extending 1.15 above 10 Earth radii. Stellar uncertainties propagate per draw;
magnitude uncertainties are not sampled.

```jsonc
{
  "status":         "ok",                  // "ok" | "failed"  (failed adds error+traceback)
  "config_version": "1.0",
  "chains_path":    "chains.nc",
  "config_path":    "/work/in/config.json",
  "elapsed_sec":    612.3,
  "star": {"gaia": {"source_id": 6774368627975155968, "plx": 14.36,   // only when a Gaia
                    "plx_err": 0.02, "release": "DR3",                // parallax was looked up
                    "resolved_from": "name", "name": "HIP 103836"}},

  // ---- Provenance: what produced this fit, and the priors it was given ----
  "provenance": {
    "engine":         "pt_emcee",             // the sampler as selected
    "nereus_version": "0.9.0",                // pkgversion of the Nereus that ran
    "nereus_commit":  "abcd123…",             // null unless Nereus is a git checkout
    "priors": {                               // in the model's parameter (layout) order; the sampled
                                              //   rho_circ_k*/eta_k* slots are not listed (the priors on
                                              //   rho_s and (e, ω) that they carry are)
      "P_k1": { "family": "loguniform", "fixed": false, "lo": 1.0, "hi": 1000.0 },
      "e_k1": { "family": "beta", "fixed": false, "lo": 0.0, "hi": 1.0, "a": 0.867, "b": 3.03 },
      "gamma_HARPS": { "family": "normal", "fixed": false, "lo": null, "hi": null,
                       "mu": 0.0, "sigma": 5.0 },       // lo/hi null where unbounded
      "rho_s": { "family": "fixed", "fixed": true, "value": 1.2 }
    },
    "external_priors": [                      // only when the model has any
      { "quantity": "rho_s", "per_planet": false, "family": "normal", "fixed": false,
        "lo": null, "hi": null, "mu": 1.2, "sigma": 0.1 }
    ]
  },

  // ---- Evidence + sampler metrics (_populate_summary!) ----
  "log_z":   12345.67,                      // null (non-finite) for rjmcmc/moms/nuts/ofti/ensemble/ess;
                                            //   which estimator, see "Which evidence log_z is" above
  "n_evals": 4501500,
  "sampler": {
    "acceptance_within":   [0.32, 0.28, /*…*/],
    "acceptance_swap":     [0.21, 0.19, /*…*/],
    "acceptance_transdim": [0.18, 0.05]     // present only for trans-dim results
  },

  // ---- Trans-dim planet-count posterior (when chain has :n_planets) ----
  "n_planets_posterior": { "0": 0.05, "1": 0.82, "2": 0.13 },

  // ---- Authoritative science contract (science_summary) ----
  "fitted": {                               // model-conditioned fitted parameters
    // planet_slots: the winning model's live slots (modal active pattern) --
    // the slots reported below; after a trans-dim death mid-list not 1:n_planets
    "conditioning": { "n_planets": 1, "planet_slots": [1], "active_noise_models": [] },
    "parameters": {
      // entry schema (sci_entry_dict, src/science_tables.jl:150-161):
      "P_k1": { "value": 14.31,             // best (median)
                "err_lo": 0.02, "err_hi": 0.02,   // asymmetric 1σ (med−16th, 84th−med)
                "ci3": [14.24, 14.40],      // 3σ credible interval [lo, hi]
                "unit": "d",
                "occupancy": 1.0,           // P(component | D)
                "n_used": 12000 }
      // … one entry per active parameter
    }
  },
  "derived": {                              // physical quantities; each needs its stellar inputs
    // stellar: the star the table was drawn from, per quantity
    //   { "M_s": {"value": 1.02, "sigma": 0.05, "assumed": false}, "R_s": {…}, "T_eff": {…} }
    "conditioning": { "n_planets": 1, "planet_slots": [1], "stellar": { /*…*/ } },
    "parameters": {
      "msini_earth_k1": { /*…*/ }, "a_au_k1": { /*…*/ }, "Teq_k1": { /*…*/ },
      // not-sampled quantities: P_days_k1 / P_yr_k1 (:a_driven), K_k1 (m/s; :a_driven and
      // :M_sec_driven), and for astrometric planets a_mas_k1 (mas) and alpha_star_uas_k1 (μas)
      // luminous single-lined companions (companion_light, β > 0): beta_G_k1, dG_k1 (mag),
      //   alpha_phot_k1 (mas, photocentre semi-major axis a ϖ (B − β))
      // omega_deg_k1 (deg) is the star's argument of periastron; the companion's is omega + 180 (not reported).
      // sep_mas_k1 (mas): companion sky separation at star.separation_epoch
      //   (default data.t_ref), astrometric planets only.
      // System and stellar rows carry no _k suffix:
      //   RV trend (trend_order >= 1): trend_P_min (d) = T, the RV baseline; trend_K_min (m/s) =
      //     |dv/dt| T / 2pi; trend_Msini_min (M_jup), the minimum M sin i of an unseen companion at
      //     P = T (circular, exact mass function, stellar mass M_s). These follow from |dv/dt| <=
      //     2 pi K / P for P >= T. With star.distance_pc and star.trend_sep_arcsec also
      //     trend_Mc_min_torres (M_jup) = 0.0145 (d/pc)^2 (rho/arcsec)^2 |dv/dt| (m/s/yr).
      //   M_s_rho (M_sun) = 4 pi/3 rho_star R_star^3 and logg_s (cgs dex) = log10(G M / R^2),
      //     when rho_star (sampled rho_s, else the first transiting planet's rho_star_transit)
      //     and R_s are known.
      "density_gcc_k1": { /*…*/ }, "TSM_k1": { /*…*/ }, "ESM_k1": { /*…*/ }
    }
  },
  "model_selection": {                      // occupancy = P(component | D)
    "n_planets": { "0": 0.05, "1": 0.82, "2": 0.13 },
    "noise_models": { /* per-model occupancy + CIs, when toggled */ }
  },
  "run_info": {
    "git_hash":        "abcd123",
    "convergence":     { "assessed": true, "pass": true, "worst_rhat": 1.01,
                         "worst_rhat_param": "P_k1", "min_ess": 812.4,
                         "min_ess_param": "K_k1", "n_fail": 0 },
    "priors":          { /* prior block per param */ },
    "data_provenance": { /* per-instrument provenance */ },
    "stellar":         { /* M_s, R_s, T_eff, … */ },
    "photometry":      {                    // present when spectroscopy metrics are applicable
      "J_mag": { "value": 8.2, "source": "2MASS", "band": "J",
                 "source_id": 123456789, "designation": "01234567+0123456" },
      "K_mag": { "value": 7.7, "source": "user" }
      // lookup_error: reason when an unavailable band prevents a metric
    },
    "log_evidence":    12345.67,
    "n_evals":         4501500
  },
  "tables": {                               // multi-format science tables on disk
    "fitted":  { "json": "tables/fitted.json",  "csv": "…", "ecsv": "…",
                 "dat": "…", "tex": "…" },
    "derived": { "json": "tables/derived.json", "csv": "…", /*…*/ }
  },

  // ---- Figures manifest: logical_name → absolute path (scanned from plots/) ----
  // logical_name = path relative to plots/ without extension
  //   e.g. "models/rv_timeseries", "posteriors/raw/raw_K_k1", "transdim/occupancy"
  "figures": {
    "models/rv_timeseries": "/work/out/plots/models/rv_timeseries.png",
    "transdim/occupancy":   "/work/out/plots/transdim/occupancy.png"
  },
  // `ppc` and `detection_limits` (written to the output root, not plots/) are
  // added to `figures` by name when this run wrote them.
  // legacy flat list of generated plot paths (PPC/detection-limits pushed here too)
  "plots": [ "ppc.png", "detection_limits.png" ],

  // ---- Posterior predictive check (output.ppc, default on) ----
  "ppc": {
    "n_draws":                    500,
    "rv_red_chi2_total":          0.98,     // best fit found in the posterior
    "rv_red_chi2_median_model":   1.10,     // χ²/dof at the per-param median Θ
    "rv_red_chi2_per_inst":       { "HARPS": 1.04, "CORALIE": 1.12 },  // by instrument name
    "rv_red_chi2_per_draw_p16":   0.97,
    "rv_red_chi2_per_draw_p50":   1.11,
    "rv_red_chi2_per_draw_p84":   1.42,
    "rv_outliers_3sigma":         2,
    // per instrument at the median model, on the FORMAL errors (fit_health's rv_jitter)
    "rv_err_formal_median_per_inst": { "HARPS": 0.9, "CORALIE": 3.1 },  // median σ_i
    "rv_jitter_median_per_inst":     { "HARPS": 1.2, "CORALIE": 2.0 },  // median added jitter
    "rv_resid_rms_per_inst":         { "HARPS": 1.6, "CORALIE": 3.9 },
    "rv_red_chi2_formal_per_inst":   { "HARPS": 3.1, "CORALIE": 1.6 },  // χ²/dof without jitter
    "rv_residual_top_peak_period": 38.4,    // top GLS-of-residuals peak (missed signal);
    "rv_residual_top_peak_power":  0.18,    //   grid capped ≤20000 freqs, analytic FAP
    "rv_residual_top_peak_fap":    0.41,
    "rv_residual_acf_lag1":        0.05,    // > 0 → correlated unmodelled noise
    // With intermediate astrometry (an astrometry-only fit has only these):
    // χ²_min/N at the max-lp draw, the number on iad_residuals.png.
    "iad_red_chi2_total":          1.38,
    "iad_red_chi2_per_inst":       { "IAD": 1.38 },  // the jitter name when it has one
    "iad_n":                       824
  },

  // ---- Measured transit times (data.transit_times; absent without them) ----
  // Fail-soft: {"status": "failed", "error": "..."} instead of raising.
  "transit_times": {
    "status": "ok",
    "planets": [
      {
        "planet": 1, "name": "WASP-12 b",
        "n_points": 2, "n_excluded": 2,     // in / out of the likelihood
        // at the max-lp draw (the draw the IAD χ² uses); σ² = tc_err² + σ_tt²
        "chi2": 1.80, "red_chi2": 0.90,     // Σ (residual/σ)², χ²/N over the points used
        "sigma_tt": null,                   // jitter at that draw (days); null without one
        "ambiguous_epochs": false,          // a used point > P/4 from its transit
        "draw": "max_lp",
        // posterior linear ephemeris over every draw with the planet active, in the
        // block's labels: t0 is the time of epoch `epoch` (the reference ephemeris'
        // epoch_zero, else 0); median and 16/84-percentile distances, days
        "ephemeris": { "t0": 2457010.51231, "t0_err_minus": 0.00011, "t0_err_plus": 0.00010,
                       "period": 1.09142034, "period_err_minus": 2.1e-7,
                       "period_err_plus": 2.0e-7, "epoch": 0, "n_draws": 12800 },
        // O−C, one entry per point, excluded points included
        "oc": {
          "epoch":    [0, 1, 2, 870],
          "tc":       [2457010.512, 2457011.603, 2457012.694, 2457958.007],
          "tc_err":   [0.0003, 0.0004, 0.0003, 0.0002],
          "model":    [2457010.5123, 2457011.6037, 2457012.6951, 2457958.0071],
          "residual": [-0.0003, -0.0007, -0.0011, -0.0001],   // tc − model, days
          "source":   ["ETD:123", "ETD:124", "EXOCLOCK:9", "TESS:S45"],
          "used":     [false, false, true, true],
          "excluded": ["exclude_sources", "exclude_sources", "", ""]
                                                       // "" | "use" | "exclude_sources"
                                                       //   | "photometry_overlap"
        }
      }
    ]
  },

  // ---- free TTV offsets (only when a *_TTV planet has them) ----
  "ttv_slots": {
    "status": "ok",                         // "failed" + "error": never raised
    "planets": [
      {
        "planet": 1,
        "slots":  ["ttv_k1_t1", "ttv_k1_t2", "ttv_k1_t3"],
        "epochs": [0, 2, 870],              // each slot's transit, counted from the
                                            //   planet's first observed transit (0)
        "numbering": "transit number counted from the planet's first observed transit (0)",
        "source": "default",                // "ttv_n_transits" | "ttv_epochs" | "default"
        "draw": "max_lp",
        "t_lin": [2457010.5123, 2457012.6951, 2457958.0071],   // linear-ephemeris time, BJD_TDB
        "transit_times_epoch": [0, 2, 870]  // the transit's label in the transit
                                            //   times' numbering (planets with them)
      }
    ]
  },

  // ---- PSIS-LOO + WAIC (output.loo, default on; "skipped" for the joint ActivityGP) ----
  "loo": {
    "n_draws": 500, "n_obs": 170,
    "elpd_loo": -245.31, "se_elpd_loo": 12.4, "p_loo": 7.2,
    "elpd_waic": -245.18, "se_elpd_waic": 12.4, "p_waic": 7.1,
    "pareto_k_max": 0.51,                   // > 0.7 → PSIS-LOO unreliable
    "pareto_k_warn_count": 0,
    "loo_compare_log_z": 8.7                // elpd_loo − PT log Z; sign disagreement = misspec.
  },

  // ---- Detection limits (PT samplers, default on) ----
  // scalar metadata only; per-bin arrays in detection_limits.nc
  "detection_limits": {
    "planet_index": 1, "confidence": 0.95,
    "prior_P_lo": 0.5, "prior_P_hi": 365.0,
    "n_bins": 30,
    "arrays_path": "detection_limits.nc"    // K_limit[], P_centers[], P_edges[], n_in_bin[]
  },

  // ---- Post-fit health guard (output.fit_health, default on) ----
  "fit_health": {
    "overall": "ok",                        // "ok" | "warn" | "fail"
    "checks": { "disjoint_modes": { "status": "ok", "message": "…" }, /*…*/
                // the samplers' settling test (sampler.kwargs.trim_burnin):
                // "warn" when walkers settled during recording and were not
                // trimmed, the run ended split, or a trim was refused
                "burnin_settling": { "status": "ok", "message": "…" },
                // run-summary checks for a cold chain trapped in a wrong mode
                // (warn only; thresholds RUN_HEALTH_THRESHOLDS, see
                // docs/src/diagnostics.md): cold_acceptance, tempering_ladder,
                // evidence_precision, rv_jitter
                "rv_jitter": { "status": "ok", "message": "…" } },
    "suspect_wrong_mode": false,            // any run-summary check warned
    "suspect_wrong_mode_checks": []         // the ones that did
  },

  // ---- Walkers still settling into the main mode during recording ----
  // pt_emcee, transdim_pt_emcee, pt_whitening and ensemble; written whether or
  // not sampler.kwargs.trim_burnin was on. Steps are recorded steps (saved draws
  // for ensemble), counted from the start of recording before any trim.
  "burnin_trim": {
    "applied": true,              // draws were dropped
    "verdict": "settling",        // "settling" | "short_tail" (a cut would leave under a
                                  // quarter: refused) | "split" (walkers never in the main
                                  // mode at the end: refused) | "clean" | "not_assessed"
    "cut_step": 18565,            // the last recorded step before the last walker to
                                  // arrive first reached the main mode (0: none)
    "n_recorded": 29000,
    "n_walkers": 150,
    "n_walkers_settling": 150,    // "split": the walkers stuck at the end
    "delta_lnp": 970.8,           // median Δln p below the best walker's level of the
                                  // settling draws (null when none)
    "n_trimmed": 18600            // recorded steps dropped: cut_step rounded up to a
                                  // 50-step block, or 0; also counted in n_burnin_used
  },

  // ---- Where the post-fit time went (seconds; observability, not science) ----
  "timing": {
    // every post-fit stage but `write`, which is still running when this is taken
    "post_fit": { "ppc": 1.9, "detection_limits": 0.1, "loo": 1.0, "fit_health": 8.2,
                  "diagnostics": 0.9, "summary": 0.0, "evidence": 6.7, "science": 6.0 },
    // bridge_evidence's record; absent when the bridge did not run (trans-dim chains)
    "bridge": {
      "threads": 8, "n_draws": 5800000, "n_post": 5800000, "n_post_finite": 5800000,
      "n_proposal": 20000, "n_prop_finite": 19999,
      // log p* at the posterior draws read off the chain's :lp (true), after
      // matching a full evaluation at 64 draws to this many in ln p; false: evaluated
      "lp_reused": true, "lp_check_max_abs": 8.7e-10,
      "iters": 7, "converged": true,              // Newton passes of the primary solve
      "bootstrap_workers": 8, "bootstrap_ok": 200,
      "bootstrap_iters_max": 4, "bootstrap_iters_total": 630,
      // per stage: transform (one pass over the draws for the proposal's mean
      // and covariance), posterior_evals, proposal_evals, primary_solve,
      // bootstrap (only when the primary solve converged), ess (the promotion guard)
      "posterior_evals": { "seconds": 0.52, "alloc_bytes": 9760, "gc_seconds": 0.0,
                           "maxrss_bytes": 3.4e9 }   // process peak RSS when the stage ended
    }
  }
}
```

A `"failed"` summary additionally carries `"error"` (the message) and
`"traceback"`; the auxiliary stages instead write a nested
`{"status":"failed"|"skipped","error":…}` under their own key and the job
continues (`src/runner.jl:218-225,2241-2245,2308-2312,2357-2361,2478-2482`).

### Progress lines (stdout)

Off a TTY every progress bar prints whole lines, `label | ▕bar▏ | k/N (p%) | key=value |
… | elapsed …`. After the sampler's bar and the `plots` bar, `run_job` and the
`fit_*` route print one `post-fit` line as each post-fit stage starts:

```
post-fit | ▕████████████████░░░░░░░░▏ | 6/9 (66.7%) | stage=evidence | elapsed 23s
bridge posterior | ▕████████████████████████▏ | 5800000/5800000 (100.0%) | elapsed 3s
bridge proposal | ▕████████████████████████▏ | 20000/20000 (100.0%) | elapsed 1s
bridge solve | iter 7 | converged=true | elapsed 1s
bridge bootstrap | ▕██████░░░░░░░░░░░░░░░░░░▏ | 50/200 (25.0%) | workers=8 | elapsed 5s | ETA 14s
post-fit | ▕██████████████████░░░░░░▏ | 7/9 (77.8%) | stage=science | elapsed 51s
post-fit | ▕█████████████████████░░░▏ | 8/9 (88.9%) | stage=write | elapsed 1m09s
post-fit | ▕████████████████████████▏ | 9/9 (100.0%) | stage=done | elapsed 1m09s
```

- `k/N` counts the stages finished before the named one. The stages are
  `ppc, detection_limits, loo, fit_health, diagnostics, summary, evidence,
  science, write` (`run_job`) and `ppc, detection_limits, loo, fit_health,
  evidence, science, write` (`fit_*`; only `write` with `science = false`).
- Each `post-fit` line is printed when its stage starts, never throttled: the
  last line printed while a stage runs names it.
- `stage=done` is printed only after `summary.json` is written. A `fit_*` call
  that cannot write it prints `stage=write_failed` instead; a `run_job` failure
  prints no final `post-fit` line (it logs the error and rethrows).
- The `bridge …` lines come from `bridge_evidence` during `evidence`; they are
  throttled to one every 0.5 s and always print their last tick. `bridge solve`
  counts Newton passes (no total; `delta` is the last change in log Z) and ends
  with `converged=true|false`.
  `bridge bootstrap` appears only when the primary solve converged.
- `output.show_progress = false` silences all of these, as it does the plot bar.
  `summary.timing` is written either way.

---

## Minimal example

The smallest valid RV-only config (a single CSV, one planet, fixed-dim PT):

```json
{
  "version": "1.0",
  "seed": 42,
  "output_dir": "/work/out",
  "star": { "M_s": 1.02 },
  "data": {
    "rv": {
      "csv": "/work/in/rvs.csv",
      "time_col": "bjd", "rv_col": "rv", "err_col": "rv_err",
      "inst_col": "instrument"
    }
  },
  "model": {
    "max_kplanet": 1,
    "planet_modes": ["RV_ONLY"]
  },
  "sampler": {
    "name": "pt_emcee",
    "kwargs": { "n_temps": 10, "n_walkers": 100, "n_steps": 5000, "n_burnin": 1500 }
  },
  "output": { "plots": ["auto"] }
}
```

A trans-dim model-selection run only differs by the sampler + a `transdim`
block:

```json
{
  "version": "1.0",
  "output_dir": "/work/out",
  "star": { "M_s": 1.02 },
  "data": { "rv": { "csv": "/work/in/rvs.csv" } },
  "model": { "max_kplanet": 3, "planet_modes": ["RV_ONLY", "RV_ONLY", "RV_ONLY"] },
  "sampler": {
    "name": "transdim_pt_emcee",
    "kwargs": { "n_temps": 12, "n_walkers": 100, "n_steps": 5000, "n_burnin": 1500 }
  },
  "transdim": {
    "max_kplanet": 3,
    "birth_strategies": ["PriorBirth", "InformedBirth"],
    "birth_weights":    [0.5, 0.5],
    "transdim_fraction": 0.3,
    "planets": true
  },
  "output": { "plots": ["auto"], "detection_limits": true }
}
```

---

## Behaviour spec

- **Validation is fail-fast** — `_validate_config` collects *all* schema errors
  and throws one `ArgumentError` listing them, before any heavy allocation
  (`src/runner.jl:340-568`).
- **Threading** — `n_threads` is advisory; honour `JULIA_NUM_THREADS`.
- **Determinism** — `seed` controls every RNG (sampler, PPC, LOO).
- **Errors** — any uncaught exception writes
  `{"status":"failed","error":…,"traceback":…}` and rethrows (non-zero exit).
- **Auxiliary stages are fail-soft** — PPC, detection limits, LOO/WAIC, and the
  fit-health guard each record a `"failed"`/`"skipped"` summary entry and never
  abort the job.
- **Auto-fetch** — HIP IAD bundles and GOST scan plans are fetched on demand
  from `hip_id` / `ra_deg,dec_deg`.
```

### Posterior-informed trans-dimensional births

For `transdim_pt_emcee`, select `PosteriorInformedBirth` in
`transdim.birth_strategies` with matching `birth_weights`, and supply
`transdim.birth_posterior = {"<slot>": "<path>"}`. Paths are resolved from the
job's working directory, like other file paths. Each file must contain actual
fixed-k posterior draws: Nereus `chains.nc`, headered CSV draw columns, or
JSON columns (optionally under `draws`). Summary quantiles are insufficient.
`transdim.birth_posterior_mapping` maps destination parameter names to source
draw column names; names not mapped are used unchanged. Every unfrozen parameter
in each supplied slot is required, in the sampler's internal parameterization.
Identical-prior slots share pooled fits; unconfigured groups use prior draws.
The deterministic fit uses BIC with at most four fitted Gaussian components plus their broad tail
components, covariance
inflation 1.15 and a 5% broad tail mixture. Julia constructors expose fit tuning.

To replace jitters jointly with a planet birth/death, add the lower-k posterior:

```json
"birth_posterior": {
  "2": "fixed_k2/chains.nc",
  "nuisance": "jitter",
  "death_posterior": "fixed_k1/chains.nc"
}
```

`"nuisance"` may instead be an explicit list such as
`["sigma_ELODIE", "sigma_APF", "gamma_ELODIE", "dvdt"]` to include offsets
and trend. With `"death_posterior"` present, omitting `"nuisance"` selects all
unfrozen jitters, just like `"jitter"`. An explicit block requires a
`"death_posterior"`; frozen, unknown, duplicate and planet-coordinate names are
rejected. Higher-k files need all slot and selected nuisance columns jointly;
the lower-k file needs the selected nuisance columns. The same
`birth_posterior_mapping` applies to both. Paths follow the job working directory.

Birth draws the slot and block jointly from the higher-k mixture; death draws
the block from the lower-k mixture. The Hastings ratio uses both normalized
proposal densities, their exact support-transform Jacobians, and the full
nuisance likelihood/prior change. Mixture weights apply within each declared
changed block; other strategies retain their own unchanged nuisance values.
Declared offsets bypass the usual deterministic offset compensation. Existing
configurations without a nuisance/death posterior keep bitwise-identical chains.
Python forwards the `transdim` dictionary unchanged, so the same nested fields
are available without an additional Python configuration type.

`transdim_pt_emcee` jobs default to `transdim.move_log = "cold"`: write beta=1
birth/death attempts to `transdim_moves.csv` alongside `chains.nc`, including
acceptance probabilities and rejected attempts. `"all"` opts into the previous
full log across temperatures; `"none"` disables move logging and CSV export.
Julia and Python `TransdimPTEmcee` accept the equivalent `move_log` keyword.
Use
`transdim_bsm(path, k; prior_odds=P_kplus1/P_k)` for a retained cold-chain
acceptance-probability ln Bayes factor and temporal-batch standard error. See
[trans-dimensional sampling](src/transdim.md) for the prior convention,
complete log schema and limitations for rare counts/tails.

Rows stream during sampling in complete-step blocks to
`<checkpoint>.moves.csv` (by default `transdim_pt_emcee_state.jls.moves.csv`).
Keep this raw CSV with the checkpoint: new checkpoints store only its byte/row
boundary, never the move history. Resume truncates any later or torn rows to
that boundary before appending, so attempts are not duplicated. Resume uses
the original logging mode; `"none"` also permits recovering chains when the
raw log is missing. Legacy checkpoints migrate their stored move rows to CSV.
The final `transdim_moves.csv` export applies extended/trimmed burn-in flags
without loading the whole history. Its memory use is independent of run length.

`chains.nc` is written first, to a sibling temporary file and then atomically
renamed. Move-log export and other side outputs run afterward, so their failure
leaves a complete chain file. To repeat output generation after a final-step
failure, set `sampler.kwargs.resume = true` and keep `n_steps` at the checkpoint's
saved step; no new sampling occurs. Increasing `n_steps` extends the run instead.

### Fixed informed-birth context

For `transdim_pt_emcee`, set `transdim.informed_context` to one of:

```json
"reference"
```

```json
{"periods": [66.0, 132.0]}
```

```json
{"reference": "/absolute/path/base_map.json"}
```

`"reference"` fits the first `max_kplanet-1` planet slots at fixed k before
initializing walkers and uses that MAP's residual peaks. A period list uses
fixed equal-weight centres in days, with RV amplitude/phase estimates from the
median-centred data, and performs no MAP fit. A reference file must contain
`{"k": 1, "map": {"P_k1": 132.0, ...}}`, with all free parameters of that
fixed-k model, in physical sampling units (angles in radians), and no inactive
planet parameters. Fixed values may be omitted. It is a MAP-point schema,
not the posterior-median science-table format.

The context is built once, is fixed throughout burn-in and production, is
checkpointed, and is written to `informed_context.json` for inspection. Forward
and reverse moves use the same exact mixture density. Omit the setting (or use
`"burnin"`) for the bitwise-unchanged default. The equivalent Julia keyword is
`informed_context=:reference`, `(periods=[...],)`, or `(reference=path,)`.
`sampler.kwargs.informed_context` also works; do not set it in both locations.
See [the trans-dimensional guide](src/transdim.md#fixed-informed-birth-context-opt-in)
for residual definitions and checkpoint validation.

### Noise-menu posterior switches and requested initial state

For `transdim_pt_emcee`, the server-built `noise_menu` accepts:

```json
{
  "noise_menu": {
    "indicators": ["bis"],
    "init_state": "GP-Rot",
    "state_posterior": {
      "GP-Rot": "fixed_gp/chains.nc",
      "AD": "fixed_ad/chains.nc"
    },
    "state_posterior_weight": 0.5
  }
}
```

`state_posterior` maps the summary's member labels to fixed-fit posterior chain
paths (NetCDF, JSON draw columns, or CSV). It enables joint incoming-noise,
shared jitter/offset/trend and planet proposals using the posterior-birth mixture
machinery. Each member's own/shared noise block must have internal-coordinate
draw columns. A planet slot is included in that member's fit only when all of
its unfrozen coordinates have draw columns; fixed chains may have fewer planets
than the menu's `max_kplanet` and may cover different numbers of planets.
For a selected pair A ↔ B, the switch moves only planet slots that are active
in the current state **and covered by both fixed chains**, plus the own/shared
noise, jitter, offset and trend block. Inactive or uncovered planets keep their
values. Each fit is marginalised onto this set by taking the corresponding
mean and covariance submatrix of every Gaussian mixture component, retaining
the component weights. Both directions therefore move the same planet
coordinates, with exact marginal densities, normalization, wrapped angles,
support transforms and Jacobians. The reverse density is the outgoing marginal.
`state_posterior_weight` is the fixed share versus
existing switches, in [0, 1], default 0.5. Untrained pairs reject this component.
Julia/sampler keywords: `noise_state_posterior`, `noise_state_posterior_weight`.
Omitting the posterior preserves existing chain random streams bit for bit.

The explicit `noise_models` + `transdim.toggleable` route accepts the equivalent
**`transdim.noise_state_posterior`** and
**`transdim.noise_state_posterior_weight`** settings. The member keys use the
same summary labels as `init_state`, including instrument scopes and duplicate
suffixes. For example:

```json
{
  "transdim": {
    "max_kplanet": 2,
    "toggleable": [1, 2],
    "noise_exclusion_groups": [[1, 2]],
    "noise_state_posterior": {
      "GP-Rot": "fixed_gp/chains.nc",
      "AD": "fixed_ad/chains.nc"
    },
    "noise_state_posterior_weight": 0.5
  }
}
```

Setting the same posterior or weight through both `noise_menu` and `transdim`
is an error, as with the initial-state setting.

For the explicit `noise_models` + `transdim.toggleable` route, the initial-state
key is **`transdim.noise_init_state`**. It has the same meaning as
**`noise_menu.init_state`**; setting both is an error. The value is either a string
member label, exactly as `summary.json` model-selection noise models report it
(`"GP-Rot"`, `"AD"`, etc.), or an object mapping 1-based exclusion-group indices
to member labels or `"none"`: `{"1": "GP-Rot", "2": "none"}`. A string selects
the single exclusion group, or the unique group containing that member.
`"none"` means all members of that group off (white noise plus always-on terms);
it requires an explicit group index when several groups exist. Every walker at
every temperature starts with the requested member active and its group mates
off. Parameters use the usual initialization draws. Other groups are unchanged.
Unknown labels, labels outside a selected group, and invalid group indices fail
validation with valid labels listed. Omission preserves initialization bitwise.

The fit-health convergence gate reports noise/planet exploration as `mixing`,
`decisive`, `stuck`, or `unverified`. Zero production cold acceptance alone does
not fail. A changed cold winner reached through hot swaps can be decisive;
retaining the start with only hot switches requires another seed started in a
different state and a `cross_seed_agreement` occupancy comparison.
Per-walker occupancy must agree within the documented batch-means/binomial
screen; within-state R-hat alone cannot establish convergence. These checks also
apply to `convergence_stop`; see the fit-health documentation for verdicts and
the comparison script.
The Python client's menu/transdim dictionaries pass these keys through unchanged;
`TransdimPTEmcee` also declares the two posterior sampler keywords.

The stricter health gate can extend `convergence_stop` runs; the proposal random
streams remain unchanged when the posterior switch and initial state are unset.
