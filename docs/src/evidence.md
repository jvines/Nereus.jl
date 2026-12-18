# Evidence

## Background — what's "log Z" and why do I care?

The **Bayesian evidence** Z is the average of the likelihood over the
prior. It's the number you compare across models to decide which one
the data prefers, regardless of how many parameters each has — bigger
Z means the model explains the data better after fairly penalising
model complexity. We always work with `log Z` (natural log) because
the raw Z spans many orders of magnitude.

How to read differences:
- `Δ log Z ≈ 1` — weak preference for the higher-Z model
- `Δ log Z ≈ 2.5` — moderate (Bayes factor ~12)
- `Δ log Z ≈ 5` — strong (Bayes factor ~150)
- `Δ log Z ≳ 10` — decisive

Throughout this page, "agreement to better than 0.01 in `log Z`"
means two estimators differ by less than 1% of a single log unit —
i.e. they would never disagree on which model is preferred.

## What Nereus provides

For **parallel tempering**, Nereus runs ordinary SS and a four-estimator stack —
classical trapezoidal thermodynamic integration (TI) plus three
modern variants (TI+, SS+, H+) from [Peña & Jenkins 2026](https://ui.adsabs.harvard.edu/abs/2025arXiv250924870P/abstract)
(arXiv:2509.24870, A&A 706 A323, "Closing the evidence gap:
reddemcee"). All four are computed jointly on the same chain and
reported as a single `EvidenceReport`
(`src/samplers/evidence.jl:432`).

For **nested samplers**, `log Z` is produced natively by the
algorithm — see [`sample_nested`](samplers.md) and friends, which
return the Skilling estimator. Those do **not** use the β-ladder
estimators on this page.

Separately, `bridge_evidence` estimates log Z from **posterior samples
alone**, never touching the prior end of the ladder. On a signal-locked
posterior — where every β-path estimator on this page is biased — it is the
one to use. See [Bridge sampling](#bridge-sampling--evidence-from-the-posterior-alone).

This page documents the **PT family** estimators in
`src/samplers/evidence.jl`, plus the two cross-checks that do not temper
(mode-Laplace and bridge sampling).

### Which samplers produce a PT `EvidenceReport`

Every parallel-tempering sampler feeds the same
[`EvidenceAccumulator`](#the-evidenceaccumulator) and returns a
`log_evidence` scalar plus the full report:

| Sampler | Trans-dim? | log Z field | Full stack field | log Z headline |
|---|---|---|---|---|
| `sample_pt` | both | 2nd tuple element | — | TI+ if quotable, else `NaN` |
| `sample_pt_emcee` → `PTemceeResult` | fixed-dim | `.log_evidence` | `.evidence::EvidenceReport` | bridge if usable, else H+ if quotable and within `laplace_switch_tol` of mode-Laplace, else mode-Laplace (warned); `NaN` only with none of them |
| `sample_transdim_pt_emcee` → `TransDimPTemceeResult` | trans-dim | `.log_evidence` | `.evidence_report` | H+ if quotable, else `NaN` |
| `sample_pt_whitening` → `PTWhiteningResult` | fixed-dim | `.log_evidence` | `.evidence::EvidenceReport` | H+ if quotable, else `NaN` |
| `sample_pt_hmc` | fixed-dim | 2nd tuple element | 3rd tuple element (`EvidenceReport`) | bridge if usable, else SS+ if quotable and within `laplace_switch_tol` of mode-Laplace, else mode-Laplace (warned); `NaN` only with none of them (`_pt_hmc_evidence`) |

Notes for a production reader:

- **Field name differs by sampler.** `PTemceeResult` and
  `PTWhiteningResult` expose the bundled stack as `.evidence`
  (typed `EvidenceReport`), whereas `TransDimPTemceeResult` exposes it
  as `.evidence_report` (typed `Any`, `transdim_pt_emcee.jl:45`). The
  tuple-returning samplers (`sample_pt`, `sample_pt_hmc`) put the
  scalar `log_evidence` in the tuple; `sample_pt_hmc` additionally
  returns the full `EvidenceReport` as a third element, and as a fourth
  the bridge and mode-Laplace values, whether SS+ is quotable and why not,
  which one it reported, the ladder and the swap acceptance per rung pair.
- **Positive `beta_min` is supported.** The existing hottest-rung draws
  estimate the missing `[0, beta_min]` head using the thermodynamic cumulant
  expansion described below. No extra rung or prior simulation is needed.
  The shared diagnostics report malformed ladders and unusable estimates in
  `tempered_check`; the head itself is never refused merely because beta_min
  is positive. The SS estimate is included beside bridge by default. Low swap acceptance
  and unsettled halves are warnings in `tempered_check.why`; they do not
  suppress a finite SS estimate. Convergence stopping retains its existing
  settling requirement.
- **Headline estimator differs.** `sample_pt_emcee` reports bridge sampling
  on its cold chain when it is usable. Otherwise Jose's rule: H+ when it is
  quotable and agrees with mode-Laplace within `laplace_switch_tol` (the
  Laplace non-Gaussian bias), else mode-Laplace, with a warning — a tempered
  value that is not quotable counts as broken. `NaN` only when none of them is
  available. Under `untemper_transit` with photometry the tempered value is
  relative and mode-Laplace absolute, so there is no switch and both are kept.
  mode-Laplace, a Gaussian approximation at the mode, is written in
  summary.json as `mode_laplace` (a number), with `mode_laplace_check` beside
  it holding that label and its distance from bridge; a warning fires when it
  is further from bridge than bridge's standard error + 1 in ln Z (1.1 to 1.2
  in ln Z above bridge on the companion before the Laplace fix below, within
  0.25 after it). `transdim_pt_emcee` and `pt_whitening`
  report **H+** and `sample_pt` **TI+**; they have
  no mode-Laplace to fall back on, so broken inputs give `NaN` with a warning, written
  as `null` in summary.json. `sample_pt_hmc` applies the same rule with SS+
  as its tempered value: bridge sampling on its cold chain when the chain has
  converged and the reference has the effective samples it needs
  (`_bridge_guard`), else SS+ when its inputs are valid and it is within `laplace_switch_tol` of mode-Laplace, else
  mode-Laplace with a warning, else `NaN` with a warning saying why. Its
  ladder is β = 0 and a geometric run
  from `beta_min`: from β = 0 the integrand climbs through four decades in
  the first segment, which TI+ does not resolve (low by 1 to 4 in ln Z at 8 to 12
  rungs) and SS+ does (within 0.3 of an exact log Z).
  Whichever you trust, all four numbers are always in the report — read
  the one that suits your posterior (see
  [Practical guidance](#practical-guidance)).
- **`sample_pt` return shape is history-dependent.** Fixed-dim returns
  `(chains, log_evidence)`; a user-supplied `td::TransDimConfig`
  returns `(chains, log_evidence, n_evals)` (`pt.jl:223`). Its returned
  chains keep the report in `chains.info.evidence`, with the ladder and swap
  rates in `chains.info.betas` and `chains.info.acceptance_swap`.
- **`init_strategy` does not change the evidence path.** `sample_pt`
  takes `init_strategy = :prior` (default) or `:pathfinder`, which only
  decides where the replicas *start*; the ladder, the accumulator and
  the TI+ headline are identical either way. (`:pathfinder` is what the
  old `pt_warm` engine did for a living, and it is now a keyword.)

## The positive-temperature head

For a normalized prior, every estimator includes

```math
H = \ln Z(\beta_{\min})-\ln Z(0)
  = \beta_{\min}m - \frac{\beta_{\min}^2}{2}\operatorname{Var}(\ln L)
    + \frac{\beta_{\min}^3}{6}\kappa_3 - \cdots .
```

The cumulants come from the hottest recorded rung. The fourth cumulant
estimates the next omitted term. Truncation stops when the next correction
is below the Monte Carlo error, with at most the third cumulant retained.
The head error adds the estimated remainder and the batch-means errors of
its moment terms conservatively. The exact empirical identity
`head = -log(mean(exp(-beta_min * log L)))`, evaluated in log space from the
same draws, checks the full remainder: the quoted truncation error is at least
its discrepancy from the expansion, and the head MC error also covers its
batch-means error. This catches small low-order cumulants that hide a larger
higher-order term. It remains an empirical diagnostic of the sampled tail.
Chronological batches grow with the run;
no random numbers, likelihood evaluations, new prior draws or extra rung are
used. All interval estimators add this head exactly once; hybrid subintervals
remain interval integrals.

The check `head <= beta_min * mean(log L)` follows from monotonicity of
`m(beta)`. When the correction terms fail to decrease, or violate this check,
the reported head uses that upper bound and `method = "monotonicity_bound"`.
This is a **one-sided** bound: without additional information about the
unobserved tail it cannot give a finite lower bound. In this case `se = Inf`
(`null` in JSON), SS remains reported, and `tempered_check.why` explains the
unbounded uncertainty. Even decreasing empirical cumulants provide a local
expansion, not a proof that an unsampled likelihood tail is absent.

`summary.json` retains existing evidence keys and adds:

| Field | Meaning |
|---|---|
| `evidence.ss.log_z`, `.se` | Ordinary stepping-stone ln Z and total error, including the head |
| `evidence.head.log_z`, `.se` | The head alone and its uncertainty |
| `evidence.head.beta_min`, `.order`, `.method` | Endpoint, retained order and head method |
| `evidence.head.upper_bound` | Monotonicity upper bound |
| `evidence.head.omitted_term`, `.mc_se` | Remainder estimate and moment Monte Carlo error |
| `evidence.tempered_check.quotable`, `.why` | Evidence validity and any head fallback explanation |
| `evidence.bridge_se` | Bridge standard error when the sampler records one |
| `evidence.ss_minus_bridge.delta_log_z` | SS minus bridge, in Δln Z |
| `evidence.ss_minus_bridge.se` | `hypot(SS se, bridge se)` |
| `evidence.ss_minus_bridge.sigma` | Signed difference divided by the combined error |

The combined comparison uses quadrature as a diagnostic; the estimates share
cold-chain draws, so it is not an independence test. Missing bridge errors
leave the combined error and sigma unknown (`null`), rather than assuming zero.
Existing `ti`, `ti_plus`, `ss_plus` and `hybrid` keep their names and include
the same head and head uncertainty. Raw sampler diagnostics retain `sigma`
where that was the existing error field; `summary.evidence` uses `se`.

PT evidence checkpoint payloads are versioned. Older seven-field accumulators
can still resume the same sampling state, but they did not retain ordinary SS
or the hottest-rung higher moments. Such histories explicitly mark ordinary
SS unavailable and use the one-sided head bound with unbounded error for the
remaining estimators; new draws cannot reconstruct the missing old statistics.

## The `EvidenceAccumulator`

A streaming accumulator updated once per (post-warmup) MCMC iteration
during PT sampling (`src/samplers/evidence.jl:44`). Memory is
`O(n_chains)`, independent of sample count.

```julia
acc = EvidenceAccumulator(n_chains)
# inside the PT loop, once per iteration after warmup:
update_evidence!(acc, log_L_per_chain, betas)
# at the end:
report = evidence_report(acc, betas)
```

`log_L_per_chain[k]` is the current log-likelihood of the replica (or
walker-averaged log-likelihood) at inverse temperature `betas[k]`.

`acc` carries (`evidence.jl:44-52`):
- `n[k]` — sample count per temperature
- `sum_logL[k]`, `sum_logL2[k]` — running first and second moments of
  `log L` per temperature (mean and variance per β)
- `ss_lse_fwd[k]`, `ss_lse_bwd[k]` — running logsumexp accumulators
  for the SS+ geometric-bridge estimator, one per adjacent β pair
  (`n_chains − 1` of them; allocated to `-Inf`)
- `started` — guards against the 0/0 of an empty accumulator

`update_evidence!` (`evidence.jl:82`) accumulates `log L` and `log L²`
per chain, and the half-Δβ-scaled logsumexp legs per pair. It is fed
internally by every sampler in the table above. All numerically
sensitive sums go through `_logaddexp` (`evidence.jl:68`), which is
`-Inf`-safe.

## The four estimators

### TI — trapezoidal

Standard thermodynamic integration (reddemcee Eq. 5):

```
log Z = ∫₀¹ ⟨log L⟩_β dβ
```

Trapezoidal quadrature over the β-ladder. Baseline reference. Biased
by quadrature error proportional to `Δβ² · d²⟨log L⟩/dβ²`.

```julia
ti_trapezoidal(mean_logL_per_temp, betas) -> log_Z
```

`src/samplers/evidence.jl:124`. It integrates **ascending in β** —
the PT ladder is stored descending (β: 1→0, cold→hot), and integrating
in array order would yield `∫₁⁰ = −log Z`. The function sorts ascending
so the sign is `+log Z` regardless of ladder direction. (This sign-flip
was a real bug — `sample_pt_emcee` once reported `−log Z`, inverting
every Bayes factor; caught by the toy-Z gate vs nested sampling on
2026-06-13 and now regression-tested.)

### TI+ — PCHIP-interpolated TI

reddemcee §2 (`src/samplers/evidence.jl:243`). Interpolate
⟨log L⟩(β) with a monotonicity-preserving cubic Hermite (PCHIP;
Fritsch & Carlson 1980, implemented inline at `evidence.jl:157`) and
integrate the smooth interpolant analytically over each Hermite
segment. Each segment integrates in closed form to
`(h/2)(yₖ + yₖ₊₁) + (h²/12)(dₖ − dₖ₊₁)` (`evidence.jl:200`).
Discretisation error is estimated by Richardson extrapolation on a
coarse ladder (every other β, anchored at the endpoints; only when
`n ≥ 5`).

```julia
log_Z, σ_Z = ti_plus(acc, betas)
```

Returns `(log_Z, σ_Z)` where `σ_Z = √(σ_D² + σ_S²)`:
- σ_D — systematic (`|Z_fine − Z_coarse|`)
- σ_S — statistical: trapezoidal-weight-propagated per-β chain SE on
  ⟨log L⟩ (assumes inter-chain independence; conservative)

**Pathology**: when `⟨log L⟩(β)` has wild curvature near `β = 0` (e.g.
trans-dim integrands averaging over many model configs), the PCHIP
coarse-grid estimate disagrees with the fine-grid by hundreds of log
units → σ_D blows up. Validated on HD 18599 Run 4 where σ_D = ±2 233.
SS+ is the better estimator in this regime.

### SS+ — geometric-bridge stepping stones

reddemcee Eq. 22 (`src/samplers/evidence.jl:311`). For each adjacent
pair `(β_k, β_{k+1})` with `Δβ = β_{k+1} − β_k`:

```
log r_k = log E_{β_k}[L^{Δβ/2}] − log E_{β_{k+1}}[L^{−Δβ/2}]
log Z   = Σ_k log r_k
```

Both expectations stream via logsumexp on the accumulator
(`ss_lse_fwd`/`ss_lse_bwd`). Halving the exponent (vs the one-leg
standard SS) reduces variance when adjacent temperatures are well
separated. Carries the same descending-ladder sign flip as the TI
integrators (`evidence.jl:326`).

```julia
log_Z, σ_Z = ss_plus(acc, betas)
```

`σ_Z` is a coarse `1/√n_min` bound (`evidence.jl:327`) — the per-pair
MC error on the logsumexp estimates is hard to estimate without
retaining samples; the bound is conservative.

**Pathology**: SS+ is the most numerically stable of the four on hard
posteriors. Use this number when the others disagree.

### H+ — hybrid TI+ ⊕ SS+

reddemcee Eq. 23–24 (`src/samplers/evidence.jl:370`). Find `β*` =
first interior knot where the integrand satisfies
`2 ⟨log L⟩_k ≥ ⟨log L⟩_{k+1}` (rectangle dominates triangle — TI's
quadrature error explodes past this knot). Use TI+ on `[0, β*]` (where
the integrand is well-behaved) and SS+ on `[β*, 1]` (where it's not),
each on a sliced copy of the accumulator, and add.

```julia
log_Z, σ_Z, β_star = hybrid_evidence(acc, betas)
```

If no `β*` exists (well-behaved integrand all the way), H+ falls back
to pure TI+ and returns `β_star = 1.0`. With fewer than 3 temperatures
it also degrades to TI+ (`evidence.jl:373`).

## `evidence_report` — the bundled output

`evidence_report(acc, betas)` (`src/samplers/evidence.jl:461`) returns
an `EvidenceReport` (`evidence.jl:432`):

```julia
struct EvidenceReport
    ti               :: Tuple{Float64, Float64}   # (log_Z, σ); σ=0 for TI
    ti_plus          :: Tuple{Float64, Float64}
    ss_plus          :: Tuple{Float64, Float64}
    hybrid           :: Tuple{Float64, Float64}
    hybrid_beta_star :: Float64                    # H+ knot location
end
```

Access the numbers directly: `report.ti_plus[1]` is TI+ log Z,
`report.ti_plus[2]` its σ; likewise `report.ss_plus`, `report.hybrid`,
`report.ti`; `report.hybrid_beta_star` is the H+ switch knot.

Pretty-printed via `show(::IO, ::EvidenceReport)` (`evidence.jl:471`):

```
EvidenceReport:
  TI  (trapezoidal) =    -5984.6
  TI+ (PCHIP)       =    -5984.6 ± 0.0281
  SS+ (geom-bridge) =    -5993.7 ± 0.0020
  H+  (β* = 1.000)  =    -5984.6 ± 0.0281
```

## Reading the evidence out of a real run

Pull the full stack off the result struct (pt_emcee / pt_whitening):

```julia
res = sample_pt_emcee(target, data; n_temps = 12)
res.log_evidence            # bridge if usable, else a quotable H+ within laplace_switch_tol
                            # of mode-Laplace, else mode-Laplace (with a warning)
ev  = res.evidence          # the EvidenceReport (raw, quotable or not)
ev.ti_plus, ev.ss_plus      # (log_Z, σ) pairs to compare
Nereus._tempered_quotable(res.betas, res.acceptance_swap)   # (ok, why)
ev.hybrid_beta_star         # where H+ switched TI+→SS+
```

For the trans-dim ensemble sampler the field is named differently:

```julia
res = sample_transdim_pt_emcee(target, data; td = td)
res.log_evidence            # H+ if quotable, else NaN
ev  = res.evidence_report   # EvidenceReport (field typed Any)
```

For the tuple-returning samplers:

```julia
chains, log_z          = sample_pt(target)            # TI+ headline
chains, log_z, n_evals = sample_pt(target; td = td)   # trans-dim 3-tuple
chains, log_z, report, ev = sample_pt_hmc(target)    # report is EvidenceReport
```

### Through `run_job`

When you drive Nereus via `Nereus.run_job` (the JSON/Dict
dispatcher — see [JOB_CONFIG.md](../JOB_CONFIG.md)),
every sampler result is normalised so `log_evidence` is always present,
and the run summary surfaces it as the JSON key **`log_z`**
(`src/runner.jl:2683`). Samplers with no evidence at all (e.g.
`map`, `nuts`, `rjmcmc`, `moms`) return `log_evidence = NaN`
(`runner.jl:1525`, `1533`, `1579`) and the value is written only when
finite (the JSON contract forbids raw `NaN`). Note that `pa`/`smc`
(population annealing) and the nested family (`nested`, `nested_ins`,
`nested_dynamic`, `daedalus`) carry their own `log_evidence` that is
**not** from the β-ladder stack on this page — `pa`/`smc` report a
population-annealing free-energy estimate, the NS family report
Skilling/Feroz `log Z`. The
sampler names that route through the PT evidence stack are
`"pt"`, `"pt_emcee"`, `"transdim_pt_emcee"`,
`"pt_whitening"`, and `"pt_hmc"` (`src/runner.jl:1499`–`1560`).

**`summary.json` carries an `evidence` block**, not just `log_z`: every
estimator the run produced with its standard error, plus `reported` naming
which one `log_z` came from. Read it before quoting a number — on a measured
HD 18599 run the four tempered estimators spanned 80 in ln Z while TI+ reported
`se = 186`, none of which a bare `log_z` would have shown.

⚠ **`run_job` fits could not compute bridge at all until 2026-08-27.** The
runner builds its target with `unconstrained = false`, so `target.transform`
is `nothing` and `sample_pt_emcee` skips bridge — every job silently fell
through to the tempered stack, the one estimator that can sit low by >100 in ln Z
while its four variants agree to a decimal. Bridge is now recomputed after the
fit against an unconstrained target built from the same `params` and `data`
(chains untouched), and `log_z` is promoted to it **only when the chain has
converged and carries the effective sample size its reference needs**
(`_bridge_guard`, below); otherwise bridge is
recorded with `bridge_not_reported` saying why. mode-Laplace is computed there
too, on the same unconstrained target (the bounded target the sampler ran on
has none), and `log_z` is then chosen by Jose's rule: the tempered value
already reported if it is quotable and within `laplace_switch_tol` of
mode-Laplace, else mode-Laplace with a warning, `NaN` only with neither. A
nested headline, or a bridge the engine already reported, is kept; under
`untemper_transit` with photometry the tempered value is kept, as in
`sample_pt_emcee`. Trans-dim chains are skipped — a single Gaussian reference
over a fixed `R^n` is undefined across mixed dimensions.

Measured on five HD 18599 fixed configurations: four shift by ≤ 6 in ln Z between
tempered and bridge, and ActivityGP shifts by **59.9** (−1234.6 → −1174.7) —
the one badly mixed run (worst R-hat 3.91). If you have results from a
`run_job` fit predating this, re-run or recompute the evidence.

The same `log_z` is fed into the LOO/log-Z model-comparison summary
(`loo_compare_log_z`, `runner.jl:2355`) so cross-run Bayes factors are
consistent.

### The evidence of a fit that has not converged

The evidence of a fit that has not converged is reported, never withheld, and
flagged: `evidence_reliable = false` sits next to it in `summary.json` (top level,
`evidence`, `run_info`), `evidence_unreliable_reasons` lists the convergence checks
that failed (the R̂/ESS gate, the fit-health convergence check, the trans-dim
occupancy health, a MAP optimiser that did not converge, a run stopped early by a
budget or an interrupt), and, when `log_z` is the mode-Laplace fallback, says so. A
warning prints the same text. It applies to every estimator the summary can carry
(TI, TI⁺, SS⁺, H⁺, bridge, nested, mode-Laplace). `evidence_reliable` is `null` when
nothing assessed the run. The verdict is the one `converged` of the summary: see
[Trans-dimensional sampling](transdim.md).

### Beside the evidence: BIC, AIC and χ²

Every run also writes `model_stats` to `summary.json`: ln L at the
maximum-likelihood draw, k, n, BIC, AIC and χ² per data channel, with `ln_Z`,
its error and `evidence_reliable` copied beside them (see
[Diagnostics](diagnostics.md), `compute_model_stats`). BIC and AIC are
large-n, Gaussian-likelihood approximations; the evidence is the Bayesian
quantity, and the one to compare models with once it is reliable.

## Validation status

`test/test_evidence_gaussian.jl` validates all four estimators against
an analytic log Z (2D Gaussian likelihood × uniform-box prior, `log Z
= −d · log(2L)`, L = 10). The draws at each rung are exact and
independent (the tempered posterior factorizes into one truncated normal
per coordinate), 20 000 per rung on a 16-rung geometric ladder from
β = 1 to 1e-4, so the test checks the estimators and not a sampler:

| Estimator | Log Z | Error vs truth |
|---|---|---|
| TI  | -6.163 | 0.172 |
| TI+ | -5.988 | 0.003 |
| SS+ | -5.996 | 0.004 |
| H+  | -5.988 | 0.003 |

The test PASS bar (`test_evidence_gaussian.jl:62`, `64`) is each
estimator within `TOL = 0.5` in ln Z of the analytic value **and** a
mutual spread `< 1.0` in ln Z. All four pass; the mutual spread is ~0.18
in log Z, nearly all of it the trapezoidal TI's discretization. On exact
draws the estimators are correct. The file also carries a regression
guard for the descending-β sign flip: the same draws on the ascending
ladder give the same numbers, and log Z stays negative
(`test_evidence_gaussian.jl:71-74`).

Independent cross-validation: TI+/SS+/H+ agree with the analytic
log Z to `< 0.01` in ln Z on the 2D-Gaussian × box. Earlier HD 18599
disagreements were
sampling/ladder-resolution effects, **not** estimator bugs — use
`≥ 10` PT temperatures for trustworthy numbers.

## Mode-Laplace — a phase-transition-immune cross-check

The tempered estimators above all integrate `⟨log L⟩` along the temperature
ladder. On a **high-SNR / signal-locked posterior** (a strong Keplerian, a
well-detected astrometric orbit) the tempered path has a *first-order phase
transition*: `⟨log L⟩(β)` jumps almost discontinuously near `β = 1`, one pair
of adjacent temperatures is stuck at ~0.6 % swap acceptance no matter how many
rungs you add, and TI / SS+ / H+ are all biased **low by 10³–10⁴ log units**.
Worse for model selection, the bias is *model-dependent* — it lives on the
model that contains the signal, not the noise-only null — so it does **not**
cancel in a `Δ log Z` Bayes factor.

`sample_pt_emcee` and `sample_pt_hmc` therefore also compute a
**mode-anchored Laplace** estimate from their own cold chain (and run_job
after the fit):

```
log Z ≈ log q(mode) + (d/2)·log 2π + ½·logdet Σ_local
```

all in the unconstrained space: `log q` is the log posterior density there,
the bounded one plus the log-Jacobian of the map, anchored on the max-`log q`
cold sample (the *mode*, not the mean — a multimodal mean falls in a density
valley), with `Σ_local` the sample covariance of the closest 30% of draws,
divided by the factor `c = F_{d+2}(q)/F_d(q)` (`F_k` the χ²_k CDF, `q` the cut's
squared Mahalanobis radius) by which that cut shrinks a Gaussian's
covariance. It **never tempers** (immune to the phase transition) and uses
the *sample* covariance rather than the Hessian (robust to railed MAPs, where
a Hessian Laplace goes singular / NaN). The chain's `:lp` may hold either
density (pt_emcee's is the bounded one, pt_hmc's and NUTS's the unconstrained
one); which is checked against a full evaluation at a few draws, and without
`:lp` every draw is evaluated.

Until 2026-11-12 both corrections were missing. On an RV + Hipparcos-IAD
companion (bridge 163.88 at i = 89.5°, 165.51 at 5°, 162.08 with e free)
pt_emcee's value sat Δln Z = 1.1 above bridge — the missing Jacobian (−3.7
in ln Z at the mode) less the shrunk covariance (−2.6 in ln Z for d = 6) — and
pt_hmc's, whose `:lp` carries the Jacobian, 2.6 to 3.1 below; with both
corrected the two sit within 0.25 in ln Z of bridge. On 51 Peg (d = 15,
converged at 15 000 steps) it sits Δln Z = 5.5 above bridge and
reference-path, which agree to 0.07.
It carries an `O(100)`-log-unit non-Gaussian bias on pathological (railed,
multimodal) posteriors — negligible for a strong detection, worth a nested
cross-check for a marginal one.

The result carries both:

```julia
res = sample_pt_emcee(target, data; n_temps = 24)
res.evidence.ti_plus[1]      # tempered estimate (raw)
res.log_evidence_laplace     # mode-Laplace cross-check
res.log_evidence             # the one to USE (see rule below)
mode_laplace_evidence(target, res.chains)   # standalone, any cold chain
```

**Selection rule** (Jose's rule; `laplace_switch_tol`, default 50 log units).
Bridge comes first when it is usable. Otherwise, if the tempered best and the
Laplace value **agree**, the tempered one is validated — keep it (it is exact
when it works). If they **disagree** by more than the tolerance, the tempered
estimator has hit a phase transition — `log_evidence` switches to
`log_evidence_laplace` and a warning fires (reporting the minimum swap
acceptance as the corroborating signature). A tempered value from a ladder
with broken inputs is broken in the same way, and Laplace takes over. A tiny
`minimum(res.acceptance_swap)` that will not rise with more temperatures is
the independent tell-tale of the phase transition. When bridge is the
headline, a warning fires if Laplace is further from it than bridge's
standard error + 1 in ln Z.

## Bridge sampling — evidence from the posterior alone

```julia
br = bridge_evidence(target, chains; proposal = :student)
br.log_z, br.se, br.overlap, br.converged
```

For `pt_emcee` and `pt_hmc`, `bridge_n` (default `20_000`) and `bridge_proposal` (`:student`, the default, or `:gaussian`; strings in JSON) also control `run_job`'s post-fit bridge via `sampler.kwargs`, are recorded as `evidence.bridge.n_proposal` and `evidence.bridge.proposal`, and may change when resuming a checkpoint without changing the draws.

Every β-path estimator above integrates from the prior to the posterior, so all
of them depend on ⟨log L⟩ at the **hot** end. On a joint RV+transit fit that
expectation is `E_prior[log L]`, and it is tail-dominated: prior draws on
HD 18599 give a median log L of −4.9e4 with a **minimum of −1.5e7**. No ladder
resolves a quantity with that variance — measured, TI+ sat Δln Z = 118 from the
truth with a self-reported error of 0.48 in ln Z, and adding rungs, cooling
`beta_min` or enabling the adaptive ladder all moved it **further away**. That
is a bias that does not shrink with computation and cannot be tuned out.

Bridge sampling never touches the prior end. It needs only draws you already
have from the posterior plus a proposal you can sample and evaluate, and costs
`n_proposal` likelihood evaluations rather than the ~1.3e7 a nested run spends
on the same model. The posterior at the draws is read off the chain's `:lp`
(pt_emcee's is log prior + log L), once 64 of them match a full evaluation;
for a chain without one, every draw is evaluated as well.

With `p*(θ)` the unnormalised posterior, `q(θ)` a normalised proposal,
`{θ_i} ~ p` and `{φ_j} ~ q`, the optimal bridge (Meng & Wong 1996) solves

```
           (1/N2) Σ_j  l2_j / (s1·l2_j + s2·r)
    r  =   ───────────────────────────────────  ,   l = p*/q,  s = N/(N1+N2)
           (1/N1) Σ_i    1   / (s1·l1_i + s2·r)
```

and `r → Z`. Nereus solves it in logs by safeguarded Newton (4 to 8 passes over
the draws, `_bridge_iterate`; a bootstrap replicate, started at that root, 2 to
5). No copy of the draws is made: they are read off the chain as each pass
needs them, and a bootstrap resample is a count per draw. Unlike the
harmonic-mean estimator it has finite variance; unlike Laplace it assumes
nothing about Gaussianity — `q` only has to **overlap** the posterior.

**Requirements.**

- `chains` must be the β = 1 chain in the target's own parameter space.
- The target must be `unconstrained = true`. The proposal is Gaussian on ℝⁿ, so
  on a bounded parametrisation most proposal draws land outside support and are
  wasted. If your chains are in bounded space, map them through
  `transform_forward` first — an `overlap` of 0.000 is the symptom of getting
  this wrong.
- `proposal = :student` (ν = 4) is the safer default over `:gaussian`. **An
  over-narrow proposal is the one failure mode that biases bridge sampling
  badly**, because the region where `q` has no mass never gets sampled; heavier
  tails guard against it on a skewed posterior.

**Read `overlap` and `converged` before using `log_z` — but do not mistake
`overlap` for a certificate.** It counts the fraction of proposal draws that
land in the target's *support*, which is not the same as the reference covering
the posterior's *mass*. On an RV fit whose period posterior spanned its whole
prior across 23 separate modes, `overlap` read **0.99** while a single Gaussian
reference was covering almost none of it. A low value is decisive evidence of
trouble; a high value is not evidence of health.

⚠ **Mode coverage is the real precondition, and neither this estimator nor
[reference-path](#reference-path-evidence--thermodynamic-integration-without-the-prior)
can check it for you.** Both fit ONE Gaussian/Student-t to the posterior draws,
so both are valid only when a single unimodal reference can cover the mass. On a
multimodal posterior — an undetected planet, an unconstrained period, competing
aliases — use nested sampling, which explores modes natively, or supply a
mixture reference. Diagnose it directly: look at the marginal of the parameter
you suspect (period, usually) and check it is not simply reproducing its prior.

⚠ **Bridge needs a converged chain and an adequate *effective* sample size,
and it fails quietly without either.** Both biases are one-sided (always
*low*) and neither shows in bridge's own diagnostics (`overlap` reads ~1,
`se` is a bootstrap over draws that are not independent). Every bridge
headline — `sample_pt_emcee`, `sample_pt_hmc`, run_job's post-fit — therefore
goes through one guard, `_bridge_guard`, which refuses it unless

1. **the chain has converged**: the worst rank-normalised split R-hat over
   parameters (on the folded draws, as bridge reads them) is at most 1.1;
2. **`q` has the effective draws it needs**: the least bulk ESS is at least
   `q`'s `d + d(d+1)/2` free parameters (135 at `d = 15`).

A refused bridge is still written to summary.json, with
`bridge_not_reported` naming the condition that failed and its value.

*Convergence.* `q` is fitted to the draws, and bridge treats them as the
posterior's. When the walkers have not reached it, they are not: on the easy
single-planet RV fixture of the tests (12.3 d on `LogUniform(0.1, 3000)`), 32
walkers on two rungs had not found the period after 60 to 3000 steps, and
bridge read **low by 70 to 90 in ln Z** while ESS cleared the old bound — walkers
that do not move still count as about one effective draw each, so a
32-walker ensemble has an ESS floor near 32 to 64:

| steps | min ESS (need 35) | worst R-hat | bridge | truth |
|------:|------------------:|------------:|-------:|------:|
| 60 | 54 | 6.50 | −242.01 | −153.75 |
| 200 | 36 | 5.03 | −229.57 | |
| 400 | 38 | 2.83 | −223.96 | |
| 3000 | 110 | 2.39 | −222.91 | |
| 10 000 | 1222 | 1.04 | −153.77 | |
| defaults, 2 seeds | 19 800, 21 100 | 1.004 | −153.755, −153.749 | |

(Truth: bridge and reference-path on the converged runs, which agree to 0.02;
mode-Laplace −153.49. The unconverged runs sit near −223, a secondary
solution — `nested_ins` also returned −222.9 there.) Nothing built from such
draws can be trusted: reference-path read −144 to −223 on them, and
mode-Laplace −222 to −166. Only a longer run fixes it.

51 Peg as the quickstart above runs it (d = 15, 60 walkers, 3000 steps) is the
same case at scale: R-hat 1.97 and 1.74 for two seeds, ESS 215 and 230
against 135, and bridge −8720.6 and −8776.4. At 15 000 steps (R-hat 1.016
and 1.014, ESS 4300 and 4440) bridge reads −5893.86 and −5893.91, and
reference-path −5893.79 and −5893.88.

On Gaussians with exactly known log Z, chains started overdispersed and kept
from the first step (so still moving in) give, per worst R-hat:

| target | R-hat | bridge error |
|---|---:|---:|
| Gaussian, d = 7, starts at 10σ | 1.8 to 5.1 | **−23 to −37** (min ESS 1.0 to 2.4 × need) |
| Gaussian, d = 7, starts at 3σ | 2.7 / 1.34 / 1.15 / 1.05 | −0.40 / −0.10 / −0.10 / −0.05 |
| Gaussian, d = 15, starts at 3σ | 4.5 / 1.94 / 1.36 / 1.15 / 1.08 | −4.0 / −1.3 / −0.60 / −0.32 / −0.24 |
| curved, d = 15, starts at 3σ | 5.3 / 2.0 / 1.71 / 1.28 | −8.8 / −4.9 / −2.0 / −0.70 |

At R-hat ≤ 1.1 the worst error measured is 0.26 in ln Z. Converged runs sit
well below the bound: R-hat 1.008 to 1.017 for pt_emcee and 1.001 to 1.005
for pt_hmc on the RV + Hipparcos-IAD companion (i = 5°, 89.5°, e free; ESS
1150 to 4200 against 27 to 44), 1.014 to 1.019 on 51 Peg (ESS 3300 to 4400
against 65 and 135), 1.004 on the easy RV fixture with run_job's defaults.

*Effective sample size.* When the draws are strongly autocorrelated the
reference is estimated from far fewer independent points than the draw count
suggests. From stationary chains (32 walkers of random-walk Metropolis started
at exact draws, the autocorrelation dialled by the step size), bridge's error
against the ratio of the least ESS to `q`'s parameter count, and the worst
R-hat (each row a mean of 3 chains; ✓ = reported by the guard):

| target | ESS / need | R-hat | bridge error | |
|---|---:|---:|---:|:-:|
| Gaussian, d = 5 | 90 / 24 / 5.2 / 3.3 | 1.02 / 1.07 / 1.53 / 7.6 | −0.004 / −0.013 / −0.080 / −0.56 | ✓ ✓ · · |
| Gaussian, d = 10 | 12.6 / 3.5 / 1.3 / 0.52 | 1.04 / 1.16 / 1.98 / 7.3 | −0.022 / −0.072 / −0.29 / −0.61 | ✓ · · · |
| Gaussian, d = 15 | 3.8 / 1.15 / 0.55 / 0.25 | 1.06 / 1.26 / 2.46 / 8.4 | −0.064 / −0.22 / −1.03 / −1.85 | ✓ · · · |
| curved, d = 15 | 1.9 / 0.96 / 0.55 / 0.25 | 1.13 / 1.34 / 2.56 / 9.2 | −0.033 / −0.23 / −0.96 / −1.90 | · · · · |
| Gaussian, d = 30 | 0.50 / 0.22 / 0.14 / 0.07 | 1.14 / 1.48 / 3.1 / 5.1 | −0.46 / −1.53 / −5.6 / −7.4 | · · · · |
| Gaussian, d = 15, longer | 18 / 9.0 / 8.3 / 4.2 | 1.015 / 1.030 / 1.035 / 1.071 | −0.014 / −0.038 / −0.050 / −0.082 | ✓ ✓ ✓ ✓ |
| curved, d = 15, longer | 9.1 / 5.4 / 4.7 / 3.2 | 1.026 / 1.052 / 1.056 / 1.124 | −0.019 / −0.024 / −0.021 / −0.067 | ✓ ✓ ✓ · |
| Gaussian, d = 30, longer | 2.65 / 1.16 / 1.14 / 0.73 | 1.031 / 1.070 / 1.077 / 1.166 | −0.15 / −0.29 / −0.31 / −0.68 | ✓ ✓ ✓ · |

The ESS of walkers that barely move has a floor near the walker count (the
d = 5 row at 3.3 is 32 nearly frozen walkers), so the ratio alone does not
catch them; R-hat does. The worst error the guard lets through, over every
chain in the tables of this section, is 0.36 in ln Z (d = 30 at 1.15 × need);
fitting `q` on half the walkers removes even that (−0.02, below).

Measured earlier on the curved target, thinning one chain to a fixed number
of draws:

| `n_eff` | bridge error | reference-path error |
|--------:|-------------:|---------------------:|
| 20 000 (i.i.d.) | −0.009 | +0.001 |
| 1 166 | −0.012 | −0.030 |
| 146 | −0.400 | −0.008 |
| 22 | **−3.217** | +0.174 |

**Where bridge is refused on stationary draws**, reference-path is the better
number: on the chains above, its mean error stays within 0.11 in ln Z in every
row at d ≤ 15 (single chains within 0.19; d = 15 at ratio 0.25: −0.04
against −1.85), and at d = 30 within 0.06 down to ratio 0.14 (single chains
within 0.28; −0.01 against −1.53 at 0.22, +0.03 against −5.6 at 0.14); below
that it fails too (−0.31 to +3.3). On the overdispersed Gaussians it held to
0.21 at d = 7 where bridge was low by 23 to 37 in ln Z, but read +25 to +30 at
d = 15 from 10σ starts. It is not reported automatically (the headline order
is Jose's rule); call `reference_path_evidence(target, chains)`. It does not
rescue a chain that never reached the posterior (above).

What the ESS bias is: re-use of the draws `q` was fitted to. Fitting `q` on
half the walkers and evaluating bridge on the other half (independent
halves) removes much of it at ratios 0.2 to 0.55 (d = 15 at 0.55: +0.007
against −1.03; d = 30 at 0.22: −0.03 against −1.53; curved at 0.48 with the
slowest walkers: −0.92 against −2.40), and overshoots at the lowest (+2 to +9
at d = 30, ratio 0.07 to 0.13). A split in time, where both halves come from
the same autocorrelated walkers, did not (−2.784 at `n_eff = 22`). It is not *displacement* of the reference — bridge absorbs a
`q` shifted by 1σ or mis-scaled from ×0.6 to ×2.5 with no measurable error.

⚠ **Adequate ESS is necessary, not sufficient — and there is an open
discrepancy on real targets.** On the analytic target above the two estimators
agree to hundredths in ln Z once the chain is well mixed. On the real 51 Peg
posterior (1691 RVs, 15 parameters, `n_eff` ≈ 9000 against 135 parameters in
`q`) they do **not**: bridge reads −5899.4 and reference-path −5894.8, a gap of
**4.6 in ln Z**. Both are internally converged and neither's error bar covers it:

  - bridge is stable across proposals — Gaussian −5899.480, Student-t
    −5899.383 (Δln Z = 0.10 apart), `se` ≈ 0.03, `overlap` = 1.0000;
  - reference-path is stable across resolutions — −5894.773 at 1024
    particles, −5894.909 at 2048 with more steps (Δln Z = 0.14 apart), ESS
    84–92%.

Ruled out as causes: low effective sample size, restricted support
(`support_frac` = 0.990), non-finite draws being filtered (0 of 80 000),
proposal tail weight, and chain mixing. The cause is not currently known, so
on a real multi-instrument RV posterior treat **a few in ln Z as the systematic
floor** on any single prior-free log Z, quote which estimator produced it, and
do not read a Bayes factor of that size as meaningful unless both estimators
agree on it.

That run's R-hat was not recorded. Two 15 000-step runs of the quickstart
configuration (R-hat 1.016 and 1.014, ESS 4300 and 4440) give bridge
−5893.86 and −5893.91 against reference-path −5893.79 and −5893.88: within
0.07, and near the reference-path value above rather than the bridge one.

**Validation.** Error of **0.003 in ln Z** against an analytic 22-dimensional
target. On the real HD 18599 RVPM posterior, `log_z = 11466.13 ± 0.02` with
`overlap = 1.000`, from both the Student-t and Gaussian proposals
(11466.13 vs 11466.12) — against a mode-Laplace cross-check of ~11467 and a
nested value of 11470, while TI+/SS+ on the same run sat low by 117–245 in ln Z.

## Reference-path evidence — thermodynamic integration without the prior

```julia
rp = reference_path_evidence(target, chains)
rp.log_z          # the number to quote (AIS)
rp.log_z_ti       # same particles, path integral — a MIXING check
rp.ess, rp.accept, rp.support_frac
```

Bridge sampling avoids the prior by not using a path at all. This does the
opposite: it keeps thermodynamic integration and **moves the cold end**.

Let `q` be a normalised reference fitted to the posterior — the same Gaussian /
Student-t that [`bridge_evidence`](#bridge-sampling--evidence-from-the-posterior-alone)
builds. Define

```
gamma_beta(y) = q(y) * exp(beta * f(y)),     f(y) = log p*(y) - log q(y)
```

so `gamma_0 = q` with `Z_0 = 1` — and `q` can be sampled **exactly**, so there is
no equilibration problem at the cold end — while `gamma_1 = p*` with `Z_1 = Z`.
Then

```
log Z = INT_0^1 E_{p_beta}[f] d beta
```

The path is short because `q` already resembles the posterior, so there is no
phase transition to resolve and no expectation is ever taken under the prior.
This is the fix for the failure documented above: it is the *path* that breaks
TI/TI+/SS+/H+ on a signal-locked target, not the estimators, which reproduce an
analytic log Z to <0.01 on a well-behaved one.

**Two estimates, and their difference is a diagnostic.**

- `log_z_ais` (reported as `log_z`) is annealed importance sampling,
  `log w = SUM_k (beta_k - beta_{k-1}) f(y_{k-1})`. It is unbiased in `Z` for
  **any** kernel leaving `p_beta` invariant, so it does not care how well the
  particles mix.
- `log_z_ti` integrates `E[f]` over the same particles. Path sampling **does**
  require equilibration at each rung.

Measured on the 22-D analytic target with a deliberately mismatched Student-t
reference, TI's error runs **-3.21 / -0.79 / -0.10 / -0.02** in ln Z at
`n_steps` = 2 / 8 / 32 / 128, while AIS stays within 0.03 throughout. So a gap
between them means *raise `n_steps`* (and watch `ess` rise with it) — it is not
a second opinion on the arithmetic.

Contrast TI+/SS+/H+, which all read one shared `mean_logL` array: a bias at any
rung appears identically in all of them, which is why they agreed to 2.6 in ln Z on
HD 18599 while all being wrong by 147 in ln Z.

**Defaults and requirements.**

- `proposal = :gaussian` here, the **opposite** of `bridge_evidence`, and
  deliberately. Bridge only needs `q` to overlap the posterior, so heavy tails
  are free insurance. Here `q` is the cold end of a path the particles are
  annealed along, so a much broader reference lengthens the path and costs
  equilibration — the Student-t reference needed ~16x more `n_steps` to bring TI
  into agreement, at no benefit to AIS.
- As for bridge, `chains` must be the beta = 1 chain and the target must be
  `unconstrained = true`; draws are mapped through `transform_forward` before
  `q` is fitted.
- `support_frac` reports the fraction of reference draws inside the target's
  support. `log_z_ti` is returned as `NaN` when that is below 1, because
  `E_q[f]` is then `-Inf` and the path integral is genuinely undefined. AIS is
  unaffected — an out-of-support particle simply carries `w = 0`.

**Validation.**

*Controlled target.* Error **0.0001-0.0015 in ln Z** across seeds against the
analytic 22-D target (`test/test_reference_path_evidence.jl`), AIS and TI
agreeing to better than 0.05, `ess` 511/512. Critically, it also holds under a
deliberately MISMATCHED reference -- mean shifted 1 sigma, scale x1.5, x2.5,
x0.6 give -0.030 / -0.004 / +0.090 / -0.089 in ln Z -- which is the case that
matters, because fitting `q` to draws from the target itself tests the reference
rather than the annealing.

*Real signal-locked target.* 51 Peg b (1691 RVs, 5 instruments, 15 free
parameters, P = 4.23080 +/- 0.00000 d, K = 56.16 +/- 0.24 m/s):

| estimator | log Z |
|---|---|
| TI+ | -6073.24 |
| SS+ | -6097.41 |
| H+ | -6073.24 |
| bridge (student) | -5896.91 +/- 0.03 |
| bridge (gaussian) | -5897.04 +/- 0.03 |
| reference-path (512 particles) | -5893.26 |
| reference-path (2048 particles) | -5893.08 |

**The tempered stack is low by ~176 in ln Z**, with TI+ and H+ agreeing to the second
decimal while both being wrong -- the failure this page describes, measured on a
real target rather than asserted. The two prior-free estimators agree to 3.8
in ln Z and reference-path is stable in particle count (ESS 1929/2048).

That residual 3.8 in ln Z between bridge and reference-path is unexplained: both
report sigma ~ 0.03 and both are stable, so it is not sampling noise. Treat a
Bayes factor resting on less than Δln Z ~ 5 from either of them with suspicion
until it is resolved. Two converged runs of the quickstart configuration
(15 000 steps, R-hat 1.016 and 1.014) put them within 0.07 (bridge −5893.86
and −5893.91, reference-path −5893.79 and −5893.88), which points at that
run rather than the estimators; its R-hat was not recorded. On them
mode-Laplace sits Δln Z = 5.5 above both, and the tempered stack, on the
quickstart's 8 rungs, 93 to 112 in ln Z (TI+, H+) and 55 to 66 (SS+) below.

## Practical guidance

- **Fixed-dim PT on a single posterior**: take `res.log_evidence`, which is
  bridge where the sampler computes it, a tempered value only when its ladder
  is quotable (and, for `sample_pt_emcee`, it agrees with mode-Laplace), and
  otherwise mode-Laplace with a warning (see the table above).

  ⚠ **But mutual agreement between TI/TI+/SS+/H+ is NOT evidence that they are
  right.** All four read the same shared `mean_logL[k]` array, so a bias in
  ⟨log L⟩ at any rung appears identically in every one of them. On a measured
  HD 18599 run the four agreed with each other to **2.6 in ln Z while all being
  wrong by 147 in ln Z**. Corroborate against something that does not temper —
  `bridge_evidence` or the mode-Laplace value — before quoting a number,
  especially for a Bayes factor.
- **Trans-dim PT**: the TI+ Richardson term blows up (PCHIP can't
  track the ⟨log L⟩(β) curvature when the integrand averages over
  multiple configs). SS+ (`res.evidence_report.ss_plus[1]`) is the
  stepping-stone cross-check, with the same hottest-rung head correction; `res.log_evidence` is `NaN` otherwise. A spread of
  ~1 000 log units across estimators is normal on hard trans-dim targets.
- **NS log Z cross-check**: compare PT's evidence to `sample_nested`'s
  log Z, an independent estimate. NS under-decorrelated by too few slices
  or walks per replacement comes out **high**: its live points descend
  from too few parents, so each iteration shrinks the prior volume by
  more than the `1/n_live` NS credits, and the high likelihoods get too
  much of it. See the `slices` / `n_walks` defaults in
  [the samplers page](samplers.md). `sample_nested_ins`'s `log_z_ins` is
  not an evidence (`INSResult`).
- **Ladder length matters.** Use `≥ 10` temperatures; a too-coarse
  ladder inflates TI quadrature error and destabilises the SS+ pairs.
  `sample_pt_hmc` and `sample_pt_emcee`/`sample_pt_whitening` support
  `adapt_ladder` to re-grid β by thermodynamic length (√Var log L),
  which minimises discretisation error (`pt_hmc.jl:99`,
  `pt_emcee.jl:986`).
- **Bayes factors across runs**: compute as `Δ log Z`, with σ combined
  in quadrature. Use the **same estimator** for both runs (e.g. both
  SS+). Through `run_job`, compare the `log_z` summary keys. **If either
  run involves a high-SNR signal** (a strong planet vs. a noise-only null),
  the tempered estimators are biased *asymmetrically* and the factor is
  wrong — use bridge (`res.log_evidence_bridge`, the headline of
  `sample_pt_emcee` and `sample_pt_hmc` when usable) or, failing it,
  `res.log_evidence` (which then switches to the mode-Laplace cross-check);
  see [Mode-Laplace](#mode-laplace--a-phase-transition-immune-cross-check).

For per-configuration evidence in trans-dim noise-model selection, see
[Trans-dimensional](transdim.md) — the joint (N\_p, noise-config)
posterior occupancies are interpreted as a Bayes-factor matrix
(occupancy ≈ P(M|D)), which is a *model-selection* statistic, distinct
from the single-model β-ladder log Z on this page.
