# Samplers

Nereus ships a wide menu of samplers across six algorithmic families.
Most take the `(target, data; kwargs...)` (or `(target; kwargs...)`)
signature and return chains + diagnostics. This page is the reference
for which to pick, how to call each, and — crucially — the exact
`sampler.name` string `run_job` dispatches on.

Every claim below is grounded in `src/samplers/*.jl` and the
`_dispatch_sampler` map in `src/runner.jl`. Defaults shown are the
**actual function defaults**, not aspirational ones.

## run_job-dispatchable samplers

`Nereus.run_job` accepts a `sampler` block of the form
`{"name": "...", "kwargs": {...}}`. The recognised `name` strings
(`runner.jl`'s `_KNOWN_SAMPLERS`) are:

| `sampler.name` | function | fixed/trans-dim | needs `transdim` block | gives log Z |
|---|---|:---:|:---:|:---:|
| `pt_emcee`          | `sample_pt_emcee`          | fixed | — | yes (bridge / H⁺ / mode-Laplace) |
| `transdim_pt_emcee` | `sample_transdim_pt_emcee` | trans | **required** | occupancy |
| `pt`               | `sample_pt`               | both  | optional (`td`) | quotable TI⁺ |
| `pt_hmc`           | `sample_pt_hmc`           | fixed | — | yes (bridge / SS⁺ / mode-Laplace) |
| `pt_whitening` (deprecated) | `sample_pt_whitening`     | fixed | — | yes |
| `rjmcmc`           | `sample_rjmcmc`           | trans | **required** | — (NaN) |
| `moms`             | `sample_moms`             | trans | **required** | — (NaN) |
| `daedalus`          | `sample_daedalus`          | trans | **required** | yes (NS) |
| `nested`           | `sample_nested`           | fixed | — | yes (NS) |
| `nested_ins`       | `sample_nested_ins`       | fixed | — | yes (NS) |
| `nested_dynamic`   | `sample_nested_dynamic`   | fixed | — | yes (dynamic NS) |
| `pa`               | `sample_pa`               | fixed | — | yes (PA) |
| `smc`              | `sample_smc`              | fixed | — | yes (→ PA) |
| `nuts`             | `sample_nuts`             | fixed | — | — (NaN) |
| `ofti`             | `ofti_sample`             | fixed | — | — (NaN) |
| `ensemble`         | `sample_ensemble`         | fixed | — | — (NaN) |
| `ess`              | `sample_ess`              | fixed | — | — (NaN) |

`_SAMPLERS_REQUIRE_TD = {transdim_pt_emcee, rjmcmc, moms, daedalus}` — these
error at dispatch if no `transdim` block is present. `pt` also accepts
trans-dim (a `td=` `TransDimConfig`); the rest are fixed-dim.

!!! note "JSON kwarg coercion"
    `run_job` coerces **every** string in `sampler.kwargs` to a Julia
    `Symbol` (no sampler declares a `String` kwarg), so `"proposal":
    "rslice"` arrives as `:rslice`. It also validates kwargs against the
    dispatched function's signature (`_SAMPLER_FNS` is `ENGINES`, so every
    `run_job` sampler, `pt_hmc` included, is checked) and raises an
    actionable error listing the valid kwargs.

### Library-only samplers (not `run_job`-dispatchable)

`map` is in the engine registry (`ENGINES`, so `fit_*` and `run_engine` reach it)
but `run_job` refuses it: it returns a point estimate with no chains, and
summarising one point as a posterior would be wrong. `sample_ensemble` (`ensemble`)
and `sample_ess` (`ess`) are `run_job`-dispatchable, in the table above.
Both are exported and callable from Julia, and neither can be selected
from a job config:

- `sample_map` — L-BFGS MAP + Laplace evidence.
- `pathfinder_init` — Pathfinder warmstart / approximate posterior draws.

`sample_map` and `pathfinder_init` are primarily *internal* warmstart
machinery (used by `sample_pt`'s `init_strategy=:pathfinder`, `sample_nuts`,
`sample_pt_emcee`'s `:map_scatter`/`:pathfinder` init), but you can call them
directly.

---

## Checkpoint, stop and resume

The checkpointing samplers are `pt_emcee`, `transdim_pt_emcee`, `pt_whitening`,
`pt`, `pt_hmc`, `ensemble`, `ess`, `nuts`, `moms` and `rjmcmc`. Set
`checkpoint = "pt_emcee_state.jls"` (using the appropriate sampler name) and
`checkpoint_interval = 900` for periodic state saves. `run_job` supplies
`<output_dir>/<sampler>_state.jls` by default. Resume with the same checkpoint
and `resume = true`, keeping the data, model, seed and trajectory settings the
same. The total step/sample budget can be increased. The existing restrictions
on informed-birth configurations in `pt` and `moms` still apply.

With a checkpoint configured, SIGTERM and SIGINT request a stop at a complete
step boundary, including during burn-in. Each live chain writes its normal
resume state, progress output is flushed, and the process logs
`STOPPED_BY_SIGNAL checkpoint written at step N`. The process exits with
**143 for SIGTERM** or **130 for SIGINT**. This stops the worker process;
use `stop_file` for a PT ensemble run that should return its draws normally.
Without checkpointing, signal behavior is unchanged.

A signal does not interrupt initialization, a likelihood evaluation or a
partially completed step. Initialization finishes before the first resumable
state can be saved. Allow the current step and checkpoint serialization to finish in the
container's stop grace period, for example `docker stop --time 120 <container>`.
`pt_hmc` also saves partially completed warm-up, including its adaptation and
RNG states, so resuming continues from that boundary with the same AdvancedHMC
version. Parallel chains finish their boundary saves before the process exits.
Live chains sharing adaptive circular charts (`ensemble`, `moms`, `rjmcmc`,
and PT-HMC warm-up) coordinate their stop boundary so every participant remains
in any pending pooled re-cut. Already completed chains are saved and joined
without extending the live chains' stop target.

Checkpoint files use the existing resume format. A new state is serialized to
a unique temporary file beside the checkpoint, closed, and atomically renamed
over the old file. SIGKILL during serialization leaves the previous checkpoint
readable; an abandoned temporary file is never read by resume. SIGKILL cannot
request a fresh checkpoint.

On Linux, default Julia startup is supported in each sampler's supported
calling contexts. This includes main-task and asynchronous callers, and
worker-task callers for samplers such as `ensemble` that support them, also
through `run_job` with `timeout_sec`. Signal handling preserves the samplers'
existing scheduling requirements: for example, PT-HMC's static sweep loops
still require a caller on Julia's main thread. Nereus arranges signal delivery
on Julia's main OS thread while the sampler runs. Start Julia
with `--handle-signals=no` on macOS, where Julia's kqueue listener observes
signals independently of native handlers, and use that setting for embedded
runtimes that manage signal ownership themselves. Nereus installs its handlers
only while a checkpointing sampler is active and restores the previous
dispositions and affected OS thread's signal mask on normal return or error.
Only one independent checkpointing sampler can own process signals at a time;
a concurrent call is rejected before changing signal state. Use separate
processes for independent runs. Windows console events are not covered by this
POSIX signal stop path.

## Picking a sampler

| Problem | Use |
|---|---|
| Characterise a known planet, fixed N\_p, multimodal/weak signal | `sample_pt_emcee` |
| Same, with gradients available, tempered evidence checked against bridge | `sample_pt_hmc` |
| Same, smooth/unimodal, gradients available | `sample_nuts` |
| Same, GP-heavy nuisance, Gaussian-ish prior | `sample_ess` |
| Same, emcee-style single-temperature ensemble | `sample_ensemble` |
| Multimodal astrometric / visual orbit (fixed-dim) | `sample_pt_emcee` (prior-init) |
| Trans-dim over N\_p (planet count) | `sample_transdim_pt_emcee` |
| Trans-dim over noise configs (model selection) | `sample_transdim_pt_emcee` (`td.noise=true` + `noise_exclusion_groups`) |
| Trans-dim variable selection without Jacobians | `sample_moms` |
| Trans-dim + per-config evidence (Bayes-factor matrix) | `sample_daedalus` |
| Lightweight trans-dim baseline | `sample_rjmcmc` |
| Clean fixed-dim log Z (single run) | `sample_nested` |
| NS evidence from Nereus's own loop / dynamic allocation | `sample_nested_ins` / `sample_nested_dynamic` |
| Visual-orbit fit (rel-astrom only, sparse arc, `:a_driven`) | `ofti_sample` |
| Quick MAP / Laplace evidence / seed for PT | `sample_map` / `pathfinder_init` |

On curved RV posteriors (eccentric ridges) `sample_nested` with `:rslice`
and its default chain length gives pt_emcee's log Z (within 0.06 on an
eccentric RV fit): the slices take only their directions from the
ellipsoidal bound, so it does not have to conform to the ridge. An earlier
note here called the NS bias there structural; it was measured while every
chain step restarted from the copied live point. `:rwalk`'s value there
is the highest of the defaults, high by 0.18 in ln Z (see the defaults table
below). See [Evidence](evidence.md).

---

## Rossiter-McLaughlin & PPC consistency

Several `planet_modes` now carry a Rossiter-McLaughlin (RM) source
(`src/model.jl`):

- `RVPM_RM`, `RVPMAS_RM` — Hirano+ 2011 analytic RM (`src/rm.jl`).
- `RVPM_RM_R`, `RVPMAS_RM_R` — the "Reloaded" RM variant.

These add two parameters per RM-enabled planet: `v_sin_i_star` (stellar
projected rotation, m/s) and `lambda_k<k>` (sky-projected spin–orbit
obliquity, rad). The RM anomaly is included **inside** `rv_predictions`
(`src/likelihood.jl`), so it is part of the likelihood every sampler
optimises — and therefore PPC, residuals, and RV plots are RM-consistent
out of the box (no special sampler handling needed). The dedicated
RM diagnostic plot is `rm_anomaly` (`plot_rm`).

This page does not re-document model/plot config — see
[Job config](../JOB_CONFIG.md) — but note these sampler-adjacent additions:

- New plots: `rm_anomaly`, `transit_overlay` (`plot_transit_overlay_fit`,
  per-transit QC gallery), `rv_components` (`plot_rv_components`, RV model
  decomposition — distinct from `rv_timeseries`). `ttv_oc` now renders for
  single-planet fits (data-only O-C; `planet_b_k=0`).
- `ActivityGP` is `run_job`-drivable as a `noise_models` entry
  (`{"kind":"ActivityGP", "instruments":[...], "kwargs":{"channels":["bis","fwhm"], "use_derivative":true}}`).
  Indicator data + **errors** are required: add `<name>`/`<name>_err`
  arrays to an RV `values` block (e.g. `bis`/`bis_err`), or use
  `indicator_cols` + matching `<col>_err` columns in a CSV RV block.
- The PPC residual periodogram caps the grid at ≤ 20000 frequencies and
  uses an analytic FAP, so PPC no longer takes hours on long-baseline RV.

---

## Parallel tempering family

The PT family is Nereus's production workhorse for any multimodal
posterior. A β-ladder breaks cold-chain mode trapping, and evidence falls
out via the [Evidence](evidence.md) stack.

### `sample_pt_emcee` — `name: "pt_emcee"`

Parallel-tempered affine-invariant ensemble MCMC ([Vousden+ 2016](https://ui.adsabs.harvard.edu/abs/2016MNRAS.455.1919V/abstract)).
Multiple Goodman-Weare stretch walkers per temperature. **Fixed-dim
only.** The production recoverer for fixed-N\_p multimodal / weak-signal
targets. Walkers live in **bounded** space, on the scale each prior is flat
on: a `LogUniformPrior` parameter moves in `log x`, a `ModJeffreysPrior` one
in `log(x + knee)`. Draws are reported in `x`. During burn-in, walkers stranded
in a region whose total posterior mass is provably below e⁻¹⁰ of the mode's
are moved onto the mode (`prune_stranded`); the recorded chain is ordinary MCMC.

```julia
res = sample_pt_emcee(target, data;
    n_temps        = 16,
    n_walkers      = 100,              # auto-raised to ≥ 2·n_dim+2, made even
    n_steps        = 3000,
    n_burnin       = 2000,
    prune_stranded = true,             # burn-in only; see the docstring
    trim_burnin    = false,            # drop recorded steps of walkers still settling (below)
    node_flip      = 0.1,              # per-step probability of the (Ω, ω) -> (Ω+π, ω+π) mirror of astrometry-only planets
    informed_init  = false,            # start planets from their residual periodograms (below)
    period_jump_prob = 0.0,            # per walker/step/planet probability of a period jump (below)
    swap_min       = 0.05,             # least adjacent swap rate at which a tempered log Z is quoted
    betas          = nothing,          # default: geometric from β = 1 down to beta_min
    beta_min       = 1e-4,             # hottest β; β_i = beta_min^(i/(n_temps-1)), i = 0..n_temps-1
    stretch_a      = 2.0,
    de_move        = 0.5,              # share of within-rung moves that are DE (below)
    init           = nothing,          # bounded-space point; else init_strategy
    init_strategy  = :prior,           # :prior | :pathfinder | :map_scatter
    pf_n_runs      = 2,                # only used by :pathfinder
    seed           = 1,
    thin           = 1,
    show_progress  = true,
    adapt_ladder   = nothing,          # adapt the built ladder in burn-in; explicit betas stay fixed
    ladder_adapt_method = :barrier,    # :barrier (Syed+ 2022) | :vousden
    ladder_adapt_window = 50,
    ladder_adapt_ν0     = 10.0,
    ladder_adapt_K      = 1.0,
    convergence_stop    = false,       # stop early on R̂/ESS gates
    science_params      = nothing,     # gating param set; default planet block + rho_s
    rhat_threshold      = 1.01,
    tail_ess_threshold  = 1000,
    n_converged_checks  = 3,
    min_steps           = 0,
    diag_every          = 0,
    max_seconds         = Inf,         # wall-clock limit, ends production gracefully
    max_evals           = Inf,         # likelihood-evaluation limit, likewise
    stop_file           = nothing,     # a file whose appearance stops the run
)
```

`init_strategy`:
- `:prior` **(default, astroEMPEROR-style)** — every walker at every
  temperature draws independently from the prior. Wide dispersion + swap-down
  from hot chains carries the high-likelihood region to the cold β=1 chain.
  The robust choice on multimodal / wide-prior targets.
- `:pathfinder` — `pathfinder_init` + per-walker draws (`pf_n_runs` basins).
  Tight cloud near one basin; collapses ensemble diversity when the
  Pathfinder MVN is a poor fit (Pareto k > 1).
- `:map_scatter` — `sample_map` MAP + small Gaussian scatter. Only safe
  when the posterior is approximately Gaussian around the MAP.

Any other value is an `ArgumentError`.

`de_move`: per walker and step, the probability of a differential-evolution
move (ter Braak 2006), x' = x + γ(x_j − x_k) + ε with j ≠ k from the other half
of the walkers at the same temperature, in place of the stretch move. The
stretch move proposes along the chord through two walkers, which leaves a thin
curved ridge almost always: walkers that burn-in left on the constant-duration
ridge of a transit fit stayed there, all together, with R-hat at 1.0002. The
difference of two walkers on the ridge points along it. The default share,
0.5, gave 1.09 ± 0.02 times the stretch-only ESS per likelihood evaluation on
transit-only, two-planet RV and RV + Hipparcos ridge fits (shares 0.1–0.3:
1.01–1.03; tuning γ, or adding the DE-snooker, gained nothing), and a DE step
costs no more than a stretch step. The move keeps the ridge from filling
during burn-in; an ensemble already stranded on it drains only slowly (from
48 % of the walkers to a quarter over 2000 more steps), which is what the
drift check below is for. `0` is the stretch-only kernel, draw for draw. The
same move, on each sampler's own coordinates, is in `sample_transdim_pt_emcee`,
`sample_pt_whitening`, `sample_ensemble` and `sample_pa`'s stretch mutation.

Every ensemble sampler also checks its β = 1 walkers for a drift they share
(`ensemble_drift`): per parameter, the trend through the recorded steps of the
walkers' mean rank, against its autocorrelation-corrected standard error. A
drift every walker shares is what R-hat and ESS cannot see; the run warns,
names the parameters, and records the test under `drift` in the summary's
diagnostics. The remedy is a longer run or another start, and the DE move
when the run had it off.

The same samplers (`sample_pt_emcee`, `sample_transdim_pt_emcee`,
`sample_pt_whitening`, `sample_ensemble`) test whether their β = 1 walkers were
still settling into the main mode during the recorded run: a walker settles
from the start of recording until the first recorded step at which most of its
draws in a window of up to 51 recorded steps sit within the pruning's allowance
of the best walker's median over the last tenth of the run. Time below after
that first entry, however long and however late, is posterior mass and never
counts. Walkers that crossed over during recording put their climb in the
posterior; the run warns with the step they reached the mode by and what to do.
`trim_burnin = true` (default `false`) drops the recorded steps up to that
point, rounded up to the next 50-step block for the tempered samplers, and
reports the run as if recording had begun there: draws, R-hat and ESS, the
evidence and `n_burnin_used`. The run's state and its checkpoint are not
changed, so a finished run can be resumed at the same `n_steps` with the
option on. Nothing is dropped when walkers are still out of the main mode at
the end of the run and never were in it (the run is split; the warning names
the parameter that separates the modes), or when the cut would leave under a
quarter of the recorded steps. Trans-dim runs compare each model only with
itself: a walker settles until its first entry into any model's band, and a
birth after that into another model's tail sets no cut. `result.burnin_trim`
(`chains.info.burnin_trim` for `sample_ensemble`) records the test; see
`src/samplers/burnin_trim.jl`.

**Informed starts and period jumps** (opt-in; `sample_pt_emcee`,
`sample_pt_whitening`, and the fixed-k `sample_pt`). The same residual
periodogram the trans-dim `InformedBirth` proposes planets from
(`src/samplers/period_jump.jl`). For planet k it is the GLS of the RV residual
after every *other* planet (per-instrument medians for the zero points), over
k's period prior, with the yearly and sidereal-daily aliases (f ± 1/365.25 d,
f ± 1/0.99727 d) of the three strongest peaks added as components. The
proposal is a mixture: Gaussians in log P on the peaks (weights ∝ power,
aliases at half their parent's; σ = P / 2T over the RV baseline T, the
periodogram's resolution, at most the births' 5 %) plus a uniform-in-log P
floor (30 %), with K log-normal about the peak's least-squares amplitude and the
time anchor wrapped normal about its phase. Informed starts also put each RV
zero point at its instruments' median RV, scattered by its standard error.

- `informed_init = true` draws every walker's planets from that mixture (all of
  the block's slots, as a birth does: the eccentricity vector near zero, the
  rest from the prior). The residual is first searched greedily for one signal
  per planet; planet k's mixture is built after the other planets' signals, and
  its weights are flattened halfway to uniform so walkers spread over the peaks
  and aliases. Needs `init = nothing`, `init_strategy = :prior`.
  Walkers spread over several peaks start the ensemble multimodal, where the
  stretch and DE moves (which need a partner in the same mode) stall, so pair
  it with `period_jump_prob`: on a two-planet test, informed starts with the
  jump found the weak planet in 87 % of the cold draws, the jump alone in 44 %,
  informed starts alone and prior starts in under 5 %.
- `period_jump_prob = p` offers, per walker, step and eligible planet, with
  probability p, a jump accepted with the tempered Metropolis-Hastings ratio:
  with probability 3/4 an independence draw of (P, K, time anchor) from the
  mixture, log α = β Δln L + Δln p + ln q(old) − ln q(new); otherwise
  P → rP with r uniform over {2, 1/2, 3, 1/3, 3/2, 2/3}, log α = β Δln L +
  Δln p + ln r. On the ensembles' flat scale (log x for LogUniform priors) the
  cached log π carries Σ log x, which the ratio removes over the moved
  coordinates. The mixture is rebuilt from the cold rung's best walker every 50
  steps of burn-in and at its end, then fixed, so the recorded chain is a
  homogeneous Markov chain with every rung's posterior invariant. Saved in the
  checkpoint; a resumed run is bit-identical.

Eligible planets have a sampled period, an RV amplitude and RV data, are not
SB2, and the mass parametrization is not `:a_driven`. Both options off (the
default) draw exactly what the samplers drew before.

Returns a `PTemceeResult` with fields `chains`, `log_evidence` (bridge
sampling on the cold chain when usable; else H⁺ when its ladder is quotable —
valid finite inputs, including the hottest-rung head for positive `beta_min` —
and it agrees with mode-Laplace within `laplace_switch_tol`; else
`log_evidence_laplace`, with a warning), `evidence::EvidenceReport` (raw),
`acceptance_within`, `acceptance_de`,
`acceptance_swap`, `n_evals`, `drift`, and `ladder::LadderHistory` — the ladder, swap
acceptance and swap mean distance at every step, plus `⟨log L⟩` per rung,
which `plot_ladder_rates` and `plot_beta_ladder` draw. Bump `n_temps` to 15+ when log-likelihood
spans more than ~2000 log units between prior bulk and posterior peak
(needed for tight evidence-estimator agreement).

**Target must be `unconstrained = false`** (bounded space).

#### Stopping a run early

Production can be ended before `n_steps` without losing the draws. The run stops
at the last fully recorded step and finishes as usual (evidence, chains, and
from `run_job`/`fit_*` the plots, tables and summary). The result's
`stop = (; stopped, step, n_steps, n_draws, stop_file)` and the summary's
`"stopped"` say how it ended:

| `stopped` | what ended it |
|---|---|
| `"steps"` | nothing: it ran to `n_steps` (the default outcome) |
| `"converged"` | `convergence_stop`: worst split-R̂ below `rhat_threshold` and worst tail-ESS above `tail_ess_threshold` for `n_converged_checks` consecutive diagnostics |
| `"interrupted"` | Ctrl-C (an `InterruptException`) after burn-in; the step in flight is dropped whole, so no partial row is kept |
| `"requested"` | the `stop_file` appeared. Looked for about every 5 s of wall clock, and at every diagnostic, never per step. The sampler never deletes it. `run_job` and `fit_*` with an output directory watch `<output_dir>/STOP` unless told otherwise |
| `"max_seconds"`, `"max_evals"` | the limit was reached |

One line says so on stdout, with the progress bar:
`stopping early: <reason> at step N/M (K draws kept)`.

Before the end of burn-in there are no draws to keep, so there the same events
do not stop the run gracefully: an interrupt aborts, a stop file or a limit is
an error that says so. A second interrupt while a graceful stop is winding up
aborts as it always did. `Stopping` (see [API](api.md)) sets these from the
`fit_*` entry points. The covered engines are `pt_emcee` and
`transdim_pt_emcee`; the others abort on an interrupt, as before.

`transdim_pt_emcee` takes the same `convergence_stop`, `rhat_threshold`,
`tail_ess_threshold`, `n_converged_checks`, `min_steps`, `diag_every` and
`science_params`, and prints the same live `Rhat`/`ESS` readout. Its gating set
is the model index `n_planets`, every planet-slot parameter and `rho_s`: the
slot parameters are assessed only over the draws where the slot is active, with
the slots relabelled in period order so label switching is not read as
non-convergence (the statistics of `convergence_report`). A slot active in
under half the draws gates on R̂ only, and one active in under 1 % is not
assessed.

### `sample_transdim_pt_emcee` — `name: "transdim_pt_emcee"` (requires `transdim`)

Trans-dim parallel-tempered ensemble with MoMS variable selection on
planet count (and, optionally, noise-model selection). This is the
production trans-dim recoverer (blind WASP-47 / K2-138 recovery target).

```julia
res = sample_transdim_pt_emcee(target, data; td = td,
    inclusion_prior         = 0.5,      # Bernoulli prior P(γ_k = 1)
    moms_init_scale         = 1.0,
    informed_birth_fraction = 0.5,      # data-informed (BLS+LS) births; 0 misses easy planets
    target_birth_accept     = 0.234,
    n_birth_refine          = 0,        # per-slot refinement steps after birth
    n_birth_tries           = 1,        # multi-try births per move
    n_temps                 = 16,
    n_walkers               = 100,      # auto-raised to ≥ 2·n_dim+2
    n_steps                 = 3000,
    n_burnin                = 2000,
    prune_stranded          = true,     # burn-in only; moves the model too
    trim_burnin             = false,    # as in sample_pt_emcee; within each model
    betas                   = nothing,
    beta_min                = 1e-4,     # geometric ladder β_i = beta_min^(i/(N-1))
    stretch_a               = 2.0,
    de_move                 = 0.5,      # as in sample_pt_emcee
    seed                    = 1,
    thin                    = 1,
    show_progress           = true,
    noise_swap              = true,     # post-burn-in DB-correct noise-model swap
    noise_swap_rate         = 0.5,
    adapt_ladder            = true,     # equalise swap rates during burn-in, then freeze
    swap_min                = 0.05,     # least adjacent swap rate at which log Z is quoted
    node_flip               = 0.1,      # (Ω, ω) -> (Ω+π, ω+π) mirror of astrometry-only planets
    ladder_adapt_window     = 50,
    ladder_adapt_ν0         = 10.0,
    ladder_adapt_K          = 1.0,
)
```

Requires `td.planets` **or** `td.noise = true`. Notes that matter in
practice:

- `informed_birth_fraction` — fraction of births using a data-informed
  proposal (`JointInformedBirth`: BLS photometry peaks + RV Lomb-Scargle,
  with depth→radius→mass→K and BLS-t0 anchoring; auto-falls back to RV-only
  `InformedBirth` when there is no photometry). **Critical for finding weak /
  arbitrary-period planets** — `0.0` gives blind RW births that rarely land
  on a real period. Set ≳ 0.5 for blind recovery.
- `n_birth_tries` / `n_birth_refine` — multi-try births and per-slot
  joint refinement (planet + jitter) to overcome the jitter-absorbs-the-dip
  ceiling that makes a true planet's conditional gain too small to lock.
- `beta_min` — densifies the **cold** end of the ladder as you add temps
  (closing the cold-rung swap gap) rather than pushing T\_max ever hotter.
- The MoMS planet move fires with probability `td.transdim_fraction` per
  (walker, temp); tempered M-H uses `β·Δlog L` so hot chains explore models
  more freely.

For honest noise model-selection, declare mutually-exclusive noise models
via `noise_exclusion_groups` on the `TransDimConfig` (occupancy collapses
to P(M\|D) only with the exclusion groups enforced).

**Target must be `unconstrained = false`.**

### `sample_pt` — `name: "pt"`

In-house parallel tempering: a quadratic β-ladder of RWM/slice chains with
replica swaps, threaded over chains. Supports fixed-dim **and** trans-dim
(via a `td=`). Pathfinder warmstart is an `init_strategy`, not a separate
sampler.

```julia
chains, log_ev = sample_pt(target;
    n_rounds       = 15,                # samples double each round (2^n)
    n_chains       = 10,                # β-ladder length
    seed           = 1,
    show_report    = true,
    td             = nothing,           # TransDimConfig | nothing
    init           = nothing,           # n_dim×n_chains matrix, or pathfinder_init NT
    early_stop_thresh = 0.0,
    early_stop_min_rounds = 8,
    within_model   = :slice,            # :slice | :rwm
    init_strategy  = :prior,            # :prior | :pathfinder
    n_pathfinder_runs  = 16,            # :pathfinder only; 0 disables
    n_pathfinder_draws = 0,             # 0 → max(2·n_chains, 200)
)
```

`init_strategy`:
- `:prior` **(default)** — each replica starts from a fresh prior draw of the
  systemics. Fine for unimodal posteriors; on multimodal (HD 159062-class)
  targets a prior-init replica can settle in the nearest basin.
- `:pathfinder` — `n_pathfinder_runs` independent Pathfinder L-BFGS basins,
  one **per-run** draw per chain (`n_chains > n_runs` wraps around). Not the
  PSIS-reweighted pool: on high-dimensional trans-dim targets Pareto k > 1
  routinely collapses `pf.draws` onto whichever basin Pathfinder happened to
  favour, and one draw per basin is what multi-chain PT actually wants.
  Pathfinder is run on an **unconstrained** copy of the target and the draws
  transformed back to bounded space — fed a bounded target directly, its MVN
  draws land outside support, return `-Inf`, and the PSIS reweighting turns
  `-Inf - -Inf` into `NaN` (NOI-106823 hit this consistently from
  `runner.jl`). This is what the removed `pt_warm` engine did on its only
  genuinely distinct path.

An explicit `init` wins over `init_strategy`: supply the matrix (or a
`pathfinder_init` NamedTuple, whose `.draws` field is used) and Pathfinder is
not run.

!!! warning "Pathfinder false-convergence"
    On sharp curved astrometric posteriors the Pathfinder MVN approximation
    is poor (Pareto k ≫ 0.5) and *false-converges* the fit — it seeds every
    walker into one spurious basin and produces pristine-looking R̂/ESS at a
    **wrong** orbit (HD 159062, Pathfinder-seeded: a = 34.5 against a true
    a ≈ 58). A prior-dispersed `sample_pt_emcee` on the same data recovers
    a ≈ 57 with R̂ < 1.05 in ~0.4 min. That is why `pt_emcee` deliberately
    keeps prior init and why `:pathfinder` is opt-in here. For a multimodal
    fixed-dim astrometric target, reach for `sample_pt_emcee` first.

`within_model` (`:slice`/`:rwm`) controls the within-temperature move; `:rwm`
adapts its scale only during the first half of the rounds (diminishing
adaptation). The β-ladder is fixed and quadratic (β₁ = 0, β_i =
((i−1)/(n\_chains−1))², β_N = 1) and the explorer is single-coordinate, so
`sample_pt` struggles on ultra-sharp curved ridges where `sample_pt_emcee`'s
affine-invariant ensemble does not. Returned log Z is the TI⁺ (PCHIP) estimate
from the reddemcee-style accumulator, which starts after `n_rounds ÷ 2` warmup
rounds, and only when every adjacent pair of chains swapped at least `swap_min`
(5%) of the time after the warmup; otherwise `NaN`, with a warning. TI, SS⁺
and H⁺ are logged alongside it — see [Evidence](evidence.md).
Run with `julia -t auto` — PT parallelises chains over threads;
single-threaded it runs the chains serially (`sample_pt` warns).

Return shape is `(chains, log_evidence)` for fixed-dim and `(chains,
log_evidence, n_evals)` when a `td` is supplied. `run_job` wraps `pt` into the
standard result tuple, surfacing `(chains, log_evidence)`.

!!! note "Pigeons is not an engine"
    The Pigeons.jl-backed path survives as the unexported
    `_sample_pt_pigeons` (`src/samplers/pt.jl`) purely to cross-check the
    in-house PT, and it is the only thing that takes an `explorer`
    (`:slice`/`:automala`, the latter gradient-based AutoMALA). It is **not**
    in `ENGINES`, has no `sampler.name`, and cannot do trans-dim: Pigeons'
    slice-sampling `explore!()` loop is not parallelised, so it runs
    single-threaded on a `NereusTarget` (~8× slower), and on HD 159062 it was
    non-reproducible across seeds (a = 115 / 41 / 78 / 64). The `backend`
    keyword that used to select it is gone — engine is now the only algorithm
    selector.

### `sample_pt_hmc` — `name: "pt_hmc"`

Hamiltonian parallel tempering: NUTS-within-parallel-tempering for
fixed-dim, ForwardDiff-differentiable models. Returns the cold-chain
`Chains` (with `:lp`), the log-evidence, the `EvidenceReport`, and a named
tuple of the evidence estimates (`bridge`, `laplace`, `tempered`,
`tempered_ok`, `tempered_why`, `reported`, `betas`, `swap_acc`).

The log-evidence is chosen as `sample_pt_emcee` chooses it (Jose's rule):
bridge sampling on the cold chain when its reference has the effective
samples it needs; else SS⁺ when the ladder starts at β = 0, every adjacent
pair of rungs swapped at least `swap_min` of the time and it is within
`laplace_switch_tol` of mode-Laplace; else mode-Laplace, with a warning;
`NaN`, with a warning that says why, only when none of them is available.
See [Evidence](evidence.md).

```julia
chains, log_ev, report, ev = sample_pt_hmc(target;
    n_temps            = 12,
    n_sweeps           = 1500,
    n_warmup           = 400,
    n_walkers_per_temp = 1,             # √M-tighter ⟨logL⟩_β at ~M× gradient cost
    swap_interval      = 1,
    target_accept      = 0.8,
    adapt_ladder       = true,          # pilot → re-grid β by √Var(logL) → final
    betas              = nothing,       # custom ladder; disables adaptation
    beta_min           = 1e-4,          # default ladder: β = 0, then geometric on [beta_min, 1]
    swap_min           = 0.05,          # least adjacent swap rate at which SS⁺ is quoted
    evidence_tol       = 2.0,           # in ln Z; warn when a quotable SS⁺ disagrees with bridge
    laplace_switch_tol = 50.0,          # in ln Z; a quotable SS⁺ further from mode-Laplace is broken
    bridge_n           = 20_000,        # bridge proposal draws; 0 skips bridge
    warm_start         = true,
    n_scouts           = 16,            # warm_start = false: scouted prior draws
    seed               = 1,
    progress           = true,
)
```

With `warm_start = false` the chains start from scouted prior draws (as in
`sample_nuts`). Each chain's kernel is frozen at the end of its warm-up, so a
warm-up run on a plateau far below the mode leaves the β = 1 chain unable to
move once a swap brings it there.

`adapt_ladder` runs a short pilot, re-grids β by thermodynamic length
(√Var logL), keeping β = 0, then the final run — minimising TI discretisation
error.
**The target is internally forced to `unconstrained = true`** (it rebuilds
the target with `PackedTransforms` if needed), so you can pass either.
`run_job` surfaces the chains, the log-evidence, bridge, Laplace and the
`EvidenceReport` (summary.json's evidence block).

### `sample_pt_whitening` — `name: "pt_whitening"`

!!! warning "Deprecated: use `pt_emcee`"
    Measured at matched budgets on HD 114762, HD 159062 and HD 4747, the whitened
    swap accepts about 8x less often than the identity swap (median 0.027 vs
    0.22) and `pt_emcee` wins on every diagnostic; with the flow off this
    sampler is `pt_emcee`. The engine is kept for reproducibility and warns once
    when selected.

NF-coupled PT with whitening (diagonal-Gaussian) swap proposals.
**Ensemble-per-temperature**: each temperature carries `n_walkers` walkers
moved by the tempered Goodman-Weare stretch move (as in `sample_pt_emcee`);
adjacent-temperature swaps use a diagonal-affine *whitening* flow fit on the
per-temperature ensemble — the distinguishing feature. The affine flow has a
constant Jacobian that cancels, so the swap stays a standard tempered M-H
ratio at the transformed points.

```julia
res = sample_pt_whitening(target, data;
    n_temps        = 8,
    n_walkers      = 40,                # ≥ 2·n_dim+2, even
    n_steps        = 2000,
    n_burnin       = 500,
    betas          = nothing,           # default: (1/√5)^i geometric (NOT pt_emcee's current ladder)
    stretch_a      = 2.0,
    de_move        = 0.5,               # as in sample_pt_emcee
    proposal_scale = 0.05,              # accepted but UNUSED (ensemble stretch move)
    warmup_swaps   = 200,               # identity swap until whitening kicks in
    whiten_window  = 100,               # sliding window for the per-temp (μ,σ)
    whiten_refresh = 10,                # recompute (μ,σ) every N steps
    init_strategy  = :prior,            # the only one implemented; others throw
    trim_burnin    = false,             # as in sample_pt_emcee
    seed           = 1,
    thin           = 1,
    show_progress  = true,
)
```

Returns a `WhiteningPTResult` (`chains`, `log_evidence` — H⁺ only from a
quotable ladder, which the default (1/√5)^i one is not, else `NaN` —
`acceptance_within`, `acceptance_swap`, `n_evals`). The whitening flow gives a 2–5× swap-
acceptance bump on multimodal posteriors with differently-scaled β
distributions. Experimental: the diagonal flow doesn't capture full
posterior correlation, so for paper-grade fits prefer `sample_pt_emcee` /
`sample_pt`.

**Target must be `unconstrained = false`.**

---

## Nested sampling family

### `sample_nested` — `name: "nested"`

Ellipsoidal nested sampling via NestedSamplers.jl
([Skilling 2006](https://ui.adsabs.harvard.edu/abs/2006BayAn...1..833S/abstract);
MultiEllipsoid bound, [Feroz+ 2009](https://ui.adsabs.harvard.edu/abs/2009MNRAS.398.1601F/abstract)).
The production single-run NS path for fixed-dim log Z. Importance-resampled
posterior from dead points.

```julia
chains, log_evidence, log_evidence_err = sample_nested(target, data;
    n_live     = 1500,                  # deliberately large; small n_live mis-resolves
    bounds     = :multi,                # :multi | :single | :none | :mlfriends
    proposal   = :rslice,               # :rwalk | :rstagger | :slice | :rslice | :unif | :hslice
    walk_scale = 1.0,
    n_walks    = nothing,               # nothing → max(25, 10·n_dim) for :rwalk / :rstagger
    slices     = nothing,               # nothing → max(5, 5·n_dim) :rslice, max(5, 2·n_dim) :hslice, 5 :slice
    enlarge    = 1.25,
    dlogz      = 0.1,
    seed       = 1,
    parallel   = !_is_under_juliacall(),# threaded batch NS when safe
    batch_size = 0,                     # 0 → auto (nthreads when parallel, else 1)
)
```

!!! warning "Default proposal is `:rslice`, not `:rwalk`"
    On correlated RV ridges `:rwalk` takes isotropic steps inside the
    bounding ellipsoid, its acceptance collapses, the scale shrinks to a
    "stuck" floor, and you get **tight-but-wrong** credible intervals (e.g.
    e=0.47 with a tight CI when truth is 0.55; K1/K2 mis-decomposed in
    2-planet fits, surviving even `n_live=3000`). `:rslice` slices along
    random directions through the ellipsoid axes, tracks the local
    correlation, and recovers truth. Keep `:rslice` for RV fits.

    Those `:rwalk` failures were measured while every step of a walk or
    slice chain restarted from the live point it copied, so the new point
    was one step from it whatever `n_walks` or `slices` said. The vendored
    fork chains the steps now. On an RM obliquity fit `:rslice` then matches
    pt_emcee (before: λ sd 1.6–2.1° against 2.1–2.5°), and so do `:rwalk`
    and `:rstagger`.

A new live point is the end of a chain of `slices` slices or `n_walks` walk
steps from a live point inside the constraint. Too short a chain leaves it
near its start, the live points descend from too few parents, and log Z
comes out **high**, or scatters between runs far beyond the NS error. Each
default is the smallest multiple of `n_dim` whose log Z, averaged over 4–9
seeds, came within the NS error of pt_emcee's on an RM obliquity fit at
λ = 0° and 180° (10 parameters), an eccentric RV fit (7) and a
gravity-darkening fit (2), with the mean known to better than that error:

| proposal | default | log Z − pt_emcee's (RM 0°, RM 180°, RV, GD) |
|---|---|---|
| `:rslice` | `max(5, 5·n_dim)` | +0.02, +0.13, +0.06, +0.02 (at `2·n_dim` and `3·n_dim`: +0.35 and +0.23 on RM 180°) |
| `:slice` | 5 | +0.13, +0.09, −0.01, −0.04 |
| `:hslice` | `max(5, 2·n_dim)` | +0.13, +0.06, +0.06, −0.08 |
| `:rwalk`, `:rstagger` | `max(25, 10·n_dim)` | +0.07, +0.04, +0.05, −0.04 (at `5·n_dim`: +0.26 on RM 0° and RV, −0.21 on GD) |
| `sample_nested_ins` `:rwalk` | `max(25, 5·n_dim)` | +0.15, −0.12, +0.15, −0.05 (at `2·n_dim` the mean passed but runs on RM 0° ranged from −1.5 to +1.1) |
| `sample_nested_ins` `:slice` | `max(25, 2·n_dim)` | +0.09, −0.03, +0.08, +0.03 |
| `sample_nested_dynamic` `:rwalk` | `max(25, 10·n_dim)` | −0.17, +0.22, −0.04, −0.11 (at `5·n_dim`: −0.37 on RM 0°) |
| `sample_nested_dynamic` `:slice` | `max(25, 5·n_dim)` | +0.03, +0.10, −0.11, −0.01 (at `2·n_dim`: −0.39 and −0.49 on RM 0° and 180°) |

The NS error in that choice is sqrt(H/n_live): 0.17–0.22 for `sample_nested`
(500 live points, 300 on the GD fit), 0.17–0.24 for `sample_nested_ins` (400)
and 0.20–0.35 for `sample_nested_dynamic` (200 then 400), whose log Z carries
the baseline's error: at the defaults its batch refines only the top of the
likelihood. `:rwalk`'s RV value is over 25 seeds, its walks threaded (three
at a time); with them run one at a time (`parallel = false`) it was +0.06
over 20 seeds, a difference of −0.01 ± 0.07.

Each engine quotes the error of its log Z: `sample_nested`'s third value,
`log_z_ns_err`, `log_z_err`, and `evidence.nested.se` in a run's summary.
It is dynesty's: the spread of log Z over 200 realisations of the run, its
threads resampled and its prior volumes drawn afresh (`src/samplers/ns_error.jl`).
sqrt(H/n_live) counts the volumes alone, under perfect sampling, which a
chain of walks or slices is not. The scatter of log Z between seeds on the
four fits above (5 seeds each, with the earlier ones at the same settings:
34–57 degrees of freedom per engine), in units of each error:

| engine | scatter / quoted error | scatter / sqrt(H/n_live) |
|---|---|---|
| `sample_nested` `:rslice` | 0.62 | 0.87 |
| `sample_nested` `:rwalk` (threaded) | 0.75 | 1.06 |
| `sample_nested_ins` `:rwalk` | 0.84 | 1.19 |
| `sample_nested_ins` `:slice` | 0.80 | 1.12 |
| `sample_nested_dynamic` `:rwalk` | 0.95 | 1.31 |
| `sample_nested_dynamic` `:slice` | 0.78 | 1.12 |

The quoted error is about 1.4 times sqrt(H/n_live) and covers every engine's
scatter. Where the sampler is close to perfect it is conservative, `:rslice`'s
by 1.6: there, as on passes simulated in the prior volume, either source alone
accounts for the scatter, and the two together count it twice.

A seed repeats a run on the same target. A run moves the angles' charts and
leaves them moved, with its draws in them; each run starts again from the
charts the layout gave them.

The MultiEllipsoid bound is split by dynesty's rule. A walk or slice takes
its metric from the ellipsoid holding its start, so with the constrained
region cut into many ellipsoids where a chain ended depended on where it
started; split when its children halved its volume, the bound cut the RM
fit into 15 ellipsoids (1–5 now) and log Z came out 0.35–0.5 high however
long the chains. `:unif` draws from the bound itself, so its bound is
expanded by dynesty's bootstrap until it covers the constrained region
(before, it missed 12–22% of the RM fit's and log Z came out high by 2).
On a curved posterior in more than a few dimensions that expansion leaves
so little of the bound inside the constraint that a new point can take more
than 100 000 likelihood calls, and the run stops with an error: four RM runs
of six did, after 17–24 minutes (the other two came within 0.33 and 0.10 of
pt_emcee's log Z). Three RV runs of three finished, +0.18 on average, in
4–25 minutes against 2 for `:rslice`; the GD fit matches pt_emcee. Use
`:unif` in low dimension only.

`:mlfriends`
(from the Nereus NestedSamplers fork) pairs only with `:unif`/`:rslice`/
`:slice`; the random-walk kernels are auto-redirected to `:rslice`.

With `parallel = true`, each iteration removes the `batch_size` lowest-
likelihood live points and replaces them via concurrent constrained walks
(`@threads :static`), each started at a live point above the highest of
them. The j-th point removed shrinks the prior volume as `n_live − j + 1`
live points do, so the batch adds no evidence bias (crediting each with
`1/n_live` put log Z `(batch_size − 1)·H/(2·n_live)` high: 0.58 with
16 of 100 live points on a 2-d Gaussian). `batch_size = 1` runs the serial
sampler; `:slice`, `:rslice` and `:hslice` always run serially. `parallel`
defaults to `!_is_under_juliacall()` — it threads in a pure-Julia process
but falls back to serial under juliacall (Julia threads can deadlock on the
Python GIL).

**Target must be `unconstrained = false`.**

### `sample_nested_ins` — `name: "nested_ins"`

Nested sampling with Nereus's own loop and kernels, in **unit-cube space**.
It records every likelihood evaluation, rejected ones included, for an
importance sum after
[Feroz+ 2019](https://ui.adsabs.harvard.edu/abs/2019OJAp....2E..10F/abstract),
`log_z_ins`, but that sum is not an evidence (below); `log_z_ns` is.

```julia
res = sample_nested_ins(target, data;
    n_live                = 400,
    bounds                = :multi,     # :multi | :single
    enlarge               = 1.25,
    dlogz                 = 0.01,
    max_iter              = 200_000,
    bound_update_interval = 50,
    n_walks               = nothing,    # nothing → max(25, 5·n_dim) :rwalk, max(25, 2·n_dim) :slice
    walk_scale            = 1.0,
    proposal              = :rwalk,     # :rwalk | :slice | :unif
    min_X_shrinkage       = 10.0,
    seed                  = 1,
    verbose               = false,
)
```

Returns `INSResult(chains, log_z_ns, log_z_ns_err, log_z_ins, n_iters,
n_evals)`. The
kernels are Nereus's own, not NestedSamplers'. `:slice` runs each slice along
a random direction through the axes of the bound's ellipsoid holding the
chain's start, as `sample_nested`'s `:rslice` does; its directions used to be
isotropic in the unit cube, and on an RM obliquity fit the posterior widths
then scattered by 15–25% between seeds (b's sd 0.019–0.037 against
pt_emcee's 0.027–0.028). `run_job` surfaces
`log_z_ns` as the sampler's `log_evidence`. `log_z_ins` is `NaN` unless
`proposal = :unif` and is not an evidence even then: each term estimates
the evidence inside the bound its point was drawn from, which shrinks as
the run goes on, so the sum comes out low (the unbiased form, Feroz et al.
2013, weighs every point by all the bounds that contain it). With
`:rwalk` it was reported as the evidence and came out up to 3.4 above
pt_emcee's on RM and RV fits. When `n_eff < 200` (peaked posterior), the chain
falls back to top-N dead points by weight rather than systematic resampling
— bump `n_live` to 2000+ for full posterior coverage.

**Target must be `unconstrained = false`.**

### `sample_nested_dynamic` — `name: "nested_dynamic"`

Dynamic NS
([Higson+ 2019](https://ui.adsabs.harvard.edu/abs/2019S&C....29..891H/abstract)).
Two-pass: a baseline pass with `n_live_init`, then an importance-targeted
batch pass with `n_live_batch` live points concentrated in the flagged
likelihood band. The batch's live points are drawn inside `L > L_lo` by
chains of the proposal from the baseline's points there, as dynesty seeds
its batches, and the merged run counts at each likelihood the live points of
every pass alive there.

```julia
res = sample_nested_dynamic(target, data;
    n_live_init           = 200,
    n_live_batch          = 400,
    bounds                = :multi,     # :multi | :single
    enlarge               = 1.25,
    dlogz_init            = 2.0,        # loose baseline stop
    dlogz_batch           = 0.5,        # tight batch stop
    pfrac                 = 0.8,        # importance blend (the f-knob)
    maxfrac               = 0.8,        # refine where weight > maxfrac × max
    pad                   = 1,
    max_iter              = 50_000,     # per pass
    bound_update_interval = 50,
    n_walks               = nothing,    # nothing → max(25, 10·n_dim) :rwalk, max(25, 5·n_dim) :slice
    walk_scale            = 1.0,
    proposal              = :rwalk,     # :rwalk | :slice | :unif
    seed                  = 1,
    verbose               = false,
)
```

`pfrac` follows the Higson+ 2019 importance function (dynesty's
`weight_function`): a blend of posterior weight and evidence weight.
- `pfrac = 1.0` — pure posterior; concentrate at the typical set for tight
  parameter estimation.
- `pfrac = 0.0` — pure evidence; spread toward lower likelihood where the
  log Z variance lives. **Use this when the run is for evidence.**
- `pfrac = 0.8` — dynesty's posterior-leaning default.

Returns `DynamicNSResult(chains, log_z, log_z_err, log_z_baseline,
log_z_batch, n_iters_baseline, n_iters_batch, n_evals, target_L_lo,
target_L_hi)`.
Same peaked-posterior resampling caveats as INS.

**Target must be `unconstrained = false`.**

---

## SMC / population annealing family

### `sample_pa` — `name: "pa"`

Population annealing
([Hukushima & Iba 2003](https://ui.adsabs.harvard.edu/abs/2003AIPC..690..200H/abstract)).
Tempered sequential Monte Carlo: at each β-step the population is reweighted
and MCMC-mutated, and resampled when the ESS of its weights falls below
`resample_ess` × N (and at β = 1). The β-schedule targets the conditional ESS
of each reweighting; the mutation sweeps until the replicas have decorrelated
from where they started.

```julia
res = sample_pa(target, data;
    n_replicas        = 2000,          # biased high at small N across a phase transition
    n_mcmc            = 10,             # MINIMUM mutation sweeps per anneal step
    ess_target        = 0.9,           # adaptive β picks ESS/N = this (conservative crawl)
    max_steps         = 200,
    step_scale        = 0.05,          # :rwm only — RWM step as fraction of prior
    mutation_kernel   = :stretch,      # :stretch | :rwm | :adaptive_cov
    stretch_a         = 2.0,           # :stretch only
    de_move           = 0.5,           # :stretch only; as in sample_pt_emcee
    mcmc_target_moves = 5.0,           # floor: sweep until each replica has ≥ this accepts
    decorrelation     = 0.2,           # then until no parameter keeps a rank correlation above this
    max_mcmc_mult     = 30,            # cap: ≤ max_mcmc_mult × n_mcmc sweeps per β
    resample_ess      = 0.5,           # resample when ESS/N of the weights falls below this
    seed              = 1,
    show_progress     = true,
)
```

Returns `PAResult(chains, log_evidence, log_evidence_history, beta_history,
ess_history, acceptance, n_evals, sweep_history, corr_history, resampled)`.

A free e near 0 leaves the e-ω-M₀ ridge undecorrelated by the stretch move,
and every step there runs to the `max_mcmc_mult` cap.

| `mutation_kernel` | Best for |
|---|---|
| `:stretch` (default) | Correlated low/mid-d — affine-invariant, no tuning |
| `:rwm` | Low-d sanity checks — collapses on high-d correlated posteriors |
| `:adaptive_cov` | ≥ 20-d correlated posteriors — refits population covariance each β step, Cholesky-shaped proposal, Robbins-Monro toward ~25% acceptance |

For HD 18599-scale targets use `:adaptive_cov`. Mode-jumping is still weak
(population covariance follows the dominant mode); for multimodal posteriors
prefer PT. The default `ess_target=0.9` (conservative temperature crawl) is
what fixes the old eccentricity bias and 2-planet e→1 railing — a slow crawl
lets the gradient-free mutation re-diversify the resampled population.

**Target must be `unconstrained = false`.**

### `sample_smc` — `name: "smc"`

SMC family interface
([Del Moral, Doucet & Jasra 2006](https://ui.adsabs.harvard.edu/abs/2006JRSSB..68..411D/abstract)).
A thin wrapper over `sample_pa`. Without `betas` (the default) it is
`sample_pa`. With `betas`, only `length(betas)` is used, as the step count;
the values themselves are ignored because PA's ESS-adaptive scheduler picks
the β-spacing (the function `@info`-logs this). The `betas` must start at
0.0, end at 1.0, and be sorted ascending.

```julia
res = sample_smc(target, data;
    betas           = nothing,          # default; a vector caps the steps at its length − 1
    n_replicas      = 200,
    mutation_kernel = :adaptive_cov,
    seed            = 1,
)
```

All other kwargs forward to `sample_pa`. For ESS-adaptive scheduling, call
`sample_pa` directly — it's the SMC case Nereus uses most.

---

## MoMS family — variable selection

### `sample_moms` — `name: "moms"` (requires `transdim`)

Mixtures of Mutually Singular distributions
([van den Bergh+ 2026](https://ui.adsabs.harvard.edu/abs/2026arXiv260427791V/abstract),
arXiv:2604.27791). Trans-dim variable selection **without dimension jumps**:
each planet has an off-location in parameter space; the add move proposes via
RWM/slice near it, the delete move deterministically resets. Equivalent to
RJMCMC under an identity dimension map, with no auxiliary variables and no
Jacobian.

```julia
chains, n_evals, strategy = sample_moms(target, data; td = td,
    n_samples               = 5000,
    n_warmup                = 5000,
    seed                    = 1,
    n_chains                = 1,        # parallel chains via Threads.@spawn
    init_scale              = 0.3,      # initial proposal scale (fraction of prior width)
    target_birth_accept     = 0.234,    # Robbins-Monro warmup target
    inclusion_prior         = 0.5,      # Bernoulli P(γ_k = 1) — set deliberately for Bayes factors
    show_progress           = true,
    within_model            = :slice,   # :slice | :rwm
    informed_birth_fraction = 0.0,      # data-informed births (BLS+LS)
    n_scouts                = 16,       # td.planets = false: scouted start (see sample_rjmcmc)
)
```

`strategy` (a `MoMSBirth`) carries the adapted scales for warm-starting a
follow-up. Any `birth_strategies` on `td` are ignored — `sample_moms` always
uses MoMS proposals. Best for **clean variable-selection probabilities**
(P(active = on)) when you don't need each model's evidence per se. For weak
signals raise `informed_birth_fraction` (validation needed 0.7 to lock the
planet count). `run_job` surfaces `log_evidence = NaN`.

**Target must be `unconstrained = false`.**

### `sample_daedalus` — `name: "daedalus"` (requires `transdim`)

MoMS on the joint (β, γ) spike-and-slab parameterisation, sampled by nested
sampling. NS bridging over the joint parameter+activation space gives
**per-configuration evidence** with global coverage (no mode-trapping by
construction).

```julia
chains, log_z, strategy, log_z_err = sample_daedalus(target, data; td = td,
    n_live                  = 200,
    dlogz                   = 0.5,
    n_mcmc                  = 25,       # least constrained-walk steps per dead-point replace
    decorrelation           = 16.0,     # walk length: squared jumps summing to this × d
    init_scale              = 1.0,      # × IQR-stddev
    inclusion_prior         = 0.5,      # spike-and-slab γ-prior (log-Z normalisation)
    seed                    = 1,
    max_iter                = 200_000,
    show_progress           = true,
    progress_every          = 200,
    informed_birth_fraction = 0.0,
    batch_size              = 1,        # ≤ n_live/4
    warm_start_points       = nothing,  # e.g. from pathfinder_warmstart_daedalus
)
```

Each replacement walk moves every active coordinate at once, shaped by the
live points' covariance, at a scale adapted between walks toward half the
steps accepted, for as many steps as decorrelate it from its donor.
`log_z_err` is Skilling's √(H / n_live).

Slower than `sample_moms` on a single fit (NS overhead), but the output is a
calibrated Bayes-factor matrix over candidate models. Noise toggling is
supported (RJMCMC-style prior-draw proposals). `run_job` surfaces the real
NS `log_z` as `log_evidence`. Validated on WASP-47.

`pathfinder_warmstart_daedalus` builds the `warm_start_points` (MoMS
off-locations + scales) from Pathfinder draws to seed `sample_daedalus` and
bypass the random-γ init that traps the chain in low-N\_p modes.

**Target must be `unconstrained = false`.**

---

## RJMCMC

### `sample_rjmcmc` — `name: "rjmcmc"` (requires `transdim`)

Classic Reversible-Jump MCMC (Green 1995). Birth/death + within-model moves;
supports parallel chains via `Threads.@spawn`. Lightweight trans-dim
baseline; for hard targets prefer `sample_transdim_pt_emcee`.

```julia
chains, n_evals = sample_rjmcmc(target, data; td = td,
    n_samples     = 10000,             # total across all chains
    n_warmup      = 5000,              # per chain (adapt proposal scale)
    seed          = 1,                 # chain c uses seed + 1000·(c-1)
    n_chains      = 1,
    initial_scale = 0.01,              # initial Gaussian proposal scale
    target_accept = 0.234,             # within-model acceptance target
    within_model  = :slice,            # :slice | :rwm
    n_scouts      = 16,                # td.planets = false: scouted start; 0 = one prior draw
    show_progress = true,
)
```

Multi-chain returns a single `Chains` with a populated `:chain` axis so R̂/ESS
work. `run_job` surfaces `log_evidence = NaN`.

With a fixed set of planets (`td.planets = false`) each chain starts from the
best-supported of `n_scouts` prior draws: every draw is moved by slice updates
until it stops climbing, the ones the stranded-walker bound shows to sit where
the posterior cannot carry mass are dropped, and the chain starts at one of the
rest, picked at random (`src/samplers/scouts.jl`). From a single draw, a chain
that fell outside a narrow mode's basin settled on a plateau tens of thousands
in ln p below it and stayed there; the scouts keep it off such regions, not
out of a second mode of comparable mass, which a local sampler still cannot
cross. `sample_moms` starts the same way.

**Target must be `unconstrained = false`.**

---

## Single-chain / fixed-dim MCMC

### `sample_nuts` — `name: "nuts"`

NUTS via AdvancedHMC.jl. Gradient-based. NUTS is a **local** sampler — it
cannot jump period-alias / disjoint modes — so chains are warm-started from a
short pt_emcee global pre-search; on genuinely multimodal targets the chains
scatter, R̂ stays high, and `assess_fit` flags it (NUTS fails **loud**, never
silently merges).

```julia
chains = sample_nuts(target;
    n_samples     = 1000,              # post-warmup per chain
    n_warmup      = 1000,              # adaptation steps (keep ≥ ~500)
    n_chains      = 4,                 # ≥2 needed for meaningful R̂
    target_accept = 0.8,
    ad_backend    = :ForwardDiff,      # :ForwardDiff | :Enzyme | :ReverseDiff
    warm_start    = true,              # pt_emcee pre-search (disjoint-mode fix)
    warm_temps    = 6, warm_walkers = 40, warm_steps = 400, warm_burnin = 200,
    init          = nothing,           # bounded-space point; overrides warm_start
    n_scouts      = 16,                # warm_start = false: scouted prior draws
    progress      = true,
)
```

With `warm_start = false` the chains start from scouted prior draws (as in
`sample_rjmcmc`), each from a different one at random, rather than from one
prior draw each.

`ad_backend`: `:ForwardDiff` (fastest ≤ 15 params), `:Enzyme` (reverse-mode,
better for many params / GP models), `:ReverseDiff` (needs `import
ReverseDiff`; the tape is recorded afresh at every point). `compile_tape =
true` is refused with `:ReverseDiff`: a compiled tape replays the branches
taken where it was recorded, and every Nereus log density branches on the
parameter values (Kepler's solver stops once converged, out-of-support points
return -Inf, transit windows), so its gradients were wrong everywhere else.
Per-chain divergences / step size / tree depth attach to `chains.info`.
`run_job` surfaces `log_evidence = NaN`. **Target must be `unconstrained =
true`** (auto-rebuilt internally if needed).

### `sample_ensemble` — `name: "ensemble"`

Affine-invariant ensemble MCMC (Goodman & Weare 2010): AffineInvariantMCMC.jl's
stretch move, step for step, mixed with the differential-evolution move of
`sample_pt_emcee` (`de_move`; `0` is the package's algorithm, draw for draw).
Single-temperature — won't break mode trapping; for multimodal use
`sample_pt_emcee`. Works in unconstrained space. The drift check of each
chain's walkers is in `chains.info.drift`.

```julia
chains = sample_ensemble(target;
    n_walkers = 50,                    # auto-raised to ≥ 2·n_dim+2
    n_steps   = 5000,
    n_burnin  = 1000,
    thinning  = 1,
    init      = nothing,               # else prior-draw walkers (EMPEROR-style)
    n_scouts  = 16,                    # scouts in place of up to half the prior-drawn walkers
    de_move   = 0.5,                   # as in sample_pt_emcee
    trim_burnin = false,               # as in sample_pt_emcee; saved draws, all chains alike
    seed      = 1,
    n_chains  = 1,                     # parallel chains via Threads.@spawn
)
```

The burn-in pruning moves stranded walkers onto those that found the mode, so
it can do nothing for a chain none of whose walkers did. Without `init`, up to
half the prior-drawn walkers are replaced by scouts (as in `sample_rjmcmc`),
which the bound has kept off regions that cannot carry posterior mass.

### `sample_ess` — `name: "ess"`

Elliptical slice sampling
([Murray, Adams & MacKay 2010](https://ui.adsabs.harvard.edu/abs/2010arXiv1001.0175M/abstract))
via EllipticalSliceSampling.jl. Uses a Gaussian approximation to the prior
centered on `init` (or the prior midpoint). Best for characterisation near a
known mode, especially with GP noise. Works in bounded space.

```julia
chains = sample_ess(target, data;
    n_samples = 5000,
    n_burnin  = 1000,
    init      = nothing,               # center of the Gaussian prior approximation
    seed      = 1,
    n_chains  = 1,
)
```

Note the `(target, data)` signature — `data` is required.

---

## Orbit-specific

### `ofti_sample` — `name: "ofti"`

OFTI rejection sampling
([Blunt+ 2017](https://ui.adsabs.harvard.edu/abs/2017AJ....153..229B/abstract);
orbitize!-equivalent 2-pass calibrated). For each candidate orbit drawn from
priors, "scale-and-rotate" to exactly match the first relative-astrometry
epoch, then accept ∝ exp(log-lik) for the rest. Keplerian-only,
**rel-astrom only, no joint RV**. Naturally explores all modes of a sparse
visual orbit. **Requires `parametrization.mass = :a_driven` and ≥1 relAST
epoch.**

```julia
chains = ofti_sample(target;
    n_attempts    = 100_000,
    n_calibrate   = 0,                 # pass-1 calibration draws (fixes log_lik_max ref)
    buffer        = 0.0,
    planet_idx    = 1,
    epoch_idx     = 1,
    seed          = 42,
    show_progress = false,
)
```

Returns accepted draws as `MCMCChains.Chains`; the diagnostics
(`n_in_bounds`, `n_finite`, `n_accepted`, `n_overshoot`, `log_lik_max_cal`)
are logged via `@info` and attached to the chain's `info`. `run_job`
dispatches `ofti_sample(target; kw...)` and surfaces `log_evidence = NaN`.

---

## Optimisation / warmstart *(library-only)*

### `sample_map`

L-BFGS MAP + Laplace evidence, with multi-start parallelism. An **honest
point estimator** — it never returns a credible interval, and reports
`converged=false` / `railed=true` when the optimum is untrustworthy
(bound-pinned or no dominant basin). Not a global RV search.

```julia
res = sample_map(target;
    init       = nothing,              # unconstrained initial guess
    method     = :LBFGS,               # :LBFGS | :BFGS | :NelderMead
    maxiter    = 10000,
    g_tol      = 1e-8,
    n_starts   = 32,                   # multistarts fanned across threads
    seed       = 42,
    bound_rtol = 1e-3,                 # "at a bound" tolerance (directional railing test)
    basin_rtol = 0.02,                 # two optima = same basin within this
    dom_margin = 50.0,                 # must beat runner-up basin by this to be `converged`
)
```

Returns `MAPResult(x_map, log_posterior, log_evidence_laplace, hessian,
param_names, converged, railed, railed_params, n_basins, dominance)`. The
Laplace `log_evidence_laplace` is a sanity-check evidence, not a substitute
for PT/NS. A railed parameter resting on a *physical floor* (jitter ≈ 0 with
the objective minimised there, inward gradient) is **not** flagged.
**Target must be `unconstrained = true`.**

### `pathfinder_init`

Pathfinder.jl wrapper (Bayesian L-BFGS,
[Zhang+ 2022](https://ui.adsabs.harvard.edu/abs/2021arXiv210803782Z/abstract)).
Approximate posterior draws via a sequence of normal approximations along the
L-BFGS trajectory. Used internally by `sample_pt`'s
`init_strategy=:pathfinder`, `sample_nuts` warmstart, and `sample_pt_emcee`'s
`:pathfinder` init; call it directly for the Pareto-k-vetted draws.

```julia
result = pathfinder_init(target;
    n_runs  = 8,                       # independent L-BFGS basins (≥16 for multimodal)
    n_draws = 100,                     # samples after ESS reweighting
    seed    = 42,
    quiet   = true,                    # one-line summary instead of chatty PSIS @warn
    n_scouts = 16,                     # L-BFGS starts: scouted prior draws; 0 = Pathfinder's own
)
```

The runs start from scouted prior draws (as `sample_rjmcmc`'s chains do), each
from one of those that may carry posterior mass; from Pathfinder's own uniform
starts every run could stop on the same plateau far below the mode.

Returns a NamedTuple with `draws` (IS-reweighted), `per_run_draws` (one draw
per L-BFGS run — preserves basin diversity even when `pareto_shape > 0.7`),
`fit_distribution` (uniform mixture of per-run MVNs), `psis_result`
(`pareto_shape > 0.7` ⇒ poor approximation), and the raw `pathfinder_result`.
Pass `.draws` / `.per_run_draws` columns as the `init` for NUTS / PT / OFTI.
`pareto_shape > 1` ⇒ prefer prior init instead.

`pathfinder_warmstart_daedalus` is a specialised variant that emits MoMS
off-locations + scales to seed `sample_daedalus` (see above).
