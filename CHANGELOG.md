# Changelog

Changes that matter to someone fitting with Nereus. Older releases are in the
git history (`git log --first-parent develop`).

## Unreleased

- **Labels inside the figure at every size.** The last x tick label of a panel that reaches the figure edge was cut off (half of "0.0" on every periodogram, "2459200" on BJD axes), and the PPC's top y-label ("RV residual [m/s]") was clipped, at the default sizes too. A saved figure now widens its padding by however far a tick label sticks out, and each PPC panel is tall enough for its own y-label at the `labelsize` given (larger fonts grow the figure instead of overflowing it).
- **FAP labels stay on their lines.** Labels of FAP lines closer than a label's height were bumped up, off the line they name (at 22 pt "1%" sat on the 0.1% line), and the spacing was estimated from the spectrum's height rather than the axis, so they still overprinted at the default size. They now sit side by side, each on its own line, spaced from the axis as drawn.
- **The PPC periodogram is drawn like every other periodogram.** It had its own legend in the top-right corner, over the FAP lines and the spectrum, and its own colours. It now uses the routine the periodogram figures use (FAP levels labelled at the left edge, significant peaks labelled above the lines). Units are in parentheses: "RV residual (m/s)", "Lag (d)".

## 0.9.21

- **Font sizes per part of a figure.** `labelsize` (axis and colorbar labels), `ticklabelsize`, `legendsize`, `titlesize` (axis titles) and `annotationsize` (in-panel text: panel tags, peak and FAP labels, transit numbers, statistics boxes), in points. Every exported `plot_*` takes them as keywords, `with_fontsizes(f; ...)` sets them for a block of calls, and a job config sets them in `output.plot_kwargs`, where they reach every figure the run draws, the PPC and detection-limit figures included. Before, the sizes were fixed (22/20 pt, and 11–22 pt hardcoded in-panel text) and each plot function reset the theme, so a caller's Makie theme was ignored. A part not set draws as before.

- **Priors on K₁ and the mass ratio.** `external_priors` takes `quantity = "K"` (the primary's RV semi-amplitude in m/s, derived from M₂, M₁, P, e and sin i under a mass-driven parametrization) and `"q"` (M₂/M₁, or K_A/K_B on an SB2), per planet, with `"planet": k` to pick one. An astrometry-only fit (Gaia DR4 epochs, no RVs) has M₁ and M₂ degenerate along the photocentre amplitude, and a published spectroscopic K₁ or q is what sets the mass function: without one, two copihue-iii SB2s came back with a prior-driven M₂ = 2.07 M☉ > M₁. A K prior is refused under `K_driven` and on an SB2, where K is sampled (its prior goes in `priors`). A checkpoint of a run with any external prior does not resume across this change.

- **A Gaussian's far-tail bound is not a rail.** A prior like N(36.4, σ) truncated to [0, 1e10] (a positivity guard) has no wall at 0: the rail checks measured their 1% margin over the whole [0, 1e10], 10⁸, so HIP 7143's astrometry-only fit failed `prior_rail` on "P_k1: median railed at lower bound (median 36.36, bound 0.0)" and the same for M_pri at 1.298. fit_health, the science tables and the MAP now measure over the prior's bulk (±6σ) and check only a bound inside it (`rail_window`).

- **Corner axes ignore outliers.** A corner's hexbin and contours spanned every draw, so a handful far out (LTT 9779's K2 corner ran P to 1e6 d and K to 80 m/s) squashed the posterior into one bin. Each column is now clipped to its 0.5-99.5% range widened by 10% each side, as the histograms clip; the statistics still use every draw.

- **pt_emcee adapts its ladder by default.** `adapt_ladder` now defaults to adapting the geometric ladder pt_emcee builds (an explicit `betas` is left as given unless you pass `adapt_ladder = true`), as `transdim_pt_emcee` already did. With the fixed default, an easy 12.3 d RV target's ladder had one pair swapping at 0.0 after burn-in and a hybrid ln Z uncertain by ±24.5; adapted, every pair swaps at 0.59-0.63 and ln Z carries ±0.5. Pass `adapt_ladder = false` for the old fixed ladder, which a checkpoint written by an earlier default run needs in order to resume.

- **pt_emcee's adaptive ladder equalises.** With `adapt_ladder = true`, pt_emcee moved its rungs on the swap acceptance of each 50-step window's last step alone, through the Vousden update, so it barely moved them: on a 24-rung TIC 275647095 joint fit the hottest pair swapped at 0.003 through burn-in and sampling while the others reached 0.1. It now counts the whole window and by default puts the rungs at equal steps of the cumulative swap rejection, as `transdim_pt_emcee` does (`ladder_adapt_method = :barrier`; `:vousden` keeps the old update on the counted window), and warns at the end of burn-in if a pair is still below 0.2. A fixed ladder runs as before; a checkpoint of an adapted run from before this does not resume.

- **Swap rates report the kept draws.** pt_emcee, transdim_pt_emcee and pt_whitening reported (and fit_health's `tempering_ladder` judged) swap acceptance counted from step 1, burn-in included, so an adapted ladder was judged partly by its earlier rungs and the reported mean crept up through sampling. `acceptance_swap`, the progress line and `progress.jsonl` now count the steps after burn-in (burn-in lines still show the run so far).

- **A physical floor of 0 is not a rail.** A posterior at a lower bound of 0 that is the parameter's physical floor (b, e, K, Rp/R★, dilution, ... in `PHYSICAL_BOUNDS`) failed `prior_rail` and was flagged `railed` in the science tables: a circular fit's `b_k1` and a dilution at 0.003 on U(0, 1) each failed the fit's health. A central transit, a circular orbit or an undiluted light curve is a value the quantity takes; these are now named in the check's message instead (`at_physical_floor`), as the MAP's `railed` already treated them. A lower bound you chose (P in [6, 24], b from 0.1) and every upper bound are still checked.

## 0.9.20

- **`ylim_instruments` frames every instrument it names.** An instrument whose median error is over 10x the best one's did not set the RV y-limits even when `ylim_instruments` named it, so a FEROS + PUCHEROS fold could not frame its PUCHEROS points or residuals. Named instruments now set the limits however imprecise; the 10x cut applies only to the default choice (every instrument but Gaia RVS).

- **RV error bars you can see.** Every RV panel (the fold and the RV panel of `rv_phasefold_astrom_sky`, the time series, SB2, RM and activity panels) drew 1.75 px bars under 13 px markers, and the fold and activity-correlation plots faded both by data count (0.4/0.6/0.9), so readers saw RVs without error bars. Bars are now in the point's own colour, opaque, 2.5 px plain bars (no caps), under 10 px markers with a 0.7 px black stroke. Nothing is translucent unless you ask: `point_alpha` (a plot keyword or `output.plot_kwargs`) sets the opacity of points and bars, and `gaia_rv_alpha` still fades Gaia RVS epochs.

- **Every plot colour from `cool`.** The theme's matplotlib tab colours (photometry points, binned photometry, posterior scatter, Keplerian component), the orchid credible bands, lime binned RVs, rosy-brown GP component, the detrending cyan/pink and the red periastron and gold host-star markers are now pastel samples of `cool` (strength 0.45, `COOL_PASTEL_STRENGTH`); models, outlines and zero lines stay black. Photometry takes the map itself so it reads on white: unbinned cadences `cool(0.3)` (2.3:1 against the page; every pastel of the cyan half is under 1.3:1), binned points and their error bars opaque magenta `cool(1.0)`. `inst_palette = :classical` remains the opt-in exception. A test rejects any other colorant, named colour or colormap in the plotting sources.

- **Posterior science plots in the cool palette, both draw groups named.** `posteriors/raw`, `posteriors/parameters` and `posteriors/histograms` drew in matplotlib tab colours. Draws are now pastel samples of `cool` (cyan outside the credible region, magenta inside it) and the median and max-lp lines black, solid and dashed. The raw plot's legend names both groups: a planet's region is its joint 85% HPD ("85% HPD (joint)"), so along one parameter its draws overlap the ones outside it; shared and noise parameters use a central marginal region ("85% central region").

- **Parameter axes name the parameter and its unit.** The default posterior (log P against parameter) and trace plots labelled the axis with the symbol alone; they now carry the unit as the science plots do (`K_1 (m s^-1)`, `i_1 (deg)`), angles stay in degrees, and the log P axis of the posterior figures says "log P" instead of "Posterior".

- **Transit time series show the transits.** `plot_pm_timeseries` frames every in-transit cadence and the model's full dip (a ~1% TESS transit was cut at 0.990 by the 2-98% flux quantiles), draws the posterior-median model as a line on a fine grid over the covered stretches (it was 3-px dots at the cadences, a few specks per transit in a 27-d sector), and marks each mid-transit with the planet's letter. `instrument_labels` (also `output.plot_kwargs.instrument_labels`) sets the panel text of the time series and phase folds per instrument key.

- **The RM anomaly and the Doppler shadow of a partly occulting planet.** Both used a point planet: the occulted flux at the planet's centre, zero once the centre left the disc. Through ingress and egress the model was therefore cut while the planet still covered the star (for NGTS-33 b, 1.05 < |t − Tc| < 1.32 h, a fifth of the transit). The occulted flux is now the overlap of the planet's disc with the limb-darkened star, and its velocity that of the overlap's intensity-weighted centroid (`occulted_moments`), in `rm_anomaly`, the joint fit, the disc RM model, `shadow_map` and `shadow_track(...; rr, u1, u2)`. Checked against a direct integration over the disc.

- **Doppler-shadow fits run in a per-fit scratch.** `tomogram_bayes` and `joint_obliquity_fit` evaluate the shadow log-posterior without allocating, so several fits on threads in one process no longer contend for the garbage collector. Burn-in also moves a walker stranded in a distant low basin onto the bulk; the stretch move cannot bring it back, and it showed as a spurious second λ mode.

- **IAD jitter labels without the catalogue id.** `sigma_iad_GaiaDR4_<source_id>` is labelled σ_IAD, Gaia DR4 in plots: the 19-digit id made the noise corner's label run into its neighbour.

- **Jitter prior documented as it is.** The default RV jitter is half-Cauchy (scale the median formal error, upper bound 2e4 m/s); the obliquity docs said log-uniform.

- **The RV phase fold is drawn in one draw's frame.** Phase is the period and conjunction of one posterior draw: the sky orbit's draw when the planet has one, otherwise the draw whose model best matches the posterior median at the data. The band is every draw evaluated at those epochs, in that draw's offset frame (the instrument carrying most of the RV weight), so it shows the orbit's uncertainty where the data constrain it. Weakly constrained offsets, loose periods and the ω of near-circular orbits no longer widen it. The line is the band's pointwise median; the residuals are the data minus the draws' median model, and each point is the line at its epoch plus its residual, so it sits off the line by exactly that residual. The fold is framed on the data: where they cover only part of the orbit, the open posterior off the data does not set the scale. Line and band are smoothed over a short phase window (at most ±0.003 of the cycle, triangle-weighted, narrower for a sharper periastron): near an unobserved periastron the quantiles follow a few dozen distinct high-e solutions (walkers there move least), and drawn raw the edges showed hairs and the line a wiggle. Where the posterior is narrow, the line draw's own periastron keeps its sharpness, and one draw is drawn exactly. Transit folds draw each point as the line at its phase plus its O − C.

- **Plotted angles stay within one turn.** Angle plots now shift every draw by the same whole turn so their circular mean lies between 0 and 360 degrees, preserving contiguous modes across zero. Corner plots, posterior histograms, traces and science tables use the same convention. An angle axis is numbered modulo 360 on ticks that divide one turn, so a mode across zero reads 240, 300, 0, 60 rather than running past 360; values printed on those figures (median, mean, max) are given the same way.

- **Correlated priors.** `model.external_priors` takes `{"quantity": "joint_normal", "names": [...], "mean": [...], "cov": [[...], ...]}` (Julia: `ExternalPrior(JointNormalPrior(names, mean, cov))`): a multivariate Gaussian over sampled parameters, such as a previous posterior's over P, K, √e sin ω, √e cos ω and φ_c, so that correlations such as φ_c–√e cos ω carry over. It replaces those parameters' own priors, with their bounds as the support, and the evidence stays that of a normalised prior. Full-circle angles enter through their residual wrapped into (−π, π].

- **An M_pri prior in an RV-only model is used.** Under `mass = a_driven` or `M_sec_driven` the RV likelihood reads the stellar mass (P from a, or K from M_sec). An `M_pri` prior there was dropped and M★ held at `star.M_s`; it is now sampled under the prior. Under `K_driven`, where the likelihood does not read M★, the prior is dropped with a warning instead of a note.

- **`data.t_ref` in a job config.** The epoch the Mo and Tp anchors and the RV trend are measured from defaulted to the median data time and could not be set, so a phase prior carried from one data set to another had to be re-anchored by hand. φ_c already has its own, `parametrization.t_ref_c`.

- **Faster intermediate-astrometry fits with several companions.** The Gaia DR4 / Hipparcos likelihood solves Kepler once per field-of-view transit and refines each CCD from that solution; this now covers up to four astrometric companions instead of one. With more than one, every CCD had taken a full solve per companion. A sampler's per-thread workspace also holds the along-scan residual vector, which had been allocated on every evaluation. On a two-companion DR4 + RV fit (584 CCDs, 88 RVs) a `pt_emcee` step takes 40% less time; results agree with the full solve to 1e-9 mas.

- **A stop signal can no longer hang or kill a checkpointing sampler.** The SIGTERM / SIGINT handler was Julia code, which must pass a garbage-collector safepoint: a signal landing while the collector stopped the world left the process deadlocked, or dead by SIGSEGV with no output and no checkpoint. The handler is now libc's `sigignore`, which only marks the signal as received; the sampler reads that mark at its next step boundary and stops as before.

- **Ctrl-C can no longer hang a later fit.** `pt_emcee` and `transdim_pt_emcee` hold an interrupt until the step in flight ends, so it is never thrown inside output or a lock. Thrown there, it could leave a file lock held after the graceful stop, and the next threaded region could then hang. As before, the step it lands in is dropped.

- **Sky orbits fit the plotted points.** The drawn orbit comes from the dominant period/inclination/Ω mode of the panel's draws, and the plotted astrometric points, O−C and errors are corrected with that orbit's own parallax, offsets and other nuisance terms instead of posterior medians.

- **Credible-band curves use their own draw medians.** RV, transit, astrometry, proper-motion and activity plots share posterior draws for curves, corrections and residuals; sky orbits use the medoid draw, the Keplerian orbit closest in RMS sky distance to the pointwise-median track of the panel's draws. Folds select a coherent period mode before thinning and keep one periastron registration across the grid.

- **Plot colours carry information.** Use single pastel cool colours for
  detection-limit samples, occupancy bars, time-axis astrometric residuals and
  beta-ladder points. Label the remaining density, noise-state, ladder-rung and
  time colour scales, and match sample and time-coloured instrument legends to
  their plotted markers. K and mass detection limits share bin-edge steps and
  shade the excluded region above the limit, labelled with its credible level.
  Sparse bins use dashed steps and a legend key giving the posterior-draw
  threshold (50 by default). Detection-limit period axes use plain powers of
  ten; their y axes, detectability and ladder axes retain readable in-range
  ticks, with denser spacing for narrow ranges. Detection-limit, RV and
  astrometric legends sit inside the axes in the least occupied corner, with
  all entries together instead of a separate header or footer.

- **Phase-fold bands resolve every posterior periastron.** RV draws are sampled
  adaptively in true anomaly and registered to the reference periastron without
  changing their periods. A bounded shared grid resolves narrow cores and broad
  wings, including the phase seam and repeated passages. Bands show empirical
  posterior quantiles without expansion to contain the max-lp line.
  This avoids aliased band edges, the conjunction-alignment wall and
  the apastron-longitude smear. Transit/PM folds share the registration, as does
  the combined RV/astrometry figure. Default RV bands use 20000 distinct draws
  and chunked quantiles to bound memory. Time-series bands remain predictions
  at physical epochs, as do wholly low-e fold pools where periastron is undefined.
- **Bounded posterior noise-switch work for narrow transit phases.** Frozen
  member-pair marginals, Gaussian normalizers and draw weights are prepared once.
  Wrapped densities skip image sums only when floating-point bounds prove the
  original density bits, avoiding the large Cartesian sums in CoRoT-7 menus.

- **Discrete fit-health verdicts respect decisive model preference.** Noise-menu
  and planet-count checks report `mixing`, `decisive`, `stuck` or `unverified`
  from initial states, switches across the ladder and swap arrivals. Zero cold
  acceptance alone no longer fails. `cross_seed_agreement` and its Julia script
  compare independently started runs with occupancy errors and can verify an
  otherwise unverified run; occupancy stationarity still gates convergence.

- **Posterior noise switches for explicit and joint planet/noise menus.**
  `transdim.noise_state_posterior` and `noise_state_posterior_weight` mirror the
  noise-menu settings. Fixed chains may cover fewer planet slots than the menu;
  each switch uses exact mixture marginals on the active slots covered by both
  members, leaving all other planets untouched in both directions.

- **Posterior-informed joint noise-state switches and explicit starts.** Fixed-fit
  mixtures jointly redraw noise, shared nuisance and planet parameters with exact
  paired densities. `noise_menu.state_posterior` configures the fixed-weight
  kernel; `noise_menu.init_state` / `transdim.noise_init_state` set every initial
  walker state. Discrete occupancy and cold-transition gates prevent stuck noise
  menus or planet counts from passing fit health or convergence stopping.

- **Joint nuisance proposals for posterior-informed planet births/deaths.**
  Fit the newborn slot and declared jitters (optionally offsets/trend) jointly
  from the higher-k posterior, and draw the paired death block from a separate
  lower-k posterior. Exact forward/reverse densities, transform Jacobians and
  block-specific strategy mixtures preserve balance; existing configurations
  retain their random streams. Configure through Julia `nuisance` /
  `death_posterior` or the corresponding `transdim.birth_posterior` fields.

- **Bounded trans-dimensional move logging and recoverable outputs.** Default
  `move_log="cold"` records beta=1 attempts; `"all"` opts into all temperatures
  and `"none"` disables logging. Stream move rows to CSV instead of retaining
  or checkpointing their history; resume discards rows beyond the checkpoint.
  Write `chains.nc` atomically before side outputs, and re-finish a final
  checkpoint without resampling after an output failure.

- **Thread-safe informed trans-dimensional births.** Synchronize proposal-cache
  lookup and refresh, including posterior-birth mixture scoring, and initialize
  shared window caches under their lock. Resume restores walker-owned caches;
  seeded chains and move logs remain bitwise identical across thread counts.

- **Fixed reference contexts for informed trans-dimensional births (opt-in).**
  `informed_context=:reference` builds residual peaks once from a separate
  base fixed-k MAP fit before sampling; explicit period lists and fixed-k MAP
  summaries are also supported through Julia and `transdim.informed_context`.
  The exact mixture density stays fixed for burn-in and production, including
  empty contexts, and checkpoints resume without refitting. Jobs write the
  actual peaks and kernel centres to `informed_context.json`. The default
  per-walker burn-in context and random stream are unchanged.

- **Fixed-k posterior pseudo-priors for trans-dimensional births.** Add
  `PosteriorInformedBirth`, a frozen BIC-selected Gaussian mixture in internal
  unconstrained coordinates with broadened tails, analytic Jacobians and
  wrapped-angle densities. Job configuration accepts fixed-k draw files and
  parameter mappings; birth/death Hastings ratios score the full configured
  mixture and retain RV-offset compensation. Existing strategy defaults keep
  their RNG sequence. All `transdim_pt_emcee` runs record move acceptance
  probabilities, including rejected attempts, with CSV job output and a BSM
  adjacent-model ln Bayes factor helper with temporal-batch uncertainty.

- **Hierarchical-triple stability prior.** Add `model.stability =
  "mardling_aarseth"` (alias `"ma01"`) for per-draw true-mass, mutually inclined
  multi-companion fits in every mass parametrization, including active trans-dimensional
  slots. Apply the Mardling–Aarseth threshold and a non-crossing condition
  with cumulative Jacobi masses; report per-pair stability margins in derived
  tables, summaries and fit health. Warn once when missing nodes require
  the coplanar fallback, and reject non-finite walker initialization.
  Dark and luminous companions use the same sampled-mass criterion.
  Existing stability defaults and AMD/Gladman calculations are unchanged.
- **Bounded parallel-tempering history memory.** Fixed and trans-dimensional
  `pt_emcee`, `pt_whitening` and `pt_hmc` stream exact evidence blocks and ladder
  diagnostics to disk with bounded buffers. Checkpoints retain history file
  references and serialize cold draws without full-chain temporary copies.
  Keep the companion files with the checkpoint. Legacy checkpoints are accepted;
  cold draws, thinning and evidence estimators are unchanged. The optional
  trans-dimensional birth debug log also streams to disk; HMC's adaptation
  pilot no longer retains unused parameter draws.
- **Saved-run bridge replay.** Restore circular angle charts before transforming
  saved draws, and refuse CLI recomputation when the reconstructed posterior
  disagrees with stored `lp` (for example after prior-default changes). Component
  ESS failures now explain insufficient per-walker observations or degenerate
  conditional diagnostics and recommend how to obtain a reportable estimate.

- **Validate sampler initialization before sampling.** Positional init vectors
  and matrices must match the loaded model's free parameter count; errors list
  both counts and the ordered names. Named init objects validate keys and prior
  support, fill and log omitted parameters, and avoid shifts when data channels
  or frozen parameters change. Runner, API and direct Julia sampler paths share
  the checks; valid positional initializations retain identical results.
- **Opt-in Hipparcos frame offset and reduction selection.** Add normalized
  Gaussian PM-offset marginalization with per-star or global spin/VSH inputs,
  zero-mean 0.25 mas/yr default prior when enabled, and unchanged default-off
  chains. Support cached/local ESA 1997 IAD and a documented fractional
  60% 1997 / 40% 2007 composite. No HGCA/EDR3 calibration is hard-coded.
- **Tempered evidence with positive beta_min.** SS, SS+, TI, TI+ and hybrid
  include the missing thermodynamic head using hottest-rung cumulants, with
  batch-means uncertainty and an explicit monotonicity fallback. Summaries
  report ordinary SS beside bridge, the head separately and SS minus bridge
  in Δln Z and combined-error sigma. Sampling and ladders are unchanged.


- **Posterior histograms.** Show the central 0.5–99.5% quantile range and clipped
  count, use Freedman–Diaconis bins (capped at 200 by default) to resolve narrow
  peaks, and use log bins for positive ranges spanning more than two decades.
  Overlay a full-sample KDE scaled by total/retained draw count to match the
  bars (Gaussian kernel of half the bin width), using positive linear binning and direct Gaussian convolution to avoid
  distant-tail FFT artefacts, without boundary correction at the clip edges.
  Report angles in degrees using the shared science-table units.
- **Trans-dimensional occupancy must be stationary before convergence.** Fit
  health and `convergence_stop` now check split/between-walker R-hat on every
  visited planet-count and noise-state indicator, including frozen walkers and
  rare counts. Adjacent log-occupancy ratios (and hence reweighted ln B) must
  agree between chronological halves within three combined batch-means standard
  errors, preserving the walker-fastest recording order and ensemble
  correlations. Summary diagnostics give the R-hats, halves, errors and
  actionable failures; unvisited counts remain explicitly unestimated. Old
  trans-dimensional checkpoint passes are discarded. Fixed-dimension defaults
  are unchanged.
- **Trans-dimensional posterior diagnostics.** Add checks of stored posterior
  densities against fresh joint RV and photometric likelihoods, including
  multiple RV offsets, nightly noise, frozen informed births, high-eccentricity
  states and temperature swaps. Extend the independent fixed-planet-count
  evidence comparison to joint photometry and eight instruments with nightly
  offsets at inclusion odds 1, exp(-16) and exp(-20). Document the walker order
  in flattened trans-dimensional chains when inspecting state lifetimes.

## 0.9.19

- **Convergence stopping agrees with fit health.** `pt_emcee` and
  `transdim_pt_emcee` now assess the final reporting chain with the shared
  fit-health parameter selection, active-component masks and R-hat / bulk-ESS
  screen, including nuisance and derived parameters, circular angles, thinning,
  burn-in trimming and restored checkpoint draws. Requested stop thresholds can
  tighten the standard R-hat ≤ 1.05 / ESS ≥ 200 limits; post-run fit health uses
  the same limits. The gate also checks the final science-convergence and
  planet-count occupancy verdicts before stopping. Checkpoint pass counters are
  reused only for the same shared policy and limits. `tail_ess_threshold`
  retains its name but now sets bulk ESS.
  Runs without `convergence_stop` retain their existing sampling behavior.
- **Trans-dimensional planet-count balance.** `transdim_pt_emcee` scores the
  reachable support and full wrapped density of informed births and period
  jumps. Birth proposals are learned only during burn-in, keyed by the target
  period range, and saved with checkpoints; unseen frozen entries use an exact
  deterministic proposal. MoMS birth/death densities include the probability
  of succeeding within eight attempts, and interchangeable slots share their
  proposal law. Informed fallbacks retain the selected group and any mass
  already drawn. Older trans-dimensional checkpoints cannot resume under the
  corrected kernels. Fixed-dimension defaults are
  unchanged.

### Astrometry

- **Relative-astrometry instrument names.** Values and CSV inputs accept
  optional per-row instrument names. Sky, time-series and residual plots draw
  separate cool-palette series with `output.instrument_names` display labels.
  Names survive saved inputs and provenance; likelihood and jitter groups are
  unchanged. Unnamed rows use the legend label "Relative astrometry".
- **Relative astrometry on the photocentre orbit.**
  `rv_phasefold_astrom_sky_K<k>` and `astrometry_model_K<k>_sky` overlay the
  companion's relative measurements and errors after multiplying by the
  best-fit `-(B − β)` factor used by the photocentre model, with connectors
  to the model at each epoch. Figures without relative data are unchanged.
- **Correlated Gaia DR4 transit jitter**, opt-in with
  `model.dr4_transit_jitter = true`. One additional noise scale per DR4 data
  set, in mas, describes the along-scan calibration offset shared by a
  transit's CCDs. The exact block Gaussian and catalogue marginalization use
  rank-one identities and the same transit grouping as `bin_transits`.
  Independent CCD jitter remains available. The shared scale has a half-Cauchy
  prior at the median formal error, capped at 1000 times that scale; ensemble
  starts lie near the scale. Residual error bars, normal points, PPC χ²,
  summaries and checkpoint fingerprints include the correlated model. With
  the option off, parameter layout, likelihood and checkpoint compatibility
  are unchanged; zero shared jitter takes the original likelihood path.
- **`AS_ONLY` companions** share `RVAS` orbital parameters, priors, mass
  parametrizations, derived outputs and photocentre handling while contributing
  zero to RV and transit models. Mix `RVPMAS` and `AS_ONLY` to constrain an
  outer companion from absolute astrometry alone. Measured absolute astrometry
  is required; relative astrometry, standalone Gaia catalogues and scan geometry
  alone are insufficient. The existing `K_k<k>` parameter is labelled
  **implied K**; astrometric figures include the companion and RV folds skip it.
- **Posterior true-mass sensitivity limits** for a selected astrometric slot
  (`output.detection_limits_planet`). The detection-limit stage retains K and
  adds 95%/99.7% true-mass upper limits per log-period bin in Jupiter masses,
  posterior samples in cool colours and shading above the 99.7% curve.
  PNG/PDF figures and NetCDF arrays support `RVAS` and `AS_ONLY`; the latter
  needs no RV data. These are prior-dependent posterior credible limits.
- **Bound astrometric orbits.** The astrometric likelihood rejects nonfinite
  eccentricity and values outside `[0, 1)` before orbit evaluation, including
  `AS_ONLY` without an RV or transit term to enforce that domain. Existing
  Cartesian priors and valid-orbit calculations are unchanged. Earlier
  `AS_ONLY` chains need physical-orbit filtering before global posteriors,
  evidence or K sensitivity limits are reported. Checkpoints with the earlier
  support are refused for `AS_ONLY` and astrometric orbits without RV data;
  ordinary joint RV/astrometry checkpoint compatibility is unchanged.
- **Luminous single-lined companions shift the photocentre**
  (`companion_light`, default `"ms"`). Gaia DR4 epochs, Hipparcos IAD, HGCA
  and G23H use `a_rel (B − β)`, with the G-band light fraction derived from
  sampled masses and the Pecaut & Mamajek dwarf sequence. RVs and companion
  relative astrometry are unchanged. Below 0.08 M☉ the default sets β = 0,
  preserving planet and brown-dwarf fits. `"dark"` restores the previous model;
  β or ΔG can also be fixed or sampled. Derived outputs include `beta_G`,
  `dG` and `alpha_phot` when applicable. Earlier single-lined astrometric
  checkpoints do not resume under the changed default.

### Priors and derived parameters

- **Half-Cauchy jitter defaults.** `HalfCauchyPrior(scale[, upper])` is
  normalized on `[0, upper]`, with sampling, gradients, packed evaluation,
  saved metadata and config names `halfcauchy`, `HalfCauchyPrior` and
  `half_cauchy`. Additive jitter defaults use the data set's median formal
  error as their scale where available, with channel-specific fallbacks. Every RV series, including Gaia RVS, obliquity RVs
  and activity-dependent baselines, has an upper bound of `2e4` m/s;
  relative astrometry, Hipparcos IAD and Gaia DR4 epoch astrometry use 1000
  times the scale. Explicit priors override defaults. Changed densities and
  truncation normalizations affect evidences. Fit health warns when jitter
  accumulates at its upper prior bound.
- **TSM and ESM as standard outputs.** Missing stellar J / Ks magnitudes are
  fetched from the Gaia DR3–2MASS crossmatch and cached; supplied values take
  precedence per band. Identify the target by Gaia DR3 ID, HIP, name or
  coordinates. `photometry_offline = true` uses cached data only; failed lookups
  warn once and leave unavailable metrics out. Science tables and JSON record
  dimensionless metrics and per-band provenance in `run_info.photometry`.
  Both metrics use zero-albedo, full-redistribution equilibrium temperatures
  independently of reported `Teq`; ESM uses `T_day = 1.10 Teq` and the 7.5 μm
  Planck ratio. The TSM factor 1.15 extends above 10 Earth radii.

### Samplers and checkpoints

- **Trans-dimensional births** default to equal prior/RV-only informed shares
  (`transdim.informed_weight`). `transdim_pt_emcee` honours configured informed
  types and uses photometric BLS only for explicit `JointInformedBirth`.
  Planet births/deaths preserve weighted RV means by shifting sampled offsets
  by default; `transdim.offset_shift = false` disables this adjustment.
- **Trans-dimensional period jumps.** `transdim_pt_emcee` moves active planets
  between residual-periodogram and harmonic period modes within a fixed model
  (`period_jump_prob = 0.1`; 0 disables), shifting RV offsets reversibly;
  the proposals are refreshed during burn-in and frozen after it.
- **Frozen activity-noise coefficients.** Informed activity-decorrelation
  birth/death and swap proposals preserve fixed coefficients, condition their
  weighted regression on the fixed contribution, and evaluate proposal
  densities only over free coefficients. Models with every coefficient free
  retain their existing arithmetic and random draws.
- **Faster informed RV births and spectral windows** use a re-anchored
  trigonometric recurrence on uniform frequency grids, preserving the weighted
  fixed-mean statistic.
- **Circular angle moves.** `pt_emcee` crosses full-circle angle seams with
  reversible wrapped proposals (`circular_wrap = 0.1`,
  `circular_wrap_sigma = 0.3` rad). `circular_wrap = 0` disables the move.
- **Burn-in recovery and MAP starts.** `pt_emcee` resets walkers stranded
  below their rung's best physical tempered posterior during early burn-in
  (`stray_reset = true`, `stray_dlnp = 20`, `stray_every = 100`). Results,
  progress logs and summaries record `stray_resets`. MAP initialization accepts
  `map_init`, `map_fixed` and `map_scatter_scale`; these control fresh starts
  and do not change the sampled model. Resume older checkpoints with
  `stray_reset = false` when they predate the new reset settings.
- **Transit-informed starts**, opt-in with `transit_init` in `pt_emcee` and
  `transdim_pt_emcee`, initialize transiting planets from a BLS solution within
  their period prior, scattering period, time anchor and radius ratio at the
  search resolution. Other parameters start from their priors; the posterior
  is unchanged.
- **Lower finalization memory.** `pt_emcee`, `transdim_pt_emcee` and
  `pt_whitening` build chains directly from views of retained draws, compute
  drift after trimming, release restored and temporary draw buffers, and collect
  discarded arrays before subsequent copies and evidence work. Draw order,
  chain layouts, trimming and drift are unchanged. Mode-Laplace evaluation
  streams cold-chain draws, retaining a distance vector and small covariance
  buffers instead of several full parameter-by-draw matrices.
- **Checkpointed signal stops.** Checkpointing samplers handle SIGTERM / SIGINT
  by requesting a stop at a safe sampler boundary and writing their normal
  resume state before exiting with code 143 / 130. Stops log
  `STOPPED_BY_SIGNAL checkpoint written at step N`; every parallel chain saves
  before exit. PT-HMC can save partial warm-up, including adaptation, RNG and
  circular re-cut states, and resume it exactly with the same AdvancedHMC
  version. Finished peers cannot extend a live chain's stop target.
  Linux supports default Julia startup in each sampler's supported calling
  contexts, including asynchronous requests and `run_job` timeouts; native
  macOS and embedded runtimes use `--handle-signals=no`. Only one independent
  checkpointing sampler can own process signals at a time, and concurrent calls
  are rejected before changing signal state. Checkpoints use unique adjacent
  temporary files and atomic replacement, retaining the previous complete
  checkpoint if a write fails or is interrupted.

### Evidence

- **Automatic mixture bridge proposals.** A whitened Gaussian mixture fitted
  by EM uses BIC to select 1–4 components, with a minimum component fraction
  of 2%. Multiple selected components produce a Student-t mixture proposal;
  single-component selection retains the original arithmetic and random draws.
  `mixture = false` forces the original path. Proposal component counts and
  weights are available in bridge timing diagnostics.
- **Mode-Laplace follows the dominant posterior mode.** Components whose
  Gaussian mean-shift paths reach the same density maximum are grouped. If
  distinct modes remain, the cross-check uses all components belonging to the
  largest modal group, keeping a small high-density alias from setting its
  covariance. Components approximating one skewed mode stay together. The
  local calculation retains the target's global normalization.
- **Mixture-aware evidence guards** count every component's mean/covariance
  parameters and the independent mixing fractions. Each component must also
  have enough conditional effective samples and independent visits, preserving
  draw order and walker identity; unavailable diagnostics refuse reportable
  evidence rather than borrowing the global ESS. Scalar, one-parameter chains
  are handled without losing their ESS diagnostics.
- **Zero-density bridge proposals remain in the estimator and bootstrap.**
  Draws outside target support contribute zero and still count in proposal
  normalization and uncertainty. `n_prop` counts every proposal; `overlap`
  retains its finite-support meaning. Existing chains can be postprocessed
  with the corrected estimator.
- **Configurable post-fit bridge sampling.** `run_job` accepts
  `sampler.kwargs.bridge_n` (default `20_000`) and `bridge_proposal`
  (`student` or `gaussian`) for the single-component family, as in
  `pt_emcee` and `pt_hmc`. Automatic multi-component proposals use Student-t
  components. Summaries record the requested family and proposal count;
  changing these options does not invalidate checkpoints.
- **Recompute evidence without resampling.**
  `scripts/recompute_bridge.jl RUN_DIR [N_PROPOSAL [SEED [N_BOOTSTRAP]]]`
  reads saved chains and job configuration, prints ln Z, its bootstrap error
  and proposal diagnostics, and leaves the finished run unchanged. It requires
  a fixed-dimension chain that satisfies the evidence-reporting guards; varying
  planet counts or noise-active states are rejected.

### Plots

- **Eccentric RV folds resolve periastron.** Model curves and credible bands
  share 1000 uniform phases, supplemented by a uniform true-anomaly grid for
  eccentricity ≥ 0.1. SB2 binary folds use the same grid; low-eccentricity
  folds retain their original sampling.
- **RV fold lines and bands use consistent models.** The line is the max-lp
  credible draw used to detrend points and calculate residuals, with its
  conjunction at phase zero. Bands evaluate up to 100000 credible draws'
  individual Keplerians on the shared phase grid, aligned from the reference
  apastron's true longitude. Multimodal period posteriors use the line's period
  mode for the band; `summary.json` records its fraction and other period-mode
  ranges in `fold_band_mode`.
- **RV frames include the plotted reference model**, selected data and error
  bars, including eccentric excursions between observations. Ordinary RV folds
  also include the widest credible band that grows this span by at most 1.6
  times; broader bands and posterior extremes do not set the frame. Residual
  limits are unchanged.
  Time-series model curves are thin and translucent under the points.
  Default framing excludes Gaia RVS and instruments with median errors over
  10 times the best, and time-series framing excludes individual errors over
  3 times their instrument median. Off-scale points remain clipped and unmarked.
- **Readable RV errors and Gaia styling.** Formal error bars use the point's
  instrument/BJD colour, drawn opaque beneath its marker across folds,
  activity-GP decompositions, PPC residuals and activity correlations.
  `output.gaia_rv_alpha` optionally adjusts Gaia marker opacity and gives its
  error bars half that opacity. Gaia RVS legends use "Gaia" unless overridden
  by `output.instrument_names`.
- **Epoch-astrometry normal points** default to `IAD_NORMAL_POINT_GAP = 0.01`
  d and `psi_tol = 0.02` rad: one line per Gaia FoV transit and one per
  Hipparcos satellite orbit, with every raw abscissa still shown beneath the
  normal points in O−C panels. `normal_point_gap = 0` or `output.bin_gap = 0`
  draws every CCD; `output.bin_gap` applies independently of `bin_plots`.
  Gaia zoom panels frame the orbit rather than the CCD scatter, and Gaia sky
  frames include the complete model orbit and barycentre with a 5% margin.
- **Lower PDF trace memory.** Multi-walker traces rasterize once per figure
  instead of once per walker. Every walker remains drawn, thinned to at most
  1500 points, with unchanged opacity and line width; PNG traces are unchanged.
- **Posterior-density colourbars.** `plot_posteriors` (full and `inference_`)
  and `plot_posteriors_lp` show "Draws per bin" on the log10 cool scale for
  hexbins; parameters drawn as points have no colourbar.

### Saved results

- Model-average JSON represents nonfinite diagnostic values as `null`, so
  saved reports remain valid JSON when a model lacks a finite diagnostic.
  NaN Pareto-k diagnostics count above the reliability threshold and
  are recorded separately as `pareto_k_nan`.

### Removed

- `pa_deg` from derived parameters and science tables; companion separation
  `sep_mas` remains available.
- `omega_p_deg`, the redundant companion argument of periastron.
  `omega_deg` remains the star's RV-convention argument; the companion's is
  ω + 180°.
- `plot_rv_astrom_phasefold` and the `rv_astrom_phasefold` output plot.
  Config validation names the replacements: `rv_phasefold`,
  `astrometry_model` and `rv_phasefold_astrom_sky`.

### CI

- Manual CI runs use each matrix entry's dedicated runner; PRs retain pool
  fallback. Builds, precompilation and tests require at least 50 GiB free.
  Per-run/per-matrix logs retain host, architecture and commit metadata plus
  build, precompile and full-suite output outside the temporary checkout,
  preserving failure status and allowing diagnosis after cleanup.
- Precompilation and test suites share the depot lock, preventing concurrent
  cache writes and overlapping suites on the same CI host.

## 0.9.18

### Changed (Gaia DR4)

- **The Gaia DR4 epoch RVs are the instrument `Gaia`** (`gamma_Gaia`, `sigma_Gaia`), named by Nereus
  (`GAIA_RV_INSTRUMENT`), which fetches them; it was `GAIA_RVS`. A `gaia_dr4` block's `rv_instrument` still
  renames it. The RV plots leave `Gaia` out of their y-limits by default.

### Changed (plots)

- RV plots draw no edge triangles for off-scale points: points outside the y-limits are not drawn.
- With Gaia astrometry in the fit, the sky frame follows the orbit and is bounded by the Gaia data only, as in a
  Gaia-only fit.

### Added (plots)

- **`rv_phasefold_astrom_sky`**: per astrometric companion, the RV phase fold (`plot_rv_phasefold`: other signals
  subtracted, 1/2/3σ bands and median of 2500 draws) over the `astrometry_model` sky panel (the orbit with every
  mission's binned abscissae). In the default plot set of `run_job` for RV + IAD fits:
  `plots/models/rv_phasefold_astrom_sky_K<k>.png`, plus `..._K<k>_<mission>.png` zoomed on the most precise mission.
  `color_by` (`output.plot_kwargs`, also taken by `plot_rv_phasefold`): `"instrument"` (default, pastel `cool` per
  instrument) or `"bjd"` (`cool` colormap over BJD with a colorbar). Julia API: `plot_rv_phasefold_astrom_sky`.

### Fixed (plots)

- **`orbit_skyplane` and `rv_astrom_phasefold` sky panels draw the stellar reflex for a companion without relAST
  data.** They drew the companion's relative orbit (tens of mas), which no data measure; they now draw the star's reflex
  about the barycentre (as `astrometry_model` does), RV epochs on it, titled "Stellar reflex orbit", and read in μas
  when under 1 mas (HIP 107122 b: ~21 μas, was shown as ~16 mas). Companions with relAST keep the relative orbit.

### Added (Gaia DR4)

- **`bin_transits` and `clip_transits` on `gaia_dr4` and `iad` blocks** (both opt-in). `bin_transits: true` replaces the
  CCD abscissae of each field-of-view transit by one inverse-variance-weighted abscissa, error `1/sqrt(Σ 1/σ²)`, at the
  weighted-mean time, scan angle, parallax and proper-motion factors, so the model is evaluated where the binned
  abscissa sits; the along-scan jitter then acts per transit. `clip_transits: true` (5σ, or a number) drops whole
  transits whose mean abscissa deviates from an iterated no-orbit five-parameter solution by more than that many
  robust (1.4826·MAD) σ; on unbinned data every CCD of the transit goes. Order: `clip_outliers` (CCDs within a
  transit), then `bin_transits`, then `clip_transits`. Every step is logged and recorded in `summary.json`
  `iad_outliers` (`step`; CCDs in / transits out; each dropped transit's epoch, residual and z). Julia API:
  `bin_transits`, `clip_outlier_transits`, `prepare_iad`.
- **`exclude_transits` on `gaia_dr4` and `iad` (Gaia DR4) blocks**: a list of archive `transit_id`s whose CCDs are
  all dropped, first, logged and recorded in `summary.json` `iad_outliers` (`step` `"exclude"`). An id not in the data
  is an error. `GaiaEpochSource` now carries the per-abscissa `transit_id`.

## 0.9.17

### Fixed (Gaia DR4)

- **One time base: full BJD_TDB.** Every time that enters Nereus is full BJD_TDB or is converted to it on read; there
  are no mixed bases, per-channel offsets or MJD branches, and one periastron time serves every channel. The
  astrometric products (Hipparcos IAD, Gaia DR4 epoch astrometry, GOST, HGCA/G23H epochs, relAST, OFTI) go from
  their MJD to BJD (+2400000.5) in `Data`; Gaia times (epoch astrometry, GOST) also go TCB -> TDB (~20 s). Gaia DR4
  epoch RVs are always BJD. RVs, photometry, transit times, CCF epochs, RM nights, tomography and time priors
  (`Tp_k`, `Tc_k`) convert from a declared `time_format` -- `mjd`, `rjd`, `btjd` (TESS), `bkjd` (Kepler/K2),
  `hjd_utc`/`hjd_tdb` (a real HJD -> BJD_TDB with the `star` block's `ra`/`dec`, leap seconds through AstroTime;
  within 0.1 s of astropy) -- or from the mission (`source`/`instrument` TESS, Kepler, K2) or a FITS header
  (`TIMEREF`, `TIMESYS`, `BJDREFI + BJDREFF`; `load_lightcurve_fits`). A time whose base cannot be told is refused,
  never guessed, and `Data` refuses channels on different bases. Before, a fit with RVs in full BJD and astrometry in
  MJD under one `tp` put the astrometric epochs ~2.4e6 d (hundreds of orbits) away, and the period posterior broke
  into a comb with teeth P^2/2.4e6 d apart (~20 d at P ~ 6900 d); the Gaia DR4 RVs were added 2,400,000.5 d off
  the intermediate astrometry. `load_orvara_rv` returns full BJD (its `jd_to_mjd` is gone), plots and tables are
  in BJD, and the detrending plot no longer subtracts 2457000. Every fit with astrometry and full-BJD RVs or
  photometry has to be rerun. Typed fits: Gaia RVs beside an RV channel that reads `indicator_cols` carry NaN
  indicators, and an RV-only `fit_joint` gets the K-driven default planet block.


### Fixed

- **RV mean anomaly from the reference epoch.** Every RV likelihood path takes M = 2π((t − t_ref) − (Tp − t_ref))/P
  (`anchor_to_tp_rel`), never `t − Tp` at full BJD (~2.46e6 d), where its rounding made ForwardDiff and ReverseDiff
  gradients differ by a few ulp and split NUTS chains run from the same seed.
- **No `sqrt` DomainError at the transit contacts for r ≥ 1.** The squared kite area an ulp below zero at b = 1 + r or
  b = r − 1 is taken as the contact's 0.
- **A burn-in that leaves nothing to record is refused up front.** `pt_emcee`, `transdim_pt_emcee`, `pt_whitening`, `ensemble`,
  `ess` and the NUTS warm start now raise an `ArgumentError` naming the sampler and both values (`n_burnin = 2000` against
  `n_steps = 1500`, the `pt_emcee` defaults) instead of dying in the summary with `empty data vector`.

### Added

- **K = 0 single-star astrometric model.** With intermediate astrometry (Hipparcos IAD, Gaia DR4 epoch astrometry)
  and no astrometric planet (`max_kplanet = 0`, or every planet RV-only), the abscissae are fitted with zero reflex
  and the same sampled `plx`, marginalised zero points and shared proper motion, and `sigma_iad_*` jitters as with a
  companion, so ln Z(K = 0) and ln Z(K = 1) differ only by the orbit. Before, such a config failed on its `plx`
  prior, and without one the IAD was modelled at ϖ = 0. An `M_pri` prior (and a `plx` prior without IAD) is ignored
  with an info line there, so a K = 0 config differs from its K = 1 one only in `max_kplanet` and `planet_modes`.

- **Gaia DR4 epoch RVs in the RV channel.** An RV channel takes `gaia_dr4` (a DR4 `source_id`, or a dict of the
  `data.gaia_dr4` options): the epoch RVs join it as `GAIA_RVS`, the astrometry stays an `iad` entry. An RV channel
  with only `gaia_dr4` and no data fits the Gaia RVs alone.
- **Gaia DR4 epoch data on the typed fits.** `fit_joint`, `fit_rv` and `fit_astrometry` take a
  `gaia_dr4` keyword: exactly a job config's `data.gaia_dr4` block (same keys, same reader, same
  cache and offline rules). The epoch RVs join the RV data as the instrument `GAIA_RVS`
  (`gamma_GAIA_RVS`, `sigma_GAIA_RVS`), the epoch astrometry as the IAD instrument
  `GaiaDR4_<id>`; the fetch provenance lands in `summary["gaia_dr4"]`. An RV-only `fit_joint`
  needs no RV channel. A `GAIA_RVS` instrument already in the RV channel, or an `iad` entry with
  the same astrometry name, is refused as double counting.

## 0.9.16

### Added

- **Shared RV jitter in a job config, documented and tested.** `model.sharing = {"sigma": [["FEROS_EXPRESS", "FEROS_EXPRESS_2022"]]}`
  gives the series of a group one jitter `sigma_<A>+<B>` while each keeps its own offset `gamma_<series>`; an unknown series or a
  series in two groups is an error (`docs/JOB_CONFIG.md`, `model.sharing`).
- **Gaia DR4 epoch data fetched at run time.** A `data.gaia_dr4` block (`source_id`, or `dr3_source_id`
  mapped through the archive's `gaiadr4.dr3_neighbourhood`; `epoch_astrometry`, `epoch_rv`) fetches the
  star's DR4 epoch astrometry and single-lined epoch RVs from the ESA archive over TAP and DataLink,
  discovering the products from the DataLink service descriptors, and caches the raw responses
  content-addressed (SHA-256) so reruns work offline (`offline`, `NEREUS_OFFLINE=1`). The astrometry is one
  more IAD instrument (`GaiaDR4_<source_id>`), the RVs one more RV instrument (`GAIA_RVS`, BJD_TDB, m/s) with
  its own offset and jitter; `summary.json` records the products and their hashes under `gaia_dr4`.
  Anonymous by default, ESA login with `GAIA_USER` / `GAIA_PASSWORD`; batched, one request at a time,
  retries with backoff, the maintenance page recognised. Julia API: `fetch_gaia_dr4_epoch`,
  `resolve_gaia_dr4_source_id(s)`, `discover_gaia_dr4_products`, `read_gaia_epoch_rv`. See
  `docs/src/gaia_dr4.md`.
- **Gaia DR4 products from local files, with no network.** `data.gaia_dr4` takes `local_dir` (directories laid
  out by the research-repo downloader, `<out>/<run>/<dr4 id>/<PRODUCT>_<key>.<ext>`, or ESA bulk files named by
  HEALPix range), `epoch_astrometry_path` / `epoch_rv_path` (one file per product) and `manifest` (DR3 -> DR4
  from a local CSV); when any is given the archive is never contacted. Resolution order local files -> cache
  -> archive; `NEREUS_GAIA_DR4_DIR` adds directories searched first. Products are read as VOTable, ECSV or
  CSV, plain, gzipped or zipped (the ESA bulk-download format), through one table reader.
- **`read_gaia_epoch_votable` reads any VOTable layout.** Columns are decoded from the FIELD declarations
  (TABLEDATA, BINARY, BINARY2; variable-length or fixed `[10]` arrays, as in the DR4 data model), from a
  path or bytes; identical output on the June 2026 pre-release.

### Changed

- **`iad` references to a Gaia DR4 `source_id` are fetched from the archive.** A job's `data.iad` block with
  `source_id`, and `fit_astrometry(iad = Dict("catalogue" => "gaia_dr4", ...))`, now read the released DR4 epoch
  astrometry through the same cached archive fetch as `data.gaia_dr4`, instead of the June 2026 pre-release
  file. `"release": "prerelease"` reads the pre-release file as before; `path` / `NEREUS_GAIA_DR4_XML` still
  read a local file, and a path that is not a file is now an error instead of a silent switch to the
  pre-release.

- **Classical RV phase fold.** `plot_rv_phasefold(...; inst_palette = :classical)` (and
  `plot_rv_timeseries`; `output.plot_kwargs.inst_palette = "classical"` in a job config, which sets both)
  colors instruments from a categorical set: Okabe-Ito (colorblind-safe)
  (#0072B2, #D55E00, #009E73, #E69F00, #CC79A7, #56B4E9, #F0E442, #000000), then
  #882255, #117733, #332288, #999933, #44AA99, #661100, #DDCC77, #888888 (`CLASSICAL_INST_COLORS`);
  past 16 the colors wrap and the marker still differs. The default `:cool` is unchanged.

### Fixed

- `plot_rv_activity_corr` looked up `gamma_<instrument>` and `sigma_<instrument>` by name, so with shared offsets or jitter it
  silently used 0; it now reads each instrument slot.
- **pt_emcee: tempered evidence taken while the middle rungs were still settling.** `convergence_stop` ended a
  run as soon as the β = 1 chain passed R-hat, and the evidence sums then held only the steps recorded until
  then, while the rungs at β ≈ 0.1-0.3 were still climbing into the mode. On HD 32564 (HARPS, five Keplerians,
  39 rungs to β = 0) the run stopped after 2250 recorded steps with H+ −463.4 and SS+ −463.1 against bridge
  −458.45; the same run with 40000 recorded steps gives H+ −457.7 and SS+ −457.4. The run now keeps H+ from the
  first and the second half of the recorded steps (`evidence.halves`); when they differ by more than
  `TEMPERED_SETTLE_TOL` (1 in ln Z) the tempered stack is not quoted (`tempered_check` says why: −464.3 then
  −462.5 on that run, 0.2 apart on the long one), and on a ladder that reaches β = 0 `convergence_stop` keeps
  running until the halves agree.
- **The same settling check in every tempering sampler.** Trans-dim pt_emcee, pt_whitening, pt_hmc and
  `sample_pt` keep their quoted tempered value (H+; SS+ for pt_hmc, TI+ for `sample_pt`) from each half of the
  recorded steps in `EvidenceReport.halves` and refuse the tempered stack past `TEMPERED_SETTLE_TOL`; trans-dim
  pt_emcee's `convergence_stop` waits for the halves on a ladder that reaches β = 0 (the others have no
  `convergence_stop`). pt_hmc and `sample_pt` checkpoints now carry the evidence blocks.

## 0.9.15

### Added

- **Fit-quality statistics for every run.** `summary.json` (and `run_info`) carries `model_stats`: ln L at the
  maximum-likelihood draw of the winning model (`model_log_likelihood`: the data terms without the external and
  observation-based priors), the free-parameter count k of that model (inactive trans-dim slots and noise models
  left out), the data count n summed over every channel with a per-channel breakdown (RV and photometry per
  instrument, scored indicators, relative astrometry, HGCA, G23H, IAD, transit times, CCF with N_eff under
  `pixel_correlation = "neff"`, tomography), BIC and AIC, χ² and reduced χ² per channel and in total at that draw
  (GP channels on GP-detrended residuals), and the run's ln Z, its error and `evidence_reliable`. A quantity that
  does not apply (χ² of a Student-t likelihood, ln Z of an engine without one) is null with a reason.
  `model_stats.dat` holds the same as a table, and the run prints one summary line. `compute_model_stats`
  is the public entry point; it replaces the old function of that name, which nothing called, needed ln L passed
  in, counted only RV and photometry points and every unfrozen parameter. See `docs/src/diagnostics.md`.
- **Phase-lag activity decorrelation.** `ActivityDecorrelation(phase = true)` adds, per indicator,
  `C [cos φ Î(t) + sin φ τ_s dÎ/dt]`: spot RV is roughly in quadrature with flux-like indicators
  (RV ∝ F·F′), which the zero-lag `C·I(t)` misses. Î and dÎ/dt are the conditional mean and analytic
  derivative of a quasi-periodic GP fitted once to the indicator (per instrument, hyperparameters held fixed;
  `gp_hyper` fixes any of them), τ_s = P_GP/2π by default (`tau_s` overrides). Sampled as
  `Ccos_`/`Csin_` = (C cos φ, C sin φ) with a rotation-invariant Normal prior (uniform φ); `Camp_` and
  `phi_deg_` are derived rows. `plot_rv_activity_corr` adds best-lag rows. See `docs/src/noise_models.md`.
- **Averaging fits over noise models.** `model_average(configs; labels, ...)` takes fixed fits of the same
  RV data that differ only in the noise model and returns Bayesian model averaging weights (w ∝ Z π from each
  fit's quoted tempered ln Z, ln Z errors carried by resampling; `log_z_offset` puts a fit that scores extra data,
  such as an `ActivityGP` scoring the indicators, on the others' data) and stacking weights (Yao et al. 2018,
  maximising the summed log of the mixed PSIS-LOO predictive densities of the RV points; Bayesian-bootstrap
  uncertainties). Points with Pareto k > 0.7 get the exact leave-one-out density from a refit without the point
  (`loo_refit`). Writes both mixture posteriors and the weights; `plot_model_average` draws K, mass, e and Tc of
  every planet under each fit, BMA, stacking and optionally a menu run. Lower-level pieces: `bma_weights`,
  `stacking_weights`, `mixture_indices`, `load_fit`, `fit_planet_draws`.
- **Pointwise LOO.** `compute_loo` returns the per-point elpd and log-likelihood matrix (`elpd_i`, `log_lik`),
  takes `channels = :rv` (score RV points only) and `agp_conditional = true` (score a joint `ActivityGP` by
  p(RV_i | RV_-i, indicators)). `output.loo_pointwise = true` writes `loo_pointwise.csv` and `loo_loglik.csv`;
  `output.loo_channels` and `output.loo_agp_conditional` pass the two options through `run_job`.
- **`likelihood_off = true` in `transdim_pt_emcee`** scores every state that the likelihood can evaluate as 0,
  so the run samples the joint prior over planet sets, noise states and parameters with the kernels of a real
  run. It checks the trans-dimensional moves: planet-set and noise-state frequencies must match their prior
  odds (`test/test_transdim_likelihood_off.jl`, prior-only and informed births).

### Changed

- **`ActivityDecorrelation(derivative = true)` uses the GP derivative of the indicator by default**, not the
  central difference between neighbouring RV epochs (a chord across seasonal gaps, not a derivative at
  P_rot timescales). `derivative_method = :finite_diff` keeps the old behaviour. Fits with `derivative = true`
  give different Cdot coefficients than before.
- The activity-RV plot decomposition now zeroes `Cdot_` coefficients too when removing the decorrelation.
- **The `evidence_precision` health check compares the bridge with the tempered value the run quotes** (H+ when
  present, else TI+, SS+, plain TI), not with every tempered estimator. On a ladder that runs to β = 0 across many
  decades, whole-ladder TI and TI+ carry quadrature errors of tens of nats that H+ (TI below β*, stepping stones
  above) avoids; comparing against them warned of a trapped cold chain on fits whose bridge, H+ and SS+ agreed
  within 0.2 nats.

### Fixed

- **The photometric Matérn GP reaches the same short time scales as the photometric SHO.** Its length-scale
  prior was floored at 1 d, a rule written for sparse RV sampling. On light curves windowed to a few hours
  around each transit that left no short-memory, non-oscillatory kernel, and the SHO took the role and sat on
  its Q ≥ 1/2 bound (WASP-18 TESS sectors). `matern_rho` on `:phot` now spans 1/ω0max ≈ 23 min to 100 d,
  with ω0max = 2π/0.1 d as for the SHO; the RV Matérn keeps its 1-d floor. Fits of photometry with a
  default-prior `MaternGP` change.

- **PPC χ² reads the residual the likelihood scores.** Under `marginalize_gamma` the RV χ² was taken about γ = 0
  instead of the conditional γ̂ (an offset of 40 m/s on 1 m/s errors read as χ²/dof of order 10³); AR and MA noise models were left out
  of the residual; an instrument-restricted GP, a Matérn GP and the additive covariances (NightlyOffset,
  HarmonicBlock) were not detrended (only a global celerite or activity GP was), a photometric GP never was,
  and an `indicators_only` activity GP was subtracted though the RV likelihood does not include it.
  PPC and `model_stats` now share one residual routine with all of these.
- **`model_average` finishes on fits with many high-k̂ points.** It refitted every RV point above the Pareto k̂
  threshold one at a time; a joint multi-channel activity GP leaves most points there (84 of 134 for HD 18599,
  k̂ up to 83), and on CoRoT-7 the averaging had not finished after five hours. When any fit has more than
  `max_refits` (20) such points, every fit is now scored by `n_folds`-fold (10) cross-validation on the same
  folds (`kfold_lpd`, `kfold_folds`): one refit per fold. `lpd_method` in the result and in
  `model_average.json` records the scoring used.

- **`transdim_pt_emcee` adapts its temperature ladder by the swap-rejection barrier** (`ladder_adapt_method =
  :barrier`, the new default): rungs at equal steps of the cumulative swap rejection (Syed et al. 2022),
  from acceptances counted over each adaptation window. The Vousden update it replaces cannot move rungs
  inside a run of pairs that all swap at ≈ 0 (WASP-18 b noise menu: five cold pairs at 0.000 after
  burn-in, ladder unchanged from its geometric start), and it read the acceptances of a single step.
  `:vousden` keeps the old update. A warning at the end of burn-in gives the number of rungs the measured
  barrier needs when a pair still swaps below 0.2. Menus run with adaptation give different ladders and
  swap rates than before.
- **The end-of-burn-in ladder warning names a phase transition** instead of asking for more rungs when the
  barrier sits in one place: one pair below 0.05 carrying over half the swap rejection, or a run of pairs
  below 0.05 whose rungs the adaptation has crowded together (gaps under 0.6 of the geometric one). Below
  some β the walkers lose a state whose log-likelihood is far higher and narrower (the hot rungs of the
  HD 18599 joint RV + transit menu lose the transit below β ≈ 0.065); no number of rungs bridges that.
  The warning gives β and says to raise `beta_min` above it when the run needs no evidence. When the
  measured barrier already fits in the rungs it says to lengthen `n_burnin` rather than asking for fewer.
- The progress line of a noise-only trans-dim run no longer shows the planet counter (`td_acc=0`, a 0/0
  that read as a frozen menu); it shows the β = 1 noise-switch rate and count (`ntd_acc1`, `ntd_n1`).
- **`transdim_pt_emcee` honours `transdim.birth_strategies` and `birth_weights`.** The planet-birth kernel was an
  even mix of its MoMS birth and `JointInformedBirth` whatever the config listed. It now proposes an informed
  birth with probability `informed_birth_fraction` (default: the weight share of the informed strategies in the
  config) and otherwise one of the listed blind strategies (`PriorBirth`, `MoMSBirth`) by weight. Configs that
  listed other strategies get different proposals and the same target. `DonorBirth` is refused here.

## 0.9.14

### Added

- **Trans-dim runs report their prior on k and what the occupancy says about it.**
  `run_info["transdim"]` carries the prior on the planet count
  (`P(k) ∝ (c·p/(1-p))^k / k!`, `c = π/4` the share of a planet's (√e sin ω, √e cos ω) box with e < 1, per planet mode: it is not uniform on k, because the
  chain lives on the period-ordered region, which holds 1/k! of the slab prior;
  uniform over the period-ordered evidences at `inclusion_prior = 0.5`), the
  occupancy per k, `ln B` between adjacent k with a standard error and an
  `estimable` flag (a k with fewer than 25 effective draws gives a reason and a
  warning, never a number), and the mixture evidence (the engine's own `log_z`,
  marginalised over k with that prior, with `ln Z_k` per k; unavailable when the
  engine reports none, with the reason). The same appears in `model_selection`.
  `transdim_k_prior`, `transdim_k_report`, `transdim_occupancy_health` and
  `transdim_move_counts` are exported. The docs say what the prior is and how the
  planets are ordered by period (`docs/src/transdim.md`).
- **Occupancy health check and accepted k transitions.** Every k with P ≥ 1% must
  have been visited by at least three walkers and, below 90% mass, by ten separate
  visits. `run_info["transdim"]["k_transitions"]` and `diagnostics["k_transitions"]`
  count proposed and accepted births, deaths, noise toggles/swaps and (for
  `transdim_pt_emcee`) planet-activity swaps, in total and at the β = 1 rung.
- **A warning when P(k = k_max) > 0.5**, saying the upper bound on k is likely
  truncating the posterior and to raise `k_max` (`max_kplanet`, in the `transdim`
  block and the model).
- **`evidence_reliable` beside every evidence.** The evidence of a fit that has not
  converged is still reported, and now flagged `evidence_reliable = false` (in the
  summary, its `evidence` block and `run_info`) with `evidence_unreliable_reasons`
  (which convergence check failed, and that `log_z` is the mode-Laplace fallback
  when it is) and a warning. All engines and estimators; `null` when nothing assessed
  the run.

- **Informed starts and period jumps for the fixed-k PT samplers** (`pt_emcee`,
  `pt_whitening`, and `pt` without planet births), both opt-in.
  `informed_init = true` places every walker's planets from the residual
  periodogram, as a trans-dim informed birth proposes one: the residual after
  the other planets' signals, its peaks and the yearly / daily aliases of the
  strongest, K and the time anchor from the peak's least-squares sinusoid,
  spread over the peaks rather than piled on the strongest.
  `period_jump_prob = p` adds a move that redraws a planet's (P, K, time anchor)
  from that mixture (an independence proposal, ratio ln q(old) − ln q(new)) or
  multiplies its period by a harmonic ratio (ratio ln r), accepted with the
  tempered Metropolis-Hastings ratio at every rung. Its proposal is refreshed
  through burn-in and fixed for the recorded steps, and is checkpointed. Off by
  default, which draws exactly what it did. Job config: `sampler.kwargs`.

### Changed

- **One convergence verdict.** `run_info.convergence.pass` and the fit-health
  `convergence` check could disagree; both, `fit_health.converged` and a new
  top-level `converged` are now written from one rule (no assessed check failed:
  R̂/ESS gate, fit-health convergence, trans-dim occupancy health, MAP optimiser,
  run ended on its own), with `convergence_verdict` naming the failed checks. What
  the gate and the check each said alone is kept as `rhat_ess_pass` / `own_status`.
  Chains are unchanged.
- `TransDimPTemceeResult` gains `planet_noise_swap`, the planet-activity swap
  counters the sampler already kept.

### Fixed

- **Informed planet births placed the time anchor out of phase under the `:Mo`
  and `:Tp` parametrizations.** The periodogram's least-squares sinusoid fixes
  the phase of M + ω, but the birth put Mo (or Tp) there as if ω were 0, while
  drawing the newborn's eccentricity vector near zero, so its ω, and with it the
  phase, was effectively random. The anchor is now drawn after the
  eccentricity pair, at Mo_LS − ω (Tp likewise); the death's reverse density
  uses the same kernel. `:phic` (the default) and `:Tc` are ω-free and draw
  exactly what they did.

## 0.9.13

### Added

- **`rv_activity_corr`, a default plot whenever an RV instrument carries activity
  indicators.** `plot_rv_activity_corr` draws, per RV instrument, the RV and the
  RV residuals after the adopted model (GP mean included) against every indicator
  in `Data` (BIS, FWHM, S-index, ...): time-coloured `cool` markers, a weighted
  linear fit with nested 68/95/99.7% bands (the `(a, b)` posterior is exactly
  Gaussian, so it is sampled directly), Pearson r in each panel, shared y per row.
  A missing (NaN) indicator value drops that point from its panel only.
  File: `models/RV_activity_corr_<instrument>.png`.

### Changed

- **Phase folds are 3:2 and no longer clip.** The transit fold (`plot_pm_phasefold`)
  and the RV fold (`plot_rv_phasefold`) default to 1200x800 instead of 1000x1000.
  The transit panel now frames the 3σ band it draws (it was cut off at the bottom
  edge), the raw cadences when that costs under twice the signal span, and leaves
  a strip at the top for the instrument label. The RV fold frames the widest
  credible band that does not blow up the axis (`_band_extra`).

- **Instrument colors come from the cool colormap.** Plots now color instruments with
  pastelised samples of `cool`, spread over the number of instruments in the plot
  (`inst_color(i, n)`), instead of a fixed Tableau cycle. Markers are unchanged.

## 0.9.12

### Fixed

- **Ctrl-C during a `pt_emcee` run is an interrupt, not a crash.** A SIGINT that
  arrived while the main task waited for a `Threads.@threads` half-step could be
  thrown inside Base's lock-held `_wait` and surface as `ErrorException("unlock
  count must match lock count")`. After burn-in the run then crashed and lost its
  draws instead of stopping as "interrupted" (1 in 20 burn-in interrupts under
  load). The threaded regions now run with SIGINT deferred to their end
  (`_sigint_deferred`), so the interrupt lands in the step loop.

- **Phase folds of a light curve with a baseline trend show the transit.** The
  fold evaluates its model and bands at the reference epoch, where it also
  evaluated the instrument's trend; with each trend in its own time the
  extrapolated trend put the folded model of a single night far off the data
  (NGTS-33 PEST g': flux ≈ −7). The fold now leaves the trend out of its curve
  and bands and takes it out of the folded cadences; residuals are unchanged.
  `compute_transit_model_on_grid` and `compute_transit_ci_bands` take
  `trend = false`.

- **Missing activity-indicator values no longer break RV fits.** An indicator
  entry that is NaN (a night the pipeline did not report H-alpha, a blank CSV
  cell) made `IndicatorFloor` (`:qp` and `:white`, generic and workspace
  paths) and `ActivityGP` (joint, conditional, indicators-only, semiseparable
  and instrument-scoped) return NaN. The floor is always on in
  `default_noise_menu` whenever an AGP-capable channel is present, so one
  missing value broke every RV fit with a noise menu. These likelihoods now
  drop the missing entries of each channel (the Gaussian marginal of the
  entries that exist) while the RV entry of that epoch stays; the result
  equals the same likelihood with those entries removed. The workspace floor
  still allocates nothing. `ActivityJitter` applies only its base jitter where
  the indicator is missing (it gave NaN), and the AGP prediction, RV
  decomposition and LOO conditional drop the missing entries too.
- `Data` accepts a non-finite indicator error exactly where the indicator value
  is non-finite; elsewhere errors must still be strictly positive.
- An inline JSON `rv.values` block accepts `null` in an indicator column or its
  `_err` column as a missing value (JSON has no NaN). A `null` in `bjd`, `rv`
  or `rv_err` is refused with an error naming the column and entry.
- The data-scaled default priors of `IndicatorFloor` and `ActivityGP` (channel
  MAD) read the finite indicator entries only; one NaN made them NaN.

## 0.9.11

### Added

- **Photometric trend order per instrument.** `phot_trend_order` (the `Params`
  keyword, and `model.phot_trend_order` of a job config) takes a map
  `{instrument: order}` as well as an integer. Listed instruments get a baseline
  polynomial of that order (0, 1 or 2), unlisted ones none. A single-night
  ground-based light curve can now carry a linear baseline while the survey
  photometry next to it keeps a flat one. Instruments sharing an `offset` share the
  trend and must agree on its order. `phot_trend_order_of(config, name)` gives an
  instrument's order; the NetCDF output records the map as `phot_trend_orders`.

- **A job config states its own trans-dim noise menu.** `transdim.toggleable`
  and `transdim.noise_exclusion_groups` reference entries of the top-level
  `noise_models` array by 1-based index or by a new optional `label` key, and
  resolve to the run's own model objects. run_job used to refuse any non-empty
  `toggleable`, so the only JSON menu was the RV-oriented `noise_menu` block and
  a per-light-curve photometric menu (white | `MaternGP` | `CeleriteSHO` on each
  light curve, `channel: "phot"`, `instruments: [lc]`, one group per light
  curve) could not be run through `transdim_pt_emcee`. The schema validator
  names an index out of range, an unknown or duplicate label, a group member
  that is not toggleable and a group of one. `transdim.noise` defaults to true
  when `toggleable` is non-empty, and such a job builds its noise models in
  trans-dim mode. Example in docs/JOB_CONFIG.md.

- **Fit health flags a cold chain trapped in a wrong mode.** A population
  collapsed into one wrong basin passed every chain check (HIP 63762, pt_emcee
  RV + astrometry: `overall = "ok"` with a 109 m/s HIRES jitter on 1.1 m/s
  errors and ln Z ~50–70 nats below the nested simpler model). After the
  evidence stage, `fit_health` gains four warning-only checks read from the
  run summary: `cold_acceptance` (β = 1 acceptance < 0.01), `tempering_ladder`
  (a swap acceptance < 0.01 or rungs frozen below 1e-3), `evidence_precision`
  (an estimate's error > 1 nat, independent estimators disagreeing, or
  mode-Laplace > 20 nats from bridge) and `rv_jitter` (an instrument's jitter
  > 30× its formal errors), plus `suspect_wrong_mode`. Thresholds:
  `RUN_HEALTH_THRESHOLDS`; function: `assess_run_summary`. The PPC block gains
  per-instrument `rv_err_formal_median_per_inst`, `rv_jitter_median_per_inst`,
  `rv_resid_rms_per_inst` and `rv_red_chi2_formal_per_inst`.

- **The typed `fit_*` route reaches what a job config does.** `fit_rv`,
  `fit_transit`, `fit_astrometry` and `fit_joint` take `planet_modes` (one name
  per planet, e.g. `["RVPM_GD"]`, `["PM_GD"]`, `["RVPM_RM_GD"]`), `noise_models`
  (the dicts of a job config's `noise_models` block, built by run_job's own
  builder; `NoiseModel` objects still work) and `noise_menu` (a job config's
  block; with `transdim=` the menu's toggleable models and exclusion groups are
  wired in, as run_job does). `fit_transit(gravity_darkening = true)`, and a
  transit channel with it, now fits the gravity-darkened transit (`PM_GD`, or
  `RVPM_GD` with RV) where it used to throw. `build_target` gains `planet_modes`,
  `indicator_cols`, `noise_menu` and `menu_out`.
- **Activity indicators on the RV channel.** `indicator_cols` names columns of
  each instrument's data (`<name>_err` is the 1-sigma), and `indicators`
  (`{instrument: {name: values}}`) supplies them; both feed the activity noise
  models. `fit_rm`, `fit_ttv` and `fit_binary` take `indicator_cols` the same way.
- **`config_overrides` on every `fit_*`.** A dictionary in a job config's shape,
  applied last. On `fit_rm`, `fit_ttv` and `fit_binary` (which build a config) it
  is deep-merged into it, so any key of a config is reachable; they also take
  `noise_models`, `noise_menu` and `planet_modes`. On the four that build a
  target it is read block by block (`star`, `model`, `priors`, `noise_models`,
  `noise_menu`, `planet_modes`) and a block with no place there is an error.
- **Post-fit operations, no longer stubs.** `evidence`, `detection_limits`,
  `diagnostics.loo`, `diagnostics.ppc`, `diagnostics.fit_health` re-evaluate a
  finished fit from its `chains.nc` and the fit's own request (channels, planets,
  priors, model keywords), through the helpers the post-fit stage of the fit
  runs; `diagnostics.label_switching`, `select_planets` (P(N_p = k) and Bayes
  factors of a trans-dim fit's chains) and `select_noise` (noise-model occupancy)
  need only the chains. `detect.lc_periodogram` is a GLS periodogram of a light
  curve; `pre_white` is iterative GLS prewhitening. `FEATURE_NOT_IMPLEMENTED` is
  empty.

### Changed

- **A trans-dimensional engine or a planet range is trans-dim mode by itself.**
  `engine = transdim_pt_emcee` (and `rjmcmc`, `moms`, `daedalus` in a job config)
  no longer needs `transdim`: the `TransDimConfig` is built from the model's
  `max_kplanet`. `planets` as a range of two or more counts sets `transdim`.
  `transdim = false` with either is an error that says so. A job config's
  `"transdim": false` is read the same way.
- `fit_rm`, `fit_ttv` and `fit_binary` write the config they ran to
  `<output_dir>/job_config.json`; `evidence`, `diagnostics.loo`/`ppc`/`fit_health`
  and `detection_limits` rebuild the target from it the way `run_job` does.
- `RV` channel `indicators` no longer throws; it takes `{instrument: {name:
  values}}`. Anything else is still an `ArgumentError`.
- `fit_transit(gravity_darkening = true)` fits the PM_GD mode instead of throwing.
### Changed

- **HGCA / G23H without a GOST file now average the Gaia epoch over the release's nominal observing window.** The Gaia epoch used to fall back silently to the instantaneous reflex, wrong for a companion whose period is shorter than the Gaia baseline. With no `gost`, the model now takes the five-parameter fit through a synthetic stratified-jittered scan set across the window of the catalogue's release (DR3: 2014-07-25 to 2017-05-28; DR2: to 2016-05-23), one epoch drawn from a fixed hash inside each 5 d bin (`NOMINAL_GAIA_SCAN_STEP_DAYS`; deterministic, faithful for P above about 10 d; a strictly uniform grid would alias periods near 5/n d into a spurious proper motion), by the same code path as the GOST window average. `Data` logs one `@info` saying so; supply `gost` (`fetch_gost`) for the exact scan law, which is used unchanged. Hipparcos without scans still uses the instantaneous reflex (and still warns). Fits to HGCA / G23H without GOST move by the window averaging, most for short periods.

- **`pt_whitening` is deprecated** (kept, not removed): it warns once when selected. Its whitened swap accepts about 8x less often than the identity swap (median 0.027 vs 0.22) and `pt_emcee` beats it on every measured target. The comment claiming its ladder matches the validated `pt_emcee` one, and the docs rating it "Solid", were wrong and are corrected. `docs/src/sampler_validation.md` is rewritten to describe the tests that exist (the harness it described is not in the repository).

### Added

- **`sample_pt` and `sample_pt_emcee` warn once, after sampling, when the minimum adjacent swap acceptance is below 1%**, naming the rung pair and suggesting more temperatures. Warning only; draws are unchanged.

### Fixed

- **Photometric baseline trends are measured in each instrument's own time.** The
  trend polynomial used x = (t − t_ref) / (half the span of all the photometry),
  with one t_ref for every instrument. Next to a multi-year survey a ground-based
  night spanned x ≈ 2×10⁻⁴, so its trend coefficient had to be ~10⁴ times the
  flux slope and sat far outside the default `NormalPrior(0, 0.05, -0.5, 0.5)`:
  the trend could not be fitted. x is now centred on the mean time of the
  instrument's offset group and scaled to that group's half span, so it runs over
  about [−1, 1] within each group. Fits with `phot_trend_order > 0` change: the
  coefficients `phot_c<p>_<inst>` mean something different and the fitted
  baselines of short light curves move; rerun them, and do not resume their
  checkpoints.

- **Noise models that would silently do nothing are refused.** In a job
  config, a non-"rv" `channel` or an `instruments` list on a model with no such
  field is an error (ErrorScale with `channel: "phot"` rescaled the RV errors
  and left the light curve alone), as is a model naming an instrument its
  channel does not have (ErrorScale on a light curve's name allocated
  `errscale_<lc>` and rescaled nothing).

- **Co-active noise models the likelihood cannot score are refused before the
  run.** Under trans-dim, two GPs on the same instrument (its points scored
  twice), two global GPs on one channel (one silently dropped) or an additive
  covariance (NightlyOffset, HarmonicBlock) beside an instrument-restricted GP
  (an error mid-run) that can be active together without sharing an exclusion
  group now fail at setup (`validate_noise_coactivity`, run by
  `transdim_pt_emcee` and run_job). The last pair is refused in a
  fixed-dimension fit too.

- **Model-selection labels carry the instrument scope.** Per-instrument models
  are reported as e.g. `GP-Matern[TESS]` in `model_selection` and in the fitted
  table's conditioning, instead of `GP-Matern` and `GP-Matern#3`.

- **Trans-dim noise selection no longer leaves two members of an exclusion group active.** The planet<->ActivityDecorrelation swap in `transdim_pt_emcee` activated AD after checking only that AD itself was off, not whether another member of its exclusion group was on. With `default_noise_menu` (ErrorScale, CeleriteRotation, AD and ActivityGP in one group) and planets trans-dim, walkers reached CeleriteRotation + AD, ErrorScale + AD and ActivityGP + AD, double-modelling the activity; an HD 18599 run spent a third of its cold draws in CeleriteRotation + AD. The swap now offers the planet->AD direction only when AD's group is empty, and `propose_planet_ad_swap` takes the groups as a required `exclusion_groups` keyword. Noise occupancies of any trans-dim run with planets, `noise = true` and an AD in an exclusion group are affected; rerun them.

- **`ppc.png` and `detection_limits.png` are now in `summary["figures"]`** (keys `ppc`, `detection_limits`, plus `figures_pdf` when a PDF was saved). They are written to the output directory root, outside the `plots/` walk that builds the manifest, so clients never listed them. The files stay where they are.
### Fixed

- **A draw with a non-finite prediction no longer takes down the posterior
  predictive check or LOO/WAIC.** One NaN in a draw's χ² made the PPC's
  `quantile` throw ("PPC failed"), and one NaN prediction made `compute_loo`
  refuse the whole chain. Such draws are now left out, counted
  (`summary["ppc"]["n_nonfinite_draws"]`, `summary["loo"]["n_nonfinite_draws"]`,
  `LooResult.n_nonfinite_draws`) and warned about; the draws kept give the same
  numbers as the chain without them. Only when every draw is non-finite do they
  throw, with the reason. The RV, transit and joint paths share the code.

- **Intermediate astrometry with too few abscissae is refused.** With
  `n ≤ n_q` abscissae (4 for one instrument, 6 for two) the design is exactly
  determined, every orbit fits perfectly, and `iad_log_likelihood` returned 0
  for every draw: a fit that was the prior. `build_target` and the `run_job`
  builder now throw an `ArgumentError` naming the instruments, `n` and `n_q`.
  An IAD used only as the Hipparcos scan geometry of an HGCA row is
  `hip_scans`, not `iad`, and is not affected.

- **A transit fit with no source of a/R★ is refused.** With neither `M_s` and
  `R_s`, nor `use_rho_s = true`, nor a sampled a/R★, the planet's a/R★ is NaN:
  the transit likelihood scored a constant 0 for every draw (the posterior was
  the prior, silently) and the predicted light curve was NaN. `build_target`
  (so every `fit_*`) and the `run_job` config builder now throw an
  `ArgumentError` naming the three ways to give one. Transit-times-only fits
  read no a/R★ and are unaffected.

- **A draw whose a/R★ is NaN, or whose transit model is NaN, is rejected with
  -Inf** (the transit likelihood, with and without the workspace), not scored
  0, which outscored every real draw whose log L is negative. The RV, RM,
  tomography and astrometry likelihoods already rejected such draws; the
  astrometry `zero` returns left are for absent data, not invalid draws.

- **`elpd_loo` NaN now says why.** When a point's Pareto k̂ is so large (above
  2 on a short or poorly mixed chain) that PSIS gives NaN, the `loo` block of
  `summary.json` carries `status` (`ok`, `warn`, `unreliable`) and a `message`
  ("Pareto k̂ = 3.2, LOO unreliable; use WAIC (elpd_waic) or more draws"), and
  a warning is logged; `elpd_waic` is always alongside. `LooResult` has
  `status` and `message` fields.

### Changed

- **The first fit in a fresh process no longer compiles for about two minutes.**
  Nereus now precompiles the fit path (`src/fit_precompile.jl`): tiny `fit_rv`,
  `fit_transit`, `fit_astrometry` (inline HGCA and IAD, nothing fetched) and
  `fit_joint` (RV + transit) fits with `pt_emcee`, post-fit included, and
  `run_job` on a minimal config, in a temporary directory with fixed seeds.
  First calls in a fresh process, before and after: `fit_rv` 139 s to 1.4 s,
  `fit_transit` 93 s to 1.3 s, `fit_astrometry` 96 s to 1.2 s, `fit_joint`
  106 s to 1.5 s; a first `run_job` on the easy RV target 4.9 s, and a first
  `transdim_pt_emcee` one 15 s. `Pkg.precompile()` of Nereus goes from about 13 s
  to about 150 to 165 s. The
  workload is on by default; switch it off with
  `set_preferences!(Nereus, "precompile_fit" => false)` (or `precompile_fit =
  false` under `[Nereus]` in a `LocalPreferences.toml`) and Nereus recompiles.
  The figures stay a separate workload (`precompile_plots`, +30 s of precompile;
  the release bundle turns it on, in nereus-py's `tools/build_bundle.sh`). With it
  on, a first `fit_rv` with `plots = ["auto"]` takes 7.4 s instead of 21.9 s.

### Tests

- **`transdim_pt_emcee` is checked for thread-count invariance.** The same seed
  gives a bit-identical chain at `-t 1` and `-t 2` (it was only checked for
  `pt_emcee`). Measured on the easy 12.3 d target at the shipped defaults
  (16 temps, 100 walkers, 3000/2000): seeds 2, 5, 9, 12 and 42 all pass the
  sampler's own convergence gate (worst R-hat 1.004 to 1.007, least ESS 12,700
  to 17,200), and seed 42 gives the same chain at 2 and 6 threads. The failures
  recorded in 2026-09 (3 of 14 seeds) predate the stranded-walker pruning, the
  node flip and the log-scale moves; no change to the transdim defaults is
  needed and none was made.

- **Short `pt_emcee` runs are not slower per step.** With the bridge solved by
  Newton and its bootstrap skipped for an estimate that did not converge, a
  100-step run takes 0.3 s and 1500 steps 3.7 s (16 temps, 150 walkers). What
  makes a first short run look slow is about 100 s of compilation in a fresh
  process, whatever the run's length.

## 0.9.10

### Added

- **Every derived row sent to the client carries its `unit`** (`best`,
  `unc_lo`, `unc_hi`, `ci1`-`ci3` plus `unit`, from the derived unit rules, the
  `_k<n>` suffix stripped), so a client no longer guesses `trend_P_min` as m/s.

- **Every entry of the fit summary's `params` block carries its `unit`**, and
  every variable of `chains.nc` a `units` attribute: the unit of the raw chain
  values (angles in rad, `inc_k1` -> `rad`), from `chain_param_unit`, which
  reads the same rules as the science tables, resolved per instrument channel
  (RV m/s, photometric relative flux, astrometric mas, CCF km/s). A name no rule
  knows gets no `unit`, and a client without per-entry units falls back to its
  own name map. The payload gains an optional field only; `PY_API_VERSION`
  stays 4.

- **Derived rows: ω_p, trend-implied companion bounds, sky separation at an
  epoch, stellar M★ and log g★.** Per planet: `omega_p_deg` (ω★ + 180°, median
  in [0, 360)); `sep_mas` at
  `star.separation_epoch` (default `data.t_ref`), from the relative-astrometry
  model's own orbit, for planets whose block carries astrometry. System rows
  (no planet suffix, `compute_derived_system`) with an RV trend:
  `trend_P_min` = the RV baseline T, `trend_K_min` = |γ̇|T/2π and
  `trend_Msini_min`, the minimum M sin i of a companion with P ≥ T; with
  `star.distance_pc` and `star.trend_sep_arcsec`, the Torres (1999) bound
  `trend_Mc_min_torres`. Stellar: `M_s_rho` = (4π/3)ρ★R★³ and `logg_s` from
  ρ★ (sampled `rho_s`, else the first transit's) and R★.

## 0.9.9

### Fixed

- **`fit_rv` takes an RV channel, and every RV channel option reaches the
  model.** `fit_rv` accepted only a bare instrument map, so astronereus passed
  it the channel's `data` alone and `fit_rv(rv, trend_order=1)` fitted no
  trend. It now takes the channel dict `fit_joint` takes (the instrument map
  still works). `_target_from` (fit_rv, fit_joint, replot) read only `jitter`
  and `trend_order` from an RV channel; `gamma_per_instrument = false` (one
  offset), `share` (sigma/gamma groups, merged with `sharing`) and
  `marginalize_gamma` now build the model too, and `jitter` takes a prior dict
  or a per-instrument mapping. `indicators` and unknown keys throw, as do a
  `trend_order` keyword that disagrees with the channel's, a sharing category
  given in both places, and a channel `jitter` together with
  `priors["sigma_<inst>"]`. Unknown transit-channel keys throw too.
  `PY_API_VERSION` is 4.
- `fit_joint` dropped an RM, tomography, TTV or SB channel without a word, and
  a second RV or transit channel replaced the first; each throws now.
- `build_target` takes `marginalize_gamma`.

- **A fit with no planet runs.** `fit_rv(planets = 0, trend_order = 1)` (and
  `planets = []`, which is what a JSON `[]` from astronereus is) stopped
  before sampling: `build_target` refused an empty planet set and
  `_planet_spec` took the maximum of an empty list. A radial-velocity-only
  target may now have no planet: offsets, jitters and the `dvdt` / `d2vdt2`
  trend are fitted, and the summary, tables and RV plots are written. A
  transit or astrometric target still needs a planet.
- **The notch detrender keeps transit depths.** Around every excluded run --
  a dip found by the search (`refine`, the default) or a `transit_mask` built
  from an ephemeris -- the trend was a per-window poly2 extrapolated from clean
  data on one side only, and the old repair bridged each run with a chord
  between two such extrapolated values. On TOI-4939 TESS S103 (window 0.5 d,
  no ephemeris) a false dip just after egress left a 20-min clean stretch
  whose extrapolated trend tilted the chord: a 6.5 ppt transit came out at
  8.7 ppt. Each run of excluded cadences, plus the clean cadences whose window
  is mostly excluded on one side, is now bridged by one σ-clipped poly2 fitted
  to the raw clean flux on both flanks (and inside the run), spanning about
  one window; a run at a segment edge continues the straight line of its
  one flank. Injected 6 ppt transits
  in synthetic data (rotation 0-0.8 %, 1.5 ppt noise): per-transit depth rms
  0.52-0.54 → 0.22-0.28 ppt without an ephemeris, 0.40 → 0.26 ppt with a
  `transit_mask` (white-noise floor 0.20 ppt). Transits injected into real
  TESS sectors of TOI-4939, TOI-4680 and TIC 275647095: with a `transit_mask`
  the depth-error rms fell in 13 of 16 sectors (worst single transit 86 → 16
  ppt, at a segment edge); without one it fell 2-3× for TOI-4939 (window
  0.5 d) and was mixed (±50 %) for the 3 T14 windows on the two strongly
  variable hosts, where chains of false dips remain the limit -- prefer a
  `transit_mask` there. Light curves already detrended with the notch should
  be detrended again.

- **`detrend_savgol` with a `transit_mask` anchors each masked run on averaged
  flanks.** The interpolation across a masked run started and ended at the
  single bracketing flux points, whose noise went straight into the trend
  across the transit (per-transit depth rms 0.68 → 0.30 ppt in the same test).
  Each anchor is now the mean of up to 30 nearest unmasked points.

- **The φ_c epoch is never in a gap between light curves.** The default
  `t_ref_c`, the 1/σ²-weighted mean of the photometric times, can land far
  from any data when light curves span years (TIC 275647095: 53 d from the
  nearest point). There P and φ_c are tied along narrow ridges, and
  `pt_emcee` walkers started from prior draws stalled on 7×–35× aliases of the
  17.06 d period. An epoch more than 1 d from every photometric time it was
  computed from (`PHIC_EPOCH_GAP_TOL`) now moves to the nearest one; an epoch
  already within the data is unchanged, so existing fits are too. The median
  used when no point has a usable error is moved the same way.

- **`fit_binary` with a `secondary` runs.** It sent planet mode `"SB2"`, which
  `run_job` rejects, and put the secondary RVs under a key nothing read. It now
  sends `BINARY_RV` with both components in one RV block tagged by `component`.

- **The RV time series draws the trend.** With `trend_order` 1 or 2 the
  `rv_timeseries` curve was the Keplerians alone around zero, while the
  residuals took the trend out, so on a drifting star the curve missed the data.
  The curve is now the likelihood's mean minus γ: Keplerians plus
  `dvdt·(t − t_ref) + d2vdt2·(t − t_ref)²`, with the likelihood's `t_ref`, from
  one shared trend routine (`rv_trend`). It is labelled "Keplerian + trend"
  when a trend is fitted. `rv_components` draws the trend as its own curve,
  includes it in "total", and subtracts it from the residuals, which it used to
  leave in. The phase-folds already subtracted the trend from the data and are
  unchanged. A whole-model posterior band (`compute_ci_bands` without `planet`)
  includes the trend too.
- **Trend coefficients carry units in every table and figure label.** `dvdt`
  is m/s/day and `d2vdt2` m/s/day^2 (they had no unit); the CCF centre
  trends `ccf_gdot_*` / `ccf_gddot_*` are km/s/day and km/s/day^2, and
  `ccf_gamma_*`, `ccf_K_*` and `ccf_fwhm_*` km/s. The photometric baseline
  coefficients `phot_c*` stay dimensionless: they multiply a normalized time.
- **Every parameter has a unit, the same on every output path.** An audit of
  every name a layout can hold found more that reached the tables, summary JSON
  and figure labels with no unit, or the wrong one:
  - `i_star` (gravity darkening) is sampled in radians and was published as
    raw radians with no unit; it is now converted and labelled deg.
  - `M_pri` is M_sun; `v_sin_i_star`, `beta_p` (ARoME) m/s;
    `tomo_sigma_line_*` and `tomo_ell_v_*` km/s.
  - GP and activity hyperparameters, by the channel the model acts on (m/s for
    RVs, dimensionless for flux and tomography maps): `gp_sigma`,
    `matern_sigma`, `night_sigma`, `harm_amp` in the channel's unit; periods
    and time scales (`gp_period`, `matern_rho`, `harm_period`,
    `gp_act_period`, `gp_act_lambda_e`, `ind_floor_period`,
    `ind_floor_lambda_e`, `ma_beta`, `ar_alpha`) in d; the log-parametrised
    celerite terms as ln(m2/s2*day) (`gp_log_S0`, RV), ln(1/day)
    (`gp_log_omega0`), ln(m2/s2) (`gp_log_amp`, RV), ln(day)
    (`gp_log_timescale`, `gp_log_period`); `Vc`, `Vr`, `C_*`, `jit_base_*`,
    `jit_act_*` m/s and `Cdot_*` m/s*day (indicators are normalised to unit
    RMS by default, so indicator-side amplitudes are dimensionless).
  - A shared photometric group (`jitter_TESS+K2`) was labelled m/s, as if
    it were an RV jitter; instrument slots are now classified by the layout,
    not by the name.
  - Derived rows `lambda_deg`, `lambda_abs_deg`, `i_star_deg`, `psi_deg`
    had no unit (deg), and the SB2 masses `M_A`, `M_B`, `M_A_sini3`,
    `M_B_sini3` none (M_sun).
  The .tex tables and the figure labels now render units from one table
  (`_UNIT_FORMS`), and dimensionless parameters keep the empty unit, now as an
  explicit rule (`sci_unit_known`) rather than a fall-through.

### Added

- **More derived parameters, from what every fit already samples.**
  - The epochs the other time anchors sample: `time = :Tc` now reports `Tp`
    and `Mo_deg`, `:Tp` reports `Tc` and `Mo_deg`, and `:Mo` reports `Tp`
    and `Tc` (as `:phic` already did).
  - `Tsec` (BJD), the secondary conjunction after `Tc`, for transiting
    planets.
  - `g_p` (m/s2), the planet's surface gravity G·M_p/R_p², and `mass_ratio`,
    M_p/M★, where the transit geometry determines them.
  - `p_transit`, the geometric transit probability (R★/a)(1 + e sin ω)/(1 − e²)
    (Winn 2010), for a planet with no transit in the model and a known a/R★.
  - Astrometric planets that sample the mass (`M_sec_driven`, `a_driven`) now
    report `mass_jup`/`mass_earth`, and without a transit their `a_Rs` (hence
    `Teq`, insolation) follows from the model's `a_au` rather than from the
    minimum-mass orbit.
  - SB2 binaries report `omega_deg`, the projected relative semi-major axis
    `a_sini_au` = (K_A + K_B) P √(1 − e²)/2π, and `a_au` with the inclination.
  Fitting and defaults are unchanged; these are derived per posterior draw.

## 0.9.8

### Added

- **`detrend_locor` passes its `transit_mask` to the notch fallbacks.** The
  whole-LC fallback (`P_rot` non-finite or longer than a third of the baseline)
  and the per-segment fallback (fewer than 3 cycles) used to ignore the mask.
  They now call `detrend_notch` with it, so masked cadences are left out of
  every local window fit while the trend is still evaluated at them. The result
  echoes `transit_mask` (`nothing` without a mask), and the `detrend.locor`
  action accepts it as a JSON list. Without a mask every existing field is
  unchanged.

## 0.9.7

### Added

- **`detrend_notch` takes a `transit_mask`.** Same meaning as for
  `detrend_savgol`: masked cadences are left out of every local window fit, the
  trend is still evaluated at them, `flux_detrended = flux ./ trend`
  everywhere, and the returned `transit_mask` echoes the input. The BIC notch
  search runs only on unmasked cadences (not at all at masked ones). The new
  `notch_search=false` skips the search and returns the sigma-clipped local
  poly2 baseline. The `detrend.notch` action accepts `transit_mask`. Without a
  mask the result is unchanged.
- **Time trends on CCF component velocities.** A CCF component can take
  `"trend": 1` (linear) or `2` (quadratic) on its γ, static or tied:
  `γ_j + γ̇_j (t − t_ref) + ½ γ̈_j (t − t_ref)²`, with new parameters
  `ccf_gdot_<tag>_<c>` (km/s/day) and `ccf_gddot_<tag>_<c>` (km/s/day²).
  Default priors are Uniform(±span/baseline) and Uniform(±span/baseline²).
  `t_ref` is the set's `trend_t_ref`, by default the mean epoch BJD. A set with
  fewer than `trend + 2` epochs is refused. The trend is included in
  `ccf_component_velocities` and `ccf_model`, and the new parameters appear in
  chains.nc and the summary like the other `ccf_*` parameters.
- **`shared_fwhm`** (per CCF set): every component shares one width,
  `ccf_fwhm_<tag>`.
- **`pixel_correlation = "neff"`** (per CCF set): each epoch's log-likelihood is
  multiplied by `min(1, N_eff/N_pix)`, with `N_eff` = velocity span /
  resolution element; the element is `resolution_kms`, or else the smallest
  lower bound of the set's FWHM priors. This widens CCF posteriors to honest
  sizes and **changes evidences**. `ccf_epoch_weights` gives the factors.

The defaults (`trend` 0, `shared_fwhm` false, `pixel_correlation`
`"independent"`) give the 0.9.6 model bit for bit, and checkpoints written by
0.9.6 still resume.

## 0.9.6

### Added

- **CCF line components (`data.ccf`).** The CCFs of a spectroscopic blend are
  fitted directly as a sum of Gaussian components, each static (centre γ) or
  tied to a planet's orbit (centre γ + K·[cos(f + ω) + e cos ω], from that
  planet's own P, time anchor, e and ω, K of either sign). Per component:
  γ, K (tied only), FWHM, depth. Per epoch, or shared: continuum, depth scale
  (the reference epoch's is 1, which removes the depth/scale degeneracy), white
  jitter. Optional per-pixel errors; NaN pixels are dropped; velocity grids may
  differ between epochs. It is an ordinary target term: every engine, evidence
  estimator and checkpoint sees it, and it combines with RVs, photometry,
  transit times and astrometry through the shared orbit. Julia: `CCFSet`,
  `CCFComponent`, `ccf_log_likelihood`, `ccf_model`,
  `ccf_component_velocities`, `load_ccf_json`. Job config: `data.ccf`.
  Docs: docs/src/ccf.md. Checked against an independent least-squares analysis
  of NOI-101822's FEROS CCFs (`test/test_ccf_parity_noi101822.jl`).
- `jitter_names` includes the CCF jitters, so a CCF jitter at zero is not
  flagged as railed.

### Notes

- The CCF likelihood treats the pixels of a CCF as independent. CCFs are
  oversampled, so CCF-only credible intervals are lower bounds.
- `ad_backend = :Enzyme` refuses a target with CCFs (it would drop the term);
  ForwardDiff differentiates it.
- Checkpoints written before this release still resume: data without CCFs
  hashes as before.
