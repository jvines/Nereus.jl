module Nereus

# Contract version for the Python client (astronereus).
#
# A runtime bundle is a COMPILED Nereus, cached under ~/.cache/nereus and
# reused across client upgrades, while `daemon.jl` ships inside the pip
# package. So a `pip install -U astronereus` leaves a stale Julia API behind
# the new client, and the mismatch used to surface as an unreadable Julia
# error deep in a fit -- e.g. `ArgumentError: No value arguments present` from
# `something(::Nothing)` when the 0.3.0 priors-only client called a v0.2.2
# runtime that still wanted `parallax=` / `m_pri=`.
#
# The client pings for this number on every `Session.start()` and refuses to
# proceed on a mismatch, naming the fix. BUMP IT whenever the Python-facing
# surface changes incompatibly: a renamed or removed keyword, a renamed
# engine, a changed payload shape. Do NOT bump for internal refactors,
# performance work, or additive keywords the old client simply never sends.
#
#   1  -- 0.2.x: fit_astrometry took `parallax=` / `m_pri=`
#   2  -- 0.3.0: priors-only (`plx` and `M_pri` live in `priors`);
#                engines `ptemcee`/`transdim_ptemcee` renamed to
#                `pt_emcee`/`transdim_pt_emcee`
#   3  -- 0.4.4: the daemon now forwards EVERY keyword, not just
#                planets/engine/output_dir/priors, and fit_* accepts the whole
#                model surface (plots, external_priors, transdim,
#                parametrization, sharing, ttv_*, ...). A 0.4.4 client against
#                an older runtime would forward `plots=` to a fit_* that has no
#                such keyword and die on a MethodError deep in Julia -- which is
#                the exact failure this constant exists to turn into a sentence.
#   4  -- 0.9.9: the daemon passes fit_rv the whole RV channel (jitter,
#                trend_order, gamma_per_instrument, share, marginalize_gamma),
#                not just its data, which dropped every option. An older
#                fit_rv takes only an instrument map and refuses the channel.
const PY_API_VERSION = 4

include("constants.jl")
include("timebase.jl")     # one time format: full BJD_TDB, conversions on read
include("threading.jl")   # thread-slot helpers: chunk-keyed scratch, _nthread_slots()
include("kepler.jl")
include("orbit.jl")
include("transit.jl")
include("priors.jl")
include("packed_priors.jl")
include("astrometry/data.jl")  # RelAstromData, HGCAData (no deps; needed by Data struct)
include("tomography_data.jl") # TomoNight (needed by Data)
include("transit_times_data.jl") # TransitTimeSet (needed by Data)
include("ccf_data.jl")       # CCFSet, CCFComponent, CCFIndices (needed by Data and the layout)
include("indicator_smooth.jl") # QP-GP smooth + analytic derivative of an activity indicator (ActivityDecorrelation)
include("data.jl")           # Data struct (no deps on model.jl)
include("noise/types.jl")    # abstract types + concrete structs
include("model.jl")          # ParamsConfig, ParamsLayout, Params (needs Data for constructor)
include("noise/param_names.jl")  # noise_param_names (needs InstrumentConfig)
include("default_priors.jl")    # default_priors (needs model.jl + priors.jl + Data)
include("params_constructor.jl") # Params() constructor (needs default_priors + Data)
include("transdim/state.jl")
include("transdim/config.jl")
include("parameters.jl")
include("density.jl")       # photo-eccentric reparametrization: rho_circ / eta slots, map, Jacobian, accessors
include("transdim/proposals.jl")
include("transdim/informed_phot.jl")  # BLS + M-R + K helpers for JointInformedBirth
include("transdim/birth_strategies.jl")
include("noise/activity.jl")  # needs Theta from parameters.jl
include("noise/arma.jl")
include("noise/gp.jl")       # needs Theta; defines gp_log_likelihood
include("noise/activity_gp.jl")  # Rajpaul+ 2015 multivariate-GP kernel + LL
include("noise/multiseries_gp.jl")  # O(N·r²) semiseparable multi-series activity GP (needs sho_coefficients)
include("noise/parametric_noise.jl")  # ErrorScale / NightlyOffset / HarmonicBlock / MaternGP (needs celerite_solve, _gp_suffix)
include("noise/noise_menu.jl")        # default_noise_menu (needs all noise structs)
include("chain_draws.jl")    # _draws: a parameter's draws in one copy
include("derived.jl")        # stability + derived quantities (needs constants, transit, model)
include("stability_mardling_aarseth.jl") # true-mass hierarchical prior + per-draw margins
include("astrometry/projection.jl")  # PlanetOrbits-backed sky projection (needs Theta + parameters.jl)
include("astrometry/companion_light.jl")  # photocentre of a luminous single-lined companion (needs Theta)
include("astrometry/likelihood.jl")  # rel + HGCA log-likelihoods (needs projection + Theta)
include("astrometry/loaders.jl")     # FITS / orvara-format loaders for catalogs
include("astrometry/fetchers.jl")    # ESA bundle + GOST scraper (cached)
include("astrometry/hip1997.jl")     # ESA 1997 correlated-consortia merger
include("astrometry/hip_frame.jl")   # Hipparcos-only proper-motion nuisance
include("astrometry/gaia_parallax.jl")  # runtime Gaia DR3 parallax lookup (by id or name, cached)
include("astrometry/votable.jl")     # dependency-free VOTable reader (TABLEDATA/BINARY/BINARY2)
include("astrometry/gaia_epoch.jl")  # Gaia DR4 epoch-astrometry reader → IADData (needs IADData)
include("astrometry/gaia_archive.jl")  # Gaia DR4 epoch astrometry + epoch RVs via TAP/DataLink, cached (needs gaia_epoch, gaia_parallax)
include("astrometry/solution_ladder.jl")  # exact 5/7/9-param evidences (needs IADData)
include("likelihood.jl")     # calls gp_log_likelihood, check_stability, astrom_log_likelihood
include("transit_likelihood.jl")
include("transit_times_likelihood.jl")  # measured mid-transit times (data.transit_times)
include("ccf_likelihood.jl")  # CCF profiles as Gaussian line components (data.ccf)
include("diagnostics/rank_diag.jl")  # rank-normalised ESS / R-hat, once per parameter per run
include("reporting.jl")
include("science_tables.jl")  # model-conditioned, unit-tagged science tables (needs reporting.jl)
include("transforms.jl")
include("target.jl")
include("transdim/posterior_birth.jl")
include("transdim/posterior_noise.jl")
include("transdim/moves.jl")
include("circular.jl")    # full-circle angles: the 0/2π seam is a chart, moved to the emptiest arc (needs Params + PackedTransforms)
include("builder.jl")     # high-level build_target convenience over Params + Data + NereusTarget
include("loaders_external.jl")   # TESS LC + Vizier RV CSV loaders (data prep happens in Python sidecar; Julia just ingests)
include("progress.jl")          # ProgressBar utility used by every sampler
include("graceful_stop.jl")     # stop file / wall-clock / interrupt: ending a PT run early with its draws
include("checkpoint_signals.jl") # signal flag, scoped handlers and cooperative stops
include("checkpoint.jl")        # sampler checkpoints: write, read, resume (needs Params, Data, priors)
include("juliacall_compat.jl") # _is_under_juliacall + @maybe_threaded — gate every Julia threading construct so production workers don't deadlock under the Python GIL
include("samplers/burnin_check.jl")  # n_burnin against n_steps, up front
include("samplers/initialization.jl") # init dimensions, names and prior support
include("samplers/nuts.jl")
include("samplers/rjmcmc.jl")
include("samplers/scouts.jl")   # scouted starts for the local samplers (rjmcmc, moms, cold NUTS)
include("samplers/moms.jl")     # MoMS sampler — needs rjmcmc helpers
include("samplers/daedalus.jl")  # Daedalus — MoMS-within-nested-sampling
include("samplers/evidence.jl")  # reddemcee-style TI+/SS+/H+ — used by PT
include("samplers/bridge.jl")           # posterior-only evidence (bridge sampling)
include("samplers/bridge_mixture.jl")   # multimodal bridge reference and clustering
include("samplers/reference_path.jl")   # evidence via a path from a fitted reference
include("samplers/pt.jl")
include("samplers/pt_hmc.jl")  # Hamiltonian parallel tempering (fixed-dim, differentiable)
include("samplers/ns_error.jl")       # the error of a nested run's log Z (thread bootstrap + volumes)
# The fork of NestedSamplers.jl, compiled INTO Nereus (see vendor/NestedSamplers/VENDORED.md).
# A dependency package's [sources] entry is only honoured by Pkg 1.13, so on 1.11/1.12 a
# `Pkg.add(url=...)` install resolved the registry NestedSamplers 0.9.0, which lacks the
# fork API (Bounds.fit(rng, ...), MLFriends, HSlice, sample_parallel callback).
include("../vendor/NestedSamplers/src/NestedSamplers.jl")
include("samplers/nested.jl")
include("samplers/de_move.jl")   # differential-evolution move mixed into the ensemble samplers
include("diagnostics/drift.jl")  # collective drift of an ensemble the R-hat cannot see
include("samplers/ensemble.jl")
include("samplers/map.jl")
include("samplers/ess.jl")
include("samplers/ofti.jl")
include("samplers/pathfinder.jl")
include("samplers/node_flip.jl") # astrometric (Ω, ω) → (Ω+π, ω+π) move for the PT ensembles
include("samplers/circular_wrap.jl") # φ → φ + δ (mod 2π) for full-circle angles, across the chart seam
include("samplers/period_jump.jl") # informed starts + periodogram period jumps for the fixed-k PT samplers
include("samplers/transit_init.jl") # transit-informed starts (BLS of the photometry) for pt_emcee / transdim_pt_emcee
include("samplers/lambda_slide.jl") # (Mo, ω) → (Mo+δ, ω−δ) slide along the mean-longitude ridge
include("samplers/ladder_history.jl") # per-step T / swap rate / swap mean distance of a PT ensemble run
include("samplers/burnin_hold.jl") # parameters the PT ensembles hold at a value early in burn-in
include("samplers/ladder_adapt.jl") # adaptive PT ladders (barrier, Vousden)
include("samplers/pt_emcee.jl") # parallel-tempered ensemble (Vousden+ 2016)
include("samplers/burnin_extend.jl") # burn-in that runs on while the cold rung is split (extend_burnin)
include("samplers/burnin_trim.jl") # walkers still settling during the recorded run, and the trim (trim_burnin)
include("transdim/informed_reference.jl")
include("samplers/pt_history_storage.jl") # bounded RAM for exact PT diagnostic histories
include("samplers/transdim_pt_emcee.jl") # trans-dim PT + MoMS variable selection
include("samplers/population_annealing.jl") # sequential-MC tempered sampler (Hukushima & Iba 2003)
include("samplers/nested_ins.jl")            # importance nested sampling (Feroz+ 2013)
include("samplers/nested_dynamic.jl")        # dynamic nested sampling (Higson+ 2019)
include("samplers/smc.jl")                   # SMC sampler interface (Del Moral+ 2006); delegates to sample_pa
include("samplers/pt_whitening.jl")          # NF-coupled PT with diagonal-Gaussian flow (Arbel+ 2021 lite)
include("io.jl")
include("diagnostics/psd.jl")  # Polynomial Stein Discrepancy (needs NereusTarget)
include("diagnostics/ttv_measure.jl")  # per-transit Tc + TTV-C envelope from chains
include("preprocessing/detrend.jl")
include("preprocessing/notch.jl")
include("preprocessing/find_transits.jl")
include("preprocessing/transit_window.jl")  # near-transit masking (native cadence, not binning)
include("preprocessing/rotation_period.jl")
include("preprocessing/locor.jl")  # LOCoR detrender (needs find_segments, find_rotation_period, detrend_notch)
include("preprocessing/lightcurve.jl")  # LightCurve container + clean_lightcurve (needs all detrend_*)
include("plotting/fontsizes.jl")    # per-part font sizes (@fontsizes, with_fontsizes); before every plot file
include("periodogram/periodogram.jl")
include("diagnostics/ppc.jl")  # posterior predictive checks (needs Theta + GLSPgram + rv_predictions)
include("diagnostics/detection_limits.jl")  # Bayesian K_lim(P) from posterior chains
include("diagnostics/loo.jl")               # PSIS-LOO / WAIC via chain replay
include("diagnostics/fit_health.jl")        # assess_fit — post-fit "silent-wrong" guard (needs MCMCChains; MAPResult is duck-typed)
include("diagnostics/label_switching.jl")   # per-component slot-permutation entropy for exchangeable-slot runs (needs MCMCChains)
include("diagnostics/coherence.jl")         # SHO-Q coherence discriminant (candidate-vetting test 4; needs celerite primitives)
include("diagnostics/candidate_gate.jl")    # candidate promotion gate (conjunction of vetoes; needs periodogram + coherence)
include("plotting/theme.jl")
include("plotting/utils.jl")
include("plotting/rv_plots.jl")
include("plotting/pm_plots.jl")
include("plotting/activity_corr_plots.jl")   # RV and RV residuals against the activity indicators
include("plotting/diagnostics.jl")
include("plotting/detrend_plots.jl")
include("plotting/astrom_plots.jl")
include("plotting/astrometry_model_plot.jl")  # orbit vs every mission's binned abscissae; O−C against epoch
include("plotting/ttv_plots.jl")
include("plotting/ppc_plots.jl")
include("plotting/detection_limits_plots.jl")
include("plotting/posterior_plots.jl")
include("plotting/posterior_science_plots.jl")  # raw/parameters/histograms posteriors
include("plotting/transdim_plots.jl")
include("plotting/ladder_plots.jl")   # T / swap rate / SMD against step; E[log L] against β
include("plotting/activity_gp_plots.jl")
include("preprocessing/rotation_period_plots.jl")
include("rm.jl")                   # Rossiter-McLaughlin (Hirano+ 2011 lite)
include("gravity_darkening.jl")    # von Zeipel gravity-darkened transits (Barnes 2009)
include("tomography.jl")           # Doppler tomography: the planet shadow in the line profile
include("obliquity_joint.jl")      # joint shadow + RM-velocity obliquity fit (bespoke sampler)
include("simulate_obliquity.jl")   # forward simulation of tomographic and RM nights
include("obliquity.jl")            # framework-native obliquity fitting (Params/Theta + noise menu)
include("plotting/rm_plots.jl")    # RM in-transit RV anomaly figure
include("ttv.jl")                  # Per-transit free time offsets (TTV-A)
include("ttv_nbody.jl")            # N-body-predicted TTVs via TTVFaster (TTV-C)
include("ttv_nbody_full.jl")       # full ODE backend via NbodyGradient.jl
include("sampler_diagnostics.jl") # per-engine run health, persisted into every summary
include("transdim/k_report.jl")   # planet-count reporting: prior on k, ln B, mixture evidence, occupancy health
include("run_reporting.jl")       # one convergence verdict, evidence reliability, trans-dim block (shared by run_job and fit_*)
include("diagnostics/model_stats.jl")  # ln L_max, k, n, BIC, AIC, χ² per channel, ln Z (run_info.model_stats)
include("engines_registry.jl")   # the ONE sampler registry; api.jl and runner.jl derive from it
include("provenance.jl")           # summary.json provenance: engine, version, priors
include("runner.jl")               # JSON/dict-driven batch entry point
include("runner_obliquity.jl")     # run_job: RM-night and line-profile data blocks, model.obliquity
include("api.jl")                  # split-by-functionality public API (fit_*)
include("features.jl")             # capability registry behind the API
include("model_average.jl")        # BMA and stacking over fits that differ in the noise model

# Public API — everything else lives in submodules or is internal.
export
    # Doppler tomography (src/tomography.jl)
    ccf_profile, tomogram_residuals, shadow_track, tomogram_matched_filter,
    tomogram_null_distribution, tomogram_injection_test, tomogram_pooled,
    tomogram_pulsation_filter, TomoNight, kron_gp_loglike, shadow_map,
    tomogram_logpost, tomogram_bayes, circular_summary, shadow_bayes_factor,
    tomogram_log_likelihood, white_map_loglike,
    # Joint obliquity fit (src/obliquity_joint.jl)
    RMNight, rm_anomaly, joint_obliquity_logpost, joint_obliquity_fit,
    rm_velocity_fit,
    # Forward simulation (src/simulate_obliquity.jl)
    simulate_tomogram, simulate_rm_night,
    # Kepler / orbit
    kepler_solve, kepler_solve!,
    true_anomaly,
    rv_keplerian, rv_keplerian_sum,
    sesinw_to_ew, esinw_to_ew,
    ew_to_sesinw, ew_to_esinw,
    mo_to_tp, tp_to_mo, tc_to_tp, tp_to_tc, phic_to_tc, tc_to_phic,
    anchor_to_tp, anchor_to_tc,
    # Time base (full BJD_TDB)
    to_bjd, require_bjd, is_full_bjd, mjd_to_bjd, hjd_to_bjd, tcb_to_tdb, fits_time_format,
    load_lightcurve_fits, TIME_FORMATS,
    # Transit
    transit_flux, transit_flux_uniform,
    kipping_q_to_u, kipping_u_to_q,
    # Priors
    AbstractPrior, PriorSpec, Fixed, ModJeffreys, HalfCauchy,
    UniformPrior, NormalPrior, LogUniformPrior,
    BetaPrior, ModJeffreysPrior, HalfCauchyPrior, FixedPrior, SinePrior,
    WrappedUniformPrior, is_wrapped,
    WrappedSinePrior, is_cyclic_inclination, fold_inclination,
    bounds, is_fixed, fixed_value, in_support,
    prior_transform, prior_transform!,
    logpdf_sum, prior_to_dict, prior_from_dict,
    # Physical validation
    PHYSICAL_BOUNDS, extract_base_name, physical_bounds, at_physical_floor, rail_window, validate_physical,
    # Model configuration
    ExternalPrior, JointNormalPrior,
    CompanionLight, resolve_companion_light, companion_beta, companion_dG,
    ms_abs_G, light_fraction, photocentre_mass,
    PlanetDataSources, has_rv, has_pm, has_as, has_rm, has_ttv,
    RV_ONLY, PM_ONLY, RVPM, RVAS, AS_ONLY, RVPMAS, RVPM_RM, RVPMAS_RM,
    RVPM_TTV, RVPMAS_TTV, RVPM_RM_TTV, PM_TTV,
    RVPM_TTV_NB, RVPMAS_TTV_NB,
    RVPM_RM_R, RVPMAS_RM_R,
    RVPM_RM_A, RVPMAS_RM_A,
    SB_SOURCE, BINARY, BINARY_RV, has_sb,
    has_ttv_nb, has_rm_r, has_rm_a, has_any_rm,
    DT_SOURCE, PM_DT, has_dt, has_obliquity, ObliquityConfig,
    planet_a_Rs, arome_beta_p, spectroscopic_ld,
    rm_reloaded_signal,
    ParametrizationConfig, InstrumentConfig, SystemicIndices,
    PlanetBlock, RVOnlyBlock, PMOnlyBlock, RVPMBlock,
    RVASBlock, RVPMASBlock, SB2Block, is_sb2,
    planet_K_A, planet_K_B,
    has_K, has_geometry, has_AS,
    ParamsConfig, ParamsLayout, Params,
    n_total, n_unfrozen, n_frozen, param_index,
    n_rv_instruments, n_pm_instruments, n_as_instruments, n_iad_jitters,
    # Runtime theta state
    Theta,
    set_unfrozen!, unfrozen_values, unfrozen_values!,
    get_param, set_param!,
    planet_P, planet_K, planet_e_w, planet_time_anchor, planet_b_rr,
    planet_a, planet_M_sec,
    planet_inc, planet_Omega, astrom_plx, astrom_M_pri,
    system_vsini, system_f_light,
    n_p, set_n_p!, planet_indices, is_noise_model_active,
    rv_gamma, rv_sigma, rv_dvdt, rv_d2vdt2, as_jitter, iad_jitter, dr4_transit_jitter,
    pm_offset, pm_jitter, pm_dilution,
    rho_s,
    log_prior,
    # Data container + likelihood + target
    Data, n_rv, n_phot, has_astrometry, TransitTimeSet, n_transit_times,
    transit_time_set, transit_times_log_likelihood,
    # CCF line components (src/ccf_data.jl, src/ccf_likelihood.jl)
    CCFSet, CCFComponent, ccf_log_likelihood, ccf_model, ccf_param_names,
    load_ccf_json, ccf_component_velocities, ccf_epoch_weights,
    RelAstromData, HGCAData, IADData, GOSTData, G23HData, GaiaDR3Data,
    n_relast, n_iad, n_gost, n_g23h,
    n_iad_inst, n_relast_inst, merge_iad, merge_relast, iad_for_inst,
    clip_transit_outliers, bin_transits, clip_outlier_transits, prepare_iad,
    exclude_transits,
    jyear_to_mjd, mjd_epochs,
    relastrom_log_likelihood, hgca_log_likelihood,
    iad_log_likelihood, gost_log_likelihood, iad_sigma_eff,
    g23h_log_likelihood,
    along_scan_projection, astrom_log_likelihood,
    obs_based_log_prior,
    mass_function, msec_from_K, mass_ratio_from_F, a_from_P,
    planet_geometry, coupled_geometry,
    relastrom_offset, star_reflex_offset, star_reflex_pm,
    gost_window_avg_pm, gost_5param_fit, scan_5param_fit,
    load_hgca_row, load_orvara_rv, load_orvara_relast,
    load_hip_iad, load_gost, load_gaia_dr3,
    fetch_hip_iad, fetch_gost, fetch_gaia_parallax,
    load_tess_lc, load_vizier_rv, export_lightcurve,
    rv_log_likelihood, rv_predictions,
    transit_log_likelihood, phot_predictions,
    sky_separation, rho_s_to_a_Rs,
    build_transform,
    NereusTarget, build_target,
    # Derived parameters
    msini, planet_mass, planet_radius, planet_radius_earth,
    planet_density, planet_density_earth,
    inclination_deg, semimajor_axis_au, semimajor_axis_from_rho,
    stellar_mass_from_density,
    equilibrium_temperature, incident_flux, incident_flux_earth,
    tsm, esm, is_amd_stable, is_gladman_stable, check_stability,
    DerivedParams, compute_derived, compute_derived_system, conditional_gamma,
    # Reporting
    ParamStats,
    summarize_fitted, summarize_derived,
    print_results, save_results,
    compute_model_stats, model_log_likelihood,
    print_transdim_summary, save_transdim_summary,
    print_ess_rhat,
    polynomial_stein_discrepancy, psd_bootstrap_test, print_psd,
    # Noise models
    NoiseModel, MeanModifier, SequentialNoise, CovarianceNoise, AdditiveCovariance,
    ActivityDecorrelation, ActivityJitter, MAModel, ARModel,
    CeleriteSHO, CeleriteRotation, CeleriteRotationFM17, MaternGP,
    ErrorScale, NightlyOffset, HarmonicBlock, StudentT,
    default_noise_menu,
    ActivityGP, ActivityGPCoeffs, IndicatorFloor,
    activity_kernel_blocks, activity_kernel_blocks_fm17,
    activity_kernel_blocks_fm17_celerite,
    activity_gp_covariance, activity_gp_log_likelihood,
    activity_gp_predict, activity_gp_decompose_rv,
    plot_activity_gp_latent, plot_activity_gp_decomposition,
    noise_channel, noise_instruments,
    validate_noise_models,
    # Trans-dimensional
    TransDimState, TransDimConfig, LikelihoodCounter,
    BirthStrategy, PosteriorInformedBirth, transdim_bsm, save_transdim_moves, PriorBirth, InformedBirth, JointInformedBirth, DonorBirth, MoMSBirth,
    spike_slab_log_prior,
    activate_planet!, deactivate_planet!, active_planets,
    n_active_planets, first_inactive_planet,
    activate_noise!, deactivate_noise!, active_noise, is_noise_active,
    activate_as!, deactivate_as!, is_as_active, is_planet_as_active,
    propose_as_birth, propose_as_death,
    propose_planet_birth, propose_planet_death,
    propose_planet_alias_jump,
    propose_noise_birth, propose_noise_death,
    reset_transdim_caches!,
    rjmcmc_accept,
    # Progress display
    ProgressBar,
    # Samplers
    sample_nuts, nuts_diagnostics,
    sample_pt, sample_pt_hmc,
    EvidenceAccumulator, EvidenceReport,
    update_evidence!, evidence_report,
    ti_trapezoidal, ti_plus, ss_plus, hybrid_evidence,
    sample_rjmcmc, sample_moms, sample_daedalus,
    model_probabilities, bayes_factors,
    sample_nested,
    sample_ensemble,
    sample_map, MAPResult,
    sample_ess,
    ofti_sample,
    logdensity_bounded,
    pathfinder_init,
    pathfinder_warmstart_daedalus,
    sample_pt_emcee, PTemceeResult,
    sample_transdim_pt_emcee, TransDimPTemceeResult,
    run_job,
    rm_signal, rm_signal_arome, rm_signal_at_time, planet_sky_position,
    sample_pa, PAResult,
    sample_nested_ins, INSResult,
    sample_nested_dynamic, DynamicNSResult,
    sample_smc,
    sample_pt_whitening, WhiteningPTResult,
    # I/O
    save_chains, load_chains,
    save_lightcurve, load_lightcurve,
    save_detrend_result,
    save_periodogram_set, save_acf_result,
    save_detection_limits,
    # Photometry detrending (preprocessing — optional)
    mask_transits, find_segments,
    detrend_savgol, detrend_gp, detrend_notch, detrend_locor, detrend_rotation,
    LightCurve, clean_lightcurve, trim_lightcurve, sectors,
    sigma_clip_mask, sigma_clip_lightcurve,
    find_transits,
    transit_mask,
    window_to_transits,
    radius_from_depth, chen_kipping_mass, K_estimate,
    find_rotation_period, find_rotation_period_sectors,
    plot_acf, plot_acf_sectors, plot_pacf_sectors,
    # Periodograms
    Periodogram, GLSPgram, BGLSPgram, SBGLSPgram, L1Pgram, PgramPeak, PgramSet,
    GLSSectorSet,
    gls_periodogram, bgls_periodogram, sbgls_periodogram, l1_periodogram_compute,
    find_rv_planets, gls_rotation,
    plot_periodogram, plot_periodograms_stacked, plot_gls_sectors_stacked,
    plot_sbgls_heatmap,
    # Plotting
    nereus_theme, with_fontsizes, FONT_SIZE_KEYS,
    plot_rv_timeseries, plot_rv_phasefold, plot_rv_activity_corr,
    plot_pm_timeseries, plot_pm_phasefold,
    plot_trace, plot_posteriors, plot_histograms, plot_corner, plot_corners,
    plot_ladder_rates, plot_beta_ladder,
    plot_detrending, plot_transit_phasefold, plot_posteriors_lp,
    plot_orbit_skyplane, plot_pm_residuals,
    plot_iad_residuals, plot_epoch_astrometry_orbit, plot_astrometry_model,
    plot_rv_phasefold_astrom_sky,
    plot_relastrom_timeseries, plot_relastrom_residuals,
    plot_g23h_residuals, plot_pm_anomaly,
    plot_ttv_diagram, plot_ttv_diagram_multipanel, plot_transit_overlay,
    plot_ttv_oc,
    plot_transit_overlay_fit,
    plot_rm,
    measure_per_transit_tcs, ttvc_envelope,
    # Posterior predictive checks
    PPCResult, posterior_predictive_check, plot_ppc,
    # Detection limits
    DetectionLimitResult, detection_limits, plot_detection_limits,
    DetectabilityResult, detectability, plot_detectability,
    # PSIS-LOO / WAIC
    LooResult, compute_loo,
    bma_weights, stacking_weights, mixture_indices, loo_refit, kfold_lpd, kfold_folds, write_loo_pointwise,
    load_fit, fit_planet_draws, model_average, ModelAverageResult, plot_model_average,
    # Post-fit health guard
    FitHealthCheck, FitHealthReport, assess_fit,
    # Label-switching (slot-permutation) diagnostic
    SlotSwitchStat, LabelSwitchingReport, label_switching, print_label_switching,
    CoherenceResult, coherence_discriminant,
    CandidateVerdict, vet_candidate

# =====================================================================
# Module init
# =====================================================================
#
# Force OpenBLAS to a single thread at module load. Two reasons:
#
#   1. Under juliacall (every exoautomata worker), PythonCall holds
#      the Python GIL while Julia executes. OpenBLAS spawns its own
#      worker thread pool (default = nproc, often 16+) at first BLAS
#      call. Those workers park on futex between calls and interact
#      with the GIL handshake in pathological ways — NOI-106823 on
#      `pt` with pathfinder init hung for 20+ minutes with 17/19 threads parked on
#      futex inside Pathfinder, even after the IS-resample NaN and
#      Pathfinder `ThreadedEx → SequentialEx` fixes. The remaining
#      worker pool was OpenBLAS.
#
#   2. Outside juliacall, Nereus's Julia-level threading
#      (`Threads.@threads :static` in PT / pt_emcee / OFTI / PA, plus
#      `Threads.@spawn` chain dispatch in RJMCMC / ensemble / NUTS)
#      already saturates the available cores at the per-chain
#      granularity. Nested BLAS threading is pure overhead — Julia
#      and OpenBLAS would compete for the same cores. The Nereus
#      benchmarks (memory project_enzyme_issue) showed BLAS
#      multithreading didn't improve any sampler on our matrix sizes
#      (≤ 100×100 typical).
#
# The set is per-process — every Nereus workload gets the right
# default without the user having to remember.
using LinearAlgebra: BLAS
function __init__()
    BLAS.set_num_threads(1)
end


# Public API surface (api.jl / features.jl)
export transdim_slab_fraction, transdim_k_prior, transdim_k_report, transdim_occupancy_health, transdim_move_counts
export sampler_diagnostics, chain_convergence, ensemble_drift,
       fit_rv, fit_transit, fit_astrometry, fit_rm, fit_tomography,
    fit_ttv, fit_binary, fit_joint, run_engine, Stopping, ENGINES,
    FEATURE_ACTIONS, default_rv_planet, default_astrom_planet

include("plotting/precompile.jl")   # the figures, for a release build (see the file)
include("fit_precompile.jl")        # the fit path, on by default (see the file)

end # module Nereus
