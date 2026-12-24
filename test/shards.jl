# Splitting the suite across processes. CI runs NEREUS_TEST_SHARD=i/n for
# i = 1..n in parallel (ci/run_tests.sh); unset, the default, runs everything,
# so `julia --project=. test/runtests.jl` is unchanged.
#
# A unit is a block of the suite that must run in one process, in order: a test
# file; files where a later one uses an earlier one's helpers; or the inline
# testsets of runtests.jl, where "foundation" and "trans-dim likelihood" draw
# from the same `_rng` stream and so stay together. `seconds` is its measured
# cost -- all the assignment needs: for the test files, the `unit time` lines of
# a nine-shard release suite on a 28-CPU x86_64 builder with the bundle build
# running beside it (2026-11-21); the inline units keep older estimates, as
# they print no unit time. A unit missing
# a measurement counts as DEFAULT_SECONDS; a test file missing from this list is
# an error, so a new file cannot be skipped silently.
#
# Units are dealt longest-first to the least-loaded shard (LPT): deterministic,
# so a unit runs in the same shard on every run and every machine.
#
# SLOW_UNITS are full default-settings fits, each minutes on its own and 38% of
# the suite together. NEREUS_TEST_TIER=fast leaves them out (pull requests into
# develop); unset or "full" runs everything (release PRs, manual runs, local).

const DEFAULT_SECONDS = 5

const SLOW_UNITS = ("test_transdim_pt_emcee_defaults.jl", "test_activity_gp_lowrank.jl",
                    "test_obliquity_runjob_samplers_1.jl", "test_obliquity_runjob_samplers_2.jl",
                    "test_obliquity_runjob_samplers_3.jl")

const _FAST_TIER = let t = get(ENV, "NEREUS_TEST_TIER", "full")
    t in ("fast", "full") || error("NEREUS_TEST_TIER must be \"fast\" or \"full\", got \"$t\"")
    t == "fast"
end

"""Whether unit `name` belongs to the tier being run."""
_in_tier(name) = !(_FAST_TIER && name in SLOW_UNITS)

const TEST_UNITS = [
    (name = "test_sky_orbit_mode.jl", seconds = 15, files = ["test_sky_orbit_mode.jl"]),
    (name = "test_noise_state_performance.jl", seconds = 30, files = ["test_noise_state_performance.jl"]),
    (name = "test_noise_state_chart_resume.jl", seconds = 30, files = ["test_noise_state_chart_resume.jl"]),
    (name = "test_noise_state_zero_planets.jl", seconds = 30, files = ["test_noise_state_zero_planets.jl"]),
    (name = "test_noise_state_posterior.jl", seconds = 180, files = ["test_noise_state_posterior.jl"]),
    (name = "test_noise_state_kxn.jl", seconds = 120, files = ["test_noise_state_kxn.jl"]),
    (name = "test_posterior_nuisance_birth.jl", seconds = 180, files = ["test_posterior_nuisance_birth.jl"]),
    (name = "test_transdim_move_log.jl", seconds = 40, files = ["test_transdim_move_log.jl"]),
    (name = "test_transdim_threaded_birth.jl", seconds = 120, files = ["test_transdim_threaded_birth.jl"]),
    (name = "test_informed_reference_context.jl", seconds = 90, files = ["test_informed_reference_context.jl"]),
    (name = "test_posterior_birth_balance.jl", seconds = 190, files = ["test_posterior_birth_balance.jl"]),
    (name = "test_posterior_informed_birth.jl", seconds = 120, files = ["test_posterior_informed_birth.jl"]),
    (name = "test_mardling_aarseth.jl", seconds = 30, files = ["test_mardling_aarseth.jl"]),
    (name = "test_halfcauchy.jl", seconds = 3, files = ["test_halfcauchy.jl"]),
    (name = "inline: foundation + trans-dim state/config/likelihood", seconds = 141, files = String[]),
    (name = "inline: photometry detrending", seconds = 159, files = String[]),
    (name = "inline: polynomial Stein discrepancy", seconds = 2, files = String[]),
    (name = "inline: sample_map physical-space mode", seconds = 49, files = String[]),
    (name = "inline: MoMS sampler", seconds = 1, files = String[]),
    (name = "inline: Daedalus sampler", seconds = 5, files = String[]),
    (name = "astrometry/test_data.jl", seconds = 2, files = ["astrometry/test_data.jl"]),
    (name = "astrometry/test_projection.jl", seconds = 2, files = ["astrometry/test_projection.jl"]),
    (name = "astrometry/test_reflex_kernel.jl", seconds = 3, files = ["astrometry/test_reflex_kernel.jl"]),
    (name = "astrometry/test_angle_convention.jl", seconds = 1, files = ["astrometry/test_angle_convention.jl"]),
    (name = "astrometry/test_likelihood.jl", seconds = 1, files = ["astrometry/test_likelihood.jl"]),
    (name = "astrometry/test_sine_prior.jl", seconds = 1, files = ["astrometry/test_sine_prior.jl"]),
    (name = "astrometry/test_param_modes.jl", seconds = 3, files = ["astrometry/test_param_modes.jl"]),
    (name = "astrometry/test_m_pri.jl", seconds = 1, files = ["astrometry/test_m_pri.jl"]),
    (name = "astrometry/test_obs_prior.jl", seconds = 1, files = ["astrometry/test_obs_prior.jl"]),
    (name = "astrometry/test_astrom_time_base.jl", seconds = 2, files = ["astrometry/test_astrom_time_base.jl"]),
    (name = "test_time_base.jl", seconds = 20, files = ["test_time_base.jl"]),
    (name = "test_joint_prior_mpri_tref.jl", seconds = 10, files = ["test_joint_prior_mpri_tref.jl"]),
    (name = "astrometry/test_ofti.jl", seconds = 3, files = ["astrometry/test_ofti.jl"]),
    (name = "astrometry/test_iad_gost.jl", seconds = 6, files = ["astrometry/test_iad_gost.jl"]),
    (name = "astrometry/test_hip_iad_solution_types.jl", seconds = 8, files = ["astrometry/test_hip_iad_solution_types.jl"]),
    (name = "astrometry/test_iad_multi_instrument.jl", seconds = 5, files = ["astrometry/test_iad_multi_instrument.jl"]),
    (name = "astrometry/test_gost_dr_windows.jl", seconds = 4, files = ["astrometry/test_gost_dr_windows.jl"]),
    # measured standalone (16.8 s, 2026-11-10, arm64), not in a five-shard CI run
    (name = "astrometry/test_hip_epoch_models.jl", seconds = 43, files = ["astrometry/test_hip_epoch_models.jl"]),
    (name = "astrometry/test_iad_marginalised_residuals.jl", seconds = 2, files = ["astrometry/test_iad_marginalised_residuals.jl"]),
    (name = "astrometry/test_iad_jitter.jl", seconds = 29, files = ["astrometry/test_iad_jitter.jl"]),
    # Runtime estimated; includes a small deterministic synthetic MAP fit.
    (name = "astrometry/test_dr4_transit_jitter.jl", seconds = 15, files = ["astrometry/test_dr4_transit_jitter.jl"]),
    (name = "astrometry/test_iad_transit_binning.jl", seconds = 5, files = ["astrometry/test_iad_transit_binning.jl"]),
    (name = "epoch astrometry orbit + trans-dim plot draws (shares a fixture)", seconds = 157, files = ["astrometry/test_epoch_astrometry_orbit.jl", "test_transdim_plot_draws.jl"]),
    (name = "astrometry/test_angle_axis_units.jl", seconds = 104, files = ["astrometry/test_angle_axis_units.jl"]),
    # reflex vs relative sky orbit and its unit. Estimated (2026-12-02).
    (name = "astrometry/test_skyplane_reflex_units.jl", seconds = 40, files = ["astrometry/test_skyplane_reflex_units.jl"]),
    (name = "astrometry/test_companion_light.jl", seconds = 40, files = ["astrometry/test_companion_light.jl"]),
    # Exact mode parity plus a small epoch-only MAP recovery; estimated.
    (name = "astrometry/test_as_only.jl", seconds = 40, files = ["astrometry/test_as_only.jl"]),
    (name = "astrometry/test_hgca_residual_plot.jl", seconds = 52, files = ["astrometry/test_hgca_residual_plot.jl"]),
    (name = "astrometry/test_pm_anomaly_gaia_releases.jl", seconds = 48, files = ["astrometry/test_pm_anomaly_gaia_releases.jl"]),
    (name = "astrometry/test_astrometry_model_plot.jl", seconds = 51, files = ["astrometry/test_astrometry_model_plot.jl"]),
    # RV/sky panels and named-imager legends across all six astrometry plotters.
    (name = "astrometry/test_rv_phasefold_astrom_sky.jl", seconds = 80, files = ["astrometry/test_rv_phasefold_astrom_sky.jl"]),
    (name = "astrometry/test_iad_multi_instrument_e2e.jl", seconds = 22, files = ["astrometry/test_iad_multi_instrument_e2e.jl"]),
    (name = "astrometry/test_gaia_epoch_guards.jl", seconds = 2, files = ["astrometry/test_gaia_epoch_guards.jl"]),
    (name = "astrometry/test_gaia_dr4_archive.jl", seconds = 90, files = ["astrometry/test_gaia_dr4_archive.jl"]),
    (name = "astrometry/test_gaia_dr4_live.jl", seconds = 1, files = ["astrometry/test_gaia_dr4_live.jl"]),
    (name = "astrometry/test_gaia_dr4_release_fixtures.jl", seconds = 5, files = ["astrometry/test_gaia_dr4_release_fixtures.jl"]),
    # The K = 0 single-star astrometric model; one pair of short nested runs. Estimated (2026-12-02).
    (name = "astrometry/test_k0_single_star.jl", seconds = 60, files = ["astrometry/test_k0_single_star.jl"]),
    (name = "Hipparcos frame and reductions", seconds = 10, files = ["astrometry/test_hip_frame_offset.jl", "astrometry/test_hip_reductions.jl"]),
    (name = "test_builder.jl", seconds = 11, files = ["test_builder.jl"]),
    (name = "test_new_samplers.jl", seconds = 150, files = ["test_new_samplers.jl"]),
    (name = "test_runner_dispatch.jl", seconds = 271, files = ["test_runner_dispatch.jl"]),
    (name = "test_init_validation.jl", seconds = 425, files = ["test_init_validation.jl"]),
    (name = "test_rm.jl", seconds = 5, files = ["test_rm.jl"]),
    (name = "test_rm_partial_occultation.jl", seconds = 20, files = ["test_rm_partial_occultation.jl"]),
    (name = "test_rv_offset_priors.jl", seconds = 17, files = ["test_rv_offset_priors.jl"]),
    (name = "test_tomography.jl", seconds = 36, files = ["test_tomography.jl"]),
    (name = "test_tomography_framework.jl", seconds = 1, files = ["test_tomography_framework.jl"]),
    (name = "test_obliquity_framework.jl", seconds = 19, files = ["test_obliquity_framework.jl"]),
    (name = "test_tomo_noise_menu.jl", seconds = 2, files = ["test_tomo_noise_menu.jl"]),
    (name = "test_obliquity_workspace.jl", seconds = 55, files = ["test_obliquity_workspace.jl"]),
    (name = "test_obliquity_joint_framework.jl", seconds = 4, files = ["test_obliquity_joint_framework.jl"]),
    (name = "test_obliquity_target.jl", seconds = 80, files = ["test_obliquity_target.jl"]),
    (name = "test_obliquity_parity.jl", seconds = 9, files = ["test_obliquity_parity.jl"]),
    # Obliquity through run_job: schema, end to end, resume; then every sampler,
    # split three ways (fixtures/obliquity_runjob.jl, RJ_SAMPLER_GROUPS) -- as
    # one file it was 805 s on arm64, the floor under any number of shards.
    (name = "test_obliquity_runjob.jl", seconds = 169, files = ["test_obliquity_runjob.jl"]),
    (name = "test_obliquity_runjob_samplers_1.jl", seconds = 660, files = ["test_obliquity_runjob_samplers_1.jl"]),
    (name = "test_obliquity_runjob_samplers_2.jl", seconds = 470, files = ["test_obliquity_runjob_samplers_2.jl"]),
    (name = "test_obliquity_runjob_samplers_3.jl", seconds = 191, files = ["test_obliquity_runjob_samplers_3.jl"]),
    (name = "test_as_coupling_mask.jl", seconds = 1, files = ["test_as_coupling_mask.jl"]),
    (name = "test_as_coupling_move.jl", seconds = 2, files = ["test_as_coupling_move.jl"]),
    (name = "test_obliquity_joint.jl", seconds = 114, files = ["test_obliquity_joint.jl"]),
    (name = "test_simulate_obliquity.jl", seconds = 15, files = ["test_simulate_obliquity.jl"]),
    (name = "test_gravity_darkening.jl", seconds = 22, files = ["test_gravity_darkening.jl"]),
    (name = "test_gd_workspace_likelihood.jl", seconds = 4, files = ["test_gd_workspace_likelihood.jl"]),
    (name = "test_informed_noise_birth.jl", seconds = 4, files = ["test_informed_noise_birth.jl"]),
    # Direct-reference comparisons on long-baseline RV grids; runtime estimated.
    (name = "test_fast_lomb_scargle.jl", seconds = 15, files = ["test_fast_lomb_scargle.jl"]),
    (name = "test_annealed_noise_birth.jl", seconds = 4, files = ["test_annealed_noise_birth.jl"]),
    (name = "test_solution_ladder.jl", seconds = 3, files = ["test_solution_ladder.jl"]),
    (name = "test_noise_swap_samplers.jl", seconds = 41, files = ["test_noise_swap_samplers.jl"]),
    (name = "test_noise_exclusion_invariant.jl", seconds = 40, files = ["test_noise_exclusion_invariant.jl"]),
    (name = "test_ttv.jl", seconds = 10, files = ["test_ttv.jl"]),
    # Derivatives in e at e = 0 (Kepler's equation, the true anomaly, the likelihood).
    (name = "test_orbit_derivatives.jl", seconds = 26, files = ["test_orbit_derivatives.jl"]),
    (name = "test_ppc.jl", seconds = 17, files = ["test_ppc.jl"]),
    (name = "test_detection_limits.jl", seconds = 86, files = ["test_detection_limits.jl"]),
    # Posterior true-mass quantiles and plot serialization; estimated.
    (name = "test_detection_limits_mass.jl", seconds = 30, files = ["test_detection_limits_mass.jl"]),
    (name = "test_loo.jl", seconds = 12, files = ["test_loo.jl"]),
    (name = "test_model_average.jl", seconds = 120, files = ["test_model_average.jl"]),
    (name = "test_model_stats.jl", seconds = 30, files = ["test_model_stats.jl"]),
    (name = "test_convergence_stop_fit_health.jl", seconds = 15, files = ["test_convergence_stop_fit_health.jl"]),
    (name = "test_transdim_occupancy_stationarity.jl", seconds = 10, files = ["test_transdim_occupancy_stationarity.jl"]),
    (name = "test_discrete_state_health.jl", seconds = 5, files = ["test_discrete_state_health.jl"]),
    (name = "test_fit_health.jl", seconds = 7, files = ["test_fit_health.jl"]),
    (name = "test_fit_health_run.jl", seconds = 5, files = ["test_fit_health_run.jl"]),
    (name = "test_prior_dicts.jl", seconds = 2, files = ["test_prior_dicts.jl"]),
    (name = "test_fit_binary_sb2.jl", seconds = 100, files = ["test_fit_binary_sb2.jl"]),
    (name = "test_relast_channel.jl", seconds = 6, files = ["test_relast_channel.jl"]),
    (name = "test_relast_instruments.jl", seconds = 8, files = ["test_relast_instruments.jl"]),
    (name = "test_hgca_gost_channel.jl", seconds = 8, files = ["test_hgca_gost_channel.jl"]),
    (name = "test_gaia_parallax.jl", seconds = 3, files = ["test_gaia_parallax.jl"]),
    (name = "test_gaia_plx_prior.jl", seconds = 2, files = ["test_gaia_plx_prior.jl"]),
    (name = "test_rv_jitter_default.jl", seconds = 8, files = ["test_rv_jitter_default.jl"]),
    (name = "test_gaia_plx_wiring.jl", seconds = 4, files = ["test_gaia_plx_wiring.jl"]),
    (name = "test_fetch_resume.jl", seconds = 14, files = ["test_fetch_resume.jl"]),
    (name = "test_fit_summary_transdim.jl", seconds = 138, files = ["test_fit_summary_transdim.jl"]),
    # Two short fits (run_job, fit_rv); not yet measured on the CI runner.
    (name = "test_derived_stellar.jl", seconds = 176, files = ["test_derived_stellar.jl"]),
    (name = "test_tsm_esm.jl", seconds = 60, files = ["test_tsm_esm.jl"]),
    (name = "test_fit_transit_keywords.jl", seconds = 3, files = ["test_fit_transit_keywords.jl"]),
    (name = "test_fit_joint_rho_s.jl", seconds = 74, files = ["test_fit_joint_rho_s.jl"]),
    # The two full default-settings fits, split so they run in different
    # shards. The trans-dim one is the single heaviest unit of the suite: LPT
    # gives it shard 1 to itself, and ci/run_tests.sh gives shard 1 more threads.
    (name = "test_pt_emcee_stranded.jl", seconds = 186, files = ["test_pt_emcee_stranded.jl"]),
    (name = "test_pt_emcee_map_init.jl", seconds = 3, files = ["test_pt_emcee_map_init.jl"]),
    (name = "test_pt_emcee_stray_reset.jl", seconds = 3, files = ["test_pt_emcee_stray_reset.jl"]),
    # Fresh subprocesses compile their selected sampler before readiness. Use
    # conservative estimates from focused Linux arm64 runs (2026-12-05).
    (name = "test_signal_checkpoint.jl", seconds = 1800, files = ["test_signal_checkpoint.jl"]),
    (name = "test_signal_lifecycle.jl", seconds = 900, files = ["test_signal_lifecycle.jl"]),
    (name = "test_pt_emcee_resume.jl", seconds = 39, files = ["test_pt_emcee_resume.jl"]),
    (name = "test_pt_bounded_memory.jl", seconds = 60, files = ["test_pt_bounded_memory.jl"]),
    # Draw layout parity and one-cube allocation bound; runtime estimated.
    (name = "test_draws_finalize.jl", seconds = 2, files = ["test_draws_finalize.jl"]),
    (name = "test_period_jump.jl", seconds = 90, files = ["test_period_jump.jl"]),
    # Prior invariance, seeded mode recovery and checkpoint/runner checks; estimated.
    (name = "test_transdim_period_jump.jl", seconds = 180, files = ["test_transdim_period_jump.jl"]),
    (name = "test_burnin_guard.jl", seconds = 20, files = ["test_burnin_guard.jl"]),
    (name = "test_pt_emcee_progress.jl", seconds = 30, files = ["test_pt_emcee_progress.jl"]),
    (name = "test_burnin_hold.jl", seconds = 88, files = ["test_burnin_hold.jl"]),
    # The opt-in extended burn-in in the three samplers and through run_job.
    # Measured locally (arm64, 4 threads), not yet on the CI runner.
    (name = "test_burnin_extend.jl", seconds = 177, files = ["test_burnin_extend.jl"]),
    # The post-hoc burn-in trim: the rule on synthetic levels, the four samplers
    # and run_job. Measured locally (arm64, 4 threads), not yet on the CI runner.
    (name = "test_burnin_trim.jl", seconds = 121, files = ["test_burnin_trim.jl"]),
    (name = "test_pt_resume.jl", seconds = 29, files = ["test_pt_resume.jl"]),
    (name = "test_pt_hmc_resume.jl", seconds = 72, files = ["test_pt_hmc_resume.jl"]),
    (name = "test_pt_whitening_resume.jl", seconds = 10, files = ["test_pt_whitening_resume.jl"]),
    (name = "test_transdim_pt_emcee_resume.jl", seconds = 35, files = ["test_transdim_pt_emcee_resume.jl"]),
    (name = "test_rjmcmc_resume.jl", seconds = 27, files = ["test_rjmcmc_resume.jl"]),
    (name = "test_nuts_resume.jl", seconds = 162, files = ["test_nuts_resume.jl"]),
    # Measured locally (arm64), not yet on the x86_64 CI runner.
    (name = "test_nuts_reversediff.jl", seconds = 103, files = ["test_nuts_reversediff.jl"]),
    (name = "test_ensemble_resume.jl", seconds = 35, files = ["test_ensemble_resume.jl"]),
    (name = "test_ess_resume.jl", seconds = 145, files = ["test_ess_resume.jl"]),
    (name = "test_moms_resume.jl", seconds = 95, files = ["test_moms_resume.jl"]),
    (name = "test_transdim_pt_emcee_defaults.jl", seconds = 666, files = ["test_transdim_pt_emcee_defaults.jl"]),
    # Seeded modest-SNR RV recovery plus mixture/cache checks; runtime estimated.
    (name = "test_transdim_informed_mix.jl", seconds = 180, files = ["test_transdim_informed_mix.jl"]),
    (name = "test_circular.jl", seconds = 69, files = ["test_circular.jl"]),
    (name = "test_node_flip.jl", seconds = 27, files = ["test_node_flip.jl"]),
    (name = "test_circular_wrap.jl", seconds = 60, files = ["test_circular_wrap.jl"]),
    (name = "test_de_move.jl", seconds = 4, files = ["test_de_move.jl"]),
    (name = "test_cyclic_inclination.jl", seconds = 9, files = ["test_cyclic_inclination.jl"]),
    # measured: 49 s, one process, 8 threads (2026-11-11)
    (name = "test_angles_never_rail.jl", seconds = 22, files = ["test_angles_never_rail.jl"]),
    # measured: 2 s, one process, 8 threads (2026-11-11)
    (name = "test_packed_normalisation.jl", seconds = 1, files = ["test_packed_normalisation.jl"]),
    # measured: 63 s, one process, 8 threads (2026-11-11)
    (name = "test_seam_samplers.jl", seconds = 70, files = ["test_seam_samplers.jl"]),
    # measured: 165 s, one process, 4 threads (2026-11-11)
    (name = "test_scouted_starts.jl", seconds = 162, files = ["test_scouted_starts.jl"]),
    (name = "test_evidence_engines.jl", seconds = 191, files = ["test_evidence_engines.jl"]),
    # measured: 31 s, one process, 8 threads (2026-11-11)
    (name = "test_polar_recut.jl", seconds = 13, files = ["test_polar_recut.jl"]),
    # measured: 24 s, one process, 8 threads (2026-11-11)
    (name = "test_within_model_scales.jl", seconds = 5, files = ["test_within_model_scales.jl"]),
    (name = "test_lambda_slide.jl", seconds = 0, files = ["test_lambda_slide.jl"]),
    (name = "test_label_switching.jl", seconds = 4, files = ["test_label_switching.jl"]),
    (name = "test_pt_donor_buffer.jl", seconds = 0, files = ["test_pt_donor_buffer.jl"]),
    (name = "test_transdim_activity_columns.jl", seconds = 22, files = ["test_transdim_activity_columns.jl"]),
    (name = "test_activity_gp.jl", seconds = 43, files = ["test_activity_gp.jl"]),
    (name = "test_activity_gp_lowrank.jl", seconds = 442, files = ["test_activity_gp_lowrank.jl"]),
    (name = "test_indicator_floor_ws.jl", seconds = 4, files = ["test_indicator_floor_ws.jl"]),
    (name = "test_indicator_nan_mask.jl", seconds = 60, files = ["test_indicator_nan_mask.jl"]),
    (name = "test_zero_planet_job.jl", seconds = 30, files = ["test_zero_planet_job.jl"]),
    (name = "test_shared_rv_jitter.jl", seconds = 60, files = ["test_shared_rv_jitter.jl"]),
    (name = "test_noise_kwargs_plain_vectors.jl", seconds = 10, files = ["test_noise_kwargs_plain_vectors.jl"]),
    (name = "test_occupancy_noise_labels.jl", seconds = 10, files = ["test_occupancy_noise_labels.jl"]),
    (name = "test_noise_swap_state.jl", seconds = 300, files = ["test_noise_swap_state.jl"]),
    (name = "test_celerite_ws.jl", seconds = 3, files = ["test_celerite_ws.jl"]),
    (name = "test_celerite_order.jl", seconds = 2, files = ["test_celerite_order.jl"]),
    (name = "test_arma_time_order.jl", seconds = 1, files = ["test_arma_time_order.jl"]),
    (name = "test_phot_noise_routing.jl", seconds = 2, files = ["test_phot_noise_routing.jl"]),
    (name = "test_runjob_json_noise_menu.jl", seconds = 60, files = ["test_runjob_json_noise_menu.jl"]),
    (name = "test_ci_run_tests.jl", seconds = 0, files = ["test_ci_run_tests.jl"]),
    (name = "test_rv_modifier_slots.jl", seconds = 1, files = ["test_rv_modifier_slots.jl"]),
    (name = "test_multiseries_gp.jl", seconds = 8, files = ["test_multiseries_gp.jl"]),
    (name = "test_multiseries_layout.jl", seconds = 7, files = ["test_multiseries_layout.jl"]),
    (name = "test_multiseries_typestab.jl", seconds = 3, files = ["test_multiseries_typestab.jl"]),
    (name = "test_parametric_noise.jl", seconds = 9, files = ["test_parametric_noise.jl"]),
    (name = "test_nightly_closed_form.jl", seconds = 4, files = ["test_nightly_closed_form.jl"]),
    (name = "test_harmonic_factor_index.jl", seconds = 1, files = ["test_harmonic_factor_index.jl"]),
    (name = "test_harmonic_external.jl", seconds = 0, files = ["test_harmonic_external.jl"]),
    (name = "test_phot_gp_timescales.jl", seconds = 0, files = ["test_phot_gp_timescales.jl"]),
    (name = "test_transdim_caches.jl", seconds = 1, files = ["test_transdim_caches.jl"]),
    (name = "test_birth_death_reversibility.jl", seconds = 0, files = ["test_birth_death_reversibility.jl"]),
    (name = "test_derived_angular.jl", seconds = 4, files = ["test_derived_angular.jl"]),
    (name = "test_derived_trend_sep_omegap_mstar.jl", seconds = 12, files = ["test_derived_trend_sep_omegap_mstar.jl"]),
    (name = "test_exact_mass.jl", seconds = 18, files = ["test_exact_mass.jl"]),
    (name = "test_informed_birth_a_driven.jl", seconds = 0, files = ["test_informed_birth_a_driven.jl"]),
    (name = "test_alias_jump.jl", seconds = 0, files = ["test_alias_jump.jl"]),
    (name = "test_transdim_death_counters.jl", seconds = 6, files = ["test_transdim_death_counters.jl"]),
    (name = "test_locor.jl", seconds = 7, files = ["test_locor.jl"]),
    (name = "test_locor_io.jl", seconds = 4, files = ["test_locor_io.jl"]),
    (name = "test_notch_bridge.jl", seconds = 60, files = ["test_notch_bridge.jl"]),
    (name = "test_lightcurve.jl", seconds = 3, files = ["test_lightcurve.jl"]),
    # The transit window and its cache (test/fixtures/transit_gate_target.jl).
    (name = "test_phot_n_super_cache.jl", seconds = 1, files = ["test_phot_n_super_cache.jl"]),
    (name = "test_transit_window_search.jl", seconds = 4, files = ["test_transit_window_search.jl"]),
    (name = "test_transit_window_tight.jl", seconds = 10, files = ["test_transit_window_tight.jl"]),
    (name = "test_transit_window_superset.jl", seconds = 25, files = ["test_transit_window_superset.jl"]),
    (name = "test_transit_occultation.jl", seconds = 28, files = ["test_transit_occultation.jl"]),
    (name = "test_transit_window_contact.jl", seconds = 16, files = ["test_transit_window_contact.jl"]),
    (name = "test_transit_flux.jl", seconds = 7, files = ["test_transit_flux.jl"]),
    # The bridge-sampling evaluator through the workspace likelihoods.
    (name = "test_bridge_workspace.jl", seconds = 11, files = ["test_bridge_workspace.jl"]),
    (name = "test_bridge_threading.jl", seconds = 2, files = ["test_bridge_threading.jl"]),
    # Small offset-only fits; runtime estimate, pending a Julia run.
    (name = "test_bridge_config.jl", seconds = 45, files = ["test_bridge_config.jl"]),
    # The bridge solver and parallel bootstrap against the serial ones they
    # replaced, and the chain's :lp standing in for evaluations.
    (name = "test_bridge_bootstrap.jl", seconds = 19, files = ["test_bridge_bootstrap.jl"]),
    # ESS, R-hat and quantiles on long chains, per parameter on threads.
    (name = "test_postfit_diagnostics.jl", seconds = 5, files = ["test_postfit_diagnostics.jl"]),
    # Prior-only occupancy follows the documented prior on k (1/k!, slab fraction).
    (name = "test_transdim_balance.jl", seconds = 65, files = ["test_transdim_balance.jl"]),
    (name = "test_transdim_lp_consistency.jl", seconds = 150, files = ["test_transdim_lp_consistency.jl"]),
    (name = "test_transdim_balance_moms.jl", seconds = 2, files = ["test_transdim_balance_moms.jl"]),
    (name = "test_transdim_prior_only.jl", seconds = 60, files = ["test_transdim_prior_only.jl"]),
    (name = "test_transdim_likelihood_off.jl", seconds = 300, files = ["test_transdim_likelihood_off.jl"]),
    (name = "test_transdim_offset_shift.jl", seconds = 90, files = ["test_transdim_offset_shift.jl"]),
    (name = "test_ladder_adapt.jl", seconds = 30, files = ["test_ladder_adapt.jl"]),
    (name = "test_ladder_kept_swaps.jl", seconds = 120, files = ["test_ladder_kept_swaps.jl"]),
    (name = "test_rail_window.jl", seconds = 10, files = ["test_rail_window.jl"]),
    (name = "test_plot_fontsizes.jl", seconds = 30, files = ["test_plot_fontsizes.jl"]),
    (name = "test_external_K_q.jl", seconds = 20, files = ["test_external_K_q.jl"]),
    # Planet-count report, one convergence verdict, evidence reliability flag.
    (name = "test_transdim_k_report.jl", seconds = 120, files = ["test_transdim_k_report.jl"]),
    # run_job's and fit_*'s post-fit stage lines and timings.
    (name = "test_postfit_progress.jl", seconds = 103, files = ["test_postfit_progress.jl"]),
    # summary.json provenance block: engine, version, priors.
    (name = "test_summary_provenance.jl", seconds = 27, files = ["test_summary_provenance.jl"]),
    # The transit-phase time anchor (time = :phic) against the Tc one.
    (name = "test_phic_anchor.jl", seconds = 10, files = ["test_phic_anchor.jl"]),
    # Measured mid-transit times (data.transit_times): loader, likelihood, fits.
    (name = "test_transit_times.jl", seconds = 159, files = ["test_transit_times.jl"]),
    (name = "test_density_reparam.jl", seconds = 219, files = ["test_density_reparam.jl"]),
    # The workspace and allocating likelihoods at e up to 0.99999.
    (name = "test_high_e_workspace.jl", seconds = 2, files = ["test_high_e_workspace.jl"]),
    # Evidence estimators that do not temper from the prior, and the Rajpaul
    # kernel gradient check: all three carried assertions but were not run
    # until they were listed.
    (name = "test_bridge_evidence.jl", seconds = 1, files = ["test_bridge_evidence.jl"]),
    (name = "test_bridge_mixture.jl", seconds = 30, files = ["test_bridge_mixture.jl"]),
    (name = "test_recompute_bridge.jl", seconds = 2, files = ["test_recompute_bridge.jl"]),
    (name = "test_reference_path_evidence.jl", seconds = 4, files = ["test_reference_path_evidence.jl"]),
    (name = "test_phot_determinism.jl", seconds = 0, files = ["test_phot_determinism.jl"]),
    (name = "test_phot_supersampling.jl", seconds = 0, files = ["test_phot_supersampling.jl"]),
    (name = "test_sampler_determinism.jl", seconds = 92, files = ["test_sampler_determinism.jl"]),
    (name = "test_bls_informed_phot.jl", seconds = 4, files = ["test_bls_informed_phot.jl"]),
    (name = "test_transit_init.jl", seconds = 30, files = ["test_transit_init.jl"]),
    (name = "test_evidence_curved.jl", seconds = 4, files = ["test_evidence_curved.jl"]),
    (name = "test_evidence_head.jl", seconds = 3, files = ["test_evidence_head.jl"]),
    (name = "test_evidence_gaussian.jl", seconds = 0, files = ["test_evidence_gaussian.jl"]),
    (name = "test_evidence_settling.jl", seconds = 20, files = ["test_evidence_settling.jl"]),
    (name = "test_evidence_settling_samplers.jl", seconds = 60, files = ["test_evidence_settling_samplers.jl"]),
    (name = "test_evidence_headline.jl", seconds = 14, files = ["test_evidence_headline.jl"]),
    (name = "test_mode_laplace.jl", seconds = 8, files = ["test_mode_laplace.jl"]),
    # Streaming equivalence and allocation budget; estimate pending a Julia run.
    (name = "test_laplace_streaming.jl", seconds = 10, files = ["test_laplace_streaming.jl"]),
    (name = "verify_rajpaul_kernel_fd.jl", seconds = 0, files = ["verify_rajpaul_kernel_fd.jl"]),
    (name = "test_plot_corner_thinning.jl", seconds = 5, files = ["test_plot_corner_thinning.jl"]),
    (name = "test_plot_angle_window.jl", seconds = 90, files = ["test_plot_angle_window.jl"]),
    (name = "test_param_axis_labels.jl", seconds = 40, files = ["test_param_axis_labels.jl"]),
    (name = "test_plot_colour.jl", seconds = 10, files = ["test_plot_colour.jl"]),
    (name = "test_plot_corners_split.jl", seconds = 33, files = ["test_plot_corners_split.jl"]),
    (name = "test_font_probe.jl", seconds = 0, files = ["test_font_probe.jl"]),
    (name = "test_rv_fold_ylims.jl", seconds = 14, files = ["test_rv_fold_ylims.jl"]),
    (name = "test_rv_fold_band.jl", seconds = 40, files = ["test_rv_fold_band.jl"]),
    (name = "test_rv_fold_partial_orbit.jl", seconds = 30, files = ["test_rv_fold_partial_orbit.jl"]),
    # Adaptive eccentric RV fold grid; estimate pending a Julia run.
    (name = "test_rv_fold_grid.jl", seconds = 10, files = ["test_rv_fold_grid.jl"]),
    (name = "test_fold_band_epochs.jl", seconds = 10, files = ["test_fold_band_epochs.jl"]),
    (name = "test_plot_band_medians.jl", seconds = 30, files = ["test_plot_band_medians.jl"]),
    (name = "test_periodogram_plot_limits.jl", seconds = 1, files = ["test_periodogram_plot_limits.jl"]),
    (name = "test_rv_timeseries_plot.jl", seconds = 7, files = ["test_rv_timeseries_plot.jl"]),
    (name = "test_rv_model_ylims.jl", seconds = 20, files = ["test_rv_model_ylims.jl"]),
    (name = "test_rv_ylim_exclude.jl", seconds = 20, files = ["test_rv_ylim_exclude.jl"]),
    (name = "test_progress_time_fmt.jl", seconds = 0, files = ["test_progress_time_fmt.jl"]),
    (name = "test_nested_progress.jl", seconds = 35, files = ["test_nested_progress.jl"]),
    (name = "test_ns_proposals.jl", seconds = 22, files = ["test_ns_proposals.jl"]),
    (name = "test_nested_vendored.jl", seconds = 40, files = ["test_nested_vendored.jl"]),
    (name = "test_ppc_residual_acf.jl", seconds = 0, files = ["test_ppc_residual_acf.jl"]),
    (name = "test_hgca_nominal_gaia_window.jl", seconds = 5, files = ["test_hgca_nominal_gaia_window.jl"]),
    (name = "test_min_swap_warning.jl", seconds = 60, files = ["test_min_swap_warning.jl"]),
    (name = "test_pt_whitening_deprecation.jl", seconds = 30, files = ["test_pt_whitening_deprecation.jl"]),
    (name = "test_root_figures_manifest.jl", seconds = 40, files = ["test_root_figures_manifest.jl"]),
    (name = "test_candidate_gate.jl", seconds = 1, files = ["test_candidate_gate.jl"]),
    (name = "test_spectral_window.jl", seconds = 49, files = ["test_spectral_window.jl"]),
    (name = "test_pm_fold_rv_only_slot.jl", seconds = 13, files = ["test_pm_fold_rv_only_slot.jl"]),
    (name = "test_pm_fold_ylims_alpha.jl", seconds = 20, files = ["test_pm_fold_ylims_alpha.jl"]),
    (name = "test_pm_timeseries_transits.jl", seconds = 60, files = ["test_pm_timeseries_transits.jl"]),
    (name = "test_posterior_palette.jl", seconds = 60, files = ["test_posterior_palette.jl"]),
    (name = "test_plot_palette.jl", seconds = 20, files = ["test_plot_palette.jl"]),
    (name = "test_activity_corr_plot.jl", seconds = 25, files = ["test_activity_corr_plot.jl"]),
    (name = "test_activity_phase.jl", seconds = 40, files = ["test_activity_phase.jl"]),
    (name = "test_plot_trace_thinning.jl", seconds = 2, files = ["test_plot_trace_thinning.jl"]),
    (name = "test_histograms.jl", seconds = 10, files = ["test_histograms.jl"]),
    (name = "test_plot_posteriors_thinning.jl", seconds = 3, files = ["test_plot_posteriors_thinning.jl"]),
    # The plotting stage's memory: two `auto` plot sets of 100k and 300k draws,
    # plus 200-walker PNG + PDF traces at 2.1M draws. The original 111 s was
    # measured locally (arm64); allow 30 s for the added trace regression.
    (name = "test_plot_memory.jl", seconds = 141, files = ["test_plot_memory.jl"]),
    (name = "test_plot_precompile_workload.jl", seconds = 26, files = ["test_plot_precompile_workload.jl"]),
    (name = "test_fit_precompile_workload.jl", seconds = 15, files = ["test_fit_precompile_workload.jl"]),
    (name = "test_nonfinite_draws.jl", seconds = 25, files = ["test_nonfinite_draws.jl"]),
    (name = "test_iad_determined.jl", seconds = 5, files = ["test_iad_determined.jl"]),
    (name = "test_plot_labels.jl", seconds = 1, files = ["test_plot_labels.jl"]),
    (name = "test_rv_errorbars.jl", seconds = 30, files = ["test_rv_errorbars.jl"]),
    (name = "test_inst_colors.jl", seconds = 1, files = ["test_inst_colors.jl"]),
    (name = "test_science_table_labels.jl", seconds = 10, files = ["test_science_table_labels.jl"]),
    (name = "test_plot_patterns.jl", seconds = 0, files = ["test_plot_patterns.jl"]),
    (name = "test_ladder_history.jl", seconds = 53, files = ["test_ladder_history.jl"]),
    # Stopping a PT run early without losing its draws: interrupt, stop file,
    # limits, the trans-dim convergence gate, Stopping. Measured locally (arm64,
    # 4 threads), not yet on the CI runner.
    (name = "test_graceful_stop.jl", seconds = 70, files = ["test_graceful_stop.jl"]),
    (name = "test_thread_slots.jl", seconds = 152, files = ["test_thread_slots.jl"]),
    (name = "test_tdpt_speed.jl", seconds = 10, files = ["test_tdpt_speed.jl"]),
    # CCF profiles as Gaussian line components (data.ccf): container, layout,
    # likelihood, recovery, joint fit, resume, evidence; every engine; the
    # NOI-101822 parity (skipped unless NEREUS_NOI101822_CCF_DIR is set).
    # Standalone times, 4 threads, arm64 (2026-11-22), compile included.
    (name = "test_ccf_components.jl", seconds = 900, files = ["test_ccf_components.jl"]),
    (name = "test_ccf_runjob_samplers.jl", seconds = 280, files = ["test_ccf_runjob_samplers.jl"]),
    (name = "test_ccf_parity_noi101822.jl", seconds = 1, files = ["test_ccf_parity_noi101822.jl"]),
    # CCF γ trends, shared_fwhm, pixel_correlation = :neff. Standalone, 4
    # threads, arm64 (2026-11-22), compile included.
    (name = "test_ccf_trend_options.jl", seconds = 930, files = ["test_ccf_trend_options.jl"]),
    # A fit with no planet (trend-only, offset-only): fit_rv and run_job. 4 threads, arm64 (2026-11-23).
    (name = "test_trend_only_fit.jl", seconds = 220, files = ["test_trend_only_fit.jl"]),
    # RV/transit channel options reach the model or throw; one short trend fit. 4 threads, arm64 (2026-11-23).
    (name = "test_fit_channel_options.jl", seconds = 90, files = ["test_fit_channel_options.jl"]),
    (name = "test_typed_api_gaps.jl", seconds = 170, files = ["test_typed_api_gaps.jl"]),
    # Per-instrument photometric trend orders and per-group trend time. Estimated (2026-11-24).
    (name = "test_phot_trend_per_instrument.jl", seconds = 60, files = ["test_phot_trend_per_instrument.jl"]),
    # A phase fold of a trended light curve: model and bands without the trend. Estimated (2026-11-25).
    (name = "test_phot_trend_fold_plot.jl", seconds = 60, files = ["test_phot_trend_fold_plot.jl"]),
]

const _SHARD = let s = get(ENV, "NEREUS_TEST_SHARD", "")
    if isempty(s)
        nothing
    else
        m = match(r"^(\d+)/(\d+)$", s)
        m === nothing && error("NEREUS_TEST_SHARD must look like \"i/n\", got \"$s\"")
        i, n = parse(Int, m[1]), parse(Int, m[2])
        1 <= i <= n || error("NEREUS_TEST_SHARD: shard $i of $n does not exist")
        (i, n)
    end
end

"""Shard (1-based) each unit of the tier runs in, for `n` shards: longest-first to
the least loaded. Units outside the tier get no shard."""
function _assign_shards(n::Int)
    load = zeros(n)
    shard_of = Dict{String, Int}()
    units = [u for u in TEST_UNITS if _in_tier(u.name)]
    order = sortperm([u.seconds for u in units]; rev = true, alg = MergeSort)  # stable
    for j in order
        k = argmin(load)
        shard_of[units[j].name] = k
        load[k] += units[j].seconds
    end
    return shard_of, load
end

const _SHARD_OF = _SHARD === nothing ? nothing : first(_assign_shards(_SHARD[2]))

"""Whether unit `name` runs in this process."""
_in_shard(name) = _in_tier(name) && (_SHARD === nothing || _SHARD_OF[name] == _SHARD[1])

# Every test file must belong to a unit: a file added to test/ and not to this
# list would otherwise never run.
let listed = Set(f for u in TEST_UNITS for f in u.files)
    present = Set(relpath(joinpath(r, f), @__DIR__) for (r, _, fs) in walkdir(@__DIR__)
                  for f in fs if startswith(f, "test_") && endswith(f, ".jl"))
    push!(present, "verify_rajpaul_kernel_fd.jl")
    missing_ = setdiff(filter(f -> !occursin("validation", f), present), listed)
    isempty(missing_) || error("test files not in TEST_UNITS (test/shards.jl), so never " *
                               "run: " * join(sort!(collect(missing_)), ", "))
end

if _SHARD !== nothing
    let (shard_of, load) = _assign_shards(_SHARD[2])
        names_ = sort!([u.name for u in TEST_UNITS if get(shard_of, u.name, 0) == _SHARD[1]])
        tier = _FAST_TIER ? "fast tier, $(length(SLOW_UNITS)) slow units left out" : "full suite"
        @info "test shard $(_SHARD[1])/$(_SHARD[2]) ($tier): $(length(names_)) units, ~$(round(Int, load[_SHARD[1]])) s measured" units = names_
    end
end
