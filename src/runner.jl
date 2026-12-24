# Nereus job runner.
#
# Single entry-point that consumes a config (JSON file path OR an
# in-memory Dict) and runs an end-to-end fit. Used by Dockerised
# batch workers and by Python (juliacall) callers that want to pass
# arrays directly without round-tripping through disk.
#
# Schema spec: Nereus.jl/docs/JOB_CONFIG.md
#
# Two call forms:
#   run_job("/path/to/config.json")   # reads JSON from disk
#   run_job(config::AbstractDict)     # accepts a pre-built dict, arrays inline
#
# Both write `summary.json`, `chains.nc`, and plots into `output_dir`
# AND return the summary dict (so juliacall callers can skip disk).

using JSON3
using DelimitedFiles: readdlm
using Statistics: median, quantile
using Random: MersenneTwister
import Dates

export run_job

# =====================================================================
# Entry points
# =====================================================================

"""
    run_job(config_path::AbstractString) -> Dict
    run_job(cfg::AbstractDict) -> Dict

Run an end-to-end fit from a single job config and return the summary dict.

The one entry point used by the Dockerised batch workers and by Python
(juliacall) callers -- the latter can pass arrays inline through the `Dict`
form and skip disk entirely. Both forms write `summary.json`, `chains.nc`
and the plot set into the config's `output_dir`, *and* return the summary,
so nothing has to be read back to inspect a result.

The config selects the sampler by name through [`ENGINES`](@ref), the
feature operations through [`FEATURE_ACTIONS`](@ref), and carries the data,
priors, noise models and stopping rules for the run.

The full schema is documented in `docs/JOB_CONFIG.md`.

```julia
summary = run_job("configs/hd18599.json")
summary = run_job(Dict("engine" => "pt_emcee", "output_dir" => "out", ...))
```
"""
run_job(config_path::AbstractString) = run_job(JSON3.read(read(config_path,
                                                                String); jsonlines = false))

function run_job(cfg::AbstractDict)
    t0 = time()

    # Tomography is not a sampler job. It has no TOMO source flag and no
    # tomographic likelihood — the estimator is a matched filter over lambda
    # against the predicted shadow track, with significance from a scrambled
    # -frame null. So it cannot go through _build_model/_run_sampler below;
    # it is dispatched here as its own job kind, and _validate_config would
    # reject it for lacking `model`/`priors` it does not need.
    if lowercase(String(_get(cfg, :kind; default = ""))) == "tomography"
        return _run_tomography_job(cfg, t0)
    end

    _validate_config(cfg)
    # An obliquity job's RV-planet diagnostics are off unless asked for.
    _obliquity_cfg(cfg) === nothing || (cfg = _obliquity_output_defaults(cfg))
    out_dir = String(_get(cfg, :output_dir; required = true))
    mkpath(out_dir)
    mkpath(joinpath(out_dir, "models"))

    summary = Dict{String, Any}("status" => "ok",
                                  "config_version" => String(_get(cfg, :version; default = "1.0")),
                                  "chains_path" => "chains.nc")

    try
        seed = Int(_get(cfg, :seed; default = 1))

        # Honour requested thread cap if provided; otherwise inherit env.
        n_thr = _get(cfg, :n_threads; default = nothing)
        n_thr === nothing || @info "Nereus.run_job: n_threads requested = $n_thr " *
                                   "(actual threading honours JULIA_NUM_THREADS)"

        # --- Build data + star + params --------------------------------
        data, inst_names_rv, inst_names_pm, inst_names_as, inst_names_iad,
            iad_outliers, gaia_dr4_prov = _build_data(_get(cfg, :data; default = Dict());
                                       star = _get(cfg, :star; default = nothing),
                                       obliquity = _obliquity_cfg(cfg),
                                       astrometry = _get(cfg, :astrometry; default=Dict()),
                                       pm_planets = _cfg_pm_planets(cfg))
        gaia_dr4_prov === nothing || (summary["gaia_dr4"] = gaia_dr4_prov)
        isempty(iad_outliers) ||
            (summary["iad_outliers"] = _iad_outlier_summary(iad_outliers))
        star       = _build_star(_get(cfg, :star; default = Dict()))
        gaia = _resolve_gaia_plx(cfg, star)
        gaia === nothing || (summary["star"] = Dict{String, Any}(
            "gaia" => _gaia_summary(gaia)))
        params, target, menu = _build_model(cfg, data, star, inst_names_rv,
                                              inst_names_pm, inst_names_as,
                                              inst_names_iad; gaia_plx = gaia)
        # The engines that run the model in ρ★ and (e, ω) whatever its `density`
        # (src/density.jl) return chains in those coordinates; everything
        # written from the chains below reads them with these params.
        if density_active(params) && _job_sampler_name(cfg) in _DENSITY_FREE_ENGINES
            params = without_density_reparam(params, data)
            target = NereusTarget(params, data; unconstrained = false)
        end

        # Validate against the actual loaded model, including frozen slots and
        # data-dependent nuisance parameters, before starting a sampler task.
        _validate_job_init(cfg, target)

        # --- Run sampler (with optional wall-clock watchdog) ----------
        # `timeout_sec` (top-level config) bounds the sampler call so a
        # pathological fit can't tie up a worker forever. Default = no
        # timeout (sampler runs to completion).
        timeout_sec = _get(cfg, :timeout_sec; default = nothing)
        result = _run_sampler_with_timeout(cfg, target, data, seed, timeout_sec; menu = menu)

        # --- Save outputs ----------------------------------------------
        chains = result.chains
        # Re-chart every full-circle angle (Mo, Ω, λ; ω under :ew) before
        # anything reads a draw: seam into the emptiest arc of its posterior,
        # median inside the user's window. Without it a posterior centred on
        # 0 ≡ 2π reached chains.nc, the plots, fit_health and the science tables
        # as two lobes at opposite ends of the window, and every median and
        # quantile of it was garbage. In place, so `result.chains` -- which
        # sampler_diagnostics and LOO read below -- is still this same object.
        # The timeout path throws before this point; there are no chains to fix.
        # The window the engine SAMPLED in is kept for fit_health: a seam the
        # engine could not cross only shows in that chart.
        sampled_windows = circular_windows(params)
        # An engine that wraps full-circle angles around the circle during the
        # recorded run (pt_emcee's `circular_wrap`, src/samplers/circular_wrap.jl)
        # crossed every seam it sampled in, so a pile-up there is not a
        # truncation: those angles are checked in the reporting window, whose
        # seam recenter_circular! put in the emptiest arc of the draws.
        _wraps_circular(cfg) &&
            (sampled_windows = _drop_wrapped_windows(sampled_windows, params))
        chains isa MCMCChains.Chains &&
            recenter_circular!(chains, params; transforms = (target.transform,))
        save_chains(joinpath(out_dir, "chains.nc"), chains, params; data = data)
        if hasproperty(result,:transdim_moves)
            result.transdim_moves isa TransDimMoveLog &&
                save_transdim_moves(joinpath(out_dir,"transdim_moves.csv"),result.transdim_moves)
            if hasproperty(result,:informed_context) && result.informed_context !== nothing
                open(joinpath(out_dir,"informed_context.json"),"w") do io
                    JSON3.write(io,result.informed_context)
                end
            end
        end

        star = _resolve_photometry_star(star, params, data;
            specs=(_get(cfg, :data; default=Dict()),))
        _plots_before = _png_mtimes(joinpath(out_dir, "plots"))
        plot_paths = _make_plots(cfg, chains, params, data, out_dir; result = result)
        summary["plots"] = plot_paths
        # the period mode each RV fold's band is made of (a multimodal period
        # posterior: the line's mode only), for the text to report
        try
            fbm = _fold_mode_summary(chains, params, data)
            isempty(fbm) || (summary["fold_band_mode"] = fbm)
        catch err
            @warn "fold_band_mode not computed" exception = err
        end
        # figures manifest: scan the rendered plots/ tree → logical_name → path,
        # where logical_name is the path relative to plots/ without extension
        # (e.g. "models/RV_phasefold_K1", "transdim/occupancy",
        # "posteriors/raw/raw_K_k1"). Nereus stays S3-agnostic; the exoautomata
        # worker uploads these and rewrites the paths.
        # Only figures THIS job wrote: re-running into an existing out_dir
        # would otherwise report a previous run's leftovers as if they were
        # current. Decided by the pre-plot mtime snapshot, not by a clock
        # comparison -- see `_png_mtimes`.
        figs = Dict{String, Any}()
        pdfs = Dict{String, Any}()
        plots_root = joinpath(out_dir, "plots")
        if isdir(plots_root)
            for (root, _, files) in walkdir(plots_root), f in files
                ispng = endswith(f, ".png"); ispdf = endswith(f, ".pdf")
                (ispng || ispdf) || continue        # save_pdf companions too
                full = joinpath(root, f)
                _is_fresh_png(full, _plots_before) || continue
                key = splitext(relpath(full, plots_root))[1]
                ispng ? (figs[key] = full) : (pdfs[key] = full)
            end
        end
        _warn_unmatched_plot_patterns(plot_paths, figs)

        # Everything from here to summary.json is one `post-fit` progress bar:
        # a line names each stage as it starts, and `stage=done` comes only
        # once summary.json is written. The plot bar reaching 100% says the
        # figures are done, not the job -- after a production fit's last plot
        # the bridge bootstrap alone ran another hour, with nothing printed.
        show_pf = Bool(_get(_get(cfg, :output; default = Dict()), :show_progress;
                            default = true))
        pf = _PostFit(("ppc", "detection_limits", "loo", "fit_health", "diagnostics",
                       "summary", "evidence", "science", "write"); enabled = show_pf,
                      release = _large_chain(chains))

        # --- Posterior predictive checks (default on; fail-soft) -------
        _postfit_stage!(pf, "ppc")
        _run_ppc!(cfg, chains, params, data, out_dir, summary)

        # --- Detection limits (PT samplers only; fail-soft) ------------
        _postfit_stage!(pf, "detection_limits")
        _run_detection_limits!(cfg, chains, params, data, out_dir, summary)

        # --- PSIS-LOO / WAIC (sampler-agnostic; fail-soft) -------------
        _postfit_stage!(pf, "loo")
        _run_loo!(cfg, chains, params, data, result, summary)

        # --- Post-fit health guard (sampler-agnostic; fail-soft) -------
        # Flags silently-wrong posteriors (disjoint modes, railed bounds,
        # corrupt log-post) as a logged warning + summary entry. Never
        # alters the chains or the rest of the output.
        _postfit_stage!(pf, "fit_health")
        _run_fit_health!(cfg, chains, params, summary; sampled_windows,
                         burnin_trim = _burnin_trim_of(result))

        # --- Build summary ---------------------------------------------
        # Run health, per engine — same harvest fit_* gets.
        _postfit_stage!(pf, "diagnostics")
        try
            summary["diagnostics"] = sampler_diagnostics(_job_sampler_name(cfg),
                                                         result, chains)
        catch err
            summary["diagnostics"] = Dict{String,Any}("error" => sprint(showerror, err))
        end
        _postfit_stage!(pf, "summary")
        _populate_summary!(summary, result, params, chains)
        params.config.dr4_transit_jitter &&
            (summary["dr4_transit_jitter"] = _dr4_transit_jitter_summary(params, data; chains, result))
        isempty(data.transit_times) ||
            (summary["transit_times"] = _transit_times_summary(chains, params, data))
        slots = _ttv_slots_summary(cfg, chains, params, data)
        slots === nothing || (summary["ttv_slots"] = slots)
        summary["provenance"] = provenance_block(_job_sampler_name(cfg), params)
        _postfit_stage!(pf, "evidence")
        bridge_t = Dict{String, Any}()
        _augment_evidence!(summary, params, data, chains;
                           show_progress = show_pf, timings = bridge_t,
                           _postfit_rule_kw(_get(_get(cfg, :sampler; default = Dict()),
                                                 :kwargs; default = Dict()), data)...)
        # Trapped-mode signs in the sampler, evidence and PPC blocks.
        _fit_health_run_checks!(summary)
        _postfit_stage!(pf, "science")
        _obliquity_cfg(cfg) === nothing ||
            (summary["obliquity"] = _obliquity_summary(cfg, data, params))
        # Authoritative science contract: conditioned, unit-tagged fitted/derived
        # + model_selection + run_info, and the multi-format tables. There is no
        # unconditioned `params` block (inactive-slot junk in a trans-dim run).
        # The star block, σ's included. This read T_eff off `params.config`,
        # which has no such field, and passed nothing else: T_eq, insolation,
        # TSM and ESM were never computed, and every derived error bar carried
        # the ASSUMED stellar σ's instead of the job's.
        sci = science_summary(out_dir, chains, params, data;
                              n_walkers = _ensemble_n_walkers(cfg, params),
                              result = result, _star_science_kwargs(star)...)
        for (k, v) in sci; k == "status" || (summary[k] = v); end
        if haskey(sci["run_info"], "photometry")
            get!(summary, "star", Dict{String,Any}())["photometry"] = sci["run_info"]["photometry"]
        end
        # The planet-count block, one convergence verdict, evidence reliability.
        _finalize_run_reporting!(summary, chains, params, result; cfg,
                                 engine = _job_sampler_name(cfg),
                                 n_walkers = _ensemble_n_walkers(cfg, params),
                                 data, out_dir)
        summary["figures"] = figs
        isempty(pdfs) || (summary["figures_pdf"] = pdfs)
        _add_root_figures!(summary, out_dir)
        summary["output_dir"] = out_dir     # run_job never reported it

        summary["elapsed_sec"] = time() - t0
        summary["config_path"] = config_path_of(cfg)
        summary["timing"] = _postfit_timing(pf, bridge_t)

        _postfit_stage!(pf, "write")
        _write_summary(out_dir, summary)
        _postfit_done!(pf)
        return summary
    catch err
        @error "Nereus.run_job failed" exception = (err, catch_backtrace())
        summary["status"] = "failed"
        summary["error"]  = sprint(showerror, err)
        summary["traceback"] = sprint(Base.show_backtrace, catch_backtrace())
        summary["elapsed_sec"] = time() - t0
        _write_summary(out_dir, summary)
        rethrow()
    end
end

config_path_of(cfg::AbstractDict) = get(cfg, "config_path",
                                          get(cfg, :config_path, ""))

# =====================================================================
# Helpers — generic config access
# =====================================================================

# JSON3 returns OrderedDict / NamedTuple-ish containers depending on
# parser path. We support any AbstractDict and accept Symbol or String
# keys interchangeably.
function _has(d, k)
    haskey(d, k) || haskey(d, String(k)) || haskey(d, Symbol(k))
end
function _get(d::AbstractDict, k; default = nothing, required::Bool = false)
    v = get(d, k, get(d, String(k), get(d, Symbol(k), missing)))
    if v === missing
        required && error("Missing required config key: $k")
        return default
    end
    v === nothing && required && error("Required config key $k is null")
    return v === nothing ? default : v
end
_to_dict(x::AbstractDict) = x
_to_dict(x) = x  # JSON3.Object behaves dict-like

# The walker ensembles: engine => (its default `n_walkers`, whether it rounds the
# effective count up to even). Their chains hold one trace per walker, on the
# chain axis or interleaved with the walker as the fast index, and the
# convergence gate and the trace plots split them per walker. `pt` and `pt_hmc`
# keep one cold chain; `nuts`, `ess`, `rjmcmc` and `moms` independent sequential
# chains; the nested samplers, `pa`, `smc` and `ofti` independent or resampled
# draws.
const _WALKER_ENSEMBLES = Dict{String, Tuple{Int, Bool}}(
    "pt_emcee"          => (100, true),   # src/samplers/pt_emcee.jl
    "transdim_pt_emcee" => (100, true),   # src/samplers/transdim_pt_emcee.jl
    "pt_whitening"      => (40,  true),   # src/samplers/pt_whitening.jl
    "ensemble"          => (50,  false))  # src/samplers/ensemble.jl

# Coupled populations: the walker ensembles and the annealed populations (`pa`,
# `smc`). Their members are not independent chains, so fit health splits each
# member's own trace instead of comparing members (docs/src/sampler_validation.md).
const _COUPLED_ENGINES = union(Set(keys(_WALKER_ENSEMBLES)), Set(("pa", "smc")))

_is_coupled_population(cfg) = _job_sampler_name(cfg) in _COUPLED_ENGINES

# Whether the job's engine runs the circular wrap (pt_emcee, `circular_wrap` > 0,
# on by default; src/samplers/circular_wrap.jl).
function _wraps_circular(cfg)
    _job_sampler_name(cfg) == "pt_emcee" || return false
    s = _get(cfg, :sampler; default = Dict())
    kw = s isa AbstractDict ? _get(s, :kwargs; default = Dict()) : nothing
    p = kw === nothing ? 0.1 : _get(kw, :circular_wrap; default = 0.1)
    return Float64(p) > 0
end

# `sampled_windows` without the angles the circular wrap acts on.
function _drop_wrapped_windows(windows, params::Params)
    windows === nothing && return nothing
    names = Set(params.layout.unfrozen_names[d] for d in circular_wraps(params))
    return Dict(k => v for (k, v) in windows if !(String(k) in names))
end

# Effective walker count for the active-conditional convergence gate and the
# per-walker trace plots: the sampler's own max(n_walkers, 2·n_dim + 2), rounded
# up to even where the sampler does so. `nothing` for an engine that is not a
# walker ensemble, where a per-walker split does not apply.
function _ensemble_n_walkers(cfg, params)
    spec = get(_WALKER_ENSEMBLES, _job_sampler_name(cfg), nothing)
    spec === nothing && return nothing
    nw_default, even = spec
    s = _get(cfg, :sampler; default = Dict())
    kw = s isa AbstractDict ? _get(s, :kwargs; default = Dict()) : nothing
    nw = kw === nothing ? nw_default : Int(_get(kw, :n_walkers; default = nw_default))
    neff = max(nw, 2 * length(params.layout.unfrozen_names) + 2)
    return even && isodd(neff) ? neff + 1 : neff
end

# =====================================================================
# Schema validation — fail FAST with explicit messages before any heavy
# allocation / data parsing.
# =====================================================================

# Schema-known string sets. Kept inline (no dependency on later constants)
# so the validator can run before the rest of the module is fully built.
const _KNOWN_PLANET_MODES   = ("RV_ONLY", "PM_ONLY", "RVPM", "RVAS", "AS_ONLY",
                                "RVPMAS", "RVPM_RM", "RVPMAS_RM",
                                "RVPM_TTV", "RVPMAS_TTV",
                                "RVPM_RM_TTV", "PM_TTV",
                                "RVPM_TTV_NB", "RVPMAS_TTV_NB",
                                "RVPM_RM_R", "RVPMAS_RM_R",
                                "RVPM_RM_A", "RVPMAS_RM_A",
                                "RVPM_GD", "RVPM_RM_GD", "PM_GD",  # gravity darkening
                                "BINARY", "BINARY_RV",   # SB2 double-lined binary
                                "PM_DT")                 # Doppler shadow, no velocities
const _KNOWN_PARAMETRIZATIONS = (
    mass = ("K_driven", "M_sec_driven", "a_driven"),
    time = ("Tp", "Tc", "Mo", "phic"),
    ew   = ("sesinw", "ew"),
    geom = ("b_rr", "b_r"),
)
const _KNOWN_STABILITY      = ("none", "amd", "gladman", "mardling_aarseth", "ma01")
# Prior `type` names are checked with `is_prior_name`, against PRIOR_ALIASES
# (src/priors.jl): "NormalPrior", "normal", "gaussian", "norm" are one prior.
_unknown_prior_hint() =
    "known: $(prior_names()), or any spelling in Nereus.PRIOR_ALIASES"
# Valid `noise_models[].kind` values. Derived from _NOISE_TYPES (defined
# further down, so this is a function, not a const) because the hand-written
# tuple this replaced had drifted: it omitted ErrorScale, NightlyOffset,
# HarmonicBlock, StudentT and MaternGP, all of which the builder supports, so
# validation rejected configs that would in fact have run.
_known_noise_kinds() = sort!(collect(keys(_NOISE_TYPES)))
# Sampler names run_job accepts. DERIVED from ENGINES so the two cannot
# drift. They had: ENGINES carried 17 names, _KNOWN_SAMPLERS 15 and
# _SAMPLER_FNS 14, so `ofti` was unreachable from fit_*, `ensemble`/`ess`/`map`
# were unreachable from run_job, and `pt_hmc` passed validation but was
# missing from the function map, silently skipping its kwarg check.
#
# `map` is the one deliberate exclusion: it is a point estimator that returns
# a MAPResult with NO chains. run_job summarises a posterior (median plus
# 1/2/3-sigma), and doing that to a single point produces something that looks
# like a posterior and is not. Use fit_* / run_engine for MAP.
const _RUNNER_UNSUPPORTED   = Set(("map",))
const _KNOWN_SAMPLERS       = Tuple(sort!(collect(setdiff(keys(ENGINES), _RUNNER_UNSUPPORTED))))
const _SAMPLERS_REQUIRE_TD  = Set(("transdim_pt_emcee", "rjmcmc", "moms",
                                    "daedalus"))
const _KNOWN_BIRTH_STRATEGIES = ("PriorBirth", "InformedBirth",
                                  "JointInformedBirth", "PosteriorInformedBirth", "DonorBirth",
                                  "MoMSBirth")
# Plot names that no longer exist, with what replaces them: a config asking for
# one fails validation with this message rather than as an unknown name.
const _REMOVED_PLOTS = Dict(
    "rv_astrom_phasefold" => "use rv_phasefold (RV_phasefold_K*), astrometry_model " *
        "(astrometry_model_K*) and rv_phasefold_astrom_sky (rv_phasefold_astrom_sky_K*)")
const _KNOWN_PLOTS          = ("rv_timeseries", "rv_components", "rv_phasefold",
                                "rv_activity_corr",
                                "pm_timeseries", "pm_phasefold",
                                "orbit_skyplane",
                                "iad_residuals", "epoch_astrometry_orbit",
                                "astrometry_model", "rv_phasefold_astrom_sky",
                                "hgca_pm_residuals",
                                "relastrom_timeseries", "relastrom_residuals",
                                "g23h_residuals", "pm_anomaly",
                                "ttv_oc", "transit_overlay", "rm_anomaly",
                                "activity_gp_latent", "activity_gp_decomposition",
                                "corner", "trace", "histograms", "posteriors",
                                "transdim_occupancy", "posteriors_raw",
                                "posteriors_parameters", "posteriors_histograms",
                                "traces_grouped",
                                "ladder_rates", "beta_ladder",
                                "auto")

# Collect all schema errors before throwing; gives the user a single
# message with everything wrong instead of fix-one-rerun-cycle hell.
function _validate_config(cfg::AbstractDict)
    errs = String[]
    try
        _hip_reduction(_get(_get(cfg, :astrometry; default=Dict()), :hip_reduction; default="2007"))
        _validate_hip_frame_spec(_get(_get(cfg,:astrometry;default=Dict()),:hip_frame_offset;default=false))
    catch err
        push!(errs, sprint(showerror, err))
    end
    _has(cfg, :output_dir) || push!(errs, "missing `output_dir`")
    _has(cfg, :sampler)    || push!(errs, "missing `sampler` block")
    _has(cfg, :model)      || push!(errs, "missing `model` block")
    _has(cfg, :data)       || push!(errs, "missing `data` block")

    # ---- data ----
    if _has(cfg, :data)
        data_cfg = _get(cfg, :data)
        has_any = any(_has(data_cfg, k) for k in
            (:rv, :transit_photometry, :iad, :gost, :hgca, :relastrom, :gaia_dr3,
             :gaia_dr4, :rm_nights, :tomography, :transit_times, :ccf))
        has_any || push!(errs,
            "`data` block must contain at least one of " *
            "rv, transit_photometry, iad, gost, hgca, relastrom, gaia_dr3, gaia_dr4, " *
            "rm_nights, tomography, transit_times, ccf")
        _has(data_cfg, :gaia_dr4) && _validate_gaia_dr4!(errs, _get(data_cfg, :gaia_dr4))
        _validate_transit_times!(errs, cfg)
        if (_has(data_cfg, :rm_nights) || _has(data_cfg, :tomography)) &&
           _obliquity_cfg(cfg) === nothing
            push!(errs, "`data.rm_nights` / `data.tomography` are read by an obliquity " *
                        "fit: add a `model.obliquity` block (see docs/src/obliquity.md)")
        end

        if _has(data_cfg, :rv)
            rv = _get(data_cfg, :rv)
            if !_has(rv, :csv) && !_has(rv, :values)
                push!(errs, "`data.rv` requires either `csv` or `values`")
            end
            if _has(rv, :values)
                vals = _get(rv, :values)
                for req in ("bjd", "rv", "rv_err", "instrument")
                    _has(vals, req) || push!(errs,
                        "`data.rv.values.$req` is required")
                end
            end
        end
        if _has(data_cfg, :iad)
            iad = _get(data_cfg, :iad)
            iad_entries = iad isa AbstractVector ? iad : [iad]
            isempty(iad_entries) && push!(errs, "`data.iad` list is empty")
            for (i, e) in enumerate(iad_entries)
                if !_has(e, :hip_id) && !_has(e, :source_id) && !_has(e, :values)
                    push!(errs, "`data.iad`" * (iad isa AbstractVector ? "[$i]" : "") *
                                " requires `hip_id`, `source_id` or `values`")
                end
            end
            names_as = [_iad_block_name(e, i) for (i, e) in enumerate(iad_entries)]
            length(unique(names_as)) == length(names_as) ||
                push!(errs, "`data.iad` entries have duplicate instrument names: " *
                            "$(names_as)")
            for (i, e) in enumerate(iad_entries)
                at = "`data.iad`" * (iad isa AbstractVector ? "[$i]" : "")
                try
                    _iad_jitter_flag(_get(e, :jitter; default = true))
                catch err
                    push!(errs, "$at: " * sprint(showerror, err))
                end
                _iad_block_validate!(errs, e, at)
            end
        end
        if _has(data_cfg, :gost)
            g = _get(data_cfg, :gost)
            ok = _has(g, :values) || (_has(g, :ra_deg) && _has(g, :dec_deg))
            ok || push!(errs,
                "`data.gost` requires either `values` or both `ra_deg` and `dec_deg`")
        end
    end

    # ---- model ----
    if _has(cfg, :model)
        mdl = _get(cfg, :model)
        _get(mdl, :dr4_transit_jitter; default = false) isa Bool ||
            push!(errs, "model.dr4_transit_jitter must be true or false")
        # An obliquity model is one planet by construction; its block states
        # everything else.
        if _has(mdl, :obliquity)
            for k in (:max_kplanet, :planet_modes)
                _has(mdl, k) && push!(errs, "`model.$k` cannot be combined with " *
                    "`model.obliquity`, which sets the (one-planet) model itself")
            end
            _validate_obliquity!(errs, cfg)
        else
            _has(mdl, :max_kplanet) || push!(errs, "missing `model.max_kplanet`")
        end
        if _has(mdl, :planet_modes)
            for m in _get(mdl, :planet_modes)
                String(m) in _KNOWN_PLANET_MODES || push!(errs,
                    "unknown planet_mode `$m` (known: $(join(_KNOWN_PLANET_MODES, ", ")))")
            end
        end
        if _has(mdl, :parametrization)
            par = _get(mdl, :parametrization)
            for (k, allowed) in pairs(_KNOWN_PARAMETRIZATIONS)
                _has(par, k) || continue
                v = String(_get(par, k))
                v in allowed || push!(errs,
                    "unknown parametrization.$k=`$v` (known: $(join(allowed, ", ")))")
            end
        end
        if _has(mdl, :stability)
            v = String(_get(mdl, :stability))
            v in _KNOWN_STABILITY || push!(errs,
                "unknown model.stability=`$v` (known: $(join(_KNOWN_STABILITY, ", ")))")
        end
        if _has(mdl, :trend_order)
            t = _get(mdl, :trend_order)
            (t == 0 || t == 1 || t == 2) || push!(errs,
                "model.trend_order must be 0, 1, or 2; got $t")
        end
        if _has(mdl, :phot_trend_order)
            t = _get(mdl, :phot_trend_order)
            if t isa AbstractDict
                for (k, v) in t
                    (v isa Integer && v in (0, 1, 2)) || push!(errs,
                        "model.phot_trend_order[\"$k\"] must be 0, 1, or 2; got $v")
                end
            else
                (t == 0 || t == 1 || t == 2) || push!(errs,
                    "model.phot_trend_order must be 0, 1, or 2, or a map " *
                    "{instrument: order}; got $t")
            end
        end
        # The free TTV offsets, keyed by planet: {"1": N} and {"1": [epochs]}.
        for (key, what) in ((:ttv_n_transits, "a count"),
                            (:ttv_epochs, "a list of transit numbers"))
            _has(mdl, key) || continue
            v = _get(mdl, key)
            ok = v isa AbstractDict && all(pairs(v)) do (k, x)
                tryparse(Int, string(k)) !== nothing &&
                    (key === :ttv_n_transits ? x isa Real && isinteger(x) :
                     x isa AbstractVector && all(e -> e isa Real && isinteger(e), x))
            end
            ok || push!(errs, "model.$key must map planet indices to $what, e.g. " *
                (key === :ttv_n_transits ? "{\"1\": 30}" : "{\"1\": [0, 17, 412]}") *
                "; got $(repr(v))")
        end
    end

    # ---- priors ----
    if _has(cfg, :priors)
        for (name, spec) in _get(cfg, :priors)
            spec isa PriorSpec && continue     # a prior object (fit_rm / fit_ttv / fit_binary)
            _has(spec, :type) || (push!(errs, "priors[`$name`] missing `type`"); continue)
            ptype = string(_get(spec, :type))
            is_prior_name(ptype) || push!(errs,
                "priors[`$name`].type=`$ptype` unknown ($(_unknown_prior_hint()))")
        end
    end

    # ---- model.external_priors ----
    if _has(cfg, :model) && _has(_get(cfg, :model), :external_priors)
        for (i, e) in enumerate(_get(_get(cfg, :model), :external_priors))
            if !_has(e, :quantity)
                push!(errs, "model.external_priors[$i] missing `quantity`"); continue
            end
            q = String(_get(e, :quantity))
            q in ("ecc", "rho_s", "joint_normal", "K", "q") || push!(errs,
                "model.external_priors[$i].quantity=`$q` unknown " *
                "(known: ecc, rho_s, joint_normal, K, q)")
            if q == "joint_normal"
                miss = [k for k in ("names", "mean", "cov") if !_has(e, Symbol(k))]
                if !isempty(miss)
                    push!(errs, "model.external_priors[$i] (joint_normal) missing " *
                                join(("`$k`" for k in miss), ", "))
                else
                    try
                        _joint_normal_from_cfg(e)
                    catch err
                        err isa Union{ArgumentError, DimensionMismatch, MethodError,
                                      InexactError} || rethrow()
                        push!(errs, "model.external_priors[$i] (joint_normal): " *
                                    sprint(showerror, err))
                    end
                end
                continue
            end
            if !_has(e, :prior)
                push!(errs, "model.external_priors[$i] missing `prior`"); continue
            end
            pr = _get(e, :prior)
            if !_has(pr, :type)
                push!(errs, "model.external_priors[$i].prior missing `type`")
            else
                pt = string(_get(pr, :type))
                is_prior_name(pt) || push!(errs,
                    "model.external_priors[$i].prior.type=`$pt` unknown " *
                    "($(_unknown_prior_hint()))")
            end
        end
    end

    # ---- model.companion_light ----
    if _has(cfg, :model) && _has(_get(cfg, :model), :companion_light) &&
       _has(_get(cfg, :model), :planet_modes)
        mdl_cl = _get(cfg, :model)
        modes_cl = [get(_PLANET_MODES, String(m), nothing)
                    for m in _get(mdl_cl, :planet_modes)]
        if all(!isnothing, modes_cl)
            try
                resolve_companion_light(_get(mdl_cl, :companion_light), modes_cl)
            catch err
                err isa Union{ArgumentError, KeyError, MethodError} || rethrow()
                push!(errs, "model.companion_light: " * sprint(showerror, err))
            end
        end
    end

    # ---- noise_models ----
    if _has(cfg, :noise_models)
        for (i, nm) in enumerate(_get(cfg, :noise_models))
            _has(nm, :kind) || (push!(errs,
                "noise_models[$i] missing `kind`"); continue)
            k = String(_get(nm, :kind))
            k in _known_noise_kinds() || push!(errs,
                "noise_models[$i].kind=`$k` unknown " *
                "(known: $(join(_known_noise_kinds(), ", ")))")
        end
        _noise_labels!(errs, _get(cfg, :noise_models))
    end

    # ---- noise_menu ----
    if _has(cfg, :noise_menu)
        _has(cfg, :noise_models) && !isempty(_get(cfg, :noise_models)) && push!(errs,
            "`noise_menu` and `noise_models` are mutually exclusive (the menu builds the model list)")
        nm = _get(cfg, :noise_menu)
        if _has(nm, :indicators)
            inds = _get(nm, :indicators)
            inds isa AbstractVector || push!(errs,
                "noise_menu.indicators must be an array of channel names")
        end
        if _has(cfg, :transdim) && _get(cfg, :transdim) !== false
            td = _get(cfg, :transdim)
            _has(nm,:init_state) && _has(td,:noise_init_state) && push!(errs,
                "set noise_menu.init_state or transdim.noise_init_state, not both")
            for key in (:state_posterior, :state_posterior_weight)
                tdkey=Symbol("noise_",key)
                _has(nm,key) && _has(td,tdkey) && push!(errs,
                    "set noise_menu.$key or transdim.$tdkey, not both")
            end
            (isempty(_get(td, :toggleable; default = [])) &&
             isempty(_get(td, :noise_exclusion_groups; default = []))) || push!(errs,
                "transdim.toggleable/noise_exclusion_groups cannot be set with `noise_menu` (the menu defines both)")
        end
    end

    # ---- sampler ----
    if _has(cfg, :sampler)
        # A block without `name` runs the default by shape, as run_job does
        # (_job_sampler_name): pt_emcee, or transdim_pt_emcee with a transdim
        # block. It was refused here, so fit_rm, fit_ttv and fit_binary, which
        # send such a block when no engine is given, never ran without one.
        name = _job_sampler_name(cfg)
        if name in _RUNNER_UNSUPPORTED
            push!(errs,
                "sampler `$name` is a point estimator, not a posterior " *
                "sampler: it returns no chains, and run_job would report " *
                "median +- 1/2/3-sigma computed from a single point. " *
                "Use fit_* or run_engine for it.")
        else
            name in _KNOWN_SAMPLERS || push!(errs,
                "unknown sampler.name=`$name` (known: $(join(_KNOWN_SAMPLERS, ", ")))")
        end
        # A trans-dim sampler is trans-dim mode on its own (`transdim` is then
        # built from model.max_kplanet); only `"transdim": false` contradicts it.
        if name in _SAMPLERS_REQUIRE_TD && _has(cfg, :transdim) &&
           _get(cfg, :transdim) === false
            push!(errs, "sampler `$name` is trans-dimensional but `transdim` is false")
        end
    end

    # ---- transdim ----
    if _has(cfg, :transdim) && _get(cfg, :transdim) !== false
        td = _get(cfg, :transdim)
        _has(td, :max_kplanet) || push!(errs, "missing `transdim.max_kplanet`")
        if _has(td, :offset_shift) && !(_get(td, :offset_shift) isa Bool)
            push!(errs, "transdim.offset_shift must be a bool")
        end
        if _has(td, :informed_weight) &&
           !_valid_informed_weight(_get(td, :informed_weight))
            push!(errs, "transdim.informed_weight must be a number in [0, 1]")
        end
        if _has(td, :birth_strategies)
            for s in _get(td, :birth_strategies)
                String(s) in _KNOWN_BIRTH_STRATEGIES || push!(errs,
                    "unknown transdim.birth_strategy=`$s` " *
                    "(known: $(join(_KNOWN_BIRTH_STRATEGIES, ", ")))")
            end
        end
        if _has(td, :birth_strategies) && _has(td, :birth_weights)
            ns = length(collect(_get(td, :birth_strategies)))
            nw = length(collect(_get(td, :birth_weights)))
            ns == nw || push!(errs,
                "transdim.birth_strategies length $ns ≠ birth_weights length $nw")
        end
        _has(cfg, :noise_menu) ||
            _validate_noise_refs!(errs, td, _get(cfg, :noise_models; default = nothing))
    end

    # ---- output ----
    if _has(cfg, :output)
        out = _get(cfg, :output)
        if _has(out, :plots)
            for p in _get(out, :plots)
                if String(p) in keys(_REMOVED_PLOTS)
                    push!(errs, "output.plot=`$p` was removed: " * _REMOVED_PLOTS[String(p)])
                    continue
                end
                String(p) in _KNOWN_PLOTS || push!(errs,
                    "unknown output.plot=`$p` (known: $(join(_KNOWN_PLOTS, ", ")))")
            end
        end
        try
            _job_fontsizes(cfg)
        catch err
            err isa ArgumentError || rethrow()
            push!(errs, "output.plot_kwargs: " * err.msg)
        end
    end

    if !isempty(errs)
        msg = "Nereus.run_job config validation failed with " *
              "$(length(errs)) error(s):\n  - " * join(errs, "\n  - ")
        throw(ArgumentError(msg))
    end
    return nothing
end

# `data.transit_times`: a list of per-planet blocks
# (docs/JOB_CONFIG.md). Everything that can be checked from the config alone,
# collected with the rest: the shape, the time system, the array lengths, the
# errors, the planet index and that planet's mode (it must have a transit to
# predict mid-transit times). The epochs against the times are checked when the
# block is parsed (`TransitTimeSet`).
function _validate_transit_times!(errs, cfg)
    data_cfg = _get(cfg, :data)
    _has(data_cfg, :transit_times) || return nothing
    blocks = _get(data_cfg, :transit_times)
    shape = "a list of per-planet blocks {planet, time_system, values: {epoch, tc, " *
            "tc_err, source}, reference_ephemeris}"
    if !(blocks isa AbstractVector)
        push!(errs, "`data.transit_times` must be $shape; got a $(typeof(blocks))")
        return nothing
    end
    isempty(blocks) && (push!(errs, "`data.transit_times` is an empty list; drop it"); return nothing)
    mdl = _get(cfg, :model; default = Dict())
    obliq = _has(mdl, :obliquity)
    max_k = obliq ? 1 : _has(mdl, :max_kplanet) ? Int(_get(mdl, :max_kplanet)) : nothing
    modes = obliq ? nothing :
            _has(mdl, :planet_modes) ? String.(collect(_get(mdl, :planet_modes))) :
            max_k === nothing ? nothing : fill("RV_ONLY", max_k)
    seen = Int[]
    for (i, b) in enumerate(blocks)
        at = "`data.transit_times[$i]`"
        if !(b isa AbstractDict)
            push!(errs, "$at must be an object; `data.transit_times` is $shape")
            continue
        end
        p = _get(b, :planet; default = nothing)
        if p === nothing || !(p isa Real && isinteger(p))
            push!(errs, "$at: `planet` must be the 1-based index of a planet of the " *
                        "model; got $(repr(p))")
        else
            p = Int(p)
            if p < 1 || (max_k !== nothing && p > max_k)
                push!(errs, "$at: planet $p does not exist; the model has " *
                            "$(something(max_k, "?")) planet(s) and `planet` is 1-based")
            elseif modes !== nothing && p <= length(modes) && haskey(_PLANET_MODES, modes[p]) &&
                   !has_pm(_PLANET_MODES[modes[p]])
                push!(errs, "$at (model.planet_modes[$p] = $(modes[p])): " *
                            _tt_mode_error(p, _PLANET_MODES[modes[p]]))
            end
            p in seen && push!(errs, "$at: a second block for planet $p; merge each " *
                                     "planet's transit times into one block")
            push!(seen, p)
        end
        ts = _get(b, :time_system; default = nothing)
        if ts === nothing
            push!(errs, "$at: missing `time_system`; it must be \"BJD_TDB\"")
        elseif String(ts) != "BJD_TDB"
            push!(errs, "$at: time_system \"$ts\" is not accepted, only \"BJD_TDB\" " *
                        "is. Convert the times to BJD_TDB.")
        end
        vals = _get(b, :values; default = nothing)
        if vals === nothing || !(vals isa AbstractDict)
            push!(errs, "$at: missing `values` {epoch, tc, tc_err, source}")
        else
            lens = Pair{String, Int}[]
            for k in ("epoch", "tc", "tc_err", "source", "use")
                if _has(vals, k)
                    v = _get(vals, k)
                    v isa AbstractVector ? push!(lens, k => length(v)) :
                        push!(errs, "$at.values.$k must be an array")
                elseif k in ("epoch", "tc", "tc_err")
                    push!(errs, "$at.values.$k is required")
                end
            end
            length(unique(last.(lens))) <= 1 || push!(errs,
                "$at.values: the arrays have different lengths (" *
                join(("$k = $n" for (k, n) in lens), ", ") * "); give one entry per " *
                "transit in each")
            e = _get(vals, :tc_err; default = nothing)
            if e isa AbstractVector
                bad = findall(x -> !(x isa Real && isfinite(x) && x > 0), collect(e))
                isempty(bad) || push!(errs, "$at.values.tc_err must be finite and > 0; " *
                                            "entries $(bad) (1-based) are not")
            end
        end
        po = _get(b, :photometry_overlap; default = "drop")
        String(po) in ("drop", "keep") || push!(errs,
            "$at: photometry_overlap must be \"drop\" (the default) or \"keep\"; got \"$po\"")
        _get(b, :jitter; default = false) isa Bool || push!(errs,
            "$at: jitter must be true or false")
        ex = _get(b, :exclude_sources; default = String[])
        ex isa AbstractVector || push!(errs,
            "$at: exclude_sources must be a list of source strings")
    end
    return nothing
end

# The planets whose mode has a transit (`:PM`): the ones whose transit the
# photometry models. `nothing` for an obliquity model or without a model block.
function _cfg_pm_planets(cfg)
    mdl = _get(cfg, :model; default = nothing)
    (mdl === nothing || _has(mdl, :obliquity)) && return nothing
    max_k = Int(_get(mdl, :max_kplanet; default = 1))
    modes = String.(collect(_get(mdl, :planet_modes; default = fill("RV_ONLY", max_k))))
    return Set(k for (k, m) in enumerate(modes)
               if haskey(_PLANET_MODES, m) && has_pm(_PLANET_MODES[m]))
end

# =====================================================================
# Data builder
# =====================================================================

function _build_data(data_cfg; obliquity = nothing, pm_planets = nothing, star = nothing,
                     astrometry = Dict())
    # Every time read here goes to full BJD_TDB (src/timebase.jl): a block's
    # `time_format` (mjd, rjd, btjd, bkjd, hjd_utc, hjd_tdb, ...) or `source`
    # (TESS, Kepler, K2) says what it is in; undeclared it must be full BJD.
    # HJD needs the target position, the `star` block's `ra` and `dec` (deg).
    _ra  = star === nothing ? nothing : _get(star, :ra; default = nothing)
    _dec = star === nothing ? nothing : _get(star, :dec; default = nothing)
    conv(t, blk, what) = to_bjd(t, blk isa AbstractDict ? _get(blk, :time_format; default = nothing) : nothing;
                                source = blk isa AbstractDict ? _get(blk, :source; default = nothing) : nothing,
                                ra = _ra, dec = _dec, what = what)
    inst_names_rv = String[]
    inst_names_pm = String[]
    # Relative-astrometry imager names. Only these get `sigma_as_<name>`
    # jitter slots.
    inst_names_as = String[]
    # Intermediate-astrometry instruments carry no sampled parameter of their
    # own (their nuisances are marginalised analytically) -- except a
    # `sigma_iad_<name>` jitter, for the blocks that ask for one with
    # `jitter: true`. One entry per instrument, "" for those without.
    inst_names_iad = String[]
    iad_outliers = Any[]
    isempty(data_cfg) &&
        return Data(), inst_names_rv, inst_names_pm, inst_names_as,
               inst_names_iad, iad_outliers, nothing

    kw = Dict{Symbol, Any}()

    if _has(data_cfg, :rv)
        rv_block = _get(data_cfg, :rv)
        t, v, σ, inst_idx, names, indicators, indicator_errs, comp = _parse_rv_block(rv_block)
        t = conv(t, rv_block, "data.rv")
        kw[:t_rv]     = t
        kw[:rv]       = v
        kw[:rv_err]   = σ
        kw[:rv_inst]  = inst_idx
        comp === nothing || (kw[:rv_comp] = comp)
        indicators === nothing || (kw[:indicators] = indicators)
        indicator_errs === nothing || (kw[:indicator_errs] = indicator_errs)
        inst_names_rv = names
    end

    # Gaia DR4 epoch data, fetched (or read from the cache) here: the epoch RVs
    # join the RV series as their own instrument, the epoch astrometry joins the
    # intermediate astrometry below.
    gaia_dr4 = nothing
    if _has(data_cfg, :gaia_dr4)
        gblock = _get(data_cfg, :gaia_dr4)
        gaia_dr4 = _fetch_gaia_dr4_block(gblock)
        if gaia_dr4.rv !== nothing
            inst_names_rv = _append_rv_series!(kw, inst_names_rv,
                require_bjd(collect(Float64, gaia_dr4.rv.bjd); what = "Gaia DR4 epoch RVs"),
                gaia_dr4.rv.rv, gaia_dr4.rv.rv_err,
                String(_get(gblock, :rv_instrument; default = GAIA_RV_INSTRUMENT)))
        end
    end

    # Photometry: list of per-instrument LCs.
    if _has(data_cfg, :transit_photometry)
        lcs = _get(data_cfg, :transit_photometry)
        if !isempty(lcs)
            t_all, flux_all, err_all, inst_idx, names, exp_times =
                _parse_photometry_blocks(lcs; conv = conv)
            kw[:t_phot]    = t_all
            kw[:flux]      = flux_all
            kw[:flux_err]  = err_all
            kw[:phot_inst] = inst_idx
            kw[:exposure_times] = exp_times
            inst_names_pm = names
        end
    end

    # IAD: one block, or a LIST of blocks for a multi-instrument fit
    # (Hipparcos IAD + Gaia DR4 epoch astrometry). Instruments are numbered
    # by LIST POSITION, not alphabetically as RV/photometry names are: the
    # two missions have different reference epochs and different abscissa
    # conventions, and an order nobody chose is a debugging hazard when
    # reading back the per-instrument zero points.
    #
    # Per block: `jitter` (default true) gives that instrument a
    # `sigma_iad_<name>` along-scan jitter, `jitter: false` opts it out;
    # `clip_outliers: true` (opt-in; or a number of σ) drops the CCD abscissae that disagree with their own field-of-view
    # transit (`clip_transit_outliers`) before anything is fitted.
    parsed = IADData[]
    iad_names = String[]
    if _has(data_cfg, :iad)
        iad_block = _get(data_cfg, :iad)
        blocks = iad_block isa AbstractVector ? iad_block : [iad_block]
        for (i, b) in enumerate(blocks)
            d = _parse_iad_block(b; hip_reduction=_get(astrometry, :hip_reduction; default="2007"))
            name = _iad_block_name(b, i)
            push!(iad_names, name)
            d, reps = _iad_block_prepare(d, b, name)
            append!(iad_outliers, reps)
            jit = _iad_jitter_flag(_get(b, :jitter; default = true))
            append!(inst_names_iad, _hip_iad_names(d,name,jit))
            push!(parsed, d)
        end
    end
    # Gaia DR4 epoch astrometry: one more instrument, after the `iad` blocks.
    if gaia_dr4 !== nothing && gaia_dr4.astrometry !== nothing
        gblock = _get(data_cfg, :gaia_dr4)
        name = String(_get(gblock, :instrument; default = "GaiaDR4_$(gaia_dr4.source_id)"))
        name in iad_names && throw(ArgumentError(
            "`data.gaia_dr4` epoch astrometry is named $(repr(name)), as is a `data.iad` " *
            "block: the same transits would be counted twice. Drop one, or name the " *
            "gaia_dr4 one with `instrument`"))
        d = gaia_dr4.astrometry.iad
        d, reps = _iad_block_prepare(d, gblock, name;
                                     transit_id = gaia_dr4.astrometry.transit_id)
        append!(iad_outliers, reps)
        jit = _iad_jitter_flag(_get(gblock, :jitter; default = true))
        append!(inst_names_iad, fill(jit ? name : "", n_iad_inst(d)))
        push!(parsed, d)
    end
    if !isempty(parsed)
        kw[:iad] = merge_iad(parsed)
        kw[:hip_frame_offset] = _get(astrometry, :hip_frame_offset; default=false)
        if star !== nothing
            kw[:ra_deg] = _get(star,:ra_deg;default=_get(star,:ra))
            kw[:dec_deg] = _get(star,:dec_deg;default=_get(star,:dec))
        end
        any(!isempty, inst_names_iad) || empty!(inst_names_iad)
    end

    # GOST: ra/dec auto-fetch or inline values
    if _has(data_cfg, :gost)
        gost_block = _get(data_cfg, :gost)
        kw[:gost] = _parse_gost_block(gost_block)
    end

    if _has(data_cfg, :hgca)
        kw[:hgca] = _parse_hgca_block(_get(data_cfg, :hgca))
    end
    # The Hipparcos scans the HGCA Hipparcos epoch is fitted through: the IAD's
    # own when there is Hipparcos IAD, else fetched by the row's hip_id unless
    # `data.hip_scans` says otherwise (`_hip_scans_for`).
    hs = _hip_scans_for(_get(data_cfg, :hip_scans; default = nothing),
                        get(kw, :iad, nothing), get(kw, :hgca, nothing), nothing)
    hs === nothing || (kw[:hip_scans] = hs)
    if _has(data_cfg, :relastrom)
        ra_block = _get(data_cfg, :relastrom)
        if ra_block isa AbstractVector
            kw[:relastrom] = merge_relast([_parse_relastrom_block(b) for b in ra_block])
            inst_names_as = [String(_get(b, :instrument; default = "AS$i"))
                             for (i, b) in enumerate(ra_block)]
        else
            kw[:relastrom] = _parse_relastrom_block(ra_block)
            _has(ra_block, :instrument) &&
                (inst_names_as = [String(_get(ra_block, :instrument))])
        end
    end
    if _has(data_cfg, :gaia_dr3)
        kw[:gaia_dr3] = _parse_gaia_dr3_block(_get(data_cfg, :gaia_dr3))
    end
    if _has(data_cfg, :transit_times)
        kw[:transit_times] = _parse_transit_times_blocks(_get(data_cfg, :transit_times);
                                 t_phot = get(kw, :t_phot, Float64[]), pm_planets, conv = conv)
    end
    if _has(data_cfg, :ccf)
        kw[:ccf] = _parse_ccf_blocks(_get(data_cfg, :ccf); conv = conv)
    end
    # Obliquity: RM nights become RV instruments, line-profile stacks become
    # residual maps (see runner_obliquity.jl).
    obliquity === nothing ||
        (inst_names_rv = _add_obliquity_data!(kw, inst_names_rv, data_cfg, obliquity; conv = conv))

    # The epoch the Mo / Tp anchors and the RV trend are measured from. Omitted,
    # `Data` takes the median data time, which moves with the data set; set it
    # to carry phase priors from one data set's posterior to another's. Full
    # BJD_TDB unless the data block declares `time_format`.
    if _has(data_cfg, :t_ref)
        kw[:t_ref] = only(conv([_get(data_cfg, :t_ref)], data_cfg, "data.t_ref"))
    end
    data = Data(; kw...)
    return data, inst_names_rv, inst_names_pm, inst_names_as, inst_names_iad,
           iad_outliers, gaia_dr4 === nothing ? nothing : gaia_dr4.provenance
end

# ---- RV block ---------------------------------------------------------
function _parse_rv_block(block)
    if _has(block, :values)
        return _parse_rv_values(_get(block, :values))
    elseif _has(block, :csv)
        return _parse_rv_csv(block)
    else
        error("rv block requires either `csv` or `values`")
    end
end

# Map a stellar-component tag to 1 (primary A) or 2 (secondary B) for SB2
# double-lined fits. Accepts numeric 1/2 or the strings 1/A/primary/pri and
# 2/B/secondary/sec (case-insensitive). NOTE: the reserved word is
# "component"/"star", NOT "channel" — "channel" already means rv/phot in
# noise_models.
function _rv_component_code(x)
    if x isa Real
        c = round(Int, x)
        c in (1, 2) && return c
        throw(ArgumentError("RV component must be 1 or 2; got $x"))
    end
    s = lowercase(strip(String(x)))
    s in ("1", "a", "primary", "pri") && return 1
    s in ("2", "b", "secondary", "sec") && return 2
    throw(ArgumentError("unrecognized RV component `$x` " *
                        "(use 1/A/primary or 2/B/secondary)"))
end

# One numeric column of an inline `values` block. JSON cannot carry NaN, so a
# missing activity-indicator entry (a night the pipeline did not report it)
# arrives as `null`: with `strict = false` (indicator and indicator-error
# columns) that is NaN, which the likelihoods mask per channel. Time, RV and
# RV error columns are strict and name the bad entry.
function _rv_values_col(vals, k; strict::Bool)
    col = _get(vals, k; required = strict)
    col === nothing && return Float64[]
    out = Vector{Float64}(undef, length(col))
    for (i, x) in enumerate(col)
        if x === nothing || x === missing
            strict && error("rv `values` column `$k` entry $i is null. Only activity " *
                            "indicator columns (and their `_err` columns) may hold " *
                            "null, read as a missing value; bjd, rv and rv_err may not.")
            out[i] = NaN
        elseif x isa Real
            out[i] = Float64(x)
        else
            error("rv `values` column `$k` entry $i is not a number: `$x`.")
        end
    end
    return out
end

function _parse_rv_values(vals)
    t   = _rv_values_col(vals, :bjd; strict = true)
    v   = _rv_values_col(vals, :rv; strict = true)
    σ   = _rv_values_col(vals, :rv_err; strict = true)
    inst_str = String.(_get(vals, :instrument; required = true))
    inst_names = sort!(unique(inst_str))
    inst_map   = Dict(name => i for (i, name) in enumerate(inst_names))
    inst_idx   = Int[inst_map[s] for s in inst_str]

    # Any key beyond the reserved RV columns is an activity indicator. A `<name>_err`
    # key carrying a matching `<name>` value is that indicator's 1σ uncertainty
    # (ActivityGP/indicator GPs require it); a lone `<name>_err` is itself a value.
    # `component`/`star` is ALSO reserved → parsed into rv_comp (SB2), not an indicator.
    extra = Dict{String, Vector{Float64}}()
    comp = nothing
    for k in keys(vals)
        ks = String(k)
        ks in ("bjd", "rv", "rv_err", "instrument") && continue
        if ks in ("component", "star")
            comp = Int[_rv_component_code(x) for x in _get(vals, k)]
            continue
        end
        extra[ks] = _rv_values_col(vals, k; strict = false)
    end
    indicators, indicator_errs = _split_indicator_errs(extra)
    return t, v, σ, inst_idx, inst_names, indicators, indicator_errs, comp
end

# Split a flat `name => column` dict into (indicators, indicator_errs) by the
# `<name>_err` naming convention. A `<name>_err` column is an error only when its
# base `<name>` is also present; otherwise it is treated as an indicator value.
function _split_indicator_errs(extra::Dict{String, Vector{Float64}})
    isempty(extra) && return nothing, nothing
    indicators = Dict{String, Vector{Float64}}()
    indicator_errs = Dict{String, Vector{Float64}}()
    for (k, arr) in extra
        if endswith(k, "_err") && haskey(extra, k[1:end-4])
            indicator_errs[k[1:end-4]] = arr
        else
            indicators[k] = arr
        end
    end
    return (isempty(indicators) ? nothing : indicators),
           (isempty(indicator_errs) ? nothing : indicator_errs)
end

function _parse_rv_csv(block)
    path = String(_get(block, :csv; required = true))
    time_col = String(_get(block, :time_col; default = "bjd"))
    rv_col   = String(_get(block, :rv_col;   default = "rv"))
    err_col  = String(_get(block, :err_col;  default = "rv_err"))
    inst_col = String(_get(block, :inst_col; default = "instrument"))
    comp_col = String(_get(block, :comp_col; default = "component"))
    ind_cols = String.(_get(block, :indicator_cols; default = String[]))

    raw, headers = readdlm(path, ',', Any, '\n'; header = true)
    header = vec(headers)
    col(name) = findfirst(==(name), header)

    # Blank / "NaN" / "null" cells are normal in real activity-indicator
    # tables (a night with no BIS, a pipeline that did not report log R'HK).
    # `Float64(x)` on those raised a bare MethodError from deep inside the
    # reader. Indicators tolerate NaN -- Nereus masks non-finite entries per
    # channel -- so parse them to NaN; the core columns (time, rv, error) must
    # not, and say which cell is bad.
    _MISSING = ("", "nan", "NaN", "NA", "na", "null", "NULL", "-")
    function _num(x, name, i; strict::Bool)
        x isa Real && return Float64(x)
        s = strip(string(x))
        if s in _MISSING || (v = tryparse(Float64, s)) === nothing
            strict && error("Column `$name` row $i in $path is not a number: " *
                            "`$(s)`. Time, RV and error columns may not be blank.")
            return NaN
        end
        return v
    end
    function fcol(name; strict::Bool = true)
        idx = col(name)
        idx === nothing && error("Column `$name` not in $path; have $header")
        return Float64[_num(raw[i, idx], name, i; strict = strict)
                       for i in axes(raw, 1)]
    end
    function scol(name)
        idx = col(name)
        idx === nothing && error("Column `$name` not in $path; have $header")
        return String[String(x) for x in raw[:, idx]]
    end

    t = fcol(time_col); v = fcol(rv_col); σ = fcol(err_col)
    inst_str = scol(inst_col)
    inst_names = sort!(unique(inst_str))
    inst_map = Dict(n => i for (i, n) in enumerate(inst_names))
    inst_idx = Int[inst_map[s] for s in inst_str]

    # Indicator values from `indicator_cols`; per-indicator 1σ from a `<col>_err`
    # column when the CSV provides one (required by ActivityGP / indicator GPs).
    indicators = isempty(ind_cols) ? nothing :
                  Dict{String, Vector{Float64}}(c => fcol(c; strict = false)
                                                for c in ind_cols)
    indicator_errs = nothing
    for c in ind_cols
        col("$(c)_err") === nothing && continue
        indicator_errs === nothing && (indicator_errs = Dict{String, Vector{Float64}}())
        indicator_errs[c] = fcol("$(c)_err"; strict = false)
    end
    # Optional SB2 component tag: `component` (or `star`) column → rv_comp.
    comp = nothing
    for cn in (comp_col, "star")
        if col(cn) !== nothing
            comp = Int[_rv_component_code(x) for x in raw[:, col(cn)]]
            break
        end
    end
    return t, v, σ, inst_idx, inst_names, indicators, indicator_errs, comp
end

# ---- Transit times -----------------------------------------------------
# One `TransitTimeSet` per block. A transit time whose transit is in the fitted
# photometry of a planet the photometry models (`pm_planets`) is left out of the
# likelihood (`_drop_photometry_overlap`), so that each transit counts once,
# unless the block says `photometry_overlap: "keep"`. `pm_planets = nothing`
# (the model is not known here) skips that check.
function _parse_transit_times_blocks(blocks; t_phot = Float64[], pm_planets = nothing,
                                     conv = (t, b, w) -> require_bjd(t; what = w))
    sets = TransitTimeSet[]
    blocks isa AbstractVector || throw(ArgumentError(
        "`data.transit_times` must be a list of per-planet blocks (docs/JOB_CONFIG.md)"))
    for b in blocks
        vals = _get(b, :values; required = true)
        p = Int(_get(b, :planet; required = true))
        ref = _get(b, :reference_ephemeris; default = nothing)
        refnt = ref === nothing ? nothing :
            (t0 = only(conv([Float64(_get(ref, :t0; required = true))], b,
                         "data.transit_times (planet $p) reference_ephemeris.t0")),
             period = Float64(_get(ref, :period; required = true)),
             epoch_zero = _get(ref, :epoch_zero; default = 0))
        src = _get(vals, :source; default = nothing)
        use = _get(vals, :use; default = nothing)
        s = TransitTimeSet(; planet = p, name = String(_get(b, :name; default = "")),
                time_system = String(_get(b, :time_system; default = "")),
                epoch = collect(_get(vals, :epoch; required = true)),
                tc = conv(Float64.(collect(_get(vals, :tc; required = true))), b,
                          "data.transit_times (planet $p)"),
                tc_err = Float64.(collect(_get(vals, :tc_err; required = true))),
                source = src === nothing ? nothing : collect(src),
                use = use === nothing ? nothing : Bool.(collect(use)),
                reference = refnt,
                exclude_sources = String.(collect(_get(b, :exclude_sources;
                                                       default = String[]))),
                jitter = Bool(_get(b, :jitter; default = false)))
        keep = String(_get(b, :photometry_overlap; default = "drop")) == "keep"
        if pm_planets !== nothing && p in pm_planets && !keep && !isempty(t_phot)
            s, nd = _drop_photometry_overlap(s, t_phot)
            if nd > 0
                ep = s.epoch[s.excluded .== "photometry_overlap"]
                @warn "data.transit_times: $nd transit time(s) of planet $p (epoch(s) " *
                      "$(join(first(ep, 10), ", "))$(length(ep) > 10 ? ", ..." : "")) " *
                      "fall inside the fitted photometry, which already contains those " *
                      "transits. They are left out of the likelihood so that each transit " *
                      "counts once, and reported in summary.json with excluded = " *
                      "\"photometry_overlap\". If they were measured from other data than " *
                      "this photometry, set `photometry_overlap: \"keep\"` on the block."
            end
        end
        push!(sets, s)
    end
    return sets
end

# ---- CCF line components -------------------------------------------------
# `data.ccf`: one block (or a list of blocks, one per instrument), each a
# `CCFSet` (src/ccf_data.jl). Shape:
#
#   {"tag": "FEROS",
#    "components": [{"name": "A"}, {"name": "B", "planet": 1}],
#    "epochs": [{"bjd": 2459267.59, "file": "27930.json"},          // a CCF dump
#               {"bjd": 2459269.59, "velocities": [...], "ccf": [...],
#                "err": [...], "label": "n2"}],                       // or inline
#    "normalize_edges": 5, "continuum": "per_epoch", "depth_scale": "per_epoch",
#    "ref_epoch": 1, "jitter": "per_epoch",
#    "trend_t_ref": 2459600.0, "shared_fwhm": false,
#    "pixel_correlation": "independent", "resolution_kms": 6.2}
#
# A component may carry `"trend": 0 | 1 | 2` (a polynomial in time on its γ).
# `planet` absent or 0: a static component. An epoch's label defaults to the
# dump's `id`, else its position. `ref_epoch` is a 1-based position or a label.
function _parse_ccf_blocks(blocks; conv = (t, b, w) -> require_bjd(t; what = w))
    list = blocks isa AbstractVector ? blocks : [blocks]
    isempty(list) && throw(ArgumentError("`data.ccf` is an empty list; drop it"))
    return CCFSet[_parse_ccf_block(b, i; conv = conv) for (i, b) in enumerate(list)]
end

function _parse_ccf_block(b, ib::Int; conv = (t, b, w) -> require_bjd(t; what = w))
    at = "`data.ccf`" * (ib > 1 ? "[$ib]" : "")
    tag = String(_get(b, :tag; default = "CCF"))
    comps_cfg = _get(b, :components; default = nothing)
    (comps_cfg isa AbstractVector && !isempty(comps_cfg)) || throw(ArgumentError(
        "$at needs `components`: a non-empty list of {\"name\": ..., \"planet\": k} " *
        "(planet absent or 0 for a static component)"))
    comps = CCFComponent[CCFComponent(String(_get(c, :name; required = true));
                                      planet = Int(_get(c, :planet; default = 0)),
                                      trend = Int(_get(c, :trend; default = 0)))
                         for c in comps_cfg]
    eps = _get(b, :epochs; default = nothing)
    (eps isa AbstractVector && !isempty(eps)) || throw(ArgumentError(
        "$at needs `epochs`: a non-empty list of {\"bjd\", \"file\"} or " *
        "{\"bjd\", \"velocities\", \"ccf\"} objects"))
    t = Float64[]; vs = Vector{Vector{Float64}}(); ys = similar(vs)
    errs = Vector{Vector{Float64}}(); labels = String[]; any_err = false
    for (i, e) in enumerate(eps)
        _has(e, :bjd) || throw(ArgumentError("$at.epochs[$i] has no `bjd`"))
        push!(t, Float64(_get(e, :bjd)))
        id = nothing
        if _has(e, :file)
            id, v, y = load_ccf_json(String(_get(e, :file)))
        elseif _has(e, :velocities) && _has(e, :ccf)
            v = _ccf_float_vec(_get(e, :velocities)); y = _ccf_float_vec(_get(e, :ccf))
        else
            throw(ArgumentError("$at.epochs[$i] needs `file`, or `velocities` and `ccf`"))
        end
        if _has(e, :err)
            push!(errs, _ccf_float_vec(_get(e, :err))); any_err = true
        else
            push!(errs, zeros(length(v)))
        end
        push!(vs, v); push!(ys, y)
        lab = _get(e, :label; default = id === nothing ? i : id)
        push!(labels, string(lab))
    end
    ref = _get(b, :ref_epoch; default = 1)
    ref_i = ref isa Integer ? Int(ref) : findfirst(==(string(ref)), labels)
    ref_i === nothing && throw(ArgumentError(
        "$at: ref_epoch \"$ref\" is not an epoch label ($(join(labels, ", ")))"))
    t = conv(t, b, at)
    return CCFSet(; tag, t, v = vs, ccf = ys, err = any_err ? errs : nothing,
                  labels, components = comps,
                  normalize_edges = Int(_get(b, :normalize_edges; default = 5)),
                  continuum = Symbol(String(_get(b, :continuum; default = "per_epoch"))),
                  depth_scale = Symbol(String(_get(b, :depth_scale; default = "per_epoch"))),
                  ref_epoch = ref_i,
                  jitter = Symbol(String(_get(b, :jitter; default = "per_epoch"))),
                  trend_t_ref = _ccf_opt_real(_get(b, :trend_t_ref; default = nothing)),
                  shared_fwhm = Bool(_get(b, :shared_fwhm; default = false)),
                  pixel_correlation = Symbol(String(_get(b, :pixel_correlation;
                                                         default = "independent"))),
                  resolution_kms = _ccf_opt_real(_get(b, :resolution_kms; default = nothing)))
end

_ccf_opt_real(x) = x === nothing ? nothing : Float64(x)

# ---- Photometry blocks ------------------------------------------------
function _parse_photometry_blocks(lcs; conv = (t, b, w) -> require_bjd(t; what = w))
    t_all = Float64[]; flux_all = Float64[]; err_all = Float64[]
    inst_str_all = String[]
    exp_times    = Float64[]
    for lc in lcs
        if _has(lc, :values)
            vals = _get(lc, :values)
            t = Float64.(_get(vals, :bjd; required = true))
            f = Float64.(_get(vals, :flux; required = true))
            e = Float64.(_get(vals, :flux_err; required = true))
        else
            path = String(_get(lc, :csv; required = true))
            tcol = String(_get(lc, :time_col; default = "bjd"))
            fcol = String(_get(lc, :flux_col; default = "flux"))
            ecol = String(_get(lc, :err_col;  default = "flux_err"))
            raw, headers = readdlm(path, ',', Any, '\n'; header = true)
            header = vec(headers)
            geti(name) = findfirst(==(name), header)
            t = Float64[Float64(x) for x in raw[:, geti(tcol)]]
            f = Float64[Float64(x) for x in raw[:, geti(fcol)]]
            e = Float64[Float64(x) for x in raw[:, geti(ecol)]]
        end
        inst = String(_get(lc, :instrument; default = "TESS"))
        # On full BJD_TDB. A declared `instrument` is also the mission a reduced
        # time may be read for (TESS: BTJD), unless `source` says otherwise.
        blk = lc isa AbstractDict && !_has(lc, :source) && _has(lc, :instrument) ?
              merge(Dict{Any, Any}(lc), Dict{Any, Any}("source" => inst)) : lc
        t = conv(t, blk, "data.transit_photometry '$inst'")
        # exposure_time is in SECONDS (default 120 = TESS 2-min), either one value
        # for the whole light curve or one per cadence. A per-cadence vector is
        # what a light curve stitched from several sectors needs: TESS has flown
        # 1800-, 600-, 200- and 120-s cadences, and integrating every sector over
        # the same exposure smears some transits and under-smears others.
        # Stored per cadence in DAYS to match t_phot.
        ex = _get(lc, :exposure_time; default = 120.0)
        exp_s = ex isa AbstractVector ? Float64.(collect(ex)) : fill(Float64(ex), length(t))
        length(exp_s) == length(t) || throw(ArgumentError(
            "photometry block '$inst': exposure_time has $(length(exp_s)) entries " *
            "for $(length(t)) cadences"))
        append!(t_all, t); append!(flux_all, f); append!(err_all, e)
        for k in 1:length(t); push!(inst_str_all, inst); push!(exp_times, exp_s[k] / 86_400.0); end
    end
    inst_names = sort!(unique(inst_str_all))
    inst_map = Dict(n => i for (i, n) in enumerate(inst_names))
    inst_idx = Int[inst_map[s] for s in inst_str_all]
    return t_all, flux_all, err_all, inst_idx, inst_names, exp_times
end

# ---- IAD / GOST / HGCA / etc -----------------------------------------

# Display name for one intermediate-astrometry source. Derived from the
# source id rather than defaulted to a literal, because the id is already
# in the block and "HIP24205" reads better in a log than "AS1".
function _iad_block_name(block, i::Int)
    _has(block, :instrument) && return String(_get(block, :instrument))
    _has(block, :hip_id)     && return "HIP$(Int(_get(block, :hip_id)))"
    _has(block, :hip)        && return "HIP$(Int(_get(block, :hip)))"    # fit_* spec
    _has(block, :source_id)  && return "GaiaDR4_$(Int(_get(block, :source_id)))"
    return "AS$i"
end

function _parse_iad_block(block; hip_reduction="2007")
    if _has(block, :hip_id)
        hip = Int(_get(block, :hip_id))
        return fetch_hip_iad(hip; reduction=_hip_reduction(hip_reduction), iad_1997_path=_get(block,:iad_1997_path;default=nothing), verbose = false)
    elseif _has(block, :source_id)
        # Gaia DR4 epoch astrometry. Same container, same likelihood — the
        # DR4 per-CCD abscissa model IS the Hipparcos IAD model.
        # Fetched from the archive (cached) unless `path` / NEREUS_GAIA_DR4_XML
        # names a file or `release: "prerelease"` asks for the June 2026 file.
        return _gaia_dr4_reference_iad(_get(block, :source_id);
                                       path = String(_get(block, :path; default = "")),
                                       release = String(_get(block, :release; default = "")))
    elseif _has(block, :values)
        vals = _get(block, :values)
        return IADData(
            t              = Float64.(_get(vals, :t; required = true)),
            abscissa       = Float64.(_get(vals, :abscissa; required = true)),
            abscissa_err   = Float64.(_get(vals, :abscissa_err; required = true)),
            psi            = Float64.(_get(vals, :psi; required = true)),
            parallax_factor = Float64.(_get(vals, :parallax_factor; required = true)),
            pm_factor      = Float64.(_get(vals, :pm_factor; required = true)),
            # Defaults to a full abscissa. O−C against a catalogue solution
            # says `abscissa_kind: "residual"` and gives that solution as
            # `ref_params`; `Data` refuses a residual without it.
            ref_params     = _has(vals, :ref_params) ?
                             [Tuple(Float64.(_get(vals, :ref_params)))] : nothing,
            abscissa_kind  = Symbol(_get(vals, :abscissa_kind; default = "absolute")),
            dr4            = _get(vals, :dr4; default = false),
            hip_id         = _get(vals, :hip_id; default = 0),
            hip_reduction  = Symbol(_get(vals, :hip_reduction; default = "unknown")),
        )
    else
        error("iad block needs `hip_id` (Hipparcos auto-fetch), " *
              "`source_id` (Gaia DR4 epoch astrometry) or `values`")
    end
end

# ---- Gaia DR4 epoch data (data.gaia_dr4) ------------------------------
#
# One source's DR4 epoch astrometry and/or epoch RVs, fetched from the ESA
# archive at run time (or read from the content-addressed cache, see
# src/astrometry/gaia_archive.jl). The astrometry becomes one more
# intermediate-astrometry instrument (same likelihood as `iad`), the RVs one
# more RV instrument with its own offset and jitter.

const _GAIA_DR4_BLOCK_KEYS = ("source_id", "dr3_source_id", "epoch_astrometry", "epoch_rv",
                              "instrument", "rv_instrument", "jitter", "clip_outliers",
                              "bin_transits", "clip_transits", "exclude_transits",
                              "drop_rv_outliers", "offline", "refresh", "cache_dir",
                              "data_structure", "local_dir", "epoch_astrometry_path",
                              "epoch_rv_path", "manifest")

function _validate_gaia_dr4!(errs, g)
    g isa AbstractDict || (push!(errs, "`data.gaia_dr4` must be an object"); return errs)
    for k in keys(g)
        String(k) in _GAIA_DR4_BLOCK_KEYS || push!(errs,
            "`data.gaia_dr4.$k` is not a known key (known: $(join(_GAIA_DR4_BLOCK_KEYS, ", ")))")
    end
    _has(g, :source_id) == _has(g, :dr3_source_id) && push!(errs,
        "`data.gaia_dr4` needs exactly one of `source_id` (the Gaia DR4 id) and " *
        "`dr3_source_id` (a Gaia DR3 id, mapped to DR4 through the archive)")
    for (k, parse) in ((:source_id, _parse_gaia_dr4_id), (:dr3_source_id, _parse_gaia_id))
        _has(g, k) || continue
        try
            parse(_get(g, k))
        catch err
            push!(errs, "`data.gaia_dr4.$k`: " * sprint(showerror, err))
        end
    end
    for k in (:epoch_astrometry, :epoch_rv, :drop_rv_outliers, :offline, :refresh, :jitter)
        v = _get(g, k; default = nothing)
        v === nothing || v isa Bool || push!(errs, "`data.gaia_dr4.$k` must be true or false")
    end
    _get(g, :epoch_astrometry; default = true) === false &&
        _get(g, :epoch_rv; default = true) === false &&
        push!(errs, "`data.gaia_dr4` asks for neither `epoch_astrometry` nor `epoch_rv`")
    _iad_block_validate!(errs, g, "`data.gaia_dr4`")
    for k in (:local_dir, :epoch_astrometry_path, :epoch_rv_path, :manifest)
        v = _get(g, k; default = nothing)
        v === nothing && continue
        ps = k === :local_dir && v isa AbstractVector ? v : [v]
        if !all(p -> p isa AbstractString && !isempty(p), ps)
            push!(errs, "`data.gaia_dr4.$k` must be a path" * (k === :local_dir ? " or a list of paths" : ""))
            continue
        end
        for p in ps
            ispath(expanduser(p)) || push!(errs, "`data.gaia_dr4.$k`: $(repr(p)) does not exist")
        end
    end
    _has(g, :epoch_astrometry_path) && _get(g, :epoch_astrometry; default = true) === false &&
        push!(errs, "`data.gaia_dr4` gives `epoch_astrometry_path` with `epoch_astrometry: false`")
    _has(g, :epoch_rv_path) && _get(g, :epoch_rv; default = true) === false &&
        push!(errs, "`data.gaia_dr4` gives `epoch_rv_path` with `epoch_rv: false`")
    return errs
end

function _fetch_gaia_dr4_block(g)
    want_a = _get(g, :epoch_astrometry; default = true)
    want_r = _get(g, :epoch_rv; default = true)
    cache = _get(g, :cache_dir; default = nothing)
    ds = _get(g, :data_structure; default = nothing)
    lp(k) = (v = _get(g, k; default = nothing); v === nothing ? nothing : expanduser(String(v)))
    ld = _get(g, :local_dir; default = String[])
    ld = String[expanduser(String(d)) for d in (ld isa AbstractString ? [ld] : ld)]
    ep = fetch_gaia_dr4_epoch(;
        source_id = _get(g, :source_id; default = nothing),
        dr3_source_id = _get(g, :dr3_source_id; default = nothing),
        epoch_astrometry = want_a, epoch_rv = want_r,
        drop_rv_outliers = _get(g, :drop_rv_outliers; default = false),
        data_structure = ds === nothing ? nothing : String(ds),
        local_dirs = ld, epoch_astrometry_path = lp(:epoch_astrometry_path),
        epoch_rv_path = lp(:epoch_rv_path), manifest = lp(:manifest),
        offline = _get(g, :offline; default = _gaia_offline_default()),
        refresh = _get(g, :refresh; default = false),
        cache_dir = cache === nothing ? nereus_cache_dir("GaiaDR4/archive") : String(cache))
    astro, rv = ep.astrometry, ep.rv
    # A product that is published but holds nothing usable counts as absent.
    astro !== nothing && isempty(astro.iad.t) && (astro = nothing)
    rv !== nothing && isempty(rv.bjd) && (rv = nothing)
    for (wanted, got, key, what) in ((want_a, astro, :epoch_astrometry, "epoch astrometry"),
                                     (want_r, rv, :epoch_rv, "epoch radial velocities"))
        (wanted && got === nothing) || continue
        msg = "Gaia DR4 $(ep.source_id) has no usable $what " *
              (isempty(ld) && lp(:epoch_astrometry_path) === nothing && lp(:epoch_rv_path) === nothing &&
               lp(:manifest) === nothing ? "in the archive" : "in the local files or the cache")
        # asked for by name: an error; on by default: say so and go on
        _has(g, key) && error(msg * "; set `data.gaia_dr4.$key: false` to fit without")
        @warn msg * "; fitting without"
    end
    astro === nothing && rv === nothing &&
        error("Gaia DR4 $(ep.source_id): neither epoch astrometry nor epoch RVs to fit")
    prov = ep.provenance
    astro === nothing && delete!(prov, "n_ccd")
    return GaiaDR4Epoch(ep.source_id, ep.dr3_source_id, astro, rv, prov)
end

# Append one RV instrument's series to the RV arrays collected so far (or start
# them), keeping instrument indices alphabetical like `_parse_rv_block`.
# Indicator columns get NaN (masked per channel) and the component tag 1
# (primary) for the new rows. Returns the new instrument-name list.
function _append_rv_series!(kw, inst_names, t, v, σ, name::String)
    n = length(t)
    name in inst_names && throw(ArgumentError(
        "RV instrument $(repr(name)) is in `data.rv` and comes from `data.gaia_dr4` too; " *
        "the same velocities would be counted twice. Drop it from `data.rv`, or name the " *
        "Gaia series with `data.gaia_dr4.rv_instrument`"))
    old = haskey(kw, :t_rv) ? String[inst_names[i] for i in kw[:rv_inst]] : String[]
    all_str = vcat(old, fill(name, n))
    names = sort!(unique(all_str))
    idx = Dict(s => i for (i, s) in enumerate(names))
    kw[:t_rv]    = vcat(get(kw, :t_rv, Float64[]), t)
    kw[:rv]      = vcat(get(kw, :rv, Float64[]), v)
    kw[:rv_err]  = vcat(get(kw, :rv_err, Float64[]), σ)
    kw[:rv_inst] = Int[idx[s] for s in all_str]
    haskey(kw, :rv_comp) && (kw[:rv_comp] = vcat(kw[:rv_comp], fill(1, n)))
    for k in (:indicators, :indicator_errs)
        haskey(kw, k) || continue
        kw[k] = Dict{String, Vector{Float64}}(c => vcat(x, fill(NaN, n)) for (c, x) in kw[k])
    end
    return names
end

function _parse_gost_block(block)
    # Inline arrays: a `values` block, or the struct's own fields at the top
    # level, which is what the Python client's `load_gost` returns.
    if _has(block, :values) || _has(block, :t)
        vals = _has(block, :values) ? _get(block, :values) : block
        asp  = _get(vals, :along_scan_pos)
        return GOSTData(
            t                = Float64.(_get(vals, :t; required = true)),
            psi              = Float64.(_get(vals, :psi; required = true)),
            parallax_factor  = Float64.(_get(vals, :parallax_factor; required = true)),
            along_scan_pos   = asp === nothing ? nothing : Float64.(asp),
        )
    elseif _has(block, :ra_deg) && _has(block, :dec_deg)
        ra  = Float64(_get(block, :ra_deg))
        dec = Float64(_get(block, :dec_deg))
        from = String(_get(block, :from; default = "2014-07-26T00:00:00"))
        to   = String(_get(block, :to;   default = "2025-01-15T00:00:00"))
        return fetch_gost(ra, dec; from = from, to = to, verbose = false)
    else
        error("gost block needs `{ra_deg, dec_deg}` (auto-fetch) or `values`")
    end
end

function _parse_hgca_block(block)
    # Inline values come first: a `values` block, or the struct's own fields at
    # the top level, which is what the Python client's `load_hgca` returns.
    # Both can carry `hip_id`, so testing for that first would discard the
    # values and fetch the row from the catalogue instead.
    if _has(block, :values)
        return _hgca_from_values(_get(block, :values))
    elseif _has(block, :epochs)
        return _hgca_from_values(block)
    elseif _has(block, :fits)
        # A local copy of the catalogue (HGCA_vEDR3.fits) and the row to read.
        return load_hgca_row(String(_get(block, :fits)),
                             Int(_get(block, :hip_id; required = true)))
    elseif _has(block, :csv)
        # This branch called a `load_hgca` that has never existed. Refused
        # rather than dropped: with `hip_id` beside it, it would otherwise fall
        # through to the auto-fetch and silently ignore the file.
        error("hgca `csv` is not supported: the HGCA is a FITS table, so " *
              "give its path as `fits`, with `hip_id`")
    elseif _has(block, :hip_id)
        # Auto-fetch the Brandt eDR3 HGCA row for this Hipparcos source.
        return fetch_hgca(Int(_get(block, :hip_id)))
    else
        error("hgca block needs `hip_id` (auto-fetch), `{fits, hip_id}` or `values`")
    end
end

"""
    _hip_scans_for(spec, iad, hgca, g23h; fetch) -> IADData or nothing

The Hipparcos scan geometry `Data(; hip_scans)` gets on the `run_job` and
`fit_*` paths, from a `hip_scans` entry (`data.hip_scans` in a job config, the
`"hip_scans"` key of an astrometry channel):

- absent / `nothing` / `true`: automatic. When an HGCA or G23H row is present
  and `iad` holds no Hipparcos scans, fetch them by the row's `hip_id`
  (`fetch_hip_iad`, cached; ~350 MB bundle on first use). The HGCA/G23H
  Hipparcos epoch is a fit through those scans, so a catalogue row with a
  Hipparcos ID is enough to model it as measured. With Hipparcos IAD in the
  fit there is nothing to fetch: `Data` uses the IAD's own scans.
- `false`: none; `Data` then warns that the Hipparcos epoch is instantaneous.
- `{hip_id}`: fetch that source's scans.
- `{values: {t, psi, parallax_factor, abscissa_err}}` (or those fields at the
  top level, as the client's `load_iad` returns them): the scans themselves.
- an `IADData`: used as given.

A failed fetch is an error, not a silent fall back to the instantaneous model.
"""
function _hip_scans_for(spec, iad, hgca, g23h;
                        fetch = h -> fetch_hip_iad(h; verbose = false))
    spec === false && return nothing
    spec isa IADData && return spec
    (spec === nothing || spec === true) ||
        return _parse_hip_scans_block(spec; fetch = fetch)
    (hgca === nothing && g23h === nothing) && return nothing
    iad !== nothing && _n_in_window(iad.t, HIPPARCOS_WINDOW) >= 5 && return nothing
    hip = hgca !== nothing ? hgca.hip_id : g23h.hip_id
    1 <= hip <= 120_416 || return nothing     # no usable Hipparcos ID: Data warns
    return _fetch_hip_scans(fetch, hip)
end

function _fetch_hip_scans(fetch, hip::Integer)
    try
        return fetch(Int(hip))
    catch err
        throw(ErrorException(
            "could not obtain the Hipparcos scans of HIP $hip, which the HGCA/G23H " *
            "Hipparcos epoch is fitted through: $(sprint(showerror, err)). Give them " *
            "as `hip_scans: {values: ...}`, or set `hip_scans: false` to model the " *
            "Hipparcos epoch as the instantaneous reflex instead."))
    end
end

function _parse_hip_scans_block(block; fetch = h -> fetch_hip_iad(h; verbose = false))
    if _has(block, :values) || _has(block, :t)
        vals = _has(block, :values) ? _get(block, :values) : block
        t = Float64.(collect(_get(vals, :t; required = true)))
        return IADData(
            t               = t,
            abscissa        = zeros(length(t)),     # never read: geometry only
            abscissa_err    = Float64.(collect(_get(vals, :abscissa_err; required = true))),
            psi             = Float64.(collect(_get(vals, :psi; required = true))),
            parallax_factor = Float64.(collect(_get(vals, :parallax_factor; required = true))),
        )
    elseif _has(block, :hip_id)
        return _fetch_hip_scans(fetch, Int(_get(block, :hip_id)))
    end
    error("hip_scans needs `false`, `{hip_id}` or `{values: {t, psi, " *
          "parallax_factor, abscissa_err}}`")
end

# Three-epoch HGCA arrays (Hipparcos, HG, Gaia), built with the positional
# constructor: the keyword one takes σ_pmra/σ_pmdec, not cov_ep. The epochs are
# `t` in a config and `epochs` in the struct's field names. `epochs_ra` /
# `epochs_dec` are the catalogue's per-coordinate central epochs (MJD), which
# the struct carries and the client's `load_hgca` therefore returns; absent,
# both coordinates take `epochs`.
function _hgca_from_values(vals)
    ep = _has(vals, :t) ? _get(vals, :t) : _get(vals, :epochs; required = true)
    ep    = Float64.(collect(ep))
    pmra  = Float64.(collect(_get(vals, :pmra;  required = true)))
    pmdec = Float64.(collect(_get(vals, :pmdec; required = true)))
    cov   = [_hgca_cov(c) for c in _get(vals, :cov_ep; required = true)]
    (length(ep) == 3 && length(pmra) == 3 && length(pmdec) == 3 && length(cov) == 3) ||
        error("hgca inline values need exactly 3 epochs (Hipparcos, HG, Gaia)")
    era = Float64.(collect(_get(vals, :epochs_ra;  default = ep)))
    ede = Float64.(collect(_get(vals, :epochs_dec; default = ep)))
    (length(era) == 3 && length(ede) == 3) ||
        error("hgca `epochs_ra` / `epochs_dec` need exactly 3 entries (Hipparcos, HG, Gaia)")
    _check_catalogue_epochs(era, ede, 1, 3, "hgca block")
    return HGCAData((ep[1], ep[2], ep[3]),
                    (pmra[1], pmra[2], pmra[3]),
                    (pmdec[1], pmdec[2], pmdec[3]),
                    (cov[1], cov[2], cov[3]),
                    Float64(_get(vals, :plx;     default = NaN)),
                    Float64(_get(vals, :plx_err; default = NaN)),
                    Int(_get(vals, :hip_id;      default = 0)),
                    (era[1], era[2], era[3]), (ede[1], ede[2], ede[3]))
end

# One epoch's 2×2 covariance: nested rows from a config, or the four entries
# in column order, which is how JSON3 writes a Matrix.
_hgca_cov(c::AbstractMatrix) = Matrix{Float64}(c)
function _hgca_cov(c)
    v = collect(c)
    m = length(v) == 4 && all(x -> x isa Real, v) ? reshape(Float64.(v), 2, 2) :
        permutedims(reduce(hcat, [Float64.(collect(r)) for r in v]))
    size(m) == (2, 2) || error("hgca cov_ep entries must be 2×2, got $(size(m))")
    return m
end

function _parse_relastrom_block(block)
    if _has(block, :csv)
        return _load_relastrom_file(String(_get(block, :csv)))
    elseif _has(block, :values)
        vals = _get(block, :values)
        return RelAstromData(;
            t           = Float64.(_get(vals, :t;       required = true)),
            ra_off      = Float64.(_get(vals, :ra_off;  required = true)),
            dec_off     = Float64.(_get(vals, :dec_off; required = true)),
            ra_err      = Float64.(_get(vals, :ra_err;  required = true)),
            dec_err     = Float64.(_get(vals, :dec_err; required = true)),
            corr        = _has(vals, :corr) ? Float64.(_get(vals, :corr)) : nothing,
            planet_idx  = Int.(_get(vals, :planet_idx; default = ones(Int,
                                                                       length(_get(vals, :t))))),
            instrument  = _get(vals, :instrument; default = nothing),
        )
    else
        error("relastrom block needs `csv` or `values`")
    end
end

function _parse_gaia_dr3_block(block)
    return GaiaDR3Data(
        params = Float64.(_get(block, :params; required = true)),
        cov    = Matrix{Float64}(_get(block, :cov; required = true)),
        t_ref  = Float64(_get(block, :t_ref; required = true)),
    )
end

# =====================================================================
# Star + Model + Priors + Noise
# =====================================================================

# The star block. `sigma_M_s`, `sigma_R_s` and `sigma_T_eff` are the 1σ
# uncertainties the derived table propagates per draw (`science_derived`); one
# left out is ASSUMED there (10% on M★, 5% on R★, 150 K on T_eff) and flagged
# `assumed` in run_info.stellar. They were never read here, so every run_job
# derived error bar used the assumed values whatever the star block said.
function _build_star(s)
    sig(k) = begin
        v = _get(s, k; default = nothing)
        v === nothing && return nothing
        (v isa Real && isfinite(v) && v >= 0) ||
            error("star.$k must be a finite number >= 0, got $(repr(v))")
        Float64(v)
    end
    return (;
        M_s   = _get(s, :M_s;   default = nothing),
        R_s   = _get(s, :R_s;   default = nothing),
        T_eff = _get(s, :T_eff; default = nothing),
        J_mag = _get(s, :J_mag; default = nothing),
        K_mag = _get(s, :K_mag; default = nothing),
        photometry_offline = Bool(_get(s, :photometry_offline; default = _gaia_offline_default())),
        hip_id = _get(s, :hip_id; default = _get(s, :hip; default = nothing)),
        ra_deg = _get(s, :ra_deg; default = _get(s, :ra; default = nothing)),
        dec_deg = _get(s, :dec_deg; default = _get(s, :dec; default = nothing)),
        Ab    = Float64(_get(s, :Ab; default = 0.3)),
        sigma_M_s   = sig(:sigma_M_s),
        sigma_R_s   = sig(:sigma_R_s),
        sigma_T_eff = sig(:sigma_T_eff),
        # Optional: distance [pc] and imaging separation [arcsec] for the
        # Torres RV-trend bound, and the epoch (data time system) at which the
        # companion sky separation is reported.
        distance_pc      = let v = _get(s, :distance_pc; default = nothing); v === nothing ? nothing : Float64(v) end,
        trend_sep_arcsec = let v = _get(s, :trend_sep_arcsec; default = nothing); v === nothing ? nothing : Float64(v) end,
        separation_epoch = let v = _get(s, :separation_epoch; default = nothing); v === nothing ? nothing : Float64(v) end,
        # Which Gaia source is this star: `gaia_id` (a DR3 source_id) or `name`
        # (resolved to one). They only feed the default parallax prior of an
        # astrometric fit; see `_resolve_gaia_plx`.
        gaia_id = let g = _get(s, :gaia_id; default = nothing)
            g === nothing ? nothing : _parse_gaia_id(g)
        end,
        name  = let n = _get(s, :name; default = nothing)
            n === nothing ? nothing : String(n)
        end,
    )
end

# Resolve ahead of both the legacy derived summary and the science tables so
# a failed lookup produces only one warning for the whole result.
function _resolve_photometry_star(star, params, data; specs=())
    (star.T_eff === nothing || star.R_s === nothing ||
     !any(has_geometry, params.layout.planet_blocks)) && return star
    p = _resolve_metric_photometry(star.J_mag, star.K_mag;
        gaia_id=star.gaia_id, name=star.name, hip_id=star.hip_id,
        ra_deg=star.ra_deg, dec_deg=star.dec_deg, data, specs,
        offline=star.photometry_offline)
    return merge(star, (; J_mag=p.J_mag, K_mag=p.K_mag, photometry=p.provenance))
end

# The Gaia DR3 parallax a fit asked for through `star.gaia_id` / `star.name`, or
# `nothing`. Queried only when it can matter: the model has an astrometric
# planet and the job gives no prior of its own on `plx`. A failed lookup stops
# the job -- falling back to the catalogue parallax would silently change the
# prior the user asked for.
function _resolve_gaia_plx(cfg, star; kw...)
    (star.gaia_id === nothing && star.name === nothing) && return nothing
    mdl = _get(cfg, :model; default = Dict())
    _has(mdl, :obliquity) && return nothing
    modes_str = String.(_get(mdl, :planet_modes;
                             default = fill("RV_ONLY", Int(_get(mdl, :max_kplanet; default = 1)))))
    any(m -> AS_SOURCE in _PLANET_MODES[m], modes_str) || return nothing
    pri = _get(cfg, :priors; default = Dict())
    any(k -> String(k) == "plx", keys(pri)) && return nothing
    return _gaia_lookup_from_star(star; kw...)
end

# The star block as `science_summary` takes it: the values AND their σ's. M★
# and R★ also reach `params.config`, which science_derived falls back on; T_eff,
# the magnitudes, the albedo and the σ's exist only here.
function _star_science_kwargs(star)
    f(x) = x === nothing ? nothing : Float64(x)
    return (; M_s = f(star.M_s), R_s = f(star.R_s), T_eff = f(star.T_eff),
              J_mag = f(star.J_mag), K_mag = f(star.K_mag), Ab = star.Ab,
              gaia_id = star.gaia_id, name = star.name, hip_id = star.hip_id,
              ra_deg = star.ra_deg, dec_deg = star.dec_deg,
              photometry_offline = star.photometry_offline,
              photometry_provenance = get(star, :photometry, nothing),
              sigma_M_s = star.sigma_M_s, sigma_R_s = star.sigma_R_s,
              sigma_T_eff = star.sigma_T_eff,
              distance_pc = star.distance_pc, trend_sep_arcsec = star.trend_sep_arcsec,
              separation_epoch = star.separation_epoch)
end

const _MASS_MODE = Dict(
    "K_driven" => :K_driven, "M_sec_driven" => :M_sec_driven,
    "a_driven" => :a_driven,
)
const _TIME_ANCHOR = Dict("Tp" => :Tp, "Tc" => :Tc, "Mo" => :Mo, "phic" => :phic)
const _EW_PARAM   = Dict("sesinw" => :sesinw, "ew" => :ew)
const _GEOM_PARAM = Dict("b_rr" => :b_rr, "b_r" => :b_r)
const _STAB       = Dict("none" => :none, "amd" => :amd, "gladman" => :gladman,
                         "mardling_aarseth" => :mardling_aarseth,
                         "ma01" => :mardling_aarseth)
const _PLANET_MODES = Dict(
    "RV_ONLY" => RV_ONLY, "PM_ONLY" => PM_ONLY,
    "RVPM" => RVPM, "RVAS" => RVAS, "AS_ONLY" => AS_ONLY, "RVPMAS" => RVPMAS,
    "RVPM_RM" => RVPM_RM, "RVPMAS_RM" => RVPMAS_RM,
    "RVPM_TTV" => RVPM_TTV, "RVPMAS_TTV" => RVPMAS_TTV,
    "RVPM_RM_TTV" => RVPM_RM_TTV, "PM_TTV" => PM_TTV,
    "RVPM_TTV_NB" => RVPM_TTV_NB, "RVPMAS_TTV_NB" => RVPMAS_TTV_NB,
    "RVPM_RM_R" => RVPM_RM_R, "RVPMAS_RM_R" => RVPMAS_RM_R,
    "RVPM_RM_A" => RVPM_RM_A, "RVPMAS_RM_A" => RVPMAS_RM_A,
    # Gravity-darkened transits: the only route to i_star, hence to psi, when
    # no rotation period is available. RVPM_RM_GD fits RM/tomography and the
    # darkening asymmetry against the SAME lambda.
    "RVPM_GD" => RVPM_GD, "RVPM_RM_GD" => RVPM_RM_GD, "PM_GD" => PM_GD,
    "BINARY" => BINARY, "BINARY_RV" => BINARY_RV,   # SB2 double-lined binary
    "PM_DT" => PM_DT,
)

function _build_model(cfg, data, star, inst_names_rv, inst_names_pm,
                      inst_names_as = String[], inst_names_iad = String[];
                      gaia_plx = nothing)
    mdl = _get(cfg, :model; required = true)
    _has(mdl, :obliquity) &&
        return _build_obliquity_model(cfg, data, inst_names_rv, inst_names_pm)
    max_k = Int(_get(mdl, :max_kplanet; default = 1))
    modes_str = String.(_get(mdl, :planet_modes;
                              default = fill("RV_ONLY", max_k)))
    pm = PlanetDataSources[_PLANET_MODES[m] for m in modes_str]
    require_as_only_data(pm, data)

    par = _get(mdl, :parametrization; default = Dict())
    # `time`, when absent, is ParametrizationConfig's default `:auto`, as in
    # build_target and fit_*: Params resolves it to the anchor the priors name
    # (`Mo_k1`, ...), else the transit phase phic (`default_time_anchor`). It
    # was Tp here once, whose default prior spans the whole baseline and so
    # holds baseline/P copies of the orbit; the ensemble cannot mix across them
    # (see `_warn_repeating_time_window`), and a default job on an easy 12.3 d
    # target never converged. Then Mo, whose low-e ridge with ω biased e.
    time_str = _get(par, :time; default = nothing)
    parametrization = ParametrizationConfig(
        mass = _MASS_MODE[String(_get(par, :mass; default = "K_driven"))],
        time = time_str === nothing ? :auto : _TIME_ANCHOR[String(time_str)],
        ew   = _EW_PARAM[String(_get(par, :ew; default = "sesinw"))],
        geom = _GEOM_PARAM[String(_get(par, :geom; default = "b_rr"))],
        marginalize_gamma = Bool(_get(par, :marginalize_gamma; default = false)),
        # Sample the stellar density ρ⋆ (the quantity transits actually
        # constrain) instead of deriving a/R★ from M_s×R_s. The whole
        # model/likelihood/prior/plotting stack already dispatches on this
        # field; this read is what lets ExoAutomata turn it on
        # (model.parametrization.use_rho_s). Default false = exact
        # backward compatibility. Enabling it auto-adds the default ρ⋆
        # prior (default_priors.jl); an informative override arrives via
        # ExternalPrior(:rho_s, ...).
        use_rho_s = Bool(_get(par, :use_rho_s; default = false)),
        # Epoch the transit phase is measured from (time = "phic"). Absent:
        # Params takes the 1/σ²-weighted mean photometric time.
        t_ref_c = Float64(_get(par, :t_ref_c; default = NaN)),
        # "rho_circ" (default): a transiting planet with a free eccentricity
        # samples the circular-equivalent density its transit measures;
        # "rho_star": ρ★ and (e, ω) as sampled before. Same posterior.
        density = Symbol(String(_get(par, :density; default = "rho_circ"))),
    )

    ic = InstrumentConfig(rv = inst_names_rv, pm = inst_names_pm,
                          as = inst_names_as, iad = inst_names_iad)

    priors        = _build_priors(_get(cfg, :priors; default = Dict());
                                  star = _get(cfg, :star; default = nothing))
    # A transdim block that switches noise models builds them in trans-dim mode
    # (two competing GPs on one light curve are a menu, not a conflict; its
    # exclusion groups keep them apart, see `validate_noise_coactivity`).
    td_noise      = _job_transdim_noise(cfg)
    noise_models  = _build_noise_models(_get(cfg, :noise_models; default = []),
                                          ic; transdim = td_noise)

    # ---- noise_menu: server-built default menu with USER-SELECTED indicators.
    # The exoautomata-facing alternative to hand-listing `noise_models`: the
    # backend builds `default_noise_menu(data; indicators=...)` and wires the
    # resulting models + toggleable set + exclusion groups into the trans-dim
    # config (see `_build_transdim(...; menu)`). `indicators` selects WHICH
    # activity channels the menu's AD / ActivityGP / IndicatorFloor use —
    # default: every channel present in the RV data. Not every indicator
    # correlates with the RVs on every target, and a non-correlating channel is
    # pure leak surface (a near-commensurate indicator can absorb planet
    # amplitude through its regression coefficient), so the frontend should
    # expose this as a per-channel multi-select. Menu built HERE (not at
    # sampler dispatch) so the exclusion groups hold the SAME NoiseModel
    # objects as params.config.noise_models — toggleable membership is matched
    # by identity downstream (Vector-field structs fall back to ===).
    menu = nothing
    menu_cfg = _get(cfg, :noise_menu; default = nothing)
    if menu_cfg !== nothing
        isempty(noise_models) || error(
            "`noise_menu` and `noise_models` are mutually exclusive: the menu " *
            "BUILDS the model list. Remove one of the two blocks.")
        menu = _noise_menu_from_cfg(menu_cfg, data)
        noise_models = menu.noise_models
    end

    # Params accepts only the model-defining kwargs; T_eff / mags / Ab
    # are stored in `star` (a NamedTuple) and consumed later by
    # `compute_derived` from the chains, not by Params itself.
    p_kw = Dict{Symbol, Any}(
        :max_kplanet     => max_k,
        :planet_modes    => pm,
        :instruments     => ic,
        :data            => data,
        :parametrization => parametrization,
        :trend_order     => Int(_get(mdl, :trend_order; default = 0)),
        :phot_trend_order => _phot_trend_order_kw(_get(mdl, :phot_trend_order; default = 0)),
        :stability       => _STAB[String(_get(mdl, :stability;
                                                default = "none"))],
        :noise_models    => noise_models,
        :dr4_transit_jitter => _get(mdl, :dr4_transit_jitter; default = false),
    )
    isempty(priors) || (p_kw[:priors] = priors)
    star.M_s !== nothing && (p_kw[:M_s] = Float64(star.M_s))
    star.R_s !== nothing && (p_kw[:R_s] = Float64(star.R_s))
    gaia_plx === nothing || (p_kw[:gaia_plx] = (; plx = gaia_plx.plx, plx_err = gaia_plx.plx_err))

    # Instrument parameter sharing, e.g.
    #   "sharing": {"ld": [["TESS", "PESTi"]], "sigma": [["HARPS", "HARPSa"]]}
    # `Params` has always accepted this, but it was unreachable from a job
    # config -- the runner never read it -- so JSON-driven fits could not share
    # a limb-darkening pair between two bands that observe the same star
    # through nearly the same filter.
    share_cfg = _get(mdl, :sharing; default = Dict())
    if !isempty(share_cfg)
        p_kw[:sharing] = Dict{Symbol, Vector{Vector{String}}}(
            Symbol(k) => [Vector{String}(String.(g)) for g in v]
            for (k, v) in share_cfg)
    end

    # The free TTV offsets: model.ttv_n_transits / model.ttv_epochs, and the
    # default for a PM_TTV planet that neither names (`_ttv_slot_kwargs`).
    ttv_counts, ttv_epochs = _ttv_slot_kwargs(mdl, data, pm)
    isempty(ttv_counts) || (p_kw[:ttv_n_transits] = ttv_counts)
    isempty(ttv_epochs) || (p_kw[:ttv_epochs] = ttv_epochs)
    ttv_backend = _get(mdl, :ttv_backend; default = nothing)
    if ttv_backend !== nothing
        p_kw[:ttv_backend] = Symbol(ttv_backend)
    end

    # External priors -- priors on DERIVED quantities (:ecc, :rho_s), which are
    # not sampled slots and so cannot be expressed through `priors`. Params has
    # always accepted these; the runner never read them, which meant a job
    # config could not state the eccentricity prior a sparse activity-
    # contaminated RV fit needs (uniform sesinw/secosw gives p(e) ~ e and rails
    # e -> 1), nor an informative rho_s.
    ext_cfg = _get(mdl, :external_priors; default = Any[])
    if !isempty(ext_cfg)
        p_kw[:external_priors] = [_build_external_prior(e) for e in ext_cfg]
    end

    (menu !== nothing || td_noise) && (p_kw[:transdim_noise] = true)

    # Light of a single-lined astrometric companion in the photocentre
    # (`CompanionLight`): "ms" (default), "dark", a per-planet list, or
    # {"k1": "dark" | {"beta": 0.02} | {"dG": 4.3} | {"beta": "free"} | ...}.
    cl_cfg = _get(mdl, :companion_light; default = nothing)
    cl_cfg === nothing || (p_kw[:companion_light] = cl_cfg)

    params = Params(; p_kw...)
    require_a_Rs_source(params, data)
    require_iad_determined(params, data)
    target = NereusTarget(params, data; unconstrained = false)
    return params, target, menu
end

# ---- Priors -----------------------------------------------------------
# A truncnorm states its bounds: `[mu, sigma]` alone is refused rather than
# silently left untruncated.
function _truncnorm_from_args(args...)
    length(args) == 4 || throw(ArgumentError(
        "a truncnorm prior takes args [mu, sigma, lo, hi]; got $(length(args)) " *
        "value(s). Without bounds use \"normal\"."))
    return NormalPrior(args...)
end

# Keyed by the canonical names of PRIOR_ALIASES (src/priors.jl); `type` is
# resolved through `canonical_prior`, so every alias reaches its constructor.
const _PRIOR_TYPES = Dict{Symbol, Any}(
    :uniform        => UniformPrior,
    :normal         => NormalPrior,
    :truncnorm      => _truncnorm_from_args,
    :loguniform     => LogUniformPrior,
    :modjeffreys    => ModJeffreysPrior,
    :halfcauchy     => HalfCauchyPrior,
    :fixed          => FixedPrior,
    :sine           => SinePrior,
    :beta           => BetaPrior,
    :wrappeduniform => WrappedUniformPrior,
)

_prior_constructor(name) = _PRIOR_TYPES[canonical_prior(name)]

function _build_priors(priors_cfg; star = nothing)
    out = Dict{String, PriorSpec}()
    for (name, spec) in priors_cfg
        spec isa PriorSpec && (out[String(name)] = spec; continue)   # from fit_rm / fit_ttv / fit_binary
        T = _prior_constructor(_get(spec, :type; required = true))
        args = collect(_get(spec, :args; default = Any[]))
        _has(spec, :time_format) && (args = _prior_args_to_bjd(String(name), spec, args, star))
        out[String(name)] = T(args...)
    end
    return out
end

# A time prior (Tp_k, Tc_k, ...) quoted on another base, `"time_format": "btjd"`
# (any of `TIME_FORMATS`, or `hjd_utc`/`hjd_tdb` with the `star` block's ra/dec):
# its location arguments go to full BJD_TDB on read; widths are unchanged.
function _prior_args_to_bjd(name, spec, args, star)
    fmt = String(_get(spec, :time_format))
    kind = canonical_prior(_get(spec, :type))
    loc = kind in (:uniform, :fixed) ? collect(eachindex(args)) :
          kind in (:normal, :truncnorm) ? [i for i in eachindex(args) if i != 2] :
          throw(ArgumentError("prior $name: time_format is read for uniform, normal, " *
                              "truncnorm and fixed priors, not $kind"))
    isempty(loc) && return args
    c = Float64(args[loc[1]])
    ra  = star === nothing ? nothing : _get(star, :ra; default = nothing)
    dec = star === nothing ? nothing : _get(star, :dec; default = nothing)
    shift = only(to_bjd([c], fmt; ra = ra, dec = dec, what = "prior $name")) - c
    out = Any[a for a in args]
    for i in loc
        out[i] = Float64(args[i]) + shift
    end
    return out
end

# `cov` is a list of rows, as JSON writes a matrix.
function _joint_normal_from_cfg(spec)
    rows = collect(_get(spec, :cov))
    d = length(rows)
    all(r -> length(r) == d, rows) || throw(ArgumentError(
        "`cov` must be a square list of $d rows of $d numbers"))
    Σ = [Float64(rows[i][j]) for i in 1:d, j in 1:d]
    return JointNormalPrior(collect(_get(spec, :names)), collect(_get(spec, :mean)), Σ)
end

function _build_external_prior(spec)
    q = Symbol(_get(spec, :quantity; required = true))
    q === :joint_normal && return ExternalPrior(_joint_normal_from_cfg(spec))
    pr = _get(spec, :prior; required = true)
    T = _prior_constructor(_get(pr, :type; required = true))
    args = collect(_get(pr, :args; default = Any[]))
    # :ecc, :K and :q are per-planet, :rho_s is global; default from the
    # quantity so a config cannot silently pair the wrong scope with the right
    # prior. `planet` (default 0, every planet) picks one.
    per_planet = Bool(_get(spec, :per_planet; default = (q in (:ecc, :K, :q))))
    planet = Int(_get(spec, :planet; default = 0))
    return ExternalPrior(q, T(args...), per_planet, planet)
end

# ---- Noise models -----------------------------------------------------
const _NOISE_TYPES = Dict(
    "CeleriteRotation"       => CeleriteRotation,
    "CeleriteSHO"            => CeleriteSHO,
    "CeleriteRotationFM17"   => CeleriteRotationFM17,
    "ActivityDecorrelation"  => ActivityDecorrelation,
    "ARModel"                => ARModel,
    "MAModel"                => MAModel,
    "ActivityJitter"         => ActivityJitter,
    "ActivityGP"             => ActivityGP,
    "ErrorScale"             => ErrorScale,
    "NightlyOffset"          => NightlyOffset,
    "HarmonicBlock"          => HarmonicBlock,
    "StudentT"               => StudentT,
    "MaternGP"               => MaternGP,
    # Needed for a FAIR fixed-config comparison between AD and ActivityGP: the
    # GP models the indicator channels, a mean-model does not, so without a
    # floor on those channels the two evidences are computed on different data
    # and are not comparable. default_noise_menu adds it always-on, but a
    # hand-written `noise_models` list could not reach it.
    "IndicatorFloor"         => IndicatorFloor,
)

"Does any constructor method of `T` accept keyword `kw` (or slurp `kwargs...`)?"
function _ctor_accepts(@nospecialize(T), kw::Symbol)
    for m in methods(T)
        for d in Base.kwarg_decl(m)
            d === kw && return true
            endswith(String(d), "...") && return true   # `; kwargs...` slurp
        end
    end
    return false
end

function _build_noise_models(nm_cfg, ic; transdim::Bool = false)
    out = NoiseModel[]
    for (i, nm) in enumerate(nm_cfg)
        kind = String(_get(nm, :kind; required = true))
        T = get(_NOISE_TYPES, kind, nothing)
        T === nothing && error("Unknown noise_model kind: $kind. " *
                                "Known: $(keys(_NOISE_TYPES))")
        channel = Symbol(_get(nm, :channel; default = "rv"))
        instruments = Vector{String}(String.(_get(nm, :instruments;
                                                    default = String[])))
        # A `channel` or `instruments` the model has no field for would be
        # dropped below, and the model would act somewhere other than where the
        # config put it -- ErrorScale with channel "phot" rescaled the RV errors
        # and left the light curve alone. Refused instead.
        channel === :rv || _ctor_accepts(T, :channel) || throw(ArgumentError(
            "noise_models[$i]: $kind has no `channel`; it acts on the RV data " *
            "only, so `channel: \"$channel\"` cannot be honoured. Remove the " *
            "channel, or use a model that takes one."))
        isempty(instruments) || _ctor_accepts(T, :instruments) || throw(ArgumentError(
            "noise_models[$i]: $kind takes no `instruments` list; got $instruments."))
        kwargs = _get(nm, :kwargs; default = Dict())
        # Symbolize keys AND narrow JSON array values: JSON3 parses a JSON
        # array as a `JSON3.Array`, which does not satisfy concretely-typed
        # noise-model fields like `indicators::Vector{String}` (TypeError on
        # construction). `map(identity, v)` makes a plain `Vector` with the
        # narrowest element type, so a `Vector{Any}` of strings (what
        # `_replay_config` passes after `_plain`) also becomes `Vector{String}`
        # and the constructor's field convert takes over. Covers any
        # vector-valued noise-model kwarg, not just `indicators`.
        kw_sym = Dict{Symbol, Any}(
            Symbol(k) => (v isa AbstractVector && !isempty(v) ? map(identity, v) :
                          v isa AbstractVector ? collect(v) : v)
            for (k, v) in kwargs)
        # JSON has no Symbol, so any Symbol-typed field arrives as a String and
        # the typed constructor raises a TypeError. Coerce from the FIELD TYPE
        # rather than a hand-kept list of names: the list version covered
        # `channels`/`latent_kernel`/`backend` and silently missed
        # IndicatorFloor's `kernel`, and would miss the next one added.
        for k in collect(keys(kw_sym))
            hasfield(T, k) || continue
            FT = fieldtype(T, k); v = kw_sym[k]
            if FT === Symbol && v isa AbstractString
                kw_sym[k] = Symbol(v)
            elseif FT <: AbstractVector{Symbol} && v isa AbstractVector
                kw_sym[k] = Symbol.(v)
            end
        end
        # Inject the top-level `channel`/`instruments` ONLY into constructors
        # that accept them. The noise models are not uniform: Celerite GPs take
        # both; AR/MAModel take `channel` only; ActivityGP takes `channels`;
        # ActivityDecorrelation/ActivityJitter (MeanModifiers) take neither.
        # Splatting both unconditionally MethodErrors on the latter (only hit
        # now that activity models are driven via JOB_CONFIG).
        _ctor_accepts(T, :channel) && !haskey(kw_sym, :channel) &&
            (kw_sym[:channel] = channel)
        _ctor_accepts(T, :instruments) && !haskey(kw_sym, :instruments) &&
            (kw_sym[:instruments] = instruments)
        push!(out, T(; kw_sym...))
    end
    # Cross-model consistency check (per-instrument exclusivity, channel
    # validity, AR/MA conflict, etc.). Errors here surface as `failed`
    # in summary.json with the explicit complaint instead of a deeper
    # crash inside the likelihood. A trans-dim menu may hold competing GPs for
    # one instrument; `validate_noise_coactivity` checks its exclusion groups.
    validate_noise_models(out; transdim)
    return out
end

# =====================================================================
# Sampler dispatcher
# =====================================================================

const _SAMPLERS_NEED_TD = Set(["transdim_pt_emcee", "rjmcmc", "moms",
                                "daedalus", "pt"])

# Wall-clock watchdog around `_dispatch_sampler`. The sampler runs on a
# dedicated Julia task; the main task polls every second until the task
# finishes or the budget elapses. On timeout we mark the result as
# `JobTimeoutError` and surface it through run_job's catch block.
#
# Note: Julia has no preemption — the spawned task keeps running until it
# yields. For samplers that respect `show_progress=true` (most do) the
# tight inner loops yield often enough that the task tears down quickly
# after the timer fires. The watchdog returns control to the parent and
# lets the orphan task finish on its own; this is the same compromise
# Pigeons + emcee use.
struct JobTimeoutError <: Exception
    seconds::Float64
end
Base.showerror(io::IO, e::JobTimeoutError) =
    print(io, "Nereus.run_job: sampler exceeded `timeout_sec` = ",
           e.seconds, " s — aborted")

function _run_sampler_with_timeout(cfg, target, data, seed, timeout_sec; menu = nothing)
    if timeout_sec === nothing
        return _dispatch_sampler(cfg, target, data, seed; menu = menu)
    end
    # Under juliacall, the `Threads.@spawn` + `sleep`-poll watchdog
    # deadlocks. Python holds the GIL while Julia executes; the
    # spawned worker task can't be reliably scheduled on a Julia
    # worker thread (the GIL handshake stalls juliacall's task
    # interop), so `istaskdone(task)` stays false forever and the
    # main task loops `sleep(1.0)` indefinitely. NOI-106823 froze
    # for 23 minutes inside `juliacall.Main.__call__` with 17
    # parked-on-futex Julia worker threads and no progress — this
    # was the culprit even after the Pathfinder `ThreadedEx →
    # SequentialEx` and `BLAS.set_num_threads(1)` fixes.
    #
    # Workaround: when juliacall is detected, skip the watchdog and
    # run the sampler synchronously. Python-side timeout enforcement
    # (subprocess.kill / SIGTERM) is the right mechanism in that
    # environment anyway — it cleanly tears down the worker process
    # without relying on cooperative Julia task cancellation.
    if _is_under_juliacall()
        @warn "`timeout_sec=$timeout_sec` ignored: Nereus detected " *
              "juliacall and the `Threads.@spawn`-based watchdog " *
              "deadlocks under the Python GIL. Enforce timeout on the " *
              "Python side (subprocess.kill, signal.alarm, " *
              "concurrent.futures with timeout, etc.). Sampler will " *
              "run to completion."
        return _dispatch_sampler(cfg, target, data, seed; menu = menu)
    end
    budget = Float64(timeout_sec)
    budget > 0 || error("`timeout_sec` must be > 0 (got $timeout_sec)")
    t_start = time()
    task = Threads.@spawn _dispatch_sampler(cfg, target, data, seed; menu = menu)
    while !istaskdone(task)
        if time() - t_start > budget
            throw(JobTimeoutError(budget))
        end
        sleep(1.0)
    end
    return fetch(task)
end

# Fail fast with an actionable message when the config carries kwargs a
# sampler doesn't declare. This is deliberately strict (throws, never
# silently drops) — a dropped kwarg would mask both typos and genuine
# config/sampler mismatches behind a silently-wrong run. If the sampler
# slurps `kwargs...`, anything is allowed.
function _assert_supported_kwargs(f, kw::AbstractDict; name::AbstractString)
    supported = Set{Symbol}()
    for m in methods(f)
        for k in Base.kwarg_decl(m)
            endswith(String(k), "...") && return   # slurps → accepts anything
            push!(supported, k)
        end
    end
    bad = setdiff(keys(kw), supported)
    isempty(bad) && return
    throw(ArgumentError(
        "sampler \"$name\" does not accept kwarg(s) $(sort!(collect(bad))). " *
        "Valid kwargs: $(sort!(collect(supported))). " *
        "Check sampler.kwargs in the job config against this sampler."))
end

# Maps sampler.name → the function it dispatches to, for kwarg
# validation. `td` is passed separately by _dispatch_sampler, so the
# validator (which only inspects sampler.kwargs) tolerates it being a
# declared-but-absent kwarg.
# The name -> function map IS ENGINES. It used to be a second, hand-kept
# copy that had already drifted: it was missing `pt_hmc`, so a run_job
# config naming pt_hmc passed validation and then silently skipped
# _assert_supported_kwargs, pushing bad keywords deep into Julia before
# failing.
const _SAMPLER_FNS = ENGINES

# The engine a job config names, with `_dispatch_sampler`'s defaults: a block
# without `name`, or no block, runs transdim_pt_emcee when a `transdim` block is
# present and pt_emcee otherwise. A bare string is the name itself. Everything
# that depends on the engine (diagnostics, fit health, the walker count,
# detection limits) reads it here, so a job that leaves the name out is treated
# as the engine it runs.
function _job_sampler_name(cfg)
    smp = _get(cfg, :sampler; default = Dict())
    smp isa AbstractString && return String(smp)
    smp === nothing && (smp = Dict())
    td = !(_get(cfg, :transdim; default = nothing) in (nothing, false))
    return String(_get(smp, :name; default = td ? "transdim_pt_emcee" : "pt_emcee"))
end

function _validate_job_init(cfg, target)
    smp = _get(cfg, :sampler; default = Dict())
    kw = _get(smp, :kwargs; default = Dict())
    name = _job_sampler_name(cfg)
    _has(kw, :init) && _validate_init(_get(kw, :init), target.params;
                                   param_axis = name == "pt" ? 1 : 2)
    if _has(kw, :init) && haskey(_SAMPLER_FNS, name) &&
       !any(m -> :init in Base.kwarg_decl(m), methods(_SAMPLER_FNS[name]))
        throw(ArgumentError("sampler \"$name\" does not accept init"))
    end
    return nothing
end

function _dispatch_sampler(cfg, target, data, seed::Int; menu = nothing)
    _validate_job_init(cfg, target)
    # Default by shape: transdim_pt_emcee when a `transdim` block is present,
    # pt_emcee otherwise. Both for the same reason -- the affine-invariant
    # stretch move follows curved ridges, which `pt`'s coordinate-wise slice
    # explorer cannot (it takes axis-aligned steps only) and which it fails at
    # SILENTLY, reporting no swap acceptance and no R-hat.
    smp = _get(cfg, :sampler; default = Dict())
    name = _job_sampler_name(cfg)
    kw = Dict{Symbol, Any}(Symbol(k) => v
                            for (k, v) in _get(smp, :kwargs; default = Dict()))
    kw[:seed] = get(kw, :seed, seed)

    # JSON has no Symbol type, so every enum-style sampler kwarg
    # (bounds, proposal, mutation_kernel, within_model, ad_backend,
    # init_strategy, method, backend, …) arrives as a String. No sampler
    # declares a String-typed kwarg (verified across src/samplers), so
    # within sampler.kwargs a String is always meant to be a Julia
    # Symbol. Coerce uniformly here instead of per-branch — kills the
    # whole String→Symbol mismatch class for every sampler at once.
    for k in collect(keys(kw))
        kw[k] isa AbstractString && (kw[k] = Symbol(kw[k]))
    end

    # Reject kwargs the chosen sampler doesn't declare, with an
    # actionable error, for EVERY sampler — not just the nested family.
    # `td` is supplied separately (from the transdim block), so it's
    # excluded from the check. Functions that slurp `kwargs...` accept
    # anything and pass through untouched (see _assert_supported_kwargs).
    if haskey(_SAMPLER_FNS, name)
        _assert_supported_kwargs(_SAMPLER_FNS[name], kw; name = name)
    end

    # A sampler that checkpoints (it declares `checkpoint`; src/checkpoint.jl)
    # does so by default here, into the output directory, so every run_job run
    # can be continued: the same job with `"resume": true` and a larger
    # `n_steps`.
    if haskey(_SAMPLER_FNS, name) && !haskey(kw, :checkpoint) &&
       any(m -> :checkpoint in Base.kwarg_decl(m), methods(_SAMPLER_FNS[name]))
        kw[:checkpoint] = joinpath(String(_get(cfg, :output_dir; required = true)),
                                   "$(name)_state.jls")
    end
    # Likewise a sampler that keeps a progress log (one JSON line per
    # convergence check, readable while it runs) keeps it in the output
    # directory, unless the job names another file or turns it off with null.
    if haskey(_SAMPLER_FNS, name) && !haskey(kw, :progress_log) &&
       any(m -> :progress_log in Base.kwarg_decl(m), methods(_SAMPLER_FNS[name]))
        kw[:progress_log] = joinpath(String(_get(cfg, :output_dir; required = true)),
                                     "progress.jsonl")
    end

    # The out-of-band stop (src/graceful_stop.jl): a file whose appearance ends
    # the run at the last recorded step. `<output_dir>/STOP` unless the job's
    # top-level `stop_file` says otherwise. Only the samplers that can stop
    # early declare `stop_file`; naming one for another is an error, not a
    # silently unwatched path.
    _stop_file_cfg = _get(cfg, :stop_file; default = nothing)
    if haskey(_SAMPLER_FNS, name) &&
       any(m -> :stop_file in Base.kwarg_decl(m), methods(_SAMPLER_FNS[name]))
        haskey(kw, :stop_file) || (kw[:stop_file] = _stop_file_cfg === nothing ?
            joinpath(String(_get(cfg, :output_dir; required = true)), "STOP") :
            String(_stop_file_cfg))
    elseif _stop_file_cfg !== nothing
        throw(ArgumentError(
            "`stop_file` is honoured by $(join(_engines_with(:stop_file), ", ")); " *
            "sampler \"$name\" cannot be stopped early."))
    end

    td_block = _get(cfg, :transdim; default = nothing)
    td_off = td_block === false
    if td_block !== nothing && !td_off && _has(td_block,:move_log) && name != "transdim_pt_emcee"
        throw(ArgumentError("transdim.move_log requires transdim_pt_emcee"))
    end
    if td_block !== nothing && !td_off && _has(td_block,:informed_context) && name != "transdim_pt_emcee"
        throw(ArgumentError("transdim.informed_context requires transdim_pt_emcee"))
    end
    menu_options = _get(cfg,:noise_menu;default=nothing)
    requested_noise_state = (menu_options !== nothing &&
        (_has(menu_options,:init_state) || _has(menu_options,:state_posterior))) ||
        (td_block !== nothing && td_block !== false && _has(td_block,:noise_init_state))
    requested_noise_state && name != "transdim_pt_emcee" && throw(ArgumentError(
        "noise initial states and state_posterior require transdim_pt_emcee"))
    # Toggleable models named by reference resolve against the target's own
    # noise models: the objects the sampler matches by identity.
    nm_run = target.params.config.noise_models
    nm_cfg = _get(cfg, :noise_models; default = nothing)
    td = (td_block === nothing || td_off) ? nothing :
         _build_transdim(td_block; menu = menu, noise_models = nm_run,
                         noise_models_cfg = nm_cfg, menu_cfg = _get(cfg,:noise_menu;default=nothing),
                         params = name == "transdim_pt_emcee" ? without_density_reparam(target).params : target.params)
    # Naming the trans-dim sampler is trans-dim mode: max_kplanet is the model's,
    # unless `"transdim": false` contradicts it.
    if name in _SAMPLERS_REQUIRE_TD && td === nothing
        td_off && error("sampler $name is trans-dimensional, but " *
                        "`transdim` is false; drop it or choose pt_emcee")
        td = _build_transdim(Dict{Symbol,Any}(:max_kplanet => Int(_get(
                 _get(cfg, :model; default = Dict()), :max_kplanet; default = 1)));
             menu = menu, noise_models = nm_run,
             menu_cfg = _get(cfg,:noise_menu;default=nothing), params = target.params)
    end

    if name == "pt_emcee"
        # The post-fit stage chooses the evidence again on an unconstrained
        # target (`_augment_evidence!`), and warns there if it must.
        haskey(kw, :evidence_postfit) || (kw[:evidence_postfit] = true)
        return sample_pt_emcee(target, data; kw...)
    elseif name == "transdim_pt_emcee"
        td === nothing && error("transdim_pt_emcee requires `transdim` block")
        if td_block !== nothing && td_block !== false && _has(td_block,:move_log)
            haskey(kw,:move_log) && throw(ArgumentError(
                "set move_log in transdim or sampler.kwargs, not both"))
            kw[:move_log] = _get(td_block,:move_log)
        end
        kw[:offset_shift] = (td_block !== nothing && td_block !== false &&
                            _has(td_block, :offset_shift)) ?
            _transdim_offset_shift(td_block) : get(kw, :offset_shift, true)
        if td_block !== nothing && td_block !== false && _has(td_block, :informed_context)
            haskey(kw,:informed_context) && throw(ArgumentError(
                "set informed_context in transdim or sampler.kwargs, not both"))
            kw[:informed_context] = _get(td_block,:informed_context)
        end
        return sample_transdim_pt_emcee(target, data; td = td, kw...)
    elseif name == "pt"
        # `pt_warm` used to be a second engine here; it is now
        # sample_pt(init_strategy = :pathfinder).
        #
        # td IS forwarded. It previously was not, so a `transdim` block was
        # silently ignored for name = "pt" and the run came back fixed-dim
        # with no warning -- `sample_pt` has always accepted td.
        # Return shape depends on it: 2-tuple fixed-dim, 3-tuple trans-dim.
        res = sample_pt(target; td = td, kw...)
        chains, log_z = res[1], res[2]
        n_ev = length(res) >= 3 ? res[3] : 0
        return (chains = chains, log_evidence = log_z,
                 evidence = get(chains.info,:evidence,nothing),
                 betas = get(chains.info,:betas,Float64[]),
                 acceptance_within = Float64[],
                 acceptance_swap = get(chains.info,:acceptance_swap,Float64[]),
                 n_evals = n_ev)
    elseif name == "pt_hmc"
        # Hamiltonian parallel tempering (fixed-dim, differentiable). Returns
        # (chains, log_ev, report, evidence): the tempered stack and bridge /
        # mode-Laplace go to summary.json's evidence block as pt_emcee's do.
        # The ladder and its swap rates go too: they decide whether the tempered
        # stack is quotable there.
        chains, log_z, report, ev = sample_pt_hmc(target; kw...)
        return (chains = chains, log_evidence = log_z,
                 log_evidence_bridge = ev.bridge, log_evidence_laplace = ev.laplace,
                 evidence = report, betas = ev.betas,
                 acceptance_within = Float64[], acceptance_swap = ev.swap_acc,
                 n_evals = 0)
    elseif name == "rjmcmc"
        td === nothing && error("rjmcmc requires `transdim` block")
        chains, n_evals = sample_rjmcmc(target, data; td = td, kw...)
        return (chains = chains, log_evidence = NaN,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = n_evals)
    elseif name == "moms"
        td === nothing && error("moms requires `transdim` block")
        chains, n_evals, _ = sample_moms(target, data; td = td, kw...)
        return (chains = chains, log_evidence = NaN,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = n_evals)
    elseif name == "nested"
        chains, log_z, log_z_err = sample_nested(target, data; kw...)
        return (chains = chains, log_evidence = log_z, log_evidence_err = log_z_err,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = 0)
    elseif name == "pa"
        res = sample_pa(target, data; kw...)
        return (chains = res.chains, log_evidence = res.log_evidence,
                 acceptance_within = Float64[res.acceptance],
                 acceptance_swap = Float64[], n_evals = res.n_evals)
    elseif name == "smc"
        # SMC delegates to PA (Hukushima & Iba 2003 population annealing).
        res = sample_smc(target, data; kw...)
        return (chains = res.chains, log_evidence = res.log_evidence,
                 acceptance_within = Float64[res.acceptance],
                 acceptance_swap = Float64[], n_evals = res.n_evals)
    elseif name == "pt_whitening"
        res = sample_pt_whitening(target, data; kw...)
        return (chains = res.chains, log_evidence = res.log_evidence,
                 acceptance_within = res.acceptance_within,
                 acceptance_swap   = res.acceptance_swap,
                 n_evals = res.n_evals)
    elseif name == "nested_ins"
        res = sample_nested_ins(target, data; kw...)
        # the NS estimate: log_z_ins is not an evidence (INSResult)
        return (chains = res.chains, log_evidence = res.log_z_ns,
                 log_evidence_err = res.log_z_ns_err,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = res.n_evals)
    elseif name == "nested_dynamic"
        res = sample_nested_dynamic(target, data; kw...)
        return (chains = res.chains, log_evidence = res.log_z,
                 log_evidence_err = res.log_z_err,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = res.n_evals)
    elseif name == "daedalus"
        td === nothing && error("daedalus requires `transdim` block")
        # sample_daedalus returns (chains, log_Z, strategy). It's a nested
        # sampler — surface its real evidence, don't discard it as NaN.
        chains, log_z, _ = sample_daedalus(target, data; td = td, kw...)
        return (chains = chains, log_evidence = log_z,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = 0)
    elseif name == "nuts"
        chains = sample_nuts(target; kw...)
        return (chains = chains, log_evidence = NaN,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = 0)
    elseif name == "ofti"
        # OFTI rejection sampling — relative-astrometry-only orbits,
        # no MCMC chain quality metrics to report.
        chains = ofti_sample(target; kw...)
        return (chains = chains, log_evidence = NaN,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = 0)
    elseif name == "ensemble" || name == "ess"
        # Both return a bare MCMCChains.Chains, like ofti. Single temperature,
        # no evidence estimate.
        chains = _SAMPLER_FNS[name] === sample_ess ?
            sample_ess(target, data; kw...) : sample_ensemble(target; kw...)
        return (chains = chains, log_evidence = NaN,
                 acceptance_within = Float64[], acceptance_swap = Float64[],
                 n_evals = 0)
    elseif name == "map"
        error("`map` is not available through run_job: sample_map returns a " *
              "MAPResult, a point estimate with no chains, and run_job would " *
              "summarise it as a posterior (median + 1/2/3-sigma from one " *
              "point). Use fit_* or run_engine for MAP.")
    else
        error("Unknown sampler: $name. Supported: " *
              join(_KNOWN_SAMPLERS, ", "))
    end
end

const _BIRTH_TYPES = Dict(
    "PriorBirth"          => PriorBirth,
    "InformedBirth"       => InformedBirth,
    "JointInformedBirth"  => JointInformedBirth,
    "DonorBirth"          => DonorBirth,
    "MoMSBirth"           => MoMSBirth,
)

# Normalize a toggleable list of NoiseModel OBJECTS (the Julia route: fit_*,
# `_as_td`) to Vector{NoiseModel}. TransDimConfig's constructor declares
# `toggleable::Vector{<:NoiseModel}`, which neither the `Any[]`/`NoiseModel[]`
# default NOR a JSON empty array (parsed as `JSON3.Array{Union{}}` /
# `Vector{Any}`) satisfies until it's concretely typed. A JSON config names
# models by reference instead (`_resolve_noise_refs`).
function _coerce_noise_models(v)
    isempty(v) && return NoiseModel[]
    all(x -> x isa NoiseModel, v) ||
        throw(ArgumentError("transdim.toggleable must hold NoiseModel objects " *
            "or references (1-based index or `label`) into `noise_models`; " *
            "got $(join(unique(string.(typeof.(collect(v)))), ", "))."))
    return Vector{NoiseModel}(collect(v))
end

function _coerce_exclusion_groups(v)
    isempty(v) && return Vector{NoiseModel}[]
    return [_coerce_noise_models(g) for g in v]
end

# ---- JSON references into `noise_models` ------------------------------
# `transdim.toggleable` and `transdim.noise_exclusion_groups` name entries of
# the top-level `noise_models` array by 1-based index or by the entry's
# optional `label`:
#
#   "noise_models": [{"kind": "MaternGP", "channel": "phot",
#                     "instruments": ["TESS"], "label": "tess_matern"}, ...],
#   "transdim": {"toggleable": ["tess_matern", 2],
#                "noise_exclusion_groups": [["tess_matern", 2]]}
#
# The same resolver serves the schema validator (errors collected) and
# `_build_transdim` (errors thrown), so the two cannot disagree.

# label => index over the entries that carry a `label`; problems go to `errs`.
function _noise_labels!(errs, nm_cfg)
    labels = Dict{String, Int}()
    for (i, nm) in enumerate(nm_cfg)
        (nm isa AbstractDict && _has(nm, :label)) || continue
        l = _get(nm, :label)
        if !(l isa AbstractString)
            push!(errs, "noise_models[$i].label must be a string; got $(repr(l))")
        elseif haskey(labels, String(l))
            push!(errs, "noise_models label \"$l\" is used by noise_models" *
                        "[$(labels[String(l)])] and [$i]; labels must be unique")
        else
            labels[String(l)] = i
        end
    end
    return labels
end

# One reference -> its index, or the error message as a String.
function _resolve_noise_ref(ref, n::Int, labels, at::String)
    if ref isa AbstractString
        j = get(labels, String(ref), nothing)
        j === nothing || return j
        known = isempty(labels) ? "no entry has a `label`" :
                "labels: " * join(sort!(collect(keys(labels))), ", ")
        return "$at = \"$ref\": no noise_models entry has that label ($known)"
    elseif ref isa Real && !(ref isa Bool) && isinteger(ref)
        j = Int(ref)
        1 <= j <= n || return "$at = $j is out of range: noise_models has $n " *
                              "entr$(n == 1 ? "y" : "ies"), so valid indices are 1..$n"
        return j
    end
    return "$at must be a 1-based integer index into noise_models or a " *
           "noise_models `label`; got $(repr(ref))"
end

# (toggleable indices, exclusion groups as index vectors, errors), or `nothing`
# when the block holds NoiseModel objects (the Julia route) or nothing at all.
function _resolve_noise_refs(td, nm_cfg)
    errs = String[]
    tog_raw = _get(td, :toggleable; default = Any[])
    grp_raw = _get(td, :noise_exclusion_groups; default = Any[])
    if !(tog_raw isa AbstractVector)
        push!(errs, "transdim.toggleable must be an array; got $(repr(tog_raw))")
        return (Int[], Vector{Int}[], errs)
    end
    if !(grp_raw isa AbstractVector && all(g -> g isa AbstractVector, grp_raw))
        push!(errs, "transdim.noise_exclusion_groups must be an array of arrays; " *
                    "got $(repr(grp_raw))")
        return (Int[], Vector{Int}[], errs)
    end
    tog = collect(Any, tog_raw)
    grps = [collect(Any, g) for g in grp_raw]
    refs = vcat(tog, grps...)
    isempty(refs) && return nothing
    nobj = count(r -> r isa NoiseModel, refs)
    nobj == length(refs) && return nothing
    if nobj > 0
        push!(errs, "transdim.toggleable/noise_exclusion_groups mix NoiseModel " *
                    "objects with references into noise_models; use one or the other")
        return (Int[], Vector{Int}[], errs)
    end
    if nm_cfg === nothing || isempty(nm_cfg)
        push!(errs, "transdim.toggleable/noise_exclusion_groups reference " *
                    "noise_models entries, but there is no `noise_models` array")
        return (Int[], Vector{Int}[], errs)
    end
    n = length(nm_cfg)
    labels = _noise_labels!(String[], nm_cfg)   # its own errors: the noise_models check
    tog_idx = Int[]
    for (k, r) in enumerate(tog)
        j = _resolve_noise_ref(r, n, labels, "transdim.toggleable[$k]")
        j isa String && (push!(errs, j); continue)
        j in tog_idx ? push!(errs, "transdim.toggleable[$k]: noise_models[$j] listed twice") :
                       push!(tog_idx, j)
    end
    grp_idx = Vector{Int}[]
    for (gi, g) in enumerate(grps)
        idx = Int[]
        for (k, r) in enumerate(g)
            j = _resolve_noise_ref(r, n, labels, "transdim.noise_exclusion_groups[$gi][$k]")
            j isa String && (push!(errs, j); continue)
            j in tog_idx || push!(errs, "transdim.noise_exclusion_groups[$gi] references " *
                "noise_models[$j], which is not in transdim.toggleable (a group holds " *
                "toggleable models; an always-on model cannot be switched off)")
            j in idx ? push!(errs, "transdim.noise_exclusion_groups[$gi]: noise_models[$j] " *
                                   "listed twice") : push!(idx, j)
        end
        length(g) >= 2 || push!(errs, "transdim.noise_exclusion_groups[$gi] has " *
            "$(length(g)) member(s); a group needs at least 2")
        push!(grp_idx, idx)
    end
    return (tog_idx, grp_idx, errs)
end

function _validate_noise_refs!(errs, td, nm_cfg)
    r = _resolve_noise_refs(td, nm_cfg)
    r === nothing || append!(errs, r[3])
    return nothing
end

# Whether a job's `transdim` block switches noise models (toggleable given, or
# `noise: true`). Such a job builds its noise models in trans-dim mode: two
# competing GPs on one light curve are the point of the menu, and its exclusion
# groups (checked by `validate_noise_coactivity`) keep them apart.
function _job_transdim_noise(cfg)
    td = _get(cfg, :transdim; default = nothing)
    (td === nothing || td === false || !(td isa AbstractDict)) && return false
    Bool(_get(td, :noise; default = false)) && return true
    tog = _get(td, :toggleable; default = Any[])
    return tog isa AbstractVector && !isempty(tog)
end

# Shared by job validation and the direct builder; JSON booleans are not weights.
_valid_informed_weight(w) =
    w isa Real && !(w isa Bool) && isfinite(w) && 0 <= w <= 1

function _transdim_offset_shift(td_cfg)
    flag = td_cfg === nothing || td_cfg === false ? true :
        _get(td_cfg, :offset_shift; default = true)
    flag isa Bool || throw(ArgumentError("transdim.offset_shift must be a bool"))
    return flag
end

"""
    _build_transdim(td_cfg; menu = nothing, noise_models = nothing,
                    noise_models_cfg = nothing) -> TransDimConfig

The trans-dim block of a job config. Its noise menu comes from one of:

- a `noise_menu` block (`menu`): the server-built menu defines the toggleable
  set and the exclusion groups, and the block must not set either;
- references into the job's `noise_models` array: `toggleable` and
  `noise_exclusion_groups` hold 1-based indices or `label`s of its entries,
  resolved against `noise_models` -- the run's `params.config.noise_models`,
  so the TransDimConfig holds the very objects the sampler matches by identity
  (`noise_models_cfg` is the raw JSON array, for the labels);
- NoiseModel objects (the Julia route), used as given.

`noise` defaults to true when the block lists toggleable models or a menu is
given: switchable models with switching off is never what a config means.
With `noise_models` given, co-activity the likelihood cannot score is refused
(`validate_noise_coactivity`).

Without `birth_strategies`, planet proposals mix `PriorBirth` with RV-only
`InformedBirth` in equal shares. `informed_weight` sets the latter's share
(a number in [0, 1], default 0.5) only when `birth_strategies` is absent.
An explicit strategy list and its `birth_weights` are used as given;
`JointInformedBirth` must be listed to use photometric BLS proposals.
The sampler's `informed_birth_fraction` kwarg overrides the informed share.
`offset_shift` is a boolean (default true), forwarded to `transdim_pt_emcee`
to preserve the weighted RV means during planet births and deaths.
"""
function _build_transdim(td_cfg; menu = nothing, noise_models = nothing,
                         noise_models_cfg = nothing, params = nothing, menu_cfg = nothing)
    _transdim_offset_shift(td_cfg)
    informed_weight = _has(td_cfg, :informed_weight) ?
        _get(td_cfg, :informed_weight) : 0.5
    _valid_informed_weight(informed_weight) || throw(ArgumentError(
        "transdim.informed_weight must be a number in [0, 1]"))
    explicit_births = _has(td_cfg, :birth_strategies)
    bstr = String.(_get(td_cfg, :birth_strategies;
                       default = ["PriorBirth", "InformedBirth"]))
    strategies = BirthStrategy[]
    for s in bstr
        if s == "PosteriorInformedBirth"
            params === nothing && throw(ArgumentError("birth posterior fitting requires params"))
            sources = _get(td_cfg,:birth_posterior;default=nothing)
            sources === nothing && throw(ArgumentError("PosteriorInformedBirth requires transdim.birth_posterior"))
            mapping = Dict(String(k)=>String(v) for (k,v) in pairs(
                _get(td_cfg,:birth_posterior_mapping;default=Dict())))
            draws=Dict(k=>v for (k,v) in pairs(sources)
                if string(k) ∉ ("nuisance","death_posterior"))
            nuisance=_get(sources,:nuisance;default=nothing)
            death_posterior=_get(sources,:death_posterior;default=nothing)
            push!(strategies,PosteriorInformedBirth(params,draws;mapping,nuisance,death_posterior))
        else
            push!(strategies,_BIRTH_TYPES[s]())
        end
    end
    weights = explicit_births ?
        Float64.(_get(td_cfg, :birth_weights; default = ones(length(strategies)))) :
        Float64[1 - informed_weight, informed_weight]
    # With a `noise_menu` block, the toggleable set + exclusion groups come from
    # the SERVER-BUILT menu (same NoiseModel objects as params.config.noise_models
    # — identity matters downstream). A config that sets both is contradictory:
    # hard error, not silent override.
    if menu !== nothing
        (isempty(_get(td_cfg, :toggleable; default = [])) &&
         isempty(_get(td_cfg, :noise_exclusion_groups; default = []))) || error(
            "`transdim.toggleable`/`transdim.noise_exclusion_groups` cannot be " *
            "set together with a `noise_menu` block — the menu defines both.")
        toggleable, groups = menu.toggleable, menu.exclusion_groups
    else
        refs = _resolve_noise_refs(td_cfg,
                   noise_models_cfg !== nothing ? noise_models_cfg : noise_models)
        if refs === nothing
            # Coerce the value (not just the default): a config that passes
            # `toggleable: []` delivers an empty JSON3.Array, which still
            # isn't a Vector{<:NoiseModel}.
            toggleable = _coerce_noise_models(_get(td_cfg, :toggleable; default = NoiseModel[]))
            groups = _coerce_exclusion_groups(
                _get(td_cfg, :noise_exclusion_groups; default = Vector{NoiseModel}[]))
        else
            tog_idx, grp_idx, errs = refs
            isempty(errs) || throw(ArgumentError(join(errs, "; ")))
            noise_models === nothing && throw(ArgumentError(
                "transdim.toggleable/noise_exclusion_groups reference noise_models " *
                "entries, which are resolved against the run's noise models; " *
                "pass NoiseModel objects here instead"))
            (noise_models_cfg === nothing ||
             length(noise_models_cfg) == length(noise_models)) || error(
                "noise_models: $(length(noise_models_cfg)) entries in the config " *
                "but $(length(noise_models)) built models")
            toggleable = NoiseModel[noise_models[j] for j in tog_idx]
            groups = Vector{NoiseModel}[NoiseModel[noise_models[j] for j in g]
                                        for g in grp_idx]
        end
    end
    mi = menu_cfg === nothing ? nothing : _get(menu_cfg,:init_state;default=nothing)
    ti = _get(td_cfg,:noise_init_state;default=nothing)
    mi !== nothing && ti !== nothing && throw(ArgumentError(
        "set noise_menu.init_state or transdim.noise_init_state, not both"))
    posterior_settings=map((:state_posterior,:state_posterior_weight),(nothing,0.5)) do key,default
        tdkey=Symbol("noise_",key)
        mv=menu_cfg === nothing ? nothing : _get(menu_cfg,key;default=nothing)
        tv=_get(td_cfg,tdkey;default=nothing)
        mv !== nothing && tv !== nothing && throw(ArgumentError(
            "set noise_menu.$key or transdim.$tdkey, not both"))
        mv === nothing ? (tv === nothing ? default : tv) : mv
    end
    td = TransDimConfig(
        noise_init_state = mi === nothing ? ti : mi,
        noise_state_posterior = posterior_settings[1],
        noise_state_posterior_weight = posterior_settings[2],
        max_kplanet       = Int(_get(td_cfg, :max_kplanet; required = true)),
        birth_strategies  = strategies,
        birth_weights     = weights,
        transdim_fraction = Float64(_get(td_cfg, :transdim_fraction; default = 0.3)),
        planets           = Bool(_get(td_cfg, :planets; default = true)),
        noise             = Bool(_get(td_cfg, :noise;
                                      default = menu !== nothing || !isempty(toggleable))),
        toggleable        = toggleable,
        noise_exclusion_groups = groups,
    )
    noise_models === nothing || (_check_td_coactivity(td, noise_models); _noise_initial_members(td,noise_models))
    return td
end

# `validate_noise_coactivity` for a TransDimConfig over `noise_models`. With
# noise switching off, every model is always on.
function _check_td_coactivity(td::TransDimConfig, noise_models)
    pos(nm) = findfirst(m -> m === nm, noise_models)
    tog = td.noise ? Int[j for j in (pos(m) for m in td.toggleable) if j !== nothing] : Int[]
    grps = td.noise ? [Int[j for j in (pos(m) for m in g) if j !== nothing]
                       for g in td.noise_exclusion_groups] : Vector{Int}[]
    validate_noise_coactivity(noise_models, tog, grps)
    return nothing
end

# =====================================================================
# Plot dispatch
# =====================================================================

"""
    _png_mtimes(plots_root) -> Dict{path, mtime}

Snapshot of every PNG already under a run's `plots/` tree, taken immediately
before rendering. The figure manifests are built by scanning that tree, so
without a snapshot a run into a non-empty `output_dir` reports the PREVIOUS
run's leftovers as its own -- a run asking for one figure coming back with
three. Comparing each file against its own earlier mtime, rather than
against `time()`, needs no slack for filesystems whose mtime is coarser than
the wall clock: back-to-back calls a second apart still separate cleanly.
"""
function _png_mtimes(plots_root::AbstractString)
    seen = Dict{String, Float64}()
    isdir(plots_root) || return seen
    for (root, _, files) in walkdir(plots_root), f in files
        endswith(f, ".png") || continue
        full = joinpath(root, f)
        try; seen[full] = stat(full).mtime; catch; end
    end
    return seen
end

"""Did this call create or rewrite `full`? Unstattable ⇒ keep it."""
_is_fresh_png(full, before) = !haskey(before, full) ||
    (try stat(full).mtime != before[full] catch; true end)

_re_escape(s) = replace(String(s), r"([.\\^$|?*+()\[\]{}])" => s"\\\1")

"""
    _glob_regex(pattern) -> Regex

Compile one of the `summary["plots"]` patterns. `*` matches within a single
path segment and never crosses `/`, so `posteriors/raw/*.png` does NOT match
`posteriors/raw/planets/raw_a_k1.png` — which is exactly how several of these
patterns came to name files no run has ever produced.
"""
_glob_regex(pattern) =
    Regex("^" * join((_re_escape(p) for p in split(String(pattern), '*')), "[^/]*") * raw"$")

"""
    _warn_unmatched_plot_patterns(patterns, figs)

Each branch of `_dispatch_plot` hand-writes the glob describing what it just
wrote, and those strings drift from the writers they describe: `rv_phased_K*`,
`pm_phased_*_K*` and the three `posteriors/<kind>/*` entries all advertised
paths that matched nothing, for as long as they existed. Nothing caught it
because `summary["figures"]` is scanned off disk and looked perfectly healthy
next to them.

So check the advertised patterns against the figures this run actually wrote,
and say so when one matches nothing. Warn only -- a kind whose every attempt
was caught and swallowed legitimately produces no file, and that is worth a
line in the log but never worth failing a finished fit over.
"""
function _warn_unmatched_plot_patterns(patterns, figs)
    isempty(figs) && return nothing          # nothing rendered; nothing to check
    keys_ = collect(keys(figs))
    for pat in patterns
        stem = replace(String(pat), r"\.png$" => "")
        rx = _glob_regex(stem)
        any(k -> occursin(rx, replace(k, '\\' => '/')), keys_) && continue
        @warn "plot pattern in `summary[\"plots\"]` matched no figure this run \
               wrote -- it is probably stale relative to the writer" pattern = pat
    end
    return nothing
end

"""
    _auto_plot_kinds(chains, params, data; result=nothing) -> Vector{String}

The plot set `"auto"` stands for, chosen from what is actually in `data` --
and, for the ladder diagnostics, from what the engine returned: they are
drawn from `result.ladder`, which only the tempered ensemble samplers have.

Extracted so `_make_plots` can EXPAND "auto" into concrete names before it
loops. Previously the whole set was dispatched from inside `_dispatch_plot`,
which meant that one call returned a `Vector{String}` where every other call
returns a single name or `nothing` -- and `_make_plots` `push!`ed the result
into a `Vector{String}`, so `plots = ["auto"]` threw MethodError every single
time, for `run_job` as much as for `fit_*`. The figures were already written
by then and the throw is caught as a warning, so the only symptom was a stack
trace beside a summary cheerfully reporting 28 figures.

Expanding up front also means the progress bar counts real plots instead of
sitting at 1/1 for the whole render.
"""
function _auto_plot_kinds(chains, params, data; result = nothing)
    kinds = String["corner", "posteriors_raw", "posteriors_parameters",
                   "posteriors_histograms", "traces_grouped"]
    _ladder_of(result) !== nothing && append!(kinds, ["ladder_rates", "beta_ladder"])
    :n_planets in Set(names(chains, :parameters)) && push!(kinds, "transdim_occupancy")
    n_rv(data) > 0           && append!(kinds, ["rv_timeseries", "rv_phasefold"])
    # RV against the activity indicators, whenever an RV instrument carries any
    (n_rv(data) > 0 && !isempty(data.indicators)) && push!(kinds, "rv_activity_corr")
    # component decomposition adds over the timeseries only with multiple
    # model pieces — ≥2 planets or a smooth (GP/AGP) activity curve.
    (n_rv(data) > 0 && (params.config.max_kplanet ≥ 2 ||
        any(nm -> nm isa ActivityGP || nm isa CovarianceNoise,
            params.config.noise_models))) && push!(kinds, "rv_components")
    n_phot(data) > 0         && append!(kinds, ["pm_timeseries", "pm_phasefold"])
    data.relastrom !== nothing && append!(kinds, ["relastrom_timeseries",
                                                   "relastrom_residuals"])
    # Not inside the relastrom branch, for the reason above: any
    # astrometry determines a sky-plane orbit.
    has_astrometry(data)      && push!(kinds, "orbit_skyplane")
    data.iad      !== nothing && append!(kinds, ["iad_residuals",
                                                   "epoch_astrometry_orbit",
                                                   "astrometry_model"])
    data.hgca     !== nothing && push!(kinds, "hgca_pm_residuals")
    data.g23h     !== nothing && push!(kinds, "g23h_residuals")
    data.gost     !== nothing && push!(kinds, "pm_anomaly")
    (n_rv(data) > 0 && data.iad !== nothing) && push!(kinds, "rv_phasefold_astrom_sky")
    n_phot(data) > 0 && append!(kinds, ["ttv_oc", "transit_overlay"])
    isempty(data.transit_times) || push!(kinds, "ttv_oc")
    any(has_any_rm, params.config.planet_modes) && push!(kinds, "rm_anomaly")
    if any(nm -> nm isa ActivityGP, params.config.noise_models)
        push!(kinds, "activity_gp_latent")
        push!(kinds, "activity_gp_decomposition")
    end
    return unique(kinds)
end

# The `noise_menu` block -> `default_noise_menu(data; indicators, include_*)`.
# Shared by the model build and by the occupancy plot's labels, so both see the
# same menu members in the same order.
function _noise_menu_from_cfg(menu_cfg, data)
    provided = sort!(collect(keys(data.indicators)))
    sel = String.(collect(_get(menu_cfg, :indicators; default = provided)))
    bad = setdiff(sel, provided)
    isempty(bad) || error(
        "noise_menu.indicators $(bad) not present in the RV data " *
        "(provided channels: $(provided))")
    mkw = Dict{Symbol, Any}()
    for k in (:include_matern, :include_studentt, :include_harmonic,
              :include_ad_ffprime, :include_nightly, :include_activity_gp)
        v = _get(menu_cfg, k; default = nothing)
        v === nothing || (mkw[k] = Bool(v))
    end
    return default_noise_menu(data; indicators = sel, mkw...)
end

# Labels of the toggleable noise models in `noise_active_<i>` order, for the
# occupancy plot: the `label` of each referenced `noise_models` entry (else its
# type label with instrument scope), or the members of a `noise_menu`. `nothing`
# when the job has no toggleable noise models, or when they are given as Julia
# objects, which the plot then numbers.
function _occupancy_noise_labels(cfg, params, data)
    td = _get(cfg, :transdim; default = nothing)
    (td === nothing || td === false) && return nothing
    menu_cfg = _get(cfg, :noise_menu; default = nothing)
    if menu_cfg !== nothing
        return String[_noise_model_label_scoped(m)
                      for m in _noise_menu_from_cfg(menu_cfg, data).toggleable]
    end
    nm_cfg = _get(cfg, :noise_models; default = nothing)
    (nm_cfg === nothing || isempty(nm_cfg)) && return nothing
    refs = _resolve_noise_refs(td, nm_cfg)
    refs === nothing && return nothing
    tog_idx, _, errs = refs
    isempty(errs) || return nothing
    built = params === nothing ? nothing : params.config.noise_models
    function lab_of(j)
        lab = _get(nm_cfg[j], :label; default = nothing)
        lab === nothing || return String(lab)
        (built !== nothing && j <= length(built)) && return _noise_model_label_scoped(built[j])
        return String(_get(nm_cfg[j], :kind; required = true))
    end
    return String[lab_of(j) for j in tog_idx]
end

"""
    _job_fontsizes(cfg) -> NamedTuple

The font sizes a job config sets: the `FONT_SIZE_KEYS` (`labelsize`,
`ticklabelsize`, `legendsize`, `titlesize`, `annotationsize`) present in
`output.plot_kwargs`, in points. They apply to every figure the job draws,
the post-fit PPC and detection-limit figures included. A size that is not a
positive number throws `ArgumentError`.
"""
function _job_fontsizes(cfg)
    pk = _get(_get(cfg, :output; default = Dict()), :plot_kwargs; default = Dict())
    pk isa AbstractDict || return NamedTuple()
    set = Pair{Symbol,Float64}[]
    for k in FONT_SIZE_KEYS
        v = _get(pk, k; default = nothing)
        s = _check_fontsize(k, v)
        s === nothing || push!(set, k => s)
    end
    return NamedTuple(set)
end

function _make_plots(cfg, chains, params, data, out_dir; result = nothing)
    return _with_fontsizes(_job_fontsizes(cfg)) do
        _make_plots_sized(cfg, chains, params, data, out_dir; result)
    end
end

function _make_plots_sized(cfg, chains, params, data, out_dir; result = nothing)
    out_cfg = _get(cfg, :output; default = Dict())
    plot_list = _get(out_cfg, :plots; default = String[])
    plot_kwargs_raw = _get(out_cfg, :plot_kwargs; default = Dict())
    # Font sizes are in force for the whole set (`_make_plots`), not passed on.
    plot_kwargs = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in plot_kwargs_raw
                                    if !(Symbol(k) in FONT_SIZE_KEYS))

    # Top-level `output.save_pdf` toggle: when true, every plot saves a
    # `.pdf` companion next to its `.png`. Default is PNG only — PDF is
    # opt-in via this single flag so users don't have to thread the
    # toggle through `output.plot_kwargs` per-plot. An explicit
    # `plot_kwargs.save_pdf` still wins (per-plot override).
    save_pdf_global = Bool(_get(out_cfg, :save_pdf; default = false))
    INSTRUMENT_NAMES[] = Dict{String,String}(String(k) => String(v) for (k, v) in
                                             _get(out_cfg, :instrument_names; default = Dict()))
    ASTROMETRY_NAMES[] = Dict{String,String}(String(k) => String(v) for (k, v) in
                                             _get(out_cfg, :astrometry_names; default = Dict()))
    haskey(plot_kwargs, :save_pdf) || (plot_kwargs[:save_pdf] = save_pdf_global)
    # Gaia RVS markers translucent (error bars at half) only when asked for
    (!haskey(plot_kwargs, :gaia_rv_alpha) && _has(out_cfg, :gaia_rv_alpha)) &&
        (plot_kwargs[:gaia_rv_alpha] = _get(out_cfg, :gaia_rv_alpha))
    # Display binning of the phase folds is OFF by default: every plot draws the
    # data it fitted. `output.bin_plots = true` turns it on for the RV and transit
    # phase folds; `output.bin_target` (points per phase bin) sizes the bins. The
    # epoch-astrometry figures always draw one line per Gaia FoV transit and per
    # Hipparcos orbit (`IAD_NORMAL_POINT_GAP`); `output.bin_gap` (days) sets that
    # gap, 0 draws every abscissa. A per-plot `plot_kwargs` entry still wins.
    (!haskey(plot_kwargs, :normal_point_gap) && _has(out_cfg, :bin_gap)) &&
        (plot_kwargs[:normal_point_gap] = Float64(_get(out_cfg, :bin_gap)))
    if Bool(_get(out_cfg, :bin_plots; default = false))
        haskey(plot_kwargs, :bin) || (plot_kwargs[:bin] = true)
        bt = _get(out_cfg, :bin_target; default = nothing)
        (bt === nothing || haskey(plot_kwargs, :bin_target)) || (plot_kwargs[:bin_target] = Int(bt))
    end
    # The occupancy plot names the noise models by their labels (else "model i").
    nl_auto = !haskey(plot_kwargs, :noise_labels)
    if !nl_auto
        plot_kwargs[:noise_labels] = String.(collect(plot_kwargs[:noise_labels]))
    else
        nl = try
            _occupancy_noise_labels(cfg, params, data)
        catch err
            @warn "occupancy plot: noise-model labels not resolved; numbering them" err
            nothing
        end
        nl === nothing || (plot_kwargs[:noise_labels] = nl)
    end

    # All figures live under `out_dir/plots/` (models, transdim, posteriors,
    # traces). The figures manifest is built by scanning this tree afterwards.
    plots_dir = joinpath(out_dir, "plots"); mkpath(plots_dir)
    nw_eff = _ensemble_n_walkers(cfg, params)   # per-walker trace de-interleave
    # Expand "auto" here so the loop -- and the progress bar -- see real plot
    # names. Rendering 28 figures takes a minute, and before this the sampler
    # bar hit 100% and the caller then sat in silence with no indication that
    # anything was still happening.
    expanded = String[]
    for pn in plot_list
        String(pn) == "auto" ? append!(expanded, _auto_plot_kinds(chains, params, data; result)) :
                               push!(expanded, String(pn))
    end
    expanded = unique(expanded)

    generated = String[]
    pb = ProgressBar("plots"; total = length(expanded),
                      enabled = Bool(_get(out_cfg, :show_progress; default = true)))
    # These figures are written and dropped, so tear each scene down as soon
    # as it is on disk instead of leaving it to Makie's finalizer -- which
    # runs `free` inside `@async` and races itself when several are in flight
    # (see `_release_scene!`). Restored in the `finally` so an interactive
    # session that calls a plot function directly is unaffected.
    _prev_release = _RELEASE_SCENES[]
    _RELEASE_SCENES[] = true
    _PLOT_KW_SEEN[] = Set{Symbol}()       # filled by `_kw_for`
    seen_kw = Set{Symbol}()
    _prev_release_mem = _RELEASE_MEMORY[]
    _RELEASE_MEMORY[] = _large_chain(chains)     # see `_RELEASE_MEMORY`
    _RELEASED_AT[] = Base.gc_bytes()
    try
    for (i, plot_name) in enumerate(expanded)
        update!(pb; n_done = i - 1, fields = (:now => String(plot_name),))
        try
            fname = _dispatch_plot(String(plot_name), chains, params, data,
                                     plots_dir, plot_kwargs; n_walkers = nw_eff,
                                     result = result)
            # `auto` dispatches a whole SET and returns the Vector{String} of
            # what it produced; every other kind returns one name or nothing.
            # `push!` on the vector case threw MethodError -- Vector{String}
            # into Vector{String} -- so `plots = ["auto"]` always failed here.
            # The figures themselves were already on disk by then, and the
            # throw is caught as a warning below, so the only visible symptom
            # was a stack trace and an empty `plots` list next to a summary
            # reporting 28 figures.
            if fname isa AbstractVector
                append!(generated, String.(fname))
            elseif fname !== nothing
                push!(generated, String(fname))
            end
        catch err
            @warn "Plot `$plot_name` failed" exception = (err, catch_backtrace())
        end
        # A figure's garbage (its scene, its draws, its band matrix) is dead once
        # its file is written, but the collector runs on its own schedule, and
        # across the set the heap grew by gigabytes of it before a collection.
        # For a large chain, collect between figures once enough is allocated
        # (`_save_plot` checks after each file, this after each kind), so the
        # stage peaks near its largest figure instead of at a sum of several.
        _RELEASE_MEMORY[] && _release_memory_if_due()
    end
    finally
        _RELEASE_SCENES[] = _prev_release
        _RELEASE_MEMORY[] = _prev_release_mem
        seen_kw = something(_PLOT_KW_SEEN[], seen_kw)
        _PLOT_KW_SEEN[] = nothing
    end
    update!(pb; n_done = length(expanded), fields = (:now => "done",))
    finish!(pb)
    # Each figure now takes only the `plot_kwargs` it knows (`_kw_for`), so a
    # misspelt key no longer throws -- say so instead of dropping it silently.
    unused = sort!([String(k) for k in keys(plot_kwargs)
                    if k !== :save_pdf && k !== :bin && !(k === :noise_labels && nl_auto) &&
                       !(k in seen_kw)])
    isempty(unused) || @warn "plot_kwargs ignored: no figure rendered in this " *
        "run accepts them (misspelt, or meant for a plot not drawn)" keys = unused
    return generated
end

# Keys of `plot_kwargs` some figure rendered in this `_make_plots` call named
# explicitly -- anything left over is reported, since no figure used it.
const _PLOT_KW_SEEN = Ref{Union{Nothing, Set{Symbol}}}(nothing)

"""
    _kw_for(f, kw; forwards_to=(), except=(:output, :filename)) -> NamedTuple

The part of `plot_kwargs` that plot function `f` accepts.

`plot_kwargs` is ONE dict shared by every figure in a run, and each plot
function takes a different set of keywords. Splatted whole, a key one
function lacks threw a MethodError: `n_draws` (orbit_skyplane) cost the
`iad_residuals` figure, and the documented example `{bf_cutoff,
subtract_gp}` cost `pm_timeseries` and every astrometry figure.

A function that slurps `kwargs...` gets everything -- unless it only
forwards them: name the receivers in `forwards_to` and it gets the keys
they declare (`plot_ttv_oc` hands its slurp to `plot_ttv_diagram`, which
throws on anything else). `except` drops keys the BRANCH sets itself, which
would otherwise be passed twice; per-planet branches add `:planet` /
`:planet_idx`, and nothing else withholds them.
"""
function _kw_for(f, kw; forwards_to = (), except = (:output, :filename))
    named = Set{Symbol}()
    slurps = false
    for g in (f, forwards_to...), m in methods(g), k in Base.kwarg_decl(m)
        endswith(String(k), "...") ? (slurps |= g === f && isempty(forwards_to)) :
                                     push!(named, k)
    end
    keep = [k for k in keys(kw) if !(k in except) && (slurps || k in named)]
    seen = _PLOT_KW_SEEN[]
    seen === nothing || union!(seen, (k for k in keep if k in named))
    return (; (k => kw[k] for k in keep)...)
end

"""
    _if_written(f, name, pattern, out_dir) -> pattern or nothing

Run the figure `f()` and publish `pattern` only if a file matching it was
WRITTEN. A figure with nothing to draw -- a slot with no orbit, or one a
trans-dim chain never activates -- writes nothing, and a pattern published
for nothing is reported as stale by `_warn_unmatched_plot_patterns`. Judged
from the files, not the returned figure: some functions bail out after
building their axes. A failure is logged, not rethrown.
"""
function _if_written(f, name, pattern::AbstractString, out_dir)
    before = _png_mtimes(out_dir)
    try
        f()
    catch err
        @warn "$name failed" exception = err
    end
    isdir(out_dir) || return nothing
    rx = _glob_regex(replace(pattern, r"\.png$" => ""))
    for (root, _, files) in walkdir(out_dir), fl in files
        endswith(fl, ".png") || continue
        full = joinpath(root, fl)
        key = replace(splitext(relpath(full, out_dir))[1], '\\' => '/')
        occursin(rx, key) && _is_fresh_png(full, before) && return pattern
    end
    return nothing
end

"""
    _per_planet(f, name, pattern, out_dir, max_k) -> pattern or nothing

`_if_written` over the per-companion figure `f(k)` for every slot; one
slot failing does not cost the others.
"""
_per_planet(f, name, pattern::AbstractString, out_dir, max_k::Int) =
    _if_written(name, pattern, out_dir) do
        for k in 1:max_k
            try
                f(k)
            catch err
                @warn "$name K$k failed" exception = err
            end
        end
    end

function _dispatch_plot(name, chains, params, data, out_dir, kw; n_walkers=nothing,
                        result=nothing)
    if name == "rv_timeseries"
        n_rv(data) > 0 || return nothing
        # SB2 double-lined fit → component-colored timeseries with both the
        # primary (K_A + planet) and secondary (−K_B) model curves.
        if _is_sb2_data(data)
            plot_rv_sb2_timeseries(chains, params, data; output = out_dir,
                                    _kw_for(plot_rv_sb2_timeseries, kw)...)
            return "models/rv_sb2_timeseries.png"
        end
        plot_rv_timeseries(chains, params, data; output = out_dir, _kw_for(plot_rv_timeseries, kw)...)
        return "models/rv_timeseries.png"
    elseif name == "rv_components"
        n_rv(data) > 0 || return nothing
        # For SB2 the component-split IS the timeseries view; reuse it.
        if _is_sb2_data(data)
            plot_rv_sb2_timeseries(chains, params, data; output = out_dir,
                                    _kw_for(plot_rv_sb2_timeseries, kw)...)
            return "models/rv_sb2_timeseries.png"
        end
        plot_rv_components(chains, params, data; output = out_dir, _kw_for(plot_rv_components, kw)...)
        return "models/rv_components.png"
    elseif name == "rv_phasefold"
        n_rv(data) > 0 || return nothing
        return _per_planet("rv_phasefold", "models/RV_phasefold_K*.png", out_dir,
                           params.config.max_kplanet) do k
            has_rv(params.config.planet_modes[k]) || return nothing
            plot_rv_phasefold(chains, params, data; planet = k, output = out_dir,
                _kw_for(plot_rv_phasefold, kw; except = (:output, :filename, :planet))...)
        end
    elseif name == "rv_activity_corr"
        (n_rv(data) > 0 && !isempty(data.indicators)) || return nothing
        figs = plot_rv_activity_corr(chains, params, data; output = out_dir,
                                     _kw_for(plot_rv_activity_corr, kw)...)
        isempty(figs) && return nothing
        return "models/RV_activity_corr_*.png"
    elseif name == "pm_timeseries"
        n_phot(data) > 0 || return nothing
        plot_pm_timeseries(chains, params, data; output = out_dir, _kw_for(plot_pm_timeseries, kw)...)
        return "models/pm_timeseries_*.png"
    elseif name == "pm_phasefold"
        n_phot(data) > 0 || return nothing
        return _per_planet("pm_phasefold", "models/Transit_phasefold_K*_*.png", out_dir,
                           params.config.max_kplanet) do k
            # transiting slots only: an RV-only slot has no transit to fold
            has_pm(params.config.planet_modes[k]) || return nothing
            plot_pm_phasefold(chains, params, data; planet = k, output = out_dir,
                _kw_for(plot_pm_phasefold, kw; except = (:output, :filename, :planet))...)
        end
    elseif name == "orbit_skyplane"
        # The orbit is traced from the CHAINS -- _theta_from_chain_row ->
        # _planet_orbit -> _trace_orbit. `data.relastrom` is touched in exactly
        # one place inside the plot, to overlay observed points on top of it.
        # Gating on relastrom therefore withheld the figure from every
        # IAD-only fit, whose sky-plane orbit IS the whole content of an
        # astrometric solution -- and withheld it SILENTLY, so asking for
        # plots=["orbit_skyplane"] looked like it worked and produced nothing.
        # The requirement is an astrometric orbit; the overlay is decoration.
        has_astrometry(data) || return nothing
        return _per_planet("orbit_skyplane", "models/orbit_skyplane_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_orbit_skyplane(chains, params, data; planet_idx = k, output = out_dir,
                _kw_for(plot_orbit_skyplane, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "relastrom_timeseries"
        data.relastrom === nothing && return nothing
        return _per_planet("relastrom_timeseries", "models/relastrom_timeseries_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_relastrom_timeseries(chains, params, data; planet_idx = k, output = out_dir,
                _kw_for(plot_relastrom_timeseries, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "relastrom_residuals"
        data.relastrom === nothing && return nothing
        return _per_planet("relastrom_residuals", "models/relastrom_residuals_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_relastrom_residuals(chains, params, data; planet_idx = k, output = out_dir,
                _kw_for(plot_relastrom_residuals, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "iad_residuals"
        data.iad === nothing && return nothing
        plot_iad_residuals(chains, params, data; output = out_dir, _kw_for(plot_iad_residuals, kw)...)
        return "models/iad_residuals.png"
    elseif name == "astrometry_model"
        # The orbit against every mission's binned abscissae, plus each panel
        # as its own figure (`panels`); all of them match the one pattern.
        data.iad === nothing && return nothing
        return _per_planet(name, "models/astrometry_model_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_astrometry_model(chains, params, data; planet_idx = k,
                                  output = out_dir,
                                  _kw_for(plot_astrometry_model, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "rv_phasefold_astrom_sky"
        # The RV fold over the astrometry_model sky panel, per companion.
        (n_rv(data) > 0 && data.iad !== nothing) || return nothing
        return _per_planet(name, "models/rv_phasefold_astrom_sky_K*.png", out_dir,
                           params.config.max_kplanet) do k
            has_rv(params.config.planet_modes[k]) || return nothing
            plot_rv_phasefold_astrom_sky(chains, params, data; planet_idx = k,
                output = out_dir,
                _kw_for(plot_rv_phasefold_astrom_sky, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "epoch_astrometry_orbit"
        # The sky-plane orbit WITH the data on it. IAD abscissae are 1-D, so
        # orbit_skyplane has nothing to overlay for an IAD-only fit; this is
        # the figure that shows the measurements against the orbit.
        data.iad === nothing && return nothing
        return _per_planet(name, "models/epoch_astrometry_orbit_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_epoch_astrometry_orbit(chains, params, data; planet_idx = k,
                                        output = out_dir,
                                        _kw_for(plot_epoch_astrometry_orbit, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "hgca_pm_residuals"
        data.hgca === nothing && return nothing
        return _per_planet("hgca_pm_residuals", "models/hgca_pm_residuals_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_pm_residuals(chains, params, data; planet_idx = k, output = out_dir,
                _kw_for(plot_pm_residuals, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "g23h_residuals"
        data.g23h === nothing && return nothing
        plot_g23h_residuals(chains, params, data; output = out_dir, _kw_for(plot_g23h_residuals, kw)...)
        return "models/g23h_residuals.png"
    elseif name == "pm_anomaly"
        data.gost === nothing && return nothing
        return _per_planet("pm_anomaly", "models/pm_anomaly_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_pm_anomaly(chains, params, data; planet_idx = k, output = out_dir,
                _kw_for(plot_pm_anomaly, kw; except = (:output, :filename, :planet_idx))...)
        end
    elseif name == "ttv_oc"
        (n_phot(data) > 0 || !isempty(data.transit_times)) || return nothing
        # The transiting planet: the first transiting slot that is ever live
        # (not slot 1 by fiat -- it may be RV-only, or parked), the first with
        # measured transit times when there are any. The perturber: the first
        # other slot live together with it, else none, which gives the
        # data-only O−C (measured per-transit Tc vs the linear ephemeris).
        # Explicit plot_kwargs.planet_a_k / planet_b_k still win.
        ttv_kw = copy(kw)
        modes = params.config.planet_modes
        max_k = params.config.max_kplanet
        present = k -> _planet_present_idx(chains, params, k)
        if !haskey(ttv_kw, :planet_a_k)
            has_tt = k -> transit_time_set(data, k) !== nothing
            a = isempty(data.transit_times) ? nothing :
                findfirst(k -> has_pm(modes[k]) && has_tt(k) && !isempty(present(k)), 1:max_k)
            a === nothing &&
                (a = findfirst(k -> has_pm(modes[k]) && !isempty(present(k)), 1:max_k))
            a === nothing && return nothing
            ttv_kw[:planet_a_k] = a
        end
        if !haskey(ttv_kw, :planet_b_k)
            a = ttv_kw[:planet_a_k]
            b = findfirst(k -> k != a && !isempty(_sorted_intersect(present(k), present(a))),
                          1:max_k)
            ttv_kw[:planet_b_k] = b === nothing ? 0 : b
        end
        # The figure goes to models/, which nothing else creates when ttv_oc is
        # the only plot asked for (a transit-times-only fit).
        mkpath(joinpath(out_dir, "models"))
        return _if_written(name, "models/ttv_oc.png", out_dir) do
            plot_ttv_oc(chains, data, params;
                        filename = joinpath(out_dir, "models", "ttv_oc.png"),
                        _kw_for(plot_ttv_oc, ttv_kw; forwards_to = (plot_ttv_diagram,))...)
        end
    elseif name == "transit_overlay"
        n_phot(data) > 0 || return nothing
        # Every transiting companion, not only the first transiting slot of
        # the layout (which on a trans-dim chain may never be live). Slots
        # without a transit, or never live, draw and write nothing.
        return _per_planet(name, "models/transit_overlay_K*.png", out_dir,
                           params.config.max_kplanet) do k
            plot_transit_overlay_fit(chains, params, data; planet = k, output = out_dir,
                _kw_for(plot_transit_overlay_fit, kw; except = (:output, :filename, :planet))...)
        end
    elseif name == "rm_anomaly"
        # Only for RM-enabled fits (a planet with an *_RM mode).
        any(has_any_rm, params.config.planet_modes) || return nothing
        return _if_written(name, "models/rm_anomaly_K*.png", out_dir) do
            plot_rm(chains, params, data; output = out_dir, _kw_for(plot_rm, kw)...)
        end
    elseif name == "corner"
        # One corner per planet slot and one of the noise model (`plot_corners`),
        # never the all-parameter corner: its n² panels were most of the plot
        # stage's memory. A slot never live, or a model without two noise
        # parameters, writes nothing.
        return _if_written(name, "corner_*.png", out_dir) do
            plot_corners(chains, params; output = out_dir, _kw_for(plot_corners, kw)...)
        end
    elseif name == "trace"
        plot_trace(chains, params; output = out_dir, _kw_for(plot_trace, kw)...)
        return "traces/*.png"
    elseif name == "histograms"
        plot_histograms(chains, params; output = out_dir, _kw_for(plot_histograms, kw)...)
        return "histograms/*.png"
    elseif name == "posteriors"
        plot_posteriors(chains, params; output = out_dir, _kw_for(plot_posteriors, kw)...)
        return "posteriors/*.png"
    elseif name == "transdim_occupancy"
        :n_planets in Set(names(chains, :parameters)) || return nothing
        haskey(kw, :noise_labels) && _PLOT_KW_SEEN[] !== nothing &&
            push!(_PLOT_KW_SEEN[], :noise_labels)
        plot_transdim_occupancy(chains, params;
            output = joinpath(out_dir, "transdim", "occupancy.png"),
            noise_labels = get(kw, :noise_labels, nothing),
            save_pdf = get(kw, :save_pdf, false))
        return "transdim/occupancy.png"
    elseif name == "posteriors_raw"
        :lp in Set(names(chains, :parameters)) || return nothing
        plot_posteriors_raw(chains, params; output = out_dir,
                            save_pdf = get(kw, :save_pdf, false))
        return "posteriors/raw/*/*.png"
    elseif name == "posteriors_parameters"
        :lp in Set(names(chains, :parameters)) || return nothing
        plot_posteriors_parameters(chains, params; output = out_dir,
                            save_pdf = get(kw, :save_pdf, false))
        return "posteriors/parameters/*/*.png"
    elseif name == "posteriors_histograms"
        plot_posteriors_histograms(chains, params; output = out_dir,
                            save_pdf = get(kw, :save_pdf, false))
        return "posteriors/histograms/*/*.png"
    elseif name == "traces_grouped"
        plot_traces_grouped(chains, params; output = out_dir,
                            save_pdf = get(kw, :save_pdf, false), n_walkers = n_walkers)
        return "traces/*.png"
    elseif name == "activity_gp_latent"
        # No-op unless an ActivityGP is configured.
        any(nm -> nm isa ActivityGP, params.config.noise_models) || return nothing
        try
            plot_activity_gp_latent(chains, params, data;
                                       filename = joinpath(out_dir, "activity_gp_latent.png"),
                                       _kw_for(plot_activity_gp_latent, kw)...)
        catch err
            @warn "plot_activity_gp_latent failed" exception = err
            return nothing
        end
        return "activity_gp_latent.png"
    elseif name == "activity_gp_decomposition"
        any(nm -> nm isa ActivityGP, params.config.noise_models) || return nothing
        try
            plot_activity_gp_decomposition(chains, params, data;
                                              filename = joinpath(out_dir, "activity_gp_decomposition.png"),
                                              _kw_for(plot_activity_gp_decomposition, kw)...)
        catch err
            @warn "plot_activity_gp_decomposition failed" exception = err
            return nothing
        end
        return "activity_gp_decomposition.png"
    elseif name == "ladder_rates"
        # Drawn from the engine's result, not the chains: only the tempered
        # ensemble samplers record a ladder history.
        _ladder_of(result) === nothing && return nothing
        return _if_written(name, "betas/rates.png", out_dir) do
            plot_ladder_rates(result; output = out_dir, _kw_for(plot_ladder_rates, kw)...)
        end
    elseif name == "beta_ladder"
        _ladder_of(result) === nothing && return nothing
        return _if_written(name, "betas/beta_ladder.png", out_dir) do
            plot_beta_ladder(result; output = out_dir, _kw_for(plot_beta_ladder, kw)...)
        end
    elseif name == "auto"
        # Kept for any caller that dispatches "auto" directly; `_make_plots`
        # expands it beforehand and never reaches here.
        produced = String[]
        for k in _auto_plot_kinds(chains, params, data; result)
            try
                f = _dispatch_plot(k, chains, params, data, out_dir, kw; n_walkers = n_walkers,
                                   result = result)
                f === nothing || push!(produced, f)
            catch err
                @warn "auto-dispatch plot `$k` failed" exception = err
            end
        end
        return produced
    elseif name in keys(_REMOVED_PLOTS)
        throw(ArgumentError("plot `$name` was removed: " * _REMOVED_PLOTS[name]))
    else
        @warn "Unknown plot kind: $name"
        return nothing
    end
end

# =====================================================================
# Posterior predictive checks
# =====================================================================

function _run_ppc!(cfg, chains, params::Params, data::Data,
                    out_dir::AbstractString, summary::Dict)
    out_cfg = _to_dict(_get(cfg, :output; default = Dict()))
    ppc_enabled = Bool(_get(out_cfg, :ppc; default = true))
    ppc_enabled || return
    iad_fit = _iad_fit_summary(chains, params, data)
    if !(n_rv(data) > 0 || n_phot(data) > 0)
        iad_fit === nothing || _write_ppc_summary!(summary, out_dir, iad_fit)
        return
    end

    n_draws = Int(_get(out_cfg, :ppc_n_draws; default = 500))
    seed = Int(_get(cfg, :seed; default = 1))
    save_pdf = Bool(_get(out_cfg, :save_pdf; default = false))

    try
        ppc = posterior_predictive_check(chains, params, data;
                                          n_draws = n_draws,
                                          rng = MersenneTwister(seed))
        # Figure
        fig_path = joinpath(out_dir, "ppc.png")
        plot_ppc(ppc; filename = fig_path, save_pdf = save_pdf, _job_fontsizes(cfg)...)
        plots = get(summary, "plots", String[])
        push!(plots, fig_path)
        summary["plots"] = plots
        iad_fit === nothing || merge!(ppc.summary, iad_fit)
        _write_ppc_summary!(summary, out_dir, ppc.summary)
    catch err
        @warn "PPC failed (continuing)" exception = (err, catch_backtrace())
        summary["ppc"] = Dict("status" => "failed",
                                "error" => sprint(showerror, err))
    end
end

# The scalar PPC summary, in summary.json and beside it as ppc.json.
function _write_ppc_summary!(summary::Dict, out_dir::AbstractString, s::AbstractDict)
    open(joinpath(out_dir, "ppc.json"), "w") do io
        JSON3.pretty(io, s; allow_inf = true)
    end
    summary["ppc"] = s
    return
end

# Noise-model metadata and fitted values for summary.json, including models
# with no white-jitter name. Posterior values use the residual plot's draw.
function _dr4_transit_jitter_summary(params::Params, data::Data;
                                     chains = nothing, theta = nothing, result = nothing)
    if theta === nothing && chains !== nothing
        theta = _theta_best_lp(chains, params; active_idx = _top_lp_draw_pool(chains))
    elseif theta === nothing && result !== nothing && hasproperty(result, :x_map)
        theta = Theta(params)
        set_unfrozen!(theta, result.x_map)
    end
    datasets = Dict{String, Any}[]
    iad = data.iad
    slots = params.layout.systemic.dr4_transit_jitter
    if iad !== nothing
        groups = _iad_fov_transits(iad)
        for (m, idx) in enumerate(slots)
            idx == 0 && continue
            pr = params.config.priors[params.layout.names[idx]]
            push!(datasets, Dict{String, Any}(
                "instrument_index" => m, "parameter" => params.layout.names[idx],
                "unit" => "mas", "n_abscissae" => count(==(m), iad.inst),
                "n_transits" => count(g -> iad.inst[first(g)] == m, groups),
                "prior_scale_mas" => pr.dist isa HalfCauchy ? pr.dist.scale : nothing,
                "sigma_transit_mas" => theta === nothing ? nothing : Float64(dr4_transit_jitter(theta, m))))
        end
    end
    return Dict{String, Any}("enabled" => params.config.dr4_transit_jitter,
                             "datasets" => datasets)
end

# χ²_min/N of the intermediate astrometry, total and per instrument, at the
# max-lp draw used by the residual plot. RV and photometry use their PPC's
# median model. `nothing` without IAD; names follow _iad_chi2_per_inst.
function _iad_fit_summary(chains, params::Params, data::Data; bf_cutoff::Real = 10.0)
    data.iad === nothing && return nothing
    try
        theta = _theta_best_lp(chains, params;
                               active_idx = _top_lp_draw_pool(chains; bf_cutoff))
        by = _iad_chi2_per_inst(theta, data, params)
        by === nothing && return nothing
        per = Dict{String, Any}(lbl => c / _chi2_dof(:iad, m) for (lbl, (c, m)) in by)
        c2 = sum(first, values(by)); n = sum(last, values(by))
        return Dict{String, Any}("iad_red_chi2_total" => c2 / _chi2_dof(:iad, n),
                                 "iad_red_chi2_per_inst" => per,
                                 "iad_n" => n)
    catch err
        @debug "IAD χ² summary failed" exception = err
        return nothing
    end
end

# summary.json's `transit_times` block: per planet with measured transit times,
# the fit of the transit-time term and the O−C at the draw the IAD χ² uses (the
# max-lp draw of the best-fit cluster), and the posterior ephemeris from every
# draw with the planet active (thinned to at most `max_draws`).
#
#   n_points, n_excluded -- in / out of the likelihood
#   chi2, red_chi2       -- Σ (residual/σ)² over the points in the likelihood,
#                           σ² = tc_err² + σ_tt² (jitter included), and χ²/N, as
#                           the IAD and PPC summaries report it
#   sigma_tt             -- the jitter at that draw (days), null without one
#   oc                   -- per point: epoch, tc, tc_err, model, residual
#                           (tc − model), source, used, excluded (the reason)
#   ephemeris            -- t0 (the model's linear ephemeris at the labels'
#                           epoch `epoch`: the reference ephemeris' epoch_zero,
#                           else 0) and period, median and the 16/84 percentile
#                           distances, days
#
# Fail-soft: a failure is reported in the block, never raised.
function _transit_times_summary(chains, params::Params, data::Data;
                                bf_cutoff::Real = 10.0, max_draws::Int = 20_000)
    try
        theta = _theta_best_lp(chains, params;
                               active_idx = _top_lp_draw_pool(chains; bf_cutoff))
        mods = transit_times_model(theta, data)
        planets = Any[]
        for (s, m) in zip(data.transit_times, mods)
            u = s.used
            z2 = (m.residual[u] ./ m.sigma[u]) .^ 2
            chi2 = isempty(u) ? NaN : sum(z2)
            k = s.planet
            slots = params.layout.systemic.tt_jitter
            has_jit = k <= length(slots) && slots[k] > 0
            push!(planets, Dict{String, Any}(
                "planet" => k, "name" => s.name,
                "n_points" => length(u), "n_excluded" => length(s.tc) - length(u),
                "chi2" => chi2,
                "red_chi2" => isempty(u) ? NaN : chi2 / _chi2_dof(:transit_times, length(u)),
                "sigma_tt" => has_jit ? tt_jitter_value(theta, k) : nothing,
                "ambiguous_epochs" => m.ambiguous,
                "draw" => "max_lp",
                "ephemeris" => _tt_posterior_ephemeris(chains, params, data, s; max_draws),
                "oc" => Dict{String, Any}(
                    "epoch" => s.epoch, "tc" => s.tc, "tc_err" => s.tc_err,
                    "model" => m.model, "residual" => m.residual, "source" => s.source,
                    "used" => isempty.(s.excluded), "excluded" => s.excluded)))
        end
        return Dict{String, Any}("status" => "ok", "planets" => planets)
    catch err
        @warn "transit_times summary failed (continuing)" exception = (err, catch_backtrace())
        return Dict{String, Any}("status" => "failed", "error" => sprint(showerror, err))
    end
end

# ---------------------------------------------------------------------
# Free TTV offsets: which transits carry them
# ---------------------------------------------------------------------

_ttv_planet_key(k) = k isa Integer ? Int(k) : parse(Int, String(k))

"""
    _ttv_slot_kwargs(mdl, data, planet_modes) -> (counts, epochs)

`model.ttv_n_transits` and `model.ttv_epochs` keyed by planet, as `Params`
takes them, with the default for an analytic-TTV planet (`:TTV`, e.g. PM_TTV)
that neither names: one offset per observed transit
(`_ttv_default_epochs`), said in one Info line. Such a planet with
photometry and no transit times is fitted as a linear ephemeris, with a
warning. An empty dict (`"ttv_n_transits": {}`) names no planet. run_job and
`fit_ttv` both come through here.
"""
function _ttv_slot_kwargs(mdl, data::Data, modes)
    counts = Dict{Int, Int}(_ttv_planet_key(k) => Int(v)
                            for (k, v) in _get(mdl, :ttv_n_transits; default = Dict()))
    epochs = Dict{Int, Vector{Any}}(_ttv_planet_key(k) => collect(Any, v)
                                    for (k, v) in _get(mdl, :ttv_epochs; default = Dict()))
    for (k, m) in enumerate(modes)
        (has_ttv(m) && !haskey(counts, k) && !haskey(epochs, k)) || continue
        s = transit_time_set(data, k)
        d = s === nothing ? nothing : _ttv_default_epochs(s, data.t_phot_sorted)
        if d !== nothing
            epochs[k] = d.epochs
            @info "planet $k ($(_mode_name(m))): $(length(d.epochs)) free transit-time " *
                  "offsets, one per observed transit: $(d.n_tt) with measured transit " *
                  "times, $(d.n_phot) more in the photometry; transits " *
                  "$(first(d.epochs))-$(last(d.epochs)) counted from its first observed " *
                  "one. Set model.ttv_epochs or model.ttv_n_transits to choose them."
        elseif n_phot(data) > 0
            @warn "planet $k ($(_mode_name(m))) has photometry, no measured transit " *
                  "times, and no free transit-time offsets: it is fitted as a linear " *
                  "ephemeris. Give it offsets with model.ttv_n_transits = " *
                  "{\"$k\": N} (transits 0..N-1 from its first observed one) or " *
                  "model.ttv_epochs = {\"$k\": [transit numbers]}."
        end
    end
    return counts, epochs
end

# A mode's name as the configs spell it.
_mode_name(m) = (i = findfirst(==(m), _PLANET_MODES); i === nothing ? string(m) : String(i))

"""
    _ttv_default_epochs(set, t_phot_sorted) -> NamedTuple or nothing

The transits a planet's free TTV offsets default to: those of its transit times
in the likelihood and those with a photometric cadence within a quarter period
of their centre (`_ttv_window_transits`), both placed by the least-squares
ephemeris of the transit times, counted from the first of them (the first
observed transit, src/ttv.jl). `(epochs, n_tt, n_phot)`, `n_phot` counting
the photometric transits without a transit time. `nothing` when the transit
times give no ephemeris.
"""
function _ttv_default_epochs(s::TransitTimeSet, ts::AbstractVector{Float64})
    n_tt(s) > 0 || return nothing
    fit = _tt_linear_fit(s)
    (fit === nothing || !(fit.P > 0)) && return nothing
    n_t = unique(s.epoch[s.used])        # the labels are the fit's transit numbers
    n_p = setdiff(_ttv_window_transits(ts, fit.t0, fit.P), n_t)
    all_n = sort!(vcat(n_t, n_p))
    return (epochs = all_n .- all_n[1], n_tt = length(n_t), n_phot = length(n_p))
end

"""
    _ttv_window_transits(ts, Tc, P) -> Vector{Int}

The transits (numbered from `Tc`) with a cadence of `ts` (sorted) within a
quarter period of their centre, the windows `ttv_first_transit` scans.
"""
function _ttv_window_transits(ts::AbstractVector{Float64}, Tc::Float64, P::Float64)
    out = Int[]
    n = length(ts)
    i = 1
    while i <= n
        x = (ts[i] - Tc) / P
        m = round(x)
        if abs(x - m) < 0.25
            push!(out, Int(m))
            nxt = m + 1
        else
            nxt = x < m ? m : m + 1
        end
        i = max(searchsortedfirst(ts, Tc + (nxt - 0.25) * P), i + 1)
    end
    return out
end

"""
    _ttv_slots_summary(cfg, chains, params, data) -> Dict or nothing

summary.json's `ttv_slots`: per planet with free TTV offsets, each slot's name,
its transit counted from the planet's first observed transit (`epochs`), where
that came from (`source`: "ttv_n_transits", "ttv_epochs" or "default"), and at
the max-lp draw the slot's linear-ephemeris time (`t_lin`, BJD_TDB) and, for a
planet with transit times, the epoch label of that transit in their numbering
(`transit_times_epoch`). `nothing` without such a planet. Fail-soft.
"""
function _ttv_slots_summary(cfg, chains, params::Params, data::Data)
    c = params.config
    ks = [k for k in 1:c.max_kplanet if !isempty(ttv_slot_epochs(c, k))]
    isempty(ks) && return nothing
    mdl = _get(cfg, :model; default = Dict())
    given(key, k) = any(kk -> _ttv_planet_key(kk) == k,
                        keys(_get(mdl, key; default = Dict())))
    planets = Any[]
    try
        for k in ks
            ep = ttv_slot_epochs(c, k)
            src = given(:ttv_epochs, k) ? "ttv_epochs" :
                  given(:ttv_n_transits, k) ? "ttv_n_transits" : "default"
            d = Dict{String, Any}(
                "planet" => k, "slots" => ["ttv_k$(k)_t$i" for i in eachindex(ep)],
                "epochs" => ep, "source" => src,
                "numbering" => "transit number counted from the planet's first " *
                               "observed transit (0)")
            pool = _planet_present_idx(chains, params, k)
            if !isempty(pool)
                th = _theta_best_lp(chains, params; active_idx = pool)
                tp = _tt_tc_P(th, data, k)
                if tp !== nothing
                    Tc, P = tp
                    n0 = _ttv_first_transit(th, data, k)
                    d["draw"] = "max_lp"
                    d["t_lin"] = Tc .+ (ep .+ n0) .* P
                    s = transit_time_set(data, k)
                    if s !== nothing && n_tt(s) > 0
                        Δ = _tt_match(s, Tc, P, nothing)
                        Δ === nothing || (d["transit_times_epoch"] = ep .+ n0 .- Δ)
                    end
                end
            end
            push!(planets, d)
        end
        return Dict{String, Any}("status" => "ok", "planets" => planets)
    catch err
        @warn "ttv_slots summary failed (continuing)" exception = (err, catch_backtrace())
        return Dict{String, Any}("status" => "failed", "error" => sprint(showerror, err))
    end
end

# The posterior linear ephemeris of a set's planet in the set's own labels:
# t0 = Tc + (Δ + E0)·P per draw, the model's time of epoch label E0 (the
# reference ephemeris' epoch_zero, 0 without one, so t0 compares with its t0),
# Δ the label offset of that draw (`_tt_match` on the linear ephemeris): a draw
# whose Tc sits in another copy of the orbit lands on the same t0. `nothing`
# when no draw has the planet.
function _tt_posterior_ephemeris(chains, params::Params, data::Data, s::TransitTimeSet;
                                 max_draws::Int = 20_000)
    n_tt(s) == 0 && return nothing
    pool = _planet_present_idx(chains, params, s.planet)
    isempty(pool) && return nothing
    rows = pool[1:cld(length(pool), max_draws):end]
    tdc = _td_cols(chains, params)
    cols = _chain_cols(chains, params)
    ref = s.tc[s.used[1]]                     # offsets keep the BJD digits
    E0 = s.reference === nothing ? 0 : s.reference.epoch_zero
    dt0 = Float64[]; Ps = Float64[]
    for row in rows
        th = _theta_from_chain_row(chains, params, row; tdc, cols)
        tp = _tt_tc_P(th, data, s.planet)
        tp === nothing && continue
        Tc, P = tp
        Δ = _tt_match(s, Tc, P, nothing)
        Δ === nothing && continue
        push!(dt0, (Tc - ref) + (Δ + E0) * P); push!(Ps, P)
    end
    isempty(Ps) && return nothing
    qt, qP = quantile(dt0, (0.16, 0.5, 0.84)), quantile(Ps, (0.16, 0.5, 0.84))
    return Dict{String, Any}(
        "t0" => ref + qt[2], "t0_err_minus" => qt[2] - qt[1], "t0_err_plus" => qt[3] - qt[2],
        "period" => qP[2], "period_err_minus" => qP[2] - qP[1],
        "period_err_plus" => qP[3] - qP[2],
        "epoch" => E0, "n_draws" => length(Ps))
end

# =====================================================================
# Detection limits — PT samplers only (need broad prior-seeded P
# coverage; NUTS/NS/NF-PT chains concentrate around modes).
# =====================================================================

# PT samplers preserving EMPEROR-style prior-seeded init across chains
# × temperatures. Detection limits computed from these are honest;
# others would give mode-biased curves.
const _PT_PRIOR_SEEDED = Set(("pt_emcee", "transdim_pt_emcee", "pt"))

function _run_detection_limits!(cfg, chains, params::Params, data::Data,
                                 out_dir::AbstractString, summary::Dict)
    out_cfg = _to_dict(_get(cfg, :output; default = Dict()))
    sampler_name = _job_sampler_name(cfg)

    # User can force on/off explicitly; default ON for PT samplers when the
    # chain explored the period prior (below), OFF otherwise.
    explicit = _get(out_cfg, :detection_limits; default = nothing)
    if explicit === nothing
        sampler_name in _PT_PRIOR_SEEDED || return
    else
        Bool(explicit) || return
    end

    (n_rv(data) > 0 || has_astrometry(data)) || return

    n_bins = Int(_get(out_cfg, :detection_limits_n_bins; default = 30))
    confidence = Float64(_get(out_cfg, :detection_limits_confidence;
                                default = 0.95))
    planet = Int(_get(out_cfg, :detection_limits_planet; default = 1))
    save_pdf = Bool(_get(out_cfg, :save_pdf; default = false))

    # Limits bound one planet's K. A photometry-only planet has none, and a
    # binary orbit has two (K_A, K_B), so there is nothing to compute, asked or not.
    blk = planet <= length(params.layout.planet_blocks) ?
          params.layout.planet_blocks[planet] : nothing
    if blk !== nothing && (!has_K(blk) || is_sb2(blk))
        summary["detection_limits"] = Dict{String, Any}(
            "status" => "skipped",
            "reason" => is_sb2(blk) ?
                "planet $planet is a binary orbit with two amplitudes, K_A and " *
                "K_B; detection limits bound a planet's K." :
                "planet $planet has no RV amplitude (photometry only); " *
                "detection limits bound a planet's K.")
        return
    end

    # Unasked, only a chain that explored the period prior gets limits. A fit
    # that found the planet holds P to a sliver of it -- 1% on a transiting
    # planet's bracketed period -- and its K quantiles per period bin would be
    # a figure and a warning about nothing.
    if explicit === nothing
        cv = try
            _detection_coverage(chains, params, planet)
        catch
            nothing
        end
        if cv !== nothing && cv.coverage < _DETECTION_MIN_COVERAGE
            summary["detection_limits"] = Dict{String, Any}(
                "status" => "skipped",
                "reason" => "the central 98% of the P_k$planet draws spans " *
                    "$(round(100 * cv.coverage; digits = 1))% of its prior's " *
                    "log range: the planet is detected. Limits need a chain " *
                    "that explores the period prior; set " *
                    "output.detection_limits = true to compute them anyway.")
            return
        end
    end

    try
        res = detection_limits(chains, params;
                                planet = planet, n_bins = n_bins,
                                confidence = confidence)
        fig_path = joinpath(out_dir, "detection_limits.png")
        plot_detection_limits(res; filename = fig_path, save_pdf = save_pdf, _job_fontsizes(cfg)...)
        plots = get(summary, "plots", String[])
        push!(plots, fig_path)
        if res.M_limit_95 !== nothing
            mass_path = joinpath(out_dir, "detection_limits_mass.png")
            plot_detection_limits(res; quantity = :mass, filename = mass_path,
                                  save_pdf = save_pdf, _job_fontsizes(cfg)...)
            push!(plots, mass_path)
        end
        summary["plots"] = plots

        # Write the per-bin arrays to a NetCDF sidecar — `summary.json`
        # only carries the scalar metadata + a path to the arrays.
        # JSON-serialising thousands of floats per detection-limits run
        # was the original sin; this keeps summary.json human-skimmable
        # and lets downstream consumers stream the arrays without
        # parsing JSON.
        nc_path = joinpath(out_dir, "detection_limits.nc")
        save_detection_limits(nc_path, res)
        summary["detection_limits"] = Dict{String, Any}(
            "planet_index"  => res.planet_index,
            "confidence"    => res.confidence,
            "prior_P_lo"    => res.prior_P_lo,
            "prior_P_hi"    => res.prior_P_hi,
            "n_bins"        => length(res.P_centers),
            "arrays_path"   => "detection_limits.nc",
            "min_samples_per_bin" => res.min_samples_per_bin,
            "K_quantity" => _detection_K_quantity(res),
            "K_is_implied" => res.K_is_implied,
        )
        if res.M_limit_95 !== nothing
            dl_summary = summary["detection_limits"]
            dl_summary["mass_units"] = "M_jup"
            dl_summary["mass_quantity"] = "true companion mass"
            dl_summary["mass_confidences"] = [0.95, 0.997]
            dl_summary["mass_plot_path"] = "detection_limits_mass.png"
            occupied = filter(>(0), res.n_mass_in_bin)
            dl_summary["min_mass_bin_occupancy"] = isempty(occupied) ? 0 : minimum(occupied)
        end
    catch err
        @warn "Detection limits failed (continuing)" exception = (err, catch_backtrace())
        summary["detection_limits"] = Dict("status" => "failed",
                                             "error" => sprint(showerror, err))
    end
end

# =====================================================================
# PSIS-LOO / WAIC — sampler-agnostic. Skipped when any active noise
# model is a CovarianceNoise (GP); compute_loo throws and we report it
# in summary.json without failing the job.
# =====================================================================

function _run_loo!(cfg, chains, params::Params, data::Data, result,
                    summary::Dict)
    out_cfg = _to_dict(_get(cfg, :output; default = Dict()))
    Bool(_get(out_cfg, :loo; default = true)) || return
    (n_rv(data) > 0 || n_phot(data) > 0) || return

    n_draws = Int(_get(out_cfg, :loo_n_draws; default = 500))
    max_dense = Int(_get(out_cfg, :loo_max_dense_obs; default = 2000))
    seed    = Int(_get(cfg, :seed; default = 1))
    channels = Symbol(_get(out_cfg, :loo_channels; default = "all"))
    agp_cond = Bool(_get(out_cfg, :loo_agp_conditional; default = false))

    # If the result carries a log_z, pass it so loo_compare_log_z lands
    # in the summary.
    log_z = hasfield(typeof(result), :log_evidence) ?
            getfield(result, :log_evidence) : nothing
    log_z_arg = log_z === nothing || !isfinite(Float64(log_z)) ?
                 nothing : Float64(log_z)

    try
        res = compute_loo(chains, params, data;
                           n_draws = n_draws,
                           rng = MersenneTwister(seed),
                           log_z = log_z_arg,
                           max_dense_obs = max_dense,
                           channels = channels,
                           agp_conditional = agp_cond)
        summary["loo"] = Dict{String, Any}(
            "n_draws"            => res.n_draws,
            "n_obs"              => res.n_obs,
            "elpd_loo"           => res.elpd_loo,
            "se_elpd_loo"        => res.se_elpd_loo,
            "p_loo"              => res.p_loo,
            "elpd_waic"          => res.elpd_waic,
            "se_elpd_waic"       => res.se_elpd_waic,
            "p_waic"             => res.p_waic,
            "pareto_k_max"       => res.pareto_k_max,
            "pareto_k_warn_count" => res.pareto_k_warn_count,
            "loo_compare_log_z"  => res.loo_compare_log_z,
            "n_nonfinite_draws"  => res.n_nonfinite_draws,
            "status"             => res.status,
            "message"            => res.message,
        )
        # `output.loo_pointwise = true`: the pointwise PSIS-LOO table and the
        # per-draw pointwise log-likelihood matrix go next to summary.json, for
        # model averaging across fits (`model_average`).
        if Bool(_get(out_cfg, :loo_pointwise; default = false))
            od = String(_get(cfg, :output_dir; required = true))
            write_loo_pointwise(od, res, data)
            summary["loo"]["pointwise_files"] = ["loo_pointwise.csv", "loo_loglik.csv"]
        end
    catch err
        @warn "LOO/WAIC failed (continuing)" exception = (err, catch_backtrace())
        summary["loo"] = Dict("status" => "skipped",
                                "error" => sprint(showerror, err))
    end
end

# The second half of fit health: `assess_run_summary` on the sampler, evidence
# and PPC blocks, for a cold chain trapped in a wrong mode (src/diagnostics/
# fit_health.jl). It runs after the evidence stage, which is after the chain
# checks of `_run_fit_health!`, and merges into the `fit_health` block they
# wrote: its checks only warn, so `overall` can rise to "warn" but never to
# "fail", and `suspect_wrong_mode` (with `suspect_wrong_mode_checks`) is the flag
# a caller reads. Nothing is added when fit_health is off or was skipped.
function _fit_health_run_checks!(summary::AbstractDict)
    fh = get(summary, "fit_health", nothing)
    (fh isa AbstractDict && get(fh, "checks", nothing) isa AbstractDict) || return
    try
        cs = assess_run_summary(summary)
        for c in cs
            fh["checks"][String(c.name)] = Dict{String, Any}(
                "status" => String(c.status), "message" => c.message)
        end
        flagged = [String(c.name) for c in cs if c.status !== :ok]
        old = Symbol(get(fh, "overall", "ok"))
        old in keys(_STATUS_RANK) || (old = :ok)
        fh["overall"] = String(_worst(old, isempty(flagged) ? :ok : :warn))
        fh["suspect_wrong_mode"] = !isempty(flagged)
        fh["suspect_wrong_mode_checks"] = flagged
        isempty(flagged) || @warn "Nereus: fit health = WARN — run-summary " *
            "checks flag a possible wrong mode:\n" *
            join(("  ⚠️  [$(c.name)] $(c.message)" for c in cs if c.status !== :ok), "\n")
    catch err
        @warn "run-summary fit-health checks failed (continuing)" exception = (err, catch_backtrace())
    end
    return
end

# Post-fit "silent-wrong" guard. Fail-soft: never breaks the run, only
# logs a verdict and records it in the summary. Builds the prior bounds
# from the model layout so the prior-edge rail check is exercised. See
# `src/diagnostics/fit_health.jl`. `burnin_trim` is the sampler's settling test
# (src/samplers/burnin_trim.jl), when it ran one: it joins the checks as
# `burnin_settling`, a warning when walkers settled during the recorded run and
# were not trimmed, or the run ended split.
function _run_fit_health!(cfg, chains, params::Params, summary::Dict;
                          sampled_windows = nothing, burnin_trim = nothing)
    out_cfg = _to_dict(_get(cfg, :output; default = Dict()))
    Bool(_get(out_cfg, :fit_health; default = true)) || return

    try
        # Hard prior bounds for every fitted parameter, keyed by name. A
        # full-circle angle is checked in the window the engine sampled in
        # (`circular_windows` before recenter_circular!), not the reporting
        # window: that is where a seam the engine could not cross shows.
        layout = params.layout
        prior_bounds = Dict{Symbol, Tuple{Float64, Float64}}()
        walls = Dict{Symbol, Tuple{Bool, Bool}}()
        log_scale = Dict{Symbol, Float64}()
        for (nm, ps) in zip(layout.unfrozen_names, layout.unfrozen_priors)
            # A cyclic inclination has no bound to rail against (src/circular.jl):
            # it was sampled on a circle with no wall, and i = 0 or π, where a
            # face-on or retrograde orbit sits, is a value, not an edge.
            is_cyclic_inclination(ps) && continue
            lo, hi = sampled_windows !== nothing && haskey(sampled_windows, nm) ?
                     sampled_windows[nm] : bounds(ps)
            # The prior's bulk, and whether each bound is a wall (`rail_window`).
            elo, ehi, wlo, whi = rail_window(ps, lo, hi)
            prior_bounds[Symbol(nm)] = (elo, ehi)
            walls[Symbol(nm)] = (wlo, whi)
            s = log_scale_shift(ps)
            s === nothing || (log_scale[Symbol(nm)] = s)
        end

        # A coupled population's members are correlated, so `assess_fit` splits
        # each member's own trace rather than treat them as independent chains.
        # The engine is the one that ran, defaults included: a block without
        # `name` runs pt_emcee, and reading "" here assessed its walkers as
        # independent.
        is_ensemble = _is_coupled_population(cfg)

        # Evaluate physical pairs before reporting canonicalizes exchangeable
        # trans-dimensional slots; their active masks refer to the raw slots.
        ma_health = params.config.stability === :mardling_aarseth ?
                    _ma_fit_health(chains, params) : nothing
        chains, pnames, active = _fit_health_inputs(chains, params)
        limits = _fit_health_limits(cfg)

        # Full-circle angles are relabelled into that window before the rail
        # check (src/circular.jl). A jitter can be zero: its lower bound is not
        # a rail (`jitter_names`).
        report = assess_fit(chains; limits..., prior_bounds = prior_bounds, walls,
                             ensemble = is_ensemble,
                             n_walkers = hasproperty(chains.info, :n_walkers) ?
                                 chains.info.n_walkers : _ensemble_n_walkers(cfg, params),
                             max_k = params.config.max_kplanet,
                             check_occupancy = _occupancy_request(cfg, _job_sampler_name(cfg)),
                             param_names = pnames,
                             circular = circular_names(params),
                             log_scale = log_scale,
                             active = active,
                             jitter = jitter_names(params),
                             angle_range = restricted_angles(params))
        # The sampler's settling test, measured on the walkers' own log densities
        # before any trim (the chains here may be the trimmed ones).
        bt = _burnin_trim_check(burnin_trim)
        if bt !== nothing
            checks = vcat(report.checks, bt)
            report = FitHealthReport(_worst(c.status for c in checks), checks,
                                     [c.message for c in checks])
        end

        if ma_health !== nothing
            checks = vcat(report.checks, ma_health[1])
            report = FitHealthReport(_worst(c.status for c in checks), checks,
                                     [c.message for c in checks])
        end
        summary["fit_health"] = Dict{String, Any}(
            "overall"  => String(report.overall),
            "checks"   => Dict{String, Any}(String(c.name) => Dict(
                              "status"  => String(c.status),
                              "message" => c.message) for c in report.checks),
        )
        if ma_health !== nothing
            check = Dict{String, Any}(summary["fit_health"]["checks"]["mardling_aarseth"])
            check["ratios"] = ma_health[2]
            summary["fit_health"]["checks"]["mardling_aarseth"] = check
        end
        for c in report.checks
            c.name in (:occupancy_stationarity, :discrete_transitions) || continue
            summary["fit_health"]["checks"][String(c.name)] = _occupancy_check_dict(c)
            if c.name === :discrete_transitions
                merge!(summary["fit_health"]["checks"][String(c.name)],
                    _discrete_transition_report(_discrete_chain_counts(nothing,chains)))
            end
        end

        if report.overall === :fail
            @warn "Nereus.run_job: FIT HEALTH = FAIL — posterior may be " *
                  "silently wrong (disjoint modes / railed bound / corrupt " *
                  "log-post). Inspect before trusting results.\n" *
                  sprint(show, MIME"text/plain"(), report)
        elseif report.overall === :warn
            @warn "Nereus: fit health = WARN — review flagged checks.\n" *
                  sprint(show, MIME"text/plain"(), report)
        else
            @info "Nereus: fit health = OK (no red flags)."
        end
    catch err
        @warn "fit-health assessment failed (continuing)" exception = (err, catch_backtrace())
        summary["fit_health"] = Dict("status" => "skipped",
                                      "error" => sprint(showerror, err))
    end
end

# =====================================================================
# Summary writer
# =====================================================================

# Bridge sampling fits its proposal on R^n, so it is skipped whenever
# `target.transform === nothing` -- and run_job builds its target with
# `unconstrained = false`, which means EVERY run_job fit silently fell through
# to the tempered stack for its headline evidence. That is the one estimator
# documented to sit low by >100 in ln Z on a signal-locked posterior while its four
# variants agree with each other to a decimal.
#
# Rather than change the sampling geometry for every user, recompute the
# prior-free estimators AFTER the fit against an unconstrained target built
# from the same params and data: bridge sampling and mode-Laplace. The chains
# are unchanged; the evidence block gains `bridge` and a numeric `mode_laplace`
# (with `mode_laplace_check`), and `log_z` is chosen again by Jose's rule, as
# pt_emcee chooses it in the sampler:
#
#   1. bridge, when the chain has converged and its reference has the
#      effective draws it needs (`_bridge_guard`);
#   2. else the tempered value already reported, when it is quotable (its keys
#      are in the block only then) and within `laplace_switch_tol` (in ln Z) of
#      mode-Laplace -- further than the Laplace non-Gaussian bias, it is broken;
#   3. else mode-Laplace, with a warning;
#   4. else the tempered value if quotable, else NaN.
#
# A headline from nested sampling, or a bridge the engine already reported,
# is left as it is when the post-fit bridge is refused. With `laplace_check`
# false (`untemper_transit` with photometry: the tempered likelihood is not the
# one Laplace sees) the tempered value is kept and never switched, as in
# pt_emcee.
#
# `show_progress` prints bridge_evidence's progress lines; `timings`, a
# dictionary, receives its stage record (see `bridge_evidence`) and the time
# the guard took (`ess`).
function _augment_evidence!(summary, params, data, chains;
                            show_progress::Bool = false, timings = nothing,
                            laplace_check::Bool = true,
                            laplace_switch_tol::Real = 50.0,
                            bridge_n::Int = 20_000,
                            bridge_proposal::Symbol = :student)
    try
        ev = get(summary, "evidence", nothing)
        ev isa AbstractDict || return
        chain_syms = Set(names(chains, :parameters))
        # Trans-dim chains mix dimensions; a single Gaussian reference over a
        # fixed R^n is not defined for them.
        for c in chain_syms
            sc = String(c)
            (sc == "n_planets" || startswith(sc, "noise_active_")) || continue
            length(unique(_draws(chains, c))) > 1 && return
        end
        tgt = NereusTarget(params, data; unconstrained = true)
        tgt.transform === nothing && return
        # mode-Laplace on the chains as written, in this target's charts.
        lap = mode_laplace_evidence(tgt, chains)
        if !isfinite(lap)
            l0 = get(ev, "mode_laplace", nothing)
            lap = l0 isa Real ? Float64(l0) : NaN
        end
        if isfinite(lap)
            ev["mode_laplace"] = Float64(lap)
            chk = get!(() -> Dict{String, Any}(), ev, "mode_laplace_check")
            chk["note"] = _LAPLACE_LABEL
        end
        b = try
            bridge_evidence(tgt, chains; n_proposal = bridge_n,
                            proposal = bridge_proposal, seed = 42,
                            show_progress = show_progress, timings = timings)
        catch err
            @debug "post-fit bridge failed" exception = err
            nothing
        end
        why_bridge = "bridge sampling did not converge"
        sampler_bridge = get(ev, "bridge", nothing) isa Real
        if b !== nothing && b.converged && isfinite(b.log_z)
            ev["bridge"] = Dict{String,Any}("log_z" => Float64(b.log_z), "se" => Float64(b.se),
                                "overlap" => Float64(b.overlap),
                                "n_proposal" => bridge_n,
                                "proposal" => String(b.proposal))
            _ss_bridge_comparison!(ev)
            # mode-Laplace beside the bridge that comes before it: its distance
            # (in `mode_laplace_check`), and a warning past the multimodal gap.
            # The sampler already compared its own bridge with Laplace and
            # warned if it had to; the same comparison again is the same news.
            if isfinite(lap)
                ev["mode_laplace_check"]["minus_bridge"] = Float64(lap - b.log_z)
                sampler_bridge || _warn_laplace_vs_bridge("run_job", lap, b.log_z, b.se)
            end
            # Bridge is biased LOW on a chain that has not converged, and when
            # its reference is fitted from too few INDEPENDENT draws (q carries
            # d + d(d+1)/2 parameters); see `_bridge_guard` and
            # docs/src/evidence.md. Only promote it when the chain supports it.
            g = _bridge_stage!(() -> _bridge_guard(chains, params), timings, "ess")
            if g.ok
                summary["log_z"] = Float64(b.log_z)
                ev["reported"] = "bridge"
                return
            end
            why_bridge = g.why
            ev["bridge_not_reported"] = why_bridge
        end
        _postfit_select!(summary, ev, lap; why_bridge, laplace_check,
                         tol = Float64(laplace_switch_tol))
    catch err
        @debug "post-fit evidence augmentation failed" exception = err
    end
    return
end

# Steps 2-4 of the post-fit selection above, once the post-fit bridge is not
# usable (`why_bridge` says why). `lap` is mode-Laplace or NaN.
function _postfit_select!(summary, ev, lap::Float64; why_bridge::AbstractString,
                          laplace_check::Bool, tol::Float64)
    rep = String(get(ev, "reported", "none"))
    rep in ("bridge", "nested") && return             # the engine's own, kept
    laplace_check || return                           # untemper_transit + photometry
    lz = get(summary, "log_z", NaN)
    lz = lz isa Real ? Float64(lz) : NaN
    tempered = rep in ("ss", "hybrid", "ti_plus", "ss_plus", "ti") && isfinite(lz)
    if tempered && isfinite(lap) && abs(lz - lap) <= tol
        # quotable and corroborated: kept
    elseif isfinite(lap)
        why_t = tempered ?
            "the tempered $rep ($(round(lz, digits = 2))) differs from it " *
            "by $(round(abs(lz - lap), digits = 1)) in ln Z, beyond " *
            "laplace_switch_tol = $tol" :
            "there is no quotable tempered value"
        @warn "Nereus: log_z is mode-Laplace, a Gaussian approximation at the " *
              "posterior mode: bridge is not usable ($why_bridge) and $why_t." log_z = lap
        lz = lap; rep = "mode_laplace"
    elseif !tempered
        @warn "Nereus: no usable evidence estimate: bridge is not usable " *
              "($why_bridge), there is no quotable tempered value and mode-Laplace " *
              "is unavailable. log_z is NaN."
        lz = NaN; rep = "none"
    end
    summary["log_z"] = lz
    ev["reported"] = rep
    return
end

# The engine options `_augment_evidence!` applies Jose's rule with:
# `laplace_switch_tol` as given, and `laplace_check` false for
# `untemper_transit` with photometry, as pt_emcee sets it, and the same bridge
# budget and proposal as the sampler.
function _postfit_rule_kw(opts, data)
    o = opts isa AbstractDict ? opts : Dict()
    untemper = _get(o, :untemper_transit; default = false) === true
    phot = hasproperty(data, :t_phot) && !isempty(data.t_phot)
    tol = _get(o, :laplace_switch_tol; default = 50.0)
    bridge_n = _get(o, :bridge_n; default = 20_000)
    bridge_proposal = Symbol(_get(o, :bridge_proposal; default = :student))
    return (; laplace_check = !(untemper && phot),
              laplace_switch_tol = tol isa Real ? Float64(tol) : 50.0,
              bridge_n, bridge_proposal)
end

# =====================================================================
# Post-fit progress
# =====================================================================

"""
    _PostFit(stages; enabled = true, release = false)

The post-fit work of a fit -- everything after the sampler and the plots -- as
one progress bar, `post-fit`, and the wall time of each stage. Shared by
run_job and the fit_* route.

`_postfit_stage!(pf, name)` starts stage `name`, `_postfit_done!(pf)` ends the
last one, and each prints its line at once (`force`; never throttled), so the
last line printed while a stage runs names that stage, however long it takes.
Off a TTY that is one line per event:

    post-fit | ▕████████████████░░░░░░░░▏ | 6/9 (66.7%) | stage=evidence | elapsed 41s
    post-fit | ▕████████████████████████▏ | 9/9 (100.0%) | stage=done | elapsed 3m12s

`k/N` counts the stages FINISHED before the named one starts. `done` is
printed only after `summary.json` has been written: the fit's outputs are all
on disk by then, and not before. Where the fit_* route fails to write it (it
records the error and returns) the last line says `stage=write_failed`
instead. There is no ETA: the stages differ by orders of magnitude in cost.

Stages that report progress of their own print their lines in between
(`bridge posterior`, `bridge proposal`, `bridge solve`, `bridge bootstrap`
during `evidence`).

With `release`, each stage starts with `_release_memory()`: what the stages
before it dropped goes back to the system first. run_job and the fit_* route
switch it on for a big chain (`_large_chain`).
"""
mutable struct _PostFit
    pb::ProgressBar
    stages::Vector{String}
    k::Int
    t_stage::Float64
    seconds::Dict{String, Float64}
    release::Bool
end

_PostFit(stages; enabled::Bool = true, release::Bool = false) =
    _PostFit(ProgressBar("post-fit"; total = length(stages), enabled = enabled, eta = false),
             collect(String, stages), 0, time(), Dict{String, Float64}(), release)

"""
    _release_memory()

A full collection, then, on glibc, the freed pages handed back to the system
(`malloc_trim`). Julia frees a large array to `malloc`, and glibc keeps what it
is given back for reuse instead of returning it, so a process' resident memory
stays at its high-water mark -- the sampler's, the plots' -- through every
stage after it. Elsewhere (macOS, musl) only the collection runs.
"""
function _release_memory()
    GC.gc()
    if Sys.islinux()
        h = Base.Libc.Libdl.dlopen_e("libc.so.6")
        f = h == C_NULL ? C_NULL : Base.Libc.Libdl.dlsym_e(h, :malloc_trim)
        f == C_NULL || ccall(f, Cint, (Csize_t,), 0)
    end
    return nothing
end

# Post-fit releases memory between its stages (`_PostFit(...; release)`) when
# the chain is big enough for its garbage to matter: a draw array of 128 MiB or
# more, about a million draws of a dozen parameters. Below that a collection per
# stage costs more than it frees.
_large_chain(chains) = chains isa MCMCChains.Chains &&
    8 * size(chains, 1) * size(chains, 2) * size(chains, 3) >= 128 * 2^20

function _postfit_close!(pf::_PostFit)
    pf.k > 0 && (pf.seconds[pf.stages[pf.k]] = time() - pf.t_stage)
    return pf
end

function _postfit_stage!(pf::_PostFit, name::AbstractString)
    _postfit_close!(pf)
    k = findfirst(==(name), pf.stages)
    k === nothing && throw(ArgumentError("unknown post-fit stage `$name`"))
    # What the last stage dropped goes back to the system before the next one
    # allocates: otherwise each stage's garbage stacks on the last's.
    pf.release && _release_memory()
    pf.k = k
    pf.t_stage = time()
    update!(pf.pb; n_done = k - 1, fields = (:stage => String(name),), force = true)
    # On a terminal a bar redraws its line in place, and a stage's own bars
    # (the bridge's) would draw over this one. Keep each stage's line.
    (pf.pb.enabled && pf.pb.use_tty) && (println(stdout); flush(stdout))
    return pf
end

function _postfit_done!(pf::_PostFit; stage::AbstractString = "done")
    _postfit_close!(pf)
    pf.k = 0
    update!(pf.pb; n_done = length(pf.stages), fields = (:stage => String(stage),), force = true)
    finish!(pf.pb)
    return pf
end

# summary["timing"]: the seconds of each post-fit stage so far, up to the one
# running now (taken just before `write`, which therefore has no entry), and the
# bridge's record.
function _postfit_timing(pf::_PostFit, bridge_timings)
    t = Dict{String, Any}("post_fit" => copy(_postfit_close!(pf).seconds))
    isempty(bridge_timings) || (t["bridge"] = bridge_timings)
    return t
end

"""
    _n_planets_posterior!(summary, chains)

The fraction of draws at each planet count, as `summary["n_planets_posterior"]`
(`"1" => 0.71, "2" => 0.29`). Only a trans-dim chain has `:n_planets`; any other
leaves the summary as it was. Shared by run_job and the fit_* route.
"""
function _n_planets_posterior!(summary, chains)
    chains isa MCMCChains.Chains || return summary
    :n_planets in names(chains, :parameters) || return summary
    np = Int.(_draws(chains, :n_planets))
    counts = Dict{String, Float64}()
    for v in np
        counts[string(v)] = get(counts, string(v), 0.0) + 1
    end
    for k in keys(counts)
        counts[k] /= length(np)
    end
    summary["n_planets_posterior"] = counts
    return summary
end

function _populate_summary!(summary, result, params, chains)
    summary["log_z"] = Float64(getfield(result, :log_evidence))
    summary["n_evals"] = Int(getfield(result, :n_evals))
    hasproperty(result, :stray_resets) &&
        (summary["stray_resets"] = result.stray_resets)
    # How the run ended: "steps", "converged", "interrupted", "requested",
    # "max_seconds" or "max_evals", with the step and the draws kept.
    _stop_to_summary!(summary, result)
    # The burn-in the run actually took (`extend_burnin` may run it on).
    _burnin_to_summary!(summary, result)
    summary["sampler"] = Dict{String, Any}(
        "acceptance_within" => collect(Float64.(getfield(result,
                                                            :acceptance_within))),
        "acceptance_swap"   => collect(Float64.(getfield(result,
                                                            :acceptance_swap))),
    )
    if hasfield(typeof(result), :acceptance_transdim)
        summary["sampler"]["acceptance_transdim"] =
            collect(Float64.(getfield(result, :acceptance_transdim)))
    end

    # Every evidence estimate the sampler produced, with its error, and which
    # one `log_z` reports. A bare log_z is not quotable on its own: the
    # tempered stack (TI/TI+/SS+/H+) shares one mean_logL array, so those four
    # agreeing with each other is not a cross-check, and they can sit >100 in ln Z
    # low on a signal-locked posterior while doing so. Recording the spread is
    # what makes a Bayes factor between two runs defensible.
    #
    # The tempered stack includes the hottest-rung head for positive endpoints,
    # and mode-Laplace is labelled as the approximation it is
    # (`_evidence_summary`, src/sampler_diagnostics.jl). A nested engine's
    # log Z goes in with its error (src/samplers/ns_error.jl).
    nested = hasfield(typeof(result), :log_evidence_err) ?
             (Float64(getfield(result, :log_evidence)),
              Float64(getfield(result, :log_evidence_err))) : nothing
    ev = _evidence_summary(result, Float64(getfield(result, :log_evidence)); nested)
    ev === nothing || (summary["evidence"] = ev)

    _n_planets_posterior!(summary, chains)
    # No per-parameter or derived quantiles here. This built an unconditioned
    # `params` block, which run_job deleted, and a `derived` block, which
    # science_summary's replaced: 7 sorts of every column and a second
    # compute_derived over every draw, 12 s at 5.8 million draws, none of it
    # reaching summary.json.
    return summary
end

function _write_summary(out_dir, summary)
    # JSON has no NaN or Infinity, and strict parsers (JavaScript's JSON.parse,
    # jq, Python's json with parse_constant) reject the bare tokens. A value
    # that is not a finite number -- `log_z` of an engine with no evidence
    # estimator (NUTS, OFTI, rjmcmc, moms), or of a tempered stack that cannot
    # be quoted, an unbounded interval end -- is written as null
    # (`_json_nonfinite_to_null`); the summary returned in memory keeps its
    # NaN and ±Inf.
    open(joinpath(out_dir, "summary.json"), "w") do io
        JSON3.pretty(io, _json_nonfinite_to_null(summary))
    end
end

# A copy of `x` with every NaN and ±Inf replaced by `nothing` (JSON null),
# through dictionaries, arrays, tuples and named tuples.
_json_nonfinite_to_null(x::AbstractFloat) = isfinite(x) ? x : nothing
function _json_nonfinite_to_null(x::AbstractDict)
    y = empty(x, keytype(x), Any)          # the same kind of dictionary, in order
    for (k, v) in x
        y[k] = _json_nonfinite_to_null(v)
    end
    return y
end
_json_nonfinite_to_null(x::AbstractArray{<:Union{AbstractFloat, Integer, AbstractString, Bool, Nothing}}) =
    any(v -> v isa AbstractFloat && !isfinite(v), x) ? Any[_json_nonfinite_to_null(v) for v in x] : x
_json_nonfinite_to_null(x::AbstractArray) = Any[_json_nonfinite_to_null(v) for v in x]
_json_nonfinite_to_null(x::Union{Tuple, NamedTuple}) = map(_json_nonfinite_to_null, x)
_json_nonfinite_to_null(x) = x


"""
    _run_tomography_job(cfg, t0) -> summary

JOB_CONFIG route for Doppler tomography. Config shape:

    {"kind": "tomography",
     "output_dir": "...",
     "orbit": {"P":…, "a_Rs":…, "inc":…, "vsini":…, "T14":…, "vsys":…},
     "nights": [{"profiles": [[...]], "vgrid": [...], "t": [...],
                 "in_transit": [...], "bervs": [...]}, ...],
     "options": {"n_null": 300, "n_lambda": 721}}

Writes `summary.json` into `output_dir` like every other job, so a client
cannot tell a tomography run from a fit by how it reads the result.
"""
function _run_tomography_job(cfg::AbstractDict, t0::Float64)
    out_dir = String(_get(cfg, :output_dir; required = true))
    mkpath(out_dir)
    summary = Dict{String, Any}("status" => "ok", "kind" => "tomography")
    try
        orbit  = _get(cfg, :orbit; required = true)
        nights = _get(cfg, :nights; required = true)
        opts   = _get(cfg, :options; default = Dict())
        need(k) = begin
            v = _get(orbit, Symbol(k); default = nothing)
            v === nothing && error("tomography job: orbit.$k is required")
            Float64(v)
        end
        nλ = Int(_get(opts, :n_lambda; default = 721))
        r = fit_tomography(nights;
                P = need("P"), a_Rs = need("a_Rs"), inc = need("inc"),
                vsini = need("vsini"), T14 = need("T14"),
                vsys = Float64(_get(orbit, :vsys; default = 0.0)),
                λs = range(-π, π; length = nλ),
                n_null = Int(_get(opts, :n_null; default = 300)))
        merge!(summary, r.summary)
        summary["status"] = "ok"
    catch err
        summary["status"] = "failed"
        summary["error"] = sprint(showerror, err)
        summary["traceback"] = sprint(Base.show_backtrace, catch_backtrace())
    end
    summary["elapsed_sec"] = time() - t0
    open(joinpath(out_dir, "summary.json"), "w") do io
        JSON3.write(io, summary)
    end
    return summary
end

# `ppc.png` and `detection_limits.png` are written to the output directory
# root, not under `plots/`, so the `plots/` manifest walk never sees them and a
# client listing `summary["figures"]` never found them. They run after that walk
# (the manifest is built first), so this adds them once they exist: only those
# THIS job wrote (they are in `summary["plots"]`, pushed by the step that wrote
# them), keyed by their basename without extension ("ppc", "detection_limits", …),
# with the .pdf beside each in `figures_pdf` when one was saved. The files stay
# where they are, so the documented layout of JOB_CONFIG.md is unchanged.
function _add_root_figures!(summary::AbstractDict, out_dir::AbstractString)
    listed = get(summary, "plots", nothing)
    listed isa AbstractVector || return summary
    for name in ("ppc", "detection_limits", "detection_limits_mass")
        png = joinpath(out_dir, name * ".png")
        (png in listed && isfile(png)) || continue
        figs = get!(() -> Dict{String, Any}(), summary, "figures")
        figs isa AbstractDict || continue
        figs[name] = png
        pdf = joinpath(out_dir, name * ".pdf")
        if isfile(pdf)
            pdfs = get!(() -> Dict{String, Any}(), summary, "figures_pdf")
            pdfs isa AbstractDict && (pdfs[name] = pdf)
        end
    end
    return summary
end

# `model.phot_trend_order` of a job config: an integer for every photometric
# instrument, or a map instrument → order (JSON object), handed to `Params`.
_phot_trend_order_kw(t::AbstractDict) = Dict{String, Int}(String(k) => Int(v) for (k, v) in t)
_phot_trend_order_kw(t) = Int(t)
