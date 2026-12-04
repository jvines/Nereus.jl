# RV plots: timeseries and phase-fold, matching EMPEROR style.

"""
    plot_rv_timeseries(chains, params, data;
                        output=nothing, fmt=:png, figsize=FIG_RV,
                        robust_ylim=false)

RV observations over time with best-fit model and residuals.
Multi-instrument data shown with different markers/colors; `inst_palette = :classical`
uses the categorical instrument colors instead of the cool samples (see [`inst_color`](@ref)).
3:1 data/residual panel layout.

Both panels frame every point with its error bar. `robust_ylim=true`
zooms instead and can leave points outside the axes (see
[`_tight_ylims_rv!`](@ref)).

The y-limits are set by every instrument except `ylim_exclude` (default the
Gaia RVS epoch RVs, `"Gaia"`); `ylim_instruments` instead names (or
indexes) the instruments that set them. Points outside the limits are not drawn.
"""
function plot_rv_timeseries(chains, params, data;
                             output::Union{Nothing, String}=nothing,
                             fmt::Symbol=:png,
                             save_pdf::Bool=false,
                             figsize=FIG_RV,
                             bf_cutoff::Real=10.0,
                             show_keplerian::Bool=true,
                             show_gp::Bool=true,
                             show_total::Bool=true,
                             show_activity::Bool=true,
                             decompose::Bool=false,
                             robust_ylim::Bool=false,
                             ylim_instruments=nothing,
                             ylim_exclude=DEFAULT_YLIM_EXCLUDE,
                             inst_palette=:cool,
                             gaia_rv_alpha=nothing)
    inst_palette = _inst_palette(inst_palette)
    with_theme(nereus_theme()) do
        fig = Figure(; size=figsize)
        ga = fig[1, 1] = GridLayout()

        ax = Axis(ga[1, 1]; ylabel=rich("RV (m s", superscript("-1"), ")"))
        ax_r = Axis(ga[2, 1]; ylabel="Residuals", yticks = LinearTicks(3),
                        ytickformat = vs -> [string(round(Int, v)) for v in vs])
        rowsize!(ga, 1, Auto(3))
        rowsize!(ga, 2, Auto(1))
        linkxaxes!(ax, ax_r)
        hidexdecorations!(ax; grid=false)
        # glue the residual panel to the main one: they share the x axis
        rowgap!(ga, 0)

        inst_names = params.config.instruments.rv_names
        has_trend = params.config.trend_order >= 1
        tmin = minimum(data.t_rv)

        # Median-parameter model conditioned on the **winning** model:
        # use samples where N_p == modal_np and the modal noise-active
        # pattern. Anything else is a non-winning planet count or noise
        # configuration, and it doesn't belong in the headline plot.
        chain_names = Set(names(chains, :parameters))
        if :n_planets in chain_names
            np_all = _draws(chains, :n_planets)
            modal_np = _mode_int_local(np_all)
            active_idx = findall(np_all .== modal_np)
            isempty(active_idx) && (active_idx = collect(1:_n_flat_draws(chains)))
            td_state = winning_td_state(chains, params, active_idx, modal_np)
            # Condition on the WINNING noise configuration: the global max-lp
            # draw is the overfitting (GP-injecting) model, not the occupancy
            # winner. See winning_config_idx.
            active_idx = winning_config_idx(chains, params, active_idx, td_state)
            theta_med = Theta{Float64}(params; td=td_state)
        else
            active_idx = collect(1:_n_flat_draws(chains))
            theta_med = Theta{Float64}(params)
        end
        # EMPEROR best-fit cluster — keep samples within ln(bf_cutoff)
        # of max lp. Default BF=10 (Jeffreys "strong"), user-overridable.
        top_idx = _top_lp_draw_pool(chains; bf_cutoff=bf_cutoff)
        # An empty cut keeps the winning-model draws, not all draws: the
        # latter would let a non-winning planet count back in.
        let cut = _sorted_intersect(active_idx, top_idx)
            isempty(cut) || (active_idx = cut)
        end
        # Max-lp reference theta (jointly consistent; see set_theta_best_lp!)
        set_theta_best_lp!(theta_med, chains, params, active_idx)

        preds, _ = rv_predictions(theta_med, data)
        residuals = data.rv .- preds

        # --- Activity model at the data times (what the noise model removes) ----
        # AD is a per-point regression on the activity indicators; a GP is a smooth
        # latent. Either way we evaluate its mean AT THE DATA TIMES and overlay the
        # DECORRELATED RV (raw − activity) on the faded raw RV, so the variance the
        # model removes is directly visible — the cloud collapses. The fast
        # Keplerian is NOT drawn as a continuous line over the (long) baseline: it
        # smears into an unreadable band; its shape lives in the phase-fold.
        act_at_data = zeros(length(data.t_rv))
        if show_activity
            # ActivityDecorrelation: full mean − mean with the C coefficients zeroed
            if any(nm isa ActivityDecorrelation for nm in params.config.noise_models)
                theta_noad = Theta{Float64}(params, copy(theta_med.values); td=theta_med.td)
                for nm in params.config.noise_models
                    nm isa ActivityDecorrelation || continue
                    for cnm in noise_param_names(nm, params.config.instruments)
                        # zero-lag, FF' derivative and phase-lag coefficients
                        any(p -> startswith(cnm, p), ("C_", "Cdot_", "Ccos_", "Csin_")) || continue
                        idx = get(params.layout.name_to_idx, cnm, 0)
                        idx == 0 || (theta_noad.values[idx] = 0.0)
                    end
                end
                preds_noad, _ = rv_predictions(theta_noad, data)
                act_at_data .+= preds .- preds_noad
            end
            # GP/celerite latent mean at the data times, if a GP is active
            gp_at_data = try
                channel_gp_mean_at(theta_med, residuals, data.rv_err .^ 2,
                                   data.t_rv, data.t_rv, data.rv_inst, :rv; data=data)
            catch; nothing end
            gp_at_data !== nothing && (act_at_data .+= gp_at_data)
        end
        # "Active" here means visible, not merely nonzero: a GP/AD amplitude
        # that sampled down to the sampler's floor (gp_sigma -> 0, log_amp ->
        # -Inf) still returns a technically-nonzero act_at_data from the exp()
        # or celerite solve, many orders of magnitude below anything the data
        # could resolve. `any(!iszero, ...)` caught that floating-point dust
        # and labelled every instrument "(decorr.)" with a duplicate "raw RV"
        # layer under it even when no decorrelation model was actually doing
        # anything. Require the correction to move a point by more than a
        # tiny fraction of its own measurement uncertainty instead.
        has_activity = maximum(abs, act_at_data) > 1e-6 * maximum(abs, data.rv_err)

        # What each panel draws, point by point, for the y-frame: the data
        # (with error bars), the faded raw RV under a decorrelated view, and
        # the residuals.
        frame_y = Float64[]; frame_e = Float64[]
        frame_r = Float64[]; frame_raw = Float64[]
        frame_t = Float64[]; frame_i = Int[]
        frame_model = Float64[]     # the model curves drawn
        inst_ok = _ylim_keep_inst(collect(1:length(inst_names)), params;
                                  ylim_instruments, ylim_exclude)

        if decompose
            # === Component decomposition ====================================
            # Each Keplerian, the activity model, and their Total as separate
            # dense curves over the RAW (γ-subtracted) RV; residual panel shows
            # data − Total. The slow activity model reads cleanly in the time
            # domain; a short-period Keplerian necessarily renders as a fast comb
            # here (its shape lives in the phase-fold) — drawn anyway as its own
            # component, per request.
            t_dense = collect(range(minimum(data.t_rv), maximum(data.t_rv);
                                    length = 4000))
            pidx = (:n_planets in chain_names) ? collect(planet_indices(theta_med)) :
                   collect(1:params.config.max_kplanet)
            kep_dense = [compute_rv_model_planet(theta_med, data, t_dense, k) for k in pidx]
            keep = [any(!iszero, kd) for kd in kep_dense]      # drop inactive/zero slots
            pidx = pidx[keep]; kep_dense = kep_dense[keep]

            # Activity model on the dense grid (GP/AGP latent; AD has no t-only
            # curve → nothing, and we fall back to data-time activity only).
            act_dense = show_activity ? (try
                channel_gp_mean_at(theta_med, residuals, data.rv_err .^ 2,
                                   data.t_rv, t_dense, data.rv_inst, :rv; data=data)
            catch; nothing end) : nothing

            # The RV trend at the likelihood's t_ref, its own component.
            trend_dense = has_trend ? rv_trend(theta_med, data, t_dense) : nothing
            total_dense = reduce(.+, kep_dense; init = zeros(length(t_dense)))
            trend_dense !== nothing && (total_dense = total_dense .+ trend_dense)
            act_dense !== nothing && (total_dense = total_dense .+ act_dense)

            # Data (γ-subtracted) + residuals = data − Total at the data times.
            for (i, ins) in enumerate(inst_names)
                _plot_inst_visible(ins) || continue
                mask = data.rv_inst .== i
                any(mask) || continue
                t_i   = data.t_rv[mask] .- tmin
                raw_i = data.rv[mask] .- rv_gamma(theta_med, i)
                err_i = data.rv_err[mask]
                kep_at_i = zeros(count(mask))
                for k in pidx
                    kep_at_i .+= compute_rv_model_planet(theta_med, data, data.t_rv[mask], k)
                end
                has_trend && (kep_at_i .+= rv_trend(theta_med, data, data.t_rv[mask]))
                res_i = raw_i .- kep_at_i .- act_at_data[mask]
                append!(frame_y, raw_i); append!(frame_e, err_i); append!(frame_r, res_i)
                append!(frame_t, t_i); append!(frame_i, fill(i, length(t_i)))
                mc = inst_color(i, length(inst_names); palette=inst_palette); mk = inst_marker(i)
                ma, ea = _gaia_alphas(ins, gaia_rv_alpha)
                errorbars!(ax, t_i, raw_i, err_i; color=mc, alpha=ea, linewidth=ERRBAR_LW)
                scatter!(ax, t_i, raw_i; color=mc, alpha=ma, marker=mk, markersize=12,
                         strokewidth=2.0, strokecolor=(:black, ma), label=_inst_display(ins))
                errorbars!(ax_r, t_i, res_i, err_i; color=mc, alpha=ea, linewidth=ERRBAR_LW)
                scatter!(ax_r, t_i, res_i; color=mc, alpha=ma, marker=mk, markersize=12,
                         strokewidth=2.0, strokecolor=(:black, ma))
            end

            # Component curves: each planet (gray when single, else along :cool),
            # the activity model (GP color), and the Total (bold black).
            np_draw = length(kep_dense)
            if show_keplerian
                for (j, k) in enumerate(pidx)
                    col = np_draw <= 1 ? NEREUS_COLORS.kep :
                          cgrad(NEREUS_CMAP)[(j - 0.5) / np_draw]
                    _ts_model_line!(ax, t_dense .- tmin, kep_dense[j], col;
                                    label="planet $(('a' + k))")    # star='a', first planet='b'
                    append!(frame_model, kep_dense[j])
                end
            end
            if trend_dense !== nothing
                lines!(ax, t_dense .- tmin, trend_dense;
                       color=NEREUS_COLORS.kep, linewidth=MODEL_LW, linestyle=:dash,
                       label="trend")
                append!(frame_model, trend_dense)
            end
            if act_dense !== nothing && show_activity
                lines!(ax, t_dense .- tmin, act_dense;
                       color=NEREUS_COLORS.gp, linewidth=MODEL_LW, label="activity")
                append!(frame_model, act_dense)
            end
            ncomp = np_draw + (act_dense !== nothing ? 1 : 0) + (trend_dense !== nothing ? 1 : 0)
            if show_total && ncomp >= 2
                _ts_model_line!(ax, t_dense .- tmin, total_dense, NEREUS_COLORS.model;
                                linewidth = RV_TS_MODEL_LW + 0.5, label = "total")
                append!(frame_model, total_dense)
            end
        else
            # === Legacy decorrelation view (raw vs activity-decorrelated) =====
            raw_labeled = false
            for (i, ins) in enumerate(inst_names)
                _plot_inst_visible(ins) || continue
                mask = data.rv_inst .== i
                any(mask) || continue
                t_i   = data.t_rv[mask] .- tmin
                rv_i  = data.rv[mask] .- rv_gamma(theta_med, i)     # raw (γ-subtracted)
                dec_i = rv_i .- act_at_data[mask]                   # activity-decorrelated
                err_i = data.rv_err[mask]
                res_i = residuals[mask]
                append!(frame_y, dec_i); append!(frame_e, err_i); append!(frame_r, res_i)
                append!(frame_t, t_i); append!(frame_i, fill(i, length(t_i)))
                mc = inst_color(i, length(inst_names); palette=inst_palette); mk = inst_marker(i)

                if has_activity
                    inst_ok[i] && append!(frame_raw, rv_i)
                    scatter!(ax, t_i, rv_i; color=(:gray, 0.30), marker=mk,
                             markersize=10, strokewidth=0,
                             label = raw_labeled ? nothing : "raw RV")
                    raw_labeled = true
                end
                ma, ea = _gaia_alphas(ins, gaia_rv_alpha)
                errorbars!(ax, t_i, dec_i, err_i; color=mc, alpha=ea, linewidth=ERRBAR_LW)
                scatter!(ax, t_i, dec_i; color=mc, alpha=ma, marker=mk, markersize=12,
                         strokewidth=2.0, strokecolor=(:black, ma),
                         label = has_activity ? "$(_inst_display(ins)) (decorr.)" : _inst_display(ins))

                errorbars!(ax_r, t_i, res_i, err_i; color=mc, alpha=ea, linewidth=ERRBAR_LW)
                scatter!(ax_r, t_i, res_i; color=mc, alpha=ma, marker=mk, markersize=12,
                         strokewidth=2.0, strokecolor=:black)
            end
            if show_keplerian
                t_dense = collect(range(minimum(data.t_rv), maximum(data.t_rv);
                                        length = 4000))
                # The likelihood's mean minus γ: the live Keplerians plus the
                # trend at the likelihood's t_ref, so the curve is the model the
                # residuals below are taken about.
                kep_dense = compute_rv_model_on_grid(theta_med, data, t_dense;
                                                     include_trend = true)
                _ts_model_line!(ax, t_dense .- tmin, kep_dense, NEREUS_COLORS.kep;
                                label = has_trend ? "Keplerian + trend" : "Keplerian")
                append!(frame_model, kep_dense)
            end
        end

        hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line,
                 linestyle=:dash, linewidth=MODEL_LW)

        ax_r.xlabel = "Time (BJD - $(round(Int, tmin)))"
        # Legend below the panels — never overlaps the data, regardless
        # of orbit phase coverage or scatter range.
        _has_plot_labels(ax) && Legend(ga[3, 1], ax;
                framevisible=false, labelsize=16,
                orientation=:horizontal,
                tellheight=true, tellwidth=false,
                nbanks=2)

        # Y-frame from the data: the points of the instruments that set the
        # limits (not the Gaia RVS epoch RVs by default) with their error bars,
        # and only instruments within 10x the best median error, less any point
        # whose error is over 3x its instrument's median (one
        # wild point must not flatten the series), and the model curves drawn;
        # the residual panel likewise. Points outside are clipped, unmarked.
        # `robust_ylim` keeps the zoom that keeps single-instrument outliers
        # (FEROS at the right edge in HD 18599) out of the frame: quantiles on
        # dense data, every point but 5-robust-sigma outliers on a sparse one
        # (`_tight_ylims_rv!`). Built point-by-point (not grouped by
        # instrument) so it stays aligned with `residuals` for the inlier mask.
        if robust_ylim
            rv_centered = data.rv .- [rv_gamma(theta_med, i) for i in data.rv_inst]
            _tight_ylims_rv!(ax, ax_r, rv_centered, residuals;
                             errs = data.rv_err, extra = frame_model,
                             keep = _ylim_keep_inst(data.rv_inst, params;
                                                    ylim_instruments, ylim_exclude))
        else
            sel = inst_ok[frame_i]
            keep = sel .& _precise_points(frame_e, frame_i; among = sel)
            _frame_all_ylims!(ax, ax_r, frame_y, frame_r, frame_e;
                              extra = vcat(frame_raw, frame_model), keep = keep)
        end

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "rv_timeseries.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# The model curves of the RV time series: thin and translucent, under the
# points, so a short-period Keplerian over a long baseline (a solid comb at full
# opacity) lets the data show through.
const RV_TS_MODEL_ALPHA = 0.45
const RV_TS_MODEL_LW = 1.2
function _ts_model_line!(ax, x, y, col; linewidth = RV_TS_MODEL_LW, kw...)
    p = lines!(ax, x, y; color = (col, RV_TS_MODEL_ALPHA), linewidth = linewidth, kw...)
    translate!(p, 0, 0, -1)
    return p
end

"""
    _precise_points(err, inst; factor = 3, inst_factor = 10, among = trues) -> Vector{Bool}

The points that set an RV time series' y-limits, among the points `among` (those
of the instruments that set them): those of an instrument whose median error is
at most `inst_factor` times that of the most precise such instrument (so the
Gaia RVS epochs, ~100x HARPS, are out whatever their name in the config, unless
they are the ones asked for), less any point whose error is over `factor` times its own
instrument's median (a bad night, a low-S/N spectrum).
"""
function _precise_points(err::AbstractVector{<:Real}, inst::AbstractVector{<:Integer};
                         factor::Real = 3, inst_factor::Real = 10,
                         among::AbstractVector{Bool} = trues(length(err)))
    out = falses(length(err))
    med = Dict{Int, Float64}()
    for i in unique(inst)
        e = [abs(err[j]) for j in eachindex(err) if inst[j] == i && isfinite(err[j]) && among[j]]
        isempty(e) || (med[i] = median(e))
    end
    isempty(med) && return out
    best = minimum(values(med))
    for (j, i) in enumerate(inst)
        haskey(med, i) || continue
        med[i] <= inst_factor * max(best, eps()) || continue
        out[j] = isfinite(err[j]) && abs(err[j]) <= factor * med[i]
    end
    return out
end

"""
    plot_rv_components(chains, params, data; output=nothing, fmt=:png, ...)

RV **component decomposition** time-series: the raw (γ-subtracted) RV with each
Keplerian, the RV trend (when fitted), the activity model, and their Total drawn as separate dense curves,
and a residual panel showing `data − Total`. Distinct from [`plot_rv_timeseries`]
(@ref) (the activity-decorrelated view) — this one keeps the raw data and shows
the model pieces. The activity curve is the GP/AGP latent in identified m/s on
the real data (an ActivityDecorrelation model contributes no t-only curve).
Short-period Keplerians read as a fast comb here by construction; their shape is
the phase-fold's job. Saved as `models/rv_components.<fmt>`.
"""
function plot_rv_components(chains, params, data;
                             output::Union{Nothing, String}=nothing,
                             fmt::Symbol=:png, save_pdf::Bool=false,
                             figsize=FIG_RV, bf_cutoff::Real=10.0,
                             show_keplerian::Bool=true, show_gp::Bool=true,
                             show_total::Bool=true, show_activity::Bool=true,
                             robust_ylim::Bool=false,
                             ylim_instruments=nothing,
                             ylim_exclude=DEFAULT_YLIM_EXCLUDE)
    fig = plot_rv_timeseries(chains, params, data;
                              output=nothing, fmt=fmt, save_pdf=save_pdf,
                              figsize=figsize, bf_cutoff=bf_cutoff,
                              show_keplerian=show_keplerian, show_gp=show_gp,
                              show_total=show_total, show_activity=show_activity,
                              decompose=true, robust_ylim=robust_ylim,
                              ylim_instruments=ylim_instruments,
                              ylim_exclude=ylim_exclude)
    if output !== nothing
        mkpath(joinpath(output, "models"))
        _save_plot(joinpath(output, "models", "rv_components.$fmt"), fig;
                    save_pdf=save_pdf, px_per_unit=3)
    end
    return fig
end


# SB2 double-lined component colors: the two ends of the Nereus :cool
# colormap — primary A = cyan, secondary B = magenta.
const SB2_PRI_COLOR = cgrad(NEREUS_CMAP)[0.0]
const SB2_SEC_COLOR = cgrad(NEREUS_CMAP)[1.0]

# True when the dataset carries any secondary (component-2) RV — i.e. an SB2 fit.
_is_sb2_data(data) = any(==(2), data.rv_comp)

# Winning-model, best-lp reference theta (shared selection logic).
function _sb2_plot_theta(chains, params, bf_cutoff)
    chain_names = Set(names(chains, :parameters))
    if :n_planets in chain_names
        np_all = _draws(chains, :n_planets); modal_np = _mode_int_local(np_all)
        active_idx = findall(np_all .== modal_np)
        isempty(active_idx) && (active_idx = collect(1:_n_flat_draws(chains)))
        td_state = winning_td_state(chains, params, active_idx, modal_np)
        active_idx = winning_config_idx(chains, params, active_idx, td_state)
        theta = Theta{Float64}(params; td=td_state)
    else
        active_idx = collect(1:_n_flat_draws(chains)); theta = Theta{Float64}(params)
    end
    top = _top_lp_draw_pool(chains; bf_cutoff=bf_cutoff)
    let cut = _sorted_intersect(active_idx, top)          # empty cut: keep the winners
        isempty(cut) || (active_idx = cut)
    end
    set_theta_best_lp!(theta, chains, params, active_idx)
    return theta
end

"""
    plot_rv_sb2_timeseries(chains, params, data; output=nothing, …)

RV time series for an SB2 double-lined fit: primary (component 1) and
secondary (component 2) data in distinct colors, with BOTH the primary
(γ + K_A·binary + planet) and secondary (γ − K_B·binary) total model
curves overlaid on one panel. Residuals (data − component-gated
prediction) below. Saved as `models/rv_sb2_timeseries.<fmt>`.
Both panels frame every point with its error bar; `robust_ylim=true`
zooms instead, as [`plot_rv_timeseries`](@ref) does.
"""
function plot_rv_sb2_timeseries(chains, params, data; output=nothing, fmt::Symbol=:png,
                                 save_pdf::Bool=false, figsize=FIG_RV, bf_cutoff::Real=10.0,
                                 robust_ylim::Bool=false)
    with_theme(nereus_theme()) do
        fig = Figure(; size=figsize); ga = fig[1, 1] = GridLayout()
        ax   = Axis(ga[1, 1]; ylabel=rich("RV (m s", superscript("-1"), ")"))
        ax_r = Axis(ga[2, 1]; ylabel="Residuals", yticks = LinearTicks(3),
                        ytickformat = vs -> [string(round(Int, v)) for v in vs])
        rowsize!(ga, 1, Auto(3)); rowsize!(ga, 2, Auto(1))
        linkxaxes!(ax, ax_r); hidexdecorations!(ax; grid=false)
        # glue the residual panel to the main one: they share the x axis
        rowgap!(ga, 0)
        tmin = minimum(data.t_rv)

        theta_med = _sb2_plot_theta(chains, params, bf_cutoff)
        preds, _  = rv_predictions(theta_med, data)          # component-gated
        residuals = data.rv .- preds
        # per-point γ subtraction (barycentric γ shared across A/B; per-instrument
        # if multiple spectrographs) so both components centre on 0.
        g_at = [rv_gamma(theta_med, ins) for ins in data.rv_inst]

        # two total model curves (γ-free Keplerian + trend), primary and secondary
        t_dense = collect(range(minimum(data.t_rv), maximum(data.t_rv); length=4000))
        curve_pri = compute_rv_model_on_grid(theta_med, data, t_dense; include_trend=true, comp=1)
        curve_sec = compute_rv_model_on_grid(theta_med, data, t_dense; include_trend=true, comp=2)
        lines!(ax, t_dense .- tmin, curve_pri; color=SB2_PRI_COLOR, linewidth=MODEL_LW+0.4,
               label="primary (K_A + planet)")
        lines!(ax, t_dense .- tmin, curve_sec; color=SB2_SEC_COLOR, linewidth=MODEL_LW+0.4,
               label="secondary (−K_B)")

        for (cval, ccol, clab) in ((1, SB2_PRI_COLOR, "primary (A)"),
                                    (2, SB2_SEC_COLOR, "secondary (B)"))
            mask = (data.rv_comp .== cval) .& _plot_rv_keep(params, data); any(mask) || continue
            t_i = data.t_rv[mask] .- tmin; raw_i = data.rv[mask] .- g_at[mask]
            err_i = data.rv_err[mask]; res_i = residuals[mask]
            errorbars!(ax, t_i, raw_i, err_i; color=ccol, linewidth=ERRBAR_LW)
            scatter!(ax, t_i, raw_i; color=ccol, markersize=11, strokewidth=1.5,
                     strokecolor=:black, label=clab)
            errorbars!(ax_r, t_i, res_i, err_i; color=ccol, linewidth=ERRBAR_LW)
            scatter!(ax_r, t_i, res_i; color=ccol, markersize=11, strokewidth=1.5, strokecolor=:black)
        end
        hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line, linestyle=:dash, linewidth=MODEL_LW)
        ax_r.xlabel = "Time (BJD - $(round(Int, tmin)))"
        Legend(ga[3, 1], ax; framevisible=false, labelsize=16, orientation=:horizontal,
               tellheight=true, tellwidth=false, nbanks=2)
        if robust_ylim
            _tight_ylims_rv!(ax, ax_r, data.rv .- g_at, residuals;
                             errs = data.rv_err, extra = vcat(curve_pri, curve_sec),
                             keep = _plot_rv_keep(params, data))
        else
            drawn = ((data.rv_comp .== 1) .| (data.rv_comp .== 2)) .& _plot_rv_keep(params, data)
            _frame_all_ylims!(ax, ax_r, (data.rv .- g_at)[drawn], residuals[drawn],
                              data.rv_err[drawn]; extra = vcat(curve_pri, curve_sec))
        end
        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "rv_sb2_timeseries.$fmt"), fig;
                       save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end

"""
    plot_rv_sb2_binary_fold(chains, params, data; binary_k=1, output=nothing, …)

Classic double-lined SB2 phase-fold on the binary period: primary
(component 1) points fold onto +K_A and secondary (component 2) onto
−K_B (anti-phase), two model curves crossing at the systemic velocity.
The circumprimary planet is subtracted from the primary. Saved as
`models/rv_sb2_binary_fold_K<binary_k>.<fmt>`. The data panel frames
every point with its error bar and both model curves, the residual panel
every residual; `robust_ylim=true` zooms instead.
"""
function plot_rv_sb2_binary_fold(chains, params, data; binary_k::Int=1, output=nothing,
                                  fmt::Symbol=:png, save_pdf::Bool=false, figsize=FIG_RV,
                                  bf_cutoff::Real=10.0, robust_ylim::Bool=false)
    with_theme(nereus_theme()) do
        fig = Figure(; size=figsize); ga = fig[1, 1] = GridLayout()
        ax   = Axis(ga[1, 1]; ylabel=rich("RV (m s", superscript("-1"), ")"))
        ax_r = Axis(ga[2, 1]; xlabel="Phase", ylabel="Residuals")
        rowsize!(ga, 1, Auto(3)); rowsize!(ga, 2, Auto(1))
        linkxaxes!(ax, ax_r); hidexdecorations!(ax; grid=false)
        # glue the residual panel to the main one: they share the x axis
        rowgap!(ga, 0)

        theta_med = _sb2_plot_theta(chains, params, bf_cutoff)
        P  = planet_P(theta_med, binary_k)
        t0 = _planet_Tc(theta_med, data, binary_k)
        preds_all, _ = rv_predictions(theta_med, data)
        # binary's own contribution to each point (component-aware): +K_A on comp1,
        # −K_B on comp2. rv_folded = data − (everything except the binary itself).
        bin_pri = compute_rv_model_planet(theta_med, data, data.t_rv, binary_k; comp=1)
        bin_sec = compute_rv_model_planet(theta_med, data, data.t_rv, binary_k; comp=2)
        bin_at  = [data.rv_comp[i] == 1 ? bin_pri[i] : bin_sec[i] for i in eachindex(data.t_rv)]
        rv_folded = data.rv .- (preds_all .- bin_at)
        residuals = data.rv .- preds_all
        phases    = phase_fold(data.t_rv, P, t0)

        ph_fine = collect(range(-0.5, 0.5; length=1000)); t_fine = t0 .+ ph_fine .* P
        curve_pri = compute_rv_model_planet(theta_med, data, t_fine, binary_k; comp=1)
        curve_sec = compute_rv_model_planet(theta_med, data, t_fine, binary_k; comp=2)
        lines!(ax, ph_fine, curve_pri; color=SB2_PRI_COLOR, linewidth=MODEL_LW+0.4, label="primary (+K_A)")
        lines!(ax, ph_fine, curve_sec; color=SB2_SEC_COLOR, linewidth=MODEL_LW+0.4, label="secondary (−K_B)")
        hlines!(ax, 0; color=(:gray, 0.5), linestyle=:dot, linewidth=1)

        for (cval, ccol, clab) in ((1, SB2_PRI_COLOR, "primary (A)"),
                                    (2, SB2_SEC_COLOR, "secondary (B)"))
            mask = (data.rv_comp .== cval) .& _plot_rv_keep(params, data); any(mask) || continue
            errorbars!(ax, phases[mask], rv_folded[mask], data.rv_err[mask]; color=ccol, linewidth=ERRBAR_LW)
            scatter!(ax, phases[mask], rv_folded[mask]; color=ccol, markersize=11,
                     strokewidth=1.5, strokecolor=:black, label=clab)
            errorbars!(ax_r, phases[mask], residuals[mask], data.rv_err[mask]; color=ccol, linewidth=ERRBAR_LW)
            scatter!(ax_r, phases[mask], residuals[mask]; color=ccol, markersize=11,
                     strokewidth=1.5, strokecolor=:black)
        end
        hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line, linestyle=:dash, linewidth=MODEL_LW)
        Legend(ga[3, 1], ax; framevisible=false, labelsize=16, orientation=:horizontal,
               tellheight=true, tellwidth=false, nbanks=2)
        if robust_ylim
            _tight_ylims_rv!(ax, ax_r, rv_folded, residuals;
                             errs = data.rv_err, extra = vcat(curve_pri, curve_sec),
                             keep = _plot_rv_keep(params, data))
        else
            drawn = ((data.rv_comp .== 1) .| (data.rv_comp .== 2)) .& _plot_rv_keep(params, data)
            _frame_all_ylims!(ax, ax_r, rv_folded[drawn], residuals[drawn],
                              data.rv_err[drawn]; extra = vcat(curve_pri, curve_sec))
        end
        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "rv_sb2_binary_fold_K$binary_k.$fmt"), fig;
                       save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end

"""
    plot_rv_phasefold(chains, params, data;
                       planet=1, output=nothing, fmt=:png, figsize=FIG_RV,
                       n_draws=10000)

RV data phase-folded on one planet's period, other planets subtracted.
Points colored by instrument (`inst_color`). `inst_palette = :cool` (default) spreads
the instruments over pastel samples of the cool colormap; `inst_palette = :classical`
gives the "classical" fold with categorical colors (Okabe-Ito, colorblind-safe, then
eight more; see `CLASSICAL_INST_COLORS`). In a job config it goes in
`output.plot_kwargs`, and then the RV time series uses the same colors.
`color_by = :bjd` colours the points by observation time instead (the `cool`
colormap with a BJD colorbar; instruments keep their markers and the legend);
`color_by = :instrument` (default) is the per-instrument colouring above.
Matches EMPEROR's paint_fold_rv: 10K model points, 10K CI draws.

For an SB2 fit: folding the binary block delegates to the double-lined
`plot_rv_sb2_binary_fold`; folding a circumprimary planet uses ONLY the
primary (component-1) points (the planet is invisible in the secondary).

The data panel frames every drawn point with its error bar, the model
curve and the binned points; the residual panel frames every residual.
`robust_ylim=true` zooms on the signal instead, and leaves outliers --
including a point the model misses -- outside the axes.
"""
function plot_rv_phasefold(chains, params, data;
                            planet::Int=1,
                            output::Union{Nothing, String}=nothing,
                            fmt::Symbol=:png,
                            save_pdf::Bool=false,
                            figsize=FIG_RV_FOLD,
                            n_draws::Int=RV_FOLD_N_DRAWS,
                            bf_cutoff::Real=10.0,
                            credmass::Real=0.85,
                            subtract_gp::Bool=true,
                            robust_ylim::Bool=false,
                            ylim_instruments=nothing,
                            ylim_exclude=DEFAULT_YLIM_EXCLUDE,
                            inst_palette=:cool,
                            color_by=:instrument,
                            bin::Bool=false,
                            bin_target::Int=12,
                            gaia_rv_alpha=nothing,
                            _into=nothing)
    has_rv(params.config.planet_modes[planet]) || return nothing
    inst_palette = _inst_palette(inst_palette)
    color_by = Symbol(color_by)   # a job config passes a String
    color_by in (:instrument, :bjd) || throw(ArgumentError(
        "color_by must be :instrument or :bjd, got :$color_by"))
    # SB2 binary block → the dedicated double-lined fold.
    if planet <= length(params.layout.planet_blocks) &&
       params.layout.planet_blocks[planet] isa SB2Block
        return plot_rv_sb2_binary_fold(chains, params, data; binary_k=planet,
                                        output=output, fmt=fmt, save_pdf=save_pdf,
                                        figsize=figsize, bf_cutoff=bf_cutoff,
                                        robust_ylim=robust_ylim)
    end
    with_theme(nereus_theme()) do
        # `_into = (fig, pos)`: draw the fold into `pos` of an existing figure
        # (the composite `plot_rv_phasefold_astrom_sky`), saving nothing.
        if _into === nothing
            fig = Figure(; size=figsize)
            ga = fig[1, 1] = GridLayout()
        else
            fig = _into[1]
            ga = GridLayout(_into[2])
        end

        ax = Axis(ga[1, 1]; ylabel=rich("RV (m s", superscript("-1"), ")"))
        ax_r = Axis(ga[2, 1]; xlabel="Phase",
                     ylabel="Residuals", yticks = LinearTicks(3),
                        ytickformat = vs -> [string(round(Int, v)) for v in vs])
        rowsize!(ga, 1, Auto(3))
        rowsize!(ga, 2, Auto(1))
        linkxaxes!(ax, ax_r)
        hidexdecorations!(ax; grid=false)
        # glue the residual panel to the main one: they share the x axis
        rowgap!(ga, 0)

        # Reference model and band draws (`_fold_reference`)
        # (`_fold_reference`): the draws of the winning model and noise
        # configuration of a trans-dim chain (every draw otherwise), cut to the
        # joint credible region of this planet's orbit -- not an lp window, which
        # on a high-d chain keeps either the MAP sliver (fake-tight) or the whole
        # degenerate tail -- and their max-lp draw. That draw de-trends the data
        # (the marginal-median theta is jointly inconsistent and mis-subtracts
        # the OTHER planets: b at K=141 leaked ±several m/s into small-planet
        # folds), gives the residuals and is the line.
        ref = _fold_reference(chains, params, planet; credmass = credmass)
        if ref === nothing
            @warn "No samples with the modal planet count, skipping"
            return fig
        end
        theta_med, active_idx = ref
        # Is this SLOT live in the winning model? Not `planet ≤ modal_np`:
        # after a death mid-list the live slots are not 1:modal_np, and that
        # test folded a parked slot while skipping a live one.
        if theta_med.td !== nothing && !(planet in planet_indices(theta_med))
            @warn "Planet K=$planet is not active in the winning model; " *
                  "skipping phase-fold"
            return fig
        end

        # Fold around the planet's inferior CONJUNCTION (the constrained phase
        # λ = Mo + ω), NOT periastron, which ω sets and is ill-determined at
        # low/moderate e. The data and the band share this origin.
        ph_fine = collect(range(-0.5, 0.5; length=1000))
        fb = _fold_band(chains, params, data, theta_med, planet, active_idx, ph_fine;
                        n_draws = n_draws)
        P, t0 = fb.P, fb.t0

        # Subtract other planets + gamma + trend
        preds_all, _ = rv_predictions(theta_med, data)
        preds_planet = compute_rv_model_planet(theta_med, data, data.t_rv, planet)
        rv_folded = data.rv .- (preds_all .- preds_planet)
        phases_data = phase_fold(data.t_rv, P, t0)
        residuals = data.rv .- preds_all

        # Phase-fold = the pure ORBIT. On an RM-enabled fit, drop the in-transit
        # RV points: the Rossiter-McLaughlin anomaly is a sub-hour feature that is
        # invisible on a full-period fold and poisons the phase bins, so it lives
        # in the dedicated rm_anomaly plot instead. In-transit window = where the
        # RM model is non-negligible around the folded planet's conjunction t0.
        keep = trues(length(data.t_rv))
        isempty(_plot_excluded_keys()) || (keep .&= _plot_rv_keep(params, data))
        # SB2: a circumprimary planet is invisible in the secondary's lines —
        # fold only the primary (component-1) points.
        _is_sb2_data(data) && (keep .&= data.rv_comp .== 1)
        if any(has_any_rm, params.config.planet_modes)
            wide = collect(range(t0 - P / 6, t0 + P / 6; length = 1000))
            rmw = _rm_curve_at(theta_med, data, wide)
            amax = maximum(abs, rmw)
            if amax > 0
                half = 1.2 * maximum((abs(wide[i] - t0) for i in eachindex(wide)
                                      if abs(rmw[i]) > 0.02 * amax); init = 0.0)
                @. keep &= abs(mod(data.t_rv - t0 + P / 2, P) - P / 2) >= half
            end
        end

        # GP cleaning: when a global GP is active on :rv, subtract its
        # mean at each data time so the phasefold shows the pure-orbit
        # signal (EMPEROR convention). Disable via `subtract_gp=false`.
        # Per-instrument restricted GPs are not yet handled.
        # `channel_gp_mean_at` dispatches on the active noise model:
        # celerite kernels use the passed residuals; the Rajpaul
        # ActivityGP (whose activity lives in the COVARIANCE, so a
        # mean-only subtraction would leave it smeared over the fold)
        # is routed through its multi-channel predictive mean via the
        # `data=` kwarg — same conventions as the likelihood.
        if subtract_gp
            gp_at_data = try
                channel_gp_mean_at(theta_med, residuals,
                                    data.rv_err .^ 2,
                                    data.t_rv, data.t_rv,
                                    data.rv_inst, :rv; data = data)
            catch err
                @warn "GP cleaning failed in phasefold; plotting raw residuals" exception=err
                nothing
            end
            if gp_at_data !== nothing
                rv_folded = rv_folded .- gp_at_data
                residuals = residuals .- gp_at_data
            end
        end

        # The 1/2/3σ bands: the credible draws evaluated at the real times of
        # the reference cycle centred on the data (`_fold_band`), the spread of
        # the models where the data are. Not each draw re-folded on its own
        # conjunction and period: with a broad period, draws that agree at the
        # data disagree at a common phase, and that band was many times wider
        # than the models' spread at the data.
        ci = fb.band
        band!(ax, ph_fine, ci.lo3, ci.hi3; color=(NEREUS_COLORS.ci, CI_ALPHA_3SIGMA))
        band!(ax, ph_fine, ci.lo2, ci.hi2; color=(NEREUS_COLORS.ci, CI_ALPHA_2SIGMA))
        band!(ax, ph_fine, ci.lo1, ci.hi1; color=(NEREUS_COLORS.ci, CI_ALPHA_1SIGMA))

        # Time coloring
        tmin = minimum(data.t_rv)
        tmax = maximum(data.t_rv)

        # Plot per-instrument data (reduced alpha for dense datasets)
        inst_names = params.config.instruments.rv_names
        n_total = length(data.t_rv)
        data_alpha = n_total > 1000 ? 0.4 : n_total > 500 ? 0.6 : 0.9

        # Point colour: the instrument's, or the BJD on the `cool` colormap.
        tlim = tmax > tmin ? (tmin, tmax) : (tmin - 0.5, tmin + 0.5)
        pt_color(i, mask) = color_by === :bjd ?
            (color = data.t_rv[mask], colormap = NEREUS_CMAP, colorrange = tlim) :
            (color = inst_color(i, length(inst_names); palette=inst_palette),)
        leg_elems = Any[]; leg_names = String[]
        for (i, ins) in enumerate(inst_names)
            _plot_inst_visible(ins) || continue
            mask = (data.rv_inst .== i) .& keep
            ma, ea = _gaia_alphas(ins, gaia_rv_alpha)

            # Error bars as plot_rv_timeseries draws them: opaque, in the
            # point's own colour, under the marker (Gaia RVS translucent).
            errorbars!(ax, phases_data[mask], rv_folded[mask],
                        data.rv_err[mask];
                        pt_color(i, mask)..., alpha=ea, linewidth=ERRBAR_LW)
            scatter!(ax, phases_data[mask], rv_folded[mask];
                      pt_color(i, mask)...,
                      marker=inst_marker(i), markersize=13,
                      strokewidth=1.5, strokecolor=(:black, ma),
                      alpha=min(data_alpha, ma))
            push!(leg_elems, MarkerElement(;
                      color = color_by === :bjd ? (:white, 0.9) :
                              inst_color(i, length(inst_names); palette=inst_palette),
                      marker = inst_marker(i), markersize = 13,
                      strokewidth = 1.5, strokecolor = :black))
            (nm = _inst_display(ins); nm in leg_names && (nm = String(ins)); push!(leg_names, nm))

            errorbars!(ax_r, phases_data[mask], residuals[mask],
                        data.rv_err[mask];
                        pt_color(i, mask)..., alpha=ea, linewidth=ERRBAR_LW)
            scatter!(ax_r, phases_data[mask], residuals[mask];
                      pt_color(i, mask)...,
                      marker=inst_marker(i), markersize=13,
                      strokewidth=1.5, strokecolor=(:black, ma),
                      alpha=min(data_alpha, ma))
        end
        color_by === :bjd && Colorbar(ga[1:2, 2]; colormap = NEREUS_CMAP,
                                      limits = tlim, label = "BJD",
                                      tickformat = vs -> [string(round(Int, v)) for v in vs])

        # Phase-binned overlay — occupancy-scaled MEDIAN bins
        # (`bin_phasefold`, the same robust binner as the transit
        # folds): median bins shrug off outliers that drag a weighted
        # mean, which matters exactly when the fold is hard to read.
        # The bins are made of the points that set the y-limits: a Gaia RVS
        # epoch RV (150 m/s) would give a bin an error bar that spans the figure.
        # Whatever their name, an instrument 10x less precise than the best of
        # those that set the limits does not set them either (every point of
        # the others does, a lone one the model misses included).
        ykeep = keep .& _ylim_keep_inst(data.rv_inst, params;
                                        ylim_instruments, ylim_exclude)
        ykeep = ykeep .& _precise_points(data.rv_err, data.rv_inst; factor = Inf, among = ykeep)
        xb = Float64[]; yb = Float64[]; eb = Float64[]
        if bin && count(ykeep) > 50
            xb, yb, eb = bin_phasefold(phases_data[ykeep], rv_folded[ykeep];
                                        target = bin_target, xlo = -0.5, xhi = 0.5,
                                        min_count = 4)
            errorbars!(ax, xb, yb, eb;
                        color=NEREUS_COLORS.rv_bin, linewidth=2.5)
            scatter!(ax, xb, yb;
                      color=NEREUS_COLORS.rv_bin, markersize=14,
                      strokewidth=2, strokecolor=:black)

            xb_r, yb_r, eb_r = bin_phasefold(phases_data[ykeep], residuals[ykeep];
                                              target = bin_target, xlo = -0.5,
                                              xhi = 0.5, min_count = 4)
            errorbars!(ax_r, xb_r, yb_r, eb_r;
                        color=NEREUS_COLORS.rv_bin, linewidth=2.5)
            scatter!(ax_r, xb_r, yb_r;
                      color=NEREUS_COLORS.rv_bin, markersize=14,
                      strokewidth=2, strokecolor=:black)
        end

        # Model line = the reference (max-lp) model the points are de-trended
        # with and the residuals are computed against, on the same times as
        # the band. The pointwise median of the draws is no one model.
        lines!(ax, ph_fine, fb.line;
                color=:black, linewidth=3)

        hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line,
                 linestyle=:dash, linewidth=MODEL_LW)

        # Y-frame. By default every drawn point with its error bar, the
        # model median and the binned points (`_frame_all_ylims!`); never
        # the CI bands, which can spike to ±100s at poorly constrained
        # phases. A point the model misses is the one the fold has to
        # show: the zoom below put a lone periastron RV that a joint
        # RV+astrometry fit did not reach outside both panels.
        # `robust_ylim` keeps that zoom -- the SIGNAL (model median +
        # binned points + central data quantiles), with outliers out of
        # view. This is the LAST limits-setting call on these axes -- an
        # earlier version set limits mid-function and was silently
        # overwritten by a second mechanism down here.
        # Both panels are framed on the points they draw (`keep`): the
        # in-transit RM points are not drawn and must not set the scale.
        if robust_ylim
            _fmax(v) = (f = filter(isfinite, v); isempty(f) ? -Inf : maximum(f))
            fold_k = rv_folded[ykeep]
            res_k  = residuals[ykeep]
            err_k = [isfinite(x) ? abs(Float64(x)) : 0.0 for x in data.rv_err[ykeep]]
            if isempty(yb)
                # Sparse fold, no binned overlay: the points ARE the signal,
                # so frame all of them except true outliers (residual beyond
                # 5 robust sigma). The 10-90% quantile zoom below put a fifth
                # of the points out of view whatever their scatter -- seven
                # of 33 on a jitter-dominated hot-Jupiter fold.
                inl = _fold_inliers(res_k)
                bounds = vcat(fold_k[inl] .- err_k[inl], fold_k[inl] .+ err_k[inl])
                rmax = _fmax(abs.(res_k[inl]))
                rpad = 1.4      # the extreme marker clears the frame
            else
                flo = filter(isfinite, fold_k .- err_k)
                fhi = filter(isfinite, fold_k .+ err_k)
                bounds = vcat(isempty(flo) ? Float64[] : [quantile(flo, 0.10)],
                              isempty(fhi) ? Float64[] : [quantile(fhi, 0.90)],
                              yb .- eb, yb .+ eb)
                res_fin = filter(isfinite, res_k)
                rmax = isempty(res_fin) ? 0.0 :
                       max(abs(quantile(res_fin, 0.10)),
                           abs(quantile(res_fin, 0.90)))
                rpad = 1.3
            end
            _data_model_ylims!(ax, bounds; extra = fb.line, pad_frac = 0.15)
            isfinite(rmax) && rmax > 0 && ylims!(ax_r, -rpad * rmax, rpad * rmax)
        else
            _frame_all_ylims!(ax, ax_r, rv_folded[ykeep], residuals[ykeep],
                              data.rv_err[ykeep];
                              extra = vcat(fb.line, yb .- eb, yb .+ eb,
                                           _band_extra(rv_folded[ykeep], data.rv_err[ykeep],
                                                       vcat(fb.line, yb .- eb, yb .+ eb), ci)))
        end


        ph_lo, ph_hi = extrema(phases_data)
        ph_pad = 0.02 * (ph_hi - ph_lo)
        if isfinite(ph_lo) && isfinite(ph_hi) && ph_pad > 0
            xlims!(ax, ph_lo - ph_pad, ph_hi + ph_pad)
            xlims!(ax_r, ph_lo - ph_pad, ph_hi + ph_pad)
        end

        # In-axis legend; corner chosen by data density so the box
        # parks over the emptiest quadrant of the phase-fold. The
        # semi-transparent white background still keeps any stray
        # marker readable through it.
        shown = _plot_rv_keep(params, data)
        corner = all(shown) ? _best_legend_corner(phases_data, rv_folded) :
                 _best_legend_corner(phases_data[shown], rv_folded[shown])
        n_inst = length(inst_names)
        isempty(leg_names) || axislegend(ax, leg_elems, leg_names;
                    position = corner,
                    framevisible = true,
                    framecolor = (:black, 0.3),
                    backgroundcolor = (:white, 0.85),
                    labelsize = 12,
                    patchsize = (18, 12),
                    margin = (10, 10, 10, 10),
                    nbanks = n_inst > 4 ? 2 : 1)

        if output !== nothing && _into === nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "RV_phasefold_K$planet.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end
