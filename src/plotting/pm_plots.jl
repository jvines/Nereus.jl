# Photometry/transit plots: timeseries and phase-fold.

"""
    plot_pm_timeseries(chains, params, data;
                        output=nothing, fmt=:png, figsize=FIG_PM,
                        instrument_labels=nothing)

Transit photometry over time with pointwise posterior-median transit model and
data-minus-model residuals. Per-instrument panels.

The model is the pointwise median of the posterior draws, drawn as a line on a
fine grid over the stretches the instrument covers (no line across a gap),
each grid point integrated over the nearest cadence's exposure; the residuals
use the same median at each cadence. Every mid-transit of each transiting
planet in the panel's time range is marked at the top with the planet's
letter. The flux axis frames every in-transit cadence and the model's full
dip, so no transit floor is clipped.

`instrument_labels` maps instrument keys to the text shown on their panels (also taken
by [`plot_pm_phasefold`](@ref)), e.g.
`Dict("TESS_Sector_5_S5_QLP" => "TESS S5")`; a key not in it shows as given.
"""
@fontsizes function plot_pm_timeseries(chains, params, data;
                             output::Union{Nothing, String}=nothing,
                             fmt::Symbol=:png,
                             save_pdf::Bool=false,
                             figsize=FIG_PM,
                             instrument_labels=nothing)
    n_phot = length(data.t_phot)
    n_phot > 0 || return nothing

    with_theme(nereus_theme()) do
        # Median θ conditioned on the winning model (N_p == modal_np
        # plus modal noise pattern). See rv_plots.jl for rationale.
        chain_names = Set(names(chains, :parameters))
        if :n_planets in chain_names
            np_all = _draws(chains, :n_planets)
            modal_np = _mode_int_local(np_all)
            active_idx = findall(np_all .== modal_np)
            isempty(active_idx) && (active_idx = 1:_n_flat_draws(chains))
            td_state = winning_td_state(chains, params, active_idx, modal_np)
            active_idx = winning_config_idx(chains, params, active_idx, td_state)
            theta_med = Theta{Float64}(params; td=td_state)
        else
            active_idx = 1:_n_flat_draws(chains)
            theta_med = Theta{Float64}(params)
        end
        theta_med = _theta_median(chains, params; active_idx=collect(active_idx))

        inst_names = params.config.instruments.pm_names

        for (ins_idx, ins) in enumerate(inst_names)
            mask = data.phot_inst .== ins_idx
            count(mask) == 0 && continue

            t_i    = data.t_phot[mask]
            flux_i = data.flux[mask]
            err_i  = data.flux_err[mask]

            # Real transit model at every cadence (for residuals), integrated
            # over each cadence's exposure as in the likelihood
            # The same draws give the line, on a fine grid over the covered
            # stretches, and the cadence model and residuals (`data_mask`).
            exp_i = _cadence_exposures(data, mask)
            tg, eg, brk = _pm_model_grid(t_i, exp_i)
            ps = _transit_posterior(chains, params, data, tg, ins_idx;
                    pool=collect(active_idx), exposure=eg,
                    n_draws=min(2000,length(active_idx)), data_mask=mask)
            model_line = ps.bands.curve.median
            model_at_data = ps.bands.model.median
            res_ppm = ps.bands.residuals.median .* 1e6
            # In-transit cadences (where the transit-only model dips) and the
            # mid-transit epochs, from the posterior-median parameters.
            in_tr = _pm_in_transit(compute_transit_model_on_grid(theta_med, data, t_i, ins_idx;
                                                                 exposure = exp_i, trend = false))
            epochs = _transit_epochs(theta_med, data, extrema(t_i)...)
            has_marks = any(e -> !isempty(e[2]), epochs)

            fig = Figure(; size = figsize)
            ga  = fig[1, 1] = GridLayout()

            ax   = Axis(ga[1, 1]; ylabel="Relative Flux", ylabelpadding = 6.0)
            ax_r = Axis(ga[2, 1]; xlabel="BJD", ylabel="O \u2212 C (ppm)", ylabelpadding = 4.0,
                        yticks = LinearTicks(3),
                        ytickformat = vs -> [string(round(Int, v)) for v in vs])
            text!(ax, 0.035, 0.92; text = _pm_label(ins, instrument_labels), align = (:left, :top),
                   space = :relative,
                   fontsize = _fs(:annotationsize, clamp(figsize[2] / 22, 12, 22)))
            rowsize!(ga, 1, Relative(3/4))
            rowsize!(ga, 2, Relative(1/4))
            linkxaxes!(ax, ax_r)
            hidexdecorations!(ax; grid=false)
            # glue the residual panel to the main one: they share the x axis
            rowgap!(ga, 0)

            # Limits first, so the alpha below is judged on the final axis
            # box: the raw-cadence quantiles, widened to the model's full dip
            # and to every in-transit cadence, with a strip on top for the
            # transit marks.
            flims = _pm_timeseries_ylims(flux_i, vcat(model_at_data, model_line), in_tr;
                                         top_extra = has_marks ? 0.12 : 0.0)
            flims === nothing || ylims!(ax, flims...)
            _tight_ylims!(ax_r, res_ppm; pad_frac = 0.30, symmetric=true)
            ylo, yhi = flims === nothing ? extrema(filter(isfinite, flux_i)) : flims
            alpha, alpha_bar = _overlap_alpha(ax, t_i, flux_i, err_i, extrema(t_i), (ylo, yhi);
                                          markersize = 5)
            _raw_points!(ax, t_i, flux_i, err_i, alpha, alpha_bar; markersize = 5)

            tl, ml = _with_breaks(tg, model_line, brk)
            lines!(ax, tl, ml; color = NEREUS_COLORS.model, linewidth = MODEL_LW)
            has_marks && flims !== nothing &&
                _mark_transits!(ax, epochs, flims; fontsize = _fs(:annotationsize, clamp(figsize[2] / 30, 10, 18)))

            scatter!(ax_r, t_i, res_ppm;
                      color=(NEREUS_COLORS.pm_marker, alpha),
                      markersize=5, strokewidth=0)
            hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line,
                     linestyle=:dash, linewidth=MODEL_LW)

            if output !== nothing
                mkpath(joinpath(output, "models"))
                _save_plot(joinpath(output, "models", "pm_timeseries_$ins.$fmt"), fig;
                            save_pdf=save_pdf)
            end
        end
    end
end


"""
    plot_pm_phasefold(chains, params, data;
                       planet=1, output=nothing, fmt=:png, figsize=FIG_PM,
                       n_bins=nothing,
                       phase_window=(-0.025, 0.025), instrument_labels=nothing)

Transit data phase-folded on one planet's period, with a pointwise posterior-median
transit model overlaid and data-minus-model residuals. The other planets'
transits are subtracted from the folded data, and every model is integrated
over the cadences' exposure times as in the likelihood.

`phase_window` defaults to ±0.025 — appropriate for short-period
hot-Jupiter / sub-Neptune transits where the dip lives in ≤ 5% of
the orbit. Pass a wider tuple for longer-duration grazing transits.

`instrument_labels` maps instrument keys to panel text, as in [`plot_pm_timeseries`](@ref).
"""
@fontsizes function plot_pm_phasefold(chains, params, data;
                            planet::Int=1,
                            output::Union{Nothing, String}=nothing,
                            fmt::Symbol=:png,
                            save_pdf::Bool=false,
                            figsize=FIG_PM_FOLD,
                            n_bins::Union{Nothing, Int}=nothing,
                            bin::Bool=false,
                            bin_target::Int=15,
                            credmass::Real=0.85,
                            phase_window::Tuple{<:Real, <:Real}=(-0.025, 0.025),
                            instrument_labels=nothing)
    n_phot = length(data.t_phot)
    n_phot > 0 || return nothing
    # A slot without a photometric mode (RV_ONLY, …) has no transit: folding
    # the light curves on its period drew a flat "transit model" over data
    # that happened to contain another planet's transits.
    if !has_pm(params.config.planet_modes[planet])
        @warn "Planet K=$planet has no transit (mode $(params.config.planet_modes[planet])); " *
              "skipping the transit fold"
        return nothing
    end

    with_theme(nereus_theme()) do
        chain_names = Set(names(chains, :parameters))

        # Active sample mask: condition on the winning model (modal N_p, its
        # modal live slots, modal noise). If slot `planet` is not live in it,
        # the transit is not part of the winning model and we skip (below).
        if :n_planets in chain_names
            np_all = _draws(chains, :n_planets)
            modal_np = _mode_int_local(np_all)
            active_idx = findall(np_all .== modal_np)
            isempty(active_idx) && (active_idx = 1:_n_flat_draws(chains))
            td_state = winning_td_state(chains, params, active_idx, modal_np)
            active_idx = winning_config_idx(chains, params, active_idx, td_state)
            theta_med = Theta{Float64}(params; td=td_state)
        else
            active_idx = 1:_n_flat_draws(chains)
            theta_med = Theta{Float64}(params)
        end

        # Band draw pool = JOINT credible region of this planet's params (the
        # Nereus default; same mechanism as the RV fold). Keeps the central
        # `credmass` of draws in (P, b, rr, sesinw, secosw, …), excluding the
        # degenerate tail that frays the band. See `_credible_region_pool`.
        cred_idx = _credible_region_pool(chains, params, planet; credmass=credmass)
        let cut = _sorted_intersect(active_idx, cred_idx)   # empty: keep winners
            isempty(cut) || (active_idx = cut)
        end

        # Parameter medians define phase coordinates only.
        theta_med = _theta_median(chains, params; active_idx=collect(active_idx))
        # Is this SLOT live in the winning model? Not `planet ≤ modal_np`:
        # after a death mid-list the live slots are not 1:modal_np.
        if theta_med.td !== nothing && !(planet in planet_indices(theta_med))
            @warn "Planet K=$planet is not active in the winning model; " *
                  "skipping phase-fold"
            return nothing
        end

        P  = planet_P(theta_med, planet)
        t0 = _planet_Tc(theta_med, data, planet)

        phases = phase_fold(data.t_phot, P, t0)

        # Resolve the periastron cores of the same seeded draws used by the
        # transit band, including PM_ONLY planets without an RV amplitude.
        grid_elements = NTuple{6,Float64}[]
        tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
        for idx in _fold_draws(active_idx, 2000, MersenneTwister(1))
            draw = _theta_from_chain_row(chains, params, idx; tdc, cols)
            pd = planet_P(draw, planet)
            ed, wd = planet_e_w(draw, planet)
            isfinite(pd) && pd > 0 && isfinite(ed) && 0 <= ed < 1 && isfinite(wd) || continue
            push!(grid_elements, (0.0, pd, ed, wd, 0.0, 0.0))
        end
        er, wr = planet_e_w(theta_med, planet)
        push!(grid_elements, (0.0, P, er, wr, 0.0, 0.0))
        tp_ref = _fold_periastron(theta_med, data, planet, t0)
        ph_grid = _fold_refined_grid(collect(range(phase_window...; length=2000)),
                                     P, (tp_ref-t0)/P, grid_elements)

        inst_names = params.config.instruments.pm_names

        for (ins_idx, ins) in enumerate(inst_names)
            mask = data.phot_inst .== ins_idx
            count(mask) == 0 && continue

            ph_i   = phases[mask]
            flux_i = data.flux[mask]
            err_i  = data.flux_err[mask]
            t_i    = data.t_phot[mask]

            ph_fine = ph_grid
            t_fine = t0 .+ ph_fine .* P
            ps = _transit_posterior(chains, params, data, t_fine, ins_idx;
                    planet, trend=false, exposure=_instrument_exposure(data, mask),
                    pool=collect(active_idx), fold_phase=ph_fine,
                    fold_reference=theta_med, fold_t0=t0,
                    n_draws=min(2000, length(active_idx)), data_mask=mask)
            ci = ps.bands.curve
            # The line at each point's phase plus its residual: point, line and
            # O − C are one statistic (`_transit_posterior`).
            flux_i = ps.bands.line_data.median .+ ps.bands.residuals.median
            model_at_data = ps.bands.signal.median
            res_ppm = ps.bands.residuals.median .* 1e6

            fig = Figure(; size = figsize)
            ga  = fig[1, 1] = GridLayout()

            ax   = Axis(ga[1, 1]; ylabel="Relative Flux", ylabelpadding = 6.0)
            ax_r = Axis(ga[2, 1]; xlabel="Phase",
                                  ylabel="O \u2212 C (ppm)", ylabelpadding = 4.0,
                                  yticks = LinearTicks(3),
                        ytickformat = vs -> [string(round(Int, v)) for v in vs])
            # Name the band: one file is written per instrument, so without it
            # the panels are indistinguishable once they are in a paper.
            text!(ax, 0.035, 0.92; text = _pm_label(ins, instrument_labels), align = (:left, :top),
                  space = :relative,
                  fontsize = _fs(:annotationsize, clamp(figsize[2] / 22, 12, 22)))
            rowsize!(ga, 1, Relative(3/4))
            rowsize!(ga, 2, Relative(1/4))
            linkxaxes!(ax, ax_r)
            hidexdecorations!(ax; grid=false)
            # glue the residual panel to the main one: they share the x axis
            rowgap!(ga, 0)

            ph_lo, ph_hi = phase_window
            xlims!(ax,   ph_lo, ph_hi)
            xlims!(ax_r, ph_lo, ph_hi)

            # Binned overlay — robust occupancy-scaled median bins over the
            # window by default (`bin_phasefold` picks the bin count from the
            # in-window cadence count); an explicit `n_bins` overrides, but a
            # forced-fine grid drops below min_count and renders almost no
            # bins (measured: n_bins=40 over ~100 in-window cadences → 1 bin).
            nb_kw = n_bins isa Int && n_bins > 0 ? n_bins : nothing
            xb = Float64[]; yb = Float64[]; eb = Float64[]; rb = Float64[]; erb = Float64[]
            if bin
                xb, yb, eb = bin_phasefold(ph_i, flux_i; target = bin_target,
                                            nbins = nb_kw, xlo = ph_lo, xhi = ph_hi)
                _, rb, erb = bin_phasefold(ph_i, res_ppm; target = bin_target,
                                            nbins = nb_kw, xlo = ph_lo, xhi = ph_hi)
            end

            # Limits BEFORE anything is drawn: the marker alpha below is set
            # from how the points crowd this exact axis box. Framed on the
            # model and the bins, not on the raw cadences (`_fold_flux_ylims`).
            in_window = ph_lo .<= ph_i .<= ph_hi
            # The 3σ band is drawn, so it is framed: its transit floor lies
            # below the median's, and framed on the median it was cut off at
            # the bottom edge. `top_extra` leaves a strip free for the label.
            flims = _fold_flux_ylims(vcat(ci.lo3, ci.hi3, ci.median), yb, eb,
                                     flux_i[in_window]; top_extra = 0.12)
            flims === nothing || ylims!(ax, flims...)
            rlims = _fold_resid_ylims(rb, erb, res_ppm[in_window])
            rlims === nothing || ylims!(ax_r, rlims...)

            ylo, yhi = flims === nothing ? extrema(filter(isfinite, flux_i)) : flims
            alpha, alpha_bar = _overlap_alpha(ax, ph_i, flux_i, err_i, (ph_lo, ph_hi), (ylo, yhi);
                                          markersize = 4)
            _raw_points!(ax, ph_i, flux_i, err_i, alpha, alpha_bar; markersize = 4)

            band!(ax, ph_fine, ci.lo3, ci.hi3;
                   color=(NEREUS_COLORS.ci, CI_ALPHA_3SIGMA))
            band!(ax, ph_fine, ci.lo2, ci.hi2;
                   color=(NEREUS_COLORS.ci, CI_ALPHA_2SIGMA))
            band!(ax, ph_fine, ci.lo1, ci.hi1;
                   color=(NEREUS_COLORS.ci, CI_ALPHA_1SIGMA))

            # The curve and cadence corrections summarize the same draws.
            lines!(ax, ph_fine, ci.median;
                    color=NEREUS_COLORS.model, linewidth=MODEL_LW)

            if !isempty(xb)
                errorbars!(ax, xb, yb, eb;
                            color=NEREUS_COLORS.pm_bin,
                            linewidth=2.5)
                scatter!(ax, xb, yb;
                          color=NEREUS_COLORS.pm_bin, markersize=12,
                          strokewidth=1.5, strokecolor=:black)
            end

            scatter!(ax_r, ph_i, res_ppm;
                      color=(NEREUS_COLORS.pm_marker, alpha),
                      markersize=4, strokewidth=0)
            hlines!(ax_r, 0; color=NEREUS_COLORS.zero_line,
                     linestyle=:dash, linewidth=MODEL_LW)

            if output !== nothing
                mkpath(joinpath(output, "models"))
                _save_plot(joinpath(output, "models",
                            "Transit_phasefold_K$(planet)_$(ins).$fmt"), fig;
                            save_pdf=save_pdf)
            end
        end
    end
end

"""
    _pm_fold_data(theta, data, mask, ins_idx, planet) -> (flux, model)

The cadences of instrument `ins_idx` (`mask`) as a phase fold of `planet` shows
them, and the model drawn through them. Models are integrated over each
cadence's exposure, as in the likelihood. The other planets' transits and the
instrument's baseline trend come out of the folded flux, so only this planet's
dip shows on a flat baseline at 1 + offset. The fold's model curve is evaluated
at the reference epoch, where a trend fitted to one night does not apply.
`flux - model` is the residual against the full model.
"""
function _pm_fold_data(theta, data, mask, ins_idx::Int, planet::Int)
    t_i = data.t_phot[mask]
    exp_i = _cadence_exposures(data, mask)
    model_full = compute_transit_model_on_grid(theta, data, t_i, ins_idx; exposure = exp_i)
    model = compute_transit_model_on_grid(theta, data, t_i, ins_idx; planet = planet,
                                          exposure = exp_i, trend = false)
    return data.flux[mask] .- model_full .+ model, model
end

"""
    _fold_flux_ylims(model, yb, eb, raw; pad_frac=0.10, top_extra=0.0) -> (lo, hi) or nothing

Flux limits for a transit panel, framed on what carries the signal: the
model curve (its transit floor and its baseline; `plot_pm_phasefold` passes
the 3σ band's edges as well, so no drawn band is cut) and the binned points
(`yb ± eb`). `top_extra` adds that fraction of the span on top, for a label. The raw cadences' 1-99% range is framed as well when that stays within `raw_factor` times the signal span. The raw cadences set the limits only when there are no bins,
and then the model's range is still included. Raw points may overflow the
axis; they do not set it.

Framed on the raw cadences' 2-98% quantiles, a light curve covering only
egress (LCO Sutherland on TIC-275647095) lost the model's floor off the
bottom of the panel, and NGTS's 10 s cadences (±2.5% scatter) made the axis
5% tall and flattened a 1% transit.
"""
function _fold_flux_ylims(model::AbstractVector{<:Real}, yb::AbstractVector{<:Real},
                          eb::AbstractVector{<:Real}, raw::AbstractVector{<:Real};
                          pad_frac::Float64 = 0.10, q_lo::Float64 = 0.02,
                          q_hi::Float64 = 0.98, top_extra::Float64 = 0.0,
                          raw_factor::Float64 = 2.0)
    fm = filter(isfinite, model)
    lo, hi = Inf, -Inf
    if !isempty(yb)
        lo = minimum(yb .- eb); hi = maximum(yb .+ eb)
    else
        fr = filter(isfinite, raw)
        isempty(fr) || ((lo, hi) = (quantile(fr, q_lo), quantile(fr, q_hi)))
    end
    if !isempty(fm)
        lo = min(lo, minimum(fm)); hi = max(hi, maximum(fm))
    end
    # Raw cadences (1-99% range, bars excluded) are framed too when that costs
    # less than `raw_factor` times the signal span: a sparse fold keeps every
    # point in view, while 10 s cadences with ±2.5% scatter on a 1% transit
    # (far past the factor) are left to overflow, as before.
    if !isempty(yb) && isfinite(lo) && isfinite(hi) && hi > lo
        fr = filter(isfinite, raw)
        if !isempty(fr)
            rl, rh = quantile(fr, 0.01), quantile(fr, 0.99)
            max(hi, rh) - min(lo, rl) <= raw_factor * (hi - lo) && ((lo, hi) = (min(lo, rl), max(hi, rh)))
        end
    end
    (isfinite(lo) && isfinite(hi) && hi > lo) || return nothing
    span = hi - lo
    return (lo - pad_frac * span, hi + (pad_frac + top_extra) * span)
end

"""
    _fold_resid_ylims(rb, erb, raw; k=4.0, pad=1.15) -> (-m, m) or nothing

Symmetric residual limits. With binned residuals `rb ± erb`: `k` times their
rms about zero, widened to show every binned point and its bar. Without
bins: the raw residuals' 2-98% quantiles (as `_tight_ylims!`). Raw points
may overflow; on dense noisy cadences they otherwise set an axis on which
the residual structure the bins show is invisible.
"""
function _fold_resid_ylims(rb::AbstractVector{<:Real}, erb::AbstractVector{<:Real},
                           raw::AbstractVector{<:Real}; k::Float64 = 4.0,
                           pad::Float64 = 1.15, raw_pad::Float64 = 0.30)
    ok = isfinite.(rb) .& isfinite.(erb)
    if any(ok)
        r = rb[ok]; e = erb[ok]
        m = max(k * sqrt(sum(abs2, r) / length(r)), maximum(abs.(r) .+ e)) * pad
        m > 0 && return (-m, m)
    end
    fr = filter(isfinite, raw)
    isempty(fr) && return nothing
    m = max(abs(quantile(fr, 0.02)), abs(quantile(fr, 0.98)))
    m > 0 || return nothing
    return (-m * (1 + raw_pad), m * (1 + raw_pad))
end

"""
    _overlap_alpha(ax, x, y, err, xlims, ylims; markersize, c=1.5, α_min=0.03,
                   c_bar=3.0, α_bar_min=0.005, q=0.9) -> (alpha, alpha_bar)

Raw-cadence alphas from how much the points overlap ON SCREEN, not from how
many there are. The axis box (`xlims` × `ylims`, its size read from the axis
viewport) is cut into cells about one marker across. A crowd is the `q`
percentile of the counts in occupied cells -- a percentile, so one crowded
region or a sparse edge does not drive it.

- Markers: `alpha = clamp(c / d_marker, α_min, 1)`, `d_marker` counting each
  point in the cell of its marker -- about `c` opaque markers' worth of ink
  per cell.
- Error bars: `alpha_bar = clamp(c_bar / d_bar, α_bar_min, alpha / 2)`,
  `d_bar` counting each point in every cell its bar (`y ± err`) crosses, so
  the stack of bars in a cell carries about `c_bar` of ink.

The bars need their own crowd. On NGTS (10 s cadences, ±2.5% scatter, a ~2%
axis) the markers inside the axis barely overlap, but every bar runs the full
panel height: bars at half the marker alpha drew a solid block, and a single
alpha from the bars' crowd drove the markers to the floor. The point-count
rule before this never went below 0.75.
"""
function _overlap_alpha(ax, x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                        err::AbstractVector{<:Real}, xlims, ylims; markersize::Real,
                        c::Float64 = 1.5, α_min::Float64 = 0.03,
                        c_bar::Float64 = 3.0, α_bar_min::Float64 = 0.005,
                        q::Float64 = 0.9)
    w, h = Makie.widths(ax.scene.viewport[])
    (xlo, xhi), (ylo, yhi) = Float64.(xlims), Float64.(ylims)
    (w > 0 && h > 0 && xhi > xlo && yhi > ylo) || return (1.0, 0.5)
    nx = max(1, floor(Int, w / markersize)); ny = max(1, floor(Int, h / markersize))
    mk = zeros(Int, nx, ny); ink = zeros(Int, nx, ny)
    row(v) = clamp(1 + floor(Int, (v - ylo) / (yhi - ylo) * ny), 1, ny)
    @inbounds for i in eachindex(x, y, err)
        xi, yi, ei = x[i], y[i], err[i]
        (isfinite(xi) && isfinite(yi) && xlo <= xi <= xhi) || continue
        ei = isfinite(ei) ? abs(ei) : 0.0
        (yi + ei < ylo || yi - ei > yhi) && continue      # wholly off the axis
        col = min(nx, 1 + floor(Int, (xi - xlo) / (xhi - xlo) * nx))
        ylo <= yi <= yhi && (mk[col, row(yi)] += 1)
        for r in row(max(yi - ei, ylo)):row(min(yi + ei, yhi))
            ink[col, r] += 1
        end
    end
    crowd(a) = (v = filter(>(0), vec(a)); isempty(v) ? 0.0 : quantile(v, q))
    d_mk, d_bar = crowd(mk), crowd(ink)
    alpha = d_mk > 0 ? clamp(c / d_mk, α_min, 1.0) : 1.0
    alpha_bar = d_bar > 0 ? clamp(c_bar / d_bar, α_bar_min, alpha / 2) : alpha / 2
    return (alpha, alpha_bar)
end

"""
    _raw_points!(ax, x, y, err, alpha, alpha_bar; markersize)

The raw cadences of a photometry panel: error bars at `alpha_bar` and markers
at `alpha` (see `_overlap_alpha`).
"""
function _raw_points!(ax, x, y, err, alpha::Real, alpha_bar::Real; markersize::Real)
    errorbars!(ax, x, y, err; color = (NEREUS_COLORS.pm_marker, alpha_bar),
               linewidth = 0.5)
    scatter!(ax, x, y; color = (NEREUS_COLORS.pm_marker, alpha),
             markersize = markersize, strokewidth = 0)
    return nothing
end

"""
    _tight_ylims!(ax, vals; pad_frac=0.10, symmetric=false,
                   q_lo=0.02, q_hi=0.98,
                   errs=zeros(length(vals)), extra=Float64[])

Tight y-limits using percentile-based clipping. We use 2-98% by
default rather than 0.5-99.5% so single-instrument outliers (FEROS at
the right edge of HD 18599 was the motivating case) don't blow up the
panel. `symmetric=true` produces ±m*(1+pad) limits — for residual
panels. Data panels include `errs` in their quantile bounds and the full
range of reference curves in `extra` before padding.
"""
function _tight_ylims!(ax, vals::AbstractVector{<:Real};
                         pad_frac::Float64 = 0.10,
                         symmetric::Bool = false,
                         q_lo::Float64 = 0.02,
                         q_hi::Float64 = 0.98,
                         errs::AbstractVector{<:Real} = zeros(length(vals)),
                         extra::AbstractVector{<:Real} = Float64[])
    finite = filter(isfinite, vals)
    isempty(finite) && return _data_model_ylims!(ax, Float64[]; extra, pad_frac)
    if symmetric
        lo = quantile(finite, q_lo)
        hi = quantile(finite, q_hi)
        m = max(abs(lo), abs(hi))
        m > 0 || return
        ylims!(ax, -m * (1 + pad_frac), m * (1 + pad_frac))
    else
        e = [isfinite(x) ? abs(Float64(x)) : 0.0 for x in errs]
        lo = quantile(filter(isfinite, vals .- e), q_lo)
        hi = quantile(filter(isfinite, vals .+ e), q_hi)
        _data_model_ylims!(ax, [lo, hi]; extra, pad_frac)
    end
end

# ---------------------------------------------------------------------------
# Time-series panel helpers
# ---------------------------------------------------------------------------

"""
    _pm_label(ins, labels) -> String

Panel text for instrument key `ins`: `labels[ins]` when `labels` (a dict keyed
by instrument name, as String or Symbol) has it, else the key itself.
"""
_pm_label(ins, ::Nothing) = String(ins)
function _pm_label(ins, labels::AbstractDict)
    for k in (String(ins), Symbol(ins))
        haskey(labels, k) && return string(labels[k])
    end
    return String(ins)
end

"""
    _pm_model_grid(t, exposure; max_points = 50_000) -> (grid, grid_exposure, breaks)

A uniform grid for drawing a light-curve model as a line over the stretches the
cadences `t` cover. Stretches are split at gaps wider than five median cadences
(and 0.1 d); `breaks` are the grid indices after which a stretch ends, so the
line is not drawn across a gap. The step is half the median cadence, coarsened
to keep the grid within twice the cadence count and `max_points`. Each grid
point takes the exposure of its nearest cadence (`exposure`: one per cadence,
or one value for all).
"""
function _pm_model_grid(t::AbstractVector{<:Real}, exposure::Union{Real, AbstractVector{<:Real}};
                        max_points::Int = 50_000)
    ok = findall(isfinite, t)
    isempty(ok) && return Float64[], Float64[], Int[]
    p = ok[sortperm(t[ok])]
    ts = Float64.(t[p])
    es = exposure isa Real ? fill(Float64(exposure), length(p)) : Float64.(exposure[p])
    n = length(ts)
    dt = diff(ts)
    pos = filter(>(0), dt)
    isempty(pos) && return ts[1:1], es[1:1], Int[]
    dtm = median(pos)
    gap = max(5dtm, 0.1)
    starts = vcat(1, findall(>(gap), dt) .+ 1)
    stops  = vcat(starts[2:end] .- 1, n)
    cover  = sum(ts[stops] .- ts[starts])
    budget = min(max_points, 2n)
    step   = cover / (dtm / 2) > budget ? cover / budget : dtm / 2
    tg = Float64[]; brk = Int[]
    for (a, b) in zip(starts, stops)
        if ts[b] > ts[a]
            append!(tg, range(ts[a], ts[b]; length = max(2, ceil(Int, (ts[b] - ts[a]) / step) + 1)))
        else
            push!(tg, ts[a])
        end
        push!(brk, length(tg))
    end
    pop!(brk)
    eg = similar(tg)
    for (i, x) in enumerate(tg)
        j = min(searchsortedfirst(ts, x), n)
        j > 1 && x - ts[j-1] < ts[j] - x && (j -= 1)
        eg[i] = es[j]
    end
    return tg, eg, brk
end

"""`x`, `y` with a NaN pair after each index in `breaks`, so `lines!` lifts the pen there."""
function _with_breaks(x::AbstractVector, y::AbstractVector, breaks::AbstractVector{<:Integer})
    xo = Float64[]; yo = Float64[]; s = 1
    for b in breaks
        append!(xo, x[s:b]); append!(yo, y[s:b])
        push!(xo, NaN); push!(yo, NaN)
        s = b + 1
    end
    append!(xo, x[s:end]); append!(yo, y[s:end])
    return xo, yo
end

"""
    _pm_in_transit(m; frac = 1e-3) -> BitVector

Cadences inside a transit, from the transit-only model `m` (no trend): below
its out-of-transit level by more than `frac` of the deepest dip.
"""
function _pm_in_transit(m::AbstractVector{<:Real}; frac::Real = 1e-3)
    f = filter(isfinite, m)
    isempty(f) && return falses(length(m))
    base = maximum(f); depth = base - minimum(f)
    depth > 0 || return falses(length(m))
    return BitVector([isfinite(v) && base - v > frac * depth for v in m])
end

"""
    _pm_timeseries_ylims(flux, model, in_transit; pad_frac = 0.10, top_extra = 0.0)

Flux limits of a time-series panel: the cadences' 2-98% range, widened to the
model's full range and to every in-transit cadence (a transit is never cut off
by the quantiles, however few cadences it has), padded by `pad_frac` of the
span with `top_extra` more on top. `nothing` when nothing is finite.
"""
function _pm_timeseries_ylims(flux::AbstractVector{<:Real}, model::AbstractVector{<:Real},
                              in_transit::AbstractVector{Bool};
                              pad_frac::Real = 0.10, top_extra::Real = 0.0)
    lo, hi = Inf, -Inf
    fr = filter(isfinite, flux)
    isempty(fr) || ((lo, hi) = (quantile(fr, 0.02), quantile(fr, 0.98)))
    fm = filter(isfinite, model)
    isempty(fm) || (lo = min(lo, minimum(fm)); hi = max(hi, maximum(fm)))
    fin = [flux[i] for i in eachindex(flux) if in_transit[i] && isfinite(flux[i])]
    isempty(fin) || (lo = min(lo, minimum(fin)); hi = max(hi, maximum(fin)))
    (isfinite(lo) && isfinite(hi) && hi > lo) || return nothing
    span = hi - lo
    return (lo - pad_frac * span, hi + (pad_frac + top_extra) * span)
end

"""
    _transit_epochs(theta, data, t_lo, t_hi) -> Vector{Tuple{Int, Vector{Float64}}}

For each transiting planet slot `k` of `theta` (geometry present and
`b < 1 + rr`), its mid-transit times `Tc + nP` in `[t_lo, t_hi]`, with `Tc`
the time of conjunction from the planet's own `P`, `e`, `ω` and time anchor.
"""
function _transit_epochs(theta, data, t_lo::Real, t_hi::Real)
    out = Tuple{Int, Vector{Float64}}[]
    par = theta.params.config.parametrization
    for k in planet_indices(theta)
        has_geometry(theta.params.layout.planet_blocks[k]) || continue
        P = planet_P(theta, k)
        e, w = planet_e_w(theta, k)
        (isfinite(P) && P > 0 && 0 <= e < 1) || continue
        b_raw, rr_raw = planet_b_rr(theta, k)
        b, rr = par.geom === :r1r2 ? (b_raw * (1 - rr_raw) / 2, b_raw * (1 + rr_raw) / 2) :
                                     (b_raw, rr_raw)
        b < 1 + rr || continue
        Tp = anchor_to_tp(par.time, planet_time_anchor(theta, k), P, e, w, data.t_ref,
                          par.t_ref_c)
        Tc = tp_to_tc(Tp, P, e, w)
        isfinite(Tc) || continue
        n0 = ceil(Int, (t_lo - Tc) / P); n1 = floor(Int, (t_hi - Tc) / P)
        push!(out, (k, Float64[Tc + n * P for n in n0:n1]))
    end
    return out
end

"""
    _mark_transits!(ax, epochs, (ylo, yhi); fontsize)

A downward triangle at each mid-transit in `epochs` (from `_transit_epochs`),
in the top strip of the panel, coloured per planet, with the planet's letter
(slot k -> 'a' + k, the star being 'a') beside each mark; past 40 marks a
planet is lettered at its first mark only.
"""
function _mark_transits!(ax, epochs, ylims; fontsize::Real = 14)
    ylo, yhi = ylims
    y = yhi - 0.05 * (yhi - ylo)
    shown = [(k, ts) for (k, ts) in epochs if !isempty(ts)]
    np = length(shown)
    for (j, (k, ts)) in enumerate(shown)
        col = np <= 1 ? NEREUS_COLORS.model : cgrad(NEREUS_CMAP)[(j - 0.5) / np]
        scatter!(ax, ts, fill(y, length(ts)); marker = :dtriangle, markersize = 11,
                 color = col, strokewidth = 0)
        letter = string('a' + k)
        for t in (length(ts) <= 40 ? ts : ts[1:1])
            text!(ax, t, y; text = letter, align = (:left, :center), offset = (7, 0),
                  color = col, fontsize = fontsize)
        end
    end
    return nothing
end
