# Posterior upper-limit figures in period versus K or true companion mass.

using CairoMakie
using Printf: @sprintf

# Shape alone flags marginal occupancy, with a legend that uses the same
# threshold as the mask. Counts and colours come from the displayed quantity.
function _mark_sparse_limit_bins!(ax, periods, limits, counts; color, threshold = 50)
    sparse = (counts .< threshold) .& isfinite.(limits) .& (limits .> 0)
    any(sparse) || return nothing
    return scatter!(ax, periods[sparse], limits[sparse];
        color, marker = :xcross, markersize = 10, strokewidth = 0,
        label = "< $threshold posterior samples in bin")
end

"""
    plot_detection_limits(res::DetectionLimitResult;
                           filename=nothing, figsize=(900, 500),
                           K_min=nothing, K_max=nothing,
                           quantity=:K, color=last(cool_pastel(3)),
                           shade=true) -> Figure

Plot `K_lim(P)` from a `DetectionLimitResult`. Log-log axes, shaded
below the curve (when `shade = true`).
With `quantity = :mass`, plot the true-mass 95% and 99.7% conditional
posterior upper limits in Jupiter masses, with pastel cool posterior samples
and the region ABOVE the 99.7% curve shaded. At most `max_samples = 20_000`
evenly spaced draws are displayed; all draws enter the quantiles.
NaN bins (insufficient samples) break the curves and shading across gaps.
Cross markers flag bins with fewer than 50 posterior samples; their colour
matches the corresponding upper limit and their meaning appears in the legend.
"""
function plot_detection_limits(res::DetectionLimitResult;
                                filename::Union{Nothing, AbstractString} = nothing,
                                save_pdf::Bool = false,
                                figsize::Tuple{Int, Int} = (900, 500),
                                K_min::Union{Nothing, Real} = nothing,
                                K_max::Union{Nothing, Real} = nothing,
                                color = last(cool_pastel(3)),
                                shade::Bool = true,
                                quantity::Symbol = :K,
                                M_min::Union{Nothing, Real} = nothing,
                                M_max::Union{Nothing, Real} = nothing,
                                max_samples::Int = 20_000)
    quantity in (:K, :mass) || throw(ArgumentError("quantity must be :K or :mass"))
    if quantity === :mass
        return _plot_detection_mass_limits(res; filename, save_pdf, figsize,
                                           M_min, M_max, shade, max_samples)
    end
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1];
               xscale = log10,
               yscale = log10,
               xlabel = "Period (d)",
               ylabel = @sprintf("%sK upper limit (%g%% credible) (m/s)",
                                  res.K_is_implied ? "Implied " : "", 100 * res.confidence),
               xticks = _log_ticks, yticks = _log_ticks)

    valid = isfinite.(res.K_limit) .& (res.K_limit .> 0)
    P_v   = res.P_centers[valid]
    K_v   = res.K_limit[valid]

    if isempty(K_v)
        @warn "plot_detection_limits: no valid bins to plot"
        filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
        return fig
    end

    K_lo_axis = K_min === nothing ? max(minimum(K_v) * 0.5, 1e-3) : Float64(K_min)
    K_hi_axis = K_max === nothing ? maximum(K_v) * 2.0 : Float64(K_max)

    # Preserve NaNs rather than joining valid bins across unsampled periods.
    curve = [valid[i] ? res.K_limit[i] : NaN for i in eachindex(valid)]
    if shade
        band!(ax, res.P_centers, fill(K_lo_axis, length(curve)), curve;
               color = (color, 0.15))
    end

    lines!(ax, res.P_centers, curve; color = color, linewidth = 2.0)
    scatter!(ax, P_v, K_v; color = color, markersize = 6,
              strokewidth = 0.4, strokecolor = color)

    if _mark_sparse_limit_bins!(ax, res.P_centers, res.K_limit, res.n_in_bin; color) !== nothing
        Legend(fig[0, 1], ax; orientation = :horizontal, framevisible = false,
               labelsize = 13, tellwidth = false)
    end

    ylims!(ax, K_lo_axis, K_hi_axis)
    xlims!(ax, minimum(P_v) * 0.9, maximum(P_v) * 1.1)

    filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
    return fig
end

function _plot_detection_mass_limits(res::DetectionLimitResult;
                                      filename, save_pdf, figsize,
                                      M_min, M_max, shade, max_samples)
    res.M_limit_95 === nothing && throw(ArgumentError(
        "true-mass limits require an astrometric companion slot"))
    max_samples >= 1 || throw(ArgumentError("max_samples must be ≥ 1"))
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10,
        xticks = _log_ticks, yticks = _log_ticks,
        xlabel = "Period (d)", ylabel = "True companion mass (M_J)")
    valid95 = isfinite.(res.M_limit_95) .& (res.M_limit_95 .> 0)
    valid997 = isfinite.(res.M_limit_997) .& (res.M_limit_997 .> 0)
    values = vcat(res.M_limit_95[valid95], res.M_limit_997[valid997], res.M_samples)
    if isempty(values)
        @warn "plot_detection_limits: no valid mass bins or samples to plot"
        filename === nothing || _save_plot(filename, fig; save_pdf)
        return fig
    end
    lo = M_min === nothing ? minimum(values) / 1.5 : Float64(M_min)
    hi = M_max === nothing ? maximum(values) * 2.0 : Float64(M_max)
    (0 < lo < hi) || throw(ArgumentError("require 0 < M_min < M_max"))
    colors = cool_pastel(4; strength = 0.15)
    if !isempty(res.M_samples)
        n = length(res.M_samples)
        rows = n <= max_samples ? collect(1:n) :
               round.(Int, range(1, n; length = max_samples))
        scatter!(ax, res.P_samples[rows], res.M_samples[rows];
            color = only(cool_pastel(1)),
            alpha = 0.22, markersize = 3, strokewidth = 0,
            label = "Posterior samples")
    end
    # A conditional quantile applies throughout its period bin. Give each
    # bin both edges and a NaN separator so isolated bins remain visible and
    # missing bins never acquire an interpolated boundary or excluded region.
    P_steps, curve95, curve997 = Float64[], Float64[], Float64[]
    for i in eachindex(valid95)
        append!(P_steps, (res.P_edges[i], res.P_edges[i+1], NaN))
        v95 = valid95[i] ? res.M_limit_95[i] : NaN
        v997 = valid997[i] ? res.M_limit_997[i] : NaN
        append!(curve95, (v95, v95, NaN))
        append!(curve997, (v997, v997, NaN))
    end
    if shade && any(valid997)
        band!(ax, P_steps, curve997, fill(hi, length(curve997));
              color = (colors[end], 0.12), label = "Excluded (99.7% credible)")
    end
    lines!(ax, P_steps, curve997; color = colors[end], linewidth = 2.5,
           label = "99.7% upper limit")
    lines!(ax, P_steps, curve95; color = colors[2], linewidth = 2.0,
           linestyle = :dash, label = "95% upper limit")
    _mark_sparse_limit_bins!(ax, res.P_centers, res.M_limit_997, res.n_mass_in_bin;
                             color = colors[end])
    ylims!(ax, lo, hi)
    xlims!(ax, first(res.P_edges), last(res.P_edges))
    Legend(fig[0, 1], ax; orientation = :horizontal, nbanks = 2,
           framevisible = false, labelsize = 13, tellwidth = false)
    filename === nothing || _save_plot(filename, fig; save_pdf)
    return fig
end

"""
    plot_detectability(res::DetectabilityResult;
                        filename=nothing, save_pdf=false, figsize=(950, 560),
                        colormap=:cool) -> Figure

Detection-probability map from [`detectability`](@ref): period against
companion mass, shaded by the fraction of posterior draws the data can tell
apart from a no-companion model, with the 50% contour drawn on top.

The mass axis is the true mass when the fit carries an inclination and
`M sin i` otherwise (`res.quantity`), so a joint RV + astrometry run and an
RV-only run can be compared directly on the same axes.
"""
function plot_detectability(res::DetectabilityResult;
                             filename::Union{Nothing, AbstractString} = nothing,
                             save_pdf::Bool = false,
                             figsize::Tuple{Int, Int} = (950, 560),
                             colormap = :cool)
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10,
               xticks = _log_ticks, yticks = _log_ticks,
               xlabel = "Period (d)",
               ylabel = res.quantity === :mass ?
                        "Companion mass (M_sun)" : "M sin i (M_sun)",
               title = @sprintf("Detection probability (%.0f%% threshold: Δχ² > %g)",
                                 100 * 0.5, res.threshold))

    heatmap!(ax, res.P_centers, res.M_centers, res.fraction;
              colormap = colormap, colorrange = (0, 1))
    Colorbar(fig[1, 2]; colormap = colormap, limits = (0, 1),
              label = "fraction distinguishable from no companion")

    ok = isfinite.(res.M50)
    if any(ok)
        lines!(ax, res.P_centers[ok], res.M50[ok];
                color = :black, linewidth = 2.5)
        scatter!(ax, res.P_centers[ok], res.M50[ok];
                  color = :black, markersize = 6)
    end

    filename === nothing || _save_plot(filename, fig; save_pdf = save_pdf)
    return fig
end
