# Posterior upper-limit figures in period versus K or true companion mass.

using CairoMakie
using Printf: @sprintf

const _LIMIT_SPARSE_ALPHA = 0.35

# A conditional quantile applies throughout its period bin. Both edges and
# a NaN separator preserve isolated bins and leave unsampled periods empty.
function _limit_steps(edges, limits, mask)
    periods, curve = Float64[], Float64[]
    for i in eachindex(limits)
        append!(periods, (edges[i], edges[i+1], NaN))
        value = mask[i] ? limits[i] : NaN
        append!(curve, (value, value, NaN))
    end
    return periods, curve
end

# Shared by K and mass: identical bin geometry, excluded side and sparse style.
# Legend proxies keep a single curve key even when occupancy splits the line.
function _draw_limit_steps!(ax, edges, limits, counts; color, label,
                             sparse_threshold, linewidth = 2.5,
                             linestyle = :solid, shade = false, top = nothing,
                             excluded_label = nothing)
    valid = isfinite.(limits) .& (limits .> 0)
    sparse = valid .& (counts .< sparse_threshold)
    periods, curve = _limit_steps(edges, limits, valid)
    elements, labels = Any[], String[]
    if shade && any(valid)
        area = band!(ax, periods, curve, fill(top, length(curve));
                     color = (color, 0.12), label = excluded_label)
        push!(elements, area); push!(labels, excluded_label)
    end
    # Confidence controls style; occupancy changes only opacity for each curve.
    labeled = false
    for (mask, alpha) in ((valid .& .!sparse, 1.0), (sparse, _LIMIT_SPARSE_ALPHA))
        any(mask) || continue
        x, y = _limit_steps(edges, limits, mask)
        lines!(ax, x, y; color, linewidth, linestyle, alpha,
               label = labeled ? nothing : label)
        labeled = true
    end
    push!(elements, LineElement(; color, linewidth, linestyle, alpha = 1.0))
    push!(labels, label)
    return (; elements, labels, sparse = any(sparse))
end

function _limit_legend!(ax, elements, labels, periods, values;
                        sparse, sparse_threshold, color, linestyle = :solid)
    if sparse
        push!(elements, LineElement(; color, linewidth = 2.5, linestyle,
                                    alpha = _LIMIT_SPARSE_ALPHA))
        push!(labels, "limit from < $sparse_threshold posterior draws")
    end
    return _inside_legend!(ax, periods, values, elements, labels; labelsize = _fs(:legendsize, 13))
end

"""
    plot_detection_limits(res::DetectionLimitResult;
                           filename=nothing, figsize=(900, 500),
                           K_min=nothing, K_max=nothing,
                           quantity=:K, color=last(cool_pastel(4; strength=0.15)),
                           shade=true, sparse_threshold=50) -> Figure

Plot `K_lim(P)` from a `DetectionLimitResult` as steps over the period-bin
edges. Log-log axes, shaded ABOVE the curve (when `shade = true`).
With `quantity = :mass`, plot the true-mass 95% and 99.7% conditional
posterior upper limits in Jupiter masses, with pastel cool posterior samples
and the region ABOVE the 99.7% curve shaded. At most `max_samples = 20_000`
evenly spaced draws are displayed; all draws enter the quantiles.
NaN bins (insufficient samples) break the curves and shading across gaps.
The 95% limit is dashed and the 99.7% limit solid. Lighter steps flag bins
with fewer than `sparse_threshold` posterior draws (default 50), preserving
each curve's style and colour. All keys share one legend inside the axes,
clear of samples, limit segments and shading boundaries. Corners and mid-edges
are tried before adding y-axis space below the data when necessary.
"""
@fontsizes function plot_detection_limits(res::DetectionLimitResult;
                                filename::Union{Nothing, AbstractString} = nothing,
                                save_pdf::Bool = false,
                                figsize::Tuple{Int, Int} = (900, 500),
                                K_min::Union{Nothing, Real} = nothing,
                                K_max::Union{Nothing, Real} = nothing,
                                color = last(cool_pastel(4; strength = 0.15)),
                                shade::Bool = true,
                                quantity::Symbol = :K,
                                M_min::Union{Nothing, Real} = nothing,
                                M_max::Union{Nothing, Real} = nothing,
                                max_samples::Int = 20_000,
                                sparse_threshold::Int = 50)
    quantity in (:K, :mass) || throw(ArgumentError("quantity must be :K or :mass"))
    sparse_threshold >= 1 || throw(ArgumentError("sparse_threshold must be ≥ 1"))
    if quantity === :mass
        return _plot_detection_mass_limits(res; filename, save_pdf, figsize,
                                           M_min, M_max, shade, max_samples, sparse_threshold)
    end
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1];
               xscale = log10,
               yscale = log10,
               xlabel = "Period (d)",
               ylabel = @sprintf("%sK upper limit (%g%% credible) (m/s)",
                                  res.K_is_implied ? "Implied " : "", 100 * res.confidence),
               xticks = _period_ticks, yticks = _log_ticks,
               xminorticks = _LogMinorTicks(), yminorticks = _LogMinorTicks())

    valid = isfinite.(res.K_limit) .& (res.K_limit .> 0)
    K_v   = res.K_limit[valid]

    if isempty(K_v)
        @warn "plot_detection_limits: no valid bins to plot"
        filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
        return fig
    end

    K_lo_axis = K_min === nothing ? max(minimum(K_v) * 0.5, 1e-3) : Float64(K_min)
    K_hi_axis = K_max === nothing ? maximum(K_v) * 2.0 : Float64(K_max)

    (0 < K_lo_axis < K_hi_axis) || throw(ArgumentError("require 0 < K_min < K_max"))
    credible = @sprintf("%g", 100 * res.confidence)
    linestyle = res.confidence == 0.95 ? :dash : :solid
    drawing = _draw_limit_steps!(ax, res.P_edges, res.K_limit, res.n_in_bin;
        color, label = "$credible% upper limit", sparse_threshold, shade, linestyle,
        top = K_hi_axis, excluded_label = "Excluded ($credible% credible)")
    ylims!(ax, K_lo_axis, K_hi_axis)
    xlims!(ax, first(res.P_edges), last(res.P_edges))
    _limit_legend!(ax, drawing.elements, drawing.labels, res.P_centers, res.K_limit;
        sparse = drawing.sparse, sparse_threshold, color, linestyle)

    filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
    return fig
end

function _plot_detection_mass_limits(res::DetectionLimitResult;
                                      filename, save_pdf, figsize,
                                      M_min, M_max, shade, max_samples, sparse_threshold)
    res.M_limit_95 === nothing && throw(ArgumentError(
        "true-mass limits require an astrometric companion slot"))
    max_samples >= 1 || throw(ArgumentError("max_samples must be ≥ 1"))
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10,
        xticks = _period_ticks, yticks = _log_ticks,
        xminorticks = _LogMinorTicks(), yminorticks = _LogMinorTicks(),
        xlabel = "Period (d)", ylabel = rich("True companion mass (", _plot_unit("M_jup"), ")"))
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
    elements, labels = Any[], String[]
    rows = Int[]
    if !isempty(res.M_samples)
        n = length(res.M_samples)
        rows = n <= max_samples ? collect(1:n) :
               round.(Int, range(1, n; length = max_samples))
        samples = scatter!(ax, res.P_samples[rows], res.M_samples[rows];
            color = only(cool_pastel(1)),
            alpha = 0.22, markersize = 3, strokewidth = 0,
            label = "Posterior samples")
        push!(elements, samples); push!(labels, "Posterior samples")
    end
    outer = _draw_limit_steps!(ax, res.P_edges, res.M_limit_997, res.n_mass_in_bin;
        color = colors[end], label = "99.7% upper limit", sparse_threshold,
        shade, top = hi, excluded_label = "Excluded (99.7% credible)")
    inner = _draw_limit_steps!(ax, res.P_edges, res.M_limit_95, res.n_mass_in_bin;
        color = colors[2], label = "95% upper limit", sparse_threshold,
        linewidth = 2.0, linestyle = :dash)
    append!(elements, outer.elements); append!(labels, outer.labels)
    append!(elements, inner.elements); append!(labels, inner.labels)
    ylims!(ax, lo, hi)
    xlims!(ax, first(res.P_edges), last(res.P_edges))
    _limit_legend!(ax, elements, labels,
        vcat(res.P_samples[rows], res.P_centers, res.P_centers),
        vcat(res.M_samples[rows], res.M_limit_95, res.M_limit_997);
        sparse = outer.sparse || inner.sparse, sparse_threshold, color = colors[end])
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
@fontsizes function plot_detectability(res::DetectabilityResult;
                             filename::Union{Nothing, AbstractString} = nothing,
                             save_pdf::Bool = false,
                             figsize::Tuple{Int, Int} = (950, 560),
                             colormap = :cool)
    set_theme!(nereus_theme())
    fig = Figure(; size = figsize, figure_padding = (24, 16, 14, 10))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10,
               xticks = _log_ticks, yticks = _log_ticks,
               xminorticks = _LogMinorTicks(), yminorticks = _LogMinorTicks(),
               xlabel = "Period (d)",
               ylabel = rich(res.quantity === :mass ? "Companion mass (" : "M sin i (",
                             _plot_unit("M_sun"), ")"),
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
