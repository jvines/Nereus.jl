# Diagnostic plots: trace, posteriors, histograms, corner.

using Statistics: mean, std, median, median!, quantile, quantile!
using PairPlots                 # top-level load avoids world-age in plot_corner
using PairPlots: pairplot       # pull the entry-point into local scope

# Positive linear binning and direct spatial convolution. Store only occupied
# grid nodes so remote tails cannot force a huge allocation. Use spacing much
# finer than h/4 to match a brute-force Gaussian sum to 1e-6 relative accuracy.
function _histogram_kde(values, points; bandwidth)
    h = bandwidth
    spacing = h / 4096
    lo, hi = first(points) - 8h, last(points) + 8h
    weights = Dict{Int,Float64}()
    for x in values
        lo <= x <= hi || continue
        position = (x - lo) / spacing
        node = floor(Int, position)
        fraction = position - node
        weights[node] = get(weights, node, 0.0) + (1 - fraction)
        weights[node + 1] = get(weights, node + 1, 0.0) + fraction
    end
    nodes = sort!(collect(keys(weights)))
    grid = lo .+ nodes .* spacing
    mass = [weights[node] for node in nodes]
    density = zeros(length(points))
    normalisation = length(values) * h * sqrt(2pi)
    for (i, x) in enumerate(points)
        left = searchsortedfirst(grid, x - 8h)
        right = searchsortedlast(grid, x + 8h)
        for j in left:right
            density[i] += mass[j] * exp(-0.5 * ((x - grid[j]) / h)^2)
        end
        density[i] /= normalisation
    end
    return density
end

"""
    _histogram_data(chains, name, params; n_bins=nothing)

Histogram of the central 99% of draws, in the science tables' units, with
Freedman–Diaconis bins (at most 200 unless `n_bins` is specified). The KDE uses
all draws, a Gaussian kernel of half the bin width, and is scaled by the retained fraction to match the bars' conditional
density. Plot quantiles are not support boundaries. On a log axis both densities
are per unit log10(x). Statistics retain the full sample. A constant central
range (including a constant chain) has no density.
"""
function _histogram_data(chains, name, params; n_bins::Union{Nothing,Int}=nothing)
    n_bins === nothing || n_bins > 0 || throw(ArgumentError("n_bins must be positive"))
    samp = _draws(chains, Symbol(name))
    to_unit = _sci_value_transform(samp, name, params)
    to_unit === identity || (samp = to_unit.(samp))
    isempty(samp) && return nothing
    lo, q16, med, q84, hi = quantile!(copy(samp), [0.005, 0.16, 0.5, 0.84, 0.995])
    lo < hi || return nothing
    samples = filter(x -> lo <= x <= hi, samp)
    (isempty(samples) || minimum(samples) == maximum(samples)) && return nothing
    n_clipped = length(samp) - length(samples)
    clipped_text = "n clipped: $n_clipped ($(round(100n_clipped / length(samp); digits=1))%)"

    logx = lo > 0 && hi / lo > 100
    values = logx ? log10.(samples) : samples
    lo_u, hi_u = logx ? (log10(lo), log10(hi)) : (lo, hi)
    if n_bins === nothing
        q25, q75 = quantile(values, [0.25, 0.75])
        width = 2 * (q75 - q25) / cbrt(length(values))
        # Nonconstant discrete draws can have zero IQR; keep the fallback bounded.
        target = width > 0 ? (hi_u - lo_u) / width : sqrt(length(values))
        n_bins = ceil(Int, clamp(target, 1, 200))
    end
    edges_u = range(lo_u, hi_u; length=n_bins + 1)
    counts = zeros(Int, n_bins)
    # Include the upper endpoint in the last bin, also when a quantile lands
    # exactly on a draw. Clipping has already excluded everything out of range.
    for x in values
        counts[clamp(searchsortedlast(edges_u, x), 1, n_bins)] += 1
    end
    density = counts ./ (length(samples) .* diff(edges_u))

    # Nonpositive draws lie outside the log coordinate's domain. They cannot
    # contribute to a log-density; the count scaling below preserves their mass.
    all_values = logx ? log10.(filter(>(0), samp)) : samp
    # One bandwidth, half the bin width: the curve carries the bars'
    # resolution. A per-sample rule (Silverman) is far narrower than the
    # capped bins at millions of draws: a spike above the tallest bar, a jagged
    # sparse tail, and a jump at a clip edge cutting through a narrow cluster.
    bandwidth = step(edges_u) / 2
    kde_u = collect(range(first(edges_u), last(edges_u); length=1025))
    kde_y = _histogram_kde(all_values, kde_u; bandwidth)
    # Match the bars' N_in_range normalisation without renormalising the curve
    # over the window, which would depend on kernel leakage at the clip edges.
    kde_y .*= length(all_values) / length(samples)
    edges = logx ? 10.0 .^ edges_u : collect(edges_u)
    kde_x = logx ? 10.0 .^ kde_u : kde_u
    edges[1], edges[end] = lo, hi
    kde_x[1], kde_x[end] = lo, hi
    return (; samples, limits=(lo, hi), logx, edges, counts, density,
              kde_x, kde_y, n_clipped, clipped_text, median=med, q16, q84)
end

"""
    plot_trace(chains, params;
                output=nothing, fmt=:png, save_pdf=false,
                figsize=FIG_TRACE, max_points=1500)

MCMC trace plots for all unfrozen parameters.
One figure per parameter with chain value vs iteration; returns them by name.
In a batch render (`run_job`), saved figures are released immediately and the
returned dictionary is empty; direct calls keep usable figures.

Every line is thinned to at most `max_points` points: every k-th iteration,
plotted at its true iteration number. 1500 is about one per pixel across the
1200-pixel figure, as in `plot_traces_grouped`. Every walker is kept, in one
line object with NaN separators and the same opacity and width per walker.
Multi-walker lines are rasterized together at 2 pixels per unit for vector
exports: one axis-sized bitmap per figure, rather than one per walker. PNG
output draws the same lines directly. The plotted data are bounded by
`max_points` per walker, independent of the chain's iteration count.
"""
@fontsizes function plot_trace(chains, params;
                     output::Union{Nothing, String}=nothing,
                     fmt::Symbol=:png,
                     save_pdf::Bool=false,
                     figsize=FIG_TRACE,
                     max_points::Int=1500)
    figs = Dict{String, Figure}()
    with_theme(nereus_theme()) do
        chain_names = Set(names(chains, :parameters))

        for name in reported_param_names(params)
            sym = Symbol(name)
            sym in chain_names || continue

            samp_arr = _iter_chain_view(chains, sym)   # (n_iter, n_chain), in place
            to_unit = _sci_value_transform(samp_arr, name, params)
            fig = Figure(; size=figsize)
            ax = Axis(fig[1, 1];
                        xlabel="Iteration", ylabel=_sci_label(name, params),
                        ytickformat=_angle_tickformat(name, params),
                        yticks=_angle_tickvalues(name, params))
            # Multi-chain: separate thin lines so the eye can spot stuck
            # walkers / mode-hopping, in ONE plot object. CairoMakie's vector
            # exporter allocates an axis-sized raster per rasterized object;
            # separate lines! calls would allocate one bitmap per walker.
            # NaNs keep walkers disconnected (and separately stroked).
            # Single-chain (or flat) case: one solid line, thinned the same way,
            # so the trace shows the macro trajectory rather than a black blob.
            if ndims(samp_arr) == 2 && size(samp_arr, 2) > 1
                n_iter, n_chain = size(samp_arr)
                xs = 1:cld(n_iter, max_points):n_iter
                α = clamp(0.9 / sqrt(n_chain), 0.15, 0.85)
                points = Makie.Point2d[]
                sizehint!(points, n_chain * (length(xs) + 1) - 1)
                for c in 1:n_chain
                    c > 1 && push!(points, Makie.Point2d(NaN, NaN))
                    for i in xs
                        push!(points, Makie.Point2d(i, to_unit(samp_arr[i, c])))
                    end
                end
                lines!(ax, points; color=(:black, α), linewidth=0.6, rasterize=2)
            else
                samp = vec(samp_arr)
                xs = 1:cld(length(samp), max_points):length(samp)
                lines!(ax, xs, to_unit.(samp[xs]);
                        color=(:black, 0.85), linewidth=1.0)
            end

            if output !== nothing
                mkpath(joinpath(output, "traces"))
                _save_plot(joinpath(output, "traces", "$name.$fmt"), fig;
                            save_pdf=save_pdf)
            end
            _keep_fig!(figs, name, fig)
        end
    end
    return figs
end


"""
    plot_histograms(chains, params;
                     output=nothing, fmt=:png, figsize=FIG_HIST,
                     n_bins=nothing)

Parameter posterior histograms with a KDE and statistics. The x range is the
0.5–99.5% quantile interval, with the number of excluded draws annotated.
Positive ranges spanning more than two decades use log bins and densities per
unit log10(x). Bin widths follow Freedman–Diaconis in the axis coordinates, with
at most 200 bins by default; `n_bins` overrides the automatic count. The KDE uses
the full sample, scaled to the bars' retained-sample density, without treating
the clip edges as support boundaries. Angles use the science tables' degree conversion and unit labels.
Returns one figure per parameter (empty during batch rendering).
"""
@fontsizes function plot_histograms(chains, params;
                          output::Union{Nothing, String}=nothing,
                          fmt::Symbol=:png,
                          save_pdf::Bool=false,
                          figsize=FIG_HIST,
                          n_bins::Union{Nothing,Int}=nothing)
    figs = Dict{String, Figure}()
    with_theme(nereus_theme()) do
        chain_names = Set(names(chains, :parameters))

        for name in reported_param_names(params)
            sym = Symbol(name)
            sym in chain_names || continue

            d = _histogram_data(chains, name, params; n_bins)
            if d === nothing
                @info "plot_histograms: skipping '$name' — central draws have no variance"
                continue
            end
            fig = Figure(; size=figsize)
            ax = Axis(fig[1, 1]; xlabel=_sci_label(name, params),
                      xtickformat=_angle_tickformat(name, params),
                      xticks=_angle_tickvalues(name, params),
                      ylabel=d.logx ? "Density (per log₁₀ unit)" : "Density",
                      xscale=d.logx ? log10 : identity)
            if d.logx
                ax.xticks = _log_ticks
                ax.xminorticks = _LogMinorTicks()
            end
            widths = diff(d.edges)
            centres = d.edges[1:end-1] .+ widths ./ 2
            colors = cool_pastel(2)
            barplot!(ax, centres, d.density; width=widths, gap=0,
                     color=(first(colors), HIST_ALPHA),
                     strokewidth=0.5, strokecolor=:black)
            lines!(ax, d.kde_x, d.kde_y; color=last(colors), linewidth=3)
            xlims!(ax, d.limits...)

            # Stats text box
            stats_text = "median = $(round(_shown_value(d.median, name, params); digits=4))\n" *
                         "+$(round(d.q84 - d.median; digits=4))\n" *
                         "-$(round(d.median - d.q16; digits=4))"
            text!(ax, 0.95, 0.95; text=stats_text,
                   align=(:right, :top), space=:relative,
                   fontsize=_fs(:annotationsize, 16))
            text!(ax, 0.02, 0.97; text=d.clipped_text,
                  align=(:left, :top), space=:relative, fontsize=_fs(:annotationsize, 12))

            if output !== nothing
                mkpath(joinpath(output, "histograms"))
                _save_plot(joinpath(output, "histograms", "$name.$fmt"), fig;
                            save_pdf=save_pdf)
            end
            _keep_fig!(figs, name, fig)
        end
    end
    return figs
end


# A parameter's draws against log-posterior, as a binned density on a log count
# scale in `cool` -- the corner's 2-D panels draw theirs the same way. As a
# scatter they needed an alpha low enough that the core did not saturate, and
# at that alpha (0.01 above 10k draws) the tails, which are single draws,
# vanished: a dim core over what looked like empty space. Non-finite
# log-posteriors are left out; a parameter whose draws do not vary has no width
# to bin, so it stays a column of points.
function _lnp_density!(ax, x::AbstractVector, y::AbstractVector; cbar = nothing)
    p = _lnp_density_plot!(ax, x, y)
    # The hexbin's colour scale, on the right: draws per hexagon, log10, `cool`.
    # A scatter (one value on an axis) has none.
    (cbar !== nothing && p isa Hexbin) &&
        Colorbar(cbar, p; label = "Draws per bin")   # log10, from the hexbin
    return p
end

function _lnp_density_plot!(ax, x::AbstractVector, y::AbstractVector)
    ok = isfinite.(x) .& isfinite.(y)
    x, y = x[ok], y[ok]
    isempty(x) && return nothing
    if minimum(x) == maximum(x) || minimum(y) == maximum(y)
        return scatter!(ax, x, y; color = NEREUS_COLORS.post, markersize = 4,
                        strokewidth = 0)
    end
    # One weighted point per hexagon: the same figure (`_hexbin_reduce`), without
    # the figure holding every draw.
    red = _hexbin_reduce(x, y, (100, 50))
    red === nothing &&
        return hexbin!(ax, x, y; bins = (100, 50), colormap = :cool, colorscale = log10)
    return hexbin!(ax, red[1]; weights = red[2], bins = (100, 50), colormap = :cool,
                   colorscale = log10)
end

"""
    plot_posteriors(chains, params;
                     output=nothing, fmt=:png, figsize=FIG_POST, max_points=200_000)

Parameter value vs log-posterior (EMPEROR style), drawn as a density
(`_lnp_density!`). Two versions per parameter: full posterior + inference
region. Returns the full-posterior figures by parameter name.

The draws are thinned to at most `max_points`, every k-th draw, the same draws
for every parameter. Unthinned, 100 walkers x 47000 steps put 4.7M points in
each of 32 figures and took 25 minutes; at a few hundred thousand draws the
density looks the same.
"""
@fontsizes function plot_posteriors(chains, params;
                          output::Union{Nothing, String}=nothing,
                          fmt::Symbol=:png,
                          save_pdf::Bool=false,
                          figsize=FIG_POST,
                          max_points::Int=200_000)
    figs = Dict{String, Any}()
    with_theme(nereus_theme()) do
        chain_names = Set(names(chains, :parameters))
        has_lp = :lp in chain_names
        if !has_lp
            @warn "plot_posteriors: chain has no `:lp` column — skipping. " *
                  "(Pigeons PT does not emit log-posterior per draw; " *
                  "use sample_pt_emcee or sample_nuts to get :lp.)"
            return
        end

        lp_all = _draws_view(chains, :lp)     # in place: only the kept draws are copied
        lp_max = -Inf
        for v in lp_all
            isfinite(v) && v > lp_max && (lp_max = v)
        end
        keep = 1:cld(length(lp_all), max_points):length(lp_all)
        lp = lp_all[keep]

        for name in reported_param_names(params)
            sym = Symbol(name)
            sym in chain_names || continue
            full = _draws_view(chains, sym)
            to_unit = _sci_value_transform(full, name, params)
            samp = to_unit.(full[keep])   # the kept draws only

            # Full posterior
            fig = Figure(; size=figsize)
            ax = Axis(fig[1, 1]; xlabel=_sci_label(name, params), ylabel="log P",
                      xtickformat=_angle_tickformat(name, params),
                      xticks=_angle_tickvalues(name, params))
            _lnp_density!(ax, samp, lp; cbar = fig[1, 2])
            _keep_fig!(figs, name, fig)
            if output !== nothing
                mkpath(joinpath(output, "posteriors"))
                _save_plot(joinpath(output, "posteriors", "$name.$fmt"), fig;
                            save_pdf=save_pdf, px_per_unit=3)
            end

            # Inference region (EMPEROR: within 2*ln(150) of max)
            cherry_mask = (lp_max .- lp) .< 2 * log(150)
            if count(cherry_mask) > 10
                fig2 = Figure(; size=figsize)
                ax2 = Axis(fig2[1, 1]; xlabel=_sci_label(name, params), ylabel="log P",
                           xtickformat=_angle_tickformat(name, params),
                           xticks=_angle_tickvalues(name, params))
                _lnp_density!(ax2, samp[cherry_mask], lp[cherry_mask]; cbar = fig2[1, 2])
                if output !== nothing
                    _save_plot(joinpath(output, "posteriors",
                                "inference_$name.$fmt"), fig2;
                                save_pdf=save_pdf, px_per_unit=3)
                end
            end
        end
    end
    return figs
end


"""
    _CompactHexBin(; kwargs...)

`PairPlots.HexBin`, drawn from one weighted point per occupied hexagon instead
of every draw. The figure is the same: the same hexagons, counts, colours and
drawing order (see `_hexbin_reduce`), from the same bin counts.

A Makie `hexbin` keeps its input points for as long as the figure lives, one
`Point2d` per draw per panel: 3 MB for each of the 253 panels of a 23-parameter,
200,000-draw corner, 0.8 GB held until the PNG is written. Reduced, a panel
holds a few hundred points. `nbins` keeps each column's bin count, which
PairPlots computes from the column's effective sample size twice per PANEL, an
FFT over all the draws each time.
"""
struct _CompactHexBin <: PairPlots.VizTypeBody
    kwargs
    nbins::Dict{Symbol, Int}
end
_CompactHexBin(; kwargs...) = _CompactHexBin(kwargs, Dict{Symbol, Int}())

# One axis's hexbin bin count, as PairPlots' `bodyplot(::HexBin)` sets it: from
# `series.bins` under `key` (the ROW's name for x, as PairPlots has it), else the
# `bins` keyword, else from the effective sample size of the column `col` drawn
# on that axis.
function _hexbin_nbins(viz::_CompactHexBin, series, key, col, data)
    haskey(series.bins, key) && series.bins[key] isa Number && return series.bins[key]
    haskey(viz.kwargs, :bins) && return viz.kwargs[:bins]
    haskey(series.kwargs, :bins) && return series.kwargs[:bins]
    return get!(viz.nbins, Symbol(col)) do
        n_ess = PairPlots.MCMCDiagnosticTools.ess(data)
        isfinite(n_ess) || (n_ess = length(data))
        max(7, ceil(Int, 1.8log2(n_ess)) + 1)
    end
end

"""
    _hexbin_reduce(x, y, bins) -> (points, weights) or nothing

The draws `(x, y)` as Makie's `hexbin(x, y; bins)` bins them, reduced to one
point per occupied hexagon -- the first draw that falls in it, weighted by the
hexagon's count -- followed by the draws at the four extremes, weighted zero.

`hexbin(points; weights, bins)` then draws what `hexbin(x, y; bins)` draws:

  - the extremes give the same data limits, and so the same hexagon grid;
  - each hexagon gets its count back, as the same `Float64`;
  - the hexagons come out in the same order: Makie collects them in a `Dict`
    keyed by hexagon, and a `Dict`'s layout follows the order in which its keys
    first arrive, which the first-draw order keeps. The extremes arrive last,
    in hexagons already present, and add zero.

The binning is Makie's own (`_spacings_offsets_nbins`, `_nearest_center` and the
distance test of `plot!(::Hexbin)`), so it bins as the hexbin it replaces; the
corner tests compare the two. `nothing` when a coordinate is not finite, for the
caller to draw the draws themselves.
"""
function _hexbin_reduce(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, bins)
    n = length(x)
    (n == 0 || n != length(y)) && return nothing
    (all(isfinite, x) && all(isfinite, y)) || return nothing
    # The recipe's limits, from the extreme points.
    ixlo, ixhi = argmin(x), argmax(x)
    iylo, iyhi = argmin(y), argmax(y)
    r = Makie.Rect2(Makie.Point2d[(x[ixlo], y[iylo]), (x[ixhi], y[iyhi])])
    low = prevfloat.(minimum(r))
    high = nextfloat.(maximum(r))
    lims = Makie.Rect2d(low, high - low)
    spacing, offset, _ = Makie._spacings_offsets_nbins(bins, nothing, lims)
    sz = spacing .* Makie._hexbin_size_fact()
    yweight = sz[1] / sz[2]

    slot = Dict{NTuple{2, Int}, Int}()
    first_draw = Int[]
    count = Float64[]
    @inbounds for i in 1:n
        txy = Makie.Point2d(x[i], y[i])
        tx, ty = txy
        (nx, ny), (nxs, nys), (dvx, dvy) = Makie._nearest_center(txy, spacing, offset)
        d1 = (tx - nx)^2 + (yweight * (ty - ny))^2
        d2 = (tx - nxs)^2 + (yweight * (ty - nys))^2
        id = d1 < d2 ? (cld(dvx, 2), ifelse(iseven(dvy), dvy, dvy + 1)) :
                       (fld(dvx, 2), ifelse(iseven(dvy), dvy + 1, dvy))
        k = get(slot, id, 0)
        if k == 0
            push!(first_draw, i)
            push!(count, 1.0)
            slot[id] = length(first_draw)
        else
            count[k] += 1.0
        end
    end
    idx = vcat(first_draw, [ixlo, ixhi, iylo, iyhi])
    points = [Makie.Point2d(x[i], y[i]) for i in idx]
    return points, vcat(count, zeros(4))
end

function PairPlots.bodyplot(ax::Makie.Axis, viz::_CompactHexBin,
                            series::PairPlots.AbstractSeries, colname_row, colname_col)
    cn = PairPlots.columnnames(series)
    (colname_row in cn && colname_col in cn) || return nothing
    X = PairPlots.getcolumn(series, colname_col)
    Y = PairPlots.getcolumn(series, colname_row)
    try
        bins = (_hexbin_nbins(viz, series, colname_row, colname_col, X),
                _hexbin_nbins(viz, series, colname_col, colname_row, Y))
        kw = PairPlots.remove_attrs(Makie.hexbin; series.kwargs..., viz.kwargs...)
        red = _hexbin_reduce(X, Y, bins)
        if red === nothing
            Makie.hexbin!(ax, X, Y; colormap = Makie.cgrad([:transparent, :black]),
                          bins, kw...)
        else
            Makie.hexbin!(ax, red[1]; weights = red[2],
                          colormap = Makie.cgrad([:transparent, :black]), bins, kw...)
        end
    catch err
        err isa InexactError || rethrow(err)
        @warn "InexactError encountered in `hexbin`" colname_row colname_col
    end
    return nothing
end

"""
    _CornerContour(; sigmas = 0.5:0.5:2, bandwidth = 1.0, kwargs...)

`PairPlots.Contour`, with each column's KDE bandwidth computed once per figure.
PairPlots computes it in every panel for both axes, and each time it is an
effective sample size and a quantile copy over all the drawn draws: 19 of the
23 MB a panel allocated at 200,000 draws, 4.8 GB of garbage over a
23-parameter corner. The contours are PairPlots' own (`_corner_contours`).
"""
struct _CornerContour <: PairPlots.VizTypeBody
    sigmas
    bandwidth
    kwargs
    bw::Dict{Symbol, Float64}
end
_CornerContour(; sigmas = 0.5:0.5:2, bandwidth = 1.0, kwargs...) =
    _CornerContour(sigmas, bandwidth, kwargs, Dict{Symbol, Float64}())

# PairPlots' `prep_contours`, line for line, with the bandwidths of
# `default_bandwidth_ess` looked up in `viz.bw`.
function _corner_contours(viz::_CornerContour, series, colname_row, colname_col;
                          bandwidth = 1.0)
    PP = PairPlots
    xdat = PP.ustrip(PP.disallowmissing(PP.getcolumn(series, colname_col)))
    ydat = PP.ustrip(PP.disallowmissing(PP.getcolumn(series, colname_row)))
    bw(col, d) = get!(() -> PP.default_bandwidth_ess(d), viz.bw, Symbol(col))
    k = PP.KernelDensity.kde((xdat, ydat),
                             bandwidth = (bw(colname_col, xdat), bw(colname_row, ydat)) .* bandwidth)
    ik = PP.KernelDensity.InterpKDE(k)

    exx = extrema(xdat)
    exy = extrema(ydat)
    N = 100
    x = range(first(exx), last(exx), length = N)
    y = range(first(exy), last(exy), length = N)
    h = PP.pdf.(Ref(ik), x, y')

    levels = 1 .- exp.(-0.5 .* (1 ./ viz.sigmas) .^ 2)
    ii = sortperm(reshape(h, :))
    h2flat = h[ii]
    sm = cumsum(h2flat)
    sm /= sm[end]
    if all(isnan, sm) || length(h) <= 1
        @warn "Could not compute valid contours between $colname_col and $colname_row"
        V = [0]
    else
        V = sort(map(v0 -> h2flat[sm .≤ v0][end], levels))
        any(==(0), diff(V)) && @warn "Too few points to create valid contours"
    end

    pad_x = [first(x) - step(x); x; last(x) + step(x)]
    pad_y = [first(y) - step(y); y; last(y) + step(y)]
    pad_h = [
        zeros(size(h, 2))' 0 0
        zeros(size(h, 1)) h zeros(size(h, 1))
        zeros(size(h, 2))' 0 0
    ]
    return PP.ContourLib.contours(pad_x, pad_y, pad_h, V)
end

function PairPlots.bodyplot(ax::Makie.Axis, viz::_CornerContour, series,
                            colname_row, colname_col)
    cn = PairPlots.columnnames(series)
    (colname_row in cn && colname_col in cn) || return nothing
    bandwidth = viz.bandwidth
    if bandwidth isa AbstractDict
        bandwidth = get(bandwidth, (colname_row, colname_col), 1.0)
    end
    c = _corner_contours(viz, series, colname_row, colname_col; bandwidth)
    CL = PairPlots.ContourLib
    for level in CL.levels(c), poly in CL.lines(level)
        xs, ys = CL.coordinates(poly)
        Makie.lines!(ax, xs, ys;
                     PairPlots.remove_attrs(Makie.lines; series.kwargs..., viz.kwargs...)...)
    end
    return nothing
end


# A corner column's window: its 0.5-99.5% quantile range (the histograms' central
# 99%, `_histogram_data`), widened by 10% of that range on each side so a smooth
# tail is kept and only outliers fall outside. `nothing` for a constant or empty
# column, which clips nothing. One column at a time, so at most one copy.
function _corner_window(x::AbstractVector)
    v = filter(isfinite, x)
    isempty(v) && return nothing
    lo, hi = quantile!(v, (0.005, 0.995))
    hi > lo || return nothing
    w = 0.1 * (hi - lo)
    return (lo - w, hi + w)
end

# The draws a corner shows: those inside every column's `_corner_window`. All of
# them when that would leave none.
function _corner_kept(cols)
    n = isempty(cols) ? 0 : length(first(cols))
    inside = trues(n)
    for c in cols
        w = _corner_window(c)
        w === nothing && continue
        @inbounds for i in eachindex(inside)
            inside[i] && !(w[1] <= c[i] <= w[2]) && (inside[i] = false)
        end
    end
    m = count(inside)
    return (m == n || m == 0) ? (1:n) : findall(inside)
end

# A corner panel's limits: the extrema of the draws it shows, padded 5% as
# Makie's autolimits pad. No limits (`(;)`) for a constant or empty column. `f`
# is the increasing map the panel draws the column through (degree conversion
# and one whole-turn shift for an angle), applied to the extrema without a copy.
function _corner_lims(x::AbstractVector, f = identity)
    lo, hi = Inf, -Inf                      # finite extrema, without a filtered copy
    for v in x
        isfinite(v) || continue
        v < lo && (lo = v)
        v > hi && (hi = v)
    end
    hi > lo || return (;)
    lo, hi = f(lo), f(hi)
    pad = 0.05 * (hi - lo)
    return (; lims = (; low = lo - pad, high = hi + pad))
end

"""
    plot_corner(chains, params;
                 output=nothing, fmt=:png,
                 params_to_plot=nothing, density=:hexbin, max_draws=200_000,
                 draws=nothing, stem="corner")

Corner plot using PairPlots.jl, of an explicit selection of parameters.
`params_to_plot`: optional list of parameter name strings to include
(default: every reported parameter -- the all-parameter corner, which costs
n² panels; `run_job` draws `plot_corners` instead). Each axis is labelled with
the parameter's symbol and unit, and an angle is drawn in degrees, as its label
says.

`draws` restricts the corner to those flat draws (indices into the chain's
draws, iterations fastest): `plot_corners` passes the draws in which a
trans-dimensional planet slot is live. Written to `output/<stem>.<fmt>`.

`density` picks how the 2-D panels show the sample cloud under the contours:

- `:hexbin` (default) — a binned density over EVERY draw.
- `:scatter` — one marker per draw, as this plot used to do unconditionally.

Both draw the same contours from the same full sample; only the cloud underneath
differs. The default is `:hexbin` because `:scatter` does not scale: CairoMakie
writes each marker as its own element in the PNG, so a 150,000-draw, 8-parameter
corner is 4.2 million path elements and the SAVE alone measured 16.4 s against
1.3 s to render it — 17.7 s in total, the single most expensive figure Nereus
produces. The hexbin draws the same 150,000 draws in 3.8 s.

`max_draws` caps what is drawn: above it, every k-th draw is plotted, and the
panel limits are set from the FULL sample (padded 5%, as Makie's own autolimits
are), because limits that follow a thinned subset move. The cost is linear in the
draws in both layers (at 3,000,000 draws of 7 parameters the hexbin alone took
11.8 s and the contours 14.8 s; both at 200,000 took 1.7 s), and the 37-parameter
NGTS-33 corner of 3,000,000 draws took 37 minutes. 200,000 draws give the same
contours; what thins out is the outermost hexes, the few drawn by a handful of
draws (on a heavy-tailed test parameter the cloud reached about 100 with every
draw and about 75 thinned, inside the same pinned limits). Pass a larger
`max_draws`, or `typemax(Int)`, to keep them. Below the cap nothing is thinned.

Draws outside any column's window are left out of every panel: the window is
that column's 0.5-99.5% quantile range widened by 10% on each side
(`_corner_window`), so a smooth tail stays and only outliers go. The hexbin and
the contours span the drawn extrema, so a few draws far out -- LTT 9779's K2
corner ran P to 1e6 d and K to 80 m/s -- collapsed the posterior into one bin.
The histograms clip to the same central 99%.

Thinning was measured and rejected as the fix for `:scatter` at 10,000 of
150,000 draws: the cloud all but vanishes at the same alpha, and the panel limits
moved with the thinned extrema (now pinned, as above). `rasterize` is not the fix
either — `PairPlots.Scatter` drops the keyword, and setting it on the plot
objects after `pairplot` returns produces a byte-identical PNG.
"""
@fontsizes function plot_corner(chains, params;
                      output::Union{Nothing, String}=nothing,
                      fmt::Symbol=:png,
                      save_pdf::Bool=false,
                      params_to_plot::Union{Nothing, Vector{String}}=nothing,
                      density::Symbol=:hexbin,
                      max_draws::Int=200_000,
                      draws::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                      stem::AbstractString="corner")
    # PairPlots is loaded at the top of this file (see `using PairPlots`
    # there). The earlier pattern used `@eval using PairPlots` inside the
    # function body, which triggered Julia's world-age limitation:
    # PairPlots types newly brought into scope by `@eval` are not visible
    # to the current function frame, so `PairPlots.Scatter(...)` below
    # would error with `MethodError: ... method too new to be called from
    # this world context`. Loading PairPlots at the module level avoids
    # this entirely. `Base.invokelatest` on the inner call adds a final
    # safety net for any downstream extension methods registered
    # post-precompile (e.g. PairPlots-MCMCChainsExt).
    with_theme(nereus_theme()) do
        chain_names = Set(names(chains, :parameters))
        pnames = params_to_plot !== nothing ? params_to_plot :
                 [n for n in reported_param_names(params)
                  if Symbol(n) in chain_names]

        # A NamedTuple-of-vectors keyed by parameter name; the axis labels
        # (symbol and unit, `_sci_label`) go in PairPlots' `labels` Dict.
        # Each column is read in place (`_draws_view`): only the thinned draws
        # are copied, and the limits come from the full column without a copy of
        # it. Copied whole, the columns were the chain over again -- 1 GB for a
        # 23-parameter, 5.8M-draw fit -- held for the whole figure.
        # `draws` selects the sample (a view, still no copy); an angle is drawn
        # in degrees, as its label says.
        cols = [(c = _draws_view(chains, Symbol(name));
                 draws === nothing ? c : view(c, draws)) for name in pnames]
        to_unit = [_sci_value_transform(c, name, params) for (c, name) in zip(cols, pnames)]
        n_draws = isempty(cols) ? 0 : length(first(cols))
        # Outliers out (`_corner_window`): the hexbin and the contour grid span
        # the drawn extrema, so a handful of draws far out squash the posterior
        # into one bin. LTT 9779's K2 corner ran P to 1e6 d and K to 80 m/s.
        kept = _corner_kept(cols)
        keep = kept[1:max(1, cld(length(kept), max_draws)):end]   # every k-th draw
        syms = Tuple(Symbol.(pnames))
        data_nt = NamedTuple{syms}(Tuple(f.(view(c, keep)) for (c, f) in zip(cols, to_unit)))
        # Pin each panel to the range of the draws inside the window, all of
        # them, not the thinned ones (see docstring).
        axis_kw = Tuple(merge(_corner_lims(view(c, kept), f),
                              first(_display_angle(name, params)) ?
                                  (; ticks = _angle_ticks, tickformat = _angle_ticklabels) : (;))
                        for (c, f, name) in zip(cols, to_unit, pnames))
        pin = all(isempty, axis_kw) ? (;) : (; axis = NamedTuple{syms}(axis_kw))
        labels = Dict{Symbol, Any}(Symbol(name) => _sci_label(name, params)
                                   for name in pnames)

        density in (:hexbin, :scatter) || throw(ArgumentError(
            "plot_corner: density must be :hexbin or :scatter, got $(repr(density))"))
        # `cool` per the house plotting convention, on a log count scale so a
        # thousand-fold density range does not render as two flat colours — the
        # tails of a well-sampled posterior hold single-digit counts while the
        # core holds thousands, and on a linear scale everything outside the core
        # saturates to one shade.
        layers = density === :hexbin ?
            (_CompactHexBin(colormap = :cool, colorscale = log10),   # = PairPlots.HexBin
             _CornerContour(color = :black)) :     # = PairPlots.Contour
            # No stroke: the theme's 0.5 px black outline on every 1 px marker
            # drew the cloud solid black, whatever its colour, and hid the
            # contours in it.
            (PairPlots.Scatter(markersize = 1, strokewidth = 0,
                               color = (first(cool_pastel(1)), 0.45)),
             _CornerContour(color = :black))
        fig = Base.invokelatest(pairplot, data_nt => layers; labels, pin...)
        if density === :hexbin
            bins = [p for ax in fig.content if ax isa Axis for p in ax.scene.plots
                    if p isa Hexbin]
            if !isempty(bins)
                # One count scale across all panels makes the shared colorbar
                # meaningful even when their peak densities differ.
                hi = maximum(maximum(p.count_hex[]) for p in bins)
                limits = (1.0, max(10.0, hi))
                foreach(p -> p.colorrange = limits, bins)
                # These body-only layers omit the diagonal: N parameters
                # occupy N-1 rows and columns in PairPlots.
                n = length(pnames) - 1
                Colorbar(fig[1:n, n + 1], first(bins);
                         label = "Draws per bin")
                Makie.resize_to_layout!(fig)
            end
        end

        if output !== nothing
            mkpath(output)
            _save_plot(joinpath(output, "$stem.$fmt"), fig;
                        save_pdf=save_pdf)
        end
        return fig
    end
end

# The noise model's parameters, as the noise corner gathers them: every
# instrument jitter and every white-noise term (`jitter_names`), the parameters
# of every configured noise model (GP hyperparameters, decorrelation, MA/AR,
# ...), and the residual-map noise of Doppler tomography (its σ_n and the
# velocity correlation length of Σ_n).
function _corner_noise_names(params)
    s = union(_noise_param_set(params), jitter_names(params))
    S = params.layout.systemic
    for i in vcat(S.tomo_jit, S.tomo_ell_v)
        i > 0 && push!(s, params.layout.names[i])
    end
    return s
end

"""
    _corner_groups(chains, params) -> Vector{(; stem, names, draws)}

The corners `plot_corners` draws, in order, each with the parameters it shows
(in layout order) and the flat draws it shows them over (`nothing` for all):

  - `corner_K<k>` for each planet slot: the parameters that slot owns
    (`_param_owner`, which includes its ρ_circ / η under the photo-eccentric
    reparametrization) and any other `_k<k>` parameter of it (λ, a/R★). On a
    trans-dimensional chain, only the draws in which the slot is live -- a
    parked slot keeps the values it was parked at -- and no corner for a slot
    that is never live.
  - `corner_noise`: the noise model (`_corner_noise_names`). When the chain
    toggles noise models, the draws of the modal on/off pattern, without the
    parameters of the models that pattern switches off.

Nothing else is cornered: offsets, trends, stellar and limb-darkening
parameters, per-transit TTV shifts. A group of fewer than two parameters has no
panel and is left out.
"""
function _corner_groups(chains, params)
    cn = Set(names(chains, :parameters))
    reported = [n for n in reported_param_names(params) if Symbol(n) in cn]
    owner = _param_owner(params)
    max_k = params.config.max_kplanet
    function planet_of(n)
        k = get(owner, n, 0)
        k > 0 && return k
        m = match(r"_k(\d+)$", n)
        m === nothing && return 0
        k = parse(Int, m.captures[1])
        return k <= max_k ? k : 0
    end
    tdc = _td_cols(chains, params)
    n_all = _n_flat_draws(chains)
    all_or(idx) = length(idx) == n_all ? nothing : idx      # every draw: no index
    groups = @NamedTuple{stem::String, names::Vector{String},
                         draws::Union{Nothing, Vector{Int}}}[]
    for k in 1:max_k
        nm = [n for n in reported if planet_of(n) == k]
        length(nm) < 2 && continue
        draws = tdc === nothing ? nothing :
                all_or(_planet_present_idx(chains, params, k; tdc = tdc))
        draws !== nothing && isempty(draws) && continue     # never live
        push!(groups, (stem = "corner_K$k", names = nm, draws = draws))
    end
    noise = _corner_noise_names(params)
    nm = [n for n in reported if planet_of(n) == 0 && n in noise]
    draws = nothing
    if tdc !== nothing && !isempty(nm)
        model = Dict(n => _noise_model_index_for_param(n, params) for n in nm)
        tog = sort!(unique(j for j in values(model)
                           if j !== nothing && tdc.noise[j] !== nothing))
        if !isempty(tog)
            pattern(i) = Tuple(tdc.noise[j][i] for j in tog)
            counts = Dict{Any, Int}()
            first_seen = Dict{Any, Int}()
            for i in 1:n_all
                p = pattern(i)
                counts[p] = get(counts, p, 0) + 1
                haskey(first_seen, p) || (first_seen[p] = i)
            end
            best = first(sort!(collect(keys(counts));
                               by = p -> (-counts[p], first_seen[p])))
            off = Set(j for (j, on) in zip(tog, best) if !on)
            filter!(n -> !(model[n] in off), nm)
            draws = all_or(findall(i -> pattern(i) == best, 1:n_all))
        end
    end
    length(nm) >= 2 && push!(groups, (stem = "corner_noise", names = nm, draws = draws))
    return groups
end

"""
    plot_corners(chains, params; output=nothing, fmt=:png, save_pdf=false,
                 density=:hexbin, max_draws=200_000) -> Dict{String, Figure}

The corners `run_job`'s `"corner"` draws: one per planet slot, of that planet's
parameters (`corner_K<k>.<fmt>`), and one of the noise model -- jitters, GP
hyperparameters and the other noise-model parameters (`corner_noise.<fmt>`).
Offsets, trends and stellar parameters get none; they are in the traces,
histograms and tables. On a trans-dimensional chain a planet's corner shows
only the draws in which that planet is live, and a slot never live gets no
corner. See `_corner_groups` for exactly what goes where.

Each is `plot_corner` of its selection, with the same keywords. Split this
way, a fit of n parameters draws a few small corners instead of one of n²/2
panels. Measured on three RV planets, two instruments and a rotation GP (23
parameters) at 1M and at 6M draws: the all-parameter corner raised the peak
RSS by 0.69 GB and allocated 3.9 GB in 13 s; the four corners that replace it
raise it by 0.28 GB and allocate 1.25 GB in 5 s.
"""
@fontsizes function plot_corners(chains, params;
                      output::Union{Nothing, String}=nothing,
                      fmt::Symbol=:png,
                      save_pdf::Bool=false,
                      density::Symbol=:hexbin,
                      max_draws::Int=200_000)
    figs = Dict{String, Any}()
    for g in _corner_groups(chains, params)
        fig = plot_corner(chains, params; output, fmt, save_pdf, density, max_draws,
                          params_to_plot = g.names, draws = g.draws, stem = g.stem)
        _keep_fig!(figs, g.stem, fig)
    end
    return figs
end
