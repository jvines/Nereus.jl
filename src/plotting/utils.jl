# Plotting utilities: phase folding, CI computation, binning, model evaluation.

using Statistics: mean, median, median!, std, quantile, quantile!
import CodecZlib                  # `_save_png`'s image data
using Random: Random, randperm, MersenneTwister
using Printf: @sprintf

"""
    _log_ticks(lo, hi)

Readable, in-range major ticks for a base-10 log axis. When at least three
decades are visible (or two, on a range whose plain labels would leave
0.01–1000), label only those decades with rich-text powers of ten, capped
at seven labels with exponent steps 1, 2, 3, 5, 10, 20, … aligned at zero.
Otherwise use plain 1-2-5 numbers, then denser mantissas or decimal spacing
when needed to keep at least three labels. Never use scientific mantissas.
Pair with `_LogMinorTicks()` for explicit minor values: skipped decades,
and 2–9 mantissas only when the exponent step is one.
Pass this callback as `xticks` or `yticks` so zooming recomputes the ticks.
"""
function _log_ticks(lo::Real, hi::Real)
    ticks = _log_tickvalues(lo, hi)
    return ticks, _log_ticklabels(ticks)
end

function _log_ticklabels(ticks)
    exponents = round.(Int, log10.(ticks))
    if all(ticks .== 10.0 .^ exponents)
        return [rich("10", superscript(replace(string(e), "-" => "−");
                     offset = Makie.Vec2f(0.1f0, 0.0f0))) for e in exponents]
    end
    # Find the fewest decimal places preserving the values (within floating
    # point roundoff) and distinguishing every tick. Fixed-point formatting
    # never introduces scientific notation, even for very large/small values.
    distinct = unique(collect(ticks))
    for digits in 0:324  # enough decimal places for even subnormal Float64 values
        rounded = round.(distinct; digits)
        if allunique(rounded) && all(isapprox.(rounded, distinct; rtol = 8eps(Float64), atol = 0))
            labels = [@sprintf("%.*f", digits, v) for v in ticks]
            return digits == 0 ? labels : [rstrip(rstrip(label, '0'), '.') for label in labels]
        end
    end
    throw(ArgumentError("log tick values cannot be distinguished in fixed-point notation"))
end

# Subscripts match the astronomical units in science_tables.jl's _UNIT_FORMS.
# Unit keys are data; these helpers never parse a rendered axis label.
const _PLOT_UNIT_PARTS = Dict(
    "M_jup" => ("M", "Jup"), "M_sun" => ("M", "⊙"), "M_earth" => ("M", "⊕"),
    "R_jup" => ("R", "Jup"), "R_earth" => ("R", "⊕"),
    "S_earth" => ("S", "⊕"), "rho_sun" => ("ρ", "⊙"))

function _plot_unit(unit::AbstractString)
    parts = get(_PLOT_UNIT_PARTS, unit, nothing)
    return parts === nothing ? unit : rich(parts[1], subscript(parts[2]))
end

function _log_tickvalues(lo::Real, hi::Real)
    (isfinite(lo) && isfinite(hi) && 0 < lo < hi) ||
        throw(ArgumentError("log ticks require finite limits with 0 < lo < hi"))
    loglo, loghi = log10(lo), log10(hi)
    ticks = [10.0^e for e in ceil(Int, loglo):floor(Int, loghi)]
    filter!(v -> lo <= v <= hi, ticks)
    # Three or more decades: decades only. Two decades: decades only when
    # plain 1-2-5 labels would be long (beyond 0.01–1000, e.g. "20000");
    # otherwise 1, 2, 5, 10, 20 reads better than a bare 10^0, 10^1.
    if length(ticks) >= 3 || (length(ticks) == 2 && (lo < 0.01 || hi >= 1000))
        exponents = round.(Int, log10.(ticks))
        step = _log_decade_step(exponents)
        return ticks[exponents .% step .== 0]
    end
    for mantissas in ((1, 2, 5), (1, 2, 3, 5), 1:9)
        ticks = [m * 10.0^e for e in floor(Int, loglo):ceil(Int, loghi)
                 for m in mantissas if lo <= m * 10.0^e <= hi]
        length(ticks) >= 3 && return ticks
    end
    # Integer mantissas cannot supply three values in e.g. [10, 12].
    ticks = Makie.get_tickvalues(Makie.WilkinsonTicks(4; k_min = 3), Float64(lo), Float64(hi))
    filter!(v -> lo <= v <= hi, ticks)
    unique!(ticks)
    return length(ticks) >= 3 ? ticks : unique(collect(range(Float64(lo), Float64(hi); length = 3)))
end

function _log_decade_step(exponents)
    magnitude = 1
    while true
        for factor in (1, 2, 3, 5)
            step = factor * magnitude
            count(e -> e % step == 0, exponents) <= 7 && return step
        end
        magnitude *= 10
    end
end

function _log_minortickvalues(lo::Real, hi::Real)
    major = _log_tickvalues(lo, hi)
    exponents = round.(Int, log10.(major))
    decades_only = all(major .== 10.0 .^ exponents)
    step = decades_only && length(exponents) >= 2 ? exponents[2] - exponents[1] : 1
    mantissas = step == 1 ? (1:9) : (1:1)
    return [m * 10.0^e for e in floor(Int, log10(lo)):ceil(Int, log10(hi))
            for m in mantissas if lo <= m * 10.0^e <= hi && m * 10.0^e ∉ major]
end

# Makie's minor-tick locator interface returns actual values, so neither the
# log transform nor a multi-decade major interval changes the minor spacing.
struct _LogMinorTicks end
Makie.get_minor_tickvalues(::_LogMinorTicks, ::Any, ::Any, lo, hi) =
    _log_minortickvalues(lo, hi)

# Period axes follow the same visible-range rule as K, mass and ladder axes.
_period_ticks(lo::Real, hi::Real) = _log_ticks(lo, hi)

"""
    _keep_ticklabels_in_figure!(fig) -> fig

Widen the figure padding by however far any axis's tick labels stick out of
the figure. Makie centres a tick label on its tick, so the label at the end of
an axis that reaches the figure edge (the last x tick of every full-width
panel) hangs half outside the image and was cut, at any font size. Measured on
the laid-out labels, so it holds for any `ticklabelsize`; a figure whose
labels fit is left exactly as it was.
"""
function _keep_ticklabels_in_figure!(fig)
    fig isa Figure || return fig
    axes = [b for b in fig.content if b isa Axis]
    isempty(axes) && return fig
    for _ in 1:3                         # the axes narrow, and ticks may move
        W, H = fig.scene.viewport[].widths
        l = r = b = t = 0.0
        for ax in axes, axis in (ax.xaxis, ax.yaxis)
            tl = axis.elements[:ticklabels]
            (tl.visible[] && !isempty(tl[1][])) || continue
            bb = Makie.boundingbox(tl)
            x0, y0 = bb.origin[1], bb.origin[2]
            x1, y1 = x0 + bb.widths[1], y0 + bb.widths[2]
            l = max(l, -x0); r = max(r, x1 - W)
            b = max(b, -y0); t = max(t, y1 - H)
        end
        max(l, r, b, t) <= 0.5 && break
        am = fig.layout.alignmode[]
        am isa Makie.Outside || break
        p = am.padding
        grow(x) = x > 0.5 ? ceil(x) + 2 : 0.0
        fig.layout.alignmode[] = Makie.Outside(p.left + grow(l), p.right + grow(r),
                                               p.bottom + grow(b), p.top + grow(t))
        # a new alignmode alone does not lay the figure out again
        notify(fig.layout.layoutobservables.suggestedbbox)
    end
    return fig
end

"""
    _save_plot(filename, fig; save_pdf=false, save_kwargs...)

Save `fig` to `filename`. If `save_pdf` is `true` AND `filename` ends
in `.png`, also save a `.pdf` companion alongside it (same basename).
PDF companion is OFF by default; the user controls this via the
`output.save_pdf` flag in a `run_job` config or the `save_pdf` kwarg
on Python wrappers (`fit_rv`, `fit_transdim`, `run_job`).

Extra `save_kwargs` (e.g., `px_per_unit=3` for PNG raster density)
are passed to the primary `save` call. They are NOT applied to the
PDF companion — CairoMakie's PDF backend is vector-format-native and
ignores `px_per_unit` anyway.

Returns the primary `filename`.
"""
function _save_plot(filename::AbstractString, fig;
                     save_pdf::Bool=false, release=nothing, save_kwargs...)
    # Built, a large figure has left its garbage behind; rendering it adds the
    # pixel buffers (235 MB apiece for the 23-parameter corner). Collect first
    # if due, so the two do not stack.
    _RELEASE_MEMORY[] && _release_memory_if_due()
    _keep_ticklabels_in_figure!(fig)
    if lowercase(splitext(filename)[2]) == ".png"
        _save_png(filename, fig; save_kwargs...)    # without the image's copies
    else
        save(filename, fig; save_kwargs...)
    end
    if save_pdf
        base, ext = splitext(filename)
        if lowercase(ext) == ".png"
            save(base * ".pdf", fig)
        end
    end
    # Every plot function ends `_save_plot(...); return fig`, so releasing
    # unconditionally would hand an interactive caller a blank figure. The
    # batch producer is the only layer that knows the figure is being thrown
    # away, so it opts in via `_RELEASE_SCENES` (see `_make_plots`).
    (release === nothing ? _RELEASE_SCENES[] : release) && _release_scene!(fig)
    _RELEASE_MEMORY[] && _release_memory_if_due()
    return filename
end

"""
Whether `_save_plot` should tear a figure's scene down immediately after
writing it. Off by default: an interactive `fig = plot_rv(...; filename=...)`
must still get a usable figure back. `_make_plots` turns it on for the
duration of a batch render, where the figures are written and discarded.
"""
const _RELEASE_SCENES = Ref(false)

# A plot function that returns its figures in a Dict keeps every one of them
# alive until it returns, however many it writes: for a grid of a few dozen
# parameters that is tens of MB of scene and draws apiece. In a batch render
# (`_RELEASE_SCENES`) the figures are written and torn down, nobody reads the
# Dict, so each is let go as soon as it is saved.
_keep_fig!(figs, key, fig) = (_RELEASE_SCENES[] || (figs[key] = fig); nothing)

"""
Whether `_save_plot` collects after writing a figure, once `_RELEASE_EVERY`
bytes have been allocated since the last collection. `_make_plots` turns it on
for a large chain (`_large_chain`), where a figure's garbage is hundreds of MB.

A figure's scene outlives the young collections that run while it is built,
so what it allocates is promoted and is freed only by a full collection,
which Julia runs once the old generation has grown in proportion to the live
heap -- a fit's heap, here. Across a set of figures (the posterior grids
write one per parameter) that garbage piled up by hundreds of MB before a
collection. Collecting after every figure would cost a full collection each,
for figures that allocated next to nothing.
"""
const _RELEASE_MEMORY = Ref(false)
const _RELEASED_AT = Ref{Int64}(0)            # `Base.gc_bytes()` at the last one
const _RELEASE_EVERY = 64 * 2^20

function _release_memory_if_due()
    Base.gc_bytes() - _RELEASED_AT[] < _RELEASE_EVERY && return nothing
    _release_memory()
    _RELEASED_AT[] = Base.gc_bytes()
    return nothing
end

"""
    _release_scene!(fig)

Tear a figure's scene down on THIS task, right after it has been written.

Makie puts a finalizer on every root scene that runs `free(s)` inside `@async`
(Makie/src/scenes.jl:148-155). Every figure we save therefore leaves a teardown
TASK behind, and two of those running at once race on the listener vector of
any Observable they share. `Observables.off` walks the vector with `enumerate`
and then deletes by the index it found:

    for (i, (prio, f2)) in enumerate(callbacks)
        if f === f2
            deleteat!(callbacks, i)

If the other task shrinks `callbacks` between those two lines, the index is
stale and the delete throws

    BoundsError: attempt to access 1-element Vector{Pair{Int64, Any}} at index [6]

which Makie catches and logs as "Error while freeing scene". The figures on
disk are correct -- the error happens after the write -- but cleanup stops
partway, so the listeners leak, and a run that writes a dozen figures hits it
routinely.

Emptying the scene here, while we still hold it and before the plot loop moves
on, leaves the finalizer's later `free` walking empty collections: no second
mutator, no race. `reset_theme = false` because the scene is being discarded,
not reused.

Pass `release = false` to `_save_plot` when the caller still needs the figure
afterwards (an interactive session that saves and then displays); emptying it
would hand them a blank canvas.
"""
function _release_scene!(fig)
    try
        sc = fig isa CairoMakie.Makie.Scene ? fig :
             hasproperty(fig, :scene)  ? getfield(fig, :scene) :
             hasproperty(fig, :figure) ? getfield(getfield(fig, :figure), :scene) :
             nothing
        sc === nothing && return nothing
        _drop_screens!(sc)
        CairoMakie.Makie.empty!(sc; reset_theme = false)
    catch
        # Deterministic teardown is a cleanup optimisation. It must never be
        # the reason a figure that is already on disk reports a failure.
    end
    return nothing
end

# Every scene of a rendered figure, the root and each block's, keeps the screen
# it was drawn on, and the screen its image surface: 13 MB for a posterior
# figure at 2 px per unit, 235 MB for the corner. Makie's finalizer keeps the
# root scene until the teardown task it schedules runs, which is not before the
# plotting task yields, and the blocks' scenes stay reachable from it through
# their callbacks; a plot set seldom yields, so every figure's surface stayed
# alive, 1.4 GB by the 76th of 96. Makie's `free` lets the screens go; so does
# this, for the whole tree, before `empty!` detaches the children.
function _drop_screens!(sc)
    foreach(_drop_screens!, sc.children)
    empty!(sc.current_screens)
    return nothing
end

# ---------------------------------------------------------------------------
# PNG output straight from the Cairo surface
# ---------------------------------------------------------------------------
#
# Makie's PNG path renders into a Cairo surface, then hands a view of it to
# FileIO, which converts the pixels before encoding: the surface and its
# converted copies are alive together. For the 7632x7712 corner that is 235 MB
# apiece, about 670 MB held while one file is written. `_save_png` encodes the
# surface itself, a row at a time, and writes the metadata Makie's path writes
# -- sRGB/gAMA/cHRM and the resolution, 96 dpi per unit as `save` sets it -- in
# the same chunk order.

"""
    _cairo_png_surface(fig; px_per_unit = nothing) -> (surface, px_per_unit)

Draw `fig` onto a CairoMakie image surface, exactly as `save(path, fig)` does
for a PNG, and return the surface with its device scale. This is the ONE
place that reaches into CairoMakie's internals (`Screen(scene, config, nothing,
IMAGE)`, `colorbuffer(::Screen{IMAGE})` drawing onto `screen.surface`); it
checks each and throws if they no longer hold, rather than writing something
else. `test/test_plot_memory.jl` compares its output with Makie's `save`.
"""
function _cairo_png_surface(fig; px_per_unit = nothing)
    CM = CairoMakie
    M = CM.Makie
    try
        scene = M.get_scene(fig)
        M.update_state_before_display!(fig)
        cfg = Dict{Symbol, Any}(:visible => false)
        px_per_unit === nothing || (cfg[:px_per_unit] = px_per_unit)
        config = M.merge_screen_config(CM.ScreenConfig, cfg)
        screen = CM.Screen(scene, config, nothing, CM.IMAGE)
        M.events(fig).tick[] = M.Tick(M.OneTimeRenderTick, 0, 0.0, 0.0)
        img = M.colorbuffer(screen)                 # draws onto screen.surface
        surface = getfield(screen, :surface)
        ppu = Float64(M.px_per_unit(screen))
        w, h = size(surface.data)
        sizeof(eltype(surface.data)) == 4 || error("the surface is not 32-bit ARGB")
        (surface isa CM.Cairo.CairoSurface && size(img) == (h, w) &&
         (w, h) == round.(Int, ppu .* M.size(scene))) ||
            error("the surface is not the figure's image")
        return surface, ppu
    catch err
        error("CairoMakie internals changed, cannot write a PNG from the Cairo " *
              "surface (`_cairo_png_surface`): " * sprint(showerror, err))
    end
end

# CRC-32 (ISO 3309, as PNG uses), for the chunks written here.
function _png_crc(bytes)
    c = 0xffffffff
    for b in bytes
        c ⊻= b
        for _ in 1:8
            c = (c >> 1) ⊻ (0xedb88320 * (c & 0x00000001))
        end
    end
    return ~c
end

function _png_chunk(io, type::String, data::AbstractVector{UInt8})
    write(io, hton(UInt32(length(data))))
    td = vcat(Vector{UInt8}(codeunits(type)), data)
    write(io, td)
    write(io, hton(_png_crc(td)))
    return nothing
end

# The zlib stream of a PNG's image data: 8-bit RGBA rows, filter type 0, from
# the surface's 32-bit ARGB words (a column of `px` per image row). Its own
# function so the loop is compiled for the matrix's type -- the surface comes
# back from `_cairo_png_surface` untyped.
function _png_idat(px::AbstractMatrix)
    w, h = size(px)
    TS = CodecZlib.TranscodingStreams
    z = IOBuffer()
    zs = CodecZlib.ZlibCompressorStream(z)
    row = Vector{UInt8}(undef, 1 + 4w)
    row[1] = 0x00                            # filter type: none
    @inbounds for y in 1:h
        for x in 1:w
            p = reinterpret(UInt32, px[x, y])
            row[4x - 2] = (p >> 16) % UInt8  # R
            row[4x - 1] = (p >> 8) % UInt8   # G
            row[4x]     = p % UInt8          # B
            row[4x + 1] = (p >> 24) % UInt8  # A
        end
        write(zs, row)
    end
    write(zs, TS.TOKEN_END)
    flush(zs)
    idat = take!(z)
    close(zs)
    return idat
end

"""
    _save_png(path, fig; px_per_unit = nothing)

Write `fig` to the PNG `path` as `save(path, fig; px_per_unit)` writes it --
the same RGBA pixels (the surface's bytes, as Makie hands them to the
encoder), the same metadata chunks in the same order -- encoding the Cairo
surface a row at a time instead of from converted copies of the whole image
(see `_cairo_png_surface`).
"""
function _save_png(path::AbstractString, fig; px_per_unit = nothing)
    surface, ppu = _cairo_png_surface(fig; px_per_unit)
    w, h = size(surface.data)
    ppm = round(UInt32, ppu * 96 / 0.0254)   # pixels per metre, as `save` sets dpi
    idat = _png_idat(surface.data)
    out = IOBuffer()
    write(out, UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
    _png_chunk(out, "IHDR", vcat(reinterpret(UInt8, hton.(UInt32[w, h])),
                                 UInt8[8, 6, 0, 0, 0]))     # 8-bit RGBA
    _png_chunk(out, "sRGB", UInt8[0x00])
    _png_chunk(out, "gAMA", reinterpret(UInt8, [hton(UInt32(45455))]))
    _png_chunk(out, "cHRM", reinterpret(UInt8, hton.(UInt32[
        31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000])))
    _png_chunk(out, "pHYs", vcat(reinterpret(UInt8, [hton(ppm), hton(ppm)]), 0x01))
    for lo in 1:65536:length(idat)
        _png_chunk(out, "IDAT", view(idat, lo:min(lo + 65535, length(idat))))
    end
    _png_chunk(out, "IEND", UInt8[])
    write(path, take!(out))
    return path
end

# All geometry is expressed in viewport fractions after the axis scales and
# reversals. Thus a rectangle intersection is also an intersection in the
# displayed (e.g. log-log) data coordinates, without assuming linear axes.
function _legend_geometry(ax, xs, ys)
    lim = ax.finallimits[]
    scales = (ax.xscale[], ax.yscale[])
    reversed = (ax.xreversed[], ax.yreversed[])
    lo = ntuple(d -> scales[d](lim.origin[d]), 2)
    span = ntuple(d -> scales[d](lim.origin[d] + lim.widths[d]) - lo[d], 2)
    normalized(q) = ntuple(2) do d
        v = (q[d] - lo[d]) / span[d]
        reversed[d] ? 1 - v : v
    end
    function transform(q)
        all(isfinite, q) || return (NaN, NaN)
        any(d -> scales[d] === log10 && q[d] <= 0, 1:2) && return (NaN, NaN)
        return normalized(ntuple(d -> scales[d](q[d]), 2))
    end
    points = Tuple{Float64, Float64}[transform(q) for q in zip(xs, ys)]
    segments = Tuple{Tuple{Float64, Float64}, Tuple{Float64, Float64}}[]
    function add_segments(qs; step = 1)
        for i in 1:step:(length(qs)-1)
            a, b = qs[i], qs[i+1]
            all(isfinite, a) && all(isfinite, b) && push!(segments, (a, b))
        end
    end
    function collect_plot(p)
        p.visible[] || return
        if p isa Makie.Scatter || p isa Makie.Hexbin
            append!(points, transform.(p[1][]))
        elseif p isa Makie.Lines || p isa Makie.LineSegments
            add_segments(transform.(p[1][]); step = p isa Makie.LineSegments ? 2 : 1)
        elseif p isa Makie.Band
            lower, upper = transform.(p[1][]), transform.(p[2][])
            add_segments(lower); add_segments(upper)
            # Cancel shared caps between adjacent polygons. Only the exposed
            # step-height difference bounds the union of the shaded bins.
            caps = Dict{Float64, Vector{Tuple{Float64, Int}}}()
            for i in eachindex(lower)
                all(isfinite, lower[i]) && all(isfinite, upper[i]) || continue
                start = i == 1 || !all(isfinite, lower[i-1])
                stop = i == length(lower) || !all(isfinite, lower[i+1])
                for (edge, sign) in ((start, 1), (stop, -1))
                    edge || continue
                    events = get!(caps, lower[i][1], Tuple{Float64, Int}[])
                    a, b = minmax(lower[i][2], upper[i][2])
                    push!(events, (a, sign), (b, -sign))
                end
            end
            for (x, events) in caps
                sort!(events)
                winding = 0
                for i in 1:(length(events)-1)
                    winding += events[i][2]
                    a, b = events[i][1], events[i+1][1]
                    if winding != 0 && a < b
                        push!(segments, ((x, a), (x, b)))
                    end
                end
            end
        elseif p isa Makie.HLines || p isa Makie.VLines
            # Makie's reference-line endpoints have already been axis-scaled.
            add_segments(normalized.(p.points[]); step = 2)
        else
            # Recipes such as stairs and error bars contain the drawn segments.
            foreach(collect_plot, p.plots)
        end
    end
    foreach(collect_plot, ax.scene.plots)
    filter!(q -> all(isfinite, q), points)
    return (; points, segments)
end

# Slab clipping detects a crossing even when both endpoints lie outside the box.
function _legend_segment_overlap(box, a, b)
    tmin, tmax = 0.0, 1.0
    for d in 1:2
        delta = b[d] - a[d]
        if iszero(delta)
            box[d][1] <= a[d] <= box[d][2] || return false
        else
            t1, t2 = minmax((box[d][1] - a[d]) / delta, (box[d][2] - a[d]) / delta)
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            tmin <= tmax || return false
        end
    end
    return true
end

function _legend_box(ax, legend; clearance = 4)
    area, box = ax.scene.viewport[], legend.layoutobservables.computedbbox[]
    return ntuple(2) do d
        ((box.origin[d] - clearance - area.origin[d]) / area.widths[d],
         (box.origin[d] + box.widths[d] + clearance - area.origin[d]) / area.widths[d])
    end
end

function _legend_align!(legend, position)
    aligns = Makie.legend_position_to_aligns(position)
    legend.halign[] = aligns.halign
    legend.valign[] = aligns.valign
    return nothing
end

"""
    _best_legend_corner(ax, legend, geometry) -> (position, overlaps)

Score the measured legend box against every point, line segment and shading
boundary. Try the four corners first, then the four mid-edges. The first clear
position wins; otherwise return the least obstructed position.
"""
# An angle is drawn on one contiguous chart (`_plot_angle_shift`): a mode across
# zero stays whole, so its axis can run past 360 deg or below 0. Its numbers are
# shown modulo one turn. `+ 0.0` turns a -0.0 into 0.0.
_angle_shown(v::Real) = mod(round(Float64(v); digits = 8), 360.0) + 0.0
# Self-contained (no Makie internals): the fewest decimals that show every tick
# exactly, the same count for all of them.
function _angle_ticklabels(vs)
    m = map(_angle_shown, vs)
    d = something(findfirst(k -> all(x -> abs(x - round(x; digits = k)) < 1e-7, m), 0:8), 9) - 1
    return [d == 0 ? string(round(Int, x)) : _fixed_decimals(x, d) for x in m]
end
function _fixed_decimals(x, d)
    s = string(round(Int, x * 10^d))
    s = lpad(s, d + 1, '0')
    return s[1:end-d] * "." * s[end-d+1:end]
end
_angle_tickformat(name, params) =
    first(_display_angle(name, params)) ? _angle_ticklabels : Makie.automatic
# Tick positions on a step that divides one turn, so the labels read on through
# 0 (240, 300, 0, 60) instead of jumping (300, 40, 140). At most ~6 ticks.
const _ANGLE_TICK_STEPS = (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0,
                           20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0)
function _angle_ticks(vmin, vmax)
    span = vmax - vmin
    (isfinite(span) && span > 0) || return Float64[]
    s = something(findfirst(st -> span / st <= 6, _ANGLE_TICK_STEPS), length(_ANGLE_TICK_STEPS))
    st = _ANGLE_TICK_STEPS[s]
    return [round(k * st; digits = 8) for k in ceil(Int, vmin / st):floor(Int, vmax / st)]
end
_angle_tickvalues(name, params) =
    first(_display_angle(name, params)) ? _angle_ticks : Makie.automatic
# A value printed on an angle's figure (median, max, mean), modulo one turn.
_shown_value(v, name, params) = first(_display_angle(name, params)) ? _angle_shown(v) : v

function _best_legend_corner(ax, legend, geometry)
    best, overlaps = :rt, typemax(Int)
    for position in (:rt, :lt, :rb, :lb, :ct, :cb, :lc, :rc)
        _legend_align!(legend, position)
        box = _legend_box(ax, legend)
        score = count(q -> all(d -> box[d][1] <= q[d] <= box[d][2], 1:2), geometry.points)
        score += count(s -> _legend_segment_overlap(box, s...), geometry.segments)
        score < overlaps && ((best, overlaps) = (position, score))
        iszero(score) && break
    end
    _legend_align!(legend, best)
    return best, overlaps
end

function _place_inside_legend!(ax, legend, xs, ys)
    geometry = _legend_geometry(ax, xs, ys)
    _, overlaps = _best_legend_corner(ax, legend, geometry)
    iszero(overlaps) && return legend

    # Make just enough space below the data for the measured legend height.
    # This leaves upper excluded-region fills attached to the top of the axis.
    # On a reversed y axis this free space appears along the upper edge.
    scale = ax.yscale[]
    lim = ax.finallimits[]
    upper = lim.origin[2] + lim.widths[2]
    lo, hi = scale(lim.origin[2]), scale(upper)
    reversed = ax.yreversed[]
    _legend_align!(legend, reversed ? :rt : :rb)
    box = _legend_box(ax, legend)
    fraction = reversed ? 1 - box[2][1] : box[2][2]
    if 0 < fraction < 1
        inverse = Makie.inverse_transform(scale)
        # Pad from the visible frame, not the global minimum: zoomed-out
        # samples or clipped model/error-bar outliers must not set this range.
        # Rescore any newly exposed data, with a bounded amount of extra room.
        growth = fraction / (1 - fraction) + 0.02
        for extra in (0.0, 0.1, 0.2, 0.3)
            newlo = inverse(lo - (growth + extra) * (hi - lo))
            isfinite(newlo) && newlo < upper || break
            reversed ? ylims!(ax, upper, newlo) : ylims!(ax, newlo, upper)
            Makie.update_state_before_display!(ax)
            _, overlaps = _best_legend_corner(ax, legend, _legend_geometry(ax, xs, ys))
            iszero(overlaps) && break
        end
    end
    return legend
end

# An explicit inset with zero legend margin makes computedbbox the actual
# visible frame, rather than a box including invisible margins at the axis edge.
function _inside_legend!(ax, xs, ys, entries...; kw...)
    bbox = Makie.lift(ax.scene.viewport) do area
        Makie.Rect2f(area.origin .+ (10, 10), max.(area.widths .- (20, 20), 0))
    end
    options = (; framevisible = true, framecolor = (:black, 0.3),
                 backgroundcolor = (:white, 0.85), kw...)
    legend = axislegend(ax, entries...; position = :rt, bbox,
                        margin = (0, 0, 0, 0), options...)
    Makie.update_state_before_display!(ax)
    _place_inside_legend!(ax, legend, xs, ys)
    # Combined figures can resize an earlier panel when later panels are added.
    busy = Ref(false)
    Makie.on(ax.scene.viewport) do _
        busy[] && return
        busy[] = true
        try
            _place_inside_legend!(ax, legend, xs, ys)
        finally
            busy[] = false
        end
    end
    return legend
end

_inside_legend!(ax; kw...) = _inside_legend!(ax, Float64[], Float64[]; kw...)

"""
    _fold_inliers(res; k=5) -> BitVector

Points whose residual lies within `k` robust sigma (1.4826·MAD) of the
median residual; non-finite residuals are never inliers. With zero MAD
(fewer than half the points scatter at all) every finite point counts.
"""
function _fold_inliers(res::AbstractVector{<:Real}; k::Real = 5)
    fin = isfinite.(res)
    any(fin) || return fin
    r = res[fin]
    m = median(r)
    s = 1.4826 * median(abs.(r .- m))
    s > 0 || return fin
    return fin .& (abs.(res .- m) .<= k * s)
end

"""
    _band_extra(vals, errs, signal, ci; factor=1.6) -> Vector{Float64}

Edges of the widest credible band of a fold (`ci.lo3/hi3`, then `lo2/hi2`,
`lo1/hi1`) that the y-frame can contain without growing past `factor` times
the span of what it must show anyway (the points with their bars, plus
`signal`: the median and binned points). A band that fits is framed, so the
drawn 3σ band is not cut at the panel edge; one that spikes to ±100s at a
poorly constrained phase is left out, as before (empty result).
"""
function _band_extra(vals::AbstractVector{<:Real}, errs::AbstractVector{<:Real},
                     signal::AbstractVector{<:Real}, ci; factor::Float64 = 1.6)
    e = [isfinite(x) ? abs(Float64(x)) : 0.0 for x in errs]
    base = filter(isfinite, vcat(vals .- e, vals .+ e, signal))
    isempty(base) && return Float64[]
    bl, bh = extrema(base)
    for (lo, hi) in ((ci.lo3, ci.hi3), (ci.lo2, ci.hi2), (ci.lo1, ci.hi1))
        l = filter(isfinite, lo); h = filter(isfinite, hi)
        (isempty(l) || isempty(h)) && continue
        max(maximum(h), bh) - min(minimum(l), bl) <= factor * (bh - bl) && return vcat(l, h)
    end
    return Float64[]
end

"""RV instruments left out of the y-limits of the RV plots unless asked for:
the Gaia DR4 epoch RVs (errors ~150 m/s, scatter of hundreds) would set the
scale of a fit whose planets are tens of m/s."""
const DEFAULT_YLIM_EXCLUDE = (GAIA_RV_INSTRUMENT, "GAIA_RVS")

# Instrument index for a name (case-insensitive) or an index; 0 when unknown.
function _rv_inst_index(names, x)
    x isa Integer && return Int(x)
    u = uppercase(String(x))
    k = findfirst(n -> uppercase(String(n)) == u, names)
    return k === nothing ? 0 : k
end

"""
    _ylim_keep_inst(inst, params; ylim_instruments=nothing,
                    ylim_exclude=DEFAULT_YLIM_EXCLUDE) -> BitVector

Which points (`inst` = instrument index of each) set the y-limits of an RV
plot. `ylim_instruments` (names or indices) picks the instruments that do,
and wins; otherwise every instrument except `ylim_exclude` (default the
Gaia RVS epoch RVs). If that would leave nothing, every point sets them.
"""
function _ylim_keep_inst(inst::AbstractVector{<:Integer}, params;
                         ylim_instruments = nothing,
                         ylim_exclude = DEFAULT_YLIM_EXCLUDE)
    names = params.config.instruments.rv_names
    wrap(x) = x === nothing ? () : (x isa Union{AbstractString, Symbol, Integer} ? (x,) : x)
    keep = if ylim_instruments !== nothing
        ids = Set(_rv_inst_index(names, x) for x in wrap(ylim_instruments))
        BitVector([i in ids for i in inst])
    else
        ids = Set(_rv_inst_index(names, x) for x in wrap(ylim_exclude))
        BitVector([!(i in ids) for i in inst])
    end
    return any(keep) ? keep : trues(length(inst))
end

"""
    _data_model_ylims!(ax, vals; extra=Float64[], pad_frac=0.10)

Frame the union of finite data bounds (`vals`, including error-bar ends)
and the reference model curves actually drawn (`extra`), then pad that union.
Posterior draws and credible bands must not determine the model frame.
"""
function _data_model_ylims!(ax, vals::AbstractVector{<:Real};
                              extra::AbstractVector{<:Real} = Float64[],
                              pad_frac::Float64 = 0.10)
    finite = filter(isfinite, vcat(vals, extra))
    isempty(finite) && return nothing
    lo, hi = extrema(finite)
    hi > lo && ylims!(ax, lo - pad_frac * (hi - lo), hi + pad_frac * (hi - lo))
    return nothing
end

"""
    _frame_all_ylims!(ax, ax_r, vals, residuals, errs;
                        extra=Float64[], pad_frac=0.10, resid_pad=1.15,
                        keep=nothing)

Y-limits for an RV data panel (`ax`) and its residual panel (`ax_r`) that
contain every plotted point with its error bar. This is how the RV figures
frame by default: an RV point is a measurement, and the one a model misses
is the one the figure has to show. The robust zoom (`robust_ylim = true`,
[`_tight_ylims_rv!`](@ref)) put a lone periastron point that a joint
RV+astrometry fit did not reach outside both panels of the fold.

`vals`, `residuals` and `errs` hold one entry per plotted point. `extra`
holds further values the data panel must contain (a fold's model curve and
binned points). The residual panel is symmetric about zero.
"""
function _frame_all_ylims!(ax, ax_r,
                             vals::AbstractVector{<:Real},
                             residuals::AbstractVector{<:Real},
                             errs::AbstractVector{<:Real};
                             extra::AbstractVector{<:Real} = Float64[],
                             pad_frac::Float64 = 0.10,
                             resid_pad::Float64 = 1.15,
                             keep::Union{Nothing, AbstractVector{Bool}} = nothing)
    if keep !== nothing
        vals = vals[keep]; residuals = residuals[keep]; errs = errs[keep]
    end
    e  = [isfinite(x) ? abs(Float64(x)) : 0.0 for x in errs]
    _data_model_ylims!(ax, vcat(vals .- e, vals .+ e); extra, pad_frac)
    r = filter(isfinite, abs.(residuals) .+ e)
    rmax = isempty(r) ? 0.0 : maximum(r)
    rmax > 0 && ylims!(ax_r, -resid_pad * rmax, resid_pad * rmax)
    return nothing
end

"""
    _tight_ylims_rv!(ax, ax_r, vals, residuals;
                       pad_frac=0.10, resid_pad_frac=0.30,
                       sparse_n=50, sparse_pad=0.15, sparse_resid_pad=1.4,
                       errs=zeros(length(vals)), extra=Float64[])

Y-limits for an RV data panel (`ax`) and its aligned residual panel
(`ax_r`), with `robust_ylim = true`; the default frames every point
([`_frame_all_ylims!`](@ref)). `vals` and `residuals` must be in the same
per-point order (one entry per plotted point).

A sparse series (`length(vals) <= sparse_n`, the same point count below
which [`plot_rv_phasefold`](@ref) draws no binned overlay) has no overlay
of its own either: the raw points are the only picture of the data, so
every point whose residual is within 5 robust sigma of the median
(`_fold_inliers`) is framed, rather than the 2-98% quantile window, which
can put a real point outside the axes on a thin, jittery series (a
CORALIE point above the top, a FEROS point below the bottom, on a 36-RV
fit). Denser series keep the quantile zoom (`_tight_ylims!`). The data bounds
include `errs`; `extra` holds the reference curves actually drawn, never
individual posterior draws. Model bounds do not change residual limits.
"""
function _tight_ylims_rv!(ax, ax_r,
                            vals::AbstractVector{<:Real},
                            residuals::AbstractVector{<:Real};
                            pad_frac::Float64 = 0.10,
                            resid_pad_frac::Float64 = 0.30,
                            sparse_n::Int = 50,
                            sparse_pad::Float64 = 0.15,
                            sparse_resid_pad::Float64 = 1.4,
                            errs::AbstractVector{<:Real} = zeros(length(vals)),
                            extra::AbstractVector{<:Real} = Float64[],
                            keep::Union{Nothing, AbstractVector{Bool}} = nothing)
    if keep !== nothing
        vals = vals[keep]; residuals = residuals[keep]; errs = errs[keep]
    end
    if length(vals) <= sparse_n
        _fmax(v) = (f = filter(isfinite, v); isempty(f) ? -Inf : maximum(f))
        inl = _fold_inliers(residuals)
        e = [isfinite(x) ? abs(Float64(x)) : 0.0 for x in errs[inl]]
        _data_model_ylims!(ax, vcat(vals[inl] .- e, vals[inl] .+ e);
                           extra, pad_frac = sparse_pad)
        rmax = _fmax(abs.(residuals[inl]))
        isfinite(rmax) && rmax > 0 &&
            ylims!(ax_r, -sparse_resid_pad * rmax, sparse_resid_pad * rmax)
    else
        _tight_ylims!(ax,   vals;      pad_frac, errs, extra)
        _tight_ylims!(ax_r, residuals; pad_frac = resid_pad_frac, symmetric = true)
    end
end

"""
    _mode_int_local(vals) -> Int

Mode (most-frequent integer value) of a samples vector. Used to pick
the "winning" N_p configuration for plotting.
"""
function _mode_int_local(vals::AbstractVector)
    counts = Dict{Int, Int}()
    for x in vals
        k = round(Int, x)
        counts[k] = get(counts, k, 0) + 1
    end
    best_k, best_n = 0, 0
    for (k, n) in counts
        if n > best_n
            best_k, best_n = k, n
        end
    end
    return best_k
end

# =====================================================================
# Trans-dim draws: which slots are live in a draw, and in the winning model
# =====================================================================
#
# A trans-dim chain stores EVERY slot's parameters on every row. A slot that
# is inactive in a draw keeps the values it was parked at -- a real orbit with
# a real amplitude -- so anything that rebuilds a model from a row must also
# rebuild which slots were live in it, or parked planets enter the model.
# Slot activity comes from the `planet_active_<k>` columns every trans-dim
# sampler writes; `n_planets ≥ k` is only a fallback for chains without them,
# because after a death in the middle of the slot list the live slots are NOT
# `1:n_planets`.

"""
    _TDCols

The trans-dim bookkeeping columns of a chain, extracted once: per planet
slot, whether it is active in each flat draw; per noise model, whether it
is (`nothing` for a model that cannot be toggled, so is always on).
"""
struct _TDCols
    planet::Vector{BitVector}
    noise::Vector{Union{Nothing, BitVector}}
end

"""
    _td_cols(chains, params) -> _TDCols or nothing
    _td_cols(flat::AbstractDict{Symbol}, params) -> _TDCols or nothing

Extract the trans-dim columns of a chain (an `MCMCChains.Chains`, or the
flattened `Symbol => Vector` dict the PPC/LOO code works on), or `nothing`
for a fixed-dimension chain (no `n_planets`, no `planet_active_<k>`).
"""
_td_cols(chains, params) =
    _td_cols_from(Set(names(chains, :parameters)), s -> _draws_view(chains, s), params)
_td_cols(flat::AbstractDict{Symbol}, params) =
    _td_cols_from(Set(keys(flat)), s -> flat[s], params)

function _td_cols_from(cn, col, params)
    pa(k) = Symbol("planet_active_$k")
    (:n_planets in cn || pa(1) in cn) || return nothing
    np = :n_planets in cn ? col(:n_planets) : nothing
    n  = np !== nothing ? length(np) : length(col(pa(1)))
    planet = BitVector[pa(k) in cn ? col(pa(k)) .> 0.5 :
                       np !== nothing ? np .>= k - 0.5 : falses(n)
                       for k in 1:params.config.max_kplanet]
    noise = Union{Nothing, BitVector}[
        (c = Symbol("noise_active_$j"); c in cn ? col(c) .> 0.5 : nothing)
        for j in 1:length(params.config.noise_models)]
    return _TDCols(planet, noise)
end

_td_key(tdc::_TDCols, i::Int, noise::Bool) =
    noise ? (Tuple(v[i] for v in tdc.planet),
             Tuple(v === nothing ? true : v[i] for v in tdc.noise)) :
            Tuple(v[i] for v in tdc.planet)

"""
    _modal_rows(tdc, rows; noise=true) -> Vector{Int}

The draws among `rows` that share the most frequent active pattern (planet
slots, and noise models when `noise`). Ties go to the pattern seen first.
Used wherever one set of live slots must stand for many draws: a per-slot
majority can assemble a pattern that no draw has.
"""
function _modal_rows(tdc::_TDCols, rows; noise::Bool = true)
    counts = Dict{Any, Int}()
    first_seen = Dict{Any, Int}()
    for (j, i) in enumerate(rows)
        k = _td_key(tdc, i, noise)
        counts[k] = get(counts, k, 0) + 1
        haskey(first_seen, k) || (first_seen[k] = j)
    end
    isempty(counts) && return Int[]
    best = first(sort!(collect(keys(counts));
                       by = k -> (-counts[k], first_seen[k])))
    return [i for i in rows if _td_key(tdc, i, noise) == best]
end

"""
    _row_td_state(tdc, params, rows) -> TransDimState or nothing

The trans-dim state of a draw: which planet slots and toggleable noise
models were ACTIVE in it. For several `rows`, the state of their modal
pattern (see `_modal_rows`). `nothing` when `tdc` is `nothing`.

`as_active` stays all-true: no sampler records the astrometric-coupling
flag in the chain, and the coupling moves are not wired into any sampler.
"""
function _row_td_state(tdc::Union{Nothing, _TDCols}, params, rows)
    tdc === nothing && return nothing
    i = rows isa Integer ? rows : first(_modal_rows(tdc, rows))
    tds = TransDimState(; max_planets = length(tdc.planet), n_noise = length(tdc.noise))
    for (k, v) in enumerate(tdc.planet)
        v[i] && activate_planet!(tds, k)
    end
    for (j, v) in enumerate(tdc.noise)
        tds.noise_active[j] = v === nothing ? true : v[i]
    end
    return tds
end

"""
    _planet_present_idx(chains, params, planet_idx; tdc=_td_cols(chains, params)) -> Vector{Int}

Flat draws in which planet slot `planet_idx` exists: all of them for a
fixed-dimension chain.
"""
function _planet_present_idx(chains, params, planet_idx::Int;
                             tdc = _td_cols(chains, params))
    tdc === nothing && return collect(1:_n_flat_draws(chains))
    planet_idx <= length(tdc.planet) || return Int[]
    return findall(tdc.planet[planet_idx])
end

"""
    _winning_draw_idx(chains, params) -> Vector{Int}

The draws of the WINNING model: the modal planet count, then the modal live
slots and the winning noise configuration among those (`winning_td_state`,
`winning_config_idx`). Every draw for a fixed-dimension chain.
"""
function _winning_draw_idx(chains, params)
    all_idx = collect(1:_n_flat_draws(chains))
    cn = Set(names(chains, :parameters))
    :n_planets in cn || return all_idx
    np = _draws(chains, :n_planets)
    modal = _mode_int_local(np)
    idx = findall(x -> round(Int, x) == modal, np)
    isempty(idx) && return all_idx
    return winning_config_idx(chains, params, idx,
                              winning_td_state(chains, params, idx, modal))
end

"""
    _winning_planet_slots(chains, params) -> Vector{Int}

The planet slots of the WINNING model: the modal active pattern among the
draws with the modal planet count. All slots for a fixed-dimension chain.

What the headline figures and the science tables report. Not `1:modal_np`:
after a death mid-list that names a parked slot and drops a live one.
"""
function _winning_planet_slots(chains, params)
    tdc = _td_cols(chains, params)
    tdc === nothing && return collect(1:params.config.max_kplanet)
    cn = Set(names(chains, :parameters))
    rows = if :n_planets in cn
        np = _draws(chains, :n_planets)
        m = _mode_int_local(np)
        findall(x -> round(Int, x) == m, np)
    else
        collect(1:_n_flat_draws(chains))
    end
    isempty(rows) && return Int[]
    i = first(_modal_rows(tdc, rows; noise = false))
    return [k for k in eachindex(tdc.planet) if tdc.planet[k][i]]
end

"""
    winning_td_state(chains, params, active_idx) -> TransDimState

Build a `TransDimState` reflecting the winning planet count
(`n_planets_active = modal_np`) and the modal noise-active pattern
(>50% threshold per noise model) over the supplied sample subset.
Returns a fresh `TransDimState` suitable for attaching to a
`Theta{Float64}(params; td=...)`.
"""
function winning_td_state(chains, params, active_idx,
                            modal_np::Int)
    max_kp = params.config.max_kplanet
    n_noise = length(params.config.noise_models)
    td_state = TransDimState(; max_planets=max_kp, n_noise=n_noise)
    # The live SLOTS of the winning model: the modal active pattern among these
    # draws, not `1:modal_np` -- after a death mid-list the live slots are
    # others (see `_winning_planet_slots`).
    tdc = _td_cols(chains, params)
    rows = collect(active_idx)
    if tdc !== nothing && !isempty(rows)
        i = first(_modal_rows(tdc, rows; noise = false))
        for k in 1:max_kp
            tdc.planet[k][i] && activate_planet!(td_state, k)
        end
    else
        for k in 1:min(modal_np, max_kp)
            activate_planet!(td_state, k)
        end
    end
    chain_names = Set(names(chains, :parameters))
    for nm_idx in 1:n_noise
        col = Symbol("noise_active_$nm_idx")
        if col in chain_names
            noise_samp = _draws_view(chains, col)[active_idx]
            isempty(noise_samp) && continue
            if count(noise_samp .== 1.0) / length(noise_samp) > 0.5
                td_state.noise_active[nm_idx] = true
            end
        else
            # Non-toggleable noise model: always active
            td_state.noise_active[nm_idx] = true
        end
    end
    return td_state
end

"""
    winning_config_idx(chains, params, active_idx, td_state) -> Vector{Int}

Restrict `active_idx` to the samples whose ACTIVE configuration -- live
planet slots and noise models -- matches the winning (modal) one, `td_state`.

In a trans-dim chain the global max-lp draw is *systematically* the most
flexible model: a period-commensurate GP maximises likelihood by injecting
coherent power at the orbital period, so it dominates max-lp while LOSING the
occupancy vote. Feeding `set_theta_best_lp!` the unconditioned pool therefore
plots the model the occupancy DISFAVOURS — a "the occupancy says ErrorScale but
the fold is an obvious GP" mismatch. Matching the modal active-set first makes
the plotted best-lp draw consistent with the reported winning model.

Exact match on every toggleable noise model (non-toggleable/always-on models
carry no `noise_active_*` column, so impose no constraint). Falls back to the
unfiltered `active_idx` if the matched subset is empty.
"""
function winning_config_idx(chains, params, active_idx, td_state)
    chain_names = Set(names(chains, :parameters))
    n_noise = length(params.config.noise_models)
    keep = trues(length(active_idx))
    matched_any = false
    # The same for the planet SLOTS: keep the draws whose live slots are the
    # winning ones. Otherwise the single max-lp draw decides slot identity, and
    # a label-switched draw (the planet in slot 3 instead of 2) moves the
    # headline fold to a slot the rest of the posterior does not use.
    tdc = _td_cols(chains, params)
    if tdc !== nothing
        matched_any = true
        rows = collect(active_idx)
        for k in eachindex(tdc.planet)
            want = td_state.planet_active[k]
            @. keep &= (tdc.planet[k][rows] == want)
        end
    end
    for nm_idx in 1:n_noise
        col = Symbol("noise_active_$nm_idx")
        col in chain_names || continue          # always-on model → no constraint
        matched_any = true
        want = td_state.noise_active[nm_idx] ? 1.0 : 0.0
        samp = _draws_view(chains, col)[active_idx]
        @. keep &= (samp == want)
    end
    matched_any || return active_idx
    sub = active_idx[keep]
    return isempty(sub) ? active_idx : sub
end

"""
    phase_fold(t, P, t0) -> phases

Phase-fold times around period P with reference epoch t0.
Returns phases in [-0.5, 0.5).
"""
function phase_fold(t::AbstractVector, P::Real, t0::Real)
    ph = mod.((t .- t0) ./ P .+ 0.5, 1.0) .- 0.5
    return ph
end

"""
    compute_rv_model_on_grid(theta, data, t_grid; include_trend=false, gamma_inst=nothing)
        -> model_on_grid

Evaluate the RV model at times `t_grid` using parameters in `theta`.

By default returns the **Keplerian-only** signal (no γ, no trend). For
time-series plots, set `include_trend=true` to add `dvdt*(t-t_ref) +
d2vdt2*(t-t_ref)^2`. If `gamma_inst` is set, also adds the systemic γ
for that instrument index. Activity decorrelation is **not** included
(it depends on per-cadence indicator values, not on time).
"""
function compute_rv_model_on_grid(theta, data, t_grid;
                                     include_trend::Bool=false,
                                     gamma_inst::Union{Nothing,Int}=nothing,
                                     comp::Int=1)
    # `comp` selects the SB2 stellar component the model curve is drawn
    # for: 1 = primary (planet + K_A), 2 = secondary (−K_B binary only).
    # For a normal single-star fit `comp` is irrelevant (all blocks add
    # K·geom for comp==1 and the file's callers leave it at 1).
    parametrization = theta.params.config.parametrization
    t_ref = data.t_ref
    two_pi = 2π

    # Decode planets
    p_idx = planet_indices(theta)
    n_rv = 0
    for k in p_idx
        has_rv(theta.params.config.planet_modes[k]) && (n_rv += 1)
    end

    Ps = Float64[]; Ks = Float64[]; cBs = Float64[]; es = Float64[]
    ws = Float64[]; Tps = Float64[]
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        P = planet_P(theta, k)
        if block isa SB2Block
            K = planet_K_A(theta, k); cB = -planet_K_B(theta, k)
        else
            K = planet_K(theta, k); cB = 0.0
        end
        e, w = planet_e_w(theta, k)
        (e < 0 || e >= 1) && continue
        ta = planet_time_anchor(theta, k)
        Tp = anchor_to_tp(parametrization.time, ta, P, e, w, t_ref,
                          parametrization.t_ref_c)
        push!(Ps, P); push!(Ks, K); push!(cBs, cB); push!(es, e)
        push!(ws, w); push!(Tps, Tp)
    end

    # Evaluate on grid
    model = zeros(length(t_grid))
    for j in eachindex(Ps)
        for (i, t) in enumerate(t_grid)
            M = two_pi * (t - Tps[j]) / Ps[j]
            E = kepler_solve(M, es[j])
            f = true_anomaly(E, es[j])
            geom = cos(f + ws[j]) + es[j] * cos(ws[j])
            model[i] += _comp_rv(geom, comp, Ks[j], cBs[j])
        end
    end

    # the likelihood's trend routine and t_ref (src/parameters.jl)
    include_trend && (model .+= rv_trend(theta, data, t_grid))

    if gamma_inst !== nothing
        g = rv_gamma(theta, gamma_inst)
        for i in eachindex(t_grid)
            model[i] += g
        end
    end

    return model
end

"""
    compute_rv_model_planet(theta, data, t_grid, planet_idx; comp=1) -> model

Evaluate just one planet's Keplerian signal on t_grid, for stellar
component `comp` (1 = primary A, 2 = secondary B). For a normal planet
`comp=2` returns zeros (the circumprimary planet is invisible in the
secondary's lines). For the SB2 binary block `comp=1` gives +K_A and
`comp=2` gives −K_B (anti-phase).
"""
compute_rv_model_planet(theta, data, t_grid, planet_k::Int; comp::Int=1) =
    compute_rv_model_planet!(zeros(length(t_grid)), theta, data, t_grid, planet_k;
                             comp)

# `compute_rv_model_planet` into `model` (length(t_grid)), overwritten: for a
# caller that evaluates many draws on one grid.
function compute_rv_model_planet!(model, theta, data, t_grid, planet_k::Int;
                                  comp::Int=1)
    fill!(model, 0.0)
    el = _rv_planet_elements(theta, data, planet_k)
    el === nothing && return model
    return _add_keplerian!(model, t_grid, el..., comp)
end

# The elements planet `planet_k`'s RV curve is computed from in draw `theta`:
# `(Tp, P, e, ω, K_A, -K_B)`, or `nothing` when it adds no signal (no K, or e
# outside [0, 1)).
function _rv_planet_elements(theta, data, planet_k::Int)
    parametrization = theta.params.config.parametrization
    t_ref = data.t_ref
    block = theta.params.layout.planet_blocks[planet_k]
    has_rv(theta.params.config.planet_modes[planet_k]) || return nothing

    P = planet_P(theta, planet_k)
    KA, cB = block isa SB2Block ?
        (planet_K_A(theta, planet_k), -planet_K_B(theta, planet_k)) :
        (planet_K(theta, planet_k), 0.0)
    e, w = planet_e_w(theta, planet_k)
    (e < 0 || e >= 1) && return nothing

    ta = planet_time_anchor(theta, planet_k)
    Tp = anchor_to_tp(parametrization.time, ta, P, e, w, t_ref,
                      parametrization.t_ref_c)

    return (Tp, P, e, w, KA, cB)
end

# The curve loop of `compute_rv_model_planet`, behind a function barrier. The
# elements come out of an abstractly typed planet block, so inside the loop they
# were boxed: an allocation per grid point, 230 bytes, 14 GB of garbage over a
# 60,000-draw fold band.
function _add_keplerian!(model, t_grid, Tp, P, e, w, KA, cB, comp)
    two_pi = 2π
    for (i, t) in enumerate(t_grid)
        M = two_pi * (t - Tp) / P
        E = kepler_solve(M, e)
        f = true_anomaly(E, e)
        geom = cos(f + w) + e * cos(w)
        model[i] += _comp_rv(geom, comp, KA, cB)
    end
    return model
end

"""
    _planet_Tp(theta, data, planet_k) -> Float64

Epoch of mean anomaly M=0 (periastron for e>0, a consistent reference for
e≈0) for planet `k`, decoded from the model's time-anchor parametrization.
"""
function _planet_Tp(theta, data, planet_k::Int)
    parametrization = theta.params.config.parametrization
    P = planet_P(theta, planet_k)
    e, w = planet_e_w(theta, planet_k)
    ta = planet_time_anchor(theta, planet_k)
    return anchor_to_tp(parametrization.time, ta, P, e, w, data.t_ref,
                        parametrization.t_ref_c)
end

"""
    _planet_Tc(theta, data, planet_k) -> time of inferior conjunction

Inferior conjunction decoded from the model's time-anchor parametrization.
The reference draw's conjunction defines phase zero of an RV fold; shape
bands register periastron, without aligning each draw's conjunction.
"""
function _planet_Tc(theta, data, planet_k::Int)
    pc = theta.params.config.parametrization
    P = planet_P(theta, planet_k)
    e, w = planet_e_w(theta, planet_k)
    return anchor_to_tc(pc.time, planet_time_anchor(theta, planet_k), P, e, w,
                        data.t_ref, pc.t_ref_c)
end

"""
    _rv_fold_phase_grid(theta, planet) -> phases

Conjunction-centred RV phase grid for the plotted reference orbit. Retain the
1000 uniform phases and, for `e >= 0.1`, add a grid uniform in true anomaly
(0.25 degree steps), mapped through Kepler's equation. This resolves the rapid
periastron passage without increasing the grid beyond 2441 points. The curve
and posterior bands must use the same returned grid. Low-e folds keep their
original grid exactly.
"""
function _rv_fold_phase_grid(theta, planet::Int)
    ph = collect(range(-0.5, 0.5; length=1000))
    e, w = planet_e_w(theta, planet)
    (isfinite(e) && 0.1 <= e < 1 && isfinite(w)) || return ph

    # The mean anomaly of conjunction fixes phase zero, independently of the
    # time-anchor parametrization, period and choice of reference cycle.
    Mc = -2π * tc_to_tp(0.0, 1.0, e, w)
    sm, sp = sqrt(1 - e), sqrt(1 + e)
    for f in range(-π, π; length=1441)
        E = 2 * atan(sm * sin(f / 2), sp * cos(f / 2))
        M = E - e * sin(E)
        phase = (M - Mc) / (2π)
        # Subtract whole cycles without rounding tiny periastron phases away
        # by first adding and then subtracting 0.5.
        push!(ph, phase - floor(phase + 0.5))
    end
    return unique!(sort!(ph))
end

# Exposure of each cadence in `mask` (days), for models at the data; 0 when the
# data carry no exposures.
_cadence_exposures(data, mask) =
    isempty(data.exposure_times) ? 0.0 : data.exposure_times[mask]

# One exposure for a fine-grid curve over an instrument's cadences: their
# median finite exposure, 0 when there is none.
function _instrument_exposure(data, mask)
    isempty(data.exposure_times) && return 0.0
    e = filter(x -> isfinite(x) && x > 0, data.exposure_times[mask])
    return isempty(e) ? 0.0 : median(e)
end

"""
    compute_transit_model_on_grid(theta, data, t_grid, ins_idx; planet=nothing,
                                  exposure=0.0, trend=true) -> model

Evaluate the transit photometric model `f(t)` on `t_grid` for instrument
`ins_idx`. Returns the multi-planet product of (offset + Π transit_flux).

If `planet=k` is given, evaluate only planet `k`'s transit (no offset
contribution from other planets); useful for phase-folded plots that
isolate one planet.

`exposure` (days; one value, or one per grid point) integrates each transit
over the exposure as the likelihood does: the same sub-samples, from
`_phot_n_super_point`, averaged per planet. Pass the cadences'
`data.exposure_times` for residuals, and the instrument's exposure for a
fine-grid curve drawn over binned long-cadence data. At the default 0 the
model is instantaneous.

`trend=false` leaves out the instrument's baseline trend (`phot_trend_order`),
keeping 1 + offset: a phase fold evaluates the model at the reference epoch,
where a trend fitted to the instrument's own cadences does not apply.

Returns `1.0 + offset + (transit dips)` per cadence — exactly what the
photometric likelihood compares against `data.flux`.
"""
function compute_transit_model_on_grid(theta, data, t_grid, ins_idx::Int;
                                          planet::Union{Nothing, Int}=nothing,
                                          exposure::Union{Real, AbstractVector{<:Real}}=0.0,
                                          trend::Bool=true)
    parametrization = theta.params.config.parametrization
    t_ref = data.t_ref
    two_pi = 2π

    # Decode all transit-active planets (or just one if `planet` given)
    p_idx_list = planet_indices(theta)
    if planet !== nothing
        p_idx_list = [planet]
    end
    n_transit = 0
    for k in p_idx_list
        block = theta.params.layout.planet_blocks[k]
        has_geometry(block) || continue
        n_transit += 1
    end

    n_grid = length(t_grid)
    model = ones(n_grid)

    # Per-instrument offset / LD
    layout = theta.params.layout
    systemic = layout.systemic
    offset = pm_offset(theta, ins_idx)
    q1 = theta.values[systemic.ld_q1[ins_idx]]
    q2 = theta.values[systemic.ld_q2[ins_idx]]
    u1, u2 = kipping_q_to_u(q1, q2)

    # Baseline continuum (offset + any trend) and third-light dilution — match the
    # likelihood so a trend/diluted fit plots a consistent model.
    dil = pm_dilution(theta, ins_idx)
    trend = trend ? Float64[theta.values[s] for s in systemic.pm_trend[ins_idx]] : Float64[]
    tn_ref, tn_ih = _phot_trend_norm(theta, data)
    tr_i, ih_i = tn_ref[ins_idx], tn_ih[ins_idx]

    if n_transit == 0
        for i in 1:n_grid
            model[i] = _phot_continuum(Float64(t_grid[i]), tr_i, ih_i, offset, trend)
        end
        return model
    end

    Ps   = Vector{Float64}(undef, n_transit)
    es   = Vector{Float64}(undef, n_transit)
    ws   = Vector{Float64}(undef, n_transit)
    Tps  = Vector{Float64}(undef, n_transit)
    rrs  = Vector{Float64}(undef, n_transit)
    bs   = Vector{Float64}(undef, n_transit)
    a_Rs = Vector{Float64}(undef, n_transit)
    transits = Vector{Bool}(undef, n_transit)

    j = 0
    for k in p_idx_list
        block = theta.params.layout.planet_blocks[k]
        has_geometry(block) || continue
        j += 1
        Ps[j] = planet_P(theta, k)
        e, w = planet_e_w(theta, k)
        if e < 0 || e >= 1
            return fill(NaN, n_grid)
        end
        es[j] = e
        ws[j] = w

        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)

        b_raw, rr_raw = planet_b_rr(theta, k)
        if parametrization.geom === :r1r2
            rrs[j] = b_raw * (1 + rr_raw) / 2
            bs[j]  = b_raw * (1 - rr_raw) / 2
        else
            bs[j]  = b_raw
            rrs[j] = rr_raw
        end

        a_Rs[j] = planet_a_Rs(theta, k, Ps[j])   # M_star + M_p; see `planet_geometry`
        isnan(a_Rs[j]) && return fill(NaN, n_grid)

        transits[j] = bs[j] < 1 + rrs[j]
    end

    exposure isa AbstractVector && length(exposure) != n_grid &&
        throw(ArgumentError("exposure has $(length(exposure)) values for $n_grid grid points"))
    @inbounds for i in 1:n_grid
        t = t_grid[i]
        texp = Float64(exposure isa AbstractVector ? exposure[i] : exposure)
        ns = texp > 0 ? _phot_n_super_point(texp) : 1
        tprod = 1.0
        for jj in 1:n_transit
            transits[jj] || continue
            fsum = 0.0
            for s in 1:ns
                ts = ns > 1 ? t + ((2s - ns - 1) / (2 * ns)) * texp : Float64(t)
                z, sw = _sky_separation_signed(ts, Ps[jj], es[jj], ws[jj], Tps[jj],
                                               bs[jj], a_Rs[jj])
                # Behind the star (sin(ω+f) <= 0) it is an occultation: no dip,
                # as in the likelihood. z alone is as small there as at transit.
                fsum += sw > 0 ? transit_flux(z, rrs[jj], u1, u2) : 1.0
            end
            tprod *= fsum / ns
        end
        cont = _phot_continuum(Float64(t), tr_i, ih_i, offset, trend)
        model[i] = cont * ((1.0 - dil) * tprod + dil)
    end
    return model
end

# Number of FLAT draws in a Chains object: every plotting consumer
# flattens columns with vec(Array(...)), which is step-major over
# (n_steps × n_chains). Index pools MUST live in this flat space —
# `1:size(chains, 1)` only spans the FIRST WALKER of an in-memory
# multi-walker chain (measured: an HD 18599 AGP fold rendered a stuck
# walker-1 theta with γ ≈ 0 because the bf-cutoff pool, thresholded by
# the GLOBAL lp max but scanned over walker 1 only, came back empty).
_n_flat_draws(chains) = size(chains, 1) * size(chains, 3)

"""
    _top_lp_draw_pool(chains; bf_cutoff=10.0) -> Vector{Int}

EMPEROR best-fit cluster filter: keep samples whose log-posterior is
within `ln(bf_cutoff)` of the maximum — the convention is the FLAT
cut, NOT a percentile and NOT dimension-scaled. An earlier version
multiplied the cut by d/2 ("typical-set correction"); on a
30-parameter chain that turned the cut of 2.3 in ln p into 34.5 in ln p and let
the high-e tail of the posterior pollute every band and fold the
filter exists to protect (the d/2 reasoning is exactly backwards: the
filter's PURPOSE is to exclude the typical set and show the best-fit
cluster). Falls back to all indices if `:lp` isn't in the chain or the
cluster is empty.
"""
function _top_lp_draw_pool(chains; bf_cutoff::Real=10.0)
    n_flat = _n_flat_draws(chains)
    chain_names = Set(names(chains, :parameters))
    (:lp in chain_names) || return collect(1:n_flat)
    lp = _draws_view(chains, :lp)          # read in place: no copy of the column
    lp_max = -Inf
    any_finite = false
    for v in lp
        isfinite(v) || continue
        any_finite = true
        v > lp_max && (lp_max = v)
    end
    any_finite || return collect(1:n_flat)
    threshold = lp_max - log(bf_cutoff)
    pool = findall(v -> isfinite(v) && v >= threshold, lp)
    return isempty(pool) ? collect(1:n_flat) : pool
end

"""
    _credible_region_pool(chains, params, planet; credmass=0.95) -> Vector{Int}

Draw pool for a planet's predictive band = the JOINT credible region of that
planet's parameters, NOT an lp cutoff. Acts on ALL of planet `k`'s sampled
parameters present in the chain — `P, K, sesinw, secosw` (RV) AND `b, rr, …`
(transit/PM) — so it is the single default mechanism for RV, PM and RVPM folds.
Keeps the central `credmass` fraction of draws by robust squared distance:

    d²(draw) = Σ_param ((x − median) / (1.4826·MAD))²,   keep draws with d² ≤ q_credmass

- Linear params (P, K, sesinw, secosw, b, rr, a constrained Tc, …) enter directly.
  Because `e = sesinw² + secosw²`, the (sesinw, secosw) terms penalise high
  eccentricity, so the prior-driven e→1 tail (sharp periastron spikes that,
  pointwise-percentiled, wash the median flat and fray the band) is excluded
  WITHOUT an lp threshold or an eccentricity prior.
- The orbital-phase anchor (`Mo`, or `Tp` under that parametrisation) WRAPS, so
  it enters as (cos, sin) — a genuinely unconstrained phase then contributes a
  near-constant (no spurious gating), while a constrained one discriminates.

Falls back to all draws if no planet-`k` params are in the chain. Fixed
(zero-spread) params are skipped.
"""
function _credible_region_pool(chains, params, planet::Int; credmass::Real=0.95)
    n_flat = _n_flat_draws(chains)
    allnames = String.(names(chains, :parameters))
    Psym = Symbol("P_k$(planet)")
    Pv = Psym in Symbol.(allnames) ? _draws_view(chains, Psym) : nothing
    timekind = params.config.parametrization.time
    anchor = timekind in (:Mo, :phic, :Tp) ? String(timekind) : ""  # wrapping anchors

    # Two chain-length scratch vectors, reused for every parameter: the medians
    # need a copy to partially sort, and the anchor's cos/sin a place to live.
    # Each step used to allocate its own (the column, |c - m|, the z², cos, sin,
    # the copy `quantile` sorts): about seven 46 MB vectors per parameter on a
    # 5.8M-draw chain, the same values in the same order.
    scratch = Vector{Float64}(undef, n_flat)
    trig    = Vector{Float64}(undef, n_flat)
    # dist2 += ((c - median) / (1.4826 MAD))², unless c does not vary.
    function _add_zsq!(dist2, c)
        m = median!(copyto!(scratch, c))
        scratch .= abs.(c .- m)
        s = 1.4826 * median!(scratch)
        s > 0 || return false
        @. dist2 += ((c - m) / s)^2
        return true
    end

    dist2 = zeros(Float64, n_flat)
    used = 0
    for nm in allnames
        mch = match(r"^(.*)_k(\d+)$", nm)
        mch === nothing && continue
        parse(Int, mch.captures[2]) == planet || continue
        base = mch.captures[1]
        c = _draws_view(chains, Symbol(nm))
        length(c) == n_flat || continue
        if base == anchor                     # wrapping phase anchor → (cos, sin)
            # Mo, phic: radians; Tp: a time, turned into a phase by its draw's P
            for f in (cos, sin)
                _phase_trig!(trig, f, c, base == "Tp" ? Pv : nothing)
                _add_zsq!(dist2, trig)
            end
            used += 1
        else                                   # linear param
            _add_zsq!(dist2, c) || continue
            used += 1
        end
    end
    used == 0 && return collect(1:n_flat)
    thr = quantile!(copyto!(scratch, dist2), clamp(Float64(credmass), 0.01, 1.0))
    pool = findall(<=(thr), dist2)
    return isempty(pool) ? collect(1:n_flat) : pool
end

"""
    _fold_band_pool(chains, params, planet; credmass = 0.85) -> (pool, td_state)

The posterior draws behind the bands of every RV phase fold of `planet`
(`plot_rv_phasefold`). For a trans-dimensional chain:
the draws of the winning model and noise configuration (`winning_config_idx`);
otherwise every draw. Then the joint credible region of this planet's orbit
(`_credible_region_pool`); if that leaves nothing, the winners. `pool` is empty
only when no draw has the modal planet count. `td_state` is `nothing` for a
fixed-dimension chain.
"""
function _fold_band_pool(chains, params, planet::Int; credmass::Real = 0.85)
    td_state = nothing
    if :n_planets in Set(names(chains, :parameters))
        np_all = _draws(chains, :n_planets)
        modal_np = _mode_int_local(np_all)
        active = findall(np_all .== modal_np)
        isempty(active) && return Int[], nothing
        td_state = winning_td_state(chains, params, active, modal_np)
        active = winning_config_idx(chains, params, active, td_state)
    else
        active = collect(1:_n_flat_draws(chains))
    end
    cut = _sorted_intersect(active, _credible_region_pool(chains, params, planet; credmass = credmass))
    return (isempty(cut) ? active : cut), td_state
end

"""
    _fold_reference(chains, params, planet; credmass = 0.85) -> (theta, pool) or nothing

The pool behind a fold and its median-parameter phase/period coordinates.
These coordinates only define the axes. Curves, corrections and residuals
are pointwise summaries of the pool's actual draws, never this theta's model.
`nothing` when no draw has the modal planet count.
"""
function _fold_reference(chains, params, planet::Int; credmass::Real = 0.85)
    pool, td_state = _fold_band_pool(chains, params, planet; credmass = credmass)
    isempty(pool) && return nothing
    theta = _theta_median(chains, params; active_idx = pool)
    return theta, pool
end

"""
    _fold_epoch(theta, data, planet) -> t0

The epoch of phase 0 of every RV fold of `planet` on the orbit of `theta`: the
inferior conjunction nearest the error-weighted mean epoch of the RV data.
The line is evaluated in the cycle centred on this reference epoch. Shape
bands register periastron in that cycle (`_fold_band`).
"""
function _fold_epoch(theta, data, planet::Int)
    P = planet_P(theta, planet)
    t0 = _planet_Tc(theta, data, planet)
    wt = [isfinite(s) && s > 0 ? 1 / s^2 : 0.0 for s in data.rv_err]
    (sum(wt) > 0 && isfinite(P) && P > 0) || return Float64(t0)
    tm = sum(wt .* data.t_rv) / sum(wt)
    return Float64(t0 + round((tm - t0) / P) * P)
end

# A valley between two period modes splits them when its density is under this
# fraction of the lower of the two peaks (`_fold_period_mode`).
const _FOLD_MODE_VALLEY = 0.1

# Shared KDE valley partition for period folds and physical sky-orbit modes.
# Inputs are finite coordinates in the chart being compared (log P, i, or a
# contiguous circular Omega chart). Preserve the fold's bandwidth and threshold.
function _posterior_mode_partition(x::AbstractVector{<:Real})
    single = (; edges=[-Inf,Inf], labels=ones(Int,length(x)))
    length(x) < 50 && return single
    lo, hi = quantile(x, (0.001, 0.999))
    hi > lo || return single
    σ = std(x); iqr = quantile(x, 0.75) - quantile(x, 0.25)
    h = 0.9 * min(σ, iqr > 0 ? iqr / 1.34 : σ) * length(x)^(-1 / 5)
    h > 0 || return single
    ng = 512
    g = collect(range(lo - 3h, hi + 3h; length = ng))
    dg = g[2] - g[1]
    counts = zeros(ng)
    for v in x
        counts[clamp(round(Int, (v - g[1]) / dg) + 1, 1, ng)] += 1
    end
    w = max(1, ceil(Int, 4h / dg))
    ker = [exp(-0.5 * (j * dg / h)^2) for j in -w:w]
    dens = [sum(counts[k + j] * ker[j + w + 1] for j in -w:w if 1 <= k + j <= ng) for k in 1:ng]
    # peaks, and the deepest valley between consecutive ones
    pk = [k for k in 2:ng-1 if dens[k] > dens[k-1] && dens[k] >= dens[k+1] && dens[k] > 0]
    length(pk) < 2 && return single
    cuts = Float64[]
    last = pk[1]
    for k in pk[2:end]
        v = last + argmin(view(dens, last:k)) - 1
        if dens[v] < _FOLD_MODE_VALLEY * min(dens[last], dens[k])
            push!(cuts, g[v]); last = k
        elseif dens[k] > dens[last]
            last = k
        end
    end
    isempty(cuts) && return single
    edges = vcat(-Inf, cuts, Inf)
    return (; edges, labels=searchsortedlast.(Ref(edges),x))
end

"""
    _period_mode_mask(P, P_ref) -> (mask, info)

Which of the periods `P` (one per posterior draw) are in the mode of `P_ref`
(the line's period), and what was left out. The period posterior is a Gaussian
kernel density in log P (Silverman bandwidth, 512 points); two peaks are
separate modes when the density between them falls under `_FOLD_MODE_VALLEY` of
the lower peak. A unimodal posterior, or fewer than 50 finite periods, keeps
every draw.

`info` (for the run log and `summary.json`'s `fold_band_mode`): `multimodal`,
`n_modes`, `fraction_used`, `P_range_used` and, per other mode, its `P_range`
and `fraction`; the ranges are the 2.5-97.5% of the mode's draws.
"""
function _period_mode_mask(P::AbstractVector{<:Real}, P_ref::Real)
    n = length(P)
    uni = (; mask = trues(n),
           info = Dict{String, Any}("multimodal" => false, "n_modes" => 1, "fraction_used" => 1.0))
    ok = [isfinite(p) && p > 0 for p in P]
    count(ok) < 50 && return uni
    x = log.(Float64[P[i] for i in 1:n if ok[i]])
    partition = _posterior_mode_partition(x)
    edges, lab = partition.edges, partition.labels
    length(edges) == 2 && return uni
    which(v) = searchsortedlast(edges, v)
    m_ref = which(log(P_ref))
    any(==(m_ref), lab) || return uni
    rng(v) = isempty(v) ? [NaN, NaN] : exp.(collect(quantile(v, (0.025, 0.975))))
    others = [Dict{String, Any}("P_range" => rng(x[lab .== m]),
                                "fraction" => count(==(m), lab) / length(x))
              for m in 1:length(edges)-1 if m != m_ref && any(==(m), lab)]
    mask = falses(n)
    mask[findall(ok)[lab .== m_ref]] .= true
    info = Dict{String, Any}("multimodal" => true, "n_modes" => length(others) + 1,
                             "fraction_used" => count(mask) / length(x),
                             "P_range_used" => rng(x[lab .== m_ref]), "other_modes" => others)
    return (; mask, info)
end

"""
    _fold_period_mode(chains, params, planet, idx, P_ref) -> (; idx, info)

The draws `idx` in the period mode of `P_ref` (`_period_mode_mask`), each
draw's period taken from its own orbit (`planet_P`), so a fit that samples the
period through other parameters (a, M_sec) is treated as one that samples it.
"""
function _fold_period_mode(chains, params, planet::Int, idx::AbstractVector{<:Integer}, P_ref::Real)
    tdc  = _td_cols(chains, params)
    cols = _chain_cols(chains, params)
    pname = Symbol("P_k$planet")
    P = if pname in Set(names(chains, :parameters))
        _draws_view(chains, pname)[idx]
    else
        [Float64(planet_P(_theta_from_chain_row(chains, params, i; tdc, cols), planet)) for i in idx]
    end
    pm = _period_mode_mask(P, P_ref)
    return (; idx = collect(Int, idx)[pm.mask], info = pm.info)
end

# Distinct shape draws; native adaptive samples and chunked quantiles bound
# memory independently of the display-grid size.
const RV_FOLD_N_DRAWS = 20_000

# `n` distinct draws of `pool` (all of it, in order, when it holds ≤ `n`).
_fold_draws(pool, n::Int, rng = Random.default_rng()) =
    length(pool) <= n ? collect(pool) : pool[sort!(randperm(rng, length(pool))[1:n])]

# Periastron nearest a reference cycle, independent of the sampled time anchor.
function _fold_periastron(theta, data, planet, centre)
    P = planet_P(theta, planet)
    tp = _planet_Tp(theta, data, planet)
    # Choose the later event at a half-cycle tie, consistently under the
    # roundoff incurred when recovering t0 from a cropped JD phase grid.
    tol = 16eps(max(abs(centre/P),abs(tp/P),1.0))
    return tp + floor((centre - tp)/P + 0.5 + tol) * P
end

# A fixed number of adaptive samples per draw: 721 in |f| <= pi/2 even as e -> 1.
# Interpolation is in mean-anomaly phase, so each draw keeps its own period.
function _fold_rv_samples(el::NTuple{6, Float64})
    _, _, e, w, KA, cB = el
    phase = Vector{Float64}(undef, 1441)
    rv = similar(phase)
    for (j, f) in enumerate(range(-π, π; length=1441))
        E = 2atan(sqrt(1-e)*sin(f/2), sqrt(1+e)*cos(f/2))
        phase[j] = (E-e*sin(E))/(2π)
        rv[j] = _comp_rv(cos(f+w)+e*cos(w), 1, KA, cB)
    end
    phase[1], phase[end] = -0.5, 0.5
    return (; phase, rv)
end

@inline function _fold_interpolate(samples, phase)
    p = phase - floor(phase + 0.5)
    j = clamp(searchsortedlast(samples.phase, p), 1, length(samples.phase)-1)
    a = (p-samples.phase[j])/(samples.phase[j+1]-samples.phase[j])
    return (1-a)*samples.rv[j] + a*samples.rv[j+1]
end

# A logarithmic time mesh resolves all scales between the narrowest core and
# the wings. Sampling every draw adaptively remains independent of this cap.
function _fold_refined_grid(ph, P, tp_phase, elements)
    isempty(elements) && return collect(ph)
    all(el -> el[3] < 0.1, elements) && return collect(ph)
    scale = minimum(el[2]/P * sqrt((1-el[3])^3/(1+el[3]))/(2π) for el in elements)
    lo, hi = extrema(ph)
    extent = max(0.5, abs(lo-tp_phase), abs(hi-tp_phase))
    x = asinh(extent/max(scale, eps(Float64)))
    n = clamp(ceil(Int, x/0.01), 1, 4096)
    # Wrap the refinement too: a periastron on the phase seam has two sides.
    extra = [p-floor(p+0.5) for p in
             (tp_phase + scale*sinh(u) for u in range(-x,x; length=2n+1))]
    # Shorter periods can place a second passage inside the reference cycle.
    # Refine the entire span of those passages at the narrowest core scale,
    # with logarithmic wings. Native draw sampling is independent of this cap.
    events = Float64[]
    for el in elements
        ratio = el[2]/P
        first_cycle = ceil(Int,(lo-tp_phase)/ratio)
        last_cycle = floor(Int,(hi-tp_phase)/ratio)
        first_cycle > last_cycle && continue
        # Only extrema are needed for the span; never enumerate short periods.
        for k in (first_cycle,last_cycle)
            k == 0 && continue
            p = tp_phase + k*ratio
            abs(abs(p-tp_phase)-1) < 1e-12 && continue # already wrapped above
            push!(events,p)
        end
    end
    if !isempty(events)
        a,b = extrema(events)
        # At most 8193 further points, shared across the span and its wings.
        width = b-a
        inner = min(4097, max(1, ceil(Int,width/max(0.02scale,eps(Float64)))+1))
        append!(extra, range(a,b; length=inner))
        nw = min(2048, max(1,ceil(Int,x/0.01)))
        for u in range(0,x; length=nw)
            push!(extra,a-scale*sinh(u),b+scale*sinh(u))
        end
    end
    return unique!(sort!(vcat(ph, filter(p -> lo <= p <= hi, extra))))
end

function _fold_ci_reference(chains, params, pool, reference)
    reference === nothing || return reference
    return _theta_median(chains, params; active_idx = pool)
end

function _fold_registered_rv_band(elements, t, tp_ref; registered=true,
                                  grid_chunk=_BAND_GRID_CHUNK)
    isempty(elements) && return _nan_bands(length(t))
    samples = _fold_rv_samples.(elements)
    n, ng = length(elements), length(t)
    chunk = clamp(grid_chunk, 1, ng)
    models = Matrix{Float64}(undef, n, chunk)
    q = [Vector{Float64}(undef, ng) for _ in _BAND_PROBS]
    for lo in 1:chunk:ng
        r = lo:min(lo+chunk-1, ng)
        for i in 1:n, (j,k) in enumerate(r)
            origin = registered ? tp_ref : elements[i][1]
            models[i,j] = _fold_interpolate(samples[i], (t[k]-origin)/elements[i][2])
        end
        _band_quantiles!(q, models, n, length(r), lo-1)
    end
    return _band_nt(q)
end

# Largest half-width, in phase, of the box the fold's line and band are
# smoothed with (applied twice: a triangle of twice this half-width).
const FOLD_SMOOTH_HALFWIDTH = 0.003
# The box is at most this fraction of the line draw's periastron passage (the
# phase from E = -90 deg to +90 deg), so a sharp, well-constrained periastron
# is not blurred.
const FOLD_SMOOTH_PASSAGE_FRACTION = 0.25

"""
    _fold_smooth_halfwidth(e) -> h

The smoothing half-width for a fold whose line draw has eccentricity `e`:
`FOLD_SMOOTH_HALFWIDTH`, or a quarter of the periastron passage
`(E90 - e sin E90) / pi` when that is narrower.
"""
function _fold_smooth_halfwidth(e::Real)
    ee = clamp(Float64(e), 0.0, 1 - 1e-9)
    E90 = 2atan(sqrt(1 - ee), sqrt(1 + ee))
    passage = (E90 - ee * sin(E90)) / pi
    return min(FOLD_SMOOTH_HALFWIDTH, FOLD_SMOOTH_PASSAGE_FRACTION * passage)
end

"""
    _fold_smooth_band(band, ph; halfwidth = FOLD_SMOOTH_HALFWIDTH, base = nothing) -> band

The fold band with every level averaged twice over `ph ± halfwidth` (a
triangle window; trapezoids on the phase grid), each edge then kept outside
the level inside it. The same window for every level, so the band does not
bulge where it swings with the line.

`base` is the line draw's own Keplerian, one exact curve. What the window
takes off its periastron, `c = base - smoothed base`, is given back to each
level where the posterior is narrow: all of it where the smoothed 1-sigma
width is under `max|c|`, none where it is over `3 max|c|`, the same share for
every level. One draw is then left as it is and a well-constrained sharp
periastron stays sharp; where the draws disagree (the teeth come from there)
the levels are only averaged, and do not take on one draw's curvature.

The quantiles are of a finite chain, and near an unobserved periastron its
tails are the high-e draws, whose walkers move least: in HD 205577 the 1033
draws past the 3-sigma edge at one phase were 65 distinct solutions, and the
median there is set by a few hundred. Each swings through periastron, so the
edges and the line follow a few dozen orbits by turns; drawing more of the
same chain does not change it (20 000 to 400 000 draws gave the same teeth).
"""
function _fold_smooth_band(band, ph; halfwidth::Real = FOLD_SMOOTH_HALFWIDTH,
                           base::Union{Nothing,AbstractVector} = nothing)
    x = collect(Float64, ph)
    (length(x) < 3 || !issorted(x) || !(halfwidth > 0)) && return band
    w(y) = _phase_window_mean(x, _phase_window_mean(x, y, halfwidth), halfwidth)
    if base === nothing
        sm = w
    else
        b0 = collect(Float64, base)
        bs = w(b0)
        c = b0 .- bs
        cmax = maximum(abs, c) + eps(maximum(abs, b0) + 1.0)
        g = @. clamp(1.5 - $w(band.hi1 .- band.lo1) / (2 * cmax), 0.0, 1.0)
        sm = y -> w(y) .+ g .* c
    end
    median = sm(band.median)
    lo1 = min.(sm(band.lo1), median); hi1 = max.(sm(band.hi1), median)
    lo2 = min.(sm(band.lo2), lo1);    hi2 = max.(sm(band.hi2), hi1)
    lo3 = min.(sm(band.lo3), lo2);    hi3 = max.(sm(band.hi3), hi2)
    return merge(band, (; median, lo1, hi1, lo2, hi2, lo3, hi3))
end

# Linear interpolation of `y` on sorted `x` at `u`, held at the end values
# outside the grid.
function _interp_clamped(x::AbstractVector, y::AbstractVector, u::AbstractVector)
    n = length(x)
    n == 0 && return zeros(length(u))
    n == 1 && return fill(Float64(y[1]), length(u))
    map(u) do v
        v <= x[1] && return Float64(y[1])
        v >= x[n] && return Float64(y[n])
        j = searchsortedlast(x, v)
        a = (v - x[j]) / (x[j+1] - x[j])
        (1 - a) * y[j] + a * y[j+1]
    end
end

# The mean of `y` over [x_k - h, x_k + h] at each x_k (trapezoids, x sorted;
# the window is cut at the grid's ends). Non-finite values pass through.
function _phase_window_mean(x::Vector{Float64}, y::AbstractVector, h::Real)
    all(isfinite, y) || return collect(Float64, y)
    n = length(x)
    C = zeros(n)                       # running integral of y
    for j in 2:n
        C[j] = C[j-1] + 0.5 * (y[j] + y[j-1]) * (x[j] - x[j-1])
    end
    yint(u) = (j = clamp(searchsortedlast(x, u), 1, n - 1);
               a = x[j+1] > x[j] ? (u - x[j]) / (x[j+1] - x[j]) : 0.0;
               yu = (1 - a) * y[j] + a * y[j+1];
               C[j] + 0.5 * (y[j] + yu) * (u - x[j]))
    out = similar(x)
    for k in 1:n
        a, b = max(x[k] - h, x[1]), min(x[k] + h, x[n])
        out[k] = b > a ? (yint(b) - yint(a)) / (b - a) : Float64(y[k])
    end
    return out
end

"""
    _fold_band(chains, params, data, theta, planet, pool, ph; n_draws, refine=false,
               subtract_gp=false, line_draw=nothing)
      -> (; t0, P, t, ph, band, line, line_data, folded, residuals, draw_idx, line_draw, mode)

The RV fold in the frame of one draw, `line_draw` (the sky orbit's medoid draw
when the planet has one, see `_fold_line_draw`): its period `P` and
conjunction `t0` near the data, so phase `ph` is the physical epoch
`t0 + ph P`. The band is the retained draws (the dominant period mode, thinned
to `n_draws`) at those epochs, in that draw's offset frame: its Keplerian plus
each draw's full model minus its own, for the instrument carrying most of the
RV weight. Where the data are, the draws agree with them and the band is
narrow; offsets that trade against the orbit and loose periods do not widen it.

The line is the band's pointwise median, and line and band are smoothed over
a short phase window (`_fold_smooth_band`). `residuals` are the data minus the
draws' median full model; a point (`folded`) is the line at its epoch
(`line_data`) plus its residual, so it sits off the line by exactly that
residual.
"""
function _fold_band(chains, params, data, theta, planet::Int, pool, ph::AbstractVector;
                    n_draws::Int, refine::Bool=false, subtract_gp::Bool=false,
                    line_draw::Union{Nothing,Integer}=nothing)
    pool = _given_band_pool(chains, params, planet, pool)
    # Detect modes on the whole pool: thinning below 50 draws must not
    # disable the mode split or introduce repeated passages of another mode.
    pm = _fold_period_mode(chains, params, planet, pool, Float64(planet_P(theta, planet)))
    draw_idx = _fold_draws(pm.idx, n_draws, MersenneTwister(1))
    ds = _rv_posterior_data(chains, params, data, draw_idx, planet; subtract_gp)
    draw_idx = ds.draw_idx
    tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
    line_draw === nothing &&
        (line_draw = _fold_line_draw(chains, params, data, planet, ds; subtract_gp))
    lt = _theta_from_chain_row(chains, params, line_draw; tdc, cols)
    P = Float64(planet_P(lt, planet))
    t0 = _fold_epoch(lt, data, planet)
    el_line = _rv_planet_elements(lt, data, planet)
    elements = [_rv_planet_elements(_theta_from_chain_row(chains, params, i; tdc, cols), data, planet)
                for i in draw_idx]
    tp_line = _fold_periastron(lt, data, planet, t0)
    # The grid resolves the line draw's own periastron.
    refine && (ph = unique!(sort!(vcat(collect(Float64, ph), _rv_fold_phase_grid(lt, planet)))))
    ph = refine ? _fold_refined_grid(ph, P, (tp_line - t0) / P,
                                     vcat(filter(!isnothing, elements), [el_line])) : ph
    t = t0 .+ ph .* P
    ref = _fold_reference_instrument(data)
    # The band's epochs and, after them, each observation's epoch in the line's
    # cycle: the line at the data is the same median as the drawn line.
    t_data = t0 .+ phase_fold(data.t_rv, P, t0) .* P
    tt = vcat(t, t_data)
    kep = compute_rv_model_planet(lt, data, tt, planet)
    base = compute_rv_model_on_grid(lt, data, tt; include_trend = true, gamma_inst = ref)
    rows = Vector{Vector{Float64}}()
    for i in draw_idx
        th = _theta_from_chain_row(chains, params, i; tdc, cols)
        m = _posterior_value(th) do d
            (; m = compute_rv_model_on_grid(d, data, tt; include_trend = true, gamma_inst = ref))
        end
        m === nothing || push!(rows, kep .+ m.m .- base)
    end
    q = isempty(rows) ? _nan_bands(length(tt)) :
        _band_quantiles(reduce(vcat, permutedims.(rows)), length(rows))
    n = length(t)
    raw = map(v -> v[1:n], q)
    band = _fold_smooth_band(raw, ph; halfwidth = _fold_smooth_halfwidth(planet_e_w(lt, planet)[1]),
                             base = kep[1:n])
    # The line is the band's smoothed pointwise median; residuals are the data
    # minus the draws' median full model, so a point (line at its epoch +
    # residual) sits off the line by exactly its residual. The line at the data
    # is the median there plus the smoothing's change at that phase.
    ph_data = phase_fold(data.t_rv, P, t0)
    dline = band.median .- raw.median
    line_data = q.median[n+1:end] .+ _interp_clamped(ph, dline, ph_data)
    residuals = ds.bands.residuals.median
    return (; t0, P, t, ph, band, line = band.median, line_data, draw_idx, line_draw,
              folded = line_data .+ residuals, residuals, mode = pm.info)
end

# The full RV model of one draw at the data (its GP mean added when the plot
# subtracts it), as `_rv_posterior_data` computes it.
function _rv_full_model(theta, data; subtract_gp::Bool=false)
    full = rv_predictions(theta, data)[1]
    subtract_gp && (full = full .+ _rv_gp_at(theta, data, full, data.t_rv))
    return full
end

# The RV instrument with the largest summed weight 1/σ²: the band is drawn in
# its offset frame.
function _fold_reference_instrument(data)
    n = maximum(data.rv_inst)
    w = zeros(n)
    for (i, s) in zip(data.rv_inst, data.rv_err)
        isfinite(s) && s > 0 && (w[i] += 1 / s^2)
    end
    return argmax(w)
end

"""
    _fold_line_draw(chains, params, data, planet, ds; subtract_gp=false) -> Int

The draw an RV fold is drawn from: the sky orbit's medoid draw when the planet
has a sky orbit (`_astrometry_model_scene`), so the fold and the sky panel are
one solution; otherwise the draw among `ds.draw_idx` whose full model at the
observations is closest, error-weighted, to the posterior median model there.
"""
function _fold_line_draw(chains, params, data, planet, ds; subtract_gp::Bool=false)
    if _has_astrom_orbit(params, planet)
        S = try
            _astrometry_model_scene(chains, params, data, planet)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        S === nothing || return S.sky_draw_idx
    end
    med = data.rv .- ds.bands.residuals.median
    w = [isfinite(s) && s > 0 ? 1 / s^2 : 0.0 for s in data.rv_err]
    tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
    best, score = first(ds.draw_idx), Inf
    for i in ds.draw_idx
        m = _rv_full_model(_theta_from_chain_row(chains, params, i; tdc, cols), data; subtract_gp)
        d = sum(w .* abs2.(m .- med))
        d < score && ((best, score) = (i, d))
    end
    return best
end

# `f` of the phase anchor `c`, into `out`: `c` itself in radians (Mo, phic), or
# 2π c / P for a time anchor (Tp, `P` given).
function _phase_trig!(out, f, c, P)
    if P === nothing
        @inbounds for i in eachindex(out); out[i] = f(c[i]); end
    else
        @inbounds for i in eachindex(out); out[i] = f(2π * (c[i] / P[i])); end
    end
    return out
end

"""
    _band_pool(chains, params, planet, bf_cutoff) -> Vector{Int}

Draws a posterior band samples: the best-fit cluster, and for a
single-planet band only the draws in which that planet EXISTS. On a
trans-dim chain the rest carry the slot parked -- a real orbit the fit is
not using -- and would widen the band with it. A low-occupancy planet that
misses the cluster keeps the draws it is present in rather than none.
"""
function _band_pool(chains, params, planet, bf_cutoff)
    pool = _top_lp_draw_pool(chains; bf_cutoff = bf_cutoff)
    planet === nothing && return pool
    tdc = _td_cols(chains, params)
    tdc === nothing && return pool                # fixed dimension: every planet exists
    present = _planet_present_idx(chains, params, planet; tdc = tdc)
    sub = _sorted_intersect(pool, present)
    return isempty(sub) ? present : sub
end

# Summarize all quantities together, rejecting a failed draw everywhere.
# Each field is a vector on its caller's fixed grid. This keeps corrections,
# residuals and envelopes on exactly the same finite posterior sample.
function _posterior_value(curves, theta)
    row = try
        curves(theta)
    catch err
        (err isa DomainError || err isa OverflowError ||
         err isa LinearAlgebra.PosDefException || err isa LinearAlgebra.SingularException) || rethrow()
        nothing
    end
    row === nothing && return nothing
    return all(v -> all(isfinite,v),values(row)) ? row : nothing
end

function _posterior_summary(curves, chains, params, draw_idx)
    tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
    rows = nothing
    kept = Int[]
    for i in draw_idx
        theta = _theta_from_chain_row(chains, params, i; tdc, cols)
        row = _posterior_value(curves,theta)
        row === nothing && continue
        rows === nothing && (rows = map(_ -> Vector{Vector{Float64}}(), row))
        for k in keys(row)
            push!(rows[k], Float64.(row[k]))
        end
        push!(kept, i)
    end
    isempty(kept) && throw(ArgumentError("no finite posterior curves to plot"))
    bands = map(rows) do v
        models = reduce(vcat, permutedims.(v))
        empty!(v)
        _band_quantiles(models, length(kept))
    end
    return (; bands, draw_idx = kept)
end

# GP means must be conditioned on each draw's own mean-model residuals.
function _rv_gp_at(theta, data, pred, times)
    gp = channel_gp_mean_at(theta, data.rv .- pred, data.rv_err .^ 2,
                            data.t_rv, times, data.rv_inst, :rv; data)
    return gp === nothing ? zeros(length(times)) : gp
end

function _rv_posterior_data(chains, params, data, idx, planet=nothing; subtract_gp=false)
    _posterior_summary(chains, params, idx) do theta
        if planet !== nothing
            el = _rv_planet_elements(theta, data, planet)
            (el === nothing || !all(isfinite, el) || el[2] <= 0 || !(0 <= el[3] < 1)) && return nothing
        end
        full = rv_predictions(theta, data)[1]
        subtract_gp && (full = full .+ _rv_gp_at(theta, data, full, data.t_rv))
        signal = planet === nothing ? zeros(length(full)) :
                 compute_rv_model_planet(theta, data, data.t_rv, planet)
        gamma = [rv_gamma(theta, i) for i in data.rv_inst]
        return (; model = full, residuals = data.rv .- full,
                  folded = data.rv .- full .+ signal, gamma)
    end
end

_nan_bands(n) = (nan = fill(NaN, n);
                 (; median = nan, lo1 = nan, hi1 = nan, lo2 = nan, hi2 = nan,
                    lo3 = nan, hi3 = nan))

# The band probabilities: the median, then the Gaussian-equivalent 1σ/2σ/3σ
# pairs (15.87/84.13, 2.28/97.72, 0.13/99.87 %).
const _BAND_PROBS = [0.5, 0.1587, 0.8413, 0.0228, 0.9772, 0.0013, 0.9987]

"""
    _band_quantiles(models, n) -> (median, lo1, hi1, lo2, hi2, lo3, hi3)

The band quantiles of each grid column over the first `n` rows (draws) of
`models`: the same values `quantile(models[1:n, j], p)` gives for every `p`,
from ONE copy and ONE sort per column. `mapslices` per probability copied
every column seven times -- 2.6 GB of transient copies for a 60,000-draw fold.
"""
function _band_quantiles(models::Matrix{Float64}, n::Int)
    ng = size(models, 2)
    q = [Vector{Float64}(undef, ng) for _ in _BAND_PROBS]
    return _band_nt(_band_quantiles!(q, models, n, ng, 0))
end

# The percentiles of the first `ng` columns (first `n` rows) of `models`, into
# `q[k][j0 + j]`.
function _band_quantiles!(q, models::Matrix{Float64}, n::Int, ng::Int, j0::Int)
    buf = Vector{Float64}(undef, n)
    for j in 1:ng
        copyto!(buf, 1, models, (j - 1) * size(models, 1) + 1, n)
        v = quantile!(buf, _BAND_PROBS)
        for k in eachindex(q)
            q[k][j0 + j] = v[k]
        end
    end
    return q
end

_band_nt(q) = (; median = q[1], lo1 = q[2], hi1 = q[3], lo2 = q[4], hi2 = q[5],
                 lo3 = q[6], hi3 = q[7])

# Grid points per pass over the draws in a planet's band (`compute_ci_bands`).
const _BAND_GRID_CHUNK = 128

"""
    _given_band_pool(chains, params, planet, pool) -> Vector{Int}

What `_band_pool(sub, params, planet, Inf)` returned for `sub`, the chain of
the draws `pool` alone, as indices into the FULL chain: the draws of `pool`
with a finite `:lp` (all of them if none is), and of those, for a
single-planet band, the ones in which that planet exists.

The folds used to build `sub` -- a copy of every column at every pooled draw,
85% of a 5.8M-draw chain -- only for the band to read a few thousand rows of
it. Passing the pool keeps the same draws, in the same order, so the same
random subset is taken from it.
"""
function _given_band_pool(chains, params, planet, pool::AbstractVector{<:Integer})
    sel = if :lp in Set(names(chains, :parameters))
        lp = _draws_view(chains, :lp)
        fin = Int[i for i in pool if isfinite(lp[i])]
        isempty(fin) ? collect(Int, pool) : fin
    else
        collect(Int, pool)
    end
    planet === nothing && return sel
    tdc = _td_cols(chains, params)
    tdc === nothing && return sel                 # fixed dimension: every planet exists
    present = _planet_present_idx(chains, params, planet; tdc = tdc)
    sub = _sorted_intersect(sel, present)
    return isempty(sub) ? _sorted_intersect(pool, present) : sub
end

"""
    _sorted_intersect(a, b) -> Vector{Int}

`intersect(a, b)` -- the elements of `a` that are in `b`, in `a`'s order --
for index vectors. When both are sorted and free of repeats, as the draw
pools are, a merge instead of a `Set` of `b`: a pool of millions of draws
made a hash set of millions of entries to answer it.
"""
function _sorted_intersect(a::AbstractVector{<:Integer}, b::AbstractVector{<:Integer})
    (_strictly_sorted(a) && _strictly_sorted(b)) || return intersect(a, b)
    out = sizehint!(Int[], min(length(a), length(b)))
    i, j = firstindex(a), firstindex(b)
    @inbounds while i <= lastindex(a) && j <= lastindex(b)
        x, y = a[i], b[j]
        if x == y
            push!(out, x); i += 1; j += 1
        elseif x < y
            i += 1
        else
            j += 1
        end
    end
    return out
end
_strictly_sorted(v::AbstractUnitRange) = true
_strictly_sorted(v) = all(i -> v[i] < v[i + 1], firstindex(v):lastindex(v) - 1)

"""
    compute_ci_bands(chains, params, data, t_grid;
                      planet=nothing, n_draws=1000, bf_cutoff=10.0, pool=nothing)
      -> (median, lo1, hi1, lo2, hi2, lo3, hi3)

Compute credibility interval bands from posterior samples. EMPEROR
convention: draws come only from the best-fit cluster — samples whose
`:lp` is within `ln(bf_cutoff)` of the maximum log-posterior.
Without `planet` each draw is the whole RV model minus γ (Keplerians + trend,
as the time series draws it); with `planet`, that planet's Keplerian only.

`pool` (indices into `chains`) gives the draw pool instead, as a fold's
credible region does: the band samples those of its draws with a finite
`:lp` in which `planet` exists (`_given_band_pool`), and `bf_cutoff` is not
used.

For a planet's curve the draws are evaluated `grid_chunk` grid points at a
time, in two passes, rather than held as a draws x grid matrix; the band is
the same, to the bit, for any `grid_chunk`.

`t_grid` contains physical epochs. With `fold_phase` and `planet`, use the
periastron-registered empirical shape convention of `_fold_band`.
`fold_reference` supplies the reference draw (otherwise the pool's parameter
medians); `fold_t0` supplies the reference cycle centre, inferred by default as
`t_grid[1] - fold_phase[1]*P_ref` (also for cropped/asymmetric windows).
"""
function compute_ci_bands(chains, params, data, t_grid;
                           planet::Union{Nothing, Int}=nothing,
                           n_draws::Int=1000,
                           bf_cutoff::Real=10.0,
                           fold_phase::Union{Nothing, AbstractVector}=nothing,
                           fold_t0::Union{Nothing,Real}=nothing,
                           fold_reference=nothing,
                           pool::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                           grid_chunk::Int=_BAND_GRID_CHUNK)
    pool = pool === nothing ? _band_pool(chains, params, planet, bf_cutoff) :
                              _given_band_pool(chains, params, planet, pool)
    isempty(pool) && return _nan_bands(length(t_grid))
    if fold_phase !== nothing && planet !== nothing
        ref = _fold_ci_reference(chains, params, pool, fold_reference)
        centre = fold_t0 === nothing ? first(t_grid)-first(fold_phase)*planet_P(ref,planet) : fold_t0
        tp_ref = _fold_periastron(ref, data, planet, centre)
        pool = _fold_period_mode(chains, params, planet, pool, planet_P(ref, planet)).idx
        tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
        elements = NTuple{6,Float64}[]
        for idx in _fold_draws(pool, n_draws, MersenneTwister(1))
            theta = _theta_from_chain_row(chains, params, idx; tdc, cols)
            el = _rv_planet_elements(theta, data, planet)
            el === nothing && continue
            all(isfinite, el) && el[2] > 0 && 0 <= el[3] < 1 || continue
            push!(elements, el)
        end
        registered = planet_e_w(ref,planet)[1] >= 0.1 || any(el -> el[3] >= 0.1,elements)
        return _fold_registered_rv_band(elements, t_grid, tp_ref; registered, grid_chunk)
    end
    n_samples = length(pool)
    draw_idx = _fold_draws(pool, n_draws, MersenneTwister(1))
    tdc  = _td_cols(chains, params)
    cols = _chain_cols(chains, params)   # ONCE, not once per draw — see _chain_cols
    n_grid = length(t_grid)

    # One curve buffer, reused by every draw at the caller's physical epochs.
    mbuf = Vector{Float64}(undef, n_grid)
    # Draw `idx`'s curve on the grid points `r`, in the first `length(r)` of
    # `mbuf`. Each point is computed on its own, so a part of the grid gives
    # the same values as the whole of it.
    function curve!(idx, r)
        theta = _theta_from_chain_row(chains, params, idx; tdc = tdc, cols = cols)
        mb = view(mbuf, 1:length(r))
        if planet === nothing
            return compute_rv_model_on_grid(theta, data, t_grid; include_trend = true)  # whole grid only
        else
            return compute_rv_model_planet!(mb, theta, data, view(t_grid, r), planet)
        end
    end

    # Nested 1/2/3σ bands = EMPIRICAL percentiles of the actual computed curves
    # (Gaussian-equivalent 15.87/84.13, 2.28/97.72, 0.13/99.87 %). This is the
    # honest posterior-predictive band: it captures the genuine ASYMMETRY of an
    # eccentric RV curve, which a mean±kσ Gaussian band erases. Smoothness comes
    # from enough draws (the caller passes a large `n_draws` on a coarse phase
    # grid), NOT from a Gaussian assumption — the outer percentile is MC-noisy
    # only when undersampled.
    #
    # A draw with a non-finite point anywhere is left out of the whole band.
    chunk = planet === nothing ? n_grid : clamp(grid_chunk, 1, n_grid)
    if chunk == n_grid
        # One pass: every valid curve stored, in the order drawn.
        models = Matrix{Float64}(undef, length(draw_idx), n_grid)
        n_ok = 0
        for idx in draw_idx
            m = curve!(idx, 1:n_grid)
            all(isfinite, m) || continue
            n_ok += 1
            models[n_ok, :] = m
        end
        n_ok == 0 && return _nan_bands(n_grid)
        return _band_quantiles(models, n_ok)
    end
    # Two passes, for a planet's curve (each point on its own). Stored whole,
    # the curves are a draws x grid matrix -- 458 MB for the 60,000-draw,
    # 1000-point fold. The first pass finds the valid draws; the second
    # computes them a slice of the grid at a time and takes that slice's
    # percentiles: the same values from a matrix `grid_chunk` points wide.
    # A draw's curve on the grid points `r` from its elements (as
    # `compute_rv_model_planet!` computes it), in the first `length(r)` of `mbuf`.
    function slice!(el, r)
        mb = view(mbuf, 1:length(r))
        fill!(mb, 0.0)
        el === nothing || _add_keplerian!(mb, view(t_grid, r), el..., 1)
        return mb
    end
    # Pass 1: each draw's elements, kept if its whole curve is finite.
    els = Union{Nothing, NTuple{6, Float64}}[]
    for idx in draw_idx
        theta = _theta_from_chain_row(chains, params, idx; tdc = tdc, cols = cols)
        el = _rv_planet_elements(theta, data, planet)
        all(isfinite, slice!(el, 1:n_grid)) || continue
        push!(els, el)
    end
    n_ok = length(els)
    n_ok == 0 && return _nan_bands(n_grid)
    # Pass 2: the curves a slice of the grid at a time, and that slice's percentiles.
    q = [Vector{Float64}(undef, n_grid) for _ in _BAND_PROBS]
    models = Matrix{Float64}(undef, n_ok, chunk)
    for lo in 1:chunk:n_grid
        r = lo:min(lo + chunk - 1, n_grid)
        for (k, el) in enumerate(els)
            mb = slice!(el, r)
            @inbounds for j in eachindex(mb)
                models[k, j] = mb[j]
            end
        end
        _band_quantiles!(q, models, n_ok, length(r), lo - 1)
    end
    return _band_nt(q)
end

"""
    compute_transit_ci_bands(chains, params, data, t_grid, ins_idx;
                              planet=nothing, n_draws=1000, exposure=0.0, pool=nothing)

Same shape as `compute_ci_bands` but evaluates the transit photometric
model on `t_grid` for instrument `ins_idx`. If `planet=k`, only that
planet's transit is computed (no contribution from other planets).
`exposure` (days) integrates every draw's model over that exposure; see
`compute_transit_model_on_grid`. `pool`: as for `compute_ci_bands`.
With `fold_phase` and `planet`, register periastron as in `_fold_band`, using
`fold_reference` (the pool's parameter medians by default). Each draw keeps its
period. Return the empirical intervals without expanding them to include
the reference transit.
"""
function compute_transit_ci_bands(chains, params, data, t_grid,
                                     ins_idx::Int;
                                     planet::Union{Nothing, Int}=nothing,
                                     exposure::Real=0.0,
                                     n_draws::Int=1000,
                                     bf_cutoff::Real=10.0,
                                     fold_phase::Union{Nothing, AbstractVector}=nothing,
                                     fold_t0::Union{Nothing,Real}=nothing,
                                     fold_reference=nothing,
                                     pool::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                                     trend::Bool=true)
    pool = pool === nothing ? _band_pool(chains, params, planet, bf_cutoff) :
                              _given_band_pool(chains, params, planet, pool)
    isempty(pool) && return _nan_bands(length(t_grid))
    return _transit_posterior(chains, params, data, t_grid, ins_idx;
        planet, exposure, n_draws, fold_phase, fold_t0, fold_reference, pool, trend).bands.curve
end

# A single retained sample for the transit envelope, cadence corrections and
# residuals. Exposure integration is evaluated at each draw's physical times.
function _transit_posterior(chains, params, data, t_grid, ins_idx;
                            planet=nothing, exposure=0.0, n_draws=1000,
                            fold_phase=nothing, fold_t0=nothing,
                            fold_reference=nothing, pool, trend=true, data_mask=nothing)
    pool = _given_band_pool(chains,params,planet,pool)
    folded = fold_phase !== nothing && planet !== nothing
    ref = folded ? _fold_ci_reference(chains, params, pool, fold_reference) : nothing
    centre = !folded ? 0.0 : fold_t0 === nothing ?
             first(t_grid)-first(fold_phase)*planet_P(ref,planet) : fold_t0
    tp_ref = folded ? _fold_periastron(ref, data, planet, centre) : 0.0
    folded && (pool = _fold_period_mode(chains, params, planet, pool, planet_P(ref,planet)).idx)
    draw_idx = _fold_draws(pool, n_draws, MersenneTwister(1))
    tdc, cols = _td_cols(chains, params), _chain_cols(chains, params)
    registered = folded && (planet_e_w(ref,planet)[1] >= 0.1 || any(draw_idx) do idx
        planet_e_w(_theta_from_chain_row(chains, params, idx; tdc, cols),planet)[1] >= 0.1
    end)
    # The fold's line at each cadence's own phase: a folded point is this plus its
    # residual (one statistic for point, line and residual; see `_fold_band`).
    t_line = folded && data_mask !== nothing ?
        centre .+ phase_fold(data.t_phot[data_mask], planet_P(ref, planet), centre) .*
                  planet_P(ref, planet) : nothing
    return _posterior_summary(chains, params, draw_idx) do theta
        shift = registered ? _fold_periastron(theta, data, planet, tp_ref) - tp_ref : 0.0
        m = compute_transit_model_on_grid(theta, data, t_grid .+ shift, ins_idx;
                                          planet, exposure, trend)
        folded && (m = m .- pm_offset(theta, ins_idx))
        data_mask === nothing && return (; curve = m)
        times = data.t_phot[data_mask]
        exp_i = _cadence_exposures(data, data_mask)
        full = compute_transit_model_on_grid(theta, data, times, ins_idx; exposure=exp_i)
        signal = folded ? compute_transit_model_on_grid(theta, data, times, ins_idx;
                     planet, exposure=exp_i, trend=false) .- pm_offset(theta, ins_idx) : full
        line_data = folded ? compute_transit_model_on_grid(theta, data, t_line .+ shift,
                                 ins_idx; planet, exposure, trend) .- pm_offset(theta, ins_idx) :
                    signal
        return (; curve = m, model = full, signal, line_data,
                  folded = data.flux[data_mask] .- full .+ signal,
                  residuals = data.flux[data_mask] .- full)
    end
end

"""
    set_theta_best_lp!(theta, chains, params, active_idx) -> theta

Fill `theta` from the maximum-log-posterior draw for diagnostics that
explicitly need a single model (marginal parameter medians without `:lp`).
Credible-band plots instead summarize the actual draws pointwise.

On a trans-dim chain `theta.td` is replaced by the chosen draw's own active
set (`_row_td_state`). The caller's `winning_td_state` switches on slots
`1:modal_np`; after a death mid-list the live slots are others, and the
draw's parameters are only a model together with its own mask -- otherwise
a parked slot is drawn and subtracted while a live one is dropped.
"""
function set_theta_best_lp!(theta, chains, params, active_idx)
    chain_names = Set(names(chains, :parameters))
    ibest = _best_lp_row(chains, active_idx)
    if ibest !== nothing
        for name in params.layout.unfrozen_names
            sym = Symbol(name)
            sym in chain_names || continue
            set_param!(theta, name, _draws_view(chains, sym)[ibest])
        end
        tdc = _td_cols(chains, params)
        tdc === nothing || (theta.td = _row_td_state(tdc, params, ibest))
    else
        for name in params.layout.unfrozen_names
            sym = Symbol(name)
            sym in chain_names || continue
            set_param!(theta, name, median(_draws_view(chains, sym)[active_idx]))
        end
        # No `:lp` (rjmcmc, MoMS, daedalus, trans-dim PT): the medians stand
        # for these draws, and so must their modal live slots -- the caller's
        # `1:modal_np` would put a parked slot in the model.
        tdc = _td_cols(chains, params)
        (tdc === nothing || isempty(active_idx)) ||
            (theta.td = _row_td_state(tdc, params, collect(active_idx)))
    end
    return theta
end

"""
    bin_data(x, y, yerr, n_bins) -> (x_bin, y_bin, yerr_bin)

Bin data into `n_bins` equal-width bins with inverse-variance weighting.
"""
function bin_data(x, y, yerr, n_bins::Int)
    edges = range(minimum(x), maximum(x); length=n_bins + 1)
    x_bin = Float64[]
    y_bin = Float64[]
    yerr_bin = Float64[]

    for i in 1:n_bins
        mask = (x .>= edges[i]) .& (x .< edges[i + 1])
        count(mask) == 0 && continue
        w = 1.0 ./ yerr[mask] .^ 2
        sw = sum(w)
        push!(x_bin, sum(x[mask] .* w) / sw)
        push!(y_bin, sum(y[mask] .* w) / sw)
        push!(yerr_bin, 1.0 / sqrt(sw))
    end

    return x_bin, y_bin, yerr_bin
end

"""
    bin_phasefold(x, y; target=15, nbins=nothing, xlo=minimum(x), xhi=maximum(x),
                  min_count=5, robust=true) -> (x_bin, y_bin, yerr_bin)

Robust phase-fold binning for DISPLAY overlays. Bins span `[xlo, xhi]`
with the bin count **scaled to occupancy** (~`target` cadences per bin,
clamped to `[8, 80]`) unless `nbins` is given explicitly. Each bin is
summarised at its **mean x** by the **median y** with a robust standard
error `1.4826·MAD/√n`.

This is the standard for transit phase-fold overlays. It fixes the
failure mode of fixed-count, weighted-/plain-mean binning (`bin_data`):
on shallow or ultra-short-period transits a bin holds only a handful of
cadences, so a single outlier yanks the whole binned point and a fixed
60-bin grid leaves bins near-empty. The median estimator is outlier-
resistant, occupancy scaling keeps each point well-populated, and the
returned error makes a noisy bin *read* as noisy. Pass `robust=false`
for a plain mean / standard-error of the mean.
"""
function bin_phasefold(x, y; target::Int = 15,
                        nbins::Union{Nothing,Int} = nothing,
                        xlo::Real = minimum(x), xhi::Real = maximum(x),
                        min_count::Int = 5, robust::Bool = true)
    # Occupancy basis = points INSIDE [xlo, xhi]: callers may pass the full
    # phase vector with a narrow window, and sizing bins off the total count
    # starves every bin below min_count (measured: 2983 cadences → 80 bins
    # over a ±0.025 window holding ~150 points → zero bins survive).
    n = count(xi -> xlo <= xi <= xhi, x)
    n == 0 && return (Float64[], Float64[], Float64[])
    nb = nbins === nothing ? clamp(round(Int, n / max(target, 1)), 8, 80) : nbins
    edges = range(xlo, xhi; length = nb + 1)
    x_bin = Float64[]; y_bin = Float64[]; yerr_bin = Float64[]
    for k in 1:nb
        mask = (x .>= edges[k]) .& (x .< edges[k + 1])
        c = count(mask); c < min_count && continue
        xv = @view x[mask]; yv = @view y[mask]
        if robust
            med = median(yv)
            push!(y_bin, med)
            push!(yerr_bin, 1.4826 * median(abs.(yv .- med)) / sqrt(c))
        else
            mu = mean(yv)
            push!(y_bin, mu)
            push!(yerr_bin, std(yv) / sqrt(c))
        end
        push!(x_bin, mean(xv))
    end
    return x_bin, y_bin, yerr_bin
end

# ---------------------------------------------------------------------------
# Angle-axis units
# ---------------------------------------------------------------------------

"""
    _angle_unit(extent_mas) -> "mas" | "μas"

The unit an astrometric axis group is read in: μas when the largest absolute
axis limit is below 1 mas, mas otherwise.
"""
_angle_unit(extent_mas::Real) = extent_mas < 1 ? "μas" : "mas"

# Tick labels of `values × scale`, rounded so float noise (0.002 mas × 1000 =
# 2.0000000000000004) does not reach the label, then formatted by Makie's own
# default tick formatter.
function _scaled_ticklabels(scale::Real)
    return values -> Makie.get_ticklabels(Makie.automatic,
                         [round(v * scale; sigdigits = 10) for v in values])
end

"""
    _angle_units!(entries...)
    _angle_units!(axes; dims = :y, label)

Choose one angle unit (mas or μas) for a group of astrometric axes that show
the same quantity, and relabel them. Data stay in mas: when the unit is μas
the tick labels show the values ×1000 and the axis label says μas. The unit
comes from the extent of the group, the largest absolute value of the axes'
final limits over the listed dimensions (`< 1` mas gives μas), so it is called
once a figure is fully drawn and any explicit `limits!` are set.

An entry is `(axis, dim, label)` with `dim` one of `:x`/`:y` and `label` a
function `unit -> axis label` (a `String` or `rich(...)` text) called with
`"mas"` or `"μas"`. The second form applies `dims` (a symbol or tuple of
symbols) and one `label` function (or a function of `(unit, dim)`) to every axis
in `axes`.

Returns the unit string.
"""
function _angle_units!(entries::Tuple...)
    ext = 0.0
    for (ax, dim, _) in entries
        reset_limits!(ax)
        r = ax.finallimits[]
        o, w = dim === :x ? (r.origin[1], r.widths[1]) : (r.origin[2], r.widths[2])
        ext = max(ext, abs(o), abs(o + w))
    end
    unit = _angle_unit(ext)
    scale = unit == "μas" ? 1000.0 : 1.0
    for (ax, dim, label) in entries
        if dim === :x
            ax.xlabel = label(unit)
            ax.xtickformat = scale == 1.0 ? Makie.automatic : _scaled_ticklabels(scale)
        else
            ax.ylabel = label(unit)
            ax.ytickformat = scale == 1.0 ? Makie.automatic : _scaled_ticklabels(scale)
        end
    end
    return unit
end

function _angle_units!(axes::AbstractVector; dims = :y, label)
    ds = dims isa Symbol ? (dims,) : Tuple(dims)
    entries = Tuple[]
    for ax in axes, d in ds
        lab = applicable(label, "mas", d) ? (u -> label(u, d)) : label
        push!(entries, (ax, d, lab))
    end
    return _angle_units!(entries...)
end

# Legend names come from the job config, never from code: `output.instrument_names`
# (RV or relative-astrometry instrument key => legend name) and `output.astrometry_names` (mission =>
# legend name, missions "Hipparcos"/"Gaia"). Without an entry the key is shown as is.
const INSTRUMENT_NAMES = Ref(Dict{String,String}())
const ASTROMETRY_NAMES = Ref(Dict{String,String}())
# Legend names of instruments that `output.instrument_names` does not name:
# the Gaia RVS epoch RVs read "Gaia" under any of their names.
const DEFAULT_INSTRUMENT_DISPLAY = Dict("GAIA_RVS" => "Gaia", "Gaia RVS" => "Gaia",
                                        "GAIA RVS" => "Gaia", "Gaia_RVS" => "Gaia")
_inst_display(ins) = get(INSTRUMENT_NAMES[], String(ins),
                         get(DEFAULT_INSTRUMENT_DISPLAY, String(ins), String(ins)))

"""Relative-astrometry series in input order, with indices local to `rows`.

Styles are assigned before selecting rows, so a companion with only one of
several imagers keeps that imager's colour and marker. `offset` reserves the
first styles for the absolute-astrometry missions in a shared sky panel.
The numeric jitter groups in `relast.inst` do not enter display grouping.
"""
function _relast_plot_groups(relast::RelAstromData, rows = eachindex(relast.t);
                              offset::Int = 0)
    keys = unique(relast.instrument)
    cols = cool_pastel(offset + length(keys))
    selected = relast.instrument[rows]
    return [(; key, indices = findall(==(key), selected),
               label = isempty(key) ? "Relative astrometry" : _inst_display(key),
               color = cols[offset + i], marker = sky_inst_marker(offset + i))
            for (i, key) in enumerate(keys) if any(==(key), selected)]
end

# The Gaia RVS epoch RVs, under the name Nereus gives them or a legacy one.
_is_gaia_rv(ins) = uppercase(String(ins)) in ("GAIA", "GAIA_RVS", "GAIA RVS") ||
                   uppercase(_inst_display(ins)) in ("GAIA", "GAIA RVS")

"""Opacity of the Gaia RVS epoch RVs' markers when `output.gaia_rv_alpha` (or the
plots' `gaia_rv_alpha` keyword) asks for translucent Gaia points without a value
(`true`); their error bars are drawn at half of it. Unset (the default), Gaia is
opaque like every other instrument."""
const GAIA_RV_ALPHA = 0.5

# Marker and error-bar opacity of instrument `ins`: opaque unless `gaia_rv_alpha`
# is set and `ins` is the Gaia RVS epoch RVs.
function _gaia_alphas(ins, gaia_rv_alpha)
    (gaia_rv_alpha === nothing || gaia_rv_alpha === false || !_is_gaia_rv(ins)) && return (1.0, 1.0)
    a = gaia_rv_alpha === true ? GAIA_RV_ALPHA : Float64(gaia_rv_alpha)
    return (a, a / 2)
end

"""
    _fold_mode_summary(chains, params, data) -> Dict{String, Any}

`summary.json`'s `fold_band_mode`: for every planet with an RV fold, the period
mode the fold's band is made of (`_fold_period_mode`), keyed `K<k>`.
"""
function _fold_mode_summary(chains, params, data)
    out = Dict{String, Any}()
    n_rv(data) > 0 || return out
    for k in 1:params.config.max_kplanet
        ref = _fold_reference(chains, params, k)
        ref === nothing && continue
        θ, pool = ref
        pool = _given_band_pool(chains, params, k, pool)
        isempty(pool) && continue
        out["K$k"] = _fold_period_mode(chains, params, k, pool, planet_P(θ, k)).info
    end
    return out
end

"""
    _hide_outside_markers!(pts)

`pts` maps an axis to `(y, plot)` pairs of the scatter plots drawn on it.
Once the axis' y-limits are final, a point whose `y` lies outside them is
not drawn (position set to NaN), so no marker is left cut off at an edge.
Axes without explicit y-limits are left alone.
"""
function _hide_outside_markers!(pts)
    for (ax, entries) in pts
        lims = ax.limits[]
        yl = lims isa Tuple && length(lims) == 2 ? lims[2] : nothing
        yl === nothing && continue
        lo, hi = minmax(Float64(yl[1]), Float64(yl[2]))
        for (y, plt) in entries
            pos = plt[1][]
            any(v -> isfinite(v) && !(lo <= v <= hi), y) || continue
            plt[1][] = [(isfinite(v) && !(lo <= v <= hi)) ? Point2f(p[1], NaN) : p
                        for (v, p) in zip(y, pos)]
        end
    end
    return pts
end
