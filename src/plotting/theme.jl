# Nereus plotting theme — matches astroEMPEROR publication style.
#
# EMPEROR style: serif 22pt, orchid CI bands, cool colormap for time,
# 3:1 data/residual panels, per-instrument markers/colors.

using CairoMakie
using Colors: @colorant_str
using Logging: Logging

# =====================================================================
# Style constants (ported from emperors_canvas.py __config())
# =====================================================================

const NEREUS_CMAP = :cool    # time coloring for RV phase-fold

# Plot colours are the `cool` map only: discrete colours are samples of it
# blended toward white by `COOL_PASTEL_STRENGTH` (`cool_pastel`), lines and
# outlines black. `cool(x)` is (x, 1 - x, 1).
const COOL_PASTEL_STRENGTH = 0.45f0
_cool_pastel_at(x::Real; strength::Real = COOL_PASTEL_STRENGTH) =
    (s = Float32(strength); x = Float32(x);
     Makie.RGBAf(x + (1 - x) * s, (1 - x) + x * s, 1f0, 1f0))
# The map itself, for photometry that must read on white: every pastel of the
# cyan half is under 1.3:1 contrast against the page.
_cool_at(x::Real) = _cool_pastel_at(x; strength = 0)

const NEREUS_COLORS = (
    ci        = _cool_pastel_at(1.0),      # credible bands (magenta end)
    rv_bin    = _cool_pastel_at(0.5),      # binned RV points (black outline)
    pm_marker = _cool_at(0.3),             # unbinned photometry, 2.3:1 on white (alpha from overlap)
    pm_model  = _cool_pastel_at(0.5),      # TTV transit model line
    pm_bin    = _cool_at(1.0),             # binned photometry, opaque, 3.1:1 (magenta end)
    post      = _cool_pastel_at(0.25),     # posterior scatter
    hist_face = _cool_pastel_at(0.25),     # histogram fill
    gp        = _cool_pastel_at(0.75),     # GP component
    activity  = _cool_pastel_at(0.85),     # activity-decorrelation (AD)
    model     = colorant"black",           # combined model
    kep       = _cool_pastel_at(0.25),     # Keplerian component
    zero_line = colorant"black",           # residual zero line
    marker    = _cool_pastel_at(0.5),      # a single highlighted point (periastron, host star)
)

# Per-instrument markers (matching EMPEROR's 12 marker cycle)
const INST_MARKERS = [
    :circle, :utriangle, :rect, :diamond, :star5, :pentagon,
    :hexagon, :cross, :dtriangle, :rtriangle, :ltriangle, :octagon,
]

const CI_ALPHA = 0.25

# Nested 1σ/2σ/3σ credible-band opacities, darkest→lightest. These are FINAL
# rendered values: there is deliberately no theme-level Band alpha (Makie would
# multiply the two together — see nereus_theme below). Tuned so a wide band
# reads as a translucent credible region rather than a solid slab, and a narrow
# one is still visible against white.
const CI_ALPHA_1SIGMA = 0.30
const CI_ALPHA_2SIGMA = 0.18
const CI_ALPHA_3SIGMA = 0.10
const HIST_ALPHA = 0.5
const MODEL_LW = 2
const ERRBAR_LW = 1.75
# RV error bars: in the marker's own colour, opaque (no alpha unless the user
# passes `point_alpha` or `gaia_rv_alpha`), 2.5 px, plain (no caps), drawn under a
# 10 px marker whose thin (0.7 px) black stroke leaves its colour visible; a
# typical error sticks out past it. The thin (1.75 px) bars under 13 px markers,
# faded by a data-count alpha, read as no error bars at all.
const RV_ERRBAR = (linewidth = 2.5, whiskerwidth = 0)
const RV_MARKERSIZE = 10
const RV_MARKER_STROKE = 0.7

# Marker and bar opacity: `a` (opaque, or the Gaia RVS alpha) unless the user
# set `point_alpha`, which caps it.
_pt_alpha(point_alpha, a::Real = 1.0) =
    point_alpha === nothing ? Float64(a) : min(Float64(point_alpha), Float64(a))

# An RV error bar: `RV_ERRBAR`, colour and alpha from the caller.
_rv_errorbars!(ax, args...; kw...) = errorbars!(ax, args...; RV_ERRBAR..., kw...)

# Figure sizes in pixels (100 dpi equivalent of EMPEROR's inch sizes)
const FIG_RV   = (1000, 1000)   # 10×10 inches
# RM anomaly is a two-panel stacked figure sharing one x-axis, so a 10x10 square
# wastes space and reads oversized. Wider than tall, and smaller overall.
const FIG_RM   = (820, 620)     # 8.2×6.2
const FIG_PM   = (1000, 1000)   # 10×10
# Transit phase fold: a flux panel over a residual strip sharing the x axis.
# Wider than tall (3:2); the 10x10 square made the dip tower over a long,
# empty column and clipped the credible bands at the bottom edge.
const FIG_PM_FOLD = (1200, 800)  # 12×8
const FIG_RV_FOLD = (1200, 800)  # 12×8, the RV phase fold: same shape as the transit fold
const FIG_TRACE = (1200, 700)   # 12×7
const FIG_POST  = (1000, 800)   # 10×8
const FIG_HIST  = (1200, 800)   # 12×8

# =====================================================================
# Theme
# =====================================================================

function _font_available(name::AbstractString)
    # Makie.to_font does NOT throw for a missing family -- it silently substitutes
    # whatever FreeType hands back. So asking "did it succeed?" always says yes,
    # and the bug survives. The only reliable test is to resolve the font and check
    # that the family we got back is the family we asked for. Makie also logs
    # "Could not find font ..." for a missing family; this is only a probe, and
    # `_serif_family` falls back on its own, so that warning is kept out of the
    # user's log.
    try
        f = Logging.with_logger(Logging.NullLogger()) do
            Makie.to_font(String(name))
        end
        got = lowercase(String(f.family_name))
        want = lowercase(String(name))
        return got == want || startswith(got, want) || startswith(want, got)
    catch
        return false
    end
end

# The probe's answer, kept for the session: `nereus_theme` is built for every
# figure, and a probe scans the system's fonts (and, with no serif family at
# all, warned) each time -- a hundred warnings in one plot set.
const _SERIF_FAMILY = Ref{Any}(nothing)

"""
    _serif_family() -> NamedTuple

Pick the first serif family actually present on this machine.

Times New Roman is a Microsoft font and is NOT installed on most Linux systems.
When CairoMakie cannot resolve the requested family it silently drops the text,
so every axis label and tick label vanishes — which is what happened to the
transit plots generated on the compute node. Liberation Serif is
metrically compatible with Times New Roman and ships with essentially every
Linux distribution, so it is the first fallback.

The probe runs once per session; its answer is kept in `_SERIF_FAMILY`.
"""
function _serif_family()
    fam = _SERIF_FAMILY[]
    fam === nothing || return fam
    return _SERIF_FAMILY[] = _probe_serif_family()
end

function _probe_serif_family()
    candidates = (("Times New Roman", "Times New Roman Bold", "Times New Roman Italic"),
                  ("Liberation Serif", "Liberation Serif Bold", "Liberation Serif Italic"),
                  ("DejaVu Serif", "DejaVu Serif Bold", "DejaVu Serif Italic"),
                  ("TeX Gyre Termes", "TeX Gyre Termes Bold", "TeX Gyre Termes Italic"))
    for (r, b, i) in candidates
        _font_available(r) || continue
        # bold/italic faces are often packaged separately; fall back per face
        return (; regular = r,
                  bold   = _font_available(b) ? b : r,
                  italic = _font_available(i) ? i : r)
    end
    @warn "nereus_theme: no serif family found (tried Times New Roman, Liberation \
           Serif, DejaVu Serif, TeX Gyre Termes). Falling back to the Makie default; \
           axis labels will still render but the style will differ."
    return (; regular = "TeX Gyre Heros Makie",
              bold = "TeX Gyre Heros Bold Makie",
              italic = "TeX Gyre Heros Italic Makie")
end

"""
    nereus_theme() -> Makie.Theme

Publication-quality theme matching astroEMPEROR's visual style.
Apply with `set_theme!(nereus_theme())` or `with_theme(nereus_theme()) do ... end`.

The font sizes in force (`with_fontsizes`, or the `labelsize`, `ticklabelsize`,
`legendsize`, `titlesize` and `annotationsize` keywords of a plot function) are
built in: axis and colorbar labels, tick labels, legends, axis titles and
in-panel text. A part not set keeps the theme's own size.
"""
function nereus_theme()
    fs = _PLOT_FONTSIZES[]
    lab, tick = _fs(:labelsize, 22), _fs(:ticklabelsize, 20)
    # Parts the theme leaves to Makie's inheritance (from `fontsize`) are added
    # only when set, so a figure with no sizes set is built exactly as before.
    set(k, names...) = haskey(fs, k) ? NamedTuple{names}(ntuple(_ -> fs[k], length(names))) : (;)
    Theme(;
        fontsize = 22,
        fonts = _serif_family(),
        figure_padding = 10,
        Axis = (;
            xlabelsize = lab,
            ylabelsize = lab,
            xticklabelsize = tick,
            yticklabelsize = tick,
            set(:titlesize, :titlesize, :subtitlesize)...,
            xminorticksvisible = true,
            yminorticksvisible = true,
            xgridvisible = false,
            ygridvisible = false,
            topspinevisible = true,
            rightspinevisible = true,
        ),
        Lines = (; linewidth = 2),
        Scatter = (; markersize = 10, strokewidth = 0.5, strokecolor = :black),
        # NO theme-level Band alpha. Makie MULTIPLIES a theme alpha into the
        # colour's own alpha, and every band! call site in this package already
        # passes an explicit alpha (0.22 / 0.45 / 0.72 for the 3/2/1σ stack).
        # With `Band = (; alpha = 0.25)` here those became 0.055 / 0.11 / 0.18 —
        # i.e. the CI bands were being drawn and were effectively invisible.
        Errorbars = (; linewidth = ERRBAR_LW, whiskerwidth = 0),
        Colorbar = (; set(:labelsize, :labelsize)..., set(:ticklabelsize, :ticklabelsize)...),
        Legend = set(:legendsize, :labelsize, :titlesize),
        Text = set(:annotationsize, :fontsize),
    )
end

"""
    cool_pastel(n; strength=0.45, reverse=false) -> Vector{RGBAf}

`n` colours sampled evenly from `cool` and blended toward white: the palette
for a handful of discrete series (temperatures of a ladder, missions on a
sky plot). `strength` is how pastel -- 0.45 is the look for a figure, higher
washes out. One colour is the middle of the map.
"""
function cool_pastel(n::Integer; strength::Real = 0.45, reverse::Bool = false)
    xs = n == 1 ? [0.5] : collect(range(0.0, 1.0; length = n))
    reverse && (xs = 1 .- xs)
    return [_cool_pastel_at(x; strength) for x in xs]
end

# A time-coloured series has no single representative hue. Show up to three
# actual observations in its legend, using the plot's colormap and range.
function _time_legend_style(times)
    values = sort(unique(times))
    rows = unique(round.(Int, range(1, length(values); length = min(3, length(values)))))
    colors = values[rows]
    xs = length(colors) == 1 ? [0.5] : range(0, 1; length = length(colors))
    return (; color = colors, points = [Point2f(x, 0.5) for x in xs])
end

"""Marker for instrument index (cycles through INST_MARKERS)."""
inst_marker(i::Int) = INST_MARKERS[mod1(i, length(INST_MARKERS))]

# On a sky-plane figure the star glyph means the host star and the diamond
# means periastron, so neither may stand for an instrument there.
const SKY_INST_MARKERS = filter(m -> !(m in (:star5, :diamond)), INST_MARKERS)

"""Marker for instrument index on a sky-plane figure (no star glyph, no diamond)."""
sky_inst_marker(i::Int) = SKY_INST_MARKERS[mod1(i, length(SKY_INST_MARKERS))]

# Categorical instrument colors for `inst_palette = :classical`: Okabe & Ito (2008),
# the colorblind-safe set, then eight more distinct hues (Tol's muted/dark set) for
# runs with more instruments. Beyond 16 the list wraps; the marker still differs.
const CLASSICAL_INST_HEX = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442", "#000000",
    "#882255", "#117733", "#332288", "#999933", "#44AA99", "#661100", "#DDCC77", "#888888")
const CLASSICAL_INST_COLORS = [RGBAf(Makie.to_color(h)) for h in CLASSICAL_INST_HEX]

const INST_PALETTES = (:cool, :classical)

"""
    _inst_palette(p) -> Symbol

Validate an `inst_palette` value (Symbol or, from a job config, String).
"""
function _inst_palette(p)
    s = Symbol(p)
    s in INST_PALETTES || throw(ArgumentError(
        "inst_palette must be one of $(INST_PALETTES); got $(repr(p))"))
    return s
end

"""
    inst_color(i, n; palette = :cool) -> RGBAf

Color of instrument `i` out of `n` in a plot.

- `:cool` (default): the `i`-th of `cool_pastel(max(n, 2))`, so instruments are
  spread over the cool colormap whatever their number.
- `:classical`: the `i`-th of `CLASSICAL_INST_COLORS`, a categorical
  set (Okabe-Ito, colorblind-safe, then eight more), independent of `n`.
"""
function inst_color(i::Integer, n::Integer; palette = :cool)
    _inst_palette(palette) === :classical &&
        return CLASSICAL_INST_COLORS[mod1(i, length(CLASSICAL_INST_COLORS))]
    return cool_pastel(max(n, 2))[i]
end
