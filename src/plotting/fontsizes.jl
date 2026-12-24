# Per-part font sizes for every Nereus figure.
#
# Five parts, each a size in points, `nothing` keeping the figure's own size:
#
#   labelsize       axis labels, colorbar labels, the shared y label of a stack
#   ticklabelsize   tick labels of axes and colorbars
#   legendsize      legend entries and legend titles
#   titlesize       axis titles
#   annotationsize  text drawn inside a panel: panel tags, peak and FAP labels,
#                   transit numbers, channel names, statistics boxes
#
# Every exported plot function takes the five as keywords (`@fontsizes`), the
# job config takes them in `output.plot_kwargs`, and `with_fontsizes` sets them
# for a block of calls. Unset parts draw exactly as before.

const FONT_SIZE_KEYS = (:labelsize, :ticklabelsize, :legendsize, :titlesize, :annotationsize)

# The sizes in force: only the parts someone set.
const _PLOT_FONTSIZES = Ref{NamedTuple}(NamedTuple())

"""
    _fs(part, default) -> size

The size in force for `part` (one of `FONT_SIZE_KEYS`), else `default`, the
figure's own size for that piece of text.
"""
_fs(part::Symbol, default) = something(get(_PLOT_FONTSIZES[], part, nothing), default)

function _check_fontsize(k::Symbol, v)
    k in FONT_SIZE_KEYS || throw(ArgumentError(
        "unknown font size `$k`; the parts are $(join(FONT_SIZE_KEYS, ", "))"))
    v === nothing && return nothing
    (v isa Real && !(v isa Bool) && isfinite(v) && v > 0) || throw(ArgumentError(
        "font size `$k` must be a positive number of points, got $(repr(v))"))
    return Float64(v)
end

"""
    with_fontsizes(f; labelsize, ticklabelsize, legendsize, titlesize, annotationsize)

Run `f()` with the given font sizes (points) applied to every Nereus figure
drawn inside it. A part left out, or `nothing`, keeps what is already in force
(an enclosing `with_fontsizes`, else the figure's own size).

    with_fontsizes(labelsize = 28, ticklabelsize = 24) do
        plot_rv_phasefold(chains, params, data; filename = "fold.png")
        plot_corner(chains, params; filename = "corner.png")
    end

Each plot function also takes the same keywords directly.
"""
function with_fontsizes(f; kw...)
    return _with_fontsizes(f, values(kw))
end

function _with_fontsizes(f, sizes)
    set = Pair{Symbol,Float64}[]
    for (k, v) in pairs(sizes)
        s = _check_fontsize(Symbol(k), v)
        s === nothing || push!(set, Symbol(k) => s)
    end
    isempty(set) && return f()
    prev = _PLOT_FONTSIZES[]
    _PLOT_FONTSIZES[] = merge(prev, NamedTuple(set))
    try
        return f()
    finally
        _PLOT_FONTSIZES[] = prev
    end
end

"""
    @fontsizes function plot_x(args...; kw...) ... end

Give a plot function the `FONT_SIZE_KEYS` keywords (default `nothing`) and run
its body with them in force, so every figure it builds, and every helper it
calls, draws at those sizes.
"""
macro fontsizes(def)
    (def isa Expr && def.head === :function) ||
        error("@fontsizes takes a `function ... end` definition")
    call = def.args[1]
    while call isa Expr && call.head in (:where, :(::))
        call = call.args[1]
    end
    (call isa Expr && call.head === :call) || error("@fontsizes: no call signature")
    if length(call.args) >= 2 && call.args[2] isa Expr && call.args[2].head === :parameters
        params = call.args[2]
    else
        params = Expr(:parameters)
        insert!(call.args, 2, params)
    end
    for a in params.args
        n = a isa Expr && a.head === :kw ? a.args[1] : a
        n = n isa Expr && n.head === :(::) ? n.args[1] : n
        n in FONT_SIZE_KEYS && error("@fontsizes: `$n` is already a keyword")
    end
    slurp = findfirst(a -> a isa Expr && a.head === :..., params.args)
    at = slurp === nothing ? length(params.args) + 1 : slurp
    for (j, k) in enumerate(FONT_SIZE_KEYS)
        insert!(params.args, at + j - 1, Expr(:kw, k, nothing))
    end
    sizes = Expr(:tuple, Expr(:parameters, FONT_SIZE_KEYS...))
    body = def.args[2]
    def.args[2] = :(return _with_fontsizes(() -> $body, $sizes))
    return esc(:(Base.@__doc__ $def))
end

# Width in pixels of `s` in the theme's regular font at `fontsize`, for
# layouts that must make room for a label before Makie draws it.
_text_width(s::AbstractString, fontsize::Real) =
    Float64(Makie.widths(Makie.text_bb(s, Makie.to_font(Makie.theme(:fonts)[:regular][]),
                                        fontsize))[1])
