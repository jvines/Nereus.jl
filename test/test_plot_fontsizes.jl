# Per-part font sizes: `labelsize`, `ticklabelsize`, `legendsize`, `titlesize`
# and `annotationsize` on every exported plot function, `with_fontsizes`, and
# `output.plot_kwargs` in a job config. A part not set keeps the figure's size.

using Nereus, Test
using CairoMakie: Axis, Text

const _PARTS = (:labelsize, :ticklabelsize, :legendsize, :titlesize, :annotationsize)

function _fs_pgram()
    f = collect(range(0.002, 2.0; length = 4000))
    pwr = fill(0.05, length(f))
    pk = PgramPeak[]
    for (fi, h) in ((0.5, 0.8), (1.2, 0.6))
        i = argmin(abs.(f .- fi))
        pwr[i] = h
        push!(pk, PgramPeak(1 / f[i], f[i], h, 1e-4))
    end
    GLSPgram(f, 1 ./ f, pwr, [0.1, 0.01], [0.30, 0.31], 36, pk)   # FAP lines close: labels collide
end

_axis(fig) = first(filter(c -> c isa Axis, fig.content))
_text_sizes(ax) = Float64[Float64(only(unique(vcat(p.fontsize[]))))
                          for p in ax.scene.plots if p isa Text]

@testset "font sizes: the five parts" begin
    @test FONT_SIZE_KEYS == _PARTS
end

@testset "font sizes: theme defaults unchanged" begin
    th = nereus_theme()
    @test th.Axis.xlabelsize[] == 22 && th.Axis.ylabelsize[] == 22
    @test th.Axis.xticklabelsize[] == 20 && th.Axis.yticklabelsize[] == 20
    @test !haskey(th.Axis, :titlesize)
    @test !haskey(th.Legend, :labelsize)
    @test !haskey(th.Text, :fontsize)
    @test !haskey(th.Colorbar, :labelsize)
end

@testset "font sizes: with_fontsizes sets the theme, nests and restores" begin
    with_fontsizes(labelsize = 30, ticklabelsize = 26, legendsize = 19,
                   titlesize = 28, annotationsize = 17) do
        th = nereus_theme()
        @test th.Axis.xlabelsize[] == 30 && th.Axis.ylabelsize[] == 30
        @test th.Axis.xticklabelsize[] == 26
        @test th.Axis.titlesize[] == 28
        @test th.Legend.labelsize[] == 19 && th.Legend.titlesize[] == 19
        @test th.Text.fontsize[] == 17
        @test th.Colorbar.labelsize[] == 30 && th.Colorbar.ticklabelsize[] == 26
        with_fontsizes(labelsize = 40, legendsize = nothing) do
            th2 = nereus_theme()
            @test th2.Axis.xlabelsize[] == 40      # inner wins
            @test th2.Axis.xticklabelsize[] == 26  # outer kept
            @test th2.Legend.labelsize[] == 19     # nothing keeps the outer
        end
        @test nereus_theme().Axis.xlabelsize[] == 30
    end
    @test nereus_theme().Axis.xlabelsize[] == 22
    @test_throws ErrorException with_fontsizes(labelsize = 30) do
        error("boom")
    end
    @test nereus_theme().Axis.xlabelsize[] == 22    # restored after a throw
end

@testset "font sizes: bad sizes refused" begin
    for bad in (0, -1, NaN, Inf, true, "big")
        @test_throws ArgumentError with_fontsizes(() -> nothing; labelsize = bad)
    end
    @test_throws ArgumentError with_fontsizes(() -> nothing; fontsize = 20)
end

@testset "font sizes: every exported plot function takes the five keywords" begin
    plots = [n for n in names(Nereus) if startswith(String(n), "plot_")]
    @test length(plots) >= 40
    for n in plots
        f = getfield(Nereus, n)
        kws = Set(k for m in methods(f) for k in Base.kwarg_decl(m))
        missing_parts = [k for k in _PARTS if !(k in kws)]
        isempty(missing_parts) || @info "no font keywords" n missing_parts
        @test isempty(missing_parts)
    end
end

@testset "font sizes: a figure draws at the sizes given" begin
    pg = _fs_pgram()
    ax0 = _axis(plot_periodogram(pg))
    @test ax0.xlabelsize[] == 22 && ax0.xticklabelsize[] == 20
    t0 = _text_sizes(ax0)
    @test !isempty(t0) && all(<(22), t0)             # peak/FAP labels, own sizes

    ax = _axis(plot_periodogram(pg; labelsize = 31, ticklabelsize = 27,
                                annotationsize = 19))
    @test ax.xlabelsize[] == 31 && ax.ylabelsize[] == 31
    @test ax.xticklabelsize[] == 27 && ax.yticklabelsize[] == 27
    @test all(==(19.0), _text_sizes(ax))             # every in-panel label
    @test nereus_theme().Axis.xlabelsize[] == 22     # nothing left behind

    ax2 = _axis(with_fontsizes(() -> plot_periodogram(pg); annotationsize = 13))
    @test all(==(13.0), _text_sizes(ax2))
end

# A label's height is a share of the axis: a larger label needs more room, or
# the FAP labels (stacked at the left edge) and staggered peak labels overprint.
@testset "font sizes: periodogram label spacing grows with the labels" begin
    pg = _fs_pgram()
    function fap_gaps(ax)
        ys = sort([Float64(p[1][][1][2]) for p in ax.scene.plots
                   if p isa Text && endswith(only(vcat(p.text[])), "%")])
        return diff(ys), ax.limits[][2][2]
    end
    g0, top0 = fap_gaps(_axis(plot_periodogram(pg)))
    g1, top1 = fap_gaps(_axis(plot_periodogram(pg; annotationsize = 22)))
    @test length(g0) == length(g1) == 1
    @test minimum(g1) / top1 >= 1.9 * minimum(g0) / top0 - 1e-12   # 2x the label, 2x the room
    @test top1 > top0                                # headroom for the bigger peak labels
end

@testset "font sizes: job config output.plot_kwargs" begin
    cfg = Dict("output" => Dict("plot_kwargs" => Dict("labelsize" => 28,
                                                      "legendsize" => 16.5,
                                                      "bf_cutoff" => 10.0)))
    @test Nereus._job_fontsizes(cfg) == (labelsize = 28.0, legendsize = 16.5)
    @test Nereus._job_fontsizes(Dict()) == NamedTuple()
    bad = Dict("output" => Dict("plot_kwargs" => Dict("ticklabelsize" => -2)))
    @test_throws ArgumentError Nereus._job_fontsizes(bad)
    full = merge(Dict{String,Any}("output_dir" => "o", "sampler" => Dict(), "model" => Dict(),
                                  "data" => Dict("rv" => Dict())), bad)
    err = try
        Nereus._validate_config(full); nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("output.plot_kwargs: font size `ticklabelsize` must be a positive number",
                   err.msg)
end
