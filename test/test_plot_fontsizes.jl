# Per-part font sizes: `labelsize`, `ticklabelsize`, `legendsize`, `titlesize`
# and `annotationsize` on every exported plot function, `with_fontsizes`, and
# `output.plot_kwargs` in a job config. A part not set keeps the figure's size.

using Nereus, Test
using CairoMakie: CairoMakie, Axis, Text
include(joinpath(@__DIR__, "fixtures", "ppc_fixture.jl"))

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

# FAP labels sit on the lines they name; where two lines are closer than a
# label's height the labels stand side by side. Bumping them up instead moved
# a label off its line (at 22 pt "1%" landed on the 0.1% line), and the
# spacing was estimated from the spectrum, not the axis, so they still
# overprinted at the default size.
@testset "font sizes: FAP labels on their lines, never overprinted" begin
    pg = _fs_pgram()
    for kw in ((;), (; annotationsize = 22), (; annotationsize = 30))
        ax = _axis(plot_periodogram(pg; kw...))
        labs = [p for p in ax.scene.plots
                if p isa Text && endswith(only(vcat(p.text[])), "%")]
        @test length(labs) == 2
        ys = [Float64(p[1][][1][2]) for p in labs]
        @test sort(ys) ≈ sort(pg.fap_thresholds)      # on their own lines
        lims = ax.finallimits[]; hpx = ax.scene.viewport[].widths[2]
        ypx = (ys .- lims.origin[2]) ./ lims.widths[2] .* hpx
        fs = Float64(only(unique(vcat(labs[1].fontsize[]))))
        x0 = [Float64(p.offset[][1]) for p in labs]
        w = [Nereus._text_width(only(vcat(p.text[])), fs) for p in labs]
        clash = abs(ypx[1] - ypx[2]) < fs &&
                x0[1] < x0[2] + w[2] && x0[2] < x0[1] + w[1]
        @test !clash
    end
    # far-apart lines keep the labels at the edge
    @test Nereus._fap_label_xoffsets([0.1, 0.5], [30.0, 30.0], 0.0, 1.0, 200.0, 11) == [3.0, 3.0]
    xs = Nereus._fap_label_xoffsets([0.30, 0.31, 0.315], [30.0, 20.0, 25.0], 0.0, 1.0, 200.0, 11)
    @test xs == [3.0, 39.0, 65.0]
end

# Larger fonts grow the PPC figure instead of overflowing it: every y-label
# fits along its axis and inside the figure, and no tick label hangs past the
# figure edge (the last x tick label was cut, and the top y-label clipped, at
# the default sizes too).
@testset "font sizes: ppc labels inside the figure" begin

    ppc = _ppc_fixture(; t0 = 2459000.0)
    for kw in ((;), (; labelsize = 30, ticklabelsize = 26), (; labelsize = 40, ticklabelsize = 34))
        tmp = tempname() * ".png"
        fig = plot_ppc(ppc; filename = tmp, kw...)
        rm(tmp; force = true)
        W, H = fig.scene.viewport[].widths
        for ax in filter(c -> c isa Axis, fig.content)
            ylab = only(p for p in ax.blockscene.plots
                        if p isa Text && vcat(p.text[]) == [ax.ylabel[]])
            bb = CairoMakie.Makie.boundingbox(ylab)
            @test bb.origin[2] >= 0 && bb.origin[2] + bb.widths[2] <= H
            @test bb.widths[2] <= ax.scene.viewport[].widths[2] + 1   # along its own axis
            for axis in (ax.xaxis, ax.yaxis)
                tb = CairoMakie.Makie.boundingbox(axis.elements[:ticklabels])
                @test tb.origin[1] >= 0 && tb.origin[1] + tb.widths[1] <= W
            end
        end
    end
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
