using Test, Nereus, MCMCChains
using Nereus: plot_transdim_occupancy
using CairoMakie: Axis, Colorbar, BarPlot, Heatmap, Scatter, LineSegments

# Preserve superscript structure when inspecting the labels handed to Makie.
_tick_label_text(label::AbstractString) = String(label)
function _tick_label_text(label::Nereus.Makie.RichText)
    text = join(_tick_label_text.(label.children))
    return label.type === :sup ? "^{" * text * "}" : text
end

_plot_label_text(label::AbstractString) = String(label)
_plot_label_text(label::Nereus.Makie.RichText) = join(_plot_label_text.(label.children))

@testset "astronomical plotting units use real subscripts" begin
    for (unit, base, sub) in (("M_jup", "M", "Jup"), ("M_sun", "M", "⊙"),
                              ("M_earth", "M", "⊕"), ("R_jup", "R", "Jup"),
                              ("R_earth", "R", "⊕"), ("S_earth", "S", "⊕"),
                              ("rho_sun", "ρ", "⊙"))
        label = Nereus._plot_unit(unit)
        @test label isa Nereus.Makie.RichText
        @test _plot_label_text(label) == base * sub
        @test !occursin('_', _plot_label_text(label))
        @test label.children[2].type === :sub
        @test _plot_label_text(label.children[2]) == sub
    end
    @test Nereus._plot_unit("m/s") == "m/s"
end

function _test_log_tick_labels(tickspec)
    for (lo, hi, expected_values, expected_labels) in (
        (300., 4e4, [1000., 10000.], ["10^{3}", "10^{4}"]),
        (1e-3, 2., [0.001, 0.01, 0.1, 1.],
         ["10^{−3}", "10^{−2}", "10^{−1}", "10^{0}"]),
        (1., 10., [1., 2., 5., 10.], ["1", "2", "5", "10"]),
        (0.7, 49., [1., 2., 5., 10., 20.], ["1", "2", "5", "10", "20"]),
        (9., 110., [10., 20., 50., 100.], ["10", "20", "50", "100"]),
        (5., 2e6, 10. .^ (1:6), ["10^{$e}" for e in 1:6]),
        (4., 40., [5., 10., 20.], ["5", "10", "20"]),
        (15., 45., [20., 30., 40.], ["20", "30", "40"]),
        (1e8, 3e8, [1e8, 2e8, 3e8], ["100000000", "200000000", "300000000"]),
        (0.01, 100., [0.01, 0.1, 1., 10., 100.],
         ["10^{−2}", "10^{−1}", "10^{0}", "10^{1}", "10^{2}"]),
        (0.8, 3.2, [1., 2., 3.], ["1", "2", "3"]),
        (1e-8, 4e-8, [1e-8, 2e-8, 3e-8], ["0.00000001", "0.00000002", "0.00000003"]))
        values, labels = Nereus.Makie.get_ticks(tickspec, log10,
            Nereus.Makie.automatic, lo, hi)
        @test length(values) == length(expected_values) && values ≈ expected_values
        @test _tick_label_text.(labels) == expected_labels
        @test !any(occursin("×"), _tick_label_text.(labels))
        if all(v -> v == 10.0^round(log10(v)), values)
            @test all(label -> label isa Nereus.Makie.RichText, labels)
        else
            @test all(label -> label isa AbstractString, labels)
        end
    end
end

@testset "shared log tick labels preserve powers and readable numbers" begin
    _test_log_tick_labels(Nereus._log_ticks)
end

@testset "plain log labels use only declared dependencies" begin
    source = read(joinpath(pkgdir(Nereus), "src", "plotting", "utils.jl"), String)
    @test !occursin("Makie.Showoff", source)
    theme = read(joinpath(pkgdir(Nereus), "src", "plotting", "theme.jl"), String)
    @test !occursin("Makie.FreeTypeAbstraction", theme)
    # This repository contains no nereus_cli project (ci/Dockerfile only installs
    # Julia). Use the declared package environment in a fresh process, without
    # the test runner or the user's global environment on LOAD_PATH.
    script = """
        using Nereus
        @assert Nereus._log_ticklabels([1., 2., 3.]) == ["1", "2", "3"]
        @assert Nereus._log_ticklabels([1e8, 2e8, 3e8]) ==
            ["100000000", "200000000", "300000000"]
        @assert Nereus._log_ticklabels([1e-8, 2e-8, 3e-8]) ==
            ["0.00000001", "0.00000002", "0.00000003"]
        @assert Nereus._log_ticklabels([0.125, 0.25, 0.375]) ==
            ["0.125", "0.25", "0.375"]
        """
    cmd = `$(Base.julia_cmd()) --project=$(pkgdir(Nereus)) --startup-file=no -e $script`
    @test success(addenv(cmd, "JULIA_LOAD_PATH" => "@:@stdlib"))
end

@testset "wide log axes cap labels and retain skipped decades" begin
    # The smallest allowed step giving <= 7 zero-aligned labels is 2.
    major, labels = Nereus._log_ticks(1e-5, 1e9)
    @test major == 10. .^ (-4:2:8)
    @test length(labels) <= 7
    @test _tick_label_text.(labels) == ["10^{−4}", "10^{−2}", "10^{0}", "10^{2}", "10^{4}", "10^{6}", "10^{8}"]
    @test 1.0 in major
    minor = Nereus._log_minortickvalues(1e-5, 1e9)
    @test minor isa Vector
    @test minor == [10.0^e for e in -5:9 if e % 2 != 0]
    @test isempty(intersect(major, minor))
    # Exercise every preferred step, including the next order of magnitude.
    for (lo, hi, step) in ((-3, 3, 1), (-4, 4, 2), (-8, 8, 3),
                            (-12, 12, 5), (-20, 20, 10), (-40, 40, 20))
        values = Nereus._log_tickvalues(10.0^lo, 10.0^hi)
        @test values == [10.0^e for e in lo:hi if e % step == 0]
        @test length(values) <= 7
    end
    expected = [m * 10.0^e for e in -1:2 for m in 2:9 if 0.1 <= m * 10.0^e <= 100.]
    @test Nereus._log_minortickvalues(0.1, 100.) == expected
    @test isempty(intersect(first(Nereus._log_ticks(0.7, 49.)),
                            Nereus._log_minortickvalues(0.7, 49.)))
end

function _test_log_minor_ticks(ax, dimension)
    tickspec = getproperty(ax, Symbol(dimension, :ticks))[]
    minorspec = getproperty(ax, Symbol(dimension, :minorticks))[]
    @test getproperty(ax, Symbol(dimension, :minorticksvisible))[]
    lo, hi = 300., 4e4
    major, _ = Nereus.Makie.get_ticks(tickspec, log10, Nereus.Makie.automatic, lo, hi)
    minor = Nereus.Makie.get_minor_tickvalues(minorspec, log10, major, lo, hi)
    expected = [m * 10.0^e for e in 2:4 for m in 2:9 if lo <= m * 10.0^e <= hi]
    @test sort(minor) ≈ expected
    @test isempty(intersect(major, minor))
    # The same locator must recompute explicit values when the visible span changes.
    lo, hi = 1e-5, 1e9
    major, _ = Nereus.Makie.get_ticks(tickspec, log10, Nereus.Makie.automatic, lo, hi)
    minor = Nereus.Makie.get_minor_tickvalues(minorspec, log10, major, lo, hi)
    @test minor == [10.0^e for e in -5:9 if e % 2 != 0]
end

@testset "period ticks follow the shared visible-decade rule" begin
    _test_log_tick_labels(Nereus._period_ticks)
end

# Check the actual laid-out legend rectangle, not just an alignment attribute.
function _test_legend_inside(fig, ax)
    Nereus.Makie.update_state_before_display!(fig)
    legend = only(c for c in fig.content if c isa Nereus.Makie.Legend)
    box = legend.layoutobservables.computedbbox[]
    area = ax.scene.viewport[]
    @test all(box.origin .>= area.origin)
    @test all(box.origin .+ box.widths .<= area.origin .+ area.widths)
    return legend
end

@testset "inside legends choose the empty corner in displayed coordinates" begin
    for logarithmic in (false, true), reversed in (false, true)
        fig = Nereus.Figure()
        scale = logarithmic ? log10 : identity
        ax = Axis(fig[1, 1]; xscale = scale, yscale = scale, xreversed = reversed)
        xs, ys = logarithmic ? ([1., 1., 100.], [1., 100., 1.]) :
                              ([0., 0., 1.], [0., 1., 0.])
        Nereus.scatter!(ax, xs, ys; label = "Observations")
        legend = Nereus._inside_legend!(ax; labelsize = 13)
        @test legend.halign[] == (reversed ? :left : :right)
        @test legend.valign[] == :top
        _test_legend_inside(fig, ax)
    end
end

@testset "detection limits share bin steps, upper shading and one inside legend" begin
    # A non-default credible level must survive in both the curve and fill labels.
    counts = [49, 50, 0, 20]
    res = DetectionLimitResult([2., 20., 200., 2000.], [1., 10., 100., 1000., 10000.],
        [5., 10., NaN, 20.], counts, 0.9, 1, 1., 10000.,
        [1., 2., NaN, 4.], [2., 4., NaN, 8.], [50, 49, 0, 20],
        Float64[], Float64[], 10)
    for (quantity, confidence) in ((:K, 0.9), (:K, 0.95), (:K, 0.997), (:mass, 0.997)),
        threshold in (50, 30)
        current = DetectionLimitResult(res.P_centers, res.P_edges, res.K_limit,
            res.n_in_bin, confidence, res.planet_index, res.prior_P_lo, res.prior_P_hi,
            res.M_limit_95, res.M_limit_997, res.n_mass_in_bin,
            res.P_samples, res.M_samples, res.min_samples_per_bin)
        # The 50 case checks the default, the 30 case checks the keyword.
        kw = threshold == 50 ? (;) : (; sparse_threshold = threshold)
        fig = plot_detection_limits(current; quantity, kw...)
        ax = only(c for c in fig.content if c isa Axis)
        @test !any(p -> p isa Scatter, ax.scene.plots)
        legend = _test_legend_inside(fig, ax)
        entries = [e for (_, group) in legend.entrygroups[] for e in group]
        labels = [e.attributes[:label][] for e in entries]
        credible = quantity === :K ? string(100 * confidence) : "99.7"
        credible = replace(credible, r"\.0$" => "")
        @test "Excluded ($credible% credible)" in labels
        @test "$credible% upper limit" in labels
        sparse_label = "limit from < $threshold posterior draws"
        @test count(==(sparse_label), labels) == 1
        @test length(labels) == (quantity === :K ? 3 : 4)
        sparse_entry = only(e for e in entries if e.attributes[:label][] == sparse_label)
        @test only(sparse_entry.elements) isa Nereus.Makie.LineElement
        @test only(sparse_entry.elements).attributes[:linestyle][] ==
            (quantity === :K && confidence == 0.95 ? :dash : :solid)
        @test 0 < only(sparse_entry.elements).attributes[:alpha][] < 1
        @test only(sparse_entry.elements).attributes[:linecolor][] ==
              last(Nereus.cool_pastel(4; strength = 0.15))
        limits = quantity === :K ? res.K_limit : res.M_limit_997
        occupancy = quantity === :K ? res.n_in_bin : res.n_mass_in_bin
        # Every bin is exactly one horizontal edge-to-edge segment, with gaps
        # retained and no connecting line across the missing bin.
        curves = [p for p in ax.scene.plots if p isa Nereus.Makie.Lines &&
                  p.color[] == last(Nereus.cool_pastel(4; strength = 0.15))]
        @test !isempty(curves)
        segments = [(p, xy[j], xy[j+1]) for p in curves for xy in (p[1][],)
                    for j in 1:3:length(xy) if isfinite(xy[j][2])]
        @test length(segments) == 3
        for i in (1, 2, 4)
            p, left, right = only(t for t in segments if t[2][1] == res.P_edges[i])
            @test [left[1], right[1]] == res.P_edges[i:i+1]
            @test [left[2], right[2]] == fill(limits[i], 2)
            style = quantity === :K && confidence == 0.95 ? :dash : :solid
            @test p.linestyle[] == Nereus.Makie.to_linestyle(style)
            @test p.alpha[] == (occupancy[i] < threshold ?
                only(sparse_entry.elements).attributes[:alpha][] : 1)
        end
        if quantity === :mass
            inner = filter(p -> p isa Nereus.Makie.Lines &&
                p.color[] == Nereus.cool_pastel(4; strength = 0.15)[2], ax.scene.plots)
            @test length(inner) == 2
            @test all(p -> p.linestyle[] == Nereus.Makie.to_linestyle(:dash), inner)
            for i in (1, 2, 4)
                p = only(p for p in inner if isfinite(p[1][][3i-2][2]))
                @test p[1][][3i-2][2] == res.M_limit_95[i]
                @test p.alpha[] == (occupancy[i] < threshold ?
                    only(sparse_entry.elements).attributes[:alpha][] : 1)
            end
            @test ax.ylabel[] isa Nereus.Makie.RichText
            @test _plot_label_text(ax.ylabel[]) == "True companion mass (MJup)"
            @test !occursin('_', _plot_label_text(ax.ylabel[]))
        end
        for entry in entries
            label = entry.attributes[:label][]
            label in ("95% upper limit", "99.7% upper limit") || continue
            @test only(entry.elements).attributes[:linestyle][] ==
                (label == "95% upper limit" ? :dash : :solid)
            @test only(entry.elements).attributes[:alpha][] == 1
        end
        band = only(p for p in ax.scene.plots if p isa Nereus.Makie.Band)
        lower, upper = band[1][], band[2][]
        top = ax.limits[][2][2]
        for i in (1, 2, 4), j in (3i-2, 3i-1)
            @test lower[j][2] == limits[i]
            @test upper[j][2] == top
            @test upper[j][2] > lower[j][2]
        end
        @test all(q -> isnan(q[2]), lower[4*3-5:4*3-3])
        values, ticklabels = Nereus.Makie.get_ticks(ax.xticks[], log10,
            Nereus.Makie.automatic, 1., 10000.)
        @test values == [1., 10., 100., 1000., 10000.]
        @test _tick_label_text.(ticklabels) == ["10^{0}", "10^{1}", "10^{2}", "10^{3}", "10^{4}"]
        @test !any(occursin("×"), _tick_label_text.(ticklabels))
    end
    # No sparse key when all occupied bins reach the threshold; shade=false
    # omits only the excluded-region key and polygon.
    fig = plot_detection_limits(res; sparse_threshold = 20, shade = false)
    ax = only(c for c in fig.content if c isa Axis)
    legend = _test_legend_inside(fig, ax)
    @test !any(p -> p isa Nereus.Makie.Band, ax.scene.plots)
    @test [e.attributes[:label][] for (_, group) in legend.entrygroups[] for e in group] ==
          ["90% upper limit"]
end

@testset "K and mass detection-limit axes choose labels from visible decades" begin
    res = DetectionLimitResult([2., 20.], [1., 10., 100.], [5., 10.],
        [50, 50], 0.95, 1, 1., 100., [1., 2.], [2., 4.], [50, 50],
        Float64[], Float64[], 10)
    for quantity in (:K, :mass), (lo, hi) in
        ((300., 4e4), (1e-3, 2.), (4., 40.), (1.2, 3.), (0.5, 500.), (10., 12.), (1e-5, 1e9))
        fig = plot_detection_limits(res; quantity, K_min = lo, K_max = hi,
                                    M_min = lo, M_max = hi)
        ax = only(c for c in fig.content if c isa Axis)
        _test_log_minor_ticks(ax, :x)
        _test_log_minor_ticks(ax, :y)
        for dimension in (:x, :y)
            tickspec = getproperty(ax, Symbol(dimension, :ticks))[]
            _test_log_tick_labels(tickspec)
            _, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, lo, hi)
            @test !any(occursin("×"), _tick_label_text.(labels))
        end
        for tickspec in (ax.yticks[],)
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, lo, hi)
            ndecades = floor(Int, log10(hi)) - ceil(Int, log10(lo)) + 1
            @test length(values) >= (ndecades >= 2 ? 2 : 3)
            @test length(labels) == length(values)
            @test all(!isempty ∘ string, labels)
            @test all(v -> lo <= v <= hi, values)
            @test issorted(values) && allunique(values)
            if (lo, hi) == (4., 40.)
                @test values == [5., 10., 20.]
            elseif (lo, hi) == (0.5, 500.)
                @test values == [1., 10., 100.]
            elseif (lo, hi) == (300., 4e4)
                @test values == [1000., 10000.]
                @test _tick_label_text.(labels) == ["10^{3}", "10^{4}"]
            elseif (lo, hi) == (1e-3, 2.)
                @test _tick_label_text.(labels) ==
                    ["10^{−3}", "10^{−2}", "10^{−1}", "10^{0}"]
            end
        end
    end
end

@testset "log tick density follows the visible span" begin
    @test first(Nereus._log_ticks(0.8, 3.2)) == [1., 2., 3.]
    @test first(Nereus._log_ticks(3.5, 8.5)) == [4., 5., 6., 7., 8.]
    wide, _ = Nereus._log_ticks(1e-8, 1e8)
    @test wide == 10. .^ (-6:3:6)
    @test all(isinteger, log10.(wide))
    @test all(v -> 1e-8 <= v <= 1e8, wide)
    # Fewer than three representable values must not repeat ticks or hang the
    # formatter while it searches for distinguishing decimal places.
    lo, hi = 1.01, nextfloat(1.01)
    values, labels = Nereus._log_ticks(lo, hi)
    @test allunique(values)
    @test all(v -> lo <= v <= hi, values)
    @test length(unique(labels)) == length(values)
    @test Nereus._log_ticklabels([1., 1., 2.]) == ["1", "1", "2"]
end

@testset "mass and msini detectability axes use readable log ticks" begin
    for quantity in (:mass, :msini)
        res = DetectabilityResult([10., 20.], [5., 15., 25.],
            [5., 10.], [4., 8., 12.], [0.1 0.6; 0.2 0.8], [7., 8.],
            25., quantity, -10., 1)
        fig = plot_detectability(res)
        ax = only(c for c in fig.content if c isa Axis)
        @test !occursin('_', _plot_label_text(ax.ylabel[]))
        _test_log_minor_ticks(ax, :x)
        _test_log_minor_ticks(ax, :y)
        for tickspec in (ax.xticks[], ax.yticks[])
            _test_log_tick_labels(tickspec)
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, 4., 40.)
            @test values == [5., 10., 20.]
            @test length(labels) == length(values)
        end
    end
end

@testset "time legends sample actual observations" begin
    for times in (Float64[], [2.0], [2.0, 1.0], [5.0, 2.0, 2.0, 1.0, 4.0])
        style = Nereus._time_legend_style(times)
        @test length(style.color) == min(3, length(unique(times)))
        @test length(style.points) == length(style.color)
        @test all(in(times), style.color)
    end
end

@testset "occupancy colour encodes only active noise state" begin
    ch = Chains(reshape([0., 1., 1., 2., 0., 1., 0., 1.], 4, 2, 1),
                [:n_planets, :noise_active_1])
    checkbars(fig) = begin
        bars = [p for a in fig.content if a isa Axis for p in a.scene.plots if p isa BarPlot]
        @test !isempty(bars)
        @test all(p -> p.color[] == only(Nereus.cool_pastel(1)), bars)
    end
    checkraster(fig) = begin
        cb = only(c for c in fig.content if c isa Colorbar)
        @test cb.label[] == "Noise model active"
        @test cb.ticks[] == ([0.0, 1.0], ["Off", "On"])
        raster = only(p for a in fig.content if a isa Axis for p in a.scene.plots if p isa Heatmap)
        @test raster.colorrange[] == cb.limits[]
    end
    fig = plot_transdim_occupancy(ch; noise_labels = ["GP"])
    checkbars(fig)
    checkraster(fig)
    mktempdir() do dir
        figs = plot_transdim_occupancy(ch; noise_labels = ["GP"], split = true,
                                       output = joinpath(dir, "occupancy.png"))
        @test length(figs) == 4
        checkbars(figs[1]); checkbars(figs[2]); checkraster(figs[4])
    end
end

@testset "ladder colours explain a third quantity or use one colour" begin
    L = LadderHistory([1.0 0.4 0.1; 1.0 0.3 0.1; 1.0 0.2 0.1],
                      fill(0.3, 3, 2), fill(0.1, 3, 2), [-1.0, -3.0, -8.0], 1)
    rates = plot_ladder_rates(L)
    for ax in (c for c in rates.content if c isa Axis)
        _test_log_minor_ticks(ax, :x)
        ax.yscale[] === log10 && _test_log_minor_ticks(ax, :y)
        for (scale, tickspec) in ((ax.xscale[], ax.xticks[]), (ax.yscale[], ax.yticks[]))
            scale === log10 || continue
            _test_log_tick_labels(tickspec)
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, 4., 40.)
            @test values == [5., 10., 20.]
            @test length(labels) == length(values)
        end
    end
    cbs = [c for c in rates.content if c isa Colorbar]
    @test length(cbs) == 1
    if length(cbs) == 1
        cb = only(cbs)
        @test cb.label[] == "Ladder rung (cold → hot)"
        @test cb.ticks[] == collect(1:3)
    end
    beta = plot_beta_ladder(L)
    for p in [p for a in beta.content if a isa Axis for p in a.scene.plots
              if p isa Scatter || p isa LineSegments]
        @test p.color[] == only(Nereus.cool_pastel(1))
    end
end

# Independent rectangle/segment test in displayed coordinates. In particular,
# endpoints outside the box must not hide a line crossing its interior.
function _legend_test_segment_hit(box, a, b)
    all(isfinite, a) && all(isfinite, b) || return false
    tlo, thi = 0.0, 1.0
    for d in 1:2
        delta = b[d] - a[d]
        if iszero(delta)
            box[d][1] <= a[d] <= box[d][2] || return false
        else
            ts = sort([(box[d][1] - a[d]) / delta, (box[d][2] - a[d]) / delta])
            tlo, thi = max(tlo, ts[1]), min(thi, ts[2])
            tlo <= thi || return false
        end
    end
    return true
end

function _test_legend_clear(fig, ax)
    legend = _test_legend_inside(fig, ax)
    bounds, viewport = legend.layoutobservables.computedbbox[], ax.scene.viewport[]
    lim = ax.finallimits[]
    scales = (ax.xscale[], ax.yscale[])
    # Work in scaled data units, converting the actual legend pixel bounds.
    box = ntuple(2) do d
        lo, hi = scales[d](lim.origin[d]), scales[d](lim.origin[d] + lim.widths[d])
        fractions = (bounds.origin[d] .+ (0, bounds.widths[d]) .- viewport.origin[d]) ./ viewport.widths[d]
        getproperty(ax, d == 1 ? :xreversed : :yreversed)[] && (fractions = 1 .- fractions)
        extrema(lo .+ fractions .* (hi - lo))
    end
    transform(q) = ntuple(d -> q[d] > 0 || scales[d] === identity ? scales[d](q[d]) : NaN, 2)
    inside(q) = all(d -> box[d][1] <= q[d] <= box[d][2], 1:2)
    for plot in ax.scene.plots
        if plot isa Nereus.Makie.Scatter
            @test !any(inside ∘ transform, plot[1][])
        elseif plot isa Nereus.Makie.Lines
            points = transform.(plot[1][])
            @test !any(_legend_test_segment_hit(box, a, b) for (a, b) in zip(points, points[2:end]))
        elseif plot isa Nereus.Makie.VLines || plot isa Nereus.Makie.HLines
            points = plot.points[]  # these endpoints have already been scaled
            @test !any(_legend_test_segment_hit(box, points[i], points[i+1])
                       for i in 1:2:(length(points)-1))
        elseif plot isa Nereus.Makie.Band
            lower, upper = transform.(plot[1][]), transform.(plot[2][])
            for points in (lower, upper)
                @test !any(_legend_test_segment_hit(box, a, b) for (a, b) in zip(points, points[2:end]))
            end
            # Shared bin caps lie inside the filled union. At a shared edge,
            # only the exposed step-height difference is a shading boundary.
            finite = map(q -> all(isfinite, q), lower)
            for i in eachindex(lower)
                finite[i] || continue
                if i == 1 || !finite[i-1]
                    previous = findprev(identity, finite, i-1)
                    shared = previous !== nothing && lower[previous][1] == lower[i][1]
                    shared || @test !_legend_test_segment_hit(box, lower[i], upper[i])
                end
                if i == length(lower) || !finite[i+1]
                    following = findnext(identity, finite, i+1)
                    if following !== nothing && lower[following][1] == lower[i][1]
                        @test !_legend_test_segment_hit(box, lower[i], lower[following])
                        @test !_legend_test_segment_hit(box, upper[i], upper[following])
                    else
                        @test !_legend_test_segment_hit(box, lower[i], upper[i])
                    end
                end
            end
        end
    end
    return legend
end

@testset "legends clear short-period-high AS_ONLY and joint limits" begin
    edges = [1., 3., 10., 30., 100., 1000., 10000.]
    centers = sqrt.(edges[1:end-1] .* edges[2:end])
    for implied in (true, false), variant in (:mass, :mass_zoom, :K)
        outer = implied ? [90., 70., 25., 8., 4., 3.] : [3., 4., 8., 25., 70., 90.]
        # Occupy the other three corners; short-period limits cross the old
        # point-density choice in the upper left, including far from bin centres.
        ps = vcat(fill(1.1, 80), fill(9000., 160))
        ms = vcat(fill(0.15, 160), fill(100., 80))
        res = DetectionLimitResult(centers, edges, outer, fill(60, 6),
            0.997, 1, 1., 10000., 0.65 .* outer, outer, fill(60, 6), ps, ms, 10, implied)
        bounds = variant === :mass_zoom ? (; M_min = 1., M_max = 110.) : (;)
        fig = plot_detection_limits(res; quantity = variant === :K ? :K : :mass, bounds...)
        ax = only(c for c in fig.content if c isa Axis)
        _test_legend_clear(fig, ax)
    end
end

@testset "inside legends avoid crossing lines and make room when necessary" begin
    for reverse in (false, true)
        fig = Nereus.Figure(size = (700, 450))
        ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, yreversed = reverse)
        Nereus.xlims!(ax, 1., 100.)
        Nereus.ylims!(ax, 1., 123.)
        ax.yreversed[] = reverse
        # These span every candidate box although no endpoint lies in a box.
        for y in 10. .^ range(0, log10(123.); length = 40)
            Nereus.lines!(ax, [1., 100.], [y, y]; label = y == 1 ? "Limit" : nothing)
        end
        Nereus.scatter!(ax, [1.1, 90.], [1.1, 90.]; label = "Samples")
        # Clipped samples must not drag a deliberate zoom down to their scale
        # merely to make legend room; neither outlier is visible in this view.
        Nereus.scatter!(ax, [50., 1e8], [1e-12, 1e-20])
        Nereus._inside_legend!(ax; labelsize = 13)
        _test_legend_clear(fig, ax)
        lim = ax.finallimits[]
        @test lim.origin[2] < 1
        @test lim.origin[2] > 0.05
        @test ax.limits[][2][2] == 123.
        @test ax.yreversed[] == reverse
    end
end

@testset "inside legends try mid-edges before changing the range" begin
    fig = Nereus.Figure(size = (700, 450))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10)
    Nereus.xlims!(ax, 1., 100.)
    Nereus.ylims!(ax, 1., 100.)
    near, far = 10.0^0.12, 10.0^1.88
    Nereus.scatter!(ax, [near, near, far, far], [near, far, near, far];
                    label = "Posterior samples", markersize = 3)
    legend = Nereus._inside_legend!(ax; labelsize = 13)
    _test_legend_clear(fig, ax)
    @test legend.halign[] === :center || legend.valign[] === :center
    @test ax.limits[] == ((1., 100.), (1., 100.))
    Nereus.resize!(fig.scene, 500, 400)
    _test_legend_clear(fig, ax)
    @test ax.limits[] == ((1., 100.), (1., 100.))
end

@testset "shading boundaries count even without a limit line" begin
    fig = Nereus.Figure(size = (700, 450))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10)
    Nereus.xlims!(ax, 1., 100.)
    Nereus.ylims!(ax, 1., 100.)
    Nereus.band!(ax, [1., 100.], [70., 70.], [100., 100.]; label = "Excluded region")
    Nereus.scatter!(ax, [1.3, 75., 75.], [1.3, 1.3, 75.]; label = "Samples")
    Nereus._inside_legend!(ax; labelsize = 13)
    _test_legend_clear(fig, ax)
end

@testset "shared fill caps do not obstruct clear legend positions" begin
    res = DetectionLimitResult([2., 20., 200., 2000.],
        [1., 10., 100., 1000., 10000.], fill(5., 4), fill(60, 4),
        0.997, 1, 1., 10000.)
    fig = plot_detection_limits(res)
    ax = only(c for c in fig.content if c isa Axis)
    legend = _test_legend_clear(fig, ax)
    @test legend.halign[] == :right && legend.valign[] == :top
    @test ax.limits[][2] == (2.5, 10.)
end

@testset "inside legends include posterior reference lines" begin
    fig = Nereus.Figure(size = (700, 450))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10)
    Nereus.xlims!(ax, 1., 100.)
    Nereus.ylims!(ax, 1., 100.)
    Nereus.vlines!(ax, [75.]; label = "Mean")
    Nereus.hlines!(ax, [75.]; label = "Reference")
    Nereus.scatter!(ax, [1.3, 75.], [1.3, 1.3]; label = "Samples")
    Nereus._inside_legend!(ax; labelsize = 13)
    _test_legend_clear(fig, ax)
end
