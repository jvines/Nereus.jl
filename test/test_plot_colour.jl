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
        (5., 2e6, [10., 1000., 100000.], ["10^{1}", "10^{3}", "10^{5}"]),
        (4., 40., [5., 10., 20.], ["5", "10", "20"]),
        (15., 45., [20., 30., 40.], ["20", "30", "40"]),
        (1e8, 3e8, [1e8, 2e8, 3e8], ["10^{8}", "2.0×10⁸", "3.0×10⁸"]),
        (0.01, 100., [0.01, 0.1, 1., 10., 100.],
         ["10^{−2}", "10^{−1}", "10^{0}", "10^{1}", "10^{2}"]),
        (0.8, 3.2, [1., 2., 3.], ["1", "2", "3"]),
        (1e-8, 4e-8, [1e-8, 2e-8, 3e-8], ["10^{−8}", "2.0×10⁻⁸", "3.0×10⁻⁸"]))
        values, labels = Nereus.Makie.get_ticks(tickspec, log10,
            Nereus.Makie.automatic, lo, hi)
        @test values ≈ expected_values
        @test _tick_label_text.(labels) == expected_labels
    end
end

@testset "shared log tick labels preserve powers and readable numbers" begin
    _test_log_tick_labels(Nereus._log_ticks)
end

@testset "log formatting accepts RichText without inspecting its text" begin
    for ticks in ([1e-8, 2e-8, 3e-8], [1e8, 2e8, 3e8])
        numeric = [Nereus.rich("tick ", Nereus.superscript(string(i))) for i in 1:3]
        labels = Nereus._log_ticklabels(ticks, numeric)
        @test _tick_label_text(first(labels)) ==
            (first(ticks) < 1 ? "10^{−8}" : "10^{8}")
        @test labels[2] === numeric[2]
        @test labels[3] === numeric[3]
    end
    numeric = [Nereus.rich("label ", string(i)) for i in 1:3]
    @test Nereus._log_ticklabels([5., 10., 20.], numeric) == numeric
end

@testset "period ticks use powers alone while narrow y ranges stay readable" begin
    for (lo, hi, expected, labels) in (
        (1., 100., [1., 10., 100.], ["10^{0}", "10^{1}", "10^{2}"]),
        (0.01, 1., [0.01, 0.1, 1.], ["10^{−2}", "10^{−1}", "10^{0}"]),
        (4., 40., [10.], ["10^{1}"]))
        values, texts = Nereus.Makie.get_ticks(Nereus._period_ticks, log10,
            Nereus.Makie.automatic, lo, hi)
        @test values ≈ expected
        @test _tick_label_text.(texts) == labels
    end
    # A zoom containing no decade retains useful ticks rather than going blank.
    @test first(Nereus._period_ticks(15., 45.)) == [20., 30., 40.]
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

@testset "detection-limit y axes retain at least three readable values" begin
    res = DetectionLimitResult([2., 20.], [1., 10., 100.], [5., 10.],
        [50, 50], 0.95, 1, 1., 100., [1., 2.], [2., 4.], [50, 50],
        Float64[], Float64[], 10)
    for quantity in (:K, :mass), (lo, hi) in ((4., 40.), (1.2, 3.), (0.5, 500.), (10., 12.))
        fig = plot_detection_limits(res; quantity, K_min = lo, K_max = hi,
                                    M_min = lo, M_max = hi)
        ax = only(c for c in fig.content if c isa Axis)
        for tickspec in (ax.yticks[],)
            _test_log_tick_labels(tickspec)
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, lo, hi)
            @test length(values) >= 3
            @test length(labels) == length(values)
            @test all(!isempty ∘ string, labels)
            @test all(v -> lo <= v <= hi, values)
            @test issorted(values) && allunique(values)
            if (lo, hi) == (4., 40.)
                @test values == [5., 10., 20.]
            elseif (lo, hi) == (0.5, 500.)
                @test values == [1., 10., 100.]
            end
        end
    end
end

@testset "log tick density follows the visible span" begin
    @test first(Nereus._log_ticks(0.8, 3.2)) == [1., 2., 3.]
    @test first(Nereus._log_ticks(3.5, 8.5)) == [4., 5., 6., 7., 8.]
    wide, _ = Nereus._log_ticks(1e-8, 1e8)
    @test 3 <= length(wide) <= 6
    @test all(isinteger, log10.(wide))
    @test all(v -> 1e-8 <= v <= 1e8, wide)
end

@testset "mass and msini detectability axes use readable log ticks" begin
    for quantity in (:mass, :msini)
        res = DetectabilityResult([10., 20.], [5., 15., 25.],
            [5., 10.], [4., 8., 12.], [0.1 0.6; 0.2 0.8], [7., 8.],
            25., quantity, -10., 1)
        fig = plot_detectability(res)
        ax = only(c for c in fig.content if c isa Axis)
        @test !occursin('_', _plot_label_text(ax.ylabel[]))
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
