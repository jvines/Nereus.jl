# RV error bars read: each in its point's own colour, opaque (no alpha unless the
# user passes `point_alpha`), 2.5 px with whiskers, under a 10 px marker with a thin
# black stroke. They were thin (1.75 px) under 13 px markers that a data-count
# alpha (0.4/0.6/0.9) also faded, so readers saw RVs without error bars.
using Nereus, Test, Random, MCMCChains
using CairoMakie: Figure, Axis
const _MKE = Nereus.CairoMakie.Makie

function _plots_of(fig, T)
    out = Any[]
    visit(p) = (p isa T && push!(out, p); foreach(visit, p.plots))
    for ax in filter(c -> c isa Axis, fig.content), p in ax.scene.plots
        visit(p)
    end
    return out
end

# the colour a plot was given (a Colorant, or the per-point values of a colormap)
_col(p) = (c = p.color[]; c isa Tuple ? c[1] : c)

# same colour: one Colorant, or the same per-point colormap values (bars carry
# them as Float64, markers as Float32)
_samecol(a, b) = a isa AbstractVector && b isa AbstractVector ?
    length(a) == length(b) && all(isapprox.(Float64.(a), Float64.(b); rtol = 1e-6)) :
    isequal(a, b)

# Every error bar opaque (or at `alpha`), whiskered, 2.5 px, in a colour some
# marker of the same axis carries; every data marker 10 px with a 0.7 px stroke
# at the same alpha. Data markers are the axis's own scatters (Errorbars draws
# its whiskers as a scatter of its own).
function _check_rv_errorbars(fig; alpha = 1.0)
    for ax in filter(c -> c isa Axis, fig.content)
        ebs = Any[]; scs = Any[]
        visit(p) = p isa _MKE.Errorbars ? push!(ebs, p) :
                   p isa _MKE.Scatter ? push!(scs, p) : foreach(visit, p.plots)
        foreach(visit, ax.scene.plots)
        isempty(ebs) && continue
        mcols = [_col(s) for s in scs]
        for p in ebs
            @test p.alpha[] == alpha
            @test p.whiskerwidth[] == Nereus.RV_ERRBAR.whiskerwidth > 0
            @test p.linewidth[] == Nereus.RV_ERRBAR.linewidth == 2.5
            @test any(c -> _samecol(_col(p), c), mcols)
            # whiskers: no marker stroke (the theme's would box them in black)
            @test all(c -> !(c isa _MKE.Scatter) || c.strokewidth[] == 0, p.plots)
        end
        for s in scs
            @test all(==(Nereus.RV_MARKERSIZE), s.markersize[])
            @test s.strokewidth[] ≈ Nereus.RV_MARKER_STROKE
            @test s.alpha[] == alpha
        end
    end
    @test !isempty(_plots_of(fig, _MKE.Errorbars))
end

@testset "RV error bars: marker colour, opaque" begin
    @test Nereus.RV_MARKERSIZE == 10 && Nereus.RV_MARKER_STROKE == 0.7
    @test Nereus._pt_alpha(nothing) == 1.0
    @test Nereus._pt_alpha(nothing, 0.3) == 0.3        # Gaia RVS alpha, when asked for
    @test Nereus._pt_alpha(0.5, 1.0) == 0.5

    rng = MersenneTwister(11)
    n = 1200          # past the old 0.4 data-count alpha threshold
    t = sort(2459000 .+ 200 .* rand(rng, n))
    inst = [isodd(i) ? 1 : 2 for i in 1:n]
    P, K = 7.3, 20.0
    rv = K .* sin.(2π .* (t .- 2459000) ./ P) .+ randn(rng, n)
    data = Data(; t_rv = t, rv = rv, rv_err = fill(10.0, n), rv_inst = inst)
    params = Params(; max_kplanet = 1, planet_modes = [Nereus.RV_ONLY],
                      instruments = InstrumentConfig(rv = ["A", "B"]), data = data)
    nm = params.layout.unfrozen_names
    base = Dict{String, Float64}(x => 0.0 for x in nm)
    for x in nm
        startswith(x, "P_") && (base[x] = P)
        startswith(x, "K_") && (base[x] = K)
        startswith(x, "sigma_") && (base[x] = 1.0)
    end
    cols = vcat(Symbol.(nm), [:lp])
    arr = zeros(30, length(cols), 1)
    for i in 1:30
        arr[i, 1:length(nm), 1] = [base[x] + 1e-6 * randn(rng) for x in nm]
        arr[i, end, 1] = -0.1 * i
    end
    chains = Chains(arr, cols)
    @testset "fold, color_by = $cb" for cb in (:instrument, :bjd)
        _check_rv_errorbars(Nereus.plot_rv_phasefold(chains, params, data; n_draws = 20, color_by = cb))
        _check_rv_errorbars(Nereus.plot_rv_phasefold(chains, params, data; n_draws = 20, color_by = cb,
                                                     point_alpha = 0.5); alpha = 0.5)
    end
    @testset "time series" begin
        _check_rv_errorbars(Nereus.plot_rv_timeseries(chains, params, data))
        _check_rv_errorbars(Nereus.plot_rv_timeseries(chains, params, data; point_alpha = 0.5);
                            alpha = 0.5)
    end
    @test :point_alpha in Nereus._kwarg_names(Nereus.plot_rv_phasefold_astrom_sky)
    @test :point_alpha in Nereus._kwarg_names(Nereus.plot_rv_activity_corr)

    @testset "RM" begin
        Tc = 2459000.3
        tr = collect(range(Tc - 0.2, Tc + 0.2; length = 40)); m = length(tr)
        d = Data(; t_rv = tr, rv = zeros(m), rv_err = fill(3.0, m),
                   rv_inst = [isodd(i) ? 1 : 2 for i in 1:m])
        pr = Params(; parametrization = ParametrizationConfig(time = :Tc), max_kplanet = 1,
                      planet_modes = [Nereus.RVPM_RM], instruments = InstrumentConfig(rv = ["A", "B"]),
                      data = d, M_s = 1.0, R_s = 1.0)
        val = Dict("P_k1" => 3.5, "K_k1" => 30.0, "Tc_k1" => Tc, "b_k1" => 0.3, "rr_k1" => 0.1,
                   "lambda_k1" => 0.5, "gamma_A" => 0.0, "gamma_B" => 0.0, "sigma_A" => 1.0,
                   "sigma_B" => 1.0, "rho_circ_k1" => 1.4, "eta_k1" => 0.0,
                   "v_sin_i_star" => 5000.0)
        nr = pr.layout.unfrozen_names
        ar = zeros(30, length(nr) + 1, 1)
        for i in 1:30
            ar[i, 1:length(nr), 1] = [val[x] + 1e-6 * randn(rng) for x in nr]
            ar[i, end, 1] = -0.1 * i
        end
        _check_rv_errorbars(Nereus.plot_rm(Chains(ar, vcat(Symbol.(nr), [:lp])), pr, d; n_draws = 20))
    end

    # The activity panels draw RV error bars through the same helper, in colour.
    src = f -> read(joinpath(pkgdir(Nereus), "src", "plotting", f), String)
    for f in ("activity_gp_plots.jl", "activity_corr_plots.jl")
        calls = [m.match for m in eachmatch(r"errorbars!\([^;]*;[^)]*\)", src(f))]
        @test !isempty(calls)
        @test all(c -> occursin("color", c), calls)
        @test !occursin(r"(?<!_rv_)errorbars!\(", src(f))
    end
end
