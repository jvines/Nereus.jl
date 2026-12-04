using Nereus, Test, MCMCChains

const _ExcludeAuxMakie = Nereus.CairoMakie.Makie

_exclude_aux_axes(fig) = [ax for ax in fig.content if ax isa _ExcludeAuxMakie.Axis]
_exclude_aux_series(ax, kind) = [p for p in ax.scene.plots if p isa kind]
function _exclude_aux_yspan(ax)
    lo, hi = _ExcludeAuxMakie.yautolimits(ax)
    return hi - lo
end

function _exclude_aux_with(f, keys)
    excluded = Nereus.PLOT_EXCLUDE_INSTRUMENTS
    old = excluded[]
    excluded[] = Set(keys)
    try
        return f()
    finally
        excluded[] = old
    end
end

@testset "activity correlations retain full-data fits for hidden instruments" begin
    x = collect(range(-1.0, 1.0; length = 24))
    t_rv = 2_460_000.0 .+ collect(1.0:48.0)
    rv_inst = vcat(fill(1, 24), fill(2, 24))
    rv = vcat(5 .* x, 2 .* x)
    rv[36] = 20_000.0
    data = Data(; t_rv, rv, rv_err = ones(48), rv_inst,
                 indicators = Dict("bis" => vcat(x, x)))
    rv_names = ["HARPS", "GAIA_RVS"]
    params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[], data,
                    instruments = InstrumentConfig(rv = rv_names), stability = :none)
    names = params.layout.unfrozen_names
    row = [startswith(name, "sigma_") ? 1.0 : 0.0 for name in names]
    chains = Chains(repeat(reshape(row, 1, :, 1), 4, 1, 1), Symbol.(names))
    make_plot() = plot_rv_activity_corr(chains, params, data; subtract_gp = false,
                                       n_samples = 128)

    full = _exclude_aux_with(make_plot, String[])
    partial = _exclude_aux_with(make_plot, ["GAIA_RVS"])
    hidden = _exclude_aux_with(make_plot, rv_names)
    @test length(full) == length(partial) == length(hidden) == 2
    M = _ExcludeAuxMakie
    fit_series(ax) = ([p[1][] for p in _exclude_aux_series(ax, M.Lines)],
                      [(p[1][], p[2][]) for p in _exclude_aux_series(ax, M.Band)])
    @test count(c -> c isa M.Colorbar, first(partial).content) == 1
    partial_axes = _exclude_aux_axes(first(partial))
    for (a, b) in zip(_exclude_aux_axes(first(full)), partial_axes)
        @test only(_exclude_aux_series(a, M.Scatter))[1][] == only(_exclude_aux_series(b, M.Scatter))[1][]
        @test fit_series(a) == fit_series(b)
        @test a.limits[] == b.limits[]
    end
    for (j, figs) in ((2, partial), (1, hidden), (2, hidden))
        j <= length(figs) || continue
        @test all(c -> !(c isa M.Colorbar || c isa M.Legend), figs[j].content)
        old_axes = _exclude_aux_axes(full[j])
        new_axes = _exclude_aux_axes(figs[j])
        @test length(old_axes) == length(new_axes) == 2
        for (old, new) in zip(old_axes, new_axes)
            @test fit_series(new) == fit_series(old)
            @test new.limits[][2] === nothing
            for kind in (M.Scatter, M.Errorbars, M.Text)
                @test isempty(_exclude_aux_series(new, kind))
            end
            if j == 2
                @test _exclude_aux_yspan(new) < last(old.limits[][2]) - first(old.limits[][2])
            end
        end
    end
end

@testset "PPC residual plots exclude the named instruments" begin
    t = [2_460_000.0, 2_460_001.0, 2_460_002.0, 2_460_003.0]
    inst = [1, 2, 1, 2]
    residuals = [0.5, 10_000.0, -0.5, -10_000.0]
    σ = fill(0.25, 4)
    acf = [1.0, -0.12]
    lags = [0.0, 1.0]
    f64 = Dict{Int, Float64}()
    ints = Dict{Int, Int}()
    ppc = PPCResult(3, true, t, inst, residuals, residuals, σ, σ,
                    f64, ints, f64, Float64[], nothing, lags, acf,
                    true, t, inst, residuals, residuals, σ, σ,
                    f64, ints, f64, Float64[], lags, acf, Dict{String, Any}())
    original_residuals = copy(residuals)
    original_inst = copy(inst)

    make_plot() = plot_ppc(ppc; rv_names = ["HARPS", "GAIA_RVS"],
                          pm_names = ["TESS", "LCO"])
    full = _exclude_aux_with(make_plot, String[])
    filtered = _exclude_aux_with(make_plot, ["GAIA_RVS", "LCO"])
    hidden = _exclude_aux_with(make_plot, ["HARPS", "GAIA_RVS", "TESS", "LCO"])
    all_axes = _exclude_aux_axes(full)
    visible_axes = _exclude_aux_axes(filtered)
    hidden_axes = _exclude_aux_axes(hidden)
    for i in (1, 3)
        scatter_all = _exclude_aux_series(all_axes[i], _ExcludeAuxMakie.Scatter)
        scatter_visible = _exclude_aux_series(visible_axes[i], _ExcludeAuxMakie.Scatter)
        @test length(scatter_all) == 2
        @test only(scatter_visible)[1][] == first(scatter_all)[1][]
        @test length(_exclude_aux_series(visible_axes[i], _ExcludeAuxMakie.Errorbars)) == 1
        @test isempty(_exclude_aux_series(hidden_axes[i], _ExcludeAuxMakie.Scatter))
        @test _exclude_aux_yspan(visible_axes[i]) < _exclude_aux_yspan(all_axes[i])
    end
    series(ax) = only(_exclude_aux_series(ax, _ExcludeAuxMakie.ScatterLines))[1][]
    for i in (2, 4)
        @test series(visible_axes[i]) == series(all_axes[i]) == series(hidden_axes[i])
    end
    @test ppc.rv_resid_med == ppc.phot_resid_med == original_residuals
    @test ppc.rv_inst == ppc.phot_inst == original_inst
end

@testset "transit gallery keeps the model grid when instrument cadences are hidden" begin
    P, Tc = 3.5, 2_450_010.0
    t_phot = vcat(Tc .+ range(-0.1, 0.1; length = 10),
                  Tc + P .+ range(-0.1, 0.1; length = 10))
    phot_inst = vcat(repeat([1, 2], 5), fill(2, 10))
    flux = [i == 1 ? 1.0 : 1.5 for i in phot_inst]
    data = Data(; t_phot, flux, flux_err = fill(1e-3, 20), phot_inst, t_ref = Tc)
    params = Params(; max_kplanet = 1, planet_modes = [PM_ONLY],
                    instruments = InstrumentConfig(pm = ["TESS", "LCO"]), data,
                    parametrization = ParametrizationConfig(time = :Tc), M_s = 1.0,
                    R_s = 1.0, stability = :none)
    theta = Theta{Float64}(params)
    for (name, value) in ("P_k1" => P, "Tc_k1" => Tc, "sesinw_k1" => 0.1,
                          "secosw_k1" => 0.2, "b_k1" => 0.3, "rr_k1" => 0.1,
                          "q1_TESS" => 0.3, "q2_TESS" => 0.2,
                          "q1_LCO" => 0.3, "q2_LCO" => 0.2)
        set_param!(theta, name, value)
    end
    ix = params.layout.name_to_idx
    names = sort!(collect(keys(ix)))
    row = [theta.values[ix[name]] for name in names]
    chains = Chains(repeat(reshape(row, 1, :, 1), 4, 1, 1), Symbol.(names))
    make_plot() = plot_transit_overlay_fit(chains, params, data)
    full = _exclude_aux_axes(_exclude_aux_with(make_plot, String[]))
    filtered = _exclude_aux_axes(_exclude_aux_with(make_plot, ["LCO"]))
    @test length(full) == length(filtered) == 2
    model(ax) = only(_exclude_aux_series(ax, _ExcludeAuxMakie.Lines))[1][]
    for k in 1:2
        @test model(filtered[k]) == model(full[k])
        @test _exclude_aux_yspan(filtered[k]) < _exclude_aux_yspan(full[k])
    end
    @test length(only(_exclude_aux_series(filtered[1], _ExcludeAuxMakie.Scatter))[1][]) == 5
    @test isempty(_exclude_aux_series(filtered[2], _ExcludeAuxMakie.Scatter))
    @test data.flux == flux && data.phot_inst == phot_inst

    @testset "O−C hides epochs measured solely by the excluded instrument" begin
        make_oc() = plot_ttv_oc(chains, data, params; planet_b_k = 0,
                                tcs_predicted = [Tc, Tc + P], ngrid = 21)
        points(fig) = only(_exclude_aux_series(only(_exclude_aux_axes(fig)),
                                               _ExcludeAuxMakie.Scatter))[1][]
        full_points = points(_exclude_aux_with(make_oc, String[]))
        filtered_points = points(_exclude_aux_with(make_oc, ["LCO"]))
        @test length(full_points) == 2
        @test filtered_points == full_points[1:1]
    end

    @testset "photometry plots render with all observations hidden" begin
        _exclude_aux_with(["TESS", "LCO"]) do
            @test plot_pm_timeseries(chains, params, data) === nothing
            @test plot_pm_phasefold(chains, params, data; bin = true) === nothing
        end
    end
end
