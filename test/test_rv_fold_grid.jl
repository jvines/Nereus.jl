using Nereus, Test, MCMCChains
using CairoMakie: Axis

function _foldgrid_fixture(; e=0.9, w=1.86, binary=false)
    t = collect(range(2_455_000.0, 2_460_000.0; length=24))
    data = Data(; t_rv=t, rv=zeros(length(t)), rv_err=fill(2.0, length(t)),
                  rv_inst=ones(Int, length(t)),
                  rv_comp=binary ? [isodd(i) ? 1 : 2 for i in eachindex(t)] : ones(Int, length(t)))
    params = Params(; parametrization=ParametrizationConfig(time=:Tc), max_kplanet=1,
                      planet_modes=[binary ? Nereus.BINARY_RV : RV_ONLY],
                      instruments=InstrumentConfig(rv=["HARPS"]), data=data, M_s=1.0)
    vals = Dict("P_k1" => 2378.0, "Tc_k1" => 2_457_000.0,
                "sesinw_k1" => sqrt(e) * sin(w), "secosw_k1" => sqrt(e) * cos(w),
                "gamma_HARPS" => 0.0, "sigma_HARPS" => 1.0)
    merge!(vals, binary ? Dict("K_A_k1" => 300.0, "K_B_k1" => 450.0) : Dict("K_k1" => 300.0))
    theta = Theta{Float64}(params)
    for (name, value) in vals
        set_param!(theta, name, value)
    end
    data.rv .= rv_predictions(theta, data)[1]
    nm = params.layout.unfrozen_names
    arr = zeros(3, length(nm) + 1, 1)
    for i in 1:3
        arr[i, 1:end-1, 1] .= [vals[name] for name in nm]
        arr[i, findfirst(==("Tc_k1"), nm), 1] += (i - 1) * 0.1
        arr[i, end, 1] = -0.01 * i
    end
    return params, data, theta, Chains(arr, vcat(Symbol.(nm), [:lp]))
end

@testset "RV fold grid resolves eccentric periastron" begin
    # Rotate periastron across the conjunction-centred phase seam as well.
    for w in (0.0, 1.86, -π/2, π)
        params, data, theta, chains = _foldgrid_fixture(; w)
        ph = Nereus._rv_fold_phase_grid(theta, 1)
        @test issorted(ph) && allunique(ph)
        @test first(ph) == -0.5 && last(ph) == 0.5
        @test 1000 < length(ph) <= 6000
        e, omega = planet_e_w(theta, 1)
        # Independent phase -> anomaly conversion, including the cyclic gap.
        Mc = -2π * Nereus.tc_to_tp(0.0, 1.0, e, omega)
        f = sort([mod(Nereus.true_anomaly(kepler_solve(Mc + 2π * p, e), e), 2π) for p in ph])
        @test maximum(diff(vcat(f, first(f) + 2π))) <= deg2rad(0.5) + 1e-10
        peri = mod(-Mc / (2π) + 0.5, 1.0) - 0.5
        @test minimum(abs.(ph .- peri)) < 1e-12
    end

    params, data, theta, chains = _foldgrid_fixture()
    ph = Nereus._rv_fold_phase_grid(theta, 1)
    uniform = collect(range(-0.5, 0.5; length=1000))
    P, t0 = planet_P(theta, 1), Nereus._fold_epoch(theta, data, 1)
    peri = only(Nereus.phase_fold([Nereus._planet_Tp(theta, data, 1)], P, t0))
    function peri_curvature(grid)
        y = Nereus.compute_rv_model_planet(theta, data, t0 .+ grid .* P, 1)
        mask = abs.(grid .- peri) .< 0.01
        return maximum(abs, diff(diff(y[mask])))
    end
    @test peri_curvature(ph) < peri_curvature(uniform)

    # Compare the actual polyline error at common oracle phases as well:
    # unscaled second differences alone depend on the grid spacing.
    oracle_ph = collect(range(peri - 0.01, peri + 0.01; length=2001))
    oracle = Nereus.compute_rv_model_planet(theta, data, t0 .+ oracle_ph .* P, 1)
    function interpolation_error(grid)
        y = Nereus.compute_rv_model_planet(theta, data, t0 .+ grid .* P, 1)
        pred = map(oracle_ph) do p
            j = searchsortedlast(grid, p)
            a = (p - grid[j]) / (grid[j+1] - grid[j])
            return (1 - a) * y[j] + a * y[j+1]
        end
        return maximum(abs, pred .- oracle)
    end
    @test interpolation_error(ph) < interpolation_error(uniform)
end

@testset "RV fold grid preserves low-e curves" begin
    uniform = collect(range(-0.5, 0.5; length=1000))
    for e in (0.0, 0.05, 0.099)
        params, data, theta, chains = _foldgrid_fixture(; e)
        ph = Nereus._rv_fold_phase_grid(theta, 1)
        @test ph == uniform
        P, t0 = planet_P(theta, 1), Nereus._fold_epoch(theta, data, 1)
        y = Nereus.compute_rv_model_planet(theta, data, t0 .+ ph .* P, 1)
        old = Nereus.compute_rv_model_planet(theta, data, t0 .+ uniform .* P, 1)
        @test maximum(abs, y .- old) <= 1e-10
    end
end

@testset "RV fold curve and bands share the eccentric grid" begin
    params, data, theta, chains = _foldgrid_fixture()
    ref, pool = Nereus._fold_reference(chains, params, 1)
    ph = Nereus._rv_fold_phase_grid(ref, 1)
    fb = Nereus._fold_band(chains, params, data, ref, 1, pool, ph; n_draws=3)
    @test fb.t == fb.t0 .+ ph .* fb.P
    @test fb.line == Nereus.compute_rv_model_planet(ref, data, fb.t, 1)
    @test all(length(getfield(fb.band, k)) == length(ph) for k in propertynames(fb.band))
    # Restricting the same draws to the old shared phases leaves their values
    # unchanged: the adaptive grid changes evaluation density, not anchoring.
    uniform = collect(range(-0.5, 0.5; length=1000))
    idx = [searchsortedfirst(ph, p) for p in uniform]
    old = Nereus._fold_band(chains, params, data, ref, 1, pool, uniform; n_draws=3)
    @test fb.line[idx] == old.line
    for k in propertynames(fb.band)
        @test getfield(fb.band, k)[idx] == getfield(old.band, k)
    end

    fig = plot_rv_phasefold(chains, params, data; n_draws=3)
    ax = first(filter(c -> c isa Axis, fig.content))
    Mk = Nereus.CairoMakie.Makie
    line = only(p for p in ax.scene.plots if p isa Mk.Lines && length(p[1][]) == length(ph))
    bands = [p for p in ax.scene.plots if p isa Mk.Band]
    @test length(bands) == 3
    @test first.(Tuple.(line[1][])) ≈ ph
    for b in bands, side in 1:2
        @test first.(Tuple.(b[side][])) == first.(Tuple.(line[1][]))
    end
end

@testset "SB2 fold uses the eccentric grid for both components" begin
    params, data, theta, chains = _foldgrid_fixture(; binary=true)
    ref = Nereus._sb2_plot_theta(chains, params, 10.0)
    ph = Nereus._rv_fold_phase_grid(ref, 1)
    fig = plot_rv_phasefold(chains, params, data)
    ax = first(filter(c -> c isa Axis, fig.content))
    curves = [p for p in ax.scene.plots if p isa Nereus.CairoMakie.Makie.Lines]
    @test length(curves) == 2
    for line in curves
        @test first.(Tuple.(line[1][])) ≈ ph
    end
end
