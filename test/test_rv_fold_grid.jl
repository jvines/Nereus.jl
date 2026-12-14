using Nereus, Test, MCMCChains
using CairoMakie: Axis
using Random, Statistics

# HD 205577-like shape posterior, with deliberately no measurements in the
# periastron gap. Both eccentricity and omega broaden the unresolved spike.
function _foldgrid_posterior(; nd=1201)
    rng = MersenneTwister(205577)
    params, data, theta, _ = _foldgrid_fixture(; e=0.9, w=π/2)
    nm = params.layout.unfrozen_names
    arr = zeros(nd, length(nm)+1, 1)
    tp = Nereus._planet_Tp(theta, data, 1)
    P = planet_P(theta, 1)
    data.t_rv .= tp .+ P .* vcat(range(-0.45, -0.06; length=12), range(0.06, 0.45; length=12))
    for i in 1:nd
        z = i == 1 ? zeros(5) : randn(rng, 5)
        e, w = clamp(0.9 + 0.025z[1], 0.8, 0.98), π/2 + deg2rad(20)*z[2]
        Pd = P * (1 + 0.005z[3])
        vals = Dict("P_k1"=>Pd, "Tc_k1"=>tp_to_tc(tp + 0.003P*z[4], Pd, e, w),
                    "K_k1"=>300*(1+0.03z[5]), "sesinw_k1"=>sqrt(e)*sin(w),
                    "secosw_k1"=>sqrt(e)*cos(w), "gamma_HARPS"=>0.0, "sigma_HARPS"=>1.0)
        arr[i, 1:end-1, 1] .= [vals[n] for n in nm]
        arr[i, end, 1] = -sum(abs2, z)/2
    end
    data.rv .= rv_predictions(theta, data)[1]
    return params, data, theta, Chains(arr, vcat(Symbol.(nm), :lp))
end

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
    @test fb.line == fb.band.median
    @test all(length(getfield(fb.band, k)) == length(ph) for k in propertynames(fb.band))
    # Restricting the same draws to the old shared phases leaves their values
    # unchanged: the adaptive grid changes evaluation density, not anchoring.
    uniform = collect(range(-0.5, 0.5; length=1000))
    idx = [searchsortedfirst(ph, p) for p in uniform]
    old = Nereus._fold_band(chains, params, data, ref, 1, pool, uniform; n_draws=3)
    @test fb.line[idx] == old.line
    for k in (:median, :lo1, :hi1)
        @test getfield(fb.band, k)[idx] == getfield(old.band, k)
    end
    # The outer edges are averaged over a phase window on each grid
    # (`_fold_smooth_tail`): the same to a percent of the band.
    wid = maximum(fb.band.hi3 .- fb.band.lo3)
    for k in (:lo2, :hi2, :lo3, :hi3)
        @test maximum(abs.(getfield(fb.band, k)[idx] .- getfield(old.band, k))) < 0.01 * wid
    end

    fig = plot_rv_phasefold(chains, params, data; n_draws=3)
    ax = first(filter(c -> c isa Axis, fig.content))
    Mk = Nereus.CairoMakie.Makie
    line = only(p for p in ax.scene.plots if p isa Mk.Lines)
    bands = [p for p in ax.scene.plots if p isa Mk.Band]
    @test length(bands) == 3
    @test all(p -> any(q -> isapprox(p,q; atol=1e-7), first.(Tuple.(line[1][]))), ph)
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

@testset "uncertain high-e periastron: resolved, smooth empirical quantiles" begin
    params, data, ref, chains = _foldgrid_posterior()
    pool = collect(1:size(chains, 1))
    fb = Nereus._fold_band(chains, params, data, ref, 1, pool,
                          Nereus._rv_fold_phase_grid(ref, 1); n_draws=length(pool), refine=true)
    # Quantiles of continuous curves step between adjacent phases by no more
    # than the steepest draw does: no wall at an uncertain periastron.
    lt = Nereus._theta_from_chain_row(chains, params, fb.line_draw)
    ins = Nereus._fold_reference_instrument(data)
    grid(d) = Nereus.compute_rv_model_on_grid(d, data, fb.t; include_trend = true, gamma_inst = ins)
    base = grid(lt)
    kep = Nereus.compute_rv_model_planet(lt, data, fb.t, 1)
    M = reduce(vcat, [(kep .+ grid(Nereus._theta_from_chain_row(chains, params, i)) .- base)'
                      for i in fb.draw_idx])
    stepmax = vec(maximum(abs.(diff(M; dims = 2)); dims = 1))
    for k in (:lo1, :hi1, :median)
        @test all(abs.(diff(getfield(fb.band,k))) .<= stepmax .+ 1e-6)
    end
    # The outer edges are window averages (`_fold_smooth_tail`): a hair past.
    wid = maximum(fb.band.hi3 .- fb.band.lo3)
    for k in (:lo2, :hi2, :lo3, :hi3)
        @test all(abs.(diff(getfield(fb.band,k))) .<= stepmax .+ 1e-4 * wid)
    end
    # Native adaptive samples must resolve EVERY draw, not just the line.
    counts = Int[]
    for i in pool
        draw = Nereus._theta_from_chain_row(chains, params, i)
        samples = Nereus._fold_rv_samples(Nereus._rv_planet_elements(draw, data, 1))
        e, _ = planet_e_w(draw, 1)
        E90 = 2atan(sqrt(1-e), sqrt(1+e))
        width = (E90-e*sin(E90))/(2π)
        push!(counts, count(p -> abs(p) <= width+1e-14, samples.phase))
    end
    @test minimum(counts) >= 720
    @test 1000 < length(fb.ph) <= 10635
    @test all(fb.band.lo3 .<= fb.band.lo2 .<= fb.band.lo1 .<= fb.band.hi1 .<= fb.band.hi2 .<= fb.band.hi3)
    # Registration should not introduce a broad envelope at observed phases.
    td = Nereus._fold_epoch(ref,data,1) .+ Nereus.phase_fold(data.t_rv,fb.P,fb.t0) .* fb.P
    physical = reduce(vcat, [Nereus.compute_rv_model_planet(
        Nereus._theta_from_chain_row(chains,params,i),data,td,1)' for i in pool])
    registered = Nereus.compute_ci_bands(chains,params,data,td; planet=1,
        pool, n_draws=length(pool), fold_phase=zeros(length(td)),
        fold_t0=fb.t0, fold_reference=ref)
    for (edge,prob) in ((registered.lo1,0.1587),(registered.hi1,0.8413))
        oracle = [quantile(view(physical,:,j),prob) for j in axes(physical,2)]
        @test maximum(abs,edge .- oracle) < 2.0
    end
    # Interpolation error at native-cell midpoints, including e -> 1 tails.
    for e in (0.8,0.9,0.98,0.9999)
        samples = Nereus._fold_rv_samples((0.,1000.,e,1.86,300.,0.))
        query = (samples.phase[1:end-1] .+ samples.phase[2:end])./2
        exact = [300*(cos(Nereus.true_anomaly(kepler_solve(2π*p,e),e)+1.86)+e*cos(1.86)) for p in query]
        approx = [Nereus._fold_interpolate(samples,p) for p in query]
        @test maximum(abs,exact .- approx) < (e < 0.99 ? 0.01 : 0.1)
    end
    @info "high-e synthetic fold" common_grid=length(fb.ph) native_grid=1441 min_spike_points=minimum(counts)
end

@testset "draw periastra at the seam and repeated inside the reference cycle" begin
    params,data,ref,chains = _foldgrid_fixture(; e=0.9,w=-π/2)
    arr = copy(chains.value.data)
    nm = String.(names(chains,:parameters))
    for (name,value) in (("P_k1",0.99planet_P(ref,1)),
                         ("sesinw_k1",-sqrt(0.9999)),("secosw_k1",0.0))
        arr[2,findfirst(==(name),nm),1] = value
    end
    chains = Chains(arr,names(chains))
    fb = Nereus._fold_band(chains,params,data,ref,1,[2],Nereus._rv_fold_phase_grid(ref,1);
                           n_draws=1,refine=true)
    # One draw is its own line, in its own frame: its periastron, at the seam,
    # is resolved by the grid.
    draw = Nereus._theta_from_chain_row(chains,params,2)
    @test fb.line_draw == 2 && fb.P == planet_P(draw,1)
    @test fb.line ≈ Nereus.compute_rv_model_planet(draw,data,fb.t,1)
    tp = Nereus._fold_periastron(draw,data,1,fb.t0)
    c = (tp-fb.t0)/fb.P; c -= round(c)
    @test count(p -> min(abs(p-c), 1-abs(p-c)) < 2e-7, fb.ph) >= 32
    @test length(fb.ph) <= 18827
end
