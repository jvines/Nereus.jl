# The RV fold of a partial orbit: the data cover 15 % of a period whose posterior
# spans a factor of two, and a second instrument's offset is free. The fold is
# one drawn solution: its points sit off its line by exactly the residuals drawn
# below, and its band, the draws at the line's epochs in the line's offset frame,
# is narrow where the data are (HIP 22479, HIP 75331: points 100-500 m/s off the
# line, a band of ±2000-3000 m/s).

using Nereus, Test, Random, MCMCChains, Statistics, LinearAlgebra
using CairoMakie: Axis
const _PMk = Nereus.Makie

# For each period the circular orbit and both offsets are linear in the data:
# draw them from their least-squares Gaussian, an exact conditional posterior.
function _po_fixture(; nd = 1500)
    rng = MersenneTwister(31)
    T0, P0, K0 = 2_455_000.0, 20_000.0, 1500.0
    t = vcat(T0 .+ 3000 .* rand(rng, 20), T0 .+ 3000 .* rand(rng, 10))
    inst = vcat(ones(Int, 20), fill(2, 10))
    σ = 5.0
    rv = K0 .* cos.(2π .* (t .- T0) ./ P0 .- 1.0) .+ ifelse.(inst .== 2, 300.0, 0.0) .+
         σ .* randn(rng, 30)
    data = Data(; t_rv = t, rv = rv, rv_err = fill(σ, 30), rv_inst = inst)
    params = Params(; parametrization = ParametrizationConfig(time = :Tp), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS", "FEROS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        P = exp(log(15_000.0) + rand(rng) * log(2.0))           # 15000 - 30000 d
        x = 2π .* (t .- T0) ./ P
        X = hcat(sin.(x), cos.(x), inst .== 1, inst .== 2)
        C = inv(Symmetric(X' * X)) .* σ^2
        b = C * (X' * rv) ./ σ^2 .+ cholesky(Symmetric(C)).L * randn(rng, 4)
        A, B = b[1], b[2]
        v = Dict("P_k1" => P, "K_k1" => hypot(A, B), "sesinw_k1" => 0.0, "secosw_k1" => 0.0,
                 "Tp_k1" => T0 + P * atan(A, B) / 2π, "gamma_HARPS" => b[3], "gamma_FEROS" => b[4],
                 "sigma_HARPS" => 0.1, "sigma_FEROS" => 0.1)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        r = rv .- X * b
        arr[i, end, 1] = -sum(abs2, r) / (2σ^2)
    end
    return params, data, Chains(arr, vcat(Symbol.(nm), :lp))
end

@testset "RV fold of a partial orbit" begin
    params, data, chains = _po_fixture()
    ref, pool = Nereus._fold_reference(chains, params, 1)
    fb = Nereus._fold_band(chains, params, data, ref, 1, pool,
                           Nereus._rv_fold_phase_grid(ref, 1); n_draws = 1500, refine = true)
    # The frame is one draw's; the line is the band's median, the residuals the
    # data minus the draws' median model, and a point sits off the line by
    # exactly its residual.
    lt = Nereus._theta_from_chain_row(chains, params, fb.line_draw)
    @test fb.line == fb.band.median
    @test all(fb.band.lo1 .<= fb.line .<= fb.band.hi1)
    @test fb.residuals ≈ data.rv .- vec(median(reduce(vcat, [rv_predictions(Nereus._theta_from_chain_row(chains, params, i), data)[1]' for i in fb.draw_idx]); dims = 1))
    @test fb.folded .- fb.line_data ≈ fb.residuals
    @test std(fb.residuals) < 2 * 5.0
    @test fb.P == planet_P(lt, 1) && fb.t0 == Nereus._fold_epoch(lt, data, 1)
    # The line at the data phases is the plotted line there.
    ph_d = Nereus.phase_fold(data.t_rv, fb.P, fb.t0)
    o = sortperm(fb.ph); xg = fb.ph[o]
    lin(y, x) = (j = clamp(searchsortedlast(xg, x), 1, length(xg) - 1);
                 a = (x - xg[j]) / (xg[j+1] - xg[j]); (1 - a) * y[o][j] + a * y[o][j+1])
    @test maximum(abs, lin.(Ref(fb.line), ph_d) .- fb.line_data) < 1.0
    # The band at the data is within a small factor of the RV scatter...
    hw = [(lin(fb.band.hi1, x) - lin(fb.band.lo1, x)) / 2 for x in ph_d]
    @test maximum(hw) < 2 * 5.0
    # ... and opens up away from the data, where the orbit is unconstrained.
    @test maximum(fb.band.hi1 .- fb.band.lo1) / 2 > 20 * maximum(hw)

    # The figure draws exactly that: line, points, residuals.
    fig = plot_rv_phasefold(chains, params, data; n_draws = 1500, line_draw = fb.line_draw)
    axs = [c for c in fig.content if c isa Axis]
    line = only(p for p in axs[1].scene.plots if p isa _PMk.Lines)
    @test last.(Tuple.(line[1][])) ≈ fb.line
    ys = sort(reduce(vcat, [last.(Tuple.(p[1][])) for p in axs[1].scene.plots if p isa _PMk.Scatter]))
    @test all(y -> any(f -> isapprox(y, f; atol = 1e-3), fb.folded), filter(isfinite, ys))
    # A partial orbit is framed on its data: x over the data phases, y on the
    # points and the line and band where they are drawn. Off the data the
    # posterior is open, and that band must not set the scale.
    ph_lo, ph_hi = extrema(ph_d)
    for a in axs
        xl = a.finallimits[]
        @test xl.origin[1] >= ph_lo - 0.03 * (ph_hi - ph_lo) - 1e-9
        @test xl.origin[1] + xl.widths[1] <= ph_hi + 0.03 * (ph_hi - ph_lo) + 1e-9
    end
    yl = axs[1].finallimits[]
    lo, hi = yl.origin[2], yl.origin[2] + yl.widths[2]
    @test lo <= minimum(fb.folded) && hi >= maximum(fb.folded)
    vis = ph_lo .<= fb.ph .<= ph_hi
    @test lo <= minimum(fb.line[vis]) && hi >= maximum(fb.line[vis])
    @test hi - lo < (maximum(fb.band.hi1) - minimum(fb.band.lo1)) / 4
    rs = sort(filter(isfinite, reduce(vcat, [last.(Tuple.(p[1][])) for p in axs[2].scene.plots if p isa _PMk.Scatter])))
    @test all(r -> any(f -> isapprox(r, f; atol = 1e-3), fb.residuals), rs)
end
