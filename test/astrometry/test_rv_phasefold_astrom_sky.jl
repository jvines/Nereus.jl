# The RV phase fold over the astrometry_model sky panel (one figure per
# companion): built for a synthetic RV + two-mission IAD fit in both colourings,
# and the expected files written.

using Nereus, Test, Random, MCMCChains
using Nereus: IADData

function _rvsky_target(; seed = 5)
    rng = MersenneTwister(seed)
    t, psi, inst, σ = Float64[], Float64[], Int[], Float64[]
    for tk in sort(47900.0 .+ 1150 .* rand(rng, 30))          # Hipparcos-like
        ψ = 2π * rand(rng)
        for c in 0:1
            push!(t, tk); push!(psi, ψ + 2e-3 * c); push!(inst, 1); push!(σ, 1.5)
        end
    end
    for tk in sort(56900.0 .+ 1800 .* rand(rng, 30))          # Gaia-like
        ψ = 2π * rand(rng)
        for c in 0:8
            push!(t, tk + c * 5.6e-5); push!(psi, ψ); push!(inst, 2); push!(σ, 0.08)
        end
    end
    n = length(t)
    plxf = sin.(2π .* (t .- 57000.0) ./ 365.25 .- psi)
    pmf  = (t .- 57388.5) ./ 365.25
    iad = IADData(t = t, abscissa = zeros(n), abscissa_err = σ, psi = psi,
                  parallax_factor = plxf, pm_factor = pmf, inst = inst,
                  ref_params = [ntuple(_ -> 0.0, 5) for _ in 1:2],
                  abscissa_kind = fill(:absolute, 2))
    # RVs on full BJD, two instruments.
    P_d = 365.25 * sqrt(2.4^3 / 0.655)
    t_rv = sort(2_456_000.0 .+ 3000 .* rand(rng, 30))
    rv_of(tt) = 300 .* sin.(2π .* tt ./ P_d) .+ 3 .* randn(rng, length(tt))
    rv = (HARPS = (data = (t = t_rv[1:15], rv = rv_of(t_rv[1:15]), rv_err = fill(3.0, 15)),
                   sigma = LogUniformPrior(0.1, 10.0)),
          FEROS = (data = (t = t_rv[16:30], rv = rv_of(t_rv[16:30]), rv_err = fill(5.0, 15)),
                   sigma = LogUniformPrior(0.1, 10.0)))
    pl = (a = LogUniformPrior(0.3, 6.0), M_sec = LogUniformPrior(0.001, 0.05),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi),
          Mo = UniformPrior(0.0, 2pi))
    target = build_target(M_pri = 0.644, planets = (b = pl,), rv = rv, iad = iad,
                          iad_names = String[], plx = NormalPrior(13.6, 0.02), M_s = 0.644)
    truth = Dict("a_k1" => 2.4, "M_sec_k1" => 0.011, "sesinw_k1" => 0.45,
                 "secosw_k1" => 0.3, "inc_k1" => 2.1, "Omega_k1" => 3.0,
                 "Mo_k1" => 1.0, "plx" => 13.6)
    nm = target.params.layout.unfrozen_names
    val(x) = get(truth, x, startswith(x, "sigma") || startswith(x, "jitter") ? 1.0 : 0.0)
    arr = zeros(60, length(nm) + 1, 1)
    for i in 1:60, (j, x) in enumerate(nm)
        arr[i, j, 1] = val(x) * (i == 1 ? 1.0 : 1 + 0.01 * randn(rng))
    end
    arr[:, end, 1] .= -(1:60)
    return target, Chains(arr, vcat(Symbol.(nm), :lp))
end

@testset "rv_phasefold_astrom_sky" begin
    target, chains = _rvsky_target()
    for cb in (:instrument, :bjd)
        dir = mktempdir()
        fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data;
                                           planet_idx = 1, color_by = cb,
                                           n_draws = 50, output = dir)
        @test !isempty(fig.content)
        files = readdir(joinpath(dir, "models"))
        @test "rv_phasefold_astrom_sky_K1.png" in files
        @test "rv_phasefold_astrom_sky_K1_gaia.png" in files
    end
    @test_throws ArgumentError plot_rv_phasefold_astrom_sky(chains, target.params,
                                   target.data; color_by = :phase)
    @test "rv_phasefold_astrom_sky" in Nereus._KNOWN_PLOTS
end
