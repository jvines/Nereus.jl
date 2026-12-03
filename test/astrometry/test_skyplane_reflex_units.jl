# Sky panels of `plot_orbit_skyplane` and `plot_rv_astrom_phasefold` draw the
# star's reflex for a companion with no relAST (what IAD measures: tens of μas
# for a Jupiter) and keep the companion's relative orbit (tens of mas) when it
# has relAST. The axis unit follows: μas for the reflex, mas for the relative.

using Nereus, Test, Random, MCMCChains
using Nereus: IADData, Axis

# A Jupiter at 3 AU around 1 Msun at 50 pc: relative orbit ~60 mas, reflex ~57 μas.
function _reflex_target(; relast::Bool, seed = 7)
    rng = MersenneTwister(seed)
    a, M_sec, plx = 3.0, 0.001, 20.0
    P_d = 365.25 * sqrt(a^3 / (1.0 + M_sec))
    t_rv = sort(2_455_000.0 .+ 2 * P_d .* rand(rng, 20))
    rv = (X = (data = (t = t_rv, rv = 25 .* sin.(2π .* t_rv ./ P_d) .+ randn(rng, 20),
                       rv_err = fill(1.0, 20)),
               sigma = LogUniformPrior(0.1, 10.0)),)
    pl = (a = LogUniformPrior(0.3, 40.0), M_sec = LogUniformPrior(0.0005, 0.5),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi), Mo = UniformPrior(0.0, 2pi))
    truth = Dict("a_k1" => a, "M_sec_k1" => M_sec, "sesinw_k1" => 0.3,
                 "secosw_k1" => 0.2, "inc_k1" => 1.1, "Omega_k1" => 2.0,
                 "Mo_k1" => 1.0, "plx" => plx)
    target = if relast
        tr = collect(range(55000.0, 55000.0 + P_d; length = 8))
        ra = RelAstromData(t = tr, ra_off = zeros(8), dec_off = zeros(8),
                           ra_err = fill(0.5, 8), dec_err = fill(0.5, 8))
        build_target(M_pri = 1.0, planets = (b = pl,), rv = rv, relAST = ra,
                     plx = NormalPrior(plx, 0.05), M_s = 1.0)
    else
        t = sort(56900.0 .+ 1800 .* rand(rng, 40))
        psi = 2π .* rand(rng, 40)
        iad = IADData(t = t, abscissa = zeros(40), abscissa_err = fill(0.05, 40),
                      psi = psi, parallax_factor = sin.(2π .* t ./ 365.25 .- psi),
                      pm_factor = (t .- 57388.5) ./ 365.25, inst = ones(Int, 40),
                      ref_params = [ntuple(_ -> 0.0, 5)],
                      abscissa_kind = [:absolute])
        build_target(M_pri = 1.0, planets = (b = pl,), rv = rv, iad = iad,
                     iad_names = String[], plx = NormalPrior(plx, 0.05), M_s = 1.0)
    end
    nm = target.params.layout.unfrozen_names
    arr = zeros(20, length(nm) + 1, 1)
    for i in 1:20, (j, x) in enumerate(nm)
        arr[i, j, 1] = get(truth, x, 1.0) * (i == 1 ? 1.0 : 1 + 0.002 * randn(rng))
    end
    arr[:, end, 1] .= -(1:20)
    return target, Chains(arr, vcat(Symbol.(nm), :lp))
end

_rstr(x) = x isa AbstractString ? String(x) : join(_rstr.(x.children))
_skyax(fig) = first(a for a in fig.content if a isa Axis && occursin("ΔRA", _rstr(a.xlabel[])))

@testset "sky panels: stellar reflex in μas without relAST, relative orbit in mas with it" begin
    for (relast, unit) in ((false, "μas"), (true, "mas"))
        target, chains = _reflex_target(; relast)
        for fig in (plot_orbit_skyplane(chains, target.params, target.data),
                    plot_rv_astrom_phasefold(chains, target.params, target.data; n_draws = 10))
            ax = _skyax(fig)
            @test occursin("($unit)", _rstr(ax.xlabel[]))
            @test occursin("($unit)", _rstr(ax.ylabel[]))
            @test (ax.title[] == "Stellar reflex orbit") == !relast
        end
    end
end
