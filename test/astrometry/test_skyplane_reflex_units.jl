# The sky panel of `plot_orbit_skyplane` draws the
# star's reflex for a companion with no relAST (what IAD measures: tens of μas
# for a Jupiter) and keep the companion's relative orbit (tens of mas) when it
# has relAST. The axis unit follows: μas for the reflex, mas for the relative.

using Nereus, Test, Random, MCMCChains, Statistics, LinearAlgebra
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

# Independent selection on common physical epochs, excluding observation and
# marker epochs. Broad orientations make coordinate-wise medians non-Keplerian.
function _expected_sky_medoid(chains, params, data, idx, times; reflex)
    tracks = map(idx) do i
        draw = Nereus._theta_from_chain_row(chains,params,i)
        orb,Ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
        xy = [Nereus._sky_offset(orb,t,reflex ? Ms : nothing) for t in times]
        hcat(first.(xy),last.(xy))
    end
    centre = dropdims(median(cat(tracks...; dims=3); dims=3); dims=3)
    return idx[argmin([sum(abs2,track-centre) for track in tracks])]
end

function _check_sky_ellipse(x,y; tol=1e-10)
    scale = max(maximum(abs,x),maximum(abs,y))
    x,y = x ./ scale,y ./ scale
    @test hypot(x[end]-x[1],y[end]-y[1]) < tol
    # A sampled conic must be an ellipse; normalize coordinates for conditioning.
    design = hcat(x.^2,x.*y,y.^2,x,y,ones(length(x)))
    conic = svd(design).V[:,end]
    @test maximum(abs,design*conic) < tol
    @test conic[2]^2-4conic[1]*conic[3] < 0
    @test maximum(hypot.(diff(x),diff(y))) < 0.05
    @test maximum(hypot.(diff(diff(x)),diff(diff(y)))) < 0.01
end

@testset "broad sky orientations draw one medoid Keplerian orbit" begin
    for relast in (false,true)
        target,source = _reflex_target(; relast)
        params,data = target.params,target.data
        nm = String.(names(source))
        arr = repeat(source.value.data[1:1,:,:],41,1,1)
        for i in 1:41
            # Avoid exactly 90°, whose sky projection is a degenerate conic.
            arr[i,findfirst(==("inc_k1"),nm),1] = deg2rad(50.25+80*(i-1)/40)
            arr[i,findfirst(==("Omega_k1"),nm),1] = 2π*mod((i-1)*17,41)/41
            arr[i,findfirst(==("a_k1"),nm),1] *= 1+0.03sin(i)
            arr[i,findfirst(==("lp"),nm),1] = -0.01i
        end
        chains = Chains(arr,Symbol.(nm))
        ref,pool = Nereus._planet_draw(chains,params,1; bf_cutoff=5.0)
        common = collect(range(data.t_ref,data.t_ref+planet_P(ref,1); length=600))
        for n_draws in (0,7)
            idx = Nereus._fold_draws(pool,n_draws > 0 ? n_draws : 1000,MersenneTwister(1))
            chosen = _expected_sky_medoid(chains,params,data,idx,common; reflex=!relast)
            draw = Nereus._theta_from_chain_row(chains,params,chosen)
            orb,Ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
            tp,P,e = Nereus.PlanetOrbits.periastron(orb),planet_P(draw,1),Nereus.PlanetOrbits.eccentricity(orb)
            times = [tp+P/2π*(E-e*sin(E)) for E in range(0,2π; length=600)]
            xy = [Nereus._sky_offset(orb,t,relast ? nothing : Ms) for t in times]
            ax = _skyax(plot_orbit_skyplane(chains,params,data; n_draws))
            lines = [p for p in ax.scene.plots if p isa Nereus.Makie.Lines]
            line = last(lines)[1][]
            @test first.(line) ≈ first.(xy) rtol=1e-6
            @test last.(line) ≈ last.(xy) rtol=1e-6
            _check_sky_ellipse(first.(line),last.(line); tol=1e-6)
            peri = only(p for p in ax.scene.plots if haskey(p.attributes,:label) && p[:label][] == "Periastron")
            @test collect(only(peri[1][])) ≈ collect(first(xy)) rtol=1e-6
            @test length(lines) == (n_draws == 0 ? 1 : length(idx)+1)
        end
        relast && continue
        S = Nereus._astrometry_model_scene(chains,params,data,1)
        ref_orb,_ = Nereus._planet_orbit(ref,1,astrom_M_pri(ref),astrom_plx(ref),data.t_ref)
        tp,P,e = Nereus.PlanetOrbits.periastron(ref_orb),planet_P(ref,1),Nereus.PlanetOrbits.eccentricity(ref_orb)
        grid = [tp+P/2π*(E-e*sin(E)) for E in range(0,2π; length=1200)]
        chosen = _expected_sky_medoid(chains,params,data,S.draw_idx,grid; reflex=true)
        draw = Nereus._theta_from_chain_row(chains,params,chosen)
        orb,Ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
        xy = [Nereus.star_reflex_offset(orb,t,Ms) for t in S.track_t]
        @test S.x_t == first.(xy)
        @test S.y_t == last.(xy)
        _check_sky_ellipse(S.x_t,S.y_t)
        tp,P = Nereus.PlanetOrbits.periastron(orb),planet_P(draw,1)
        @test S.peri == Nereus.star_reflex_offset(orb,tp,Ms)
        @test S.p1 == Nereus.star_reflex_offset(orb,tp+0.1P,Ms)
        @test S.p2 == Nereus.star_reflex_offset(orb,tp+0.1P+P/200,Ms)
        for plotter in (plot_astrometry_model,plot_epoch_astrometry_orbit,plot_rv_phasefold_astrom_sky)
            ax = _skyax(plotter(chains,params,data))
            line = first(p for p in ax.scene.plots if p isa Nereus.Makie.Lines)[1][]
            @test first.(line) ≈ S.x_t rtol=1e-6
            @test last.(line) ≈ S.y_t rtol=1e-6
        end
    end
end

@testset "sky panels: stellar reflex in μas without relAST, relative orbit in mas with it" begin
    for (relast, unit) in ((false, "μas"), (true, "mas"))
        target, chains = _reflex_target(; relast)
        for fig in (plot_orbit_skyplane(chains, target.params, target.data),)
            ax = _skyax(fig)
            @test occursin("($unit)", _rstr(ax.xlabel[]))
            @test occursin("($unit)", _rstr(ax.ylabel[]))
            @test (ax.title[] == "Stellar reflex orbit") == !relast
        end
    end
end
