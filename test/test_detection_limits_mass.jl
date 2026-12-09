using Nereus, Test, Statistics, MCMCChains
using NCDatasets: NCDataset

_mass_label_text(label::AbstractString) = String(label)
_mass_label_text(label::Nereus.Makie.RichText) = join(_mass_label_text.(label.children))

# Four log-period bins with a deterministic true-mass distribution, extending
# into stellar companions. Inclination and host mass vary draw by draw: neither
# an edge-on conversion nor the small-companion approximation can pass.
function _mass_limit_chain(mode; mass_mode = :K_driven, with_rv = true,
                           inactive = false, empty_bin = false)
    t = collect(range(2_457_000.0, 2_457_900.0; length = 12))
    iad = IADData(t = t, abscissa = zeros(12), abscissa_err = ones(12),
                  psi = collect(range(0.0, 2π; length = 12)),
                  parallax_factor = zeros(12), pm_factor = (t .- t[1]) ./ 365.25,
                  abscissa_kind = :absolute)
    data = Data(; iad = iad, t_rv = with_rv ? t : Float64[],
                  rv = with_rv ? zeros(12) : Float64[],
                  rv_err = with_rv ? ones(12) : Float64[])
    priors = Dict{String, PriorSpec}("M_pri" => UniformPrior(0.5, 1.5))
    # Fixed first-slot period exercises companion-slot dispatch independently
    # of whether a P_k1 posterior column exists.
    if mass_mode === :a_driven
        priors["a_k1"] = FixedPrior(0.1)
        priors["a_k2"] = LogUniformPrior(0.01, 100.0)
    else
        priors["P_k1"] = FixedPrior(3.0)
        priors["P_k2"] = LogUniformPrior(1.0, 1e4)
    end
    params = Params(; max_kplanet = 2, planet_modes = [RV_ONLY, mode],
        parametrization = ParametrizationConfig(time = :Mo, mass = mass_mode),
        instruments = InstrumentConfig(rv = with_rv ? ["X"] : String[]),
        data = data, M_s = 1.0, stability = :none, priors = priors)
    fitted = Symbol.(params.layout.unfrozen_names)
    inactive && append!(fitted, [:planet_active_1, :planet_active_2])
    periods, masses = Float64[], Float64[]
    rows = Vector{Vector{Float64}}()
    for b in 1:4
        empty_bin && b == 2 && continue
        for j in 1:40
            P, m = 10.0^(b - 0.5), 0.01 * j
            inc = isodd(j) ? π / 6 : π / 2
            mp = 0.7 + 0.6 * (j - 1) / 39
            # Exact two-body mass function, K in m/s and P in days.
            K = cbrt(2π * Nereus.GM_SUN_SI / (P * 86400.0)) *
                m * sin(inc) / (mp + m)^(2/3)
            row = [Nereus.prior_transform(0.5, p) for p in params.layout.unfrozen_priors]
            values = Dict(:P_k2 => P, :K_k2 => K, :M_sec_k2 => m,
                :a_k2 => semimajor_axis_au(P, mp, m), :M_pri => mp,
                :inc_k2 => inc, :sesinw_k2 => 0.0, :secosw_k2 => 0.0)
            for (c, name) in enumerate(Symbol.(params.layout.unfrozen_names))
                haskey(values, name) && (row[c] = values[name])
            end
            inactive && append!(row, [1.0, 1.0])
            push!(rows, row); push!(periods, P); push!(masses, m * Nereus.MSUN_PER_MJUP)
        end
    end
    if inactive
        # Parked-slot garbage must affect neither limits nor sample overlays.
        bad = copy(first(rows))
        bad[end] = 0.0
        amp = findfirst(==(mass_mode === :K_driven ? :K_k2 : :M_sec_k2), fitted)
        bad[amp] = 1e8
        push!(rows, bad)
    end
    arr = reshape(permutedims(hcat(rows...)), length(rows), length(fitted), 1)
    return Chains(arr, fitted), params, data, periods, masses
end

@testset "detection_limits — implied K labels and metadata" begin
    results = DetectionLimitResult[]
    for mode in (AS_ONLY, RVAS)
        chains, params, _, _, _ = _mass_limit_chain(mode)
        res = detection_limits(chains, params; planet = 2, n_bins = 4)
        push!(results, res)
        implied = mode == AS_ONLY
        @test res.K_is_implied == implied
        @test !occursin('_', _mass_label_text(Nereus._sci_ylabel("M_sec_k2", params)))
        fig = plot_detection_limits(res)
        @test startswith(fig.content[1].ylabel[], implied ? "Implied K upper limit" : "K upper limit")
        mktempdir() do dir
            path = joinpath(dir, "limits.nc")
            save_detection_limits(path, res)
            NCDataset(path) do ds
                @test ds["K_limit"].attrib["quantity"] ==
                    (implied ? "implied RV semi-amplitude" : "RV semi-amplitude")
                @test ds["K_limit"].attrib["is_implied"] == Int(implied)
                @test ds["K_limit"][:] == res.K_limit
            end
        end
    end
    @test results[1].K_limit == results[2].K_limit
    @test results[1].M_limit_95 == results[2].M_limit_95
    @test results[1].M_limit_997 == results[2].M_limit_997

    # Historical positional constructors retain their numeric arrays and
    # default to an ordinary RV amplitude when no mode context was supplied.
    res = first(results)
    for nargs in (8, 14)
        legacy = DetectionLimitResult(ntuple(i -> getfield(res, i), nargs)...)
        @test !legacy.K_is_implied
        @test legacy.K_limit === res.K_limit
    end
end

@testset "detection_limits — true companion mass in Jupiter masses" begin
    expected = (0.01:0.01:0.4) .* Nereus.MSUN_PER_MJUP
    for mode in (RVAS, AS_ONLY), mass_mode in (:K_driven, :M_sec_driven, :a_driven)
        chains, params, _, P, M = _mass_limit_chain(mode; mass_mode = mass_mode)
        res = detection_limits(chains, params; planet = 2, n_bins = 4,
            P_min = 1.0, P_max = 1e4, min_samples_per_bin = 10)
        @test res.planet_index == 2
        @test res.n_mass_in_bin == fill(40, 4)
        @test res.M_limit_95 ≈ fill(quantile(expected, 0.95), 4) rtol = 1e-10
        @test res.M_limit_997 ≈ fill(quantile(expected, 0.997), 4) rtol = 1e-10
        @test res.M_samples ≈ M rtol = 1e-10
        @test res.P_samples ≈ P rtol = 1e-10
        @test all(isfinite, res.K_limit)
        @test all(res.M_limit_997 .> res.M_limit_95)
    end
end

@testset "detection_limits — active samples, empty bins and native plots" begin
    chains, params, _, _, M = _mass_limit_chain(AS_ONLY; inactive = true, empty_bin = true)
    res = detection_limits(chains, params; planet = 2, n_bins = 4,
        P_min = 1.0, P_max = 1e4, min_samples_per_bin = 10)
    @test res.n_mass_in_bin == [40, 0, 40, 40]
    @test isnan(res.M_limit_95[2]) && isnan(res.M_limit_997[2])
    @test length(res.M_samples) == 120
    @test res.M_samples ≈ M
    sparse = detection_limits(chains, params; planet = 2, n_bins = 4,
        P_min = 1.0, P_max = 1e4, min_samples_per_bin = 41)
    @test all(isnan, sparse.M_limit_95)
    @test all(isnan, sparse.M_limit_997)
    mktempdir() do dir
        png = joinpath(dir, "mass.png")
        fig = plot_detection_limits(res; quantity = :mass, filename = png,
                                    save_pdf = true, max_samples = 17)
        @test isfile(png) && filesize(png) > 1000
        @test isfile(joinpath(dir, "mass.pdf"))
        # Curve coordinates retain a NaN break at the empty period bin.
        ax = fig.content[1]
        samples = only(p for p in ax.scene.plots if p isa Nereus.Makie.Scatter &&
                       p.label[] == "Posterior samples")
        @test length(samples[1][]) == 17
        @test samples.color[] == only(Nereus.cool_pastel(1))
        legend = only(c for c in fig.content if c isa Nereus.Makie.Legend)
        box = legend.layoutobservables.computedbbox[]
        area = ax.scene.viewport[]
        @test all(box.origin .>= area.origin)
        @test all(box.origin .+ box.widths .<= area.origin .+ area.widths)
        @test count(p -> p isa Nereus.Makie.Scatter, ax.scene.plots) == 1
        entry = only(e for (_, entries) in legend.entrygroups[] for e in entries
                     if e.attributes[:label][] == "Posterior samples")
        @test only(entry.elements).attributes[:markercolor][] == samples.color[]
        @test only(entry.elements).attributes[:alpha][] == samples.alpha[]
        curves = filter(p -> p isa Nereus.Makie.Lines, ax.scene.plots)
        @test length(curves) == 2
        @test all(p -> 0 < p.alpha[] < 1, curves)  # every occupied bin is sparse
        for curve in curves
            expected = curve.label[] == "95% upper limit" ? :dash : :solid
            @test curve.linestyle[] == Nereus.Makie.to_linestyle(expected)
        end
        @test all(p -> any(q -> isnan(q[2]), p[1][]), curves)
        # Each conditional quantile spans its WHOLE period bin, including an
        # isolated bin beside a missing bin. Centre-only lines lose that bin.
        for curve in curves
            xy = curve[1][]
            limits = curve.label[] == "99.7% upper limit" ? res.M_limit_997 : res.M_limit_95
            @test [xy[1][1], xy[2][1]] ≈ res.P_edges[1:2] rtol = 1e-6
            @test [xy[1][2], xy[2][2]] ≈ fill(limits[1], 2) rtol = 1e-6
            @test isnan(xy[3][2])
            @test all(q -> isnan(q[2]), xy[4:6])
            @test [xy[7][1], xy[8][1]] ≈ res.P_edges[3:4] rtol = 1e-6
        end
        path = joinpath(dir, "limits.nc")
        save_detection_limits(path, res)
        NCDataset(path) do ds
            @test ds["M_limit_95"].attrib["units"] == "M_jup"
            @test collect(ds["M_limit_997"][:]) ≈ res.M_limit_997 nans = true
            @test collect(ds["n_mass_in_bin"][:]) == res.n_mass_in_bin
        end
    end
end

@testset "detection_limits — astrometry-only post-fit companion slot 2" begin
    chains, params, data, _, _ = _mass_limit_chain(AS_ONLY; with_rv = false)
    @test !("P_k1" in params.layout.unfrozen_names)
    res = detection_limits(chains, params; planet = 2, n_bins = 4)
    @test res.K_is_implied
    # Exercise the default axes and small scientific tick ranges through
    # actual rendering; explicit RichText input is covered in test_plot_colour.
    mktempdir() do dir
        for quantity in (:K, :mass), scientific in (false, true)
            path = joinpath(dir, "$(quantity)_$(scientific).png")
            bounds = scientific ? (; K_min = 1e-8, K_max = 4e-8,
                                     M_min = 1e-8, M_max = 4e-8) : (;)
            fig = plot_detection_limits(res; quantity, filename = path, bounds...)
            @test filesize(path) > 1000
            if quantity === :K
                @test startswith(fig.content[1].ylabel[], "Implied K upper limit")
            end
        end
    end
    cfg = Dict("sampler" => Dict("name" => "pt_emcee"), "output" => Dict(
        "detection_limits" => true, "detection_limits_planet" => 2,
        "detection_limits_n_bins" => 4, "save_pdf" => true))
    mktempdir() do dir
        summary = Dict{String, Any}()
        Nereus._run_detection_limits!(cfg, chains, params, data, dir, summary)
        @test summary["detection_limits"]["mass_units"] == "M_jup"
        @test summary["detection_limits"]["K_quantity"] == "implied RV semi-amplitude"
        @test summary["detection_limits"]["K_is_implied"] === true
        @test summary["detection_limits"]["mass_confidences"] == [0.95, 0.997]
        for stem in ("detection_limits", "detection_limits_mass"), ext in ("png", "pdf")
            @test isfile(joinpath(dir, "$stem.$ext"))
        end
    end
end

@testset "detection_limits — mass limits require astrometric orientation" begin
    chains, params, _, _, _ = _mass_limit_chain(RV_ONLY)
    res = detection_limits(chains, params; planet = 2, n_bins = 4)
    @test res.M_limit_95 === nothing
    @test res.M_limit_997 === nothing
    @test_throws ArgumentError plot_detection_limits(res; quantity = :mass)
    @test_throws ArgumentError detection_limits(chains, params; planet = 2,
        min_samples_per_bin = 0)
end
