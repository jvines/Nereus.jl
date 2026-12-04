using Nereus, Test

if !isdefined(@__MODULE__, :_rvsky_target)
    source = read(joinpath(@__DIR__, "astrometry/test_rv_phasefold_astrom_sky.jl"), String)
    include_string(@__MODULE__, first(split(source, "\n@testset")), "rvsky_fixture.jl")
end

@testset "Plot exclusion context is local and independent of jitter" begin
    target, chains = _rvsky_target()
    iad = target.data.iad
    blocks = Any[]
    raw = ["HIP_RAW", "GAIA_RAW"]
    for m in 1:2
        selected = iad.inst .== m
        values = Dict(String(f) => getproperty(iad, f)[selected]
                      for f in (:t, :abscissa, :abscissa_err, :psi, :parallax_factor, :pm_factor))
        push!(blocks, Dict("instrument" => raw[m], "jitter" => false, "values" => values))
    end
    cfg_data = Dict("iad" => blocks)
    keys = String[]
    d, _, _, _, jitter, _, _ = Nereus._build_data(cfg_data; plot_iad_keys = keys)
    @test keys == raw
    @test isempty(jitter)
    d0 = first(Nereus._build_data(cfg_data))
    @test Nereus.content_hash(d0) == Nereus.content_hash(d)

    auto = String[]
    resolved, _, _ = Nereus._resolve_iad(iad; plot_iad_keys = auto)
    @test resolved === iad
    @test auto == fill(Nereus._IAD_AUTO_NAME, 2)

    original = copy(Nereus.PLOT_EXCLUDE_INSTRUMENTS[])
    original_keys = copy(Nereus.PLOT_IAD_KEYS[])
    cfg = Dict("output" => Dict("plots" => String[], "plot_exclude_instruments" => ["GAIA_RAW"]),
               "_plot_iad_keys" => raw)
    Nereus._with_plot_context(cfg) do
        @test Nereus._plot_iad_names(target.params, d.iad) == raw
        @test !Nereus._plot_inst_visible("GAIA_RAW")
        @test Nereus._plot_inst_visible("HIP_RAW")
    end
    @test Nereus.PLOT_EXCLUDE_INSTRUMENTS[] == original
    @test Nereus.PLOT_IAD_KEYS[] == original_keys
    # Force two renders to overlap without sleeps. Each must retain its own
    # keys, then leave the caller's context intact regardless of finish order.
    a_enter = Channel{Nothing}(0); b_enter = Channel{Nothing}(0)
    a_resume = Channel{Nothing}(0); b_resume = Channel{Nothing}(0)
    selection(key) = Dict("output" => Dict("plot_exclude_instruments" => [key]))
    a = @async Nereus._with_plot_context(selection("FEROS")) do
        put!(a_enter, nothing); take!(a_resume)
        (Nereus._plot_inst_visible("FEROS"), Nereus._plot_inst_visible("HARPS"))
    end
    take!(a_enter)
    b = @async Nereus._with_plot_context(selection("HARPS")) do
        put!(b_enter, nothing); take!(b_resume)
        (Nereus._plot_inst_visible("FEROS"), Nereus._plot_inst_visible("HARPS"))
    end
    take!(b_enter)
    put!(a_resume, nothing)
    @test fetch(a) == (false, true)
    put!(b_resume, nothing)
    @test fetch(b) == (true, false)
    @test Nereus.PLOT_EXCLUDE_INSTRUMENTS[] == original
    @test_throws ErrorException Nereus._with_plot_context(cfg) do
        error("render failure")
    end
    @test Nereus.PLOT_EXCLUDE_INSTRUMENTS[] == original
    @test Nereus.PLOT_IAD_KEYS[] == original_keys
    mktempdir() do dir
        Nereus._make_plots(cfg, chains, target.params, target.data, dir)
    end
    @test Nereus.PLOT_EXCLUDE_INSTRUMENTS[] == original
    @test Nereus.PLOT_IAD_KEYS[] == original_keys
end
