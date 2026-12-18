using Test, Serialization, Nereus

@testset "threaded posterior/informed mixture and resume are bitwise reproducible" begin
    mktempdir() do dir
        snapshots = []
        for nt in (1,4)
            output = joinpath(dir,"threads-$nt.jls")
            script = joinpath(@__DIR__,"fixtures","transdim_threaded_birth.jl")
            cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$nt --project=$(Base.active_project()) $script $output $nt`
            @test success(pipeline(cmd; stdout=stdout,stderr=stderr))
            isfile(output) || error("threaded birth child did not produce a snapshot")
            push!(snapshots,open(deserialize,output))
        end
        for (serial,threaded) in zip(snapshots...)
            @test reinterpret(UInt64,vec(serial.chain)) == reinterpret(UInt64,vec(threaded.chain))
            @test serial.moves == threaded.moves
            @test serial.births == threaded.births
            @test serial.deaths == threaded.deaths
        end
    end
end

@testset "shared window cache publishes one complete result" begin
    reset_transdim_caches!()
    t = collect(0.:0.1:30.)
    freqs = collect(range(0.01,0.5;length=500))
    powers = Vector{Vector{Float64}}(undef,128)
    Threads.@threads :static for i in eachindex(powers)
        powers[i] = Nereus._get_window_cache(UInt64(73344),t,freqs).power
    end
    @test all(p->p===first(powers),powers)
    @test first(powers)==Nereus._window_function(t,freqs)
    reset_transdim_caches!()
end

# Force concurrent insertions/evictions even if the sampler's scheduling does
# not reproduce the original rare crash. Use one context, as in an aliased
# checkpoint, and more than 128 keys so reads overlap dictionary resizing.
@testset "shared informed proposal cache concurrent churn" begin
    data = Data(t_rv=collect(0.:10.),rv=zeros(11),rv_err=ones(11))
    params = Params(;max_kplanet=1,planet_modes=[RV_ONLY],data,
        instruments=InstrumentConfig(rv=["A"]),stability=:none)
    theta = Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=1))
    for _ in 1:8
        ctx = Nereus._InformedProposalCache()
        Threads.@threads :static for i in 1:8192
            c = Nereus._proposal_cache_entry(ctx,:ls,theta,1.,Float64(i+2))
            isempty(c.periods) || error("unexpected cache contents")
        end
        @test 0 < length(ctx.entries) <= 128
        @test all(c->c isa Nereus.PeakCache,values(ctx.entries))
    end
end
