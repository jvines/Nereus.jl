# Exact independent draws from normalized Gaussian likelihoods under bounded
# uniform / log-uniform priors isolate evidence arithmetic from sampler mixing.
# Gaussian conjugacy separately tests the head integral itself.
using Test, Nereus, Random, Statistics, Distributions

@testset "positive beta head: analytic Gaussian thermodynamic path" begin
    # N(0,s²) prior and L=N(x;0,1): log Z(b)-log Z(0) is exact.
    for b in (1e-4, 1e-6), s in (10.0, 50.0)
        v = s^2 / (1 + b*s^2)
        κ = [-log(2π)/2-v/2, v^2/2, -v^3, 3v^4]
        h = Nereus._head_expansion(b, κ, zeros(4))
        truth = -b*log(2π)/2-log1p(b*s^2)/2
        @test abs(h.log_z - truth) <= h.se
        @test h.log_z <= h.upper_bound
        @test h.method == "cumulant"
    end
end

using SpecialFunctions: erf, expint

function _head_test_coord(rng, kind, β, L, a, u)
    σ = inv(sqrt(β))
    while true
        if kind == :loguniform
            z = exp(log(a) + rand(rng)*log(u/a))
            rand(rng) <= exp(-β*z^2/2) && return z
        else
            z = σ <= L ? σ*randn(rng) : L*(2rand(rng)-1)
            abs(z) <= L && (σ <= L || rand(rng) <= exp(-β*z^2/2)) && return z
        end
    end
end

function _head_test_run(kind, b; n = 16_384, seed = 913)
    rng = MersenneTwister(seed)
    betas = exp.(range(0, log(b); length = 24))
    L = kind == :broad ? 100.0 : 10.0
    a, u = 0.01, 20.0
    truth = kind == :loguniform ?
        log((expint(a^2/2)-expint(u^2/2))/(2log(u/a)*sqrt(2π))) :
        log(erf(L/sqrt(2))/(2L))
    acc = Nereus.EvidenceAccumulator(length(betas))
    ll = zeros(length(betas))
    for _ in 1:n
        for (k, β) in enumerate(betas)
            x = _head_test_coord(rng, kind, β, L, a, u)
            ll[k] = -log(2π)/2-x^2/2
        end
        Nereus.update_evidence!(acc, ll, betas)
    end
    truth, Nereus.evidence_report(acc, betas), acc, betas
end

@testset "SS with positive beta_min against analytic ln Z" begin
    for kind in (:uniform, :loguniform, :broad), b in (1e-4, 1e-6)
        truth, r, acc, betas = _head_test_run(kind, b)
        @info "SS head analytic case" prior=kind beta_min=b truth SS=r.ss head=r.head
        @test isfinite(r.ss[2]) && r.ss[2] > 0
        @test abs(r.ss[1]-truth) <= 3r.ss[2]
        @test abs(r.ss_plus[1]-truth) <= 3r.ss_plus[2]
        @test abs(r.ti_plus[1]-truth) <= 3r.ti_plus[2]
        @test r.head.log_z <= r.head.upper_bound
        @test r.head.method == "cumulant"
        # Trimming/half-run merging must retain the same moments and ratios.
        blocks = Nereus.EvidenceBlocks(1, [1], [acc])
        merged = Nereus._evidence_from(blocks, 1, length(betas))
        rm = Nereus.evidence_report(merged, betas)
        @test rm.ss[1] ≈ r.ss[1]
        @test rm.head.log_z ≈ r.head.log_z
        @test rm.head.se ≈ r.head.se
        result = (; evidence=r, betas, acceptance_swap=fill(0.5,23),
                    log_evidence_bridge=truth, log_evidence_bridge_se=0.01)
        ev = Nereus._evidence_summary(result, truth)
        @test haskey(ev,"ss") && haskey(ev,"ss_plus")
        @test ev["head"]["log_z"] == r.head.log_z
        @test ev["ss_minus_bridge"]["delta_log_z"] ≈ r.ss[1]-truth
        @test ev["ss_minus_bridge"]["se"] ≈ hypot(r.ss[2],0.01)
        @test ev["ss_minus_bridge"]["sigma"] ≈ (r.ss[1]-truth)/hypot(r.ss[2],0.01)
    end
end

@testset "head fallback, shifts and broken inputs" begin
    h = Nereus._head_expansion(0.1, [-1.0, 100.0, -1e5, 1e8], zeros(4))
    @test h.method == "monotonicity_bound"
    @test h.log_z == h.upper_bound == -0.1
    @test isinf(h.se)
    @test occursin("one-sided", h.why)
    @test first(Nereus._tempered_quotable([1.0,1e-4],[0.5]))
    @test !first(Nereus._tempered_quotable([1.0,NaN],[0.5]))
    @test !first(Nereus._tempered_quotable([1.0],[0.5]))
    @test !first(Nereus._tempered_quotable([0.1,0.1,1.0],[0.5,0.5]))
    κ = [-20.0, 50.0, -100.0, 300.0]
    a = Nereus._head_expansion(1e-4,κ,fill(0.01,4))
    z = Nereus._head_expansion(1e-4,κ .+ [1e8,0,0,0],fill(0.01,4))
    @test z.log_z-a.log_z ≈ 1e4
    @test abs(z.se-a.se) <= 32eps(Float64)*1e4
end

@testset "head and SS errors retain chronological dependence" begin
    rng = MersenneTwister(414)
    βs = [1.0, 0.1, 1e-4]
    rows = [[-log(2π)/2-randn(rng)^2/2 for β in βs] for _ in 1:4096]
    function accumulate(repeats)
        a = Nereus.EvidenceAccumulator(3)
        for row in rows, _ in 1:repeats
            Nereus.update_evidence!(a,row,βs)
        end
        @test length(a.blocks) <= 128
        Nereus.evidence_report(a,βs)
    end
    a,b = accumulate(1),accumulate(8)
    @test b.head.log_z ≈ a.head.log_z
    # Repetition creates eight times as many recorded draws, no extra
    # information. Its error must not shrink as sqrt(number of draws).
    @test b.head.mc_se >= 0.7a.head.mc_se
    @test b.ss[2] >= 0.7a.ss[2]
    ev = Dict{String,Any}("ss"=>Dict("log_z"=>-2.0,"se"=>0.1),"bridge"=>-2.1)
    Nereus._ss_bridge_comparison!(ev)
    @test isnan(ev["ss_minus_bridge"]["se"])
    @test isnan(ev["ss_minus_bridge"]["sigma"])
end

@testset "one head per estimator, both ladder directions" begin
    for βs in ([1.0,0.1,1e-4], [1e-4,0.1,1.0])
        a = Nereus.EvidenceAccumulator(3)
        for _ in 1:256
            Nereus.update_evidence!(a,fill(-7.0,3),βs)
        end
        r = Nereus.evidence_report(a,βs)
        for pair in (r.ss,r.ss_plus,r.ti,r.ti_plus,r.hybrid)
            @test pair[1] ≈ -7.0
        end
        @test r.ss_plus[1] ≈ Nereus.ss_plus(a,βs;include_head=false)[1]+r.head.log_z
        @test r.ti_plus[1] ≈ Nereus.ti_plus(a,βs;include_head=false)[1]+r.head.log_z
        fallback = Nereus._head_expansion(0.1,[-1.0,100.0,-1e5,1e8],zeros(4))
        bad = Nereus.EvidenceReport(r.ti,r.ti_plus,r.ss_plus,r.hybrid,r.hybrid_beta_star,
                                   r.halves,r.ss,fallback,0.1)
        ev = Nereus._evidence_summary((;evidence=bad,betas=βs,
                   acceptance_swap=[0.5,0.5],log_evidence_bridge=-7.0),-7.0)
        @test ev["tempered_check"]["quotable"]
        @test occursin("one-sided",ev["tempered_check"]["why"])
        @test haskey(ev,"ss") && isinf(ev["head"]["se"])
    end
end

@testset "vanishing low cumulants do not hide the head remainder" begin
    βs = [1.0,0.1,1e-4]
    a = Nereus.EvidenceAccumulator(3)
    points = [-sqrt(3.0),0.0,0.0,0.0,0.0,sqrt(3.0)]
    for _ in 1:1024, x in points
        Nereus.update_evidence!(a,[-1.0,-1.0,(x-2)/βs[end]],βs)
    end
    h = Nereus.tempered_head(a,βs)
    truth = -2-log(2/3+cosh(sqrt(3.0))/3)
    @test h.omitted_term >= abs(h.log_z-truth)-1e-12
end

using MCMCChains
@testset "public PT tuple results keep the evidence block" begin
    βs = [1e-4,0.1,1.0]
    a = Nereus.EvidenceAccumulator(3)
    for _ in 1:128
        Nereus.update_evidence!(a,[-2.0,-2.0,-2.0],βs)
    end
    r = Nereus.evidence_report(a,βs)
    c = MCMCChains.Chains(zeros(32,1,1),[:x])
    c = MCMCChains.setinfo(c,(;evidence=r,betas=βs,acceptance_swap=[0.5,0.5]))
    pt = (c,-2.0)
    extra = (;bridge=-2.1,bridge_se=0.1,laplace=-2.0,betas=βs,
              swap_acc=[0.5,0.5],tempered_ok=true,tempered_why="")
    hmc = (c,-2.1,r,extra)
    for (engine,raw) in (("pt",pt),("pt_hmc",hmc))
        ev = Nereus._evidence_summary(raw,raw[2])
        @test haskey(ev,"ss") && haskey(ev,"head")
        s = Dict{String,Any}("log_z"=>raw[2])
        Nereus._evidence_block!(s,raw;engine)
        @test haskey(s["evidence"],"ss")
        d = Nereus.sampler_diagnostics(engine,raw,c)
        @test haskey(d["evidence"],"ss") && haskey(d["evidence"],"head")
    end
    @test haskey(Nereus._evidence_summary(hmc,-2.1),"ss_minus_bridge")
end

@testset "trimmed evidence batches retain a common chronological scale" begin
    βs = [1.0,0.1,1e-4]
    blocks = Nereus.EvidenceBlocks(50,Int[],Nereus.EvidenceAccumulator[])
    for i in 1:300
        a = Nereus.EvidenceAccumulator(3)
        for j in 1:50
            x = sin((50i+j)/100)
            Nereus.update_evidence!(a,[-1.0,-2.0,-3.0+x],βs)
        end
        push!(blocks.start,50i);push!(blocks.acc,a)
    end
    merged = Nereus._evidence_from(blocks,0,3)
    ns = [a.n_updates for a in merged.blocks]
    @test length(ns) <= 128
    @test maximum(ns[1:end-1]) <= 2minimum(ns[1:end-1])
    @test sum(ns) == 15_000
    @test merged.block_size < 1_000
end

using Serialization
@testset "evidence checkpoint payloads and legacy sufficient statistics" begin
    βs = [1.0,0.1,1e-4]
    a = Nereus.EvidenceAccumulator(3)
    for j in 1:256
        Nereus.update_evidence!(a,[-1.0,-2.0,-3.0+sin(j)],βs)
    end
    io = IOBuffer()
    serialize(io,a);seekstart(io)
    restored = deserialize(io)
    @test Nereus.evidence_report(restored,βs).head == Nereus.evidence_report(a,βs).head
    @test Nereus.evidence_report(restored,βs).ss == Nereus.evidence_report(a,βs).ss
    # Write the exact historical implicit seven-field payload.
    function restore_legacy(acc)
        io = IOBuffer();s=Serialization.Serializer(io)
        Serialization.writeheader(s)
        Serialization.serialize_cycle(s,acc)
        Serialization.serialize_type(s,Nereus.EvidenceAccumulator,true)
        for f in (:n,:sum_logL,:sum_logL2,:ss_lse_fwd,:ss_lse_bwd,:started,:n_nonfinite)
            serialize(s,getfield(acc,f))
        end
        seekstart(io)
        deserialize(io)
    end
    old = restore_legacy(a)
    @test old.n == a.n && old.sum_logL == a.sum_logL
    r = Nereus.evidence_report(old,βs)
    @test isfinite(r.ss_plus[1]) && isinf(r.head.se)
    @test occursin("legacy checkpoint",r.head.why)
    # New draws may continue the same chain but cannot repair missing history.
    Nereus.update_evidence!(old,[-1.0,-2.0,-3.0],βs)
    @test isinf(Nereus.tempered_head(old,βs).se)
    # The legacy marker must also survive hybrid slicing at a zero endpoint.
    β0 = [1.0,0.1,0.0]
    b = Nereus.EvidenceAccumulator(3)
    for _ in 1:128
        Nereus.update_evidence!(b,[-1.0,-2.0,-3.0],β0)
    end
    b = restore_legacy(b)
    for _ in 1:128
        Nereus.update_evidence!(b,[-1.0,-2.0,-3.0],β0)
    end
    r0 = Nereus.evidence_report(b,β0)
    @test isinf(r0.ss_plus[2])
    @test isinf(r0.hybrid[2])

end

@testset "nondecreasing head still quotes SS with unbounded error" begin
    βs = [1.0,0.1,1e-4]
    a = Nereus.EvidenceAccumulator(3)
    for _ in 1:256, x in (-3e5,-2e5,-1e5)
        Nereus.update_evidence!(a,[-1.0,-2.0,x],βs)
    end
    r = Nereus.evidence_report(a,βs)
    @test r.head.method == "monotonicity_bound"
    @test isfinite(r.ss[1]) && isinf(r.ss[2])
    ev = Nereus._evidence_summary((;evidence=r,betas=βs,acceptance_swap=[0.5,0.5]),r.ss[1])
    @test ev["tempered_check"]["quotable"] && haskey(ev,"ss")
    @test occursin("one-sided",ev["tempered_check"]["why"])
end
