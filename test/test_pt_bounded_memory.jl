using Test, Nereus, Serialization
include("fixtures/ptmem_fixture.jl")

# Accumulators contain mutable batch summaries, so compare their contents too.
function ptmem_acc_equal(a, b)
    all(f -> f === :blocks ?
        length(a.blocks) == length(b.blocks) && all(ptmem_acc_equal(x, y) for (x, y) in zip(a.blocks, b.blocks)) :
        isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
end

@testset "transdim checkpoint masks exclude uninitialized dimensions" begin
    encoded(x) = (io = IOBuffer(); serialize(io, x); take!(io))
    for (np, nn) in ((1, 0), (97, 5))
        a = TransDimState(max_planets = np, n_noise = nn)
        b = deepcopy(a)
        for mask in (a.planet_active, a.noise_active, a.as_active)
            mask.dims = (0,)
        end
        for mask in (b.planet_active, b.noise_active, b.as_active)
            mask.dims = (typemax(Int),)
        end
        @test encoded(a) == encoded(b)
        saved = deserialize(IOBuffer(encoded((a, a, a.planet_active))))
        @test saved[1] === saved[2]
        @test saved[1].planet_active === saved[3]
        @test saved[1].n_planets_active == a.n_planets_active
        @test saved[1].planet_active == a.planet_active
        @test saved[1].noise_active == a.noise_active
        @test saved[1].as_active == a.as_active
        @test all(mask -> mask.dims == (0,), (a.planet_active, a.noise_active, a.as_active))
        # The generic struct stream is the legacy checkpoint representation.
        io = IOBuffer(); s = Serialization.Serializer(io)
        Serialization.writeheader(s); Serialization.serialize_any(s, b)
        old = deserialize(IOBuffer(take!(io)))
        @test old.planet_active == b.planet_active && old.noise_active == b.noise_active
        @test old.as_active == b.as_active
    end
end

@testset "disk evidence retains SS head statistics and chronological windows" begin
    for betas in ([1.0, 0.1, 1e-4], [1e-4, 0.1, 1.0])
        disk = Nereus.DiskEvidenceBlocks(1; len = 10)
        memory = Nereus.EvidenceBlocks(10, Int[], Nereus.EvidenceAccumulator[])
        saved = nothing
        for step in 1:1600
            for eb in (disk, memory)
                a = Nereus._evidence_block!(eb, step, 0, 3)
                for w in 1:3
                    x = sin((step + w) / 30)
                    ll = [-3.0 + 0.1x, -2.0 + 0.1x, -5.0 + x]
                    step % 37 == 0 && w == 1 && (ll[2] = -Inf)
                    Nereus.update_evidence!(a, ll, betas)
                end
            end
            if step == 797  # immutable completed prefix plus a partial active block
                io = IOBuffer()
                serialize(io, (; evidence_blocks = Nereus._evidence_blocks_checkpoint(disk)))
                seekstart(io); saved = deserialize(io)
            end
        end
        @test collect(Nereus._evidence_cuts(disk, 0, 1)) == Nereus._evidence_cuts(memory, 0, 1)
        for from in (1, 11, 401, 791, 1591, 1601)
            a = Nereus._evidence_from(disk, from, 3)
            b = Nereus._evidence_from(memory, from, 3)
            @test ptmem_acc_equal(a, b)
            @test length(a.blocks) <= 128
            @test isequal(Nereus.evidence_report(a, betas), Nereus.evidence_report(b, betas))
            for est in (:hybrid, :ss_plus, :ti_plus)
                @test isequal(Nereus._evidence_halves(disk, from, betas; est),
                              Nereus._evidence_halves(memory, from, betas; est))
            end
        end
        resumed = Nereus.DiskEvidenceBlocks(1; len = 10)
        Nereus._evidence_blocks_restore!(resumed, saved, Nereus.EvidenceAccumulator(3), 0)
        for step in 798:1600
            a = Nereus._evidence_block!(resumed, step, 0, 3)
            for w in 1:3
                x = sin((step + w) / 30)
                ll = [-3.0 + 0.1x, -2.0 + 0.1x, -5.0 + x]
                step % 37 == 0 && w == 1 && (ll[2] = -Inf)
                Nereus.update_evidence!(a, ll, betas)
            end
        end
        @test ptmem_acc_equal(Nereus._evidence_from(resumed, 1, 3), Nereus._evidence_from(disk, 1, 3))
    end
end

@testset "v1 disk evidence migrates without inventing head statistics" begin
    mktempdir() do dir
        betas = [1.0, 0.1, 1e-4]
        old = Nereus.EvidenceBlocks(10, Int[], Nereus.EvidenceAccumulator[])
        for step in 1:60
            a = Nereus._evidence_block!(old, step, 0, 3)
            Nereus.update_evidence!(a, [-3.0, -2.0, -5.0 + sin(step / 20)], betas)
        end
        path = joinpath(dir, "v1.history")
        open(path, "w") do io
            for (start, a) in zip(old.start[1:end-1], old.acc[1:end-1])
                write(io, start)
                for f in (:n, :sum_logL, :sum_logL2, :ss_lse_fwd, :ss_lse_bwd, :n_nonfinite)
                    write(io, getfield(a, f))
                end
                write(io, UInt8(a.started))
            end
        end
        @test filesize(path) == 5 * Nereus._evidence_record_bytes(3, 1)
        # The old active block was a seven-field accumulator too.
        active = deepcopy(old.acc[end])
        active.ss_lse .= NaN; active.head_origin = NaN; active.head_sums .= 0.0
        active.head_n = -1; active.head_lse = NaN
        descriptor = (; storage = :ptmem_evidence_v1, path, len = 10,
                        n_chains = 3, n_completed = 5, start = 51, acc = active)
        disk = Nereus.DiskEvidenceBlocks(1; len = 10)
        Nereus._evidence_blocks_restore!(disk, (; evidence_blocks = descriptor), active, 0)
        @test disk.n_completed == 5
        for (_, a) in Nereus._DiskEvidenceRecords(disk)
            @test a.head_n == -1 && isnan(a.head_lse) && all(isnan, a.ss_lse)
            @test a.n_updates == 10
            @test isempty(a.blocks) && !a.keep_blocks
        end
        for step in 61:160
            a = Nereus._evidence_block!(disk, step, 0, 3)
            Nereus.update_evidence!(a, [-3.0, -2.0, -5.0 + sin(step / 20)], betas)
        end
        for from in (1, 11, 51)
            a = Nereus._evidence_from(disk, from, 3)
            r = Nereus.evidence_report(a, betas)
            @test a.head_n == -1
            @test isinf(r.head.se) && occursin("legacy checkpoint", r.head.why)
            @test isnan(r.ss[1]) && isinf(r.ss[2])
            @test isfinite(r.ss_plus[1]) && isinf(r.ss_plus[2])
            @test isfinite(r.hybrid[1]) && isinf(r.hybrid[2])
        end
        # A window wholly after the legacy prefix has complete new statistics.
        fresh = Nereus._evidence_from(disk, 61, 3)
        @test fresh.head_n == 100
        @test isfinite(Nereus.evidence_report(fresh, betas).ss[2])
        saved = Nereus._evidence_blocks_checkpoint(disk)
        @test saved.storage === :ptmem_evidence_v2
        restored = Nereus.DiskEvidenceBlocks(1; len = 10)
        Nereus._evidence_blocks_restore!(restored, (; evidence_blocks = saved), active, 0)
        @test ptmem_acc_equal(Nereus._evidence_from(restored, 1, 3), Nereus._evidence_from(disk, 1, 3))
        @test ptmem_acc_equal(Nereus._evidence_from(restored, 61, 3), fresh)
        # A checkpoint from the broken merged tree can have complete aggregate
        # moments alongside a v1 disk prefix with no chronological head stats.
        aggregate = Nereus.EvidenceAccumulator(3; keep_blocks = false)
        for step in 1:60
            Nereus.update_evidence!(aggregate, [-3.0, -2.0, -5.0 + sin(step / 20)], betas)
        end
        mixed = Nereus.DiskEvidenceBlocks(1; len = 10)
        mixed_descriptor = merge(descriptor, (; acc = old.acc[end]))
        Nereus._evidence_blocks_restore!(mixed, (; evidence_blocks = mixed_descriptor), aggregate, 0)
        for step in 61:160
            ll = [-3.0, -2.0, -5.0 + sin(step / 20)]
            Nereus.update_evidence!(aggregate, ll, betas)
            Nereus.update_evidence!(Nereus._evidence_block!(mixed, step, 0, 3), ll, betas)
        end
        report = Nereus.evidence_report(Nereus._evidence_with_batches(aggregate, mixed), betas)
        @test isinf(report.head.se) && occursin("legacy checkpoint", report.head.why)
        @test isnan(report.ss[1]) && isinf(report.ss[2])
        @test isinf(report.ss_plus[2]) && isinf(report.hybrid[2])
        # Both descriptor versions relocate beside a moved checkpoint.
        for desc in (descriptor, saved)
            relocated = joinpath(dir, "moved", basename(desc.path))
            mkpath(dirname(relocated)); cp(desc.path, relocated; force = true)
            @test Nereus._pt_relocate_history(desc, dirname(relocated)).path == relocated
        end
    end
end

@testset "HMC evidence chronology survives a change in requested horizon" begin
    parts(y) = (-sum(abs2, y) / 2, -sum(abs2, y .- 1) / 2)
    betas = [1e-4, 0.1, 1.0]
    function run(sweeps; saved = nothing)
        snapshot = Ref{Any}(nothing)
        result = Nereus._pt_hmc_core(parts, 1, saved === nothing ? [[0.1] for _ in betas] : nothing, betas;
            n_sweeps = sweeps, n_warmup = 12, swap_interval = 1, target_accept = 0.8,
            W = 1, progress = false, rng = MersenneTwister(73344), saved,
            save = state -> (snapshot[] = deepcopy(state)))
        return result, snapshot[]
    end
    _, saved = run(220)
    resumed, _ = run(440; saved)
    full, _ = run(440)
    @test resumed.cold_ys == full.cold_ys
    @test resumed.meanlogL == full.meanlogL && resumed.varlogL == full.varlogL
    for f in fieldnames(typeof(full.report))
        @test isequal(getfield(resumed.report, f), getfield(full.report, f))
    end
end

@testset "49adbe7 cold/lp/ladder bit patterns (evidence includes the SS head)" begin
    # Random/BLAS/libm bit patterns are pinned to the requested Docker runtime;
    # the storage/evidence/resume tests below also run on other Julia platforms.
    if VERSION == v"1.13.3" && Sys.islinux() && Sys.ARCH === :aarch64
        expected = readlines(joinpath(@__DIR__, "fixtures", "ptmem_49adbe7.sha256"))
        @test ptmem_fixture() == expected
    else
        @test_skip "49adbe7 bit patterns require nereus-skyplot-ci (Julia 1.13.3, Linux aarch64)"
    end
end

@testset "sampler checkpoints exclude growing diagnostic payloads" begin
    for engine in (:fixed, :transdim)
        retained = Int[]; checkpoint_overhead = Int[]
        mktempdir() do dir
            for steps in (200, 800, 3200)
                tg = ptmem_target()
                path = joinpath(dir, "state.jls")
                kw = (; n_temps = 4, n_walkers = 12, n_steps = steps, n_burnin = 60,
                        seed = 23, thin = 3, show_progress = false, checkpoint = path)
                r = if engine === :fixed
                    sample_pt_emcee(tg, tg.data; kw..., bridge_headline = false)
                else
                    sample_transdim_pt_emcee(tg, tg.data; kw..., td = TransDimConfig(max_kplanet = 1))
                end
                @test r.ladder.betas isa Nereus.DiskHistoryMatrix
                saved = open(deserialize, path).state
                histories = (; saved.evidence_blocks, saved.β_hist, saved.swap_hist, saved.smd_hist)
                @test saved.evidence_blocks.storage === :ptmem_evidence_v2
                @test all(getproperty(histories, f).storage === :ptmem_matrix_v1
                          for f in (:β_hist, :swap_hist, :smd_hist))
                cold_bytes = 8 * (length(saved.samples) + length(saved.lp_samples))
                push!(checkpoint_overhead, filesize(path) - cold_bytes)
                push!(retained, Base.summarysize(histories))
                @info "ptmem sampler" engine steps retained=retained[end] checkpoint=filesize(path) cold_bytes overhead=checkpoint_overhead[end]
            end
        end
        @test maximum(retained) - minimum(retained) <= 128
        @test maximum(checkpoint_overhead) - minimum(checkpoint_overhead) <= 1024
    end
end

@testset "history checkpoint rollback, legacy migration and refusals" begin
    mktempdir() do dir
        betas = [1.0, 0.3, 0.01, 0.0]
        eb = Nereus.DiskEvidenceBlocks(1; path = joinpath(dir, "evidence"))
        legacy = Nereus.EvidenceBlocks(1)
        matrix = Nereus.DiskHistoryMatrix(800, 4; path = joinpath(dir, "ladder"))
        saved = nothing
        for s in 1:800
            matrix[s, :] .= betas .+ s
            for b in (eb, legacy)
                a = Nereus._evidence_block!(b, s, 0, 4)
                Nereus.update_evidence!(a, -betas .* s, betas)
            end
            if s == 127                   # checkpoint inside a block
                io = IOBuffer()
                serialize(io, (; evidence_blocks = Nereus._evidence_blocks_checkpoint(eb),
                                 matrix = Nereus._history_checkpoint(matrix, s)))
                seekstart(io); saved = deserialize(io)
            end
        end
        resumed = Nereus.DiskEvidenceBlocks(1)
        Nereus._evidence_blocks_restore!(resumed, saved, Nereus.EvidenceAccumulator(4), 0)
        m = Nereus.DiskHistoryMatrix(800, 4)
        Nereus._history_restore!(m, saved.matrix, 127)
        for s in 128:800
            m[s, :] .= betas .+ s
            Nereus.update_evidence!(Nereus._evidence_block!(resumed, s, 0, 4), -betas .* s, betas)
        end
        @test Matrix(m) == Matrix(matrix)
        @test isequal(Nereus._evidence_halves(resumed, 1, betas),
                      Nereus._evidence_halves(legacy, 1, betas))
        migrated = Nereus.DiskEvidenceBlocks(1)
        Nereus._evidence_blocks_restore!(migrated, (; evidence_blocks = legacy),
                                         Nereus.EvidenceAccumulator(4), 0)
        @test isequal(Nereus._evidence_halves(migrated, 1, betas),
                      Nereus._evidence_halves(legacy, 1, betas))
        mlegacy = Nereus.DiskHistoryMatrix(800, 4)
        Nereus._history_restore!(mlegacy, Matrix(matrix), 800)
        @test Matrix(mlegacy) == Matrix(matrix)
        # Ordinary saved results are self-contained across Julia sessions.
        expected = Matrix(m)
        io = IOBuffer(); serialize(io, m); seekstart(io)
        rm(m.path)
        @test Matrix(deserialize(io)) == expected

        for (path, word) in ((joinpath(dir, "missing"), "missing"),
                              (joinpath(dir, "short"), "truncated"))
            word == "truncated" && write(path, "short")
            err = try Nereus._pt_history_open(path, 100); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin(word, sprint(showerror, err))
        end
    end
end

@testset "complete sampler resume from legacy array checkpoints" begin
    for engine in (:fixed, :transdim)
        mktempdir() do dir
            path = joinpath(dir, "new.jls")
            kw = (; n_temps = 4, n_walkers = 12, n_burnin = 60, seed = 23,
                    thin = 3, show_progress = false)
            function run(steps; ck = nothing, resume = false)
                tg = ptmem_target()
                if engine === :fixed
                    sample_pt_emcee(tg, tg.data; kw..., n_steps = steps,
                        checkpoint = ck, resume, bridge_headline = false)
                else
                    sample_transdim_pt_emcee(tg, tg.data; kw..., n_steps = steps,
                        checkpoint = ck, resume, td = TransDimConfig(max_kplanet = 1))
                end
            end
            short = run(200; ck = path)
            # History companions are named after their checkpoint, never jl_*.
            others = filter(n -> n != "new.jls" && !startswith(n, "new.jls."), readdir(dir))
            @test isempty(others)
            @test any(n -> startswith(n, "new.jls.history-"), readdir(dir))
            raw = open(deserialize, path)
            st = raw.state
            disk = Nereus.DiskEvidenceBlocks(3)
            Nereus._evidence_blocks_restore!(disk, st, st.evidence, 60)
            old = Nereus.EvidenceBlocks(3)
            for (s, a) in Nereus._DiskEvidenceRecords(disk)
                push!(old.start, s); push!(old.acc, deepcopy(a))
            end
            legacy_state = merge(st, (; evidence_blocks = old,
                β_hist = Matrix(short.ladder.betas), swap_hist = Matrix(short.ladder.swap_rate),
                smd_hist = Matrix(short.ladder.swap_distance)))
            legacy_path = joinpath(dir, "legacy.jls")
            # The merged move logger keeps a companion beside the checkpoint.
            # Renaming this fixture must carry its committed log prefix too.
            engine === :transdim && cp(path * ".moves.csv", legacy_path * ".moves.csv")
            open(legacy_path, "w") do io
                # The old on-disk envelope, ordinary arrays and original struct.
                serialize(io, merge(raw, (; state = legacy_state)))
            end
            resumed, full = run(460; ck = legacy_path, resume = true), run(460)
            @test resumed.chains.value.data == full.chains.value.data
            a = engine === :fixed ? resumed.evidence : resumed.evidence_report
            b = engine === :fixed ? full.evidence : full.evidence_report
            @test isequal(ptmem_report(a), ptmem_report(b))
            @test Matrix(resumed.ladder.swap_distance) == Matrix(full.ladder.swap_distance)
        end
    end
end

@testset "copied and relocated checkpoint companion files" begin
    mktempdir() do dir
        original, moved = joinpath(dir, "original"), joinpath(dir, "moved")
        mkpath(original); mkpath(moved)
        matrix = Nereus.DiskHistoryMatrix(4, 2; path = joinpath(original, "history"))
        for i in 1:4
            matrix[i, :] .= [Float64(i), -Float64(i)]
        end
        expected = Matrix(matrix)
        src, dest = joinpath(original, "state.jls"), joinpath(moved, "state.jls")
        Nereus.write_checkpoint(src, "test", (;),
            (; history = Nereus._history_checkpoint(matrix, 4)))
        cp(src, dest)
        copied = Nereus.read_checkpoint(dest, "test", (;))
        @test copied.history.path == matrix.path
        restored = Nereus.DiskHistoryMatrix(4, 2)
        Nereus._history_restore!(restored, copied.history, 4)
        @test Matrix(restored) == expected
        relocated = joinpath(moved, basename(matrix.path))
        cp(matrix.path, relocated)
        rm(matrix.path)
        portable = Nereus.read_checkpoint(dest, "test", (;))
        @test portable.history.path == relocated
        restored = Nereus.DiskHistoryMatrix(4, 2)
        Nereus._history_restore!(restored, portable.history, 4)
        @test Matrix(restored) == expected
    end
end

@testset "history IO owns its lifetime while streaming" begin
    function stream_without_wrapper()
        matrix = Nereus.DiskHistoryMatrix(2, 1)
        matrix[1, 1] = 1.0; matrix[2, 1] = 2.0
        Nereus._history_flush!(matrix)
        return matrix.io
    end
    io = stream_without_wrapper()
    GC.gc()
    @test isopen(io)
    seekstart(io)
    @test read(io, Float64) == 1.0
    close(io)
end

@testset "cold checkpoint serialization uses a bounded buffer" begin
    x = reshape(collect(1.0:400_000.0), 100_000, 4)
    mktemp() do path, io
        # Warm the method before checking allocation, and stream to a file:
        # an IOBuffer would itself retain a second complete cold payload.
        serialize(io, Nereus._CheckpointSlice(view(x, 1:1, :)))
        seekstart(io); truncate(io, 0)
        alloc = @allocated serialize(io, Nereus._CheckpointSlice(view(x, 1:90_000, :)))
        @test alloc < 200_000
        seekstart(io)
        @test deserialize(io) == x[1:90_000, :]
        seekstart(io)
        expanded = task_local_storage(:nereus_pt_cold_capacity, 120_000) do
            deserialize(io)
        end
        @test size(expanded) == (120_000, 4)
        @test expanded[1:90_000, :] == x[1:90_000, :]
        @test Nereus._pt_cold_buffer(expanded, 120_000, 4) === expanded
        seekstart(io); truncate(io, 0)
        serialize(io, Nereus._CheckpointEnvelope(1, "pt_emcee", (;),
            (; samples = Nereus._CheckpointSlice(view(x, 1:90_000, :)))))
        seekstart(io)
        @test deserialize(io).state.samples == x[1:90_000, :]
        old = x[1:100, :]
        grown = Nereus._pt_cold_buffer(old, 200, 4)
        @test size(grown) == (200, 4)
        @test grown[1:100, :] == old
    end
end

@testset "bounded non-cold histories" begin
    betas = [1.0, 0.3, 0.01, 0.0]
    bytes = Int[]; checkpoints = Int[]
    mktempdir() do dir
        for steps in (200, 800, 3200)
            eb = Nereus.DiskEvidenceBlocks(1; path = joinpath(dir, "ev$steps"))
            old = Nereus.EvidenceBlocks(1)
            ladder = Nereus.DiskHistoryMatrix(steps, 4; path = joinpath(dir, "b$steps"))
            for s in 1:steps
                a = Nereus._evidence_block!(eb, s, 0, 4)
                b = Nereus._evidence_block!(old, s, 0, 4)
                for w in 1:3
                    ll = [-0.1 * (s + w + t) for t in 1:4]
                    Nereus.update_evidence!(a, ll, betas)
                    Nereus.update_evidence!(b, ll, betas)
                end
                ladder[s, :] .= betas
            end
            for from in (1, 51, 151)
                x = Nereus._evidence_from(eb, from, 4)
                y = Nereus._evidence_from(old, from, 4)
                @test ptmem_acc_equal(x, y)
                for est in (:hybrid, :ss_plus, :ti_plus)
                    @test isequal(Nereus._evidence_halves(eb, from, betas; est),
                                  Nereus._evidence_halves(old, from, betas; est))
                end
            end
            snap = (evidence_blocks = Nereus._evidence_blocks_checkpoint(eb),
                    ladder = Nereus._history_checkpoint(ladder, steps))
            io = IOBuffer(); serialize(io, snap)
            push!(checkpoints, position(io))
            push!(bytes, Base.summarysize(eb) + Base.summarysize(ladder))
            @info "ptmem storage" steps old_bytes=Base.summarysize(old) retained_bytes=bytes[end] checkpoint_bytes=checkpoints[end]
        end
    end
    @test maximum(bytes) - minimum(bytes) <= 128
    @test maximum(checkpoints) - minimum(checkpoints) <= 128
end

@testset "bounded optional trans-dimensional birth event log" begin
    @test Nereus._TD_DEBUG_EVENTS isa Nereus.DiskDebugEvents
    events = Nereus.DiskDebugEvents()
    retained = Int[]
    for n in (200, 800, 3200)
        empty!(events)
        for s in 1:n
            push!(events, (Float64(s), 2.0, 42.0, 4.0, -0.5))
        end
        @test length(events) == n
        @test events[end] == (Float64(n), 2.0, 42.0, 4.0, -0.5)
        push!(retained, Base.summarysize(events))
    end
    @test maximum(retained) - minimum(retained) <= 128
    expected = collect(events)
    io = IOBuffer(); serialize(io, events); seekstart(io)
    rm(events.path)
    @test collect(deserialize(io)) == expected
    empty!(events)
    @test isempty(events)

    empty!(Nereus._TD_DEBUG_EVENTS)
    Nereus._td_debug!(false, 1, 2, 42.0, 4)
    @test isempty(Nereus._TD_DEBUG_EVENTS)
    Threads.@threads for s in 1:100
        Nereus._td_debug!(true, s, 2, 42.0, 4, -0.5)
    end
    @test length(Nereus._TD_DEBUG_EVENTS) == 100
    @test sort(first.(collect(Nereus._TD_DEBUG_EVENTS))) == collect(1.0:100.0)
    empty!(Nereus._TD_DEBUG_EVENTS)
end

@testset "HMC pilot keeps moments, not parameter history" begin
    parts(y) = (-sum(abs2, y) / 2, -sum(abs2, y .- 1) / 2)
    function pilot(record_cold)
        snapshots = Any[]
        result = Nereus._pt_hmc_core(parts, 1, [[0.1] for _ in 1:3], [0.0, 0.3, 1.0];
            n_sweeps = 30, n_warmup = 30, swap_interval = 1, target_accept = 0.8,
            W = 1, progress = false, rng = MersenneTwister(73344), record_cold,
            save = state -> push!(snapshots, state))
        return result, snapshots[end]
    end
    kept, a = pilot(true)
    streamed, b = pilot(false)
    @test length(kept.cold_ys) == 30
    @test isempty(streamed.cold_ys) && isempty(b.cold_ys)
    @test isequal(ptmem_report(kept.report), ptmem_report(streamed.report))
    @test kept.meanlogL == streamed.meanlogL
    @test kept.varlogL == streamed.varlogL
    @test a.θ == b.θ && a.logL == b.logL
    @test rand(copy(a.sweep_rng), 10) == rand(copy(b.sweep_rng), 10)
end
