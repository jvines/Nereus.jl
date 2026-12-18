# Exact diagnostic histories on disk. Only a ladder row and an active evidence
# block live in RAM. Completed prefixes are immutable: a checkpoint references
# their lengths, so later appends (even a killed write) cannot change its state.
# EvidenceBlocks remains unchanged for legacy checkpoint deserialization.

function _pt_history_file(checkpoint, path)
    if path !== nothing
        dest = abspath(path)
        mkpath(dirname(dest))
        return dest, open(dest, "w+")
    end
    if checkpoint === nothing
        return mktemp()
    end
    # Named after the checkpoint, so the companions are recognisable beside it
    # and never mistaken for leftover temporary files. A counter, not an RNG:
    # naming must not consume random numbers.
    dir = dirname(abspath(checkpoint))
    mkpath(dir)
    stem = joinpath(dir, basename(checkpoint) * ".history-")
    i = 1
    while ispath(stem * string(i))
        i += 1
    end
    dest = stem * string(i)
    return dest, open(dest, "w+")
end

function _pt_history_open(path, bytes)
    isfile(path) || throw(ArgumentError(
        "PT checkpoint companion file is missing: $path. Keep the history files " *
        "beside the checkpoint when moving or restoring a run."))
    filesize(path) >= bytes || throw(ArgumentError(
        "PT checkpoint companion file is truncated: $path; needs at least $bytes bytes"))
    return open(path, "r")
end

function _stream_history_bytes!(dest::IO, src::IO, bytes::Integer)
    buffer = Vector{UInt8}(undef, min(65536, bytes))
    left = bytes
    while left > 0
        resize!(buffer, min(length(buffer), left))
        read!(src, buffer)
        write(dest, buffer)
        left -= length(buffer)
    end
    return dest
end

function _copy_history_prefix!(dest::IOStream, path, bytes::Integer)
    src = _pt_history_open(path, bytes)
    try
        seekstart(dest); truncate(dest, 0)
        _stream_history_bytes!(dest, src, bytes)
        flush(dest)
    finally
        close(src)
    end
    return dest
end

# Persistent histories are created next to the checkpoint. Store their names
# with the state, but resolve them against the checkpoint being opened so the
# entire set can be moved to another directory or mounted at another path.
function _pt_relocate_history(x::NamedTuple, dir)
    storage = get(x, :storage, nothing)
    if storage in (:ptmem_matrix_v1, :ptmem_evidence_v1, :ptmem_evidence_v2)
        relocated = joinpath(dir, basename(x.path))
        # A main-file-only copy can still borrow the original immutable prefix.
        # Restoring copies it into fresh files next to the new checkpoint.
        path = isfile(relocated) || !isfile(x.path) ? relocated : x.path
        return merge(x, (; path))
    end
    return map(v -> _pt_relocate_history(v, dir), x)
end
_pt_relocate_history(x, dir) = x

mutable struct DiskHistoryMatrix <: AbstractMatrix{Float64}
    path::String
    io::IOStream
    nrows::Int
    ncols::Int
    written::Int
    row::Int
    buffer::Vector{Float64}
end

function DiskHistoryMatrix(nrows::Integer, ncols::Integer; checkpoint = nothing, path = nothing)
    p, io = _pt_history_file(checkpoint, path)
    m = DiskHistoryMatrix(p, io, nrows, ncols, 0, 0, zeros(ncols))
    return m
end

Base.size(m::DiskHistoryMatrix) = (m.nrows, m.ncols)

function _history_flush!(m::DiskHistoryMatrix)
    if m.row > 0
        seek(m.io, (m.row - 1) * m.ncols * sizeof(Float64))
        write(m.io, m.buffer)
        m.written = max(m.written, m.row)
    end
    flush(m.io)
    return m
end

@inline function Base.getindex(m::DiskHistoryMatrix, i::Int, j::Int)
    @boundscheck checkbounds(m, i, j)
    i == m.row && return m.buffer[j]
    i <= m.written || throw(ArgumentError("ladder row $i has not been recorded"))
    seek(m.io, ((i - 1) * m.ncols + j - 1) * sizeof(Float64))
    return read(m.io, Float64)
end

@inline function Base.setindex!(m::DiskHistoryMatrix, value, i::Int, j::Int)
    @boundscheck checkbounds(m, i, j)
    if i != m.row
        _history_flush!(m)
        i == m.written + 1 || throw(ArgumentError("ladder rows must be recorded in order"))
        fill!(m.buffer, 0.0)
        m.row = i
    end
    m.buffer[j] = value
    return value
end

function _history_checkpoint(m::DiskHistoryMatrix, rows::Integer)
    _history_flush!(m)
    return (; storage = :ptmem_matrix_v1, path = m.path, nrows = Int(rows), ncols = m.ncols)
end

function _history_restore!(m::DiskHistoryMatrix, saved, rows::Integer)
    if saved isa AbstractMatrix                 # checkpoints through 49adbe7
        size(saved) == (rows, m.ncols) || throw(ArgumentError("checkpoint ladder size differs"))
        for i in 1:rows, j in 1:m.ncols
            m[i, j] = saved[i, j]
        end
        _history_flush!(m)
    else
        get(saved, :storage, nothing) === :ptmem_matrix_v1 ||
            throw(ArgumentError("unsupported PT ladder history checkpoint"))
        (saved.nrows == rows && saved.ncols == m.ncols) ||
            throw(ArgumentError("checkpoint ladder size differs"))
        _copy_history_prefix!(m.io, saved.path, rows * m.ncols * sizeof(Float64))
    end
    m.written = rows; m.row = 0
    return m
end

# Results keep the same matrix interface without copying histories into RAM.
function _ladder_history(b::DiskHistoryMatrix, s::DiskHistoryMatrix,
                         d::DiskHistoryMatrix, acc::EvidenceAccumulator,
                         n_done::Int, n_burnin::Int)
    for m in (b, s, d)
        _history_flush!(m)
        m.nrows = n_done
    end
    return LadderHistory(b, s, d, _mean_logL(acc), min(n_burnin, n_done))
end

function Serialization.serialize(s::Serialization.AbstractSerializer, m::DiskHistoryMatrix)
    Serialization.serialize_type(s, DiskHistoryMatrix)
    serialize(s, size(m))
    _history_flush!(m)
    seekstart(m.io)
    # Ordinary persisted results are self-contained. Only the explicit sampler
    # checkpoint descriptors reference companion files.
    _stream_history_bytes!(s.io, m.io, m.nrows * m.ncols * sizeof(Float64))
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{DiskHistoryMatrix})
    rows, cols = deserialize(s)
    m = DiskHistoryMatrix(rows, cols)
    _stream_history_bytes!(m.io, s.io, rows * cols * sizeof(Float64))
    flush(m.io)
    m.written = rows
    return m
end

mutable struct DiskEvidenceBlocks
    len::Int
    path::String
    io::IOStream
    n_chains::Int
    n_completed::Int
    start::Int
    acc::EvidenceAccumulator
end

function DiskEvidenceBlocks(thin::Integer; len = thin * cld(50, thin),
                             checkpoint = nothing, path = nothing)
    p, io = _pt_history_file(checkpoint, path)
    eb = DiskEvidenceBlocks(len, p, io, 0, 0, 0, EvidenceAccumulator(0; keep_blocks = false))
    return eb
end

# Native fixed-width records, used only on the checkpoint's Julia platform.
# v2 adds ordinary SS, centered head moments, reverse weights and update counts.
# Chronological batches are rebuilt from these records, never retained twice.
_evidence_record_bytes(n, version = 2) = version == 1 ?
    sizeof(Int) * (1 + 2n) + sizeof(Float64) * (4n - 2) + 1 :
    sizeof(Int) * (3 + 2n) + sizeof(Float64) * (5n + 3) + 1

function _write_evidence_record!(eb::DiskEvidenceBlocks)
    seek(eb.io, eb.n_completed * _evidence_record_bytes(eb.n_chains))
    write(eb.io, eb.start)
    a = eb.acc
    for f in (:n, :sum_logL, :sum_logL2, :ss_lse_fwd, :ss_lse_bwd, :n_nonfinite,
              :ss_lse, :head_origin, :head_sums, :head_n, :head_lse, :n_updates)
        write(eb.io, getfield(a, f))
    end
    write(eb.io, UInt8(a.started))
    eb.n_completed += 1
end

function _read_evidence_record!(io::IO, a::EvidenceAccumulator; version = 2)
    start = read(io, Int)
    for f in (:n, :sum_logL, :sum_logL2, :ss_lse_fwd, :ss_lse_bwd, :n_nonfinite)
        read!(io, getfield(a, f))
    end
    if version == 2
        read!(io, a.ss_lse)
        a.head_origin = read(io, Float64)
        read!(io, a.head_sums)
        a.head_n = read(io, Int)
        a.head_lse = read(io, Float64)
        a.n_updates = read(io, Int)
    end
    a.started = read(io, UInt8) != 0
    if version == 1
        # Match the legacy EvidenceAccumulator checkpoint deserializer. The
        # missing moments/SS expectations cannot be recovered from log-L sums.
        fill!(a.ss_lse, a.started ? NaN : -Inf)
        a.head_origin = NaN
        fill!(a.head_sums, 0.0)
        a.head_n = a.started ? -1 : 0
        a.head_lse = a.started ? NaN : -Inf
        a.n_updates = maximum(a.n; init = 0)
    end
    return start
end

function _evidence_block!(eb::DiskEvidenceBlocks, step::Integer, b_end::Integer,
                          n_chains::Integer)
    if eb.start == 0 || ((step - b_end - 1) % eb.len == 0 && eb.start != step)
        eb.start == 0 || _write_evidence_record!(eb)
        eb.n_chains = n_chains
        eb.start = step
        eb.acc = EvidenceAccumulator(n_chains; keep_blocks = false)
    end
    return eb.acc
end

struct _DiskEvidenceRecords
    blocks::DiskEvidenceBlocks
end
Base.IteratorSize(::Type{_DiskEvidenceRecords}) = Base.SizeUnknown()

function Base.iterate(it::_DiskEvidenceRecords,
                      state = (1, EvidenceAccumulator(it.blocks.n_chains; keep_blocks = false)))
    i, scratch = state
    eb = it.blocks
    i > eb.n_completed + (eb.start > 0) && return nothing
    if i > eb.n_completed
        return ((eb.start, eb.acc), (i + 1, scratch))
    end
    seek(eb.io, (i - 1) * _evidence_record_bytes(eb.n_chains))
    start = _read_evidence_record!(eb.io, scratch)
    return ((start, scratch), (i + 1, scratch))
end

_evidence_cuts(eb::DiskEvidenceBlocks, b_end::Integer, thin::Integer) =
    ((s - b_end - 1) ÷ thin for (s, _) in _DiskEvidenceRecords(eb)
     if (s - b_end - 1) % thin == 0)

_evidence_from(eb::DiskEvidenceBlocks, from::Integer, n_chains::Integer) =
    _evidence_from_records(_DiskEvidenceRecords(eb), from, n_chains)

_evidence_halves(eb::DiskEvidenceBlocks, from::Integer, betas::AbstractVector;
                 est::Symbol = :hybrid) =
    _evidence_halves_records(_DiskEvidenceRecords(eb), from, betas; est)

function _evidence_blocks_checkpoint(eb::DiskEvidenceBlocks)
    flush(eb.io)
    return (; storage = :ptmem_evidence_v2, path = eb.path, len = eb.len,
              n_chains = eb.n_chains, n_completed = eb.n_completed,
              start = eb.start, acc = eb.acc)
end

function _evidence_blocks_restore!(eb::DiskEvidenceBlocks, ck, evidence_acc, b_end::Integer)
    c = get(ck, :evidence_blocks, nothing)
    if c isa NamedTuple && get(c, :storage, nothing) in (:ptmem_evidence_v1, :ptmem_evidence_v2)
        eb.n_chains = c.n_chains
        if c.storage === :ptmem_evidence_v2
            _copy_history_prefix!(eb.io, c.path, c.n_completed * _evidence_record_bytes(c.n_chains))
            eb.n_completed = c.n_completed
        else
            # Convert the immutable v1 prefix one record at a time; all future
            # appends use v2, including after another checkpoint/resume.
            src = _pt_history_open(c.path, c.n_completed * _evidence_record_bytes(c.n_chains, 1))
            try
                eb.acc = EvidenceAccumulator(c.n_chains; keep_blocks = false)
                for _ in 1:c.n_completed
                    eb.start = _read_evidence_record!(src, eb.acc; version = 1)
                    _write_evidence_record!(eb)
                end
            finally
                close(src)
            end
        end
        eb.start = c.start; eb.acc = deepcopy(c.acc)
        # Keep the caller's block length when migrating older histories.
        # New HMC histories always record one sweep per block.
    elseif c isa EvidenceBlocks
        for (s, a) in zip(c.start, c.acc)
            eb.start == 0 || _write_evidence_record!(eb)
            eb.n_chains = length(a.n); eb.start = s; eb.acc = deepcopy(a)
        end
    elseif c !== nothing
        throw(ArgumentError("unsupported PT evidence history checkpoint"))
    elseif evidence_acc.started
        eb.n_chains = length(evidence_acc.n)
        eb.start = b_end + 1; eb.acc = deepcopy(evidence_acc)
    end
    # Completed summaries already live in the single chronological store.
    eb.acc.blocks = EvidenceAccumulator[]
    eb.acc.keep_blocks = false
    evidence_acc.blocks = EvidenceAccumulator[]
    evidence_acc.keep_blocks = false
    return eb
end

# A checkpoint's cold slices must not create another full cold-chain array.
# Custom serialization writes just the retained values through a 64 KiB buffer;
# deserialization returns an ordinary Array, including for legacy callers.
struct _CheckpointSlice{A<:AbstractArray{Float64}}
    data::A
end

# A non-parametric wire tag keeps checkpoint files independent of view types.
struct _CheckpointSliceTag end

function Serialization.serialize(s::Serialization.AbstractSerializer, x::_CheckpointSlice)
    Serialization.serialize_type(s, _CheckpointSliceTag)
    serialize(s, size(x.data))
    buffer = Vector{Float64}(undef, min(8192, length(x.data)))
    offset = 0
    while offset < length(x.data)
        n = min(length(buffer), length(x.data) - offset)
        resize!(buffer, n)
        @inbounds for j in 1:n
            buffer[j] = x.data[offset + j]
        end
        write(s.io, buffer)
        offset += n
    end
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{_CheckpointSliceTag})
    dims = deserialize(s)
    capacity = max(dims[1], get(task_local_storage(), :nereus_pt_cold_capacity, 0))
    capacity == dims[1] && return read!(s.io, Array{Float64}(undef, dims))
    # Read straight into the continuation's capacity, skipping each column's
    # unfilled tail. Never materialize an additional full array of saved draws.
    out = Array{Float64}(undef, (capacity, Base.tail(dims)...))
    buffer = Vector{Float64}(undef, min(8192, dims[1]))
    for col in 1:prod(Base.tail(dims))
        offset = 0
        while offset < dims[1]
            n = min(8192, dims[1] - offset)
            resize!(buffer, n)
            read!(s.io, buffer)
            copyto!(out, (col - 1) * capacity + offset + 1, buffer, 1, n)
            offset += n
        end
    end
    return out
end

_pt_cold_capacity(n_steps, n_burnin, thin, n_walkers) =
    max(1, max(0, cld(n_steps - n_burnin, thin)) * n_walkers)

_pt_cold_buffer(::Nothing, rows, dims...) = Array{Float64}(undef, rows, dims...)

function _pt_cold_buffer(saved::Array{Float64}, rows, dims...)
    Base.tail(size(saved)) == dims || throw(ArgumentError("checkpoint cold draw dimensions differ"))
    size(saved, 1) >= rows && return saved
    # Legacy checkpoints deserialize ordinary arrays at their old size. This
    # one-time migration is the only resume path that copies saved cold draws.
    out = Array{Float64}(undef, rows, dims...)
    selectdim(out, 1, 1:size(saved, 1)) .= saved
    return out
end
