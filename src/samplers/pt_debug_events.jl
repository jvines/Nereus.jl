# Optional trans-dimensional autopsy events. Keep the complete readable log on
# disk, including hot-rung events, without retaining a vector per sampler step.
mutable struct DiskDebugEvents <: AbstractVector{NTuple{5,Float64}}
    path::String
    io::Union{Nothing,IOStream}
    n::Int
end

function DiskDebugEvents()
    return DiskDebugEvents("", nothing, 0)
end

Base.size(events::DiskDebugEvents) = (events.n,)
Base.IndexStyle(::Type{DiskDebugEvents}) = IndexLinear()

function _debug_events_open!(events::DiskDebugEvents)
    if events.io === nothing
        path, io = mktemp()
        events.path = path; events.io = io
    end
    return events.io::IOStream
end

function Base.push!(events::DiskDebugEvents, event::NTuple{5,Float64})
    io = _debug_events_open!(events)
    seek(io, events.n * 5 * sizeof(Float64))
    write(io, event...)
    events.n += 1
    return events
end

function Base.getindex(events::DiskDebugEvents, i::Int)
    @boundscheck checkbounds(events, i)
    io = events.io::IOStream
    seek(io, (i - 1) * 5 * sizeof(Float64))
    return ntuple(_ -> read(io, Float64), Val(5))
end

function Base.empty!(events::DiskDebugEvents)
    if events.io !== nothing
        truncate(events.io, 0); seekstart(events.io)
    end
    events.n = 0
    return events
end

# Saved debug logs, like saved ladder results, contain their own payload.
function Serialization.serialize(s::Serialization.AbstractSerializer, events::DiskDebugEvents)
    Serialization.serialize_type(s, DiskDebugEvents)
    serialize(s, events.n)
    if events.n > 0
        flush(events.io); seekstart(events.io)
        _stream_history_bytes!(s.io, events.io, events.n * 5 * sizeof(Float64))
    end
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{DiskDebugEvents})
    n = deserialize(s)
    events = DiskDebugEvents()
    if n > 0
        io = _debug_events_open!(events)
        _stream_history_bytes!(io, s.io, n * 5 * sizeof(Float64))
        flush(io)
        events.n = n
    end
    return events
end
