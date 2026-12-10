# Sampler checkpoints: a run's whole state on disk, so a killed run, or a
# finished one that has not mixed, can be continued instead of started over.
#
# A sampler that supports this takes `checkpoint` (a path), `checkpoint_interval`
# (seconds) and `resume`. It writes `write_checkpoint` during the run and at its
# end, and with `resume = true` restores from `read_checkpoint` instead of
# initialising. What goes in the state is the sampler's business; the rule is
# that the continuation is bit-identical to an uninterrupted run, so everything
# the step loop reads or writes is saved: positions, RNG streams, adaptation
# state, counters, histories and the draws kept so far.
#
# The fingerprint guards against continuing the wrong run. It carries what fixes
# the target (parameter names, priors, data) plus every sampler setting the
# chain depends on; `read_checkpoint` refuses a mismatch and names the fields.
# Settings that only change how long the run is (`n_steps` and the like) are
# deliberately left out: extending a run is the point.

using Serialization

# BitVector does not initialize its unused `dims` field. Julia's generic
# serializer still writes it, making a matrix of transdim masks vary in size
# with allocator contents. Keep the existing struct wire layout, but write the
# logical dimensions. Use the original objects in the cycle table so aliases
# survive, and leave the sampler's masks untouched.
function _serialize_td_mask(s::Serialization.AbstractSerializer, mask::BitVector)
    Serialization.serialize_cycle(s, mask) && return
    Serialization.serialize_type(s, BitVector, true)
    serialize(s, mask.chunks)
    serialize(s, length(mask))
    serialize(s, (length(mask),))
end

function Serialization.serialize(s::Serialization.AbstractSerializer, state::TransDimState)
    Serialization.serialize_cycle(s, state) && return
    Serialization.serialize_type(s, TransDimState, true)
    for f in fieldnames(TransDimState)
        value = getfield(state, f)
        value isa BitVector ? _serialize_td_mask(s, value) : serialize(s, value)
    end
end

const _CHECKPOINT_FORMAT = 1

# Serialize state fields individually rather than encoding their NamedTuple's
# concrete field types. Streaming fields can then deserialize to ordinary
# arrays without requiring the original temporary view/wrapper types.
struct _CheckpointEnvelope
    format::Int
    sampler::String
    fingerprint::NamedTuple
    state::NamedTuple
end

function Serialization.serialize(s::Serialization.AbstractSerializer, ck::_CheckpointEnvelope)
    Serialization.serialize_type(s, _CheckpointEnvelope)
    serialize(s, ck.format)
    serialize(s, ck.sampler)
    serialize(s, ck.fingerprint)
    serialize(s, keys(ck.state))
    for value in values(ck.state)
        serialize(s, value)
    end
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{_CheckpointEnvelope})
    format = deserialize(s)
    sampler = deserialize(s)
    fingerprint = deserialize(s)
    ks = deserialize(s)
    vs = Tuple(deserialize(s) for _ in ks)
    return (; format, sampler, fingerprint, state = NamedTuple{ks}(vs))
end

"""
    run_fingerprint(params, data; settings...) -> NamedTuple

What a checkpoint must match before a run may continue from it: the unfrozen
parameter names, the priors, the rest of the model (`params.config`: external
priors, stability, instruments, sharing, ...), all of the data, the two
process-wide informed-birth switches, and the sampler `settings` passed as
keywords. Priors and model are hashed separately only so a refusal can say which.
A model that samples ρ_circ (`density_chart_key`) carries one more entry.
Astrometric orbits not already domain-checked by RV data carry
`astrom_bound_orbits`, so checkpoints with the earlier eccentricity support
cannot restore cached likelihoods under the bound-orbit model.
"""
function run_fingerprint(params::Params, data::Data; settings...)
    astrom_domain = has_astrometry(data) &&
        any(k -> has_AS(params.layout.planet_blocks[k]) &&
                 (!has_rv(params.config.planet_modes[k]) || n_rv(data) == 0),
            eachindex(params.layout.planet_blocks)) ?
        (; astrom_bound_orbits = 1) : (;)
    dr4_noise = params.config.dr4_transit_jitter ?
        (; dr4_transit_instruments = data.iad === nothing ? Bool[] : copy(data.iad.dr4)) : (;)
    hip_frame = data.hip_frame_offset === nothing ? (;) :
        (; hip_frame_instruments = data.iad === nothing ? Bool[] : data.iad.hip_id .> 0)
    return (; names = copy(params.layout.unfrozen_names),
              priors = content_hash(params.config.priors),
              model = content_hash(params.config), data = content_hash(data),
              informed_birth = (GP_INFORMED_BIRTH[], AD_INFORMED_BIRTH[]),
              density_chart_key(params)..., astrom_domain..., dr4_noise..., hip_frame..., settings...)
end

"""
    content_hash(x) -> UInt

A hash of `x` by content, the same in every process: numbers, strings and
symbols by value, arrays and tuples every element (not a sample, as Base.hash
takes of a long array), dictionaries and sets
in sorted order, any other struct field by field under its bare type name.
Not `repr`, whose module prefixes depend on what the caller imported (`using
Nereus` prints `ActivityDecorrelation(...)`, `import Nereus` prints
`Nereus.ActivityDecorrelation(...)`), and not the default `hash`, which falls
back to `objectid` for mutable structs. Functions count by name only.
"""
content_hash(x) = _content_hash(x, zero(UInt), IdDict{Any,Nothing}())

function _content_hash(x, h::UInt, seen::IdDict{Any,Nothing})
    x isa Union{Number, AbstractString, AbstractChar, Nothing, Missing} && return hash(x, h)
    x isa Symbol && return hash(String(x), hash("Symbol", h))
    x isa Enum && return hash(Int(x), hash(string(nameof(typeof(x))), h))
    x isa Type && return hash(x isa DataType ? string(nameof(x)) : string(x), h)
    x isa Function && return hash(string(nameof(x)), h)
    if x isa AbstractArray{<:Union{Number, Bool}}
        # Every element: Base.hash reads only a sample of an array of 8192 or more,
        # so one changed point of a long light curve would leave it unchanged.
        h = hash(size(x), h)
        for v in x
            h = hash(v, h)
        end
        return h
    end
    if ismutable(x)
        haskey(seen, x) && return hash(:cycle, h)
        seen[x] = nothing
    end
    h = hash(string(nameof(typeof(x))), h)
    if x isa AbstractDict
        for k in sort!(collect(keys(x)); by = string)
            h = _content_hash(x[k], _content_hash(k, h, seen), seen)
        end
    elseif x isa AbstractSet
        for e in sort!([_content_hash(e, zero(UInt), seen) for e in x])
            h = hash(e, h)
        end
    elseif x isa Union{AbstractArray, Tuple}
        h = hash(x isa Tuple ? length(x) : size(x), h)
        for e in x
            h = _content_hash(e, h, seen)
        end
    elseif x isa NamedTuple
        for (k, v) in pairs(x)
            h = _content_hash(v, hash(k, h), seen)
        end
    elseif fieldcount(typeof(x)) == 0
        h = hash(string(x), h)
    else
        for f in fieldnames(typeof(x))
            isdefined(x, f) || continue
            _hash_skip(x, f) && continue
            h = _content_hash(getfield(x, f), hash(f, h), seen)
        end
    end
    return h
end

# Fields added to a hashed struct AFTER checkpoints of it were written are left
# out of the hash while they hold the value that reproduces the old model, so
# a run checkpointed before the field existed still resumes (its model is the
# same model). Anything else is hashed as usual.
_hash_skip(x, f::Symbol) = false
# Derived proposal caches carry no new fitted content. Preserve posterior noise
# fingerprints from before these caches existed.
_hash_skip(x::_PosteriorNoiseProposal, f::Symbol) = f in (:prepared,:active,:pairs)
_hash_skip(x::ParamsConfig, f::Symbol) =
    (f === :dr4_transit_jitter && !x.dr4_transit_jitter) ||
    (f === :obliquity && is_default_obliquity(x.obliquity)) ||
    (f === :tt_jitter && isempty(x.tt_jitter)) ||
    (f === :ttv_epochs && isempty(x.ttv_epochs)) ||
    (f === :phot_trend_orders && isempty(x.phot_trend_orders)) ||
    # Every companion dark is the model before `companion_light` existed. A
    # single-lined astrometric slot defaults to `:ms`, which IS a different
    # model for a stellar companion, so its old checkpoints are refused.
    (f === :companion_light && all(c -> c.mode === :dark, x.companion_light))
# `density` is carried by the fingerprint's own entry (`density_chart_key`),
# present only where the reparametrization is active: a model it leaves alone
# is the model it was, under either value.
_hash_skip(x::ParametrizationConfig, f::Symbol) =
    (f === :sample_a_Rs && !x.sample_a_Rs) || f === :density
# No Hipparcos scan geometry: the HGCA/G23H Hipparcos epoch is instantaneous,
# as it was in every run before the field existed.
# No measured transit times: the model of every run before the field existed.
# `t_phot_sorted` is `t_phot` in time order, which `t_phot` already hashes.
_hash_skip(x::Data, f::Symbol) = (f === :hip_scans && x.hip_scans === nothing) ||
                                 (f === :transit_times && isempty(x.transit_times)) ||
                                 (f === :ccf && isempty(x.ccf)) ||
                                 (f === :hip_frame_offset && x.hip_frame_offset === nothing) ||
                                 f === :t_phot_sorted
_hash_skip(x::RelAstromData, f::Symbol) = f === :instrument && all(isempty, x.instrument)
# Provenance changes the likelihood only with the opt-in model. In that case
# run_fingerprint carries it explicitly; otherwise old data hashes are retained.
_hash_skip(x::IADData, f::Symbol) = f in (:dr4, :hip_id, :hip_reduction) ||
    (f === :likelihood_weight && all(==(1.0), x.likelihood_weight))
# CCF options added after 0.9.6, at the values that reproduce its model: no γ
# trend (and then no use for its reference time), independent widths and
# pixels.
_hash_skip(x::CCFComponent, f::Symbol) = f === :trend && x.trend == 0
_hash_skip(x::CCFSet, f::Symbol) =
    (f === :trend_t_ref && !has_trend(x)) ||
    (f === :shared_fwhm && !x.shared_fwhm) ||
    (f === :pixel_correlation && x.pixel_correlation === :independent) ||
    (f === :resolution_kms && isnan(x.resolution_kms))
# Per-coordinate epochs equal to `epochs`: the epochs every HGCA had before.
_hash_skip(x::HGCAData, f::Symbol) =
    (f === :epochs_ra && x.epochs_ra == x.epochs) ||
    (f === :epochs_dec && x.epochs_dec == x.epochs)

"""
    write_checkpoint(path, sampler, fingerprint, state::NamedTuple)

Write `state` to `path`, replacing any previous checkpoint atomically: the new
file is written beside it and renamed over it, so a run killed mid-write leaves
the last complete checkpoint in place.
"""
function write_checkpoint(path::AbstractString, sampler::AbstractString,
                          fingerprint::NamedTuple, state::NamedTuple)
    dest = abspath(path)
    mkpath(dirname(dest))
    # Unique and on the same filesystem as the destination. In particular,
    # never use mv(...; force=true): it removes the destination before rename,
    # leaving a kill window in which the previous checkpoint no longer exists.
    tmp, io = mktemp(dirname(dest); cleanup = false)
    try
        serialize(io, _CheckpointEnvelope(_CHECKPOINT_FORMAT, String(sampler), fingerprint, state))
        flush(io)
        close(io)
        if Sys.isunix()
            # POSIX rename replaces an existing file atomically. No unlink or
            # copy fallback: a failed rename must leave the old file intact.
            Base.systemerror("checkpoint rename", ccall(:rename, Cint,
                (Cstring, Cstring), tmp, dest) != 0)
        else
            Base.Filesystem.rename(tmp, dest)
        end
    finally
        isopen(io) && close(io)
        ispath(tmp) && rm(tmp)  # only this write's private temporary file
    end
    return path
end

"""
    read_checkpoint(path, sampler, fingerprint) -> NamedTuple

The `state` saved at `path` by `sampler`. Throws if there is no checkpoint, if
it was written by another sampler or format, or if its fingerprint differs from
`fingerprint`, listing the fields that differ.
"""
function read_checkpoint(path::AbstractString, sampler::AbstractString,
                         fingerprint::NamedTuple; cold_capacity::Union{Nothing,Integer} = nothing)
    isfile(path) || throw(ArgumentError(
        "resume = true, but there is no checkpoint at $path"))
    ck = if cold_capacity === nothing
        open(deserialize, path)
    else
        task_local_storage(:nereus_pt_cold_capacity, Int(cold_capacity)) do
            open(deserialize, path)
        end
    end
    (ck isa NamedTuple && get(ck, :format, nothing) == _CHECKPOINT_FORMAT) ||
        throw(ArgumentError("$path is not a Nereus checkpoint of format " *
                            "$_CHECKPOINT_FORMAT"))
    ck.sampler == sampler || throw(ArgumentError(
        "$path was written by $(ck.sampler), not $sampler"))
    saved = ck.fingerprint
    # Missing stray_* fields describe the sampler before resets existed.
    # They match disabled resets regardless of their unused tuning settings;
    # fields recorded by both runs must still match exactly.
    resets_disabled = get(fingerprint, :stray_reset, false) === false
    diffs = String[string(k) for k in union(keys(fingerprint), keys(saved))
                   if !(resets_disabled && !haskey(saved, k) &&
                        startswith(string(k), "stray_")) &&
                      !isequal(get(fingerprint, k, missing), get(saved, k, missing))]
    if "density" in diffs
        haskey(fingerprint, :density) && throw(ArgumentError(
            "$path was written before this model sampled the circular-equivalent " *
            "density: its walkers hold ρ★ and (e, ω), which this run samples as " *
            "rho_circ_k / eta_k (density = :rho_circ, the default). Start the run " *
            "afresh, or resume it with the parametrization's density = :rho_star."))
        throw(ArgumentError(
            "$path was written by a run that sampled the circular-equivalent " *
            "density (rho_circ_k / eta_k, density = :rho_circ); this one samples ρ★ " *
            "and (e, ω). Resume it with density = :rho_circ."))
    end
    isempty(diffs) || throw(ArgumentError(
        "$path was written by a different run; these differ: " * join(diffs, ", ")))
    return _pt_relocate_history(ck.state, dirname(abspath(path)))
end
