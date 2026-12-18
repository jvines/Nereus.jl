# Initialization validation is deliberately outside sampler loops: no random
# draws or coordinate changes for an existing positional point.
function _validate_init(init, params::Params; param_axis::Int = 2)
    init === nothing && return nothing
    names = params.layout.unfrozen_names
    n = length(names)
    ordered = join(names, ", ")
    mismatch(got) = throw(ArgumentError(
        "init has $got parameter values; model has $n free (unfrozen) parameters. " *
        "Parameter names in order: [$ordered]"))
    if init isa AbstractDict
        named = Dict{String,Any}()
        for (key, value) in pairs(init)
            key isa Union{Symbol,AbstractString} || throw(ArgumentError(
                "init parameter names must be strings or symbols; valid names in order: [$ordered]"))
            name = String(key)
            haskey(named, name) && throw(ArgumentError("init repeats parameter $name"))
            named[name] = value
        end
        unknown = sort!(collect(setdiff(keys(named), names)))
        isempty(unknown) || throw(ArgumentError(
            "init has unknown parameter names: $(join(unknown, ", ")). " *
            "Valid unfrozen parameter names in order: [$ordered]"))
        # Circular windows may have moved after an earlier fit. Validate the
        # same physical angle in the current chart, as positional starts do.
        point = [get(named, name, 0.0) isa Real && isfinite(get(named, name, 0.0)) ?
                 Float64(get(named, name, 0.0)) : 0.0 for name in names]
        circular_relabel_point!(point, params)
        for (i, name) in enumerate(names)
            haskey(named, name) || continue
            value = named[name]
            ps = params.layout.unfrozen_priors[i]
            value isa Real && isfinite(value) && in_support(ps, point[i]) &&
                insupport(ps.dist, point[i]) || throw(ArgumentError(
                    "init value $(repr(value)) for parameter $name is outside prior support " *
                    "[$(ps.lo), $(ps.hi)] (a finite real value is required)"))
            named[name] = point[i]
        end
        return named
    elseif init isa NamedTuple
        haskey(init, :draws) || throw(ArgumentError("init NamedTuple must have a :draws field"))
        return _validate_init(init.draws, params; param_axis)
    elseif init isa AbstractMatrix
        size(init, param_axis) == n || mismatch(size(init, param_axis))
        size(init, 3 - param_axis) > 0 || throw(ArgumentError("init matrix needs at least one initial point"))
        return Matrix{Float64}(init)
    elseif init isa AbstractVector
        # JSON has arrays of arrays, rather than matrices. Keep the declared
        # matrix orientation; never guess it from coincidentally matching sizes.
        if !isempty(init) && first(init) isa AbstractVector
            widths = length.(init)
            all(==(first(widths)), widths) || throw(ArgumentError(
                "init matrix has unequal row lengths $(widths); model has $n free parameters. " *
                "Parameter names in order: [$ordered]"))
            got = param_axis == 2 ? first(widths) : length(init)
            got == n || mismatch(got)
            return _validate_init(permutedims(reduce(hcat, init)), params; param_axis)
        end
        length(init) == n || mismatch(length(init))
        return init isa Vector{Float64} ? init : Float64.(collect(init))
    end
    throw(ArgumentError("init must be a positional vector, a matrix, or a name => value dictionary"))
end

function _prepare_init(init, target::NereusTarget; seed::Integer = 1,
                       rng = nothing, defaults::Symbol = :prior,
                       space::Symbol = :bounded, param_axis::Int = 2,
                       matrix::Bool = false, n_points::Int = 1)
    init = _validate_init(init, target.params; param_axis)
    if init isa AbstractDict
        names = target.params.layout.unfrozen_names
        missing = filter(name -> !haskey(init, name), names)
        x = if isempty(missing)
            zeros(length(names))
        elseif defaults === :midpoint
            [isfinite(ps.lo) && isfinite(ps.hi) ? (ps.lo + ps.hi) / 2 : 0.0
             for ps in target.params.layout.unfrozen_priors]
        else
            _draw_from_prior(target, rng === nothing ? MersenneTwister(seed) : rng)
        end
        isempty(missing) || @info "init: missing parameters filled from normal initialization: $(join(missing, ", "))" values = Dict(name => x[i] for (i,name) in enumerate(names) if name in missing)
        for (i, name) in enumerate(names)
            haskey(init, name) && (x[i] = Float64(init[name]))
        end
        # Named values always describe physical parameters, even for MAP,
        # whose positional init historically lives in unconstrained space.
        init = space === :unconstrained && target.transform !== nothing ?
            transform_forward(x, target.transform) : x
    end
    matrix && param_axis == 1 && init isa AbstractVector &&
        (init = repeat(init, 1, n_points))
    if init isa AbstractMatrix && !matrix
        throw(ArgumentError("this sampler's init accepts one vector or named point, not a matrix"))
    end
    return init
end
