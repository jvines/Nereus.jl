# ESA (1997), SP-1200 Vol. 1 §2.8, Tables 2.8.2–3 (IH/IA fields);
# Vol. 3 §17.1.2, Eq. (17.11) for the FAST/NDAC covariance merger.
# Epoch/angle recovery: van Leeuwen & Evans (1998), A&AS 130, 157,
# Eqs. (11)–(12), doi:10.1051/aas:1998218.
function _hip_reduction(value)
    value isa Union{Symbol,AbstractString} && String(value) in ("2007", "1997", "composite") ||
        throw(ArgumentError("astrometry.hip_reduction must be 2007, 1997 or composite"))
    return String(value)
end

function _hip_iad_names(iad,name,jitter)
    jitter || return fill("",n_iad_inst(iad))
    any(!=(1.0),iad.likelihood_weight) || return fill(name,n_iad_inst(iad))
    return [name * (r === :esa1997 ? "_1997" : "_2007") for r in iad.hip_reduction]
end

function _parse_esa1997_iad(path::AbstractString; hip_id::Integer)
    text = replace(read(path, String), r"<[^>]*>" => "")
    function header(k)
        m = match(Regex("(?m)^" * k * raw"\s*:\s*(\S+)"), text)
        m === nothing && throw(ArgumentError("ESA 1997 IAD lacks $k: $path"))
        return m.captures[1]
    end
    parse(Int, header("IH1")) == hip_id || throw(ArgumentError("ESA IAD target mismatch"))
    # These are residuals against the IH3–IH7 reference parameters.
    # Restrict to unambiguous single-star/stochastic records: the service
    # does not supply the additional DMSA model needed to restore O/C/V/G
    # solutions. Silently treating their residuals as 5p would erase signal.
    header("IH8") in ("5", "X") || throw(ArgumentError(
        "ESA 1997 IAD solution $(header("IH8")) needs DMSA terms; only 5/X supported"))
    refs = (0.0, 0.0, parse(Float64, header("IH5")),
            parse(Float64, header("IH6")), parse(Float64, header("IH7")))
    groups = Dict{Int,Vector{Vector{Float64}}}()
    consortia = Dict{Int,Vector{String}}()
    for line in split(text, '\n')
        v = strip.(split(line, '|'))
        length(v) == 10 || continue
        orbit = tryparse(Int, v[1])
        orbit === nothing && continue
        v[2] in ("F", "N") || continue # lowercase means rejected
        vals = vcat(parse.(Float64, v[3:9]), isempty(v[10]) ? NaN : parse(Float64,v[10]))
        all(isfinite, vals[1:7]) && vals[7] > 0 || throw(ArgumentError("invalid ESA abscissa"))
        push!(get!(groups, orbit, Vector{Float64}[]), vals)
        push!(get!(consortia, orbit, String[]), v[2])
    end
    isempty(groups) && throw(ArgumentError("No ESA 1997 IAD rows in $path"))
    rows = Vector{Float64}[]
    for orbit in sort!(collect(keys(groups)))
        g = groups[orbit]
        if length(g) == 1
            push!(rows, only(g))
        elseif length(g) == 2 && length(unique(consortia[orbit])) == 2
            a, b = g
            isfinite(a[8]) && a[8] == b[8] || throw(ArgumentError("missing/inconsistent FAST/NDAC correlation"))
            C = [a[7]^2 a[8]*a[7]*b[7]; a[8]*a[7]*b[7] b[7]^2]
            F = cholesky(Symmetric(C))
            w = F \ ones(2); w ./= sum(w)
            merged = w[1]*a + w[2]*b
            merged[7] = sqrt(dot(w, C*w))
            push!(rows, merged)
        else
            throw(ArgumentError("unexpected FAST/NDAC multiplicity for orbit $orbit"))
        end
    end
    s, c = getindex.(rows, 1), getindex.(rows, 2)
    pmf = [abs(s[i]) > abs(c[i]) ? rows[i][4]/s[i] : rows[i][5]/c[i]
           for i in eachindex(rows)]
    return IADData(; t=jyear_to_mjd.(1991.25 .+ pmf),
        abscissa=getindex.(rows, 6), abscissa_err=getindex.(rows, 7),
        psi=atan.(s, c), parallax_factor=getindex.(rows, 3), pm_factor=pmf,
        ref_params=[refs], abscissa_kind=:residual,
        hip_id=hip_id, hip_reduction=:esa1997)
end
