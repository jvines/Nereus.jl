# A small, dependency-free VOTable reader.
#
# The Gaia archive answers in VOTable everywhere: TAP results, DataLink
# `links` responses and their service descriptors, and the epoch products
# themselves. The General registry has no Julia VOTable reader (and no XML
# package in Nereus' dependency graph), so this file carries a minimal XML
# tree parser and a VOTable decoder that reads each column by its FIELD
# declaration -- datatype and arraysize -- in any of the three inline
# serialisations, TABLEDATA, BINARY and BINARY2.
#
# Reading by declaration rather than by a hard-coded column list matters for
# Gaia DR4: the pre-release epoch astrometry has variable-length per-CCD
# arrays, while the draft data model lists fixed `[10]` arrays and a `byte`
# g_class where the pre-release has `short`. Both decode the same way here.
#
# Null handling: a BINARY2 null bit (or an empty TABLEDATA cell) gives NaN for
# a floating-point column, `missing` for anything else, and an empty vector
# for a null array.

using Base64

# ---------------------------------------------------------------------------
# XML
# ---------------------------------------------------------------------------

struct _XNode
    tag::String                       # local name, namespace prefix dropped
    attrs::Dict{String, String}
    children::Vector{Any}             # _XNode or String (text)
end

_xattr(n::_XNode, k::AbstractString, default = "") = get(n.attrs, k, default)
_xkids(n::_XNode) = (c for c in n.children if c isa _XNode)
_xkids(n::_XNode, tag::AbstractString) =
    (c for c in n.children if c isa _XNode && c.tag == tag)
_xtext(n::_XNode) = join((c for c in n.children if c isa String))
function _xfirst(n::_XNode, tag::AbstractString)
    for c in n.children
        c isa _XNode && c.tag == tag && return c
    end
    return nothing
end

function _xfind_all(n::_XNode, tag::AbstractString, out = _XNode[])
    for c in _xkids(n)
        c.tag == tag && push!(out, c)
        _xfind_all(c, tag, out)
    end
    return out
end

const _XML_ENTITIES = Dict("amp" => "&", "lt" => "<", "gt" => ">",
                           "quot" => "\"", "apos" => "'")

function _xml_unescape(s::AbstractString)
    occursin('&', s) || return String(s)
    return replace(s, r"&(#x[0-9A-Fa-f]+|#[0-9]+|[A-Za-z]+);" => function (m)
        e = m[2:end-1]
        if startswith(e, "#x")
            return string(Char(parse(UInt32, e[3:end]; base = 16)))
        elseif startswith(e, "#")
            return string(Char(parse(UInt32, e[2:end])))
        end
        return get(_XML_ENTITIES, e, m)
    end)
end

_xml_local(name::AbstractString) = (i = findlast(':', name); i === nothing ? String(name) : String(name[i+1:end]))

"""
    _xml_parse(s) -> _XNode

The root element of an XML document. Handles the declaration, comments,
CDATA, DOCTYPE, attributes in either quote style and the predefined/numeric
entities; namespace prefixes are dropped from element names. Not a validating
parser -- enough for the VOTables the Gaia archive serves.
"""
function _xml_parse(s::AbstractString)
    s = String(s)
    n = ncodeunits(s)
    stack = _XNode[_XNode("#document", Dict{String, String}(), Any[])]
    i = 1
    while i <= n
        if codeunit(s, i) != UInt8('<')
            j = something(findnext('<', s, i), n + 1)
            txt = SubString(s, i, prevind(s, j))
            isempty(strip(txt)) || push!(stack[end].children, _xml_unescape(txt))
            i = j
            continue
        end
        if startswith(SubString(s, i), "<!--")
            j = findnext("-->", s, i)
            j === nothing && throw(ArgumentError("XML: unterminated comment"))
            i = last(j) + 1
        elseif startswith(SubString(s, i), "<![CDATA[")
            j = findnext("]]>", s, i)
            j === nothing && throw(ArgumentError("XML: unterminated CDATA"))
            push!(stack[end].children, String(SubString(s, i + 9, first(j) - 1)))
            i = last(j) + 1
        elseif startswith(SubString(s, i), "<?") || startswith(SubString(s, i), "<!")
            j = findnext('>', s, i)
            j === nothing && throw(ArgumentError("XML: unterminated declaration"))
            i = j + 1
        elseif startswith(SubString(s, i), "</")
            j = findnext('>', s, i)
            j === nothing && throw(ArgumentError("XML: unterminated end tag"))
            name = _xml_local(strip(SubString(s, i + 2, j - 1)))
            length(stack) > 1 && stack[end].tag == name ||
                throw(ArgumentError("XML: end tag </$name> does not close <$(stack[end].tag)>"))
            node = pop!(stack)
            push!(stack[end].children, node)
            i = j + 1
        else
            # start tag: scan to the closing '>' outside quotes
            j = i + 1
            q = UInt8(0)
            while j <= n
                c = codeunit(s, j)
                if q != 0
                    c == q && (q = UInt8(0))
                elseif c == UInt8('"') || c == UInt8('\'')
                    q = c
                elseif c == UInt8('>')
                    break
                end
                j += 1
            end
            j > n && throw(ArgumentError("XML: unterminated start tag"))
            selfclose = codeunit(s, j - 1) == UInt8('/')
            body = SubString(s, i + 1, selfclose ? j - 2 : j - 1)
            m = match(r"^\s*([^\s/>]+)", body)
            m === nothing && throw(ArgumentError("XML: malformed start tag"))
            attrs = Dict{String, String}()
            for a in eachmatch(r"([^\s=]+)\s*=\s*(\"[^\"]*\"|'[^']*')", body[length(m.match)+1:end])
                attrs[_xml_local(a[1])] = _xml_unescape(a[2][2:end-1])
            end
            node = _XNode(_xml_local(m[1]), attrs, Any[])
            if selfclose
                push!(stack[end].children, node)
            else
                push!(stack, node)
            end
            i = j + 1
        end
    end
    length(stack) == 1 || throw(ArgumentError("XML: unclosed element <$(stack[end].tag)>"))
    root = [c for c in stack[1].children if c isa _XNode]
    isempty(root) && throw(ArgumentError("XML: no root element"))
    return root[1]
end

# ---------------------------------------------------------------------------
# VOTable
# ---------------------------------------------------------------------------

"""One FIELD (or PARAM) declaration of a VOTable."""
struct VOField
    name::String
    id::String
    datatype::String
    arraysize::String
    unit::String
end

"""
    VOTableData

One decoded TABLE: `fields` in stream order, `columns` keyed by field name
(one `Vector{Any}` per column, one entry per row), `params` (PARAM name =>
value of the TABLE and its enclosing RESOURCE), `nrows`.
"""
struct VOTableData
    fields::Vector{VOField}
    columns::Dict{String, Vector{Any}}
    params::Dict{String, String}
    nrows::Int
end

Base.haskey(t::VOTableData, name::AbstractString) = _vocol_key(t, name) !== nothing

function _vocol_key(t::VOTableData, name::AbstractString)
    haskey(t.columns, name) && return String(name)
    ln = lowercase(name)
    for k in keys(t.columns)
        lowercase(k) == ln && return k
    end
    return nothing
end

"""Column `name` of a decoded VOTable, matched case-insensitively."""
function _vocol(t::VOTableData, name::AbstractString)
    k = _vocol_key(t, name)
    k === nothing && throw(KeyError(name))
    return t.columns[k]
end
_vocol(t::VOTableData, name::AbstractString, default) =
    (k = _vocol_key(t, name); k === nothing ? default : t.columns[k])

const _VO_PRIM = Dict(
    "boolean" => (Bool, 1), "bit" => (Bool, 0), "unsignedByte" => (UInt8, 1),
    "short" => (Int16, 2), "int" => (Int32, 4), "long" => (Int64, 8),
    "char" => (Char, 1), "unicodeChar" => (Char, 2),
    "float" => (Float32, 4), "double" => (Float64, 8),
    "floatComplex" => (ComplexF32, 8), "doubleComplex" => (ComplexF64, 16))

_vo_field(n::_XNode) = VOField(_xattr(n, "name"), _xattr(n, "ID"),
                               _xattr(n, "datatype", "char"), _xattr(n, "arraysize"),
                               _xattr(n, "unit"))

# (fixed element count or nothing for variable, is_array)
function _vo_shape(f::VOField)
    a = strip(f.arraysize)
    isempty(a) && return (1, false)
    dims = split(a, 'x')
    fixed = 1
    for (k, d) in enumerate(dims)
        if endswith(d, "*")
            k == length(dims) || throw(ArgumentError("VOTable: only the last dimension may be variable ($(f.arraysize))"))
            return (nothing, true)
        end
        fixed *= parse(Int, d)
    end
    return (fixed, true)
end

_vo_isfloat(f::VOField) = f.datatype in ("float", "double", "floatComplex", "doubleComplex")

function _vo_null(f::VOField)
    _, isarr = _vo_shape(f)
    T = first(_VO_PRIM[f.datatype])
    isarr && return (T === Char ? "" : T[])
    return _vo_isfloat(f) ? T(NaN) : missing
end

_vo_bool(b::UInt8) = b in (UInt8('T'), UInt8('t'), UInt8('1')) ? true :
                     b in (UInt8('F'), UInt8('f'), UInt8('0')) ? false : missing

function _vo_read1(io::IO, dt::String)
    dt == "boolean"       && return _vo_bool(read(io, UInt8))
    dt == "unsignedByte"  && return read(io, UInt8)
    dt == "short"         && return ntoh(read(io, Int16))
    dt == "int"           && return ntoh(read(io, Int32))
    dt == "long"          && return ntoh(read(io, Int64))
    dt == "float"         && return ntoh(read(io, Float32))
    dt == "double"        && return ntoh(read(io, Float64))
    dt == "floatComplex"  && return complex(ntoh(read(io, Float32)), ntoh(read(io, Float32)))
    dt == "doubleComplex" && return complex(ntoh(read(io, Float64)), ntoh(read(io, Float64)))
    throw(ArgumentError("VOTable: unsupported binary datatype $dt"))
end

_vo_chars(bytes::Vector{UInt8}) = String(rstrip(String(copy(bytes)), ['\0', ' ']))

function _vo_read_binary_cell(io::IO, f::VOField)
    fixed, isarr = _vo_shape(f)
    count = fixed === nothing ? Int(ntoh(read(io, Int32))) : fixed
    dt = f.datatype
    if dt == "char"
        return _vo_chars(read(io, count))
    elseif dt == "unicodeChar"
        u = [ntoh(read(io, UInt16)) for _ in 1:count]
        return String(rstrip(transcode(String, u), ['\0', ' ']))
    elseif dt == "bit"
        bytes = read(io, cld(count, 8))
        bits = Bool[(bytes[(k - 1) ÷ 8 + 1] >> (7 - (k - 1) % 8)) & 0x01 == 0x01 for k in 1:count]
        return isarr ? bits : bits[1]
    end
    isarr || return _vo_read1(io, dt)
    T = first(_VO_PRIM[dt])
    out = dt == "boolean" ? Vector{Union{Bool, Missing}}(undef, count) : Vector{T}(undef, count)
    @inbounds for k in 1:count
        out[k] = _vo_read1(io, dt)
    end
    return out
end

function _vo_parse_text1(s::AbstractString, dt::String)
    s = strip(s)
    if dt == "boolean"
        isempty(s) && return missing
        c = lowercase(s)
        c in ("t", "true", "1") && return true
        c in ("f", "false", "0") && return false
        return missing
    end
    T = first(_VO_PRIM[dt])
    if T <: AbstractFloat
        isempty(s) && return T(NaN)
        ls = lowercase(s)
        ls in ("nan", "null") && return T(NaN)
        ls in ("inf", "+inf", "infinity") && return T(Inf)
        ls in ("-inf", "-infinity") && return T(-Inf)
        return parse(T, s)
    elseif T <: Integer
        isempty(s) && return missing
        return startswith(lowercase(s), "0x") ? parse(T, s[3:end]; base = 16) : parse(T, s)
    end
    throw(ArgumentError("VOTable: unsupported TABLEDATA datatype $dt"))
end

function _vo_parse_text_cell(s::AbstractString, f::VOField)
    dt = f.datatype
    dt in ("char", "unicodeChar") && return String(s)
    _, isarr = _vo_shape(f)
    if !isarr
        isempty(strip(s)) && return _vo_null(f)
        return _vo_parse_text1(s, dt)
    end
    toks = split(strip(s))
    dt == "bit" && return Bool[c == '1' for t in toks for c in t]
    T = first(_VO_PRIM[dt])
    vals = [_vo_parse_text1(t, dt) for t in toks]
    return dt == "boolean" ? Vector{Union{Bool, Missing}}(vals) : Vector{T}(vals)
end

function _vo_decode_binary(stream::_XNode, fields::Vector{VOField}, binary2::Bool)
    enc = lowercase(_xattr(stream, "encoding", "base64"))
    isempty(_xattr(stream, "href")) || throw(ArgumentError(
        "VOTable: a STREAM with an external href is not supported"))
    enc == "base64" || throw(ArgumentError("VOTable: STREAM encoding $(repr(enc)) is not supported"))
    io = IOBuffer(base64decode(replace(_xtext(stream), r"\s" => "")))
    cols = [Any[] for _ in fields]
    nf = length(fields)
    nmask = cld(nf, 8)
    nrows = 0
    while !eof(io)
        mask = binary2 ? read(io, nmask) : UInt8[]
        binary2 && length(mask) < nmask && break      # trailing padding
        for (k, f) in enumerate(fields)
            v = _vo_read_binary_cell(io, f)
            if binary2 && (mask[(k - 1) ÷ 8 + 1] >> (7 - (k - 1) % 8)) & 0x01 == 0x01
                v = _vo_null(f)
            end
            push!(cols[k], v)
        end
        nrows += 1
    end
    return cols, nrows
end

function _vo_decode_tabledata(td::_XNode, fields::Vector{VOField})
    cols = [Any[] for _ in fields]
    nrows = 0
    for tr in _xkids(td, "TR")
        cells = collect(_xkids(tr, "TD"))
        length(cells) == length(fields) || throw(ArgumentError(
            "VOTable: TABLEDATA row $(nrows + 1) has $(length(cells)) cells for $(length(fields)) fields"))
        for (k, f) in enumerate(fields)
            push!(cols[k], _vo_parse_text_cell(_xtext(cells[k]), f))
        end
        nrows += 1
    end
    return cols, nrows
end

function _vo_params(n::_XNode, into::Dict{String, String})
    for p in _xkids(n, "PARAM")
        into[_xattr(p, "name")] = _xattr(p, "value")
    end
    return into
end

function _vo_decode_table(tab::_XNode, inherited::Dict{String, String})
    fields = [_vo_field(f) for f in _xkids(tab, "FIELD")]
    params = _vo_params(tab, copy(inherited))
    data = collect(_xkids(tab, "DATA"))
    cols, nrows = [Any[] for _ in fields], 0
    if !isempty(data)
        d = data[1]
        if (b = _xfirst(d, "BINARY2")) !== nothing ||
           (b = _xfirst(d, "BINARY")) !== nothing
            s = _xfirst(b, "STREAM")
            s === nothing && throw(ArgumentError("VOTable: $(b.tag) without a STREAM"))
            cols, nrows = _vo_decode_binary(s, fields, b.tag == "BINARY2")
        elseif (t = _xfirst(d, "TABLEDATA")) !== nothing
            cols, nrows = _vo_decode_tabledata(t, fields)
        elseif _xfirst(d, "FITS") !== nothing
            throw(ArgumentError("VOTable: FITS serialisation is not supported; ask for votable"))
        end
    end
    columns = Dict{String, Vector{Any}}()
    for (k, f) in enumerate(fields)
        key = isempty(f.name) ? f.id : f.name
        haskey(columns, key) || (columns[key] = cols[k])
    end
    return VOTableData(fields, columns, params, nrows)
end

function _vo_collect_tables!(out, n::_XNode, params::Dict{String, String})
    for c in _xkids(n)
        if c.tag == "RESOURCE"
            _vo_collect_tables!(out, c, _vo_params(c, copy(params)))
        elseif c.tag == "TABLE"
            push!(out, _vo_decode_table(c, params))
        end
    end
    return out
end

"""
    read_votable(src) -> (tables::Vector{VOTableData}, root)

Every TABLE of a VOTable, decoded column by column from its FIELD
declarations, plus the parsed XML tree (for DataLink service descriptors and
INFO elements). `src` is the document as a `String` or bytes. Raises if the
document is not a VOTable, which is what an HTML maintenance page or an error
body turns into.
"""
function read_votable(src::Union{AbstractString, AbstractVector{UInt8}})
    s = src isa AbstractString ? String(src) : String(copy(src))
    root = _xml_parse(s)
    root.tag == "VOTABLE" || throw(ArgumentError(
        "not a VOTable (root element <$(root.tag)>)"))
    tables = _vo_collect_tables!(VOTableData[], root, Dict{String, String}())
    return tables, root
end

"""
    _vo_query_status(root) -> (status, message)

The `QUERY_STATUS` INFO of a TAP/DataLink response (`("OK", "")` when there is
none). A TAP error arrives as an HTTP 200/400 VOTable carrying
`QUERY_STATUS = ERROR`.
"""
function _vo_query_status(root::_XNode)
    for info in _xfind_all(root, "INFO")
        if lowercase(_xattr(info, "name")) == "query_status"
            return uppercase(_xattr(info, "value")), strip(_xtext(info))
        end
    end
    return "OK", ""
end
