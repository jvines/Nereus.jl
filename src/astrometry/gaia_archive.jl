# Gaia DR4 epoch data from the ESA archive, fetched at run time.
#
# What is fetched, for one source:
#   - epoch astrometry (DataLink product EPOCH_ASTROMETRY, or its bright-star /
#     crowded-field variants), read by `read_gaia_epoch_votable` into an
#     `IADData` -- the same container and likelihood as the Hipparcos IAD;
#   - single-lined epoch radial velocities (rvs_epoch_parameters_single,
#     DataLink product EPOCH_PARAMETERS_RVS_SINGLE), read by
#     `read_gaia_epoch_rv` into an RV series that joins the fit as its own
#     instrument with its own offset and jitter.
#
# How (all of it from the DR4 data model and what the archive advertises):
#   1. A DR3 source_id is mapped to DR4 through the TAP table
#      `gaiadr4.dr3_neighbourhood` (`dr3_source_id` -> `source_id`). The table
#      and its columns are checked against TAP_SCHEMA first, and a renamed
#      neighbourhood table in the gaiadr4 schema is found there. A DR3 id with
#      no counterpart or with several is an error naming them: a counterpart is
#      never picked by proximity. A DR3 id is never used as a DR4 id.
#   2. The DataLink `links` service is asked for `ID = "Gaia DR4 <source_id>"`.
#      Products come from the response itself: rows with an `access_url`, and
#      rows pointing at a service descriptor whose input parameters (retrieval
#      type, data structure, format, release) are filled from the row and the
#      advertised options. DR4 renamed several structures relative to DR3, so
#      product names are matched by meaning (EPOCH + ASTROMETRY, RVS + SINGLE +
#      PARAMETERS ...), never against a fixed list.
#   3. Each product's bytes are stored content-addressed (SHA-256) under the
#      cache directory, with a small JSON record per source naming the objects.
#      A rerun with the records in place makes no request; `offline = true`
#      forbids requests altogether. A product the archive does not advertise is
#      recorded as absent, so an offline rerun knows it too.
#
# Archive etiquette: one request at a time, synchronous TAP capped below the
# row limit, DR3->DR4 lookups in batches (50 ids anonymous, 250 logged in),
# retries with exponential backoff on 429/5xx/transport errors honouring
# Retry-After, and an immediate error on the HTML maintenance page (served
# with HTTP 200), which is never taken for data.
#
# Credentials: anonymous unless GAIA_USER and GAIA_PASSWORD are both set, in
# which case the session logs in to the ESA TAP and data servers and sends the
# session cookies to gea.esac.esa.int only. Credentials never reach a log, an
# error message or the cache.
#
# The research-repo downloader (research/scripts/gaia_dr4) established the
# table and DataLink conventions used here; see docs/src/gaia_dr4.md.

using Downloads
using JSON3
using SHA
using Dates
using p7zip_jll
import CodecZlib

export GaiaArchive, GaiaArchiveError, GaiaDR4Product, GaiaDR4Epoch,
       fetch_gaia_dr4_epoch, resolve_gaia_dr4_source_ids, resolve_gaia_dr4_source_id,
       discover_gaia_dr4_products, read_gaia_epoch_rv

const GAIA_DR4_RELEASE      = "Gaia DR4"
const GAIA_ESA_HOST         = "gea.esac.esa.int"
const GAIA_ESA_TAP          = "https://gea.esac.esa.int/tap-server/tap"
const GAIA_ESA_DATALINK     = "https://gea.esac.esa.int/data-server/datalink/links"
const GAIA_ESA_LOGIN_URLS   = ("https://gea.esac.esa.int/tap-server/login",
                               "https://gea.esac.esa.int/data-server/login")
const GAIA_DR4_XMATCH_TABLE = "gaiadr4.dr3_neighbourhood"
const _GAIA_TAP_MAXREC      = 2000

"""Error from the Gaia archive layer: an unreachable archive, a refused query,
an ambiguous DR3->DR4 mapping, a missing product, or a missing offline cache."""
struct GaiaArchiveError <: Exception
    msg::String
end
Base.showerror(io::IO, e::GaiaArchiveError) = print(io, "GaiaArchiveError: ", e.msg)

struct _HTTPResp
    status::Int
    headers::Vector{Pair{String, String}}
    body::Vector{UInt8}
end

function _resp_header(r::_HTTPResp, name::AbstractString)
    for (k, v) in r.headers
        lowercase(k) == lowercase(name) && return v
    end
    return nothing
end
_resp_headers(r::_HTTPResp, name::AbstractString) =
    [v for (k, v) in r.headers if lowercase(k) == lowercase(name)]

# Downloads aborts a transfer that moves less than 1 byte/s for 20 s (libcurl's
# LOW_SPEED_LIMIT/TIME, which `timeout` does not touch). The DR4 data server
# builds a product before it sends a byte -- 40+ s under load -- so that guard
# would kill every request: stretch it to the whole read timeout.
const _GAIA_DOWNLOADERS = Dict{Float64, Downloads.Downloader}()
const _GAIA_DOWNLOADERS_LOCK = ReentrantLock()
function _gaia_downloader(timeout::Real)
    t = Float64(timeout)
    lock(_GAIA_DOWNLOADERS_LOCK) do
        get!(_GAIA_DOWNLOADERS, t) do
            d = Downloads.Downloader()
            d.easy_hook = (easy, _) -> Downloads.Curl.setopt(easy,
                Downloads.Curl.CURLOPT_LOW_SPEED_TIME, Clong(isfinite(t) ? ceil(t) : 0))
            d
        end
    end
end

# The production transport: libcurl through Downloads. Returns the response
# whatever its status; a transport failure (DNS, TLS, timeout) throws.
function _gaia_http_downloads(method::AbstractString, url::AbstractString,
                              headers::Vector{Pair{String, String}},
                              body::Union{Nothing, Vector{UInt8}}; timeout::Real = 180)
    out = IOBuffer()
    r = Downloads.request(url; method = String(method), headers = headers,
                          input = body === nothing ? nothing : IOBuffer(body),
                          output = out, timeout = Float64(timeout), throw = false,
                          downloader = _gaia_downloader(timeout))
    r isa Downloads.Response || throw(r)
    return _HTTPResp(r.status, [String(k) => String(v) for (k, v) in r.headers], take!(out))
end

"""
    GaiaArchive(; tap_url, datalink_url, transport, retries = 6, timeout = 180,
                max_backoff = 60, sleep = Base.sleep, batch_size = 0)

A session with the Gaia archive. `tap_url` / `datalink_url` default to ESA
(overridable with `NEREUS_GAIA_TAP_URL` / `NEREUS_GAIA_DATALINK_URL`).
`transport(method, url, headers, body) -> response` is the HTTP layer
(replaced in tests); `sleep` is how backoff waits. `batch_size = 0` means 50
ids per DR3->DR4 query anonymously and 250 logged in. Logs in on first use
when `GAIA_USER` and `GAIA_PASSWORD` are set.
"""
mutable struct GaiaArchive
    tap_url::String
    datalink_url::String
    transport::Any
    retries::Int
    timeout::Float64
    max_backoff::Float64
    sleep::Any
    batch_size::Int
    cookies::Vector{NTuple{3, String}}     # (path, name, value), ESA host only
    authenticated::Bool
    login_tried::Bool
    xmatch::Union{Nothing, NTuple{3, String}}  # (table, dr3 column, dr4 column)
    n_requests::Int
end

function GaiaArchive(; tap_url::AbstractString = get(ENV, "NEREUS_GAIA_TAP_URL", GAIA_ESA_TAP),
                     datalink_url::AbstractString = get(ENV, "NEREUS_GAIA_DATALINK_URL", GAIA_ESA_DATALINK),
                     transport = nothing, retries::Integer = 6, timeout::Real = 180,
                     max_backoff::Real = 60, sleep = Base.sleep, batch_size::Integer = 0)
    tr = transport === nothing ?
         ((m, u, h, b) -> _gaia_http_downloads(m, u, h, b; timeout = timeout)) : transport
    return GaiaArchive(rstrip(String(tap_url), '/'), String(datalink_url), tr,
                       Int(retries), Float64(timeout), Float64(max_backoff), sleep,
                       Int(batch_size), NTuple{3, String}[], false, false, nothing, 0)
end

_gaia_batch(a::GaiaArchive) = a.batch_size > 0 ? a.batch_size : (a.authenticated ? 250 : 50)

# --- encoding / small helpers -----------------------------------------------

function _form_encode(kv)
    return join((string(_urlencode(String(k)), "=", _urlencode(String(v))) for (k, v) in kv), "&")
end

function _url_host_path(url::AbstractString)
    m = match(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#:]+)(?::\d+)?([^?#]*)", url)
    m === nothing && return ("", "", "/")
    return (lowercase(m[1]), lowercase(m[2]), isempty(m[3]) ? "/" : String(m[3]))
end

function _url_query(url::AbstractString)
    i = findfirst('?', url)
    i === nothing && return Pair{String, String}[]
    out = Pair{String, String}[]
    for part in split(url[i+1:end], '&'; keepempty = false)
        kv = split(part, '='; limit = 2)
        k = _urldecode(kv[1]); v = length(kv) == 2 ? _urldecode(kv[2]) : ""
        push!(out, k => v)
    end
    return out
end

function _urldecode(s::AbstractString)
    s = replace(s, '+' => ' ')
    io = IOBuffer(); i = 1; b = codeunits(s)
    while i <= length(b)
        if b[i] == UInt8('%') && i + 2 <= length(b)
            write(io, parse(UInt8, String(b[i+1:i+2]); base = 16)); i += 3
        else
            write(io, b[i]); i += 1
        end
    end
    return String(take!(io))
end

# the first n bytes as ASCII text (anything else becomes '?'), for sniffing binary bodies
_ascii_head(b::AbstractVector{UInt8}, n::Integer) =
    String(UInt8[x < 0x80 ? x : UInt8('?') for x in b[1:min(end, n)]])

_gaia_norm(s) = String(strip(replace(uppercase(String(s)), r"[^A-Z0-9]+" => "_"), '_'))

function _looks_html(r::_HTTPResp)
    ct = something(_resp_header(r, "content-type"), "")
    occursin("text/html", lowercase(ct)) && return true
    head = lowercase(_ascii_head(r.body, 512))
    return occursin(r"^\s*(<!doctype\s+html|<html)", head)
end

# A one-line, credential-free description of a response body for errors.
function _gaia_body_detail(r::_HTTPResp)
    isempty(r.body) && return ""
    try
        _, root = read_votable(r.body)
        st, msg = _vo_query_status(root)
        st == "ERROR" && return ": " * first(msg, 300)
    catch
    end
    _looks_html(r) && return " (an HTML page)"
    return ""
end

# --- cookies -----------------------------------------------------------------

function _gaia_store_cookies!(a::GaiaArchive, login_url::AbstractString, r::_HTTPResp)
    _, _, lpath = _url_host_path(login_url)
    for sc in _resp_headers(r, "set-cookie")
        parts = strip.(split(sc, ';'))
        nv = split(parts[1], '='; limit = 2)
        length(nv) == 2 || continue
        path = String(dirname(lpath))
        for p in parts[2:end]
            kv = split(p, '='; limit = 2)
            length(kv) == 2 && lowercase(strip(kv[1])) == "path" && (path = String(strip(kv[2])))
        end
        isempty(path) && (path = "/")
        filter!(c -> !(c[1] == path && c[2] == nv[1]), a.cookies)
        push!(a.cookies, (path, String(nv[1]), String(nv[2])))
    end
    return a
end

function _gaia_cookie_header(a::GaiaArchive, url::AbstractString)
    isempty(a.cookies) && return nothing
    scheme, host, path = _url_host_path(url)
    (scheme == "https" && host == GAIA_ESA_HOST) || return nothing
    sel = [string(n, "=", v) for (p, n, v) in a.cookies if startswith(path, p)]
    return isempty(sel) ? nothing : join(sel, "; ")
end

# --- requests ----------------------------------------------------------------

"""
    _gaia_request(a, method, url; query, form) -> _HTTPResp

One archive request with retries: 429, 5xx and transport failures are retried
up to `a.retries` times with exponential backoff (2, 4, 8, ... s, capped at
`a.max_backoff`), or after the server's `Retry-After` when it gives one. Other
statuses fail at once with the archive's own error message. A 2xx HTML page is
the archive's maintenance page and fails at once.
"""
function _gaia_request(a::GaiaArchive, method::AbstractString, url::AbstractString;
                       query = nothing, form = nothing, html_ok::Bool = false,
                       client_error_ok::Bool = false)
    full = query === nothing || isempty(query) ? String(url) :
           string(url, occursin('?', url) ? "&" : "?", _form_encode(query))
    body = form === nothing ? nothing : Vector{UInt8}(codeunits(_form_encode(form)))
    hdrs = Pair{String, String}["User-Agent" => "Nereus.jl"]
    form === nothing || push!(hdrs, "Content-Type" => "application/x-www-form-urlencoded")
    c = _gaia_cookie_header(a, full)
    c === nothing || push!(hdrs, "Cookie" => c)
    shown = first(split(full, '?'))
    lastmsg = ""
    for attempt in 1:(a.retries + 1)
        a.n_requests += 1
        resp = try
            a.transport(method, full, hdrs, body)
        catch err
            err isa InterruptException && rethrow()
            err
        end
        delay = min(2.0^attempt, a.max_backoff)
        if resp isa _HTTPResp
            st = resp.status
            if 200 <= st < 300
                (!html_ok && _looks_html(resp)) && throw(GaiaArchiveError(
                    "$shown answered with an HTML page instead of data -- the Gaia " *
                    "archive is probably down for maintenance (it serves that page with " *
                    "HTTP 200). Try again later, or run offline from the cache."))
                return resp
            end
            # a 4xx other than 401/403/429 is the answer when the caller asks for it
            client_error_ok && 400 <= st < 500 && !(st in (401, 403, 429)) && return resp
            if !(st == 429 || st >= 500)
                throw(GaiaArchiveError("$shown answered HTTP $st$(_gaia_body_detail(resp))"))
            end
            ra = _resp_header(resp, "retry-after")
            if ra !== nothing && (x = tryparse(Float64, strip(ra))) !== nothing && x >= 0
                delay = min(x, 2 * a.max_backoff)
            end
            lastmsg = "HTTP $st"
        else
            lastmsg = sprint(showerror, resp)
        end
        attempt > a.retries && break
        a.sleep(delay)
    end
    throw(GaiaArchiveError("$shown failed after $(a.retries + 1) attempts ($lastmsg)"))
end

"""
    _gaia_login!(a) -> Bool

Log in with `GAIA_USER` / `GAIA_PASSWORD` when both are set (anonymous when
neither is; one without the other is an error). Only ever sent to the ESA
host over https.
"""
function _gaia_login!(a::GaiaArchive)
    a.login_tried && return a.authenticated
    a.login_tried = true
    user = get(ENV, "GAIA_USER", ""); pw = get(ENV, "GAIA_PASSWORD", "")
    isempty(user) && isempty(pw) && return false
    (isempty(user) || isempty(pw)) && throw(GaiaArchiveError(
        "set both GAIA_USER and GAIA_PASSWORD for an ESA archive login, or neither " *
        "for anonymous access"))
    scheme, host, _ = _url_host_path(a.tap_url)
    (scheme == "https" && host == GAIA_ESA_HOST) || throw(GaiaArchiveError(
        "GAIA_USER/GAIA_PASSWORD are only sent to the ESA archive (https://$GAIA_ESA_HOST); " *
        "the TAP service in use is $(a.tap_url)"))
    for url in GAIA_ESA_LOGIN_URLS
        r = try
            _gaia_request(a, "POST", url; form = ["username" => user, "password" => pw],
                          html_ok = true)
        catch err
            err isa GaiaArchiveError || rethrow()
            # never echo the form; the message only carries the status
            throw(GaiaArchiveError("Gaia archive login at $url failed ($(err.msg)); " *
                                   "check GAIA_USER / GAIA_PASSWORD"))
        end
        _gaia_store_cookies!(a, url, r)
    end
    isempty(a.cookies) && throw(GaiaArchiveError(
        "Gaia archive login returned no session cookie; check GAIA_USER / GAIA_PASSWORD"))
    a.authenticated = true
    return true
end

"""
    _gaia_tap(a, adql) -> VOTableData

A synchronous ADQL query (POST, VOTable output, MAXREC below the archive's
cap). A result that reaches the cap is an error rather than a silent
truncation; an archive-side ADQL error carries the archive's message.
"""
function _gaia_tap(a::GaiaArchive, adql::AbstractString; maxrec::Integer = _GAIA_TAP_MAXREC)
    r = _gaia_request(a, "POST", a.tap_url * "/sync";
                      form = ["REQUEST" => "doQuery", "LANG" => "ADQL", "FORMAT" => "votable",
                              "MAXREC" => string(maxrec), "QUERY" => String(adql)])
    tables, root = try
        read_votable(r.body)
    catch err
        throw(GaiaArchiveError("TAP answer is not a VOTable ($(sprint(showerror, err)))"))
    end
    st, msg = _vo_query_status(root)
    st == "ERROR" && throw(GaiaArchiveError("TAP query failed: $msg"))
    isempty(tables) && throw(GaiaArchiveError("TAP answer holds no table"))
    t = tables[1]
    (st == "OVERFLOW" || t.nrows >= maxrec) && throw(GaiaArchiveError(
        "TAP query reached the $maxrec-row limit; ask for fewer sources per query"))
    return t
end

# --- DR3 -> DR4 --------------------------------------------------------------

"""A Gaia DR4 source_id from an integer, a string of digits or `"Gaia DR4 <id>"`."""
function _parse_gaia_dr4_id(x)
    if x isa Integer
        x > 0 || throw(ArgumentError("Gaia source_id must be positive, got $x"))
        return Int64(x)
    elseif x isa AbstractString
        m = match(r"^\s*(?:Gaia\s+DR4\s+)?(\d+)\s*$"i, x)
        m === nothing && throw(ArgumentError(
            "cannot read a Gaia DR4 source_id from $(repr(x)); give an integer, a " *
            "string of digits, or \"Gaia DR4 <id>\" (a DR3 id goes in dr3_source_id)"))
        return parse(Int64, m.captures[1])
    end
    throw(ArgumentError("Gaia source_id must be an integer or string, got $(typeof(x))"))
end

_gaia_strcol(t::VOTableData, name) = [lowercase(strip(string(x))) for x in _vocol(t, name)]

function _gaia_xmatch_table!(a::GaiaArchive)
    a.xmatch === nothing || return a.xmatch
    table = GAIA_DR4_XMATCH_TABLE
    q(tn) = _gaia_tap(a, "SELECT column_name FROM tap_schema.columns WHERE table_name = '$tn'")
    cols = _gaia_strcol(q(table), "column_name")
    if isempty(cols)
        tt = _gaia_tap(a, "SELECT table_name FROM tap_schema.tables WHERE schema_name = 'gaiadr4'")
        names = filter(n -> occursin("dr3", n) &&
                            any(w -> occursin(w, n), ("neighbour", "neighbor", "xmatch", "crossmatch")),
                       _gaia_strcol(tt, "table_name"))
        length(names) == 1 || throw(GaiaArchiveError(
            "the DR3->DR4 table $GAIA_DR4_XMATCH_TABLE is not in TAP_SCHEMA and " *
            (isempty(names) ? "no other gaiadr4 neighbourhood table was found" :
                              "several candidates exist ($(join(names, ", ")))") *
            "; give the DR4 source_id directly"))
        table = occursin('.', names[1]) ? names[1] : "gaiadr4." * names[1]
        cols = _gaia_strcol(q(names[1]), "column_name")
    end
    pick(pred, what) = begin
        c = filter(pred, cols)
        length(c) == 1 || throw(GaiaArchiveError(
            "cannot tell the $what column of $table from its columns ($(join(cols, ", ")))"))
        c[1]
    end
    dr3 = "dr3_source_id" in cols ? "dr3_source_id" :
          pick(c -> occursin("dr3", c) && occursin("source_id", c), "DR3 source_id")
    dr4 = "source_id" in cols ? "source_id" :
          pick(c -> occursin("dr4", c) && occursin("source_id", c), "DR4 source_id")
    a.xmatch = (table, dr3, dr4)
    return a.xmatch
end

"""
    resolve_gaia_dr4_source_ids(dr3_ids; archive = GaiaArchive()) -> Dict{Int64, Vector{Int64}}

The DR4 counterparts of each Gaia DR3 source_id, from the archive's DR3
neighbourhood table (`gaiadr4.dr3_neighbourhood`), queried in batches. An id
with no counterpart maps to an empty vector, one with several to all of them;
nothing is chosen here. See [`resolve_gaia_dr4_source_id`](@ref) for the
strict single-source form.
"""
function resolve_gaia_dr4_source_ids(dr3_ids; archive::GaiaArchive = GaiaArchive())
    ids = unique(Int64[_parse_gaia_id(x) for x in dr3_ids])
    out = Dict{Int64, Vector{Int64}}(i => Int64[] for i in ids)
    isempty(ids) && return out
    _gaia_login!(archive)
    table, c3, c4 = _gaia_xmatch_table!(archive)
    for batch in Iterators.partition(ids, _gaia_batch(archive))
        t = _gaia_tap(archive, "SELECT $c3, $c4 FROM $table WHERE $c3 IN ($(join(batch, ", ")))")
        for (a3, a4) in zip(_vocol(t, c3), _vocol(t, c4))
            (a3 === missing || a4 === missing) && continue
            v = get!(out, Int64(a3), Int64[])
            Int64(a4) in v || push!(v, Int64(a4))
        end
    end
    return out
end

"""
    resolve_gaia_dr4_source_id(dr3_id; archive = GaiaArchive()) -> Int64

The single DR4 counterpart of a DR3 source_id; an error when the
neighbourhood table lists none or several (give the DR4 `source_id` then).
"""
function resolve_gaia_dr4_source_id(dr3_id; archive::GaiaArchive = GaiaArchive())
    id = _parse_gaia_id(dr3_id)
    c = resolve_gaia_dr4_source_ids([id]; archive)[id]
    isempty(c) && throw(GaiaArchiveError(
        "Gaia DR3 $id has no counterpart in $(something(archive.xmatch, (GAIA_DR4_XMATCH_TABLE,))[1]); " *
        "give the DR4 source_id directly"))
    length(c) > 1 && throw(GaiaArchiveError(
        "Gaia DR3 $id has $(length(c)) DR4 counterparts ($(join(c, ", "))); none is " *
        "chosen by proximity -- give the DR4 source_id you mean"))
    return c[1]
end

# --- DataLink ----------------------------------------------------------------

"""
    GaiaDR4Product

One DataLink product of a source: `kind` (the advertised product / retrieval
type, normalised to upper case with underscores), the request (`url` plus
`params`), and what the archive says about it.
"""
struct GaiaDR4Product
    kind::String
    url::String
    params::Vector{Pair{String, String}}
    content_type::String
    description::String
end

# DataLink row/param values that name a product
const _GAIA_PRODUCT_COLS = ("retrieval_type", "product_type", "product", "data_product",
                            "dataproduct_type")

function _gaia_release_conflict(s::AbstractString, release::AbstractString)
    want = match(r"(\d+)", release)[1]
    for m in eachmatch(r"\bDR\s*(\d+)"i, s)
        m[1] == want || return true
    end
    return false
end

_gaia_selector(name::AbstractString) =
    (u = uppercase(name); occursin("RETRIEVAL", u) || u in ("PRODUCT", "PRODUCT_TYPE"))

function _gaia_infer_kind(row::Dict{String, String}, url::AbstractString)
    for k in _GAIA_PRODUCT_COLS
        v = get(row, k, "")
        isempty(v) || return _gaia_norm(v)
    end
    for (k, v) in _url_query(url)
        _gaia_selector(k) && !isempty(v) && return _gaia_norm(v)
    end
    d = _gaia_norm(get(row, "description", "") * " " * get(row, "semantics", ""))
    if occursin("EPOCH", d) && occursin("ASTROMETRY", d) && !occursin("IMAGE", d)
        return "EPOCH_ASTROMETRY"
    elseif occursin("RVS", d) && occursin("SINGLE", d) && !occursin("SPECTRUM", d)
        return "EPOCH_PARAMETERS_RVS_SINGLE"
    elseif occursin("EPOCH", d) && occursin("RADIAL_VELOC", d)
        return "EPOCH_RADIAL_VELOCITY"
    end
    return d
end

# preferred advertised value of a data-structure / format parameter
function _gaia_prefer(opts::Vector{String}, prefs)
    for p in prefs
        i = findfirst(o -> occursin(p, uppercase(o)), opts)
        i === nothing || return opts[i]
    end
    return isempty(opts) ? "" : opts[1]
end

function _gaia_services(root::_XNode)
    out = Dict{String, Tuple{String, Vector{NamedTuple}}}()
    for res in _xfind_all(root, "RESOURCE")
        lowercase(_xattr(res, "utype")) == "adhoc:service" || continue
        url = ""
        for p in _xkids(res, "PARAM")
            lowercase(_xattr(p, "name")) == "accessurl" && (url = _xattr(p, "value"))
        end
        params = NamedTuple[]
        for g in _xkids(res, "GROUP")
            lowercase(_xattr(g, "name")) == "inputparams" || continue
            for p in _xkids(g, "PARAM")
                opts = String[_xattr(o, "value") for o in _xfind_all(p, "OPTION")]
                push!(params, (name = _xattr(p, "name"), ref = _xattr(p, "ref"),
                               value = _xattr(p, "value"), options = opts))
            end
        end
        id = _xattr(res, "ID", _xattr(res, "name"))
        out[id] = (url, params)
    end
    return out
end

function _gaia_resolve_url(base::AbstractString, u::AbstractString)
    occursin(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u) && return String(u)
    scheme, host, _ = _url_host_path(base)
    startswith(u, "/") && return "$scheme://$host$u"
    return string(rsplit(first(split(base, '?')), '/'; limit = 2)[1], "/", u)
end

"""
    discover_gaia_dr4_products(body, source_id; base_url, release = "Gaia DR4",
                               data_structure = nothing)
        -> (products::Vector{GaiaDR4Product}, errors::Vector{String})

The products a DataLink `links` response advertises for `source_id`. Rows with
an `access_url` are taken as they are; rows naming a service descriptor are
expanded over the descriptor's input parameters: the source id from the row,
every advertised product type when the selector is open, the Gaia data model
(`DATAMODEL_GAIA`, else `RAW`, else `INDIVIDUAL`) for a data-structure choice
unless `data_structure` names one, VOTable for a format choice, and the
release matching `release`. A row or parameter naming another data release is
an error. Rows carrying an `error_message` are returned as `errors`.
"""
function discover_gaia_dr4_products(body, source_id::Integer;
                                    base_url::AbstractString = GAIA_ESA_DATALINK,
                                    release::AbstractString = GAIA_DR4_RELEASE,
                                    data_structure::Union{Nothing, AbstractString} = nothing)
    tables, root = try
        read_votable(body)
    catch err
        throw(GaiaArchiveError("DataLink answer is not a VOTable ($(sprint(showerror, err)))"))
    end
    st, msg = _vo_query_status(root)
    st == "ERROR" && throw(GaiaArchiveError("DataLink query failed: $msg"))
    services = _gaia_services(root)
    sid = string(source_id)
    products = GaiaDR4Product[]
    errors = String[]
    for t in tables
        (haskey(t, "access_url") || haskey(t, "service_def")) || continue
        idname = Dict(f.id => f.name for f in t.fields if !isempty(f.id))
        names = [isempty(f.name) ? f.id : f.name for f in t.fields]
        for r in 1:t.nrows
            row = Dict{String, String}()
            for n in names
                v = t.columns[n][r]
                row[lowercase(n)] = v === missing ? "" : strip(string(v))
            end
            rid = get(row, "id", get(row, "source_id", ""))
            !isempty(rid) && !occursin(Regex("(^|\\D)" * sid * "(\\D|\$)"), rid) && continue
            for k in ("id", "release", "data_release")
                _gaia_release_conflict(get(row, k, ""), release) && throw(GaiaArchiveError(
                    "DataLink row for $sid names another data release ($(row[k])); " *
                    "expected $release"))
            end
            if !isempty(get(row, "error_message", ""))
                push!(errors, "$(_gaia_infer_kind(row, get(row, "access_url", ""))): " *
                              first(row["error_message"], 250))
                continue
            end
            if !isempty(get(row, "access_url", ""))
                url = _gaia_resolve_url(base_url, row["access_url"])
                for (k, v) in _url_query(url)
                    uppercase(k) in ("RELEASE", "DATA_RELEASE") &&
                        _gaia_release_conflict(v, release) && throw(GaiaArchiveError(
                            "DataLink access_url for $sid asks for $v; expected $release"))
                end
                push!(products, GaiaDR4Product(_gaia_infer_kind(row, url), url,
                                               Pair{String, String}[],
                                               get(row, "content_type", ""),
                                               get(row, "description", "")))
                continue
            end
            sdef = lstrip(get(row, "service_def", ""), '#')
            haskey(services, sdef) || continue
            surl, sparams = services[sdef]
            isempty(surl) && continue
            pnames = String[]; choices = Vector{Vector{String}}(); selector = nothing
            for p in sparams
                u = uppercase(p.name)
                ref = isempty(p.ref) ? "" : lowercase(get(idname, p.ref, p.ref))
                val = isempty(ref) ? p.value : get(row, ref, "")
                opts = String[o for o in p.options if !isempty(o)]
                if u in ("ID", "SOURCE", "SOURCE_ID", "SOURCEID") && isempty(val)
                    val = isempty(rid) ? "$release $sid" : rid
                end
                if u in ("RELEASE", "DATA_RELEASE")
                    if isempty(val)
                        i = findfirst(o -> !_gaia_release_conflict(o, release) &&
                                           occursin(r"DR\s*\d"i, o), opts)
                        val = i === nothing ? release : opts[i]
                    end
                    _gaia_release_conflict(val, release) && throw(GaiaArchiveError(
                        "DataLink descriptor for $sid asks for release $val; expected $release"))
                end
                if occursin("STRUCTURE", u)
                    if data_structure !== nothing
                        isempty(opts) || data_structure in opts || throw(GaiaArchiveError(
                            "data structure $(repr(data_structure)) is not advertised " *
                            "(choices: $(join(opts, ", ")))"))
                        val = String(data_structure)
                    elseif !isempty(opts)
                        val = _gaia_prefer(opts, ("GAIA", "RAW", "INDIVIDUAL"))
                    end
                end
                if u == "FORMAT" && !isempty(opts)
                    i = findfirst(o -> lowercase(o) == "votable", opts)
                    val = i === nothing ? _gaia_prefer(opts, ("VOTABLE",)) : opts[i]
                end
                vals = if _gaia_selector(p.name) && (isempty(val) || uppercase(val) == "ALL") &&
                          !isempty(opts)
                    [o for o in opts if uppercase(o) != "ALL"]
                else
                    [isempty(val) && !isempty(opts) ? opts[1] : val]
                end
                _gaia_selector(p.name) && (selector = p.name)
                push!(pnames, p.name); push!(choices, vals)
            end
            for combo in Iterators.product(choices...)
                params = Pair{String, String}[n => v for (n, v) in zip(pnames, combo) if !isempty(v)]
                i = selector === nothing ? nothing : findfirst(kv -> first(kv) == selector, params)
                kind = i === nothing ? _gaia_infer_kind(row, surl) : _gaia_norm(last(params[i]))
                push!(products, GaiaDR4Product(kind, _gaia_resolve_url(base_url, surl), params,
                                               get(row, "content_type", ""),
                                               get(row, "description", "")))
            end
        end
    end
    return products, errors
end

"""
    _gaia_purpose(kind) -> (:epoch_astrometry | :epoch_rv | nothing, priority)

What a product is for, by the meaning of its name. Epoch astrometry prefers
the main AGIS product over the bright-star and crowded-field variants
(identical columns). Epoch RVs are the single-lined RVS epoch parameters;
double-lined transits (`..._DOUBLE`) and spectra are not RVs of one star.
"""
function _gaia_purpose(kind::AbstractString)
    k = _gaia_norm(kind)
    if occursin("EPOCH", k) && occursin("ASTROMETRY", k) && !occursin("IMAGE", k) &&
       !occursin("FLAG", k)
        pr = k == "EPOCH_ASTROMETRY" ? 1 : occursin("BRIGHT", k) ? 2 :
             occursin("CROWD", k) ? 3 : 4
        return (:epoch_astrometry, pr)
    elseif occursin("RVS", k) && occursin("SINGLE", k) && !occursin("SPECTRUM", k)
        return (:epoch_rv, 1)
    elseif occursin("EPOCH", k) && occursin("RADIAL_VELOC", k) && !occursin("DOUBLE", k)
        return (:epoch_rv, 2)
    end
    return (nothing, 0)
end

# The data-server products of DR4 `sid` for purpose `w`, built directly, in
# order of preference -- what the DataLink `#this` rows of the released archive
# point at (`<data-server>/data?ID=Gaia+DR4+<sid>&RETRIEVAL_TYPE=<RT>&
# LINKING_PARAMETER=SOURCE_ID`). The fetch uses these directly; the DataLink
# links service is not consulted (slow or unavailable under load).
const _GAIA_DIRECT_TYPES = Dict(:epoch_astrometry => ("EPOCH_ASTROMETRY", "EPOCH_ASTROMETRY_BRIGHT"),
                                :epoch_rv => ("EPOCH_PARAMETERS_RVS_SINGLE",))

function _gaia_data_url(a::GaiaArchive)
    u = first(split(a.datalink_url, '?'))
    m = match(r"^(.*)/datalink(/links)?/?$", u)
    return m === nothing ? "https://$GAIA_ESA_HOST/data-server/data" : string(m[1], "/data")
end

_gaia_direct_products(a::GaiaArchive, sid::Integer, w::Symbol) =
    [GaiaDR4Product(rt, _gaia_data_url(a),
                    Pair{String, String}["ID" => "$GAIA_DR4_RELEASE $sid",
                                         "RETRIEVAL_TYPE" => rt,
                                         "LINKING_PARAMETER" => "SOURCE_ID"],
                    "application/x-votable+xml", "direct data-server request")
     for rt in _GAIA_DIRECT_TYPES[w]]

function _gaia_datalink(a::GaiaArchive, sid::Integer; data_structure = nothing)
    r = _gaia_request(a, "GET", a.datalink_url; query = ["ID" => "$GAIA_DR4_RELEASE $sid"])
    prods, errs = discover_gaia_dr4_products(r.body, sid; base_url = a.datalink_url,
                                             data_structure)
    return prods, errs, r.body
end

# --- product containers and table formats -----------------------------------------

"""
    _gaia_members(bytes) -> Vector{Vector{UInt8}}

The documents in a product: the bytes themselves, or every member of a ZIP
archive / gzip stream (the archive packs DataLink products that way, the
bulk download serves `.csv.gz`), recursively.
"""
function _gaia_members(bytes::Vector{UInt8})
    if length(bytes) >= 4 && bytes[1:4] == UInt8[0x50, 0x4b, 0x03, 0x04]
        out = Vector{UInt8}[]
        mktempdir() do dir
            zp = joinpath(dir, "product.zip")
            write(zp, bytes)
            ex = joinpath(dir, "x")
            success(`$(p7zip_jll.p7zip()) x -y -bso0 -bsp0 -bse0 -o$(ex) $zp`) ||
                throw(GaiaArchiveError("could not unpack a ZIP product"))
            for (root, _, files) in walkdir(ex), f in sort(files)
                append!(out, _gaia_members(read(joinpath(root, f))))
            end
        end
        return out
    elseif length(bytes) >= 2 && bytes[1] == 0x1f && bytes[2] == 0x8b
        return _gaia_members(CodecZlib.transcode(CodecZlib.GzipDecompressor, bytes))
    end
    return [bytes]
end

"""
    _gaia_tables(bytes) -> Vector{VOTableData}

Every table in a product, whatever its packaging (plain, ZIP, gzip) and
format: VOTable (DataLink), ECSV or CSV (the ESA bulk download).
"""
function _gaia_tables(bytes::Vector{UInt8})
    out = VOTableData[]
    for doc in _gaia_members(bytes)
        head = _ascii_head(doc, 8192)
        if occursin(r"^\s*(<\?xml|<VOTABLE|<[A-Za-z]+:VOTABLE)"i, head)
            append!(out, first(read_votable(doc)))
        elseif startswith(head, "# %ECSV") || _gaia_looks_csv(head)
            push!(out, _read_gaia_csv(doc))
        else
            throw(GaiaArchiveError("product is not a VOTable, ECSV or CSV table " *
                                   "(first bytes: " * repr(first(head, 40)) * ")"))
        end
    end
    return out
end

# a CSV header row: comma-separated identifiers, one of them a source_id column
_gaia_looks_csv(head) = occursin(r"^(#[^\n]*\n)*\s*\"?[A-Za-z_][A-Za-z0-9_]*\"?(,\"?[A-Za-z_][A-Za-z0-9_]*\"?)+(\r?\n|,?$)"s, head) &&
                        occursin(r"source_id"i, head)

# split one CSV record (RFC 4180 quoting) on `delim`
function _csv_split(line::AbstractString, delim::Char)
    out = String[]
    buf = IOBuffer()
    q = false
    i = firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        if q
            if c == '"'
                j = nextind(line, i)
                if j <= lastindex(line) && line[j] == '"'
                    print(buf, '"'); i = j
                else
                    q = false
                end
            else
                print(buf, c)
            end
        elseif c == '"'
            q = true
        elseif c == delim
            push!(out, String(take!(buf)))
        elseif c != '\r'
            print(buf, c)
        end
        i = nextind(line, i)
    end
    push!(out, String(take!(buf)))
    return out
end

const _CSV_NULLS = ("", "null", "NULL", "--", "nan", "NaN", "\"\"")

# one CSV/ECSV scalar; `dt` the ECSV datatype ("" for plain CSV: inferred)
function _csv_scalar(s::AbstractString, dt::AbstractString)
    s = strip(s)
    if s in _CSV_NULLS
        return startswith(dt, "float") || dt == "" ? (dt == "" ? missing : NaN) : missing
    end
    if startswith(dt, "int") || startswith(dt, "uint")
        return parse(Int64, s)
    elseif startswith(dt, "float")
        return parse(Float64, s)
    elseif dt == "bool"
        return lowercase(s) in ("true", "t", "1")
    elseif dt == "string"
        return String(s)
    end
    lowercase(s) in ("true", "false") && return lowercase(s) == "true"
    v = tryparse(Int64, s); v === nothing || return v
    v = tryparse(Float64, s); v === nothing || return v
    return String(s)
end

# a field: a scalar, or an array written as "[a, b, ...]" (ECSV subtype x[n])
function _csv_value(s::AbstractString, dt::AbstractString, sub::AbstractString)
    t = strip(s)
    if startswith(t, "[") && endswith(t, "]")
        el = replace(sub, r"\[.*$" => "")
        body = strip(t[2:end-1])
        isempty(body) && return Any[]
        return Any[_csv_array_elem(strip(x), el) for x in split(body, ',')]
    end
    return _csv_scalar(t, dt == "string" && !isempty(sub) ? "" : dt)
end

function _csv_array_elem(x::AbstractString, el::AbstractString)
    x = strip(x, '"')
    if x in _CSV_NULLS
        return (el == "" || startswith(el, "float")) ? NaN : missing
    end
    return _csv_scalar(x, el)
end

"""
    _read_gaia_csv(bytes) -> VOTableData

A Gaia table in ECSV (YAML header with the column datatypes, `# %ECSV`) or
plain CSV, as served by the ESA bulk download (cdn.gea.esac.esa.int): array
columns are bracketed lists (`"[1.0, null, ...]"`), nulls are empty fields or
`null`. Same shape as a decoded VOTable: floats null -> NaN, others missing.
"""
function _read_gaia_csv(bytes::Vector{UInt8})
    text = String(copy(bytes))
    lines = split(text, '\n')
    dtypes = Dict{String, Tuple{String, String}}()
    delim = ','
    cur = ""
    k = 1
    while k <= length(lines) && startswith(lines[k], "#")
        l = lines[k]
        m = match(r"^#\s*delimiter:\s*'(.)'", l)
        m === nothing || (delim = m.captures[1][1] == '\\' ? '\t' : m.captures[1][1])
        m = match(r"name:\s*([A-Za-z0-9_]+)", l)
        if m !== nothing
            cur = String(m.captures[1])
            dtypes[cur] = ("", "")
        end
        if !isempty(cur)
            md = match(r"datatype:\s*([A-Za-z0-9_]+)", l)
            md === nothing || (dtypes[cur] = (String(md.captures[1]), dtypes[cur][2]))
            ms = match(r"subtype:\s*'?([A-Za-z0-9_]+(\[[^\]]*\])?)'?", l)
            ms === nothing || (dtypes[cur] = (dtypes[cur][1], String(ms.captures[1])))
        end
        k += 1
    end
    while k <= length(lines) && isempty(strip(lines[k]))
        k += 1
    end
    k > length(lines) && throw(ArgumentError("CSV table has no header row"))
    names = [strip(n) for n in _csv_split(lines[k], delim)]
    ncol = length(names)
    cols = [Any[] for _ in 1:ncol]
    spec = [get(dtypes, n, ("", "")) for n in names]
    nrows = 0
    for l in @view lines[k+1:end]
        isempty(strip(l)) && continue
        f = _csv_split(l, delim)
        length(f) == ncol || throw(ArgumentError(
            "CSV row $(nrows + 1) has $(length(f)) fields, the header $ncol"))
        for j in 1:ncol
            push!(cols[j], _csv_value(f[j], spec[j][1], spec[j][2]))
        end
        nrows += 1
    end
    fields = [VOField(n, "", spec[j][1], "", "") for (j, n) in enumerate(names)]
    return VOTableData(fields, Dict{String, Vector{Any}}(n => cols[j] for (j, n) in enumerate(names)),
                       Dict{String, String}(), nrows)
end

"""Whether a product's bytes hold rows of `sid` for purpose `w`."""
function _gaia_has_rows(w::Symbol, bytes::Vector{UInt8}, sid::Integer)
    col = w === :epoch_astrometry ? "centroid_pos_al" : "radial_velocity"
    for t in _gaia_tables(bytes)
        haskey(t, col) || continue
        s = _vocol(t, "source_id", nothing)
        # the released DataLink product holds source_id as a table PARAM
        p = tryparse(Int64, strip(get(t.params, "source_id", "")))
        s === nothing && p !== nothing && (p == sid ? (t.nrows > 0 && return true) : continue)
        (s === nothing ? t.nrows > 0 : any(x -> x !== missing && Int64(x) == sid, s)) &&
            return true
    end
    return false
end

# --- local files -------------------------------------------------------------------

# HEALPix level-8 pixel of a source (source_id / 2^35 is level 12): the ESA bulk
# files are named by the level-8 range they hold, `<Product>_<from>-<to>.csv.gz`.
_gaia_hpx8(sid::Integer) = Int64(sid) >> 43

"""The product a local file holds, from its name (`nothing` when unknown)."""
function _gaia_file_kind(f::AbstractString)
    b = basename(f)
    b = replace(b, r"(\.(xml|vot|votable|fits|csv|ecsv|zip|gz|bin))+$"i => "")
    b = replace(b, r"_[0-9a-f]{16}$" => "")              # research downloader link key
    b = replace(b, r"[-_]Gaia[_ ]?DR\d+[_ ]\d+$"i => "")   # archive name: <TYPE>-Gaia_DR4_<sid>
    b = replace(b, r"_\d+-\d+$" => "")                   # ESA bulk HEALPix range
    # CamelCase bulk names (EpochAstrometry, RvsEpochParametersSingle) -> words
    b = replace(b, r"([a-z0-9])([A-Z])" => s"\1_\2")
    return _gaia_norm(b)
end

function _gaia_file_in_range(f::AbstractString, sid::Integer)
    m = match(r"_(\d+)-(\d+)(\.[A-Za-z.]+)?$", basename(f))
    m === nothing && return true
    h = _gaia_hpx8(sid)
    return parse(Int64, m.captures[1]) <= h <= parse(Int64, m.captures[2])
end

const _GAIA_LOCAL_EXT = r"\.(xml|vot|votable|csv|ecsv|zip|gz)$"i

"""
    _gaia_local_files(dirs, sid, w; named = false) -> Vector{String}

Candidate local files for purpose `w` of DR4 `sid`, best first. In each
directory: the research downloader's per-source folder `<dir>/<sid>/` (and
`<dir>/<sid>/` one level down, e.g. `<dir>/union/<sid>/`), then files in the
directory itself named for the product (a bulk file only when its HEALPix
range holds the source). A path that is a file is taken as is (`named`: an
explicitly given product file, whatever its name).
"""
function _gaia_local_files(dirs, sid::Integer, w::Symbol; named::Bool = false)
    cand = Tuple{Int, Int, String}[]
    n = 0
    function consider(f; any_name = false)
        isfile(f) || return
        pw, pr = _gaia_purpose(_gaia_file_kind(f))
        if pw === w || (any_name && pw === nothing)
            push!(cand, (pw === w ? pr : 9, n += 1, f))
        end
    end
    function scan(d)
        for f in sort(readdir(d; join = true))
            occursin(_GAIA_LOCAL_EXT, f) && _gaia_file_in_range(f, sid) && isfile(f) && consider(f)
        end
    end
    for d in (dirs isa AbstractString ? [dirs] : dirs)
        if isfile(d)
            consider(d; any_name = named)
            continue
        end
        isdir(d) || continue
        sub = joinpath(d, string(sid))
        isdir(sub) && scan(sub)
        for e in sort(readdir(d; join = true))
            # a run folder (express_ppps/, union/) holding per-source folders;
            # numeric names are source folders themselves and files are skipped
            occursin(r"^\d+$", basename(e)) && continue
            occursin(_GAIA_LOCAL_EXT, e) && continue
            s2 = joinpath(e, string(sid))
            isdir(s2) && scan(s2)
        end
        scan(d)
    end
    sort!(cand)
    return unique!([c[3] for c in cand])
end

"""
    _gaia_local_dr3_map(dr3, paths, manifest) -> Union{Int64, Nothing}

The DR4 source_id of DR3 `dr3` from local files: the research downloader's
manifests (`manifest*.csv`, columns `source_id_dr3`, `source_id_dr4`) given
as `manifest`, in the given directories or their parent, or a neighbourhood
dump (`dr3_source_id`, `source_id`). Several distinct counterparts are an
error, as in the archive lookup.
"""
function _gaia_local_dr3_map(dr3::Integer, paths, manifest)
    files = String[]
    manifest === nothing || push!(files, String(manifest))
    for p in paths
        for d in unique([isdir(p) ? p : dirname(p), dirname(abspath(isdir(p) ? p : dirname(p)))])
            isdir(d) || continue
            for f in readdir(d; join = true)
                occursin(r"(manifest|neighbour|neighbor)[^/]*\.csv(\.gz)?$"i, basename(f)) &&
                    isfile(f) && push!(files, f)
            end
        end
    end
    found = Set{Int64}()
    for f in unique(files)
        t = try
            only(_gaia_tables(read(f)))
        catch err
            @warn "Gaia DR4: could not read the DR3 map $f" exception = err
            continue
        end
        a = haskey(t, "source_id_dr3") ? "source_id_dr3" :
            haskey(t, "dr3_source_id") ? "dr3_source_id" : nothing
        b = haskey(t, "source_id_dr4") ? "source_id_dr4" :
            haskey(t, "dr4_source_id") ? "dr4_source_id" :
            (a == "dr3_source_id" && haskey(t, "source_id")) ? "source_id" : nothing
        (a === nothing || b === nothing) && continue
        ca = _vocol(t, a); cb = _vocol(t, b)
        rel = _vocol(t, "release", fill("Gaia DR4", t.nrows))
        for i in 1:t.nrows
            (ca[i] isa Integer && ca[i] == dr3 && cb[i] isa Integer) || continue
            (rel[i] === missing || occursin("DR4", string(rel[i]))) || continue
            push!(found, Int64(cb[i]))
        end
    end
    isempty(found) && return nothing
    length(found) > 1 && throw(GaiaArchiveError(
        "DR3 $dr3 has several DR4 counterparts in the local files: $(sort!(collect(found)))"))
    return only(found)
end

# --- epoch RVs -----------------------------------------------------------------

# TCB -> TDB (IAU 2006 Resolution B3): TDB = TCB - L_B (JD_TCB - T0) 86400 s + TDB0
const _L_B  = 1.550519768e-8
const _T0_TCB = 2443144.5003725
const _TDB0 = -6.55e-5
_tcb_to_tdb_jd(jd_tcb::Real) = jd_tcb - _L_B * (jd_tcb - _T0_TCB) + _TDB0 / 86400.0

const _GAIA_TIME_ORIGIN_JD = 2455197.5           # obs_time_rv origin (2010-01-01 TCB)

_rv_f(x) = (x === missing || x === nothing) ? NaN : Float64(x)

"""
    read_gaia_epoch_rv(src, source_id; drop_rv_outliers = false)
        -> (bjd, rv, rv_err, transit_id, n_rows, n_invalid, n_outliers)

Single-lined Gaia DR4 epoch radial velocities (`rvs_epoch_parameters_single`)
from a VOTable (`src` a path or the bytes), as an RV series for the fit:

- `bjd`: `obs_time_rv` (days from JD 2455197.5 = 2010-01-01T00:00 TCB),
  converted from TCB to TDB -- BJD_TDB like every other RV series.
  `obs_time_rv` is ALREADY barycentric: Gaia DR4 documentation, section 25.18.2
  (`rvs_epoch_parameters_single`), "the mean barycentric time over the CCDs
  used to obtain radial_velocity, expressed in Barycentric Julian Date (BJD) in
  TCB"; `obs_time_bary_corr` is the Roemer correction that was used to compute
  it ("The corrected observing times are used to compute obs_time_rv"), so it
  is not added again. (Checked on the released products: for transits seen by
  both instruments, obs_time_rv minus the astrometry's barycentric time,
  obs_time_tcb + its obs_time_bary_corr, is a constant +59 s -- the AF to RVS
  crossing -- while adding obs_time_bary_corr again shifts it by up to +-6 min.)
- `rv`, `rv_err`: `radial_velocity`, `radial_velocity_error` in m/s (the
  archive serves km/s). `radial_velocity` is the final, barycentric velocity;
  `rv_systematic_corr` is NOT applied by the reader: section 25.18.2 describes
  it as "The correction applied to the radial velocity ... a correction applied
  in the spectroscopic pipeline to account for systematic errors. This
  correction is used to shift the wavelength grid of the CCD spectra" (see
  section 6.4.8.6), i.e. it is already in `radial_velocity` and the column only
  records it. `radial_velocity_error` is the error "including a correction to
  mitigate the original known underestimation" (section 6.4.8.7);
  `raw_radial_velocity_error` is its uncorrected version and
  `radial_velocity_mc_error` a table-interpolated Monte Carlo estimate, so
  `radial_velocity_error` is used. The RVs are absolute; the instrument's own
  offset absorbs the zero point.

Kept: rows of `source_id` with `rv_validity_flag = true` (when the column is
there) and a finite velocity, positive error and finite time; a repeated
transit_id is kept once. The archive's per-transit outlier flag
(`outlier_status`, odd values = RV outlier) is a time-series statistic that a
real orbit can trip, so it is ignored unless `drop_rv_outliers = true`.
"""
function read_gaia_epoch_rv(src, source_id::Integer; drop_rv_outliers::Bool = false)
    bytes = src isa AbstractString ? read(src) : Vector{UInt8}(src)
    tabs = _gaia_tables(bytes)
    filter!(t -> haskey(t, "radial_velocity"), tabs)
    isempty(tabs) && throw(ArgumentError("no epoch-RV table (no radial_velocity column)"))
    bjd = Float64[]; rv = Float64[]; err = Float64[]; tid = Int64[]
    seen = Set{Int64}()
    nrows = 0; ninv = 0; nout = 0
    for t in tabs
        n = t.nrows
        # the released DataLink product holds source_id as a table PARAM
        psid = tryparse(Int64, strip(get(t.params, "source_id", "")))
        sids = _vocol(t, "source_id", fill(psid === nothing ? missing : psid, n))
        v    = _vocol(t, "radial_velocity")
        e    = _vocol(t, "radial_velocity_error", fill(NaN, n))
        tt   = _vocol(t, "obs_time_rv", nothing)
        tt === nothing && throw(ArgumentError("epoch-RV table has no obs_time_rv column"))
        val  = _vocol(t, "rv_validity_flag", fill(true, n))
        ost  = _vocol(t, "outlier_status", fill(missing, n))
        tr   = _vocol(t, "transit_id", collect(Any, 1:n))
        for i in 1:n
            (sids[i] === missing || Int64(sids[i]) == source_id) || continue
            nrows += 1
            ok = val[i] === true && isfinite(_rv_f(v[i])) && _rv_f(e[i]) > 0 &&
                 isfinite(_rv_f(tt[i]))
            ok || (ninv += 1; continue)
            if drop_rv_outliers && ost[i] !== missing && Int(ost[i]) > 0 && isodd(Int(ost[i]))
                nout += 1; continue
            end
            id = tr[i] === missing ? Int64(-i) : Int64(tr[i])
            id in seen && continue
            push!(seen, id)
            jd_tcb = _GAIA_TIME_ORIGIN_JD + _rv_f(tt[i])   # already barycentric (see above)
            push!(bjd, _tcb_to_tdb_jd(jd_tcb))
            push!(rv, 1000.0 * _rv_f(v[i]))
            push!(err, 1000.0 * _rv_f(e[i]))
            push!(tid, id)
        end
    end
    p = sortperm(bjd)
    return (bjd = bjd[p], rv = rv[p], rv_err = err[p], transit_id = tid[p],
            n_rows = nrows, n_invalid = ninv, n_outliers = nout)
end

# --- cache -----------------------------------------------------------------------

_gaia_cache_obj(root, sha) = joinpath(root, "objects", sha[1:2], sha)

function _gaia_cache_put!(root::AbstractString, bytes::Vector{UInt8})
    sha = bytes2hex(sha256(bytes))
    p = _gaia_cache_obj(root, sha)
    if !isfile(p)
        mkpath(dirname(p))
        tmp = p * ".part." * string(getpid())
        write(tmp, bytes)
        mv(tmp, p; force = true)
    end
    return sha
end

function _gaia_cache_get(root::AbstractString, sha::AbstractString)
    p = _gaia_cache_obj(root, sha)
    isfile(p) || return nothing
    b = read(p)
    bytes2hex(sha256(b)) == sha && return b
    @warn "Gaia DR4 cache object $p does not match its SHA-256; it will be fetched again"
    return nothing
end

# JSON3 objects/arrays -> plain Dict{String, Any} / Vector{Any}, recursively
_json_plain(x::AbstractDict) = Dict{String, Any}(String(k) => _json_plain(v) for (k, v) in x)
_json_plain(x::AbstractVector) = Any[_json_plain(v) for v in x]
_json_plain(x) = x

_gaia_ref_path(root, kind, id) = joinpath(root, "refs", "$(kind)_$(id).json")

function _gaia_ref_read(root, kind, id)
    p = _gaia_ref_path(root, kind, id)
    isfile(p) || return nothing
    return try
        _json_plain(JSON3.read(read(p, String)))
    catch
        @warn "unreadable Gaia DR4 cache record $p; it will be rebuilt"
        nothing
    end
end

function _gaia_ref_write(root, kind, id, d)
    p = _gaia_ref_path(root, kind, id)
    mkpath(dirname(p))
    tmp = p * ".part." * string(getpid())
    write(tmp, JSON3.write(d))
    mv(tmp, p; force = true)
    return p
end

_gaia_now() = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS") * "Z"

# request parameters worth recording (anything that looks like a credential or a
# signed-link token is left out of the cache record)
_gaia_safe_params(ps) = Dict{String, String}(k => v for (k, v) in ps
                                             if !occursin(r"token|signature|sig$|password|key"i, k))

# --- the fetch -------------------------------------------------------------------

"""
    GaiaDR4Epoch

What [`fetch_gaia_dr4_epoch`](@ref) returns: the DR4 `source_id` (and the DR3
id it was resolved from, if any), the epoch astrometry as a
[`GaiaEpochSource`](@ref) (`nothing` if not requested or not published), the
epoch RVs as returned by [`read_gaia_epoch_rv`](@ref) (or `nothing`), and a
provenance record (products, SHA-256 of the cached bytes, retrieval times).
"""
struct GaiaDR4Epoch
    source_id::Int64
    dr3_source_id::Union{Nothing, Int64}
    astrometry::Union{Nothing, GaiaEpochSource}
    rv::Union{Nothing, NamedTuple}
    provenance::Dict{String, Any}
end

function Base.show(io::IO, e::GaiaDR4Epoch)
    print(io, "GaiaDR4Epoch(source_id=", e.source_id,
          e.dr3_source_id === nothing ? "" : ", from DR3 $(e.dr3_source_id)",
          ", astrometry=", e.astrometry === nothing ? "none" : "$(length(e.astrometry.iad.t)) CCD",
          ", rv=", e.rv === nothing ? "none" : "$(length(e.rv.bjd)) epochs", ")")
end

_gaia_offline_default() = lowercase(get(ENV, "NEREUS_OFFLINE", "")) in ("1", "true", "yes")

"""
    fetch_gaia_dr4_epoch(; source_id = nothing, dr3_source_id = nothing,
                         epoch_astrometry = true, epoch_rv = true,
                         drop_rv_outliers = false, data_structure = nothing,
                         local_dirs = String[], epoch_astrometry_path = nothing,
                         epoch_rv_path = nothing, manifest = nothing,
                         cache_dir = nereus_cache_dir("GaiaDR4/archive"),
                         offline = ENV["NEREUS_OFFLINE"] in ("1", "true", "yes"),
                         refresh = false, archive = nothing, verbose = true)
        -> GaiaDR4Epoch

Gaia DR4 epoch astrometry and/or epoch RVs of one source, from local files,
the on-disk cache or the ESA archive, in that order.

Give the DR4 `source_id`, or a `dr3_source_id` (mapped through a downloader
manifest or neighbourhood file among the local files, then the cache, then
the archive's DR3 neighbourhood table; one counterpart required).

**Local files.** `epoch_astrometry_path` / `epoch_rv_path` name a product file
(or a directory to look in), `local_dirs` directories holding products: the
research-repo downloader's layout (`<dir>/<source_id>/EPOCH_ASTROMETRY_<key>.xml`,
`..._RVS_SINGLE_<key>.zip`, ...) or ESA bulk files (`EpochAstrometry_<a>-<b>.csv.gz`,
only the HEALPix range holding the source is read). DataLink VOTables, ECSV
and CSV, plain, gzipped or zipped, are read. When any of these three is given,
**the network is never used**: what is not found locally or in the cache is
taken as not published. Directories in `NEREUS_GAIA_DR4_DIR` (`:`-separated)
are searched too when none is given, but there cache and archive follow.

**Cache and archive.** Products fetched from the archive are cached
content-addressed under `cache_dir`; with the cache record in place nothing
is requested, `offline = true` never requests, `refresh = true` ignores the
cache records. Products are discovered from the DataLink response for the
source; `data_structure` overrides the data-structure choice (default: the
Gaia data model). `archive` is a [`GaiaArchive`](@ref) session.

A product not published for the source comes back as `nothing` (epoch RVs
exist only for bright stars, G_RVS <= 14).
"""
function fetch_gaia_dr4_epoch(; source_id = nothing, dr3_source_id = nothing,
                              epoch_astrometry::Bool = true, epoch_rv::Bool = true,
                              drop_rv_outliers::Bool = false,
                              data_structure::Union{Nothing, AbstractString} = nothing,
                              local_dirs = String[],
                              epoch_astrometry_path::Union{Nothing, AbstractString} = nothing,
                              epoch_rv_path::Union{Nothing, AbstractString} = nothing,
                              manifest::Union{Nothing, AbstractString} = nothing,
                              cache_dir::AbstractString = nereus_cache_dir("GaiaDR4/archive"),
                              offline::Bool = _gaia_offline_default(),
                              refresh::Bool = false,
                              archive::Union{Nothing, GaiaArchive} = nothing,
                              verbose::Bool = true)
    (source_id === nothing) == (dr3_source_id === nothing) && throw(ArgumentError(
        "give exactly one of source_id (Gaia DR4) and dr3_source_id"))
    (epoch_astrometry || epoch_rv) || throw(ArgumentError(
        "nothing to fetch: epoch_astrometry and epoch_rv are both false"))
    root = String(cache_dir)
    dirs = String[String(d) for d in (local_dirs isa AbstractString ? [local_dirs] : local_dirs)]
    explicit = Dict{Symbol, String}()
    epoch_astrometry_path === nothing || (explicit[:epoch_astrometry] = String(epoch_astrometry_path))
    epoch_rv_path === nothing || (explicit[:epoch_rv] = String(epoch_rv_path))
    local_only = !isempty(dirs) || !isempty(explicit) || manifest !== nothing
    for p in vcat(dirs, collect(values(explicit)), manifest === nothing ? String[] : [String(manifest)])
        ispath(p) || throw(ArgumentError("Gaia DR4 local path $(repr(p)) does not exist"))
    end
    if !local_only
        for d in split(get(ENV, "NEREUS_GAIA_DR4_DIR", ""), ':'; keepempty = false)
            isdir(d) ? push!(dirs, String(d)) :
                @warn "NEREUS_GAIA_DR4_DIR entry $(repr(d)) is not a directory; ignored"
        end
    end
    sess = Ref{Union{Nothing, GaiaArchive}}(archive)
    function net(what)
        local_only && throw(GaiaArchiveError(
            "$what is not in the local Gaia DR4 files or the cache, and local files were " *
            "given, so the archive is not contacted"))
        offline && throw(GaiaArchiveError("offline, and the Gaia DR4 cache under $root " *
                                          "lacks $what (run once online)"))
        sess[] === nothing && (sess[] = GaiaArchive())
        _gaia_login!(sess[])
        return sess[]
    end

    # 1. the DR4 source_id: local manifest / neighbourhood file, cache, archive
    dr3 = dr3_source_id === nothing ? nothing : Int64(_parse_gaia_id(dr3_source_id))
    sid = if dr3 === nothing
        _parse_gaia_dr4_id(source_id)
    else
        s = _gaia_local_dr3_map(dr3, vcat(dirs, collect(values(explicit))), manifest)
        rec = (s !== nothing || refresh) ? nothing : _gaia_ref_read(root, "dr3", dr3)
        if s !== nothing
            verbose && @info "Gaia DR3 $dr3 -> DR4 $s (local files)"
            s
        elseif rec !== nothing
            Int64(rec["source_id"])
        else
            a = net("the DR4 counterpart of DR3 $dr3")
            s = resolve_gaia_dr4_source_id(dr3; archive = a)
            _gaia_ref_write(root, "dr3", dr3, Dict{String, Any}(
                "dr3_source_id" => dr3, "source_id" => s, "table" => a.xmatch[1],
                "retrieved_utc" => _gaia_now()))
            verbose && @info "Gaia DR3 $dr3 -> DR4 $s ($(a.xmatch[1]))"
            s
        end
    end

    want = Symbol[]
    epoch_astrometry && push!(want, :epoch_astrometry)
    epoch_rv && push!(want, :epoch_rv)
    blobs = Dict{Symbol, Union{Nothing, Vector{UInt8}}}()
    used = Dict{String, Any}()                      # provenance per product

    # 2. local files
    for w in want
        files = haskey(explicit, w) ? _gaia_local_files(explicit[w], sid, w; named = true) :
                _gaia_local_files(vcat(dirs, String[isdir(p) ? p : dirname(p) for p in values(explicit)]), sid, w)
        for f in files
            b = read(f)
            _gaia_has_rows(w, b, sid) || continue
            blobs[w] = b
            used[String(w)] = Dict{String, Any}("local_file" => abspath(f),
                "kind" => _gaia_file_kind(f), "sha256" => bytes2hex(sha256(b)),
                "bytes" => length(b))
            verbose && @info "Gaia DR4 $sid: $(w) from $f"
            break
        end
        haskey(blobs, w) && continue
        haskey(explicit, w) && throw(ArgumentError(
            "$(explicit[w]) holds no $(w) rows for Gaia DR4 $sid"))
    end

    # 3. the cache, then the archive
    rest = [w for w in want if !haskey(blobs, w)]
    rec = refresh ? nothing : _gaia_ref_read(root, "dr4", sid)
    rec === nothing && (rec = Dict{String, Any}("source_id" => sid, "release" => GAIA_DR4_RELEASE,
                                                "products" => Dict{String, Any}()))
    prods_rec = rec["products"]
    todo = Symbol[]
    for w in rest
        if haskey(prods_rec, String(w))
            e = prods_rec[String(w)]
            if e === nothing
                blobs[w] = nothing                       # recorded as not published
                used[String(w)] = nothing
                continue
            end
            b = _gaia_cache_get(root, String(e["sha256"]))
            b === nothing ? push!(todo, w) : (blobs[w] = b; used[String(w)] = e)
        else
            push!(todo, w)
        end
    end
    if !isempty(todo) && local_only
        # local files only: what is in neither is not available here
        for w in todo
            blobs[w] = nothing
            used[String(w)] = nothing
        end
        empty!(todo)
    end
    if !isempty(todo)
        a = net("the epoch products of DR4 $sid")
        # The products are requested from the data server directly
        # (`_gaia_direct_products`), without the DataLink links step: that
        # service is slow or unavailable under load, and the released archive's
        # links rows only point at these same direct URLs anyway.
        delete!(rec, "datalink")
        for w in todo
            # A product can be empty (or refused with a 4xx) for this star, e.g.
            # EPOCH_ASTROMETRY of a bright star published as EPOCH_ASTROMETRY_BRIGHT:
            # try them in order of preference and keep the first holding its rows.
            cands = [(p, k) for (k, p) in enumerate(_gaia_direct_products(a, sid, w))]
            prods_rec[String(w)] = nothing
            blobs[w] = nothing
            notes = String[]
            for (p, _) in cands
                verbose && @info "Gaia archive: fetching $(p.kind) of DR4 $sid"
                r = _gaia_request(a, "GET", p.url; query = p.params, client_error_ok = true)
                if r.status >= 400
                    push!(notes, "$(p.kind): HTTP $(r.status)$(_gaia_body_detail(r))")
                    continue
                end
                if isempty(r.body) || !_gaia_has_rows(w, r.body, sid)
                    push!(notes, "$(p.kind): no rows for $sid")
                    continue
                end
                sha = _gaia_cache_put!(root, r.body)
                prods_rec[String(w)] = Dict{String, Any}(
                    "kind" => p.kind, "sha256" => sha, "bytes" => length(r.body),
                    "url" => first(split(p.url, '?')), "params" => _gaia_safe_params(p.params),
                    "content_type" => something(_resp_header(r, "content-type"), p.content_type),
                    "retrieved_utc" => _gaia_now())
                blobs[w] = r.body
                break
            end
            used[String(w)] = prods_rec[String(w)]
            delete!(rec, "notes_$(w)")
            isempty(notes) || (rec["notes_$(w)"] = notes)
        end
        _gaia_ref_write(root, "dr4", sid, rec)
    end

    # 4. parse
    astro = nothing
    if epoch_astrometry && blobs[:epoch_astrometry] !== nothing
        astro = read_gaia_epoch_votable(blobs[:epoch_astrometry], sid)
    end
    rv = nothing
    if epoch_rv && blobs[:epoch_rv] !== nothing
        rv = read_gaia_epoch_rv(blobs[:epoch_rv], sid; drop_rv_outliers)
    end
    prov = Dict{String, Any}("source_id" => sid, "dr3_source_id" => dr3,
                             "release" => GAIA_DR4_RELEASE, "cache_dir" => root,
                             "products" => used)
    astro === nothing || (prov["n_ccd"] = length(astro.iad.t))
    if rv !== nothing
        prov["n_rv"] = length(rv.bjd); prov["n_rv_invalid"] = rv.n_invalid
        prov["n_rv_outliers_dropped"] = rv.n_outliers
    end
    return GaiaDR4Epoch(sid, dr3, astro, rv, prov)
end

# --- the `iad` reference forms -----------------------------------------------------

"""
    _gaia_dr4_reference_iad(source_id; path = "", release = "") -> IADData

The Gaia DR4 epoch astrometry an `iad` reference names (`data.iad` with a
`source_id` in a job, `catalogue = "gaia_dr4"` in `fit_astrometry`): read from
`path` (or `NEREUS_GAIA_DR4_XML`) when one is given, from the June 2026
pre-release file when `release = "prerelease"`, and otherwise fetched from the
archive (cached) like `data.gaia_dr4` does. A path that is not a file is an
error, not a reason to read something else.
"""
function _gaia_dr4_reference_iad(source_id; path::AbstractString = "",
                                 release::AbstractString = "")
    sid = _parse_gaia_dr4_id(source_id)
    p = isempty(path) ? get(ENV, "NEREUS_GAIA_DR4_XML", "") : String(path)
    if !isempty(p)
        isfile(p) || throw(ArgumentError("Gaia DR4 epoch-astrometry file $(repr(p)) not found"))
        return read_gaia_epoch_votable(p, sid).iad
    end
    rel = lowercase(replace(String(release), r"[\s_-]" => ""))
    if rel in ("prerelease", "dr4rc3", "rc3")
        return read_gaia_epoch_votable(fetch_gaia_dr4_prerelease(), sid).iad
    end
    rel in ("", "dr4", "gaiadr4") || throw(ArgumentError(
        "unknown Gaia DR4 `release` $(repr(release)); use \"dr4\" (the archive, default) " *
        "or \"prerelease\" (the June 2026 pre-release file)"))
    ep = fetch_gaia_dr4_epoch(; source_id = sid, epoch_rv = false, verbose = false)
    ep.astrometry === nothing && throw(GaiaArchiveError(
        "the archive publishes no epoch astrometry for Gaia DR4 $sid"))
    return ep.astrometry.iad
end
