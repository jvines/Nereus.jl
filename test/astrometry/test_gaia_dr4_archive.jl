# Gaia DR4 epoch data fetched at run time (src/astrometry/gaia_archive.jl),
# with the archive replaced by a recorded/mocked TAP + DataLink server: the
# VOTable reader, DR3 -> DR4 resolution, DataLink product discovery, the
# content-addressed cache and offline reruns, retries and the maintenance page,
# the ESA login, the epoch-RV reader, local files (research downloader layout,
# ESA bulk ECSV/CSV) read with no network, and the `data.gaia_dr4` job block.
#
# The live archive is exercised by test_gaia_dr4_live.jl (NEREUS_LIVE_GAIA_DR4=1).

using Nereus, Test, Base64, Random
using Nereus: GaiaArchive, GaiaArchiveError, _HTTPResp
import p7zip_jll

# ---------------------------------------------------------------------------
# VOTable writers (test side)
# ---------------------------------------------------------------------------

_xesc(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")

function _vot_fields(fields)
    io = IOBuffer()
    for (n, dt, as) in fields
        print(io, "<FIELD name=\"", n, "\" ID=\"", n, "\" datatype=\"", dt, "\"",
              isempty(as) ? "" : " arraysize=\"$as\"", "/>\n")
    end
    return String(take!(io))
end

_td(x::Bool) = x ? "T" : "F"
_td(x::AbstractVector) = join((_td(v) for v in x), " ")
_td(x::AbstractFloat) = isnan(x) ? "" : repr(Float64(x))
_td(::Missing) = ""
_td(x) = _xesc(x)

function vot_tabledata(fields, rows; params = "", extra = "", info = "")
    io = IOBuffer()
    print(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
          "<VOTABLE version=\"1.4\" xmlns=\"http://www.ivoa.net/xml/VOTable/v1.3\">\n",
          "<RESOURCE type=\"results\">", info, "<TABLE>", params, _vot_fields(fields),
          "<DATA><TABLEDATA>\n")
    for r in rows
        print(io, "<TR>")
        for v in r
            print(io, "<TD>", _td(v), "</TD>")
        end
        print(io, "</TR>\n")
    end
    print(io, "</TABLEDATA></DATA></TABLE></RESOURCE>", extra, "</VOTABLE>\n")
    return String(take!(io))
end

function _bin1(io, dt, v)
    dt == "long"    && return write(io, hton(Int64(v)))
    dt == "int"     && return write(io, hton(Int32(v)))
    dt == "short"   && return write(io, hton(Int16(v)))
    dt == "unsignedByte" && return write(io, UInt8(v))
    dt == "float"   && return write(io, hton(Float32(v)))
    dt == "double"  && return write(io, hton(Float64(v)))
    dt == "boolean" && return write(io, v === missing ? UInt8('?') : (v ? UInt8('T') : UInt8('F')))
    error("no writer for $dt")
end

# BINARY2 (or BINARY) stream; a `missing` cell sets the null bit
function vot_binary(fields, rows; binary2 = true)
    io = IOBuffer()
    for r in rows
        if binary2
            mask = zeros(UInt8, cld(length(fields), 8))
            for (k, v) in enumerate(r)
                v === missing && (mask[(k - 1) ÷ 8 + 1] |= 0x80 >> ((k - 1) % 8))
            end
            write(io, mask)
        end
        for ((n, dt, as), v) in zip(fields, r)
            if dt == "char"
                s = v === missing ? "" : string(v)
                if as == "*"
                    write(io, hton(Int32(ncodeunits(s)))); write(io, s)
                else
                    w = parse(Int, as); write(io, rpad(s, w, '\0')[1:w])
                end
            elseif isempty(as)
                _bin1(io, dt, v === missing ? (dt in ("float", "double") ? NaN : 0) : v)
            else
                vv = v === missing ? [] : v
                as == "*" && write(io, hton(Int32(length(vv))))
                for x in vv
                    _bin1(io, dt, x)
                end
            end
        end
    end
    tag = binary2 ? "BINARY2" : "BINARY"
    return string("<?xml version=\"1.0\"?>\n<VOTABLE version=\"1.4\"><RESOURCE><TABLE>",
                  _vot_fields(fields), "<DATA><", tag, "><STREAM encoding=\"base64\">\n",
                  base64encode(take!(io)), "\n</STREAM></", tag, "></DATA></TABLE></RESOURCE></VOTABLE>\n")
end

function zip_bytes(files::Vector{Pair{String, String}})
    mktempdir() do dir
        for (n, s) in files
            write(joinpath(dir, n), s)
        end
        zp = joinpath(dir, "out.zip")
        run(pipeline(`$(p7zip_jll.p7zip()) a -tzip $zp $(joinpath.(dir, first.(files)))`,
                     stdout = devnull))
        return read(zp)
    end
end


gz_bytes(s) = Nereus.CodecZlib.transcode(Nereus.CodecZlib.GzipCompressor,
                                         Vector{UInt8}(codeunits(s)))

# ESA bulk-download style ECSV (or plain CSV with `ecsv = false`): arrays as
# bracketed lists in quoted fields, nulls as empty fields / `null` in arrays
const _ECSV_T = Dict("long" => "int64", "double" => "float64", "float" => "float32",
                     "boolean" => "bool", "short" => "int16", "unsignedByte" => "uint8",
                     "int" => "int32")
_csv_el(x) = x === missing ? "null" : x isa Bool ? (x ? "true" : "false") :
             x isa AbstractFloat && isnan(x) ? "null" : repr(x isa Float32 ? Float64(x) : x)
function bulk_csv(fields, rows; ecsv = true)
    io = IOBuffer()
    if ecsv
        println(io, "# %ECSV 1.0\n# ---\n# delimiter: ','\n# datatype:")
        for (n, dt, as) in fields
            if isempty(as)
                println(io, "# - {name: $n, datatype: $(_ECSV_T[dt])}")
            else
                println(io, "# - {name: $n, datatype: string, subtype: '$(_ECSV_T[dt])[$as]'}")
            end
        end
        println(io, "# schema: astropy-2.0")
    end
    println(io, join(first.(fields), ","))
    for r in rows
        println(io, join([v isa AbstractVector ? "\"[" * join(_csv_el.(v), ", ") * "]\"" :
                          v === missing ? "" : _csv_el(v) for v in r], ","))
    end
    return String(take!(io))
end

# ---------------------------------------------------------------------------
# Synthetic DR4 products
# ---------------------------------------------------------------------------

const SID = 3937211745905473024       # "DR4" id of the mock star
const SID_NORV = 4181040337841125632  # a star without epoch RVs
const SID_BRIGHT = 4318465066420528000 # advertised everything; only bright astrometry has rows
const DR3_A, DR3_AMBIG, DR3_NONE = 111, 222, 333
const NS_YR = 365.25 * 86400e9

const ASTRO_FIELDS = [("solution_id", "long", ""), ("source_id", "long", ""),
    ("transit_id", "long", ""), ("ra0", "double", ""), ("dec0", "double", ""),
    ("obs_time_tcb", "long", "10"), ("obs_time_bary_corr", "float", ""),
    ("scan_pos_angle", "double", "10"), ("parallax_factor_al", "float", ""),
    ("centroid_pos_al", "double", "10"), ("centroid_pos_error_al", "float", "10"),
    ("used_by_agis_al", "boolean", "10"), ("g_mag", "float", ""), ("g_class", "unsignedByte", "")]

# n transits of 9 used CCDs + one unused slot, abscissae from a 5-parameter star
function astro_rows(sid; n = 40, seed = 1)
    rng = MersenneTwister(seed)
    rows = Any[]
    for i in 1:n
        t0 = round(Int64, (4.6 + 5.2 * (i - 1) / n) * NS_YR)          # 2014.6 .. 2019.8
        times = Int64[t0 + (j - 1) * Int64(4_500_000_000) for j in 1:10]
        θ = 360.0 * rand(rng)
        θs = fill(θ, 10)
        pAL = sin(2π * (4.6 + 5.2 * (i - 1) / n) - deg2rad(θ))
        Δt = (t0 / NS_YR + 2010.0) - 2017.5
        w = [1.0 * sind(θ) - 2.0 * cosd(θ) + 20.0 * pAL + 30.0 * sind(θ) * Δt +
             -15.0 * cosd(θ) * Δt + 0.2 * randn(rng) for _ in 1:10]
        w[10] = NaN
        used = [true for _ in 1:10]; used[10] = false
        push!(rows, Any[1, sid, 1_000_000 + i, 198.0793, 17.5171, times, 1.0e5,
                        θs, pAL, w, fill(0.2f0, 10), used, 7.15, 3])
    end
    return rows
end

const RV_FIELDS = [("solution_id", "long", ""), ("source_id", "long", ""),
    ("transit_id", "long", ""), ("rv_validity_flag", "boolean", ""),
    ("radial_velocity", "float", ""), ("radial_velocity_error", "float", ""),
    ("obs_time_rv", "double", ""), ("obs_time_bary_corr", "long", ""),
    ("outlier_status", "short", "")]

# 16 good rows (an RV outlier among them) + an invalid flag, a NULL velocity and a
# repeated transit
function rv_rows(sid)
    rows = Any[]
    for i in 1:16
        t = 1700.0 + 60.0 * i
        push!(rows, Any[1, sid, 2_000_000 + i, true, 12.3 + 2.0 * sin(2π * t / 100.0),
                        0.8, t, 200_000_000_000, i == 5 ? 1 : 0])
    end
    push!(rows, Any[1, sid, 2_000_100, false, 99.0, 0.8, 2900.0, 0, 0])
    push!(rows, Any[1, sid, 2_000_101, true, missing, 0.8, 2910.0, 0, 0])
    push!(rows, Any[1, sid, 2_000_001, true, 12.0, 0.8, 1760.0, 200_000_000_000, 0])
    return rows
end

const DL_SERVICE = """
<RESOURCE type="meta" utype="adhoc:service" ID="epoch_svc">
<PARAM name="accessURL" datatype="char" arraysize="*" value="https://gea.esac.esa.int/data-server/data"/>
<GROUP name="inputParams">
<PARAM name="ID" datatype="char" arraysize="*" ref="ID" value=""/>
<PARAM name="RETRIEVAL_TYPE" datatype="char" arraysize="*" value=""><VALUES>
 <OPTION value="ALL"/><OPTION value="EPOCH_ASTROMETRY"/><OPTION value="EPOCH_ASTROMETRY_BRIGHT"/><OPTION value="EPOCH_PARAMETERS_RVS_SINGLE"/>
 <OPTION value="EPOCH_PARAMETERS_RVS_DOUBLE"/><OPTION value="EPOCH_SPECTRUM_RVS"/><OPTION value="EPOCH_PHOTOMETRY"/>
</VALUES></PARAM>
<PARAM name="DATA_STRUCTURE" datatype="char" arraysize="*" value=""><VALUES>
 <OPTION value="DATAMODEL_STANDARD"/><OPTION value="DATAMODEL_GAIA"/></VALUES></PARAM>
<PARAM name="FORMAT" datatype="char" arraysize="*" value=""><VALUES>
 <OPTION value="csv"/><OPTION value="votable"/><OPTION value="fits"/></VALUES></PARAM>
<PARAM name="RELEASE" datatype="char" arraysize="*" value=""><VALUES>
 <OPTION value="Gaia DR3"/><OPTION value="Gaia DR4"/></VALUES></PARAM>
</GROUP></RESOURCE>
"""
const DL_FIELDS = [("ID", "char", "*"), ("access_url", "char", "*"), ("service_def", "char", "*"),
                   ("error_message", "char", "*"), ("semantics", "char", "*"),
                   ("description", "char", "*"), ("content_type", "char", "*")]

dl_service_doc(sid) = vot_tabledata(DL_FIELDS,
    [Any["Gaia DR4 $sid", "", "epoch_svc", "", "#auxiliary", "Epoch data products",
         "application/x-votable+xml"],
     Any["Gaia DR4 $sid", "", "", "No epoch photometry for this source", "#auxiliary",
         "epoch photometry", ""]]; extra = DL_SERVICE)

# the star without RVs advertises its astrometry through a plain access_url
dl_access_doc(sid) = vot_tabledata(DL_FIELDS,
    [Any["Gaia DR4 $sid",
         "https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY_BRIGHT&ID=Gaia+DR4+$sid&RELEASE=Gaia+DR4&FORMAT=votable",
         "", "", "#auxiliary", "Bright-star epoch astrometry", "application/x-votable+xml"]])

const COLS_DOC = vot_tabledata([("column_name", "char", "*")],
                               [["source_id"], ["dr3_source_id"], ["angular_distance"]])

function xmatch_doc(ids)
    rows = Any[]
    for i in ids
        i == DR3_A && push!(rows, Any[DR3_A, SID])
        i == DR3_AMBIG && append!(rows, [Any[DR3_AMBIG, 901], Any[DR3_AMBIG, 902]])
        i in (444, 555, 666) && push!(rows, Any[i, 10 * i])
    end
    return vot_tabledata([("dr3_source_id", "long", ""), ("source_id", "long", "")], rows)
end

# ---------------------------------------------------------------------------
# Mock archive
# ---------------------------------------------------------------------------

mutable struct MockArchive
    calls::Vector{Tuple{String, String, Vector{Pair{String, String}}, String}}
    fail_first_data::Int
    html::Bool
    astro::Vector{UInt8}
    rvzip::Vector{UInt8}
end

function MockArchive(; fail_first_data = 0, html = false)
    astro = Vector{UInt8}(codeunits(vot_tabledata(ASTRO_FIELDS, astro_rows(SID))))
    rvzip = zip_bytes(["rvs_epoch_parameters_single.xml" => vot_binary(RV_FIELDS, rv_rows(SID))])
    return MockArchive(Tuple{String, String, Vector{Pair{String, String}}, String}[],
                       fail_first_data, html, astro, rvzip)
end

ok(body; ct = "application/x-votable+xml", extra = Pair{String, String}[]) =
    _HTTPResp(200, vcat(["Content-Type" => ct], extra),
              body isa String ? Vector{UInt8}(codeunits(body)) : body)

function (m::MockArchive)(method, url, headers, body)
    b = body === nothing ? "" : String(copy(body))
    push!(m.calls, (method, url, headers, b))
    m.html && return ok("<!DOCTYPE html><html><body>Gaia archive maintenance</body></html>";
                        ct = "text/html")
    q = Dict(Nereus._url_query(url))
    f = Dict(Nereus._url_query("?" * b))
    if endswith(url, "/login")
        f["password"] == "s3cret" || return _HTTPResp(401, Pair{String, String}[], UInt8[])
        path = occursin("tap-server", url) ? "/tap-server" : "/data-server"
        return ok("OK"; ct = "text/plain",
                  extra = ["Set-Cookie" => "JSESSIONID=$(path[2:4])123; Path=$path; Secure"])
    elseif occursin("/tap/sync", url)
        adql = f["QUERY"]
        occursin("tap_schema.columns", adql) && return ok(COLS_DOC)
        if occursin("dr3_neighbourhood", adql)
            ids = parse.(Int, split(match(r"IN \(([^)]*)\)", adql)[1], ", "))
            return ok(xmatch_doc(ids))
        end
        return _HTTPResp(400, ["Content-Type" => "application/x-votable+xml"], Vector{UInt8}(codeunits(
            vot_tabledata([("x", "int", "")], [];
                          info = "<INFO name=\"QUERY_STATUS\" value=\"ERROR\">Unknown table</INFO>"))))
    elseif occursin("datalink/links", url)
        error("the fetch must not use the DataLink links service")
        id = q["ID"]
        id == "Gaia DR4 $SID" && return ok(dl_service_doc(SID))
        id == "Gaia DR4 $SID_NORV" && return ok(dl_access_doc(SID_NORV))
        id == "Gaia DR4 $SID_BRIGHT" && return ok(dl_service_doc(SID_BRIGHT))
        return ok(vot_tabledata(DL_FIELDS, []))
    elseif occursin("data-server/data", url)
        if m.fail_first_data > 0
            m.fail_first_data -= 1
            return _HTTPResp(503, ["Retry-After" => "7"], UInt8[])
        end
        # the direct request of the released archive's DataLink `#this` rows
        @assert q["LINKING_PARAMETER"] == "SOURCE_ID" && startswith(q["ID"], "Gaia DR4 ")
        rt = q["RETRIEVAL_TYPE"]
        if q["ID"] == "Gaia DR4 $SID_BRIGHT"
            rt == "EPOCH_ASTROMETRY" && return ok(vot_tabledata(ASTRO_FIELDS, []))
            rt == "EPOCH_ASTROMETRY_BRIGHT" &&
                return ok(vot_tabledata(ASTRO_FIELDS, astro_rows(SID_BRIGHT; n = 7, seed = 3)))
            return _HTTPResp(404, ["Content-Type" => "application/x-votable+xml"], Vector{UInt8}(codeunits(
                vot_tabledata([("x", "int", "")], [];
                    info = "<INFO name=\"QUERY_STATUS\" value=\"ERROR\">No data found</INFO>"))))
        end
        if rt == "EPOCH_ASTROMETRY"
            return ok(m.astro)
        elseif rt == "EPOCH_ASTROMETRY_BRIGHT"
            return ok(vot_tabledata(ASTRO_FIELDS, astro_rows(SID_NORV; n = 12, seed = 2)))
        elseif rt == "EPOCH_PARAMETERS_RVS_SINGLE"
            return ok(m.rvzip; ct = "application/zip")
        end
    end
    return _HTTPResp(404, Pair{String, String}[], UInt8[])
end

mock_archive(m; kw...) = GaiaArchive(; transport = m, sleep = s -> push!(SLEPT, s), kw...)
const SLEPT = Float64[]
broken(args...) = error("the network must not be touched here")

# ---------------------------------------------------------------------------

@testset "Gaia DR4 runtime fetch (mocked archive)" begin

    @testset "VOTable reader" begin
        fields = [("a", "long", ""), ("b", "double", ""), ("c", "float", "*"),
                  ("d", "boolean", "3"), ("e", "char", "*"), ("f", "short", "2")]
        rows = [Any[1, 1.5, Float32[1, 2, 3], [true, false, true], "x y", Int16[4, 5]],
                Any[2, missing, Float32[], [false, false, true], "", Int16[6, 7]],
                Any[missing, -2.5, Float32[9], [true, true, true], "z", Int16[8, 9]]]
        for doc in (vot_binary(fields, rows), vot_binary(fields, rows; binary2 = false),
                    vot_tabledata(fields, rows))
            tabs, _ = Nereus.read_votable(doc)
            t = only(tabs)
            @test t.nrows == 3
            @test Nereus._vocol(t, "A")[1:2] == [1, 2]        # case-insensitive names
            b = Nereus._vocol(t, "b")
            @test b[1] == 1.5 && b[3] == -2.5
            @test Nereus._vocol(t, "c")[1] == Float32[1, 2, 3]
            @test Nereus._vocol(t, "d")[2] == [false, false, true]
            @test Nereus._vocol(t, "e")[1] == "x y"
            @test Nereus._vocol(t, "f")[3] == Int16[8, 9]
        end
        # the BINARY2 null bit: NaN for a float, missing for an integer
        t = only(first(Nereus.read_votable(vot_binary(fields, rows))))
        @test isnan(Nereus._vocol(t, "b")[2]) && Nereus._vocol(t, "a")[3] === missing
        # TAP error status and non-VOTables
        err = vot_tabledata([("x", "int", "")], [];
            info = "<INFO name=\"QUERY_STATUS\" value=\"ERROR\">bad &amp; wrong</INFO>")
        @test Nereus._vo_query_status(last(Nereus.read_votable(err))) == ("ERROR", "bad & wrong")
        @test_throws ArgumentError Nereus.read_votable("<html><body>maintenance</body></html>")
    end

    @testset "epoch astrometry: DR4 [10]-array layout, any serialisation" begin
        rows = astro_rows(SID)
        a1 = read_gaia_epoch_votable(Vector{UInt8}(codeunits(vot_tabledata(ASTRO_FIELDS, rows))), SID)
        # the pre-release layout: variable-length arrays, BINARY2
        varf = [(n, dt, as == "10" ? "*" : as) for (n, dt, as) in ASTRO_FIELDS]
        a2 = read_gaia_epoch_votable(Vector{UInt8}(codeunits(vot_binary(varf, rows))), SID)
        @test length(a1.iad.t) == 40 * 9                  # unused 10th slot dropped
        for f in (:t, :abscissa, :abscissa_err, :psi, :parallax_factor, :pm_factor)
            @test getfield(a1.iad, f) == getfield(a2.iad, f)
        end
        tns = Float64(rows[1][6][1]) + 1.0e5
        @test a1.iad.t[1] ≈ 55197.0 + tns / 86400e9
        @test a1.iad.pm_factor[1] ≈ 2010.0 + tns / NS_YR - 2017.5
        @test a1.g_mag ≈ 7.15
        # one row per CCD (same transit_id, other times) is not taken for duplication
        flat = Any[]
        for r in rows[1:3], j in 1:9
            push!(flat, Any[r[1], r[2], r[3], r[4], r[5], r[6][j], r[7], r[8][j], r[9],
                            r[10][j], r[11][j], r[12][j], r[13], r[14]])
        end
        sf = [(n, dt, as == "10" ? "" : as) for (n, dt, as) in ASTRO_FIELDS]
        a3 = read_gaia_epoch_votable(Vector{UInt8}(codeunits(vot_tabledata(sf, flat))), SID)
        @test a3.iad.abscissa == a1.iad.abscissa[1:27]
    end

    @testset "epoch RVs" begin
        doc = Vector{UInt8}(codeunits(vot_binary(RV_FIELDS, rv_rows(SID))))
        r = read_gaia_epoch_rv(doc, SID)
        @test length(r.bjd) == 16 && r.n_rows == 19 && r.n_invalid == 2
        @test r.rv_err == fill(1000 * Float64(0.8f0), 16)  # km/s -> m/s
        @test r.rv[1] ≈ 1000 * Float64(Float32(12.3 + 2.0 * sin(2π * 1760.0 / 100.0)))
        jd_tcb = 2455197.5 + 1760.0          # obs_time_rv is already barycentric
        @test r.bjd[1] ≈ jd_tcb - 1.550519768e-8 * (jd_tcb - 2443144.5003725) - 6.55e-5 / 86400 atol = 1e-9
        @test 2.0e-4 < jd_tcb - r.bjd[1] < 2.6e-4            # TCB - TDB ~ 20 s
        @test issorted(r.bjd)
        r2 = read_gaia_epoch_rv(doc, SID; drop_rv_outliers = true)
        @test length(r2.bjd) == 15 && r2.n_outliers == 1
        @test isempty(read_gaia_epoch_rv(doc, 42).bjd)
    end

    @testset "DR3 -> DR4 through the neighbourhood table" begin
        m = MockArchive()
        a = mock_archive(m; batch_size = 2)
        @test resolve_gaia_dr4_source_id(DR3_A; archive = a) == SID
        @test a.xmatch == ("gaiadr4.dr3_neighbourhood", "dr3_source_id", "source_id")
        e = try resolve_gaia_dr4_source_id(DR3_AMBIG; archive = a); "" catch err; sprint(showerror, err) end
        @test occursin("901", e) && occursin("902", e) && occursin("proximity", e)
        e = try resolve_gaia_dr4_source_id(DR3_NONE; archive = a); "" catch err; sprint(showerror, err) end
        @test occursin("no counterpart", e)
        empty!(m.calls)
        d = resolve_gaia_dr4_source_ids([444, "Gaia DR3 555", 666]; archive = a)
        @test d == Dict(444 => [4440], 555 => [5550], 666 => [6660])
        @test length(m.calls) == 2                            # batches of 2, schema cached
    end

    @testset "DataLink discovery" begin
        prods, errs = discover_gaia_dr4_products(dl_service_doc(SID), SID)
        kinds = [p.kind for p in prods]
        @test Set(kinds) == Set(["EPOCH_ASTROMETRY", "EPOCH_ASTROMETRY_BRIGHT", "EPOCH_PARAMETERS_RVS_SINGLE",
                                 "EPOCH_PARAMETERS_RVS_DOUBLE", "EPOCH_SPECTRUM_RVS",
                                 "EPOCH_PHOTOMETRY"])
        p = prods[findfirst(==("EPOCH_ASTROMETRY"), kinds)]
        @test Dict(p.params) == Dict("ID" => "Gaia DR4 $SID", "RETRIEVAL_TYPE" => "EPOCH_ASTROMETRY",
                                     "DATA_STRUCTURE" => "DATAMODEL_GAIA", "FORMAT" => "votable",
                                     "RELEASE" => "Gaia DR4")
        @test length(errs) == 1 && occursin("No epoch photometry", errs[1])
        purposes = Dict(k => Nereus._gaia_purpose(k) for k in kinds)
        @test purposes["EPOCH_ASTROMETRY"] == (:epoch_astrometry, 1)
        @test purposes["EPOCH_ASTROMETRY_BRIGHT"] == (:epoch_astrometry, 2)
        @test purposes["EPOCH_PARAMETERS_RVS_SINGLE"] == (:epoch_rv, 1)
        @test all(purposes[k][1] === nothing for k in ("EPOCH_PARAMETERS_RVS_DOUBLE",
                                                       "EPOCH_SPECTRUM_RVS", "EPOCH_PHOTOMETRY"))
        @test Nereus._gaia_purpose("rvs_epoch_parameters_single") == (:epoch_rv, 1)
        @test Nereus._gaia_purpose("bright_source_epoch_astrometry")[1] === :epoch_astrometry
        # a structure override must be one the archive offers
        @test_throws GaiaArchiveError discover_gaia_dr4_products(dl_service_doc(SID), SID;
                                                                  data_structure = "NOPE")
        # access_url form; a row for another release is refused
        prods, _ = discover_gaia_dr4_products(dl_access_doc(SID_NORV), SID_NORV)
        @test only(prods).kind == "EPOCH_ASTROMETRY_BRIGHT"
        @test Nereus._gaia_purpose(only(prods).kind) == (:epoch_astrometry, 2)
        @test_throws GaiaArchiveError discover_gaia_dr4_products(
            replace(dl_access_doc(SID_NORV), "Gaia+DR4" => "Gaia+DR3"), SID_NORV)
        # rows for another source are ignored
        @test isempty(first(discover_gaia_dr4_products(dl_service_doc(SID), 12345)))
    end

    @testset "fetch, cache, offline rerun" begin
        mktempdir() do dir
            empty!(SLEPT)
            m = MockArchive(; fail_first_data = 1)
            ep = fetch_gaia_dr4_epoch(; dr3_source_id = DR3_A, cache_dir = dir,
                                      archive = mock_archive(m), verbose = false)
            @test ep.source_id == SID && ep.dr3_source_id == DR3_A
            @test length(ep.astrometry.iad.t) == 360 && length(ep.rv.bjd) == 16
            @test SLEPT == [7.0]                              # Retry-After honoured
            @test ep.provenance["products"]["epoch_rv"]["kind"] == "EPOCH_PARAMETERS_RVS_SINGLE"
            sha = ep.provenance["products"]["epoch_astrometry"]["sha256"]
            @test isfile(joinpath(dir, "objects", sha[1:2], sha))
            @test read(joinpath(dir, "objects", sha[1:2], sha)) == m.astro
            # rerun: the cache answers, nothing is requested
            ep2 = fetch_gaia_dr4_epoch(; dr3_source_id = DR3_A, cache_dir = dir,
                                       archive = GaiaArchive(; transport = broken), verbose = false)
            @test ep2.astrometry.iad.abscissa == ep.astrometry.iad.abscissa
            @test ep2.rv.rv == ep.rv.rv
            ep3 = fetch_gaia_dr4_epoch(; source_id = "Gaia DR4 $SID", cache_dir = dir,
                                       offline = true, verbose = false)
            @test ep3.rv.bjd == ep.rv.bjd
            # a corrupted object is fetched again
            write(joinpath(dir, "objects", sha[1:2], sha), "garbage")
            m2 = MockArchive()
            ep4 = (@test_logs (:warn, r"SHA-256") match_mode = :any fetch_gaia_dr4_epoch(;
                source_id = SID, cache_dir = dir, archive = mock_archive(m2), verbose = false))
            @test ep4.astrometry.iad.abscissa == ep.astrometry.iad.abscissa
            @test any(c -> occursin("EPOCH_ASTROMETRY", c[2]), m2.calls)
            @test !any(c -> occursin("RVS_SINGLE", c[2]), m2.calls)
            # refresh refetches everything
            m3 = MockArchive()
            fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = dir, refresh = true,
                                 archive = mock_archive(m3), verbose = false)
            @test count(c -> occursin("data-server/data?", c[2]), m3.calls) == 2
            # offline without a cache record
            e = try fetch_gaia_dr4_epoch(; source_id = 77, cache_dir = dir, offline = true,
                                         verbose = false); "" catch err; sprint(showerror, err) end
            @test occursin("offline", e)
            # a star without epoch RVs: recorded as absent, known offline
            ep5 = fetch_gaia_dr4_epoch(; source_id = SID_NORV, cache_dir = dir,
                                       archive = mock_archive(MockArchive()), verbose = false)
            @test ep5.rv === nothing && length(ep5.astrometry.iad.t) == 12 * 9
            @test ep5.provenance["products"]["epoch_rv"] === nothing
            ep6 = fetch_gaia_dr4_epoch(; source_id = SID_NORV, cache_dir = dir, offline = true,
                                       verbose = false)
            @test ep6.rv === nothing && ep6.astrometry.iad.t == ep5.astrometry.iad.t
            # every product type advertised: an empty main astrometry falls back to the
            # bright-star product, a 404 epoch-RV product counts as not published
            ep7 = fetch_gaia_dr4_epoch(; source_id = SID_BRIGHT, cache_dir = dir,
                                       archive = mock_archive(MockArchive()), verbose = false)
            @test length(ep7.astrometry.iad.t) == 7 * 9 && ep7.rv === nothing
            @test ep7.provenance["products"]["epoch_astrometry"]["kind"] == "EPOCH_ASTROMETRY_BRIGHT"
            rec = Nereus._gaia_ref_read(dir, "dr4", SID_BRIGHT)
            @test occursin("no rows", only(rec["notes_epoch_astrometry"]))
            @test occursin("No data found", only(rec["notes_epoch_rv"]))
            @test_throws ArgumentError fetch_gaia_dr4_epoch(; source_id = SID, dr3_source_id = 1,
                                                             cache_dir = dir)
        end
    end

    @testset "archive errors" begin
        mktempdir() do dir
            # the maintenance page (HTTP 200, HTML) fails at once, no retries
            m = MockArchive(; html = true)
            e = try fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = dir,
                                         archive = mock_archive(m), verbose = false); ""
                catch err; sprint(showerror, err) end
            @test occursin("maintenance", e) && length(m.calls) == 1
            # 5xx exhausts the retries with backoff
            empty!(SLEPT)
            a = GaiaArchive(; transport = (args...) -> _HTTPResp(502, Pair{String, String}[], UInt8[]),
                            sleep = s -> push!(SLEPT, s), retries = 3, max_backoff = 5)
            @test_throws GaiaArchiveError Nereus._gaia_request(a, "GET", "https://x/y")
            @test SLEPT == [2.0, 4.0, 5.0]
            # a transport failure is retried too, then reported
            a = GaiaArchive(; transport = broken, sleep = s -> nothing, retries = 1)
            e = try Nereus._gaia_request(a, "GET", "https://x/y"); "" catch err; sprint(showerror, err) end
            @test occursin("2 attempts", e) && a.n_requests == 2
            # an ADQL error carries the archive's message and is not retried
            m = MockArchive()
            e = try Nereus._gaia_tap(mock_archive(m), "SELECT * FROM nowhere"); ""
                catch err; sprint(showerror, err) end
            @test occursin("Unknown table", e) && length(m.calls) == 1
        end
    end

    @testset "ESA login" begin
        mktempdir() do dir
            withenv("GAIA_USER" => "jv", "GAIA_PASSWORD" => "s3cret") do
                m = MockArchive()
                a = mock_archive(m)
                ep = fetch_gaia_dr4_epoch(; dr3_source_id = DR3_A, cache_dir = dir,
                                          archive = a, verbose = false)
                @test a.authenticated && Nereus._gaia_batch(a) == 250
                logins = filter(c -> endswith(c[2], "/login"), m.calls)
                @test length(logins) == 2
                cookie(c) = (i = findfirst(kv -> first(kv) == "Cookie", c[3]); i === nothing ? "" : last(c[3][i]))
                tap = filter(c -> occursin("/tap/sync", c[2]), m.calls)
                data = filter(c -> occursin("data-server/data?", c[2]), m.calls)
                @test all(c -> cookie(c) == "JSESSIONID=tap123", tap)
                @test all(c -> cookie(c) == "JSESSIONID=dat123", data)
                # the password reaches the login form and nothing else
                @test count(c -> occursin("s3cret", c[4]) || occursin("s3cret", c[2]), m.calls) == 2
                for (root, _, files) in walkdir(dir), f in files
                    @test !occursin("s3cret", read(joinpath(root, f), String))
                end
            end
            withenv("GAIA_USER" => "jv", "GAIA_PASSWORD" => "wrong") do
                e = try Nereus._gaia_login!(mock_archive(MockArchive())); ""
                    catch err; sprint(showerror, err) end
                @test occursin("login", e) && occursin("401", e) && !occursin("wrong", e)
            end
            withenv("GAIA_USER" => "jv", "GAIA_PASSWORD" => nothing) do
                @test_throws GaiaArchiveError Nereus._gaia_login!(mock_archive(MockArchive()))
            end
            withenv("GAIA_USER" => "jv", "GAIA_PASSWORD" => "s3cret") do
                a = GaiaArchive(; transport = broken, tap_url = "https://mirror.example/tap")
                @test_throws GaiaArchiveError Nereus._gaia_login!(a)
            end
            withenv("GAIA_USER" => nothing, "GAIA_PASSWORD" => nothing) do
                a = mock_archive(MockArchive())
                @test !Nereus._gaia_login!(a) && Nereus._gaia_batch(a) == 50
            end
        end
    end

    @testset "local files only, no network" begin
        ref_a = Nereus.read_gaia_epoch_votable(Vector{UInt8}(codeunits(vot_binary(ASTRO_FIELDS, astro_rows(SID)))), SID).iad
        ref_r = Nereus.read_gaia_epoch_rv(Vector{UInt8}(codeunits(vot_binary(RV_FIELDS, rv_rows(SID)))), SID)
        nonet = GaiaArchive(; transport = broken)
        mktempdir() do top
            cache = mkpath(joinpath(top, "cache"))           # stays empty
            # 1. the research downloader's layout: <out>/<run>/<dr4 id>/<PRODUCT>_<key16>.<ext>
            nas = joinpath(top, "gaia_dr4")
            sdir = mkpath(joinpath(nas, "union", string(SID)))
            mkpath(joinpath(nas, "express_ppps", "123"))
            write(joinpath(sdir, "datalink.xml"), DL_SERVICE)
            write(joinpath(sdir, "EPOCH_ASTROMETRY_0123456789abcdef.xml"),
                  vot_binary(ASTRO_FIELDS, astro_rows(SID)))
            write(joinpath(sdir, "EPOCH_PARAMETERS_RVS_SINGLE_fedcba9876543210.zip"),
                  zip_bytes(["rvs_epoch_parameters_single.xml" => vot_binary(RV_FIELDS, rv_rows(SID))]))
            write(joinpath(sdir, "EPOCH_SPECTRUM_RVS_00000000000000aa.xml"), "<not read/>")
            ep = fetch_gaia_dr4_epoch(; source_id = SID, local_dirs = [nas], cache_dir = cache,
                                      archive = nonet, offline = false, verbose = false)
            @test ep.astrometry.iad.abscissa == ref_a.abscissa
            @test ep.astrometry.iad.t == ref_a.t
            @test ep.rv.bjd == ref_r.bjd && ep.rv.rv == ref_r.rv
            @test endswith(ep.provenance["products"]["epoch_astrometry"]["local_file"],
                           "EPOCH_ASTROMETRY_0123456789abcdef.xml")
            @test isempty(readdir(cache))                     # local products are not copied
            # the per-source folder given directly, and the run folder
            ep_s = fetch_gaia_dr4_epoch(; source_id = SID, local_dirs = sdir, cache_dir = cache,
                                        archive = nonet, verbose = false)
            @test ep_s.rv.rv == ref_r.rv
            # DR3 id through the downloader's manifest (in the run folder's parent or named)
            man = joinpath(top, "manifest_mappings.csv")
            write(man, "source_id_dr3,source_id_dr4,source_id_release,release,status\n" *
                       "$DR3_A,$SID,$SID,Gaia DR4,mapped\n$DR3_NONE,,$DR3_NONE,Gaia DR3,identity_dr3_only\n")
            ep_m = fetch_gaia_dr4_epoch(; dr3_source_id = DR3_A, local_dirs = [nas],
                                        manifest = man, cache_dir = cache, archive = nonet,
                                        verbose = false)
            @test ep_m.source_id == SID && ep_m.dr3_source_id == DR3_A
            cp(man, joinpath(nas, "manifest.csv"))
            @test fetch_gaia_dr4_epoch(; dr3_source_id = DR3_A, local_dirs = joinpath(nas, "union"),
                                       cache_dir = cache, archive = nonet,
                                       verbose = false).source_id == SID
            # not mapped locally, not cached: an error, still no network
            e = try fetch_gaia_dr4_epoch(; dr3_source_id = DR3_NONE, local_dirs = [nas],
                                         cache_dir = cache, archive = nonet, verbose = false); ""
                catch err; sprint(showerror, err) end
            @test occursin("archive is not contacted", e)
            # a source without local RVs: absent, not fetched
            ep_n = fetch_gaia_dr4_epoch(; source_id = SID_NORV, local_dirs = [nas],
                                        cache_dir = cache, archive = nonet, verbose = false)
            @test ep_n.astrometry === nothing && ep_n.rv === nothing

            # 2. ESA bulk files (ECSV / CSV, gzipped), named by HEALPix level-8 range
            bulk = mkpath(joinpath(top, "bulk"))
            h = Nereus._gaia_hpx8(SID)
            write(joinpath(bulk, "EpochAstrometry_$(lpad(h - 2, 6, '0'))-$(lpad(h + 2, 6, '0')).csv.gz"),
                  gz_bytes(bulk_csv(ASTRO_FIELDS, vcat(astro_rows(SID_NORV; n = 3), astro_rows(SID)))))
            write(joinpath(bulk, "EpochAstrometry_$(lpad(h + 3, 6, '0'))-$(lpad(h + 9, 6, '0')).csv.gz"),
                  "out of range: never opened")
            write(joinpath(bulk, "RvsEpochParametersSingle_$(lpad(h, 6, '0'))-$(lpad(h, 6, '0')).csv"),
                  bulk_csv(RV_FIELDS, rv_rows(SID); ecsv = false))
            ep_b = fetch_gaia_dr4_epoch(; source_id = SID, local_dirs = [bulk], cache_dir = cache,
                                        archive = nonet, verbose = false)
            @test ep_b.astrometry.iad.abscissa == ref_a.abscissa
            @test ep_b.astrometry.iad.t ≈ ref_a.t
            @test ep_b.astrometry.iad.abscissa_err ≈ ref_a.abscissa_err rtol = 1e-6
            @test ep_b.rv.bjd == ref_r.bjd
            @test ep_b.rv.rv ≈ ref_r.rv rtol = 1e-6         # the VOTable field is float32
            @test ep_b.rv.rv_err ≈ ref_r.rv_err rtol = 1e-6
            @test ep_b.rv.n_invalid == ref_r.n_invalid

            # 3. explicit product paths (any file name), ECSV RVs gzipped
            ap = joinpath(top, "my_astrometry.vot")
            write(ap, vot_tabledata(ASTRO_FIELDS, astro_rows(SID)))
            rp = joinpath(top, "my_rvs.ecsv.gz")
            write(rp, gz_bytes(bulk_csv(RV_FIELDS, rv_rows(SID))))
            ep_p = fetch_gaia_dr4_epoch(; source_id = SID, epoch_astrometry_path = ap,
                                        epoch_rv_path = rp, cache_dir = cache, archive = nonet,
                                        verbose = false)
            @test ep_p.astrometry.iad.abscissa == ref_a.abscissa
            @test ep_p.rv.rv ≈ ref_r.rv rtol = 1e-6
            @test ep_p.provenance["products"]["epoch_rv"]["local_file"] == abspath(rp)
            # a given file without rows of the source is an error, not a fallback
            @test_throws ArgumentError fetch_gaia_dr4_epoch(; source_id = SID_NORV,
                epoch_rv_path = rp, epoch_astrometry = false, cache_dir = cache,
                archive = nonet, verbose = false)
            @test_throws ArgumentError fetch_gaia_dr4_epoch(; source_id = SID,
                epoch_rv_path = joinpath(top, "nope.csv"), cache_dir = cache, verbose = false)

            # 4. local -> cache -> network: local astrometry, RVs from the cache
            fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = cache, epoch_astrometry = false,
                                 archive = mock_archive(MockArchive()), verbose = false)
            ep_c = fetch_gaia_dr4_epoch(; source_id = SID, epoch_astrometry_path = ap,
                                        cache_dir = cache, archive = nonet, verbose = false)
            @test ep_c.rv.rv == ref_r.rv && haskey(ep_c.provenance["products"]["epoch_rv"], "url")
            @test haskey(ep_c.provenance["products"]["epoch_astrometry"], "local_file")
            # NEREUS_GAIA_DR4_DIR: searched first, then cache and archive as usual
            m = MockArchive()
            ep_e = withenv("NEREUS_GAIA_DR4_DIR" => bulk) do
                fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = mkpath(joinpath(top, "c2")),
                                     archive = mock_archive(m), verbose = false)
            end
            @test haskey(ep_e.provenance["products"]["epoch_astrometry"], "local_file")
            @test isempty(m.calls)

            # 5. the job block
            data, irv, _, _, iiad, _, prov = Nereus._build_data(Dict("gaia_dr4" =>
                Dict("source_id" => SID, "local_dir" => [nas], "cache_dir" => joinpath(top, "c3"))))
            @test irv == ["GAIA_RVS"] && iiad == ["GaiaDR4_$SID"]
            @test Nereus.n_iad(data.iad) == length(ref_a.t)
            @test haskey(prov["products"]["epoch_rv"], "local_file")
            data, irv, _, _, iiad, _, _ = Nereus._build_data(Dict("gaia_dr4" =>
                Dict("source_id" => SID, "epoch_rv_path" => rp, "epoch_astrometry" => false,
                     "cache_dir" => joinpath(top, "c3"))))
            @test irv == ["GAIA_RVS"] && isempty(iiad)
            errs = Nereus._validate_gaia_dr4!(String[], Dict("source_id" => SID,
                "local_dir" => [joinpath(top, "missing")], "epoch_rv_path" => 3,
                "epoch_astrometry_path" => ap, "epoch_astrometry" => false))
            @test length(errs) == 3
        end
    end

    @testset "data.gaia_dr4 job block" begin
        mktempdir() do dir
            fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = dir,
                                 archive = mock_archive(MockArchive()), verbose = false)
            fetch_gaia_dr4_epoch(; source_id = SID_NORV, cache_dir = dir,
                                 archive = mock_archive(MockArchive()), verbose = false)
            blk(; kw...) = Dict{String, Any}("source_id" => SID, "cache_dir" => dir,
                                             "offline" => true, (String(k) => v for (k, v) in kw)...)
            rvb = Dict("values" => Dict("bjd" => [2458000.0, 2458010.0, 2458020.0],
                                        "rv" => [1.0, 2.0, 3.0], "rv_err" => [1.0, 1.0, 1.0],
                                        "instrument" => ["HARPS", "HARPS", "HARPS"],
                                        "bis" => [0.1, 0.2, 0.3]))
            data, irv, ipm, ias, iiad, outl, prov =
                Nereus._build_data(Dict("rv" => rvb, "gaia_dr4" => blk()))
            @test irv == ["GAIA_RVS", "HARPS"]
            @test length(data.t_rv) == 19 && count(==(1), data.rv_inst) == 16
            @test iiad == fill("GaiaDR4_$SID", 1)
            @test Nereus.n_iad(data.iad) == 360
            @test prov["source_id"] == SID && prov["n_rv"] == 16
            # the RVs alone, under another name; no astrometry jitter
            data, irv, _, _, iiad, _, _ = Nereus._build_data(Dict("gaia_dr4" =>
                blk(rv_instrument = "RVS", jitter = false, epoch_astrometry = true)))
            @test irv == ["RVS"] && isempty(iiad) && Nereus.n_iad(data.iad) == 360
            # double counting is refused
            rvg = deepcopy(rvb); rvg["values"]["instrument"] = fill("GAIA_RVS", 3)
            @test_throws ArgumentError Nereus._build_data(Dict("rv" => rvg, "gaia_dr4" => blk()))
            @test_throws ArgumentError Nereus._build_data(Dict("gaia_dr4" => blk(),
                "iad" => Dict("instrument" => "GaiaDR4_$SID", "values" => Dict(
                    "t" => [1.0], "abscissa" => [0.0], "abscissa_err" => [1.0], "psi" => [0.0],
                    "parallax_factor" => [0.0], "pm_factor" => [0.0]))))
            # no RVs published: an error when asked for by name, a warning by default
            nb = blk(source_id = SID_NORV)
            @test_throws ErrorException Nereus._build_data(Dict("gaia_dr4" => merge(nb,
                Dict("epoch_rv" => true))))
            data, irv, _, _, iiad, _, _ = (@test_logs (:warn, r"no usable epoch radial") match_mode = :any Nereus._build_data(Dict("gaia_dr4" => nb)))
            @test isempty(irv) && iiad == ["GaiaDR4_$SID_NORV"]
            # validation
            errs(b) = Nereus._validate_gaia_dr4!(String[], b)
            @test isempty(errs(blk()))
            @test any(occursin("exactly one", e) for e in errs(blk(dr3_source_id = 5)))
            @test any(occursin("not a known key", e) for e in errs(blk(epoch_rvs = true)))
            @test any(occursin("true or false", e) for e in errs(blk(epoch_rv = "yes")))
            @test any(occursin("neither", e) for e in errs(blk(epoch_rv = false, epoch_astrometry = false)))
            @test any(occursin("DR4 source_id", e) for e in errs(blk(source_id = "Gaia DR3 5")))
        end
    end

    @testset "iad references with a DR4 source_id" begin
        mktempdir() do dir
            withenv("NEREUS_DATA_CACHE" => dir, "NEREUS_OFFLINE" => "1",
                    "NEREUS_GAIA_DR4_XML" => nothing) do
                fetch_gaia_dr4_epoch(; source_id = SID, offline = false,
                                     cache_dir = Nereus.nereus_cache_dir("GaiaDR4/archive"),
                                     archive = mock_archive(MockArchive()), verbose = false)
                # job `data.iad` and fit_* `catalogue = gaia_dr4`: the archive, from the cache
                a = Nereus._parse_iad_block(Dict("source_id" => SID))
                b = Nereus._load_iad_spec(Dict("catalogue" => "gaia_dr4", "source_id" => SID))
                @test Nereus.n_iad(a) == 360 && a.abscissa == b.abscissa
                # a local file still short-circuits; a missing one is an error
                p = joinpath(dir, "local.xml")
                write(p, vot_tabledata(ASTRO_FIELDS, astro_rows(SID; n = 5)))
                @test Nereus.n_iad(Nereus._parse_iad_block(Dict("source_id" => SID, "path" => p))) == 45
                @test_throws ArgumentError Nereus._parse_iad_block(Dict("source_id" => SID,
                                                                       "path" => p * "x"))
                @test_throws ArgumentError Nereus._load_iad_spec(Dict("catalogue" => "gaia_dr4",
                    "source_id" => SID, "release" => "dr5"))
                @test_throws GaiaArchiveError Nereus._parse_iad_block(Dict("source_id" => 99))
            end
        end
    end

    @testset "run_job end to end" begin
        mktempdir() do dir
            fetch_gaia_dr4_epoch(; source_id = SID, cache_dir = dir,
                                 archive = mock_archive(MockArchive()), verbose = false)
            u(lo, hi) = Dict("type" => "UniformPrior", "args" => [lo, hi])
            out = mktempdir()
            cfg = Dict{String, Any}("seed" => 1, "output_dir" => out,
                "star" => Dict("M_s" => 1.0, "R_s" => 1.0),
                "priors" => Dict("P_k1" => u(90.0, 110.0)),
                "model" => Dict("max_kplanet" => 1, "planet_modes" => ["RV_ONLY"]),
                "data" => Dict("gaia_dr4" => Dict("source_id" => SID, "cache_dir" => dir,
                                                  "offline" => true, "epoch_astrometry" => false)),
                "sampler" => Dict("name" => "ess", "kwargs" => Dict("n_samples" => 40,
                                  "n_burnin" => 20, "n_chains" => 2)),
                "output" => Dict("plots" => String[], "ppc" => false,
                                 "detection_limits" => false, "loo" => false))
            Nereus.run_job(cfg)
            ch, meta = Nereus.load_chains(joinpath(out, "chains.nc"))
            @test :gamma_GAIA_RVS in names(ch) && :sigma_GAIA_RVS in names(ch)
            s = Nereus.JSON3.read(read(joinpath(out, "summary.json"), String))
            @test s[:gaia_dr4][:source_id] == SID && s[:gaia_dr4][:n_rv] == 16
        end
    end
end
