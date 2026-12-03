# Gaia DR4 epoch data

nereus fetches a star's Gaia DR4 **epoch astrometry** and **epoch radial
velocities** from the ESA archive while a job is being set up, caches them, and
fits them with the likelihoods it already has:

- the epoch astrometry becomes one more intermediate-astrometry instrument:
  the same `IADData` container and `iad_log_likelihood` as the Hipparcos IAD,
  with the five astrometric parameters marginalised per instrument;
- the epoch RVs become one more RV instrument, `GAIA_RVS`, with its own offset
  `gamma_GAIA_RVS` and jitter `sigma_GAIA_RVS`.

Because this happens when the data are built, every sampler and every model
mode that reads the IAD or the RVs sees the Gaia data.

## Job config

```jsonc
"data": {
  "rv": { "csv": "/work/in/rvs.csv" },   // optional; the Gaia RVs join these
  "gaia_dr4": {
    "dr3_source_id": 3937211745905473024, // OR "source_id": <Gaia DR4 id>
    "epoch_astrometry": true,             // default true
    "epoch_rv": true                      // default true
  }
}
```

| key | default | meaning |
|---|---|---|
| `source_id` | — | Gaia DR4 `source_id` (integer, digits, or `"Gaia DR4 <id>"`). |
| `dr3_source_id` | — | Gaia DR3 `source_id`, mapped to DR4 through the archive (below). Give exactly one of the two. |
| `epoch_astrometry` | `true` | Fit the epoch astrometry. |
| `epoch_rv` | `true` | Fit the epoch RVs. |
| `instrument` | `"GaiaDR4_<source_id>"` | Name of the astrometry instrument (and of its jitter `sigma_iad_<name>`). |
| `rv_instrument` | `"GAIA_RVS"` | Name of the RV instrument. |
| `jitter` | `true` | Along-scan jitter for the astrometry, as for an `iad` block. |
| `clip_outliers` | `false` | Per-transit CCD outlier clipping, as for an `iad` block. |
| `exclude_transits` | `[]` | List of Gaia `transit_id`s whose CCDs are all dropped before anything else (`exclude_transits`). An id not in the data is an error. Each dropped transit (id, epoch, CCDs) is logged and in `summary.json` `iad_outliers` with `step` `"exclude"`. |
| `bin_transits` | `false` | Replace the CCDs of each field-of-view transit by one inverse-variance-weighted abscissa (error `1/sqrt(Î£ 1/ÏÂ²)`) at the weighted-mean time, scan angle, parallax and proper-motion factors (`bin_transits`). Runs after `clip_outliers`. The jitter is then per transit. `summary.json` `iad_outliers` records the CCDs in and transits out. |
| `clip_transits` | `false` | `true` (5Ï) or a number of Ï: drop whole transits whose mean abscissa deviates from a no-orbit five-parameter solution by more than that many robust (1.4826Â·MAD) Ï, iterated (`clip_outlier_transits`). Runs after binning; on unbinned data every CCD of a dropped transit goes. A model clip: check what it drops against the orbit. Each dropped transit (epoch, residual, z) is logged and in `summary.json` `iad_outliers`. |
| `drop_rv_outliers` | `false` | Drop the epochs the archive flags as RV outliers (below). |
| `offline` | `NEREUS_OFFLINE` | Never contact the archive; read the cache only. |
| `refresh` | `false` | Ignore the cache records and fetch again. |
| `cache_dir` | `$NEREUS_DATA_CACHE/GaiaDR4/archive` | Cache location. |
| `data_structure` | — | Override the DataLink data-structure choice (default: the Gaia data model). |

A product left at its default (`true`) that the archive does not publish for the
star is skipped with a warning (epoch RVs exist only for `G_RVS ≤ 14`); one set
to `true` explicitly is an error. A star with neither is an error.

The Gaia RVs and an `rv` block are one RV series: indicator columns of the `rv`
block are `NaN` (masked) on the Gaia epochs. An `rv` instrument already called
`GAIA_RVS`, or an `iad` block with the astrometry instrument's name, is
refused: the same measurements would be counted twice.

`summary.json` records what was fitted under `"gaia_dr4"`: the DR4 and DR3 ids,
each product's archive name, request, SHA-256 and retrieval time, and the
numbers of CCD abscissae and RV epochs kept.

The Julia API is the same call the job makes:

```julia
ep = fetch_gaia_dr4_epoch(; dr3_source_id = 3937211745905473024)
ep.astrometry.iad          # IADData
ep.rv.bjd, ep.rv.rv, ep.rv.rv_err   # BJD_TDB, m/s, m/s
```

## From the typed API

`fit_joint(...; gaia_dr4 = Dict(...))` (and `fit_rv`, `fit_astrometry`, with the other
product switched off) takes the same dictionary as `data.gaia_dr4` above and reads it through
the same code. The Gaia RVs become the RV instrument `GAIA_RVS`, the epoch astrometry the IAD
instrument `GaiaDR4_<id>`, and `summary["gaia_dr4"]` carries the provenance. `fit_joint` accepts
`gaia_dr4` with fewer than two channels.

```julia
fit_joint(rv_channel, as_channel; gaia_dr4 = Dict("source_id" => 4912062772547406976,
                                                  "epoch_astrometry" => false))
```

The RV channel takes the Gaia epoch RVs directly: `gaia_dr4` is a DR4 `source_id`, or a dict of
the options above (`dr3_source_id`, `rv_instrument`, `drop_rv_outliers`, `offline`, `local_dir`,
`epoch_rv_path`, ...). It brings the RVs only; the epoch astrometry stays an astrometry `iad`
entry (`catalogue = "gaia_dr4"`).

```julia
rv_channel = Dict("source" => "RV", "data" => rv_data, "gaia_dr4" => 4912062772547406976)
```

From Python: `RV(data=..., gaia_dr4=4912062772547406976)` (or `gaia_dr4={...}`).

## What is fetched, and how

**DR3 → DR4.** A DR3 id is never used as a DR4 id. It is looked up in the TAP
table `gaiadr4.dr3_neighbourhood` (`dr3_source_id` → `source_id`, DR4 data
model §7.3). The table and its columns are checked against `TAP_SCHEMA` first;
if the table has been renamed, a single DR3 neighbourhood/cross-match table in
the `gaiadr4` schema is used instead. A DR3 source with no counterpart, or with
several, is an error naming them: nereus does not choose a counterpart by
proximity. Give the DR4 `source_id` in that case.

The astrometry alone can also be named by an `iad` block (`{"source_id": ...}`)
or `fit_astrometry(iad = Dict("catalogue" => "gaia_dr4", "source_id" => ...))`;
both go through the same cached fetch (DR4 `source_id` only). There, `path`
reads a local VOTable and `release: "prerelease"` the June 2026 pre-release.

**Products.** Each product is requested from the data server directly,
`<data-server>/data?ID=Gaia DR4 <source_id>&RETRIEVAL_TYPE=<RT>&LINKING_PARAMETER=SOURCE_ID`
-- the URL the released archive's DataLink `#this` rows point at. The DataLink
`links` service itself is not consulted: it is slow or unavailable under load
and adds nothing. The retrieval types, in order, keeping the first that holds
the source's rows:

- epoch astrometry: `EPOCH_ASTROMETRY`, then `EPOCH_ASTROMETRY_BRIGHT` (same
  columns);
- epoch RVs: `EPOCH_PARAMETERS_RVS_SINGLE` (the table
  `rvs_epoch_parameters_single`). Double-lined transits are not read: they are
  two stars' velocities.

The data server builds a product before it sends a byte (40 s and more under
load), so requests wait up to the session `timeout` (180 s) for the first byte
and are retried with backoff (6 retries) on 429/5xx and timeouts.
`discover_gaia_dr4_products` still parses a DataLink `links` answer (both
`#this` rows with a direct `access_url` and service descriptors) for callers
that have one. ZIP and
gzip packaging are unpacked. Products are read as VOTable, ECSV or CSV; the VOTable reader
decodes columns from their FIELD declarations (TABLEDATA, BINARY, BINARY2), so a
change between fixed and variable-length arrays does not matter.

**Epoch astrometry** is read as described in [Data models](data.md): CCDs with
`used_by_agis_al = true` and finite values, time in MJD on TDB (TCB -> TDB,
barycentric-corrected; full BJD_TDB once in `Data`), Δt from J2017.5.

**Epoch RVs** keep the rows with `rv_validity_flag = true`, a finite
`radial_velocity`, a positive `radial_velocity_error` and a finite time; a
repeated `transit_id` is kept once. Velocities are converted from km/s to m/s.
The time is `obs_time_rv` (days from JD 2455197.5, TCB), converted from TCB to
TDB (IAU 2006 B3), so the series is in BJD_TDB like any other RV series.
`obs_time_rv` is already barycentric (DR4 documentation, section 25.18.2: "the
mean barycentric time over the CCDs used to obtain radial_velocity");
`obs_time_bary_corr` is the Roemer correction used to compute it and is not
added again. On the released products, `obs_time_rv` sits a constant 59 s (the
AF to RVS crossing) after the astrometry's barycentric time of the same
transit. `radial_velocity` is the final barycentric velocity: the
`rv_systematic_corr` column records a correction the pipeline already applied
to the spectra (25.18.2, 6.4.8.6), so it is not applied again.
`radial_velocity_error` already carries the archive's correction for
underestimated errors (6.4.8.7); the instrument jitter takes up the rest. The archive's `outlier_status` is a time-series
statistic that a real orbit can trip, so it is ignored unless
`drop_rv_outliers` is set (then odd values, RV outliers, are dropped).

## Cache and offline reruns

```
<cache_dir>/objects/<aa>/<sha256>   raw bytes of each response, as served
<cache_dir>/refs/dr4_<id>.json      products of one source -> object hashes
<cache_dir>/refs/dr3_<id>.json      a DR3 -> DR4 mapping
```

Objects are content-addressed by SHA-256 and checked on every read; a
corrupted object is fetched again. When the records cover what a job asks for,
no request is made, so a rerun works without network. A product the archive
does not publish is recorded as absent, so an offline rerun knows that too.
`offline: true` (or `NEREUS_OFFLINE=1`) forbids requests; a missing record is
then an error. `refresh: true` fetches everything again.

## Local files (when the archive is down)

The products can be read from disk instead, in this order:
**local files → cache → archive**.

```jsonc
"gaia_dr4": {
  "dr3_source_id": 3937211745905473024,
  "local_dir": "~/mnt/jvnas/astronomy/gaia_dr4",          // or a list of directories
  "manifest": "/path/research/data/gaia_dr4/manifest_express_ppps.csv"  // DR3 -> DR4, optional
}
// or one file per product, any name:
"gaia_dr4": { "source_id": 4295806720,
              "epoch_astrometry_path": "/data/hd114762_astro.xml",
              "epoch_rv_path": "/data/hd114762_rvs.ecsv.gz" }
```

| key | meaning |
|---|---|
| `local_dir` | Directory (or list) holding products, laid out as below. |
| `epoch_astrometry_path` | The epoch-astrometry product file (or a directory to look in). |
| `epoch_rv_path` | The epoch-RV product file (or a directory to look in). |
| `manifest` | A CSV mapping DR3 to DR4 ids: the research downloader's manifest (`source_id_dr3`, `source_id_dr4`) or a neighbourhood dump (`dr3_source_id`, `source_id`). |

**When any of these keys is given, the network is never used.** What the local
files hold is read; what they lack is taken from the cache if it is there, and
otherwise counts as not published (the same warning, or error, as above). An
explicitly given file that holds no rows of the star is an error. A DR3 id not
mapped in a local manifest or the cache is an error. Directories in
`NEREUS_GAIA_DR4_DIR` (`:`-separated) are searched first when none of the keys is
given, and then the cache and the archive follow as usual.

What a directory may hold:

- **The research-repo downloader** (`research/scripts/gaia_dr4/download.py`),
  which writes `<out>/<run>/<dr4 source_id>/<PRODUCT>_<key>.<ext>`, e.g.
  `~/mnt/jvnas/astronomy/gaia_dr4/union/<id>/EPOCH_ASTROMETRY_7d0754fab7e22962.xml`.
  `local_dir` can be `<out>`, `<out>/<run>` or the per-source folder. The product
  is chosen by the file name, with the same preferences as for the archive
  (`EPOCH_ASTROMETRY` before `..._BRIGHT`; `EPOCH_PARAMETERS_RVS_SINGLE`).
  `datalink.xml` and `.bin`/FITS files are skipped. Its `manifest*.csv` files,
  when they sit in `local_dir` or its parent (or are given as `manifest`), map
  DR3 ids to DR4.
- **ESA bulk-download files** (`cdn.gea.esac.esa.int`), named by product and the
  HEALPix level-8 range they hold, e.g. `EpochAstrometry_000000-003111.csv.gz`;
  only the files whose range holds the star are opened.

Every product is read through one table reader: VOTable (as DataLink serves it),
ECSV (column types from its header) or CSV, plain, gzipped or zipped. Array
columns in ECSV/CSV are bracketed lists (`"[1.0, null, ...]"`); nulls are empty
fields or `null`. The columns are the same as in the VOTables, so both formats
give the same data. Local products are not copied into the cache; `summary.json`
records each file's path and SHA-256 under `"gaia_dr4"`.

## Archive access

Anonymous by default. With both `GAIA_USER` and `GAIA_PASSWORD` set, nereus
logs in to the ESA TAP and data servers and sends the session cookies to
`gea.esac.esa.int` only; one variable without the other is an error, and the
credentials are never sent to another host, logged, or cached.

Requests go one at a time. TAP queries are synchronous, capped below the
2000-row limit (a result reaching it is an error, not a truncation), and DR3
lookups are batched (50 ids per query anonymously, 250 logged in). HTTP 429,
5xx and transport failures are retried with exponential backoff (2, 4, 8, ...
s, at most 60 s), or after the server's `Retry-After`. The archive's
maintenance page, which it serves with HTTP 200, is recognised and fails at
once. `NEREUS_GAIA_TAP_URL` and `NEREUS_GAIA_DATALINK_URL` point nereus at
other endpoints.

## Tests

`test/astrometry/test_gaia_dr4_archive.jl` runs everything above against a
mocked archive (TAP, DataLink service descriptors, ZIP-packed products, 503s,
the maintenance page, the login), and reads local files with the network
forbidden (downloader layout, ESA bulk ECSV/CSV, explicit paths, a local DR3
manifest). `test/astrometry/test_gaia_dr4_live.jl` runs
against the real archive when `NEREUS_LIVE_GAIA_DR4=1` (anonymous, or logged in
when the credentials are set), on HD 114762 (Gaia DR3 3937211745905473024),
and checks the epoch astrometry against the June 2026 pre-release copy.
