# Convenience builder for NereusTarget.
#
# `build_target(...)` collapses the boilerplate of manually wiring
# `Dict{String, PriorSpec}` keys with `_kN` / `_INSTRUMENT` suffixes,
# picking the right `PlanetDataSources` tag, and configuring
# `ParametrizationConfig.mass` by hand. Pass NamedTuples; everything
# else is auto-derived.
#
# Example
# -------
#
#   target = build_target(
#       M_pri = 0.856,                        # fixed; pass a PriorSpec for sampled
#       planets = (
#           b = (
#               a     = LogUniformPrior(1.0, 100.0),
#               M_sec = LogUniformPrior(0.001, 0.5),
#               sesinw = UniformPrior(-1.0, 1.0),
#               secosw = UniformPrior(-1.0, 1.0),
#               phic   = UniformPrior(-π, π),
#               inc    = SinePrior(),
#               Omega  = UniformPrior(0.0, 2π),
#           ),
#       ),
#       rv = (HIRES = (data = rvdat, sigma = LogUniformPrior(0.1, 30.0)),),
#       relAST = relast,
#       hgca   = hgca,
#   )
#
# Auto-derived from the inputs:
#   * `n_planets`             — `length(planets)`
#   * `planet_modes`          — RVAS / RVPMAS / RV_ONLY etc. from which
#                               observation kinds are present
#   * `parametrization.mass`  — `:a_driven` if `a` declared, else
#                               `:M_sec_driven` if `M_sec` declared without
#                               `K`, else `:K_driven`
#   * `parametrization.time`  — `time_anchor`, else the anchor the first
#                               planet declares (`Tc`, `phic`, `Tp`, `Mo`),
#                               else the one the other planets or `priors`
#                               name, else the transit phase `:phic`
#   * `instruments.rv_names`  — keys of `rv` NamedTuple in order
#   * per-key namespacing     — planet params get `_kN`, instrument
#                               params get `_NAME`
#
# Anything you want to override (parametrization, stability check,
# explicit `M_s` for transit a/R*) is a keyword. Defaults are sensible.

# Marks an IAD instrument that has no name of its own and wants the default
# jitter (a raw `IADData`). `_fill_auto_iad_names` turns it into `IAD` /
# `IAD<m>` once the merged instrument count is known.
const _IAD_AUTO_NAME = "\0iad-auto"

"""
    _fill_auto_iad_names(names, n) -> Vector{String}

`names === nothing` -> a jitter for each of the `n` IAD instruments, named
`IAD` (one instrument) or `IAD1`, `IAD2`, ... (merge order). A vector is kept
as given (`""` = no jitter) except that `_IAD_AUTO_NAME` entries are named the
same way, by their position.
"""
function _fill_auto_iad_names(names, n::Int)
    names === nothing && (names = fill(_IAD_AUTO_NAME, n))
    return String[nm == _IAD_AUTO_NAME ? (n == 1 ? "IAD" : "IAD$m") : String(nm)
                  for (m, nm) in enumerate(names)]
end

"""
    build_target(; M_pri=nothing, planets=NamedTuple(),
                 rv=NamedTuple(), relAST=nothing, hgca=nothing,
                 iad=nothing, gost=nothing, g23h=nothing,
                 plx=nothing, parametrization=nothing,
                 M_s=NaN, stability=:none) -> NereusTarget

Build a `NereusTarget` from a high-level NamedTuple spec. See module
docstring above for the full block grammar and example.

# Keywords

- `iad` / `relAST` — one astrometry object, or a VECTOR of them for a
  multi-instrument fit (Hipparcos IAD + Gaia DR4 epoch astrometry; two
  imagers). A vector is merged with [`merge_iad`](@ref) /
  [`merge_relast`](@ref), numbering instruments in the order given.
- `as_names` — names for the relative-astrometry imagers, in the same
  order. Supplying them allocates a `sigma_as_<name>` jitter per imager;
  leaving it empty (the default) allocates none, and the reported
  uncertainties are used verbatim as before.
- `iad_names` — the same for the intermediate-astrometry instruments, one
  entry per instrument of `iad` in order, `""` for one without a jitter:
  `["", "GaiaDR4"]` allocates `sigma_iad_GaiaDR4` for the Gaia half of a
  Hipparcos + Gaia fit only. `nothing` (the default) gives EVERY IAD
  instrument a jitter, auto-named `IAD` for a single instrument and `IAD1`,
  `IAD2`, ... (merge order) for several; an explicit vector is taken as
  given, so `String[]` allocates none.
- `M_pri` — primary mass. Pass a `Real` for fixed (becomes
  `FixedPrior`), a `PriorSpec` for sampled (e.g. `NormalPrior(0.856,
  0.014)` for a Crepp+ 2016-style spectroscopic prior). `nothing`
  leaves it unset (uses default).
- `planets` — `NamedTuple` keyed by planet name (`b`, `c`, …); each
  value is a `NamedTuple` of `param_name => PriorSpec` (or `Real` for
  fixed) entries. Order of keys determines the `_kN` suffix.
- `rv` — `NamedTuple` keyed by RV-instrument name; each value is a
  `NamedTuple` with at least `:data` (an object with `.t`, `.rv`,
  `.rv_err` fields, e.g. the output of `load_orvara_rv`). Other
  entries become per-instrument priors with `_NAME` suffix
  (`sigma_HIRES`, `gamma_HIRES`, …). Multi-instrument: just add more
  named entries.
- `phot` — `NamedTuple` keyed by photometry-instrument name; each value has
  `:data` (an object with `.t`, `.flux`, `.flux_err`) and optionally
  `:exposure_time` (seconds, one value or one per cadence: switches on
  finite-exposure supersampling; absent means an instantaneous model) and
  `:dilution` / `:jitter` (a prior, or a `Real` for fixed, on
  `dilution_<name>` / `jitter_<name>`).
- `relAST`, `hgca`, `iad`, `gost`, `g23h` — astrometry data objects.
- `hip_scans` — the Hipparcos scan geometry (an `IADData`, e.g.
  `fetch_hip_iad(hip_id)`) the HGCA / G23H Hipparcos epoch is fitted through,
  when `iad` holds no Hipparcos scans; see `Data`. Not fetched here.
- `plx` — parallax prior. `Real` for fixed, `PriorSpec` for sampled.
- `parametrization` — `:K_driven`, `:M_sec_driven`, or `:a_driven`.
  When `nothing` (default), auto-detected from which params are
  declared.
- `time_anchor` — `:phic`, `:Mo`, `:Tp` or `:Tc`. When `nothing` (default),
  the anchor the first planet declares (`Tc`, `phic`, `Tp` or `Mo` key),
  else the transit phase `:phic` (see `ParametrizationConfig`).
- `density` — `:rho_circ` (default) or `:rho_star`: whether a transiting planet
  with a free eccentricity samples the circular-equivalent density its transit
  measures, `rho_circ_k<k>`, in place of ρ★ or of its e-coordinates (see
  `ParametrizationConfig`). The posterior is the same.
- `use_rho_s` — sample the stellar density `rho_s` (solar units) and derive
  `a/R★` from it and the period, instead of from `M_s`/`R_s`. Needs transit
  photometry; an `ArgumentError` otherwise. Put a prior on it with
  `priors = Dict("rho_s" => ...)`, or `external_priors`.
- `marginalize_gamma` — integrate the RV offsets out analytically instead of
  sampling them (`ParametrizationConfig`). Default `false`.
- `M_s` — primary mass for transit `a/R*` calculations. Defaults to
  `M_pri` if numeric, else `NaN`.
- `stability` — `:none`, `:amd`, or `:gladman`. Default `:none`.
- `companion_light` — the light a single-lined astrometric companion adds to
  the absolute-astrometry photocentre: `nothing` (default, main-sequence light
  in G above 0.08 M☉), `:dark`, or per planet (`resolve_companion_light`).
- `dr4_transit_jitter = false` — opt in to a shared along-scan offset per
  DR4 transit, in addition to independent CCD jitter (`IADData.dr4`).

# Returns

A `NereusTarget` ready for any sampler — `sample_pt`, `sample_nuts`,
`ofti_sample`, etc.

# Notes

`build_target` is a convenience wrapper around the explicit `Params +
Data + NereusTarget` chain. For full control (custom layout
overrides, noise models, sharing groups, transit photometry), use the
underlying constructors directly.
"""
function build_target(;
    M_pri = nothing,
    planets::NamedTuple = NamedTuple(),
    rv::NamedTuple = NamedTuple(),
    phot::NamedTuple = NamedTuple(),
    relAST = nothing,
    hgca = nothing,
    iad = nothing,
    hip_frame_offset = false,
    gost = nothing,
    g23h = nothing,
    gaia_dr3 = nothing,
    hip_scans = nothing,
    as_names = String[],
    iad_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    plx = nothing,
    parametrization::Union{Nothing, Symbol} = nothing,
    time_anchor::Union{Nothing, Symbol} = nothing,
    density::Union{Nothing, Symbol} = nothing,
    use_rho_s::Bool = false,
    marginalize_gamma::Bool = false,
    M_s::Real = NaN,
    R_s::Real = NaN,
    stability::Symbol = :none,
    trend_order::Int = 0,
    phot_trend_order::Union{Integer, AbstractDict} = 0,
    noise_models = nothing,
    priors::Union{Nothing, Dict{String, <:PriorSpec}} = nothing,
    external_priors::Vector{ExternalPrior} = ExternalPrior[],
    # Params has always taken these; build_target simply never forwarded them,
    # so they were reachable only by constructing Params by hand or through a
    # run_job config.
    sharing::Dict{Symbol, Vector{Vector{String}}} = Dict{Symbol, Vector{Vector{String}}}(),
    transdim_noise::Bool = false,
    ttv_n_transits::Dict{Int, Int} = Dict{Int, Int}(),
    ttv_epochs::AbstractDict = Dict{Int, Vector{Int}}(),
    ttv_backend::Symbol = :ttvfaster,
    # Per-planet data-source modes ("RVPM_GD", "PM_RM_GD", ...: the `planet_modes`
    # of a job config), for a model the shape of the data alone does not pick:
    # gravity-darkened transits, RM, TTV. `nothing` infers one mode for every
    # planet from the data present, as before.
    planet_modes = nothing,
    # Names of the activity-indicator columns to read from each RV instrument's
    # `data` (the `indicator_cols` of a job config's RV block), with `<name>_err`
    # as that indicator's 1σ when present. `nothing` reads none.
    indicator_cols = nothing,
    # A noise-menu block (`default_noise_menu` keywords: `indicators` and the
    # `include_*` flags) replacing `noise_models`; the built menu is pushed to
    # `menu_out` when given, so a trans-dim fit can take its toggleable set.
    noise_menu = nothing,
    menu_out = nothing,
    # Target position (degrees, ICRS): what an HJD `time_format` needs.
    ra = nothing,
    dec = nothing,
    # Light of each single-lined astrometric companion in the photocentre
    # (`CompanionLight`, `resolve_companion_light`). `nothing`: `:ms`.
    companion_light = nothing,
    dr4_transit_jitter::Bool = false,
)
    has_rv     = !isempty(rv)
    has_phot   = !isempty(phot)
    has_astrom = (relAST !== nothing) || (hgca !== nothing) ||
                 (iad !== nothing) || (gost !== nothing) ||
                 (g23h !== nothing) || (gaia_dr3 !== nothing)

    # No planet is a model: offsets, jitters and, with `trend_order`, a trend.
    # Only an RV-only target can be that; a transit or an astrometric orbit
    # needs a body to fit.
    isempty(planets) && (has_phot || has_astrom || !has_rv) &&
        throw(ArgumentError("build_target: at least one planet required " *
                            "(pass `planets = (b = (...),)`); a fit with no planet " *
                            "is possible only for radial velocities alone"))

    mode = if has_rv && has_phot && has_astrom; RVPMAS
          elseif has_rv && has_astrom;          RVAS
          elseif has_rv && has_phot;            RVPM
          elseif has_rv;                        RV_ONLY
          elseif has_phot;                      PM_ONLY
          elseif has_astrom;                    RVAS
          else
              throw(ArgumentError(
                  "build_target: at least one observation kind required " *
                  "(rv, phot, relAST, hgca, iad, gost, or g23h)"))
          end

    use_rho_s && !has_phot && throw(ArgumentError(
        "build_target: use_rho_s samples the stellar density through the transit " *
        "a/R★, so it needs transit photometry (`phot`)"))

    mass_kind = parametrization === nothing ?
                _detect_mass_parametrization(planets;
                                             require_mass = has_rv) :
                parametrization

    # Auto-detect time anchor from the first planet's declared params; with
    # none declared there, `:auto`, which Params resolves from the names in the
    # priors (the planet blocks' and the user's, `resolve_time_anchor`), else
    # the default (`default_time_anchor`: the transit phase).
    time_kind = if time_anchor !== nothing
        time_anchor
    else
        first_spec = isempty(planets) ? nothing : first(values(planets))
        ks = first_spec isa NamedTuple ? keys(first_spec) : ()
        if      :Tc in ks; :Tc
        elseif  :phic in ks; :phic
        elseif  :Tp in ks; :Tp
        elseif  :Mo in ks; :Mo
        else
            :auto
        end
    end

    # Assemble RV vectors.
    t_rv    = Float64[]
    rv_arr  = Float64[]
    rv_err  = Float64[]
    rv_inst = Int[]
    rv_names = String[]
    for (i, (name, spec)) in enumerate(pairs(rv))
        push!(rv_names, String(name))
        spec isa NamedTuple ||
            throw(ArgumentError("rv.$name must be a NamedTuple " *
                                "(use `($name = (data = ..., sigma = ...),)`)"))
        haskey(spec, :data) ||
            throw(ArgumentError("rv.$name: missing required `:data` field"))
        src = spec.data
        n_i = length(src.t)
        append!(t_rv, _spec_bjd(spec, src, nothing, ra, dec, "rv.$name"))
        append!(rv_arr,  src.rv)
        append!(rv_err,  src.rv_err)
        append!(rv_inst, fill(i, n_i))
    end
    indicators_d, indicator_errs_d = _collect_indicators(rv, indicator_cols)

    # Assemble photometry vectors.
    t_phot    = Float64[]
    flux_arr  = Float64[]
    flux_err  = Float64[]
    phot_inst = Int[]
    phot_names = String[]
    exp_phot  = Float64[]          # per cadence, DAYS; 0 = instantaneous
    any_exp   = false
    for (i, (name, spec)) in enumerate(pairs(phot))
        push!(phot_names, String(name))
        spec isa NamedTuple ||
            throw(ArgumentError("phot.$name must be a NamedTuple " *
                                "(use `($name = (data = ...),)`)"))
        haskey(spec, :data) ||
            throw(ArgumentError("phot.$name: missing required `:data` field"))
        src = spec.data
        n_i = length(src.t)
        append!(t_phot, _spec_bjd(spec, src, String(name), ra, dec, "phot.$name"))
        append!(flux_arr,  src.flux)
        append!(flux_err,  src.flux_err)
        append!(phot_inst, fill(i, n_i))
        # `exposure_time` (seconds, one value or one per cadence) switches on
        # finite-exposure supersampling for this instrument, as a run_job
        # photometry block's `exposure_time` does. Absent: instantaneous.
        if haskey(spec, :exposure_time)
            ex = spec.exposure_time
            ex_s = ex isa AbstractVector ? Float64.(collect(ex)) : fill(Float64(ex), n_i)
            length(ex_s) == n_i || throw(ArgumentError(
                "phot.$name: exposure_time has $(length(ex_s)) entries for $n_i cadences"))
            all(x -> isfinite(x) && x > 0, ex_s) || throw(ArgumentError(
                "phot.$name: exposure_time must be positive and finite (seconds)"))
            append!(exp_phot, ex_s ./ 86_400.0)
            any_exp = true
        else
            append!(exp_phot, zeros(n_i))
        end
    end

    data = Data(;
        t_rv      = t_rv,
        rv        = rv_arr,
        rv_err    = rv_err,
        rv_inst   = isempty(t_rv) ? nothing : rv_inst,
        indicators = indicators_d,
        indicator_errs = indicator_errs_d,
        t_phot    = t_phot,
        flux      = flux_arr,
        flux_err  = flux_err,
        phot_inst = isempty(t_phot) ? nothing : phot_inst,
        exposure_times = any_exp ? exp_phot : Float64[],
        relastrom = relAST isa AbstractVector ? merge_relast(collect(RelAstromData, relAST)) : relAST,
        hgca      = hgca,
        iad       = iad isa AbstractVector ? merge_iad(collect(IADData, iad)) : iad,
        hip_frame_offset = hip_frame_offset, ra_deg = ra, dec_deg = dec,
        gost      = gost,
        g23h      = g23h,
        gaia_dr3  = gaia_dr3,
        hip_scans = hip_scans,
    )

    n_iad = data.iad === nothing ? 0 : n_iad_inst(data.iad)
    iad_names_v = _fill_auto_iad_names(iad_names, n_iad)
    instruments = InstrumentConfig(rv = rv_names, pm = phot_names,
                                   as = collect(String, as_names),
                                   iad = iad_names_v)

    # Priors dict — system, planets, instruments.
    priors_dict = Dict{String, PriorSpec}()
    priors_dict["n_p"] = FixedPrior(Float64(length(planets)))

    # M_pri and plx are only LAYOUT slots when the planet has astrometry
    # (RVAS / RVPMAS). For RV-only fits M_pri is not a slot at all, and it
    # does NOT supply M_s — pass M_s explicitly if a transit a/R* needs one.
    # See M_s_val below.
    if has_astrom
        if M_pri !== nothing
            priors_dict["M_pri"] = _to_prior_spec(M_pri)
        end
        if plx !== nothing
            priors_dict["plx"] = _to_prior_spec(plx)
        end
    elseif plx !== nothing
        @warn "build_target: plx supplied but no astrometry data — ignored"
    end

    for (k, (pname, pspec)) in enumerate(pairs(planets))
        pspec isa NamedTuple ||
            throw(ArgumentError("planets.$pname must be a NamedTuple"))
        for (param_name, val) in pairs(pspec)
            priors_dict["$(param_name)_k$k"] = _to_prior_spec(val)
        end
    end

    for (name, spec) in pairs(rv)
        for (key, val) in pairs(spec)
            key in (:data, :time_format, :source, :ra, :dec) && continue   # read by _spec_bjd
            priors_dict["$(key)_$(name)"] = _to_prior_spec(val)
        end
    end

    # Photometry: the same per-instrument spelling as RV. `dilution` and
    # `jitter` entries are priors on `dilution_<name>` / `jitter_<name>`;
    # `exposure_time` is data, not a prior, and was handled above.
    for (name, spec) in pairs(phot)
        for (key, val) in pairs(spec)
            key in (:data, :exposure_time, :time_format, :source, :ra, :dec) && continue
            priors_dict["$(key)_$(name)"] = _to_prior_spec(val)
        end
    end

    # M_s is the stellar mass used for transit a/R*. It is a STRUCTURAL
    # CONSTANT, not a prior, and it is no longer silently back-filled from a
    # numeric M_pri: that made one name mean two things depending on whether
    # the fit had astrometry, and made `M_pri` half-prior half-constant.
    # M_pri is a prior and only a prior; if you need M_s, say M_s.
    M_s_val = isnan(M_s) ? NaN : Float64(M_s)

    R_s_val = isnan(R_s) ? NaN : Float64(R_s)
    nm_vec = noise_models === nothing ? NoiseModel[] :
             collect(NoiseModel, noise_models)
    if noise_menu !== nothing
        isempty(nm_vec) || throw(ArgumentError(
            "`noise_menu` and `noise_models` are mutually exclusive: the menu " *
            "BUILDS the model list. Give one."))
        menu = _build_noise_menu(noise_menu, data)
        nm_vec = collect(NoiseModel, menu.noise_models)
        transdim_noise = true
        menu_out === nothing || push!(menu_out, menu)
    end
    modes_v = _resolve_planet_modes(planet_modes, length(planets), mode,
                                    has_rv, has_phot, has_astrom)

    # Merge user-supplied priors into the auto-generated dict; user
    # entries (e.g., narrow GP rotation period) override defaults.
    if priors !== nothing
        for (k, v) in priors
            priors_dict[k] = v
        end
    end

    params = Params(
        max_kplanet     = length(planets),
        planet_modes    = modes_v,
        instruments     = instruments,
        data            = data,
        stability       = stability,
        M_s             = M_s_val,
        R_s             = R_s_val,
        parametrization = ParametrizationConfig(mass = mass_kind, time = time_kind,
                                              use_rho_s = use_rho_s,
                                              marginalize_gamma = marginalize_gamma,
                                              density = density === nothing ?
                                                        :rho_circ : density),
        priors          = priors_dict,
        trend_order     = trend_order,
        phot_trend_order = phot_trend_order,
        noise_models    = nm_vec,
        external_priors = external_priors,
        sharing         = sharing,
        transdim_noise  = transdim_noise,
        ttv_n_transits  = ttv_n_transits,
        ttv_epochs      = ttv_epochs,
        ttv_backend     = ttv_backend,
        companion_light = companion_light,
        dr4_transit_jitter = dr4_transit_jitter,
    )
    require_a_Rs_source(params, data)
    require_iad_determined(params, data)
    return NereusTarget(params, data)
end

# Coerce a user-supplied prior value to a PriorSpec. `Real` becomes
# `FixedPrior`; existing `PriorSpec` passes through.
function _to_prior_spec(x)
    if x isa PriorSpec
        return x
    elseif x isa Real
        return FixedPrior(Float64(x))
    else
        throw(ArgumentError(
            "build_target: prior value must be a PriorSpec or a Real " *
            "(got $(typeof(x)))"))
    end
end

# Auto-detect mass parametrization from declared planet parameters.
# Looks at the FIRST planet (all planets share the system-level
# parametrization). Rules:
#   * `a` and `M_sec` declared → `:a_driven`
#   * `M_sec` and `P` declared (no `K`) → `:M_sec_driven`
#   * `K` and `P` declared → `:K_driven`
function _detect_mass_parametrization(planets::NamedTuple;
                                       require_mass::Bool = true)
    isempty(planets) && return :K_driven
    first_spec = first(values(planets))
    first_spec isa NamedTuple || return :K_driven
    keys_set = keys(first_spec)
    if :a in keys_set
        :M_sec in keys_set ||
            throw(ArgumentError(
                "planet declares `a` but not `M_sec` — :a_driven needs both"))
        return :a_driven
    elseif :M_sec in keys_set
        :P in keys_set ||
            throw(ArgumentError(
                "planet declares `M_sec` but not `P` — :M_sec_driven needs both"))
        :K in keys_set &&
            throw(ArgumentError(
                "planet declares both `M_sec` and `K` — pick one parametrization"))
        return :M_sec_driven
    elseif :K in keys_set
        :P in keys_set ||
            throw(ArgumentError(
                "planet declares `K` but not `P` — :K_driven needs both"))
        return :K_driven
    elseif !require_mass
        # T-only (PM_ONLY) fit — no mass param needed; pick `:K_driven`
        # as a no-op default so the layout builder doesn't trip.
        return :K_driven
    else
        throw(ArgumentError(
            "planet must declare a mass parameter: " *
            "one of `a + M_sec`, `P + M_sec`, or `P + K`"))
    end
end


# `indicator_cols`: the named per-instrument columns of the RV data, joined in
# instrument order into the row-aligned vectors `Data` takes. A name an
# instrument lacks is an error (the columns are one table). `<name>_err` is that
# indicator's 1σ, taken when every instrument has it.
function _collect_indicators(rv::NamedTuple, cols)
    cols === nothing && return (nothing, nothing)
    names = String.(collect(cols))
    isempty(names) && return (nothing, nothing)
    ind  = Dict{String,Vector{Float64}}()
    errs = Dict{String,Vector{Float64}}()
    for nm in names
        vals = Float64[]; ev = Float64[]; have_err = true
        for (inst, spec) in pairs(rv)
            d = spec.data
            sym = Symbol(nm)
            hasproperty(d, sym) || throw(ArgumentError(
                "indicator_cols names \"$nm\", which RV instrument $(inst) does not " *
                "carry; every instrument's data needs the column"))
            v = Float64.(collect(getproperty(d, sym)))
            length(v) == length(d.t) || throw(ArgumentError(
                "indicator \"$nm\" of $(inst) has $(length(v)) values for " *
                "$(length(d.t)) RV rows"))
            append!(vals, v)
            esym = Symbol(nm, "_err")
            if hasproperty(d, esym)
                append!(ev, Float64.(collect(getproperty(d, esym))))
            else
                have_err = false
            end
        end
        ind[nm] = vals
        have_err && (errs[nm] = ev)
    end
    return (ind, isempty(errs) ? nothing : errs)
end

# The `noise_menu` block -> `default_noise_menu(data; ...)`, as run_job reads it.
function _build_noise_menu(cfg, data::Data)
    provided = sort!(collect(keys(data.indicators)))
    g(k, d) = cfg isa AbstractDict ?
              get(cfg, String(k), get(cfg, Symbol(k), d)) : d
    sel = String.(collect(g(:indicators, provided)))
    bad = setdiff(sel, provided)
    isempty(bad) || throw(ArgumentError(
        "noise_menu.indicators $(bad) not present in the RV data " *
        "(provided channels: $(provided)); give them as RV(indicator_cols=...)"))
    mkw = Dict{Symbol,Any}()
    for k in (:include_matern, :include_studentt, :include_harmonic,
              :include_ad_ffprime, :include_nightly, :include_activity_gp)
        v = g(k, nothing)
        v === nothing || (mkw[k] = Bool(v))
    end
    return default_noise_menu(data; indicators = sel, mkw...)
end

# `planet_modes` -> one `PlanetDataSources` per planet. Names are those of a job
# config's `model.planet_modes`. A mode that needs a data kind the target does
# not have is an error here, not a model that silently ignores its flag.
function _resolve_planet_modes(spec, n::Int, inferred, has_rv, has_phot, has_astrom)
    spec === nothing && return [inferred for _ in 1:n]
    names = spec isa AbstractString ? fill(String(spec), n) : String.(collect(spec))
    length(names) == n || throw(ArgumentError(
        "planet_modes has $(length(names)) entries for $n planet(s); give one " *
        "per planet (or a single name for all)"))
    out = PlanetDataSources[]
    for m in names
        haskey(_PLANET_MODES, m) || throw(ArgumentError(
            "unknown planet mode $(repr(m)). Known: " *
            join(sort!(collect(keys(_PLANET_MODES))), ", ")))
        pm = _PLANET_MODES[m]
        (RV_SOURCE in pm && !has_rv) && throw(ArgumentError(
            "planet mode $m needs RV data, which this fit has none of"))
        (PM_SOURCE in pm && !has_phot) && throw(ArgumentError(
            "planet mode $m needs transit photometry, which this fit has none of"))
        (AS_SOURCE in pm && !has_astrom) && throw(ArgumentError(
            "planet mode $m needs astrometry, which this fit has none of"))
        push!(out, pm)
    end
    return out
end

# An instrument's times on full BJD_TDB (src/timebase.jl): its `time_format`
# (on the instrument spec or its `data`), else its `source` -- for photometry
# the instrument name, so a `TESS` light curve may come in BTJD -- else they
# must already be full BJD.
function _spec_bjd(spec, src, default_source, ra, dec, what)
    pick(k) = haskey(spec, k) ? spec[k] : (hasproperty(src, k) ? getproperty(src, k) : nothing)
    fmt = pick(:time_format)
    s = pick(:source); s === nothing && (s = default_source)
    r = pick(:ra); r === nothing && (r = ra)
    d = pick(:dec); d === nothing && (d = dec)
    return to_bjd(src.t, fmt; source = s, ra = r, dec = d, what = what)
end
