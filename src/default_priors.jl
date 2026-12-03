# Auto-generated default priors from data bounds.
# Follows EMPEROR conventions: all priors are data-driven, user overrides.

using Statistics: std, mean, median

# Robust (MAD-based) per-instrument RV scatter. Uses the median absolute
# deviation, NOT std: a handful of activity/instrumental outliers inflate std
# by factors of a few, which loosens every GP amplitude cap (∝ 3·σ_act) enough
# for the GP to become a free interpolator (HD 18599: outlier-inflated σ let a
# bounded SHO still reach 34 m/s and eat the planet). MAD is outlier-resistant.
_mad_scatter(x) = isempty(x) ? 0.0 : 1.4826 * median(abs.(x .- median(x)))
"""
    _rv_activity_scatter(data, instruments, only=nothing) -> Float64

Max per-instrument RV std (floored at 10 m/s) — the activity/jitter scale, as
opposed to `rv_max = max|absolute RV|` (the systemic velocity, ~km/s for
absolute-RV data). Amplitude-like priors (GP σ, celerite amp) must scale with
THIS, not rv_max, or their ceilings become non-constraining (e.g. a 31 km/s
absolute RV → a 93 km/s GP-amplitude ceiling).
"""
function _rv_activity_scatter(data, instruments, only::Union{Nothing,AbstractVector} = nothing)
    stds = Float64[]
    for idx in 1:length(instruments.rv_names)
        only === nothing || instruments.rv_names[idx] in only || continue
        mask = data.rv_inst .== idx
        count(mask) > 1 && push!(stds, _mad_scatter(data.rv[mask]))
    end
    isempty(stds) ? max(_mad_scatter(data.rv), 10.0) : max(maximum(stds), 10.0)
end

"""
Activity scatter seen by the instruments a noise model actually covers.

A per-instrument GP declared `instruments=["FEROS"]` must have its amplitude
ceiling set by FEROS, not by whichever instrument in the dataset happens to be
the loudest — otherwise adding a noisy instrument to a fit silently loosens the
prior on a GP that never touches it, and two fits that should be identical are
not. When the model covers everything (`instruments` empty), this is the
dataset-wide scatter as before.
"""
_model_activity_scatter(m, data, instruments) =
    _rv_activity_scatter(data, instruments,
        (hasproperty(m, :instruments) && m.instruments !== nothing &&
         !isempty(m.instruments)) ? m.instruments : nothing)

"""
    _gamma_default_bounds(inst_rv, rv_scatter, rv_max; has_astrom = false) -> (lo, hi)

Bounds of the default uniform prior on one RV zero point, from the velocities
`inst_rv` that share it: their mean, plus or minus the largest of three times
their own standard deviation, three times the activity scatter `rv_scatter`, and
100 m/s. Centred per instrument so that absolute and differential velocities can
sit in one dataset.

`has_astrom` widens it to at least ±30 km/s: over a short arc of a long-period
orbit the Keplerian reflex is itself a near-constant offset the zero point has to
absorb, which covers stellar companions from about 1 AU out.

An instrument with no velocities at all falls back to ±3 `rv_max`.

This is the ONE rule for an RV offset. Anything that carries a zero point
outside the `Params` layout takes its bounds from here rather than leaving the
offset without a prior.
"""
function _gamma_default_bounds(inst_rv::AbstractVector{<:Real}, rv_scatter::Real,
                               rv_max::Real; has_astrom::Bool = false)
    isempty(inst_rv) && return (-3 * rv_max, 3 * rv_max)
    mu = mean(inst_rv)
    spread = max(3 * rv_scatter, 100.0)
    length(inst_rv) > 1 && (spread = max(3 * std(inst_rv), spread))
    has_astrom && (spread = max(spread, 3.0e4))
    return (mu - spread, mu + spread)
end

"""
    _is_gaia_rvs_name(label) -> Bool

Whether an RV instrument label is the Gaia RVS epoch series: `Gaia`
(`GAIA_RV_INSTRUMENT`, what Nereus names the DR4 epoch RVs it fetches), the older
`GAIA_RVS`, or any name beginning with `gaia` (a `gaia_dr4.rv_instrument`
rename), in any case.
"""
_is_gaia_rvs_name(label::AbstractString) = occursin(r"^gaia"i, label)

_inst_rv_errors(data, idxs) =
    isempty(data.rv_err) ? Float64[] :
    Float64[e for (e, i) in zip(data.rv_err, data.rv_inst) if i in idxs]

"""
    _default_rv_jitter_prior(label, errs) -> PriorSpec

Default prior of an RV jitter `sigma_<label>`, `errs` being that instrument's
reported errors (m/s).

- Gaia RVS (`_is_gaia_rvs_name`): `LogUniform(0.1, 2e4)` m/s. Its epochs carry
  errors of 0.3-1 km/s and can need km/s of jitter; a cap in tens of m/s makes
  the jitter of every precise instrument absorb the RVS scatter instead (HIP 57468:
  36 RVS epochs at 1.47 km/s rms, every other jitter pushed to 600-1200 m/s).
- Everything else: Vines+ 2023 Table 7, `N(5, 5^2)` truncated to (0, 50] m/s,
  scaled up when the instrument is not precise. With `m` the median reported error,
  the prior is `N(5f, (5f)^2)` on (0, 50f] with `f = max(1, 3m/50)`: the cap is
  `max(50 m/s, 3m)`, so an instrument whose errors exceed ~17 m/s is never capped
  below three times its own errors, and one at or below it (every spectrograph
  with a precise pipeline) gets exactly `N(5, 5^2)` on (0, 50]. The truncated
  normal keeps the paper's reasoning: the old ModJeffreys prior peaked near 0
  and added mass to noise-eats-signal modes.
"""
function _default_rv_jitter_prior(label::AbstractString, errs::AbstractVector{<:Real})
    _is_gaia_rvs_name(label) && return LogUniformPrior(0.1, 2.0e4)
    m = isempty(errs) ? 0.0 : median(errs)
    f = max(1.0, 3 * m / 50.0)
    return NormalPrior(5.0 * f, 5.0 * f, 0.0, 50.0 * f)
end

"""
    default_priors(config, data) -> Dict{String, PriorSpec}

Generate sensible default priors for all model parameters based on
the data and model configuration. Follows EMPEROR conventions.

The user can override any prior by passing it in the `priors` kwarg
to `Params()`.

With an astrometric planet, or with intermediate astrometry at K = 0, the
default `plx` prior is a Gaussian truncated at
±10σ around, in order of preference: `gaia_plx` (a `(plx, plx_err)` NamedTuple,
e.g. from [`fetch_gaia_parallax`](@ref)), the HGCA catalogue parallax, the G23H
catalogue parallax; with none of them, `LogUniform(0.1, 1000)` mas.
"""
function default_priors(config::ParamsConfig, data::Data; gaia_plx = nothing)
    dic = Dict{String, PriorSpec}()
    parametrization = config.parametrization
    instruments = config.instruments
    has_rv = length(instruments.rv_names) > 0
    has_pm = length(instruments.pm_names) > 0
    # Astrometry-bearing fit? In RVAS/RVPMAS the Keplerian RV over a short
    # observed arc of a long-period orbit is a large near-constant offset
    # (can be ~km/s) that `gamma` must absorb on top of the (arbitrary,
    # relative) RV zero-point — so the RV-only assumption gamma ≈ data_mean
    # breaks and the default `mean ± 3·scatter` bound excludes the correct
    # wide-orbit mode (HD 159062 B needs gamma ≈ 1480 m/s). Widen gamma then.
    has_astrom = any(f -> hasproperty(data, f) && getproperty(data, f) !== nothing,
                     (:relastrom, :hgca, :iad, :gost, :g23h, :gaia_dr3))

    # --- Data-derived bounds ---
    if has_rv && length(data.t_rv) > 0
        rv_max = max(maximum(abs, data.rv), 10.0)   # floor at 10 m/s
        # RV scatter: max per-instrument std (not global, which includes offsets)
        rv_scatter = _rv_activity_scatter(data, instruments)
        t_min_rv = minimum(data.t_rv)
        t_max_rv = maximum(data.t_rv)
        baseline_rv = max(t_max_rv - t_min_rv, 100.0)
        dt_rv = diff(sort(data.t_rv))
        min_cadence_rv = length(dt_rv) > 0 ? minimum(dt_rv[dt_rv .> 0]) : 1.0
    else
        rv_max = 100.0
        rv_scatter = 100.0
        baseline_rv = 1000.0
        min_cadence_rv = 1.0
        t_min_rv = 0.0
        t_max_rv = 1000.0
    end
    if has_pm && length(data.t_phot) > 0
        t_min_pm = minimum(data.t_phot)
        t_max_pm = maximum(data.t_phot)
        baseline_pm = max(t_max_pm - t_min_pm, 100.0)
        dt_pm = diff(sort(data.t_phot))
        min_cadence_pm = length(dt_pm) > 0 ? minimum(dt_pm[dt_pm .> 0]) : 1.0 / (60 * 24)
    else
        t_min_pm = 0.0
        t_max_pm = 1000.0
        baseline_pm = 1000.0
        min_cadence_pm = 1.0 / (60 * 24)
    end

    # Measured transit times widen the span the time anchors and P are drawn
    # over, as the photometry does. Absent, nothing changes.
    tt_sets = hasproperty(data, :transit_times) ? data.transit_times : TransitTimeSet[]
    tt_t = reduce(vcat, (s.tc[s.used] for s in tt_sets); init = Float64[])
    baseline_tt = isempty(tt_t) ? 0.0 : maximum(tt_t) - minimum(tt_t)

    baseline = max(baseline_rv, baseline_pm, baseline_tt, 100.0)  # floor at 100 days
    t_min_cand = min(length(data.t_rv) > 0 ? t_min_rv : Inf,
                     length(data.t_phot) > 0 ? t_min_pm : Inf,
                     isempty(tt_t) ? Inf : minimum(tt_t))
    t_max_cand = max(length(data.t_rv) > 0 ? t_max_rv : -Inf,
                     length(data.t_phot) > 0 ? t_max_pm : -Inf,
                     isempty(tt_t) ? -Inf : maximum(tt_t))
    # Fallback if no actual data
    t_min = isfinite(t_min_cand) ? t_min_cand : 0.0
    t_max = isfinite(t_max_cand) ? t_max_cand : 1000.0

    # --- n_p ---
    dic["n_p"] = FixedPrior(Float64(config.max_kplanet))

    # --- Planetary parameters ---
    for k in 1:config.max_kplanet
        modes = config.planet_modes[k]

        # First slot: P (days) under :K_driven / :M_sec_driven, or
        # a (AU) under :a_driven (orvara convention).
        if parametrization.mass === :a_driven
            # Log-flat prior on a, 0.5–1000 AU (orvara default).
            dic["a_k$k"] = LogUniformPrior(0.5, 1000.0)
        else
            win = _tt_period_window(tt_sets, k)
            dic["P_k$k"] = win === nothing ? LogUniformPrior(0.1, 3 * baseline) :
                                             LogUniformPrior(win...)
        end

        # Second slot: K (m/s) under :K_driven, M_sec (M_sun)
        # under :M_sec_driven and :a_driven.
        #
        # SB2 binary: TWO amplitudes K_A, K_B (m/s), always sampled
        # directly regardless of the global mass parametrization. Broad
        # data-driven ceiling — the binary reflex is typically ≫ a planet
        # K (often km/s), and rv_scatter already pools the double-lined
        # RV spread. Floored at 1 km/s so a modest-amplitude binary is
        # still covered.
        if SB_SOURCE in modes
            K_upper = max(3 * rv_scatter, 1000.0)
            K_knee  = min(100.0, K_upper / 2)
            dic["K_A_k$k"] = ModJeffreysPrior(K_knee, K_upper)
            dic["K_B_k$k"] = ModJeffreysPrior(K_knee, K_upper)
        elseif RV_SOURCE in modes || modes == AS_ONLY
            if parametrization.mass === :K_driven
                K_upper = max(3 * rv_scatter, 200.0)
                dic["K_k$k"] = ModJeffreysPrior(min(100.0, K_upper / 2), K_upper)
            else  # :M_sec_driven or :a_driven — broad LogUniform on companion mass
                # 1 Earth mass to 0.5 M_sun: covers terrestrials → BDs → low-mass stars.
                dic["M_sec_k$k"] = LogUniformPrior(3.0e-6, 0.5)
            end
        end

        # Eccentricity parametrization
        if parametrization.ew === :sesinw
            dic["sesinw_k$k"] = UniformPrior(-1.0, 1.0)
            dic["secosw_k$k"] = UniformPrior(-1.0, 1.0)
        elseif parametrization.ew === :esinw
            dic["esinw_k$k"] = UniformPrior(-1.0, 1.0)
            dic["ecosw_k$k"] = UniformPrior(-1.0, 1.0)
        else  # :ew
            dic["ecc_k$k"] = NormalPrior(0.0, 0.3, 0.0, 1.0)
            dic["w_k$k"] = UniformPrior(-π, π)
        end

        # Time anchor
        if parametrization.time === :Mo
            dic["Mo_k$k"] = UniformPrior(0.0, 2π)
        elseif parametrization.time === :Tp
            dic["Tp_k$k"] = UniformPrior(t_min, t_max)
        elseif parametrization.time === :Tc
            dic["Tc_k$k"] = UniformPrior(t_min, t_max)
        else  # :phic -- one period centred on t_ref_c, uniform in transit phase
            dic["phic_k$k"] = UniformPrior(-π, π)
        end

        # Transit geometry (PM planets only)
        if PM_SOURCE in modes
            if parametrization.geom === :b_rr
                dic["rr_k$k"] = UniformPrior(0.001, 1.0)
                dic["b_k$k"] = UniformPrior(0.0, 1.0)
            else  # :r1r2
                dic["r1_k$k"] = UniformPrior(0.0, 1.0)
                dic["r2_k$k"] = UniformPrior(0.0, 1.0)
            end

            # a/R* per planet — deferred until per-planet a_Rs is in the layout
            # if !parametrization.use_rho_s
            #     dic["a_k$k"] = LogUniformPrior(0.1, 100.0)
            # end
        end

        # Astrometry geometry (AS planets only)
        # EMPEROR II / orvara conventions: isotropic prior on
        # orbital orientation, i.e. cos(i) ~ Uniform(-1, 1) which
        # translates to p(i) = sin(i)/2 on [0, π]. Critical for
        # astrometric fits — without it the chain can find face-on
        # degenerate modes.
        #
        # For the full RV+PM+AS combination (RVPMASBlock) the
        # inclination is *derived* from the transit impact parameter
        # `b` and is not a sampled slot — skip the inc prior; the
        # astrometric isotropy is already enforced by the b-prior plus
        # the geometric relation.
        if AS_SOURCE in modes
            if !(RV_SOURCE in modes && PM_SOURCE in modes)
                dic["inc_k$k"] = SinePrior()
            end
            dic["Omega_k$k"] = UniformPrior(0.0, 2π)
        end
    end

    # --- Stellar density ---
    if parametrization.use_rho_s
        dic["rho_s"] = LogUniformPrior(0.001, 100.0)
    end
    # --- a/R★ per transiting planet, when sampled directly ---
    # Broad: from a grazing contact binary to a temperate orbit. An obliquity
    # fit replaces it with the published solution (`obliquity_params`).
    if parametrization.sample_a_Rs
        for k in 1:config.max_kplanet
            PM_SOURCE in config.planet_modes[k] || continue
            dic["a_Rs_k$k"] = LogUniformPrior(1.2, 500.0)
        end
    end

    # --- RV instrumental (sharing-aware, per-instrument bounds) ---
    # Use per-instrument mean + scatter for gamma bounds (handles mixed
    # zero points: differential + absolute RVs in the same dataset).
    # K and sigma scale with the RV scatter, not the absolute offset.
    sh = config.sharing
    for (label, idxs) in _instrument_groups(instruments.rv_names,
                                             get(sh, :gamma, nothing))
        # γ-marginalized path: the per-instrument systemic offset is
        # integrated analytically in closed form (see
        # `_rv_ll_gamma_marginalized`), so it is NOT a sampled parameter.
        # Freeze the slot at 0.0 — the marginalized likelihood ignores
        # the stored value; the conditional point estimate is reported
        # post-hoc via `conditional_gamma`.
        if parametrization.marginalize_gamma
            dic["gamma_$label"] = FixedPrior(0.0)
            continue
        end
        # Per-instrument: center on mean, widen by 3× scatter
        inst_rv = Float64[]
        for idx in idxs
            mask = data.rv_inst .== idx
            append!(inst_rv, data.rv[mask])
        end
        dic["gamma_$label"] = UniformPrior(
            _gamma_default_bounds(inst_rv, rv_scatter, rv_max; has_astrom)...)
    end
    for (label, idxs) in _instrument_groups(instruments.rv_names,
                                             get(sh, :sigma, nothing))
        dic["sigma_$label"] = _default_rv_jitter_prior(label, _inst_rv_errors(data, idxs))
    end

    # --- Relative-astrometry instrumental (sharing-aware) ---
    # Additive jitter in mas, per imager. Scaled off the REPORTED errors,
    # because "mas" means something different for a speckle camera and for
    # an extreme-AO integral-field spectrograph, and a fixed prior in mas
    # would be informative for one and vacuous for the other.
    #
    # ModJeffreys with the knee at the median reported error: flat below it
    # (the region where "the quoted errors are already right" lives, and it
    # gets real prior mass, including zero), Jeffreys above (scale-free for
    # a genuinely underestimated budget). The cap at 10x the median error
    # stops the jitter from eating a companion signal wholesale.
    # Driven by the NAME LIST, not by the data: `_build_layout` allocates a
    # slot for every configured imager unconditionally, so a prior must exist
    # for every one of them or the layout has an unpriored parameter. The
    # reported errors only set the SCALE, and fall back to 1 mas when there
    # are none to look at.
    for (label, idxs) in _instrument_groups(instruments.as_names,
                                             get(sh, :as_jitter, nothing))
        errs = Float64[]
        if data.relastrom !== nothing
            relast = data.relastrom
            for idx in idxs
                mask = relast.inst .== idx
                append!(errs, relast.ra_err[mask])
                append!(errs, relast.dec_err[mask])
            end
        end
        knee = isempty(errs) ? 1.0 : max(median(errs), 1e-3)
        dic["sigma_as_$label"] = ModJeffreysPrior(knee, 10 * knee)
    end

    # --- Intermediate-astrometry jitter (per instrument, opt-in) ---
    # The same prior as `sigma_as_*` and for the same reason: "mas" is not a
    # scale. A Gaia DR4 per-CCD abscissa error is ~0.05-0.2 mas and a
    # Hipparcos one ~1-5 mas, so a fixed prior in mas would be informative for
    # one mission and vacuous for the other. Knee at the instrument's median
    # reported error: flat below it, where "the quoted errors are right" lives
    # (zero included -- a jitter at zero is a result, not a failure), Jeffreys
    # above it for a genuinely underestimated budget. The cap at 10x the median
    # error is well above the excess seen in real DR4 data: HD 114762 wants
    # 2.9x (0.36 mas) with its outlier transits left in, 0.5x once they are
    # clipped. The cap does NOT stop a jitter from absorbing a reflex: a jitter
    # of order the reflex amplitude is a second, noise-instead-of-orbit mode,
    # and on HD 114762 RV + DR4 (1.9 mas reflex) pt_emcee's prior-drawn walkers
    # settled in it, Δln p = 500-970 below the orbit, with a 5x cap as with 10x.
    # What keeps them out is in the samplers, not here: the PT ensembles hold
    # every `sigma_iad_*` at 0 for at least half of burn-in (`burnin_hold`,
    # src/samplers/burnin_hold.jl). Override through `priors` like any other.
    for (m, label) in enumerate(instruments.iad_names)
        isempty(label) && continue
        errs = (data.iad !== nothing && m <= n_iad_inst(data.iad)) ?
               data.iad.abscissa_err[data.iad.inst .== m] : Float64[]
        knee = isempty(errs) ? 1.0 : max(median(errs), 1e-3)
        dic["sigma_iad_$label"] = ModJeffreysPrior(knee, 10 * knee)
    end

    # --- Transit-time jitter (per planet, opt-in) ---
    # Log-uniform, as a jitter whose scale is unknown over decades. From
    # 1e-3 x the median quoted error, where the jitter is negligible against
    # every point, up to 10 x the larger of that median and the RMS of the
    # times about their least-squares ephemeris: an excess scatter beyond ten
    # times the one the data show is not a jitter. Days, as tc_err.
    for k in config.tt_jitter
        dic["sigma_tt_k$k"] = _tt_jitter_prior(tt_sets, k)
    end

    # --- PM instrumental (sharing-aware) ---
    for (label, _) in _instrument_groups(instruments.pm_names,
                                          get(sh, :pm_offset, nothing))
        dic["offset_$label"] = NormalPrior(0.0, 0.005, -1.0, 1.0)
    end
    for (label, _) in _instrument_groups(instruments.pm_names,
                                          get(sh, :pm_jitter, nothing))
        # Photometry jitter is in FLUX units (around 1.0), not m/s.
        # Typical TESS / Kepler post-detrending scatter ~ 1e-4 to 1e-2.
        # ModJeffreys with knee at 1e-4 transitions from ~uniform below
        # to Jeffreys above; upper bound 1e-1 catches the noisy stars.
        dic["jitter_$label"] = ModJeffreysPrior(1e-4, 1e-1)
    end
    # Third-light dilution D = L_diluting / L_total (per photometric band).
    # Default 0 (no third light) for a normal fit. When the system has an
    # SB2 binary, the circumprimary planet's transit IS diluted by the
    # non-transited secondary — free the dilution so the depth isn't
    # biased. It stays per-PM-instrument (band-specific); the user can
    # override with a CCF-informed prior (L_B/L_A → D transformed to the
    # transit band). This is the transit-band twin of the astrometric
    # `f_light`; the two are separate params because L_B/L_A is
    # wavelength-dependent.
    has_sb_binary = any(has_sb, config.planet_modes)
    for (label, _) in _instrument_groups(instruments.pm_names,
                                          get(sh, :pm_dilution, nothing))
        dic["dilution_$label"] = has_sb_binary ? UniformPrior(0.0, 0.9) :
                                                  FixedPrior(0.0)
    end

    # --- Astrometry: parallax (mas) and primary mass (M_sun) ---
    # If any planet has AS as a data source, we have `plx` and `M_pri`
    # slots in the layout; with intermediate astrometry and no AS planet (the
    # K = 0 single-star model) only `plx` (`needs_plx_slot`), under the same
    # default as with a companion. The default plx prior is Gaussian centered
    # on the Gaia DR3 / HGCA / G23H parallax. The default M_pri prior is a FixedPrior at
    # config.M_s (back-compat with the pre-sampling-M_pri code); the
    # user passes a NormalPrior to enable propagation of stellar-mass
    # uncertainty into the companion mass.
    if needs_plx_slot(config, data)
        plx_ref = if gaia_plx !== nothing
            (gaia_plx.plx, gaia_plx.plx_err)
        elseif data.hgca !== nothing
            (data.hgca.plx, data.hgca.plx_err)
        elseif data.g23h !== nothing
            (data.g23h.plx, data.g23h.plx_err)
        else
            nothing
        end
        if plx_ref !== nothing
            μ = plx_ref[1]
            σ = max(plx_ref[2], 1e-3)
            lo = max(0.001, μ - 10 * σ)
            hi = μ + 10 * σ
            dic["plx"] = NormalPrior(μ, σ, lo, hi)
        else
            dic["plx"] = LogUniformPrior(0.1, 1000.0)
        end
    end
    if any(AS_SOURCE in m for m in config.planet_modes)
        # Default: fix M_pri at config.M_s. Override via priors[].
        if !isnan(config.M_s)
            dic["M_pri"] = FixedPrior(config.M_s)
        else
            # No stellar mass set: very broad prior (user must override)
            dic["M_pri"] = LogUniformPrior(0.05, 5.0)
        end
    end

    # --- Trend ---
    if config.trend_order >= 1
        dic["dvdt"] = UniformPrior(-1.0, 1.0)
    end
    if config.trend_order >= 2
        dic["d2vdt2"] = UniformPrior(-0.01, 0.01)
    end

    # --- TTV (per-transit free offsets, per planet with TTV source) ---
    for k in 1:config.max_kplanet
        has_ttv(config.planet_modes[k]) || continue
        n_ttv_k = get(config.ttv_n_transits, k, 0)
        n_ttv_k > 0 || continue
        # σ_ttv defaults to ~1 day, bounded by ±max(0.5 P_prior, 1 day).
        # Users tighten with NormalPrior(0, minutes, ±tight_bound) when
        # they have a-priori knowledge of TTV amplitude.
        sigma_ttv = 1.0   # days
        bound     = 10.0  # days
        # A planet with measured transit times: the transit-time likelihood is
        # -Inf for a transit more than P/4 from its point, so 1 d offsets put
        # nearly every draw from the prior there (with 20 transits, all 20
        # inside P/4 of a 3 d planet has probability ~1e-6) and an ensemble
        # cannot start. Instead: 5 x the larger of the points' scatter about
        # their least-squares ephemeris (which holds any TTV they show) and
        # their median error, bounded at ±P/4.
        win = _tt_offset_prior(tt_sets, k)
        if win !== nothing
            sigma_ttv, bound = win
        end
        for i in 1:n_ttv_k
            dic["ttv_k$(k)_t$i"] = NormalPrior(0.0, sigma_ttv, -bound, bound)
        end
    end

    # Doppler tomography, per residual map.
    #
    # alpha is the shadow amplitude in units of the map's own normalisation,
    # so its scale is set by how the CCFs were built, not by the star. It is
    # bounded BELOW at zero: a negative shadow is an emission feature, and
    # letting alpha go negative lets the mirrored track win the fit and be
    # reported as a detection (the same failure the signed peak selection in
    # tomogram_pooled exists to prevent). The upper bound matches the
    # alpha_max default that shadow_bayes_factor's Savage-Dickey ratio is
    # normalised against — change one and you must change the other or the
    # Bayes factor is silently rescaled.
    #
    # sigma_line is the LOCAL line width (intrinsic ⊗ instrumental), not
    # v·sin i. Deriving it from v·sin i is the same mistake as deriving
    # sigma_ccf that way above.
    #
    # tomo_jit is the white term σ_n of Σ_n = K_t ⊗ K_v + σ_n² I, in the map's
    # own units (unit line depth for `tomogram_residuals`' default
    # normalisation). Log-uniform from 1e-6 to 1 -- or to ten times the map's
    # scatter for a map that is not in line-depth units (scatter ≥ 1).
    obl = config.obliquity
    tomo_nights = data === nothing ? TomoNight[] : data.tomo
    obl.shared_alpha && !isempty(tomo_nights) &&
        (dic["tomo_alpha"] = UniformPrior(0.0, 20.0))
    for nt in tomo_nights
        obl.shared_alpha || (dic["tomo_alpha_$(nt.tag)"] = UniformPrior(0.0, 20.0))
        dic["tomo_sigma_line_$(nt.tag)"] = UniformPrior(2.0, 25.0)   # km/s
        # Velocity correlation length: at least a CCF bin, at most the line.
        dic["tomo_ell_v_$(nt.tag)"]      = LogUniformPrior(0.5, 60.0)  # km/s
        dic["tomo_jit_$(nt.tag)"]        = LogUniformPrior(1e-6, _tomo_scale_hi(nt))
    end
    # CCF line components, per set (src/ccf_data.jl).
    if data !== nothing
        for s in data.ccf
            _default_ccf_priors!(dic, s)
        end
    end
    # Spectroscopic limb darkening (quadratic u1, u2), when allocated. Broad;
    # physically valid pairs are enforced where they are read.
    if obl.spec_ld
        dic["u1_spec"] = UniformPrior(0.0, 1.0)
        dic["u2_spec"] = UniformPrior(-1.0, 1.0)
    end

    # --- Obliquity: RM / tomography (:RM*) and gravity darkening (:GD) ---
    # Both measure λ and both need V·sin(i_*), so the gate must match the
    # layout's. Gating on RM alone left a :GD-only model with allocated slots
    # and no priors -- which fails loudly at build time, but only because
    # `_build_layout` checks; it is the same mismatch that would silently
    # mis-gate anything not checked.
    if any(has_obliquity(m) for m in config.planet_modes)
        # Stellar V·sin(i_*): LogUniform spanning slow rotators (0.5
        # km/s, typical M dwarf v_sin_i floor) to very fast rotators
        # (100 km/s, A-star regime). User overrides with NormalPrior
        # when spectroscopic v_sin_i is measured.
        dic["v_sin_i_star"] = LogUniformPrior(500.0, 100_000.0)   # m/s
        # Stellar inclination for gravity darkening. Uniform in the angle: an
        # ISOTROPIC prior would be uniform in cos(i_star), but that piles prior
        # mass at the equator-on end where the gravity-darkening signal vanishes,
        # so it biases toward a non-detection. Uniform in the angle is the honest
        # weakly-informative choice here; use cos-uniform explicitly if an
        # isotropic population prior is wanted.
        #
        # The RANGE is the whole of [0, pi], with or without a measurement of
        # the sense of rotation. Darkening alone cannot tell a spin vector from
        # its reverse -- (i_star, lambda) and (pi - i_star, lambda + pi) are one
        # light curve -- and a range stopping at pi/2 to hold each solution once
        # put a wall at i_star = 90 deg: an equator-on star railed against it,
        # and its posterior split into two lambda lobes pi apart with nothing to
        # carry walkers between them. On [0, pi] i_star is a polar angle
        # (`polar_lift`), and the draws are put in one representative of the
        # spin by `spin_flip` (src/circular.jl). RM velocities or a tomogram
        # measure the sense and pin lambda, which leaves i_star > pi/2 a
        # different star, not a relabelling.
        if any(has_gd(m) for m in config.planet_modes)
            dic["i_star"] = UniformPrior(0.0, pi)
        end
        # The per-band `gd_beta_<INST>` defaults are set in `_build_layout`,
        # where the photometric instrument names are known. Bolometric (0.25)
        # unless the user supplies a band-corrected value from `gd_beta_band`.

        # ARoME CCF kernel line widths (Boué+2013 Eq. 15), only allocated when
        # some planet uses :RM_A. BOTH should normally be overridden with a
        # NormalPrior from the data: σ₀ is the Gaussian dispersion of the
        # co-added out-of-transit CCF, β_p the local line width (intrinsic ⊗
        # instrumental). Deriving σ₀ from v·sin i instead of measuring it is what
        # produces Boué+2013's quoted v·sin i ≲ 20 km/s validity ceiling.
        if any(m -> has_rm_a(m) && RV_SOURCE in m, config.planet_modes) &&
           isempty(config.obliquity.sigma0)
            dic["sigma_ccf"] = LogUniformPrior(500.0, 100_000.0)  # m/s
            dic["beta_p"]    = LogUniformPrior(200.0,  50_000.0)  # m/s
        end

        for k in 1:config.max_kplanet
            if has_obliquity(config.planet_modes[k])
                # Sky-projected obliquity uniform on [-π, π]. User
                # tightens to NormalPrior(0, π/8) for aligned systems.
                dic["lambda_k$k"] = UniformPrior(-π, π)
            end
        end
    end

    # --- SB2 luminous-companion photocenter (f_light) ---
    # Secondary light fraction L_B/(L_A+L_B) in the astrometric band.
    # Only present when an SB2 binary also has astrometry. Broad default
    # [0, 0.5): a main-sequence secondary is under-luminous for its mass
    # (f_light < f_mass), but the user informs this from the CCF flux
    # ratio + a color transform to the astrometric band.
    if any(m -> has_sb(m) && has_as(m), config.planet_modes)
        dic["f_light"] = UniformPrior(0.0, 0.5)
    end

    # --- Single-lined luminous companion with a sampled light ---
    # `companion_light` :free_beta → β = L_sec/(L_pri+L_sec) in G on [0, 0.5)
    # (a companion brighter than its primary would be the primary);
    # :free_dG → ΔG = G_sec − G_pri on [0, 15] mag.
    for (k, cl) in enumerate(config.companion_light)
        cl.mode === :free_beta && (dic["beta_G_k$k"] = UniformPrior(0.0, 0.5))
        cl.mode === :free_dG   && (dic["dG_k$k"]     = UniformPrior(0.0, 15.0))
    end

    # --- Noise models ---
    for nm in config.noise_models
        _default_noise_priors!(dic, nm, instruments, data,
                                rv_max, min_cadence_rv)
    end

    return dic
end

# Upper end of a residual-map amplitude prior: 1 for a map in units of the line
# depth (`tomogram_residuals`' default normalisation, scatter below 1), or ten
# times the map's scatter for a map in other units.
_tomo_scale_hi(nt::TomoNight) = (s = std(nt.R); s < 1 ? 1.0 : 10s)
_tomo_scale_hi(nts::AbstractVector) =
    isempty(nts) ? 1.0 : maximum(_tomo_scale_hi(nt) for nt in nts)
# The residual maps a :tomo-channel model covers: those it names, or all.
_tomo_nights_of(m, data) = data === nothing ? TomoNight[] :
    (isempty(m.instruments) ? data.tomo :
     filter(nt -> nt.tag in m.instruments, data.tomo))

# ActivityDecorrelation coefficient priors — SCALE-ADAPTIVE (automatic).
#
# NOTE since indicators became normalised at Data construction (median-subtracted,
# divided by their RMS per instrument — Vines et al. 2023 Table 7 footnote), the
# regressor has unit RMS and C is directly the m/s amplitude of the activity term.
# The adaptive bound below is therefore belt-and-braces rather than load-bearing:
# it still derives ±κ·(RV scatter / indicator scatter) per instrument, which now
# evaluates to roughly κ·σ_RV/0.67 on normalised input.
#
# THIS BOUND IS A SCIENCE CHOICE, not housekeeping. On HD 18599 the BIS sits at
# P_rot/2 ~ P_orb, so a coefficient large enough to reach the measured BIS-RV
# slope (-0.83) absorbs the planet: bounded near the published |C| <= 3 the fit
# returns K = 11.9 m/s, bounded at the RV amplitude it returns 5.8. Vines et al.
# Table 9 reports |C| <= 2.1, i.e. roughly 10x tighter than κ=3 allows here, and
# says so in words: "a straightforward decorrelation is not possible since it
# would remove the candidate signal". κ=3 mirrors EMPEROR's "scale indicator to
# the RV peak, C in (-1,1)" and is deliberately permissive; pass an explicit
# prior when the indicator is near-degenerate with the orbital period.
function _default_noise_priors!(dic, m::ActivityDecorrelation,
                                 instruments, data, rv_max, min_cadence)
    suf = _ad_suffix(m); κ = 3.0
    _rvsc(iidx) = (msk = data.rv_inst .== iidx;
                   count(msk) > 1 ? max(_mad_scatter(data.rv[msk]), 1.0) : 10.0)
    _rvsc_all() = max(_mad_scatter(data.rv), 1.0)
    _bound(vals, sc) = (isc = _mad_scatter(filter(isfinite, vals)); κ * sc / (isc > 0 ? isc : 1.0))
    _bound_inst(vals, iidx) = _bound(vals[data.rv_inst .== iidx], _rvsc(iidx))
    dv(ind) = m.derivative_method === :gp ? _ad_smooth(data, m, ind).deriv_fb :
              (isdefined(data, :indicator_derivs) && haskey(data.indicator_derivs, ind)) ?
              data.indicator_derivs[ind] : data.indicators[ind]
    # Phase term (a, b) = (C cos φ, C sin φ): independent Normal(0, s) on each
    # makes the prior on φ uniform (to the 8σ truncation) and C Rayleigh; s = b/√3 gives each
    # coefficient the variance of the zero-lag C's Uniform(-b, b).
    _phase_prior(bd) = (s = bd / sqrt(3.0); NormalPrior(0.0, s, -8s, 8s))   # 8σ walls: finite bounds, 1e-15 of the mass
    _sc(vals) = (isc = _mad_scatter(filter(isfinite, vals)); isc > 0 ? isc : 1.0)
    if m.phase
        for ind in m.indicators
            haskey(data.indicators, ind) || continue
            sm = _ad_smooth(data, m, ind)
            if m.per_instrument
                for (ins_idx, ins) in enumerate(instruments.rv_names)
                    (ins_idx <= length(sm.tau_s) && isfinite(sm.tau_s[ins_idx])) || continue
                    msk = data.rv_inst .== ins_idx
                    # τ_s·dÎ/dt has the amplitude of Î by construction: one bound
                    bd = κ * _rvsc(ins_idx) / _sc(sm.value[msk])
                    dic["Ccos_$(ind)_$(ins)$suf"] = _phase_prior(bd)
                    dic["Csin_$(ind)_$(ins)$suf"] = _phase_prior(bd)
                end
            else
                bd = κ * _rvsc_all() / _sc(sm.value)
                dic["Ccos_$(ind)$suf"] = _phase_prior(bd)
                dic["Csin_$(ind)$suf"] = _phase_prior(bd)
            end
        end
        return
    end
    if m.per_instrument
        for (ins_idx, ins) in enumerate(instruments.rv_names)
            for ind in m.indicators
                haskey(data.indicators, ind) || continue
                ind_vals = data.indicators[ind]
                inst_mask = data.rv_inst .== ins_idx
                count(i -> inst_mask[i] && isfinite(ind_vals[i]), eachindex(ind_vals)) > 0 || continue
                b = _bound_inst(ind_vals, ins_idx)
                dic["C_$(ind)_$(ins)$suf"] = UniformPrior(-b, b)
                if m.derivative
                    bd = _bound_inst(dv(ind), ins_idx)
                    dic["Cdot_$(ind)_$(ins)$suf"] = UniformPrior(-bd, bd)
                end
            end
        end
    else
        for ind in m.indicators
            haskey(data.indicators, ind) || continue
            isempty(filter(isfinite, data.indicators[ind])) && continue
            b = _bound(data.indicators[ind], _rvsc_all())
            dic["C_$(ind)$suf"] = UniformPrior(-b, b)
            if m.derivative
                bd = _bound(dv(ind), _rvsc_all())
                dic["Cdot_$(ind)$suf"] = UniformPrior(-bd, bd)
            end
        end
    end
end

function _default_noise_priors!(dic, m::ActivityJitter,
                                 instruments, data, rv_max, min_cadence)
    for ins in instruments.rv_names
        # Key on indicator too — must match noise_param_names(::ActivityJitter)
        # so the prior lands on the right layout slot when ≥2 jitter models
        # (one per indicator) target the same instrument.
        dic["jit_base_$(m.indicator)_$(ins)"] = UniformPrior(0.0, 3 * rv_max)
        dic["jit_act_$(m.indicator)_$(ins)"]  = UniformPrior(-50.0, 50.0)
    end
end

function _default_noise_priors!(dic, m::IndicatorFloor,
                                 instruments, data, rv_max, min_cadence)
    _chan_scale(ch) = begin
        name = String(ch)
        if data !== nothing && haskey(data.indicators, name) &&
           !isempty(data.indicators[name])
            v = filter(isfinite, data.indicators[name])   # missing entries out
            isempty(v) ? 1.0 : max(1.4826 * median(abs.(v .- median(v))), 1e-3)
        else
            1.0
        end
    end
    if m.kernel === :qp
        # Quasi-periodic GP floor — SAME kernel-hyperparameter scales as
        # ActivityGP (so the floor's indicator evidence is comparable to
        # AGP's indicator marginal and the AD↔AGP terms ≈ cancel).
        dic["ind_floor_period"]   = LogUniformPrior(1.0, 365.0)
        dic["ind_floor_lambda_e"] = LogUniformPrior(1.0, 1000.0)
        dic["ind_floor_lambda_p"] = LogUniformPrior(0.25, 10.0)
        for ch in m.channels
            scale = _chan_scale(ch)
            # GP amplitude (channel units) + a white jitter floor.
            dic["ind_floor_$(ch)_amp"] = LogUniformPrior(0.05 * scale, 20.0 * scale)
            dic["ind_floor_$(ch)_jit"] = LogUniformPrior(1e-3 * scale, 5.0 * scale)
        end
        return
    end
    # :white — per-channel white floor σ, scaled by the channel's robust
    # spread (brackets "white scatter at the data's own level").
    for ch in m.channels
        dic["ind_floor_$(ch)"] = LogUniformPrior(0.05 * _chan_scale(ch), 20.0 * _chan_scale(ch))
    end
end

function _default_noise_priors!(dic, m::MAModel,
                                 instruments, data, rv_max, min_cadence)
    s = _channel_suffix(m.channel)
    chan_inst = m.channel === :rv ? instruments.rv_names : instruments.pm_names
    # Channel-specific β prior:
    #   :rv   → U(0, 10) d, matching Vines+ 2023 Table 7. Capping β at
    #           ~2× a 4-d planet period prevents the MA term from
    #           absorbing low-frequency Keplerian power on sparsely
    #           sampled RVs (the paper notes ARMA underperforms at low
    #           cadence for exactly this reason, §4.2).
    #   :phot → LogUniform(min_cadence, 365 d), retained for high-cadence
    #           photometry where ARMA actually has the temporal
    #           resolution to fit short-timescale correlated noise.
    if m.channel === :rv
        # Tuomi+ 2013 (A&A 551, A79): the MA timescale β has a LOG-uniform prior
        # spanning ~1 min … 1 yr — most prior mass at SHORT (red-noise) scales,
        # data pulls it to ~hours (τ Ceti best-fit ~1 h). The previous
        # UniformPrior(0,10) d was uniform-ON-DAYS (median 5 d!), piling prior
        # mass at multi-day timescales that SPAN the planet periods → the MA
        # correlated points across the planet and absorbed it. Match Tuomi (and
        # the :phot branch below): log-uniform from the RV cadence floor to 1 yr.
        dt_rv = length(data.t_rv) > 1 ? diff(sort(data.t_rv)) : Float64[]
        min_cad = (length(dt_rv) > 0 && any(dt_rv .> 0)) ?
                  minimum(dt_rv[dt_rv .> 0]) : min_cadence
        beta_prior = LogUniformPrior(min_cad, 365.0)
    else
        if length(data.t_phot) > 0
            dt_pm = diff(sort(data.t_phot))
            min_cad = length(dt_pm) > 0 && any(dt_pm .> 0) ?
                      minimum(dt_pm[dt_pm .> 0]) : 1.0 / (60 * 24)
        else
            min_cad = min_cadence
        end
        beta_prior = LogUniformPrior(min_cad, 365.0)
    end
    if m.per_instrument
        for ins in chan_inst
            for j in 1:m.order
                dic["ma_omega_$(j)_$(ins)$s"] = UniformPrior(-1.0, 1.0)
                dic["ma_beta_$(j)_$(ins)$s"]  = beta_prior
            end
        end
    else
        for j in 1:m.order
            dic["ma_omega_$j$s"] = UniformPrior(-1.0, 1.0)
            dic["ma_beta_$j$s"]  = beta_prior
        end
    end
end

function _default_noise_priors!(dic, m::ARModel,
                                 instruments, data, rv_max, min_cadence)
    s = _channel_suffix(m.channel)
    chan_inst = m.channel === :rv ? instruments.rv_names : instruments.pm_names
    # Same channel-specific α policy as MAModel — see comment there. Tuomi log-
    # uniform timescale (cadence floor … 1 yr), NOT uniform-on-days (which piled
    # mass at planet-period timescales and let AR absorb Keplerian power).
    if m.channel === :rv
        dt_rv = length(data.t_rv) > 1 ? diff(sort(data.t_rv)) : Float64[]
        min_cad = (length(dt_rv) > 0 && any(dt_rv .> 0)) ?
                  minimum(dt_rv[dt_rv .> 0]) : min_cadence
        alpha_prior = LogUniformPrior(min_cad, 365.0)
    else
        if length(data.t_phot) > 0
            dt_pm = diff(sort(data.t_phot))
            min_cad = length(dt_pm) > 0 && any(dt_pm .> 0) ?
                      minimum(dt_pm[dt_pm .> 0]) : 1.0 / (60 * 24)
        else
            min_cad = min_cadence
        end
        alpha_prior = LogUniformPrior(min_cad, 365.0)
    end
    if m.per_instrument
        for ins in chan_inst
            for j in 1:m.order
                dic["ar_phi_$(j)_$(ins)$s"]   = UniformPrior(-1.0, 1.0)
                dic["ar_alpha_$(j)_$(ins)$s"] = alpha_prior
            end
        end
    else
        for j in 1:m.order
            dic["ar_phi_$j$s"]   = UniformPrior(-1.0, 1.0)
            dic["ar_alpha_$j$s"] = alpha_prior
        end
    end
end

# Shortest time scale (days) a photometric GP may take: 1/ω0 of an SHO with a
# 0.1-d period, shared by the SHO and the Matérn so the two cover the same range.
const _PHOT_GP_TMIN = 0.1 / (2π)

function _default_noise_priors!(dic, m::CeleriteSHO,
                                 instruments, data, rv_max, min_cadence)
    s = _gp_suffix(m)
    if m.channel === :tomo
        # Temporal kernel of a residual map, in DAYS and natural log like every
        # SHO. Oscillation periods from ~2.5 h to a month (ω0 in [0.2, 60]
        # rad/d), quality 0.2-100, and power such that the variance
        # k(0) = S0·ω0·Q spans (1e-6)² to (the map's scale)².
        hi = _tomo_scale_hi(_tomo_nights_of(m, data))
        dic["gp_log_omega0$s"] = UniformPrior(log(0.2), log(60.0))
        dic["gp_log_Q$s"]      = UniformPrior(log(0.2), log(100.0))
        dic["gp_log_S0$s"]     = UniformPrior(log(1e-12 / (60.0 * 100.0)),
                                              log(hi^2 / (0.2 * 0.2)))
        return
    end
    if m.channel === :phot
        # Photometry: fractional-flux scale; keep broad but period-floored so it
        # can't interpolate cadence-to-cadence.
        dic["gp_log_S0$s"] = UniformPrior(-25.0, 0.0)
        dic["gp_log_Q$s"] = UniformPrior(log(0.5), 5.0)
        dic["gp_log_omega0$s"] = UniformPrior(log(2π / 50), log(1 / _PHOT_GP_TMIN))
        return
    end
    # RV: an UNBOUNDED SHO collapses into a point-to-point free interpolator
    # (k(0)=S0·ω0·Q; a short ω0 + large S0 manufactures a coherent wiggle at any
    # period and soaks outliers — the HD 18599 K≈23 artifact). Bound it like the
    # rotation kernel: (a) period ∈ [1, 300] d (no sub-day interpolation), (b)
    # Q > ½ (oscillatory only — short-memory is MaternGP's slot, per the menu),
    # (c) variance k(0) ≤ (3·σ_act)² across the WHOLE (ω0,Q) box, by capping
    # S0 ≤ (3σ)²/(ω0_max·Q_max) ⇒ S0·ω0·Q ≤ (3σ)² everywhere.
    σ = _model_activity_scatter(m, data, instruments)
    Pmin, Pmax, Qmin, Qmax = 1.0, 300.0, 0.5, 10.0
    ω0min, ω0max = 2π / Pmax, 2π / Pmin
    dic["gp_log_omega0$s"] = UniformPrior(log(ω0min), log(ω0max))
    dic["gp_log_Q$s"] = UniformPrior(log(Qmin), log(Qmax))
    S0cap = (3σ)^2 / (ω0max * Qmax)
    dic["gp_log_S0$s"] = UniformPrior(log(S0cap) - 12.0, log(S0cap))
end

# MaternGP: short-memory Matérn-3/2 RV GP. Amplitude anchored on the activity
# scatter (like the rotation GP), length scale sub-day to a season.
function _default_noise_priors!(dic, m::MaternGP,
                                 instruments, data, rv_max, min_cadence)
    s = _gp_suffix(m)
    if m.channel === :tomo
        # Temporal Matérn of a residual map. The amplitude is in the map's units
        # (unit line depth by default) -- NOT the RV scatter, which is in m/s and
        # would put the ceiling thousands of times too high. The length scale is
        # in DAYS: 0.05 h to 12 h, the range over which pulsations are a drift
        # within one transit night. The RV defaults (ρ of 1-100 d) do not even
        # overlap it.
        dic["matern_sigma$s"] = LogUniformPrior(1e-6, _tomo_scale_hi(_tomo_nights_of(m, data)))
        dic["matern_rho$s"]   = LogUniformPrior(0.05 / 24, 12.0 / 24)
        return
    end
    σ_max = m.channel === :phot ? 1.0 : 3 * _model_activity_scatter(m, data, instruments)
    dic["matern_sigma$s"] = LogUniformPrior(1e-4, σ_max)
    if m.channel === :phot
        # Photometry: the shortest time scale of the photometric SHO, 1/ω0max with
        # ω0max = 2π/0.1 d (≈ 23 min). At a cadence of minutes this is many points
        # per length scale, so the kernel cannot interpolate point to point, and
        # the transit is held off exactly as for the SHO. A 1-d floor left the
        # menu without any short-memory, non-oscillatory kernel on a light curve
        # windowed to a few hours around each transit: the SHO took that role and
        # sat on its Q ≥ 1/2 bound (WASP-18 TESS sectors).
        dic["matern_rho$s"] = LogUniformPrior(_PHOT_GP_TMIN, 100.0)
        return
    end
    # RV: ρ floored at 1 d. A sub-day length scale lets the Matérn interpolate
    # point-to-point between nightly velocities (same free-interpolator failure
    # as an unbounded SHO).
    dic["matern_rho$s"] = LogUniformPrior(1.0, 100.0)
end

function _default_noise_priors!(dic, m::CeleriteRotation,
                                 instruments, data, rv_max, min_cadence)
    s = _gp_suffix(m)
    # GP amplitude scales with the activity scatter, NOT rv_max (= |absolute RV|);
    # see _rv_activity_scatter. Using rv_max made σ_max ~3×(systemic velocity) and
    # the GP a free interpolator/offset-absorber on absolute-RV data.
    σ_max = m.channel === :phot ? 1.0 : 3 * _model_activity_scatter(m, data, instruments)
    dic["gp_sigma$s"] = LogUniformPrior(1e-4, σ_max)
    dic["gp_period$s"] = LogUniformPrior(1.0, 365.0)
    dic["gp_Q0$s"] = LogUniformPrior(0.1, 10.0)
    dic["gp_dQ$s"] = UniformPrior(0.0, 5.0)
    dic["gp_f$s"] = UniformPrior(0.01, 0.99)
end

function _default_noise_priors!(dic, m::CeleriteRotationFM17,
                                 instruments, data, rv_max, min_cadence)
    s = _gp_suffix(m)
    # Photometry-channel scale: amplitude is fractional flux, ranging
    # roughly 1e-4 (very quiet) to 0.1 (active K dwarf). RV-channel anchors
    # on the activity scatter, NOT rv_max (= |absolute RV|); see
    # _rv_activity_scatter / the CeleriteRotation σ_max note above.
    log_amp_hi = m.channel === :phot ? log(0.1) :
                 log(3 * _model_activity_scatter(m, data, instruments) + 1e-3)
    log_amp_lo = m.channel === :phot ? -12.0    : -5.0
    dic["gp_log_amp$s"] = UniformPrior(log_amp_lo, log_amp_hi)
    dic["gp_log_timescale$s"] = UniformPrior(log(1.0), log(1000.0))
    dic["gp_log_period$s"] = UniformPrior(log(1.0), log(365.0))
    dic["gp_log_factor$s"] = UniformPrior(-5.0, 5.0)
end

# StudentT: degrees of freedom ν. Log-uniform over [2, 100]: ν≈2 is very
# heavy-tailed (finite-variance boundary), ν≈100 is indistinguishable from
# Gaussian, so the prior spans "outlier-dominated" to "effectively normal".
function _default_noise_priors!(dic, m::StudentT,
                                 instruments, data, rv_max, min_cadence)
    dic["studentt_nu"] = LogUniformPrior(2.0, 100.0)
end

# ErrorScale: multiplicative error-scale factor f (σ² → f²σ²), one per
# instrument. Log-uniform centred on 1 so the prior is scale-symmetric;
# [0.1, 10] in f = ±2 dex in variance, covering the CDP finding of archival
# formal errors mis-scaled by up to two orders of magnitude.
function _default_noise_priors!(dic, m::ErrorScale,
                                 instruments, data, rv_max, min_cadence)
    insts = isempty(m.instruments) ? instruments.rv_names : m.instruments
    for ins in insts
        dic["errscale_$(ins)"] = LogUniformPrior(0.1, 10.0)
    end
end

# NightlyOffset: per-instrument nightly-offset scatter σ_night (RV units),
# log-uniform up to a few × the activity scatter (same anchor as the rotation
# GP amplitude — a calibration offset can't reasonably exceed the RV variability).
function _default_noise_priors!(dic, m::NightlyOffset,
                                 instruments, data, rv_max, min_cadence)
    s = _channel_suffix(m.channel)
    σ_max = m.channel === :phot ? 1.0 : 3 * _model_activity_scatter(m, data, instruments)
    chan_inst = m.channel === :rv ? instruments.rv_names : instruments.pm_names
    insts = isempty(m.instruments) ? chan_inst : m.instruments
    for ins in insts
        dic["night_sigma_$(ins)$s"] = LogUniformPrior(1e-3, σ_max)
    end
end

# HarmonicBlock: shared rotation period P_rot (same 1–365 d prior as the
# rotation GPs, and directly comparable when the two are in an exclusion group)
# + per-instrument amplitude A (RV units, anchored on the activity scatter).
function _default_noise_priors!(dic, m::HarmonicBlock,
                                 instruments, data, rv_max, min_cadence)
    s = _channel_suffix(m.channel)
    σ_max = m.channel === :phot ? 1.0 : 3 * _model_activity_scatter(m, data, instruments)
    # No rotation period to fit when the comb is supplied externally.
    isempty(m.freqs) && (dic["harm_period$s"] = LogUniformPrior(1.0, 365.0))
    chan_inst = m.channel === :rv ? instruments.rv_names : instruments.pm_names
    insts = isempty(m.instruments) ? chan_inst : m.instruments
    for ins in insts
        dic["harm_amp_$(ins)$s"] = LogUniformPrior(1e-3, σ_max)
    end
end

# ActivityGP (Rajpaul+ 2015): kernel hyperparameters + per-channel
# coupling coefficients on G and dG/dt. Amplitude is fixed at 1 by
# convention (degenerate with channel coefficients) — left sampled
# but with a tight LogUniform around unity. Channel coefficients use
# wide priors centred on zero so the data drives sign/magnitude.
function _default_noise_priors!(dic, m::ActivityGP,
                                 instruments, data, rv_max, min_cadence)
    s = _gp_suffix(m)
    # Kernel hyperparameters. NO amplitude: G(t) is unit-variance per
    # Rajpaul+ 2015 — scale belongs to the channel couplings (see
    # noise_param_names(::ActivityGP)).
    dic["gp_act_period$s"]   = LogUniformPrior(1.0, 365.0)
    # λ_e (exponential decay): days; sub-day to multi-rotation.
    dic["gp_act_lambda_e$s"] = LogUniformPrior(1.0, 1000.0)
    # λ_p (periodic length): dimensionless, O(0.3 – 1) for smooth
    # quasi-periodic activity. The floor MUST stay well above the
    # free-interpolator regime: at λ_p ≈ 0.02 the sin² kernel supports
    # ~hour-wide structure that can absorb/alias a planet (measured on
    # HD 18599: posterior railed at the old 1e-2 floor with K biased to
    # ~2× published).
    dic["gp_act_lambda_p$s"] = LogUniformPrior(0.25, 10.0)

    # Channel couplings. BOTH the G and dG/dt coefficients are sampled
    # as AMPLITUDES in the channel's own data units: G(t) is
    # unit-variance, and the likelihood divides the derivative
    # coefficient by std(Ġ) = sqrt(1/λe² + π²/(P²λp²)) at evaluation.
    # Sampling the raw Ġ coefficient instead rides the unpenalized
    # (λe, λp, Vr) soft ridge — Var(Ġ) → 0 as λ_p rails high, Vr → ∞
    # compensating at fixed RV power (HD 18599 post-mortem: Vr ±1000).
    if !m.indicators_only
        Vc_scale = 5 * rv_max + 1.0
        dic["Vc$s"] = UniformPrior(-Vc_scale, Vc_scale)
        if m.use_derivative
            dic["Vr$s"] = UniformPrior(-Vc_scale, Vc_scale)
        end
    end

    # Indicator channels — scale per indicator from data MAD. If
    # indicator data is missing at prior-build time, fall back to a
    # broad default.
    for ch in m.channels
        ch === :rv && continue
        name = String(ch)
        mad = if data !== nothing && haskey(data.indicators, name) &&
                 !isempty(data.indicators[name])
            vals = filter(isfinite, data.indicators[name])   # missing entries out
            isempty(vals) ? 10.0 / 3 : max(1.4826 * median(abs.(vals .- median(vals))), 1e-3)
        else
            10.0 / 3
        end
        scale = 3 * mad
        cg, cd = _ACTIVITY_GP_COEFFS[ch]
        dic[string(cg, s)] = UniformPrior(-scale, scale)
        if m.use_derivative && cd !== nothing
            dic[string(cd, s)] = UniformPrior(-scale, scale)
        end
        # Per-channel indicator jitter: fitted floor on Σ_II's diagonal
        # (reported activity-index errors are routinely underestimated;
        # an unfloored near-singular Σ_II lets the conditional mean
        # over-track the indicators). Scaled by the reported errors
        # when available, by the channel MAD otherwise.
        med_err = if data !== nothing && haskey(data.indicator_errs, name) &&
                     !isempty(data.indicator_errs[name])
            e = filter(x -> isfinite(x) && x > 0, data.indicator_errs[name])
            isempty(e) ? mad / 10 : median(e)
        else
            mad / 10
        end
        dic["gp_act_jit_$(ch)$s"] = LogUniformPrior(0.05 * med_err,
                                                     30.0 * med_err)
    end
end

# The default prior of planet k's transit-time jitter `sigma_tt_k<k>` (days):
# log-uniform from 1e-3 x the median tc_err to 10 x max(median tc_err, RMS of
# the times about their least-squares ephemeris). Without the set (a Params
# built without data), 1e-6 d to 1 d.
function _tt_jitter_prior(sets, k::Int)
    i = findfirst(s -> s.planet == k, sets)
    (i === nothing || n_tt(sets[i]) == 0) && return LogUniformPrior(1e-6, 1.0)
    s = sets[i]
    med = median(s.tc_err[s.used])
    fit = _tt_linear_fit(s)
    scatter = fit === nothing ? med : max(med, fit.rms)
    return LogUniformPrior(1e-3 * med, 10 * scatter)
end

# The default period prior of a planet with measured transit times, `(lo, hi)`,
# or `nothing` for one without (or with fewer than two distinct epochs). The
# transit-time likelihood is -Inf wherever the model's period puts some point
# more than P/4 from its transit, and between two points E epochs apart that
# confines P to |P - P_ls| <~ P/(2E) about the least-squares period P_ls: a
# window far narrower than any broad default, which an ensemble drawn from
# such a default would never find. The prior covers twice that, P_ls ± P_ls/E,
# and at least ±10σ of P_ls; outside it the likelihood is zero, so the
# posterior is the one a broad prior gives.
function _tt_period_window(sets, k::Int)
    i = findfirst(s -> s.planet == k, sets)
    i === nothing && return nothing
    fit = _tt_linear_fit(sets[i])
    (fit === nothing || !(fit.P > 0)) && return nothing
    w = max(fit.P / max(fit.span, 1), 10 * fit.P_err)
    lo = max(fit.P - w, fit.P / 2)
    return (lo, fit.P + w)
end

# The default (σ, bound) of the free TTV offsets of planet k when it has
# measured transit times: σ = 5 x max(RMS about their least-squares ephemeris,
# median tc_err), bound P/4 (and σ ≤ bound). `nothing` without at least two
# distinct epochs, where the 1 d default stays.
function _tt_offset_prior(sets, k::Int)
    i = findfirst(s -> s.planet == k, sets)
    i === nothing && return nothing
    s = sets[i]
    fit = _tt_linear_fit(s)
    (fit === nothing || !(fit.P > 0)) && return nothing
    bound = fit.P / 4
    σ = min(5 * max(fit.rms, median(s.tc_err[s.used])), bound)
    return σ, bound
end

# Default priors of a CCF set, from its own velocity grids and values:
#
#   ccf_gamma  Uniform over the velocity range the CCFs cover (km/s);
#   ccf_K      Uniform(−span, span), span that range's width: either sign, as a
#              component can move with or against the orbit's reflex;
#   ccf_gdot   Uniform(−span/B, span/B), B the epoch baseline (days): a drift
#              of at most the whole velocity range across the data (trend ≥ 1);
#   ccf_gddot  Uniform(−span/B², span/B²) (trend = 2);
#   ccf_fwhm   Uniform(2 grid steps, span), per component or, under
#              shared_fwhm, the one `ccf_fwhm_<tag>`;
#   ccf_depth  Uniform(0, d_max), d_max 1 for continuum-normalised CCFs (an
#              absorption line deeper than the continuum is not one), else twice
#              the largest peak-to-peak of the set;
#   ccf_cont   Uniform(0.95, 1.05) × the edge medians' range (1 when normalised):
#              the edges pin the level to far better than 5%, and a box much wider
#              than the posterior leaves walkers drawn from it a long way out;
#   ccf_scale  Uniform(0.2, 3);
#   ccf_jit    LogUniform(1e-6 h, h), h = max(1, 10 × the largest CCF scatter)
#              when normalised, else 10 × that scatter.
function _default_ccf_priors!(dic, s::CCFSet)
    lo = minimum(first, s.v); hi = maximum(last, s.v)
    span = hi - lo
    dv = minimum(v -> minimum(diff(v)), s.v)
    normalised = s.normalize_edges > 0
    p2p = maximum(y -> maximum(y) - minimum(y), s.y)
    scat = maximum(y -> std(y), s.y)
    edge = [median(vcat(y[1:min(5, end)], y[max(1, end - 4):end])) for y in s.y]
    tg = s.tag
    base = maximum(s.t) - minimum(s.t)
    fwpr = UniformPrior(min(2dv, span / 4), span)
    for c in s.components
        dic["ccf_gamma_$(tg)_$(c.name)"] = UniformPrior(lo, hi)
        c.trend >= 1 && (dic["ccf_gdot_$(tg)_$(c.name)"] = UniformPrior(-span / base, span / base))
        c.trend >= 2 && (dic["ccf_gddot_$(tg)_$(c.name)"] =
                         UniformPrior(-span / base^2, span / base^2))
        is_static(c) || (dic["ccf_K_$(tg)_$(c.name)"] = UniformPrior(-span, span))
        s.shared_fwhm || (dic["ccf_fwhm_$(tg)_$(c.name)"] = fwpr)
        dic["ccf_depth_$(tg)_$(c.name)"] = UniformPrior(0.0, normalised ? 1.0 : 2p2p)
    end
    s.shared_fwhm && (dic["ccf_fwhm_$(tg)"] = fwpr)
    clo, chi = minimum(edge), maximum(edge)
    cpr = (clo > 0) ? UniformPrior(0.95clo, 1.05chi) :
          UniformPrior(clo - abs(clo) - p2p, chi + abs(chi) + p2p)
    for n in ccf_param_names(s)
        startswith(n, "ccf_cont_$(tg)") && (dic[n] = cpr)
        startswith(n, "ccf_scale_$(tg)") && (dic[n] = UniformPrior(0.2, 3.0))
        if startswith(n, "ccf_jit_$(tg)")
            h = normalised ? max(1.0, 10scat) : 10scat
            dic[n] = LogUniformPrior(1e-6h, h)
        end
    end
    return dic
end
