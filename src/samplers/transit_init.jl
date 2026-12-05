# Transit-informed starts for the fixed-k PT samplers (`transit_init`).
#
# A transiting planet whose period prior is wide against what the light curve
# measures (a period known to 1e-3 d from elsewhere, a light curve that spans
# ~150 orbits and pins it to ~1e-5 d) has its transit basin in a sliver of the
# prior: in (P, time anchor) it holds of order 1e-3 of the prior mass. Walkers
# drawn from the prior start almost all outside it, and the ones that do not
# find it settle in local modes of their own: the transits put in the gaps of a
# windowed light curve with Rp/R★ ~ 0.5, or a period off by a few 1e-5 d that
# lines up part of the transits, with the flux zero point moved to absorb the
# rest. On CoRoT-7 (CoRoT LRa01, 3214 points, 150 orbits, depth 3.4e-4 at
# 2.6e-4 per point) those modes sat 54 to 350 in ln p below the transit mode,
# and 40000 steps of pt_emcee did not leave them.
#
# `transit_init = true` keeps the prior and changes only where the walkers
# start: the planets with transit data take their period, time anchor and
# Rp/R★ from a box least-squares search of the photometry within their period
# prior, with a scatter of the search's resolution; everything else is drawn
# from the prior as before. The posterior is that of the prior and the data:
# burn-in relaxes the starts as it relaxes prior draws.

"""
One planet's transit-informed start: unfrozen positions of its period, time
anchor and radius-ratio slots (0 when not sampled) and the BLS solution.
"""
struct TransitInitPlanet
    k::Int
    pos_P::Int
    pos_t::Int
    pos_r::Int
    time::Symbol
    t_ref_c::Float64
    P::Float64
    sig_P::Float64
    Tc::Float64
    sig_Tc::Float64
    rr::Float64
    snr::Float64
end

# Range of a period prior searched for a transit: its bounds, or the central
# 1 - 2e-4 of its mass when that is narrower (a Normal prior truncated at
# ±50σ is searched over ±3.7σ).
function _ti_period_range(prior)
    lo, hi = bounds(prior)
    try
        qlo = quantile(prior.dist, 1e-4); qhi = quantile(prior.dist, 1 - 1e-4)
        isfinite(qlo) && (lo = max(lo, qlo))
        isfinite(qhi) && (hi = min(hi, qhi))
    catch
    end
    return lo, hi
end

# Best BLS peak over `periods`: (P, depth, t0, snr, dur), t0 the box centre as a
# phase of P counted from t = 0 (as `_box_least_squares` folds).
function _ti_bls(t, f, e, periods, n_bins, durations)
    Ps, depths, t0s, snrs, durs = _box_least_squares(t, f, e, periods;
                                                     durations, n_phase_bins = n_bins,
                                                     n_peaks = 1)
    isempty(Ps) && return nothing
    return (Ps[1], depths[1], t0s[1], snrs[1], durs[1])
end

const TRANSIT_INIT_MIN_SNR = 7.0
const _TI_MAX_PERIODS = 200_000

"""
    transit_init_plan(params, data; min_snr = 7.0) -> Vector{TransitInitPlanet}

The transit-informed starts of every planet with transit geometry slots
(`b`, `r`) and a sampled period, under the `:phic` or `:Tc` time anchor. The
photometry, each instrument about its median, is searched with box least
squares (`_box_least_squares`) over the planet's period prior (its central
1 - 2e-4 of mass), on a grid fine enough that a step moves the last transit by
half a phase bin, then refined 10x finer around the peak. The planets are
searched in slot order, each in the light curve with the transits already
assigned masked (±1 duration). A planet whose best peak has a BLS SNR below
`min_snr` gets no start (its walkers keep their prior draws), with a warning.
"""
function transit_init_plan(params::Params, data::Data; min_snr::Real = TRANSIT_INIT_MIN_SNR)
    plan = TransitInitPlanet[]
    isempty(data.t_phot) && return plan
    L = params.layout
    pc = params.config.parametrization
    time = pc.time
    time in (:phic, :Tc) || return plan
    t = copy(data.t_phot); e = copy(data.flux_err)
    f = similar(data.flux)
    for i in unique(data.phot_inst)
        m = data.phot_inst .== i
        f[m] .= data.flux[m] .- median(data.flux[m])
    end
    base = maximum(t) - minimum(t)
    base > 0 || return plan
    keep = trues(length(t))
    durations = [0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12]
    pos(slot) = (p = findfirst(==(slot), L.unfrozen_idx); p === nothing ? 0 : p)
    for (k, blk) in enumerate(L.planet_blocks)
        (hasfield(typeof(blk), :r) && hasfield(typeof(blk), :b)) || continue
        pP = pos(blk.P); pt = pos(blk.t)
        (pP > 0 && pt > 0) || continue
        lo, hi = _ti_period_range(L.unfrozen_priors[pP])
        (isfinite(lo) && isfinite(hi) && 0 < lo < hi) || continue
        n_bins = 200
        Pm = 0.5 * (lo + hi)
        dP = Pm^2 / (2 * n_bins * base)
        nP = ceil(Int, (hi - lo) / dP) + 1
        if nP > _TI_MAX_PERIODS
            nP = _TI_MAX_PERIODS; dP = (hi - lo) / (nP - 1)
        end
        periods = collect(range(lo, hi; length = max(nP, 2)))
        tk, fk, ek = t[keep], f[keep], e[keep]
        best = _ti_bls(tk, fk, ek, periods, n_bins, durations)
        if best === nothing || !(best[4] >= min_snr)
            @warn "transit_init: no transit of planet $k above BLS SNR $min_snr in " *
                  "P ∈ [$lo, $hi] (best $(best === nothing ? "none" : round(best[4]; digits = 1)));" *
                  " its walkers start from the prior."
            continue
        end
        # Refine: 10x finer in P, 4x finer in phase, durations about the peak's.
        P1, _, _, _, dur1 = best
        q1 = dur1 / P1
        fine = collect(range(max(lo, P1 - 2dP), min(hi, P1 + 2dP); length = 41))
        best2 = _ti_bls(tk, fk, ek, fine, 4n_bins, q1 .* [0.7, 0.85, 1.0, 1.2, 1.4])
        refined = best2 !== nothing && best2[4] >= best[4]
        refined && (best = best2)
        P0, depth, t0, snr, dur = best
        nb = refined ? 4n_bins : n_bins
        t_mid = median(tk)
        Tc = t0 + P0 * round((t_mid - t0) / P0)
        sig_P = refined ? dP / 10 : dP
        sig_Tc = max(P0 / nb, dur / 20)
        pr = pc.geom === :b_rr ? pos(blk.r) : 0
        rr = depth > 0 ? sqrt(depth) : NaN
        push!(plan, TransitInitPlanet(k, pP, pt, pr, time, Float64(pc.t_ref_c), P0, sig_P,
                                      Tc, sig_Tc, rr, snr))
        @info "transit_init: planet $k from BLS of the photometry: P = $(round(P0; sigdigits = 9)) d, " *
              "Tc = $(round(Tc; digits = 5)), depth = $(round(depth * 1e6; digits = 0)) ppm, " *
              "duration = $(round(dur * 24; digits = 2)) h, SNR = $(round(snr; digits = 1))"
        # Mask this planet's transits for the next search.
        @inbounds for i in eachindex(t)
            keep[i] || continue
            ph = t[i] - Tc
            ph -= P0 * round(ph / P0)
            abs(ph) < dur && (keep[i] = false)
        end
    end
    return plan
end

"""
    _transit_init_draw!(x, plan, unfrozen_priors, rng) -> x

Overwrite the period, time anchor and (`geom = :b_rr`) Rp/R★ of every planet
of `plan` in `x`, a point of the unfrozen coordinates in bounded space: P and
Tc from Normals about the BLS solution with its resolution as the width, the
anchor from Tc (a φ_c wrapped into its prior's 2π window, a Tc moved by whole
periods to the middle of its prior), Rp/R★ from √depth with a 5% log scatter.
Each value is clamped to its prior bounds.
"""
function _transit_init_draw!(x::AbstractVector, plan::Vector{TransitInitPlanet},
                             priors, rng::AbstractRNG)
    for p in plan
        loP, hiP = bounds(priors[p.pos_P])
        P = clamp(p.P + p.sig_P * randn(rng), loP, hiP)
        x[p.pos_P] = P
        Tc = p.Tc + p.sig_Tc * randn(rng)
        lo, hi = bounds(priors[p.pos_t])
        if p.time === :phic
            v = tc_to_phic(Tc, P, p.t_ref_c)
            v = lo + mod(v - lo, 2π)
        else
            mid = isfinite(lo) && isfinite(hi) ? 0.5 * (lo + hi) : Tc
            v = Tc + P * round((mid - Tc) / P)
        end
        x[p.pos_t] = clamp(v, lo, hi)
        if p.pos_r > 0 && isfinite(p.rr)
            lor, hir = bounds(priors[p.pos_r])
            x[p.pos_r] = clamp(p.rr * exp(0.05 * randn(rng)), lor, hir)
        end
    end
    return x
end
