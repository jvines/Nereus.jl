# Joint RV + astrometry plots: sky-plane orbit, HGCA PM residuals, joint
# RV/astrometry phase-fold. Visual sanity checks for fits combining
# `RelAstromData`, `HGCAData`, and `Data.t_rv`.
#
# Conventions:
#   - Sky-plane axes: x = ΔRA·cos δ, y = Δδ, in mas or μas (see below).
#     Standard astronomy convention is north up, east left, so the
#     RA axis is *flipped* (RA increases to the LEFT).
#   - Angle units: data are mas (mas/yr); each figure's axis groups are read
#     in μas (μas/yr) when their extent is under 1 mas (`_angle_units!`).
#   - Posterior fans: `n_draws` random samples drawn from the chain;
#     each draw gets its own orbit traced over one full period.
#   - The host star sits at the origin of every sky-plane plot.
#
# Internal: chain → orbit conversion uses `_planet_orbit(theta, k,
# M_pri, plx, t_ref)` which is parametrization-aware (handles
# :K_driven, :M_sec_driven, :a_driven mass modes and :Mo/:Tp/:Tc/:phic
# time anchors). Building a Theta from a chain row is the same
# pattern used in `utils.jl::compute_ci_bands`.

using Statistics: mean, median, std, quantile
using LinearAlgebra: eigen, Symmetric, cholesky, issuccess
import LinearAlgebra

# =====================================================================
# Internal helpers
# =====================================================================

"""
    _theta_from_chain_row(chains, params, idx; tdc=_td_cols(chains, params)) -> Theta

Build a `Theta{Float64}` populated from row `idx` of `chains`. Frozen
slots are auto-populated by the Theta constructor; only chain-present
parameters are set. On a trans-dim chain the row's active set is attached
(see `_row_td_state`); pass a precomputed `tdc` when calling in a loop.
"""
function _theta_from_chain_row(chains, params, idx::Int;
                               tdc  = _td_cols(chains, params),
                               cols = _chain_cols(chains, params))
    theta = Theta{Float64}(params; td = _row_td_state(tdc, params, idx))
    @inbounds for (name, col) in cols
        set_param!(theta, name, col[idx])
    end
    return theta
end

"""
    _chain_cols(chains, params) -> Vector{Tuple{String, <:AbstractVector{Float64}}}

Every unfrozen parameter's flat column, looked up ONCE.

`chains[sym]` is an AxisArray view, so `_draws(chains, sym)` COPIES the whole
column. Doing that inside `_theta_from_chain_row` — which is called once per
DRAW — made every band plot O(n_draws × n_samples) instead of O(n_draws): on the
HD 114762 posterior that is 13 columns × 446,250 Float64 rebuilt per draw, 90.7
MiB and 3.66 ms of the 3.80 ms each draw cost (96%). One `plot_rv_phasefold` at
its shipped `n_draws = 60_000` spent 440 s and ~5 TB of transient allocation
getting there.

Hoist it beside `tdc` and pass both when calling in a loop. The default argument
keeps a bare single-row call working exactly as before.

The columns are views into the chain (`_draws_view`), not copies. Copied, every
call materialised the whole chain to read the rows it uses: through the default
argument above, `_theta_best_lp` copied every column of a joint fit to read ONE
row (23 columns x 5.8M draws = 1 GB), and `plot_orbit_skyplane` did the same
with no fan to draw.
"""
function _chain_cols(chains, params)
    chain_names = Set(names(chains, :parameters))
    return [(name, _draws_view(chains, Symbol(name)))
            for name in params.layout.unfrozen_names if Symbol(name) in chain_names]
end

"""
    _theta_median(chains, params; active_idx=nothing) -> Theta

Posterior-median Theta. If `active_idx` is given, takes the median over
that subset only. Only the fallback of `_theta_best_lp` for a chain with no
`:lp`: per-parameter medians are not a model on the posterior ridge.
On a trans-dim chain the subset's modal active pattern is attached
(`_row_td_state`).
"""
function _theta_median(chains, params; active_idx = nothing)
    chain_names = Set(names(chains, :parameters))
    rows = active_idx === nothing ? (1:_n_flat_draws(chains)) : active_idx
    theta = Theta{Float64}(params;
                           td = _row_td_state(_td_cols(chains, params), params, rows))
    for name in params.layout.unfrozen_names
        sym = Symbol(name)
        sym in chain_names || continue
        vals = _draws_view(chains, sym)
        if active_idx !== nothing
            vals = vals[active_idx]
        end
        # Subsetting above creates owned storage; median! avoids copying it
        # again. The unselected path still views the chain and must not mutate.
        set_param!(theta, name, active_idx === nothing ? median(vals) : median!(vals))
    end
    return theta
end

"""
    _best_lp_row(chains, idxs) -> Int or nothing

The draw with the highest finite `:lp` among `idxs` (all draws when
`nothing`); `nothing` when the chain has no `:lp` or none is finite.
"""
function _best_lp_row(chains, idxs = nothing)
    (:lp in Set(names(chains, :parameters))) || return nothing
    lp = _draws_view(chains, :lp)
    # The first maximum, as `argmax` over the finite candidates picked it, without
    # copying the column or collecting the candidates.
    best = nothing
    for i in (idxs === nothing ? (1:length(lp)) : idxs)
        v = lp[i]
        isfinite(v) || continue
        (best === nothing || isless(lp[best], v)) && (best = i)
    end
    return best
end

"""
    _theta_best_lp(chains, params; active_idx=nothing) -> Theta

Theta at the maximum-log-posterior draw, for diagnostics explicitly
requiring a single model. Credible-band plots use pointwise draw summaries.
Falls back to `_theta_median` without a finite `:lp`.
"""
function _theta_best_lp(chains, params; active_idx = nothing)
    best = _best_lp_row(chains, active_idx)
    best === nothing && return _theta_median(chains, params; active_idx = active_idx)
    return _theta_from_chain_row(chains, params, best)
end

"""
    _has_astrom_orbit(params, k) -> Bool

Whether slot `k` carries an astrometric orbit (inc, Ω). A per-companion
astrometry figure has nothing to draw for any other slot -- an RV-only
companion threw inside `planet_inc`, or duplicated the K1 figure.
"""
_has_astrom_orbit(params, k::Int) =
    1 <= k <= length(params.layout.planet_blocks) && has_AS(params.layout.planet_blocks[k])

"""
    _planet_draw(chains, params, planet_idx; bf_cutoff) -> (theta, pool) or nothing

The draw a per-companion figure pictures, and the pool its posterior fan
samples: the draws in which companion `planet_idx` EXISTS, cut to the
best-fit cluster (`_top_lp_draw_pool`), and median parameters with their modal
active set attached. `nothing` when a trans-dim chain never has the
companion active -- the figure has nothing to show.

A companion with low occupancy can miss the global best-fit cluster; the
pool then stays the draws in which it exists, rather than falling back to
all draws, most of which would carry it parked.
"""
function _planet_draw(chains, params, planet_idx::Int; bf_cutoff::Real)
    tdc = _td_cols(chains, params)
    present = _planet_present_idx(chains, params, planet_idx; tdc = tdc)
    isempty(present) && return nothing
    pool = _sorted_intersect(present, _top_lp_draw_pool(chains; bf_cutoff = bf_cutoff))
    isempty(pool) && (pool = present)
    return _theta_median(chains, params; active_idx = pool), pool
end

"""
    _orbit_period_days(theta, k) -> P_days

Convenience: orbital period of planet `k` in days, parametrization-
aware (handles `:a_driven` mode where the period is derived from a).
"""
@inline _orbit_period_days(theta::Theta, k::Int) = planet_P(theta, k)

"""
    _has_relastrom(data, planet_idx) -> Bool

Whether companion `planet_idx` has relative-astrometry rows. Without them the
sky-plane figures draw the star's reflex (what IAD/GOST/HGCA measure), not the
companion's relative orbit, which no data constrain on the sky.
"""
_has_relastrom(data, planet_idx::Int) =
    data.relastrom !== nothing && any(==(planet_idx), data.relastrom.planet_idx)

"""
    _sky_offset(orb, t, M_sec) -> (Δra*, Δdec)

Sky-plane offset [mas] at `t`: the companion relative to the star when
`M_sec === nothing`, else the star's reflex about the barycentre
(`star_reflex_offset`, as the `astrometry_model` sky panel draws it).
"""
@inline _sky_offset(orb, t::Real, ::Nothing) = relastrom_offset(orb, t)
@inline _sky_offset(orb, t::Real, M_sec::Real) = star_reflex_offset(orb, t, M_sec)

"""
    _trace_orbit(orb, t_start, P; n_pts=400, M_sec=nothing) -> (Δra, Δdec)

Sample the sky-plane offset over one full orbital period starting at
`t_start` (BJD): the companion's relative orbit, or the star's reflex when
`M_sec` is given (`_sky_offset`). Returns vectors of (mas, mas).
"""
function _trace_orbit(orb, t_start::Real, P::Real; n_pts::Int = 400,
                      M_sec = nothing)
    ts = collect(range(t_start, t_start + P; length = n_pts))
    Δra  = Vector{Float64}(undef, n_pts)
    Δdec = Vector{Float64}(undef, n_pts)
    @inbounds for (i, t) in enumerate(ts)
        r, d = _sky_offset(orb, t, M_sec)
        Δra[i]  = r
        Δdec[i] = d
    end
    return Δra, Δdec, ts
end

"""
    _orbit_phase_at(t, t_peri, P) -> phase ∈ [0, 1)

Phase of the orbit at time t, with phase 0 at periastron. Wraps to
[0, 1). Used to colour-code RV epochs by where the companion is in
its orbit.
"""
@inline function _orbit_phase_at(t::Real, t_peri::Real, P::Real)
    return mod((t - t_peri) / P, 1.0)
end

# Axis labels of the astrometric angle axes, as functions of the unit string
# ("mas", "μas", "mas/yr", "μas/yr") `_angle_units!` settles on.
_sky_xlabel(u) = rich("ΔRA·cos δ ($u)")
_sky_ylabel(u) = "Δδ ($u)"
_abscissa_label(u) = "abscissa residual ($u)"
_sep_label(u) = "Separation ($u)"
_dsep_label(u) = "Δρ ($u)"
_dmu_ra_label(u) = rich("Δμ", subscript("α*"), " ($u)")
_dmu_dec_label(u) = rich("Δμ", subscript("δ"), " ($u)")
_reflex_ra_label(u) = rich("μ", subscript("α*"), " reflex ($u)")
_reflex_dec_label(u) = rich("μ", subscript("δ"), " reflex ($u)")

"""
    _sky_units!(ax)

Unit for a sky-plane axis: x and y share one, read from the final limits.
"""
_sky_units!(ax) = _angle_units!((ax, :x, _sky_xlabel), (ax, :y, _sky_ylabel))

"""
    _flip_xaxis!(ax)

Flip the x-axis so values increase to the left (standard RA convention
for sky-plane plots).
"""
function _flip_xaxis!(ax)
    ax.xreversed = true
    return nothing
end

"""
    _sky_limits!(ax, xlo, xhi, ylo, yhi)

Frame a sky-plane axis and keep East to the left.

`limits!(ax, xlo, xhi, ...)` is not enough after `_flip_xaxis!`: Makie reads the
ORDER of the x limits as the direction of the axis, so low-to-high sets
`xreversed = false` and undoes the flip without a word. The epoch-astrometry
orbit was drawn mirrored that way. Passing them high-to-low is what Makie
takes as "reversed".
"""
function _sky_limits!(ax, xlo::Real, xhi::Real, ylo::Real, yhi::Real)
    limits!(ax, max(xlo, xhi), min(xlo, xhi), ylo, yhi)
    return nothing
end

"""
    _orbit_square(x_t, y_t, orbit_frame) -> (xlo, xhi, ylo, yhi)

The square a sky panel may not grow beyond: centred on the orbit track
`(x_t, y_t)` and the barycentre it circles, `orbit_frame` times their extent on
a side.

An abscissa far noisier than the orbit is large -- Hipparcos beside a sub-mas
orbit -- otherwise sets the frame, and the orbit the figure exists to show
shrinks to a speck among error bars. Capping the frame here keeps the orbit
large and lets those measurements run off the edge.
"""
function _orbit_square(x_t, y_t, orbit_frame::Real)
    xlo, xhi = min(minimum(x_t), 0.0), max(maximum(x_t), 0.0)
    ylo, yhi = min(minimum(y_t), 0.0), max(maximum(y_t), 0.0)
    half = orbit_frame * max(xhi - xlo, yhi - ylo, 1e-9) / 2
    cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
    return (cx - half, cx + half, cy - half, cy + half)
end

"""
    _sky_motion_arrow!(ax, p1, p2, span)

The sense of motion on a sky panel: an arrow from `p1` toward `p2`, two points
a short step apart on the orbit, sized to a panel `span` across. Call it LAST,
so it lies over the abscissa lines and markers rather than under them, and its
head is large enough to pick out among them.

Nothing is drawn when the two points coincide -- zero reflex mass, an SB2 whose
light ratio equals its mass ratio: no motion, so no arrow, not a NaN one.
"""
function _sky_motion_arrow!(ax, p1, p2, span::Real)
    d = (p2[1] - p1[1], p2[2] - p1[2])
    h = hypot(d...)
    h > 0 || return nothing
    s = 0.07 * span / h
    return arrows2d!(ax, [Point2f(p1[1], p1[2])], [Vec2f(s * d[1], s * d[2])];
                     color = NEREUS_COLORS.model, shaftwidth = 3.5,
                     tipwidth = 24, tiplength = 26)
end

_check_orbit_frame(orbit_frame) = orbit_frame >= 1 || throw(ArgumentError(
    "orbit_frame is the most a sky panel may span, in orbit extents, and must " *
    "be at least 1 or the orbit itself is cut; got $orbit_frame"))


# =====================================================================
# 1. Sky-plane orbit overlay
# =====================================================================

# Common physical epochs for the posterior sky coordinates and projected data.
function _sky_posterior(chains, params, data, idx, planet, times; reflex=false)
    _posterior_summary(chains, params, idx) do theta
        orb, Ms = _planet_orbit(theta,planet,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        xy = [_sky_offset(orb,t,reflex ? Ms : nothing) for t in times]
        return (; x=first.(xy), y=last.(xy))
    end
end

# Joint modes of the panel's retained credible draws. Reuse the RV fold's
# KDE valley rule in log period, inclination, and a contiguous circular node
# chart. Count joint memberships rather than choosing each marginal's winner:
# the independently largest marginals need not describe any posterior mode.
function _sky_orbit_mode(chains, params, idx, planet)
    tdc,cols = _td_cols(chains,params),_chain_cols(chains,params)
    # The full credible pool may be large; retain coordinates, never Thetas.
    valid,P,inc,node = Int[],Float64[],Float64[],Float64[]
    for i in idx
        theta = _theta_from_chain_row(chains,params,i; tdc,cols)
        row = _posterior_value(theta) do draw
            p = Float64(planet_P(draw,planet))
            p > 0 || return nothing
            return (; coordinates=[p,planet_inc(draw,planet),planet_Omega(draw,planet)])
        end
        row === nothing && continue
        p,iota,omega = row.coordinates
        push!(valid,i); push!(P,p); push!(inc,iota); push!(node,omega)
    end
    isempty(valid) && throw(ArgumentError("no finite sky-orbit parameters to plot"))
    node = circular_contiguous(node; period=2π)
    labels = [_posterior_mode_partition(x).labels for x in (log.(P),inc,node)]
    joint = collect(zip(labels...))
    modes = unique(joint)
    winner = modes[argmax([count(==(m),joint) for m in modes])]
    mask = joint .== Ref(winner)
    info = Dict{String,Any}("multimodal"=>length(modes)>1,"n_modes"=>length(modes),
        "fraction_used"=>count(mask)/length(valid),
        "P_range_used"=>collect(quantile(P[mask],(0.025,0.975))),
        "inc_range_used"=>rad2deg.(collect(quantile(inc[mask],(0.025,0.975)))),
        "Omega_range_used"=>rad2deg.(collect(quantile(node[mask],(0.025,0.975)))))
    name = @sprintf("P=%.1f d, i=%.1f°, Ω=%.1f°",median(P[mask]),
                    rad2deg(median(inc[mask])),mod(rad2deg(median(node[mask])),360))
    @info "Sky orbit K$planet: dominant mode ($name), $(round(100*info["fraction_used"]; digits=1))% of panel draws"
    return (; idx=valid[mask], info)
end

# Select a physical medoid WITHIN the dominant joint mode. A unimodal panel
# keeps its existing summary and therefore exactly its previous medoid. Only
# the common orbit grid enters the score, never observation/marker epochs.
_sky_medoid(chains,params,data,ps,planet,times; reflex=false) =
    _sky_medoid(chains,params,data,ps,planet,times,ps.draw_idx; reflex)

function _sky_medoid(chains, params, data, ps, planet, times, pool; reflex=false)
    isempty(ps.draw_idx) && return nothing
    # As in the RV fold, detect modes before fan thinning: even a seven-draw
    # fan must use the full credible pool's dominant mode and report its share.
    mode = _sky_orbit_mode(chains,params,pool,planet)
    candidates = _sorted_intersect(ps.draw_idx,mode.idx)
    isempty(candidates) && (candidates = _fold_draws(mode.idx,length(ps.draw_idx),MersenneTwister(1)))
    centre = mode.info["multimodal"] ?
        _sky_posterior(chains,params,data,candidates,planet,times; reflex) : ps
    tdc,cols = _td_cols(chains,params),_chain_cols(chains,params)
    best,score = nothing,Inf
    for i in centre.draw_idx
        theta = _theta_from_chain_row(chains,params,i; tdc,cols)
        orb,Ms = _planet_orbit(theta,planet,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        distance = 0.0
        for (j,t) in enumerate(times)
            x,y = _sky_offset(orb,t,reflex ? Ms : nothing)
            distance += abs2(x-centre.bands.x.median[j])+abs2(y-centre.bands.y.median[j])
        end
        if distance < score
            best = (; theta,orb,M_sec=Ms,draw_idx=i,mode=mode.info)
            score = distance
        end
    end
    return best
end

# Trace a complete ellipse with smooth sampling even near a high-e periastron.
function _sky_track_times(orb, P, n)
    tp,e = PlanetOrbits.periastron(orb),PlanetOrbits.eccentricity(orb)
    return [tp+P/2π*(E-e*sin(E)) for E in range(0,2π; length=n)]
end

# Unwrap each draw continuously on the same time grid and choose its angular
# branch once. This prevents a 359/1-degree family from acquiring a 180-degree median.
function _relastrom_posterior(chains,params,data,idx,planet,times)
    tdc,cols = _td_cols(chains,params),_chain_cols(chains,params)
    starts,valid = Float64[],Int[]
    for i in idx
        theta = _theta_from_chain_row(chains,params,i; tdc,cols)
        first_pa = _posterior_value(theta) do draw
            orb,_ = _planet_orbit(draw,planet,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
            return (; angle=[last(_sep_pa_from_offset(relastrom_offset(orb,minimum(times))...))])
        end
        first_pa === nothing && continue
        push!(starts,only(first_pa.angle)); push!(valid,i)
    end
    anchor = mod(rad2deg(atan(sum(sind,starts),sum(cosd,starts))),360)
    order = sortperm(times)
    _posterior_summary(chains,params,valid) do theta
        orb, _ = _planet_orbit(theta,planet,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        sd = [_sep_pa_from_offset(relastrom_offset(orb,t)...) for t in times]
        pa = last.(sd)
        prev = anchor
        for j in order
            pa[j] = prev + mod(pa[j]-prev+180,360)-180
            prev = pa[j]
        end
        return (; sep=first.(sd), pa)
    end
end

"""
    plot_orbit_skyplane(chains, params, data;
                        n_draws=100, planet_idx=1,
                        output=nothing, fmt=:png, figsize=(900, 900))

Sky-plane (ΔRA·cos δ, Δδ) overlay of the relative-astrometry data with
the medoid-draw orbit + a faint fan of `n_draws` posterior-sampled
orbits.

The host star sits at the origin (star glyph, which no other element of the
figure uses); the medoid draw's periastron is a red diamond. The x-axis is
reversed so RA increases to the LEFT (north up, east left convention).

A companion with no relAST rows has no measured relative orbit: the figure then
draws the star's reflex orbit (`star_reflex_offset`, barycentre at the origin),
the quantity IAD/GOST/HGCA measure, titled "Stellar reflex orbit". Either way
the axes are read in mas or μas from the final extent (`_sky_units!`).

Returns the `Figure`.
"""
@fontsizes function plot_orbit_skyplane(chains, params, data;
                              n_draws::Int = 0,        # no fan by default
                              planet_idx::Int = 1,
                              output::Union{Nothing, String} = nothing,
                              fmt::Symbol = :png,
                              save_pdf::Bool = false,
                              figsize = (900, 900),
                              bf_cutoff::Real = 5.0)
    relast = data.relastrom
    _has_astrom_orbit(params, planet_idx) || return Figure()   # no astrometric orbit
    # No relAST for this companion: the data measure the star's reflex, so
    # that is the orbit drawn (barycentre at the origin), not the relative one.
    reflex = !_has_relastrom(data, planet_idx)

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ga = fig[1, 1] = GridLayout()
        ax = Axis(ga[1, 1];
                   xlabel = _sky_xlabel("mas"),
                   ylabel = _sky_ylabel("mas"),
                   title = reflex ? "Stellar reflex orbit" : "",
                   aspect = DataAspect())
        _flip_xaxis!(ax)

        # The reference and the fan pool: draws in which this companion
        # exists, in the EMPEROR best-fit cluster (see `_planet_draw`). A
        # trans-dim slot that is never active has no orbit to draw.
        drawn = _planet_draw(chains, params, planet_idx; bf_cutoff = bf_cutoff)
        drawn === nothing && return Figure()
        theta_best, active_idx = drawn
        tdc = _td_cols(chains, params)
        cols = _chain_cols(chains, params)   # ONCE, not once per draw

        times = collect(range(data.t_ref, data.t_ref + planet_P(theta_best,planet_idx); length=600))
        idx = _fold_draws(active_idx, n_draws > 0 ? n_draws : 1000, MersenneTwister(1))
        ps = _sky_posterior(chains,params,data,idx,planet_idx,vcat(times,data.t_rv); reflex)

        # ---- 1. Posterior fan -------------------------------------
        if n_draws > 0
            draw_idx = ps.draw_idx
            for i in draw_idx
                theta = _theta_from_chain_row(chains, params, i; tdc = tdc, cols = cols)
                P = _orbit_period_days(theta, planet_idx)
                (isfinite(P) && P > 0) || continue
                M_pri = astrom_M_pri(theta)
                plx   = astrom_plx(theta)
                try
                    orb, Ms = Nereus._planet_orbit(theta, planet_idx,
                                                    M_pri, plx, data.t_ref)
                    xy = [_sky_offset(orb,t,reflex ? Ms : nothing) for t in times]
                    Δra, Δdec = first.(xy), last.(xy)
                    lines!(ax, Δra, Δdec;
                            color = (NEREUS_COLORS.ci, 0.15),
                            linewidth = 0.8)
                catch
                    # Skip degenerate samples (e>1 etc.)
                end
            end
        end

        # Choose on the common panel grid, then close the selected draw's own
        # orbit. Coordinate-wise medians need not lie on any Keplerian ellipse.
        medoid = _sky_medoid(chains,params,data,ps,planet_idx,times,active_idx; reflex)
        track_t = _sky_track_times(medoid.orb,planet_P(medoid.theta,planet_idx),length(times))
        xy = [_sky_offset(medoid.orb,t,reflex ? medoid.M_sec : nothing) for t in track_t]
        Δra_m,Δdec_m = first.(xy),last.(xy)
        orbit_xspan = maximum(Δra_m)-minimum(Δra_m)
        orbit_yspan = maximum(Δdec_m)-minimum(Δdec_m)
        lines!(ax,Δra_m,Δdec_m; color=NEREUS_COLORS.model,linewidth=2.5,
               label=reflex ? "Stellar reflex (medoid draw)" : "Orbit")
        tp = PlanetOrbits.periastron(medoid.orb)
        periastron_pos = _sky_offset(medoid.orb,tp,reflex ? medoid.M_sec : nothing)

        plotted_inst_obs = false
        if n_rv(data) > 0
            t_obs = data.t_rv
            t_min,t_max = extrema(t_obs)
            for (i,ins) in enumerate(params.config.instruments.rv_names)
                mask = data.rv_inst .== i
                any(mask) || continue
                t_i = t_obs[mask]
                points = [_sky_offset(medoid.orb,t,reflex ? medoid.M_sec : nothing) for t in t_i]
                scatter!(ax,first.(points),last.(points);
                    color=t_i .- t_min,colormap=NEREUS_CMAP,colorrange=(0,t_max-t_min),
                    marker=sky_inst_marker(i),markersize=11,strokewidth=1.0,strokecolor=:black,
                    label=_inst_display(ins) => _time_legend_style(t_i .- t_min))
            end
            Colorbar(ga[1,2]; colormap=NEREUS_CMAP,limits=(0,t_max-t_min),
                     label="BJD - $(round(Int,t_min)) (d)")
            plotted_inst_obs = true
        end

        # ---- 5. relAST data points — drawn AFTER the RV-epoch markers:
        # the companion barely moves over the RV baseline, so dozens of
        # projected RV epochs pile up exactly where the (few) relAST
        # measurements sit and bury them (IAD/GOST-only targets have no
        # sky-plane points to overlay).
        if relast !== nothing
            mask = relast.planet_idx .== planet_idx
            if any(mask)
                r_obs  = relast.ra_off[mask]
                d_obs  = relast.dec_off[mask]
                σr     = relast.ra_err[mask]
                σd     = relast.dec_err[mask]

                for g in _relast_plot_groups(relast, findall(mask))
                    sel = g.indices
                    errorbars!(ax, r_obs[sel], d_obs[sel], σr[sel];
                                direction = :x, color = g.color, linewidth = ERRBAR_LW)
                    errorbars!(ax, r_obs[sel], d_obs[sel], σd[sel];
                                direction = :y, color = g.color, linewidth = ERRBAR_LW)
                    scatter!(ax, r_obs[sel], d_obs[sel]; color = g.color, marker = g.marker,
                              markersize = 16, strokewidth = 1.8,
                              strokecolor = :black, label = g.label)
                end
            end
        end

        # ---- 6. Periastron (drawn AFTER data so it stays on top) --
        if periastron_pos !== nothing
            Δra_p, Δdec_p = periastron_pos
            scatter!(ax, [Δra_p], [Δdec_p];
                      color = NEREUS_COLORS.marker, marker = :diamond,
                      markersize = 20, strokewidth = 1.5,
                      strokecolor = :black,
                      label = "Periastron")
        end

        # ---- 6. Host star (relative orbit) / barycentre (reflex) at origin
        scatter!(ax, [0.0], [0.0];
                  color = NEREUS_COLORS.marker, marker = :star5,
                  markersize = 22, strokewidth = 1.5,
                  strokecolor = :black,
                  label = reflex ? "Barycentre" : "Host star")

        _inside_legend!(ax; labelsize = _fs(:legendsize, 13), nbanks = 2)

        # The sky-plane axis uses DataAspect() (equal RA/Dec so the orbit is
        # geometrically true); on a wide-short orbit a square frame then wastes
        # vertical space and stretches the colorbar. Size the figure to the
        # orbit's own aspect so the panel fills the frame. Colorbar (~190 px) and
        # the axis decorations add fixed margins.
        if orbit_xspan > 0 && orbit_yspan > 0
            pw = 720.0
            ph = clamp(pw * orbit_yspan / orbit_xspan, 200.0, 720.0)
            resize!(fig.scene, round(Int, pw + 190), round(Int, ph + 150))
        end

        _sky_units!(ax)

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models",
                        "orbit_skyplane_K$planet_idx.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 1b. Hipparcos IAD along-scan residual diagnostic
# =====================================================================

"""
    plot_iad_residuals(chains, params, data;
                        output=nothing, fmt=:png,
                        figsize=(1000, 800), bf_cutoff=10.0)

Two-panel along-scan residual diagnostic for intermediate astrometry
(Hipparcos IAD, Gaia DR4 epoch astrometry).

For each transit `j`:
  residual_j = abscissa_j  −  Δη_orbit_j(θ)  −  ϖ(θ)·f_ϖ,j  −  X_jᵀ q_opt

Evaluate this for every retained draw, with its own active companions,
parallax and fitted catalogue correction `q_opt`, through `_iad_oc`.
The plotted residual is the pointwise median; χ²/N summarizes the same
draws' marginalized likelihood statistic. Per-transit `σ_j` is shown as
errorbars — the error the likelihood used, i.e. `√(σ_j² + s_m²)` when the
instrument carries a `sigma_iad_<name>` jitter, as RV error bars include
`sigma_<inst>`.

Panels:
  top    — residual vs ψ (scan position angle, rad)
  bottom — residual vs BJD

Multi-instrument aware: the marginalisation it subtracts is the same one
`iad_log_likelihood` performs — a shared (μα*, μδ) and one along-scan
zero point per instrument, the sampled parallax subtracted — so the
residuals shown are the residuals the fit actually sees. Instruments are
distinguished by marker shape; colour shows time in the scan-angle panel.

Returns the `Figure`. No-op (returns empty Figure) if `data.iad` is
nothing or has no more transits than the marginalisation has parameters
(4 for one instrument, 6 for two) — the likelihood's own requirement.
"""
@fontsizes function plot_iad_residuals(chains, params, data;
                             output::Union{Nothing, String} = nothing,
                             fmt::Symbol = :png,
                             save_pdf::Bool = false,
                             figsize = (1000, 800),
                             bf_cutoff::Real = 10.0)
    iad = data.iad
    iad === nothing && (return Figure())
    n = n_iad(iad)
    n_inst = n_iad_inst(iad)
    n_q = Nereus._iad_n_q(n_inst)
    n > n_q || (return Figure())

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ax_psi = Axis(fig[1, 1];
                       xlabel = "ψ (rad)",
                       ylabel = _abscissa_label("mas"))
        ax_t   = Axis(fig[2, 1];
                       xlabel = "BJD",
                       ylabel = _abscissa_label("mas"))

        pool = _top_lp_draw_pool(chains; bf_cutoff)
        ps = _posterior_summary(chains,params,_fold_draws(pool,1000,MersenneTwister(1))) do draw
            f = _iad_oc(draw,data)
            f === nothing && return nothing
            return (; oc=f.oc, sigma=f.σ, chi2=f.chi2)
        end
        resid, σs = ps.bands.oc.median, ps.bands.sigma.median

        # Marker shape carries the instrument; colour is already spent on time.
        _inst_marker = (:circle, :rect, :utriangle, :diamond, :cross, :star5)
        markers = [_inst_marker[mod1(m, length(_inst_marker))] for m in iad.inst]

        # Plot vs ψ
        errorbars!(ax_psi, iad.psi, resid, σs;
                    color = :black, linewidth = ERRBAR_LW)
        scatter!(ax_psi, iad.psi, resid;
                  color = iad.t .- minimum(iad.t),
                  colormap = NEREUS_CMAP,
                  colorrange = (0, maximum(iad.t) - minimum(iad.t)),
                  marker = markers,
                  markersize = 11, strokewidth = 1.0,
                  strokecolor = :black)
        hlines!(ax_psi, 0; color = :black, linestyle = :dash, linewidth = 1.5)

        # Plot vs t
        errorbars!(ax_t, iad.t, resid, σs;
                    color = :black, linewidth = ERRBAR_LW)
        scatter!(ax_t, iad.t, resid;
                  color = only(cool_pastel(1)),
                  marker = markers,
                  markersize = 11, strokewidth = 1.0,
                  strokecolor = :black)
        hlines!(ax_t, 0; color = :black, linestyle = :dash, linewidth = 1.5)

        # Summary statistics as a corner annotation (titles are not used
        # in Nereus plots; goodness-of-fit info goes in a small text box).
        rms = sqrt(sum(ps.bands.chi2.median) / n)
        text!(ax_psi, 0.02, 0.95;
               text = "χ²/N = $(round(rms^2; digits=2))",
               align = (:left, :top), space = :relative, fontsize = _fs(:annotationsize, 16))

        # Time is a third quantity only in the scan-angle panel.
        t_min_iad = minimum(iad.t); t_span_iad = maximum(iad.t) - t_min_iad
        Colorbar(fig[1, 2];
                  colormap = NEREUS_CMAP,
                  limits = (0.0, t_span_iad),
                  label = "BJD − $(round(Int, t_min_iad)) (d)",
                  labelsize = _fs(:labelsize, 16), ticklabelsize = _fs(:ticklabelsize, 14))

        _angle_units!([ax_psi, ax_t]; dims = :y, label = _abscissa_label)

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "iad_residuals.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 2. HGCA PM residuals with model curves
# =====================================================================

"""
    _cov_ellipse_pts(cx, cy, Σ; n_σ=1, n_pts=120) -> (xs, ys)

Generate an n-σ confidence ellipse for a 2×2 covariance matrix Σ
centered at (cx, cy). Eigen-decomposition of Σ gives the principal
axes; we sample a unit circle and rotate / scale.
"""
function _cov_ellipse_pts(cx::Real, cy::Real, Σ::AbstractMatrix;
                           n_σ::Real = 1, n_pts::Int = 120)
    e = eigen(Symmetric(Float64.(Σ)))
    λ1, λ2 = max(e.values[1], 1e-30), max(e.values[2], 1e-30)
    V = e.vectors
    θ = range(0, 2π; length = n_pts)
    a = n_σ * sqrt(λ1)
    b = n_σ * sqrt(λ2)
    xs = Vector{Float64}(undef, n_pts)
    ys = Vector{Float64}(undef, n_pts)
    @inbounds for i in 1:n_pts
        u = a * cos(θ[i])
        v = b * sin(θ[i])
        xs[i] = cx + V[1, 1] * u + V[1, 2] * v
        ys[i] = cy + V[2, 1] * u + V[2, 2] * v
    end
    return xs, ys
end

"""
    _hgca_mub(hgca, μra_mod, μdec_mod) -> (μb_ra, μb_dec, χ²) or nothing

The barycentric proper motion `hgca_log_likelihood` marginalizes, for the
model PMs `μ_mod` at the three HGCA epochs: `μ_b = A⁻¹v` with the per-epoch
2×2 covariances, and the marginalized χ² `Σ rᵀC⁻¹r − vᵀA⁻¹v`. `nothing` when
`A` is singular.
"""
function _hgca_mub(hgca, μra_mod, μdec_mod)
    A11 = 0.0; A12 = 0.0; A22 = 0.0; v1 = 0.0; v2 = 0.0; rCr = 0.0
    @inbounds for k in 1:3
        a = hgca.cov_ep[k][1, 1]; b = hgca.cov_ep[k][1, 2]; c = hgca.cov_ep[k][2, 2]
        detC = a * c - b * b
        detC > 0 || continue
        i11 = c / detC; i12 = -b / detC; i22 = a / detC
        rra = hgca.pmra[k] - μra_mod[k]; rdec = hgca.pmdec[k] - μdec_mod[k]
        rCr += i11 * rra * rra + 2 * i12 * rra * rdec + i22 * rdec * rdec
        v1  += i11 * rra + i12 * rdec
        v2  += i12 * rra + i22 * rdec
        A11 += i11; A12 += i12; A22 += i22
    end
    detA = A11 * A22 - A12 * A12
    detA > 0 || return nothing
    μb1 = ( A22 * v1 - A12 * v2) / detA
    μb2 = (-A12 * v1 + A11 * v2) / detA
    return μb1, μb2, rCr - (v1 * μb1 + v2 * μb2)
end

"""
    _g23h_mub(g23h, μra_mod, μdec_mod) -> (μb_ra, μb_dec) or nothing

The barycentric proper motion `g23h_log_likelihood` marginalizes, for the
model PMs at the five G23H epochs, under the full 10×10 covariance.
`nothing` when the covariance or the normal matrix is singular.
"""
function _g23h_mub(g23h, μra_mod, μdec_mod)
    cholΣ = cholesky(Symmetric(Matrix{Float64}(g23h.cov)); check = false)
    LinearAlgebra.issuccess(cholΣ) || return nothing
    r10 = Vector{Float64}(undef, 10)
    @inbounds for k in 1:5
        r10[2k - 1] = g23h.pmra[k]  - μra_mod[k]
        r10[2k    ] = g23h.pmdec[k] - μdec_mod[k]
    end
    Σinv_r = cholΣ \ r10
    X = zeros(10, 2)
    @inbounds for k in 1:5
        X[2k - 1, 1] = 1.0
        X[2k    , 2] = 1.0
    end
    Y = cholΣ \ X
    A11 = 0.0; A12 = 0.0; A22 = 0.0; v1 = 0.0; v2 = 0.0
    @inbounds for k in 1:5
        v1 += Σinv_r[2k - 1]; v2 += Σinv_r[2k]
        A11 += Y[2k - 1, 1]; A12 += Y[2k - 1, 2]; A22 += Y[2k, 2]
    end
    detA = A11 * A22 - A12 * A12
    detA > 0 || return nothing
    return (A22 * v1 - A12 * v2) / detA, (-A12 * v1 + A11 * v2) / detA
end

"""
    plot_pm_residuals(chains, params, data;
                       planet_idx=1, output=nothing, fmt=:png,
                       save_pdf=false, figsize=(1100, 900), bf_cutoff=10.0)

HGCA proper-motion residuals at the three catalogue epochs (Hipparcos /
Hipparcos–Gaia / Gaia): `Δμ = μ_obs − μ_model − μ_b` in α* (top) and δ
(bottom) vs BJD, with the per-epoch 1σ, and the marginalized χ² — the
fit's, not an approximation of it:

  - `μ_model` is `_hgca_model_pm`, the model `hgca_log_likelihood` uses
    (every active companion's reflex; the Hipparcos epoch a fit through the
    Hipparcos scans, the Gaia epoch one through the DR3 GOST window, the
    Hipparcos–Gaia epoch their positional difference), evaluated per draw
    in which companion `planet_idx` exists;
  - `μ_b` is the barycentric PM, analytically marginalized with the same
    2×2 within-epoch covariances as the likelihood.

The residuals are those of the whole model, so with several companions the
`K<k>` figures differ only through which draws have companion `k`.

Requires `data.hgca` to be non-`nothing`.
"""
@fontsizes function plot_pm_residuals(chains, params, data;
                            planet_idx::Int = 1,
                            output::Union{Nothing, String} = nothing,
                            fmt::Symbol = :png,
                            save_pdf::Bool = false,
                            figsize = (1100, 900),
                            bf_cutoff::Real = 10.0)
    hgca = data.hgca
    hgca === nothing && throw(ArgumentError(
        "plot_pm_residuals requires data.hgca (got nothing)"))
    _has_astrom_orbit(params, planet_idx) || return Figure()   # no astrometric orbit

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)

        labels = ("Hipparcos", "Hipparcos–Gaia", "Gaia")

        # The companion-present draw pool (see `_planet_draw`).
        drawn = _planet_draw(chains, params, planet_idx; bf_cutoff = bf_cutoff)
        drawn === nothing && return Figure()
        theta_med = first(drawn)

        idx = _fold_draws(last(drawn),1000,MersenneTwister(1))
        ps = _posterior_summary(theta -> _pm_catalogue_values(theta,data),chains,params,idx)
        res_ra, res_dec = ps.bands.hg_res_ra.median, ps.bands.hg_res_dec.median
        chi2_total = only(ps.bands.hg_chi2.median)
        med_ok = true
        ts_ep = collect(hgca.epochs)
        σ_ra_ep  = Float64[sqrt(hgca.cov_ep[k][1, 1]) for k in 1:3]
        σ_dec_ep = Float64[sqrt(hgca.cov_ep[k][2, 2]) for k in 1:3]

        ax_ra  = Axis(fig[1, 1];
                       ylabel = _dmu_ra_label("mas/yr"))
        ax_dec = Axis(fig[2, 1]; xlabel = "BJD",
                                   ylabel = _dmu_dec_label("mas/yr"))
        linkxaxes!(ax_ra, ax_dec)
        hidexdecorations!(ax_ra; grid = false, ticks = false)

        hlines!(ax_ra,  0; color = :black, linestyle = :dash, linewidth = 1)
        hlines!(ax_dec, 0; color = :black, linestyle = :dash, linewidth = 1)

        errorbars!(ax_ra, ts_ep, res_ra, σ_ra_ep;
                    color = :black, linewidth = ERRBAR_LW)
        scatter!(ax_ra, ts_ep, res_ra;
                  color = only(cool_pastel(1)),
                  markersize = 14, strokewidth = 1.0, strokecolor = :black)
        errorbars!(ax_dec, ts_ep, res_dec, σ_dec_ep;
                    color = :black, linewidth = ERRBAR_LW)
        scatter!(ax_dec, ts_ep, res_dec;
                  color = only(cool_pastel(1)),
                  markersize = 14, strokewidth = 1.0, strokecolor = :black)

        # Epoch labels offset from each point (anchored in data coords)
        for k in 1:3
            text!(ax_ra, ts_ep[k], res_ra[k];
                   text = " " * labels[k], align = (:left, :center),
                   fontsize = _fs(:annotationsize, 13))
        end

        # χ² annotation lower-left of top panel
        if med_ok
            text!(ax_ra, 0.02, 0.05;
                   text = "marginalized χ² = $(round(chi2_total; digits=2))",
                   align = (:left, :bottom), space = :relative, fontsize = _fs(:annotationsize, 14))
        end

        _angle_units!((ax_ra, :y, u -> _dmu_ra_label(u * "/yr")),
                      (ax_dec, :y, u -> _dmu_dec_label(u * "/yr")))

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models",
                        "hgca_pm_residuals_K$planet_idx.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 5. Relative astrometry — separation + PA vs time (sky-plane companion)
# =====================================================================

"""
    _sep_pa_from_offset(Δra, Δdec) -> (ρ, PA)

Convert RA/Dec offsets [mas] to (separation [mas], position angle [deg]).
PA measured from North (+δ) through East (+α*), in [0, 360).
"""
@inline function _sep_pa_from_offset(Δra::Real, Δdec::Real)
    ρ  = hypot(Δra, Δdec)
    PA = mod(atand(Δra, Δdec), 360.0)
    return ρ, PA
end

"""
    _sep_pa_errs(Δra, Δdec, σra, σdec, corr) -> (σ_ρ, σ_PA)

Linearized error propagation on the (Δra, Δdec)→(ρ, PA) transformation,
including the off-diagonal correlation. PA error in degrees.
"""
function _sep_pa_errs(Δra::Real, Δdec::Real,
                      σra::Real, σdec::Real, corr::Real)
    ρ2 = Δra*Δra + Δdec*Δdec
    ρ  = sqrt(ρ2)
    ρ < 1e-12 && return (hypot(σra, σdec), 360.0)
    # ∂ρ/∂α = α/ρ, ∂ρ/∂δ = δ/ρ
    σ_ρ2 = (Δra*σra)^2 / ρ2 + (Δdec*σdec)^2 / ρ2 +
            2 * Δra*Δdec * σra * σdec * corr / ρ2
    σ_ρ = sqrt(max(σ_ρ2, 0.0))
    # PA = atan2(α, δ): ∂PA/∂α = δ/ρ², ∂PA/∂δ = -α/ρ² (radians)
    σ_PA_rad2 = (Δdec * σra)^2 / ρ2^2 + (Δra * σdec)^2 / ρ2^2 -
                 2 * Δra * Δdec * σra * σdec * corr / ρ2^2
    σ_PA_deg = sqrt(max(σ_PA_rad2, 0.0)) * (180/π)
    return σ_ρ, σ_PA_deg
end

"""
    plot_relastrom_timeseries(chains, params, data;
                              n_draws=100, planet_idx=1,
                              output=nothing, fmt=:png, figsize=(1100, 900),
                              bf_cutoff=5.0)

Two-panel publication plot of the relative-astrometry data:
  top    — Separation ρ [mas] vs time
  bottom — Position angle [deg] vs time

Observed epochs drawn as data points with errorbars from RA/Dec
error propagation (including off-diagonal correlation). Posterior
median orbit traced as a solid line; `n_draws` posterior fan draws
shown as faint orchid lines.

Returns a `Figure`. No-op if `data.relastrom` is `nothing`.
"""
@fontsizes function plot_relastrom_timeseries(chains, params, data;
                                     n_draws::Int = 100,
                                     planet_idx::Int = 1,
                                     output::Union{Nothing, String} = nothing,
                                     fmt::Symbol = :png,
                                     save_pdf::Bool = false,
                                     figsize = (1100, 900),
                                     bf_cutoff::Real = 5.0)
    _has_astrom_orbit(params, planet_idx) || return Figure()   # no astrometric orbit
    relast = data.relastrom
    relast === nothing && return Figure()
    mask = relast.planet_idx .== planet_idx
    any(mask) || return Figure()

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ax_sep = Axis(fig[1, 1]; ylabel = _sep_label("mas"))
        ax_pa  = Axis(fig[2, 1]; xlabel = "BJD",
                                  ylabel = "PA (deg)")
        linkxaxes!(ax_sep, ax_pa)
        hidexdecorations!(ax_sep; grid = false, ticks = false)

        # Draws in which this companion exists, in the best-fit cluster, and
        # median parameters for phase coordinates (see `_planet_draw`).
        drawn = _planet_draw(chains, params, planet_idx; bf_cutoff = bf_cutoff)
        drawn === nothing && return Figure()
        theta_med, active_idx = drawn
        tdc = _td_cols(chains, params)
        cols = _chain_cols(chains, params)   # ONCE, not once per draw
        P_med = _orbit_period_days(theta_med, planet_idx)
        M_pri = astrom_M_pri(theta_med)
        plx   = astrom_plx(theta_med)

        # Time grid: 10% padding around data span
        t_obs = relast.t[mask]
        t_lo  = minimum(t_obs); t_hi = maximum(t_obs)
        span  = t_hi - t_lo
        t_grid = collect(range(t_lo - 0.10*span, t_hi + 0.10*span; length = 600))

        idx = _fold_draws(active_idx,n_draws > 0 ? n_draws : 1000,MersenneTwister(1))
        ps = _relastrom_posterior(chains,params,data,idx,planet_idx,t_grid)

        # --- Posterior fan ----------------------------------------------
        ndraw = min(n_draws, length(active_idx))
        if ndraw > 0
            draw_idx = ps.draw_idx
            for i in draw_idx
                theta = _theta_from_chain_row(chains, params, i; tdc = tdc, cols = cols)
                P = _orbit_period_days(theta, planet_idx)
                (isfinite(P) && P > 0) || continue
                try
                    orb, _ = Nereus._planet_orbit(theta, planet_idx,
                                                    astrom_M_pri(theta),
                                                    astrom_plx(theta),
                                                    data.t_ref)
                    sep_g = Vector{Float64}(undef, length(t_grid))
                    pa_g  = Vector{Float64}(undef, length(t_grid))
                    @inbounds for (k, t) in enumerate(t_grid)
                        r, d = relastrom_offset(orb, t)
                        sep_g[k], pa_g[k] = _sep_pa_from_offset(r, d)
                    end
                    prev = ps.bands.pa.median[1]
                    for k in eachindex(pa_g)
                        pa_g[k] = prev+mod(pa_g[k]-prev+180,360)-180
                        prev = pa_g[k]
                    end
                    lines!(ax_sep, t_grid, sep_g;
                            color = (NEREUS_COLORS.ci, 0.12), linewidth = 0.8)
                    lines!(ax_pa, t_grid, pa_g;
                            color = (NEREUS_COLORS.ci, 0.12), linewidth = 0.8)
                catch
                end
            end
        end

        lines!(ax_sep,t_grid,ps.bands.sep.median; color=NEREUS_COLORS.model,
                linewidth=2.0,label="Posterior median")
        lines!(ax_pa,t_grid,ps.bands.pa.median; color=NEREUS_COLORS.model,linewidth=2.0)

        # --- Observed data points + errorbars --------------------------
        ra_obs  = relast.ra_off[mask]
        dec_obs = relast.dec_off[mask]
        σ_ra    = relast.ra_err[mask]
        σ_dec   = relast.dec_err[mask]
        corr_v  = relast.corr[mask]
        sep_obs = similar(ra_obs); pa_obs = similar(ra_obs)
        σ_sep   = similar(ra_obs); σ_pa  = similar(ra_obs)
        for i in eachindex(ra_obs)
            sep_obs[i], pa_obs[i] = _sep_pa_from_offset(ra_obs[i], dec_obs[i])
            j = clamp(searchsortedlast(t_grid,t_obs[i]),1,length(t_grid))
            centre = ps.bands.pa.median[j]
            pa_obs[i] = centre+mod(pa_obs[i]-centre+180,360)-180
            σ_sep[i], σ_pa[i] = _sep_pa_errs(ra_obs[i], dec_obs[i],
                                              σ_ra[i], σ_dec[i], corr_v[i])
        end

        for g in _relast_plot_groups(relast, findall(mask))
            sel = g.indices
            for (ax, y, σ) in ((ax_sep, sep_obs, σ_sep), (ax_pa, pa_obs, σ_pa))
                errorbars!(ax, t_obs[sel], y[sel], σ[sel];
                            color = g.color, linewidth = ERRBAR_LW)
                scatter!(ax, t_obs[sel], y[sel]; color = g.color, marker = g.marker,
                          markersize = 11, strokewidth = 1.0, strokecolor = :black,
                          label = g.label)
            end
        end

        axislegend(ax_sep; position = :rt, framevisible = false,
                    labelsize = _fs(:legendsize, 14))

        _angle_units!([ax_sep]; dims = :y, label = _sep_label)

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models",
                        "relastrom_timeseries_K$planet_idx.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 6. Relative astrometry — sep/PA residuals (observed − median model)
# =====================================================================

"""
    plot_relastrom_residuals(chains, params, data;
                             planet_idx=1, output=nothing, fmt=:png,
                             figsize=(1100, 700), bf_cutoff=5.0)

Two-panel residual diagnostic for relative-astrometry epochs:
  top    — Δρ  = ρ_obs − ρ_med  vs BJD  [mas]
  bottom — ΔPA = PA_obs − PA_med vs BJD [deg, wrapped to (-180, 180]]

Posterior-median orbit is used to compute the model `ρ_med`, `PA_med`
at each observed epoch. Errorbars from per-epoch RA/Dec uncertainty
propagation. Dashed zero reference per panel.
"""
@fontsizes function plot_relastrom_residuals(chains, params, data;
                                    n_draws::Int = 100,
                                    planet_idx::Int = 1,
                                    output::Union{Nothing, String} = nothing,
                                    fmt::Symbol = :png,
                                    save_pdf::Bool = false,
                                    figsize = (1100, 700),
                                    bf_cutoff::Real = 5.0)
    _has_astrom_orbit(params, planet_idx) || return Figure()   # no astrometric orbit
    relast = data.relastrom
    relast === nothing && return Figure()
    mask = relast.planet_idx .== planet_idx
    any(mask) || return Figure()

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ax_sep = Axis(fig[1, 1]; ylabel = _dsep_label("mas"))
        ax_pa  = Axis(fig[2, 1]; xlabel = "BJD",
                                  ylabel = "ΔPA (deg)")
        linkxaxes!(ax_sep, ax_pa)
        hidexdecorations!(ax_sep; grid = false, ticks = false)

        # The companion-present draw pool and its phase coordinates.
        drawn = _planet_draw(chains, params, planet_idx; bf_cutoff = bf_cutoff)
        drawn === nothing && return Figure()
        theta_med = first(drawn)
        P_med = _orbit_period_days(theta_med, planet_idx)

        t_obs = relast.t[mask]
        ra_obs = relast.ra_off[mask]; dec_obs = relast.dec_off[mask]
        σ_ra = relast.ra_err[mask]; σ_dec = relast.dec_err[mask]
        corr_v = relast.corr[mask]

        idx = _fold_draws(last(drawn),n_draws > 0 ? n_draws : 1000,MersenneTwister(1))
        ps = _relastrom_posterior(chains,params,data,idx,planet_idx,t_obs)
        res_sep = fill(NaN, length(t_obs))
        res_pa  = fill(NaN, length(t_obs))
        σ_sep   = fill(0.0, length(t_obs))
        σ_pa    = fill(0.0, length(t_obs))
        for i in eachindex(t_obs)
            sep_o,pa_o = _sep_pa_from_offset(ra_obs[i],dec_obs[i])
            res_sep[i] = sep_o-ps.bands.sep.median[i]
            res_pa[i] = mod(pa_o-ps.bands.pa.median[i]+180,360)-180
            σ_sep[i],σ_pa[i] = _sep_pa_errs(ra_obs[i],dec_obs[i],σ_ra[i],σ_dec[i],corr_v[i])
        end

        hlines!(ax_sep, 0; color = :black, linestyle = :dash, linewidth = 1)
        hlines!(ax_pa, 0; color = :black, linestyle = :dash, linewidth = 1)
        for g in _relast_plot_groups(relast, findall(mask))
            sel = g.indices
            for (ax, y, σ) in ((ax_sep, res_sep, σ_sep), (ax_pa, res_pa, σ_pa))
                errorbars!(ax, t_obs[sel], y[sel], σ[sel];
                            color = g.color, linewidth = ERRBAR_LW)
                scatter!(ax, t_obs[sel], y[sel]; color = g.color, marker = g.marker,
                          markersize = 11, strokewidth = 1.0, strokecolor = :black,
                          label = g.label)
            end
        end
        axislegend(ax_sep; position = :rt, framevisible = false, labelsize = _fs(:legendsize, 14))

        _angle_units!([ax_sep]; dims = :y, label = _dsep_label)

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models",
                        "relastrom_residuals_K$planet_idx.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 7. G23H (Thompson+ 2026) per-epoch PM residuals
# =====================================================================

"""
    plot_g23h_residuals(chains, params, data;
                        output=nothing, fmt=:png, figsize=(1100, 800),
                        bf_cutoff=10.0)

Per-epoch proper-motion residuals for G23H (Thompson+ 2026) catalog
data. Five epochs: Hip, HG long-baseline, Gaia DR2, DR3-DR2, DR3.

  top    — Δμ_α* = μ_α*_obs − μ_α*_model  vs BJD   [mas/yr]
  bottom — Δμ_δ  = μ_δ_obs  − μ_δ_model  vs BJD   [mas/yr]

Model PM = `_g23h_model_pm`, the likelihood's own: fits through the
Hipparcos scans (`data.hip_scans`) and the DR2 / DR3 GOST windows, and the
Hipparcos→Gaia and DR3−DR2 positional differences between them. Errorbars
from the diagonal of the G23H 10×10 within-epoch covariance.
"""
@fontsizes function plot_g23h_residuals(chains, params, data;
                              output::Union{Nothing, String} = nothing,
                              fmt::Symbol = :png,
                              save_pdf::Bool = false,
                              figsize = (1100, 800),
                              bf_cutoff::Real = 10.0)
    g23h = data.g23h
    g23h === nothing && return Figure()

    epoch_names = ("Hip", "HG", "DR2", "DR3−DR2", "DR3")

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ax_ra  = Axis(fig[1, 1]; ylabel = _dmu_ra_label("mas/yr"))
        ax_dec = Axis(fig[2, 1]; xlabel = "BJD",
                                   ylabel = _dmu_dec_label("mas/yr"))
        linkxaxes!(ax_ra, ax_dec)
        hidexdecorations!(ax_ra; grid = false, ticks = false)

        # Draw pool used for the per-draw nuisance marginalizations below.
        theta_med = _theta_median(chains, params;
                                   active_idx = _top_lp_draw_pool(chains; bf_cutoff = bf_cutoff))
        M_pri = astrom_M_pri(theta_med)
        plx   = astrom_plx(theta_med)
        t_ref = data.t_ref

        ts = collect(g23h.epochs)
        μra_obs  = collect(g23h.pmra)
        μdec_obs = collect(g23h.pmdec)
        # Diagonal σs from the 10x10 covariance, ordering [pmra_k, pmdec_k]_k=1..5
        σ_ra  = [sqrt(g23h.cov[2k-1, 2k-1]) for k in 1:5]
        σ_dec = [sqrt(g23h.cov[2k,   2k  ]) for k in 1:5]

        # The likelihood's own model (`_g23h_model_pm`: every active, coupled
        # companion; GOST Mode B at DR3 when scan plans are supplied) and its
        # marginalized barycentric PM. This figure used the instantaneous
        # reflex at all five epochs, so its residuals were not the fit's
        # whenever GOST was in the fit.
        idx = _fold_draws(_top_lp_draw_pool(chains; bf_cutoff),1000,MersenneTwister(1))
        ps = _posterior_summary(theta -> _pm_catalogue_values(theta,data),chains,params,idx)
        res_ra, res_dec = ps.bands.g_res_ra.median, ps.bands.g_res_dec.median

        hlines!(ax_ra,  0; color = :black, linestyle = :dash, linewidth = 1)
        hlines!(ax_dec, 0; color = :black, linestyle = :dash, linewidth = 1)

        # Per-epoch marker so the 3 close-in-time Gaia epochs are
        # distinguishable. Time is already on the x axis.
        epoch_markers = (:circle, :rect, :utriangle, :diamond, :dtriangle)
        ax_ra_handles  = []
        for k in 1:5
            errorbars!(ax_ra, [ts[k]], [res_ra[k]], [σ_ra[k]];
                        color = :black, linewidth = ERRBAR_LW)
            h = scatter!(ax_ra, [ts[k]], [res_ra[k]];
                          color = only(cool_pastel(1)),
                          marker = epoch_markers[k],
                          markersize = 14, strokewidth = 1.0,
                          strokecolor = :black,
                          label = epoch_names[k])
            push!(ax_ra_handles, h)

            errorbars!(ax_dec, [ts[k]], [res_dec[k]], [σ_dec[k]];
                        color = :black, linewidth = ERRBAR_LW)
            scatter!(ax_dec, [ts[k]], [res_dec[k]];
                      color = only(cool_pastel(1)),
                      marker = epoch_markers[k],
                      markersize = 14, strokewidth = 1.0,
                      strokecolor = :black)
        end

        # Epoch legend in the top-right of the upper panel. Avoids the
        # per-point text-overlap at the Gaia cluster.
        axislegend(ax_ra; position = :rt, framevisible = false,
                    labelsize = _fs(:legendsize, 13), nbanks = 5,
                    orientation = :horizontal)

        _angle_units!((ax_ra, :y, u -> _dmu_ra_label(u * "/yr")),
                      (ax_dec, :y, u -> _dmu_dec_label(u * "/yr")))

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "g23h_residuals.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 8. Proper-motion-anomaly trajectory along GOST scan window
# =====================================================================

# The summed reflex PM that a release's five-parameter solution absorbs, fitted
# through the scans of `scans` inside its window `win`: `_catalogue_epoch`, the
# routine the HGCA and G23H likelihoods model their Gaia epochs with. `t` is
# the release's epoch (the proper motion does not depend on it).
function _dr_reflex_pm(orbs, Ms, scans, win, t::Real)
    μa = 0.0; μd = 0.0
    for j in eachindex(orbs)
        q = Nereus._catalogue_epoch(orbs[j], Ms[j], scans, win, Float64(t), Float64(t))
        μa += q[3]; μd += q[4]
    end
    return μa, μd
end

function _pm_catalogue_values(theta,data)
    fields = (;)
    for (key, cat, model, marginal) in ((:hg,data.hgca,_hgca_model_pm,_hgca_mub),
                                        (:g,data.g23h,_g23h_model_pm,_g23h_mub))
        cat === nothing && continue
        ra, dec = model(theta,cat,data,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        mb = marginal(cat,ra,dec)
        mb === nothing && return nothing
        corrected_ra = collect(cat.pmra) .- mb[1]
        corrected_dec = collect(cat.pmdec) .- mb[2]
        fields = merge(fields, (; (Symbol(key,"_",k) => v for (k,v) in
            ((:ra,collect(ra)),(:dec,collect(dec)),(:corrected_ra,corrected_ra),
             (:corrected_dec,corrected_dec),(:res_ra,corrected_ra .- ra),
             (:res_dec,corrected_dec .- dec)))...))
        key === :hg && (fields = merge(fields,(; hg_chi2=[mb[3]])))
    end
    return fields
end

function _pm_anomaly_summary(chains,params,data,idx,t_grid,dr_proj)
    _posterior_summary(chains,params,idx) do theta
        _, orbs, Ms = _iad_active_orbits(theta,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        pm = [mapreduce(j -> star_reflex_pm(orbs[j],t,Ms[j]),
                       (a,b) -> a .+ b, eachindex(orbs); init=(0.0,0.0)) for t in t_grid]
        proj = [_dr_reflex_pm(orbs,Ms,data.gost,d.win,d.t) for d in dr_proj]
        cat = _pm_catalogue_values(theta,data)
        cat === nothing && return nothing
        return merge((; ra=first.(pm), dec=last.(pm), proj_ra=Float64[first(p) for p in proj],
                        proj_dec=Float64[last(p) for p in proj]),cat)
    end
end

"""
    plot_pm_anomaly(chains, params, data;
                    n_draws=80, planet_idx=1,
                    output=nothing, fmt=:png, figsize=(1100, 900),
                    bf_cutoff=5.0)

Two-panel reflex proper-motion trajectory across the GOST scan window:
  top    — μ_α*_reflex(t) (mas/yr)   vs BJD
  bottom — μ_δ_reflex(t)  (mas/yr)   vs BJD

Pointwise posterior-median curve and the 16-84% band of the same
`n_draws` posterior draws. Curve and band are the same quantity -- the summed reflex
of every companion the likelihood couples to the astrometry -- drawn among
the draws in which companion `planet_idx` exists. HGCA / G23H observed PMs
at their tabulated epochs, less the barycentric PM each likelihood
marginalizes (`_hgca_mub`, `_g23h_mub`), beside open markers for the
likelihood's own model at those epochs (`_hgca_model_pm`, `_g23h_model_pm`: fits
through the Hipparcos scans and the Gaia windows, and their positional
differences -- not points on the instantaneous curve).

Gaia DR2 and DR3 as GOST projects them: the reflex PM each release's
five-parameter solution absorbs, fitted through the scans inside that
release's window (`GAIA_DR2_WINDOW`, `GAIA_DR3_WINDOW`) -- a circle at
J2015.5 and a square at J2016.0, each in its own colour, at the posterior median
with the 16-84% of the posterior draws as its bar. Each window is shaded in
its release's colour; every planned scan is rugged along the bottom.

Requires `data.gost`.
"""
@fontsizes function plot_pm_anomaly(chains, params, data;
                          n_draws::Int = 80,
                          planet_idx::Int = 1,
                          output::Union{Nothing, String} = nothing,
                          fmt::Symbol = :png,
                          save_pdf::Bool = false,
                          figsize = (1100, 900),
                          bf_cutoff::Real = 5.0)
    _has_astrom_orbit(params, planet_idx) || return Figure()   # no astrometric orbit
    gost = data.gost
    gost === nothing && return Figure()

    with_theme(nereus_theme()) do
        fig = Figure(; size = figsize)
        ax_ra  = Axis(fig[1, 1]; ylabel = _reflex_ra_label("mas/yr"))
        ax_dec = Axis(fig[2, 1]; xlabel = "BJD",
                                   ylabel = _reflex_dec_label("mas/yr"))
        linkxaxes!(ax_ra, ax_dec)
        hidexdecorations!(ax_ra; grid = false, ticks = false)

        # Draws in which this companion exists, in the best-fit cluster, and
        # phase coordinates; the plotted quantities summarize the draws below.
        drawn = _planet_draw(chains, params, planet_idx; bf_cutoff = bf_cutoff)
        drawn === nothing && return Figure()
        theta_med, active_idx = drawn
        tdc = _td_cols(chains, params)
        cols = _chain_cols(chains, params)   # ONCE, not once per draw

        # Gaia DR2 and DR3 as GOST projects them, each through the scans of
        # its own window: GOST plans the whole mission (the fetcher's default
        # runs to 2025), and neither catalogue was fitted to all of it. The fit
        # is the likelihood's own (`_dr_reflex_pm` → `_catalogue_epoch`). A
        # release with fewer than five scans in its window is left out.
        pal = cool_pastel(2)
        dr_proj = [(label = "Gaia DR2 (GOST)", win = GAIA_DR2_WINDOW,
                    t = mjd_to_bjd(jyear_to_mjd(2015.5)), color = pal[1], marker = :circle),
                   (label = "Gaia DR3 (GOST)", win = GAIA_DR3_WINDOW,
                    t = mjd_to_bjd(jyear_to_mjd(2016.0)), color = pal[2], marker = :rect)]
        filter!(d -> Nereus._n_in_window(gost.t, d.win) >= 5, dr_proj)

        # Dense time grid spanning all astrometric epochs (Hip + Gaia +
        # GOST + relAST) so the model curve is shown wherever a data
        # point is plotted, not just inside the GOST window.
        t_min_data = minimum(gost.t); t_max_data = maximum(gost.t)
        if data.hgca !== nothing
            t_min_data = min(t_min_data, minimum(data.hgca.epochs))
            t_max_data = max(t_max_data, maximum(data.hgca.epochs))
        end
        if data.g23h !== nothing
            t_min_data = min(t_min_data, minimum(data.g23h.epochs))
            t_max_data = max(t_max_data, maximum(data.g23h.epochs))
        end
        if data.relastrom !== nothing
            t_min_data = min(t_min_data, minimum(data.relastrom.t))
            t_max_data = max(t_max_data, maximum(data.relastrom.t))
        end
        pad = 0.05 * (t_max_data - t_min_data)
        t_grid = collect(range(t_min_data - pad, t_max_data + pad; length = 800))

        idx = _fold_draws(active_idx,n_draws > 0 ? n_draws : 1000,MersenneTwister(1))
        ps = _pm_anomaly_summary(chains,params,data,idx,t_grid,dr_proj)
        for (ax,ci) in ((ax_ra,ps.bands.ra),(ax_dec,ps.bands.dec))
            band!(ax,t_grid,ci.lo1,ci.hi1; color=(NEREUS_COLORS.ci,CI_ALPHA_2SIGMA))
            lines!(ax,t_grid,ci.median; color=NEREUS_COLORS.model,linewidth=2.0,label="Posterior median")
        end

        # --- Release windows + scan epochs ----------------------------
        # Each Gaia release's window, shaded in its colour: the scans its
        # projection below is fitted through. The full span of the scan plan
        # is no catalogue's window, so it is not shaded. Every planned scan is
        # rugged on both panels.
        for d in dr_proj, ax in (ax_ra, ax_dec)
            w = Nereus._window_on(d.win, gost.t)   # the window on the BJD axis
            vspan!(ax, w[1], w[2]; color = (d.color, 0.22))
        end
        vlines!(ax_ra, gost.t; ymin = 0.0, ymax = 0.05,
                 color = (NEREUS_COLORS.pm_marker, 0.8), linewidth = 0.8,
                 label = "GOST scans ($(length(gost.t)))")
        vlines!(ax_dec, gost.t; ymin = 0.0, ymax = 0.05,
                 color = (NEREUS_COLORS.pm_marker, 0.8), linewidth = 0.8)

        # Catalogue points remove each draw's own barycentric solution.
        function _overlay!(ts, μra_obs, μdec_obs, σ_ra, σ_dec, μra_mod, μdec_mod, mb,
                           color, marker, label)
            μb1, μb2 = mb === nothing ? (0.0, 0.0) : mb[1:2]
            for (ax, obs, σ, mod, μb) in ((ax_ra, μra_obs, σ_ra, μra_mod, μb1),
                                          (ax_dec, μdec_obs, σ_dec, μdec_mod, μb2))
                errorbars!(ax, ts, obs .- μb, σ; color = :black, linewidth = ERRBAR_LW)
                scatter!(ax, ts, obs .- μb; color = color, marker = marker,
                         markersize = 13, strokewidth = 1.0, strokecolor = :black,
                         label = ax === ax_ra ? label : nothing)
                scatter!(ax, ts, collect(mod); color = (:white, 0.0), marker = marker,
                         markersize = 13, strokewidth = 1.5, strokecolor = color,
                         label = ax === ax_ra ? "$label model" : nothing)
            end
        end
        pal_cat = cool_pastel(2)
        if data.hgca !== nothing
            hg = data.hgca
            _overlay!(collect(hg.epochs), ps.bands.hg_corrected_ra.median, ps.bands.hg_corrected_dec.median,
                [sqrt(hg.cov_ep[k][1,1]) for k in 1:3], [sqrt(hg.cov_ep[k][2,2]) for k in 1:3],
                ps.bands.hg_ra.median, ps.bands.hg_dec.median, nothing, pal_cat[1], :diamond, "HGCA")
        end
        if data.g23h !== nothing
            g = data.g23h
            _overlay!(collect(g.epochs), ps.bands.g_corrected_ra.median, ps.bands.g_corrected_dec.median,
                [sqrt(g.cov[2k-1,2k-1]) for k in 1:5], [sqrt(g.cov[2k,2k]) for k in 1:5],
                ps.bands.g_ra.median, ps.bands.g_dec.median, nothing, pal_cat[2], :utriangle, "G23H")
        end
        for (w,d) in enumerate(dr_proj)
            for (ax,ci) in ((ax_ra,ps.bands.proj_ra),(ax_dec,ps.bands.proj_dec))
                v,lo,hi = ci.median[w],ci.lo1[w],ci.hi1[w]
                errorbars!(ax,[d.t],[v],[v-lo],[hi-v]; color=d.color,linewidth=2.5)
                scatter!(ax,[d.t],[v]; color=d.color,marker=d.marker,markersize=11,
                         strokewidth=1.0,strokecolor=:black,label=ax===ax_ra ? d.label : nothing)
            end
        end

        axislegend(ax_ra; position = :rt, framevisible = false, labelsize = _fs(:legendsize, 14))

        _angle_units!((ax_ra, :y, u -> _reflex_ra_label(u * "/yr")),
                      (ax_dec, :y, u -> _reflex_dec_label(u * "/yr")))

        if output !== nothing
            mkpath(joinpath(output, "models"))
            _save_plot(joinpath(output, "models", "pm_anomaly_K$planet_idx.$fmt"), fig;
                        save_pdf=save_pdf, px_per_unit=3)
        end
        return fig
    end
end


# =====================================================================
# 9. Epoch astrometry on the sky — abscissae along their scan axes
# =====================================================================

# Default normal-point gap (days) of the epoch-astrometry figures: one line per
# Gaia field-of-view transit (its 8-9 CCDs within ~40 s; the next transit is
# 106.5 min later) and per Hipparcos satellite orbit. `normal_point_gap = 0`
# draws every abscissa.
const IAD_NORMAL_POINT_GAP = 0.01

"""
    _iad_normal_points(iad, e, gap; psi_tol=1e-3) -> NamedTuple

Group along-scan residuals `e` into normal points: consecutive transits of
the SAME instrument, at the SAME scan angle (within `psi_tol` radians of the
previous one), no more than `gap` days apart.

`gap <= 0` groups nothing: every record is its own point (no display binning).

For Gaia that is one field-of-view transit — the 8-9 CCD abscissae read
within ~40 s at an identical ψ; the next FoV transit is 106.5 min later, so
any `gap` between ~1 and ~60 min gives the same grouping. A Hipparcos IAD
record is already one abscissa per satellite orbit, so its groups are
singletons and a normal point IS the abscissa.

The scan-angle condition is not decoration: a weighted mean of residuals
measured along DIFFERENT directions is not a residual along any of them, so
a group never spans a change of ψ, whatever `gap` is.

The default `psi_tol` is that of one Gaia transit. Hipparcos reductions that
list several records per satellite orbit give them scan angles a few 1e-3 rad
apart; `psi_tol = 0.02` (1.1°) bins those into one point per orbit, at a cost
of `1 - cos(0.02)` = 2e-4 of the residual, and still never joins two genuinely
different scan directions.

Each normal point is the inverse-variance weighted mean residual with its
formal error `1/√Σσ⁻²`, at the weighted mean epoch, along the weighted mean
scan direction `u = (sin ψ, cos ψ)`. `σ` is the per-abscissa error to weight
by -- the reported one by default, `_iad_oc(...).σ` to include a fitted jitter.
"""
function _iad_normal_points(iad, e::AbstractVector, gap::Real; psi_tol::Real = 1e-3,
                            σ::AbstractVector = iad.abscissa_err, theta = nothing)
    n = length(e)
    ord = sortperm(collect(zip(iad.inst, iad.t)))
    groups = Vector{Vector{Int}}()
    for j in ord
        if !isempty(groups)
            k = groups[end][end]
            if gap > 0 && iad.inst[j] == iad.inst[k] && iad.t[j] - iad.t[k] <= gap &&
               abs(rem2pi(iad.psi[j] - iad.psi[k], RoundNearest)) < psi_tol
                push!(groups[end], j)
                continue
            end
        end
        push!(groups, [j])
    end
    m = length(groups)
    t̄, ē, σ̄, ux, uy = zeros(m), zeros(m), zeros(m), zeros(m), zeros(m)
    inst = zeros(Int, m)
    transit2 = theta === nothing ? nothing : Nereus._dr4_transit_jitter2(theta, n_iad_inst(iad))
    correlated = transit2 !== nothing && any(!iszero, transit2)
    transit_id = zeros(Int, n)
    if correlated
        for (k, g) in enumerate(Nereus._iad_fov_transits(iad)); transit_id[g] .= k; end
    end
    for (g, idx) in enumerate(groups)
        w  = [1 / σ[j]^2 for j in idx]
        if correlated
            # GLS mean for the displayed group, which may contain a subset
            # of a transit or more than one transit. Each shared variance
            # enters once; it cannot shrink as 1/sqrt(n_CCD).
            w = [1 / (iad.abscissa_err[j]^2 + Float64(iad_jitter(theta, iad.inst[j]))^2) for j in idx]
            block_w = Dict{Int, Float64}()
            for (i, j) in enumerate(idx)
                id = transit_id[j]; block_w[id] = get(block_w, id, 0.0) + w[i]
            end
            for (i, j) in enumerate(idx)
                w[i] /= 1 + Float64(transit2[iad.inst[j]]) * block_w[transit_id[j]]
            end
        end
        W  = sum(w)
        t̄[g] = sum(w[i] * iad.t[j] for (i, j) in enumerate(idx)) / W
        ē[g] = sum(w[i] * e[j]     for (i, j) in enumerate(idx)) / W
        σ̄[g] = 1 / sqrt(W)
        sx = sum(w[i] * sin(iad.psi[j]) for (i, j) in enumerate(idx))
        sy = sum(w[i] * cos(iad.psi[j]) for (i, j) in enumerate(idx))
        h  = hypot(sx, sy)
        ux[g], uy[g] = sx / h, sy / h
        inst[g] = iad.inst[idx[1]]
    end
    return (t = t̄, e = ē, σ = σ̄, ux = ux, uy = uy, inst = inst,
            size = length.(groups))
end

"""
    _iad_oc(theta, data) -> NamedTuple or nothing

The along-scan O−C the IAD likelihood leaves behind at `theta`, with the
orbits it subtracted and the per-abscissa error it weighted by:
`(oc, σ, chi2, active_ks, orbs, M_secs, plx)`. `σ` is the marginal CCD
uncertainty including both jitters (`iad_sigma_eff`). `sum(chi2)` is the
correlated `χ²_min`; the catalogue solution uses the full block weights.

Built from the likelihood's own helpers, never a copy of them:
`_iad_active_orbits` picks the companions (astrometric mode, active in
`theta`'s trans-dim state, coupled to the astrometry), `_iad_residuals!`
subtracts their reflex and the sampled parallax, `_iad_normal_equations!`
sets up the catalogue marginalisation and `_iad_marginalised_residuals!`
removes its solution. `_iad_residual_chi2` evaluates its block quadratic.
A copy of that design in the plotting code once went stale and emptied
`iad_residuals.png`; `plot_iad_residuals` and both
epoch-astrometry figures come through here.

`nothing` when there is no IAD, or no more transits than the
marginalisation has parameters (where the likelihood returns 0).
"""
function _iad_oc(theta, data)
    iad = data.iad
    iad === nothing && return nothing
    n = n_iad(iad)
    n_inst = n_iad_inst(iad)
    n_q = Nereus._iad_n_q(n_inst)
    n > n_q || return nothing

    if Nereus._iad_extended(data)
        fit=Nereus._iad_frame_fit(theta,data)
        active_ks,orbs,M_secs=Nereus._iad_active_orbits(theta,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        return (oc=Float64.(fit.oc), σ=Nereus.iad_sigma_eff(theta,iad),
                chi2=Nereus._iad_residual_chi2(theta,iad,fit.oc),
                active_ks=active_ks,orbs=orbs,M_secs=M_secs,plx=astrom_plx(theta))
    end

    plx = astrom_plx(theta)
    active_ks, orbs, M_secs = Nereus._iad_active_orbits(theta, astrom_M_pri(theta),
                                                        plx, data.t_ref)
    r = Vector{Float64}(undef, n)
    Nereus._iad_residuals!(r, iad, orbs, M_secs, plx)
    pos_col = Nereus._iad_pos_cols(n_inst)
    A = zeros(n_q, n_q)
    v = zeros(n_q)
    s2 = Nereus._iad_jitter2(theta, n_inst)
    Nereus._iad_normal_equations!(A, v, iad, r, iad.pm_factor, pos_col,
                                  s2 === nothing ? nothing : Float64.(s2),
                                  Nereus._dr4_transit_jitter2(theta, n_inst))
    chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A); check = false)
    # Rank-deficient design: the likelihood falls back to q ≡ 0, and so do we.
    q_opt = LinearAlgebra.issuccess(chol) ? (chol \ v) : zeros(n_q)
    oc = Nereus._iad_marginalised_residuals!(
        Vector{Float64}(undef, n), iad, r, q_opt, iad.pm_factor, pos_col)
    return (oc = oc, σ = Nereus.iad_sigma_eff(theta, iad),
            chi2 = Nereus._iad_residual_chi2(theta, iad, oc), active_ks = active_ks,
            orbs = orbs, M_secs = M_secs, plx = plx)
end

"""
    _epoch_astrometry_oc(theta, data, planet_idx) -> NamedTuple or nothing

Everything `plot_epoch_astrometry_orbit` draws, before it is drawn: planet
`planet_idx`'s orbit and reflex mass as the likelihood builds them, and the
O−C of `_iad_oc` -- with EVERY other active companion already removed from
the data. `nothing` as for `_iad_oc`, or when `planet_idx` has no active
astrometric orbit at `theta`.
"""
function _epoch_astrometry_oc(theta, data, planet_idx::Int)
    fit = _iad_oc(theta, data)
    fit === nothing && return nothing
    ki = findfirst(==(planet_idx), fit.active_ks)
    ki === nothing && return nothing
    return (orb = fit.orbs[ki], M_sec = fit.M_secs[ki], oc = fit.oc, σ = fit.σ,
            chi2 = fit.chi2, plx = fit.plx)
end

# `plot_epoch_astrometry_orbit` itself is in astrometry_model_plot.jl, beside
# `plot_astrometry_model`: the two figures share one scene and one way of
# drawing it.
