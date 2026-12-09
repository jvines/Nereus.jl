# Hierarchical triples: true masses in M_sun, periods in days, angles in degrees.
# Shared by the hard prior and reporting so they evaluate the same per-draw system.

"""
    _ma_pair(P_in, P_out, M_in, M_out, e_in, e_out, i_mut_deg)

Mardling & Aarseth (2001), MNRAS 321, 398, eq. 90, rewritten from
outer pericentre to a_out/a_in. Also require non-crossing Jacobi orbits.
`M_in` includes the primary and every body through the inner member.
"""
function _ma_pair(P_in, P_out, M_in, M_out, e_in, e_out, i_mut_deg)
    if !(all(isfinite, (P_in, P_out, M_in, M_out, e_in, e_out, i_mut_deg)) &&
         P_in > 0 && P_out > 0 && M_in > 0 && M_out >= 0 &&
         0 <= e_in < 1 && 0 <= e_out < 1 && 0 <= i_mut_deg <= 180)
        nan = zero(P_in + P_out + M_in + M_out) + NaN
        return (; a_ratio=nan, critical=nan, i_mut_deg, ratio=nan, non_crossing=false)
    end
    # semimajor_axis_au uses the repository's nominal GM_SUN_CGS. Periods
    # under a_driven come from planet_P with KEPLER_YEAR_DAYS, as in the fit.
    a_in = semimajor_axis_au(P_in, M_in)
    a_out = semimajor_axis_au(P_out, M_in, M_out)
    q_out = M_out / M_in
    critical = 2.8 * (1 + q_out)^(2/5) * (1 + e_out)^(2/5) *
               (1 - e_out)^(-6/5) * (1 - 0.3 * i_mut_deg / 180)
    a_ratio = a_out / a_in
    return (; a_ratio, critical, i_mut_deg, ratio=a_ratio / critical,
            non_crossing=_orbits_non_crossing(a_in, e_in, a_out, e_out))
end

function _ma_pairs(theta::Theta)
    blocks = theta.params.layout.planet_blocks
    order = [k for k in planet_indices(theta) if has_K(blocks[k]) && !is_sb2(blocks[k])]
    sort!(order; by=k -> planet_P(theta, k))
    pairs = NamedTuple[]
    length(order) >= 2 || return pairs
    enclosed = astrom_M_pri(theta)
    for j in 1:(length(order) - 1)
        inner, outer = order[j], order[j + 1]
        mass_in = planet_M_sec(theta, inner)
        enclosed = enclosed > 0 && mass_in >= 0 ? enclosed + mass_in : oftype(enclosed, NaN)
        imut = zero(enclosed)
        if has_as(theta.params.config.planet_modes[inner]) &&
           has_as(theta.params.config.planet_modes[outer])
            i1, i2 = planet_inc(theta, inner), planet_inc(theta, outer)
            dnode = planet_Omega(theta, inner) - planet_Omega(theta, outer)
            cosmut = cos(i1) * cos(i2) + sin(i1) * sin(i2) * cos(dnode)
            imut = acos(clamp(cosmut, -one(cosmut), one(cosmut))) * (180 / π)
        end
        e1, _ = planet_e_w(theta, inner)
        e2, _ = planet_e_w(theta, outer)
        pair = _ma_pair(planet_P(theta, inner), planet_P(theta, outer),
                        enclosed, planet_M_sec(theta, outer), e1, e2, imut)
        push!(pairs, (; inner, outer, pair...))
    end
    return pairs
end

_ma_stable(theta::Theta) = all(p -> p.ratio > 1 && p.non_crossing, _ma_pairs(theta))
_ma_key(inner, outer) = "stab_ma_ratio_k$(inner)k$(outer)"

# All orbital slots are restored together: a margin depends on two orbits,
# the sampled primary mass, and every enclosed companion. Inactive slots may
# contain garbage and must never reach the mass/period accessors.
function _ma_draws(chains, params::Params)
    n = size(chains, 1) * size(chains, 3)
    syms = Set(names(chains, :parameters))
    slots = [(params.layout.name_to_idx[nm], _draws_view(chains, Symbol(nm)))
             for nm in params.layout.unfrozen_names if Symbol(nm) in syms]
    masks = Dict(k => _draws_view(chains, Symbol("planet_active_$k")) .> 0.5
                 for k in 1:params.config.max_kplanet
                 if Symbol("planet_active_$k") in syms)
    td = isempty(masks) ? nothing : TransDimState(max_planets=params.config.max_kplanet)
    theta = Theta{Float64}(params; td)
    newpair() = (; ratio=fill(NaN, n), evaluated=falses(n), stable=falses(n))
    out = Dict(_ma_key(k, j) => newpair() for k in 1:params.config.max_kplanet
               for j in (k + 1):params.config.max_kplanet)
    for draw in 1:n
        for (idx, col) in slots
            theta.values[idx] = col[draw]
        end
        if td !== nothing
            for k in eachindex(td.planet_active)
                td.planet_active[k] = haskey(masks, k) && masks[k][draw]
            end
            td.n_planets_active = count(td.planet_active)
        end
        for pair in _ma_pairs(theta)
            v = get!(newpair, out, _ma_key(pair.inner, pair.outer))
            v.ratio[draw] = pair.ratio
            v.evaluated[draw] = true
            v.stable[draw] = pair.ratio > 1 && pair.non_crossing
        end
    end
    return out
end
