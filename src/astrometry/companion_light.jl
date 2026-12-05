# Light of a single-lined astrometric companion: the photocentre correction.
#
# Absolute astrometry measures the photocentre. With a companion of mass
# fraction B = M_sec/(M_pri+M_sec) and light fraction β = L_sec/(L_pri+L_sec)
# in the astrometric band, the photocentre orbits the barycentre on a_rel (B − β)
# while the primary, which the RVs follow, orbits on a_rel B. Every reflex
# routine (`star_reflex_offset`, `_reflex_kernel`, `scan_5param_fit`, ...) is
# LINEAR in the mass it is handed at a fixed orbit (scale −M/M_tot), so the
# photocentre is the reflex of the effective mass M_sec − β M_tot, applied once
# in `_planet_orbit`. The relative astrometry of the companion reads the orbit,
# not that mass, and is untouched; so is the RV.
#
# β comes from `CompanionLight` (src/model.jl): main-sequence light in Gaia G
# by default, dark, fixed, or sampled.

# Mean main-sequence dwarf sequence of Pecaut & Mamajek (2013, ApJS 208, 9),
# E. Mamajek's table "A Modern Mean Dwarf Stellar Color and Effective
# Temperature Sequence", version 2022.04.16: (M/M☉, M_G) for B3V–L0V, Gaia DR2 G.
# Ascending in mass. Rows where the tabulated mass is not monotonic in spectral
# type (A4V 1.93, A5V 1.88, A8V 1.81) and the repeated M_G of M8V are left out,
# so M_G(M) is a strictly decreasing function.
const _MS_MASS_G = (
    (0.077, 16.60), (0.078, 16.40), (0.079, 16.20), (0.080, 15.90),
    (0.088, 15.20), (0.090, 14.72), (0.093, 14.40), (0.102, 14.26),
    (0.123, 13.35), (0.162, 12.45), (0.184, 12.04), (0.23, 11.21),
    (0.27, 10.87),  (0.37, 10.05),  (0.40, 9.67),   (0.44, 9.29),
    (0.47, 8.98),   (0.50, 8.82),   (0.54, 8.44),   (0.57, 8.16),
    (0.59, 8.03),   (0.62, 7.74),   (0.64, 7.57),   (0.69, 7.02),
    (0.70, 6.83),   (0.73, 6.53),   (0.78, 6.20),   (0.82, 5.83),
    (0.86, 5.65),   (0.88, 5.553),  (0.90, 5.34),   (0.94, 5.098),
    (0.95, 5.006),  (0.97, 4.914),  (0.98, 4.801),  (0.985, 4.757),
    (0.99, 4.703),  (1.00, 4.635),  (1.03, 4.462),  (1.06, 4.325),
    (1.08, 4.195),  (1.13, 4.105),  (1.18, 3.90),   (1.21, 3.66),
    (1.25, 3.56),   (1.33, 3.26),   (1.38, 3.10),   (1.44, 2.99),
    (1.46, 2.89),   (1.50, 2.69),   (1.61, 2.51),   (1.75, 2.37),
    (1.77, 2.19),   (1.83, 2.09),   (1.86, 1.69),   (1.98, 1.345),
    (2.05, 1.16),   (2.18, 1.00),   (2.68, 0.615),  (2.75, 0.515),
    (3.38, -0.01),  (3.92, -0.39),  (4.30, -0.54),  (4.70, -0.84),
    (5.10, -0.99),  (5.40, -1.19),
)
const _MS_LOGM = Float64[log10(r[1]) for r in _MS_MASS_G]
const _MS_MG   = Float64[r[2] for r in _MS_MASS_G]

"""
    ms_abs_G(M) -> M_G

Absolute Gaia G magnitude of a main-sequence dwarf of mass `M` (M☉), linear
in log M between the rows of the Pecaut & Mamajek (2013) mean dwarf sequence
(E. Mamajek's 2022.04.16 table, 0.077–5.4 M☉), extended linearly from the end
segments outside it. ForwardDiff-clean.
"""
function ms_abs_G(M::Real)
    x = log10(M)
    n = length(_MS_LOGM)
    j = searchsortedlast(_MS_LOGM, Float64(_primal(x)))   # `_primal`: src/orbit.jl
    j = clamp(j, 1, n - 1)
    x0, x1 = _MS_LOGM[j], _MS_LOGM[j + 1]
    y0, y1 = _MS_MG[j], _MS_MG[j + 1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
end

"""
    light_fraction(dG) -> β

Light fraction `L_sec/(L_pri+L_sec)` of a companion `dG` magnitudes fainter
than its primary.
"""
light_fraction(dG::Real) = inv(one(dG) + exp10(oftype(float(dG), 0.4) * dG))

"""
    companion_beta(theta, k, M_pri, M_sec) -> β

Light fraction in G of companion `k` of mass `M_sec` around a primary of mass
`M_pri`, under the model's `companion_light[k]` (`CompanionLight`). Exactly
zero for a dark companion (`:dark`, or `:ms` below its `min_mass`), so its
photocentre is the primary's reflex to the last bit.
"""
function companion_beta(theta::Theta, k::Int, M_pri::Real, M_sec::Real)
    T = promote_type(typeof(M_pri), typeof(M_sec), eltype(theta.values))
    cls = theta.params.config.companion_light
    k <= length(cls) || return zero(T)
    cl = cls[k]
    m = cl.mode
    if m === :dark
        return zero(T)
    elseif m === :ms
        _primal(M_sec) < cl.min_mass && return zero(T)
        return T(light_fraction(ms_abs_G(M_sec) - ms_abs_G(M_pri)))
    elseif m === :beta
        return T(cl.value)
    elseif m === :dG
        return T(light_fraction(cl.value))
    elseif m === :free_beta
        return T(theta.values[theta.params.layout.name_to_idx["beta_G_k$k"]])
    else # :free_dG
        return T(light_fraction(theta.values[theta.params.layout.name_to_idx["dG_k$k"]]))
    end
end

"""
    companion_dG(theta, k, M_pri, M_sec) -> ΔG

The G magnitude difference (companion − primary) behind `companion_beta`;
`Inf` for a dark companion.
"""
function companion_dG(theta::Theta, k::Int, M_pri::Real, M_sec::Real)
    β = companion_beta(theta, k, M_pri, M_sec)
    return β <= 0 ? oftype(float(β), Inf) : 2.5 * log10((1 - β) / β)
end

"""
    photocentre_mass(M_sec, M_pri, β) -> M_eff

The mass whose stellar reflex is the PHOTOCENTRE's: `M_sec − β (M_pri+M_sec)`,
so that the reflex `M_eff/M_tot · a_rel = (B − β) a_rel`. `β == 0` returns
`M_sec` itself.
"""
@inline photocentre_mass(M_sec::Real, M_pri::Real, β::Real) =
    iszero(β) ? M_sec : M_sec - β * (M_pri + M_sec)
