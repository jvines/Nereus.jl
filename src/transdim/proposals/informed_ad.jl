# OLS-informed birth for ActivityDecorrelation (linear-Gaussian).
#
# The one informed proposal in this codebase that demonstrably works, and the
# template the Thiele-Innes coupling proposal should follow.
#
# Split out of the former single proposals.jl (2035 lines). Pure move: no logic
# changed, and the split was verified to reconstruct the original byte for byte.

# =====================================================================
# OLS-informed birth for ActivityDecorrelation (linear-Gaussian)
# =====================================================================
"""
    ad_ols_fit(theta, data, model) -> (cnames, C_ols, prec_chol)

Weighted-OLS fit of an `ActivityDecorrelation` model's free linear
coefficients on the CURRENT residual (RV minus the mean model WITHOUT
AD — at a birth `theta` has AD inactive, so `rv_predictions` already
excludes it), after subtracting the contribution of any frozen coefficients.
AD adds `Σ_k C_k I_k(t)` to the RV mean, a linear-Gaussian
regression whose coefficients have an exact Gaussian conditional, so
blind prior draws make AD uncompetitive against simpler models in a
trans-dim selection (the climb can't reach the joint optimum for
correlated regressors). `prec_chol` is `cholesky(XᵀWX)` — the proposal
precision (before inflation). Returns empty on degenerate fit.
"""
function ad_ols_fit(theta::Theta{T}, data::Data,
                    model::ActivityDecorrelation) where {T}
    layout = theta.params.layout
    instruments = theta.params.config.instruments
    cnames = String[]; inds = String[]; insts = Int[]; kinds = Symbol[]
    suf = _ad_suffix(model)
    for ind in model.indicators
        if model.per_instrument
            for (k, ins) in enumerate(instruments.rv_names)
                if model.phase
                    for (kd, nm) in ((:cos, "Ccos_$(ind)_$(ins)$suf"), (:sin, "Csin_$(ind)_$(ins)$suf"))
                        haskey(layout.name_to_idx, nm) &&
                            (push!(cnames, nm); push!(inds, ind); push!(insts, k); push!(kinds, kd))
                    end
                    continue
                end
                nm = "C_$(ind)_$(ins)$suf"
                haskey(layout.name_to_idx, nm) &&
                    (push!(cnames, nm); push!(inds, ind); push!(insts, k); push!(kinds, :c))
            end
        else
            if model.phase
                for (kd, nm) in ((:cos, "Ccos_$(ind)$suf"), (:sin, "Csin_$(ind)$suf"))
                    haskey(layout.name_to_idx, nm) &&
                        (push!(cnames, nm); push!(inds, ind); push!(insts, 0); push!(kinds, kd))
                end
                continue
            end
            nm = "C_$(ind)$suf"
            haskey(layout.name_to_idx, nm) &&
                (push!(cnames, nm); push!(inds, ind); push!(insts, 0); push!(kinds, :c))
        end
    end
    K = length(cnames)
    K == 0 && return (cnames, Float64[], nothing)
    sampled = [layout.name_to_idx[nm] in layout.unfrozen_idx for nm in cnames]
    any(sampled) || return (String[], Float64[], nothing)
    preds, vars = rv_predictions(theta, data)
    n = length(data.rv)
    X = zeros(Float64, n, K)
    @inbounds for k in 1:K
        if kinds[k] === :c
            iv = data.indicators[inds[k]]
            for i in 1:n
                (insts[k] == 0 || data.rv_inst[i] == insts[k]) || continue
                v = iv[i]
                X[i, k] = isfinite(v) ? Float64(v) : 0.0
            end
        else
            # phase regressors: Î(t) for cos, τ_s dÎ/dt for sin (the GP smooth)
            sm = _ad_smooth(data, model, inds[k])
            for i in 1:n
                (insts[k] == 0 || data.rv_inst[i] == insts[k]) || continue
                ts = sm.tau_s[data.rv_inst[i]]
                v = kinds[k] === :cos ? sm.value[i] : ts * sm.deriv[i]
                X[i, k] = isfinite(v) ? Float64(v) : 0.0
            end
        end
    end
    w = Float64[1.0 / vars[i] for i in 1:n]
    r = Float64[data.rv[i] - preds[i] for i in 1:n]
    if !all(sampled)
        fixed = findall(!, sampled)
        fixed_values = Float64[theta.values[layout.name_to_idx[cnames[k]]] for k in fixed]
        r .-= X[:, fixed] * fixed_values
        X = X[:, sampled]
        cnames = cnames[sampled]
        K = length(cnames)
    end
    Xw = X .* w
    XtWX = X' * Xw
    @inbounds for k in 1:K; XtWX[k, k] += 1e-8; end
    F = cholesky(Symmetric(XtWX); check = false)
    issuccess(F) || return (cnames, Float64[], nothing)
    C_ols = F \ (X' * (w .* r))
    return (cnames, C_ols, F)
end

