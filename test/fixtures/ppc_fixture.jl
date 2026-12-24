# A posterior predictive check on a tight 1-planet RV posterior (the fixture of
# test_ppc.jl), for figure tests. `t0` shifts the epochs, e.g. to full BJD,
# whose 7-digit tick labels are the widest a PPC draws.
using Nereus, MCMCChains
using Random: MersenneTwister

function _ppc_fixture(; t0::Real = 0.0)
    rng = MersenneTwister(42)
    n_obs = 60
    t = t0 .+ sort!(120.0 .* rand(rng, n_obs))
    P_true, K_true, Mo_true = 20.0, 5.0, 0.7
    # Use a small but well-defined eccentricity so ω is non-degenerate
    # (sesinw/secosw both ≠ 0). Chain jitter at e≈0 would noise-amplify
    # atan2(tiny, tiny) into a random ω across draws.
    e_true, ω_true = 0.10, 1.0
    sesinw_t = sqrt(e_true) * sin(ω_true)
    secosw_t = sqrt(e_true) * cos(ω_true)
    σ_true = 1.0
    rv_err = fill(σ_true, n_obs)

    data0 = Data(; t_rv = t, rv = zeros(n_obs), rv_err = rv_err,
                   rv_inst = ones(Int, n_obs))
    ic   = InstrumentConfig(rv = ["SIM"])
    params = Params(; parametrization = ParametrizationConfig(time = :Mo),
        max_kplanet  = 1,
        planet_modes = [RV_ONLY],
        instruments  = ic, data = data0,
        M_s          = 1.0,
    )

    theta_truth = Theta{Float64}(params)
    set_param!(theta_truth, "P_k1",      P_true)
    set_param!(theta_truth, "K_k1",      K_true)
    set_param!(theta_truth, "sesinw_k1", sesinw_t)
    set_param!(theta_truth, "secosw_k1", secosw_t)
    set_param!(theta_truth, "Mo_k1",     Mo_true)
    set_param!(theta_truth, "gamma_SIM", 0.0)
    set_param!(theta_truth, "sigma_SIM", σ_true)
    rv_clean, _ = rv_predictions(theta_truth, data0)
    rv = rv_clean .+ σ_true .* randn(rng, n_obs)

    data = Data(; t_rv = t, rv = rv, rv_err = rv_err,
                  rv_inst = ones(Int, n_obs))

    n_draws = 400
    truth = Dict(
        :P_k1       => P_true,
        :K_k1       => K_true,
        :sesinw_k1  => sesinw_t,
        :secosw_k1  => secosw_t,
        :Mo_k1      => Mo_true,
        :gamma_SIM  => 0.0,
        :sigma_SIM  => σ_true,
    )
    fitted_names = Symbol.(params.layout.unfrozen_names)
    arr = zeros(Float64, n_draws, length(fitted_names), 1)
    # Tiny absolute jitter — needs to be << the smallest dynamic-range
    # of any parameter so the mean forward model doesn't smear away
    # from the truth (P jitter is the worst offender at long baselines).
    σ_chain = 1e-6
    for (j, nm) in enumerate(fitted_names)
        μ = get(truth, nm, 0.0)
        arr[:, j, 1] .= μ .+ σ_chain .* randn(rng, n_draws)
    end
    chains = Chains(arr, fitted_names)

    ppc = posterior_predictive_check(chains, params, data;
                                      n_draws = n_draws,
                                      rng = MersenneTwister(0))
    return ppc
end
