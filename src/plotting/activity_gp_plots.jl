# Paper-figure plot of the latent activity process G(t) inferred by
# an `ActivityGP` fit. Top panel: posterior over G(t) (median line +
# 16/84 band) on a dense prediction grid. Optional bottom panel:
# RV observations with the inferred activity contribution
# (Vc·G + Vr·dG/dt) overplotted, so the user can read the
# decomposition off the figure.

using CairoMakie

# 1/2/3σ credible bands from a (n_grid × n_draws) draw matrix, filtering
# non-finite draws over the whole grid (failed solves are NaN columns). Same
# quantile language as the RV phase-fold so the AGP bands read identically.
function _bands123(M::AbstractMatrix{<:Real})
    keep = [all(isfinite, view(M, :, d)) for d in axes(M, 2)]
    any(keep) || return _nan_bands(size(M, 1))
    return _band_quantiles(Matrix{Float64}(permutedims(M[:, keep])), count(keep))
end

# Stacked 3σ→1σ credible band, matching the RV phase-fold alphas.
function _band_stack!(ax, x, b)
    band!(ax, x, b.lo3, b.hi3; color = (NEREUS_COLORS.ci, CI_ALPHA_3SIGMA))
    band!(ax, x, b.lo2, b.hi2; color = (NEREUS_COLORS.ci, CI_ALPHA_2SIGMA))
    band!(ax, x, b.lo1, b.hi1; color = (NEREUS_COLORS.ci, CI_ALPHA_1SIGMA))
end

"""
    plot_activity_gp_latent(chains, params, data;
                              filename=nothing, n_draws=100,
                              t_pred=nothing, figsize=(900, 400),
                              rng=Random.MersenneTwister(0)) -> Figure

Latent G(t) paper figure. Calls [`activity_gp_predict`](@ref) under
the hood and draws the standard band + median line. Saves to
`filename` if given.

Throws `ArgumentError` if no `ActivityGP` is in the params noise
model list.
"""
@fontsizes function plot_activity_gp_latent(chains, params::Params, data::Data;
                                   filename::Union{Nothing, AbstractString} = nothing,
                                   save_pdf::Bool = false,
                                   n_draws::Int = 100,
                                   t_pred::Union{Nothing, AbstractVector{<:Real}} = nothing,
                                   figsize::Tuple{Int, Int} = (900, 400),
                                   rng::Random.AbstractRNG = Random.MersenneTwister(0))
    set_theme!(nereus_theme())
    pred = activity_gp_predict(chains, params, data;
                                t_pred = t_pred, n_draws = n_draws, rng = rng)

    fig = Figure(; size = figsize, figure_padding = (28, 14, 14, 10))
    ax = Axis(fig[1, 1];
               xlabel = "Time (BJD)",
               ylabel = "Latent G(t)",
               yticks = Makie.WilkinsonTicks(4))
    bands = _bands123(pred.G_samples)
    _band_stack!(ax, pred.t_pred, bands)
    lines!(ax, pred.t_pred, bands.median;
             color = NEREUS_COLORS.post, linewidth = 2)
    hlines!(ax, [0.0]; color = NEREUS_COLORS.zero_line,
             linestyle = :dash, linewidth = 1.0)
    xlims!(ax, minimum(pred.t_pred), maximum(pred.t_pred))
    filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
    return fig
end

"""
    plot_activity_gp_decomposition(chains, params, data;
                                     filename=nothing, n_draws=100,
                                     figsize=(900, 700),
                                     rng=Random.MersenneTwister(0)) -> Figure

Two-panel RV activity decomposition figure:

- **Top**: original RV data per-instrument scatter + inferred
  activity contribution `Vc·G(t) + Vr·dG/dt(t)` posterior band
  (calls [`activity_gp_decompose_rv`](@ref)).
- **Bottom**: activity-corrected RV residual `rv − ⟨activity⟩` with
  the corrected uncertainty (quadrature sum of measurement and
  activity uncertainties). What's left should look like noise +
  any Keplerian signal that survives the activity removal.
"""
@fontsizes function plot_activity_gp_decomposition(chains, params::Params, data::Data;
                                          filename::Union{Nothing, AbstractString} = nothing,
                                          save_pdf::Bool = false,
                                          n_draws::Int = 100,
                                          figsize::Tuple{Int, Int} = (900, 700),
                                          rng::Random.AbstractRNG = Random.MersenneTwister(0))
    set_theme!(nereus_theme())
    # Predict the cadences and display grid together: failed draws are
    # rejected globally, and the band and corrected points use identical draws.
    grid = sort!(unique!(vcat(collect(range(extrema(data.t_rv)...; length=500)), data.t_rv)))
    pred = activity_gp_predict(chains, params, data; t_pred=grid, n_draws, rng)
    act = pred.G_samples .* permutedims(pred.Vc_samples) .+
          pred.dG_dt_samples .* permutedims(pred.Vr_samples)
    actb = _bands123(act)
    at_data = [searchsortedfirst(grid,t) for t in data.t_rv]
    corrected = data.rv .- actb.median[at_data]
    corrected_err = sqrt.(data.rv_err .^ 2 .+ ((actb.hi1[at_data] .- actb.lo1[at_data]) ./ 2).^2)
    decomp = (; t_rv=data.t_rv, rv_inst=data.rv_inst, rv_data=data.rv,
                rv_corrected=corrected, rv_corrected_err=corrected_err)

    fig = Figure(; size = figsize, figure_padding = (28, 14, 14, 10))
    ax_top = Axis(fig[1, 1];
                   xlabel = "",
                   ylabel = "RV (m/s)",
                   yticks = Makie.WilkinsonTicks(4))
    ax_bot = Axis(fig[2, 1];
                   xlabel = "Time (BJD)",
                   ylabel = "Activity-corrected RV (m/s)",
                   yticks = Makie.WilkinsonTicks(4))
    linkxaxes!(ax_top, ax_bot)

    insts = sort!(unique(decomp.rv_inst))
    n_inst = maximum(insts)
    for ii in insts
        mask = decomp.rv_inst .== ii
        # The formal RV errors, as fitted, opaque and under the marker.
        _rv_errorbars!(ax_top, decomp.t_rv[mask], decomp.rv_data[mask], data.rv_err[mask];
                     color = inst_color(ii, n_inst))
        scatter!(ax_top, decomp.t_rv[mask], decomp.rv_data[mask];
                   color = inst_color(ii, n_inst), marker = inst_marker(ii),
                   markersize = RV_MARKERSIZE, strokewidth = RV_MARKER_STROKE, strokecolor = :black)
        _rv_errorbars!(ax_bot, decomp.t_rv[mask], decomp.rv_corrected[mask],
                     decomp.rv_corrected_err[mask];
                     color = inst_color(ii, n_inst))
        scatter!(ax_bot, decomp.t_rv[mask], decomp.rv_corrected[mask];
                   color = inst_color(ii, n_inst), marker = inst_marker(ii),
                   markersize = RV_MARKERSIZE, strokewidth = RV_MARKER_STROKE, strokecolor = :black)
    end

    _band_stack!(ax_top, pred.t_pred, actb)
    lines!(ax_top, pred.t_pred, actb.median;
             color = NEREUS_COLORS.post, linewidth = 2)

    hlines!(ax_bot, [0.0]; color = NEREUS_COLORS.zero_line,
              linestyle = :dash, linewidth = 1.0)

    rowsize!(fig.layout, 1, Relative(0.55))
    hidexdecorations!(ax_top; grid = false, ticks = false)

    filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
    return fig
end
