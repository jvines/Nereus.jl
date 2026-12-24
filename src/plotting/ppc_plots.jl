# Posterior predictive check figure.
#
# Lays out, top-down:
#   1. RV residual time series  (data − mean model), with per-point
#      σ shaded as a band, colored per instrument.
#   2. RV residual GLS periodogram with FAP horizontals (signal you
#      didn't fit if a peak crosses 1%).
#   3. RV residual ACF (correlated noise you didn't model).
#   4. Photometry residual time series + ACF, when applicable.
#
# Channel blocks are omitted when the corresponding data block is
# absent.

using CairoMakie
using Statistics: median
using Printf: @sprintf

"""
    plot_ppc(ppc::PPCResult; filename=nothing, figwidth=900,
             panel_height=200, max_peak_labels=3, show_faps=true,
             fap_cutoff=0.1) -> Figure

Standard PPC diagnostic figure. Pass the result of
[`posterior_predictive_check`](@ref) and either save to disk via
`filename = "ppc.png"` or display the returned Figure.

`panel_height` is the smallest height of a panel: a panel grows to hold its
y-label at the `labelsize` in force, and the figure takes the height its
panels need. The periodogram panel is drawn like every other periodogram
figure (FAP levels labelled at the left edge, significant peaks labelled).
"""
@fontsizes function plot_ppc(ppc::PPCResult;
                   filename::Union{Nothing, AbstractString} = nothing,
                   save_pdf::Bool = false,
                   figwidth::Int = 900,
                   panel_height::Int = 200,
                   max_peak_labels::Int = 3,
                   show_faps::Bool = true,
                   fap_cutoff::Float64 = 0.1)
    set_theme!(nereus_theme())

    panels = Symbol[]
    ppc.has_rv && push!(panels, :rv_resid)
    if ppc.has_rv && ppc.rv_pgram !== nothing
        push!(panels, :rv_pgram)
    end
    if ppc.has_rv && !isempty(ppc.rv_acf)
        push!(panels, :rv_acf)
    end
    ppc.has_pm && push!(panels, :phot_resid)
    if ppc.has_pm && !isempty(ppc.phot_acf)
        push!(panels, :phot_acf)
    end
    isempty(panels) &&
        throw(ArgumentError("PPCResult has no plottable channels"))

    n_panels = length(panels)

    # Every axis is tall enough for its own y-label, so a label never runs past
    # its axis into the figure edge or the next panel (the top one was clipped
    # even at the default sizes). Measured at the size in force, and larger
    # fonts scale the smallest panel too, so `labelsize` / `ticklabelsize` grow
    # the figure instead of overflowing it. `panel_height` is the smallest a
    # panel gets at the default sizes. (A tick label hanging past the figure
    # edge is handled for every figure when it is saved.)
    lab_fs  = _fs(:labelsize, 22)
    tick_fs = _fs(:ticklabelsize, 20)
    grow = max(1.0, lab_fs / 22, tick_fs / 20)
    min_axis_h = round(Int, grow * max(panel_height - _PPC_PANEL_DECOR, 40))
    axis_h(label) = max(min_axis_h, ceil(Int, _text_width(label, lab_fs)) + 16)

    fig = Figure(; size = (figwidth, panel_height * n_panels + 70),
                   figure_padding = (28, 14, 14, 10))

    row = 1
    for sym in panels
        if sym === :rv_resid
            _ppc_residual_axis!(fig, row, ppc.rv_t, ppc.rv_inst,
                                 ppc.rv_resid_med, ppc.rv_resid_std,
                                 "RV residual (m/s)"; axis_h = axis_h)
        elseif sym === :rv_pgram
            _ppc_pgram_axis!(fig, row, ppc.rv_pgram::GLSPgram;
                              show_faps = show_faps,
                              max_peak_labels = max_peak_labels,
                              fap_cutoff = fap_cutoff, axis_h = axis_h)
        elseif sym === :rv_acf
            _ppc_acf_axis!(fig, row, ppc.rv_acf_lags, ppc.rv_acf,
                            "Lag (d)", "RV residual ACF"; axis_h = axis_h)
        elseif sym === :phot_resid
            _ppc_residual_axis!(fig, row, ppc.phot_t, ppc.phot_inst,
                                 ppc.phot_resid_med, ppc.phot_resid_std,
                                 "Flux residual"; axis_h = axis_h)
        elseif sym === :phot_acf
            _ppc_acf_axis!(fig, row, ppc.phot_acf_lags, ppc.phot_acf,
                            "Lag (d)", "Flux residual ACF"; axis_h = axis_h)
        end
        row += 1
    end
    # The axis heights are fixed; the figure takes the height their
    # decorations need (Makie measures those).
    resize_to_layout!(fig)

    filename === nothing || _save_plot(filename, fig; save_pdf=save_pdf)
    return fig
end

# The x-label, tick labels and gaps under a default-size panel, so the
# default `panel_height` keeps the axis height it always had.
const _PPC_PANEL_DECOR = 65


# ---------------------------------------------------------------------
# Panel renderers
# ---------------------------------------------------------------------

function _ppc_residual_axis!(fig, row::Int,
                              t::Vector{Float64}, inst::Vector{Int},
                              resid::Vector{Float64}, sigma::Vector{Float64},
                              ylabel::AbstractString; axis_h = _ -> Auto())
    ax = Axis(fig[row, 1];
               xlabel = "Time (BJD)",
               ylabel = ylabel,
               height = axis_h(ylabel),
               yticks = Makie.WilkinsonTicks(4))
    hlines!(ax, [0.0]; color = NEREUS_COLORS.zero_line,
             linestyle = :dash, linewidth = 1.0)

    insts = sort!(unique(inst))
    n_inst = maximum(insts)
    for ii in insts
        mask = inst .== ii
        any(mask) || continue
        col = inst_color(ii, n_inst)
        errorbars!(ax, t[mask], resid[mask], sigma[mask];
                    color = col, linewidth = ERRBAR_LW)
        scatter!(ax, t[mask], resid[mask];
                  color = col, marker = inst_marker(ii),
                  markersize = 7, strokewidth = 0.4,
                  strokecolor = :black)
    end
    return ax
end

function _ppc_pgram_axis!(fig, row::Int, pg::GLSPgram;
                           show_faps::Bool = true,
                           max_peak_labels::Int = 3,
                           fap_cutoff::Float64 = 0.1,
                           axis_h = _ -> Auto())
    ax = Axis(fig[row, 1];
               xlabel = L"\log_{10}\left(\mathrm{Frequency}\left(\frac{1}{d}\right)\right)",
               ylabel = "Power",
               height = axis_h("Power"),
               yticks = Makie.WilkinsonTicks(3))
    # Drawn by the routine every periodogram figure uses: FAP lines labelled
    # at the left edge with the labels spaced apart, significant peaks
    # labelled above the data and the FAP lines, and the axis top raised to
    # hold them. A legend in the corner sat on the FAP lines and the spectrum.
    _periodogram_plot_to_axis!(ax, pg; show_faps = show_faps,
                                max_peak_labels = max_peak_labels,
                                label_only_significant = true,
                                fap_cutoff = fap_cutoff)
    return ax
end

function _ppc_acf_axis!(fig, row::Int,
                         lags::Vector{Float64}, acf::Vector{Float64},
                         xlabel::AbstractString, ylabel::AbstractString;
                         axis_h = _ -> Auto())
    ax = Axis(fig[row, 1];
               xlabel = xlabel,
               ylabel = ylabel,
               height = axis_h(ylabel),
               yticks = Makie.WilkinsonTicks(3))
    hlines!(ax, [0.0]; color = NEREUS_COLORS.zero_line,
             linestyle = :dash, linewidth = 1.0)
    # Lags no pair of observations reaches are NaN: join the measured lags
    # only, marked, so sparse sampling reads as sparse.
    ok = isfinite.(acf)
    scatterlines!(ax, lags[ok], acf[ok]; color = NEREUS_COLORS.post,
                  linewidth = 1.4, markersize = 4)
    return ax
end
