using Test, Nereus, CairoMakie

# Every plot colour is the `cool` map: discrete colours are its samples blended
# toward white by 0.45, lines and outlines black (or grey/white). The opt-in
# `inst_palette = :classical` instrument set is the one exception.
@testset "plot colours: cool pastels and black only" begin
    s = Nereus.COOL_PASTEL_STRENGTH
    # A pastel cool sample: blue saturated, r + g = 1 + s (cool(x) = (x, 1-x, 1));
    # photometry may use the map itself (s = 0) to read on white.
    is_cool_pastel(c) = (c = Makie.RGBAf(c); isapprox(c.b, 1; atol=1e-3) &&
                         isapprox(c.r + c.g, 1 + s; atol=2e-3))
    is_cool(c) = (c = Makie.RGBAf(c); isapprox(c.b, 1; atol=1e-3) && isapprox(c.r + c.g, 1; atol=2e-3))
    # WCAG contrast against white
    lum(v) = v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055)^2.4
    contrast(c) = (c = Makie.RGBAf(c); 1.05 / (0.2126lum(c.r) + 0.7152lum(c.g) + 0.0722lum(c.b) + 0.05))
    is_neutral(c) = (c = Makie.RGBAf(c); c.r ≈ c.g ≈ c.b)
    for (k, c) in pairs(Nereus.NEREUS_COLORS)
        @test is_cool_pastel(c) || (k in (:model, :zero_line) && is_neutral(c)) ||
              (k in (:pm_marker, :pm_bin) && is_cool(c))
    end
    # Photometry reads on white: unbinned points at least 2:1, bins darker still.
    @test contrast(Nereus.NEREUS_COLORS.pm_marker) >= 2
    @test contrast(Nereus.NEREUS_COLORS.pm_bin) > contrast(Nereus.NEREUS_COLORS.pm_marker)
    @test Nereus.DETREND_DATA_COLOR == Nereus.NEREUS_COLORS.pm_marker
    @test Nereus.DETREND_MASK_COLOR == Nereus.NEREUS_COLORS.pm_bin

    # `cool_pastel` is cgrad(:cool), blended.
    g = cgrad(:cool)
    for (x, c) in zip(range(0, 1; length=5), Nereus.cool_pastel(5))
        r = Makie.RGBAf(g[x])
        @test isapprox(c.r, r.r + (1 - r.r) * s; atol=2e-3)
        @test isapprox(c.g, r.g + (1 - r.g) * s; atol=2e-3)
        @test isapprox(c.b, r.b + (1 - r.b) * s; atol=2e-3)
    end
    @test Nereus.cool_pastel(3; reverse=true) == reverse(Nereus.cool_pastel(3))

    # No other colour in the plotting sources: no hex or named colorants
    # beyond black/white, no named colour symbols, no other colormap.
    neutral = r"^(black|white|transparent|gr[ae]y\d*)$"
    plotting = joinpath(pkgdir(Nereus), "src", "plotting")
    for f in readdir(plotting; join=true)
        endswith(f, ".jl") || continue
        src = join((l for l in eachline(f) if !startswith(lstrip(l), "#")), "\n")
        @testset "$(basename(f))" begin
            @test !occursin("_TAB", src)
            for m in eachmatch(r"colorant\"([^\"]+)\"", src)
                @test occursin(neutral, m[1])
            end
            for m in eachmatch(r"\b(?:color|strokecolor|markercolor)\s*=\s*\(?:([A-Za-z_]\w*)", src)
                @test occursin(neutral, m[1])
            end
            for m in eachmatch(r"colormap\s*=\s*:(\w+)", src)
                @test m[1] in ("cool", "cool_r")
            end
        end
    end
end
