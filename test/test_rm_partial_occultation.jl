# The RM anomaly and the Doppler shadow of a planet partly on the star.
#
# Both were computed for a POINT planet: occulted flux rr² I(μ)/⟨I⟩ at the
# planet's centre, zero once the centre left the disc. For NGTS-33 b
# (rr 0.1157, b 0.752, a/R★ 6.82, P 2.828 d) that zeroed the model for
# 1.05 < |t − Tc| < 1.32 h, a fifth of the transit, while the planet still
# covered the star. The occulted flux and its velocity are now those of the
# overlap of the planet's disc with the limb-darkened star, checked here
# against a direct numerical integration over the disc.
using Test
using Nereus
using Nereus: occulted_moments, rm_anomaly, shadow_map, shadow_track,
              planet_sky_position, rm_signal_arome
using ForwardDiff

# Brute force: a fine Cartesian grid over the planet's disc, clipped to the star.
function _occ_brute(x, y, rr, u1, u2; n = 2000)
    F = 0.0; Fx = 0.0; Fy = 0.0; h = 2rr / n
    for i in 1:n, j in 1:n
        dx = -rr + (i - 0.5) * h; dy = -rr + (j - 0.5) * h
        dx^2 + dy^2 < rr^2 || continue
        px = x + dx; py = y + dy
        r2 = px^2 + py^2
        r2 < 1 || continue
        μ = sqrt(1 - r2)
        I = (1 - u1 * (1 - μ) - u2 * (1 - μ)^2) * h^2
        F += I; Fx += I * px; Fy += I * py
    end
    F > 0 || return (0.0, x, y)
    return (F / (π * (1 - u1 / 3 - u2 / 6)), Fx / F, Fy / F)
end

const PO_RR, PO_B, PO_ARS, PO_P = 0.1157, 0.752, 6.82, 2.828
const PO_INC = acos(PO_B / PO_ARS)
const PO_U1, PO_U2 = 0.23, 0.15

@testset "RM anomaly and shadow of a partly occulting planet" begin

    @testset "overlap flux and centroid = integrated disc (d = $d)" for d in
            (0.0, 0.5, 0.88, 0.95, 1.0, 1.05, 1.1, 1.11)
        x, y = d * cos(0.7), d * sin(0.7)
        f, xc, yc = occulted_moments(x, y, PO_RR, PO_U1, PO_U2)
        fb, xb, yb = _occ_brute(x, y, PO_RR, PO_U1, PO_U2)
        # the grid's own error is ~2e-8 in flux, which dominates a sliver
        @test f ≈ fb rtol = 2e-4 atol = 1e-7
        @test hypot(xc - xb, yc - yb) < 1e-5
        @test hypot(xc, yc) < 1           # the occulted light is on the star
    end

    @testset "limits" begin
        # wholly off the star: nothing
        @test occulted_moments(1 + PO_RR + 1e-9, 0.0, PO_RR, PO_U1, PO_U2)[1] == 0.0
        # wholly on a uniform disc: the area ratio, centred on the planet
        f, xc, yc = occulted_moments(0.3, -0.2, PO_RR, 0.0, 0.0)
        @test f ≈ PO_RR^2 rtol = 1e-12
        @test xc ≈ 0.3 atol = 1e-12
        @test yc ≈ -0.2 atol = 1e-12
        # first to fourth contact the flux is continuous: no step where the
        # planet's centre crosses the limb (the point planet's cut)
        ds = range(1 - PO_RR, 1 + PO_RR; length = 2001)
        fs = [occulted_moments(d, 0.0, PO_RR, PO_U1, PO_U2)[1] for d in ds]
        @test maximum(abs.(diff(fs))) < 0.01 * maximum(fs)
        # finite derivatives through ingress, for the gradient samplers
        g = ForwardDiff.gradient(v -> sum(occulted_moments(v[1], v[2], PO_RR,
                                                           PO_U1, PO_U2)), [1.03, 0.1])
        @test all(isfinite, g)
    end

    @testset "NGTS-33 b: the anomaly runs from first to fourth contact" begin
        Tc, vsini, σ0 = 0.0, 25_900.0, 18_000.0
        t = collect(range(-1.6, 1.6; length = 1601)) ./ 24      # days
        a = rm_anomaly(t, Tc, PO_P, PO_ARS, PO_INC, deg2rad(-40.0), vsini, σ0;
                       rr = PO_RR, u1 = PO_U1, u2 = PO_U2)
        sep = [hypot(planet_sky_position(ti - Tc, PO_P, 0.0, π / 2, 0.0, PO_B, PO_ARS)[1:2]...)
               for ti in t]
        ingress = 1 .< sep .< 1 + PO_RR
        @test count(ingress) > 100            # the band the point planet zeroed
        @test all(!iszero, a[ingress])
        @test all(iszero, a[sep .> 1 + PO_RR])
        # against the integrated disc, ingress and egress included
        βp = sqrt(max(σ0^2 - (0.5503 * vsini)^2, 4.0e6))
        for i in findall(sep .< 1 + PO_RR)[1:20:end]
            x, y, _ = planet_sky_position(t[i] - Tc, PO_P, 0.0, π / 2, 0.0, PO_B, PO_ARS)
            fb, xb, yb = _occ_brute(x, y, PO_RR, PO_U1, PO_U2; n = 1000)
            ref = rm_signal_arome(xb, yb, fb, vsini, deg2rad(-40.0), σ0, βp)
            @test a[i] ≈ ref rtol = 2e-3 atol = 1e-3
        end
        # no step at second and third contact, nor where the centre crosses the limb
        @test maximum(abs.(diff(a))) < 0.02 * maximum(abs.(a))
    end

    @testset "Doppler shadow and its track through ingress" begin
        Tc, vsini, λ = 0.0, 25.9, deg2rad(-40.0)
        t = collect(range(-1.4, 1.4; length = 281)) ./ 24
        grid = collect(range(-40.0, 40.0; length = 161))
        M = shadow_map(t, Tc, PO_P, PO_ARS, PO_INC, λ, vsini, grid, 6.0;
                       rr = PO_RR, u1 = PO_U1, u2 = PO_U2)
        tr = shadow_track(t, Tc, PO_P, PO_ARS, PO_INC, λ, vsini;
                          rr = PO_RR, u1 = PO_U1, u2 = PO_U2)
        sλ, cλ = sincos(λ)
        n_in = 0
        for i in eachindex(t)
            ph = 2π * (t[i] - Tc) / PO_P
            x = PO_ARS * sin(ph); y = PO_ARS * cos(ph) * cos(PO_INC)
            # the shadow is the overlap, checked against the disc above
            f, xc, yc = occulted_moments(x, y, PO_RR, PO_U1, PO_U2)
            if f == 0
                @test all(iszero, M[i, :]) && isnan(tr[i])
                continue
            end
            1 < hypot(x, y) && (n_in += 1)
            @test tr[i] ≈ vsini * (xc * cλ - yc * sλ) rtol = 1e-12
            k = argmin(abs.(grid .- tr[i]))
            @test -M[i, k] ≈ f * exp(-0.5 * ((grid[k] - tr[i]) / 6.0)^2) rtol = 1e-12
        end
        @test n_in > 10                # ingress/egress frames carry a shadow
        # the default track is the point planet's, unchanged
        tp = shadow_track(t, Tc, PO_P, PO_ARS, PO_INC, λ, vsini)
        @test count(isfinite, tp) < count(isfinite, tr)
    end
end

# The shadow fit's log-posterior in a fit's scratch: the value of the
# allocating path, and nothing allocated per call, so fits run side by side on
# threads do not contend for the garbage collector.
@testset "tomogram_logpost in the fit's scratch" begin
    using Random: MersenneTwister, randn
    rng = MersenneTwister(7)
    Tc, P = 0.0, PO_P
    t = collect(range(-1.6, 1.6; length = 30)) ./ 24
    grid = collect(range(-60.0, 60.0; length = 241))
    M = shadow_map(t, Tc, P, PO_ARS, PO_INC, deg2rad(-40.0), 25.9, grid, 7.0; rr = PO_RR)
    nights = [Nereus.TomoNight("A", t, 3.0 .* M .+ 0.004 .* randn(rng, length(t), length(grid)),
                               grid, Tc),
              Nereus.TomoNight("B", t .+ 0.01, 3.0 .* M .+ 0.004 .* randn(rng, length(t), length(grid)),
                               grid, Tc + 0.01)]
    hours = [(nt.t .- nt.Tc) .* 24 for nt in nights]
    work = Nereus._tomo_logpost_work(nights, hours)
    kw = (vsini_mu = 25.9, vsini_sd = 1.0, b_mu = PO_B, b_sd = 0.02,
          a_mu = PO_ARS, a_sd = 0.1, rr = PO_RR, u1 = PO_U1, u2 = PO_U2)
    θ = [deg2rad(-35.0), 25.5, 0.75, 6.8,
         1.0, 7.0, log10(0.004), log10(8.0), log10(1.5), log10(0.004),
         1.1, 6.5, log10(0.003), log10(9.0), log10(1.2), log10(0.005)]
    for gp in (true, false)
        a = Nereus.tomogram_logpost(θ, nights, hours, P; kw..., use_gp = gp)
        b = Nereus.tomogram_logpost(θ, nights, hours, P; kw..., use_gp = gp, work = work)
        @test isfinite(a)
        @test b ≈ a rtol = 1e-12
    end
    f() = Nereus.tomogram_logpost(θ, nights, hours, P; kw..., work = work)
    f()
    @test (@allocated f()) < 2_000
    @test (@allocated Nereus.tomogram_logpost(θ, nights, hours, P; kw...)) > 1_000_000
end
