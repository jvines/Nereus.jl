# Gravity-darkened transits (von Zeipel 1924; Barnes 2009).
#
# Two layers are tested:
#   1. the physics, against limits that are known in closed form, and against
#      published oblateness for the systems where gravity darkening is a secure
#      detection;
#   2. the WIRING into the photometric likelihood, which is where a silent
#      failure would be most expensive: if `gd` never reaches
#      `_phot_transit_product`, the fit still runs and still returns a posterior
#      for i_star -- a flat one -- and nothing announces that the model being
#      sampled is the ordinary Mandel-Agol one.
#
# The controlling test for (2) is therefore not "does the GD model fit", it is
# "does the likelihood CHANGE when i_star changes". A model whose logL is
# invariant under i_star is not measuring i_star.

using Test
using Nereus
using Nereus: roche_flattening, roche_radius, local_gravity, gd_brightness,
               transit_flux_gd, omega_frac_from_veq, transit_flux,
               QuadLimbDark, _gd_disc_mean, gd_beta_band, gd_context,
               rm_signal, planet_sky_position
using LinearAlgebra: norm, normalize, cross
using ForwardDiff

@testset "Gravity darkening" begin

    # ================================================================
    # 1. Roche geometry
    # ================================================================
    @testset "Roche flattening" begin
        # No rotation: a sphere.
        @test roche_flattening(0.0) == 0.0
        @test roche_radius(π / 2, 0.0) ≈ 1.0 atol = 1e-12

        # Break-up: the Roche model has R_eq / R_pol = 3/2 EXACTLY, for every
        # star. This is the single sharpest check on the ω normalisation --
        # it is what caught `omega_frac` being interpreted as ω rather than as
        # a fraction of break-up (the equatorial radius came out at 1.09 R_pol
        # instead of 1.5, an oblateness 5x too small).
        @test roche_flattening(1.0) ≈ 1 - 2 / 3 atol = 1e-9
        @test roche_radius(π / 2, 1.0) ≈ 1.5 atol = 1e-6

        # Slow-rotation limit. Expanding the Roche potential to first order in
        # ω^2 gives R_eq/R_pol - 1 -> ω^2/2 in POTENTIAL units, and ω_frac
        # enters as ω = ω_frac * sqrt(8/27), so f -> (4/27) ω_frac^2.
        for wf in (0.02, 0.05, 0.10)
            @test roche_flattening(wf) ≈ (4 / 27) * wf^2 rtol = 0.05
        end

        # Monotone in ω, and the equator always bulges.
        fs = [roche_flattening(w) for w in 0.1:0.1:0.9]
        @test all(diff(fs) .> 0)
        for wf in (0.3, 0.6, 0.9)
            @test roche_radius(π / 2, wf) > roche_radius(0.0, wf)
        end
    end

    @testset "Effective gravity" begin
        # von Zeipel's premise: gravity is highest at the pole, lowest at the
        # equator, and falls monotonically in between.
        for wf in (0.2, 0.5, 0.8)
            gs = [local_gravity(θ, wf) for θ in range(0, π / 2; length = 25)]
            @test gs[1] ≈ maximum(gs)
            @test gs[end] ≈ minimum(gs)
            @test all(diff(gs) .<= 1e-12)
        end
        # At break-up the equatorial effective gravity vanishes -- that is the
        # definition of break-up. Getting this wrong (v_crit from sqrt(GM/R_eq)
        # rather than the Roche sqrt(2GM/3R_pol)) let g turn back UP past
        # ω_frac ~ 0.95 instead of going to zero.
        @test local_gravity(π / 2, 1.0) < 1e-4 * local_gravity(0.0, 1.0)
        # No rotation: uniform gravity.
        for θ in (0.0, 0.4, π / 2)
            @test local_gravity(θ, 0.0) ≈ 1.0 atol = 1e-9
        end
    end

    # ================================================================
    # 2. Surface brightness
    # ================================================================
    @testset "Brightness normalisation" begin
        # ω = 0 is the null: brightness is uniform and equal to 1 everywhere,
        # for every i_star and λ. This is what makes the GD model reduce to the
        # standard one CONTINUOUSLY rather than by a special case.
        for (x, y) in ((0.0, 0.0), (0.3, -0.5), (0.0, 0.9))
            for i in (0.0, π / 4, π / 2), λ in (0.0, 1.0, -2.0)
                @test gd_brightness(x, y, i, λ, 0.0) == 1.0
            end
        end

        # The disc average is 1 by construction, so the transit depth is not
        # rescaled wholesale -- only redistributed across the chord.
        for i in (0.15, π / 4, π / 2), wf in (0.3, 0.7)
            n = 200; tot = 0.0; w = 0.0
            for ix in 1:n, iy in 1:n
                x = -1 + 2 * (ix - 0.5) / n
                y = -1 + 2 * (iy - 0.5) / n
                ρ2 = x^2 + y^2
                ρ2 >= 1 && continue
                μ = sqrt(1 - ρ2)
                tot += gd_brightness(x, y, i, 0.0, wf) * μ
                w += μ
            end
            @test tot / w ≈ 1.0 rtol = 0.02
        end

        # Pole-on (i_star = 0): the disc centre IS the pole, so it is the
        # BRIGHTEST point and brightness falls off axisymmetrically. The
        # original projection put the disc centre at the equator instead,
        # which inverted the whole pattern for exactly the low-i_star stars
        # this method is meant to detect.
        let wf = 0.7
            centre = gd_brightness(0.0, 0.0, 0.0, 0.0, wf)
            for (x, y) in ((0.8, 0.0), (0.0, 0.8), (-0.57, 0.57))
                @test gd_brightness(x, y, 0.0, 0.0, wf) < centre
            end
            # axisymmetric when pole-on: λ cannot matter
            @test gd_brightness(0.6, 0.2, 0.0, 0.0, wf) ≈
                  gd_brightness(0.6, 0.2, 0.0, 1.3, wf) rtol = 1e-10
        end

        # Equator-on (i_star = π/2): the spin axis lies IN the sky plane along
        # +y, so the colatitude of a visible point depends on y alone. Every
        # point with y = 0 is on the equator, however far it is from disc
        # centre -- brightness varies along y and is flat along x.
        let wf = 0.7
            centre = gd_brightness(0.0, 0.0, π / 2, 0.0, wf)
            @test gd_brightness(0.0, 0.85, π / 2, 0.0, wf) > centre
            @test gd_brightness(0.85, 0.0, π / 2, 0.0, wf) ≈ centre rtol = 1e-12
            @test gd_brightness(0.0, -0.85, π / 2, 0.0, wf) ≈
                  gd_brightness(0.0, 0.85, π / 2, 0.0, wf) rtol = 1e-12
        end

        # λ rotates the pattern rigidly, in the sense the RM kernels turn their
        # velocity field: brightness at (x, y) with λ equals brightness at the
        # point rotated back by λ, with λ = 0.
        let wf = 0.6, i = 1.1, λ = 0.7, x = 0.4, y = -0.3
            s, c = sincos(λ)
            @test gd_brightness(x, y, i, λ, wf) ≈
                  gd_brightness(x * c - y * s, x * s + y * c, i, 0.0, wf) rtol = 1e-10
        end
    end

    @testset "disc average: the 1-D form is the disc integral" begin
        # `_gd_disc_mean` reduces the projected-area-weighted disc average to two
        # 1-D moments in colatitude (gravity_darkening.jl). Two references that
        # share none of that reduction:
        #
        #   (a) the integral over the visible hemisphere, ∫ f μ² dΩ / (2π/3), by
        #       Gauss-Legendre in the angle from the line of sight and the midpoint
        #       rule in azimuth: spectrally convergent, so it pins the reduction
        #       to ~1e-11 across the whole range of ω and i★;
        #   (b) the definition itself, a midpoint grid over the disc weighted by
        #       μ, as the library computed it before (96 x 96); at 1000 x 1000 its
        #       own error is ~1e-6 at break-up and ~5e-8 below ω = 0.9.
        f(ns, ω, β) = local_gravity(acos(min(abs(ns), 1.0)), ω)^(4β)
        function sphere_mean(i, ω, β; nα = 240, nφ = 480)
            u, w = Nereus._gauss_legendre_01(nα)
            si, ci = sincos(i)
            tot = 0.0
            for a in 1:nα
                sα, cα = sincos(u[a] * π / 2)
                acc = 0.0
                for b in 1:nφ
                    acc += f(sα * sin(2π * (b - 0.5) / nφ) * si + cα * ci, ω, β)
                end
                tot += w[a] * (π / 2) * sα * cα^2 * acc * (2π / nφ)
            end
            return tot / (2π / 3)
        end
        function grid_mean(i, ω, β; n = 1000)
            si, ci = sincos(i)
            tot = 0.0; wsum = 0.0
            for ix in 1:n, iy in 1:n
                x = -1 + 2 * (ix - 0.5) / n
                y = -1 + 2 * (iy - 0.5) / n
                ρ2 = x^2 + y^2
                ρ2 >= 1 && continue
                μ = sqrt(1 - ρ2)
                tot += f(y * si + μ * ci, ω, β) * μ
                wsum += μ
            end
            return tot / wsum
        end
        worst = 0.0
        for ω in (0.0, 0.01, 0.1, 0.3, 0.6, 0.9, 0.99, 0.999),
            i in range(0, π; length = 7), β in (0.08, 0.25, 0.35)
            worst = max(worst, abs(_gd_disc_mean(i, ω, β) / sphere_mean(i, ω, β) - 1))
        end
        @test worst < 1e-10
        for (ω, i, β) in ((0.3, 0.0, 0.25), (0.6, 2.5, 0.08), (0.9, π / 3, 0.25),
                          (0.999, π / 2, 0.35), (0.999, π, 0.2))
            @test _gd_disc_mean(i, ω, β) ≈ grid_mean(i, ω, β) rtol = (ω > 0.99 ? 3e-6 : 2e-7)
        end
        # No rotation: uniform, <I> = 1 for every i★.
        for i in (0.0, 0.7, π / 2, 2.9)
            @test _gd_disc_mean(i, 0.0, 0.25) ≈ 1.0 atol = 1e-15
        end
        # i★ and π − i★ see the same disc (N/S symmetry).
        @test _gd_disc_mean(0.4, 0.8, 0.25) ≈ _gd_disc_mean(π - 0.4, 0.8, 0.25) rtol = 1e-14

        # Derivatives in i★, ω and β through ForwardDiff, against central differences.
        for (i, ω, β) in ((1.501, 0.1042, 0.185), (0.4, 0.6, 0.25), (2.6, 0.9, 0.08),
                          (0.05, 0.99, 0.3))
            x = [i, ω, β]
            g = ForwardDiff.gradient(v -> _gd_disc_mean(v[1], v[2], v[3]), x)
            h = 1e-6
            fd = [(_gd_disc_mean((x .+ h .* (1:3 .== k))...) -
                   _gd_disc_mean((x .- h .* (1:3 .== k))...)) / 2h for k in 1:3]
            @test g ≈ fd rtol = 1e-6
        end

        # The likelihood's contexts share one average per β: each equals the
        # context built on its own.
        @test Nereus._gd_context(1.1, 0.3, 0.6, 0.2, _gd_disc_mean(1.1, 0.6, 0.2)) ===
              gd_context(1.1, 0.3, 0.6, 0.2)
    end

    @testset "brightness from cos²θ, without acos" begin
        # `gd_brightness` takes cos²θ = z★² and sin²θ = 1 − cos²θ instead of θ =
        # acos|z★|, the Roche radius by Newton from r = 1 below w = ω sinθ = 0.7
        # (closed form above), and g^p as exp((p/2) log g²). Against a BigFloat
        # reference, and against the acos route (`local_gravity`) to that
        # route's own accuracy: its closed-form radius cancels at small w, to
        # ~1e-16 / w relative.
        setprecision(BigFloat, 256) do
            for ωf in (1e-4, 0.01, 0.1, 0.3, 0.6, 0.7, 0.75, 0.9, 0.99, 0.999),
                c in range(0, 1; length = 101)
                c2 = c^2; s2 = 1 - c2
                Ω2 = (big(min(ωf, 0.9999)) * Nereus._OMEGA_CRIT_INTERNAL)^2
                w = big(ωf) * sqrt(big(s2))
                r = w < 1e-40 ? big(1.0) : (3 / w) * cos((big(π) + acos(w)) / 3)
                ref = (Ω2 * r * s2 - 1 / r^2)^2 + Ω2^2 * r^2 * s2 * c2
                g2 = Nereus._gd_gravity2(c2, s2, ωf)
                @test g2 ≈ ref rtol = 2e-13
                @test g2 ≈ local_gravity(acos(c), ωf)^2 rtol = 1e-12 + 1e-13 / Float64(w)
            end
        end
        for ωf in (1e-4, 0.01, 0.1, 0.5, 0.9, 0.999), (i, λ) in ((1.1, 0.4), (0.2, -2.0))
            ctx = gd_context(i, λ, ωf, 0.25)
            for x in -0.95:0.1:0.95, y in -0.95:0.1:0.95
                x^2 + y^2 < 1 || continue
                yr = -(x * ctx.sλ + y * ctx.cλ)
                zs = yr * ctx.si + sqrt(1 - x^2 - y^2) * ctx.ci
                old = local_gravity(acos(min(abs(zs), 1.0)), ctx.ω)^ctx.p * ctx.scale
                s = sqrt(max(1 - zs^2, 0.0))
                @test gd_brightness(ctx, x, y) ≈ old rtol = 1e-12 + 1e-13 / max(ωf * s, 1e-300)
            end
        end
        # ForwardDiff through it, in (x, y, ω, i★, λ, β), against central differences
        for (ωf, x, y) in ((0.1, 0.3, 0.5), (0.6, -0.2, 0.7), (0.95, 0.5, -0.4),
                           (0.998, 0.1, 0.2))
            f(v) = gd_brightness(gd_context(v[4], v[5], v[3], v[6]), v[1], v[2])
            v0 = [x, y, ωf, 1.1, 0.4, 0.25]
            g = ForwardDiff.gradient(f, v0)
            h = 1e-6
            fd = [(f(v0 .+ h .* (1:6 .== k)) - f(v0 .- h .* (1:6 .== k))) / 2h for k in 1:6]
            @test g ≈ fd rtol = 1e-7
        end
    end

    # ================================================================
    # 2b. λ and i_star mean what they mean everywhere else
    # ================================================================
    # The rigid-rotation check above cannot catch a mirrored axis: it compares
    # the kernel with itself, and it passed for as long as the kernel disagreed
    # with rm.jl. These three compare it with the things it has to agree with.
    @testset "λ is the RM kernel's λ" begin
        # The RM anomaly vanishes where the planet sits on the projected spin
        # axis, and is extremal on the projected equator. Read both directions
        # off `rm_signal`, then ask the brightness map what is there. Seen
        # equator-on, the axis runs pole to pole and the equator is the dimmest
        # line on the disc.
        wf, ρ = 0.6, 0.8
        on_pole_axis = gd_brightness(0.0, ρ, π / 2, 0.0, wf)
        for λ in deg2rad.((-150.0, -60.0, 20.0, 40.0, 110.0))
            φs = range(0, π; length = 36_001)
            φ0 = φs[argmin([abs(rm_signal(sin(φ), cos(φ), 1.0, 1.0, λ)) for φ in φs])]
            ax = (sin(φ0), cos(φ0))                  # RM: zero velocity
            eq = (cos(φ0), -sin(φ0))                 # RM: extremal velocity
            centre = gd_brightness(0.0, 0.0, π / 2, λ, wf)
            for sgn in (-1, 1)
                @test gd_brightness(sgn * ρ * ax[1], sgn * ρ * ax[2], π / 2, λ, wf) ≈
                      on_pole_axis rtol = 1e-6
                @test gd_brightness(sgn * ρ * eq[1], sgn * ρ * eq[2], π / 2, λ, wf) ≈
                      centre rtol = 1e-6
            end
        end
    end

    @testset "i_star is measured like the orbit's inclination" begin
        # cos ψ = cos i★ cos i + sin i★ sin i cos λ (what `compute_derived`
        # reports) only holds if i★ and the orbital i are angles from the SAME
        # line of sight. Then ψ = 0 -- λ = 0 and i★ = i -- puts the orbit in
        # the stellar equatorial plane, so the direction to the planet meets the
        # stellar surface on the equator, at every phase and every b. With the
        # brightness map's y axis mirrored against `planet_sky_position` the
        # same point read as latitude 2(90° − i) instead.
        wf, β = 0.6, 0.25
        P, e, ω, Tp, aRs = 3.0, 0.0, π / 2, 0.0, 6.0     # mid-transit at t = Tp
        for b in (0.2, 0.5, 0.8)
            ip = acos(b / aRs)
            ctx = gd_context(ip, 0.0, wf, β)
            equator = local_gravity(π / 2, ctx.ω)^ctx.p * ctx.scale
            for t in (-0.04, -0.015, 0.0, 0.015, 0.04)
                p = collect(planet_sky_position(Tp + t, P, e, ω, Tp, b, aRs))
                n = p ./ norm(p)
                @test n[3] > 0
                @test gd_brightness(ctx, n[1], n[2]) ≈ equator rtol = 1e-9
            end
        end

        # General obliquity. The orbit's pole is a point on the stellar sphere,
        # and its angle from the spin axis is ψ by definition, so the brightness
        # there is the brightness at colatitude ψ. Includes i★ > 90°.
        for (isd, λd, b) in ((35.0, -60.0, 0.5), (70.0, 40.0, 0.3), (15.0, 160.0, 0.7),
                             (120.0, 25.0, 0.6), (160.0, -100.0, 0.2))
            is, λ = deg2rad(isd), deg2rad(λd)
            ip = acos(b / aRs)
            p1 = collect(planet_sky_position(Tp - 0.05, P, e, ω, Tp, b, aRs))
            p2 = collect(planet_sky_position(Tp + 0.05, P, e, ω, Tp, b, aRs))
            n = normalize(cross(p1, p2))
            n[3] < 0 && (n = -n)                     # N/S symmetric: either pole
            ψ = acos(clamp(cos(is) * cos(ip) + sin(is) * sin(ip) * cos(λ), -1, 1))
            ctx = gd_context(is, λ, wf, β)
            @test gd_brightness(ctx, n[1], n[2]) ≈
                  local_gravity(ψ, ctx.ω)^ctx.p * ctx.scale rtol = 1e-9
        end
    end

    @testset "spin axis and its reverse are the same star" begin
        # Gravity darkening is blind to the SENSE of rotation, so reversing the
        # spin vector -- (i★, λ) -> (π − i★, λ + π) -- must change nothing. That
        # is also why i★ > 90° is a legitimate value and not an error.
        wf = 0.6
        for (is, λ) in ((0.4, 0.7), (1.1, -2.0), (1.5, 2.9)),
            (x, y) in ((0.4, -0.3), (-0.6, 0.5), (0.1, 0.85))
            @test gd_brightness(x, y, π - is, λ + π, wf) ≈
                  gd_brightness(x, y, is, λ, wf) rtol = 1e-9
        end
        # ...while i★ -> π − i★ ALONE is a different star: the pole that leans
        # toward the observer moves to the other side of the disc.
        @test !isapprox(gd_brightness(0.4, -0.3, π - 1.1, 0.7, wf),
                        gd_brightness(0.4, -0.3, 1.1, 0.7, wf); rtol = 1e-3)
    end

    # ================================================================
    # 3. Transit flux
    # ================================================================
    @testset "transit_flux_gd reduces to Mandel-Agol" begin
        u1, u2 = 0.35, 0.22
        ld = QuadLimbDark([u1, u2])
        rp = 0.116
        for x in -1.3:0.13:1.3
            y = 0.75
            z = sqrt(x^2 + y^2)
            ref = transit_flux(z, rp, u1, u2)
            # ω = 0 must be EXACT, not approximate -- the standard model is a
            # limit of this one, not a different model.
            @test transit_flux_gd(x, y, 1.0, rp, u1, u2, 1.2, 0.5, 0.0) ≈ ref atol = 1e-14
            @test transit_flux_gd(ld, x, y, 1.0, rp, 1.2, 0.5, 0.0) ≈ ref atol = 1e-14
        end
        # Behind the star: no transit, regardless of sky position.
        @test transit_flux_gd(0.0, 0.2, -1.0, rp, u1, u2, 1.2, 0.5, 0.7) == 1.0
        @test transit_flux_gd(ld, 0.0, 0.2, -1.0, rp, 1.2, 0.5, 0.7) == 1.0
        # Off the disc entirely: no transit.
        @test transit_flux_gd(ld, 3.0, 0.0, 1.0, rp, 1.2, 0.5, 0.7) ≈ 1.0 atol = 1e-14
    end

    @testset "Asymmetry is the signal" begin
        # The whole method rests on ingress and egress being unequal. For an
        # aligned orbit (λ = 0) across a star seen equator-on the chord is
        # symmetric about the spin axis, so the light curve stays symmetric;
        # a misaligned orbit breaks that symmetry.
        ld = QuadLimbDark([0.35, 0.22])
        rp, b, wf, i = 0.116, 0.75, 0.6, π / 2
        f(x, λ) = transit_flux_gd(ld, x, b, 1.0, rp, i, λ, wf)

        for x in (0.3, 0.55, 0.8)
            @test f(x, 0.0) ≈ f(-x, 0.0) rtol = 1e-10      # aligned: symmetric
        end
        λm = deg2rad(-60.0)                        # strongly misaligned
        @test !isapprox(f(0.55, λm), f(-0.55, λm); rtol = 1e-6)

        # Size of the effect for a fast-rotating A star: v sin i = 25.9 km/s.
        # At low i_star
        # the equatorial velocity -- hence the oblateness -- is larger, so the
        # asymmetry grows. It is NOT monotonic in i_star, though: two effects
        # compete. Falling i_star raises ω (more oblate, more contrast) but
        # swings the pole toward disc centre, which SHRINKS the brightness
        # gradient along the transit chord. The result has a shallow minimum
        # near i_star ~ 60 deg, so the light curve alone can admit two i_star
        # branches -- that is a property of the physics, not a bug, and it is
        # why the depth (which also shifts) carries information too.
        M_s, R_s = 1.60, 1.47
        asym(i_s) = begin
            wfi = omega_frac_from_veq(25.9 / sin(i_s), M_s, R_s)
            g(x) = transit_flux_gd(ld, x, b, 1.0, rp, i_s, λm, wfi)
            abs(g(0.55) - g(-0.55))
        end
        @test asym(deg2rad(15)) > asym(deg2rad(90))     # pole-on wins overall
        @test asym(deg2rad(20)) > asym(deg2rad(40))
        @test asym(deg2rad(90)) < 2e-4                  # equator-on: tens of ppm
        @test asym(deg2rad(15)) > 1e-4                  # pole-on: hundreds
    end

    @testset "omega_frac_from_veq" begin
        # v_crit for the Sun on the Roche definition: sqrt(2GM/3R_pol).
        @test omega_frac_from_veq(0.0, 1.0, 1.0) == 0.0
        v_crit_sun = sqrt(2 * 6.674e-11 * 1.989e30 / (3 * 6.957e8)) / 1e3
        @test omega_frac_from_veq(v_crit_sun, 1.0, 1.0) ≈ 1.0 atol = 1e-12
        @test omega_frac_from_veq(2 * v_crit_sun, 1.0, 1.0) ≈ 1.0 atol = 1e-12     # clamped

        # Round-trip against the Roche model, from first principles. Pick an
        # Ω/Ω_crit, build the star it implies, read off its equatorial velocity,
        # and require the conversion to recover the rotation rate we started
        # from. This is the check that would have caught v_eq/v_crit being
        # returned in place of Ω/Ω_crit -- the two differ by up to 3/2, which
        # is a factor ~2 in the light-curve asymmetry.
        #
        # Deliberately NOT asserted against published oblateness for KELT-9 b /
        # WASP-33 b: those come from full 2-D fits with their own adopted
        # stellar parameters, and reproducing them is a separate exercise from
        # showing this conversion is internally exact.
        # The package's own GM_sun and R_sun: a test of internal exactness has
        # to build v_eq with the constants `omega_frac_from_veq` inverts with.
        # (It carried its own 6.674e-11 × 1.989e30, which went 1.3e-4 off the
        # IAU GM_sun when src/constants.jl became the single source.)
        let GM_sun = Nereus.GM_SUN_SI, Rsun = Nereus.R_SUN_M
            for (M, Rpol) in ((1.60, 1.47), (1.98, 2.36), (0.9, 0.85))
                Ω_crit = sqrt(GM_sun * M / (1.5 * Rpol * Rsun)^3)
                for ω in (0.05, 0.2, 0.5, 0.8, 0.99)
                    R_eq = roche_radius(π / 2, ω) * Rpol * Rsun
                    v_eq = ω * Ω_crit * R_eq / 1e3            # km/s
                    @test omega_frac_from_veq(v_eq, M, Rpol) ≈ ω rtol = 1e-6
                end
            end
        end
    end

    @testset "Chromatic exponent" begin
        # n = 4 is the BOLOMETRIC value, not a monochromatic limit: it is
        # reached where x = hc/(λkT) ≈ 3.9207, i.e. λT ≈ 3.6698e-3 m·K. Bluer
        # bands exceed it, redder bands fall short.
        for T in (5000.0, 7437.0, 12_000.0)
            @test gd_beta_band(3.6698e-3 / T * 1e9, T) ≈ 0.25 rtol = 1e-3
        end
        # Rayleigh-Jeans limit (x -> 0): n -> 1, so β_eff -> β/4.
        @test gd_beta_band(1.0e7, 5000.0) ≈ 0.25 / 4 rtol = 1e-3
        # Redder band -> weaker contrast, monotonically.
        for λ in (400.0, 550.0, 790.0, 1200.0)
            @test gd_beta_band(λ, 7437.0) < gd_beta_band(λ * 0.8, 7437.0)
        end
        # An A9V host (7437 K) in the TESS band: the correction is 30-35%,
        # i.e. the size of the effect being measured -- not a refinement.
        β_tess = gd_beta_band(786.5, 7437.0)
        @test 0.60 < β_tess / 0.25 < 0.72
        @test gd_beta_band(475.0, 7437.0) > β_tess          # g\u2032 is stronger
    end

    # ================================================================
    # 4. Likelihood wiring -- the part that fails SILENTLY
    # ================================================================
    @testset "GD reaches the photometric likelihood" begin
        # A short synthetic transit sampled densely enough to resolve ingress
        # and egress separately; the GD signal lives in their difference.
        P, Tc, rp, b, aRs = round(2.827969 * 2^20) / 2^20, 2_460_000.0, 0.116, 0.75, 6.815
        # Tc is full BJD_TDB; P is a dyadic rational so Tp = Tc - P/4 is exact at 2.46e6
        # ODD sample count so index (n+1)/2 lands exactly on Tc -- the
        # reflection about mid-transit is then exact and the asymmetry metric
        # measures physics rather than a half-cadence offset against the
        # ingress slope (which alone forged ~46 ppm of spurious signal).
        # Offsets are multiples of 2^-20 d, so Tc + offset is exact at 2.46e6 and the
        # grid stays exactly symmetric about Tc.
        t = Tc .+ round.(range(-0.09, 0.09; length = 301) .* 2^20) ./ 2^20
        flux = ones(length(t))
        err = fill(2.4e-5, length(t))          # per-cadence, roughly

        fx(v) = Dict("type" => "FixedPrior", "args" => [v])

        function build(mode; extra = Dict{String, Any}(), exposure = 120.0)
            priors = Dict{String, Any}(
                "P_k1"      => fx(P),
                "Tc_k1"     => fx(Tc),
                "b_k1"      => fx(b),
                "rr_k1"     => fx(rp),
                "sesinw_k1" => fx(0.0),
                "secosw_k1" => fx(0.0),
                # rho_s that reproduces the adopted a/R*, so the geometry is the
                # adopted one rather than an arbitrary transit.
                "rho_s"     => fx(3π * aRs^3 / (6.674e-8 * (P * 86400)^2)),
                "offset_TESS"   => fx(0.0),
                "jitter_TESS"   => fx(0.0),
                "dilution_TESS" => fx(0.0),
                "q1_TESS"       => fx(0.33),
                "q2_TESS"       => fx(0.28),
            )
            merge!(priors, extra)
            cfg = Dict{String, Any}(
                "star"   => Dict("M_s" => 1.60, "R_s" => 1.47),
                "priors" => priors,
                "model"  => Dict("max_kplanet" => 1,
                                 "planet_modes" => [mode],
                                 "parametrization" => Dict("time" => "Tc",
                                                           "use_rho_s" => true)),
                "data"   => Dict("transit_photometry" => [Dict(
                    "instrument" => "TESS", "exposure_time" => exposure,
                    "values" => Dict("bjd" => t, "flux" => flux,
                                     "flux_err" => err))]),
            )
            data, irv, ipm = Nereus._build_data(cfg["data"])
            star = Nereus._build_star(cfg["star"])
            params, _, _ = Nereus._build_model(cfg, data, star, irv, ipm)
            return params, data
        end

        # The GD model carries exactly ONE extra free parameter, i_star:
        # gd_beta is fixed at the von Zeipel value and v_sin_i_star is shared
        # with the RM slot, so ω is derived, not sampled.
        gd_extra = Dict{String, Any}(
            "lambda_k1"    => fx(deg2rad(-60.0)),      # a misaligned λ
            "v_sin_i_star" => fx(25_900.0),            # m/s, spectroscopic
        )
        params_pm, data_pm = build("PM_ONLY")
        params_gd, data_gd = build("PM_GD"; extra = gd_extra)

        @test "i_star" in params_gd.layout.names
        @test "gd_beta_TESS" in params_gd.layout.names
        @test !("i_star" in params_pm.layout.names)
        # gd_beta must NOT be sampled by default -- a free β trades against
        # i_star for the same asymmetry.
        @test !("gd_beta_TESS" in params_gd.layout.unfrozen_names)
        @test "i_star" in params_gd.layout.unfrozen_names

        function ll_at(params, data, i_star_deg)
            θ = Nereus.Theta(params)
            idx = params.layout.systemic.i_star
            idx == 0 || (θ.values[idx] = deg2rad(i_star_deg))
            return Nereus.transit_log_likelihood(θ, data)
        end

        # (a) equator-on and pole-on must give DIFFERENT likelihoods. If the
        #     `gd` state never reached _phot_transit_product these would be
        #     bit-identical and the i_star posterior would come back flat --
        #     the exact silent failure this test exists to catch.
        ll_90 = ll_at(params_gd, data_gd, 90.0)
        ll_20 = ll_at(params_gd, data_gd, 20.0)
        @test isfinite(ll_90) && isfinite(ll_20)
        @test !isapprox(ll_90, ll_20; rtol = 1e-12)

        # (b) at v sin i -> 0 the GD model must collapse onto the plain one.
        params_z, data_z = build("PM_GD"; extra = merge(copy(gd_extra),
            Dict{String, Any}("v_sin_i_star" => fx(1.0))))
        @test ll_at(params_z, data_z, 55.0) ≈ ll_at(params_pm, data_pm, 90.0) rtol = 1e-9

        # (c) the predicted flux really is asymmetric about mid-transit, and
        #     more so pole-on. This is the observable, independent of logL.
        function depth_asym(params, data, i_star_deg)
            θ = Nereus.Theta(params)
            θ.values[params.layout.systemic.i_star] = deg2rad(i_star_deg)
            pred, _ = Nereus.phot_predictions(θ, data)
            m = (length(pred) + 1) ÷ 2                    # exact mid-transit
            return maximum(abs.(pred[1:(m - 1)] .- reverse(pred[(m + 1):end])))
        end
        @test depth_asym(params_gd, data_gd, 20.0) >
              depth_asym(params_gd, data_gd, 90.0)
        @test depth_asym(params_gd, data_gd, 20.0) > 5e-5   # vs a 24 ppm floor

        # λ = 0: the chord is symmetric about the projected spin axis, so the
        # light curve must be symmetric to machine precision no matter how
        # oblate the star is. This is the sharpest end-to-end null available --
        # it exercises the whole path (layout, decode, sky position, brightness)
        # and still has an exactly-known answer.
        params_a, data_a = build("PM_GD"; extra = merge(copy(gd_extra),
            Dict{String, Any}("lambda_k1" => fx(0.0))))
        @test depth_asym(params_a, data_a, 25.0) < 1e-15

        # (d) i_star runs over (0°, 180°). Past 90° the spin vector points away
        #     from the observer, which is a star like any other; the likelihood
        #     used to return -Inf there whatever the prior said, so a prior on
        #     (0, π) was silently cut to (0, π/2).
        function set_λ!(θ, params, λ_deg)
            θ.values[params.layout.name_to_idx["lambda_k1"]] = deg2rad(λ_deg)
            return θ
        end
        function ll_and_pred(i_star_deg, λ_deg)
            θ = set_λ!(Nereus.Theta(params_gd), params_gd, λ_deg)
            θ.values[params_gd.layout.systemic.i_star] = deg2rad(i_star_deg)
            pred, _ = Nereus.phot_predictions(θ, data_gd)
            return Nereus.transit_log_likelihood(θ, data_gd), pred
        end
        ll_110, pred_110 = ll_and_pred(110.0, -60.0)
        ll_70,  pred_70  = ll_and_pred(70.0, -60.0)
        @test isfinite(ll_110)
        @test !isapprox(ll_110, ll_70; rtol = 1e-9)        # not a relabelling
        #     ...and it is the SAME star as the reversed spin vector, end to end.
        ll_rev, pred_rev = ll_and_pred(70.0, 120.0)
        @test ll_110 ≈ ll_rev rtol = 1e-10
        @test pred_110 ≈ pred_rev rtol = 1e-12
        #     The ends stay closed: sin(i★) = 0 has no finite equatorial velocity.
        @test ll_and_pred(0.0, -60.0)[1] == -Inf
        @test ll_and_pred(180.0, -60.0)[1] == -Inf

        # (e) ForwardDiff through the whole gravity-darkened photometric
        #     likelihood -- disc average, brightness, sky position, transit
        #     window and sub-sample gate -- against central differences, on the
        #     2-min cadences (one evaluation each) and on 10-min ones (ten
        #     sub-samples each). Geometry, limb darkening, i★, λ and v sin i★.
        gnames = ["i_star", "lambda_k1", "v_sin_i_star", "b_k1", "rr_k1", "rho_s",
                  "Tc_k1", "q1_TESS"]
        for exposure in (120.0, 600.0)
            pg, dg = build("PM_GD"; extra = gd_extra, exposure)
            @test Nereus._phot_n_super(dg) == (exposure > 180 ? 10 : 1)
            idx = [pg.layout.name_to_idx[nm] for nm in gnames]
            v0 = Nereus.Theta{Float64}(pg).values[idx]
            v0[1] = deg2rad(50.0)
            function ll_of(v)
                θ = Nereus.Theta{eltype(v)}(pg)
                θ.values[idx] .= v
                return Nereus.transit_log_likelihood(θ, dg)
            end
            g = ForwardDiff.gradient(ll_of, v0)
            fd = map(eachindex(v0)) do k
                # Tc is a full BJD (2.46e6): a power-of-two step is exactly
                # representable there, so the difference carries no rounding.
                h = gnames[k] == "Tc_k1" ? 2.0^-20 : 1e-6 * max(abs(v0[k]), 1e-3)
                e = (1:length(v0)) .== k
                (ll_of(v0 .+ h .* e) - ll_of(v0 .- h .* e)) / 2h
            end
            @test all(isfinite, g)
            @test g ≈ fd rtol = 1e-5
        end
    end

    # ================================================================
    # 5. Default prior on i_star
    # ================================================================
    @testset "default i_star range follows what the data can tell" begin
        # No data, so an anchor that needs none (phic is measured from the data).
        mk(mode; kw...) = Nereus.Params(; max_kplanet = 1, planet_modes = [mode],
            instruments = Nereus.InstrumentConfig(rv = ["HARPS"], pm = ["TESS"]),
            parametrization = Nereus.ParametrizationConfig(time = :Mo),
            M_s = 1.60, R_s = 1.47, kw...)
        hi(p) = p.config.priors["i_star"].hi

        # Re-pinned (was π/2): gravity darkening alone cannot tell a spin
        # vector from its reverse, and (0, π/2) held each solution once -- with
        # a wall at i★ = 90° that an equator-on star railed against, splitting
        # its posterior into two λ lobes π apart. Now (0, π), i★ a polar angle
        # (`polar_lift`), and the draws put in one representative of the spin
        # by `spin_flip`.
        p_gd = mk(Nereus.RVPM_GD)
        @test hi(p_gd) ≈ π
        @test Nereus.spin_flip(p_gd) !== nothing
        ig = findfirst(==("i_star"), p_gd.layout.unfrozen_names)
        @test is_cyclic_inclination(p_gd.layout.unfrozen_priors[ig])
        # With RM velocities the sense of rotation is measured and λ is no
        # longer free to absorb the reversal: i★ > 90° is then a distinct star,
        # and a prior that stops at 90° excludes half of them.
        p_rm = mk(Nereus.RVPM_RM_GD)
        @test p_rm.config.priors["i_star"].lo == 0.0
        @test hi(p_rm) ≈ π
        # ...and the sense of rotation is measured: no spin flip.
        @test Nereus.spin_flip(p_rm) === nothing
    end
end
