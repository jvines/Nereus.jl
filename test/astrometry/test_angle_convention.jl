# The (ω, Ω) convention of an RV + astrometry orbit, pinned against an orbit
# built from the definitions alone, with no Nereus or PlanetOrbits code.
#
# Definitions (frame East, North, z AWAY from the observer; RV > 0 receding):
#   Ω_rec : position angle (E of N) of the node where the COMPANION recedes,
#   ω_c   : the companion's argument of periastron from that node, along the
#           motion; i < 90° moves the companion counter-clockwise (PA grows).
#   The star moves opposite, scaled by M_B/M_tot: ω★ = ω_c + π.
#
# Nereus samples ω★ (the RV's) and an Ω in orvara's convention, the node where
# the companion moves TOWARD the observer: Ω = Ω_rec + π. Collaborators compare
# against orvara (same pair) and Exo-Striker (ω★ with Ω_rec), so a change of
# either angle's meaning must fail here.

@testset "angle convention: ω★ and orvara's Ω" begin
    GM = 2.959122082855911e-4            # G M_sun [AU^3 d^-2]
    AUD = 1731456.836805555              # AU/d -> m/s

    function truth(t, P, e, i, ωc, Ωrec, tp, MA, MB, plx)
        a = (GM * (MA + MB) * (P / 2π)^2)^(1 / 3)
        n̂ = (sin(Ωrec), cos(Ωrec), 0.0)
        q̂ = (cos(i) * cos(Ωrec), -cos(i) * sin(Ωrec), sin(i))
        function pos(tt)
            E = kepler_solve(mod2pi(2π * (tt - tp) / P), e)
            ν = 2atan(sqrt(1 + e) * sin(E / 2), sqrt(1 - e) * cos(E / 2))
            r = a * (1 - e * cos(E))
            u = ν + ωc
            return r .* (cos(u) .* n̂ .+ sin(u) .* q̂)
        end
        p = pos(t)
        h = 1e-3
        vz = (pos(t + h)[3] - pos(t - h)[3]) / (2h) * AUD
        return p[1] * plx, p[2] * plx, -(MB / (MA + MB)) * vz
    end

    MA, MB, plx, tp = 1.534, 0.1644, 13.68, 2_455_000.0
    ts = range(2_450_000.0, 2_462_000.0; length = 61)
    # (P, e, i, ω_c, Ω_rec): an HIP 107122 B-like orbit and two generic ones.
    for (P, e, ideg, ωcdeg, Ωdeg) in ((6837.3, 0.56, 124.6, 318.72, 348.61),
                                     (6837.3, 0.56, 124.6, 250.0, 70.0),
                                     (2000.0, 0.30, 50.0, 40.0, 300.0))
        i, ωc, Ωrec = deg2rad(ideg), deg2rad(ωcdeg), deg2rad(Ωdeg)
        ωstar = ωc + π
        a = Nereus.a_from_P(P, MA + MB)
        K = MB / (MA + MB) * 2π * a * sin(i) / (P * sqrt(1 - e^2)) * AUD

        rms_rel(ω, Ω) = begin
            orb = Nereus.build_orbit(P, e, ω, Ω, i, MA, MB, tp, plx)
            sqrt(sum(ts) do t
                x, y, _ = truth(t, P, e, i, ωc, Ωrec, tp, MA, MB, plx)
                dx, dy = Nereus.relastrom_offset(orb, t)
                (dx - x)^2 + (dy - y)^2
            end / length(ts))
        end
        rms_reflex(ω, Ω) = begin
            orb = Nereus.build_orbit(P, e, ω, Ω, i, MA, MB, tp, plx)
            f = -MB / (MA + MB)
            sqrt(sum(ts) do t
                x, y, _ = truth(t, P, e, i, ωc, Ωrec, tp, MA, MB, plx)
                dx, dy = Nereus.star_reflex_offset(orb, t, MB)
                (dx - f * x)^2 + (dy - f * y)^2
            end / length(ts))
        end
        rms_rv(ω) = sqrt(sum(ts) do t
            _, _, v = truth(t, P, e, i, ωc, Ωrec, tp, MA, MB, plx)
            (Nereus.rv_keplerian(t, P, K, e, ω, 0.0, tp) - v)^2
        end / length(ts))

        # The RV fixes ω to the star's.
        @test rms_rv(ωstar) < 1e-2
        @test rms_rv(ωc) > 100
        # With ω★, the sky needs Ω = Ω_rec + π (orvara), not Ω_rec.
        @test rms_rel(ωstar, Ωrec + π) < 1e-6
        @test rms_reflex(ωstar, Ωrec + π) < 1e-6
        @test rms_rel(ωstar, Ωrec) > 10
        @test rms_reflex(ωstar, Ωrec) > 1
    end
end
