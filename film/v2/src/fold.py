"""The goal density becomes a landscape, a torus, a destination behind a wall."""

import numpy as np
from numpy import cos, exp, pi, sin

from engrave import C0, PEACH, PLANE, E, intro
from letter import words
from stage import (
    A,
    Flight,
    Ry,
    Rz,
    Z,
    ang,
    derivative,
    frost,
    gate,
    glass,
    gm,
    lamp,
    mix,
    rad,
    rgb,
    spectrum,
    tau,
    track,
    unit,
    xyz,
)

DOOR = Flight("narrow_passage")
G = A([3.35, 0, 2.75])
GOAL_R = 1.85
GOAL_AXIS = Ry(55 * rad)


def target_plate(S, t, center, R, angle_offset=0.0):
    # The torus density on its equatorial plane, phi = exp(-d^2/(2 sigma^2)).
    # Its height is exaggerated while the print folds into 3-D.
    unfold = E(t, 10.55, 13.37)
    zfactor = gate(t, 11.85, 14.10, 15.71, 17.86)
    level = gate(t, 10.47, 11.48, 17.19, 18.35)
    rad0 = GOAL_R * gm(0.047, 1.0, unfold)
    sharp = mix(0.66, 0.45, E(t, 11.35, 13.3))
    scale = rad0 / GOAL_R

    def surf(r, a):
        d = (r - GOAL_R) / sharp
        f = exp(-0.5 * d * d)
        pos = xyz(r * cos(a), r * sin(a), zfactor * (1.54 * f - 0.1))
        return center + pos @ R.T * scale, f

    if level > 0.004:
        # Fine slices make a coherent moving set of latitudes. White hatching
        # is sampled on the very same mesh as the solid colour underneath.
        az = ang(300)[None, :] + angle_offset
        r = np.linspace(0.001, 3.99, 133)[:, None]
        p, f = surf(r, az)
        m = gate(t, 11.48, 12.89, 16.32, 17.35)
        if m > 0.0001:
            col = spectrum(
                [
                    (0.0, "fbfbff"),
                    (0.03, "f7fcff"),
                    (0.17, "dcf3ff"),
                    (0.41, "9bddff"),
                    (0.65, "4a95f8"),
                    (0.83, "4651ca"),
                    (0.95, "322e98"),
                    (1.0, "4a37a7"),
                ],
                f,
            )
            sun = 1 + f * (0.136 * sin(az - 0.2 * t) - 0.095 * cos(az * 2 - 0.49 * t))
            col = mix(rgb("f9f9ff"), np.minimum(1.0, col * sun[:, :, None]), m)
            S.surface(
                p,
                frost("ffffff", 1.0, 0.0, 1.0),
                v=True,
                attr=np.concatenate(
                    [col**2, np.broadcast_to(m**0.4 * E(r, 3.72, 2.78)[..., None], (*p.shape[:2], 1))],
                    axis=-1,
                ),
            )
        pale = mix(rgb("657dc8"), rgb("f2fbff"), E(f, 0.08, 0.82)[..., None] * m)
        horiz = np.linspace(0.009, 1.0, len(r))[:, None]
        pulse = 0.66 + 0.29 * sin((horiz * 18.0 - t * 1.31) * pi * 2)
        alpha = level * (0.24 + 0.65 * f) * (0.68 + 0.32 * pulse) * E(r, 3.77, 2.62) * E(r, 0.04, 0.75)
        S.strips(p, pale, 0.78 + f * 0.59, alpha, True, bias=0.011 * scale)
        # A travelling contour crosses the crest once per beat.
        for k in range(9):
            j = (k / 9 + t * 0.198) % 1.0
            q = E(j, 0.02, 0.14) * E(j, 0.99, 0.81)
            line, phi = surf(3.99 * j, az[0])
            S.line(
                line,
                mix(rgb("434ccd"), rgb("cfffff"), phi),
                1.58,
                q * 0.672 * level * E(j, 0.946, 0.73),
                True,
                bias=0.008 * scale,
            )
        az = ang(140)[:, None] + angle_offset
        rr = np.linspace(0.002, 4.0, 105)[None, :]
        p, f = surf(rr, az)
        w = level * 0.26 * (0.46 + 0.54 * f) * E(rr, 3.89, 2.96) * E(rr, 0.04, 0.62)
        S.strips(p, mix(rgb("4a55ab"), rgb("adfeff"), f[..., None] * m), 0.86, w, bias=0.01 * scale)
        n = 75
        ii = np.arange(n)[:, None]
        u = np.linspace(0, 1, 129)[None, :]
        rr = GOAL_R + (0.04 + 0.37 * (1 - u) ** 1.2) * sin(ii * 7.475 + 4 * u + t * 0.23)
        az = (
            ii * 0.479
            + (0.41 + 0.88 * (0.5 + 0.5 * cos(5.18 * ii))) * u
            + 0.33 * t
            + 0.012 * sin(17 * u + ii)
        )
        p, f = surf(rr, az)
        p += R[:, 2] * scale * (0.008 + 0.033 * np.sin(4 * u + ii) ** 2)[..., None]
        colors = spectrum(
            [(0.0, "3f50e6"), (0.45, "18ccc1"), (0.75, "ff922a"), (1, "fffaf0")],
            (0.5 + 0.5 * sin(ii * 11.44)),
        )
        pulse = E(u, 0.0, 0.93) * E(u, 1.0, 0.95)
        S.strips(p, colors, (0.53 + 0.83 * u), level * 0.65 * pulse, bias=0.012 * scale)
        # Spiral streaks connect into the little central compass from the opening.
        n = 220
        j = np.arange(n)[:, None]
        q = np.linspace(0.0, 1.0, 122)[None, :]
        f = 0.5 + 0.5 * cos(7.536 * j)
        u = (q + 0.025 * cos(j)) % 1.0
        a = ang(n)[:, None] + 0.13 * t + 0.13 * cos(3.253 * j) + 0.6 * q * q + 0.047 * sin(7 * q + 3.9 * j)
        r2 = GOAL_R + (0.1 + 2.92 * f**0.47) * (1 - q) ** 1.08
        p, phi = surf(r2, a)
        frac = (q * 0.73 - 0.4 * t + 7.39 * j) % 1.0
        c = spectrum([(0.0, "8061ce"), (0.48, "2573da"), (1.0, "26c8c2")], f)
        S.strips(
            p,
            c,
            0.91 + 0.57 * frac,
            level * E(q, 0.0, 0.5) * E(q, 1.0, 0.76) * (0.11 + 0.81 * frac**7),
            bias=0.016 * scale,
        )
    main = gate(t, 10.57, 11.36, 17.66, 18.69)
    if main > 0.005:
        u = ang(480)
        p = surf(GOAL_R, u)[0] + R[:, 2] * (0.035 * scale)
        unit(derivative(p, 0, True))
        s = 0.5 + 0.5 * sin(14 * u + 1.15 * t)
        # The glass crown carries one rising maximum, not a drone trajectory.
        S.tube(
            p,
            scale * (0.035 + 0.016 * s) * main,
            glass("ffba4b", 0.095 * scale, 1.458, 0.02, 0.6),
            14,
            True,
            guide=R[:, 2],
        )
        for sign in [-1, 1]:
            ring = surf(GOAL_R + sign * 0.121, u)[0] + R[:, 2] * 0.021 * scale
            S.line(ring, "ffac41", 1.5, main * 0.9, True, bias=0.01 * scale)
        for k in range(14):
            ang1 = k * tau / 14 + 0.21 * t
            center1 = surf(GOAL_R, ang1)[0] + R[:, 2] * 0.078 * scale
            S.ball(center1, (0.055 + 0.008 * cos(4 * t + k)) * scale * main, lamp("fff0bb", 1.46, 0.45), 22)
        u = np.linspace(0.0, 1, 192)
        echo = E(t, 10.56, 11.52)
        # Shells of sample particles, sweeping up the gradient into the crest.
        # Contours below the wire stay on the physical surface.
        k = E(t, 12.76, 13.71) * E(t, 17.65, 16.53)
        if k > 0.001:
            j = np.arange(36)[:, None]
            w = np.linspace(0.0, 1.0, 161)[None, :]
            a0 = j * tau / 36 + 0.16 * t + 0.053 * sin(7.9 * j)
            r2 = GOAL_R + (1 - w) ** 1.68 * (3.68 + 0.49 * sin(9.24 * j))
            a = a0 - 1.02 * (1 - w) ** 1.32 + 0.014 * sin(9 * w + 13.43 * j)
            surfpts, _ = surf(r2, a)
            p = surfpts + (0.072 + 0.116 * (1 - w) ** 1.4)[..., None] * scale * R[:, 2]
            val = (w - 0.72 * t + 0.47 * j) % 1.0
            vel = k * E(w, 0.0, 0.42) * E(w, 1.0, 0.92)
            dye = spectrum(
                [(0.0, "10c6d2"), (0.31, "2164da"), (0.67, "ffffff"), (0.76, "ff983d"), (1.0, "ff6938")],
                (0.5 + 0.5 * sin(7.22 * j)),
            )
            S.strips(p, dye, 1.4 + 1.37 * val, vel * (0.16 + 0.84 * val**6), bias=0.004)
            S.strips(p + R[:, 2] * 0.031, dye, 0.9, vel * 0.51, bias=0.011)
            head = (0.72 * t - 0.47 * j) % 1.0
            mark = ((head * (len(w[0]) - 1)).astype(int))[:, 0]
            bead = p[np.arange(len(j)), mark]
            S.dot(bead, dye[:, 0], 5.1, k * E(head[:, 0], 0.1, 0.33) * E(head[:, 0], 1.0, 0.92))
        # The original straight projections remain visibly separate from the field.
        if t < 12.8:
            a = ang(14)[:, None] + angle_offset
            pts = surf(u[None, :] * GOAL_R, a)[0] + 0.007 * scale * R[:, 2]
            S.strips(pts, PEACH, 0.95, E(t, 12.68, 11.63) * echo * E(u, 0.0, 0.76), bias=0.009 * scale)


def fieldcam(S, t):
    spin = E(t, 16.02, 19.89)
    width = track(
        t,
        (12, 2.1),
        (13.02, 4.02),
        (13.73, 6.97),
        (14.6, 9.44),
        (16.36, 10.64),
        (17.72, 12.9),
        (19.9, 18.68),
        (21.85, 19.3),
        (23.09, 17.65),
        (24.57, 10.68),
    )
    el = track(
        t,
        (12, 90.0),
        (12.8, 68.0),
        (14.48, 28.0),
        (16.0, 23.0),
        (17.64, 43.0),
        (19.45, 66.0),
        (21.11, 54.0),
        (22.4, 42.0),
        (23.09, 40.0),
        (24.65, 34.0),
    )
    az = track(
        t,
        (12, 0.0),
        (13.7, -26.0),
        (16.0, -7.0),
        (18.4, 16.0),
        (20.14, 3.0),
        (21.86, -19.0),
        (23.09, -24.0),
        (24.6, -39.0),
    )
    offset = mix(-0.202 * gate(t, 12.86, 14.20, 16.55, 18.25), 0.0, spin)
    aim = mix(G, A([0.0, 0.0, 2.13]), E(t, 16.86, 20.33))
    aim += Z * 0.51 * gate(t, 12.92, 14.21, 16.16, 17.28)
    y = track(
        t,
        (12, 0.0),
        (13.09, 0.0),
        (14.38, 0.001),
        (17, 0.006),
        (19.52, 0.035),
        (21.91, 0.014),
        (23.09, 0.008),
        (24.6, 0.0),
    )
    S.cam(
        aim,
        width,
        el,
        az,
        lens=track(t, (12, 1.75), (14.57, 1.34), (17, 1.26), (20, 1.6), (23.09, 1.5), (24.56, 1.12)),
        offset=(offset + 0.141 * E(t, 17.7, 20.29), y),
    )
    S.gain = 0.57 * E(t, 12.03, 13.41)
    S.grid = 0.585 + 0.415 * E(t, 17.0, 19.0)
    S.top = mix(rgb("f7f8ff"), rgb("f1f6ff"), E(t, 12.1, 15.4))
    S.base = "fffffc"
    S.light_turn = 0.4 * t + 0.16
    S.light = unit([-0.52, 0.48, 1])
    S.shadow = 0.78
    S.area = 16.0
    S.bloom = 0.3
    S.aperture = 7 * gate(t, 12.3, 13.9, 16.4, 18.6)
    S.farblur = 0.095
    if t < 18.7:
        target_plate(S, t, G, Ry(55 * rad * spin))


def transit(S, t):
    if t < 12:
        intro(S, t)
        if t > 10.46:
            target_plate(
                S,
                t,
                C0,
                PLANE
                @ Rz(
                    track(t, (0, 22.0), (2.93, 56.0), (4.96, 79.0), (6.87, 75.0), (9.9, 65.0), (12, 51.0))
                    * rad
                ),
            )
    else:
        if t < 23.09:
            fieldcam(S, t)
        if t > 17.26:
            from passage import pass_rig

            pass_rig(S, t)
    return S.render()


def transit_text(im, t):
    words(im, t, ("A field", "draws them in."), 1206, 269, 89, 13.91, 16.83, 0.66)
    words(im, t, ("Walls bend", "the flow."), 106, 342, 91, 19.47, 23.54, 0.70)
