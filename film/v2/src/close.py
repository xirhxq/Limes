"""Match the last fourteen sparks to the first three edges of the glass bands."""

import math

from numpy import cos, sin

from fountain import SCALE, SPIKES, aligned, exitglass, pathf
from jewel import PALETTE, band
from stage import (
    Rz,
    Z,
    ang,
    bell,
    circle,
    ease,
    gate,
    glass,
    mix,
    rad,
    rgb,
    smoother,
    spectrum,
    tau,
    track,
    unit,
)


def coda(S, t):
    C = 1.02 * Z
    # Local units here, scaled metres in the preceding shot. The projected rays
    # coincide, including the derivative across 62 s.
    orient, w0, l0 = pathf(t)
    yaw = -math.atan2(orient[1, 0], orient[0, 0])
    elevation = 90 - math.acos(orient[2, 2]) / rad
    change = smoother(t, 62, 62.94)
    finish = ease(t, 65.5, 68.5)
    turn = mix(
        yaw,
        track(
            t,
            (61.0, 1.55),
            (62.0, 1.34),
            (63.15, 0.64),
            (64.75, -1.41),
            (66.6, -2.99),
            (68.35, -3.576),
            (72.0, -3.72),
        ),
        change,
    )
    width = mix(
        w0 / SCALE,
        track(
            t,
            (61, 8.04),
            (62, 7.74),
            (63.33, 4.07),
            (64.17, 3.24),
            (65, 3.78),
            (66.1, 6.21),
            (67.7, 8.94),
            (72, 9.12),
        ),
        change,
    )
    elev = mix(
        elevation,
        track(
            t,
            (61, 84.0),
            (62, 72.0),
            (63, 39.0),
            (64.13, 16.0),
            (65.45, 26.0),
            (66.52, 34.0),
            (69.0, 42.0),
            (72.0, 44.0),
        ),
        change,
    )
    lens = mix(l0, 1.12 + 0.56 * finish, change)
    S.cam(C, width, elev, 0, lens, (-0.184 * ease(t, 65.63, 67.62), -0.004 * change))
    dawn = smoother(t, 62.36, 64.50)
    S.grid = 0.52
    S.gain = (0.41 - 0.30 * finish) * dawn
    S.shadow = 0.65 * dawn
    S.area = 6.5
    S.light = unit([-0.14, -0.48, 1])
    S.soft = 1.62
    S.light_turn = 0.27 * t + 0.9
    S.disp = 0.0012 * ease(t, 65.42, 66.8)
    S.aperture = 8 * ease(t, 62.62, 63.88) * (1.0 - finish)
    S.farblur = 0.06
    S.bloom = 0.49 + 0.17 * bell(t, 62.76, 0.41) - 0.11 * dawn
    S.dark = 1.0 - dawn
    S.top = spectrum(
        [(0.0, "05071a"), (0.31, "142451"), (0.64, "789adf"), (0.88, "e6f2ff"), (1.0, "f1f5f6")], dawn
    )
    S.base = spectrum(
        [(0.0, "101830"), (0.12, "243d78"), (0.32, "98dafa"), (0.60, "f2f8ff"), (1.0, "ffffff")], dawn
    )
    M = Rz(turn)
    if t < 63.75:
        exitglass(S, t, C, M, 1.0)
    volume = ease(t, 62.34, 63.91)
    if volume > 0.0001:
        U = ang(360)
        for k in range(3):
            p = C + aligned(k, U + k * tau / 3, t) @ M.T
            tw = U + 0.65 * sin(2 * U)
            mat = glass(PALETTE[k], 0.132, 1.496, 0.003, 1.2)
            pts = band(S, p, 0.003 + 0.369 * volume, 0.002 + 0.077 * volume**0.56, tw, mat, sides=32)
            light = gate(t, 62.34, 62.73, 63.05, 63.94)
            if light > 0.001:
                c = rgb(SPIKES[k]) + 0.12
                for j in (0, 16):
                    a = light * (0.65 + 0.35 * cos(U * 4 - 4.14 * t + k))
                    S.line(pts[:, j], c, 2.17, a, True, bias=0.021)
                    S.line(pts[:, j], c, 14.5, 0.16 * a, True, bias=0.021)
    ring = ease(t, 63.29, 64.62)
    if ring > 0.002:
        S.tube(C + circle(400, 1.874) @ M.T, 0.026 * ring, glass("d1e8ff", 0.078, 1.52, 0.03, 0.35), 20, True)
    return S.render()
