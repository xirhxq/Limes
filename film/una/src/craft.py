"""Unbranded quadrotor, simplified to four arms, rotating blades and one lens.
The same rig can be rendered as vellum ink or as satin porcelain."""

import numpy as np
from numpy import cos, pi, sin

from stage import (
    A,
    Rz,
    ang,
    arc,
    ease,
    framing,
    glass,
    lamp,
    metal,
    mix,
    pearl,
    rgb,
    tau,
    unit,
    xyz,
)

VIOLET = "4e41a2"
AMBER = "ff7900"
COBALT = "305ee7"
JADE = "11afac"
HUB = A([0.125, -0.107, 0.036])
ROTOR = 0.092


def ruled(S, p, ax, q, t, scale, alpha, live=1):
    if alpha < 0.002:
        return
    # The ruler is attached to the rotor plane, including when the camera banks.
    dye = "6956ae"
    f = "#ff8200"
    for k, step in enumerate([1.026, 1.068, 1.177]):
        S.ring(
            p,
            step * scale,
            dye,
            [0.96, 0.5, 0.54][k],
            alpha * [0.54, 0.6, 0.35][k],
            ax,
            n=175,
            bias=0.0003,
        )
    a = ang(128)
    z = np.arange(128)
    r = arc(a) @ ax.T
    u = scale * np.where(z % 16 == 0, 1.119, np.where(z % 4 == 0, 1.083, 1.049))
    S.lineseg(
        p + scale * r * 1.028, p + u[:, None] * r, dye, np.where(z % 16 == 0, 1.36, 0.65), alpha * 0.7
    )
    for k in range(4):
        b = (k + 0.2) * pi * 0.5 + t * 0.17 * q * live
        S.ring(p, scale * 1.105, dye, 1.1, alpha * 0.73, ax, a=b + 0.27, b=b + 1.2, n=49)
        S.ring(p, scale * 1.105, f, 2.74, alpha * 0.96, ax, a=b + 0.048, b=b + 0.249, n=25)
        d = ax @ arc(k * pi * 0.5)
        corner = p + 1.177 * scale * d
        wid = scale * 0.014
        S.line(
            corner
            + wid * A([ax[:, 0] * i + ax[:, 1] * j for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]),
            VIOLET,
            1.35,
            alpha * 0.89,
            loop=True,
        )
    if S.scale(p) * scale > 320 * S.f:
        line = arc(ang(36)) @ ax.T
        S.lineseg(p + scale * line * 0.809, p + scale * line * 0.91, dye, 1.0, alpha * 0.64)


def blade(S, c, U, k, phi, mat, cap, detail=2, scale=1):
    # A tapered, twisted airfoil with a lacquered tip.
    side = 1 if k % 2 else -1
    q = np.array(
        [0.0, 0.05, 0.12, 0.20, 0.27, 0.33, 0.46, 0.64, 0.78, 0.894, 0.949, 0.975, 0.992, 0.9996]
    )
    if detail == 0:
        q = q[[0, 2, 4, 6, 8, 10, 13]]
    w = (
        np.interp(q, [0, 0.1, 0.17, 0.30, 0.53, 0.82, 0.958, 1], [4, 5, 3.4, 9.7, 9.35, 7.1, 5.0, 0.4])
        * 0.001
    )
    phi = phi + np.array([0, pi])
    m = (q**1.9 * -0.009 + 0.003 * sin(q * pi)) * side
    for angle in phi:
        R = U @ Rz(angle)
        C = c + xyz(q * ROTOR, m, 0.0008 * sin(q * tau)) @ R.T * scale
        pitch = side * (0.22 - 0.14 * q)
        dx = R[:, 1] * cos(pitch[:, None]) + R[:, 2] * sin(pitch[:, None])
        dy = R[:, 2] * cos(pitch[:, None]) - R[:, 1] * sin(pitch[:, None])
        a = ang(12 if detail > 0 else 6)[None, :, None]
        N = unit(dx[:, None, :] * cos(a) * 0.195 + dy[:, None, :] * sin(a))
        pos = C[:, None, :] + scale * (
            dx[:, None, :] * (cos(a) * w[:, None, None])
            + dy[:, None, :] * sin(a) * (0.0012 * (1 - 0.44 * q[:, None, None]))
        )
        if detail > 0:
            S.surface(pos[:-3], mat, False, True, n=N[:-3])
            S.surface(pos[-4:], cap, False, True, n=N[-4:])
        else:
            S.surface(pos, mat, False, True, n=N)


def quad(
    S,
    c,
    ori=np.eye(3),
    t=None,
    accent=AMBER,
    scale=1,
    plates=0.0,
    speed=1.0,
    style=0.0,
    id=0,
    detail=None,
):
    if t is None:
        t = S.t
    projected = min(1750.0, S.scale(c) * 0.5 * scale / S.f)
    if detail is None:
        detail = 2 if projected > 480 else 1 if projected > 154 else 0
    if projected < 2 or scale <= 0:
        return
    a = ori[:, 2]
    b = ori[:, 1]

    def pt(x, y, z):
        return c + scale * (ori @ A([x, y, z]))

    def glaze(g, w):
        return mix(rgb(g), rgb(w), style)

    ivory = pearl(glaze("fbfcff", "efe4ff"), 0.21, 0.47, 0.09)
    waist = pearl(glaze("a1aac6", "b39ae8"), 0.22, 0.55, 0.06)
    carbon = metal(glaze("677190", "ae92f2"), 0.24, 0.49)
    nacelle = pearl(glaze("d3dbee", "ab8ce6"), 0.15, 0.76, 0.032)
    top = metal(glaze("c7d0e7", "c1affb"), 0.17, 0.75)
    tip = lamp(glaze(accent, "ffaa33"), 1.18)
    wing = pearl(glaze("727da5", "b597f9"), 0.18, 0.48, 0.04)
    size = (14, 24, 56)[detail]
    # The body has one clean unbroken upper surface and an underslung eye.
    S.body(pt(0, 0.003, 0.002), scale * A([0.040, 0.071, 0.027]), (0.53, 0.65), ivory, size, ori)
    if detail > 0:
        S.body(pt(0, 0.004, -0.016), scale * A([0.038, 0.063, 0.0145]), (0.57, 0.7), waist, size, ori)
        cam = pt(0, -0.043, -0.040)
        S.ball(cam, 0.0235 * scale, ivory, size, ori)
        N = unit(-b - 0.18 * a)
        S.bevel(cam + N * 0.021 * scale, N, 0.016 * scale, 0.009 * scale, carbon, size, 0.17)
        S.ball(
            cam + N * 0.025 * scale,
            scale * A([0.0137, 0.0137, 0.007]),
            metal("31245b", 0.03, 0.76),
            size,
            framing(N),
        )
        if detail == 2:
            S.bevel(
                cam + N * 0.025 * scale,
                N,
                0.0143 * scale,
                0.0018 * scale,
                metal("676096", 0.1),
                size,
                0.18,
                mid=0.0134 * scale,
            )
            S.ball(
                cam + N * 0.0302 * scale,
                scale * A([0.0062, 0.0062, 0.0031]),
                glass("6982ef", 0.007),
                36,
                framing(N),
            )
        for sign in (-1, 1):
            A0 = pt(sign * 0.027, 0.034, -0.011)
            A1 = pt(sign * 0.060, 0.042, -0.071)
            B0 = pt(sign * 0.028, -0.029, -0.011)
            B1 = pt(sign * 0.060, -0.043, -0.071)
            for x, y in ((A0, A1), (B0, B1)):
                S.cylinder(x, y, 0.00375 * scale, waist, n=13)
            S.cylinder(A1 + b * 0.02 * scale, B1 - b * 0.02 * scale, 0.0042 * scale, carbon, 16)
    for k, (i, j) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
        h = pt(0.125 * i, 0.107 * j, 0.036)
        root = pt(0.028 * i, 0.034 * j, 0.0)
        end = h - a * 0.027 * scale
        S.cylinder(root, end, 0.0075 * scale, nacelle, n=(8, 12, 24)[detail])
        if detail == 2:
            S.cylinder(mix(root, end, 0.89), mix(root, end, 0.944), 0.00763 * scale, top, 18)
        if detail > 0:
            S.bevel(h - a * 0.022 * scale, a, 0.0148 * scale, 0.031 * scale, nacelle, size, 0.23)
            S.bevel(h - a * 0.008 * scale, a, 0.0133 * scale, 0.0065 * scale, carbon, size, 0.18)
            S.bevel(h - a * 0.0042 * scale, a, 0.0127 * scale, 0.0016 * scale, tip, size, 0.15)
            S.bevel(h - a * 0.0025 * scale, a, 0.0119 * scale, 0.002 * scale, top, size, 0.22)
        else:
            S.bevel(h - a * 0.019 * scale, a, 0.015 * scale, 0.037 * scale, nacelle, 10, 0.22)
        S.bevel(h + a * 0.0016 * scale, a, 0.0086 * scale, 0.0078 * scale, nacelle, size, 0.34)
        if detail == 2:
            S.bevel(
                h + a * 0.0054 * scale,
                a,
                0.0071 * scale,
                0.0007 * scale,
                metal("dae0ff", 0.16),
                size,
                0.3,
            )
            S.bevel(
                h + a * 0.0059 * scale,
                a,
                0.0066 * scale,
                0.00066 * scale,
                tip,
                size,
                0.2,
                0.00605 * scale,
            )
            S.bevel(
                h + a * 0.0062 * scale,
                a,
                0.00599 * scale,
                0.00068 * scale,
                pearl("f6f4ff", 0.14, 0.99),
                size,
                0.13,
            )
        spin = 1 if k % 2 else -1
        phase = k * 1.53 + 0.13 + id * 0.45 + spin * (k * 0.37 + t * speed)
        if plates > 0.01:
            ruled(S, h + a * 0.0004 * scale, ori, spin, t, scale * ROTOR, plates)
        blade(S, h, ori, k, phase, wing, tip, detail, scale)
        if abs(speed) > 5.0:
            opacity = 0.32 * ease(abs(speed), 5.0, 13.0)
            if detail == 0:
                opacity *= 0.80
            orient = ori @ Rz(phase)
            opacity * (0.85 + 0.15 * sin(ang(40) * 2 + 1.4))
            S.ring(
                h,
                scale * 0.091,
                rgb(accent) if S.dark > 0.01 else "6960bd",
                1.0,
                opacity * 1.3,
                orient,
                n=46,
            )
            for azimuth in (0, pi):
                S.ring(
                    h,
                    scale * 0.084,
                    "adbae9" if S.dark > 0.1 else "4259ae",
                    max(0.65, 0.007 * projected),
                    np.linspace(0.12, 1.0, 26) * opacity,
                    orient,
                    phase * 0 + azimuth - 1.67 * spin,
                    azimuth,
                    n=26,
                )
    if detail == 0:
        # Two small shoulder bands identify a pilot even when it is 40 px wide.
        S.bevel(c + a * 0.026 * scale, a, 0.021 * scale, 0.006 * scale, lamp(accent, 1.11), 12, 0.24)
