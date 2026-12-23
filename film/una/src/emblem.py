"""Three feathers of optical glass. The centrelines start in the wake of
the southbound flock. Coordinates on the bench are right, up, relief."""

import numpy as np
from numpy import cos, pi, sin
from scipy.interpolate import CubicSpline

import south
from cine import h, many, span, tr, turn, zoom
from jewel import band
from letter import letter
from stage import (
    A,
    Rx,
    Ry,
    Rz,
    Z,
    bell,
    derivative,
    ease,
    gate,
    glass,
    gm,
    mix,
    rad,
    rgb,
    tau,
    unit,
    xyz,
)

# x y relief  span thickness  roll
WINGS = [
    [
        (16.2, 18.4, -2.4, 0, 0, -0.72),
        (13.84, 11.2, -2.9, 5.13, 2.78, -0.43),
        (13.31, 3.3, -3.84, 8.9, 3.95, 0.17),
        (12.01, -4.21, -2.86, 9.8, 4.43, 0.65),
        (7.98, -10.78, 0.09, 9.72, 4.21, 1.19),
        (0.41, -13.97, 2.1, 10.13, 4.39, 2.57),
        (-7.47, -12.52, 2.93, 9.39, 4.34, 3.39),
        (-12.76, -6.3, 1.03, 8.64, 4.1, 3.62),
        (-13.21, 1.62, -1.17, 8.82, 3.68, 3.42),
        (-13.52, 9.62, -2.91, 6.33, 3.29, 3.13),
        (-17.74, 17.22, -2.23, 0, 0, 2.12),
    ],
    [
        (19.63, 12.9, 1.42, 0, 0, 2.64),
        (14.88, 8.74, 2.49, 3.73, 2.18, 2.99),
        (10.95, 2.61, 3.05, 6.07, 3.17, 3.75),
        (8.27, -3.62, 3.37, 5.54, 3.2, 4.11),
        (4.98, -8.48, 4.51, 5.37, 2.23, 4.83),
        (-0.42, -11.27, 6.21, 4.7, 2.18, 5.71),
        (-6.92, -10.81, 6.78, 4.16, 2.52, 6.91),
        (-10.75, -5.04, 6.09, 4.93, 2.76, 7.52),
        (-10.82, 1.57, 4.77, 5.92, 2.57, 8.37),
        (-11.19, 8.97, 2.87, 4.38, 1.92, 9.31),
        (-14.87, 17.53, 1.99, 0, 0, 9.64),
    ],
    [
        (12.19, 16.42, 0.24, 0, 0, -0.2),
        (15.04, 11.49, 0.44, 1.21, 0.61, 0.34),
        (16.87, 4.87, -0.15, 1.68, 1.24, 1.12),
        (15.87, -3.89, 1.82, 1.94, 1.61, 2.06),
        (11.57, -10.71, 3.54, 2.35, 1.42, 2.85),
        (3.0, -15.0, 5.48, 2.04, 1.52, 3.72),
        (-5.64, -14.44, 6.55, 1.7, 1.38, 4.71),
        (-11.79, -8.39, 6.09, 1.27, 1.03, 5.64),
        (-14.29, -2.41, 4.63, 0.94, 0.74, 6.11),
        (-15.36, 4.11, 2.61, 0.44, 0.44, 6.77),
        (-17.55, 10.01, 0.73, 0, 0, 7.31),
    ],
]
TINT = ["9d96ff", "66e6fc", "ffb243"]
INK = ["4033bb", "158fbb", "f7901e"]


def rack(S, t):
    follow = h(t, 167.08, 169.04)
    rest = h(t, 169.26, 171.83)
    pose = south.BASIS @ Rz(-0.24 * follow) @ Rx(0.5 * pi * (1.0 - h(t, 167.95, 170.87)))
    c = south.CENTER + Z * (10.0 * h(t, 167.95, 170.87))
    W = zoom(
        t,
        (167.08, 88.16),
        (167.92, 80.3),
        (168.55, 41.74),
        (169.33, 27.21),
        (169.78, 30.91),
        (170.58, 78.13),
        (171.82, 115.27),
        (176, 117.93),
    )
    roll = tr(
        t,
        (167.21, -3),
        (168.07, -9),
        (169.12, -30),
        (169.72, -11),
        (170.47, 12),
        (171.55, 0.33),
        (176, -1.31),
    )
    yaw = tr(
        t,
        (167.28, 17),
        (168.1, 21),
        (169.14, -35),
        (169.84, -58),
        (170.78, -19),
        (171.89, -5.03),
        (176, 2.21),
    )
    lift = tr(
        t,
        (167.11, 1.1),
        (167.85, -11.0),
        (168.93, -48.36),
        (169.96, -31),
        (170.87, 8.61),
        (172.46, 6.82),
        (176, 4.71),
    )
    focus = many(
        t,
        (167.11, 0, 0, 0),
        (168.36, 3, -4.8, 0.5),
        (169.0, 5.04, -11.88, 3.07),
        (169.63, -5.85, -12.13, 4.74),
        (170.49, -4.02, -4.4, 0.95),
        (171.86, 0, 0.47, 0.22),
    )
    aim = c + pose @ focus
    camera_frame = pose @ Ry(rad * yaw) @ Rx(rad * lift) @ Rz(roll * rad)
    if follow > 0:
        R = turn(np.stack([S.r, S.u, -S.d], axis=1), camera_frame, follow)
        lens = tr(
            t, (167.1, 1.49), (168.75, 1.08), (169.6, 1.22), (170.76, 1.61), (172.49, 2.27), (176, 2.33)
        )
        S.cam(
            mix(S.center, aim, follow),
            gm(S.width, W, follow),
            orient=R,
            lens=mix(S.dist / S.width, lens, follow),
            offset=(-0.193 * rest, 0.0),
        )
    S.origin = c
    S.area = 69.0
    S.level = 0
    S.shadow = 0.86 * h(t, 170.05, 171.24)
    S.soft = 1.32
    S.grid = 6.42
    S.gain = 0.23 * h(t, 170.0, 171.36)
    S.light = unit(mix(unit(xyz(0.49, -0.83, 1.0)), unit(xyz(0.27, -0.54, 1.0)), rest))
    S.light_turn = tr(
        t,
        (165.7, 31.25),
        (167.25, 32.41),
        (168.86, 33.85),
        (170.61, 34.92),
        (172.47, 35.52),
        (176.0, 36.11),
    )
    S.top = mix(rgb("e9eaff"), rgb("efedff"), rest)
    S.base = mix(rgb("fffefa"), rgb("fcfcff"), rest)
    S.bloom = 0.21 + 0.22 * gate(t, 167.61, 169.03, 169.6, 171.36)
    S.aperture = 0.39 + 10.04 * gate(t, 168.12, 168.97, 169.77, 170.67)
    S.disp = 0.00125 * h(t, 170.26, 171.21)
    return c, pose


def feather(S, c, Q, t, j):
    u = span(384)
    k = south.distance(t)
    a = 64.5 + u * 88.0
    ph = j * tau / 3
    f = h(t, 166.71 + j * 0.087, 168.91 + 0.06 * j)
    awake = ease(k - a, 1.8, 12.13) * h(t, 165.71, 166.93)
    heat = h(t, 166.9 + 0.22 * u + 0.065 * j, 168.87 + 0.12 * u + 0.048 * j)
    pen = south.rail()(a) @ Rx(pi / 2)
    tangent = unit(derivative(pen, 0, False))
    w = unit(np.cross(tangent, Z))
    b = np.cross(w, tangent)
    spir = 0.75 * sin(pi * u + ph + 0.78 * t) + 1.72 * pi * u + ph
    p0 = pen + 1.78 * (w * cos(spir[:, None]) + b * sin(spir[:, None]))
    values = A(WINGS[j])
    profile = CubicSpline(span(len(values)), values)
    x, y, z, width, depth, roll = profile(u).T
    des = xyz(x, y, z)
    curve = c + mix(p0, des, f) @ Q.T
    tangent = unit(derivative(curve, 0, False))
    w = unit(np.cross(tangent, Q[:, 2]))
    b = np.cross(w, tangent)
    loose = 1.0 - h(t, 167.64, 171.13)
    r = (
        mix(spir, roll, f)
        + 0.19 * sin(u * 15 + ph + t * 2) * loose
        + 0.11 * cos(4 * u + ph + t * 1.2) * f
    )
    taper = np.maximum(0.0004, 4 * u * (1.0 - u)) ** 0.55
    shape = np.sqrt(taper)
    guide = Q[:, 2]
    glow = gate(t, 165.79, 167.42, 169.6, 171.69)
    span0 = np.maximum(width, 0.001) * heat + 0.05 * awake
    dep0 = np.maximum(depth, 0.001) * heat + 0.04 * awake
    tip = awake * shape
    if t > 166.51 + j * 0.017:
        mat = glass(TINT[j], [4.7, 3.43, 1.64][j], 1.484, 0.012, 0.81)
        shell = band(
            S,
            curve,
            np.maximum(0.0009, span0),
            np.maximum(0.0009, dep0),
            r,
            mat,
            guide=guide,
            loop=False,
            exp1=0.62,
            exp2=0.53,
            sides=36,
            trim=(INK[j], 0.74, tip * (0.26 + 0.38 * (1 - f))),
        )
        polish = gate(t, 169.71 + 0.13 * j, 170.72 + 0.13 * j, 172.38 + 0.19 * j, 173.94 + 0.14 * j)
        if polish > 0.001:
            for ix in [0, 18]:
                flame = bell(u, (t - 170.44 - 0.18 * j) / 2.35, 0.068) * polish
                S.line(shell[:, ix], rgb("fffbef") * 1.67, 2.34, flame, bias=0.021)
                S.line(shell[:, ix], rgb("b9caff") * 1.28, 9.0, flame * 0.23, bias=0.019)
    if glow > 0.001:
        # Filaments fan out on both sides of each feather, releasing the
        # same blue, teal and gold that opened around the title.
        g = np.linspace(-1, 1, 18)[:, None, None]
        swan = 2.71 * loose + 1.06
        fw = w[None, :, :] * cos(r[None, :, None] + 0.52 * g) + b[None, :, :] * sin(
            -r[None, :, None] - 0.52 * g
        )
        emb = (0.5 * span0[None, :, None] + swan * shape[None, :, None]) * (
            g + 0.044 * cos(14.0 * u[None, :, None] + g + 0.57 * t)
        )
        cut = (0.17 + 0.3 * abs(g[..., 0]) ** 3) * tip * glow
        m = curve[None, :, :] + fw * emb
        S.strips(m, INK[j], 0.79, cut)
        S.line(curve, INK[j], 1.16, tip * glow)
        for n in (1, 6, 16):
            across = (0.5 + 0.5 * sin(11 * pi * u - t * 4.6 + ph + 0.39 * n)) ** 28
            S.dot(m[n, ::3], INK[j], (1.42 + 2 * across[::3]), across[::3] * glow * tip[::3])


def signature(S, t):
    center, Q = rack(S, t)
    for j in range(3):
        feather(S, center, Q, t, j)


def titles(im, t):
    a = h(t, 170.84, 172.02)
    b = h(t, 171.38, 172.57)
    letter(
        im,
        "Una",
        1043 + 97 * (1.0 - a) ** 2,
        382 + 33.0 * (1.0 - a),
        282,
        a,
        630,
        "0b0d1b",
        tracking=-0.03,
    )
    letter(
        im,
        "Unified Field–Barrier Control",
        1052 + 40.0 * (1.0 - b) ** 2,
        626 + 23 * (1.0 - b),
        52,
        b,
        489,
        "27283e",
        tracking=-0.014,
    )
