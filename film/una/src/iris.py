"""The last high pearl and the tern's eye are the same optical model.
The camera crosses spaces when the cornea entirely fills the gate."""

import numpy as np
from numpy import cos, pi, sin

from cine import h, span, tr
from nocturne import glow
from stage import (
    A,
    Rx,
    Rz,
    ang,
    ease,
    gate,
    lamp,
    mix,
    norm,
    paint,
    rgb,
    sat,
    spectrum,
    unit,
    xyz,
)

CUT = 157.66666666666666
PEARL = 4


def pearl_radius(i):
    return 0.126 + 0.013 * sin(i * 4.433)


R = pearl_radius(PEARL)
EYE = xyz(0.246, -0.0482, 0.047)
E = 0.01073
B = Rx(pi / 2)


def color(S, t):
    m = h(t, 155.74, 157.3)
    S.bloom = mix(S.bloom, 0.28, m)
    S.aperture = mix(S.aperture, 0.39, m)
    S.farblur = mix(S.farblur, 0.048, m)
    S.light_turn = mix(S.light_turn, 8.0 * pi + 0.67, m)
    S.light = unit(mix(S.light, xyz(0.49, -0.83, 1.0), m))
    S.noise = mix(S.noise, 1.35, m)


def draw(S, t, c, r, Q):
    # Pearlescent iris, vector strokes and glints share one ellipsoid.
    # All lengths here are fractions of the outer radius. No 2D morph.
    open0 = h(t, 155.23, 157.3)
    cap = h(t, 157.64, 158.86)
    pulse = gate(t, 155.34, 156.89, 157.54, 158.71)
    deep = 0.987 - 0.52 * open0
    wet = ease(t, 155.24, 156.64)
    dim = h(t, 156.12, 157.43)
    pupil = 0.206 + 0.331 * dim + 0.277 * cap

    def rel(x, y, z):
        return c + r * (xyz(x, y, z) @ Q.T)

    N = 198 if t > 156.12 and t < 159.02 else 54
    th = ang(N)[:, None]
    b = np.linspace(-1.57078, 1.57078, N // 2 + 1)[None, :]
    v = cos(b)
    # Dark centre opens within the illumination of the warm target.
    edge = mix(rgb("f9a128"), rgb("c8a74f"), cap)
    eye = mix(rgb("0c1433"), rgb("101735"), cap)
    center = mix(rgb("fff8bc") * 1.44, eye, dim)
    bands = mix(
        rgb("eb9838"), rgb("5840c4"), (0.5 + 0.45 * cos(18.0 * v + 7.0 * th - 0.94 * t))[..., None]
    )
    bands = mix(bands, eye, cap * 0.83)
    pigment = mix(center, bands, ease(v, pupil - 0.03, pupil + 0.02)[..., None])
    pigment = mix(pigment, edge, ease(v, 0.94, 0.995)[..., None])
    grain = 0.81 + 0.26 * sin(50.0 * v + 8 * th) ** 4
    pigment = mix(
        pigment, rgb("ffd253") * grain[..., None], 0.74 * (1.0 - wet) * ease(v, 0.06, 0.26)[..., None]
    )
    light = 0.87 + 0.12 * sin(2 * th + 4 * v)
    pigment *= light[..., None]
    hot = 1.0 - h(t, 155.22, 156.03)
    pigment = mix(
        pigment,
        spectrum(
            [
                (0.0, "fffbdf"),
                (0.22, "ffdc73"),
                (0.57, "ffae33"),
                (0.68, "663c0f"),
                (0.79, "bb6929"),
                (0.915, "22120a"),
                (1.0, "ffe88c"),
            ],
            np.broadcast_to(v, light.shape),
        ),
        hot,
    )
    rad3 = A([1.0, 1.0, deep])
    planet = np.exp(-((sin(th) * v - 0.29) ** 2 / 0.146 + (cos(th) * v + 0.16) ** 2 / 0.326))
    pigment += planet[..., None] * rgb("29356a") * dim * 0.74
    pigment += (
        rgb("fcf8ff")
        * wet
        * (0.29 * np.exp(-(((v - 0.72) * 21) ** 2)) * (np.abs(cos(th + 1.12)) ** 12))[..., None]
    )
    S.ball(c, rad3 * r, paint("ffffff"), N, Q, attr=pigment**2)
    if 156.24 < t < 158.68:
        reflection(S, t, rel, r, deep, pupil)
    # A fanning motion propagates down the length of each radial incision.
    az = ang(512 if N > 60 else 122)[:, None]
    u = span(29)[None, :]
    jitter = cos(83 * az) * cos(34 * az + 1.47)
    start = 0.13 + pupil * 0.78 + 0.061 * jitter
    stop = 0.88 + 0.094 * sin(173.73 * az + 0.27 * t) ** 2
    d = mix(start, stop, u)
    beta = (
        az
        + 0.092 * sin(4.0 * u + 1.4 * t + az * 3)
        + 0.04 * cos(az * 15 - 3.81 * u)
        + 0.52 * (1.0 - dim) * (1.0 - u)
    )
    v = deep * np.sqrt(sat(1.0 - d * d))
    tip = rel(cos(beta) * d, sin(beta) * d, v + 0.0023)
    gold = spectrum(
        [(0.0, "ff9e2b"), (0.3, "ffe38e"), (0.57, "fffcdb"), (0.71, "9fb9fb"), (1.0, "7875f4")],
        0.5 + 0.5 * jitter,
    )
    S.strips(
        tip,
        gold,
        1.08 + 0.47 * sin(6.71 * az) ** 2,
        (0.25 + 0.53 * cos(6.13 * az) ** 4) * pulse * sin(u * pi) ** 0.61,
        bias=r * 0.005,
    )
    for j in range(3):
        d0 = pupil + 0.036 * j
        z = deep * np.sqrt(max(0.001, 1.0 - d0 * d0))
        S.ring(
            c + Q[:, 2] * (z + 0.006) * r,
            r * d0,
            ["fcb552", "fff5c3", "ffa953"][j],
            1.93 - 0.41 * j,
            pulse * 0.91,
            Q,
            n=269,
            bias=0.004 * r,
        )
    for j in range(4):
        u = span(120)
        a = j * 1.72 + t * 0.157
        q = a + u * (0.88 - 0.086 * j)
        d1 = 0.86 - 0.078 * j + 0.012 * cos(q * 6.0 + t)
        p = rel(cos(q) * d1, sin(q) * d1, deep * np.sqrt(sat(1.0 - d1 * d1)) + 0.0054)
        S.line(
            p,
            "fff8ea" if j < 2 else "94ceff",
            1.33 + 3.1 * sin(pi * u),
            0.86 * sin(u * pi) * pulse,
            bias=r * 0.003,
        )
    # Broad softbox and a second small reflection for the close-up.
    d = xyz(0.196 + 0.046 * cos(t * 3.72), 0.277 + 0.037 * sin(2.5 * t))
    z = np.sqrt(1.0 - float(d @ d)) * deep
    k = h(t, 156.64, 157.86)
    if k > 0.001:
        S.ball(rel(d[0], d[1], z + 0.014), r * (0.046 + 0.116 * cap) * k, lamp("fffaff", 1.43), 24)
        S.ball(rel(-0.38, -0.29, deep * 0.894), r * 0.023 * k, lamp("bfd8ff", 1.08), 18)
        glow(S, rel(d[0], d[1], z + 0.12), "a8bbff", 0.46 * k, 1.22, on=True)
    left = ease(t, 156.73, 156.09)
    if left > 0.002:
        glow(S, c, "ffb736", left * 0.74, mix(2.05, 1.34, hot), on=True)
        S.ring(c, r * 1.04, "ffc958", 1.75, left * 0.94, Q)
        S.ring(c, r * 1.09, "ffe391", 1.14, left * 0.79, Q)
        for i in range(2):
            u = (0.7 * t + 0.57 * PEARL + 0.5 * i) % 1.0
            S.ring(
                c,
                r * (1.12 + 0.72 * u),
                "ffbb49",
                1.14,
                hot * gate(u, 0.0, 0.18, 0.77, 1.0) * 0.47,
                Q,
                n=67,
            )
    # Off-centre diffraction along the iris when the last pearl brightens.
    if pulse > 0.001:
        t1 = 0.71 + 1.72 * (t - 157.5)
        a = 0.91
        d = rel(a * cos(t1), a * sin(t1), np.sqrt(1 - a * a) * deep + 0.023)
        glow(S, d, "ffab24", pulse, 1.73, on=False)
        for sgn in (-1, 1):
            S.lineseg(d, d + sgn * 0.32 * S.width * S.r, "ffc864", 2.1, pulse * 0.79, alpha2=0, on=True)


def counterpart(S, wp, Rot):
    size = norm(Rot[:, 0])
    draw(S, S.t, wp(EYE), E * size, Rot @ B / size)


def reflection(S, t, rel, r, depth, pupil):
    """The same 14 paths travel over a convex cornea at night."""
    from fountain import C0, DYENIGHT, FLY, PLANE

    a = gate(t, 156.24, 157.11, 157.84, 158.68)
    w = span(99)
    sim = tr(t, (156.24, 0.0), (156.96, 1.97), (157.49, 3.21), (158.21, 5.02), (158.66, 6.08))
    path = FLY(np.maximum(sim - 3.4 * (1.0 - w), 0)).transpose(1, 0, 2)
    z = Rz(0.49 * (t - 157.57)) @ Rx(0.97 - 0.11 * sin(t))
    x, y, _ = np.moveaxis((path - C0) @ PLANE @ z.T * (pupil * 0.179), -1, 0)
    u = x + 0.014
    v = y - 0.051
    proj = rel(u, v, 0.006 + depth * np.sqrt(sat(1.0 - u * u - v * v)))
    colors = A([rgb(s) for s in DYENIGHT])
    env = a * w**0.81
    for width, k in [(14.0, 0.089), (7.0, 0.17), (2.23, 0.91)]:
        S.strips(proj, colors[:, None, :] * 1.25, width, env * k, bias=0.013 * r)
    glow(S, proj[:, -1], colors, a * 0.91, 0.79, on=True)
