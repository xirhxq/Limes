"""The murmuration is a single travelling wave on a curved flight path.
The moving frame carries each bird, its wing lag, bank and the wake behind it."""

from functools import lru_cache

import numpy as np
from numpy import cos, pi, sin
from scipy.interpolate import CubicSpline

from cine import GOLD, WHITE, batch, h, many, span, tr, turn, zoom
from letter import words
from stage import (
    A,
    Rx,
    Ry,
    Y,
    Z,
    ang,
    ease,
    gate,
    mix,
    paint,
    rgb,
    sat,
    spectrum,
    tau,
    unit,
    xyz,
)
from tern import loft, main_bird


@lru_cache(1)
def river():
    k = A(
        [
            [-180, -166, 18, -11],
            [-135, -131, 8, -1],
            [-92, -94, -2, -9],
            [-65, -67, 5, -6],
            [-40, -40, 4, -18],
            [-24, -24, 2, -19],
            [-13, -13, -0.5, -15],
            [0, 0, 0, -10],
            [12, 12, 0.7, -10.8],
            [23, 22, 3, -5],
            [36, 28, 5, 8],
            [46, 22, 4, 15],
            [55, 14, 2, 15],
            [69, 4, -4, 5],
            [82, -5, -5, -5],
            [95, -16, 0, -10],
            [107, -24, 7, -2],
            [119, -22, 8, 9],
            [131, -12, 4, 15],
            [143, -1, -4, 9],
            [157, 11, -3, -1],
            [172, 24, 7, -4],
            [192, 37, 18, 4],
            [230, 66, 4, 13],
            [350, 145, 7, 12],
        ]
    )
    return CubicSpline(k[:, 0], k[:, 1:])


@lru_cache(1)
def plumes():
    n = 499
    rng = np.random.default_rng(31478)
    i = np.arange(n)
    mass = (i + rng.uniform(0.02, 0.98, n)) / n
    lag = (
        2.65 + 78.5 * mass + 0.68 * sin(mass * 21) + 5.3 * (1.0 - np.exp(-mass * 37)) * (1.0 - mass) ** 4
    )
    theta = i * tau * 0.618034 + 0.56 * rng.standard_normal(n)
    radius = np.sqrt(rng.uniform(0.13, 1, n))
    radius[::11] *= 0.4
    radius[::23] *= 1.39
    return lag, theta, radius, rng.uniform(0, 6.28, n), rng.uniform(0.77, 1.16, n), rng.uniform(0, 1, n)


def lead(t):
    return tr(
        t,
        (0, -22),
        (3.58, -6),
        (4.68, 0.0),
        (5.4, 8),
        (6.75, 27.4),
        (9.8, 82.0),
        (11.4, 105),
        (13.8, 141),
        (15.8, 175),
        (19, 236),
    )


def flight(s, lag, theta, radius, t):
    a = s - lag
    axis = river()
    center = axis(a)
    dr = unit(axis(a, 1))
    cross = unit(np.cross(dr, Y))
    yr = unit(np.cross(cross, dr))
    phi = theta + 0.029 * a + 0.31 * sin(0.125 * a + 0.47 * t)
    r = (3.64 + 3.56 * sin(0.041 * lag) ** 2) * radius
    r = r * (1 + 0.18 * cos(a * 0.25 - 0.35 * t)) * ease(lag, 0.48, 9.5)
    bank = 0.49 * sin(a * 0.142 + 0.30 * t) + 0.31 * sin(0.09 * lag - 0.48 * t)
    p = cos(phi) * r + 0.39 * sin(1.5 * t + theta)
    q = sin(phi) * r + 0.46 * sin(t + lag)
    ds = 0.31 * sin(0.14 * lag + theta + 0.47 * t)
    return (
        center
        + (q * cos(bank) + p * sin(bank) * 1.14)[..., None] * cross
        + (1.58 * p * cos(bank) - q * sin(bank))[..., None] * yr
        + dr * ds[..., None]
    )


def aviary(S, t, flow, vanish=0, quiet=0, route=None):
    lag, theta, radius, uv, scale, hue = plumes()
    advance = flight if route is None else route.advance
    s = lead(t) if route is None else route.distance(t)
    p = advance(s, lag, theta, radius, t)
    v = advance(s + 0.072, lag, theta, radius, t + 0.005) - advance(
        s - 0.072, lag, theta, radius, t - 0.005
    )
    if t < 5.96:
        p -= S.r * (7.6 * h(t, 5.96, 4.18))
    proj = S.project(p)
    x, y, d = proj.T
    ok = (d > 0.01) & (x >= -0.14 * S.w) & (x < S.w * 1.14) & (y >= -0.16 * S.w) & (y < S.h + 0.16 * S.w)
    vis = 1.0 - ease(vanish, lag / 127, 0.34 + lag / 127)
    if route is not None:
        vis *= route.visible(t, lag)
    ok &= vis > 0.002
    if not np.any(ok):
        return
    p = p[ok]
    sc = scale[ok] * vis[ok]
    m = len(p)
    f = unit(v[ok])
    b = unit(np.cross(Y, f))
    c = unit(np.cross(f, b))
    d = lag[ok]
    b0 = 0.53 + 0.42 * cos(t * 1.83 + 0.057 * d) + 0.54 * sin(0.15 * (s - d) + 0.41 * t + 0.32 * uv[ok])
    y = c * cos(b0[:, None]) + b * sin(b0[:, None])
    z = np.cross(f, y)
    mat = np.stack([f, y, z], axis=1) * sc[:, None, None]
    phase = uv[ok] * 0.57 - 0.29 * d + 2.8 * t + 0.28 * t * cos(uv[ok]) + 2.3
    gun = 0.21 + 0.57 * (0.5 + 0.5 * sin(t * 1.75 + 0.092 * d + 0.5 * uv[ok]))
    lens = sat((proj[ok, 2] - S.dist) / S.width * 2.3 + 0.20)
    col = spectrum(
        [(0, "28328d"), (0.46, "575ac8"), (0.75, "324aa9"), (0.95, "5c95e4"), (1, "ff922b")], hue[ok]
    )
    col = mix(col, rgb("dfdffc"), 0.71 * lens[:, None])

    # Broad silhouette with separated trailing edge and split tail.
    def pose(pt):
        return p[:, None, None, :] + np.einsum("mvwj,mjk->mvwk", pt, mat)

    yy = A([0.016, 0.154, 0.242, 0.343, 0.438, 0.573, 0.706, 0.827, 0.868])[None, :, None]
    xl = A([0.12, 0.126, 0.086, 0.142, 0.155, 0.13, 0.029, -0.035, -0.087])[None, :, None]
    xt = A([-0.167, -0.146, -0.145, -0.134, -0.136, -0.129, -0.144, -0.12, -0.091])[None, :, None]
    fi = span(3)[None, None, :]
    mapt = col[:, None, None, :] * (1 + 0.45 * sin(fi * pi)[..., None] - 0.14 * fi[..., None])
    for sg in (-1, 1):
        pt = loft(mix(xl, xt, fi), yy, 0.012 * sin(pi * fi), sg, phase[:, None, None], gun[:, None, None])
        pp = pose(pt)
        batch(S, pp, paint("ffffff", 0.22), mapt)
        S.strips(pp[:, :, 0], col[:, None, :], 0.93, 0.89 * vis[ok, None])
    ac = ang(6)[None, None, :]
    bd = xyz(
        A([-0.33, -0.081, 0.075, 0.253, 0.391])[None, :, None],
        cos(ac) * A([0.025, 0.065, 0.082, 0.055, 0.003])[None, :, None],
        0.015 + sin(ac) * A([0.019, 0.065, 0.081, 0.055, 0.002])[None, :, None],
    )
    bodies = pose(np.broadcast_to(bd, (m, *bd.shape[1:])))
    batch(
        S,
        bodies,
        paint(WHITE, 0.16),
        col[:, None, None, :] * A([0.95, 1.21, 1.19, 0.8, 1.24])[None, :, None, None],
        loop=True,
    )
    a = xyz(
        [[-0.196, -0.317, -0.44], [-0.196, -0.317, -0.34], [-0.196, -0.317, -0.44]],
        np.linspace(-1, 1, 3)[:, None] * A([0.024, 0.059, 0.116]),
        0.042,
    )
    batch(S, pose(np.broadcast_to(a, (m, *a.shape))), paint(WHITE, 0.16), col[:, None, None, :])
    if flow > 0.001:
        # Follow each actual curved trajectory in space. Wakes are deepest
        # at the bend and narrower as the flock starts to straighten out.
        w = span(18)[None, :]
        velocity = 4.4 + 10.0 * ease(t, 6, 9) + 8 * quiet
        p = advance(
            s - w * velocity, lag[ok, None], theta[ok, None], radius[ok, None], t - w * velocity / 16
        ) - S.r * (7.6 * h(t, 5.96, 4.18))
        opacity = (0.11 + 0.4 * hue[ok, None] ** 3) * flow * (1 - w) ** 1.47 * vis[ok, None] ** 0.64
        S.strips(p, col[:, None, :], 0.89 + 0.36 * hue[ok, None] ** 2, opacity)
        S.strips(p[::13], rgb("2c79ff"), 2.65, opacity[::13] * 0.16)


def pitch(t):
    phase = tr(
        t,
        (-1, -1.0),
        (0, 0.56),
        (1, 2.42),
        (2.14, 4.91),
        (3.45, 6.35),
        (4.73, 10.46),
        (6.4, 16.5),
        (10, 35),
        (20, 112),
    )
    gain = tr(
        t,
        (0, 0.56),
        (1, 0.63),
        (2.31, 0.57),
        (3.22, 0.13),
        (3.89, 0.28),
        (4.84, 0.65),
        (6, 0.56),
        (18, 0.57),
    )
    return phase, gain


def pose(t):
    s = lead(t)
    phase, gain = pitch(t)
    early = h(t, 3.52, 5.34)
    # Start in the body's frame and roll smoothly into the flight frame.
    R = river()
    b = unit(R(s, 1))
    d = unit(np.cross(Y, b))
    z = unit(np.cross(b, d))
    c = np.stack([b, z, -d], -1)
    Q = (
        turn(np.eye(3), c, early)
        @ Ry(-0.041 * sin(t * 2.85) - 0.046 - 0.02 * cos(phase))
        @ Rx(
            tr(
                t,
                (0, -0.24),
                (1, -0.076),
                (2.3, 0.16),
                (3.52, 0.36),
                (4.41, 0.23),
                (5.78, -0.62),
                (7.7, 0.17),
                (9, 0.63),
                (12, -0.3),
                (16, 0.46),
            )
        )
    )
    c = R(s) + (0.027 * sin(phase - 2.35) * gain) * Z
    return c, Q


def wake(S, t, alpha, anchor=None):
    if alpha < 0.001:
        return
    q = span(109)[None, :]
    z = np.linspace(-1.0, 1.0, 45)[:, None]
    x = -0.12 - 2.86 * q
    for i in (-1, 1):
        y = i * (0.46 + 0.32 * z + 0.28 * q + 0.16 * sin(q * 4.9 - t * 1.4 + z) * q)
        d = 0.014 + 0.056 * cos(z * 3.6 + t * 1.96) * q + 0.17 * sin(7 * q - 1.9 * t + z * 1.7) * q
        phase, amp = pitch(t) if anchor is None else anchor[2:]
        # Bend into the vortex of shed air downstream of the tip.
        d += (
            i * 0.077 * sin(t * 3.11 - 5 * q)
            + 0.22 * sin(phase - q * 4) * amp
            + 0.11 * z * sin(t * 0.7 - 3.5 * q)
        )
        v = xyz(x, y, d)
        c, Q = pose(t) if anchor is None else anchor[:2]
        dust = 0.41 + 0.13 * cos((z + 0.1) * 6.05 + 2.89 * t) ** 4
        opacity = alpha * ease(q, 0.025, 0.268) * (1 - q**1.45) * dust
        color = spectrum(
            [(0, "6852a8"), (0.46, "4689d1"), (0.82, "5a44bd"), (1, "7460cf")], (z + 1) * 0.5
        )
        S.strips(c + v @ Q.T, color, 0.84, opacity)
        for j in [3, 16, 27, 41]:
            dots = (0.5 + 0.5 * cos(tau * 3.3 * q + t * 7.42 + j)) ** 17
            S.line(c + v[j] @ Q.T, GOLD if j == 41 else "829dea", 1.65, opacity[j] * dots[0] * 2.01)


def gentle(S, t):
    S.shadow = 0
    S.top = "e9eaff"
    S.base = "fffefa"
    S.gain = 0.22 * gate(t, 0, 2.0, 4.47, 5.95)
    S.level = river()(lead(t))[2] - 0.97
    S.grid = 0.19
    S.ink = 0.37 * ease(t, 6, 4.54) + 0.14
    S.light = unit(xyz(0.57, -0.52, 1.0))
    S.bloom = 0.16
    S.light_turn = 0.27 * t
    S.aperture = 7.6 * ease(t, 2.51, 0.0) + 1.05
    S.noise = 1.54


def frame(S, t):
    c, Q = pose(t)
    morph = h(t, 4.28, 7.86)
    aim = c + Q @ xyz(
        tr(t, (0, 0.176), (1.42, 0.075), (2.76, 0.006), (4.8, 0.0)),
        0,
        tr(t, (0, 0.072), (1.2, 0.043), (1.93, -0.004), (3.83, -0.026), (5.13, 0.0)),
    )
    w = zoom(
        t,
        (0, 0.573),
        (0.91, 0.981),
        (1.92, 2.24),
        (2.57, 2.54),
        (3.4, 2.97),
        (4.15, 2.81),
        (4.67, 3.88),
        (5.34, 14),
        (6.28, 56),
        (7.68, 88),
        (9.46, 92),
        (11.06, 89),
        (13.49, 85),
        (15.1, 82.0),
    )
    stage = many(
        t,
        (4.13, -14, 0, -8),
        (6.25, -12, 0, -4),
        (7.8, -3, 0, -0.86),
        (9.23, 0.1, 1, -1.01),
        (10.09, 7, 0, -0.11),
        (11.22, 19.1, 1, -1.31),
        (12.9, 14.76, -1, 0.54),
        (14.27, 8.3, -3, 0.78),
        (15.57, 3.8, -3, 0.1),
    )
    c0 = mix(aim, stage, morph)
    el = tr(
        t,
        (0, 4),
        (1.13, 14),
        (2.27, 24),
        (3.55, 27),
        (4.34, 19),
        (5.32, 8),
        (7, 5),
        (9.42, 2.3),
        (11.3, 5),
        (14.0, 12.0),
    )
    az = tr(
        t,
        (0, -22),
        (1.25, 5),
        (2.8, 28),
        (3.95, 40),
        (5.66, -2),
        (6.78, -5.5),
        (9, 0),
        (12, 6.4),
        (15, -6),
    )
    bank = tr(
        t,
        (0, 7),
        (1.96, -11),
        (3.26, -19),
        (4.31, -14),
        (5.56, -7),
        (7.0, 0),
        (9.53, -4),
        (12, 1.5),
        (15.0, 4.68),
    )
    offset = (
        tr(t, (0, -0.023), (1, 0.044), (2.31, 0.078), (3.96, 0.064), (5.04, 0.123), (6.72, 0)),
        tr(
            t,
            (0, 0.041),
            (1.16, 0.072),
            (2.04, -0.134),
            (2.75, -0.066),
            (3.61, 0.008),
            (4.6, 0.027),
            (5.83, 0),
        ),
    )
    S.cam(
        c0,
        w,
        el,
        az,
        bank=bank,
        lens=tr(t, (0, 2.8), (3.2, 2.17), (5.4, 1.78), (7.72, 1.16), (15, 1.32)),
        offset=offset,
    )


def group(S, t, vanish=0):
    if t > 3.40:
        aviary(S, t, ease(t, 4.81, 6.92), vanish)
    p, Q = pose(t)
    if vanish < 0.334:
        main_bird(S, p, Q, t, *pitch(t), scale=1.0 - ease(vanish, 0, 0.34), detail=t < 5.36)
    wake(S, t, gate(t, -0.22, 1.37, 4.04, 5.14))


def compose(S, t):
    gentle(S, t)
    frame(S, t)
    group(S, t)
    filigree(S, t)


def titles(im, t):
    words(im, t, ("A thousand wings.", "One movement."), 124, 223, 98, 5.95, 9.84, 0.88)
    words(im, t, ("What if UAVs", "could move as one?"), 1812, 585, 90, 10.63, 14.84, 0.92, align=1.0)


def filigree(S, t):
    show = gate(t, -0.75, 0.15, 3.9, 5.6)
    if show < 0.001:
        return
    p, Q = pose(t)
    u = span(97)[None, :]
    j = span(73)[:, None]
    x = 1.52 - u * 3.47
    q = t * 0.93
    y = 0.68 + 1.2 * j + 0.39 * sin(x * 3.52 + j * 3.1 + q)
    wave = 0.184 * sin(4 * x + q + j * 5.19) + 0.141 * cos(1.8 * x - j * 3.2 - t)
    z = -0.41 + 0.7 * j + 0.09 * x + wave + 0.022 * sin(t + x * 4)
    pts = p + xyz(x, y, z) @ Q.T
    alpha = (
        show
        * (0.31 + 0.69 * sin(3 * j * pi) ** 4)
        * (0.53 + 0.4 * sin(3.67 * x + q * 2.2 - j * 2.1))
        * (sin(pi * u) * sin(pi * j)) ** 0.74
    )
    S.strips(
        pts,
        spectrum([(0, "6268d5"), (0.39, "6361ad"), (0.67, "617fe5"), (1, "8c5bac")], j),
        0.74,
        alpha * 0.6,
    )
    active = (0.5 + 0.5 * cos((u * 1.67 - 0.56 * t + j) * tau)) ** 75
    S.strips(pts[::10], rgb("4783de"), 1.3, (alpha * active)[::10] * 0.8)
    S.strips(pts[6::31], GOLD, 1.46, (alpha * active)[6::31])
    # Three glints and the gossamer helix at the edge of the wake refer
    # forward to the stationary centre and the rotating glass bearing.
    for sg in (-1, 1):
        q = span(87)
        j = span(16)[:, None]
        x = 0.24 - 2.28 * q
        a = q * 7.29 - 1.76 * t + j * 2.3
        amp = (0.021 + 0.17 * q) * ease(q, 0, 0.29)
        y = sg * (0.32 + 0.35 * j + amp * cos(a))
        z = -0.13 - 0.21 * q + amp * sin(a) + 0.127 * sin(q * 4 + t + 1.7 * j)
        p1 = p + xyz(x, y, z) @ Q.T
        S.strips(
            p1,
            ("9394ec" if sg > 0 else "5257b2"),
            0.84,
            show * 0.34 * np.sin(pi * q) ** 1.5 * ease(q, 0.089, 0.35),
        )
