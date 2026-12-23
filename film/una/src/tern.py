"""An articulated tern. The shoulder, elbow, carpus, primaries and divided
tail fan are posed in the bird's frame before the camera projects them."""

from functools import lru_cache

import numpy as np
from numpy import cos, pi, sin
from scipy.interpolate import CubicSpline, PchipInterpolator

from cine import WHITE, batch, span
from stage import (
    ang,
    ease,
    lamp,
    metal,
    mix,
    paint,
    pearl,
    rgb,
    sat,
    spectrum,
    tau,
    unit,
    xyz,
)

NIGHT = "20235e"
DEEP = "333284"
VIOLETBLUE = "524bd0"
AZ = "409ee9"
BONE = "fbfbff"


@lru_cache(1)
def profile():
    # bill socket, skull, nape, breast, shoulder and taper to the tail.
    k = np.array(
        [
            [-0.268, 0.007, 0.005, 0.021],
            [-0.225, 0.027, 0.025, 0.018],
            [-0.142, 0.045, 0.052, 0.009],
            [-0.051, 0.067, 0.069, 0.001],
            [0.042, 0.076, 0.077, 0.0],
            [0.091, 0.07, 0.069, 0.001],
            [0.135, 0.054, 0.053, 0.006],
            [0.166, 0.045, 0.044, 0.023],
            [0.199, 0.046, 0.044, 0.036],
            [0.23, 0.05, 0.049, 0.046],
            [0.264, 0.043, 0.045, 0.046],
            [0.286, 0.028, 0.029, 0.042],
            [0.2998, 0.002, 0.003, 0.04],
        ]
    )
    return PchipInterpolator(k[:, 0], k[:, 1:])


def body(S, wp, rot3, detail, polish):
    N = 96 if detail else 24
    x = np.linspace(-0.268, 0.2998, N)[:, None]
    th = ang(N)[None, :]
    extent = profile()(x[:, 0])
    w, r, z = extent.T[:, :, None]
    p = xyz(x, w * cos(th), z + r * sin(th))
    # Vellum belly, lavender dorsal feathers. The cap is laid into the
    # same skin so the head and neck stay continuous from every angle.
    tint = spectrum(
        [(0, "c9c5f9"), (0.29, "ffffff"), (0.59, "fefeff"), (0.83, "b6bdf8"), (1, "8494ed")],
        0.5 + 0.5 * sin(th),
    )
    tint = mix(tint, rgb("e9f2ff"), ease(x, 0.086, 0.18)[..., None])
    cap = ease(sin(th), -0.12 + 2.8 * abs(x - 0.232), 0.041 + 2.8 * abs(x - 0.232)) * ease(
        x, 0.105 + 0.025 * sin(th), 0.155 + 0.028 * sin(th)
    )
    tint = mix(
        tint, spectrum([(0, "14113b"), (0.4, "21246c"), (1, "485edd")], sat(sin(th))), cap[..., None]
    )
    S.surface(wp(p), pearl(WHITE, 0.23, 0.58, 0.052), v=True, reverse=True, attr=tint**2)
    if detail:
        # Short tapered strokes follow the meridians of the head, then
        # open up on the breast. These are carried on the skin in 3D.
        k = span(33)[None, :]
        f = np.arange(61)[:, None]
        for sg in (-1, 1):
            for region in range(2):
                u = (f + 0.4 * sin(f * 2.87)) / 61
                xx0 = (
                    0.265 - 0.019 * sin(f * 2.13) ** 2
                    if region == 0
                    else 0.18 - 0.046 * sin(0.612 * f) ** 2
                )
                arc0 = 0.24 + u * 1.27 if region == 0 else -1.42 + 1.483 * u
                ll = 0.145 + 0.029 * sin(0.85 * f) if region == 0 else 0.348 + 0.037 * cos(f)
                xx = xx0 - k * ll
                theta = (
                    arc0
                    + (0.102 if region == 0 else 0.211) * sin(k * pi * 1.51 + u * 2.83)
                    + 0.027 * cos(k * 6 + u)
                )
                v = profile()(xx)
                pts = xyz(
                    xx,
                    (v[..., 0] + 0.00042) * sg * cos(theta),
                    v[..., 2] + (v[..., 1] + 0.00046) * sin(theta),
                )
                aa = (0.34 + 0.57 * sin(f * 1.93) ** 2) * ease(k, 0, 0.22) * ease(k, 1, 0.72)
                if region == 0:
                    aa *= ease(xx, 0.101, 0.177) * ease(theta, 0.165, 0.3)
                color = spectrum(
                    [
                        (0, "f9f8ff" if region == 0 else "676ab4"),
                        (0.49, "7278dc" if region == 0 else "8174be"),
                        (1, "f9faff"),
                    ],
                    0.5 + 0.5 * cos(f * 2.33),
                )
                S.strips(wp(pts), color, 0.94, 0.46 * aa)
    for i in [-1, 1]:
        u = unit(xyz(0.143, i, 0.018))
        eye = xyz(0.246, 0.0469 * i, 0.047)
        if i < 0 and hasattr(S, "eye_piece"):
            S.eye_piece(S, wp, rot3)
            continue
        S.ball(wp(eye), [0.0107, 0.0045, 0.0111], metal("d7b56a", 0.12, 0.62), 32, rot3)
        S.ball(wp(eye + u * 0.0011), [0.0093, 0.005, 0.0092], pearl("050925", 0.08, 0.24), 36, rot3)
        S.ball(wp(eye + u * 0.0065 + xyz(0.002, 0, 0.002)), 0.00192, lamp("fbefff", 1.6), 10)
        if detail:
            k = span(50)
            for q in range(6):
                xx = 0.154 - 0.396 * k + 0.029 * sin(pi * k + 0.3 * q)
                th = 0.23 + 0.087 * q + 0.31 * sin(k * pi + 0.22 * q)
                w, r, z = profile()(xx).T
                pts = xyz(xx, (w + 0.00046) * i * cos(th), z + (r + 0.00045) * sin(th))
                S.line(
                    wp(pts),
                    ["a2dbee", "5355b2", "eeeaff"][q % 3],
                    0.85,
                    (0.28 + 0.48 * polish) * sin(pi * k),
                )
    for i in (-1, 1):
        q = span(25)[:, None]
        b = np.linspace(0, pi, 17)[None, :]
        dx = 0.275 + 0.139 * q
        R = (1 - q) ** 0.7 + 0.008
        hi = 0.040 - 0.008 * q**2 + 0.004 * sin(q * pi)
        beak = xyz(dx, 0.0203 * R * cos(b), hi + i * R * (0.015 if i == -1 else 0.021) * sin(b))
        tone = spectrum(
            [(0, "ef5a2a"), (0.3, "ff821b"), (0.74, "ffb760"), (0.89, "414296"), (1, "202450")], q
        )
        S.surface(wp(beak), pearl("ffffff", 0.18, 0.4, 0.17), attr=tone**2)
        S.line(wp(xyz(dx[:, 0], i * 0.0205 * R[:, 0], hi[:, 0])), DEEP, 1.12, 0.91)
    if detail:
        for j in (-1, 1):
            S.ball(wp(xyz(0.313, j * 0.0154, 0.046)), [0.0071, 0.00088, 0.0023], paint(NIGHT), 18, rot3)


@lru_cache(1)
def leading():
    return CubicSpline(
        [0, 0.075, 0.18, 0.245, 0.32, 0.419, 0.52, 0.636, 0.782, 0.859],
        [0.139, 0.138, 0.106, 0.092, 0.132, 0.165, 0.151, 0.089, -0.008, -0.071],
        bc_type="natural",
    )


def sweep(y):
    return leading()(y)


def joints(phase, gain):
    # Distal wing lags the forearm on each downstroke. During recovery
    # the wrist flexes aft, shortening the span before the next stroke.
    elbow = 0.18 + gain * 0.69 * sin(phase)
    lower = 0.025 + gain * 0.80 * sin(phase - 0.23)
    tip = -0.20 + gain * 1.04 * sin(phase - 0.65)
    fold = gain * (0.5 + 0.5 * cos(phase - 0.36)) ** 1.52
    return elbow, lower, tip, fold


def loft(x, y, z, sg, phase, gain):
    e1, e2, e3, fold = joints(phase, gain)
    # integrate the three linked segments with rounded joins.
    inner = 0.023
    h1 = 0.5 * ((y - 0.239) + np.sqrt((y - 0.239) ** 2 + 0.0067))
    h2 = 0.5 * ((y - 0.429) + np.sqrt((y - 0.429) ** 2 + 0.0047))
    dy = (y - inner - h1) * cos(e1) + (h1 - h2) * cos(e2) + h2 * cos(e3) * cos(0.81 * fold)
    dz = (y - inner - h1) * sin(e1) + (h1 - h2) * sin(e2) + h2 * sin(e3)
    rear = (0.29 * fold * ease(y, 0.13, 0.425) + sin(0.81 * fold) * h2) * 0.58
    twist = 0.19 * gain * cos(phase - 0.23) * ease(y, 0.05, 0.72) + 0.085 - 0.19 * ease(y, 0.51, 0.82)
    camber = 0.014 * ease(y, 0.75, 0.21) * ease(y, 0.02, 0.23) * sin(pi * sat((sweep(y) - x) / 0.233))
    return xyz(
        x - rear, sg * (inner + dy - z * sin(e2)), 0.012 + dz + z * cos(e2) + camber + twist * (x - 0.033)
    )


def wing(S, wp, sg, phase, gain, detail, polish):
    # Each primary is an airfoil, with a narrow forward vane and a broad
    # trailing vane. Parametric geometry keeps the long highlight on its rachis.
    n1 = 11
    n2 = 10
    k = span(n1)
    primaries = span(n2)
    roots = np.r_[0.044 + 0.301 * k, 0.366 + 0.164 * primaries]
    raised = np.r_[0.075 + 0.356 * k, 0.458 + 0.39 * primaries**0.84]
    tx = np.r_[
        -0.19 + 0.061 * k - 0.018 * sin(k * pi), -0.126 + 0.046 * primaries + 0.02 * sin(primaries * pi)
    ]
    sx = sweep(roots) - np.r_[0.034 + 0.017 * k, 0.039 * (1 - primaries) + 0.017]
    dx, dy = tx - sx, raised - roots
    tang = unit(np.stack([-dy, dx], -1))
    width = np.r_[0.026 + 0.008 * sin(pi * k), 0.028 - 0.010 * primaries]

    def bundle(k, factor, zbase, high, colors):
        a = roots[:, None, None]
        c = sx[:, None, None]
        qr = span(k)[None, :, None]
        rr = np.linspace(-1, 1, 11 if detail else 4)[None, None, :]
        eta = qr * factor
        bend = 0.013 * sin(eta * pi)
        radius = (0.009 + np.maximum(0.0, 1 - qr**2.64) ** 0.6) * (0.42 + 0.62 * ease(qr, 0, 0.38))
        offset = width[:, None, None] * radius * (rr + 0.205 * (1 - rr**2))
        xx = c + dx[:, None, None] * eta + tang[:, 0, None, None] * offset + bend
        yy = a + dy[:, None, None] * eta + tang[:, 1, None, None] * offset + (0.007 * qr)
        zz = zbase + high * (
            0.002 + 0.0042 * (1.0 - rr**2) + 0.0022 * rr + 0.013 * (1 - qr) ** 1.4 - 0.011 * qr**3
        )
        zz = zz + gain * 0.009 * (sin(phase + 0.44) + 0.17) * qr**2.6 * (yy + 0.2)
        pt = wp(loft(xx, yy, zz, sg, phase, gain))
        r = np.r_[0.11 + 0.29 * span(n1), 0.42 + 0.58 * span(n2)][:, None, None]
        dye = spectrum(colors, (0.52 * r + 0.48 * qr))
        shade = 1 - 0.075 * rr**2 + 0.09 * sin(pi * (rr + 0.03)) ** 2 + 0.054 * cos(tau * qr + 0.42 * rr)
        dye = dye * shade[..., None]
        batch(S, pt, pearl(WHITE, 0.13, 0.68, 0.18), dye)
        if detail:
            a1 = pt[:, :, 0, :]
            S.strips(a1, "42328d", 0.87, 0.27 + 0.48 * polish)
            a2 = pt[:, :, 5, :]
            S.strips(a2, "effbff", 1.22, (1 - 0.47 * qr[0, :, 0]) * (0.55 + 0.31 * polish))
            if high > 0:
                for idx in (3, 13, 19):
                    S.line(a2[idx], ("ff9847" if idx == 19 else "3b62cc"), 0.98, 0.79)
                if k >= 28:
                    # Engraving on the outer primaries, a stack of fine vanes.
                    j = pt[:, 3 : k - 4 : 2, :, :]
                    end = pt[:, 6 : k - 1 : 2, 1, :]
                    S.lineseg(j[:, :, 5, :].reshape(-1, 3), end.reshape(-1, 3), "c4d6ff", 0.66, 0.52)
        return pt

    p = bundle(
        39 if detail else 12,
        1.0,
        0.003,
        1,
        [
            (0, "ebe8ff"),
            (0.26, "cad2ff"),
            (0.41, "a9bff8"),
            (0.55, "897ee8"),
            (0.68, "5262cb"),
            (0.78, "373eb6"),
            (1, "1b2064"),
        ],
    )
    if detail:
        bundle(25, 0.585, 0.0148, 1, [(0, "fffcff"), (0.41, "f1eaff"), (0.65, "b5e3ff"), (1, "66a4e8")])
    # The leading edge is a continuous closed shoulder and wrist shell.
    y = np.linspace(0.016, 0.52, 74 if detail else 31)[:, None]
    v = ang(28 if detail else 9)[None, :]
    width = (0.098 - 0.05 * ease(y, 0.022, 0.31)) * (1 - 0.956 * ease(y, 0.37, 0.535))
    x = sweep(y) - width * (1 - cos(v))
    z = (0.026 * ease(y, 0.59, 0.02) + 0.004) * sin(v) + 0.004
    edge = loft(x, y, z, sg, phase, gain)
    attr = spectrum([(0, "fbfbff"), (0.41, "dddfff"), (0.78, "a3cbfb"), (1, "675bc3")], y / 0.52)
    S.surface(wp(edge), pearl("ffffff", 0.225, 0.65, 0.12), v=True, attr=attr**2)
    if detail:
        u = span(55)[None, :]
        v = span(25)[:, None]
        for underside in [-1, 1]:
            sy = 0.057 + u * (0.394 + 0.037 * cos(v * 17))
            sw = (0.098 - 0.05 * ease(sy, 0.022, 0.31)) * (1 - 0.956 * ease(sy, 0.37, 0.535))
            sv = underside * (0.26 + v * 2.75 - 0.305 * sin(u * 6.4 + v * 0.48) - 0.14 * u)
            sx = sweep(sy) - sw * (1 - cos(sv))
            sz = (0.026 * ease(sy, 0.59, 0.02) + 0.00457) * sin(sv) + 0.004
            svp = wp(loft(sx, sy, sz, sg, phase, gain))
            S.strips(
                svp,
                spectrum([(0, "f2ffff"), (0.4, "5a70df"), (1, "fbfaff")], 0.5 + 0.5 * sin(v * 138)),
                0.85,
                0.37 * sin(pi * u) ** 0.5,
            )
        for j, w, dye in [
            (0, 1.25, "52479e"),
            (3, 0.94, "6671ce"),
            (6, 1.08, "ffffff"),
            (8, 0.8, "435fa8"),
        ]:
            S.line(wp(edge[:, j]), dye, w, 0.63)
        for j in (49, 51, 64):
            S.line(wp(edge[j]), "ff9533" if j == 51 else "5a529c", 1.26, 0.9, loop=True)
    return p[-1, -1, 5 if detail else 1]


def tail(S, wp, t, detail):
    k = np.linspace(-1, 1, 12)[:, None, None]
    u = span(25 if detail else 8)[None, :, None]
    b = np.linspace(-1.0, 1.0, 9 if detail else 4)[None, None, :]
    fan = 0.096 + 0.017 * sin(t * 3.6)
    x = -0.147 - (0.188 + 0.142 * abs(k) ** 3.86) * u
    y = k * (0.009 + fan * u) + b * (0.016 + 0.004 * u) * np.maximum(0.0, 1 - u**6) ** 0.6
    z = 0.009 + 0.050 * u**2 * (0.5 + 0.34 * sin(t * 2.2)) + 0.007 * (1.0 - b * b) + 0.018 * k**2
    pts = wp(xyz(x, y, z))
    batch(
        S,
        pts,
        pearl("f7faff", 0.2, 0.49, 0.12),
        spectrum(
            [(0, "faffff"), (0.46, "c8cdff"), (0.7, "827ee8"), (1, "2c388e")], 0.66 * u + 0.34 * abs(k)
        ),
    )
    if detail:
        S.strips(pts[:, :, 0], "44448c", 0.94, 0.74)
        S.strips(pts[:, :, 4], "e8f8ff", 1, 0.69)


def main_bird(S, p, Q, t, phase, gain, scale=1, detail=True, polish=1):
    def tr(v):
        return p + scale * (v @ Q.T)

    tail(S, tr, t, detail)
    tips = [wing(S, tr, sg, phase, gain, detail, polish) for sg in (-1, 1)]
    body(S, tr, Q * scale, detail, polish)
    return tips
