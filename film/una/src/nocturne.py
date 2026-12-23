"""Night plates. A hollow bevel, two glass walls and thin cross-hatched
glows let the actors be read in silhouette as the camera passes."""

import numpy as np
from numpy import cos, pi, sin

from cine import span
from kinetics import cast
from stage import (
    Z,
    ang,
    arc,
    derivative,
    framing,
    gate,
    glass,
    lamp,
    mix,
    rgb,
    tau,
    unit,
    xyz,
)

BLUE = "48bfff"
SEA = "50eeec"
LILAC = "a1a3fe"
COPPER = "ff9b41"
AMBERLIGHT = "ffbe5a"
SUN = "fff5bf"


def glow(S, p, tint, gain=1, size=1, on=False):
    c = rgb(tint)
    for width, alpha, whiten in (
        (78, 0.029, 0),
        (51, 0.074, 0),
        (27, 0.164, 0),
        (14, 0.411, 0.12),
        (6, 0.84, 0.26),
        (3, 1, 0.86),
    ):
        S.dot(p, mix(c, rgb("fffdf7"), whiten) * 1.32, width * size, alpha * gain, on=on)


def thread(S, pts, colors, alpha=1.0, size=1.0, core=0.6, halo=1.0, on=False):
    if np.ndim(pts) == 2:
        pts = pts[None, :, :]
    col = rgb(colors)
    if col.ndim == 2:
        col = col[:, None, :]
    S.strips(pts, col, 27.0 * size, 0.062 * halo * alpha, on=on)
    S.strips(pts, col, 12.2 * size, 0.123 * halo * alpha, on=on)
    S.strips(pts, col * 1.21, 4.21 * size, 0.59 * alpha, on=on)
    S.strips(pts, mix(col, 1.12, core), 1.84 * size, alpha, on=on)


def plaits(S, p, t, dyes, alpha=1.0, strength=1.0, width=0.069, veil=0.8, n=13):
    # The axis of the bundle is the measured path. Its spun glass fibres
    # respond to local tangent and indicate the age of each sample.
    if np.max(alpha) < 0.002:
        return
    m, b, _ = p.shape
    dye = np.broadcast_to(rgb(dyes), (m, 3)).copy()
    a = np.arange(m)[:, None]
    age = span(b)[None, :]
    envelope = (
        (1.0 - age) ** 0.87
        * (0.71 + 0.29 * cos(0.54 * a + 2.36 * t - 7.0 * age) ** 2)
        * np.broadcast_to(alpha, m)[:, None]
    )
    thread(S, p, dye, envelope, strength, 0.41, 0.87 * veil)
    x = unit(derivative(p, 1))
    y = unit(np.cross(x, S.d))
    z = np.cross(y, x)
    ph = sin(a * tau * 0.381 + 2.51 * t) + 4.9 * age - 0.69 * t
    u = cos(ph)[..., None] * y + sin(ph)[..., None] * z
    v = -sin(ph)[..., None] * y + cos(ph)[..., None] * z
    f = span(n)[None, :, None]
    xi = 1.88 * (f - 0.5)
    r = width * (0.62 + 0.36 * sin(pi * age) ** 0.68) * (1.0 + 0.19 * sin(ph * 1.51))
    loft = p[:, None] + (xi * r[:, None])[..., None] * u[:, None]
    ripple = (0.11 + 0.16 * xi**2) * sin(ph[:, None] + f * 9.2 + 1.2 * t)
    loft = loft + (ripple * r[:, None])[..., None] * v[:, None]
    al = (
        envelope[:, None, :]
        * (0.14 + 0.4 * np.abs(xi) ** 3 + 0.4 * (0.5 + 0.5 * cos(ph[:, None] + f * 1.7 + 0.23 * t)) ** 3)
        * veil
    )
    c = mix(dye[:, None, :], rgb("ecf9ff"), 0.25 * f + 0.13 * cos(9.0 * f) ** 2)
    S.strips(loft.reshape(-1, b, 3), c.reshape(-1, 1, 3), 1.14 * strength, al.reshape(-1, b))
    p0 = loft[:, n // 2]
    S.strips(p0, dye[:, None, :] * 1.67, 1.43 * strength, 0.69 * envelope)
    S.strips(loft[:, 0], dye[:, None, :], 0.9 * strength, 0.67 * envelope)
    S.strips(loft[:, -1], dye[:, None, :], 1.5 * strength, 0.62 * envelope)


def jets(S, t, p, v, dyes, alpha, scale=1.04):
    a = np.broadcast_to(alpha, len(p))
    if a.max() < 0.003:
        return
    c = np.broadcast_to(rgb(dyes), (len(p), 3))
    cast(S, p, v, c, t, a, scale, bright=0.57)
    glow(S, p, c, 0.65 * a, 0.92, on=False)
    # Light carried on the outer ring rather than on a model label.
    j = np.arange(len(p))
    R = framing(unit(mix(-S.d, Z, 0.28)))
    x = arc(1.61 * t + j * 2.211)
    tip = p + 0.295 * np.broadcast_to(scale, len(p))[:, None] * a[:, None] * (x @ R.T)
    glow(S, tip, c, a * 0.95, 0.68, False)


def lenslet(S, t, c, r, index, dye, gain=1, shape=1):
    if gain < 0.003:
        return
    v = rgb(dye)
    outer = r * gain
    S.ball(c, outer, glass(mix(v, 1.0, 0.36), 0.97 * r, 1.49, 0.018, 0.0), 36)
    S.ball(c, 0.74 * outer, glass(mix(v, rgb("fd8714"), 0.39), r, 1.24, 0.023, 0.0), 31)
    S.ball(c + 0.038 * S.u * outer, 0.242 * outer, lamp(mix(v, rgb("ffbd55"), 0.53), 0.36, 1.38), 27)
    B = framing(-S.d)
    a = ang(89)
    q = arc(a) @ B.T
    S.strips(c + (outer * 1.02) * q[None, :], v, 3.5, 0.39 * gain, True)
    S.ring(c, outer * 1.04, v * 1.21, 1.73, gain * 0.93, B)
    w = t * 2.03 + 2.87 * index
    S.ring(c, outer * 1.06, "fffee7", 2.71, gain * 0.91, B, w, w + 1.29)
    if shape > 0.01:
        for i in range(2):
            u = (0.7 * t + 0.57 * index + 0.5 * i) % 1.0
            S.ring(
                c,
                outer * (1.12 + 0.72 * u),
                v,
                1.14,
                gain * gate(u, 0.0, 0.18, 0.77, 1.0) * 0.47 * shape,
                B,
                n=67,
            )
    light = np.clip(S.scale(c) / S.f * r * 0.046, 0.35, 4.75)
    glow(S, c, v, gain * 0.83, light, True)


def columns(S, t, obstacles, power):
    for i, body in enumerate(obstacles):
        r = body["radius"]
        p = xyz(body["cx"], body["cy"], body["z_lo"])
        ht = (body["z_hi"] - body["z_lo"]) * power
        c = p + Z * ht * 0.5
        if ht < 0.09:
            return
        dye = rgb("837aea" if i == 0 else "7791e6")
        S.bevel(c, Z, r, ht, glass(mix(dye, 1, 0.31), 1.63, 1.237, 0.025, 0.04), n=86, bevel=0.09)
        ang0 = ang(41)
        q = arc(ang0)
        a1 = ang(106)[None, :]
        zz = span(49)[:, None]
        offset = cos(11.0 * zz - 1.76 * t)
        rad1 = r * (1.003 + 0.003 * offset)
        h = xyz(rad1 * cos(a1), rad1 * sin(a1), zz * ht) + p
        S.strips(h, dye * 1.21, 0.87, power * (0.12 + 0.17 * offset**6), True, bias=0.011)
        for height in (0.0, ht):
            loc = p + Z * height
            S.ring(loc, r, dye * 1.5, 2.32, power * 0.83)
            S.ring(loc, r * 0.91, "c9d6ff", 0.86, power * 0.81)
            S.ring(loc, r * 1.19, dye, 1.12, power * 0.73)
            S.lineseg(loc + q * r * 1.03, loc + q * r * 1.12, dye * 1.43, 1.27, power * 0.83)
            glow(S, loc + arc(0.85 * t + height) * r, dye, power, 0.81)
        z = (span(59)[None, :] - 0.5) * ht
        a = ang(15)[:, None] + 0.099 * t
        v = xyz(cos(a) * r, sin(a) * r, z)
        S.strips(
            c + v,
            dye * 1.21,
            1.0,
            power * (0.21 + 0.47 * (0.5 + 0.5 * cos(3.0 * t + 5.42 * a + 1.53 * z)) ** 18),
        )
        for w in (-1.0, 1.0):
            v = unit(np.cross(Z, S.d)) * w
            S.lineseg(
                c + r * v - Z * ht * 0.49,
                c + r * v + Z * ht * 0.49,
                dye * 1.67,
                1.68,
                power * 0.95,
                bias=0.034,
            )
