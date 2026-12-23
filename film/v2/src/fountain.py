"""The 14 simulated traces, followed by a non-physical calligraphic outro."""

import math

import numpy as np
from numpy import cos, exp, pi, sin

from craft import quad
from cross import PAIR
from engrave import C0, FLY, PLANE, THETA
from jewel import family
from stage import (
    A,
    Rx,
    Rz,
    Z,
    ang,
    arc,
    bell,
    derivative,
    ease,
    frost,
    gate,
    mix,
    norm,
    paint,
    rad,
    rgb,
    segment,
    smoother,
    spectrum,
    tau,
    track,
    unit,
    xyz,
)

G = 2 * C0 - FLY.p[0]
SCALE = 4.1 / 1.874
DYENIGHT = (
    "579aff",
    "3aeccc",
    "b698ff",
    "50d9ff",
    "25dacc",
    "ffa23c",
    "4aacff",
    "98acff",
    "4bffcd",
    "59c8ff",
    "ffac55",
    "4aeaff",
    "ff8e37",
    "9c96ff",
)
AO = [0, 1, 0, 0, 1, 2, 0, 2, 1, 0, 2, 1, 2, 1]
AO_ARRAY = A(AO)
SPIKES = ["74acff", "54efdb", "ffaf51"]


def fcolor(t, i):
    return mix(rgb(DYENIGHT[i]), rgb(SPIKES[AO[i]]), ease(t, 58.62, 60.48))


def pathf(t):
    # This is also used in the preceding matched dolly.
    yaw = track(
        t,
        (49.0, 0.52),
        (51.0, 0.41),
        (52.1, -0.26),
        (53.54, -1.07),
        (55.16, -1.76),
        (57.68, -2.21),
        (59.1, -1.99),
        (62, -1.34),
        (64, -0.4),
    )
    tilt = track(
        t,
        (50.3, 18.0),
        (51.77, 38.0),
        (52.44, 59.0),
        (53.93, 68.5),
        (54.92, 43.0),
        (56.93, 10.0),
        (58.45, 2.0),
        (60.35, 3.0),
        (62, 18.0),
        (64, 65.0),
    )
    width = track(
        t,
        (50.32, 2.86),
        (51.52, 5.12),
        (52.22, 6.49),
        (53.25, 7.73),
        (54.46, 10.2),
        (55.15, 15.34),
        (56.54, 20.68),
        (57.61, 19.48),
        (59.35, 17.79),
        (61.0, 17.62),
        (62, 16.93),
        (63.5, 7.34),
    )
    lens = track(
        t,
        (50.35, 5.02),
        (51.76, 1.16),
        (53.9, 1.02),
        (55.3, 1.41),
        (57.05, 1.76),
        (60.24, 1.66),
        (62, 1.29),
        (63.45, 1.15),
    )
    return Rz(yaw) @ Rx(rad * tilt), width, lens


def big_camera(S, t):
    rot, width, lens = pathf(t)
    S.cam(C0, width, lens=lens, orient=PLANE @ rot)
    S.top = "05071a"
    S.base = "101830"
    S.grid = 0.515
    S.gain = 0.0
    S.dark = 1.0
    S.shadow = 0
    S.light_turn = 0.31 * t


def dusk(S, t, amount):
    if amount < 0.0001:
        return
    # Soft seats of light move with the course of the camera. No flat image plate.
    w = S.width
    r = np.linspace(-0.63, 0.63, 94)[None, :]
    u = np.linspace(-0.36, 0.36, 53)[:, None]
    sky = mix(rgb("05071a"), rgb("101830"), (0.5 + u / 0.64)[..., None])
    drift = 0.12 * sin(1.19 * t)
    stream = exp(-((u + 0.25 * r - 0.22 * drift) ** 2 * 32 + (r + drift) ** 2 * 8))
    warm = exp(-((u + 0.14) ** 2 * 12 + (r - 0.33 + 0.077 * sin(t)) ** 2 * 28))
    spot = exp(-((u - 0.21) ** 2 * 29 + (r + 0.32 + 0.08 * cos(t)) ** 2 * 30))
    deep = mix(rgb("020315"), rgb("0d0a24"), (0.5 + u / 0.84)[..., None])
    deep = (
        deep
        + 0.55 * rgb("163b76") * stream[..., None]
        + rgb("351327") * warm[..., None]
        + rgb("05274a") * spot[..., None]
    )
    c = mix(sky, deep, amount)
    p = S.eye + S.dist * 5 * S.d + (r[..., None] * S.r - u[..., None] * S.u) * w * 5
    S.surface(p, paint("ffffff"), attr=c * c)
    # Clockwise parallax from the swarm's original coordinate system.
    rng = np.random.default_rng(3866)
    r = rng.uniform(0.46, 9.5, 2508)
    a = rng.uniform(0.0, tau, len(r)) + 0.073 * t
    seeds = C0 + xyz(r * cos(a), r * sin(a), rng.uniform(-4.0, -0.8, len(r)) + 0.21 * sin(t + r)) @ PLANE.T
    wave = sin(r * 2.37 + a * 6.0 - 2.3 * t) ** 8
    ss = rng.random(len(a))
    c = spectrum([(0.0, "5677d3"), (0.54, "77efff"), (0.76, "7fa5e4"), (1.0, "ffb570")], ss)
    S.dot(seeds, c, 1.1 + 1.98 * ss**6, 0.77 * (0.32 + 0.66 * wave) * amount)


def traces(S, t, i, sim, history, end, alpha):
    if alpha < 0.003 or end - history < 0.002:
        return
    rng = np.random.default_rng(7564 + i)
    trace = FLY(np.linspace(history, end, 240))[:, i]
    d = norm(np.diff(trace, axis=0)).sum()
    if d < 0.012:
        return
    u = np.linspace(0.0, 1.0, 176)
    p = segment(trace, u)
    core = fcolor(t, i)
    tang = unit(derivative(p, 0))
    # A slowly turning reference frame keeps the luminous ribbons orientable,
    # even where the velocity nearly vanishes at the target.
    angle = 1.2 * sin(u * 4.3 + t * 0.31 + i * 0.332) + i * 1.25 + 0.58 * t
    Y1 = unit(np.cross(tang, PLANE[:, 2]))
    X1 = unit(np.cross(Y1, tang))
    s1 = Y1 * cos(angle[:, None]) + X1 * sin(angle[:, None])
    s2 = -Y1 * sin(angle[:, None]) + X1 * cos(angle[:, None])
    wash = gate(t, 50.67, 52.55, 58.25, 60.59)
    width = (0.038 + 0.097 * wash) * (0.19 + 0.86 * sin(u * pi) ** 0.67)
    width *= 0.16 + 0.84 * ease(t, 50.56, 52.73)
    width *= 0.22 + 0.78 * ease(d, 0.0, 2.0)
    body = gate(u, 0.0, 0.096, 0.969, 1.0)
    env = alpha * ease(u, 0.0, 0.156) * ease(u, 1.0, 0.978) * (0.62 + 0.38 * ease(u, 0.0, 0.66))
    live = gate(t, 51.03, 52.69, 56.07, 58.33)
    sweep = 0.5 + 0.5 * cos(18 * u + 1.1 * i - 4.61 * t)
    lum = 0.16 + 0.37 * u + 0.55 * live + 0.27 * sweep**3
    glow = core * (1.06 + 0.35 * sweep[:, None] * u[:, None])
    for f, g in ((52.0, 0.027), (24.0, 0.062), (11.0, 0.112)):
        S.line(p, core, f * (0.45 + 0.7 * body), g * env * (0.43 + 0.6 * live))
    # The central stroke is exactly on the trajectory. Surrounding filaments
    # encode tangents and motion, without replacing the logged positions.
    S.line(p, glow, 2.35 + 2.5 * u, env * (0.64 + 0.26 * lum))
    S.line(p, mix(core, rgb("ffffff"), 0.64) * 1.13, 1.35, env * (0.62 + 0.34 * live))
    nf = 28
    rv = rng.uniform(-1.0, 1.0, (nf, 1))
    phase = rng.uniform(0.0, tau, (nf, 1))
    z = rng.uniform(0.06, 0.33, (nf, 1))
    val = rng.uniform(0, 1, (nf, 1))
    a1 = u[None, :] * 7.2 + phase * 0.42 - 0.88 * t
    f1 = (rv + 0.156 * sin(a1 + phase)) * width
    f2 = (z * sin(a1 * 0.62 + phase) + 0.09 * rv) * width
    geom = p + f1[..., None] * s1 + f2[..., None] * s2
    shade = mix(core, rgb("f4f9ff"), val[..., None] ** 3 * 0.74)
    l = 0.5 + 0.5 * sin(a1 * 1.5 - 1.7 * t)
    rgbf = shade * (0.66 + 0.49 * l[..., None])
    a = (0.171 + 0.42 * val**3) * env * (0.54 + 0.46 * l) * (0.71 + 0.42 * live)
    S.strips(geom, rgbf, 0.67 + val**1.5, a)
    # A central ribbon, transmitting coloured light like the edge of glass.
    if alpha > 0.04 and wash > 0.001:
        v = np.linspace(-1, 1, 9)[None, :, None]
        pt = p[:, None, :] + s1[:, None, :] * width[:, None, None] * 0.96 * v
        edge = 0.19 + 0.34 * np.abs(v) ** 3
        color = core * (0.81 + 0.21 * sweep[:, None, None]) + np.maximum(0, v) * 0.065
        attr = np.concatenate([color**2, env[:, None, None] * edge * wash], axis=2)
        S.surface(pt, frost("ffffff", 0.66, 0.28, 1.6), attr=attr)
    n = 132
    ru = (rng.uniform(0.0, 1.0, n) + t * rng.uniform(0.27, 0.48, n)) % 1.0
    sample = ru * (len(p) - 1)
    a = sample.astype(int)
    src = mix(p[a], p[a + 1], (sample - a)[:, None])
    rr = (width[a] * (0.57 + 2.75 * rng.random(n) ** 3))[:, None]
    phi = rng.uniform(0.0, tau, (n, 1)) + t * 0.7
    src += rr * (s1[a] * cos(phi) + s2[a] * sin(phi))
    brightness = rng.random(n) ** 2
    alpha1 = env[a] * (0.23 + 0.69 * brightness)
    col = mix(core, rgb("fffaf1"), brightness[:, None] * 0.75)
    S.lineseg(src, src - 0.039 * tang[a], col * 1.41, 1.34 + 2.61 * brightness, alpha1, alpha2=0.0)


def beacons(S, t, P, V, sim):
    early = ease(t, 50.48, 52.22)
    ring = gate(t, 53.1, 55.79, 60.16, 61.33)
    scale = 1.0 - ease(t, 58.65, 60.28)
    trail = gate(t, 50.31, 50.96, 58.37, 59.81)
    # A fading guide on the actual, tilted goal plane.
    if ring > 0.001:
        for n, s in ((3.9, 0.15), (4.1, 0.55), (4.35, 0.34)):
            S.ring(C0, n, "6bb1ff", 1.17, ring * s, PLANE, n=288)
        a = ang(224)
        dir1 = arc(a) @ PLANE.T
        S.lineseg(
            C0 + dir1 * 4.35,
            C0 + dir1 * np.where(np.arange(len(a))[:, None] % 16 == 0, 4.55, 4.405),
            "86b5ff",
            1.26,
            ring * 0.55,
        )
    for i in range(14):
        level = early if i not in PAIR else 1.0
        if level < 0.002:
            continue
        d = norm(P[i] - G[i])
        close = ring * ease(d, 0.76, 0.15)
        dye = fcolor(t, i)
        if ring > 0.001:
            S.ring(G[i], 0.265, dye, 2.16, ring * 0.76, PLANE, n=52)
            S.ring(G[i], 0.37, dye, 1.49, close, PLANE, n=64)
            S.dot(G[i], dye, 6.4, ring * 0.71)
        history = track(t, (56.26, 0.0), (57.2, 1.08), (58.05, 3.14), (58.91, 5.87), (59.88, 11.95))
        traces(S, t, i, sim, history, sim, level * trail)
        p = P[i]
        if t >= 52.99 and scale > 0.027:
            v = V[i]
            yaw = math.atan2(v[0] - 0.014 * cos(THETA[i]), -v[1] + 0.014 * sin(THETA[i]))
            quad(
                S,
                p,
                Rz(yaw) @ Rx(0.073 * norm(v)),
                t=t,
                accent=dye,
                speed=11.76 + 0.19 * i,
                id=i,
                scale=scale * 0.74,
            )
        # A travelling edge glow lets the eye keep the pilot when the camera moves.
        a = gate(t, 51.04, 52.43, 59.67, 61.05)
        if a > 0.001:
            for w, g in ((59, 0.062), (29, 0.146), (14, 0.336), (6.2, 0.87)):
                S.dot(p, dye * 1.22, w, a * g, on=True)
            S.ring(p, 0.255, dye, 1.48, 0.67 * a, PLANE, n=57)
    if t > 59.2:
        exitglass(S, t, C0, PLANE, SCALE, P)


def aligned(k, q, t):
    # Parameter q is the polar angle before the strip has lifted off the plane.
    r = 1.874 + (k - 1) * 0.128 * ease(t, 60.44, 60.96)
    z = 0.17 * ease(t, 60.41, 62.15) * sin(q * 2 + k * tau / 3)
    p = xyz(r * cos(q), r * sin(q), z)
    return mix(p, family(k, q - k * tau / 3), ease(t, 62.24, 63.81))


def exitglass(S, t, C, M, s, P=None):
    # Beads leave their measured positions only after the aircraft withdraw.
    easein = ease(t, 59.22, 60.32)
    fan = ease(t, 60.41, 62.15)
    launch = ease(t, 60.78, 62.85)
    spread = ease(t, 60.44, 60.96)
    glow = 1.0 - ease(t, 62.49, 63.73)
    if glow < 0.001:
        return
    for j in range(14):
        k = AO[j]
        start = THETA[j] + pi
        ids = np.flatnonzero(AO_ARRAY == k)
        spacing = tau / len(ids)
        off = np.mean(THETA[ids] + pi - np.arange(len(ids)) * spacing)
        final = off + spacing * list(ids).index(j)
        angle = mix(start, final, smoother(t, 60.88, 62.26)) + launch * (1.14 + 0.27 * k)
        hero = rgb(SPIKES[k])
        hue = mix(rgb(DYENIGHT[j]), hero, fan)
        arcwidth = fan * spacing * (1.0 + 0.12 * ease(t, 61.7, 62.47))
        u = np.linspace(0, 1, 104)
        q = angle - arcwidth * (1 - u)
        ring = C + (s * aligned(k, q, t)) @ M.T
        pos = ring[-1]
        if P is not None:
            pos = mix(P[j], pos, spread)
        a = easein * glow
        for w, f in ((56, 0.066), (25, 0.20), (12.0, 0.84), (5.3, 1.0)):
            S.dot(pos, hue + (0.74 if w < 6 else 0.12), w, a * f, on=True)
        if fan > 0.004:
            weight = mix(ease(u, 0.0, 0.32), 1.0, ease(t, 61.9, 62.48)) * glow
            S.line(ring, hue + 0.16, 3.74, weight)
            S.line(ring, hue + 0.26, 19.0, weight * 0.12)
            for g in [-1, 1]:
                S.line(ring + M[:, 2] * g * 0.027 * s, hue, 0.94, weight)
            wave = gate(t, 60.58, 61.73, 62.42, 63.33)
            if wave > 0.001:
                rng = np.random.default_rng(1737 + j)
                ph = (rng.uniform(0.0, 1.0, 120) + 0.586 * t) % 1.0
                a0 = angle - arcwidth * (1.0 - ph)
                p = aligned(k, a0, t)
                radial = arc(a0)
                d = rng.normal(size=(len(p), 2))
                disp = 1.0 - ph[:, None]
                p += 0.093 * (radial * d[:, 0, None] + Z * d[:, 1, None]) * disp**0.81
                val = rng.random(len(p))
                h = 0.009 + val**2 * 0.022
                v = xyz(-sin(a0), cos(a0)) * h[:, None]
                S.lineseg(
                    C + s * (p - v) @ M.T,
                    C + s * p @ M.T,
                    hue + 0.35,
                    0.78 + val**2 * 2.16,
                    0.0,
                    alpha2=wave * (0.31 + 0.64 * val) * gate(ph, 0, 0.29, 0.89, 1),
                )


def fountain(S, t, sim, P, V):
    a = gate(t, 50.51, 52.19, 60.05, 61.94)
    if t >= 53.05:
        big_camera(S, t)
    S.aperture = 2.76 * gate(t, 51.4, 52.81, 54.35, 55.56)
    S.farblur = 0.26
    S.bloom = 0.62 - 0.13 * ease(t, 50.76, 52.64) + 0.11 * bell(t, 55.25, 1.28)
    if a > 0.001:
        dusk(S, t, a)
    beacons(S, t, P, V, sim)
