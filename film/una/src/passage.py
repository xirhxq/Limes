"""From the first streamline snapshot through the 2.1 m doorway."""

import math
from functools import lru_cache

import numpy as np
from numpy import cos, exp, pi, sin

from craft import quad
from fold import DOOR, GOAL_AXIS, G
from stage import (
    A,
    Rx,
    Rz,
    X,
    Z,
    ang,
    arc,
    ease,
    gate,
    glass,
    mix,
    norm,
    rad,
    rgb,
    segment,
    spectrum,
    tau,
    track,
    unit,
    xyz,
)

GOAL_R = 1.85


HUE = "3256e8"
WARM = "ff740d"


def glass_box(S, lower, upper, dim, through, weight, tightness=1.0):
    # Each face extends over the fillet and shares its tangent with its neighbour.
    if weight < 0.0001:
        return
    lo = A(lower)
    hi = A(upper)
    center = (hi + lo) * 0.5
    height = 0.5 * (hi - lo)
    radius = min(min(height) * 0.74, dim)
    axis = height - radius
    mat = glass(through, 1.65, 1.0 + 0.386 * weight, 0.029, 0.69)

    def seq(k):
        half = axis[k] + np.tan(np.linspace(0.0, pi * 0.25, 11)) * radius
        return np.r_[-half[::-1], np.linspace(-axis[k], axis[k], 11)[1:-1], half]

    for j in range(3):
        for sgn in (-1.0, 1.0):
            i, k = (j + 1) % 3, (j + 2) % 3
            u, v = seq(i), seq(k)
            p = np.empty((len(u), len(v), 3))
            p[..., j] = sgn * height[j]
            p[..., i] = u[:, None]
            p[..., k] = v[None, :]
            m = np.minimum(axis, np.maximum(-axis, p))
            n = unit(p - m)
            surf = center + m + n * radius
            q = (surf[..., 2] - lo[2]) / (hi[2] - lo[2])
            dye = np.array([0.81, 0.98, 1.0])[None, None, :] * weight
            tint = dye * (0.54 + 0.81 * (1.0 - q[..., None]) + 0.084 * sin(q[..., None] * 5.0))
            S.surface(surf, mat, n=n, attr=tint)


def wall(S, t, fused=1.0):
    grow = ease(t, 18.90, 20.72)
    if grow < 0.00001:
        return
    bk = ease(t, 28.84, 28.33) * fused
    if bk < 0.00001:
        return
    data = DOOR.d["obstacles"]
    S.shadow = mix(S.shadow, 0.89, bk) if t < 21 else 0.89 * bk
    for j, blk in enumerate(data):
        lo = A(blk["lo"])
        hi = A(blk["hi"])
        a = ease(t, 18.92 + 0.19 * j, 20.09 + 0.29 * j)
        if a < 0.01:
            continue
        low = lo.copy()
        high = hi.copy()
        if j < 2:
            if j == 0:
                high[1] -= (1 - a) * 3.92
            if j == 1:
                low[1] += (1 - a) * 3.92
            high[2] = hi[2] * (0.024 + 0.976 * ease(a, 0.0, 0.84))
        else:
            low[2] = hi[2] - 2.05 * a
        if high[2] - 0.07 <= low[2]:
            continue
        # The thin mint cap brings the vertical opening into view as we descend.
        c = ("a3daff", "c1affe", "8cf2e3")[j]
        glass_box(S, low, high, blk["rounding"], c, a * bk)
        alpha = a * bk
        for side in (-1, 1):
            x = 0.451 * side
            c1 = "ffffff" if j != 1 else "efefff"
            h = np.linspace(low[2] + 0.21, high[2] - 0.21, 21)
            # Eyelines on the surface of the crystal, below the rounded bevel.
            if high[2] - low[2] > 0.45 and high[1] - low[1] > 0.52:
                for y in [low[1] + 0.186, high[1] - 0.186]:
                    S.lineseg([x, y, h[0]], [x, y, h[-1]], c1, 1.29, alpha * 0.8, bias=0.002)
                    S.lineseg(
                        [x, y - 0.042, h[0]], [x, y - 0.042, h[-1]], HUE, 0.67, alpha * 0.76, bias=0.002
                    )
                    sign = 1 if y == low[1] + 0.186 else -1
                    d = xyz(x, y, h)
                    e = xyz(x, y + sign * np.where(np.arange(21) % 5 == 0, 0.136, 0.053), h)
                    S.lineseg(d, e, c1, 0.95, 0.73 * alpha, bias=0.003)
                for z in [low[2] + 0.21, high[2] - 0.21]:
                    S.lineseg(
                        [x, low[1] + 0.185, z], [x, high[1] - 0.185, z], c1, 1.2, 0.69 * alpha, bias=0.003
                    )
            if j == 2:
                continue
            marker = high[1] if j == 0 else low[1]
            y = marker + np.sign(marker) * 0.07
            S.lineseg([x * 0.76, y, h[0]], [x * 0.76, y, h[-1]], "fffefa", 2.35, 0.80 * alpha, bias=0.021)
        if j < 2:
            # The dotted footprint shows why only the central slot is free.
            y = np.linspace(low[1] + 0.04, high[1] - 0.04, 67)
            for x in (-0.64, 0.64):
                S.lineseg(xyz(x, y[:-1:2], 0.014), xyz(x, y[1::2], 0.014), HUE, 1.44, alpha * 0.58)


@lru_cache(1)
def lanes():
    snap = DOOR.d["streamlines"][0]
    lines = [A(k) for k in snap["lines"] if len(k) > 70 and k[0][0] < -4]
    return np.stack([segment(p, np.linspace(0.0, 1.0, 142)) for p in lines])


def strands(S, t, sim):
    strength = gate(t, 17.28, 19.24, 23.47, 26.37)
    if strength < 0.002:
        return
    path = lanes()
    n, m, _ = path.shape
    u = np.linspace(0, 1, m)[None, :]
    k = np.arange(n)[:, None]
    blend = ease(t, 18.712, 20.02)
    end = path[:, -1:, :]
    start = path[:, :1, :]
    direct = mix(start, end, u[..., None])
    lines = mix(direct, path, blend)
    speed = 1.11 + 0.12 * sin(k * 0.375)
    phase = (0.47 * speed * t - 2.06 * u + k * 0.144) % 1.0
    env = strength * ease(u, 0.0, 0.104) * ease(u, 1.0, 0.73)
    draw = ease(u, (1 - ease(t, 17.31, 19.13)) - 0.145, 1 - ease(t, 17.31, 19.13))
    alpha = env * draw
    dye = spectrum(
        [(0.0, "4135bf"), (0.45, "3161df"), (0.61, "157fc8"), (1.0, "07ada2")], 0.5 + 0.5 * sin(k * 2.64)
    )
    alpha *= 0.83
    S.strips(lines, dye, 0.95 + 1.94 * phase**5, (0.68 + 0.32 * phase) * alpha)
    # Two very fine neighbouring strokes make the direction visible without arrows.
    for j in [-1, 1]:
        S.strips(lines + j * xyz(0, 0.034, 0.028), dye, 0.76, alpha * (0.31 + 0.44 * phase**2))
    p = (k[:, 0] * 1.731 + t * 0.41) % 1.0
    idx = np.asarray(p * (m - 1), int)
    s0 = lines[np.arange(n), idx]
    s1 = lines[np.arange(n), idx + 1]
    dots = mix(s0, s1, ((p * (m - 1)) % 1.0)[:, None])
    S.dot(dots, dye[:, 0], 5.5, alpha[0, idx])


def delivery(S, t, G=G, axis=GOAL_AXIS, radius=GOAL_R, amount=1.0):
    active = gate(t, 17.32, 18.48, 30.52, 31.84) * amount
    if active < 0.002:
        return
    # The physical goal is the same circle as the contour crest.
    r = radius
    R = axis
    u = ang(320)
    for offset in [-0.31, -0.18, -0.075, 0, 0.077, 0.181, 0.31]:
        rr = r + offset
        w = 1.9 if offset == 0 else 0.91
        S.ring(G, rr, "ff9320", w, active * (0.94 - 1.69 * abs(offset)), R, n=180)
    for j in range(7):
        a = j * tau / 7 + 0.62 * t
        u = np.linspace(a - 0.69, a, 61)
        p = arc(u) * r @ R.T + G
        S.line(p, WARM, 3.22, np.linspace(0.0, 1.0, len(u)) * active)
        S.dot(p[-1], WARM, 7.0, active)
    a = ang(126)
    p = arc(a) @ R.T
    S.lineseg(
        G + p * r * 1.194,
        G + p * (r * 1.194 + np.where(np.arange(len(a)) % 9 == 0, 0.12, 0.041))[:, None],
        WARM,
        1.12,
        active * 0.7,
    )
    if t < 28.61:
        for i in range(36):
            q = ang(132)
            u = i * tau / 36 + 0.7 * t
            rr = r + 0.226 * cos(u + q * 2)
            h = 0.23 * sin(u + q * 2)
            pts = xyz(rr * cos(q), rr * sin(q), h) @ R.T + G
            S.line(pts, "ff7822", 0.85, active * 0.32 * ease(t, 28.61, 26.05), True)
    if 18.0 < t < 31.4:
        rad0 = 0.043 * gate(t, 18.03, 18.52, 30.41, 31.39)
        if rad0 > 0.0001:
            S.tube(arc(ang(320)) * r @ R.T + G, rad0, glass("ffbf41", 0.10), 16, True, guide=R[:, 2])


def moves(t):
    return track(
        t,
        (18, 0.0),
        (20.15, 0.0),
        (21.57, 0.33),
        (23.24, 0.876),
        (24.6, 1.163),
        (25.65, 1.49),
        (26.66, 1.86),
        (27.6, 2.196),
        (28.59, 2.636),
        (29.53, 3.294),
        (30.6, 4.62),
        (32.0, 7.2),
    )


def doorfly(S, t, sim):
    # Follow the fourth vehicle of the first row. Its x=0 event is inside
    # the portal and none of its coordinates are moved for the tracking shot.
    a = ease(t, 23.09, 26.38)
    end = ease(t, 28.62, 31.2)
    hero = DOOR(sim)[3]
    aim = mix(mix(A([0.0, 0.0, 2.13]), hero, a), G, end)
    az = track(
        t,
        (21.86, -19.0),
        (23.09, -24.0),
        (24.60, -39.0),
        (26.2, -78.0),
        (27.56, -91.0),
        (28.72, -89.0),
        (30.13, -90.0),
        (32.0, -90.0),
    )
    el = track(
        t,
        (22.4, 42.0),
        (23.09, 40.0),
        (24.65, 34.0),
        (25.56, 21.0),
        (26.53, 7.8),
        # Rise above the nearer UAV as it crosses the tracking sightline.
        (27.96, 21.0),
        (28.46, 19.0),
        (29.60, -9.0),
        (30.96, -35.0),
        (32.0, -35.0),
    )
    width = exp(
        track(
            t,
            (21.85, np.log(19.3)),
            (23.09, np.log(17.65)),
            (24.57, np.log(10.68)),
            (25.65, np.log(4.47)),
            (26.9, np.log(1.96)),
            (27.85, np.log(1.69)),
            (28.46, np.log(2.02)),
            (29.43, np.log(3.51)),
            (30.56, np.log(8.10)),
            (31.4, np.log(8.34)),
            (32, np.log(8.39)),
        )
    )
    lens = track(
        t,
        (20, 1.6),
        (23.09, 1.5),
        (24.56, 1.12),
        (26.11, 0.935),
        (27.8, 0.94),
        (28.4, 0.812),
        (29.46, 0.69),
        (30.8, 0.493),
        (32.0, 0.485),
    )
    y = track(t, (21.91, 0.014), (23.09, 0.008), (24.6, 0.0), (26.71, 0.044), (28.3, 0.036), (30.36, 0.0))
    x = track(t, (23.09, 0.141), (24.5, 0.06), (26.5, -0.015), (27.45, -0.035), (29.72, 0.0))
    roll = track(t, (23.0, 0.0), (25.35, -6.2), (26.57, -1.61), (27.98, 4.94), (29.08, 1.83), (30.5, 0.0))
    # The camera begins its bank and lateral track with zero velocity at
    # hand-off. Let the actual zoom and azimuth continue through the join.
    banking = ease(t, 23.09, 23.89)
    S.cam(aim, width, el, az, lens=lens, offset=(mix(0.141, x, banking), y), bank=roll * banking)
    S.top = mix(rgb("f1f6ff"), rgb("f7f8ff"), end)
    S.base = "fffffc"
    S.grid = 1.0
    S.gain = 0.57 * ease(t, 29.86, 26.3)
    S.shadow = 0.73
    S.area = 16
    S.aperture = 7.2 * gate(t, 25.32, 26.91, 28.58, 30.24)
    S.farblur = 0.22
    S.bloom = 0.30 + 0.01 * banking + 0.37 * gate(t, 26.2, 27.9, 29.33, 30.63)
    S.light_turn = 0.4 * t + 0.16
    S.light = unit([-0.52, 0.48, 1])


def ribbon_steps(S, P, V, flight, sim, t, col, alpha, hero=3):
    # Recorded tracks are solid. The field illustration uses pale moving dashes.
    if sim < 0.012:
        return
    u = np.linspace(0, 1, 48)
    age = 1.76 + 0.54 * ease(t, 25.56, 27.0)
    path = flight(np.maximum(0.0, sim - age * (1 - u))).transpose(1, 0, 2)
    for i, p in enumerate(path):
        if np.dot(P[i] - S.eye, S.d) < 0.0:
            continue
        w = (3.8 if i != hero else 5.23) * (0.18 + 0.82 * u)
        c = col[i]
        a = alpha * ease(u, 0.0, 0.71) * 0.93 * ease(u, 1.0, 0.88)
        if i == hero and 25.0 < t < 29.6:
            a *= 1 - 0.71 * gate(t, 25.0, 26.6, 28.76, 29.6)
        S.line(p, c, w, a)
        S.line(p + Z * 0.028, c, 0.85, a * 0.66)


def wake(S, t):
    # Technical drawing seen edge-on while travelling with the aircraft. The
    # particles pass the camera in world space and are not a fixed screen layer.
    k = gate(t, 24.29, 26.19, 29.17, 30.61)
    if k < 0.001:
        return
    for i in range(7):
        r = A([-0.395 + 0.1316 * i, 0, 1.76])
        basis = Rz(-pi / 2) @ Rx(pi / 2)
        alpha = (0.33 + 0.39 * cos(t * 4.1 - i * 0.53) ** 4) * k
        c = "ff901b" if i == 3 else "9760df" if i < 3 else "1aaaff"
        for angle in (pi * 0.25, pi * 0.75, pi * 1.25, pi * 1.75):
            S.ring(r, 0.964, c, 2.04 if i == 3 else 0.96, alpha, basis, angle - 0.21, angle + 0.21, 21)
    n = 211
    np.arange(n)
    rng = np.random.default_rng(3702)
    h = rng.uniform(0.0, tau, n)
    r = 0.47 + 0.595 * rng.random(n) ** 0.75
    x = (rng.uniform(0.0, 7, n) - 0.57 * (t - 24)) % 7 - 2.8
    speed = 0.49 + rng.random(n) * 0.51
    width = rng.uniform(0.35, 1.84, n)
    pts = xyz(x, r * cos(h + 0.13 * x), 1.87 + r * sin(h + 0.13 * x))
    u = pts - S.eye
    z = u @ S.d
    strength = ease(z, 0.5, 1.5) * ease(z, 4.92, 2.03) * k * speed
    dye = spectrum([(0.0, "2f67e2"), (0.52, "914ff4"), (0.9, "ff7800")], rng.random(n))
    S.lineseg(pts, pts + (0.096 + 0.28 * speed[:, None]) * X, dye, width, strength * 0.67, alpha2=0.0)
    S.dot(pts, dye, width * 1.42, strength * 0.76)


def pass_rig_preview(S, t):
    strands(S, t, moves(t))
    fleet(S, t, moves(t))


def pass_rig(S, t, wall_layer=True):
    sim = moves(t)
    if t >= 23.09:
        doorfly(S, t, sim)
    if t < 20.73:
        from discover import hinge

        hinge(S, t + 66.0, wall_layer)
    else:
        wall(S, t)
        delivery(S, t)
    strands(S, t, sim)
    wake(S, t)
    fleet(S, t, sim)


def fleet(S, t, sim):
    P = DOOR(sim)
    V = DOOR(sim, 1)
    colors = [WARM if i == 3 else "3657de" if i % 3 else "028fa3" for i in range(14)]
    # Hold an old heading at a low speed to prevent yaw flicker.
    orient = DOOR(min(sim + 0.14, 19.9)) - DOOR(max(0.0, sim - 0.12))
    fade = ease(t, 31.97, 31.04)
    ribbon_steps(S, P, V, DOOR, sim, t, colors, ease(t, 30.97, 29.56))
    for i, p in enumerate(P):
        grow = ease(t, 17.57 + 0.041 * (i % 7), 18.93 + 0.042 * (i % 7)) * fade
        if grow < 0.02:
            continue
        if (p - S.eye) @ S.d < -0.35:
            continue
        b = orient[i]
        v = V[i]
        angle = math.atan2(b[0] + 0.048, -b[1])
        R = Rz(angle) @ Rx(0.071 * norm(v))
        clarity = 1.0 - gate(t, 24.13, 26.76, 29.37, 31.06)
        if i == 3 or clarity > 0.05:
            S.ring(p, 0.312, colors[i], 1.61, grow * clarity * 0.87, n=57)
        quad(S, p, R, t=t, speed=14.14 + 0.03 * i, scale=grow, accent=colors[i], id=i)
    if t > 30.21:
        from bridge import rendezvous

        rendezvous(S, t, G, GOAL_R, Rz(-pi / 2) @ Rx(125 * rad))
    return S
