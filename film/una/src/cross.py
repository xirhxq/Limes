"""The antipodal exchange. A projection is a question. The recorded pass is its answer."""

import math

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.spatial.transform import Rotation as Rotation3d

from bridge import rendezvous
from craft import JADE, quad
from engrave import C0, FLY, PLANE, THETA
from letter import letter, words
from stage import (
    Rx,
    Ry,
    Rz,
    Z,
    ang,
    arc,
    bell,
    ease,
    framing,
    frost,
    gate,
    glass,
    mix,
    norm,
    rad,
    rgb,
    smoother,
    spectrum,
    tau,
    track,
    unit,
    xyz,
)

PAIR = [5, 6]
DT = 0.04
R_SAFE = FLY.d["d_safe"] * 0.5
INDIGO = "3451e1"
ORANGE = "ff7811"
ICE = "59beff"
GOLD = "ffac46"
DYES = [
    INDIGO,
    JADE,
    INDIGO,
    "5964da",
    JADE,
    ORANGE,
    INDIGO,
    "4067de",
    JADE,
    "6151ce",
    "159ac6",
    "e68036",
    "2c68dc",
    JADE,
]


def turn(a, b, t):
    if t <= 0.00001:
        return a
    if t >= 0.99999:
        return b
    return a @ Rotation3d.from_rotvec(t * Rotation3d.from_matrix(a.T @ b).as_rotvec()).as_matrix()


def timewarp(t):
    return track(
        t,
        (32, 0.0),
        (32.82, 0.0),
        (34.37, 0.197),
        (36.11, 0.63),
        (38.37, 1.156),
        (40.68, 1.532),
        (41.47, 1.64),
        (44.33, 1.64),
        (45.6, 1.97),
        (46.7, 2.355),
        (47.75, 2.80),
        (50.51, 2.80),
        (52.0, 3.25),
        (54.0, 4.18),
        (55.96, 5.61),
        (57.28, 6.66),
        (58.79, 8.96),
        (60.23, 13.1),
        (61.5, 16.0),
    )


def brakes(P, V):
    # Same 13 simultaneous sample times as brk_pos_and_M in stop_curve.hpp.
    v = V[PAIR]
    p = P[PAIR]
    speed = norm(v)
    tstop = speed / FLY.a
    tau1 = np.minimum(np.linspace(0.0, np.max(tstop), 13)[None, :], tstop[:, None])
    q = (
        p[:, None, :]
        + v[:, None, :] * (DT + tau1)[..., None]
        - 0.5 * FLY.a * unit(v)[:, None, :] * tau1[..., None] ** 2
    )
    return q


T0 = 41.47
T1 = 44.33
T2 = 47.75
T3 = 50.51
gap0 = norm(np.diff(brakes(FLY(1.64), FLY(1.64, 1))[:, -1], axis=0)[0])
gap1 = FLY.d["min_pair_global"]
assert round(gap0, 3) == 0.693 and round(gap1, 3) == 0.725
assert abs(norm(np.diff(FLY(2.8)[PAIR], axis=0)[0]) - gap1) < 0.0001


def pairframe(points, ref):
    a = unit(points[0] - points[1])
    b = unit(np.cross(a, ref))
    return np.stack([a, np.cross(b, a), b], -1)


def diagram(S, t, P, V, Q):
    pilot = P[5]
    other = P[6]
    mid = (pilot + other) * 0.5
    direct = unit(V[5])
    meanQ = Q[:, -1].mean(0)
    move = unit(V[PAIR].sum(0))
    # Right along velocity, up along the projected vertical.
    normal = unit(np.cross(direct, Z))
    up = unit(np.cross(normal, direct))
    side = (
        np.stack([direct, up, normal], -1)
        @ Rx(rad * track(t, (33, 1.0), (35.42, -27.0), (38.12, -34.0), (39.9, -46.0)))
        @ Ry(rad * track(t, (34, -4.0), (36.2, -13.0), (37.2, -21.0), (38.73, -30.0), (39.77, -15.0)))
    )
    top = pairframe(P[PAIR], -move)
    measured = pairframe(Q[:, -1], -move)
    angle = track(
        t,
        (40, -9.0),
        (41.47, -7.0),
        (44.34, 6.5),
        (45.7, 16.0),
        (46.65, -18.0),
        (47.75, -9.0),
        (50.51, 8.0),
    )
    orth = turn(top, measured, gate(t, 39.84, 41.46, 44.32, 45.51)) @ Rx(rad * angle)
    mat = turn(PLANE, side, smoother(t, 33.57, 36.36))
    mat = turn(mat, orth, smoother(t, 38.35, 41.21))
    pull = smoother(t, 50.29, 53.04)
    if pull > 0:
        from fountain import pathf

        trackR, sw, sl = pathf(t)
        mat = turn(mat, PLANE @ trackR, pull)
    aim = mix(C0, pilot + 0.066 * direct, smoother(t, 32.84, 35.18))
    aim = mix(aim, mid + 0.262 * move, smoother(t, 38.47, 40.81))
    aim = mix(aim, meanQ - 0.251 * move, smoother(t, 40.53, 41.46))
    aim = mix(aim, mix(meanQ, mid, smoother(t, 44.65, 45.66)), smoother(t, 44.34, 45.07))
    aim = mix(aim, C0, smoother(t, 50.31, 53.12))
    wid = exp(
        track(
            t,
            (32, np.log(8.39 * 4.1 / 1.85)),
            (32.95, np.log(18.35)),
            (33.69, np.log(14.24)),
            (34.65, np.log(4.67)),
            (35.69, np.log(1.894)),
            (37.6, np.log(1.77)),
            (38.52, np.log(1.61)),
            (39.4, np.log(1.946)),
            (40.5, np.log(3.04)),
            (41.62, np.log(3.22)),
            (44.29, np.log(3.04)),
            (45.05, np.log(2.38)),
            (45.72, np.log(1.45)),
            (46.40, np.log(0.264)),
            (46.625, np.log(0.231)),
            (47.78, np.log(2.93)),
            (50.32, np.log(2.86)),
            (51.52, np.log(5.7)),
            (52.22, np.log(8.32)),
            (53.05, np.log(10.89)),
        )
    )
    offset = track(
        t,
        (32, 0.0),
        (34.41, 0.0),
        (35.72, 0.101),
        (38.14, 0.081),
        (39.45, 0.0),
        (40.36, 0.0),
        (41.67, 0.165),
        (44.31, 0.154),
        (45.57, 0.0),
        (46.66, 0.0),
        (47.78, 0.166),
        (50.31, 0.161),
        (51.71, 0.0),
    )
    lens = track(
        t,
        (32, 1.75),
        (34.0, 1.48),
        (36.05, 1.25),
        (38.11, 1.81),
        (39.82, 1.12),
        (41.55, 2.65),
        (44.36, 2.49),
        (45.56, 3.3),
        (46.68, 9.76),
        (47.77, 5.56),
        (50.35, 5.02),
        (51.78, 1.19),
        (53.17, 1.24),
    )
    if pull > 0:
        wid = mix(wid, sw, pull)
        lens = mix(lens, sl, pull)
    S.cam(aim, wid, lens=lens, offset=(offset, 0), orient=mat)
    night = smoother(t, 44.96, 46.27)
    S.top = mix(rgb("f7f8ff"), rgb("05071a"), night)
    S.base = mix(rgb("fffffc"), rgb("101830"), night)
    S.grid = 0.515
    S.gain = 0.72 * gate(t, 32.0, 34.0, 44.55, 46.6)
    S.dark = night
    S.area = 12.0
    S.shadow = 0.52 * (1 - night)
    S.light_turn = 0.31 * t
    S.bloom = 0.27 + 0.35 * night
    S.aperture = 9 * gate(t, 34.17, 35.73, 39.38, 41.37) + 12.8 * gate(t, 44.37, 45.58, 45.90, 46.48)
    S.farblur = 0.085
    S.ink = 0.18 * ease(t, 35.0, 33.52)
    return mat


def stroke_tail(S, P, V, t, sim, i, dye, alpha):
    if alpha < 0.002:
        return
    u = np.linspace(0.0, 1.0, 101)
    tm = np.maximum(0.0, sim - (1 - u) * min(sim, 2.94))
    p = FLY(tm)[:, i]
    d = unit(V[i])
    v = unit(np.cross(d, Z))
    a = alpha * ease(u, 0.0, 0.89) * ease(u, 1.0, 0.946)
    width = 1.22 + (4.4 if i in PAIR else 2.6) * u
    S.line(p, dye, width, a)
    for s in (-1, 1):
        S.line(p + s * 0.028 * v, dye, 0.94, 0.57 * a)
    if S.dark > 0.001:
        S.line(p, dye, 16 * u, 0.11 * a * S.dark)
        S.line(p, "fff8ee", 1.6, 0.6 * a * S.dark)


def draw_glide(S, points, start, v, t, j, a):
    if a < 0.002:
        return
    f = unit(v)
    R = framing(f)
    end = points[-1]
    accent = ORANGE if j == 0 else INDIGO
    glasshue = "ffb64a" if j == 0 else "71c0ff"
    light = "fff4b5" if j == 0 else "b5f8ff"
    end1 = mix(start, end, a)
    wave = gate(t, 35.06, 36.11, 38.95, 41.46)
    span = norm(end - start)
    trans = ease(t, 40.86, 38.79)
    # Each point is a time sample. A slowing vehicle covers progressively shorter distances.
    base = (0.055 + 0.077 * wave) * a
    if span > 0.006:
        0.047 + 0.072 * wave
        S.lineseg(start, end1, accent, 4.7, 0.87 * a, on=True)
        S.lineseg(start, end1, light, 1.4, 0.9 * a, on=True)
        flash = (t * 1.07) % 1.0
        for k, p in enumerate(points):
            h = norm(p - start) / span
            vis = a * ease(a, h * 0.81 - 0.11, h * 0.84 + 0.052)
            if vis < 0.007:
                continue
            radius = base * (1.14 - 0.35 * h)
            f2 = bell(k / 12, flash, 0.096)
            dye = rgb(accent)
            if trans > 0.008:
                shade = spectrum(
                    [
                        (0.0, "6e3fdc"),
                        (0.24, "7967ff"),
                        (0.47, "538dff"),
                        (0.76, "ff7185"),
                        (1.0, "ffac17"),
                    ],
                    h,
                )
                dye = mix(dye, shade, trans)
                if h > 0.24:
                    # Individual time plates. They get closer together near the stop.
                    thickness = (0.00095 + 0.0071 * (1.0 - h) ** 0.52) * trans
                    material = glass(
                        mix(dye, rgb("ffffff"), 0.51), max(0.0038, thickness * 2.86), 1.29, 0.019, 0.15
                    )
                    S.bevel(p, f, radius, thickness, material, 96, 0.34, mid=radius * 0.94)
                    S.bevel(
                        p,
                        f,
                        radius * 0.922,
                        thickness * 0.55,
                        frost(dye, 0.11 * trans, 0.06 * trans, 1.34),
                        76,
                        0.2,
                        mid=radius * 0.355,
                    )
                for n in (0.0, pi):
                    S.ring(
                        p,
                        radius * 1.094,
                        dye,
                        1.42,
                        vis * 0.69 * trans,
                        R,
                        a=n + t * 0.50,
                        b=n + t * 0.50 + 1.72,
                        n=49,
                    )
            S.ring(p, radius, dye, 1.7 + 1.3 * f2, vis * (0.63 + 0.37 * f2), R, n=84, bias=0.002)
            S.ring(p, 0.325 * radius, accent, 1.1, 0.61 * vis, R, n=43, bias=0.002)
            S.dot(p, accent, 6.8 * vis, vis, on=True)
            S.dot(p, light, 2.7 * vis, vis, on=True)
        q0, p1 = points[0], points[-1]
        velo = flash * (2 - flash)
        tip = mix(q0, p1, velo)
        f2 = a * gate(flash, 0.0, 0.12, 0.64, 1.0)
        S.dot(tip, rgb(light) + 0.85, 17.5, f2, on=True)
        if wave > 0.01:
            off = unit(np.cross(f, S.d)) * 0.19
            bars = points - off
            S.line(bars, accent, 1.24, wave * a, bias=0.003)
            S.lineseg(bars - off * 0.032, bars + off * 0.037, accent, 1.65, wave * a)
            S.lineseg(bars[0], bars[0] + off * 0.23, accent, 1.46, wave * a)
            S.lineseg(bars[-1], bars[-1] + off * 0.31, accent, 1.46, wave * a)
    if trans > 0.01:
        S.ball(end1, 0.037 * a * trans, glass(glasshue, 0.031, 1.594, 0.005, 0.52), 44)
        S.ring(end1, 0.043 * a * trans, accent, 1.9, 0.89 * trans * a, mat_view(S), n=55)


def mat_view(S):
    return np.stack([S.r, S.u, -S.d], axis=-1)


def polar_etch(S, center, r, orient, dye, opacity, phase):
    # The two radii add up to the configured centre separation.
    tick = arc(ang(132) + phase) @ orient.T
    h = np.where(np.arange(len(tick)) % 11 == 0, 0.037, 0.014)
    S.lineseg(center + r * tick, center + r * (1 + h[:, None]) * tick, dye, 1.1, opacity * 0.76)
    for k in range(3):
        b = k * tau / 3 + phase
        S.ring(center, r * 1.064, dye, 1.2, opacity * 0.74, orient, a=b, b=b + 1.82, n=64)
        S.ring(center, r * 1.064, dye, 3.26, opacity * 0.83, orient, a=b + 0.76, b=b + 1.13, n=32)


def scopes(S, t, P, Q, sim):
    reveal = gate(t, 39.41, 41.19, 50.64, 52.13)
    if reveal < 0.0001:
        return
    landing = smoother(t, 44.65, 45.66)
    A2 = mix(Q[:, -1], P[PAIR], landing)
    mid = A2.mean(0)
    a = unit(A2[0] - A2[1])
    ref = pairframe(A2, S.u)
    z = ref[:, 2]
    yy = ref[:, 1]
    ring = R_SAFE
    split = norm(A2[0] - A2[1])
    warning = 1.0 - ease(split, 0.695, 0.723)
    under = gate(t, 40.97, 41.64, 44.53, 45.41)
    for j, c in enumerate(A2):
        dye = mix(rgb(ORANGE if j == 0 else INDIGO), rgb(GOLD if j == 0 else ICE), S.dark)
        bright = mix(rgb("ffd174" if j == 0 else "83d4fe"), rgb("ff8408" if j == 0 else "008cff"), S.dark)
        focus = gate(t, 39.59, 40.52, 44.66, 45.62)
        radius = ring * reveal
        flare = gate(t, 45.43, 46.19, 46.96, 47.76)
        high = gate(t, 45.27, 46.13, 50.62, 51.88)
        S.ball(c, radius, frost(bright, 0.033 + 0.039 * S.dark, 0.64 + 0.31 * S.dark, 3.16), 112)
        # Grazing filaments give the safety spheres volume rather than a flat fill.
        for k in [-1, 1]:
            p = arc(ang(159)) * radius @ (ref @ Ry(k * 1.17)).T + c
            S.line(p, dye, 1.18, reveal * 0.39, True, on=True)
        for k in [-0.52, -0.26, 0.26, 0.52]:
            points = (
                c
                + k * radius * yy
                + arc(ang(128)) * radius * math.sqrt(1 - k * k) @ (ref @ Rx(pi * 0.5)).T
            )
            S.line(points, dye, 0.86, 0.31 * reveal, True, on=True)
        rim = arc(ang(396)) * (radius - (0.0087 + 0.004 * flare) * high) @ ref.T + c
        S.tube(
            rim,
            (0.0075 - 0.0021 * high) * reveal,
            glass(("ff9935" if j == 0 else "528afa"), 0.012, 1.51, 0.016, 0.2),
            12,
            True,
            guide=z,
        )
        S.line(rim, dye, 2.09, reveal, True, on=True)
        S.line(rim, dye, 7.7, reveal * (0.155 - 0.093 * high), True, on=True)
        if S.dark > 0.001:
            S.line(rim, rgb("ffffff") + 0.57, 1.23, S.dark * reveal * 0.81, True, on=True)
        polar_etch(S, c, radius * (1 - 0.087 * high), ref, dye, reveal, (1 - 2 * j) * t * 0.186)
        if high > 0.001:
            filigree(S, c, radius, j, t, ref, high, flare)
        if focus > 0.002:
            radius0 = 0.053 * focus * reveal
            S.ball(c, radius0, glass("ff9a18" if j == 0 else "365bff", 0.064, 1.53, 0.009, 0.8), 44)
            S.ring(c, radius0 * 1.41, dye, 2.1, focus * reveal, ref, n=80, on=True)
        if S.dark > 0.36:
            S.ring(c, radius * 0.78, dye, 0.96, reveal * S.dark * 0.47, ref, n=140)
    # A true intersection of equal 0.36 m spheres produces this red circle.
    if split < 2 * ring and warning > 0.001:
        s = math.sqrt(max(0.0, ring * ring - 0.25 * split * split))
        axis = framing(a)
        pulse = 0.6 + 0.4 * sin(6.28 * t) ** 2
        S.ring(mid, s, "ff230d", 4.0, warning, axis, n=86, on=True)
        S.lineseg(mid - s * yy, mid + s * yy, "ff2c12", 14.0, warning * 0.33 * pulse, on=True)
        for i in (-1, 1):
            S.lineseg(
                mid + i * s * yy, mid + i * (s + 0.113) * yy, "f54220", 1.25, 0.84 * warning, on=True
            )
            S.dot(mid + i * (s + 0.113) * yy, "f54220", 5.0, warning, on=True)
    # Camera-aligned witness lines are projected from the two actual centres.
    q = under + gate(t, 47.33, 47.9, 50.50, 50.95)
    if q > 0.0001:
        col = mix(rgb("27325c"), rgb("effbff"), S.dark)
        barH = -(0.419 + 0.018 * landing)
        for k, p in enumerate(A2):
            c = p + barH * yy
            S.lineseg(c - 0.03 * yy, c + 0.24 * yy, col, 1.56, q * 0.84, on=True)
            S.dot(c, col, 5.84, q, on=True)
            S.lineseg(c, c + (1 - 2 * k) * 0.041 * a, col, 1.25, q, on=True)
        S.lineseg(A2[0] + barH * yy, A2[1] + barH * yy, col, 1.37, q, on=True)


def vehicles(S, t, sim, P, V):
    pair = 1.0 - gate(t, 33.62, 34.85, 50.44, 52.25)
    approach = ease(t, 32.0, 32.82)
    for i, p in enumerate(P):
        level = approach * (1.0 if i in PAIR else pair)
        if level < 0.006:
            continue
        tint = mix(rgb(DYES[i]), rgb(GOLD if i in [5, 11] else ICE if i % 3 else "64f1df"), S.dark)
        if t < 51.0:
            stroke_tail(S, P, V, t, sim, i, tint, level * (0.84 + 0.15 * S.dark) * ease(t, 51.0, 50.0))
        if i in PAIR and t < 50.8:
            fade = level * gate(t, 32.0, 33.0, 34.96, 36.25)
        else:
            fade = level * 0.75 * ease(t, 35.15, 33.19)
        if fade > 0.001:
            S.ring(p, 0.304, tint, 1.95, fade, PLANE, n=64)
        v = V[i]
        yaw = math.atan2(v[0] - 0.014 * cos(THETA[i]), -v[1] + 0.014 * sin(THETA[i]))
        flight = Rz(yaw) @ Rx(0.073 * norm(v))
        quad(
            S,
            p,
            flight,
            t=t,
            accent=tint,
            speed=11.76 + 0.19 * i,
            id=i,
            scale=level * (1.0 - 0.26 * ease(t, 39.21, 42.33)),
        )


def dance(S, t):
    sim = timewarp(t)
    P = FLY(sim)
    V = FLY(sim, 1)
    Q = brakes(P, V)
    if t < 53.05:
        diagram(S, t, P, V, Q)
    if t < 34.71:
        rendezvous(S, t, C0, 4.1, PLANE)
    if t < 52.99:
        vehicles(S, t, sim, P, V)
    if 35.0 < t < 46.84:
        for j, i in enumerate(PAIR):
            a = gate(t, 35.07 + 2.68 * j, 36.15 + 2.74 * j, 44.73, 45.68)
            draw_glide(S, Q[j], P[i], V[i], t, j, a)
    if t < 52.23:
        scopes(S, t, P, Q, sim)
    if t > 50.3:
        from fountain import fountain

        fountain(S, t, sim, P, V)
    return S.render()


def distance(im, t, label, value, start, end, night):
    a = gate(t, start, start + 0.39, end - 0.34, end)
    if a <= 0:
        return
    label_color = "dde8ff" if night else "22274e"
    value_color = "7af9df" if night else "e04320"
    yy = 12 * (1 - a)
    letter(im, label, 125, 361 + yy, 64, a, 560, label_color, tracking=-0.024)
    letter(im, f"{value:.3f} m", 117, 456 + yy, 146, a, 634, value_color, tracking=-0.039)
    letter(im, "0.720 m limit", 126, 608 + yy, 50, a * 0.93, 470, label_color, tracking=-0.009)


def crossing_text(im, t):
    words(im, t, ("The barrier", "looks ahead."), 105, 312, 89, 35.51, 38.91, 0.47)
    distance(im, t, "If both brake", gap0, T0, T1, False)
    distance(im, t, "Closest pass", gap1, T2, T3, True)


def filigree(S, c, r, i, t, M, high, flare):
    """Fibres and scale marks are kept inside the physical sphere."""
    k = 1 if i == 0 else -1
    light = rgb("ffb964" if i == 0 else "56d3ff")
    base = rgb("ff7334" if i == 0 else "3866ff")
    u = ang(386)[None, :]
    idx = np.arange(24)[:, None]
    a = idx / 23.0
    elev = 0.10 + a * 0.69 + 0.052 * sin(3 * u + idx * 0.195 + k * t * 2.1)
    b = u + idx * 0.013 + k * t * 0.24
    dist = (r - 0.0012) * (1 - 0.012 * a)
    pos = c + (xyz(cos(elev) * cos(b), cos(elev) * sin(b), sin(elev)) * dist[..., None]) @ M.T
    color = mix(light, base, a[..., None]) * (1.14 + 0.46 * flare)
    crest = (0.5 + 0.5 * cos(4.0 * b - k * t * 4.27 + idx * 0.23)) ** 5
    alpha = (1.0 - a) ** 0.8 * high * (0.23 + 0.39 * crest) * (0.69 + 0.71 * flare)
    S.strips(pos, color, (0.89 + 0.45 * crest) * (1 + 0.76 * flare), alpha, True, on=True)
    q = ang(448)
    for layer in range(4):
        z0 = 0.08 + 0.065 * layer
        el = z0 + 0.043 * sin(q * 3 - k * 2.1 * t + layer * 0.97)
        p = c + (r - 0.0011) * xyz(cos(el) * cos(q), cos(el) * sin(q), sin(el)) @ M.T
        S.line(p, light + 0.23, 1.06, high * 0.78, True, on=True)
    u = ang(168)
    h = 0.044 + 0.023 * sin(9 * u + t * 2.8) ** 2
    p = c + (r - 0.005) * arc(u + k * t * 0.38) @ M.T
    q = c + (r - h)[:, None] * arc(u + k * t * 0.38 + 0.018) @ M.T
    S.lineseg(p, q, base + 0.16, 0.88, high * 0.56, alpha2=0.0, on=True)
    rng = np.random.default_rng(362 + i)
    u = rng.uniform(0.0, tau, 476) + k * t * 0.53
    el = rng.uniform(0.063, 0.74, len(u))
    p = c + (r - 0.001) * xyz(cos(el) * cos(u), cos(el) * sin(u), sin(el)) @ M.T
    alpha = (0.38 + 0.56 * sin(u * 37) ** 6) * high * ease(el, 0.75, 0.21)
    S.dot(
        p,
        (light + 0.1) * (1.33 + 0.19 * flare),
        rng.uniform(0.72, 3.54, len(u)) * (1 + 0.99 * flare),
        alpha,
        on=True,
    )
    if flare > 0.001:
        # A ruled strip on the inside of the boundary, as if seen through a loupe.
        theta = (pi if i == 0 else 0.0) + np.linspace(-0.67, 0.67, 132) + k * 0.05 * sin(4 * t)
        p = arc(theta) @ M.T
        h = np.where(np.arange(len(p)) % 10 == 0, 0.0085, 0.0037)
        S.lineseg(c + (r - 0.0014) * p, c + (r - h)[:, None] * p, "fcfeff", 1.43, flare * 0.79, on=True)
