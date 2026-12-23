"""Two groups with different objectives in shared airspace. A match on
the six upper agents leads into the independent herding sequence."""

import math
from functools import lru_cache

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import CubicSpline, PchipInterpolator

import iris
from cine import attribute, camera, h, many, span, tr, turn, zoom
from cross import timewarp
from engrave import C0, FLY, PLANE
from fountain import beacons, dusk, fcolor, pathf
from letter import words
from nocturne import (
    AMBERLIGHT,
    BLUE,
    LILAC,
    SEA,
    columns,
    glow,
    jets,
    lenslet,
    plaits,
    thread,
)
from stage import (
    A,
    Flight,
    Rz,
    Y,
    Z,
    ang,
    arc,
    bell,
    ease,
    framing,
    frost,
    gate,
    gm,
    mix,
    norm,
    rad,
    rgb,
    rot,
    spectrum,
    tau,
    unit,
    xyz,
)

DUAL = Flight("heterogeneous_dual")
HERD = Flight("herding_3d")
FLOCK = PchipInterpolator(HERD.t, A(HERD.d["sheep"]), axis=0)
IRIS_CENTER = FLOCK(HERD.t[-1])[iris.PEARL]
DEST = A(HERD.d["herding_goal"])
BOUND = HERD.d["herding_goal_radius"]
TARGET = CubicSpline(DUAL.t, A(DUAL.d["target"]), axis=0)
MIGRATE = A([7, 9, 11, 12, 0, 2, 4, 5, 8, 10, 13, 1, 3, 6])
TIDAL = rgb(SEA)
COP = rgb(AMBERLIGHT)
INDIGO = rgb(LILAC)
COLD = spectrum([(0.0, "38b8ff"), (0.55, "4ceffe"), (1.0, "54ffdc")], 0.5 + 0.5 * sin(ang(8) * 3.71))
BOTH = np.vstack([COLD, np.tile(COP, (6, 1))])
GOLDEN = spectrum(
    [(0.0, "ffab32"), (0.5, "ffcc58"), (0.92, "ffeab0"), (1.0, "fffde7")], 0.5 + 0.5 * cos(ang(10) * 3.1)
)


def duo(t):
    return tr(
        t,
        (135.99, 0),
        (136.86, 1.84),
        (138.5, 5.97),
        (139.83, 9.14),
        (141.38, 13.78),
        (142.89, 19.21),
        (143.79, 21.73),
        (144.32, 22.0),
    )


def herd(t):
    return tr(
        t,
        (146.03, 0.0),
        (147.61, 0.88),
        (149.53, 2.91),
        (150.67, 4.28),
        (151.82, 6.17),
        (152.64, 8.83),
        (154.14, 16.44),
        (154.69, 19.31),
        (155.61, 26.0),
    )


def sweep(S, t):
    # Start in the exact moving frame of the 14 trajectories.
    u = t - 76.0
    old, w0, lens0 = pathf(u)
    cut = h(t, 134.0, 136.18)
    el = tr(
        t,
        (134, 77),
        (135.45, 46),
        (136.94, 24),
        (138.42, 36),
        (139.62, 58),
        (140.46, 74),
        (141.79, 47),
        (143.03, 21),
        (144.36, 37),
        (145.63, 53),
        (146.93, 38),
        (148.21, 21),
        (149.76, 32),
        (151.13, 52),
        (152.05, 67),
        (153.16, 47),
        (154.63, 10),
        (156, 4),
        (157.65, 2),
    )
    az = tr(
        t,
        (134, -109),
        (135.58, -71),
        (136.49, -53),
        (138.04, -21),
        (140.07, -4),
        (141.84, 36),
        (143.17, 63),
        (144.02, 57),
        (145.62, -17),
        (146.64, -40),
        (147.51, -54),
        (149.49, -37),
        (150.87, -14),
        (152.49, 31),
        (154.0, 77),
        # Keep the two high pearls apart in projection during the iris push.
        (155.12, 87),
        (156, 74),
        (157.65, 62),
    )
    bank = tr(
        t,
        (134, 0),
        (135.73, -5.8),
        (137.18, 0),
        (139.47, 3.4),
        (140.79, 0),
        (142.6, -4.7),
        (143.76, 2.8),
        (145.62, -9.28),
        (147.32, -1.14),
        (149.43, 0.6),
        (151.62, 5.37),
        (153.28, 0),
        (154.68, -1),
        (156, 0),
    )
    Q = turn(PLANE @ old, camera(el, az, bank), cut)
    w = zoom(
        t,
        (134.0, 19.1),
        (135.14, 15.47),
        (136.12, 15.27),
        (137.32, 22.24),
        (138.81, 27.54),
        (140.16, 27.25),
        (141.42, 26.66),
        (142.61, 16.82),
        (143.95, 10.48),
        (144.96, 12.51),
        (145.66, 12.52),
        (146.81, 16.84),
        (148.15, 18.71),
        (149.54, 19.16),
        (150.98, 20.92),
        (152.3, 18.94),
        (153.15, 14.61),
        (154.42, 10.48),
        (155.09, 8.44),
        (156, 4.79),
        (156.49, 1.64),
        (157.09, 0.491),
        (157.5, iris.R / 0.606),
        (iris.CUT, iris.R / 0.648),
        (157.86, iris.R / 0.606),
    )
    focus = many(
        t,
        (134, 0, 0, 3.2),
        (135.46, 0, 0, 2.61),
        (136.48, 0, 0, 2.92),
        (137.76, 0, 0.34, 2.97),
        (140.84, 0.11, -0.1, 2.88),
        (141.69, -0.69, -0.63, 3.33),
        (142.68, 0.54, 0.77, 2.93),
        (143.79, 2.21, -1.22, 2.48),
        (144.36, 1.96, -1.53, 2.44),
        (145.81, -2.53, -1.87, 2.59),
        (146.76, -1.23, -1.24, 2.34),
        (148.38, 0.26, 0.2, 2.35),
        (149.92, 1.14, 1.16, 2.39),
        (151.4, 2.05, 2.05, 2.84),
        (152.52, 2.81, 2.6, 2.69),
        (154.35, 3.58, 2.95, 2.57),
        (155.2, 3.61, 2.95, 2.93),
        (156.0, *IRIS_CENTER),
        (156.75, *IRIS_CENTER),
    )
    dx = 0.13 * gate(t, 135.75, 136.84, 138.93, 140.07) - 0.085 * gate(t, 146.57, 147.78, 149.34, 150.89)
    dy = tr(
        t,
        (134, 0),
        (136.5, 0.027),
        (137.8, 0.008),
        (138.72, 0.011),
        (139.94, 0.005),
        (141.45, 0.01),
        (143.3, 0.054),
        (145.46, -0.018),
        (148.18, -0.023),
        (149.5, -0.032),
        (151.27, 0),
        (152.69, 0.024),
        (154.36, -0.015),
        (155.37, 0.022),
        (156, 0),
    )
    lens = tr(
        t,
        (134, 1.75),
        (136.36, 1.44),
        (138.91, 1.8),
        (141.24, 1.62),
        (143.07, 1.3),
        (145.42, 1.58),
        (147.78, 1.85),
        (150.24, 1.89),
        (152.73, 1.67),
        (154.71, 1.89),
        (156, 2.27),
        (iris.CUT, 3.54),
        (157.81, 3.54),
    )
    S.cam(mix(C0, focus, cut), gm(w0, w, cut), lens=mix(lens0, lens, cut), orient=Q, offset=(dx, dy))
    S.top = "05071a"
    S.base = "101830"
    S.dark = 1.0
    S.shadow = 0.0
    S.gain = 0.0
    S.grid = 0.515
    S.light_turn = 0.31 * u
    S.bloom = (
        0.49
        + 0.11 * bell(u, 55.25, 1.28)
        + 0.11 * bell(t, 135.52, 0.88)
        + 0.065 * bell(t, 144.96, 1.1)
        + 0.057 * bell(t, 154.0, 1.82)
    )
    S.aperture = (
        3.71 * gate(t, 142.47, 143.86, 145.45, 146.76)
        + 2.83 * gate(t, 147.42, 148.35, 149.91, 151.24)
        + 3.1 * gate(t, 153.4, 155.46, 155.57, 156.91)
    )
    S.farblur = 0.26
    dusk(S, u, 1.0)
    if t > 155.74:
        iris.color(S, t)


def transfer(t, p, end):
    # This change of coordinate systems is calligraphy between data sets.
    # The two new levels deliberately separate before the first flight tick.
    w = h(t, 134.51, 136.12)
    point = mix(p, end, w)
    return C0 + (point - C0) @ Rz(0.512 * sin(pi * w)).T + Z * (0.27 * sin(pi * w))


def garland(S, t):
    u = t - 76.0
    if u >= 60.18:
        return
    sim = timewarp(u)
    pts = FLY(sim)
    d = ease(t, 135.28, 134.46)
    if d > 0.001:
        beacons(S, u, pts, FLY(sim, 1), sim, d)
    if t < 134.41:
        return
    amount = gate(t, 134.42, 135.29, 135.71, 136.14)
    ink = A([fcolor(u, i) for i in MIGRATE])
    p = transfer(t, pts[MIGRATE], DUAL.p[0])
    dye = mix(ink, BOTH, h(t, 134.48, 135.79))
    glow(S, p, dye, amount, 1.31, on=True)
    if amount > 0.001:
        ph = span(52)
        paths = []
        for tt in t - ph * 0.46:
            paths.append(transfer(tt, FLY(timewarp(tt - 76.0))[MIGRATE], DUAL.p[0]))
        curves = np.stack(paths, axis=1)
        plaits(S, curves, t, dye, amount, 1.25, 0.119, 0.94)


def track_ring(S, t, sim, on):
    if on < 0.001:
        return
    c = TARGET(sim)
    R = rot(A([0.4, 1.0, 0.0]), 25 * rad * sin(0.5 * sim))
    a = ang(177)[None, :]
    b = ang(19)[:, None]
    r = 1.95
    ring0 = c + xyz((r + 0.188 * cos(b)) * cos(a), (r + 0.188 * cos(b)) * sin(a), 0.188 * sin(b)) @ R.T
    S.strips(ring0, COP, 0.79, on * (0.11 + 0.26 * cos(b) ** 4), True)
    S.strips(ring0[:, ::6].transpose(1, 0, 2), COP, 1.03, on * 0.33, True)
    S.ring(c, r, COP * 1.47, 2.06, on * 0.93, R)
    S.ring(c, r, COP, 13.4, on * 0.11, R)
    # Tangential velocity on the goal torus is 1.30 m/s.
    w = ang(6)[:, None] + sim * 1.3 / r
    f = span(51)[None, :]
    q = w - 0.97 * (1.0 - f)
    p = c + arc(q) * r @ R.T
    thread(S, p, COP, f**2 * on, 1.16, 0.66)
    glow(S, p[:, -1], AMBERLIGHT, on, 0.62)
    S.lineseg(
        c + 0.28 * arc(w[:, 0]) @ R.T,
        c + 1.69 * arc(w[:, 0]) @ R.T,
        COP,
        0.96,
        0.39 * on,
        alpha2=0.04 * on,
    )
    d = TARGET(np.linspace(max(0, sim - 1.25), sim, 71))
    if sim > 0.003:
        thread(S, d, AMBERLIGHT, span(71) ** 1.36 * on, 0.73, 0.37)
    lenslet(S, t, c, 0.15, 1, COP, on)
    for i in range(3):
        k = (t * 1.17 + i / 3.0) % 1.0
        S.ring(c, 0.225 + k * 0.72, AMBERLIGHT, 1.29, gate(k, 0.0, 0.21, 0.55, 1.0) * 0.74 * on, R)


@lru_cache(1)
def nodes():
    a, b, c = np.meshgrid(
        np.linspace(-5.75, 5.75, 21), np.linspace(-5.75, 5.75, 21), np.linspace(0.38, 6.04, 5)
    )
    p = xyz(a, b, c).reshape(-1, 3)
    for obstacle in DUAL.d["obstacles"]:
        p = p[norm(p[:, :2] - A([obstacle["cx"], obstacle["cy"]])) > 0.85]
    return p


def readings(S, t, tm, show):
    if show < 0.001:
        return
    pts = nodes()
    p = DUAL(tm)[:8]
    dist = norm(pts[:, None] - p).min(-1)
    r = norm(pts - C0)
    gate1 = gate(t - 0.117 * r, 135.38, 136.8, 141.69, 142.68)
    k = exp(-0.45 * dist**2)
    light = (0.5 + 0.5 * sin(t * 3.6 - r * 3.0 + pts[:, 2])) ** 8
    pulse = gate1 * show * (0.087 + 0.27 * light + 0.77 * k)
    S.dot(pts, TIDAL, 1.86 + 4.86 * k, pulse)
    S.dot(pts, BLUE, 3.75 + 9.7 * k, pulse * 0.16)
    S.dot(pts, "f0fdff", 2.31, pulse * k)
    # One fine ripple on the uniform field beneath each searcher.
    a = ang(63)
    rings = p[:, None] + (0.72 + 0.1 * sin(3.42 * t)) * arc(a)
    S.strips(rings, SEA, 1.14, 0.214 * show, True)


def cooperation(S, t):
    sim = duo(t)
    alpha = gate(t, 135.41, 136.06, 142.18, 143.91)
    follow = gate(t, 135.41, 136.06, 144.06, 144.64)
    if alpha + follow < 0.0001:
        return
    col = gate(t, 135.85, 136.84, 142.85, 144.14)
    columns(S, t, DUAL.d["obstacles"], col)
    p = transfer(t, FLY(timewarp(t - 76.0))[MIGRATE], DUAL(sim))
    v = DUAL(sim, 1)
    if sim > 0.0001:
        u = span(93)
        a = DUAL(sim - min(3.38, sim) * u).transpose(1, 0, 2)
        plaits(S, a[:8], t, COLD, alpha * ease(sim, 0.0, 1.0), 1.07, 0.053, 0.88)
        b = DUAL(sim - min(1.86, sim) * u).transpose(1, 0, 2)
        plaits(S, b[8:], t, COP, follow * ease(sim, 0.0, 1.0) * ease(t, 144.4, 143.74), 0.98, 0.067, 0.91)
    readings(S, t, sim, alpha)
    track_ring(S, t, sim, gate(t, 135.32, 136.69, 143.8, 144.64))
    if t > 144.0:
        p[8:] = carry(t)
    phase = np.r_[np.full(8, alpha), np.full(6, follow)]
    jets(
        S,
        t,
        p,
        v,
        BOTH,
        phase,
        scale=tr(
            t,
            (135.0, 0.92),
            (136.53, 1.19),
            (138.42, 1.62),
            (140.0, 1.68),
            (143.27, 1.18),
            (144.64, 0.82),
        ),
    )


def carry(t):
    before = DUAL(duo(t))[8:]
    u = h(t, 144.05, 146.05)
    arc0 = mix(before, HERD.p[0], u)
    c = arc0.mean(0)
    return c + (arc0 - c) @ Rz(1.04 * sin(u * pi)).T + Z * sin(pi * u) * 0.78


def compose(S, t):
    sweep(S, t)
    if t < 136.2:
        garland(S, t)
    if t < 144.71:
        cooperation(S, t)
    if t > 143.96:
        guide(S, t)


def titles(im, t):
    words(im, t, ("Search.", "Track."), 125, 376, 101, 136.36, 139.56, 0.62, colors=("77f6ff", "ffc15b"))
    words(im, t, ("Guide.",), 1798, 284, 109, 147.04, 150.44, 0.55, colors=("fff2dd",), align=1.0)


def cradle(S, t, center, show):
    # Analytical maxima from herding_phi_and_flux. A forward-moving
    # catchment behind the flock gives way to a horizontal holding orbit.
    r = norm(DEST - center)
    d = unit(DEST - center)
    hold = exp(-((r / 1.55) ** 2))
    a = (1.0 - hold) * show
    amber = hold * show
    # Keep a fixed 'up' over the shot. The push field is axisymmetric.
    e1 = unit(np.cross(d, Y))
    e2 = np.cross(d, e1)
    u = ang(193)[None, :]
    if a > 0.004:
        v = np.linspace(0.079, 1.391, 43)[:, None]
        score = exp(-0.5 * ((cos(v) - 0.72) / 0.36) ** 2)
        z = -2.05 * cos(v)
        R = 2.05 * sin(v)
        face = z[..., None] * d + R[..., None] * (cos(u)[..., None] * e1 + sin(u)[..., None] * e2)
        field = face + center
        c = spectrum([(0.0, "6671ff"), (0.46, "4ceeff"), (1.0, "318afc")], v / 1.39)
        tex = (
            a
            * (0.13 + 0.18 * cos(14.0 * v - 3.11 * t) ** 8)
            * score
            * sin(pi * (v - 0.078) / 1.32) ** 0.53
        )
        S.strips(field, c, 0.99, tex, True)
        S.strips(field[:, ::5].transpose(1, 0, 2), BLUE, 1.02, (a * 0.22 * score).T)
        S.surface(
            field,
            frost("ffffff", 0.164, 0.44, 2.82),
            v=True,
            attr=attribute(np.broadcast_to(c, field.shape), tex * 1.46),
        )
        theta = ang(30)[:, None]
        q = span(53)[None, :]
        v = 0.1 + 1.27 * q
        b = theta + 0.48 * (1.0 - q) + 0.47 * t
        ribbon = center + 2.05 * (
            -cos(v)[..., None] * d + sin(v)[..., None] * (cos(b)[..., None] * e1 + sin(b)[..., None] * e2)
        )
        dot = (0.5 + 0.5 * sin(4.1 * t + theta * 11.67 - 5.22 * q)) ** 6
        S.strips(ribbon, SEA, 0.94 + 1.4 * dot, a * dot * sin(pi * q))
        # The upper and lower edges trace the maximum with cos(b)=0.72.
        v = math.acos(0.72)
        eq = center + 2.05 * (-0.72 * d + sin(v) * (cos(u)[..., None] * e1 + sin(u)[..., None] * e2))
        thread(S, eq, SEA, 0.73 * a, 0.78, 0.06)
    if amber > 0.003:
        r = 2.65
        v = ang(27)[:, None]
        rr = r + 0.365 * cos(v)
        y1 = DEST + xyz(rr * cos(u), rr * sin(u), 0.457 * sin(v))
        S.strips(y1, BLUE, 0.98, amber * 0.21, True)
        S.strips(y1[:, ::4].transpose(1, 0, 2), SEA, 0.83, amber * 0.31, True)
        S.ring(DEST, r, SEA, 1.81, amber * 0.83)
        s = ang(12)[:, None] + 0.75 * t / r
        q = span(46)[None, :]
        y2 = DEST + r * arc(s - 0.42 * (1 - q))
        thread(S, y2, SEA, q**2 * amber, 0.87, 0.48)
        glow(S, y2[:, -1], SEA, amber * 0.82, 0.62)


def sphere(S, t, show):
    if show < 0.001:
        return
    r = BOUND * ease(show, -0.4, 0.86)
    Q = Rz(0.193 * t)
    u = ang(131)[None, :]
    b = ang(38)[:, None]
    skin = DEST + xyz(cos(u) * sin(b), sin(u) * sin(b), cos(b)) * r @ Q.T
    S.strips(skin, AMBERLIGHT, 0.88, 0.117 * show, True)
    S.strips(skin[:, ::6].transpose(1, 0, 2), AMBERLIGHT, 0.89, 0.129 * show, True)
    S.ring(DEST, r, COP, 1.38, 0.81 * show, framing(-S.d))
    S.ring(DEST, r * 1.046, COP, 1.16, 0.49 * show, framing(-S.d))
    v = ang(126)
    q = arc(v) @ framing(-S.d).T
    S.lineseg(
        DEST + 1.012 * r * q,
        DEST + r * q * np.where(np.arange(126) % 9 == 0, 1.114, 1.058)[:, None],
        COP,
        1.2,
        show * 0.64,
    )
    for j in range(3):
        a = 0.69 * t + j * tau / 3
        S.ring(DEST, r, COP * 1.52, 2.76, show * 0.92, framing(-S.d), a, a + 0.39, 47)
    S.ring(DEST, BOUND, "feb842", 16.5, show * 0.076, framing(-S.d))


def pour(t):
    # The single tracked target becomes the light source of the ten
    # pearls. These are separate bodies with their own motion in the log.
    u = h(t, 144.02, 146.02)
    q = ang(10)
    oo = xyz(1.19 * cos(q + 0.6 * t), 0.93 * sin(q + 0.6 * t), 0.78 * sin(2 * q + 3.15 * t))
    return mix(TARGET(duo(t)), FLOCK(0.0), u) + sin(u * pi) * oo


def guide(S, t):
    sim = herd(t)
    k = h(t, 144.04, 146.05)
    if t < 146.7:
        a = gate(t, 144.07, 144.55, 145.95, 146.63)
        if a > 0.002:
            ts = t - span(55) * 0.47
            plaits(S, np.stack([carry(ti) for ti in ts], axis=1), t, mix(COP, TIDAL, k), a, 0.99, 0.082)
            plaits(S, np.stack([pour(ti) for ti in ts], axis=1), t, GOLDEN, a * 0.87, 0.87, 0.074)
            p = carry(t)
            glow(S, p, mix(COP, TIDAL, k), a * 1.19, 1.11)
    alpha = ease(t, 146.09, 145.33)
    pilots = HERD(sim)
    sheen = mix(carry(t), pilots, 1.0 - alpha) if alpha > 0.0001 else pilots
    color = mix(TIDAL, INDIGO, np.linspace(0, 0.68, 6)[:, None])
    crew = gate(t, 145.56, 146.24, 154.91, 155.97)
    cloud = pour(t) if t <= 146.02 else FLOCK(sim)
    field = gate(t, 145.96, 146.99, 153.84, 155.39)
    if field > 0.001:
        cradle(S, t, cloud.mean(0), field)
    sphere(S, t, gate(t, 147.1, 148.67, 154.61, 155.56))
    if sim > 0.002:
        ramp = ease(sim, 0, 0.42)
        u = span(119)[None, :]
        tail = FLOCK(sim - min(1.27, sim) * u[0]).transpose(1, 0, 2)
        path = HERD(sim - min(2.25, sim) * u[0]).transpose(1, 0, 2)
        plaits(S, tail, t, GOLDEN, 0.81 * ramp * ease(t, 154.81, 153.66), 0.79, 0.039, 0.73, 9)
        plaits(S, path, t, color, crew * ramp, 1.18, 0.068, 0.91)
    jets(
        S,
        t,
        sheen,
        HERD(sim, 1),
        color,
        crew,
        scale=tr(
            t,
            (145.74, 0.96),
            (146.59, 1.11),
            (147.64, 1.22),
            (149.85, 1.31),
            (152.72, 1.23),
            (154.42, 1.12),
            (155.65, 0.86),
        ),
    )
    for i, p in enumerate(cloud):
        a = ease(t, 144.12 + 0.014 * i, 144.75 + 0.028 * i)
        if i == iris.PEARL and t > 155.04:
            iris.draw(S, t, p, iris.R, np.stack([S.r, S.u, -S.d], axis=1))
        else:
            lenslet(S, t, p, iris.pearl_radius(i), i, GOLDEN[i], a)
