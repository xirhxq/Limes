"""Print of the solver's recorded memory, then persistent patrol.
The data plane is a height-exaggerated, per-slice normalised XY max
projection. The actual flight stays in front of that plane."""

from functools import lru_cache

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

from cine import WHITE, attribute, h, span, tr, zoom
from craft import AMBER
from grand import engraving, seed_light
from kinetics import COOL, EMBER, beacon, cast, path_tracks
from letter import words
from passage import glass_box
from stage import (
    A,
    Flight,
    X,
    Y,
    Z,
    ang,
    arc,
    bell,
    ease,
    frost,
    gate,
    glass,
    mix,
    norm,
    rgb,
    sat,
    spectrum,
    tau,
    xyz,
)

SEARCH = Flight("ergodic_search")
PATROL = Flight("persistent_patrol")
ORIGIN = xyz(0, 0, 1.2)
SITES = A([q["c"] for q in PATROL.d["patrol_sites"]])
LEVELS = A(PATROL.d["site_glow"])


def search_second(t):
    return tr(t, (51.74, 0), (52.96, 3.65), (54.55, 8.79), (56.96, 16.16), (58.43, 20))


def patrol_second(t):
    return tr(t, (60.53, 0), (61.86, 3.82), (63.37, 10.28), (65.76, 19.66), (67.72, 28.54), (69.44, 36.0))


# C++ writes ix * ny + iy. Preserve that order, including the 0.25 m
# offset to the first cell centre, when interpolating the field snapshots.
@lru_cache(2)
def relief(f):
    d = f.d
    nx = d["nx"]
    ny = d["ny"]
    xs = np.linspace(-6.0 + 6.0 / nx, 6 - 6.0 / nx, nx)
    ys = np.linspace(-6.0 + 6.0 / ny, 6 - 6.0 / ny, ny)
    q = np.linspace(-6, 6, 135)

    def lift(z):
        return sat(RectBivariateSpline(xs, ys, A(z).reshape(nx, ny))(q, q))

    samples = np.stack([lift(z) for z in d["rb_xy"]]).astype(np.float32)
    interp = PchipInterpolator(d["slice_t"], samples, axis=0, extrapolate=False)
    return np.meshgrid(q, q, indexing="ij"), interp, lift(d["phi_xy"][0])


def sheet(S, t, s, p, show):
    if show < 0.001:
        return
    (x, y), f, ga = relief(SEARCH)
    (_, g, gb) = relief(PATROL)
    a = f(min(s, SEARCH.d["slice_t"][-1]))
    b = g(min(p, PATROL.d["slice_t"][-1]))
    # The passing fold is an editorial boundary between two different runs.
    # No physical track or accumulated memory is carried across the reset.
    vx = tr(t, (58, -12), (58.72, -6.5), (59.52, 0), (60.39, 7.02), (61.14, 12))
    u = vx - x + 0.34 * y
    change = ease(u, -1.3, 1.28)
    E = sat(mix(a, b, change))  # Zero at the edge can interpolate a few ulps below zero.
    density = mix(ga, gb, change)
    fold = bell(u, 0.0, 1.39)
    lift = gate(t, 56.07, 58.7, 59.98, 61.04)
    ripple = 0.019 * sin(x * 4.6 + y * 2.4 + t * 3.6)
    z = -0.302 + (0.435 + 1.69 * lift) * E**0.88 + 0.113 * density + 0.04 * ripple
    z += fold * (1.39 + 0.77 * cos(0.47 * y + 1.7 * t))
    # A traveling caustic follows the crest of each recorded footprint.
    lt = 0.77 + 0.23 * cos(5.4 * E + 3.4 * t - 0.24 * y)
    dye = spectrum(
        [
            (0, "f8faff"),
            (0.065, "edf3ff"),
            (0.16, "b2e5ff"),
            (0.30, "64c7eb"),
            (0.49, "527ee1"),
            (0.62, "463dcc"),
            (0.85, "5534bf"),
            (1.0, "7137c4"),
        ],
        E,
    )
    dye = mix(dye, rgb("ffd279"), (fold * 0.52)[..., None])
    dye = np.minimum(1.12, dye * (1 + E * 0.076 * lt + 0.072 * fold)[..., None])
    pos = xyz(x, y, z)
    radius = np.hypot(x, y)
    opacity = ease(radius, 0.68 + show * 9.74, show * 9.74 - 0.7) * show
    if t > 68.91:
        opacity = show * np.ones_like(x)
    # Thin, nearly opaque vellum so the glass architecture retains its cast.
    fade = opacity * (0.42 + 0.51 * ease(E, 0.034, 0.52))
    S.surface(pos, frost("ffffff", 1.0, 0.0, 1.0), attr=attribute(dye, fade))
    light = mix(rgb("7182cb"), rgb("efffff"), ease(E, 0.10, 0.59)[..., None])
    k = opacity * (0.19 + 0.51 * ease(E, 0.08, 0.84) + 0.18 * fold)
    S.strips(pos, light, 0.87, k, bias=0.012)
    S.strips(pos.transpose(1, 0, 2), light.transpose(1, 0, 2), 0.78, 0.49 * k.T, bias=0.012)
    # Engraved, copper contours distinguish the requested visitation pattern
    # from the blue footprint of where the aircraft have actually been.
    c = (0.5 + 0.5 * cos(density * tau * 7.0)) ** 9
    glow = ease(density, 0.14, 0.39) * (0.27 + 0.68 * c)
    S.strips(pos, EMBER, 0.94, glow * opacity * 0.67, bias=0.025)
    S.strips(pos[::4], rgb(WHITE), 1.47, k[::4] * lt[::4])
    S.dot(pos[::7, ::7].reshape(-1, 3), COOL, 2.5, (opacity[::7, ::7] * 0.27).ravel())
    for j in (0, -1):
        S.line(pos[j], COOL, 1.44, opacity[j] * 0.67)
        S.line(pos[:, j], COOL, 1.44, opacity[:, j] * 0.67)
    if 57.86 < t < 61.14:
        # Hot, polished edge of the travelling fold.
        S.strips(pos.transpose(1, 0, 2), rgb("ff851c"), 1.27, opacity.T * bell(u.T, 0, 0.148))
        S.strips(pos[::3], "ffb753", 0.89, opacity[::3] * bell(u[::3], -0.79, 0.56))
    # Printed aperture before the first square fully comes into view.
    if t < 52.65:
        n = ang(227)
        v = sat(show)
        w = gate(v, 0.0, 0.24, 0.62, 0.993)
        for i, sz in enumerate([0.82, 0.91, 1.0]):
            d = arc(n)
            d = d / (np.max(abs(d[:, :2]), axis=1)[:, None] ** v)
            S.line(
                d * sz * 6 * v + 0.18 * Z,
                COOL if i % 2 == 0 else AMBER,
                0.82 + i * 0.47,
                w * 0.61,
                loop=True,
            )


def column(S, c, r, h, col, alpha, t):
    if alpha < 0.002:
        return
    z = 0.5 * h
    S.bevel(c + Z * z, Z, r, h, glass(col, 3.15, 1.0 + 0.418 * alpha, 0.023, 0.63), 96, 0.069)
    for j, v in enumerate([0.026, 0.086, 0.898, 0.987]):
        S.ring(c + Z * v * h, r * 1.005, col, 1.57 if j == 3 else 0.88, alpha * 0.69, n=131)
    q = ang(56)
    S.lineseg(c + r * arc(q), c + Z * h + r * arc(q), COOL, 0.76, 0.15 * alpha)
    S.ring(c + Z * h, r * 0.877, COOL, 1.26, alpha * 0.71, n=127)
    for j in (0, 1):
        a = 0.72 * t + j * pi
        S.ring(c + Z * h, r * 0.954, AMBER, 3.1, alpha, n=47, a=a, b=a + 0.65)


def structure(S, t):
    # The two rods become the ends of a single glass wall once the first
    # flight has finished. No obstacle deforms during either simulation.
    start = h(t, 51.22, 52.25)
    merge = h(t, 58.62, 60.49)
    if start > 0.004 and merge < 0.998:
        for j, (sg, o) in enumerate(zip([-1.0, 1.0], SEARCH.d["obstacles"])):
            v = mix(xyz(o["cx"], o["cy"], 0.0), sg * 2.10 * Y, merge)
            r = (0.85 - 0.457 * merge) * start * (1.0 - ease(merge, 0.65, 1.0))
            he = mix(6.4, 4.2, merge) * start
            if r > 0.004:
                column(S, v, r, he, ["7672f9", "41bfeb"][j], start, t)
    if merge > 0.045:
        k = ease(merge, 0.045, 0.88)
        exit = ease(t, 70.0, 69.27)
        close = 1.0 - exit
        if exit > 0.001:
            thickness = 0.4 * exit
            half_length = 2.5 * k
            height = 4.2 * k * (1.0 - 0.68 * close)
            glass_box(
                S,
                [-thickness, -half_length, 0],
                [thickness, half_length, height],
                0.12,
                "8f8aff",
                k * exit,
            )
            for z in [0.093, 0.925, 0.987]:
                a = xyz([-0.404, 0.404, 0.404, -0.404], [-2.51, -2.51, 2.51, 2.51], z * height)
                S.line(a, COOL, 1.11, exit * k * 0.68, True)
            for sg in (-1.0, 1.0):
                S.line(
                    xyz(np.zeros(29), np.linspace(-half_length, half_length, 29), height + 0.007),
                    COOL,
                    1.07,
                    0.61 * k * exit,
                )
                y = np.linspace(-half_length, half_length, 27)
                S.lineseg(
                    xyz(sg * thickness, y, height),
                    xyz(sg * thickness, y, height - 0.07),
                    COOL,
                    1.16,
                    k * exit * 0.83,
                )


def points(S, t, p):
    show = gate(t, 59.46, 60.79, 69.28, 69.98)
    if show <= 0.001:
        return
    v = np.sqrt(np.clip([np.interp(p, PATROL.t, q) for q in LEVELS.T], 0, 1))
    for j, (c, u) in enumerate(zip(SITES, v)):
        q = PATROL.d["patrol_sites"][j]
        r = q["r"]
        tone = mix(rgb("ff851b"), rgb("04bdb0"), ease(u, 0.15, 0.62))
        # The disc fills when the recorded site memory rises. Its outer
        # radius is the prescribed patrol radius, not an inferred detection.
        for k, rad in enumerate([0.76, 0.99, 1.08]):
            S.ring(c, r * rad, tone, (1.32, 2.74, 1.04)[k], show * (0.81, 0.94, 0.61)[k])
        a = ang(66) + 0.16 * t
        v = arc(a)
        S.lineseg(c + r * v, c + r * 1.11 * v, tone, 0.94, show * 0.66)
        beacon(S, c, 0.143 + 0.141 * u, np.eye(3), t, show, tone)
        f = span(92)
        S.line(c + 1.14 * r * arc(f * tau * u + pi / 2), tone, 4.05, 0.97 * show)
        q = (t * 0.96 + j * 0.36) % 1
        for sg in (1.0, -1.0):
            z = c[2] * span(45)
            S.strips(
                xyz(c[0] + sg * (r * 0.81), c[1], z)[None],
                tone,
                0.85,
                show * 0.59 * (0.5 + 0.5 * sin(z * 14.1)),
            )
        S.ring(c[0] * X + c[1] * Y + 0.23 * Z, r * 0.9, tone, 1.63, show * 0.79)
        S.ring(c, r * (1.0 + 0.59 * q), tone, 1.72, show * (1.0 - q) * u * ease(q, 0, 0.16))


def lens(S, t):
    sweep = h(t, 50.04, 52.46)
    w = zoom(
        t,
        (50.0, 1.49),
        (50.36, 1.74),
        (51.12, 6.46),
        (51.95, 20.8),
        (52.68, 31.53),
        (54.2, 30.21),
        (55.43, 29.34),
        (57.21, 27.88),
        (58.1, 25.42),
        (59, 20.24),
        (59.72, 16.31),
        (60.14, 18.82),
        (61, 25.12),
        (62.64, 30.27),
        (64.64, 28.43),
        (66.1, 25.77),
        (68.22, 27.81),
        (69.38, 27.3),
        (70, 23.1),
    )
    el = tr(
        t,
        (50, 90),
        (51.18, 84),
        (52.6, 67),
        (54.21, 47.1),
        (56.6, 62.3),
        (58.1, 55),
        (59.42, 21),
        (60.89, 42.4),
        (62.71, 62),
        (65.69, 51.42),
        (67.45, 65.5),
        (68.73, 69.8),
        (70, 90),
    )
    az = tr(
        t,
        (50, 164),
        (51.16, 186),
        (52.59, 211),
        (54.21, 221),
        (56.74, 196),
        (58.26, 172),
        (59.54, 116),
        (60.92, 78),
        (62.7, 48),
        (64.23, 21),
        (66.92, 6),
        (69.02, -12),
        (70, 0),
    )
    roll = tr(
        t,
        (50, 0),
        (51.47, -6.7),
        (53.49, -1.7),
        (56.88, 3.4),
        (58.52, 0),
        (59.32, -13.7),
        (60.81, 7.9),
        (62.21, 1.1),
        (65.76, -2.1),
        (68.09, 0),
        (70, 0),
    )
    center = Z * tr(
        t,
        (50.0, 1.2),
        (51.37, 1.31),
        (52.33, 2.11),
        (54.29, 2.48),
        (57.54, 2.6),
        (59.34, 1.59),
        (61.03, 2.26),
        (63.22, 2.16),
        (66.67, 2.49),
        (68.94, 2.3),
        (70, 2.8),
    )
    slide = -0.126 * gate(t, 51.41, 52.72, 54.96, 56.86) + 0.146 * gate(t, 62.42, 63.68, 65.3, 67.46)
    lens = tr(
        t,
        (50.0, 1.91),
        (51.93, 1.46),
        (54.96, 1.68),
        (57.55, 1.77),
        (59.56, 1.38),
        (62.7, 1.65),
        (66.13, 1.87),
        (70, 1.57),
    )
    S.cam(
        center,
        w,
        el,
        az,
        bank=roll,
        lens=lens,
        offset=(
            slide,
            tr(
                t,
                (50.44, 0),
                (51.81, -0.031),
                (53.36, -0.009),
                (55.1, -0.022),
                (57.81, -0.048),
                (58.71, -0.034),
                (60.53, 0.0),
                (62.25, -0.055),
                (63.59, -0.024),
                (65.47, 0.004),
                (68.02, -0.036),
                (69.41, -0.029),
                (70, 0),
            ),
        ),
    )
    S.shadow = 0.58
    S.area = 19.54
    S.soft = 1.05
    S.level = -0.325
    S.gain = 0.54
    S.ink = 0.098
    S.aperture = 0.94 + 4.86 * gate(t, 58.33, 59.28, 59.82, 60.71)
    S.light_turn = 3.70 + (t - 50) * 0.515
    S.grid = 0.99
    S.top = "eeefff"
    S.base = "fffefa"
    S.noise = 1.68
    S.bloom = 0.251
    if sweep < 0.99999:
        seed_light(S, t, 1.0 - sweep)


def compose(S, t):
    lens(S, t)
    s = search_second(t)
    p = patrol_second(t)
    if t < 51.73:
        release = h(t, 50.14, 51.53)
        beacon(S, ORIGIN, 0.245, np.eye(3), t, ease(t, 51.64, 50.48))
        engraving(S, t, ORIGIN, np.eye(3), ease(t, 51.63, 50.86), release)
    show = gate(t, 50.73, 52.39, 69, 70.0)
    sheet(S, t, s, p, show)
    structure(S, t)
    points(S, t, p)
    if t < 59.37:
        a = gate(t, 51.06, 51.71, 58.31, 59.34)
        c = spectrum(
            [(0, "213dc4"), (0.41, "3646df"), (0.85, "6657cc"), (1, "009d9f")],
            0.5 + 0.5 * sin(ang(12) * 3.85),
        )
        c[[3, 9]] = rgb("ff6d10")
        if a > 0.001:
            pts = SEARCH(s)
            path_tracks(
                S,
                SEARCH,
                s,
                20.0,
                c,
                a,
                0.91,
                252,
                veil=0.12,
                filaments=1,
                ages=lambda q: 0.38 + 0.62 * exp(-(s - q) * 0.74),
            )
            z = mix(ORIGIN + arc(ang(12)) * 0.506, pts, h(t, 50.14, 51.53))
            cast(
                S,
                z,
                SEARCH(s, 1),
                c,
                t,
                a,
                scale=tr(t, (51, 0.66), (51.86, 1.1), (52.67, 1.52), (58.0, 1.44)),
                level=0.0,
                project=0.42 * a,
            )
    if t > 68.28:
        trace(S, t)
    if t > 59.86:
        a = gate(t, 59.88, 60.66, 69.32, 70.0)
        dye = spectrum([(0, COOL), (0.6, "4d41db"), (1, "2588c3")], 0.5 + 0.5 * sin(ang(5) * 1.91))
        path_tracks(S, PATROL, p, 20.0, dye, a, 1.29, 201, veil=0.29, ages=lambda q: exp(-0.25 * (p - q)))
        cast(S, PATROL(p), PATROL(p, 1), dye, t, a, scale=1.73, level=0.0, project=0.5 * a)


def titles(im, t):
    words(im, t, ("Remember.",), 1816, 261, 99, 52.58, 55.63, align=1.0)
    words(im, t, ("Revisit.",), 103, 316, 103, 63.22, 66.04)


def trace(S, t):
    # A 24x24 bed of registration marks survives the page turn. The same
    # spacing is used by the occupancy model in the next shot.
    show = gate(t, 68.28, 69.96, 70.39, 73.39)
    if show < 0.0001:
        return
    x, y = np.meshgrid(np.linspace(-5.75, 5.75, 24), np.linspace(-5.75, 5.75, 24))
    coords = xyz(x, y, 0.014)
    q = h(t, 68.54, 70.64)
    r = mix(xyz(3.5, 2.2), xyz(-4.1, -2.7), q)
    a = norm(coords - r)
    roll = (0.5 + 0.5 * cos(2.29 * a - 6.0 * t)) ** 7
    color = spectrum([(0, "7878d5"), (0.32, "308de0"), (0.57, "05aabb"), (1, "ff7214")], roll)
    S.dot(
        coords.reshape(-1, 3),
        color.reshape(-1, 3),
        (1.96 + 4.55 * roll.flatten()) * show,
        show * (0.45 + 0.52 * roll.ravel()),
    )
    sub = gate(t, 69.04, 69.83, 70.27, 70.85)
    for j in range(8):
        u = (0.31 * t + j / 8.0) % 1
        d = 0.49 + 6.26 * u
        a = gate(u, 0.0, 0.19, 0.73, 1.0)
        S.ring(
            r + Z * 0.093,
            d,
            "ff8821" if j % 3 == 0 else "4469de",
            1.57 if j % 3 == 0 else 1.0,
            sub * a * (0.63 if j % 3 == 0 else 0.43),
            n=185,
        )
    for j in range(2):
        p = coords.reshape(-1, 3)[j::2]
        S.lineseg(p - X * 0.094, p + X * 0.094, "3b54c5", 0.88, sub * 0.47)
        S.lineseg(p - Y * 0.094, p + Y * 0.094, "3b54c5", 0.88, sub * 0.47)
    for sg in (-1, 1):
        for sign in (-1, 1):
            p = xyz(sg * 6, sign * 6)
            for k, n in [(X, sg), (Y, sign)]:
                S.lineseg(p, p - n * k * 0.51, COOL, 1.68, show * 0.87)
