"""The map is drawn by the vehicles. The two grids only connect after the
measured flight has ended. The lintel folds up out of the last short wall."""

from functools import lru_cache

import numpy as np
from numpy import cos, pi, sin

import passage
from cine import WHITE, h, many, span, tr, turn, zoom
from kinetics import EMBER, MINT, cast, path_tracks
from letter import words
from memory import trace
from stage import (
    A,
    Flight,
    Rx,
    Ry,
    Rz,
    Stage,
    ang,
    arc,
    ease,
    gate,
    glass,
    mix,
    norm,
    rad,
    rgb,
    spectrum,
    tau,
    unit,
    xyz,
)

MAZE = Flight("unknown_maze")
CELLS = A(MAZE.d["voxels"])
VOX = A(MAZE.d["vox_size"])
TARGET = A(MAZE.d["goal_center"])
SHELL = MAZE.d["goal_ring_r"]


def clock(t):
    return tr(
        t,
        (70.91, 0.0),
        (71.46, 0.19),
        (72.57, 1.25),
        (73.62, 2.45),
        (75.47, 4.34),
        (76.85, 5.92),
        (77.87, 7.03),
        (78.79, 7.97),
        (80.12, 9.6),
        (81.42, 12.63),
        (82.36, 16.59),
        (83.25, 19.37),
    )


@lru_cache(1)
def facets():
    # Shared 3D filleted microprism. Face winding is outward on all sides.
    p = []
    n = []
    tri = []
    c = 0.805
    d = np.array([-1.0, -c, c, 1.0])
    a, b = np.meshgrid(d, d, indexing="ij")
    u, v = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    k = (u * 4 + v).ravel()
    quads = k[:, None] + np.array([[0, 4, 5, 1]])
    f = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    for j in range(3):
        for sign in (1.0, -1.0):
            face = np.roll(xyz(sign, a, b), j, axis=-1).reshape(-1, 3)
            m = np.clip(face, -c, c)
            normal = unit(face - m)
            tri.append((f if sign > 0 else f[:, ::-1]) + 16 * len(p))
            p.append(m + normal * (1.0 - c))
            n.append(normal)
    return np.concatenate(p), np.concatenate(n), np.concatenate(tri).astype(np.uint32)


def prisms(S, loc, r, through):
    template, n, faces = facets()
    ids = np.arange(len(loc), dtype=np.uint32)
    tri = (faces + len(template) * ids[:, None, None]).reshape(-1, 3)
    p = loc[:, None, :] + r[:, None, :] * template
    # Absorption coefficients vary per cell. A corner remains legible
    # while its neighbours are highlighted by a returning echo.
    S.mesh(
        p, n, tri, glass("999999", 0.82, 1.156, 0.016, 0.46), attr=(-np.log(through) / 0.511)[:, None, :]
    )


@lru_cache(1)
def pattern():
    v = CELLS[:, :3].copy()
    a = CELLS[:, 3].copy()
    x, y, z = v.T
    mark = np.where(x < 0, 0, np.where(y > -1.8, 1, 2))
    dest = np.zeros_like(v)
    scale = np.zeros_like(v)
    for j in range(3):
        m = mark == j
        b = passage.DOOR.d["obstacles"][j]
        lo = A(b["lo"])
        hi = A(b["hi"])
        size = np.ptp(v[m], 0) + VOX
        uvw = (v[m] - v[m].min(0) + 0.5 * VOX) / size
        dest[m] = lo + uvw * (hi - lo)
        scale[m] = (hi - lo) * VOX / size
    # Pair each hit with a nearby recorded centre to illustrate the scan.
    p = MAZE(a)
    dist = norm(v[:, None] - p)
    parent = p[np.arange(len(a)), dist.argmin(-1)]
    return v, a, mark, dest, scale, parent, dist.min(-1)


def crystal(S, t):
    v, a, k, dest, scale, source, distance = pattern()
    sim = clock(t)
    # The clock holds at zero for the first pulse, when 218 cells are discovered.
    hot = np.where(a == 0, (t - 70.38 - 0.16 * distance), sim - a)
    hot = np.where((a > 0) & (sim < a), -1.0, hot)
    strength = ease(hot, 0, 0.142)
    fuse = h(t, 82.97, 84.77)
    roll = (0.22 * v[:, 2] + 0.14 * v[:, 1]) * 0.34
    seal = h(t, 84.54 + roll, 85.81 + roll)
    weight = strength * (1.0 - seal)
    mask = weight > 0.034
    if not mask.any():
        return
    # Dismantle into points only between simulations. The final positions
    # share the exact bounds of the three solid obstacle pieces.
    u = gate(t, 82.96, 83.69, 83.81, 84.78)
    p = mix(v, dest, fuse)
    off = xyz(
        0.28 * sin(1.74 * v[:, 2] + v[:, 1]),
        0.33 * sin(1.27 * v[:, 0] + 0.88 * v[:, 2]),
        0.14 * cos(3.0 * v[:, 1]),
    )
    p = p + u * off
    r = mix(VOX, scale, fuse) * (0.473 - 0.24 * u) * weight[:, None]
    amber = ease(hot, 0.59, 0.065) * strength
    sparkle = 0.5 + 0.5 * sin(1.61 * v[:, 1] + 2.27 * v[:, 2] - t * 3.3 + v[:, 0])
    ice = spectrum(
        [(0.0, "68bdff"), (0.29, "97dcff"), (0.82, "b8d7ff"), (1.0, "9aa9ff")], (v[:, 2] - 0.24) / 6.0
    )
    fluor = spectrum([(0.0, "7562f2"), (0.58, "b993ff"), (1.0, "bcd2ff")], (v[:, 2] - 0.24) / 6.0)
    teal = rgb("44f6db")
    color = np.where((k == 1)[:, None], fluor, np.where((k == 2)[:, None], teal, ice))
    color = mix(color, rgb("fdfeff"), (0.139 + 0.227 * sparkle)[:, None])
    color = mix(color, rgb("ffbf55"), amber[:, None])
    color = mix(color, rgb("ffffff"), seal[:, None])
    prisms(S, p[mask], r[mask], color[mask])
    # Fine draughtsman's edge on the side of each block facing the lens.
    for j in (0, 1, 2):
        corner = -np.sign(S.d) * 0.77
        c = p + corner * r
        dx = np.eye(3)[j]
        S.lineseg(
            c[mask], (c - 2 * r * corner * dx)[mask], "ffffff", 1.09, weight[mask] * 0.56, bias=0.091
        )
    if t > 78.91:
        return
    m = (hot >= 0) & (hot < 0.29) & (np.arange(len(hot)) % 2 == 0)
    if not np.any(m):
        return
    start = source[m]
    finish = v[m]
    k = hot[m]
    a = gate(k, 0.0, 0.04, 0.09, 0.29)
    S.lineseg(start, finish, EMBER, 0.89, a * 0.53, alpha2=a * 0.89)
    S.dot(finish, EMBER, 6.6, a * 0.85)
    S.dot(finish, "fffae8", 3.6, a)
    S.dot(mix(start, finish, ease(k, 0.005, 0.139)[:, None]), EMBER, 4.4, a)


def ambition(S, t):
    # Isotropic thin shell, not a planar ring. Its meridians pull flat
    # into the tilted torus of the next, independent flight.
    awake = ease(t, 72.84, 73.76)
    if awake < 0.002:
        return
    f = h(t, 82.47, 84.86)
    c = mix(TARGET, passage.G, f)
    Q = Ry(55 * rad * f)
    r = mix(SHELL, passage.GOAL_R, f)
    a = awake * ease(t, 84.96, 83.37) * (1.0 - 1.0 * gate(t, 77.42, 78.46, 79.78, 81.62))
    if a > 0.0001:
        q = ang(112)[None, :]
        u = np.linspace(-1.49, 1.49, 21)[:, None]
        z = r * sin(u)
        p = xyz(r * cos(u) * cos(q), r * cos(u) * sin(q), z)
        p[..., 2] *= 1.0 - h(t, 82.47, 84.47)
        p = p @ (Q @ Rz(0.35 * t)).T + c
        S.strips(p, EMBER, 1.19, 0.38 * a, True)
        S.strips(p[:, ::6].transpose(1, 0, 2), EMBER, 0.91, 0.64 * a)
        for j in range(4):
            R = Q @ Rz(0.856 * t + 0.25 * pi * j) @ Rx(0.5 * pi * (1.0 - f))
            S.ring(c, r, "ff7302", 1.08, a * 0.71, R)
            w = 0.91 * t + tau * 0.25 * j
            S.line(c + r * arc(np.linspace(w - 0.84, w, 44)) @ R.T, EMBER, 2.45, a * span(44))
        S.ring(c, r, EMBER, 2.21, a, Q)
        S.dot(c, EMBER, 9.81, a)
        S.dot(c, WHITE, 4.39, a)
    if t > 83.05:
        passage.delivery(S, t - 66, c, Q, r, h(t, 83.05, 84.69))


def hinge(S, t, wall_layer=True):
    if t < 86.56:
        crystal(S, t)
    if wall_layer and t > 84.35:
        passage.wall(S, 20.75, h(t, 84.82, 86.4))
    ambition(S, t)


def scout(S, t, pts):
    show = gate(t, 70.26, 70.78, 76.21, 77.65)
    if show < 0.0001:
        return
    for j, idx in enumerate([8, 11, 2]):
        c = pts[idx]
        for i in range(3):
            u = ((t - 70.25) * 0.683 + 0.073 * j + i / 3) % 1
            r = u * 3.0
            a = show * gate(u, 0.04, 0.25, 0.62, 1.0) * (1.0 if j == 1 else 0.54)
            S.ring(c, r, "138ddd", 1.28, a * 0.58)
            if not i:
                S.ring(c, r, "3f81dd", 0.86, a * 0.36, Ry(pi / 2))
        w = 0.13 * t + 1.05 * j
        b = arc(np.linspace(w - 0.61, w + 1.14, 73))
        S.line(c + 3 * b, MINT, 1.4, show * 0.49)
        z = arc(np.linspace(w + 0.95, w + 1.14, 12))
        S.line(c + 3 * z, MINT, 2.24, show * 0.81)
        S.ring(c, 3.0, "1abaaa", 1.1, show * 0.24)


def gaze(S, t):
    q = h(t, 82.94, 86.7)
    el = tr(
        t,
        (70, 90),
        (71.08, 55),
        (72.29, 28),
        (73.41, 47),
        (74.91, 76),
        (76.02, 86),
        (77.23, 69),
        (78.29, 22),
        (78.91, 14),
        (79.58, 18),
        (80.43, 27),
        (81.44, 50),
        (82.65, 68),
        (84.45, 54),
        (86.7, 57),
    )
    az = tr(
        t,
        (70, 0),
        (71.16, -24),
        (72.82, -39),
        (74.44, -23),
        (75.96, 1),
        (76.95, 12),
        (78.43, 6),
        (79.26, -21),
        (80.7, -29),
        (82.69, 7.4),
        (84.63, 17),
        (86.7, -1),
    )
    bank = tr(
        t,
        (70, 0),
        (71.62, -5),
        (72.81, 0),
        (74.81, 3),
        (76.87, 0),
        (78.87, -5.6),
        (80.42, 0),
        (82, 3.3),
        (83.72, 0),
        (86.7, 0),
    )
    w = zoom(
        t,
        (70, 23.1),
        (70.71, 17.81),
        (71.67, 14.51),
        (72.52, 15.67),
        (73.85, 25.51),
        (74.97, 27.43),
        (76.27, 25.95),
        (77.13, 23.08),
        (78.04, 10.15),
        (78.77, 5.31),
        (79.24, 5.68),
        (79.71, 7.23),
        (80.26, 12.29),
        (81.4, 23.46),
        (82.25, 27.41),
        (83.55, 28.24),
        (84.9, 25.64),
        (86.76, 19.24),
    )
    center = many(
        t,
        (70, 0, 0, 2.8),
        (70.64, -3.1, -2.6, 1.67),
        (71.78, -3.56, -2.46, 1.91),
        (72.49, -3.24, -1.69, 2.68),
        (73.7, -1.44, -0.28, 3.17),
        (75.0, -0.18, 0.39, 3.4),
        (76.47, 0, 0, 3.44),
        (77.51, 0.63, -1.66, 3.34),
        (78.59, 1.51, -4.88, 3.48),
        (79.04, 1.92, -5.02, 3.56),
        (79.7, 2.45, -4.71, 3.63),
        (80.47, 2.91, -2.09, 3.66),
        (81.48, 1.76, 0.24, 3.3),
        (82.8, 0, 0, 3.17),
        (84.72, 0, 0, 2.87),
        (86.71, 0, 0, 2.14),
    )
    lens = tr(
        t,
        (70, 1.57),
        (71.88, 1.29),
        (74.97, 1.54),
        (76.0, 1.91),
        (78.0, 1.46),
        (79.72, 1.28),
        (82.39, 1.87),
        (86.81, 1.59),
    )
    slide = tr(
        t,
        (70, 0),
        (71.43, -0.1),
        (72.82, -0.104),
        (74.57, 0.0),
        (80, 0.0),
        (82.19, 0),
        (83.34, 0),
        (85.72, 0.132),
        (86.7, 0.141),
    )
    sy = tr(
        t,
        (70, 0.0),
        (71.56, 0.002),
        (72.53, 0.003),
        (73.89, -0.006),
        (74.85, 0.008),
        (76.81, 0),
        (78.65, -0.012),
        (79.62, -0.014),
        (80.68, 0.018),
        (82.38, 0.001),
        (84.26, 0.025),
        (86.7, 0.032),
    )
    S.cam(center, w, el, az, bank=bank, lens=lens, offset=(slide, sy))
    S.gain = mix(0.54, 0.57, q)
    S.grid = mix(0.99, 1.0, q)
    S.top = mix(rgb("eeefff"), rgb("f1f6ff"), q)
    S.base = mix(rgb("fffefa"), rgb("fffffc"), q)
    S.level = -0.325 * (1.0 - q)
    S.shadow = mix(0.58, 0.78, q)
    S.soft = mix(1.05, 1.0, q)
    S.area = mix(19.54, 16.0, q)
    S.ink = mix(0.098, 0.0, q)
    S.aperture = (
        0.94 + 2.86 * gate(t, 70.46, 71.36, 72.78, 73.74) + 13.71 * gate(t, 77.35, 78.67, 79.62, 80.68)
    ) * (1.0 - q)
    S.noise = mix(1.68, 2.4, q)
    S.bloom = mix(0.251, 0.3, q)
    S.light = unit(mix(A([-0.46, 0.56, 1]), A([-0.52, 0.48, 1.0]), q))
    S.light_turn = mix(3.7 + (t - 50) * 0.515, 0.4 * (t - 66) + 0.16 + 2.0 * tau, q)
    S.farblur = 0.095 * q
    if q > 0.00001:
        from fold import fieldcam

        r0 = S.center
        w0 = S.width
        v0 = np.column_stack([S.r, S.u, -S.d])
        next_cam = Stage(t)
        fieldcam(next_cam, t - 66)
        v1 = np.column_stack([next_cam.r, next_cam.u, -next_cam.d])
        S.cam(
            mix(r0, next_cam.center, q),
            mix(w0, next_cam.width, q),
            orient=turn(v0, v1, q),
            lens=mix(lens, next_cam.dist / next_cam.width, q),
        )


def compose(S, t):
    gaze(S, t)
    if t < 73.45:
        trace(S, t)
    sim = clock(t)
    hinge(S, t)
    idx = np.arange(MAZE.n)
    phase = gate(t, 70.0 + 0.026 * idx, 70.59 + 0.026 * idx, 82.37 + 0.035 * idx, 83.51 + 0.035 * idx)
    if phase.max() > 0.0001:
        p = MAZE(sim)
        v = MAZE(sim, 1)
        dyes = spectrum(
            [(0.0, "3736ce"), (0.52, "1834b8"), (1.0, "009d9b")], 0.5 + 0.5 * cos(ang(12) * 3)
        )
        dyes[[3, 11]] = rgb("ff6500")
        scout(S, t, p)
        path_tracks(S, MAZE, sim, 2.78, dyes, phase, 0.99, 117, rib=0.034, veil=0.227)
        cast(
            S,
            p,
            v,
            dyes,
            t,
            phase,
            scale=tr(
                t,
                (70, 1.07),
                (71.8, 1.04),
                (74.63, 1.52),
                (76.91, 1.48),
                (78.46, 0.957),
                (79.65, 1.079),
                (82.29, 1.41),
            ),
            level=0.0,
            project=0.34 * ease(t, 78.29, 76.72),
        )
    if t > 83.26:
        passage.pass_rig_preview(S, t - 66)


def titles(im, t):
    words(im, t, ("No map.",), 1812, 260, 96, 70.89, 73.42, align=1.0)
