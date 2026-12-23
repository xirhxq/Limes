"""One 18-UAV flight. The scenario clock includes its three changes of
objective. The flock does not reset at the transition between fields."""

import numpy as np
from numpy import cos, pi, sin

from cine import camera, h, span, tr, turn
from craft import AMBER
from kinetics import COOL, MINT, ROYAL, beacon, cast, clouds, flux, path_tracks
from stage import (
    A,
    Flight,
    Ry,
    Rz,
    X,
    Y,
    Z,
    ang,
    arc,
    bell,
    ease,
    gate,
    glass,
    gm,
    mix,
    rad,
    rgb,
    rot,
    spectrum,
    unit,
    xyz,
)
from takeoff import CENTER, TILT, launch_camera

FLIGHT = Flight("grand_choreography")
FIRST = (CENTER, TILT, 3.30, 0.52, 1.15, COOL)
LEFT = (xyz(-2.95, -0.50, 3.3), Ry(32 * rad), 1.95, 0.48, 1.35, ROYAL)
RIGHT = (xyz(2.95, 0.50, 3.1), Ry(-32 * rad), 1.95, 0.48, -1.35, MINT)


def now(t):
    return tr(
        t,
        (32.44, 0),
        (34, 2.64),
        (35.97, 6.2),
        (37.42, 8.2),
        (38.92, 10.79),
        (40.51, 13.2),
        (41.82, 15),
        (44.3, 19.8),
        (45.51, 21.8),
        (47.24, 24.75),
        (48.62, 27.48),
        # Reach the final sample while the entire formation is still in frame.
        (49.13, 28),
        (49.65, 28),
    )


def target(ts):
    c = xyz(*(np.interp(ts, FLIGHT.t, q) for q in np.asarray(FLIGHT.d["target"]).T))
    return c, rot(A([0.3, 1.0, 0]), 20 * rad * sin(0.6 * ts)), 2.25, 0.48, 1.55, "247dc7"


def plan(S, t, sim):
    launch_camera(S, t)
    if t <= 32.86:
        return
    # Cross a plane normal to the single ring. Then come low so the two
    # opposing toroidal fields read as a pair of slanted calligraphic loops.
    p = target(sim)[0]
    lift = h(t, 32.86, 34.35)
    follow = h(t, 44.02, 46.5)
    o = tr(
        t,
        (32, 17),
        (33.37, 17.4),
        (34.8, 16.83),
        (35.81, 16.43),
        (37.62, 15.11),
        (39.08, 14.2),
        (40.34, 14.84),
        (41.4, 20.1),
        (42.48, 25.6),
        (43.67, 25.31),
        (44.4, 25.43),
        (45.56, 22.23),
        (46.64, 19.36),
        (48.25, 17.94),
        (49.22, 18.8),
        (49.94, 18.42),
    )
    az = tr(
        t,
        (32, -20),
        (34.46, -31),
        (36.3, -13),
        (37.84, 4),
        (39.98, 15),
        (41.68, 34),
        (43.4, 49.88),
        (45.4, 63.04),
        (46.63, 82),
        (48, 105),
        (49.37, 122),
        (50, 129),
    )
    el = tr(
        t,
        (32, 32),
        (34.7, 58),
        (35.82, 67),
        (36.6, 61),
        (37.85, 38),
        (39.61, 41),
        (40.4, 52),
        (41.61, 44),
        (42.93, 30.87),
        (44.24, 26.7),
        (45.89, 32.46),
        (46.88, 44),
        (48.47, 31),
        (49.26, 46),
        (50, 71),
    )
    bn = tr(
        t,
        (33, -4),
        (35.8, 0),
        (37.55, -3.8),
        (39.21, 2.75),
        (40.89, -2),
        (42.41, 6.67),
        (44.77, -5.8),
        (46.1, -3.6),
        (48.24, 5),
        (49.96, 0),
    )
    spin = camera(el, az, bn)
    spin = turn(spin, TILT @ Rz(-0.42), 0.75 * bell(t, 35.63, 1.15))
    origin = mix(CENTER, p, 0.69 * follow)
    # Make one of the aircraft the camera subject while the torus
    # releases it. The next wide shot catches the full volume opening.
    push = gate(t, 39.53, 40.88, 41.22, 42.92)
    focus = FLIGHT(sim)[5] + 0.081 * Z
    origin = mix(origin, focus, push)
    o = gm(o, tr(t, (39.61, 4.88), (40.76, 2.92), (41.11, 2.56), (42.66, 5.19)), push)
    spin = turn(
        spin,
        camera(
            tr(t, (39.72, 42), (40.9, 16), (42.41, 28)),
            tr(t, (39.63, 13), (40.21, 11), (41.22, -11.4), (42.66, 49)),
            tr(t, (39.54, 0), (40.5, -11.9), (41.07, -17), (42.7, 4)),
        ),
        push,
    )
    lens = mix(
        S.dist / S.width,
        tr(
            t,
            (32.74, 1.82),
            (35, 1.67),
            (39, 2.07),
            (42.4, 1.39),
            (45, 1.36),
            (47, 1.6),
            (49, 1.49),
            (50, 1.5),
        ),
        lift,
    )
    S.cam(
        mix(S.center, origin, lift),
        gm(S.width, o, lift),
        orient=turn(np.stack([S.r, S.u, -S.d], -1), spin, lift),
        lens=mix(lens, 1.49, push),
    )
    S.area = mix(S.area, 24.0, lift)
    S.grid = mix(S.grid, 1.0, lift)
    S.gain = mix(S.gain, 0.59 - 0.29 * gate(t, 41.12, 42.32, 44.65, 46.2), lift)
    S.top = mix(rgb(S.top), rgb("e7eaff"), gate(t, 39.51, 42.44, 45.48, 47.51))
    S.ink = 0.08 + 0.18 * lift
    S.aperture = push * 8.21 + tr(
        t,
        (32.86, 0),
        (34.5, 1.6),
        (36.2, 0),
        (38.32, 1.0),
        (41.75, 1.8),
        (43.68, 4.65),
        (45.53, 1.4),
        (47.5, 2.1),
        (49.94, 0),
    )


def dynamics(S, t, sim):
    end = ease(t, 49.82, 49.18)
    g = ease(t, 32.13, 33.33) * end
    w1 = ease(sim, 6.2, 8.2)
    w2 = ease(sim, 13.2, 15.0)
    w3 = ease(sim, 19.8, 21.8)
    a, b, c, d = 1 - w1, w1 * (1 - w2), w2 * (1 - w3), w3
    fields = [FIRST, LEFT, RIGHT, None, target(sim)]
    for w, m in zip([a, b, b, d], [FIRST, LEFT, RIGHT, fields[4]]):
        flux(
            S,
            *m,
            w * g,
            sim,
            glassline=0.88 * (1.0 - 0.976 * gate(t, 39.53, 40.53, 41.59, 42.74)),
            arrows=0.92,
        )
    obj = fields[4][0]
    axis = turn(fields[4][1], np.eye(3), h(t, 48.68, 50))
    beacon(S, obj, 0.245, axis, t, ease(sim, 19.79, 21.16))
    engraving(S, t, obj, axis, gate(t, 48.92, 50.0, 50.89, 51.47))
    scattering = 0.45 * gate(sim, 4.97, 6.1, 8.5, 9.46) + 0.78 * gate(sim, 12.69, 14.81, 20.2, 22.56)
    clouds(S, sim, [a, b, b, c, d], fields, scattering)
    pts = FLIGHT(sim)
    vel = FLIGHT(sim, 1)
    n = FLIGHT.n
    scale = tr(
        t,
        (32, 0.89),
        (33.28, 1.02),
        (35, 1.09),
        (37.27, 0.89),
        (40, 0.92),
        (41.02, 1.02),
        (41.7, 1.28),
        (43.7, 1.36),
        (45.6, 1.12),
        (49, 1.15),
    )
    x = np.arange(n)
    alpha = ease(t, 32.023 + 0.012 * x, 32.57 + 0.012 * x) * end
    base = spectrum([(0, COOL), (0.45, "505acc"), (0.78, "3076d4"), (1, MINT)], 0.5 + 0.5 * sin(x * 2.07))
    pairs = mix(rgb("4425ca"), rgb("087890"), ease(pts[:, 0, None], -0.65, 0.65))
    colors = mix(base, pairs, b)
    colors[[5, 12]] = rgb("ff6918")
    path_tracks(
        S,
        FLIGHT,
        sim,
        tr(
            t,
            (32, 1.54),
            (35.98, 3.7),
            (38.43, 2.2),
            (41.47, 2.2),
            (43.32, 3.68),
            (45.86, 2.73),
            (47.8, 1.6),
            (49.35, 2.18),
        ),
        colors,
        alpha,
        1.0,
        110,
        veil=0.21,
    )
    up = gate(t, 32.34, 33.3, 34.15, 35.46) * 0.51 + 0.88 * gate(sim, 13.7, 15.0, 19.7, 21.2)
    cast(S, pts, vel, colors, t, alpha, scale=scale, style=0.46, level=0.0, project=up, bright=0.42)
    panel(S, gate(t, 41.38, 42.85, 44.24, 45.69), t)


def compose(S, t):
    s = now(t)
    plan(S, t, s)
    if t > 48.68:
        r = h(t, 48.68, 50)
        seed = target(s)[0]
        # A magnified amber reference bead keeps its screen coordinates
        # through the end of the chase and the first trace of memory.
        look = turn(np.stack([S.r, S.u, -S.d], -1), camera(90, 164), r)
        S.cam(
            mix(S.center, seed, r), gm(S.width, 1.49, r), orient=look, lens=mix(S.dist / S.width, 1.91, r)
        )
        seed_light(S, t, r)
    dynamics(S, t, s)


def seed_light(S, t, q):
    S.light_turn = mix(S.light_turn, 3.7 + (t - 50) * 1.23, q)
    S.top = mix(rgb(S.top), rgb("eaf1ff"), q)
    S.base = mix(rgb(S.base), rgb("fff9f1"), q)
    S.gain *= 1.0 - q
    S.shadow *= 1.0 - q
    S.ink *= 1.0 - q
    S.disp = 0.0011 * q
    S.aperture = mix(S.aperture, 3.37, q)
    S.bloom = mix(S.bloom, 0.48, q)
    S.light = mix(S.light, unit(xyz(-0.46, 0.34, 1)), q)
    S.noise = mix(S.noise, 1.6, q)


def engraving(S, t, c, Q, r, release=0):
    if r < 0.0001:
        return
    # These twelve cells are carried into the next flight's initial ring.
    phi = ang(12) + 0.41 * (t - 50.0) * (1 - release)
    v = span(63)
    e = phi[:, None] + 0.43 * v
    rp = 0.397 + 0.006 * sin(17 * e + t)
    p = c + xyz(rp * cos(e), rp * sin(e), 0) @ Q.T
    S.strips(p, COOL, 1.72, 0.65 * r)
    for j, rr in enumerate([0.455, 0.523, 0.626]):
        S.ring(c, rr, COOL if j != 1 else AMBER, 1.12, 0.44 * r, Q, n=321)
    pts = arc(ang(144) + 0.41 * (t - 50.0)) @ Q.T
    wid = np.arange(144) % 12 == 0
    S.lineseg(
        c + 0.459 * pts,
        c + np.where(wid, 0.512, 0.477)[:, None] * pts,
        COOL,
        np.where(wid, 2.11, 0.92),
        r * 0.74,
    )
    jewels = c + arc(phi) @ Q.T * 0.506
    if release > 0:
        jewels = mix(jewels, c + 1.60 * arc(ang(12)) + Z * (0.2 * sin(3 * ang(12)))[:, None], release)
    for j, pt in enumerate(jewels):
        S.ball(
            pt,
            0.0212 * r * (1 + 2.37 * release),
            glass("507bff" if j % 3 else "27bfd0", 0.058, 1.48, 0.015, 0.18),
            24,
        )
        a = phi[j]
        S.ring(c, 0.523, COOL, 3.1, r * 0.88, Q, a=a + 0.109, b=a + 0.31, n=32)
        S.ring(c, 0.548, AMBER, 1.48, r * 0.97, Q, a=a + 0.32, b=a + 0.41, n=12)
    i = np.arange(96)[:, None]
    u = span(98)
    a = ang(96)[:, None] + 0.29 * t - 0.55 * u + sin(u * 3 + i) * 0.21
    rr = 0.52 + 0.52 * u
    p = c + xyz(rr * cos(a), rr * sin(a), 0.073 * sin(4.5 * u + i * 2)) @ Q.T
    S.strips(
        p,
        spectrum(
            [(0, "754bb0"), (0.48, "4aa6e2"), (0.8, "288fed"), (1, "ff9121")], 0.5 + 0.5 * cos(i * 3.7)
        ),
        0.94,
        r * (0.24 + 0.64 * (0.5 + 0.5 * sin(14 * u + 2 * i - 5 * t)) ** 5) * np.sin(pi * u) ** 0.75,
    )


def panel(S, alpha, t):
    if alpha < 0.0001:
        return
    for sig in [-1, 1]:
        for sign_y in [-1, 1]:
            d = xyz(6 * sig, 6 * sign_y, 0)
            for a, b in [(0.0, 0.48), (5.92, 6.4)]:
                p = d + Z * (0 if a == 0 else 6.4)
                S.lineseg(p, p - X * sig * 0.56, COOL, 1.46, 0.8 * alpha)
                S.lineseg(p, p - Y * sign_y * 0.56, COOL, 1.46, 0.8 * alpha)
                S.lineseg(d + Z * a, d + Z * b, COOL, 1.46, 0.8 * alpha)
                S.dot(p, MINT, 4.54, alpha)
            S.lineseg(d, d + Z * 6.4, COOL, 1.02, 0.33 * alpha)
            for z in [0, 6.4]:
                q = span(64)
                p = d + z * Z - sig * 12 * X * q[:, None]
                S.line(p, COOL, 0.86, 0.31 * alpha)
                p = d + z * Z - sign_y * 12 * Y * q[:, None]
                S.line(p, COOL, 0.86, 0.31 * alpha)
    a = (t * 0.56) % 1
    z = 6.4 * a
    S.line(
        xyz([-6, 6, 6, -6], [-6, -6, 6, 6], z),
        MINT,
        1.52,
        0.67 * alpha * gate(a, 0, 0.18, 0.75, 1.0),
        True,
    )
