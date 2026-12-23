"""Population change. Keep identities and the actual activation samples, including
the held positions during a dropout. No path is drawn across an inactive interval."""

import numpy as np
from numpy import cos, pi, sin
from PIL import Image

from bridge import rendezvous
from cine import WHITE, camera, h, span, tr, turn, zoom
from engrave import C0, PLANE
from kinetics import COOL, EMBER, MINT, cast, flux, path_tracks
from letter import letter
from stage import (
    A,
    Flight,
    Rz,
    Z,
    ang,
    arc,
    ease,
    gate,
    mix,
    rad,
    rgb,
    rot,
    spectrum,
    xyz,
)

WING = Flight("dropout_join")
ACTIVE = A(WING.d["active"], bool)
RETIRED, NEW = np.nonzero(np.any(np.diff(ACTIVE, axis=0), axis=1))[0] + 1
OUT = WING.t[RETIRED]
IN = WING.t[NEW]
LOST = np.nonzero(ACTIVE[0] & ~ACTIVE[RETIRED])[0]
KEPT = np.nonzero(ACTIVE[RETIRED])[0]
FRESH = np.nonzero(ACTIVE[NEW] & ~ACTIVE[RETIRED])[0]
NORMAL = rot(A([1, 0.25, 0]), 22 * rad)
T_A = 101.0
T_B = 103.73333333333333


def step(t):
    return tr(
        t,
        (98.52, 0),
        (99.05, 0.44),
        (100.14, 3.76),
        (100.83, 5.44),
        (T_A, OUT),
        (101.24, 5.66),
        (102.48, 9.04),
        (103.54, 10.93),
        (T_B, IN),
        (104.07, 11.2),
        (104.69, 12.77),
        (105.61, 15.83),
        (106.71, 18),
    )


def arcshot(S, t):
    turn1 = h(t, 98.0, 100.21)
    turn2 = h(t, 106.0, 108.0)
    el = tr(
        t,
        (98, 90),
        (99.52, 71),
        (100.92, 55),
        (102.66, 50),
        (103.9, 30),
        (104.43, 28),
        (105.84, 56),
        (106.84, 72),
        (108, 90),
    )
    az = tr(
        t,
        (98, 0),
        (99.51, -4),
        (100.76, 5),
        (102.17, 22),
        (103.57, 54),
        (104.78, 85),
        (106.09, 106),
        (107.44, 111),
        (108, 111),
    )
    R = turn(camera(el, az), PLANE, turn2)
    r0 = 3.2 * 8.39 / 1.85
    w = zoom(
        t,
        (98, r0),
        (98.7, 16.15),
        (99.6, 15.72),
        (100.93, 16.84),
        (101.78, 17.36),
        (102.74, 15.73),
        (103.91, 14.1),
        (104.59, 13.58),
        (105.62, 15.45),
        (106.42, 17.06),
        (107.45, 18.51),
        (108, 4.1 * 8.39 / 1.85),
    )
    slide = 0.113 * gate(t, 98.31, 99.68, 105.93, 107.61)
    dy = tr(
        t,
        (98, 0),
        (99.41, 0.007),
        (100.83, 0.014),
        (102, 0.002),
        (103.29, 0.023),
        (103.93, -0.017),
        (104.87, -0.018),
        (105.51, 0.021),
        (106.42, 0.016),
        (107.73, 0),
    )
    lens = tr(
        t,
        (98, 1.54),
        (100, 1.96),
        (101.81, 1.75),
        (103.45, 1.73),
        (104.75, 1.52),
        (106.2, 1.95),
        (108, 1.75),
    )
    S.cam(C0, w, orient=R, lens=lens, offset=(slide, dy))
    S.top = mix(rgb("f7f8ff"), rgb("edf0ff"), gate(t, 98.0, 99.99, 106, 108))
    S.base = "fffffc"
    S.grid = 0.515
    S.shadow = gate(t, 98.21, 99.42, 106.81, 107.62) * 0.58
    S.gain = 0.45 * gate(t, 98.17, 99.21, 106.5, 107.86)
    S.light_turn = 0.31 * (32 + t - 108.0)
    S.area = 14.0
    S.ink = 0.18 * (turn1 + 0.1 * (1 - turn1))
    S.aperture = 0.67 + 2.0 * gate(t, 102.53, 103.63, 104.39, 105.68)
    S.bloom = 0.31 + 0.08 * gate(t, 98, 99.2, 106.0, 107.26)
    S.farblur = 0.085


def pulse(S, t, duration, base, Q, dye, arrival=False):
    s = t / duration
    if s < 0 or s > 1:
        return
    k = ease(s, 0.0, 0.54)
    power = gate(s, 0.0, 0.29, 0.53, 1.0)
    circle0 = arc(ang(86)) @ Q.T
    for j in range(3):
        z = (s + 0.12 * j) * 0.787
        R = (1.0 - z if arrival else z) * 0.62 + 0.18
        path = base[:, None] + R * circle0
        S.strips(path, dye, 2.34 - 0.63 * j, power * (0.98 - 0.18 * j), True)
    xi = np.arange(24)
    u = arc(ang(24)) @ Q.T
    d = (0.27 + 0.52 * k) if not arrival else (0.77 - 0.46 * k)
    p = base[:, None] + d * u
    S.lineseg(
        p.reshape(-1, 3),
        (p + u * np.where(xi % 3 == 0, 0.146, 0.059)[:, None]).reshape(-1, 3),
        dye,
        1.51,
        power,
    )
    S.dot(base, dye, 12.0 * power, power)
    S.dot(base, WHITE, 6.0 * power, power)


def compose(S, t):
    arcshot(S, t)
    ripple(S, t)
    tm = step(t)
    # The hand-off dials share a radius in image space at either end.
    if t < 100.68:
        rendezvous(S, t - 66, C0, 3.2, np.eye(3))
    if t > 106.31:
        rendezvous(S, t - 76, C0, 4.1, PLANE)
    a = gate(t, 98.32, 99.66, 106.07, 107.7)
    if a > 0.002:
        flux(S, C0, NORMAL, 3.25, 0.48, 0.75, "7358e6", 0.77 * a, t, 0.74, 0.84, 0.94, accent=MINT)
    colors = spectrum([(0.0, "263dce"), (0.5, "3d57de"), (1.0, "5945dc")], 0.5 + 0.5 * sin(ang(22) * 7.8))
    colors[FRESH] = rgb("00a597")
    gone = gate(t, 100.19, 100.87, 101.4, 101.67)
    colors[LOST] = mix(colors[LOST], rgb(EMBER), gone)
    height = gate(t, 98.0, 98.88, 106.55, 107.8)
    alpha = height * np.ones(22)
    alpha[LOST] *= ease(t, T_A + 0.129, T_A - 0.05)
    alpha[FRESH] *= ease(t, T_B, T_B + 0.33)
    p = WING(tm)
    v = WING(tm, 1)
    if t < T_B:
        p[FRESH] = WING.p[NEW, FRESH]
    recent = 1.86
    path_tracks(S, WING, tm, recent, colors[:14], alpha[:14], 0.96, mask=np.arange(14), rib=0.041)
    if t > T_B:
        path_tracks(
            S,
            WING,
            tm,
            min(2.09, max(0, tm - IN)),
            colors[FRESH],
            alpha[FRESH],
            1.04,
            mask=FRESH,
            rib=0.046,
        )
    # Indicate which members have just stopped contributing to the field.
    Q = np.column_stack([S.r, S.u, -S.d])
    pulse(S, t - T_A + 0.185, 0.88, WING.p[RETIRED, LOST], Q, EMBER)
    pulse(S, t - T_B + 0.35, 0.83, WING.p[NEW, FRESH], np.eye(3), MINT, True)
    if 103.04 < t < 105.18:
        point = WING.p[NEW, FRESH]
        ae = gate(t, 103.04, 103.6, 104.19, 105.18)
        S.ring(point.mean(0), 1.6, MINT, 1.24, ae * 0.77)
        for j in range(3):
            r = 1.6 - 0.119 * j
            S.ring(point.mean(0) - Z * (0.097 * j), r, MINT, 0.94, ae * 0.57)
        S.strips(point[:, None] + arc(ang(56)) * 0.247, MINT, 1.69, ae * 0.81, True)
        S.lineseg(point, p[FRESH], MINT, 1.27, ae * 0.73)
    cast(
        S,
        p,
        v,
        colors,
        t,
        alpha,
        scale=tr(
            t, (98, 0.78), (99.4, 1.12), (102.24, 1.29), (104.92, 1.14), (106.71, 1.13), (108, 0.39)
        ),
        level=0.0,
        project=0.42 * a,
        bright=0.29,
    )


def titles(im, t):
    # The wheel passes its mid-point on the first active-mask sample.
    # The figures share a single slot, with the unit fixed below it.
    alpha = gate(t, 98.79, 99.44, 105.99, 106.74)
    if alpha < 0.001:
        return
    dye = "181637"
    x = 136
    y = 379
    half = 0.152
    rolling = min(abs(t - T_A), abs(t - T_B)) < half
    view = im.copy() if rolling else im
    for n, begin, end, accent in (
        (14, 98.79, T_A, COOL),
        (8, T_A, T_B, "ee6d06"),
        (16, T_B, 106.74, "008888"),
    ):
        b = h(t, begin - half, begin + half) if n != 14 else 1.0
        e = h(t, end - half, end + half) if n != 16 else 0.0
        if b - e < 0.001:
            continue
        lift = 182.0 * (1.0 - b - e)
        tint = mix(rgb(dye), rgb(accent), 0.82 * ease(t, begin + 1.45, begin + 0.27))
        letter(
            view,
            str(n),
            x - 5,
            y + lift,
            199,
            alpha * ease(b - e, 0.04, 0.87),
            610,
            tint,
            0,
            tracking=-0.059,
        )
    if rolling:
        f = im.width / 1920.0
        left, top, right, bot = (round(p * f) for p in (x - 12, y - 20, x + 294, y + 172))
        pos = (np.arange(top, bot) + 0.5) / f - y
        opacity = gate(pos, -18.0, 0.0, 148.0, 169.0)
        mask = Image.fromarray(
            np.broadcast_to(np.rint(255 * opacity[:, None]).astype(np.uint8), (bot - top, right - left))
        )
        rect = (left, top, right, bot)
        im.paste(view.crop(rect), rect, mask)
    letter(im, "UAVs", x + 4, y + 178, 69, alpha * 0.96, 510, dye)


def ripple(S, t):
    # Six amber ripples travel inward. A different count, height, plane
    # and hue open out beneath them before the eight new tracks appear.
    k = gate(t, 100.74, 101.17, 102.03, 102.89)
    u = h(t, 100.93, 102.79)
    if k > 0.002:
        angle = ang(205)[None, :]
        v = span(19)[:, None]
        phase = angle * 6.0 - (t - 101.0) * 4.0 + v * 2.7
        radius = (
            3.13 * (1.0 - u)
            + 0.39 * u
            + (0.53 * v - 0.28) * (0.55 + sin(u * pi))
            + 0.32 * sin(u * pi) * cos(phase)
        )
        ring = (
            C0
            + xyz(
                radius * cos(angle),
                radius * sin(angle),
                0.31 * sin(phase - 1.02) * sin(u * pi) + v * 0.22 - 0.14,
            )
            @ NORMAL.T
        )
        col = spectrum(
            [(0, "f57712"), (0.38, "e79054"), (0.68, "8058ea"), (1, "9053db")], 0.42 * u + 0.57 * v
        )
        S.strips(ring, col, 0.89, k * (0.13 + 0.4 * sin(v * pi) ** 2) * (0.64 + 0.34 * cos(phase)), True)
        S.strips(ring[::18], col[::18], 1.46, k * 0.54, True)
    k = gate(t, 102.46, 103.34, 103.71, 104.19)
    if k > 0.002:
        zz = WING.p[NEW, FRESH].mean(0)
        tau0 = h(t, 102.38, 103.52)
        theta = ang(8)
        r = 0.043 + 1.56 * tau0
        q = arc(theta) @ Rz(0.811 * (1.0 - tau0))
        uv = span(37)
        arcs = zz + arc(theta[:, None] - (1.0 - uv) * 0.539 + 0.811 * (1.0 - tau0)) * r
        S.strips(arcs, MINT, 0.88 + uv * 1.49, k * uv)
        S.ring(zz, r, MINT, 1.17, k * 0.63)
        S.dot(zz + r * q, MINT, 5.3, k)
        S.lineseg(zz + 0.61 * r * q, zz + r * q, MINT, 1.53, k * 0.73, alpha2=k * 0.16)
