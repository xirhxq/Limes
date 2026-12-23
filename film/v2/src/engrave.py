"""The rotor, the fourteen bearings and the straight-line thought experiment."""

import numpy as np
from numpy import cos, exp, pi, sin

from craft import AMBER, COBALT, HUB, JADE, quad
from letter import words
from stage import (
    A,
    Flight,
    Rx,
    Ry,
    Rz,
    Z,
    ang,
    arc,
    circle,
    ease,
    gate,
    glass,
    metal,
    mix,
    rad,
    rgb,
    rot,
    smoother,
    tau,
    track,
    unit,
)

C0 = Z * 3.2
PLANE = rot(A([1, 0.25, 0]), rad * 16)
THETA = ang(14)
N0 = PLANE[:, 2]
FLY = Flight("crossing_14")
P0 = FLY.p[0]
PILOT = 5
INK = "413f99"
PEACH = "ff8124"
BLUE = "3c48c4"


def dial(S, c, R, r, t, alpha=1, cl=INK, hot=PEACH):
    if alpha <= 0.002:
        return
    for rr, a, width in ((1, 0.92, 1.36), (0.97, 0.61, 0.68), (1.12, 0.31, 0.93), (1.134, 0.28, 0.64)):
        S.ring(c, r * rr, cl, width, a * alpha, R, n=301)
    for count, h in [(14, 0.11), (112, 0.061), (336, 0.028)]:
        p = arc(ang(count)) @ R.T
        S.lineseg(c + p * r, c + p * r * (1 + h), cl, (0.65 + 10 * h), (0.22 + 4 * h) * alpha)
    for k, a in enumerate(ang(7) + t * 0.22):
        S.ring(c, r * 1.094, hot, 3.0, alpha, R, a=a, b=a + 0.11 + sin(t + k) * 0.038, n=25)
        S.ring(c, r * 1.094, cl, 1.1, 0.46 * alpha, R, a=a + 0.133, b=a + 0.71, n=52)
    for step in (0, pi / 2):
        d = (R @ arc(step)) * r
        S.lineseg(c + d * 0.85, c + d * 1.4, cl, 1.0, alpha * 0.55)
        S.lineseg(c - d * 0.85, c - d * 1.4, cl, 1.0, alpha * 0.55)
    p = c + arc(ang(14)) @ R.T * r * 1.116
    S.dot(p, cl, 5.4, alpha)
    S.dot(p, "fcfaff", 2.3, alpha)


def jewel_bearing(S, c, R, t):
    k = ease(t, 2.435, 0.29)
    if k < 0.0001:
        return
    z = R[:, 2]
    cen = c + z * (0.0066 + 0.009 * k)
    r = 0.0056 + 0.011 * k
    w = 1 - E(t, 1.95, 2.415)
    # A real, self-shadowed glass bezel. The engineering projections lock
    # to this exact rotor rather than an arbitrary centre of the frame.
    for j, (e, b, color) in enumerate(
        [(0.99, 0.13, "b5a0ff"), (0.79, 0.078, "9ecbff"), (0.40, 0.06, "ffb44a")]
    ):
        r0 = e * r
        h = (0.00012 + 0.003 * e**0.57 * k) * w
        if w > 0.005:
            S.bevel(
                cen + z * k * 0.004 * (j - 1),
                z,
                r0,
                h,
                glass(color, h * 1.8, 1.488, 0.013, 0.48),
                180,
                0.25,
                mid=r0 - b * r * w,
            )
    orb = cen + z * (0.001 + 0.007 * k)
    if w > 0.01:
        S.ball(orb, 0.0053 * w, glass("ff993c", 0.0098, 1.584, 0.012, 0.9), 84)
        pts = circle(14, r * 0.599, t * 0.36) @ R.T + cen
        for j, p in enumerate(pts):
            S.ball(p, 0.000684 * w, metal("ffc283" if j in [5, 12] else "a595ff", 0.06, 0.84), 24)
            a = j * tau / 14 + t * 0.36
            S.ring(cen, r * 0.61, INK, 0.92, w * 0.75, R, a=a + 0.057, b=a + tau / 14 - 0.04, n=36)
        S.ring(orb, r * 0.32, PEACH, 1.36, 0.71 * w, R)
    dial(S, cen - z * (0.002 * k), R, r * 1.25, t, k**0.5)
    r2 = r * 1.593
    for i in range(2):
        a = pi * i + t * 0.47
        S.ring(cen, r2, INK, 0.86, k * 0.85, R, a=a, b=a + 2.19, n=89)
        S.ring(cen, r2, AMBER, 3.31, k * 0.96, R, a=a + 2.23, b=a + 2.66, n=35)
        p = cen + R @ arc(a + 2.695) * r2
        S.dot(p, AMBER, 5.0, w)


E = ease


def intro(S, t):
    hero = P0[PILOT]
    droneR = (
        Rz(THETA[PILOT] - pi / 2 + 0.13 * sin(t * 1.34) * ease(t, 5.8, 3.5))
        @ Ry(0.042 * sin(t * 2.6))
        @ Rx(-0.068 + 0.05 * cos(2 * t))
    )
    hub = hero + droneR @ HUB
    aim = mix(hero, hub, 1 - smoother(t, 1.11, 3.94))
    aim += (droneR @ Z) * 0.0205 * ease(t, 2.9, 0.71)
    opening = ease(t, 0.4, 2.7)
    out = ease(t, 4.49, 6.79)
    paper = gate(t, 1.46, 3.14, 4.65, 6.06)
    ease(t, 9.50, 11.43)
    align = ease(t, 4.84, 6.51)
    # A logarithmic zoom can hold the motor then the whole aircraft, with
    # a further pullback by a factor of 25 to reveal the rest of the ring.
    width = exp(
        track(
            t,
            (0, np.log(0.059)),
            (0.86, np.log(0.075)),
            (1.48, np.log(0.116)),
            (2.58, np.log(0.49)),
            (3.44, np.log(0.79)),
            (4.34, np.log(0.84)),
            (4.92, np.log(1.09)),
            (5.42, np.log(2.6)),
            (6.36, np.log(17.6)),
            (6.88, np.log(20.85)),
            (8.83, np.log(20.13)),
            (9.55, np.log(19.85)),
            (10.48, np.log(7.45)),
            (11.26, np.log(2.7)),
            (12, np.log(2.1)),
        )
    )
    adjust = smoother(t, 5.225, 6.622)
    aim = mix(aim, C0, adjust)
    bank = track(t, (0, -18.0), (1.9, 4.0), (4.1, 0.0), (5.73, -13.0), (6.79, 0.0), (12, 0.0))
    el = track(t, (0, 32), (1.05, 48.0), (2.75, 51.0), (4.61, 32.0), (6.81, 90.0), (12, 90.0))
    az = track(t, (0, 22.0), (2.93, 56.0), (4.96, 79.0), (6.87, 75.0), (9.9, 65.0), (12, 51.0))
    tr = rot(A([1, 0.25, 0]), rad * align * 16)
    cam = tr @ Rz(az * rad) @ Rx((90.0 - el) * rad) @ Rz(bank * rad)
    offset = 0.018 * sin(t * 1.875) * (1 - out) + 0.191 * ease(t, 5.65, 6.72) * ease(t, 10.69, 9.57)
    S.cam(aim, width, lens=1.26 + 0.49 * align, offset=(offset, 0.0), orient=cam)
    S.top = mix(rgb("efeaff"), rgb("f7f8ff"), out)
    S.base = mix(rgb("fbf9ff"), rgb("fffffc"), out)
    S.origin = mix(hub, C0, adjust)
    S.area = max(0.25, width * 0.99)
    S.light = unit(A([-0.42, 0.54, 1.0]))
    S.soft = 1.38
    S.dark = 0.0
    S.ink = 0.76 * paper + 0.29 * out
    S.bloom = 0.26 + 0.34 * (1 - opening)
    S.shadow = 0.36 + 0.27 * E(t, 2.2, 0.35)
    S.disp = 0.0016 * (1 - opening)
    S.aperture = 13 * (1 - opening) + 1.1 * paper
    S.farblur = 0.068
    S.light_turn = 0.21 + t * 0.59
    S.level = mix(hero[2] - 0.18, 0.0, align)
    S.grid = 0.097 * 10 ** (ease(t, 4.91, 6.3))
    S.gain = (
        (0.69 + 0.11 * paper) * (0.18 + 0.82 * E(t, 5.56, 5.0) + 0.82 * E(t, 5.64, 6.36)) * E(t, 11.0, 10.0)
    )
    grow = E(t, 5.45, 6.23)
    if t < 2.5:
        jewel_bearing(S, hub, droneR, t)
    if t < 10.73:
        phase = 0.175 + 0.72 * t + 1.72 * max(0, t - 3.34) ** 2
        if t > 5.9:
            phase = 0.175 + 0.72 * 5.9 + 1.72 * 2.56**2 + 9.52 * (t - 5.9)
        for i, p in enumerate(P0):
            if grow < 0.001 and i != PILOT:
                continue
            orientation = droneR if i == PILOT else Rz(THETA[i] - pi / 2) @ Rx(-0.053)
            dye = AMBER if i == PILOT else JADE if i % 3 == 0 else COBALT
            ap = (1.0 if i == PILOT else grow) * (1 + 0.18 * grow)
            quad(
                S,
                p,
                orientation,
                phase / (1 + 8.5 * grow),
                accent=dye,
                scale=ap,
                plates=paper,
                speed=1 + 8.5 * grow,
                style=paper,
                id=i,
            )
            g = ease(t, 5.3 + (i * 5 % 14) * 0.059, 6.26 + (i * 5 % 14) * 0.059)
            if g > 0.001:
                r = 0.356 + 0.016 * sin(t * 2.59 + i * 0.7)
                S.ring(p, r, dye, 2.64 * g, g * 0.91, PLANE, n=80)
                S.ring(p, r + 0.076, INK, 1.03, g * 0.49, PLANE, n=80)
                a = t * 1.2 + i * 0.57
                S.ring(p, r + 0.076, dye, 4.0, g, PLANE, a=a, b=a + 0.62, n=32)
                S.dot(p + PLANE @ arc(a + 0.62) * (r + 0.076), dye, 4.6, g)
    if t > 5.48:
        # The diameters are proposed direct routes, never presented as flown paths.
        dial(S, C0, PLANE, 4.73, t - 6.3, gate(t, 5.69, 6.8, 9.54, 10.51) * 0.84)
        u = np.linspace(0.0, 1.0, 72)
        for i in range(14):
            fg = ease(t, 7.07 + (i % 7) * 0.146, 8.63 + (i % 7) * 0.109)
            if fg <= 0:
                continue
            a = THETA[i] + pi
            v = P0[i] - C0
            d = unit(np.cross(v, N0))
            dye = PEACH if i in (5, 12) else BLUE if i % 2 == 0 else "6a6da5"
            q = 0.884 - u * fg * (0.839 - 0.047 * E(t, 9.0, 10.2))
            p = C0 + q[:, None] * v
            fade = E(t, 11.9, 10.34)
            for b in (-1.0, 1.0):
                S.line(p + d * (0.028 * b), dye, 0.84, 0.53 * fade)
            S.line(p, dye, 1.7, 0.58 * fade)
            S.lineseg(p[:-2:3], p[1:-1:3], dye, 2.12, 0.98 * fade)
            frac = (t * 1.17 + i * 0.276) % 1.0
            tl = frac - 0.175 + 0.175 * u
            p2 = C0 + (0.894 - tl[:, None] * fg * 0.756) * v
            S.line(p2, dye, 4.55, ease(tl, 0.0, 0.19) * ease(tl, 1.0, 0.86) * fade * u)
            tip = C0 + v * (0.884 - 0.819 * fg)
            S.dot(tip, dye, 9.4, fade)
            if fg > 0.95:
                for b in (-1.0, 1.0):
                    S.lineseg(tip, tip + v * 0.029 + b * 0.042 * d, dye, 2.0, fade)
        a = gate(t, 7.08, 8.1, 11.15, 11.95)
        if a > 0.001:
            S.ring(C0, 0.187, PEACH, 2.9, a, PLANE, n=120)
            for n in range(4):
                u = (t * 0.76 + n * 0.25) % 1.0
                S.ring(C0, 0.16 + 0.58 * u, PEACH, 1.84, a * (1 - u) * E(u, 0, 0.22), PLANE, n=126)
            S.ball(C0, 0.127 * a, glass("ff8a1b", 0.26), 72)
    return S


def intro_type(im, t):
    words(im, t, ("Fourteen drones.", "One crossing."), 115, 437, 89, 6.18, 9.85, 0.94)
