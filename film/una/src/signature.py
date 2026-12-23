"""From the flock's real wake to the three concentric parts of a motor.
Every glass band has a rectangular section with a rolled lip. Both the
radial and axial profiles end on the actual dimensions of the bearing."""

import numpy as np
from numpy import cos, pi, sin

import air
import engrave
from cine import h, span, tr, turn
from letter import letter
from stage import (
    Stage,
    Z,
    arc,
    derivative,
    ease,
    framing,
    glass,
    gm,
    mix,
    rgb,
    tau,
    unit,
    xyz,
)

SECTIONS = [
    (0.99, 0.13, "b5a0ff", "514ae2"),
    (0.79, 0.078, "9ecbff", "20bfc5"),
    (0.40, 0.06, "ffb44a", "ff921c"),
]


def camera_basis(S):
    return np.stack([S.r, S.u, -S.d], axis=-1)


def install(S, t):
    u = t - 22.0
    # No cut at either end of the logarithmic change of scale.
    assembly = h(t, 20.36, 21.98)
    b = h(t, 16.92, 19.62)
    air.gentle(S, t)
    air.frame(S, t)
    setup = Stage(t, S.w, S.ss)
    engrave.intro(setup, u, assembly)
    if t >= 19.62:
        S.__dict__.update(setup.__dict__)
    elif t > 16.92:
        width = gm(S.width, setup.width, b)
        S.cam(
            mix(S.center, setup.center, b),
            width,
            orient=turn(camera_basis(S), camera_basis(setup), b),
            lens=mix(S.dist / S.width, setup.dist / setup.width, b),
        )
    white = h(t, 15.2, 20.41)
    S.top = mix(rgb("e9eaff"), rgb("efeaff"), white)
    S.base = mix(rgb("fffefa"), rgb("fbf9ff"), white)
    S.shadow = assembly * 0.63
    S.gain = 0.69 * assembly
    S.ink = 0.14 * ease(t, 16, 14)
    S.bloom = 0.16 + 0.12 * ease(t, 14.48, 16.2) + 0.32 * ease(t, 19.92, 21.38)
    S.light = unit(mix(unit(xyz(0.57, -0.52, 1)), unit(xyz(-0.42, 0.54, 1)), white))
    S.light_turn = tr(
        t, (14, 3.78), (15, 4.01), (16, 4.46), (18, 5.28), (20, 5.59), (21.67, 6.30), (22, 6.493)
    )
    S.disp = 0.0016 * ease(t, 20.7, 21.72)
    S.aperture = 1.05 + 11.95 * ease(t, 19.91, 21.86)
    S.noise = 1.54 + 0.86 * white
    S.area = 0.25 if t >= 19.62 else S.width * 1.5
    if t < 19.62:
        S.level = S.center[2] - 0.62 * S.width
    return setup, assembly


def braid(S, setup, t, j, assembly):
    # u=0 is the first bird and u=1 the last. Extend and close the
    # procession around the name. The rim continues to turn once locked.
    e, b, after, before = SECTIONS[j]
    u = span(326)
    seed = [0.28, -0.26, 0.04][j]
    ph = j * tau / 3
    form = h(t, 15.03 + 0.067 * j, 16.9 + 0.065 * j)
    collapse = h(t, 19.68 + 0.098 * j, 21.59 + 0.095 * j)
    old = air.flight(air.lead(t), u * 82, ph + 0.037 * u, np.full_like(u, 0.32), t)
    anchor = setup.motor[0]
    R = setup.motor[1]
    # Three optical leaves weave over and under each other in the air.
    # There is an open white eye, reserved for the two words.
    angle = u * tau - 0.085 - 0.51 * (t - 16.6) + ph * 0.183 * form
    ripple = sin(2 * angle + ph + (t - 16.5) * 0.92)
    stretch = cos(3 * angle + ph * 0.43 - 0.76 * (t - 17))
    open_x = 0.416 + 0.084 * sin(0.68 * (t - 17)) + 0.073 * ripple + 0.016 * stretch
    open_y = 0.233 + 0.012 * sin(1.56 * (t - 17)) + 0.041 * ripple + 0.014 * stretch
    xpos = open_x * cos(angle) + 0.037 * sin(2 * angle - 0.5 * t + ph)
    ypos = (
        open_y * sin(angle)
        + 0.044 * cos(angle * 2.0 + ph * 0.59 + 0.31 * (t - 16))
        + 0.053 * ease(sin(angle), -0.05, 0.92)
    )
    depth = 0.119 * sin(angle * 2.0 + ph + 0.4 * (t - 16)) + 0.044 * cos(angle + ph)
    virtual = xyz(xpos, ypos, depth)
    base = S.center + S.width * (virtual @ camera_basis(S).T)
    p = mix(old, base, form)
    tg = unit(derivative(p, 0, False))
    outward = unit(np.cross(tg, -S.d))
    hgt = unit(np.cross(outward, tg))
    beta = 0.83 * cos(angle * 2 + ph + 0.96 * (t - 16.0)) + 0.19 * sin(angle * 4 + ph + 0.62 * t)
    beta = beta * form + 0.24 * sin(pi * u + ph) * (1 - form)
    a = outward * cos(beta[:, None]) + hgt * sin(beta[:, None])
    n = hgt * cos(beta[:, None]) - outward * sin(beta[:, None])
    # Make the geometric closure exact before joining the ends.
    if form > 0.99999:
        a[0] = a[-1] = unit(a[0] + a[-1])
        n[0] = n[-1] = unit(n[0] + n[-1])
    z = R[:, 2]
    cen = anchor + z * (0.0156 + 0.004 * (j - 1))
    r = 0.0166 * e
    dz = 0.00012 + 0.003 * e**0.57
    db = 0.0166 * b
    ang2 = tau * u - 0.115 - 0.51 * (t - 16.6) + ph * 0.183
    # The end of each ribbon becomes the same calibrated ring used in
    # the macro. Roll the bearing to its new normal by a short rotation.
    ruler = framing(z)
    camrot = camera_basis(S)
    finish = turn(camrot, ruler, collapse)
    if collapse > 0.000001:
        # Collapse in the local rotating frame to avoid a fold through
        # the axle as the projected ellipse tips towards the observer.
        p = (
            mix(S.center, cen, collapse)
            + mix(virtual * S.width, (r - 0.5 * db) * arc(ang2), collapse) @ finish.T
        )
        a = unit(mix(a @ camrot, arc(ang2), collapse)) @ finish.T
        n = unit(mix(n @ camrot, Z, collapse)) @ finish.T
    grow = ease(t, 15.06 + 0.123 * j, 16.31 + 0.144 * j)
    close = ease(t, 16.35, 17.05)
    cap = close + (1.0 - close) * np.maximum(0.00004, sin(u * pi)) ** 0.69
    factor = (0.81 + 0.18 * sin(angle * 3.0 + t * 0.78 + ph) + 0.19 * ripple) * cap
    w = mix((0.0248 + 0.01 * (j == 0) - 0.010 * (j == 2)) * grow * S.width * factor, db * 0.5, collapse)
    d = mix((0.0073 - 0.0016 * j) * grow * S.width * factor, dz * 0.5, collapse)
    tint = mix(rgb(before), rgb(after), 0.41 + 0.59 * collapse)
    if grow > 0.009:
        # Cross section is sampled at the same bevel landmarks as Stage.bevel.
        W = w[:, None]
        D = d[:, None]
        # Match the lathe's exact outer lip before the bearing seats.
        lock = h(t, 20.01, 21.39)
        fp = mix(np.minimum(W, D), np.minimum(0.5 * r, D), lock)
        corner = (0.55 - 0.05 * lock) * fp
        profile = np.stack(
            [
                np.stack([-W, -D], -1),
                np.stack([W - 0.55 * fp, -D], -1),
                np.stack([W - 0.14 * fp, -D + 0.14 * fp], -1),
                np.stack([W, -D + corner], -1),
                np.stack([W, D - corner], -1),
                np.stack([W - 0.14 * fp, D - 0.14 * fp], -1),
                np.stack([W - 0.55 * fp, D], -1),
                np.stack([-W, D], -1),
                np.stack([-W - 0.5 * fp, D - 0.5 * fp], -1),
                np.stack([-W - 0.5 * fp, -D + 0.5 * fp], -1),
            ],
            axis=1,
        )[:, :, 0, :]
        surf = p[:, None, :] + profile[:, :, 0, None] * a[:, None] + profile[:, :, 1, None] * n[:, None]
        # Use the actual radius and z slopes to shade the lip. The
        # surface normal always points into the surrounding air.
        vv = unit(np.roll(profile, -1, 1) - profile)
        dl = unit(vv + np.roll(vv, 1, 1))
        N = unit(a[:, None] * dl[:, :, 1:] - n[:, None] * dl[:, :, :1])
        ss = slice(None, -1 if close > 0.996 else None)
        if collapse > 0.99998:
            S.bevel(cen, z, r, dz, glass(after, dz * 1.8, 1.488, 0.013, 0.48), 180, 0.25, mid=r - db)
        else:
            S.surface(
                surf[ss],
                glass(tint, mix(0.022 * S.width, dz * 1.8, collapse), 1.488, 0.013, 0.48),
                u=close > 0.996,
                v=True,
                n=N[ss],
            )
    # The 3D outlines are the extended wakes of the same birds, with
    # three distinct timbres of line carried around the future bearing.
    alpha = ease(t, 14.06 + j * 0.07, 15.1 + j * 0.04) * ease(t, 21.52, 20.29)
    if alpha <= 0.00001:
        return
    v = span(34)[:, None] - 0.5
    f = (1 - 0.39 * (j == 2)) * (0.116 + 0.044 * cos(angle * 3.0 + ph + 0.77 * t))
    theta = 4.16 * angle[None, :] + ph * 3.2 + v * 3.74 + 0.83 * t
    if form < 0.999999:
        prev = air.flight(
            air.lead(t),
            np.broadcast_to(u * 82, theta.shape),
            ph + 0.037 * u + v * 0.98,
            np.broadcast_to(0.48 + 0.89 * v, theta.shape),
            t,
        )
    idx = 0.56 + 0.44 * cos(2.9 * v + angle * 3 + t * 0.811) ** 4
    points = p[None] + S.width * (
        ((v * f) * (0.57 + 0.43 * cos(theta)) + seed * 0.06)[..., None] * a[None]
        + (0.026 * cos(theta) + 0.062 * v)[..., None] * n[None]
    )
    if form < 0.999999:
        points = mix(prev, points, max(form, ease(t, 14.65, 16.76)))
    opacity = (
        (0.62 if j != 2 else 0.48)
        * idx
        * alpha
        * (0.46 + 0.54 * np.cos(pi * v) ** 2)
        * (close + (1.0 - close) * sin(pi * u))
    )
    S.strips(points, before, 0.74, opacity)
    glider = (0.5 + 0.5 * cos((u * 3.7 + t * 0.59 + v) * tau)) ** 58
    S.strips(points[::9], before, 2.28, glider[::9] * opacity[::9] * 2.1)
    S.strips(points[4::9], "ffffff", 1.43, opacity[4::9])
    k = np.arange(2, 34, 3)
    x = np.rint(((k * 0.178 - t * 0.125) % 1) * (len(u) - 1)).astype(int)
    S.dot(
        points[k, x],
        before,
        np.where((k % 2) == 0, 4.69, 2.1),
        alpha * 1.12 * ease(u[x], 0, 0.027) * ease(u[x], 1, 0.967),
    )
    for sign in (-1, 1):
        S.line(p + a * (sign * w)[:, None] + n * d[:, None], before, 1.0, alpha * 0.67 * cap)


def compose(S, t):
    stage, grow = install(S, t)
    if t < 16.84:
        air.group(S, t, h(t, 14.89, 16.72))
    for j in range(3):
        braid(S, stage, t, j, grow)


def titles(im, t):
    air.titles(im, t)
    a = ease(t, 16.16, 16.83) * ease(t, 20.36, 19.62)
    b = ease(t, 16.54, 17.39) * ease(t, 20.49, 19.86)
    if a > 0.001:
        letter(im, "Introducing", 960, 361 + 18 * (1.0 - a), 64, a, 518, "141627", 0.5, -0.024)
    if b > 0.001:
        letter(im, "Una", 956, 454 + 30 * (1 - b), 316, b, 639, "0a0d1c", 0.5, -0.038)
