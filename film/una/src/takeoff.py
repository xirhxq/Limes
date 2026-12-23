"""The radius of the first blade is the opening radius of the field."""

import numpy as np

import engrave
import fold
from cine import camera, h, tr, turn, zoom
from craft import AMBER, HUB, quad
from letter import words
from stage import A, Rx, Ry, Rz, Z, ease, gate, gm, mix, rad, rgb, rot, unit, xyz

TILT = rot(A([1, 0.4, 0]), 24 * rad)
CENTER = xyz(0, 0, 3.2)


def unfolding(t):
    return tr(
        t,
        (26, 9.99),
        (26.53, 10.46),
        (27.51, 11.37),
        (28.68, 12.75),
        (29.65, 14.31),
        (30.73, 15.69),
        (31.86, 17.23),
        (33, 18.76),
    )


def launch_camera(S, t):
    v = t - 22.0
    shot = 4.0 + 0.96 * np.tanh((v - 4) / 0.96)
    # The film camera originally sits above one motor. Shift to its hub
    # before replacing the model with a height map of the target density.
    engrave.intro(S, shot, camera_only=True)
    prev_hub, R = S.motor
    move = h(t, 26, 27.48)
    holder = mix(prev_hub, CENTER, move)
    drone = holder - R @ HUB
    S.center += holder - prev_hub
    S.origin += holder - prev_hub
    S.eye += holder - prev_hub
    S.level += holder[2] - prev_hub[2]
    ti = unfolding(t)
    tilt = h(t, 28.71, 32.89)
    disc = turn(R, TILT, tilt)
    orient = turn(
        np.stack([S.r, S.u, -S.d], -1),
        turn(
            R @ Rz(0.41),
            camera(
                tr(
                    t, (27.59, 84), (28.43, 58), (29.56, 26), (30.89, 18), (31.72, 25), (33, 39), (35, 64)
                ),
                tr(t, (27.54, 71), (28.91, 20), (30.35, 2.5), (31.66, -8), (32.74, -19), (34, -27)),
                tr(t, (27.45, 0), (28.81, -10), (29.99, 2), (31.45, 0), (32.48, -6), (33.94, 0)),
            ),
            h(t, 27.33, 29.17),
        ),
        move,
    )
    focus = mix(S.center, holder, move) + Z * tr(
        t,
        (27.65, 0),
        (28.66, 0.076),
        (29.63, 0.86),
        (30.85, 0.82),
        (31.84, -0.38),
        (32.53, -0.37),
        (33.87, 0.0),
    )
    width = gm(
        S.width,
        zoom(
            t,
            (26, 0.897),
            (27.28, 0.488),
            (27.68, 0.77),
            (28.38, 3.89),
            (29.39, 14.26),
            (30.73, 17.66),
            (32.13, 16.77),
            (33.34, 17.2),
            (34.96, 14.52),
        ),
        move,
    )
    o = tr(t, (27.85, 0), (29.55, -0.177), (30.67, -0.186), (31.51, -0.15), (32.22, -0.012), (32.72, 0))
    y = tr(t, (27.44, 0), (28.76, 0.02), (29.8, 0.023), (31.49, -0.006), (32.8, 0))
    lens = mix(
        S.dist / S.width,
        tr(t, (27.48, 1.67), (28.96, 1.53), (30.1, 1.35), (32.34, 1.65), (34, 1.83)),
        move,
    )
    S.cam(focus, width, lens=lens, offset=(o, y), orient=orient)
    S.grid = mix(S.grid, 0.79, move)
    S.gain = mix(S.gain, 0.53 * h(t, 27.63, 29.55), move)
    S.origin = mix(S.origin, holder, move)
    S.area = mix(S.area, width * 1.47, move)
    S.light_turn = 0.21 + 0.59 * v
    S.shadow = mix(S.shadow, 0.67, move)
    S.level = mix(S.level, 0, move)
    S.base = mix(rgb(S.base), rgb("fffffc"), move)
    S.top = mix(rgb(S.top), rgb("eff5ff"), move)
    S.light = mix(S.light, unit(xyz(-0.43, 0.67, 1)), move)
    S.ink = mix(S.ink, 0.08, move)
    S.bloom = mix(S.bloom, 0.28, move)
    S.noise = mix(S.noise, 1.82, move)
    S.aperture = mix(S.aperture, 7.6 * gate(t, 27.81, 29.08, 31.03, 32.83), move)
    if t < 28.47:
        # Lift off along a third axis, leaving the image of the rotor
        # on the field plane. The printed radius does not slip on the blade.
        f = h(t, 26.78, 28.47)
        acc = max(0, t - 26.86)
        delta = acc**2 * xyz(-0.87, -0.048, 1.117) + acc**3 * xyz(-1.86, -0.46, 0.16)
        ori = R @ Ry(-0.48 * gate(t, 26.83, 27.4, 27.85, 28.45)) @ Rx(-0.1 * ease(t, 26.9, 27.5))
        phase = 0.175 + 0.72 * v + 1.72 * (v - 3.34) ** 2
        paper = gate(v, 1.46, 3.14, 4.65, 6.06)
        speed = 1 + 7.69 * f
        quad(
            S,
            drone + delta,
            ori,
            phase / speed,
            AMBER,
            max(0.0001, 1.0 - ease(t, 27.35, 28.45)),
            paper,
            speed,
            paper,
            engrave.PILOT,
        )
        if t > 26.47:
            z = disc[:, 2]
            a = gate(t, 26.47, 26.92, 27.38, 28.27)
            for i in range(4):
                v = (t * 1.1 + 0.25 * i) % 1.0
                S.ring(
                    holder + z * 0.0017,
                    0.094 + v * 0.121,
                    "5947bb",
                    1.34,
                    a * gate(v, 0.0, 0.19, 0.34, 0.99),
                    disc,
                    n=174,
                )
    if 10.46 < ti < 18.72:
        fold.target_plate(S, ti, holder, disc)


def compose(S, t):
    if t < 26:
        engrave.intro(S, t - 22)
    else:
        launch_camera(S, t)


def titles(im, t):
    words(im, t, ("A field", "draws them in."), 1201, 268, 92, 29.18, 31.57, 0.48)
