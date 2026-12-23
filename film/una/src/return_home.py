"""One eye and the journey home. When the iris fills the entire gate the
units change, with identical geometry, orientation and camera projection."""

import numpy as np
from numpy import pi, sin

import air
import emblem
import ensemble
import iris
import south
from cine import camera, h, tr, turn, zoom
from iris import CUT
from letter import words
from stage import Rx, Ry, Rz, ease, gate, mix, spectrum, unit, xyz
from tern import main_bird


def bird(t):
    # A new take of the opening model. The bank brings the underside and
    # the forked tail into view before the camera clears the wing tips.
    phase = tr(
        t,
        (157.64, -0.71),
        (158.87, 1.46),
        (159.53, 3.56),
        (160.34, 5.97),
        (161.02, 9.31),
        (162.23, 15.36),
        (164.25, 23.85),
    )
    strength = tr(
        t, (157.64, 0.21), (158.71, 0.42), (159.68, 0.37), (160.47, 0.68), (161.05, 0.47), (162.9, 0.64)
    )
    q = (
        Rz(tr(t, (157.64, 0), (159.4, 0.0), (160.41, 0.47), (161.6, 0.26), (162.8, 0.27)))
        @ Ry(-0.087 - 0.036 * sin(phase - 0.54))
        @ Rx(
            tr(
                t,
                (157.64, 0),
                (158.77, 0.064),
                (159.48, -0.23),
                (160.41, -0.63),
                (161.34, 0.05),
                (162.76, 0.31),
            )
        )
    )
    pos = xyz(
        tr(t, (157.64, -9), (159, -6), (160.8, 0), (162.5, 13.88), (164, 25.0)),
        0.69 * sin(1.74 * t),
        0.049 * sin(phase - 1.12),
    )
    k = h(t, 160.76, 161.83)
    if k > 0:
        b, Yr = south.hero(t)
        pos = mix(pos, b, k)
        q = turn(q, Yr @ Rx(0.38 * sin(t * 3.25) + 0.37), k)
    return pos, q, phase, strength


def orbital(S, t):
    c, U, phase, gain = bird(t)
    w = zoom(
        t,
        (157.5, iris.E / 0.606),
        (iris.CUT, iris.E / 0.648),
        (157.86, iris.E / 0.606),
        (158.24, 0.047),
        (158.64, 0.188),
        (159.07, 0.583),
        (159.59, 1.52),
        (160.3, 2.19),
        (160.87, 2.59),
        (161.46, 5.36),
        (162.0, 17.3),
        (162.86, 65.22),
        (163.7, 92.11),
    )
    aim = iris.EYE.copy()
    aim = mix(aim, xyz(0.258, -0.036, 0.042), h(t, 157.86, 158.91))
    aim = mix(aim, xyz(0.171, 0, 0.009), h(t, 158.74, 159.45))
    aim = mix(aim, xyz(0.025, 0, -0.004), h(t, 159.26, 159.83))
    q0 = c + aim @ U.T
    bank = tr(
        t,
        (157.73, 0),
        (158.37, -2.7),
        (159.21, 8),
        (159.9, 16),
        (160.9, -1.4),
        (161.91, -4.61),
        (163.0, 0),
    )
    az = tr(
        t,
        (157.74, 0),
        (158.51, 9),
        (159.21, 28),
        (160.12, 68),
        (160.62, 112),
        (161.46, 162),
        (162.58, 193),
        (163.42, 181),
    )
    el = tr(
        t,
        (157.74, 0),
        (158.63, 6),
        (159.18, 14),
        (159.84, 21),
        (160.38, 25),
        (161.42, 13),
        (162.3, 3),
        (163.42, 0),
    )
    R = turn(U, np.eye(3), h(t, 158.4, 159.79)) @ camera(el, az, bank)
    lens = tr(
        t,
        (157.5, 3.54),
        (iris.CUT, 3.54),
        (158.42, 3.15),
        (159.45, 2.12),
        (160.56, 1.31),
        (161.83, 1.56),
        (163.09, 1.66),
    )
    S.cam(q0, w, orient=R, lens=lens)
    if t > 161.13:
        south.far_camera(S, t)
    S.eye_piece = iris.counterpart
    dawn = h(t, 157.77, 159.34)
    S.top = spectrum([(0, "05071a"), (0.45, "627fce"), (1, "e9eaff")], dawn)
    S.base = spectrum([(0, "101830"), (0.45, "ffc08c"), (1, "fffefa")], dawn)
    S.dark = 1.0 - dawn
    S.shadow = 0.0
    S.gain = 0.0
    S.light = unit(xyz(0.49, -0.83, 1.0))
    S.light_turn = 8.0 * pi + 0.67 + 0.68 * (t - CUT)
    S.aperture = 0.39 + 4.72 * gate(t, 158.04, 158.93, 159.48, 160.44)
    S.farblur = 0.048
    S.noise = 1.35
    S.bloom = 0.28 - 0.07 * dawn
    S.ink = 0.46 * gate(t, 157.72, 158.61, 160.6, 162.86)


def compose(S, t):
    if t < CUT:
        ensemble.compose(S, t)
        return
    orbital(S, t)
    c, U, phase, strength = bird(t)
    if t >= 165.7:
        emblem.signature(S, t)
    if t > 159.41 and t < 168.42:
        air.aviary(S, t, 1.31, quiet=0.54, route=south)
    if 158.9 < t < 162.31:
        air.wake(S, t, 0.89 * gate(t, 158.95, 159.87, 161.18, 162.26), (c, U, phase, strength))
    if t < 166.48:
        main_bird(S, c, U, t, phase, strength, scale=ease(t, 166.51, 165.76), detail=t < 161.6)


def titles(im, t):
    words(im, t, ("Many paths.", "One movement."), 109, 196, 95, 162.67, 165.82, 0.63)
    if t > 170:
        emblem.titles(im, t)
