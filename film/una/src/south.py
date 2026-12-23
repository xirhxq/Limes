"""A second flight of the same 500 birds. This curve continues into the
optical monogram. Distances increase even as the bodies turn into hairlines."""

from functools import lru_cache

import numpy as np
from numpy import cos, pi, sin
from scipy.interpolate import CubicSpline

from cine import camera, h, many, tr, turn, zoom
from stage import A, Rx, Rz, Y, ease, gate, mix, unit, xyz

BASIS = Rz(pi)
CENTER = xyz(6.0, 0.1, 0.0)
FRAME = BASIS @ Rx(pi / 2)


@lru_cache(1)
def rail():
    a = A(
        [
            [-142, 128, 11, 0],
            [-123, 111, 4, -3],
            [-98, 84, 7, 12],
            [-83, 72, 5, 7],
            [-65, 56, -5, -3],
            [-49, 40, 0, 4],
            [-37, 31, -3, 12],
            [-22, 21, -1, 12],
            [-9, 8, 1, 2],
            [0, 0, 0, 0],
            [15, -13, -1, 6],
            [28, -15, 1, 17],
            [42, -4, 2, 23],
            [55, 9, 5, 23],
            [64, 15, 3, 16],
            [76, 15, 2, 4],
            [88, 13, 1, -7],
            [101, 5, -2, -14.7],
            [113, -6, -2, -14.1],
            [125, -13, 1, -7],
            [138, -15, 2, 4],
            [153, -15, -1, 18],
            [169, -11, -6, 33],
            [184, 1, -11, 40],
            [207, 20, -13, 39],
            [240, 46, -17, 28],
        ]
    )
    return CubicSpline(a[:, 0], a[:, 1:])


def distance(t):
    return tr(
        t,
        (158, -15),
        (159.57, -9),
        (160.87, -5.74),
        (161.56, -1.62),
        (162.0, 2.93),
        (162.69, 15.48),
        (163.5, 39.68),
        (164.9, 79.97),
        (165.84, 112.3),
        (166.89, 150.11),
        (167.87, 181.65),
        (169.14, 208.34),
    )


def advance(s, lag, theta, radius, t):
    x = s - lag
    k = rail()
    v = unit(k(x, 1))
    a = unit(np.cross(v, Y))
    b = np.cross(v, a)
    roll = 0.39 * sin(0.109 * x + t * 0.69) + 0.43 * sin(0.09 * lag + t * 0.76)
    phi = theta + 0.43 * sin(0.16 * x + t * 0.52) + 0.05 * lag + roll
    r = radius * (3.27 + 3.62 * sin(lag * 0.051) ** 2) * ease(lag, 0.39, 9.3)
    r = r * (1.0 - 0.37 * h(t, 165.6, 167.43))
    dy = 0.43 * cos(0.172 * x + 1.12 * t + theta)
    pa = r * cos(phi) + 0.44 * sin(t * 1.45 + theta)
    pb = r * sin(phi) + 0.72 * cos(t * 1.74 + theta)
    point = k(x) + (a * pa[..., None] + 1.62 * b * pb[..., None] + v * dy[..., None])
    return CENTER + point @ BASIS.T


def visible(t, lag):
    return gate(t, 159.43, 160.91, 166.6 + lag * 0.0061, 167.83 + lag * 0.0062)


def hero(t):
    s = distance(t)
    x = rail()(s)
    v = unit(rail()(s, 1))
    z = unit(np.cross(Y, v))
    R = BASIS @ np.column_stack([v, np.cross(z, v), z])
    return CENTER + x @ BASIS.T, R


def far_camera(S, t):
    v = many(
        t,
        (161.0, 1, 0, 0),
        (161.91, 1.4, 0, 0.7),
        (162.54, 9.88, 0, 8),
        (163.48, 2.13, 0, 11.82),
        (164.43, -5.39, 0, 10.01),
        (165.43, -10.31, 0, 3.14),
        (166.53, -2.08, 0, 0.94),
        (167.8, 0, 0, 0),
    )
    w = zoom(
        t,
        (161.13, 3.42),
        (161.9, 15.47),
        (162.7, 60.32),
        (163.53, 91.41),
        (164.49, 86.02),
        (165.41, 90.91),
        (166.62, 91.41),
        (167.9, 80.04),
    )
    el = tr(t, (161.1, 8), (162.54, 7.5), (163.9, -1.93), (165.49, 9), (166.45, 6), (167.88, 0))
    az = tr(
        t,
        (161.11, 142),
        (162.43, 181),
        (163.37, 200),
        (164.68, 208),
        (165.72, 181),
        (166.84, 169.41),
        (167.89, 158.5),
    )
    bank = tr(
        t,
        (161.11, -1.03),
        (162.84, -5.73),
        (164.26, 2.05),
        (165.58, 6.14),
        (166.51, 1.29),
        (167.72, -2.21),
    )
    Q = camera(el, az, bank)
    aim = CENTER + v @ BASIS.T
    dx = tr(
        t, (161.1, 0), (162.54, 0.019), (163.29, 0.139), (164.31, 0.151), (165.38, 0.064), (166.74, 0.0)
    )
    lens = tr(t, (161.1, 1.37), (162.52, 1.21), (163.7, 1.48), (165.5, 1.7), (167.87, 1.47))
    k = h(t, 161.13, 162.66)
    w = mix(S.width, w, k)
    q = turn(np.column_stack([S.r, S.u, -S.d]), Q, k)
    S.cam(mix(S.center, aim, k), w, orient=q, lens=mix(S.dist / S.width, lens, k), offset=(dx, 0))
