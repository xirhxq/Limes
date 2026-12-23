"""Shared framing and time curves for Una. Units are metres and seconds."""

import math

import numpy as np
from numpy import exp
from scipy.spatial.transform import Rotation as Rot

from stage import Rx, Rz, derivative, indices, rad, smoother, track, unit

DIAMOND = "f6faff"
NAVY = "282578"
LAPIS = "3857dc"
TEAL = "1cb3b3"
GOLD = "ff8d22"
AZURE = "489ffe"
WHITE = "ffffff"


def turn(a, b, t):
    if t <= 0.00001:
        return a
    if t >= 0.99999:
        return b
    return a @ Rot.from_rotvec(t * Rot.from_matrix(a.T @ b).as_rotvec()).as_matrix()


def camera(elev, az, bank=0):
    return Rz(az * rad) @ Rx((90 - elev) * rad) @ Rz(bank * rad)


def zoom(t, *keys):
    return exp(track(t, *((a, math.log(b)) for a, b in keys)))


def attribute(colors, al=1):
    c = np.asanyarray(colors)
    return np.concatenate([c**2, np.broadcast_to(np.asarray(al), c.shape[:-1])[..., None]], -1)


def tr(t, *keys):
    return track(t, *keys)


def h(t, a, b):
    return smoother(t, a, b)


def many(t, *pairs):
    return np.array([track(t, *[(p[0], p[i]) for p in pairs]) for i in range(1, len(pairs[0]))])


def span(n):
    return np.linspace(0.0, 1.0, n)


def faces(a, b, c, u=False, v=False):
    idx = indices(b, c, u, v)
    return (idx[None, :, :] + (np.arange(a, dtype=np.uint32) * b * c)[:, None, None]).reshape(-1, 3)


def batch(S, pts, mat, colors=None, nrm=None, loop=False):
    a, b, c = pts.shape[:3]
    if nrm is None:
        nrm = unit(np.cross(unit(derivative(pts, 1, False)), unit(derivative(pts, 2, loop))))
    S.mesh(
        pts,
        nrm,
        faces(a, b, c, False, loop),
        mat,
        attr=None if colors is None else np.broadcast_to(colors, pts.shape) ** 2,
    )
