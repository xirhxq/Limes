"""A single woven signature, using the launch film's three original centrelines."""

import numpy as np
from numpy import cos, sin

from stage import Rx, Rz, Z, ang, derivative, rad, spow, tangent_frame, tau, unit, xyz

PALETTE = ["91bcff", "7bf1dc", "ffbf78"]


def family(k, u):
    az = k * tau / 3
    r = 1.44 + 0.24 * cos(2 * u)
    p = xyz(r * cos(u), r * sin(u), 0.30 * sin(2 * u)) @ (Rz(az) @ Rx(rad * 24.0)).T
    p[:, 2] += 0.16 * sin(u + az)
    return p


def band(
    S, p, width, depth, twist, mat, guide=Z, loop=True, attr=None, sides=24, exp1=0.44, exp2=0.58, trim=None
):
    tan, a, b = tangent_frame(p, guide, loop)
    cs = cos(twist)[..., None]
    sn = sin(twist)[..., None]
    U = (a * cs - b * sn)[:, None, :]
    V = (-a * sn - b * cs)[:, None, :]
    w = np.broadcast_to(width, (len(p),))[:, None, None] * 0.5
    d = np.broadcast_to(depth, (len(p),))[:, None, None] * 0.5
    co = cos(ang(sides))[None, :, None]
    si = sin(ang(sides))[None, :, None]
    x = spow(co, exp1)
    y = spow(si, exp2)
    pts = p[:, None, :] + w * U * x + d * V * y
    # The derivative along the band accounts for the torsion of the surface.
    q = U * spow(co, 2 - exp1) / (w * exp1) + V * spow(si, 2 - exp2) / (d * exp2)
    T = unit(derivative(pts, 0, loop))
    normal = unit(q - T * np.sum(q * T, -1, keepdims=True))
    S.surface(pts, mat, loop, True, n=normal, attr=attr)
    if trim is not None:
        for j in (0, sides // 2):
            S.line(pts[:, j], *trim, loop=loop, bias=0.0008)
    return pts
