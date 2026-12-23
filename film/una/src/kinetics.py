"""Flight tracks, engraved velocity wakes and flux. The model, the
trajectory and the target field each have a distinct visual vocabulary."""

from functools import lru_cache

import numpy as np
from numpy import cos, exp, pi, sin

from cine import WHITE, span
from craft import quad
from stage import (
    ORIGIN,
    A,
    Rx,
    Ry,
    Rz,
    Z,
    ang,
    arc,
    circle,
    derivative,
    framing,
    gate,
    glass,
    lamp,
    mix,
    rgb,
    spectrum,
    unit,
    xyz,
)

COOL = "344ae4"
ROYAL = "6a4be6"
MINT = "00a9ab"
EMBER = "ff7906"
SOFT = "#777fac"


def tinted(dye, w=0.7):
    return mix(rgb(dye), rgb("ffffff"), 1.0 - w)


def projectors(S, pts, on, color, ground=0):
    if not np.any(on > 0.004):
        return
    p0 = pts.copy()
    p0[:, 2] = ground
    L = span(41)[None, :, None]
    p = mix(p0[:, None, :], pts[:, None, :], L)
    alpha = (0.26 + 0.46 * L[0, :, 0]) * on[:, None]
    S.strips(p, color[:, None, :], 1.12, alpha * np.where(np.arange(41) % 4 < 2, 0.63, 0.0))
    S.dot(p0, color, 6.0, on * 0.85)
    ring = p0[:, None, :] + 0.13 * circle(35)
    S.strips(ring, color[:, None, :], 1.12, 0.56 * on[:, None], True)


def cast(
    S, pts, vel, color, t, weight=1.0, scale=1.0, style=0.64, level=-1.0, project=0, normal=None, bright=0
):
    """Models are illustrative and uniformly sized within each group.
    Precision is in the centres. Attitude and rotor phase are cosmetic."""
    n = len(pts)
    index = np.arange(n)
    show = np.broadcast_to(np.asarray(weight), n)
    scl = np.broadcast_to(np.asarray(scale), n)
    dtype = np.broadcast_to(rgb(color), (n, 3)).copy()
    if level >= 0 and project > 0.001:
        projectors(S, pts, show * project, dtype, level)
    normal = unit(mix(-S.d, Z, 0.28)) if normal is None else normal
    W = framing(normal)
    halo = arc(ang(72)) @ W.T
    for j, p in enumerate(pts):
        a = show[j]
        if a < 0.005:
            continue
        dye = dtype[j]
        size = scl[j]
        v = vel[j]
        q = (
            Rz(0.031 * t + 0.571 * j)
            @ Rx(-0.1 + 0.027 * cos(t * 4.0 + j) + 0.07 * v[1])
            @ Ry(0.08 * np.tanh(v[0]))
        )
        quad(
            S,
            p,
            q,
            t=t + 0.033 * j,
            accent=dye,
            scale=size * a,
            plates=0.0,
            speed=10.8,
            style=style,
            id=j,
            detail=0 if S.scale(p) * size / S.f < 315 else 1,
        )
    # A single contemporary rotor mark on every vehicle. The gap before
    # the clock hand gives direction even in a briefly held frame.
    r = 0.295 * scl * show
    main = pts[:, None] + r[:, None, None] * halo
    S.strips(main, dtype[:, None, :], 1.96 + bright, show[:, None] * 0.96, True)
    S.strips(
        pts[:, None] + 1.146 * r[:, None, None] * halo,
        dtype[:, None, :],
        0.91,
        0.443 * show[:, None],
        True,
    )
    ang0 = 1.61 * t + index * 2.211
    theta = ang0[:, None] + span(21)[None, :] * 1.16
    a = pts[:, None] + r[:, None, None] * (arc(theta) @ W.T)
    S.strips(a, dtype[:, None, :], 1.58 + 2.74 * span(21), show[:, None])
    S.dot(a[:, -1], dtype, 5.7, show)
    S.dot(a[:, -1], rgb("fffffe"), 2.0, show * 0.96)
    if bright > 0.002:
        S.dot(pts, rgb("ffffff"), 6.8, show * bright)


def path_tracks(
    S,
    f,
    sim,
    seconds,
    dyes,
    amount=1.0,
    strength=1.0,
    samples=93,
    mask=None,
    delta=ORIGIN,
    rib=0.044,
    veil=0.2,
    filaments=3,
    ages=None,
):
    if sim < 0.001 or seconds < 0.001 or np.max(amount) < 0.0001:
        return
    age = span(samples)
    t0 = sim - age * min(sim, seconds)
    ctr = f(t0).transpose(1, 0, 2).copy()
    if mask is not None:
        ctr = ctr[mask]
    ctr += delta
    n = len(ctr)
    color = np.broadcast_to(rgb(dyes), (n, 3)).copy()
    opacity = np.broadcast_to(np.asarray(amount), n)[:, None]
    color = color[:, None]
    rr = np.asarray(ages(t0) if ages is not None else (1.0 - age) ** 1.18)
    alpha = opacity * rr
    vec = unit(derivative(ctr, 1))
    # Use a screen-facing cross section on each measured 3D polyline, so
    # even an almost vertical acceleration reads as a luminous hairline.
    b = unit(np.cross(vec, S.d))
    spread = b * (rib * (0.93 + 0.33 * age**0.47))[None, :, None]
    S.strips(ctr, color, 7.0 * strength, alpha * veil)
    S.strips(ctr, color, 2.35 * strength, alpha * 0.96)
    if filaments > 0:
        for sign in [-1, 1]:
            S.strips(ctr + sign * spread, color, 1.1 * strength, alpha * 0.79)
    if filaments > 2:
        S.strips(ctr + 0.53 * spread, "ffffff", 1.13 * strength, alpha * 0.84)
        S.strips(ctr - 0.4 * spread, tinted(color, 0.71), 0.79 * strength, alpha * 0.52)


def beacon(S, c, r, R, t, on, color=EMBER):
    if on < 0.003:
        return
    S.ball(c, r * on, glass(tinted(color, 0.87), 1.9 * r, 1.48, 0.016, 0.71), 64)
    S.ball(c + 0.15 * r * R[:, 2], 0.34 * r * on, lamp(tinted(color, 0.72), 1.83, 0.68), 25)
    for j in range(3):
        u = (t * 0.74 + j / 3) % 1
        S.ring(c, r * (1.0 + 2.5 * u), color, 1.8, gate(u, 0, 0.21, 0.46, 1.0) * on, R, n=97)
    collar = R @ Rz(0.71 * t)
    S.ring(c, 1.43 * r, color, 1.8, on * 0.74, collar)
    q = arc(ang(6)) @ collar.T
    S.lineseg(c + q * (1.56 * r), c + q * 1.89 * r, color, 1.37, on * 0.76)
    S.dot(c + 1.43 * r * q, color, 4.0, on)


def flux(
    S, c, Q, r, sigma, rate, dye, amount, t, glassline=0.78, arrows=1.0, precision=1.0, accent=EMBER
):
    if amount < 0.001:
        return
    # A Gaussian tube is sampled on meridians about its circular ridge.
    # The tangential field is shown by dashes and by tapering, moving
    # streamlines. Counter-rotation follows the signed swirl of the case.
    cl = rgb(dye)
    axis = Q[:, 2]
    A0 = ang(196)[None, :]
    w = ang(32)[:, None]
    d = arc(A0) @ Q.T
    rc = r + 0.72 * sigma * cos(w)
    h = 0.72 * sigma * sin(w)
    p = c + rc[..., None] * d + h[..., None] * axis
    side = 0.32 + 0.68 * np.abs((cos(w)[..., None] * d + sin(w)[..., None] * axis) @ S.d)
    S.strips(p, cl, 0.94, amount * (0.075 + 0.172 * (1.0 - side)), True)
    S.strips(p[:, ::6, :].transpose(1, 0, 2), cl, 0.85, amount * 0.23, True)
    # Thin continuous core, outer contour doublet and ribbon of moving arrows.
    theta = ang(277)
    u = arc(theta) @ Q.T
    if glassline > 0.005:
        S.tube(
            c + r * u,
            0.062 * amount * glassline,
            glass(tinted(dye, 0.82), 0.117, 1.461, 0.021, 0.41),
            14,
            True,
            guide=axis,
        )
        for q in (-1, 1):
            S.tube(
                c + (r + 0.147 * q) * u,
                0.018 * amount * glassline,
                glass(tinted(dye, 0.71), 0.035, 1.46, 0.014, 0.19),
                7,
                True,
                guide=axis,
            )
    S.line(c + r * u, cl, 1.94, amount * 0.8, True)
    for sign in (-1.0, 1.0):
        S.line(c + (r + sign * 0.139) * u, cl, 1.0, amount * 0.53, True)
    n = 66
    j = np.arange(n)[:, None]
    f = span(73)[None, :]
    d0 = (0.17 + 0.73 * (0.5 + 0.5 * sin(j * 2.451))) * sigma
    gate0 = exp(-0.5 * (d0 / (2.2 * sigma)) ** 2)
    ra = r + d0 * cos(4.078 * j)
    z = d0 * sin(4.078 * j)
    a = (
        2.4025 * j
        + ((t * rate) * gate0 - (1 - f) * (0.55 + 1.42 * (0.5 + 0.5 * cos(j * 1.37))) * np.sign(rate))
        / ra
    )
    fil = c + xyz(ra * cos(a), ra * sin(a), z) @ Q.T
    dye2 = mix(tinted(dye), rgb(accent), (0.5 + 0.5 * sin(j * 1.79))[..., None] ** 8)
    S.strips(fil, dye2, 0.91 + 0.95 * f**3, (0.13 + 0.61 * f**1.5) * amount * f**0.41)
    S.dot(fil[::3, -1], dye2[::3, 0], 2.95, amount * 0.93)
    if arrows < 0.003:
        return
    count = 7 if r > 2.25 else 5
    a = ang(count) + t * rate / r
    rr = r + sigma * 1.04
    q = span(31)[None, :]
    v = a[:, None] - 0.32 * np.sign(rate) * (1.0 - q)
    band = c + rr * arc(v) @ Q.T
    S.strips(band, cl, (1.0 + 2.6 * q) * precision, q * arrows * amount)
    head = c + rr * arc(a) @ Q.T
    tang = arc(a + pi / 2) @ Q.T * np.sign(rate)
    for off in [-0.08, 0.08]:
        S.lineseg(head, head - 0.139 * tang + off * arc(a) @ Q.T, cl, 2.67 * precision, arrows * amount)


@lru_cache(1)
def lattice():
    return np.stack(
        np.meshgrid(
            np.linspace(-5.75, 5.75, 18),
            np.linspace(-5.75, 5.75, 18),
            np.linspace(0.32, 6.08, 9),
            indexing="ij",
        ),
        -1,
    ).reshape(-1, 3)


def clouds(S, t, factors, fields, weight=0.88):
    # All samples occupy this same 12 × 12 × 6.4 m domain. The field
    # first becomes two, then uniform, then a moving target. The fly-out
    # between lattices is a visual interpolation of density samples.
    if weight < 0.0005:
        return
    cloud = lattice()
    k = np.arange(len(cloud))
    pn = np.zeros_like(cloud)
    col = np.zeros_like(cloud)
    rng = np.random.default_rng(1272)
    s = rng.normal(size=(len(k), 2)) * 0.41
    ph = ang(len(k))
    for j, (amount, field) in enumerate(zip(factors, fields)):
        if amount <= 0:
            continue
        if field is None:
            pn += amount * cloud
            col += amount * spectrum([(0, "4033b5"), (0.5, "5f98dc"), (1, "16a9be")], cloud[:, 2] / 6.4)
            continue
        if len(fields) == 5 and j in (1, 2):
            amount = amount * (k % 2 == j - 1)[:, None]
        c, Q, r, sigma, rate, dye = field
        radius = r + sigma * s[:, 0]
        ang0 = ph + rate * t / radius
        p = c + xyz(radius * cos(ang0), radius * sin(ang0), sigma * s[:, 1]) @ Q.T
        pn += amount * p
        col += amount * rgb(dye)
    v = 0.5 + 0.5 * sin(t * 2.8 + np.sum(cloud * A([0.92, 0.13, 1.14]), axis=-1))
    size = np.clip((S.scale(pn) / S.f / 83) ** 0.41, 0.71, 3.7)
    S.dot(pn, col, (1.51 + 1.95 * v) * size, weight * (0.42 + 0.54 * v))
    S.dot(pn[::13], col[::13], 4.33 + 2.51 * v[::13], weight * (0.28 + 0.46 * v[::13]))
    S.dot(pn[::13], WHITE, 1.58 + v[::13], weight * 0.95)
