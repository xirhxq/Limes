"""Procedural optical stage. World in metres, Z up. Angles in radians."""

import ctypes as C
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

BASE = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("UNA_WORK", str(BASE)))
DATA = Path(os.environ.get("UNA_DATA", str(WORK / "tmp" / "data")))
F = np.float32
INDEX = np.uint32
lib = C.CDLL(str(WORK / "bin/optics.dylib"))
ptr = C.c_void_p
integer = C.c_int
lib.frame.argtypes = [integer, integer, integer, ptr, integer, ptr, integer, ptr, ptr, integer, ptr, ptr]
lib.frame.restype = None
A = np.array
X, Y, Z = np.eye(3)
ORIGIN = np.zeros(3)
tau = 2 * pi
rad = pi / 180


def unit(a, axis=-1):
    return a / np.maximum(1.0e-10, np.linalg.norm(a, axis=axis, keepdims=True))


def sat(u):
    return np.clip(u, 0.0, 1.0)


def ramp(x, a=0.0, b=1.0):
    return sat((x - a) / (b - a))


def ease(x, a=0.0, b=1.0):
    u = ramp(x, a, b)
    return u * u * (3.0 - 2.0 * u)


def smoother(x, a=0.0, b=1.0):
    u = ramp(x, a, b)
    return u**3 * (10.0 + u * (6 * u - 15))


def gate(x, a, b, c, d):
    return ease(x, a, b) * ease(x, d, c)


def mix(a, b, t):
    return (1 - t) * a + t * b


def gm(a, b, t):
    return np.exp(mix(np.log(a), np.log(b), t))


def bell(x, a, w):
    return exp(-(((x - a) / w) ** 2))


def spow(x, p):
    return np.sign(x) * abs(x) ** p


@lru_cache(120)
def _smooth(keys):
    k, v = zip(*keys)
    return PchipInterpolator(k, v)


def track(x, *keys):
    return _smooth(keys)(min(max(x, keys[0][0]), keys[-1][0])).item()


def xyz(x=0.0, y=0.0, z=0.0):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def rot(axis, t):
    x, y, z = axis = unit(A(axis))
    return (
        cos(t) * np.eye(3)
        + (1.0 - cos(t)) * np.outer(axis, axis)
        + sin(t) * A([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    )


def Rx(a):
    return rot(X, a)


def Ry(a):
    return rot(Y, a)


def Rz(a):
    return rot(Z, a)


def ang(n):
    return np.arange(n) * (tau / n)


def circle(n, r=1, phase=0):
    a = ang(n) + phase
    return r * xyz(cos(a), sin(a))


def arc(q):
    return xyz(cos(q), sin(q))


def norm(a):
    return np.linalg.norm(a, axis=-1)


def f32(a):
    return np.ascontiguousarray(a, dtype=F)


def fromhex(s):
    return A(list(bytes.fromhex(s.lstrip("#")))) / 255.0


def rgb(s):
    return fromhex(s) if isinstance(s, str) else np.asarray(s)


def norm_color(s):
    return np.broadcast_to(rgb(s), 3)


def spectrum(stops, t):
    loc, colors = zip(*stops)
    a = np.stack([rgb(c) for c in colors])
    return np.stack([np.interp(t, loc, k) for k in a.T], -1)


def framing(n):
    n = unit(n)
    a = np.cross(Y if abs(n[1]) < 0.85 else Z, n)
    a = unit(a)
    b = np.cross(n, a)
    return np.stack([a, b, n], -1)


@lru_cache(256)
def indices(a, b, u, v):
    i, j = np.indices((a - 1 + int(u), b - 1 + int(v)), dtype=INDEX).reshape(2, -1)
    k = i * b + j
    second_index = ((i + 1) % a) * b + j
    m = i * b + (j + 1) % b
    n = ((i + 1) % a) * b + (j + 1) % b
    return np.concatenate([np.stack([k, second_index, m], -1), np.stack([second_index, n, m], -1)])


def derivative(p, i, loop=False):
    if loop:
        return np.roll(p, -1, axis=i) - np.roll(p, 1, axis=i)
    return np.gradient(p, axis=i)


def normals(p, u=False, v=False):
    return unit(np.cross(unit(derivative(p, 0, u)), unit(derivative(p, 1, v))))


def glass(through, thick=1.0, eta=1.48, rough=0.02, cast=1.0):
    return (*(-2 * np.log(np.maximum(0.006, rgb(through))) / thick), 0, eta, rough, thick, cast)


def pearl(s="fffffe", rough=0.25, spec=0.65, fill=0.0, cast=1.0):
    return (*norm_color(s) ** 2, 1, rough, spec, fill, cast)


def metal(s="d3d9e4", rough=0.1, gloss=0.85, cast=1.0):
    return (*norm_color(s) ** 2, 2, rough, gloss, 0, cast)


def lamp(s="ffffff", amp=1, rim=0):
    return (*norm_color(s) ** 2, 3, amp, rim, 0, 0)


def frost(s="ffffff", base=0.15, rim=0.74, p=2.8):
    return (*norm_color(s) ** 2, 4, base, rim, p, 0)


def paint(s="ffffff", shade=0, cast=0):
    return (*norm_color(s) ** 2, 6, shade, 0, 0, cast)


def tangent_frame(curve, guide=Z, closed=False):
    tan = unit(derivative(curve, 0, closed))
    a = unit(np.cross(tan, guide))
    b = unit(np.cross(a, tan))
    return tan, a, b


def segment(points, t):
    p = A(points)
    q = np.r_[0, np.cumsum(norm(np.diff(p, axis=0)))]
    return np.stack([np.interp(t * q[-1], q, k) for k in p.T], -1)


class Stage:
    def __init__(self, t, w=960, ss=1):
        self.t = float(t)
        self.w = int(w)
        self.h = int(w * 9 // 16)
        self.f = w / 1920.0
        self.ss = int(ss)
        self.vertices = []
        self.faces = []
        self.nv = 0
        self.mat = {}
        self.lines = []
        self.top = "f4f5fa"
        self.base = "fffefa"
        self.dark = 0.0
        self.grid = 1.0
        self.gain = 0.65
        self.light = A([-0.46, 0.56, 1.0])
        self.aperture = 0
        self.shadow = 1.0
        self.level = 0.0
        self.area = 10
        self.origin = ORIGIN
        self.soft = 1.0
        self.ink = 0.0
        self.disp = 0.0
        self.bloom = 0.16
        self.farblur = 0.0
        self.focus = 1.0
        self.noise = 2.4
        self.light_turn = 0.07 * t
        self.cam(ORIGIN, 5)

    def cam(self, target, width, elev=48, az=0, lens=1.65, offset=(0.0, 0.0), bank=0, orient=None):
        # width is the image width on the plane of focus, offset in frame units.
        if orient is not None:
            self.r, self.u, back = A(orient).T
            self.d = -back
        else:
            rotc = Rz(az * rad) @ Rx((90 - elev) * rad) @ Rz(bank * rad)
            self.r, self.u, back = rotc.T
            self.d = -back
        self.width = float(width)
        self.dist = width * lens
        self.center = target - width * offset[0] * self.r + width * offset[1] * self.u
        self.eye = self.center - self.dist * self.d

    def project(self, p):
        v = np.asarray(p) - self.eye
        a = v @ self.d
        k = self.w * self.dist / (self.width * np.maximum(0.00001, a))
        return xyz(self.w * 0.5 + (v @ self.r) * k, self.h * 0.5 - (v @ self.u) * k, a)

    def scale(self, p):
        return (
            self.w * self.dist / (self.width * np.maximum(0.00001, (np.asarray(p) - self.eye) @ self.d))
        )

    def mesh(self, p, n, tri, mat, attr=None):
        p = np.asarray(p)
        v = np.empty((*p.shape[:-1], 12), F)
        v[..., :3] = p
        v[..., 4:7] = n
        v[..., 3] = v[..., 7] = 0
        v[..., 8:] = 1.0
        if attr is not None:
            k = np.asarray(attr)
            v[..., 8 : 8 + k.shape[-1]] = k
        self.vertices.append(v.reshape(-1, 12))
        tex = tuple(mat)
        mi = self.mat.setdefault(tex, len(self.mat))
        face = np.empty((len(tri), 4), INDEX)
        np.add(tri, self.nv, out=face[:, :3])
        face[:, 3] = mi
        self.faces.append(face)
        self.nv += v.size // 12

    def surface(self, p, mat, u=False, v=False, n=None, attr=None, reverse=False):
        p = np.asarray(p)
        if n is None:
            n = normals(p, u, v)
        if reverse:
            n = -n
        self.mesh(p, n, indices(*p.shape[:2], u, v), mat, attr)

    def lathe(self, center, axis, profile, mat, n=48, attr=None, closed=False):
        # profile = (radius, z). End -> start across a bevel if closed.
        circle1 = circle(n) @ framing(axis).T
        r, z = A(profile).T
        p = center + r[None, :, None] * circle1[:, None, :] + z[None, :, None] * unit(axis)
        a = unit(A([r, z]).T - np.roll(A([r, z]).T, 1, axis=0))
        b = unit(a + np.roll(a, -1, axis=0))
        if not closed:
            b[0] = a[1]
            b[-1] = a[-1]
        N = circle1[:, None, :] * b[None, :, 1:] - unit(axis) * b[None, :, 0:1]
        self.surface(p, mat, True, closed, n=N, attr=attr)
        return p

    def ball(self, center, r, mat, n=28, orient=None, attr=None):
        R = norm_color(r)
        v = np.linspace(-pi / 2 + 0.00004, pi / 2 - 0.00004, max(6, n // 2) + 1)[None, :]
        u = ang(n)[:, None]
        dirs = xyz(cos(u) * cos(v), sin(u) * cos(v), sin(v))
        p = dirs * R
        nrm = unit(dirs / R)
        if orient is not None:
            p = p @ orient.T
            nrm = nrm @ orient.T
        self.surface(center + p, mat, True, n=nrm, attr=attr)

    def body(self, c, r, power, mat, n=40, orient=None, attr=None):
        a = ang(n)[:, None]
        b = np.linspace(-pi * 0.4999999, pi * 0.4999999, n // 2 + 1)[None, :]
        pos = xyz(
            spow(cos(a), power[0]) * spow(cos(b), power[1]),
            spow(sin(a), power[0]) * spow(cos(b), power[1]),
            spow(sin(b), power[1]),
        )
        N = xyz(
            spow(cos(a), 2 - power[0]) * spow(cos(b), 2 - power[1]),
            spow(sin(a), 2 - power[0]) * spow(cos(b), 2 - power[1]),
            spow(sin(b), 2 - power[1]),
        )
        pos = pos * r
        N = unit(N / r)
        if orient is not None:
            pos = pos @ orient.T
            N = N @ orient.T
        self.surface(c + pos, mat, True, n=N, attr=attr)

    def tube(self, curve, r, mat, n=12, loop=False, guide=Z, attr=None):
        curve = A(curve)
        r = A(r)
        if r.ndim:
            r = r[:, None, None]
        tv, a, b = tangent_frame(curve, guide, loop)
        ang1 = ang(n)[None, :, None]
        N = a[:, None, :] * cos(ang1) + b[:, None, :] * sin(ang1)
        self.surface(curve[:, None, :] + N * r, mat, loop, True, n=N, attr=attr)

    def bevel(self, c, axis, r, h, mat, n=42, bevel=0.14, mid=0.0):
        b = bevel * min(r, h)
        z = h * 0.5
        p = [
            (mid, -z),
            (r - 1.1 * b, -z),
            (r - 0.28 * b, -z + 0.28 * b),
            (r, -z + b),
            (r, z - b),
            (r - 0.28 * b, z - 0.28 * b),
            (r - 1.1 * b, z),
            (mid, z),
        ]
        if mid > 0:
            p.extend([(mid - b, z - b), (mid - b, b - z)])
        return self.lathe(c, axis, p, mat, n, closed=mid > 0)

    def cylinder(self, a, b, r, mat, n=24, bevel=0.14):
        return self.bevel((a + b) * 0.5, b - a, r, norm(b - a), mat, n, bevel)

    def lineseg(
        self, p, q, c, width=1, alpha=1, c2=None, width2=None, alpha2=None, on=False, screen=False, bias=0
    ):
        if screen:

            def pp(v):
                v = np.asarray(v)
                return xyz(v[..., 0] * self.f, v[..., 1] * self.f, -1.0)

            a, b = pp(p), pp(q)
        else:
            a = self.project(p)
            b = self.project(q)
            if on:
                a[..., 2] = -1
                b[..., 2] = -1
            else:
                a[..., 2] -= bias
                b[..., 2] -= bias
        n = int(np.broadcast_shapes(a.shape[:-1], b.shape[:-1])[-1]) if a.ndim > 1 or b.ndim > 1 else 1
        out = np.empty((n, 4, 4), F)
        out[:, 0, :3] = a
        out[:, 1, :3] = b
        out[:, 0, 3] = np.asarray(width) * self.f
        out[:, 1, 3] = np.asarray(width2 if width2 is not None else width) * self.f
        out[:, 2, :3] = rgb(c)
        out[:, 3, :3] = rgb(c2 if c2 is not None else c)
        out[:, 2, 3] = alpha
        out[:, 3, 3] = alpha2 if alpha2 is not None else alpha
        if not screen and not on:
            good = (out[:, 0, 2] > 0.001) & (out[:, 1, 2] > 0.001)
            if not np.all(good):
                out = out[good]
        self.lines.append(out)

    def line(self, p, c, width=1, alpha=1, loop=False, on=False, screen=False, bias=0):
        if len(p) < 2:
            return
        p = np.asarray(p)
        c = rgb(c)

        def pair(x, n):
            if np.ndim(x) <= n:
                return x, x
            if loop:
                return x, np.roll(x, -1, axis=0)
            return x[:-1], x[1:]

        a, b = pair(p, 0)
        c, d = pair(c, 1)
        w, r = pair(width, 0)
        k, right_opacity = pair(alpha, 0)
        self.lineseg(a, b, c, w, k, d, r, right_opacity, on, screen, bias)

    def strips(self, p, c, width, alpha, loop=False, **kw):
        n, m = p.shape[:2]

        def endpoints(v, channel=False):
            v = np.asarray(v)
            if v.ndim <= int(channel):
                return v, v
            tail = (3,) if channel else ()
            k = np.broadcast_to(v, (n, m) + tail)
            return (
                (k if loop else k[:, :-1]).reshape((-1,) + tail),
                (np.roll(k, -1, axis=1) if loop else k[:, 1:]).reshape((-1,) + tail),
            )

        a, b = endpoints(p, True)
        d, e = endpoints(rgb(c), True)
        w, h = endpoints(width)
        u, v = endpoints(alpha)
        self.lineseg(a, b, d, w, u, e, h, v, **kw)

    def dot(self, p, c, width, alpha=1, **kw):
        self.lineseg(p, p, c, width, alpha, **kw)

    def ring(self, center, r, c, width=1, alpha=1, orient=None, a=0, b=tau, n=140, **kw):
        pts = arc(np.linspace(a, b, n)) * r
        if orient is not None:
            pts = pts @ orient.T
        self.line(pts + center, c, width, alpha, **kw)

    def render(self):
        cfg = f32(
            [
                [*self.eye, self.dist],
                [*self.r, self.width],
                [*self.u, self.grid],
                [*self.d, self.t],
                [*rgb(self.top), self.gain],
                [*rgb(self.base), self.dark],
                [*self.light, self.aperture],
                [*self.origin[:2], self.level, self.shadow],
                [self.ink, self.disp, self.bloom, 0],
                [cos(self.light_turn), sin(self.light_turn), self.area, self.soft],
                [self.farblur, self.focus, self.noise, 0],
            ]
        )

        def cat(xs):
            return np.concatenate(xs) if xs else np.empty(0, F)

        verts = cat(self.vertices)
        faces = cat(self.faces)
        mats = f32(list(self.mat))
        lines = cat(self.lines)
        buf = np.empty((self.h, self.w, 3), dtype=np.uint8)
        pointers = [m.ctypes.data for m in (cfg, verts, faces, mats, lines, buf)]
        a, b, c, d, e, f = pointers
        lib.frame(self.w, self.h, self.ss, a, len(verts), b, len(faces), c, d, len(lines), e, f)
        return buf


@lru_cache(12)
def data(key):
    return json.loads((DATA / (key + ".json")).read_bytes())


class Flight:
    def __init__(self, key):
        self.d = data(key)
        self.p, self.v, self.t = map(lambda k: np.array(self.d[k]), ("pos", "vel", "times"))
        self.a = self.d.get("a_max")
        self.n = self.d["N"]
        self.fit = CubicHermiteSpline(self.t, self.p, self.v, axis=0)

    def __call__(self, t, d=0):
        return self.fit(np.clip(t, 0.0, self.t[-1]), nu=d)
