"""Mechanisms and air. All timings in seconds. No recorded film effects."""

import numpy as np
from numpy import pi

from pit import SR, buf, clock, gate, noise, smooth, tau
from tune import hz


def drift(orch, sec, a, left, right, vel=1.0, send=0.21, curve=None):
    u = np.linspace(0.0, 1.0, len(a)) if curve is None else curve
    x = left + (right - left) * smooth(u, 0.0, 1.0)
    stereo = np.column_stack([a * np.sqrt(1.0 - x), a * np.sqrt(1.0 + x)])
    orch.mix("mechanism", sec, stereo, 0.0, vel, send)


def swish(orch, sec, before, after, power, left=-0.7, right=0.65, freq=0.8, lift=0.0, air=0.47):
    t = clock(before + after)
    u = t - before
    p = smooth(t, 0.0, before)
    fall = smooth(u, 0.0, after)
    w = np.where(u < 0, p**2, (1.0 - fall) ** 2)
    near = np.exp(-((u / (0.052 + 0.092 * after)) ** 2))
    lo = noise(len(t), 42 * freq, 193 * freq)
    mid = noise(len(t), 195 * freq, 1072 * freq)
    hiss = noise(len(t), 1230 * freq, 9660 * freq)
    wash = 0.69 * lo + 0.29 * mid + air * (0.24 * hiss + 0.19 * mid) * (0.28 + near)
    d = 1.0 + lift * (p - 0.66 * fall) + 0.37 * near - 0.44 * smooth(u, -0.063, 0.094)
    v = tau * np.cumsum(123 * freq * d) / SR
    wash += 0.34 * np.sin(v) * p + 0.081 * np.sin(4.02 * v) * near
    drift(
        orch,
        sec - before,
        wash * w,
        left,
        right,
        0.037 * power,
        0.405,
        smooth(u, -0.6 * before, 0.67 * after),
    )


def spin(orch, start, duration, hz1, hz2, level, left, right, acc=0.3, drop=0.34):
    t = clock(duration)
    b = smooth(t, 0.0, duration)
    # Unsynchronised blade passages. Pitch bends gently with camera speed.
    for i in range(4):
        u = hz1 + (hz2 - hz1) * b
        w = u * (
            1.0 + 0.0062 * i + 0.022 * np.sin(t * 7 + i * 1.72) + 0.008 * np.cos(15.6 * t + i * 4.21)
        )
        phase = tau * np.cumsum(w) / SR + i * 0.7
        air = noise(len(t), 149, 1908)
        a = (
            0.49 * np.sin(phase)
            + 0.14 * np.sin(2 * phase)
            + 0.063 * np.cos(3 * phase)
            + 0.026 * np.sin(7 * phase + 0.061 * np.sin(5 * t))
            + 0.38 * air * (0.72 + 0.37 * np.sin(phase))
        )
        pan = (-1.0) ** i * 0.12
        drift(orch, start, a * gate(t, acc, drop), left + pan, right + pan, level * 0.012, 0.36)


def tap(orch, sec, midi, pan, vel, span=0.124, soft=0.7):
    t = clock(span)
    phase = hz(midi) * tau * t
    a = 0.51 * np.sin(phase) + 0.38 * np.sin(1.523 * phase + 0.24) + 0.14 * np.sin(3.932 * phase)
    a *= np.exp(-4.1 * t / span)
    a += noise(len(t), 570.0, 5640.0) * soft * np.exp(-614.0 * t)
    orch.mix("mechanism", sec - 0.001, a * gate(t, 0.0008, span * 0.31), pan, 0.117 * vel, 0.49)


def shimmer(orch, sec, duration, base, level, side=1.0):
    t = clock(duration)
    # A bowed glass edge. Each partial follows a different slow beat.
    for k in range(2):
        x = hz(base) * tau * t
        ph = 0.147 * np.sin(5 * t) + 0.171 * np.sin(7.4 * t + k * 0.59)
        a = np.zeros(len(t))
        for j, v in enumerate([1.0, 2.001, 3.006, 4.008, 6.01, 8.43]):
            a += (
                np.sin(v * x * (1.0 + k * 0.00083) + ph * v + 0.74 * j)
                * (0.71 + 0.29 * np.cos(t * (0.81 + 0.31 * j) + k))
                / (v**0.94)
            )
        env = gate(t, 0.33 * duration, 0.46 * duration)
        drift(
            orch, sec, a * env, (k * 2 - 1) * 0.52 * side, (k * 2 - 1) * 0.87 * side, 0.025 * level, 0.91
        )


def breath(orch, t0, dur, f1, f2, vel, left, right):
    t = clock(dur)
    x = noise(len(t), f1, f2) * gate(t, 0.79 * dur, 0.204 * dur)
    drift(orch, t0, x, left, right, 0.014 * vel, 0.68)


def beat(o, sec, stretch, level, left, right, hi=1.0):
    # Air shed by a leading edge and the softer reverse stroke.
    for i in range(2):
        dur = stretch * (0.66 - i * 0.14)
        u = clock(dur)
        phase = u / dur
        p = smooth(phase, 0.0, 0.32) * (1.0 - smooth(phase, 0.38, 1.0))
        flutter = np.sin(phase * 48.0 + np.sin(phase * 4.0) * 2.38)
        plume = noise(len(u), 183 * hi, 920 * hi) * (0.46 + 0.096 * flutter)
        plume += noise(len(u), 1372 * hi, 8979 * hi) * (0.29 + 0.081 * flutter)
        bed = noise(len(u), 56.0, 207.0)
        wing = plume * p**1.67 + 0.62 * bed * p**2.42
        drift(o, sec + stretch * (0.39 * i - 0.19), wing, left, right, level * (0.034 - i * 0.016), 0.48)


def mapped(o):
    """The three station registers and the voxel clock drive tiny notes.
    Combine simultaneous returns to avoid replacing the music with noise."""
    import discover as maze
    import memory as m

    s = np.linspace(60.53, 69.44, 951)
    times = [m.patrol_second(x) for x in s]
    for j, (readings, c) in enumerate(zip(m.LEVELS.T, m.SITES)):
        rises = np.where(np.diff(readings) > 0.0071)[0] + 1
        last = -10.0
        for i in rises:
            timestamp = np.interp(m.PATROL.t[i], times, s)
            if timestamp - last < 0.347:
                continue
            last = timestamp
            n = (74, 81, 69)[j]
            side = c[0] / 6.0
            power = min(0.68, 0.28 + float(readings[i]) * 0.65)
            tap(o, timestamp, n, side, power, 0.244, 0.57)
            o.glass(timestamp + 0.057, n + 12, 0.41 * power, side, 0.985, 0.39)
    v, d, _, _, _, _, distance = maze.pattern()
    screen = np.linspace(70.91, 83.25, 1401)
    sim = [maze.clock(x) for x in screen]
    first = 70.38 + 0.16 * distance
    onset = np.where(d == 0, first, np.interp(d, sim, screen)) + 0.054
    key = np.floor((onset - 70) * 26).astype(int)
    for k in np.unique(key):
        mask = key == k
        arrivals = v[mask]
        c = np.mean(arrivals, axis=0)
        moment = np.mean(onset[mask])
        seq = (62, 64, 65, 69, 72, 74, 76, 77, 81, 86)
        n = seq[np.clip(round(c[2] * 1.076 + c[0] * 0.29 + 2.1), 0, 9)]
        size = min(1.0, np.sqrt(len(arrivals)) * 0.236)
        side = np.clip((c[0] + 0.19 * c[1]) / 5.0, -0.78, 0.78)
        tap(o, moment, n + 12, side, 0.275 * size + 0.102, 0.071 + 0.086 * size, 0.43)
        if size > 0.491:
            tap(o, moment + 0.01, n, -0.37 * side, 0.37 * size, 0.122, 0.34)
            o.glass(moment + 0.027, n, 0.18 * size, side, 0.532, 0.614)
    from reunion import FRESH, IN, LOST, OUT, T_A, T_B, WING

    for j, (t, agents, s) in enumerate([(T_A, LOST, OUT), (T_B, FRESH, IN)]):
        # Pitch fans inward at the first event and outward at the second.
        xy = WING(s)[agents, :2]
        for i, u in enumerate(np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))):
            n = ([81, 77, 76, 74, 69, 62], [50, 57, 62, 64, 66, 69, 76, 81])[j][i]
            pan = xy[u, 0] / 5.2
            dt = 0.063 * (i - 2) * (1.0 + 0.04 * i)
            tap(o, t + dt, n, pan, 0.48, 0.249, 0.23)
            o.glass(t + dt + 0.02, n + 0.01, 0.29, pan, 1.63, 0.67)


def mechanics(orch):
    orch.channels["mechanism"] = buf()
    # The microscopic sounds of a wing become the rotor pulse.
    for t, a, v, left, right in [
        (0.53, 1.17, 0.43, -0.55, 0.26),
        (2.13, 1.37, 0.65, -0.62, 0.43),
        (3.77, 1.1, 0.73, 0.42, -0.37),
        (4.87, 0.72, 0.92, -0.3, 0.77),
        (5.86, 0.55, 0.51, -0.7, 0.81),
        (6.62, 0.5, 0.31, -0.53, 0.49),
    ]:
        beat(orch, t, a, v, left, right)
    breath(orch, 0.0, 4.32, 532, 7120, 0.18, -0.38, 0.53)
    shimmer(orch, 0.56, 3.66, 81, 0.26)
    swish(orch, 5.54, 1.25, 1.41, 0.731, -0.69, 0.53, 0.82, 0.33, 0.9)
    for i in range(17):
        pan = 0.71 * np.sin(3.42 * i)
        beat(
            orch,
            5.94 + i * 0.536 + 0.129 * np.sin(i * 0.98),
            0.54 + 0.12 * np.cos(i * 0.57),
            0.204 + 0.084 * np.sin(i * 1.6),
            pan,
            -pan,
            1.24,
        )
    for a, b, c in [(7.32, 0.63, -0.56), (9.29, -0.58, 0.58), (10.98, 0.38, -0.61), (13.96, -0.68, 0.63)]:
        swish(orch, a, 1.38, 1.33, 0.45, b, c, 1.02, 0.27, 0.84)
    shimmer(orch, 14.19, 3.87, 76, 0.42)
    for j in range(3):
        swish(
            orch,
            15.087 + j * 0.448,
            0.938,
            0.96,
            0.58,
            (-1.0) ** j * 0.637,
            (-1.0) ** (j + 1) * 0.73,
            0.73 + j * 0.17,
            0.45 + j * 0.2,
            0.97,
        )
    breath(orch, 15.76, 1.4, 1560.0, 11340.0, 0.87, 0.63, -0.09)
    shimmer(orch, 16.644, 3.993, 69, 0.68)
    for i, n in enumerate([74, 76, 81]):
        tap(orch, 16.44 + 0.29 * i, n, -0.31 + 0.32 * i, 0.66, 0.227, 0.23)
    swish(orch, 20.68, 1.21, 0.537, 0.96, 0.71, -0.16, 0.54, 1.21)
    swish(orch, 21.31, 0.77, 0.53, 1.13, -0.46, 0.19, 1.48, 0.57, 0.842)
    for j, n in enumerate([86, 81, 76, 69]):
        tap(orch, 21.36 + 0.172 * j, n, 0.237 * (-1.0) ** j, 0.641, 0.251, 0.41)
    spin(orch, 21.22, 6.4, 34, 171, 0.739, 0.32, -0.17, 1.37, 1.53)
    swish(orch, 23.18, 0.697, 0.86, 0.61, 0.36, -0.32, 1.33)
    swish(orch, 25.04, 0.728, 0.63, 0.56, -0.61, 0.49, 0.72)
    swish(orch, 27.24, 1.245, 0.49, 1.21, -0.63, 0.55, 0.63, 1.36)
    for j in range(18):
        x = 0.237 + 0.5 * np.cos(tau * j / 18)
        tap(
            orch,
            27.79 + j * 0.055,
            [74, 76, 81, 84, 86, 88][j % 6],
            x,
            0.27 + 0.177 * (j % 6 == 0),
            0.13,
            0.41,
        )
    shimmer(orch, 28.26, 3.92, 69, 0.56)
    swish(orch, 31.886, 0.83, 1.25, 0.96, 0.54, -0.62, 0.87, 0.42)
    spin(orch, 32.51, 4.8, 139.0, 92.0, 0.43, 0.12, -0.29, 1.69, 1.88)
    for i in range(2):
        swish(
            orch,
            36.84 + i * 0.21,
            1.24,
            1.07,
            0.751,
            0.0,
            (-1.0) ** i * 0.82,
            0.679 + i * 0.52,
            0.17 + i * 0.55,
            0.82,
        )
        tap(orch, 37.1 + i * 0.193, 62 + i * 7, (-1.0) ** i * 0.74, 0.867, 0.23, 0.48)
    spin(orch, 39.46, 3.27, 101.0, 189.0, 1.06, 0.653, -0.451, 1.41, 0.58)
    swish(orch, 40.81, 0.76, 0.62, 0.91, -0.61, 0.68, 1.18, -0.17, 0.94)
    swish(orch, 41.619, 1.09, 0.62, 1.42, 0.65, -0.71, 0.47, 0.81, 0.81)
    for j in range(18):
        tap(
            orch,
            41.96 + j * 0.0473,
            [69, 74, 76, 79, 81, 86][j % 6],
            (j % 6 - 2.5) / 4.0,
            0.41,
            0.161,
            0.26,
        )
    swish(orch, 45.35, 1.12, 1.18, 0.86, -0.48, 0.63, 0.75, 0.65)
    shimmer(orch, 46.21, 3.76, 74, 0.634)
    swish(orch, 49.485, 1.23, 0.56, 1.16, 0.55, -0.48, 0.69, 1.02)
    breath(orch, 49.81, 1.68, 854, 9689, 0.411, -0.5, 0.66)
    tap(orch, 50.03, 81, 0.14, 0.67, 0.32, 0.218)
    # A travelling wave passes across the remembered field.
    swish(orch, 51.56, 0.812, 1.31, 0.64, -0.49, 0.67, 0.947, 0.22)
    for j in range(12):
        tap(
            orch, 51.754 + 0.094 * j, [62, 69, 76, 81][j % 4], 0.63 * np.cos(j * 0.786), 0.29, 0.221, 0.12
        )
    shimmer(orch, 53.71, 3.76, 81, 0.28)
    swish(orch, 56.46, 1.57, 1.34, 0.385, 0.56, -0.53, 0.97, 0.69)
    swish(orch, 59.3, 1.168, 1.12, 0.82, -0.45, 0.65, 0.59, 0.571)
    tap(orch, 60.44, 62, 0.146, 0.651, 0.24, 0.37)
    shimmer(orch, 61.72, 4.95, 74, 0.27)
    swish(orch, 65.84, 1.34, 0.96, 0.36, 0.64, -0.56, 1.32, 0.12)
    swish(orch, 69.93, 1.17, 0.74, 0.86, 0.44, -0.48, 1.12, 1.21, 0.87)
    shimmer(orch, 70.04, 1.96, 81, 0.54)
    mapped(orch)
    swish(orch, 73.83, 1.35, 0.96, 0.61, 0.43, -0.27, 0.65, 0.71)
    spin(orch, 76.59, 4.49, 86.0, 157.0, 0.763, -0.54, 0.36, 1.46, 1.28)
    swish(orch, 78.473, 0.91, 0.64, 1.03, -0.73, 0.49, 0.58, 1.31, 0.76)
    swish(orch, 79.435, 0.71, 0.69, 0.824, 0.36, -0.62, 1.51, 0.22)
    swish(orch, 81.91, 1.32, 1.07, 0.79, -0.59, 0.48, 0.75, -0.25)
    for j in range(3):
        t = 83.69 + j * 0.377
        swish(orch, t, 0.71, 0.44, 0.741, -0.03, 0.68 * np.cos(j * 2.01), 0.86, 0.97)
        tap(orch, t + 0.08, 62 + j * 7, 0.68 * np.cos(j * 2.01), 0.77, 0.24, 0.97)
    shimmer(orch, 84.17, 2.87, 69, 0.53)
    spin(orch, 88.32, 5.32, 94.0, 156.0, 0.72, -0.54, 0.39, 2.33, 0.81)
    spin(orch, 91.67, 4.12, 152.0, 83.0, 0.77, 0.59, -0.36, 0.6, 1.37)
    swish(orch, 91.54, 1.53, 0.72, 1.29, 0.72, -0.61, 0.62, 0.59)
    swish(orch, 92.171, 0.56, 0.51, 1.32, -0.72, 0.83, 1.49, -0.16, 0.95)
    swish(orch, 93.09, 0.81, 0.74, 1.113, -0.68, 0.39, 0.78, -0.1, 0.95)
    swish(orch, 95.86, 1.35, 0.51, 0.84, 0.37, -0.53, 0.67, 0.46)
    shimmer(orch, 95.63, 2.59, 71, 0.61)
    breath(orch, 96.61, 1.24, 1210, 14200, 0.571, -0.42, 0.73)
    swish(orch, 97.88, 0.61, 0.59, 0.73, -0.23, 0.4, 0.54)
    shimmer(orch, 98.0, 2.64, 76, 0.48)
    swish(orch, 100.8, 0.86, 0.73, 0.82, 0.74, -0.49, 0.84, -0.41)
    swish(orch, 101.59, 0.67, 1.17, 0.58, -0.53, 0.34, 1.17, -0.23)
    swish(orch, 103.57, 0.972, 0.75, 0.871, -0.08, 0.69, 0.73, 1.123, 0.79)
    shimmer(orch, 103.527, 3.16, 81, 0.58)
    swish(orch, 107.644, 1.41, 0.839, 1.014, 0.541, -0.641, 0.64, 0.94)
    braking(orch)
    starlight(orch)


def braking(orch):
    # The original two rim sounds are locked to the same sample in both films.
    swish(orch, 110.55, 1.11, 0.95, 0.81, -0.68, 0.39, 0.69, 0.13)
    spin(orch, 110.03, 6.99, 75.0, 111.0, 0.46, -0.2, 0.18, 1.19, 1.16)
    # Thirteen simultaneous stop-curve samples, mapped to a pair of gestures.
    for j in range(2):
        for k in range(13):
            f = k / 12
            tap(
                orch,
                111.272 + 2.705 * j + 0.682 * (1.0 - (1.0 - f) ** 1.47),
                [79, 81, 83, 86, 88, 90, 93][k // 2] - (j * 5),
                (0.0 if j == 0 else -0.48) + 0.56 * f,
                0.383 - 0.162 * f,
                0.053 + 0.021 * f,
                0.54,
            )
        shimmer(orch, 111.51 + j * 2.68, 2.41, 74 - j * 5, 0.64)
    swish(orch, 115.983, 1.43, 1.17, 0.89, 0.45, -0.46, 0.71, 0.23)
    swish(orch, 117.42, 0.91, 0.3, 1.13, -0.24, 0.17, 0.39, -0.22)
    for s in (117.69, 118.69, 119.69):
        tap(orch, s, 74, 0.31, 0.45, 0.263, 0.049)
        tap(orch, s + 0.118, 75, 0.34, 0.35, 0.247, 0.056)
    # In the tight gap the stereo field folds together, then opens suddenly.
    swish(orch, 121.28, 1.21, 0.64, 0.95, -0.64, 0.63, 0.77, 0.91)
    swish(orch, 122.353, 0.91, 0.164, 1.58, 0.79, 0.0, 0.51, 2.51, 0.58)
    swish(orch, 122.35, 0.85, 0.12, 1.08, -0.78, 0.0, 1.3, 1.72, 1.2)
    tap(orch, 122.492, 93, 0.0, 0.82, 0.34, 0.28)
    swish(orch, 123.54, 0.816, 0.741, 1.29, 0.0, -0.79, 0.66, -0.34)
    breath(orch, 122.77, 1.26, 990, 8460, 0.74, -0.17, 0.7)
    shimmer(orch, 123.38, 2.81, 66, 0.74, -1)
    swish(orch, 126.76, 0.802, 1.34, 1.25, -0.66, 0.72, 0.74, 0.86)
    swish(orch, 128.49, 1.07, 1.26, 0.96, 0.71, -0.59, 0.57, -0.44)
    swish(orch, 130.81, 0.887, 0.972, 0.85, -0.67, 0.56, 1.09, 1.12)
    breath(orch, 131.36, 1.17, 2410.0, 10540.0, 0.88, 0.57, -0.65)
    swish(orch, 134.34, 1.39, 0.77, 1.05, -0.48, 0.52, 0.72, -0.6)


def starlight(o):
    # Answering pulses. The two colours have different directions and octaves.
    for j in range(7):
        t = 134.36 + 0.201 * j
        n = [74, 76, 78, 81, 83, 86, 90][j]
        side = 0.72 * np.sin(2.74 + j * pi / 7)
        tap(o, t, n, side, 0.482, 0.26, 0.35)
        tap(o, t + 0.053, n - 12, -side, 0.36, 0.31, 0.25)
    shimmer(o, 135.74, 3.51, 69, 0.514)
    for i in range(2):
        swish(
            o, 136.05 + i * 0.56, 1.01, 1.03, 0.62, -0.063, (-1) ** i * 0.75, 1.04 - i * 0.44, 0.12, 0.78
        )
    swish(o, 139.98, 1.42, 0.99, 0.85, 0.66, -0.57, 0.72, 0.34)
    spin(o, 139.5, 4.08, 107.0, 148.0, 0.49, -0.48, 0.4, 1.06, 1.42)
    swish(o, 143.37, 1.216, 0.894, 0.896, -0.57, 0.42, 0.66, 0.65)
    shimmer(o, 143.42, 2.86, 76, 0.75)
    for i, n in enumerate([57, 62, 66, 69, 71, 74, 78, 81, 83, 86]):
        t = 144.145 + 1.43 * (i / 9.0) ** 0.802
        side = np.sin(i * 2.63) * 0.677
        tap(o, t, n + 12, side, 0.67, 0.231, 0.51)
        o.glass(t, n, 0.315, side, 1.83, 0.63)
    swish(o, 145.88, 1.19, 0.914, 1.039, 0.57, -0.72, 0.84, 1.16)
    breath(o, 146.12, 1.76, 1261.0, 9340.0, 0.52, -0.44, 0.48)
    shimmer(o, 147.6, 3.6, 81, 0.51)
    swish(o, 149.35, 1.12, 1.07, 0.67, -0.44, 0.65, 0.59, -0.23)
    swish(o, 152.46, 1.297, 0.98, 0.83, 0.64, -0.62, 0.77, 1.07)
    swish(o, 155.57, 1.23, 1.29, 0.91, 0.435, -0.21, 0.41, 0.71)
    shimmer(o, 155.31, 2.83, 76, 0.49)
    breath(o, 155.77, 1.917, 1980.0, 12846.0, 0.327, 0.631, -0.671)
    for i in range(7):
        tap(o, 156.53 + 0.082 * i, 86 - i % 3 * 5, 0.47 * np.cos(i * pi / 7), 0.16, 0.165, 0.24)
    tap(o, 157.67, 81, 0.037, 0.43, 0.361, 0.05)
    swish(o, 158.916, 1.04, 0.881, 0.729, 0.12, -0.612, 0.668, 0.29, 0.69)
    for j, (s, w) in enumerate(
        [(159.75, 1.07), (160.69, 1.26), (161.95, 0.72), (162.7, 0.46), (163.44, 0.33)]
    ):
        beat(o, s, 1.19 - j * 0.118, w, (-1) ** j * 0.64, (-1) ** (j + 1) * 0.47)
    swish(o, 162.036, 1.07, 1.48, 1.143, 0.721, -0.62, 0.92, 0.13, 0.87)
    for i in range(11):
        x = 0.74 * np.sin(i * 2.46)
        beat(
            o, 162.24 + i * 0.396, 0.49 + 0.093 * np.cos(i), 0.267 + 0.08 * np.sin(i * 1.77), x, -x, 1.07
        )
    swish(o, 164.75, 1.48, 0.98, 0.737, -0.71, 0.62, 0.84, 0.49)
    swish(o, 166.476, 1.253, 0.89, 1.19, 0.664, -0.571, 0.76, 0.51, 0.73)
    shimmer(o, 166.625, 2.75, 69, 0.69)
    for j, n in enumerate([69, 74, 76]):
        tap(o, 167.06 + 0.207 * j, n, 0.321 * (-1.0) ** j, 0.56, 0.324, 0.44)
    swish(o, 168.891, 1.268, 1.103, 1.17, 0.46, -0.52, 0.759, 1.32)
    swish(o, 170.29, 0.96, 0.914, 1.32, 0.621, -0.462, 0.548, 0.55, 0.82)
    shimmer(o, 170.34, 4.713, 81, 0.524)
    for i, n in enumerate([57, 62, 64, 69]):
        tap(o, 170.917 + i * 0.254, n + 12, 0.27 * i - 0.51, 0.57, 0.323, 0.37)
