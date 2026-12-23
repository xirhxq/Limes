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


def swish(orch, sec, before, after, power, l=-0.7, r=0.65, freq=0.8, lift=0.0, air=0.47):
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
    drift(orch, sec - before, wash * w, l, r, 0.037 * power, 0.405, smooth(u, -0.6 * before, 0.67 * after))


def spin(orch, start, duration, hz1, hz2, level, l, r, acc=0.3, drop=0.34):
    t = clock(duration)
    b = smooth(t, 0.0, duration)
    # Unsynchronised blade passages. Pitch bends gently with camera speed.
    for i in range(4):
        u = hz1 + (hz2 - hz1) * b
        w = u * (1.0 + 0.0062 * i + 0.022 * np.sin(t * 7 + i * 1.72) + 0.008 * np.cos(15.6 * t + i * 4.21))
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
        drift(orch, start, a * gate(t, acc, drop), l + pan, r + pan, level * 0.012, 0.36)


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
        drift(orch, sec, a * env, (k * 2 - 1) * 0.52 * side, (k * 2 - 1) * 0.87 * side, 0.025 * level, 0.91)


def breath(orch, t0, dur, f1, f2, vel, left, right):
    t = clock(dur)
    x = noise(len(t), f1, f2) * gate(t, 0.79 * dur, 0.204 * dur)
    drift(orch, t0, x, left, right, 0.014 * vel, 0.68)


def mechanics(orch):
    orch.channels["mechanism"] = buf()
    # The three parts of the bearing seat, then wind whips the rotors up.
    shimmer(orch, 0, 2.35, 74, 0.42)
    for i, (s, n) in enumerate([(0.17, 86), (0.405, 81), (0.665, 76), (1.158, 69), (1.248, 81), (1.398, 74)]):
        tap(orch, s, n, -0.33 + 0.168 * i, 0.69 if i not in (1, 4) else 0.41, 0.19, 0.49)
    swish(orch, 1.26, 0.63, 0.68, 0.62, 0.36, -0.27, 1.12)
    spin(orch, 0.62, 5.58, 42.0, 148.0, 0.79, 0.28, -0.17, 1.43, 1.61)
    swish(orch, 2.96, 0.56, 0.71, 0.58, -0.58, 0.14, 0.65)
    swish(orch, 5.56, 0.91, 0.67, 1.32, -0.19, 0.65, 0.74, 1.35)
    # The radial guide marks sound once around the dial.
    for j in range(14):
        level = 0.18 + 0.16 * (j % 7 == 0) + 0.12 * (j % 3 == 0)
        tap(
            orch,
            5.96 + j * 0.0508,
            [86, 88, 93, 95, 93, 90, 88][j % 7],
            0.37 + 0.50 * np.cos(j * tau / 14),
            level,
            0.089,
            0.42,
        )
    for j in range(7):
        tap(orch, 7.54 + 0.079 * j, 74 - (j % 2) * 5, 0.36 + 0.46 * np.cos(j * tau / 7), 0.21, 0.093, 0.64)
    swish(orch, 8.92, 1.28, 0.28, 1.0, 0.67, 0.18, 0.93, -0.33)
    tap(orch, 8.944, 57, 0.31, 1.13, 0.31)
    # The collision point becomes a contour. Air is pulled inward.
    swish(orch, 10.87, 1.12, 0.46, 1.24, 0.44, 0.0, 0.54, 1.1)
    breath(orch, 10.43, 1.62, 1120, 10560, 0.73, -0.62, 0.24)
    shimmer(orch, 10.85, 2.73, 69, 0.87)
    swish(orch, 12.72, 0.75, 1.12, 1.07, -0.48, 0.42, 1.1, 0.55, 0.79)
    for i in range(3):
        swish(
            orch,
            13.36 + i * 1.23,
            0.72,
            0.91,
            0.42,
            np.cos(i * 3) * 0.73,
            np.cos(i * 3) * -0.7,
            1.16,
            1.11,
            0.68,
        )
    swish(orch, 17.86, 1.18, 0.76, 0.95, -0.38, 0.63, 0.75, -0.44)
    # Three crystal faces rise in turn. The middle band is on the far side.
    for i, (s, n, pan) in enumerate([(19.74, 62, 0.61), (20.063, 69, -0.15), (20.403, 76, 0.24)]):
        swish(orch, s, 0.54, 0.24, 0.73, -0.13, pan, 0.8 + i * 0.24, 0.81)
        tap(orch, s, n, pan, 1.0, 0.25, 0.88)
        tap(orch, s + 0.027, n + 12, pan, 0.83, 0.32, 0.53)
        shimmer(orch, s - 0.41, 1.42, n, 0.77)
    spin(orch, 22.46, 5.38, 94.0, 156.0, 0.77, -0.54, 0.39, 2.33, 0.81)
    spin(orch, 25.67, 4.12, 152.0, 83.0, 0.82, 0.59, -0.36, 0.6, 1.37)
    swish(orch, 25.54, 1.53, 0.72, 1.23, 0.72, -0.61, 0.62, 0.59)
    swish(orch, 26.171, 0.56, 0.51, 1.4, -0.72, 0.83, 1.49, -0.16, 0.95)
    swish(orch, 27.09, 0.81, 0.74, 1.03, -0.68, 0.39, 0.78, -0.1, 0.95)
    swish(orch, 29.86, 1.35, 0.51, 0.84, 0.37, -0.53, 0.67, 0.46)
    shimmer(orch, 29.63, 2.59, 71, 0.59)
    breath(orch, 30.61, 1.24, 1210, 14200, 0.54, -0.42, 0.73)
    swish(orch, 31.88, 0.61, 0.59, 0.73, -0.23, 0.4, 0.54)
    swish(orch, 34.55, 1.11, 0.95, 0.81, -0.68, 0.39, 0.69, 0.13)
    spin(orch, 34.03, 6.99, 75.0, 111.0, 0.46, -0.2, 0.18, 1.19, 1.16)
    # Thirteen simultaneous stop-curve samples, mapped to a pair of gestures.
    for j in range(2):
        for k in range(13):
            f = k / 12
            tap(
                orch,
                35.272 + 2.705 * j + 0.682 * (1.0 - (1.0 - f) ** 1.47),
                [79, 81, 83, 86, 88, 90, 93][k // 2] - (j * 5),
                (0.0 if j == 0 else -0.48) + 0.56 * f,
                0.383 - 0.162 * f,
                0.053 + 0.021 * f,
                0.54,
            )
        shimmer(orch, 35.51 + j * 2.68, 2.41, 74 - j * 5, 0.64)
    swish(orch, 39.983, 1.43, 1.17, 0.89, 0.45, -0.46, 0.71, 0.23)
    swish(orch, 41.42, 0.91, 0.3, 1.13, -0.24, 0.17, 0.39, -0.22)
    for s in (41.69, 42.69, 43.69):
        tap(orch, s, 74, 0.31, 0.45, 0.263, 0.049)
        tap(orch, s + 0.118, 75, 0.34, 0.35, 0.247, 0.056)
    # In the tight gap the stereo field folds together, then opens suddenly.
    swish(orch, 45.28, 1.21, 0.64, 0.95, -0.64, 0.63, 0.77, 0.91)
    swish(orch, 46.353, 0.91, 0.164, 1.58, 0.79, 0.0, 0.51, 2.51, 0.58)
    swish(orch, 46.35, 0.85, 0.12, 1.08, -0.78, 0.0, 1.3, 1.72, 1.2)
    tap(orch, 46.492, 93, 0.0, 0.82, 0.34, 0.28)
    swish(orch, 47.54, 0.816, 0.741, 1.29, 0.0, -0.79, 0.66, -0.34)
    breath(orch, 46.77, 1.26, 990, 8460, 0.74, -0.17, 0.7)
    shimmer(orch, 47.38, 2.81, 66, 0.74, -1)
    swish(orch, 50.76, 0.802, 1.34, 1.25, -0.66, 0.72, 0.74, 0.86)
    swish(orch, 52.49, 1.07, 1.26, 0.96, 0.71, -0.59, 0.57, -0.44)
    swish(orch, 54.81, 0.887, 0.972, 0.85, -0.67, 0.56, 1.09, 1.12)
    breath(orch, 55.36, 1.17, 2410.0, 10540.0, 0.88, 0.57, -0.65)
    swish(orch, 58.34, 1.39, 0.77, 1.05, -0.48, 0.52, 0.72, -0.6)
    # Antipodal pairs light up, separated across the stereo field.
    for j in range(7):
        s = 58.76 + 0.21 * j
        n = [74, 76, 78, 81, 83, 86, 90][j]
        x = 0.72 * np.sin(2.74 + j * pi / 7)
        tap(orch, s, n, x, 0.512, 0.24, 0.35)
        tap(orch, s + 0.047, n - 12, -x, 0.39, 0.32, 0.25)
    shimmer(orch, 60.01, 3.67, 69, 0.97)
    swish(orch, 61.87, 1.61, 0.88, 0.81, -0.39, 0.68, 0.85, 0.23)
    swish(orch, 63.18, 0.87, 0.79, 1.09, 0.73, -0.64, 0.73, 1.21)
    swish(orch, 64.551, 0.712, 0.81, 0.94, -0.516, 0.714, 0.58, 0.866, 0.94)
    swish(orch, 65.911, 0.715, 0.84, 0.96, 0.595, -0.44, 0.81, 1.02, 0.73)
    swish(orch, 67.22, 1.25, 0.62, 0.66, 0.026, -0.64, 0.56, -0.32, 0.49)
    shimmer(orch, 66.66, 4.38, 76, 0.51)
    for i, (t, n) in enumerate([(67.04, 62), (67.24, 69), (67.53, 76), (67.84, 78)]):
        tap(orch, t, n, (i - 2) * 0.21, 0.49 - 0.028 * i, 0.256, 0.31)
