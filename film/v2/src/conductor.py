"""Limes / an original 36-bar cue in D. Times are in seconds.
The open D–A–E cell withholds its third until the field appears. Its minor
third returns as a major third at the measured pass. No backing tracks."""

import numpy as np

from acoustics import mechanics
from hall import master
from pit import SR, Orchestra, smooth
from tune import stats


def low(o, t, root, vel=0.8, weight=1.0, cym=0.0):
    # A soft pitch sweep below the timpani, in phase with their first attack.
    note = root
    while note > 35:
        note -= 12
    while note < 24:
        note += 12
    o.boom(t, note, vel, 0.004)
    if weight > 0:
        o.note(
            ("bd1", "bd3", "bd2")[int(t * 2) % 3],
            0,
            t,
            2.42,
            vel * 0.78 * weight,
            pan=0.017,
            jitter=0.003,
            room=0.5,
        )
        o.note(("k1", "k2")[int(t) % 2], note + 12, t + 0.012, 1.27, vel * 0.59 * weight, pan=0.24, room=0.54)
    if cym:
        o.note(("cy2", "cy1")[int(t) % 2], 0, t + 0.018, 3.21, cym * 0.46, pan=-0.41, shade=0.772, room=0.76)


def up(o, t, level, tight=False):
    key = "cys" if tight else "swell"
    early = stats[key]["peak"] - stats[key]["on"] + 0.02
    o.note(key, 0, t - early, early + 1.62, level * 0.5, pan=0.39, at=0.28, room=0.83, shade=0.79, jitter=0)


def strings(o, t, d, b, v, arc=0.15, choir=0.0, lowend=True, brass=0.0, release=0.38):
    root, vc, va, v1, v2 = b
    # A varying spread across the desks leaves space for the central solo.
    if lowend:
        o.note("cb", root, t, d, 0.81 * v, hold=True, tail=release, arc=arc - 0.22)
        o.bass(t, root, d, 0.729 * v, at=0.182)
    for group, n, u, pan in [
        ("vc", vc, 0.83, 0.37),
        ("va", va, 0.631, -0.013),
        ("vl", v1, 0.514, -0.59),
        ("vl", v2, 0.443, -0.19),
    ]:
        o.note(group, n, t, d, v * u, pan=pan, hold=True, arc=arc, tail=release)
    if choir:
        for k, p, w in [(v1, -0.32, 0.68), (va, 0.25, 0.81), (v2, 0.34, 0.54)]:
            o.vowels(t, k, d, w * choir, p, start=min(d * 0.45, 0.73), end=release + 0.147, open=0.74)
    if brass:
        o.note("br", vc, t + 0.021, d - 0.043, 0.65 * brass, hold=True, arc=arc + 0.12, tail=release)
        o.note(
            "hn", va, t + 0.016, d - 0.033, 0.57 * brass, hold=True, arc=arc + 0.09, tail=release, pan=0.044
        )
        o.note("tu", root, t, d * 0.83, 0.54 * brass, hold=True, arc=arc, pan=0.13, tail=release)


def pluck(o, t, n, v, pan=-0.2, span=1.76):
    o.note("hp", n, t, span, 0.82 * v, pan=pan, tail=0.26, room=0.59)
    o.glass(t, n + 12, 0.294 * v, pan=pan * 0.88, length=span + 0.32, sheen=0.72)


def line(o, chair, start, notes, vel, pan=None, octave=0.0, shadow=0.0):
    for i, (s, n, d, dyn) in enumerate(notes):
        o.note(
            chair,
            n + octave,
            start + s,
            d - 0.023,
            vel * dyn,
            pan=pan,
            tail=min(0.282, 0.113 + 0.095 * d),
            arc=(0.12 if d < 1 else -0.27),
            hold=d > 1.2,
            at=min(d * 0.21 + 0.005, 0.112),
            shade=1.03,
        )
        if shadow:
            o.note(
                "vl",
                n + 12,
                start + s + 0.022,
                d - 0.051,
                vel * dyn * shadow,
                pan=-0.47,
                tail=0.181,
                arc=0.142,
                hold=d > 1,
            )


def pulse(o, t, chord, v, shape=0, ratchet=0.0):
    # 3+3+2, passed across the stereo stage. Alternate articulations on repeats.
    r, vc, va, v1, v2 = chord
    notes = [vc, va, vc + 12, v1, va, v2]
    for i, (s, k, a) in enumerate(
        [
            (0, 0, 1.0),
            (0.375, 1, 0.49),
            (0.5, 2, 0.51),
            (0.75, 0, 0.87),
            (1.0, 3, 0.69),
            (1.25, 1, 0.43),
            (1.5, 2, 0.92),
            (1.75, 1, 0.51),
        ]
    ):
        if shape == 1 and i in (1, 2, 5):
            continue
        if shape == 2 and i in (2, 3, 5, 7):
            continue
        if shape == 3 and i in (1, 4, 6):
            continue
        n = notes[k]
        if i in (0, 3, 6):
            n = vc if i != 6 else vc + 12
        gg = "cs" if n < 58 else "sp"
        o.note(
            gg,
            n,
            t + s,
            0.196 if i in (0, 3, 6) else 0.139,
            v * a,
            pan=0.34 if gg == "cs" else -0.51,
            rr=int(i % 3 == 1),
            tail=0.093,
        )
        if i in (0, 3, 6):
            o.note(
                "sp",
                v1 if i == 0 else v2,
                t + s + 0.009,
                0.162,
                v * a * 0.52,
                rr=int(i == 3),
                pan=-0.3,
                tail=0.076,
            )
    if ratchet:
        for i in range(16):
            if i % 4 in (0, 3) or i == 9:
                continue
            n = [v1, v2, v1 + 12, va + 12, v2, v1, va + 12, v1][(i * 3 + shape) % 8]
            o.note(
                "sp",
                n,
                t + i * 0.125,
                0.114,
                ratchet * v * (0.51 + 0.29 * (i % 3 == 1)),
                rr=int(i % 2 == 0),
                pan=0.12 - 0.397 * np.cos(i * 0.74),
                tail=0.073,
            )


def sweep(o, t, d, notes, v, pan=-0.68, reverse=False):
    u = np.linspace(0.0, 1.0, len(notes))
    for i, n in enumerate(notes):
        f = u[i] ** (0.82 if reverse else 1.14)
        p = pan * (1.0 - 2.0 * f)
        o.note("hp", n, t + d * f, 0.38 + 0.63 * f, 0.5 * v * (0.52 + 0.58 * f), pan=p, tail=0.44, room=0.61)
        if i % 3 == 1:
            o.glass(t + d * f + 0.017, n + 12, 0.16 * v, p, 1.72, 0.66)


def drum(o, t, root, v, pattern=0):
    k = 38 + (root - 38) % 12
    if k < 43:
        k += 12
    parts = [
        [(0.75, 0, 0.59), (1.5, -5, 0.84), (1.75, 0, 0.46)],
        [(0.50, 0, 0.53), (1.0, -5, 0.83), (1.375, 0, 0.47), (1.5, 0, 0.72)],
        [(0.375, 0, 0.51), (0.75, -5, 0.87), (0.875, -5, 0.32), (1.5, 0, 0.81), (1.8125, 0, 0.54)],
    ][pattern % 3]
    for j, (delay, n, w) in enumerate(parts):
        o.note("k1" if j % 2 else "k2", k + n, t + delay, 0.425, v * w, pan=0.31 - 0.21 * (j % 3), tail=0.18)
        if w > 0.75:
            o.note("bd2", 0, t + delay + 0.008, 0.62, v * 0.51, pan=0.03, tail=0.34)
        if j % 2:
            o.note(
                "sd" + str(1 + (pattern + j) % 3),
                0,
                t + delay - 0.014,
                0.35,
                v * 0.193,
                pan=-0.34,
                room=0.77,
                shade=0.63,
            )


def first(o):
    # Bearing. A glimpse of the answering high note is withheld on the third stroke.
    o.bass(0.05, 26, 4.78, 0.49, at=0.52)
    o.note("cb", 38, 0.26, 4.41, 0.33, hold=True, at=0.78, arc=0.78, tail=0.78)
    o.note("vc", 45, 0.45, 3.86, 0.29, at=0.71, hold=True, arc=0.548)
    for s, n, v, p in [
        (0.166, 62, 0.77, -0.14),
        (0.667, 69, 0.65, 0.21),
        (1.17, 76, 0.64, 0.32),
        (2.174, 69, 0.42, -0.22),
    ]:
        pluck(o, s, n, v, p, 2.08)
    o.note("vl", 76, 0.97, 1.37, 0.161, at=0.62, hold=True, tail=0.77, pan=-0.45)
    low(o, 2.49, 26, 0.486, 0.54)
    o.note("va", 62, 2.42, 2.8, 0.368, arc=0.18, hold=True)
    o.note("hn", 50, 2.52, 2.47, 0.397, at=0.233, arc=0.32, hold=True)
    o.note("vl", 69, 2.59, 2.56, 0.35, arc=0.39, hold=True)
    for i, k in enumerate([50, 57, 62, 64, 57, 62, 64]):
        s = 2.498 + [0, 0.338, 0.75, 1.0, 1.5, 1.75, 2.0][i]
        o.note("cs" if k < 58 else "sp", k, s, 0.201, 0.43 if i in (0, 2, 4) else 0.31, tail=0.15)
        if i in (2, 4, 6):
            pluck(o, s, k, 0.38, 0.41 - i * 0.066)
    sweep(o, 4.63, 1.14, [38, 45, 50, 57, 62, 64, 69, 74, 76, 81], 0.84)
    up(o, 5.66, 0.5, True)
    low(o, 5.79, 26, 0.81, 0.89, 0.55)
    strings(o, 5.82, 2.09, [26, 45, 57, 64, 74], 0.586, 0.43)
    pulse(o, 6.0, (26, 38, 50, 62, 69), 0.58, 1)
    pluck(o, 6.01, 62, 0.635)
    pluck(o, 6.764, 69, 0.497, 0.28)
    o.note("hn", 57, 6.14, 1.61, 0.49, hold=True, arc=0.65)
    # The rays converge on an unresolved minor second.
    o.note("br", 45, 7.907, 0.94, 0.54, arc=0.87)
    o.note("cb", 33, 7.907, 0.98, 0.59, arc=0.57)
    for k in [64, 69, 70, 76]:
        o.note(
            "vl" if k > 67 else "va",
            k,
            7.86,
            0.984,
            0.341,
            arc=1.47,
            tail=0.09,
            at=0.34,
            pan=0.3 if k % 2 else -0.41,
        )
    for i in range(6):
        o.note("cs", 45 + (i % 2) * 5, 7.996 + i * 0.151, 0.114, 0.39 + i * 0.06, tail=0.065)
    low(o, 8.938, 26, 0.882, 0.71)
    pluck(o, 8.944, 57, 0.67, 0.27, 1.71)
    o.note("cb", 26, 8.966, 1.61, 0.37, hold=True, arc=-0.531)
    o.glass(9.27, 88, 0.185, -0.41, 1.96, sheen=0.31)


def field(o):
    up(o, 11.78, 0.67)
    o.note("vc", 50, 10.32, 3.41, 0.41, arc=1.27, at=0.461, hold=True)
    sweep(o, 10.38, 1.46, [45, 50, 57, 62, 64, 69, 74, 76, 77, 81, 86], 1.1, 0.68)
    o.bass(10.86, 26, 1.42, 0.37, at=0.61)
    low(o, 11.05, 26, 0.49, 0.65)
    sets = [(26, 45, 57, 65, 76), (34, 41, 58, 62, 69), (29, 48, 57, 65, 72), (36, 43, 55, 64, 74)]
    for j, b in enumerate(sets):
        t = 12.0 + j * 2
        strings(
            o,
            t,
            1.93,
            b,
            [0.72, 0.735, 0.70, 0.65][j],
            [-0.11, 0.31, 0.29, 0.61][j],
            choir=0.34 if j < 3 else 0.0,
            brass=0.32,
        )
        if j % 2 == 0:
            low(o, t, b[0], 0.76 if j == 0 else 0.585, 0.99, 0.71)
        for k in range(4):
            n = [b[1], b[2], b[3], b[4]][k]
            pluck(o, t + [0, 0.49, 0.75, 1.5][k], n, 0.52 - 0.04 * k, -0.489 + 0.28 * k, 1.43)
        if j in (2, 3):
            pulse(o, t, b, 0.503, 2)
    # First statement, in minor.
    phrase = [
        (0, 50, 0.73, 0.97),
        (0.75, 57, 0.64, 0.92),
        (1.375, 64, 0.6, 0.88),
        (2.0, 65, 1.29, 1.01),
        (3.25, 64, 0.48, 0.82),
        (3.75, 62, 1.24, 0.95),
        (5.0, 60, 0.47, 0.79),
        (5.50, 57, 0.5, 0.86),
        (6, 55, 0.83, 0.97),
        (6.75, 52, 0.5, 0.81),
        (7.25, 55, 0.69, 0.92),
    ]
    line(o, "hn", 12.0, phrase, 0.74, pan=-0.19)
    line(o, "vl", 12.0, phrase, 0.358, pan=-0.63, octave=12)
    # Portico. Heavy low strings move in a different metre from the harp.
    sets = [
        (31, 43, 58, 65, 69),
        (34, 46, 53, 62, 69),
        (36, 43, 55, 64, 74),
        (33, 45, 57, 64, 72),
        (26, 45, 53, 65, 74),
        (29, 48, 57, 64, 72),
    ]
    up(o, 20.0, 0.81, True)
    for j, b in enumerate(sets):
        t = 20.0 + 2 * j
        vol = [0.674, 0.705, 0.768, 0.89, 0.81, 0.57][j]
        strings(
            o,
            t,
            1.93,
            b,
            vol,
            [0.43, 0.23, 0.56, -0.13, 0.26, -0.48][j],
            choir=0.469 if j in (3, 4) else 0.0,
            brass=[0.47, 0.51, 0.66, 0.84, 0.71, 0.29][j],
        )
        pulse(o, t, b, vol * 0.92, [0, 3, 0, 0, 1, 2][j], [0.0, 0.53, 0.71, 0.82, 0.43, 0.0][j])
        low(o, t, b[0], vol * (1.17 if j in (0, 3) else 0.91), 1.0, 0.84 if j in (0, 3) else 0.16)
        if j < 5:
            drum(o, t, b[0], vol * 0.80, j)
    line(
        o,
        "vc",
        20.0,
        [
            (0, 43, 0.67, 0.83),
            (0.75, 50, 0.68, 0.92),
            (1.5, 57, 0.5, 0.88),
            (2.0, 58, 1.176, 1.0),
            (3.25, 57, 0.66, 0.87),
            (4, 55, 1.22, 0.86),
            (5.25, 52, 0.72, 0.97),
        ],
        0.719,
        0.56,
    )
    line(
        o,
        "hn",
        22.0,
        [
            (0, 53, 1.42, 0.8),
            (1.5, 50, 0.47, 0.67),
            (2.0, 55, 0.71, 0.87),
            (2.75, 60, 0.45, 0.81),
            (3.25, 62, 0.45, 0.899),
            (3.75, 64, 1.72, 0.94),
            (5.5, 60, 0.45, 0.84),
            (6, 62, 1.32, 1.0),
            (7.258, 57, 0.76, 0.91),
            (8, 53, 1.36, 0.66),
        ],
        0.78,
        -0.23,
        shadow=0.47,
    )
    sweep(o, 23.86, 1.76, [43, 48, 52, 55, 60, 62, 64, 67, 72, 76, 79, 84], 0.694, -0.67)
    up(o, 25.993, 0.974)
    o.note("roll", 0, 24.65, 1.289, 0.36, pan=0.45, at=0.44, tail=0.119, arc=1.31, shade=0.79)
    for s, n in [(26.02, 64), (27.503, 60), (28.0, 62), (28.76, 69), (29.514, 76), (30.005, 72), (30.79, 69)]:
        pluck(o, s, n, 0.81 if s < 29.1 else 0.585, 0.26 - 0.103 * (s - 26.02))
    sweep(o, 30.63, 1.18, [74, 71, 67, 62, 55, 52, 50, 43], 0.633, 0.7, True)
    o.note("va", 59, 31.11, 0.78, 0.33, tail=0.42)
    up(o, 31.96, 0.38, True)


def distance(o):
    # Pull the orchestra out, keeping one off-centre heartbeat.
    low(o, 32.0, 33, 0.561, 0.43)
    pluck(o, 32.0, 57, 0.76, 0.11, 1.91)
    o.bass(32.0, 33, 3.58, 0.31)
    o.note("vc", 45, 32.0, 3.76, 0.36, arc=0.81, at=0.48, hold=True)
    o.note("va", 64, 32.26, 2.267, 0.21, arc=0.71, at=0.43, hold=True, tail=0.62)
    for i in range(9):
        s = 32.5 + i
        x = (-1) ** i
        o.note("cs", 45 if i % 3 else 38, s, 0.128, 0.45 + i * 0.014, tail=0.087, pan=0.18 * x)
        o.note("sp", 57 + i % 2 * 5, s + 0.252, 0.122, 0.268 + 0.016 * i, tail=0.069, pan=-0.44 * x)
        if i > 4:
            o.note("cs", 50, s + 0.628, 0.165, 0.346, rr=1, tail=0.123)
        if i < 8:
            o.boom(s, 33, 0.288 + i * 0.022)
    # Two related figures heard on opposite sides.
    for q in range(2):
        s = 35.266 + 2.706 * q
        p = 0.45 - 0.802 * q
        o.note("hn", 50 - q * 5, s - 0.23, 1.967, 0.446, arc=0.71, pan=p, at=0.428, hold=True)
        for k, (d, n) in enumerate([(0, 62), (0.712, 69), (1.19, 76), (1.68, 74)]):
            pluck(o, s + d, n - q * 5, 0.593 - 0.071 * k, p + 0.066 * (k - 2), 1.42)
        o.note("vl", 69 - q * 5, s + 0.4, 1.73, 0.272, arc=0.88, pan=-p, at=0.342, tail=0.49)
        o.note("cb", 33, s - 0.63, 2.66, 0.405, arc=0.673, hold=True)
    o.bass(35.94, 26, 3.46, 0.484)
    for i in range(12):
        t = 39.39 + i * 0.16667
        n = [45, 50, 52, 58, 62, 64][i % 6]
        o.note("cs" if n <= 54 else "sp", n, t, 0.114, 0.33 + 0.026 * i, rr=i % 2, tail=0.078)
    up(o, 41.448, 0.611, True)
    for chair, n, v in [
        ("br", 46, 0.49),
        ("hn", 52, 0.431),
        ("vl", 69, 0.274),
        ("vl", 70, 0.303),
        ("va", 64, 0.375),
    ]:
        o.note(chair, n, 39.7, 1.678, v, arc=1.35, tail=0.081, at=0.487, hold=True)
    # Static hold: the collision only belongs to a forecast, not the flight.
    low(o, 41.478, 33, 0.952, 0.88)
    for j in range(3):
        s = 41.66 + j
        o.boom(s, 33, 0.562 - j * 0.059)
        o.boom(s + 0.122, 33, 0.396 - j * 0.034)
        o.note("cs", 45, s, 0.082, 0.336, pan=-0.11, tail=0.077)
        o.note("sp", 58, s + 0.122, 0.078, 0.275, pan=0.231, tail=0.084)
    for n, pan in [(57, -0.32), (58, 0.34), (64, -0.1)]:
        o.note("va", n, 41.51, 2.56, 0.215, at=0.461, arc=0.49, tail=0.347, pan=pan)
    o.bass(41.46, 33, 2.61, 0.319, at=0.68)
    # Rallentando in negative: increasingly short gestures, then a very small sound.
    for j in range(14):
        u = j / 14
        s = 44.319 + 1.956 * (1 - (1 - u) ** 1.412)
        n = [38, 45, 50, 52, 55, 57, 58, 62, 64, 69, 70, 74, 76, 81][j]
        o.note("cs" if j < 6 else "sp", n, s, 0.144, 0.36 + j * 0.024, tail=0.076)
        if j in (0, 4, 7, 10, 12):
            o.note("k1" if j % 2 else "k2", 45 + j % 4, s, 0.211, 0.357 + j * 0.022, tail=0.158)
    for k, n in [("cb", 33), ("br", 45), ("hn", 52), ("vl", 69), ("vl", 76)]:
        o.note(k, n, 44.27, 1.913, 0.58 if n < 67 else 0.451, arc=1.32, at=0.53, tail=0.096, hold=True)
    up(o, 46.259, 0.465, True)
    o.glass(46.495, 93, 0.26, 0.0, 1.362, sheen=0.8)
    o.glass(46.501, 81, 0.238, -0.16, 1.61, sheen=0.6)
    # Noise and reverb fall away for the instant that the two rims separate.
    for key, b in o.channels.items():
        j0 = int(46.221 * SR)
        j1 = int(47.026 * SR)
        tm = np.arange(j0, j1) / SR
        b[j0:j1] *= (
            1.0
            - (1.0 - (0.35 if key == "glass" else 0.078))
            * smooth(tm, 46.221, 46.394)
            * smooth(tm, 47.026, 46.641)
        )[:, None].astype("f4")
    sweep(o, 46.811, 0.929, [45, 50, 57, 62, 64, 69, 74, 76, 78], 0.946, 0.67)
    up(o, 47.76, 0.917, True)
    low(o, 47.754, 26, 1.1, 1.0, 0.76)
    strings(o, 47.758, 2.498, [26, 45, 57, 66, 76], 0.826, 0.314, choir=0.816, brass=0.733, release=0.56)
    o.note("hn", 50, 47.767, 2.422, 0.723, hold=True, pan=-0.317, arc=0.11)
    for j, n in enumerate([62, 69, 76, 78]):
        pluck(o, 47.77 + j * 0.502, n, 0.86 - 0.086 * j, -0.42 + j * 0.25, 2.23)
    for i in range(5):
        o.note("cs", 50 if i % 2 else 45, 49.375 + i * 0.219, 0.129, 0.446 + i * 0.037, tail=0.098)


def flight(o):
    # The sustained melody, the answering second line and the short notes
    # are three views of the same cell, like the closing three bands.
    up(o, 50.474, 1.37)
    o.note("roll", 0, 49.03, 1.462, 0.38, pan=-0.26, at=0.46, tail=0.093, shade=0.92, arc=1.52)
    blocks = [
        (31, 43, 59, 66, 74),
        (30, 45, 54, 62, 69),
        (33, 45, 57, 64, 71),
        (35, 42, 57, 62, 66),
        (31, 43, 59, 66, 76),
        (33, 45, 57, 64, 74),
        (35, 47, 54, 62, 69),
        (31, 43, 55, 62, 71),
    ]
    for j, b in enumerate(blocks):
        t = 50.5 + 2 * j
        if j == 7:
            strings(o, t, 0.947, b, 0.816, 0.84, choir=0.845, brass=0.784, release=0.28)
            strings(o, t + 1.0, 0.98, (33, 45, 57, 64, 73), 0.826, 1.0, 0.851, True, 0.86, 0.269)
        else:
            strings(
                o,
                t,
                1.928,
                b,
                [0.952, 0.842, 0.901, 1.0, 0.876, 0.798, 0.882][j],
                [-0.094, 0.256, 0.391, 0.311, 0.136, 0.64, 0.49][j],
                choir=[0.714, 0.582, 0.78, 0.88, 0.89, 0.43, 0.596][j],
                brass=[0.826, 0.769, 0.84, 0.938, 0.78, 0.53, 0.736][j],
            )
        low(
            o,
            t,
            b[0],
            [1.32, 1.0, 1.14, 1.26, 1.0, 0.776, 0.918, 1.09][j],
            1.07,
            [1.38, 0.0, 0.65, 1.08, 0.61, 0.0, 0.65, 0.84][j],
        )
        if j < 7:
            pulse(
                o,
                t,
                b,
                [0.884, 0.89, 0.966, 0.927, 0.88, 0.691, 0.823][j],
                [0, 1, 0, 3, 0, 1, 0][j],
                [0.86, 0.677, 0.943, 0.974, 0.734, 0.626, 0.917][j],
            )
        if j < 5:
            drum(o, t, b[0], 0.86 if j % 2 else 0.947, j + 2)
        if j in (0, 3, 6):
            o.note("sd2", 0, t + 0.021, 0.57, 0.239, pan=-0.39, room=0.87, shade=0.68)
        if j in (2, 5, 6):
            o.note("bd1", 0, t + 1.502, 0.781, 0.59, pan=0.13)
        if j in (0, 3, 5):
            for i, n in enumerate((b[3], b[4], b[3] + 12, b[4] + 12)):
                pluck(o, t + 0.375 * i, n, 0.513 - 0.045 * i, -0.584 + 0.313 * i, 1.389)
    phrase = [
        (0.0, 50, 0.694, 1.0),
        (0.743, 57, 0.676, 1.0),
        (1.469, 64, 0.56, 0.95),
        (1.978, 66, 1.624, 1.07),
        (3.506, 64, 0.52, 0.915),
        (4.0, 61, 0.732, 0.958),
        (4.753, 62, 0.43, 0.942),
        (5.194, 64, 0.827, 1.0),
        (5.966, 66, 1.218, 1.14),
        (7.187, 64, 0.436, 0.92),
        (7.568, 62, 1.45, 1.0),
        (9.032, 59, 0.756, 0.93),
        (9.779, 57, 1.211, 0.864),
        (10.998, 59, 0.53, 0.81),
        (11.507, 61, 0.54, 0.92),
        (12.0, 62, 1.147, 0.97),
        (13.068, 64, 0.478, 0.89),
        (13.507, 66, 0.493, 0.969),
        (14.0, 67, 0.734, 1.023),
        (14.724, 66, 0.328, 0.864),
        (15.0, 64, 0.577, 0.972),
        (15.519, 61, 0.47, 0.92),
    ]
    line(o, "hn", 50.49, phrase, 0.91, -0.312, shadow=0.506)
    line(o, "tr", 50.50, phrase[3:11], 0.432, 0.24, octave=0)
    # Brass answers in the lower octave. Trumpet pitches stay in the register
    # of the legato samples rather than following the first violins up.
    line(
        o,
        "br",
        50.48,
        [
            (0.0, 50, 1.232, 0.89),
            (1.5, 47, 0.44, 0.77),
            (2.0, 42, 0.691, 0.838),
            (2.75, 45, 0.705, 0.782),
            (3.5, 50, 0.433, 0.818),
            (4.0, 52, 1.347, 0.881),
            (5.46, 49, 0.492, 0.87),
            (6.0, 47, 1.532, 0.954),
            (7.5, 42, 0.472, 0.741),
            (8.0, 43, 1.351, 0.801),
        ],
        0.764,
        0.38,
    )
    answer = [
        (0.0, 69, 1.289, 0.73),
        (1.27, 71, 0.723, 0.82),
        (2.0, 73, 0.47, 0.85),
        (2.486, 76, 1.159, 0.89),
        (3.66, 73, 0.406, 0.818),
        (4.0, 74, 1.555, 0.94),
        (5.51, 69, 0.452, 0.874),
        (6.0, 71, 0.721, 0.879),
        (6.75, 69, 0.41, 0.74),
        (7.125, 73, 0.856, 0.91),
    ]
    line(o, "vl", 58.503, answer, 0.682, -0.612)
    line(
        o,
        "tr",
        62.507,
        [(0.0, 62, 1.269, 0.88), (1.5, 66, 0.463, 0.79), (2.0, 67, 1.022, 0.97), (3.0, 64, 0.837, 0.867)],
        0.49,
        0.31,
    )
    for i, n in enumerate([43, 47, 50, 52, 55, 59, 62, 64, 67, 71, 74, 76, 79, 83]):
        u = i / 14.0
        s = 60.328 + 2.13 * u
        o.note("hp", n, s, 0.843, 0.513, pan=-0.63 + 1.26 * u)
        o.glass(s + 0.008, n + 12, 0.124, 0.6 - 1.2 * u, 0.82, 0.57)
    up(o, 62.464, 0.718)
    up(o, 66.393, 0.936)
    sweep(o, 64.657, 1.761, [43, 50, 55, 57, 61, 64, 69, 73, 76, 81], 0.773)
    for j in range(6):
        s = 64.5 + [0, 0.293, 0.739, 1.0, 1.333, 1.626][j]
        o.note(
            "k2" if j % 2 else "k1",
            43 if j < 3 else 45,
            s,
            0.336,
            0.524 + 0.056 * j,
            pan=-0.31 + 0.124 * j,
            tail=0.143,
        )
        o.note("cs", [43, 50, 55, 45, 52, 57][j], s, 0.171, 0.653, tail=0.113)
    # Unison at the lock-up, followed by the original open fifth and ninth.
    low(o, 66.512, 26, 1.37, 1.06, 1.163)
    strings(o, 66.492, 2.351, [26, 45, 54, 62, 69], 0.981, -0.827, choir=0.813, brass=1.0, release=1.357)
    for g, n, v, p in [
        ("vc", 50, 0.739, 0.38),
        ("hn", 62, 0.873, -0.27),
        ("br", 38, 0.77, 0.42),
        ("tr", 69, 0.46, 0.25),
        ("vl", 74, 0.76, -0.619),
    ]:
        o.note(g, n, 66.501, 2.02, v, pan=p, arc=-0.75, tail=1.34, hold=True)
    for i, (s, n) in enumerate(
        [(66.5, 50), (67.01, 62), (67.25, 69), (67.526, 76), (67.894, 78), (68.531, 74)]
    ):
        pluck(o, s, n, 0.824 - i * 0.046, -0.29 + i * 0.102, 3.21)
    o.glass(68.46, 81, 0.23, 0.34, 2.97, sheen=0.43)
    o.glass(68.674, 86, 0.162, -0.42, 2.583, sheen=0.42)


def score():
    o = Orchestra()
    for section in (first, field, distance, flight, mechanics):
        print("Scoring", section.__name__, flush=True)
        section(o)
    master(o)


if __name__ == "__main__":
    score()
