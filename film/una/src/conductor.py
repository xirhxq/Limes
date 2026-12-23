"""Una • The sky between us. An 88-bar orchestral cue built around a
four-note flight call. Times in screen seconds. No prerecorded score."""

import numpy as np

from acoustics import mechanics
from hall import master
from pit import SR, Orchestra, smooth
from solo import air, current, felt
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
        o.note(
            ("k1", "k2")[int(t) % 2], note + 12, t + 0.012, 1.27, vel * 0.59 * weight, pan=0.24, room=0.54
        )
    if cym:
        o.note(
            ("cy2", "cy1")[int(t) % 2], 0, t + 0.018, 3.21, cym * 0.46, pan=-0.41, shade=0.772, room=0.76
        )


def up(o, t, level, tight=False):
    key = "cys" if tight else "swell"
    early = stats[key]["peak"] - stats[key]["on"] + 0.02
    o.note(
        key, 0, t - early, early + 1.62, level * 0.5, pan=0.39, at=0.28, room=0.83, shade=0.79, jitter=0
    )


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
            "hn",
            va,
            t + 0.016,
            d - 0.033,
            0.57 * brass,
            hold=True,
            arc=arc + 0.09,
            tail=release,
            pan=0.044,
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
        o.note(
            "hp", n, t + d * f, 0.38 + 0.63 * f, 0.5 * v * (0.52 + 0.58 * f), pan=p, tail=0.44, room=0.61
        )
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
        o.note(
            "k1" if j % 2 else "k2", k + n, t + delay, 0.425, v * w, pan=0.31 - 0.21 * (j % 3), tail=0.18
        )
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


def fan(o, t, b, v, turn=0):
    # An asymmetric string bow cycles against regular groups of three in the bass.
    cells = [
        [0, 2, 1, 4, 3, 1, 2, 3],
        [1, 4, 2, 3, 0, 1, 3, 4],
        [0, 2, 3, 2, 1, 4, 2, 3],
        [4, 3, 0, 1, 3, 2, 1, 0],
    ]
    root, c, a, b1, b2 = b
    fig = [c, a, b1, b2, a + 12]
    for i, q in enumerate(cells[turn % 4]):
        n = fig[q]
        level = [1.0, 0.42, 0.619, 0.91, 0.62, 0.48, 0.876, 0.53][i]
        o.note(
            "sp" if n > 55 else "cs",
            n,
            t + 0.25 * i,
            0.147,
            v * level,
            pan=0.404 * np.cos(i * 0.88),
            tail=0.086,
            rr=int((turn + i) % 3 == 1),
        )
        if i in (0, 3, 6):
            o.note("cs", root + 12, t + 0.25 * i + 0.013, 0.149, 0.76 * v * level, pan=0.21, tail=0.117)


def wave(o, t, top, d, v, pan):
    # Play the same four intervals in the two directions of travel.
    for i, (k, x) in enumerate(zip([0, 5, 7, 12], [0, 0.326, 0.491, 0.754])):
        n = top - 12 + k
        pluck(o, t + x * d, n, v * (1.0 - 0.071 * i), pan * (1.0 - i * 0.61), 1.44 + 0.14 * i)


def phrase(o, t, n, amp):
    for j, (start, pitch, dur, v) in enumerate(n):
        air(o, t + start, pitch, dur, v * amp, -0.19 + 0.081 * j, -0.56 if j else -1.0)


def wings(o):
    # A very close single voice. The second call comes from the far row.
    o.bass(0.01, 26, 5.77, 0.293, at=0.947)
    current(o, 0.03, [50, 57, 64], 5.17, 0.308)
    o.note("vl", 76, 0.46, 3.4, 0.132, pan=-0.41, hold=True, arc=0.91, at=1.13, tail=0.97)
    o.note("vc", 50, 0.27, 4.01, 0.21, hold=True, at=0.45, arc=0.72, tail=0.71)
    for i, (t, n, v) in enumerate(
        [
            (0.204, 69, 0.596),
            (0.939, 74, 0.71),
            (1.458, 76, 0.53),
            (2.18, 81, 0.531),
            (3.84, 76, 0.47),
            (4.465, 74, 0.32),
        ]
    ):
        felt(o, t, n, v, 0.27 * np.sin(i * 1.7), 2.99)
        o.glass(t + 0.043, n + 12, v * 0.19, -0.24 * np.sin(i), 2.321, 0.47)
    phrase(
        o,
        0.141,
        [
            (0.07, 69, 0.528, 0.49),
            (0.793, 74, 0.497, 0.63),
            (1.31, 76, 0.618, 0.59),
            (2.06, 81, 1.39, 0.77),
            (3.583, 79, 0.391, 0.42),
            (4.06, 78, 0.69, 0.61),
        ],
        0.706,
    )
    o.note("hn", 50, 2.19, 3.38, 0.341, hold=True, at=0.861, arc=1.21, pan=0.19, tail=0.628)
    o.note("va", 57, 2.46, 2.94, 0.283, at=0.53, arc=0.94, tail=0.597)
    o.vowels(2.36, 66, 3.21, 0.38, -0.39, 0.71, 0.82, 0.35)
    low(o, 4.48, 26, 0.435, 0.44)
    for i, n in enumerate([45, 50, 57, 62, 64, 69]):
        pluck(o, 4.48 + 0.243 * i, n, 0.38 + 0.052 * i, 0.523 - 0.16 * i, 1.11)
    up(o, 6.0, 0.57)
    sweep(o, 5.352, 0.612, [52, 57, 62, 64, 69, 74, 76, 81], 0.704, -0.56)
    low(o, 6.0, 31, 0.826, 0.85, 0.37)
    # The lines join in a wide 12/8 with a single horn leading the birds.
    chords = [
        (31, 43, 59, 66, 74),
        (30, 45, 54, 62, 76),
        (28, 47, 55, 62, 71),
        (35, 42, 57, 62, 69),
        (31, 43, 59, 66, 76),
    ]
    for j, ch in enumerate(chords):
        t = 6.0 + j * 2
        strings(
            o,
            t,
            1.93,
            ch,
            0.54 + 0.057 * j,
            arc=0.36 + 0.59 * (j == 4),
            choir=0.417 + 0.06 * j,
            brass=0.26 + 0.076 * j,
            release=0.448,
        )
        if j in (1, 2, 4):
            low(o, t, ch[0], 0.476 + 0.07 * j, 0.44 + 0.11 * j)
        for i in range(12):
            which = [1, 2, 3, 4, 2, 3, 1, 3, 2, 4, 3, 2][i]
            weight = [0.492, 0.223, 0.274, 0.411, 0.28, 0.31][i % 6]
            n = ch[which] + (12 if (i == 9 and j > 1) else 0)
            o.note(
                "hp",
                n,
                t + i / 6,
                0.81,
                0.92 * weight,
                pan=0.411 * np.cos(i * 0.61 + j * 0.43),
                tail=0.389,
                room=0.764,
            )
            if i % 3 == 0:
                o.note("cs", ch[1], t + i / 6, 0.195, 0.194 + 0.061 * j, tail=0.111)
        if j >= 3:
            drum(o, t, ch[0], 0.24 + 0.063 * j, j)
    call = [
        (0, 57, 0.69, 0.78),
        (0.738, 62, 0.477, 0.93),
        (1.24, 64, 0.677, 0.91),
        (1.981, 69, 1.259, 1.02),
        (3.294, 66, 0.62, 0.76),
        (4.0, 64, 1.584, 0.86),
        (5.69, 62, 0.281, 0.58),
        (6.02, 61, 1.144, 0.734),
        (7.196, 62, 0.641, 0.76),
        (8.026, 64, 1.745, 0.92),
    ]
    line(
        o,
        "hn",
        6.0,
        [(s, n if n < 65 else 62 if n == 69 else 57, d, v) for s, n, d, v in call],
        0.685,
        -0.226,
    )
    line(o, "vl", 6.0, call, 0.573, -0.477, 12)
    for i in [0, 3, 5, 7, 9]:
        s, n, d, v = call[i]
        felt(o, 6.0 + s, n + 12, 0.59 * v, 0.19, 1.744)
    phrase(
        o,
        9.21,
        [
            (0.07, 78, 0.6, 0.412),
            (0.78, 76, 1.399, 0.531),
            (2.39, 74, 0.414, 0.38),
            (2.84, 71, 1.47, 0.511),
        ],
        0.67,
    )
    o.note("roll", 0, 14.97, 1.553, 0.371, at=0.671, arc=1.23, tail=0.087, pan=-0.29, shade=0.84)
    for i, n in enumerate([45, 50, 52, 57, 62, 67, 69, 73]):
        o.note(
            "cs" if i < 4 else "sp", n, 15.563 + 0.1375 * i, 0.176, 0.469 + i * 0.042, rr=i % 2, tail=0.09
        )
    for g, n in [("hn", 57), ("vl", 76), ("cb", 33), ("va", 61)]:
        o.note(g, n, 15.86, 0.815, 0.517, at=0.226, arc=1.06, tail=0.1)
    sweep(o, 15.987, 0.651, [45, 52, 57, 61, 64, 67, 69, 73, 76, 81], 1.26)
    up(o, 16.731, 1.043)
    # The two syllables sit on an open D with a rising second.
    low(o, 16.747, 26, 1.16, 1.03, 0.81)
    strings(o, 16.753, 2.31, (26, 45, 57, 66, 76), 0.844, 0.25, 0.95, True, 0.83, 0.538)
    o.note("hn", 62, 16.745, 2.23, 0.735, at=0.144, arc=-0.283, hold=True, pan=-0.31, tail=0.32)
    o.note("tr", 69, 16.81, 1.534, 0.324, at=0.289, arc=-0.47, tail=0.51)
    o.vowels(16.67, 74, 2.44, 0.64, 0.22, 0.437, 0.643, 0.421)
    for i, n in enumerate([50, 57, 62, 64, 69, 74, 76]):
        pluck(o, 16.741 + 0.164 * i, n, 0.77 - 0.027 * i, 0.58 - 0.179 * i, 2.83)
    strings(o, 19.0, 1.45, (35, 42, 57, 62, 69), 0.635, 0.61, 0.6, True, 0.426, 0.365)
    wave(o, 19.04, 81, 1.464, 0.67, -0.44)
    up(o, 20.583, 0.614, True)
    low(o, 20.534, 33, 0.698, 0.58)
    o.note("hn", 57, 20.59, 1.13, 0.452, arc=0.83, pan=-0.11, at=0.12, tail=0.327)
    for i in range(7):
        o.note(
            "cs" if i < 4 else "sp",
            [45, 52, 57, 64, 69, 76, 81][i],
            20.72 + i * 0.1667,
            0.133,
            0.49 - 0.017 * i,
            tail=0.077,
        )
    o.glass(21.84, 81, 0.273, 0.12, 1.93, 0.8)


def wake(o):
    # The articulated four-shot figure slows into the much larger torus.
    low(o, 22.0, 26, 0.569, 0.431)
    o.bass(22.0, 26, 3.94, 0.46, at=0.24)
    current(o, 22.16, [45, 52, 57], 4.67, 0.414)
    for i, (s, n, v) in enumerate(
        [
            (22.127, 62, 0.83),
            (22.579, 69, 0.72),
            (22.994, 76, 0.676),
            (23.736, 74, 0.65),
            (24.48, 62, 0.69),
            (24.86, 57, 0.591),
            (25.473, 65, 0.724),
            (26.255, 64, 0.62),
        ]
    ):
        pluck(o, s, n, v, (-1.0) ** i * 0.332, 1.8)
        felt(o, s + 0.02, n - 12, v * 0.609, 0.253 * np.sin(2.0 * i), 1.86)
    o.note("va", 64, 22.31, 2.34, 0.253, hold=True, at=0.49, arc=0.78)
    o.note("vc", 50, 23.81, 2.25, 0.455, hold=True, arc=0.85, at=0.283)
    for j, ch in enumerate([(26, 45, 57, 62, 76), (26, 45, 57, 65, 74), (29, 41, 57, 64, 72)]):
        t = 22.0 + 2 * j
        pulse(o, t, ch, 0.385 + j * 0.092, [2, 1, 0][j], 0.26 * j)
        if j > 0:
            o.boom(t, ch[0], 0.4 + 0.105 * j)
            o.boom(t + 1.505, ch[0], 0.29 + 0.069 * j)
    o.note("cb", 29, 26.0, 1.9, 0.51, hold=True, at=0.367, arc=0.813)
    o.bass(26.0, 29, 1.87, 0.406)
    o.note("hn", 53, 26.0, 1.91, 0.481, at=0.33, arc=1.287, hold=True)
    for n in [69, 72, 76]:
        o.note(
            "vl",
            n,
            26.0 + (n - 69) * 0.127,
            1.811 - (n - 69) * 0.124,
            0.369,
            hold=True,
            at=0.271,
            arc=0.946,
        )
    sweep(o, 27.23, 0.773, [45, 50, 53, 57, 60, 65, 69, 72, 74, 76], 0.886, 0.64)
    up(o, 27.98, 0.736, True)
    low(o, 28.0, 34, 0.842, 0.97, 0.53)
    strings(o, 28.0, 2.53, (34, 41, 57, 65, 72), 0.68, 0.343, 0.52, True, 0.56, 0.61)
    line(
        o,
        "hn",
        28.0,
        [
            (0, 53, 0.666, 0.73),
            (0.768, 58, 0.682, 0.83),
            (1.506, 60, 1.018, 0.956),
            (2.55, 55, 0.48, 0.621),
            (3.044, 57, 0.794, 0.72),
        ],
        0.699,
        -0.193,
        shadow=0.533,
    )
    o.note("vl", 77, 28.02, 1.82, 0.325, hold=True, pan=-0.09, arc=0.56, tail=0.5)
    wave(o, 28.01, 81, 2.047, 0.817, -0.463)
    pulse(o, 28.0, (34, 41, 57, 65, 72), 0.477, 1)
    strings(o, 30.444, 1.442, (36, 43, 55, 64, 74), 0.61, 0.831, 0.481, True, 0.523, 0.229)
    low(o, 30.5, 36, 0.596, 0.568)
    drum(o, 30.0, 36, 0.531, 2)
    for i, n in enumerate([43, 48, 52, 55, 57, 60, 64, 67, 69, 72, 74, 76]):
        o.note(
            "cs" if n < 59 else "sp", n, 30.48 + i * 0.126, 0.127, 0.33 + 0.024 * i, tail=0.082, rr=i % 2
        )
    up(o, 32.0, 0.91)
    # Three changes of collective objective, made by one population.
    chapters = [
        (26, 45, 53, 64, 74),
        (24, 43, 55, 62, 76),
        (34, 41, 57, 65, 72),
        (31, 43, 58, 65, 74),
        (33, 45, 55, 62, 76),
        (34, 41, 53, 62, 69),
        (36, 43, 55, 64, 74),
        (38, 45, 57, 64, 77),
        (29, 41, 57, 64, 72),
    ]
    for j, ch in enumerate(chapters):
        t = 32 + j * 2
        rel = [0.87, 0.79, 0.74, 0.81, 0.924, 0.816, 0.744, 0.782, 0.714][j]
        d = 1.93 if j != 8 else 1.52
        strings(
            o,
            t,
            d,
            ch,
            rel,
            0.24 + 0.15 * (j % 3),
            0.55 if j in (0, 1, 2, 5, 7) else 0.0,
            True,
            0.544 + 0.137 * (j % 3 == 1),
            0.38,
        )
        low(o, t, ch[0], rel * 1.079, 0.823, 0.65 if j in (0, 5) else 0.0)
        if j in (0, 1, 4, 5, 6):
            fan(o, t, ch, rel * 0.83, j)
        else:
            pulse(o, t, ch, rel * 0.823, 0, ((j % 3 + 1) * 0.247))
        if j < 8:
            drum(o, t, ch[0], rel * 0.711, j)
        if j < 7:
            for s in [0.0, 0.75, 1.5]:
                o.note(
                    "hp",
                    ch[3] + (5 if s == 0.75 else 0),
                    t + s,
                    0.705,
                    0.41,
                    pan=0.17 - s * 0.5,
                    tail=0.223,
                )
    # Fragments peel into separate stereo desks as the ring divides.
    theme = [
        (0, 57, 0.681, 0.96),
        (0.75, 62, 0.44, 0.823),
        (1.25, 64, 0.7, 0.92),
        (2, 67, 1.401, 1.0),
        (3.5, 64, 0.45, 0.72),
        (4.0, 65, 0.723, 0.92),
        (4.75, 62, 1.116, 0.77),
    ]
    line(o, "hn", 32.0, [(s, n - 12 if n > 64 else n, d, v) for s, n, d, v in theme], 0.77, -0.25)
    line(o, "vl", 32.0, theme, 0.647, -0.524, 12)
    for j in range(2):
        t = 36.84 + j * 0.522
        side = (-1) ** j * 0.631
        wave(o, t, 81 - 2 * j, 1.918, 0.824, side)
        o.note("hn", 53 + 5 * j, t, 2.41, 0.46, hold=True, arc=0.56, pan=side)
    o.note("tr", 69, 37.113, 1.33, 0.369, pan=-0.16, at=0.282, tail=0.516)
    o.note("tr", 67, 38.57, 1.22, 0.386, pan=0.28, at=0.151, tail=0.4)
    line(
        o,
        "va",
        39.251,
        [
            (0, 58, 0.421, 0.63),
            (0.5, 62, 0.689, 0.82),
            (1.25, 64, 0.473, 0.94),
            (1.75, 67, 0.687, 0.97),
            (2.5, 64, 0.244, 0.717),
        ],
        0.629,
        0.03,
        shadow=0.64,
    )
    up(o, 41.92, 1.04, True)
    sweep(o, 41.21, 0.772, [45, 50, 55, 57, 62, 64, 67, 69, 74, 76, 81], 1.074, -0.81)
    for j in range(18):
        s = 42.0 + j / 6
        n = [53, 57, 62, 65, 69, 74, 77, 74, 69, 65, 62, 57, 55, 60, 62, 64, 67, 74][j]
        pluck(o, s, n, 0.738 - 0.146 * (j % 3), 0.59 * np.cos(np.pi * j / 6), 0.942)
    line(
        o,
        "hn",
        42.0,
        [
            (0, 53, 1.12, 0.98),
            (1.17, 57, 0.74, 0.87),
            (2.0, 55, 1.415, 0.855),
            (3.542, 60, 0.41, 0.78),
            (4.0, 62, 1.7, 1.0),
            (5.803, 57, 1.893, 0.88),
        ],
        0.751,
        -0.1,
        shadow=0.682,
    )
    phrase(
        o,
        45.41,
        [
            (0, 76, 0.39, 0.45),
            (0.63, 77, 0.491, 0.628),
            (1.24, 76, 0.893, 0.682),
            (2.293, 74, 0.443, 0.647),
            (2.87, 72, 0.892, 0.585),
        ],
        0.679,
    )
    for i in range(9):
        n = [74, 69, 67, 65, 64, 60, 57, 53, 50][i]
        o.note(
            "hp",
            n,
            48.52 + 0.96 * (i / 8.0) ** 0.81,
            1.07,
            0.37 + i * 0.053,
            pan=0.53 - 0.116 * i,
            tail=0.36,
        )
    o.glass(49.64, 86, 0.46, 0.042, 2.21, 0.37)
    up(o, 49.54, 0.463, True)


def memory(o):
    # Notes at half speed under their own afterimages. Each echo is a
    # different desk: the dry hammer, the plucked string, the singing edge.
    current(o, 49.87, [50, 57, 64], 4.35, 0.54)
    low(o, 50.0, 26, 0.531, 0.279)
    o.note("vc", 50, 50.0, 3.67, 0.391, at=0.576, hold=True, arc=0.632, tail=0.74)
    o.bass(50.0, 26, 3.971, 0.454, at=0.261)
    melody = [
        (0.0, 57, 0.783),
        (0.737, 62, 0.86),
        (1.24, 64, 0.74),
        (1.978, 69, 0.961),
        (3.221, 65, 0.651),
        (3.946, 64, 0.83),
        (4.93, 60, 0.67),
        (5.47, 62, 0.687),
        (6.0, 65, 0.93),
        (7.51, 64, 0.76),
        (8.248, 60, 0.681),
        (9.005, 57, 0.69),
    ]
    for j, (s, n, v) in enumerate(melody):
        t = 50.126 + s
        pan = -0.21 + 0.29 * np.sin(j * 0.85)
        felt(o, t, n, v, pan, 2.712)
        o.note("hp", n + 12, t + 0.329, 1.26, 0.414 * v, pan=-pan - 0.13, tail=0.461, room=0.8)
        o.glass(t + 0.674, n + 12, 0.17 * v, -pan, 0.986, 0.39)
        if j in (0, 3, 5, 8, 11):
            o.note("sp", n, t + 0.85, 0.19, 0.227, pan=0.51, tail=0.093)
    for j, ch in enumerate(
        [(26, 45, 53, 64, 69), (24, 43, 55, 64, 72), (34, 41, 57, 62, 77), (33, 45, 52, 60, 76)]
    ):
        t = 52.0 + 2 * j
        strings(
            o,
            t,
            1.89,
            ch,
            0.418 + j * 0.039,
            0.511,
            0.31 + 0.066 * j,
            True,
            0.07 if j < 3 else 0.25,
            0.567,
        )
        for i in range(3):
            n = ch[i + 1]
            o.note(
                "cs" if n < 57 else "sp",
                n,
                t + i * 0.693,
                0.227,
                0.24 + 0.086 * (i == 0),
                pan=-0.31 + 0.31 * i,
                tail=0.163,
            )
        if j == 2:
            low(o, t, 34, 0.59, 0.47)
    phrase(
        o,
        53.83,
        [
            (0.087, 69, 0.9, 0.633),
            (1.11, 67, 0.653, 0.53),
            (1.909, 65, 1.59, 0.671),
            (3.86, 64, 1.29, 0.58),
        ],
        0.72,
    )
    o.note("hn", 53, 56.0, 1.78, 0.378, at=0.31, arc=0.73, hold=True, tail=0.537)
    sweep(o, 58.47, 1.481, [45, 50, 52, 57, 60, 64, 69, 74, 76, 81], 0.764, 0.68)
    up(o, 60.12, 0.59, True)
    for j, ch in enumerate(
        [
            (26, 45, 57, 62, 76),
            (29, 41, 57, 64, 72),
            (31, 43, 58, 62, 74),
            (24, 43, 55, 64, 72),
            (33, 45, 57, 64, 74),
        ]
    ):
        t = 60.0 + 2 * j
        low(o, t, ch[0], 0.618 - 0.212 * (j % 2), 0.5)
        strings(
            o,
            t,
            1.914,
            ch,
            0.492 + 0.049 * j,
            0.48,
            0.434 if j < 3 else 0.33,
            True,
            0.16 + 0.082 * j,
            0.452,
        )
        for i in range(5):
            n = ch[[1, 2, 3, 1, 4][i]]
            o.note(
                "cs" if n < 57 else "sp",
                n,
                t + 0.4 * i,
                0.157,
                0.49 - 0.16 * (i % 2),
                pan=-0.38 + 0.207 * i,
                tail=0.13,
            )
            o.note(
                "hp",
                n + 12 * (i % 2),
                t + 0.4 * i + 0.02,
                0.701,
                0.459 - 0.141 * (i % 2),
                pan=0.52 - 0.239 * i,
                tail=0.253,
            )
        if j % 2 == 1:
            o.note("k1", 45 + j, t + 1.61, 0.4, 0.32, pan=0.17)
    for i, (s, n, v) in enumerate(melody[:10]):
        f = 1.036 * s
        felt(o, 60.24 + f, n, v * 0.849, 0.261, 2.081)
        o.glass(60.636 + f, n + 12, 0.292 * v, -0.31, 1.72, 0.67)
    line(
        o,
        "vc",
        61.5,
        [
            (0.0, 45, 0.47, 0.67),
            (0.527, 50, 0.738, 0.81),
            (1.286, 52, 0.71, 0.702),
            (1.993, 57, 1.056, 0.941),
            (3.12, 55, 0.346, 0.81),
            (3.531, 53, 0.972, 0.83),
            (4.692, 52, 1.167, 0.78),
            (6.0, 50, 1.818, 0.769),
        ],
        0.61,
        0.22,
        shadow=0.54,
    )
    for i in range(6):
        t = 68.551 + 0.213 * i
        n = [81, 76, 74, 69, 64, 57][i]
        pluck(o, t, n, 0.52 + 0.06 * i, 0.45 - 0.164 * i, 1.033)
    up(o, 69.834, 0.736, True)


def territory(o):
    # The map begins in free time. The first turns restore a regular pulse.
    low(o, 70.0, 26, 0.694, 0.693)
    current(o, 70.12, [50, 57, 65], 5.883, 0.41)
    o.bass(70.0, 26, 3.99, 0.531)
    o.note("cb", 38, 70.0, 3.62, 0.414, arc=0.69, hold=True, at=0.68)
    o.note("va", 64, 70.12, 3.09, 0.318, pan=-0.27, at=0.731, arc=0.6, tail=0.543)
    for i in range(3):
        t = 70.37 + 0.692 * i
        n = [50, 57, 65][i]
        felt(o, t, n, 0.76, -0.216 + i * 0.264, 2.67)
        o.note("cs" if i < 2 else "sp", n, t, 0.187, 0.462, pan=-0.41 + i * 0.33, tail=0.147)
    for i in range(8):
        t = 71.75 + i * 0.25
        o.note(
            "cs" if i % 2 == 0 else "sp",
            (38, 62, 45, 57)[i % 4],
            t,
            0.116,
            0.32 + 0.036 * i,
            pan=(-1.0) ** i * 0.334,
            tail=0.09,
        )
    o.note("hn", 50, 71.56, 2.37, 0.451, hold=True, at=0.81, arc=1.01, tail=0.284)
    up(o, 73.88, 0.71, True)
    chords = [
        (26, 45, 53, 64, 69),
        (29, 41, 57, 64, 72),
        (28, 47, 55, 62, 76),
        (26, 45, 53, 64, 74),
        (33, 45, 55, 62, 70),
    ]
    for j, b in enumerate(chords):
        t = 74.0 + 2 * j
        strings(
            o,
            t,
            1.926,
            b,
            0.481 + 0.056 * j,
            0.78 - 0.24 * (j % 2),
            0.274 if j == 3 else 0.0,
            True,
            0.248 + 0.079 * j,
            0.241,
        )
        low(o, t, b[0], 0.589 + 0.058 * j, 0.643, 0.22 * (j % 2))
        pulse(o, t, b, 0.61 + j * 0.064, 0 if j != 2 else 1, 0.19 + 0.117 * j)
        if j != 2:
            drum(o, t, b[0], 0.47 + 0.06 * j, j)
        if j in (0, 1, 3):
            wave(o, t + 0.22, 81 - 2 * (j % 2), 1.434, 0.58, 0.53 * (-1) ** j)
    line(
        o,
        "vl",
        74.0,
        [
            (0.0, 65, 0.704, 0.69),
            (0.749, 64, 0.431, 0.61),
            (1.247, 62, 0.647, 0.66),
            (2.0, 69, 1.018, 0.86),
            (3.125, 67, 0.274, 0.517),
            (3.5, 64, 0.41, 0.61),
            (4.0, 62, 1.651, 0.754),
            (5.75, 64, 0.23, 0.54),
            (6.0, 65, 1.691, 0.82),
        ],
        0.656,
        -0.335,
        12,
    )
    o.boom(78.48, 28, 0.827)
    for i, n in enumerate([53, 57, 60, 64, 67, 69, 72, 76]):
        o.note("hp", n, 78.49 + i * 0.135, 0.636, 0.612, pan=0.48 - i * 0.146, tail=0.302)
    o.note("hn", 53, 79.98, 1.864, 0.74, hold=True, arc=0.36, tail=0.292)
    o.note("hn", 52, 81.97, 1.821, 0.673, arc=1.179, tail=0.19, hold=True)
    for i, n in enumerate([45, 50, 52, 55, 57, 58, 62, 64, 69, 70, 74, 76]):
        o.note(
            "cs" if i < 6 else "sp",
            n,
            82.46 + 0.124 * i,
            0.111,
            0.36 + i * 0.037,
            pan=0.419 - 0.082 * i,
            rr=i % 2,
            tail=0.084,
        )
    o.note("roll", 0, 82.94, 0.99, 0.325, at=0.43, arc=1.19, pan=-0.21, tail=0.061)
    up(o, 84.056, 0.793)
    # The three chord attacks share the construction of the doorway.
    low(o, 84.0, 34, 1.06, 0.975, 0.46)
    strings(o, 84.0, 1.914, (34, 41, 57, 62, 77), 0.773, 0.54, 0.476, True, 0.775, 0.32)
    for i, notes in enumerate([(41, 53, 62), (46, 57, 65), (50, 58, 69)]):
        t = 83.75 + i * 0.376
        for g, n in zip(["br", "hn", "vl"], notes):
            o.note(g, n, t, 0.287, 0.664 - 0.067 * i, pan=0.39 - 0.324 * i, tail=0.193)
        o.note("bd3", 0, t, 0.78, 0.33, pan=0.08, tail=0.194)
    chords = [
        (24, 43, 55, 64, 72),
        (26, 45, 57, 65, 74),
        (34, 41, 53, 62, 69),
        (33, 45, 55, 64, 74),
        (31, 43, 59, 66, 74),
        (33, 45, 55, 64, 71),
    ]
    for j, b in enumerate(chords):
        t = 86.0 + 2 * j
        strings(
            o,
            t,
            1.944,
            b,
            0.71 + 0.075 * (j % 2),
            0.42,
            0.53 if j >= 3 else 0.27,
            True,
            0.59 + 0.076 * (j % 3),
            0.32,
        )
        low(o, t, b[0], 0.823 + 0.082 * (j % 2), 0.92, 0.69 if j in (2, 4) else 0.0)
        if j in [0, 1, 5]:
            pulse(o, t, b, 0.726, 0 if j != 5 else 3, 0.58)
        else:
            fan(o, t, b, 0.806, j)
        if j < 5:
            drum(o, t, b[0], 0.707, j + 1)
        if j % 2 == 1 and j != 5:
            o.note("sd2", 0, t + 1.533, 0.419, 0.224, pan=-0.286, room=0.68)
    line(
        o,
        "hn",
        85.5,
        [
            (0.0, 53, 0.411, 0.69),
            (0.5, 55, 1.2, 0.914),
            (1.749, 60, 0.697, 0.77),
            (2.5, 62, 1.389, 1.0),
            (3.99, 57, 0.462, 0.65),
            (4.5, 58, 1.166, 0.904),
            (5.72, 57, 0.741, 0.793),
            (6.499, 52, 1.861, 0.97),
            (8.5, 55, 1.451, 0.99),
            (10.0, 59, 0.374, 0.629),
            (10.54, 57, 1.245, 0.873),
        ],
        0.741,
        -0.247,
        shadow=0.681,
    )
    line(
        o,
        "tr",
        90.0,
        [
            (0, 65, 1.299, 0.67),
            (1.49, 62, 0.456, 0.57),
            (2.0, 64, 1.771, 0.761),
            (4.0, 66, 0.77, 0.71),
            (4.807, 67, 0.622, 0.73),
            (5.51, 69, 1.83, 0.661),
        ],
        0.534,
        0.194,
    )
    sweep(o, 89.133, 0.834, [45, 50, 53, 57, 62, 64, 65, 69, 74, 76], 0.861, -0.577)
    up(o, 90.0, 0.787)
    up(o, 93.995, 0.912, True)
    for i, n in enumerate([45, 52, 57, 62, 64, 69, 74, 76, 78, 81, 83]):
        o.note("hp", n, 92.98 + 0.094 * i, 0.797, 0.331 + 0.043 * i, pan=0.676 - 0.124 * i, tail=0.378)
    for i, n in enumerate([62, 69, 76, 78]):
        pluck(o, 94.0 + i * 0.456, n, 0.763 - 0.072 * i, -0.416 + 0.244 * i, 2.14)
    # The fleet count changes while the listener can still hear the pulse.
    low(o, 98.0, 26, 0.728, 0.62)
    current(o, 97.94, [45, 57, 64], 3.0, 0.424)
    o.note("va", 57, 98.0, 2.912, 0.336, at=0.311, arc=0.75, hold=True)
    o.note("cb", 38, 98.0, 2.811, 0.526, at=0.281, arc=0.54, hold=True)
    for i in range(14):
        n = [50, 57, 62, 64, 69, 74, 76][i % 7]
        side = (-1.0) ** i * (0.613 - 0.148 * (i % 4))
        o.note(
            "cs" if i % 7 < 2 else "sp",
            n,
            98.124 + i * 0.199,
            0.128,
            0.361 + 0.181 * (i % 2 == 0),
            pan=side,
            tail=0.104,
        )
        o.note("hp", n, 98.125 + i * 0.199, 0.716, 0.473, pan=-side, tail=0.217)
    o.boom(100.995, 26, 0.686)
    o.bass(101.0, 26, 2.361, 0.397, at=0.17)
    for i, n in enumerate([74, 69, 65, 64, 62, 57]):
        felt(o, 101.12 + 0.211 * i, n, 0.492 - i * 0.024, -0.31 + i * 0.119, 1.37)
    o.note("hn", 50, 102.11, 1.519, 0.492, at=0.624, arc=1.24, tail=0.171, hold=True)
    o.note("vl", 69, 102.282, 1.344, 0.364, at=0.556, arc=1.13, tail=0.133, pan=-0.42, hold=True)
    sweep(o, 102.815, 0.911, [42, 45, 50, 54, 57, 62, 64, 66], 0.748, 0.64)
    up(o, 103.725, 0.74, True)
    low(o, 103.733, 26, 0.945, 0.92, 0.41)
    strings(o, 103.736, 2.133, (26, 45, 57, 66, 76), 0.758, 0.441, 0.79, True, 0.527, 0.496)
    o.note("hn", 62, 103.741, 2.0, 0.56, hold=True, at=0.214, arc=0.24, tail=0.382)
    for i, n in enumerate([50, 57, 62, 64, 66, 69, 74, 78]):
        pluck(o, 103.726 + 0.25 * i, n, 0.68 - 0.047 * (i % 3), 0.68 - 0.178 * i, 1.76)
    strings(o, 105.968, 1.78, (33, 45, 57, 64, 74), 0.591, 0.718, 0.421, True, 0.37, 0.153)
    for i in range(8):
        o.note(
            "cs" if i % 2 == 0 else "sp",
            [45, 62, 52, 64][i % 4],
            105.986 + 0.25 * i,
            0.137,
            0.48 - 0.025 * i,
            tail=0.119,
            rr=int(i % 3 == 2),
        )
    o.boom(106.0, 33, 0.571)
    up(o, 107.806, 0.524, True)


def distance(o):
    # Pull the orchestra out, keeping one off-centre heartbeat.
    low(o, 108.0, 33, 0.561, 0.43)
    pluck(o, 108.0, 57, 0.76, 0.11, 1.91)
    o.bass(108.0, 33, 3.58, 0.31)
    o.note("vc", 45, 108.0, 3.76, 0.36, arc=0.81, at=0.48, hold=True)
    o.note("va", 64, 108.26, 2.267, 0.21, arc=0.71, at=0.43, hold=True, tail=0.62)
    for i in range(9):
        s = 108.5 + i
        x = (-1) ** i
        o.note("cs", 45 if i % 3 else 38, s, 0.128, 0.45 + i * 0.014, tail=0.087, pan=0.18 * x)
        o.note("sp", 57 + i % 2 * 5, s + 0.252, 0.122, 0.268 + 0.016 * i, tail=0.069, pan=-0.44 * x)
        if i > 4:
            o.note("cs", 50, s + 0.628, 0.165, 0.346, rr=1, tail=0.123)
        if i < 8:
            o.boom(s, 33, 0.288 + i * 0.022)
    # Two related figures heard on opposite sides.
    for q in range(2):
        s = 111.266 + 2.706 * q
        p = 0.45 - 0.802 * q
        o.note("hn", 50 - q * 5, s - 0.23, 1.967, 0.446, arc=0.71, pan=p, at=0.428, hold=True)
        for k, (d, n) in enumerate([(0, 62), (0.712, 69), (1.19, 76), (1.68, 74)]):
            pluck(o, s + d, n - q * 5, 0.593 - 0.071 * k, p + 0.066 * (k - 2), 1.42)
        o.note("vl", 69 - q * 5, s + 0.4, 1.73, 0.272, arc=0.88, pan=-p, at=0.342, tail=0.49)
        o.note("cb", 33, s - 0.63, 2.66, 0.405, arc=0.673, hold=True)
    o.bass(111.94, 26, 3.46, 0.484)
    for i in range(12):
        t = 115.39 + i * 0.16667
        n = [45, 50, 52, 58, 62, 64][i % 6]
        o.note("cs" if n <= 54 else "sp", n, t, 0.114, 0.33 + 0.026 * i, rr=i % 2, tail=0.078)
    up(o, 117.448, 0.611, True)
    for chair, n, v in [
        ("br", 46, 0.49),
        ("hn", 52, 0.431),
        ("vl", 69, 0.274),
        ("vl", 70, 0.303),
        ("va", 64, 0.375),
    ]:
        o.note(chair, n, 115.7, 1.678, v, arc=1.35, tail=0.081, at=0.487, hold=True)
    # Static hold: the collision only belongs to a forecast, not the flight.
    low(o, 117.478, 33, 0.952, 0.88)
    for j in range(3):
        s = 117.66 + j
        o.boom(s, 33, 0.562 - j * 0.059)
        o.boom(s + 0.122, 33, 0.396 - j * 0.034)
        o.note("cs", 45, s, 0.082, 0.336, pan=-0.11, tail=0.077)
        o.note("sp", 58, s + 0.122, 0.078, 0.275, pan=0.231, tail=0.084)
    for n, pan in [(57, -0.32), (58, 0.34), (64, -0.1)]:
        o.note("va", n, 117.51, 2.56, 0.215, at=0.461, arc=0.49, tail=0.347, pan=pan)
    o.bass(117.46, 33, 2.61, 0.319, at=0.68)
    # Rallentando in negative: increasingly short gestures, then a very small sound.
    for j in range(14):
        u = j / 14
        s = 120.319 + 1.956 * (1 - (1 - u) ** 1.412)
        n = [38, 45, 50, 52, 55, 57, 58, 62, 64, 69, 70, 74, 76, 81][j]
        o.note("cs" if j < 6 else "sp", n, s, 0.144, 0.36 + j * 0.024, tail=0.076)
        if j in (0, 4, 7, 10, 12):
            o.note("k1" if j % 2 else "k2", 45 + j % 4, s, 0.211, 0.357 + j * 0.022, tail=0.158)
    for k, n in [("cb", 33), ("br", 45), ("hn", 52), ("vl", 69), ("vl", 76)]:
        o.note(k, n, 120.27, 1.913, 0.58 if n < 67 else 0.451, arc=1.32, at=0.53, tail=0.096, hold=True)
    up(o, 122.259, 0.465, True)
    o.glass(122.495, 93, 0.26, 0.0, 1.362, sheen=0.8)
    o.glass(122.501, 81, 0.238, -0.16, 1.61, sheen=0.6)
    # Noise and reverb fall away for the instant that the two rims separate.
    for key, b in o.channels.items():
        j0 = int(122.221 * SR)
        j1 = int(123.026 * SR)
        tm = np.arange(j0, j1) / SR
        b[j0:j1] *= (
            1.0
            - (1.0 - (0.35 if key == "glass" else 0.078))
            * smooth(tm, 122.221, 122.394)
            * smooth(tm, 123.026, 122.641)
        )[:, None].astype("f4")
    sweep(o, 122.811, 0.929, [45, 50, 57, 62, 64, 69, 74, 76, 78], 0.946, 0.67)
    up(o, 123.76, 0.917, True)
    low(o, 123.754, 26, 1.1, 1.0, 0.76)
    strings(o, 123.758, 2.498, [26, 45, 57, 66, 76], 0.826, 0.314, choir=0.816, brass=0.733, release=0.56)
    o.note("hn", 50, 123.767, 2.422, 0.723, hold=True, pan=-0.317, arc=0.11)
    for j, n in enumerate([62, 69, 76, 78]):
        pluck(o, 123.77 + j * 0.502, n, 0.86 - 0.086 * j, -0.42 + j * 0.25, 2.23)
    for i in range(5):
        o.note("cs", 50 if i % 2 else 45, 125.375 + i * 0.219, 0.129, 0.446 + i * 0.037, tail=0.098)


def through(o):
    # Arc of the crossing. In the last bar the players lift their bows
    # in sequence until only the 14 notes of the ring remain.
    up(o, 126.474, 1.31)
    o.note("roll", 0, 125.035, 1.461, 0.387, pan=-0.26, at=0.46, tail=0.09, shade=0.93, arc=1.52)
    chords = [(31, 43, 59, 66, 74), (30, 45, 54, 62, 69), (33, 45, 57, 64, 71), (35, 42, 57, 62, 66)]
    for j, b in enumerate(chords):
        t = 126.5 + j * 2.0
        v = [0.919, 0.813, 0.927, 0.837][j]
        strings(o, t, 1.968, b, v, 0.268, 0.89, True, 0.829, 0.411)
        low(o, t, b[0], 1.074 - 0.119 * (j % 2), 0.98, 0.911 if j in (0, 2) else 0.0)
        pulse(o, t, b, 0.843, 0 if j != 3 else 2, 0.437 if j < 3 else 0.171)
        drum(o, t, b[0], 0.671 if j < 3 else 0.398, j)
        if j != 3:
            fan(o, t, b, 0.366, j)
    flight = [
        (0, 59, 0.693, 0.865),
        (0.75, 62, 0.43, 1.0),
        (1.252, 64, 0.698, 0.876),
        (2.0, 66, 1.206, 1.0),
        (3.253, 64, 0.694, 0.894),
        (4.0, 62, 0.496, 0.816),
        (4.5, 64, 1.47, 1.0),
        (6.0, 62, 1.7, 0.837),
    ]
    line(o, "hn", 126.502, flight, 0.765, -0.241, shadow=0.727)
    line(
        o,
        "tr",
        126.529,
        [
            (0.0, 67, 1.261, 0.804),
            (1.5, 69, 0.469, 0.681),
            (2.018, 69, 1.792, 0.793),
            (4.01, 69, 0.479, 0.75),
            (4.522, 73, 0.703, 0.83),
            (5.261, 71, 0.663, 0.84),
            (6.0, 69, 1.47, 0.74),
        ],
        0.49,
        0.171,
    )
    for i, n in enumerate([62, 69, 76, 81, 76, 74, 69, 66]):
        pluck(o, 126.51 + 0.5 * i, n, 0.612, 0.29 * np.sin(1.963 * i), 1.82)
    sweep(o, 129.98, 0.521, [45, 50, 54, 57, 62, 64, 69, 73, 76, 81], 0.937, -0.699)
    up(o, 130.54, 0.912, True)
    o.note("tr", 74, 132.48, 1.516, 0.371, at=0.336, arc=-0.4, tail=0.691, pan=0.299)
    o.bass(134.5, 35, 1.5, 0.292)
    current(o, 133.878, [54, 62, 69], 2.43, 0.323)
    for i, n in enumerate([62, 64, 66, 69, 71, 74, 78]):
        side = np.sin(2.74 + np.pi * i / 7.0) * 0.691
        pluck(o, 134.36 + 0.201 * i, n, 0.699 - 0.034 * i, side, 2.131)
        o.glass(134.423 + 0.201 * i, n + 12, 0.237, -side, 1.691, 0.69)
    # The amber and blue groups are scored in sixes and eights, running
    # at the same bar length. Both motifs meet on the downbeat.
    chords = [(31, 43, 59, 66, 74), (35, 42, 57, 62, 69), (28, 47, 55, 62, 71), (33, 45, 57, 64, 74)]
    for j, b in enumerate(chords):
        t = 136.0 + j * 2
        current(o, t, [b[2], b[3], b[4]], 1.941, 0.351)
        low(o, t, b[0], 0.46 + j * 0.098, 0.419 + 0.11 * j)
        o.bass(t, b[0], 1.93, 0.373 + 0.07 * j, at=0.203)
        o.note("vc", b[1], t, 1.94, 0.371 + 0.057 * j, hold=True, arc=0.691, tail=0.493)
        if j >= 2:
            o.note("cb", b[0], t, 1.83, 0.449, hold=True, at=0.253, arc=0.62)
            o.note("va", b[2], t, 1.79, 0.326, hold=True, arc=0.65, pan=0.12, tail=0.36)
        for i in range(8):
            n = b[[1, 2, 3, 2, 1, 2, 4, 3][i]]
            v = 0.347 + 0.041 * j - 0.131 * (i % 2)
            o.note(
                "cs" if n < 55 else "sp",
                n,
                t + 0.25 * i,
                0.143,
                v,
                pan=-0.431 + 0.239 * np.cos(t * 0.43 + i * 0.936),
                tail=0.099,
                rr=i % 2,
            )
        for i in range(6):
            n = b[[3, 4, 2, 3, 2, 4][i]]
            v = 0.44 - 0.081 * (i % 3) + 0.056 * j
            side = 0.424 + 0.21 * np.sin(i * 0.99 + t)
            pluck(o, t + i / 3, n, v, side, 1.24)
        if j >= 1:
            felt(o, t, b[1] + 12, 0.578, -0.186, 2.744)
    phrase(
        o,
        136.16,
        [
            (0.0, 78, 0.633, 0.491),
            (0.754, 79, 0.714, 0.572),
            (1.524, 83, 0.966, 0.697),
            (2.61, 81, 0.494, 0.543),
            (3.23, 78, 0.63, 0.513),
            (3.997, 76, 1.46, 0.612),
        ],
        0.547,
    )
    line(
        o,
        "hn",
        139.759,
        [
            (0, 54, 0.221, 0.591),
            (0.246, 55, 0.933, 0.65),
            (1.32, 59, 0.675, 0.74),
            (2.19, 57, 1.828, 0.81),
        ],
        0.562,
        -0.2,
        shadow=0.479,
    )
    o.note("vl", 76, 141.81, 1.938, 0.34, pan=-0.438, at=0.386, arc=1.0, tail=0.58)
    sweep(o, 143.437, 1.083, [45, 50, 54, 57, 62, 64, 66, 69, 71, 74, 76], 0.821)
    up(o, 144.463, 0.591, True)
    # Aerial pearls. The tempo remains under the surface.
    strings(o, 144.05, 1.889, (26, 45, 57, 66, 76), 0.563, 0.399, 0.617, True, 0.327, 0.546)
    o.boom(144.173, 26, 0.824)
    o.note("vl", 81, 144.22, 1.727, 0.286, at=0.421, arc=0.394, pan=-0.526, tail=0.414)
    up(o, 146.0, 0.81)
    for j, b in enumerate(
        [
            (31, 43, 59, 66, 74),
            (33, 45, 57, 64, 71),
            (35, 42, 57, 62, 66),
            (30, 45, 54, 62, 69),
            (31, 43, 59, 66, 76),
        ]
    ):
        t = 146.0 + j * 2.0
        d = 1.946 if j != 4 else 1.312
        v = [0.68, 0.704, 0.792, 0.837, 0.677][j]
        strings(o, t, d, b, v, 0.44, 0.724 + 0.117 * (j % 2), True, v * 0.783, 0.468 if j != 4 else 0.71)
        low(o, t, b[0], 0.821 + 0.064 * (j % 2), 0.783, 0.516 if j in (0, 3) else 0.0)
        if j < 4:
            pulse(o, t, b, 0.554 + 0.091 * (j % 2), 1 if j == 0 else 0, 0.314)
            if j > 0:
                drum(o, t, b[0], 0.414 + j * 0.042, j)
            for i in range(6):
                n = b[[1, 2, 3, 4, 3, 2][i]]
                o.note(
                    "hp",
                    n,
                    t + i / 3,
                    0.881,
                    0.511 - 0.079 * (i % 3),
                    pan=0.49 * np.sin(i * 1.047 + j),
                    tail=0.29,
                )
    n = [
        (0.0, 59, 0.674, 0.836),
        (0.734, 62, 0.471, 0.91),
        (1.25, 64, 0.69, 0.911),
        (2.0, 64, 1.216, 0.944),
        (3.267, 61, 0.691, 0.776),
        (4.0, 62, 1.937, 0.989),
        (6.0, 57, 1.179, 0.804),
        (7.271, 59, 0.63, 0.817),
        (8.0, 62, 1.328, 0.92),
    ]
    line(o, "hn", 146.0, n, 0.736, -0.271, shadow=0.682)
    line(
        o,
        "vl",
        146.0,
        [
            (0, 66, 1.43, 0.743),
            (1.5, 67, 0.413, 0.64),
            (2.0, 69, 1.63, 0.766),
            (3.76, 67, 0.23, 0.514),
            (4.0, 66, 1.39, 0.779),
            (5.5, 64, 0.44, 0.593),
            (6.0, 62, 0.759, 0.69),
            (6.81, 64, 0.603, 0.683),
            (7.5, 66, 0.447, 0.797),
            (8.0, 67, 1.393, 0.64),
        ],
        0.572,
        -0.18,
        12,
    )
    sweep(o, 151.489, 0.493, [47, 54, 59, 62, 66, 69, 71, 74, 78], 0.741, 0.58)
    up(o, 151.969, 0.693, True)
    for i, n in enumerate([62, 69, 71, 74, 78, 76]):
        s = 154.157 + i * 0.322
        pluck(o, s, n, 0.685 - i * 0.04, 0.55 - i * 0.194, 1.975)
    current(o, 155.31, [57, 64, 76], 2.47, 0.397)
    air(o, 155.664, 76, 1.296, 0.376, -0.173, -0.47, 0.694)


def home(o):
    # All 14 threads are reflected in the eye. Repeat the call of the
    # opening tern in the wide hall, this time answered by the full band.
    for i, (n, t, v) in enumerate(
        [(69, 157.674, 0.597), (74, 158.353, 0.655), (76, 158.94, 0.7), (81, 159.786, 0.61)]
    ):
        felt(o, t, n, v, -0.226 + 0.112 * i, 3.028)
        o.glass(t + 0.052, n + 12, v * 0.257, 0.241 - 0.157 * i, 1.951, 0.49)
        air(o, t + 0.015, n, (0.53, 0.437, 0.699, 1.636)[i], v * 0.534, -0.23 + 0.11 * i, -0.6)
    current(o, 157.743, [50, 57, 64], 2.421, 0.467)
    o.note("hn", 57, 158.393, 1.5, 0.536, hold=True, at=0.72, arc=1.34, tail=0.261)
    o.note("va", 64, 158.57, 1.324, 0.496, at=0.481, arc=1.267, tail=0.19)
    o.bass(158.261, 33, 1.63, 0.527, at=0.571)
    up(o, 159.979, 1.119)
    sweep(o, 159.134, 0.806, [45, 50, 52, 57, 62, 64, 69, 73, 76, 81], 1.134, -0.677)
    o.note("roll", 0, 158.914, 1.046, 0.507, pan=-0.273, at=0.472, tail=0.133, arc=1.31)
    end = [
        (26, 45, 57, 66, 76),
        (31, 43, 59, 66, 74),
        (35, 42, 57, 62, 69),
        (31, 43, 55, 62, 71),
        (28, 47, 55, 62, 71),
        (33, 45, 57, 64, 74),
    ]
    for j, b in enumerate(end):
        t = 160.0 + 2 * j
        v = [0.907, 0.959, 0.951, 0.996, 0.931, 0.811][j]
        d = 1.921 if j != 5 else 0.793
        strings(o, t, d, b, v, 0.336 if j != 5 else 0.884, 1.033, True, 0.881, 0.381 if j != 5 else 0.142)
        low(o, t, b[0], 1.049 + 0.048 * (j % 2), 1.011, 0.867 if j in (0, 1, 3) else 0.261)
        if j != 5:
            pulse(o, t, b, 0.834, 0 if j != 4 else 1, 0.421 + 0.192 * (j % 2))
            drum(o, t, b[0], 0.743, j)
            for i in range(12):
                note = b[[1, 2, 3, 4, 2, 3, 1, 2, 3, 4, 3, 2][i]]
                o.note(
                    "hp",
                    note,
                    t + i / 6,
                    0.823,
                    0.483 - 0.096 * (i % 3),
                    pan=0.456 * np.cos(i * 0.73 + j),
                    tail=0.32,
                )
                if i in (0, 3, 6, 9):
                    o.note("cs", b[1], t + i / 6, 0.171, 0.424, pan=0.233, tail=0.108)
        if j in (1, 2, 3, 4):
            o.vowels(t, b[3] + 12, 1.96, 0.574, -0.132, 0.317, 0.59, 0.615)
    melody = [
        (0, 57, 0.672, 0.78),
        (0.737, 62, 0.451, 0.97),
        (1.25, 64, 0.661, 0.903),
        (2.0, 67, 1.117, 1.0),
        (3.23, 66, 0.74, 0.736),
        (4.0, 62, 0.732, 0.954),
        (4.74, 64, 0.484, 0.73),
        (5.251, 66, 0.687, 0.91),
        (6.0, 67, 1.287, 0.98),
        (7.35, 69, 0.629, 0.83),
        (8.0, 71, 0.898, 0.99),
        (8.99, 67, 0.496, 0.875),
        (9.55, 64, 0.351, 0.79),
        (10.0, 64, 0.786, 0.977),
    ]
    line(o, "vl", 160.0, melody, 0.694, -0.414, 12)
    line(o, "tr", 160.0, [(s, n, d, v) for s, n, d, v in melody if s > 1.1], 0.517, 0.22)
    horns = [
        (0.0, 57, 0.693, 0.831),
        (0.735, 62, 0.479, 1.0),
        (1.23, 64, 0.687, 0.86),
        (2.0, 59, 0.709, 0.892),
        (2.737, 62, 1.086, 0.985),
        (4.0, 59, 1.036, 0.92),
        (5.241, 57, 0.581, 0.76),
        (6.0, 55, 0.786, 0.813),
        (6.877, 59, 1.09, 0.921),
        (8.0, 59, 1.19, 1.0),
        (9.25, 55, 0.681, 0.787),
        (10.0, 57, 0.754, 0.954),
    ]
    line(o, "hn", 160.0, horns, 0.883, -0.186)
    line(o, "vc", 160.0, [(s, n - 12, d, v) for s, n, d, v in horns], 0.58, 0.31)
    wave(o, 160.0, 81, 2.487, 0.844, -0.56)
    wave(o, 164.0, 81, 2.416, 0.771, 0.47)
    up(o, 166.029, 1.144)
    sweep(o, 165.4, 0.6, [47, 54, 57, 59, 62, 66, 69, 71, 74, 78], 1.083, 0.736)
    for i, n in enumerate([62, 67, 71, 74, 78, 83]):
        pluck(o, 166.015 + i * 0.295, n, 0.691 - i * 0.047, 0.53 - 0.18 * i, 1.852)
    # Glass, moving past the lens. A very short intake before the name.
    o.note("roll", 0, 169.56, 1.294, 0.435, pan=-0.214, at=0.273, tail=0.163, arc=1.294)
    for i, n in enumerate([35, 40, 47, 50, 52, 55, 59, 62, 64, 67, 69, 74, 76, 79, 81]):
        s = 168.88 + i * 0.126
        o.note(
            "cs" if n < 56 else "sp",
            n,
            s,
            0.111,
            0.453 + 0.022 * i,
            tail=0.085,
            rr=i % 2,
            pan=0.418 - 0.057 * i,
        )
    up(o, 170.982, 1.319, True)
    sweep(o, 170.31, 0.661, [45, 52, 57, 61, 64, 69, 73, 76, 81, 85], 1.033, -0.59)
    low(o, 171.0, 26, 1.21, 1.094, 1.026)
    strings(o, 171.0, 2.242, (26, 45, 57, 66, 76), 0.931, -0.39, 1.057, True, 0.948, 0.957)
    o.note("tr", 69, 171.028, 1.501, 0.383, pan=0.121, at=0.24, arc=-0.773, tail=0.81)
    o.note("hn", 62, 171.0, 2.247, 0.926, pan=-0.316, at=0.139, arc=-0.597, hold=True, tail=0.769)
    o.note("vl", 86, 171.03, 2.475, 0.471, pan=-0.09, at=0.263, arc=-0.583, hold=True, tail=0.829)
    o.vowels(171.01, 74, 2.142, 0.79, -0.216, 0.38, 1.162, 0.58)
    o.bass(171.0, 38, 2.434, 0.44, at=0.193)
    for i, n in enumerate([57, 62, 64, 69]):
        p = i * 0.207 - 0.36
        felt(o, 171.014 + i * 0.327, n, 0.646 - 0.034 * i, p, 3.016)
        pluck(o, 171.026 + i * 0.327, n + 12, 0.716 - 0.076 * i, p, 2.714)
    current(o, 171.623, [50, 57, 66], 2.81, 0.32)
    o.glass(172.257, 86, 0.27, 0.163, 3.518, 0.55)
    o.glass(172.64, 81, 0.173, -0.31, 3.239, 0.43)


def score():
    o = Orchestra()
    for part in [wings, wake, memory, territory, distance, through, home, mechanics]:
        print("Scoring", part.__name__, flush=True)
        part(o)
    master(o)


if __name__ == "__main__":
    score()
