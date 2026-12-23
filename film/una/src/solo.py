"""Two solo voices. A jet of air through a shifting resonance and a
pair of very soft hammers. Both pitches follow the orchestral tuning."""

import numpy as np

from pit import SR, R, clock, gate, noise, smooth, tau
from tune import hz


def air(o, t, n, d, v, pan=0.0, bend=-1.0, tail=0.34):
    tm = clock(d + tail + 0.084)
    f = hz(n)
    h = tm / (d + 0.084)
    rise = smooth(h, 0.04, 0.54)
    env = gate(tm, min(0.18, 0.051 + 0.092 * d), tail) * (
        0.97 + 0.03 * np.sin(tm * tau * 3.21) - 0.16 * rise
    )
    press = 1.0 + 0.08 * np.sin(tau * 5.3 * tm) * rise + 0.09 * noise(len(tm), 6, 19)
    x = 0.044 * bend * np.exp(-tm * 22) + rise * 0.0054 * np.sin(
        tau * 5.26 * tm + 1.6 * np.sin(tm * 1.34)
    )
    x += 0.00082 * noise(len(tm), 2.0, 44.0)
    p = tau * f * np.cumsum(1.0 + x) / SR
    jet = noise(len(tm), 944, 6580)
    # A stopped pipe blooms at the octave then loses its upper partials.
    body = np.sin(p) + 0.112 * press * np.sin(2.003 * p + 0.33) + 0.061 * np.sin(3 * p + 0.23) * press**2
    body += 0.031 * np.sin(4.0 * p + 0.033 * jet) + 0.093 * np.sin(0.5 * p) * np.exp(-tm * 16)
    body += 0.045 * jet * (0.74 + 0.16 * np.sin(p) + 1.44 * np.exp(-tm * 19.0))
    body += 0.016 * noise(len(tm), f * 0.89, f * 1.14)
    o.mix("glass", t - 0.074, body * env * press, pan, 0.083 * v, 1.04)


def felt(o, t, n, v, pan=-0.16, hold=2.63, space=0.83):
    f = hz(n)
    tm = clock(hold + 0.433)
    # Close strings are deliberately not phase locked. Bass partials expand
    # with note height, while the harmonics of the hammer die out first.
    note = np.zeros(len(tm))
    for k in range(1, min(14, int(13250 / f) + 1)):
        a = [1.0, 0.61, 0.341, 0.214, 0.098, 0.086, 0.042, 0.037, 0.031, 0.018, 0.011, 0.012, 0.008][
            k - 1
        ]
        decay = (0.61 + 0.098 * k + 0.015 * k * k) * (0.65 + 0.47 * f / 329)
        q = tau * f * k * np.sqrt(1.0 + 0.000097 * (k * k - 1)) * tm
        phi = R.random() * tau
        mod = np.sin(q + phi) + 0.62 * np.sin(1.00097 * q + phi + 0.52)
        note += a * mod * np.exp(-decay * tm)
    note += 0.186 * noise(len(tm), 112.0, 1390.0) * np.exp(-tm * 44.0)
    note += 0.054 * noise(len(tm), 1240.0, 5377.0) * np.exp(-tm * 105.0)
    o.mix("glass", t - 0.005, note * gate(tm, 0.0077, 0.412), pan, v * 0.092, space)


def current(o, t, pitches, d, v, pan=0.0):
    # A narrow bow between voices leaves room for the solo player's attack.
    for j, n in enumerate(pitches):
        u = clock(d + 0.72)
        p = tau * u * hz(n)
        q = 0.45 + 0.079 * np.sin(2.64 * u + j + 0.004 * p)
        s = 0.78 * np.sin(p + q) + 0.46 * np.sin(2.0 * p - q * 0.98) + 0.12 * np.cos(3.01 * p + 1.15)
        s += 0.56 * np.sin(p * 1.00141 + 1.47 * q + 0.5) + 0.118 * np.sin(p * 4.0 - q)
        s += 0.021 * noise(len(u), 288.0, 1700.0)
        o.mix(
            "halo",
            t - 0.35 + 0.051 * j,
            s * gate(u, min(d * 0.55, 1.15), 0.83),
            pan + 0.34 * (-1.0) ** j,
            v * 0.046,
            0.874,
        )
