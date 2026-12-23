"""One geometric match between the two independent flight records."""

from engrave import THETA, dial
from stage import arc, ease, gate, mix, rgb


def rendezvous(S, t, center, radius, orient):
    a = gate(t, 30.31, 31.94, 33.09, 34.68)
    if a < 0.002:
        return
    dial(S, center, orient, radius * 1.122, t - 32, a * 0.80)
    for d in (1.0, 0.965, 1.035):
        tone = mix(rgb("fb8518"), rgb("3d57de"), ease(t, 31.64, 33.36))
        S.ring(
            center,
            d * radius,
            tone,
            1.62 if d == 1.0 else 0.9,
            a * (0.93 if d == 1.0 else 0.59),
            orient,
            n=260,
        )
    b = gate(t, 31.22, 31.89, 32.38, 33.53)
    if b <= 0.001:
        return
    angle = THETA + ease(t, 31.97, 31.22) * 0.3
    p = arc(angle) @ orient.T * radius + center
    for j, P in enumerate(p):
        color = "ff7900" if j in (5, 12) else "324cdc"
        S.dot(P, color, 14.6 * b, b)
        S.dot(P, "fffefa", 5.5 * b, b)
        S.ring(P, 0.068 * radius, color, 1.47, b, orient, n=68)
    for k in range(7):
        pulse = ease(t, 31.45 + k * 0.064, 31.81 + k * 0.067) * ease(t, 33.76, 32.65)
        S.lineseg(p[k], p[k + 7], tone, 1.0, pulse * 0.61)
