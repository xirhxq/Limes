"""From multi-agent motion to a two-vehicle braking construction and back."""

from cross import crossing_text, dance


def compose(S, t):
    return dance(S, t - 76.0)


def titles(im, t):
    crossing_text(im, t - 76.0)
