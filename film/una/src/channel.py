"""A change of scale. The fourth UAV in the near row threads the portal."""

import numpy as np

from cine import h
from discover import gaze
from fold import fieldcam
from letter import words
from passage import pass_rig
from stage import Stage


def compose(S, t):
    u = t - 66.0
    if t < 86.72:
        gaze(S, t)
    elif u < 23.09:
        fieldcam(S, u)
    pass_rig(S, u)
    # A new front face already occludes ink when its index is still almost
    # that of air. Integrate both sight lines as the crystal wall seals.
    if 84.82 < t < 85.37:
        clear = Stage(t, S.w, S.ss)
        gaze(clear, t)
        pass_rig(clear, u, wall_layer=False)
        weight = round(h(t, 84.82, 85.37) * 256)
        a = clear.render().astype(np.uint16)
        b = S.render().astype(np.uint16)
        return ((a * (256 - weight) + b * weight + 128) >> 8).astype(np.uint8)


def titles(im, t):
    words(im, t, ("Walls bend", "the flow."), 106, 342, 91, 85.47, 89.54, 0.7)
