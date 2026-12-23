"""72 s at 60 fps. Rendering is divided at integer frame boundaries.
The cache stores only losslessly compressed clips. All are disposable."""

import subprocess
import time

import numpy as np
from PIL import Image

from engrave import intro, intro_type
from stage import WORK, Stage

RATE = 60
LENGTH = 72
CUTS = (
    0,
    2.5,
    5,
    7,
    10,
    12,
    15,
    18,
    21,
    24,
    26,
    28,
    30,
    32,
    35,
    38,
    41,
    44,
    47,
    50,
    53,
    56,
    59,
    62,
    64,
    66,
    68,
    72,
)


def scene(t, w, samples):
    S = Stage(t, w, samples)
    if t < 10:
        intro(S, t)
        return S.render()
    if t < 32:
        from fold import transit

        return transit(S, t)
    if t < 62:
        from cross import dance

        return dance(S, t)
    from close import coda

    return coda(S, t)


def lettering(im, t):
    if t < 10:
        intro_type(im, t)
    elif t < 32:
        from fold import transit_text

        transit_text(im, t)
    elif t < 62:
        from cross import crossing_text

        crossing_text(im, t)
    else:
        from letter import type_end

        type_end(im, t)
    return im


def rate(t):
    # spatial samples, shutter in fractions of a frame, temporal samples
    if t < 1.8:
        return 8, 0.29, 2
    if t < 4.8:
        return 6, 0.29, 2
    if t < 6.48:
        return 4, 0.43, 3
    if t < 9.8:
        return 5, 0.24, 1
    if t < 12:
        return 3, 0.42, 3
    if t < 13.7:
        return 3, 0.34, 2
    if t < 18.6:
        return 5, 0.25, 1
    if t < 23.68:
        return 6, 0.24, 1
    if t < 26.1:
        return 4, 0.36, 2
    if t < 29.06:
        return 5, 0.36, 2
    if t < 31.91:
        return 4, 0.32, 2
    if t < 33.48:
        return 5, 0.28, 1
    if t < 35.44:
        return 3, 0.35, 2
    if t < 38.8:
        return 6, 0.28, 1
    if t < 41.34:
        return 4, 0.32, 2
    if t < 44.83:
        return 6, 0.29, 1
    if t < 45.96:
        return 4, 0.25, 2
    if t < 46.96:
        return 5, 0.19, 1
    if t < 47.76:
        return 4, 0.33, 2
    if t < 50.5:
        return 6, 0.32, 1
    if t < 51.44:
        return 5, 0.24, 1
    if t < 55.55:
        return 3, 0.41, 2
    if t < 59.45:
        return 5, 0.26, 1
    if t < 62:
        return 5, 0.29, 1
    if t < 62.75:
        return 8, 0.27, 1
    if t < 65.62:
        return 4, 0.34, 2
    if t < 66.85:
        return 4, 0.26, 2
    if t < 68.37:
        return 8, 0.29, 1
    return 10, 0.28, 1


def shot(t, w=1920, test=0):
    n, d, k = rate(t)
    if test > 0:
        n, d, k = test, 0, 1
    if k == 1:
        a = scene(t, w, n)
    else:
        accum = None
        for j in range(k):
            tau1 = t + d / RATE * ((j + 0.5) / k - 0.5)
            f = scene(max(0, min(LENGTH, tau1)), w, n)
            if accum is None:
                accum = f.astype(np.uint16)
            else:
                accum += f
        a = ((accum + k // 2) // k).astype(np.uint8)
    return lettering(Image.fromarray(a), t)


def dest(a, b, w):
    return WORK / "cache" / ("optics-%04d-%04d-%d.mkv" % (round(a * RATE), round(b * RATE), w))


def clip(a, b, w, test=0, reset=False):
    target = dest(a, b, w)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not reset:
        print("Using", target.name, flush=True)
        return
    f1 = round(a * RATE)
    f2 = round(b * RATE)
    idf = f2 - f1
    tmp = target.with_suffix(".part.mkv")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-r",
        str(RATE),
        "-s",
        f"{w}x{w * 9 // 16}",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264rgb",
        "-preset",
        "ultrafast",
        "-crf",
        "0",
        "-threads",
        "3",
        "-g",
        "60",
        "-pix_fmt",
        "rgb24",
        str(tmp),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    tic = time.monotonic()
    try:
        for i in range(f1, f2):
            im = shot(i / RATE, w, test)
            p.stdin.write(im.tobytes())
            n = i + 1 - f1
            if n == 1 or n % 30 == 0 or n == idf:
                dt = time.monotonic() - tic
                print(
                    "%s / %4.2fs / %d of %d / %.2f fps / %.1fs" % (target.stem, i / RATE, n, idf, n / dt, dt),
                    flush=True,
                )
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError(target)
    tmp.replace(target)
