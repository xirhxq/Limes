"""Una. Motion is sampled about the centre of each shutter interval.
The reel is cached in independent, replaceable two-second negative rolls."""

import subprocess
import time

import numpy as np
from PIL import Image

from stage import WORK, Stage

RATE = 60
LENGTH = 176
CUTS = tuple(range(0, LENGTH + 1, 2))


def chapter(t):
    if t < 14:
        import air as book
    elif t < 22:
        import signature as book
    elif t < 32:
        import takeoff as book
    elif t < 50:
        import grand as book
    elif t < 70:
        import memory as book
    elif t < 84:
        import discover as book
    elif t < 98:
        import channel as book
    elif t < 108:
        import reunion as book
    elif t < 134:
        import crossing as book
    elif t < 156:
        import ensemble as book
    else:
        import return_home as book
    return book


def scene(t, w, samples):
    S = Stage(t, w, samples)
    im = chapter(t).compose(S, t)
    return S.render() if im is None else im


def lettering(im, t):
    ch = chapter(t)
    if hasattr(ch, "titles"):
        ch.titles(im, t)
    return im


def rate(t):
    if t < 2.64:
        return 6, 0.35, 2
    if t < 4.6:
        return 8, 0.28, 1
    if t < 6.18:
        return 4, 0.43, 3
    if t < 14.6:
        return 5, 0.34, 2
    if t < 16.92:
        return 4, 0.36, 2
    if t < 20.23:
        return 8, 0.27, 1
    if t < 22:
        return 5, 0.37, 2
    if t < 27.4:
        return lens_rate(t - 22)
    if t < 29.47:
        return 4, 0.38, 2
    if t < 31.41:
        return 7, 0.25, 1
    if t < 33.62:
        return 4, 0.31, 2
    if t < 36.2:
        return 7, 0.29, 1
    if t < 37.3:
        return 4, 0.35, 2
    if t < 39.68:
        return 7, 0.28, 1
    if t < 42.63:
        return 4, 0.41, 2
    if t < 44.52:
        return 6, 0.3, 1
    if t < 45.45:
        return 4, 0.31, 2
    if t < 48.68:
        return 6, 0.28, 1
    if t < 49.83:
        return 4, 0.42, 3
    if t < 50.39:
        return 8, 0.24, 1
    if t < 52.28:
        return 4, 0.38, 2
    if t < 58.3:
        return 6, 0.27, 1
    if t < 60.93:
        return 4, 0.37, 2
    if t < 68.81:
        return 6, 0.32, 1
    if t < 70:
        return 4, 0.34, 2
    if t < 71.43:
        return 4, 0.36, 2
    if t < 73.25:
        return 7, 0.29, 1
    if t < 74.94:
        return 4, 0.32, 2
    if t < 77.0:
        return 7, 0.29, 1
    if t < 80.7:
        return 4, 0.38, 2
    if t < 82.31:
        return 4, 0.36, 2
    if t < 83.66:
        return 6, 0.28, 1
    if t < 85.12:
        return 4, 0.34, 2
    if t < 90.61:
        return 7, 0.29, 1
    if t < 92.89:
        return 4, 0.36, 2
    if t < 94.75:
        return 7, 0.27, 1
    if t < 96.82:
        return 4, 0.38, 2
    if t < 98.31:
        return 6, 0.28, 1
    if t < 103.51:
        return 6, 0.28, 1
    if t < 105.75:
        return 4, 0.31, 2
    if t < 106.41:
        return 7, 0.27, 1
    if t < 108:
        return 4, 0.32, 2
    if t < 134:
        return lens_rate(t - 108 + 32)
    if t < 134.67:
        return 6, 0.31, 1
    if t < 136.35:
        return 3, 0.38, 2
    if t < 139.65:
        return 5, 0.29, 1
    if t < 143.67:
        return 4, 0.33, 2
    if t < 146.54:
        return 4, 0.35, 2
    if t < 151.12:
        return 6, 0.3, 1
    if t < 153.81:
        return 4, 0.32, 2
    if t < 156.63:
        return 7, 0.28, 1
    if t < 157.34:
        return 4, 0.38, 2
    if t < 158.14:
        return 7, 0.27, 1
    if t < 160.44:
        return 4, 0.33, 2
    if t < 161.21:
        return 6, 0.28, 1
    if t < 163.53:
        return 4, 0.37, 2
    if t < 167.48:
        return 4, 0.37, 2
    if t < 170.61:
        return 4, 0.38, 2
    return 7, 0.27, 1


def lens_rate(t):
    if t < 1.8:
        return 8, 0.29, 2
    if t < 4.8:
        return 6, 0.29, 2
    if t < 6.48:
        return 4, 0.42, 3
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
    return 6, 0.23, 1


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
    return WORK / "cache" / ("una-%04d-%04d-%d.mkv" % (round(a * RATE), round(b * RATE), w))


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
        "veryfast",
        "-crf",
        "6",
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
                    "%s / %4.2fs / %d of %d / %.2f fps / %.1fs"
                    % (target.stem, i / RATE, n, idf, n / dt, dt),
                    flush=True,
                )
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError(target)
    tmp.replace(target)


def expose(start=0, end=LENGTH, w=1920, test=0, reset=False):
    for a, b in zip(CUTS, CUTS[1:]):
        if start <= a < end:
            clip(a, b, w, test, reset)


if __name__ == "__main__":
    import sys

    expose(*map(int, sys.argv[1:]))
