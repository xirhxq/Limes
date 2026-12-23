"""早期反射、交叉混响和立体声母带。"""

import gc
import json
import re
import subprocess
import wave

import numpy as np
import scipy.signal as sig
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from pit import BAR, SR, L, N, R, buf, clock, flt, gate, noise, prep, smooth
from tune import DIR


def theater(srct):
    # 早反射和晚混响分离。刻意保留舞台的左右席位，较低的频率在侧面藏得更深。
    hall = buf()
    source = flt(srct, "highpass", 108.0, SR)
    for k in (0, 1):
        wall = flt(source[:, k] * 0.76 + source[:, 1 - k] * 0.317, "lowpass", 9190, SR)
        t = clock(4.54)
        ir = noise(len(t), 191, 6940) * gate(t, 0.067, 0.41) * np.exp(-t * 3.6) * 0.78
        ir += noise(len(t), 153, 3260) * gate(t, 0.158, 0.44) * np.exp(-t * 1.99) * 0.705
        ir += noise(len(t), 127, 1329) * gate(t, 0.208, 0.67) * np.exp(-t * 1.55) * 0.28
        ir *= smooth(t, 0.024, 0.044)
        ir *= 0.976 / np.linalg.norm(ir)
        for dt, v in [
            (0.019, 0.21),
            (0.047, -0.187),
            (0.057, 0.214),
            (0.092, 0.123),
            (0.124, -0.078),
            (0.168, 0.071),
        ]:
            ir[round(SR * (dt + 0.0021 * k + R.uniform(-0.003, 0.003)))] += v
        hall[:, k] = sig.fftconvolve(wall, ir.astype("f4"), mode="full")[:N]
    return hall


def db(a):
    return 20.0 * np.log10(max(float(a), 0.0000001))


def envelope(src, n=240):
    return np.sqrt(1.0e-9 + np.mean(src.reshape(-1, n, 2) ** 2, (1, 2)))


def comp(src, threshold, ratio, window=0.06):
    env = envelope(src)
    dyn = np.sqrt(gaussian_filter1d(env * env, window / 0.005))
    level = np.minimum(1.0, (threshold / np.maximum(threshold, dyn)) ** (1.0 - 1.0 / ratio))
    gain = np.interp(np.arange(N, dtype="f4"), np.arange(len(level)) * 240 + 120, level)
    src *= gain[:, None].astype("f4")
    return db(np.min(level))


def limit(src, level=0.826):
    pk = np.max(abs(src.reshape(-1, 96, 2)), axis=(1, 2))
    above = maximum_filter1d(pk, 17)
    knee = gaussian_filter1d(np.minimum(1.0, level / np.maximum(above, 0.00001)), 2.7)
    gain = np.interp(np.arange(N, dtype="f4"), np.arange(len(knee)) * 96 + 48, knee)
    src *= gain[:, None].astype("f4")
    return db(np.min(knee))


def integrated(src):
    p = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "info",
            "-ar",
            str(SR),
            "-ac",
            "2",
            "-f",
            "f32le",
            "-i",
            "-",
            "-filter:a",
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        input=src.astype("f4").tobytes(),
        capture_output=True,
        check=True,
    )
    t = p.stderr.decode(errors="replace").split("Summary:")[-1]

    def test(expr):
        return float(re.search(expr + r"\s+(-?\d+\.?\d*)", t).group(1))

    return test("I:"), test("Peak:"), test("LRA:")


def fader(x, keys):
    # Slow level changes at the cue boundaries. Times are in screen seconds.
    a = np.arange(len(x), dtype="f4") / SR
    x *= np.interp(a, *zip(*keys)).astype("f4")[:, None]


def master(O, name="Limes", level=-15.35):
    prep.cache_clear()
    gc.collect()
    out = buf()
    chan = O.channels
    c = dict(
        bows=0.955,
        brass=0.918,
        riff=1.19,
        struck=1.016,
        roots=0.979,
        glass=1.24,
        halo=1.14,
        mechanism=1.384,
        room=0.365,
    )
    log = []
    for k, w in c.items():
        x = chan[k] if k != "room" else theater(chan[k])
        if k == "room":
            x = flt(x, "highpass", 183, SR)
            fader(
                x,
                [
                    (0, 0.88),
                    (8.0, 0.8),
                    (10.0, 1.01),
                    (14.0, 1.19),
                    (17.0, 1.06),
                    (23.0, 0.93),
                    (26.0, 1.13),
                    (31.0, 0.961),
                    (33.0, 0.72),
                    (39.0, 0.81),
                    (41.4, 1.0),
                    (42.35, 0.48),
                    (45.0, 0.81),
                    (46.24, 0.75),
                    (46.434, 0.071),
                    (46.61, 0.063),
                    (47.68, 1.04),
                    (50.0, 1.17),
                    (52.0, 0.91),
                    (56.0, 0.946),
                    (59.0, 1.06),
                    (61.0, 0.91),
                    (65.0, 0.97),
                    (67.0, 1.21),
                    (70.4, 1.49),
                ],
            )
        if k == "struck":
            x += 0.18 * flt(x, "bandpass", [54.0, 244.0], SR)
            comp(x, 0.143, 1.71, 0.041)
        if k == "mechanism":
            fader(
                x,
                [
                    (0, 0.86),
                    (3.0, 0.97),
                    (8.82, 1.06),
                    (11.0, 0.84),
                    (18.0, 0.91),
                    (22.0, 1.02),
                    (25.0, 1.24),
                    (29.0, 0.99),
                    (32.0, 0.97),
                    (34.0, 0.77),
                    (40.0, 0.86),
                    (41.45, 0.93),
                    (44.0, 1.0),
                    (45.65, 1.0),
                    (46.48, 0.93),
                    (48.0, 1.09),
                    (50.4, 1.23),
                    (55.0, 1.33),
                    (58.0, 1.32),
                    (61.0, 1.21),
                    (66.0, 1.28),
                    (70.0, 0.9),
                ],
            )
        if k == "glass":
            fader(
                x,
                [
                    (0, 0.91),
                    (5.0, 0.96),
                    (11.0, 1.0),
                    (19.0, 1.04),
                    (26.0, 1.18),
                    (32.0, 1.01),
                    (41.0, 0.98),
                    (46.56, 1.21),
                    (50.0, 1.13),
                    (56.0, 1.35),
                    (60.0, 1.21),
                    (63.0, 1.25),
                    (67.0, 1.19),
                    (70.0, 1.1),
                ],
            )
        if k == "brass":
            comp(x, 0.104, 1.31, 0.094)
        if k == "bows":
            comp(x, 0.132, 1.27, 0.115)
        if k == "roots":
            x = flt(x, "highpass", 30, SR)
            x += flt(x, "lowpass", 208, SR) * 0.089
        # As the paths contract to fourteen lights the desks are briefly
        # silent. The harp and the residual sound of the hall carry the circle.
        if k in ("brass", "riff", "struck", "roots", "bows", "halo", "room", "glass"):
            dip = dict(
                brass=0.043,
                riff=0.072,
                struck=0.111,
                roots=0.19,
                bows=0.197,
                halo=0.59,
                room=0.491,
                glass=1.56,
            )[k]
            fader(
                x,
                [
                    (0, 1.0),
                    (58.804, 1.0),
                    (59.512, 0.57 + 0.43 * dip),
                    (60.145, dip),
                    (61.063, dip),
                    (61.881, 0.55 + 0.45 * dip),
                    (62.478, 1.0),
                    (72.0, 1.0),
                ],
            )
        if k == "glass":
            fader(
                x,
                [
                    (0, 1.0),
                    (46.29, 1.0),
                    (46.435, 0.65),
                    (46.711, 0.73),
                    (46.929, 1.0),
                    (65.8, 1.0),
                    (67.09, 1.33),
                    (68.55, 1.34),
                    (69.7, 1.0),
                ],
            )
        log.append([k] + [round(db(np.std(xx * w)), 1) for xx in np.split(x, 36)])
        print(k, "rms", round(db(np.std(x * w)), 2), "pk", round(db(np.max(abs(x * w))), 2))
        out += x * float(w)
    del x
    out = flt(out, "highpass", 26.0, SR, 2)
    # 一点高频空气感，让较轻的勾弦和弓尖在低音中保持清楚。
    out += 0.138 * flt(out, "highpass", 5910.0, SR, 1)
    out -= 0.072 * flt(out, "bandpass", [248.0, 438.0], SR, 1)
    out *= gate(clock(L), 0.127, 1.09)[:, None].astype("f4")
    fader(
        out,
        [
            (0.0, 1.0),
            (2.0, 1.043),
            (8.9, 0.95),
            (10.0, 0.899),
            (12.0, 1.013),
            (16.0, 0.979),
            (19.0, 0.915),
            (22.0, 0.954),
            (26.0, 1.052),
            (30.0, 0.986),
            (32.0, 0.904),
            (34.0, 0.911),
            (39.0, 0.95),
            (41.45, 1.0),
            (42.0, 0.938),
            (43.86, 0.863),
            (45.97, 1.011),
            (46.487, 0.87),
            (47.784, 1.102),
            (49.0, 0.946),
            (50.534, 1.144),
            (52.0, 1.054),
            (56.0, 1.096),
            (59.0, 1.021),
            (60.0, 0.914),
            (61.89, 0.948),
            (64.0, 1.067),
            (66.52, 1.096),
            (67.0, 1.006),
            (70.0, 0.86),
        ],
    )
    print("master reduction dB", round(comp(out, 0.141, 1.61, 0.124), 2), flush=True)
    x = out
    for step in range(3):
        loud, peak, ran = integrated(x)
        print("master", step, loud, peak, ran)
        if step and abs(loud - level) < 0.15 and peak < -1.36:
            break
        x *= 10 ** ((level - loud) / 20.0)
        print("limiter dB", round(limit(x, 0.7943), 2))
    levels = []
    for k in range(36):
        start = round(k * BAR * SR)
        end = round((k + 1) * BAR * SR)
        rms = round(float(db(np.std(x[start:end]))), 1)
        levels.append(rms)
    print("bar dB", levels)
    print("notes", len(O.eventlog), O.n)
    assert np.isfinite(x).all()
    assert np.max(abs(x)) < 0.951
    # 24 位小端立体声工作母带，量化时保留双三角抖动。
    with wave.open(str(DIR / (name + ".wav")), "wb") as f:
        f.setframerate(SR)
        f.setnchannels(2)
        f.setsampwidth(3)
        for j in range(0, N, SR):
            y = x[j : j + SR]
            z = np.rint(y * 8388606 + R.triangular(-1.0, 0.0, 1.0, size=y.shape)).astype("<i4")
            f.writeframes(z.view("u1").reshape(-1, 4)[:, :3].copy().tobytes())
    (DIR / (name + ".json")).write_text(
        json.dumps(
            dict(loud=loud, peak=peak, range=ran, bars=levels, groups=log, events=O.eventlog),
            ensure_ascii=False,
        )
    )
    print("Export", DIR / (name + ".wav"), flush=True)
