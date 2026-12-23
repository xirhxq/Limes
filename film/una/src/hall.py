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


def master(orchestra, name="Una", level=-15.4):
    prep.cache_clear()
    gc.collect()
    out = buf()
    chan = orchestra.channels
    c = dict(
        bows=0.98,
        brass=0.94,
        riff=1.11,
        struck=0.99,
        roots=0.998,
        glass=1.206,
        halo=1.23,
        mechanism=1.368,
        room=0.408,
    )
    log = []
    for k, w in c.items():
        x = chan[k] if k != "room" else theater(chan[k])
        if k == "room":
            x = flt(x, "highpass", 174, SR)
            fader(
                x,
                [
                    (0, 1.21),
                    (9, 1.0),
                    (16.0, 1.07),
                    (20, 1.16),
                    (22, 0.81),
                    (28, 0.88),
                    (32, 1.09),
                    (40, 0.96),
                    (47, 0.91),
                    (51, 1.23),
                    (68, 1.12),
                    (69.9, 0.82),
                    (78.65, 0.69),
                    (81.17, 0.94),
                    (87.0, 1.02),
                    (91, 0.77),
                    (95, 1.01),
                    (99, 0.83),
                    (101, 0.64),
                    (103.49, 0.76),
                    (104.37, 1.16),
                    (108, 0.75),
                    (115, 0.7),
                    (117.54, 0.88),
                    (118.21, 0.48),
                    (120.5, 0.83),
                    (122.19, 0.81),
                    (122.435, 0.073),
                    (122.68, 0.061),
                    (123.74, 1.06),
                    (126.0, 1.08),
                    (130, 0.91),
                    (134, 1.07),
                    (140, 1.14),
                    (145, 0.95),
                    (152.0, 1.19),
                    (155.23, 1.18),
                    (157.37, 1.41),
                    (159.45, 0.94),
                    (165.0, 1.0),
                    (171, 1.21),
                    (174.0, 1.48),
                ],
            )
        if k == "struck":
            x += 0.18 * flt(x, "bandpass", [54.0, 244.0], SR)
            comp(x, 0.143, 1.71, 0.041)
        if k == "mechanism":
            fader(
                x,
                [
                    (0, 1.0),
                    (6.31, 1.09),
                    (14.87, 0.83),
                    (19.44, 1.18),
                    (21.77, 1.0),
                    (32, 1.14),
                    (40.0, 1.18),
                    (48, 1.06),
                    (52, 0.75),
                    (64, 0.84),
                    (71.0, 1.06),
                    (76.0, 1.0),
                    (80.0, 1.28),
                    (86, 1.09),
                    (91.0, 1.24),
                    (95, 1.1),
                    (100, 0.92),
                    (105, 1.08),
                    (112, 0.84),
                    (120.0, 0.96),
                    (122.4, 0.947),
                    (124.0, 1.0),
                    (126.5, 1.21),
                    (134, 1.27),
                    (138, 1.13),
                    (146.0, 0.95),
                    (152.0, 1.1),
                    (157.26, 0.8),
                    (161, 1.21),
                    (167, 1.11),
                    (170.8, 1.17),
                    (172.3, 0.85),
                ],
            )
        if k == "glass":
            fader(
                x,
                [
                    (0, 0.96),
                    (16.0, 1.02),
                    (20.4, 1.21),
                    (24.0, 0.98),
                    (40.0, 1.04),
                    (46.0, 1.18),
                    (49.3, 1.05),
                    (54.0, 0.94),
                    (69.0, 0.96),
                    (71.3, 1.0),
                    (78, 1.21),
                    (87, 1.12),
                    (93, 1.18),
                    (98, 0.97),
                    (102.76, 0.89),
                    (104.4, 1.13),
                    (110.0, 0.98),
                    (122.12, 1.0),
                    (122.42, 0.85),
                    (122.78, 0.92),
                    (123.21, 1.07),
                    (127, 1.18),
                    (135.0, 1.23),
                    (144.0, 1.08),
                    (150.0, 0.99),
                    (156, 0.87),
                    (160.0, 1.14),
                    (169, 1.17),
                    (171.0, 1.18),
                    (174.0, 0.98),
                ],
            )
        if k == "brass":
            comp(x, 0.105, 1.36, 0.099)
        if k == "bows":
            comp(x, 0.134, 1.28, 0.115)
        if k == "roots":
            x = flt(x, "highpass", 29, SR)
            x += flt(x, "lowpass", 208, SR) * 0.089
        if k in ("roots", "bows", "brass", "struck", "riff", "halo", "room"):
            # Pull the low desks away in time for the count to fall.
            floor = 0.44 if k in ("room", "halo") else 0.21
            fader(
                x,
                [
                    (0, 1.0),
                    (100.85, 1.0),
                    (101.31, floor),
                    (102.15, floor),
                    (102.88, 0.89),
                    (103.61, 1.0),
                    (155.26, 1.0),
                    (156.84, floor),
                    (157.93, floor),
                    (159.82, 1.0),
                ],
            )
        log.append([k] + [round(db(np.std(xx * w)), 1) for xx in np.split(x, round(L / BAR))])
        print(k, "rms", round(db(np.std(x * w)), 2), "pk", round(db(np.max(abs(x * w))), 2), flush=True)
        out += x * float(w)
        del chan[k]
    del x
    out = flt(out, "highpass", 25.0, SR, 2)
    out += 0.124 * flt(out, "highpass", 5960.0, SR, 1)
    out -= 0.073 * flt(out, "bandpass", [248.0, 438.0], SR, 1)
    out *= gate(clock(L), 0.125, 1.28)[:, None].astype("f4")
    fader(
        out,
        [
            (0.0, 1.12),
            (5.57, 1.14),
            (7.0, 1.05),
            (14.0, 1.04),
            (16.6, 0.96),
            (19.0, 0.92),
            (22.0, 1.07),
            (29.68, 1.01),
            (32.0, 0.965),
            (39.0, 0.94),
            (42.0, 1.0),
            (49.0, 0.986),
            (51.38, 1.11),
            (66.0, 1.09),
            (70.0, 1.044),
            (78.0, 1.02),
            (84.0, 0.965),
            (90.0, 0.97),
            (98.99, 1.02),
            (102.0, 0.99),
            (105.97, 0.97),
            (108.0, 0.923),
            (115.0, 0.996),
            (119.88, 0.86),
            (122.01, 1.0),
            (122.487, 0.884),
            (123.8, 1.08),
            (125.0, 0.92),
            (126.5, 1.129),
            (130.0, 1.035),
            (134.0, 1.037),
            (138.0, 1.091),
            (147.11, 1.02),
            (153.0, 0.985),
            (156.1, 1.04),
            (158.46, 1.017),
            (160.0, 1.07),
            (165.0, 1.05),
            (170.0, 1.078),
            (172.0, 1.0),
            (175.0, 0.82),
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
    for k in range(round(L / BAR)):
        start = round(k * BAR * SR)
        end = round((k + 1) * BAR * SR)
        rms = round(float(db(np.std(x[start:end]))), 1)
        levels.append(rms)
    print("bar dB", levels)
    print("notes", len(orchestra.eventlog), orchestra.n)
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
            dict(loud=loud, peak=peak, range=ran, bars=levels, groups=log, events=orchestra.eventlog),
            ensure_ascii=False,
        )
    )
    print("Export", DIR / (name + ".wav"), flush=True)
