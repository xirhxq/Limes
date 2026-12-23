"""管弦乐演奏器。由独立音符构建分部，单音保留各自的运弓、换气及空间声像。"""

import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import scipy.signal as sig
from scipy.ndimage import map_coordinates, spline_filter1d

from tune import hz, load, stats

SR = 48000
BAR = 2.0
BEAT = 0.5
L = 176.0
N = round(L * SR)
tau = np.pi * 2
R = np.random.default_rng(271401)
for key, entry in stats.items():
    # 有些低音乐器的基音很小。凭第 2、3、4、5 泛音序列校正八度。
    if (
        key.startswith(("vc_C1", "cs_C1", "va_C2", "hn_G1"))
        and abs(entry["f0"] - dict(vc=36, cs=36, va=48, hn=43)[key[:2]]) > 8
    ):
        entry["f0"] -= 12
    if key in ["k1", "k2", "k3"]:
        entry["f0"] = {"k1": 46.8, "k2": 49.51, "k3": 52.38}[key]


def buf():
    return np.zeros((N, 2), "f4")


def clock(d):
    return np.arange(int(round(SR * d)), dtype="f8") / SR


def smooth(t, a, b):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def gate(t, a=0.03, b=0.08):
    return smooth(t, 0.0, a) * smooth(t, t[-1], t[-1] - b)


def unity(x):
    return x / max(1e-8, float(np.sqrt(np.mean(x * x))))


def flt(x, k, h, f, n=2):
    w = sig.butter(n, h, fs=f, btype=k, output="sos").astype("f4")
    return sig.sosfilt(w, x.astype("f4", copy=False), axis=0).astype("f4")


def noise(n, lo=100.0, hi=12900.0):
    return unity(flt(R.normal(size=n).astype("f4"), "bandpass", [lo, hi], SR, 3))


# 分部、默认声像、混响发送、低切、背景音色明暗、相对力度。
chairs = {
    "vl": ("bows", -0.44, 0.66, 184, 10200, 1.02),
    "va": ("bows", -0.028, 0.65, 100, 9200, 1.0),
    "vc": ("bows", 0.283, 0.62, 49, 8900, 1.09),
    "cb": ("roots", 0.147, 0.35, 29, 4860, 1.19),
    "hn": ("brass", -0.237, 0.71, 71, 8260, 1.14),
    "tr": ("brass", 0.175, 0.65, 147, 11200, 0.954),
    "br": ("brass", 0.328, 0.693, 46, 7800, 1.01),
    "tu": ("roots", 0.12, 0.47, 31, 5130, 1.12),
    "cs": ("riff", 0.287, 0.456, 52, 8100, 1.236),
    "sp": ("riff", -0.429, 0.464, 186, 10100, 1.14),
    "hp": ("glass", -0.23, 0.69, 72, 12940, 1.135),
    "dr": ("struck", 0.0, 0.59, 26, 16840, 2.12),
}
rounds = defaultdict(lambda: defaultdict(list))
for key, q in stats.items():
    if "_" in key:
        rounds[key[:2]][round(q["f0"])].append(key)
alternation = defaultdict(int)


def nearest(group, n, alt=0):
    choices = rounds[group]
    a = sorted(choices, key=lambda q: abs(q - n))
    choice = a[0]
    if alt and len(a) > 1 and abs(a[1] - n) <= max(3.0, abs(a[0] - n) + 1.26):
        choice = a[1]
    order = choices[choice]
    key = order[alternation[group] % len(order)]
    alternation[group] += 1
    return key


@lru_cache(maxsize=32)
def prep(key):
    m = stats[key]
    fs, a = load(key)
    per = "_" not in key
    g = "dr" if per else key[:2]
    freq = chairs[g][3]
    if key.startswith(("sd", "roll", "cy", "swell", "tin")):
        freq = 117.0
    a = flt(a, "highpass", freq, fs)
    a = a[max(0, round(fs * (m["on"] - 0.022))) :]
    if per and key in ("swell", "cys"):
        a = a[: round(fs * 8.0)]
    elif per:
        a = a[: round(fs * 5.1)]
    elif g in ["sp", "cs"]:
        a = a[: round(fs * 1.45)]
    else:
        a = a[: round(fs * 8.75)]
    # 音色的力度用中置声道校准，同时保留在采样房里录下来的侧向声。
    mid = a.mean(1)
    s = (a[:, 0] - a[:, 1]) * 0.5
    side = s * min(1.0, 0.553 * np.std(mid) / (np.std(s) + 1.0e-10))
    a = np.stack([mid + side, mid - side], -1)
    b = fs // 80
    lev = np.sqrt(1.0e-15 + (mid[: len(mid) // b * b].reshape(-1, b) ** 2).mean(1))
    target = (
        np.max(lev) if per or g in ("sp", "cs", "hp") else np.percentile(lev[: min(420, len(lev))], 73)
    )
    z = a * (0.084 / max(0.0001, target)) * chairs[g][5]
    onset = np.where(lev >= 0.29 * target)[0]
    initial = onset[0] / 80 if len(onset) else 0.012
    if g in ["cs", "sp", "hp"]:
        la = min(len(mid) // b, 25)
        early = lev[:la]
        initial = max(initial * 0.6, (np.argmax(early > 0.483 * np.max(early)) + 0.2) / 80.0)
    if g in ["vc", "vl", "va", "cb", "br", "hn", "tu", "tr"]:
        initial = min(max(0.053, initial + 0.037), 0.184)
    if g == "dr":
        initial = 0.01 if key in ["bd1", "bd2", "bd3", "k1", "k2", "k3", "tin"] else 0.002
    co = spline_filter1d(z, 3, 0, output="f4", mode="mirror")
    return co, initial


class Orchestra:
    def __init__(self):
        self.channels = {
            k: buf() for k in ("bows", "brass", "riff", "struck", "roots", "glass", "halo", "room")
        }
        self.n = Counter()
        self.eventlog = []

    def mix(self, bus, t, src, pan=0.0, level=1.0, room=0.55):
        pos = round(t * SR)
        idx = max(0, -pos)
        j = max(0, pos)
        n = min(N - j, len(src) - idx)
        if n <= 0:
            return
        x = src[idx : idx + n]
        if x.ndim == 1:
            x = x[:, None]
        gains = np.asarray(
            [math.sqrt(max(0.0, 0.5 - 0.5 * pan)), math.sqrt(max(0.0, 0.5 + 0.5 * pan))], "f4"
        )
        y = x.astype("f4", copy=False) * (gains * level)
        self.channels[bus][j : j + n] += y
        if room > 0.0:
            self.channels["room"][j : j + n] += y * room

    def note(
        self,
        chair,
        pitch,
        sec,
        dur,
        vel=0.7,
        pan=None,
        tail=None,
        at=None,
        arc=0.0,
        shade=1.0,
        rr=0,
        cents=0.0,
        room=None,
        hold=False,
        jitter=0.009,
    ):
        if vel < 0.0005 or dur <= 0:
            return
        dr = chair not in rounds
        g = "dr" if dr else chair
        key = chair if dr else nearest(g, pitch, rr)
        m = stats[key]
        bus, balance, send, _, ceiling, gain = chairs[g]
        if pan is None:
            pan = balance + float(R.uniform(-0.047, 0.047))
        if room is None:
            room = send
        cant = not dr and g not in ["sp", "cs", "hp"]
        hzkey = m["f0"] if not dr or key in ["k1", "k2", "k3"] else 0.0
        split = (pitch - hzkey) + (cents + R.normal() * (2.88 if cant else 3.65)) / 100.0
        rate = m["sr"] / SR * 2 ** (split / 12.0)
        co, early = prep(key)
        shift = R.normal(0.0, jitter)
        ahead = early * m["sr"] / SR / rate
        if hold and cant:
            ahead += 0.058
        if cant:
            envtime = 0.098 if hold else 0.039
            if g in ["vc", "vl", "va", "cb"]:
                envtime += 0.05
            if at is not None:
                envtime = at
            tail = min(0.398, max(0.151, 0.121 + dur * 0.123)) if tail is None else tail
        else:
            envtime = (0.0011 if dr else 0.0039) if at is None else at
            tail = (0.416 if dr else 0.14) if tail is None else tail
        n = min(int((len(co) - 4) / rate), int((dur + ahead + tail) * SR))
        if n <= 20:
            return
        tm = np.arange(n, dtype="f8") / SR
        path = tm * (rate * SR)
        if cant:
            # 各声部的起音与持音有自己的滑移。仅在短换弓时微调，不把所有乐手锁相。
            var = R.uniform(-0.009, 0.009)
            path += (
                rate
                * SR
                * (
                    var * 0.049 * (1.0 - np.exp(-tm * 20.4))
                    + R.uniform(0.000018, 0.000062) * np.sin(tm * 5.41)
                )
            )
        q = np.empty((n, 2), "f4")
        for i in range(2):
            q[:, i] = map_coordinates(
                co[:, i], [path], order=3, mode="reflect", prefilter=False, output="f4"
            )
        if cant:
            ceiling *= 0.26 + 0.82 * min(1.0, vel) ** 0.69
            if g in ("br", "tu", "tr", "hn"):
                ceiling *= 0.66 + 0.42 * min(1.0, vel)
        elif not dr:
            ceiling *= 0.45 + 0.60 * min(vel, 1.0)
        end = min(0.73 * (n - 1) / SR, tail)
        if ceiling * shade < 16350.0 or rate > 1.02:
            q = flt(q, "lowpass", min(17700.0, ceiling * shade), SR)
        env = gate(tm, min(envtime, 0.615 * tm[-1]), end)
        if cant:
            # 弦乐与铜管各自保留自然起音；动态弧线规定从弱到强的方向。
            a = smooth(tm, min(ahead, 0.23), max(0.13, tm[-1] - 0.6 * end))
            env *= np.clip(1.0 + arc * (a - 0.5), 0.035, 1.74)
            env *= 0.93 + 0.112 * np.sin(a * pi) + 0.036 * np.sin(tm * 6.36 + R.uniform(0, tau))
            if not hold:
                env += 0.085 * env * np.exp(-(((tm - ahead - 0.057) / 0.081) ** 2))
        elif arc:
            env *= np.clip(1.0 + arc * (smooth(tm, 0.0, tm[-1]) - 0.5), 0.001, 1.74)
        q *= env[:, None].astype("f4")
        self.mix(bus, sec + shift - ahead, q, pan, vel, room)
        self.n[chair] += 1
        self.eventlog.append(
            [chair, float(pitch), round(sec, 4), round(dur, 4), round(vel, 4), key, round(pan, 3)]
        )

    def glass(self, sec, pitch, vel=0.7, pan=0.0, length=2.7, sheen=0.87, room=0.804):
        tm = clock(length)
        f = hz(pitch)
        a = tm * tau * f
        glass = np.sin(a + 0.271 * sheen * np.sin(2.003 * a) * np.exp(-tm * 18.0)) * np.exp(
            -tm / (length * 0.285)
        )
        for h, p, k in [
            (2.002, 0.32, 0.194),
            (3.009, 0.17, 0.144),
            (4.211, 0.107, 0.071),
            (5.412, 0.127, 0.054),
            (6.689, 0.042, 0.07),
            (8.231, 0.039, 0.045),
        ]:
            if h * f < 16200:
                glass += p * sheen * np.sin(a * h + 0.31 * h) * np.exp(-tm / (length * k))
        glass += 0.041 * sheen * noise(len(tm), 1540, 8970) * np.exp(-tm / 0.01)
        self.mix("glass", sec - 0.005, glass * gate(tm, 0.0054, 0.176), pan, vel * 0.172, room)

    def bass(self, sec, pitch, duration, v, at=0.104):
        tm = clock(duration + 0.29)
        f = hz(pitch)
        ph = tm * tau * f + 0.11 * np.sin(tm * 2.76) + 0.029
        src = (
            np.sin(ph)
            + 0.298 * np.sin(2 * ph - 0.44)
            + 0.116 * np.sin(3 * ph - 0.94) * np.exp(-tm * 1.44)
        )
        self.mix(
            "roots", sec - 0.054, src * gate(tm, at, min(0.394, duration * 0.48)), 0.0, v * 0.133, 0.11
        )

    def boom(self, sec, pitch, vel, delay=0.0):
        tm = clock(2.3)
        f = hz(pitch)
        ph = tau * (f * tm + 4.31 * (1.0 - np.exp(-tm * 26.0)) + 0.255 * (1 - np.exp(-tm * 186.0)))
        base = (
            np.sin(ph) + 0.172 * np.sin(2.0 * ph + 0.7) + 0.151 * np.cos(3.001 * ph) * np.exp(-tm * 11.0)
        )
        body = base * np.exp(-tm / 0.361) + 0.14 * noise(len(tm), 112.0, 335.0) * np.exp(-tm / 0.097)
        edge = 0.047 * noise(len(tm), 560.0, 4120.0) * np.exp(-tm / 0.041)
        self.mix(
            "struck", sec + delay - 0.012, (body + edge) * gate(tm, 0.008, 0.55), 0.0, vel * 0.317, 0.29
        )

    def vowels(self, sec, midi, dur, vel, pan=0.1, start=0.42, end=0.68, open=0.63):
        # 元音共鸣只在主旋律后方支撑长音，没有歌词。
        length = dur + end + 0.15
        fs = 16000.0
        t = np.arange(int(length * fs)) / fs
        base = hz(midi)
        colors = [
            (373.0 + open * 371, 96.0, 1.0),
            (952.0 + open * 215.0, 116.0, 0.63),
            (2250.0 + open * 451.0, 181.0, 0.337),
            (3240.0, 233.0, 0.24),
        ]
        for group in (-1.0, 1.0):
            sample = np.zeros(len(t))
            for n in range(4):
                note = base * 2.0 ** ((R.normal() * 6.52 + group * 1.7) / 1200.0)
                ph = (
                    tau * note * t
                    + tau * R.random()
                    + 0.333 * np.sin(tau * t * R.uniform(4.74, 5.64) + R.uniform(0, tau))
                    + 0.53 * np.cos(t * R.uniform(2.01, 2.88) + R.uniform(0, tau))
                )
                stretch = R.uniform(0.955, 1.057)
                interp = [
                    (
                        k,
                        sum(
                            a * np.exp(-0.5 * ((k * note * stretch - f) / width) ** 2)
                            for f, width, a in colors
                        ),
                    )
                    for k in range(1, int(4190 / note))
                ]
                for h, f in interp:
                    A = f / (h**0.73) + 0.22 / h**1.62
                    if A < 0.006:
                        continue
                    sample += A * np.sin(ph * h + 1.023 / h)
            sample = unity(sample + 0.03 * R.normal(size=len(t)))
            sample *= gate(t, start, end) * (0.37 + 0.61 * smooth(t, 0.13, dur * 0.869))
            self.mix(
                "halo",
                sec - 0.15,
                sig.resample_poly(sample, 3, 1),
                np.clip(pan + 0.33 * group, -0.85, 0.85),
                0.034 * vel,
                0.937,
            )


pi = math.pi
