"""离线管弦音色库。读取经核验的连续无损 PCM，按原来的位深还原。"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = Path(os.getenv("LIMES_WORK", str(ROOT))) / "sound"
DIR.mkdir(exist_ok=True, parents=True)
index = json.loads((ROOT / "assets/orchestra.json").read_text())
stats = index["samples"]
pcm = subprocess.check_output(
    ["ffmpeg", "-v", "error", "-nostdin", "-i", str(ROOT / "assets/orchestra.flac"), "-f", "s32le", "-"]
)
assert hashlib.sha256(pcm).hexdigest() == index["decoded_s32le"]
bank = np.frombuffer(pcm, "<i4").reshape(index["frames"], index["channels"])
del pcm
for m in stats.values():
    m["sr"] = index["rate"]


def hz(k):
    return 440 * 2 ** ((k - 69) / 12.0)


def load(key):
    m = stats[key]
    start = m["start"]
    x = bank[start : start + m["length"]]
    if m["bits"] < 32:
        x = x >> (32 - m["bits"])
    return m["sr"], x.astype("f4") / float(2 ** (m["bits"] - 1) - 1)
