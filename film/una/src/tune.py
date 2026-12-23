"""离线管弦音色库。读取经核验的连续无损 PCM，按原来的位深还原。"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = Path(os.getenv("UNA_WORK", str(ROOT))) / "sound"
DIR.mkdir(exist_ok=True, parents=True)
SAMPLES = ROOT / "assets"
if not (SAMPLES / "orchestra.flac").exists():
    SAMPLES = ROOT.parent / "v2" / "assets"
index = json.loads((SAMPLES / "orchestra.json").read_text())
stats = index["samples"]
pcm = subprocess.check_output(
    ["ffmpeg", "-v", "error", "-nostdin", "-i", str(SAMPLES / "orchestra.flac"), "-f", "s32le", "-"]
)
if hashlib.sha256(pcm).hexdigest() != index["decoded_s32le"]:
    raise ValueError("管弦乐音色库解码校验失败")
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
