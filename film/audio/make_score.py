"""Synthesize a restrained, museum-grade 75.0 s ambient score for Limes (pure NumPy + wave).

Musical arc (68 BPM, Dmaj9 -> Bm9 -> Gmaj7#11 -> A6add9 -> quiet Dmaj9 resolution):
  00-14s: Warm felt-piano open fifths & air pad (wonder, alabaster light)
  14-32s: Soft glass arpeggio entering as drones pass frosted portals & maze
  32-41s: Deep obsidian sub-pulse & crystalline chime at closest crossing (~36.5 s)
  41-56s: Bright airy harmonic cadence over diversity vignettes
  56-68s: Opening swell for 4-act choreography finale
  68-75s: Quiet single glass chord fading cleanly to silence on `Limes` wordmark
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000
DUR = 75.0
OUT = Path(__file__).resolve().parents[2] / "film" / "audio" / "limes_score.wav"
OUT.parent.mkdir(parents=True, exist_ok=True)


def mtof(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def add_note(buf: np.ndarray, t0: float, dur: float, freq: float, amp: float, pan: float = 0.0, kind: str = "pad") -> None:
    i0 = max(0, int(t0 * SR))
    n = int(dur * SR)
    i1 = min(buf.shape[0], i0 + n)
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float64) / SR
    if kind == "felt":
        # Soft felt-piano envelope with warm decaying harmonics
        env = (1.0 - np.exp(-t / 0.014)) * np.exp(-t / (dur * 0.42))
        sig = (
            1.00 * np.sin(2 * np.pi * freq * t)
            + 0.28 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t / 0.7)
            + 0.07 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t / 0.35)
        ) * env
    elif kind == "chime":
        env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / (dur * 0.55))
        sig = (
            0.85 * np.sin(2 * np.pi * freq * t)
            + 0.22 * np.sin(2 * np.pi * 2.003 * freq * t) * np.exp(-t / 1.4)
            + 0.12 * np.sin(2 * np.pi * 3.998 * freq * t) * np.exp(-t / 0.8)
        ) * env
    elif kind == "sub":
        env = (1.0 - np.exp(-t / 0.08)) * np.exp(-t / (dur * 0.55))
        sig = np.sin(2 * np.pi * freq * t) * env
    else:  # warm glass pad with gentle slow vibrato
        att = min(1.8, dur * 0.30)
        rel = min(2.4, dur * 0.35)
        env = np.clip(t / max(att, 1e-3), 0.0, 1.0) * np.clip((dur - t) / max(rel, 1e-3), 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)
        det = 1.0018
        sig = (
            0.55 * np.sin(2 * np.pi * freq * t)
            + 0.35 * np.sin(2 * np.pi * freq * det * t + 0.7)
            + 0.14 * np.sin(2 * np.pi * 2.0 * freq * t)
        ) * env
    gl = np.cos((pan + 1.0) * np.pi / 4.0) * amp
    gr = np.sin((pan + 1.0) * np.pi / 4.0) * amp
    buf[i0:i1, 0] += sig * gl
    buf[i0:i1, 1] += sig * gr


def simple_reverb(sig: np.ndarray) -> np.ndarray:
    """Clean Schroeder-like multi-tap stereo tail (fast, silky, zero artifacts)."""
    out = sig.copy()
    taps = [(0.113, 0.24), (0.181, 0.19), (0.277, 0.14), (0.419, 0.10), (0.613, 0.065), (0.877, 0.04)]
    for delay_s, gain in taps:
        d = int(delay_s * SR)
        if d < out.shape[0]:
            out[d:, 0] += sig[:-d, 1] * gain
            out[d:, 1] += sig[:-d, 0] * gain
    return out


def main() -> None:
    n_tot = int(DUR * SR)
    buf = np.zeros((n_tot, 2), dtype=np.float64)

    # Chord timeline (start, dur, midi_notes, amp)
    chords = [
        (0.0,  7.5,  [50, 57, 64, 66], 0.065),   # Dmaj9 open air
        (6.5,  8.5,  [47, 54, 61, 66], 0.068),   # Bm9
        (14.0, 10.5, [43, 50, 59, 62, 66], 0.072),  # Gmaj7
        (24.0, 9.0,  [45, 52, 61, 64], 0.070),   # A6
        (32.0, 9.5,  [38, 45, 52, 57, 62], 0.078),  # Dark obsidian Dsus2
        (41.0, 8.0,  [43, 50, 59, 66], 0.070),   # Gmaj7 bright return
        (48.5, 8.0,  [47, 54, 62, 69], 0.070),   # Bm7
        (56.0, 6.5,  [43, 50, 57, 62, 66], 0.082),  # Gmaj9 swell
        (61.5, 7.0,  [45, 52, 59, 64, 69], 0.086),  # Aadd9 climax
        (67.8, 7.0,  [50, 57, 62, 66, 73], 0.072),  # Final Dmaj9 resolution
    ]
    for t0, dur, notes, amp in chords:
        for idx, m in enumerate(notes):
            pan = -0.35 + 0.7 * (idx / max(len(notes) - 1, 1))
            add_note(buf, t0, dur, mtof(m), amp / np.sqrt(len(notes)), pan=pan, kind="pad")

    # Delicate felt-piano motifs (zero clutter, lots of breath)
    piano = [
        (0.8, 66, 0.10), (2.6, 69, 0.08), (4.4, 73, 0.07),
        (7.2, 66, 0.09), (9.0, 64, 0.08), (11.2, 61, 0.08),
        (14.8, 71, 0.09), (16.4, 74, 0.08), (18.2, 78, 0.075), (20.4, 76, 0.07), (22.0, 71, 0.08),
        (24.8, 73, 0.09), (26.6, 69, 0.08), (28.5, 76, 0.075), (30.2, 73, 0.07),
        (42.0, 74, 0.085), (43.8, 78, 0.08), (46.2, 73, 0.075),
        (49.5, 74, 0.085), (51.5, 76, 0.08), (53.8, 78, 0.08),
        (56.6, 74, 0.09), (58.2, 78, 0.09), (59.8, 81, 0.085), (61.8, 76, 0.095), (63.6, 81, 0.09), (65.4, 85, 0.075),
        (68.4, 78, 0.10), (69.8, 73, 0.08),
    ]
    for i, (t0, m, amp) in enumerate(piano):
        add_note(buf, t0, 4.2, mtof(m), amp, pan=-0.25 + 0.5 * (i % 2), kind="felt")

    # Obsidian crossing subtle heartbeat sub + crystalline chimes right as stopping halos graze!
    for k in range(8):
        add_note(buf, 32.5 + k * 0.95, 0.85, mtof(38), 0.11, pan=0.0, kind="sub")
    for t_c, m in [(35.8, 86), (36.4, 90), (37.1, 88), (38.0, 93)]:
        add_note(buf, t_c, 3.6, mtof(m), 0.052, pan=(t_c - 36.8) * 0.4, kind="chime")

    # Subtle glass chime on `Limes` logo mark reveal
    add_note(buf, 68.2, 5.5, mtof(86), 0.06, pan=-0.15, kind="chime")
    add_note(buf, 68.5, 5.5, mtof(93), 0.045, pan=0.15, kind="chime")

    # Wet stereo tail + soft master fade-in/fade-out + peak normalize to -2 dBFS
    wet = simple_reverb(buf)
    t_all = np.arange(n_tot, dtype=np.float64) / SR
    fade_in = np.clip(t_all / 1.2, 0.0, 1.0)
    fade_out = np.clip((DUR - t_all) / 3.2, 0.0, 1.0)
    wet *= (fade_in * fade_out)[:, None]
    peak = float(np.max(np.abs(wet)))
    if peak > 1e-6:
        wet *= 0.78 / peak

    pcm = np.clip(wet * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(OUT), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"[SCORE SAVED] {OUT} ({DUR:.1f}s, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
