"""Render 3 razor-sharp, print-grade pure-SVG brand marks for `Limes` + smooth matplotlib preview sheet."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, PathPatch
from matplotlib.path import Path as MPath
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BRAND_DIR = ROOT / "film" / "brand"
OUT_DIR = ROOT / "outputs" / "film_lookdev"
BRAND_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SVG_A = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="240" height="240">
  <defs>
    <clipPath id="limClip"><circle cx="120" cy="120" r="85"/></clipPath>
    <linearGradient id="gInd" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#4B58D8"/><stop offset="100%" stop-color="#9B86E8"/>
    </linearGradient>
    <linearGradient id="gTeal" x1="1" y1="0" x2="0" y2="0">
      <stop offset="0%" stop-color="#28B8AD"/><stop offset="100%" stop-color="#58CBC2"/>
    </linearGradient>
  </defs>
  <circle cx="120" cy="120" r="88" fill="none" stroke="#14161A" stroke-width="6"/>
  <g clip-path="url(#limClip)">
    <path d="M 24 108 C 74 44, 130 82, 218 96" fill="none" stroke="url(#gInd)" stroke-width="11.5" stroke-linecap="round"/>
    <path d="M 216 132 C 166 196, 110 158, 22 144" fill="none" stroke="url(#gTeal)" stroke-width="11.5" stroke-linecap="round"/>
  </g>
  <circle cx="120" cy="120" r="6.5" fill="#14161A"/>
</svg>
"""

SVG_B = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="240" height="240">
  <defs>
    <linearGradient id="gFlow" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#4B58D8"/><stop offset="100%" stop-color="#28B8AD"/>
    </linearGradient>
  </defs>
  <path d="M 96 36 A 88 88 0 0 0 96 204" fill="none" stroke="#14161A" stroke-width="12" stroke-linecap="round"/>
  <path d="M 144 204 A 88 88 0 0 0 144 36" fill="none" stroke="#14161A" stroke-width="12" stroke-linecap="round"/>
  <path d="M 48 192 C 102 154, 106 128, 120 120 C 134 112, 138 86, 192 48" fill="none" stroke="url(#gFlow)" stroke-width="11.5" stroke-linecap="round"/>
</svg>
"""

SVG_C = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="240" height="240">
  <line x1="120" y1="42" x2="120" y2="198" stroke="#C8C5BC" stroke-width="3" stroke-linecap="round"/>
  <circle cx="66" cy="120" r="48" fill="none" stroke="#4B58D8" stroke-width="6.5"/>
  <circle cx="174" cy="120" r="48" fill="none" stroke="#28B8AD" stroke-width="6.5"/>
  <path d="M 66 120 C 86 64, 112 96, 120 120 C 128 144, 154 176, 174 120" fill="none" stroke="#14161A" stroke-width="7.5" stroke-linecap="round"/>
  <circle cx="120" cy="120" r="6.5" fill="#14161A"/>
</svg>
"""


def bezier_np(p0, p1, p2, p3, n=200):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3


def add_grad_curve(ax, pts, c0_hex, c1_hex, lw):
    c0 = np.array([int(c0_hex[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    c1 = np.array([int(c1_hex[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    u = np.linspace(0, 1, len(segs))[:, None]
    cols = c0 * (1 - u) + c1 * u
    lc = LineCollection(segs, colors=cols, linewidths=lw, capstyle="round", joinstyle="round", zorder=4)
    ax.add_collection(lc)
    return lc


def draw_mark_a(ax, cx, cy, r, lw_scale=1.0, mono=False):
    ink = "#14161A"
    ring = Circle((cx, cy), r, fill=False, edgecolor=ink, linewidth=4.8 * lw_scale, zorder=5)
    ax.add_patch(ring)
    clip = Circle((cx, cy), r * 0.96, transform=ax.transData)
    p1 = bezier_np(np.array([cx - 1.12 * r, cy + 0.14 * r]), np.array([cx - 0.55 * r, cy + 0.86 * r]),
                   np.array([cx + 0.10 * r, cy + 0.44 * r]), np.array([cx + 1.12 * r, cy + 0.28 * r]))
    p2 = bezier_np(np.array([cx + 1.12 * r, cy - 0.14 * r]), np.array([cx + 0.55 * r, cy - 0.86 * r]),
                   np.array([cx - 0.10 * r, cy - 0.44 * r]), np.array([cx - 1.12 * r, cy - 0.28 * r]))
    lc1 = add_grad_curve(ax, p1, ink if mono else "#4B58D8", ink if mono else "#9B86E8", 8.8 * lw_scale)
    lc2 = add_grad_curve(ax, p2, "#7C808C" if mono else "#28B8AD", "#7C808C" if mono else "#5AD0C6", 8.8 * lw_scale)
    lc1.set_clip_path(clip)
    lc2.set_clip_path(clip)
    ax.add_patch(Circle((cx, cy), r * 0.08, facecolor=ink, edgecolor="none", zorder=6))


def draw_mark_b(ax, cx, cy, r, lw_scale=1.0, mono=False):
    ink = "#14161A"
    th = np.linspace(np.deg2rad(109), np.deg2rad(251), 160)
    add_grad_curve(ax, np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1), ink, ink, 9.2 * lw_scale)
    th2 = np.linspace(np.deg2rad(-71), np.deg2rad(71), 160)
    add_grad_curve(ax, np.stack([cx + r * np.cos(th2), cy + r * np.sin(th2)], axis=1), ink, ink, 9.2 * lw_scale)
    flow = bezier_np(np.array([cx - 0.82 * r, cy - 0.82 * r]), np.array([cx - 0.20 * r, cy - 0.36 * r]),
                     np.array([cx + 0.20 * r, cy + 0.36 * r]), np.array([cx + 0.82 * r, cy + 0.82 * r]))
    add_grad_curve(ax, flow, ink if mono else "#4B58D8", "#7C808C" if mono else "#28B8AD", 9.0 * lw_scale)


def draw_mark_c(ax, cx, cy, r, lw_scale=1.0, mono=False):
    ink = "#14161A"
    dx = r * 0.62
    cr = r * 0.54
    ax.plot([cx, cx], [cy - r * 0.88, cy + r * 0.88], color="#C8C5BC", lw=2.2 * lw_scale, solid_capstyle="round", zorder=2)
    ax.add_patch(Circle((cx - dx, cy), cr, fill=False, edgecolor=ink if mono else "#4B58D8", linewidth=4.8 * lw_scale, zorder=3))
    ax.add_patch(Circle((cx + dx, cy), cr, fill=False, edgecolor="#7C808C" if mono else "#28B8AD", linewidth=4.8 * lw_scale, zorder=3))
    p1 = bezier_np(np.array([cx - dx, cy]), np.array([cx - dx * 0.62, cy + cr * 1.15]),
                   np.array([cx - dx * 0.16, cy + cr * 0.45]), np.array([cx, cy]))
    p2 = bezier_np(np.array([cx, cy]), np.array([cx + dx * 0.16, cy - cr * 0.45]),
                   np.array([cx + dx * 0.62, cy - cr * 1.15]), np.array([cx + dx, cy]))
    add_grad_curve(ax, np.vstack([p1[:-1], p2]), ink, ink, 5.8 * lw_scale)
    ax.add_patch(Circle((cx, cy), r * 0.08, facecolor=ink, edgecolor="none", zorder=6))


def render_mark_png(name: str, draw_fn, out_png: Path, size_px: int = 512, mono: bool = False):
    fig = plt.figure(figsize=(4, 4), dpi=size_px // 4)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_alpha(0.0); ax.set_facecolor("none")
    draw_fn(ax, 0.0, 0.0, 1.0, lw_scale=1.0, mono=mono)
    fig.savefig(out_png, transparent=True, dpi=size_px // 4)
    plt.close(fig)


def main() -> None:
    (BRAND_DIR / "limes_mark_a_horizon.svg").write_text(SVG_A)
    (BRAND_DIR / "limes_mark_b_threshold.svg").write_text(SVG_B)
    (BRAND_DIR / "limes_mark_c_poise.svg").write_text(SVG_C)

    # Also export crisp transparent PNGs for instant video end-card compositing
    render_mark_png("a", draw_mark_a, BRAND_DIR / "limes_mark_a.png", 640)
    render_mark_png("b", draw_mark_b, BRAND_DIR / "limes_mark_b.png", 640)
    render_mark_png("c", draw_mark_c, BRAND_DIR / "limes_mark_c.png", 640)

    # Crisp 3-panel editorial brand sheet
    fig = plt.figure(figsize=(15, 6), dpi=180)
    fig.patch.set_facecolor("#F7F6F2")
    specs = [
        ("A  ·  Braided Horizon", "Limit ring + non-colliding opposing flow", draw_mark_a),
        ("B  ·  Shaped Threshold", "Neumann slit + laminar trajectory", draw_mark_b),
        ("C  ·  Tangent Poise", "Stopping halos + exact limit bridge", draw_mark_c),
    ]
    for i, (title, desc, fn) in enumerate(specs):
        ax = fig.add_axes([i / 3.0, 0, 1 / 3.0, 1])
        ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.65, 1.65); ax.set_aspect("equal"); ax.axis("off")
        ax.set_facecolor("#F7F6F2")
        if i > 0:
            ax.plot([-1.8, -1.8], [-1.35, 1.35], color="#DCD9D2", lw=1.2)
        ax.text(-1.50, 1.32, title, fontsize=11.5, color="#6C707A", fontfamily="Helvetica Neue", ha="left")
        fn(ax, 0.0, 0.36, 0.72, lw_scale=1.15, mono=False)
        ax.text(0.0, -0.58, "Limes", fontsize=30, fontweight="bold", color="#14161A", fontfamily="Helvetica Neue", ha="center", va="center")
        fn(ax, 0.0, -1.04, 0.20, lw_scale=0.38, mono=True)
        ax.text(0.0, -1.36, desc, fontsize=9.8, color="#868A94", fontfamily="Helvetica Neue", ha="center")

    out = OUT_DIR / "limes_mark_concepts.png"
    fig.savefig(out, facecolor="#F7F6F2", dpi=180)
    plt.close(fig)
    print(f"[BRAND SHEET V3] {out}")


if __name__ == "__main__":
    main()
