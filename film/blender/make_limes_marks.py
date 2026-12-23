"""Generate 3 minimal geometric SVG + PNG brand mark concepts for `Limes`.

Concepts tied directly to the Latin name `Limes` (boundary / limit) & algorithmic essence:
  A. Braided Horizon — Crisp outer boundary ring (||a|| <= a_max) enclosing two smooth
     opposing flow curves that braid past a central void without ever crossing.
  B. Shaped Threshold — Two poised architectural arcs forming a narrow slit (Neumann
     boundary) as a single continuous laminar curve flows effortlessly through.
  C. Tangent Poise — Two delicate stopping-horizon rings tangent at exact limit, bridged
     by an asymptotic S-curve (lambda = 0 <-> infinity).
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "film_lookdev"
MARK_DIR = ROOT / "film" / "brand"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MARK_DIR.mkdir(parents=True, exist_ok=True)
FONT_TTC = "/System/Library/Fonts/HelveticaNeue.ttc"


def load_hn(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for idx in ((1, 10, 0) if bold else (0, 10)):
        try:
            return ImageFont.truetype(FONT_TTC, size=size, index=idx)
        except Exception:
            continue
    return ImageFont.load_default()


def bezier_pts(p0, p1, p2, p3, n: int = 80):
    pts = []
    for k in range(n + 1):
        t = k / n
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def draw_smooth_poly(draw: ImageDraw.ImageDraw, pts, color, width: int):
    draw.line(pts, fill=color, width=width, joint="curve")
    r = width // 2
    for x, y in (pts[0], pts[-1]):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def draw_concept_a(draw: ImageDraw.ImageDraw, cx: float, cy: float, s: float, mono: bool = False):
    """Braided Horizon: Outer limit ring + two opposing non-colliding flow curves."""
    ink = (20, 22, 26, 255)
    c1 = ink if mono else (75, 88, 216, 255)     # Indigo
    c2 = (112, 116, 126, 255) if mono else (40, 184, 173, 255)  # Teal
    r = s * 0.44
    w_ring = max(3, int(s * 0.022))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=w_ring)

    # Opposing S-flow streams curving smoothly around the center void (never colliding!)
    top = bezier_pts(
        (cx - r * 0.86, cy + r * 0.30),
        (cx - r * 0.25, cy - r * 0.52),
        (cx + r * 0.28, cy - r * 0.52),
        (cx + r * 0.86, cy - r * 0.30),
    )
    bot = bezier_pts(
        (cx + r * 0.86, cy - r * 0.30 + r * 0.0),
        (cx + r * 0.25, cy + r * 0.52),
        (cx - r * 0.28, cy + r * 0.52),
        (cx - r * 0.86, cy + r * 0.30),
    )
    # Offset endpoints cleanly onto the inner circle so they kiss the limit gently
    top_k = bezier_pts(
        (cx - r * 0.90, cy - r * 0.14),
        (cx - r * 0.28, cy - r * 0.72),
        (cx + r * 0.22, cy - r * 0.06),
        (cx + r * 0.90, cy - r * 0.26),
    )
    bot_k = bezier_pts(
        (cx + r * 0.90, cy + r * 0.14),
        (cx + r * 0.28, cy + r * 0.72),
        (cx - r * 0.22, cy + r * 0.06),
        (cx - r * 0.90, cy + r * 0.26),
    )
    _ = (top, bot)
    draw_smooth_poly(draw, top_k, c1, max(4, int(s * 0.048)))
    draw_smooth_poly(draw, bot_k, c2, max(4, int(s * 0.048)))
    # Tiny poised center stillness dot
    dr = s * 0.030
    draw.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=ink)


def draw_concept_b(draw: ImageDraw.ImageDraw, cx: float, cy: float, s: float, mono: bool = False):
    """Shaped Threshold: Twin architectural limit arcs framing a slit + laminar curve through."""
    ink = (20, 22, 26, 255)
    c_flow = ink if mono else (75, 88, 216, 255)
    c_sec = (140, 144, 152, 255) if mono else (232, 111, 81, 255)  # Coral accent
    r = s * 0.44
    w = max(5, int(s * 0.050))
    # Left & right open limit arcs leaving a crisp vertical portal slit
    draw.arc([cx - r, cy - r, cx + r, cy + r], start=118, end=242, fill=ink, width=w)
    draw.arc([cx - r, cy - r, cx + r, cy + r], start=-62, end=62, fill=ink, width=w)

    # Laminar flow curve pouring straight through the portal gap
    mid = bezier_pts(
        (cx - r * 0.56, cy + r * 0.62),
        (cx - r * 0.14, cy + r * 0.10),
        (cx + r * 0.14, cy - r * 0.10),
        (cx + r * 0.56, cy - r * 0.62),
    )
    draw_smooth_poly(draw, mid, c_flow, max(4, int(s * 0.046)))

    # Whisper subtle secondary parallel boundary curve
    sub = bezier_pts(
        (cx - r * 0.34, cy + r * 0.72),
        (cx + r * 0.04, cy + r * 0.18),
        (cx + r * 0.24, cy - r * 0.08),
        (cx + r * 0.74, cy - r * 0.44),
    )
    draw_smooth_poly(draw, sub, c_sec, max(2, int(s * 0.020)))


def draw_concept_c(draw: ImageDraw.ImageDraw, cx: float, cy: float, s: float, mono: bool = False):
    """Tangent Poise: Two stopping-horizon circles tangent at exact limit + S-curve bridge."""
    ink = (20, 22, 26, 255)
    c_teal = ink if mono else (40, 184, 173, 255)
    c_ind = ink if mono else (75, 88, 216, 255)
    r = s * 0.245
    dx = r * 1.08  # whisper-thin gap (zero collision!)
    w = max(3, int(s * 0.024))
    draw.ellipse([cx - dx - r, cy - r, cx - dx + r, cy + r], outline=c_ind, width=w)
    draw.ellipse([cx + dx - r, cy - r, cx + dx + r, cy + r], outline=c_teal, width=w)

    # Poised tangent horizon line passing right through the exact stopping gap
    hy = s * 0.40
    draw.line([(cx, cy - hy), (cx, cy + hy)], fill=(195, 194, 188, 255), width=max(2, int(s * 0.011)))

    # Smooth S-contour sweeping from left circle center through exact tangent point to right center
    sc = bezier_pts(
        (cx - dx, cy),
        (cx - dx * 0.35, cy - r * 1.25),
        (cx + dx * 0.35, cy + r * 1.25),
        (cx + dx, cy),
    )
    draw_smooth_poly(draw, sc, ink, max(4, int(s * 0.036)))
    dr = s * 0.032
    draw.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=ink)


def main() -> None:
    # Render crisp high-res 3-concept brand sheet (2400 x 960)
    W, H = 2400, 960
    sheet = Image.new("RGB", (W, H), (247, 246, 242))
    draw = ImageDraw.Draw(sheet, "RGBA")

    f_hdr = load_hn(24, bold=False)
    f_word = load_hn(64, bold=True)
    f_sub = load_hn(22, bold=False)

    concepts = [
        ("A  ·  Braided Horizon", "Boundary ring + non-colliding flow curves", draw_concept_a),
        ("B  ·  Shaped Threshold", "Open Neumann slit + laminar trajectory", draw_concept_b),
        ("C  ·  Tangent Poise", "Two stopping halos + exact limit bridge", draw_concept_c),
    ]
    cw = W // 3
    for i, (title, desc, fn) in enumerate(concepts):
        x0 = i * cw
        cx = x0 + cw / 2
        if i > 0:
            draw.line([(x0, 90), (x0, H - 90)], fill=(220, 217, 210, 255), width=2)
        draw.text((x0 + 70, 74), title, font=f_hdr, fill=(108, 112, 122, 255))
        # Large color mark
        fn(draw, cx, 390, 320, mono=False)
        # Wordmark lockup below
        tb = draw.textbbox((0, 0), "Limes", font=f_word)
        draw.text((cx - (tb[2] - tb[0]) / 2, 610), "Limes", font=f_word, fill=(20, 22, 26, 255))
        # Small monochrome icon sanity check
        fn(draw, cx, 775, 92, mono=True)
        db = draw.textbbox((0, 0), desc, font=f_sub)
        draw.text((cx - (db[2] - db[0]) / 2, 855), desc, font=f_sub, fill=(134, 138, 148, 255))

    out_sheet = OUT_DIR / "limes_mark_concepts.png"
    sheet.save(out_sheet)
    print(f"[BRAND SHEET] {out_sheet}")


if __name__ == "__main__":
    main()
