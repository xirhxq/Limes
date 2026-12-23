"""Compose crisp Swiss neo-grotesque typography previews over raw Cycles hero stills."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "outputs" / "film_lookdev"
FONT_TTC = "/System/Library/Fonts/HelveticaNeue.ttc"


def load_hn(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # HelveticaNeue.ttc indices on macOS: 0=Regular, 1=Bold, 10=Medium (fallback gracefully)
    for idx in ((1, 10, 0) if bold else (0, 10)):
        try:
            return ImageFont.truetype(FONT_TTC, size=size, index=idx)
        except Exception:
            continue
    return ImageFont.load_default()


def overlay_copy(
    src: Path,
    dst: Path,
    lines: list[tuple[str, bool]],
    pos: tuple[int, int],
    dark_bg: bool = False,
    font_size: int = 68,
) -> Image.Image:
    im = Image.open(src).convert("RGBA")
    draw = ImageDraw.Draw(im)
    f_reg = load_hn(font_size, bold=False)
    f_bold = load_hn(font_size, bold=True)

    c_strong = (244, 245, 248, 255) if dark_bg else (20, 22, 25, 255)
    c_muted = (146, 152, 164, 255) if dark_bg else (136, 140, 148, 255)

    x, y = pos
    lh = int(font_size * 1.16)
    for text, is_bold in lines:
        font = f_bold if is_bold else f_reg
        color = c_strong if is_bold else c_muted
        draw.text((x, y), text, font=font, fill=color)
        y += lh

    out_rgb = im.convert("RGB")
    out_rgb.save(dst, quality=95)
    return out_rgb


def main() -> None:
    specs = [
        (
            "hero_03_portal.png",
            "hero_03_portal_typed.png",
            [("Walls don\u2019t block the plan.", False), ("They shape the flow.", True)],
            (96, 86),
            False,
        ),
        (
            "hero_05_crossing.png",
            "hero_05_crossing_typed.png",
            [("Real inertia.", False), ("Exact stopping.", True)],
            (96, 86),
            True,
        ),
        (
            "hero_09_choreo.png",
            "hero_09_choreo_typed.png",
            [("One equation.", True), ("Every mission.", False)],
            (96, 86),
            False,
        ),
    ]
    thumbs = []
    for src_name, dst_name, lines, pos, dark_bg in specs:
        src = IN_DIR / src_name
        if not src.exists():
            print(f"[SKIP] Missing {src}")
            continue
        im = overlay_copy(src, IN_DIR / dst_name, lines, pos, dark_bg=dark_bg, font_size=50 if src_name == "hero_03_portal.png" else 60)
        thumbs.append(im.resize((960, 540), Image.Resampling.LANCZOS))
        print(f"[COMPOSED] {IN_DIR / dst_name}")

    if thumbs:
        sheet = Image.new("RGB", (960 * len(thumbs), 540), (245, 244, 240))
        for i, th in enumerate(thumbs):
            sheet.paste(th, (i * 960, 0))
        sheet_path = IN_DIR / "lookdev_sheet.jpg"
        sheet.save(sheet_path, quality=92)
        print(f"[SHEET] {sheet_path}")


if __name__ == "__main__":
    main()
