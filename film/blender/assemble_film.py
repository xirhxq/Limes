"""Assemble Limes 75.0 s 1080p24 launch film with Swiss typography, diptychs, and ambient score.

Takes outputs/film/shots/shot_*.mp4 -> outputs/film/limes_launch_1080p24.mp4.
Zero 3D re-render required to tweak copy, timing, or audio!
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SHOT_DIR = ROOT / "outputs" / "film" / "shots"
CARD_DIR = ROOT / "outputs" / "film" / "_cards"
BRAND_DIR = ROOT / "film" / "brand"
OUT_MP4 = ROOT / "outputs" / "film" / "limes_launch_1080p24.mp4"
SCORE_WAV = ROOT / "film" / "audio" / "limes_score.wav"
FONT_TTC = "/System/Library/Fonts/HelveticaNeue.ttc"

CARD_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4.parent.mkdir(parents=True, exist_ok=True)


def load_hn(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for idx in ((1, 10, 0) if bold else (0, 10)):
        try:
            return ImageFont.truetype(FONT_TTC, size=size, index=idx)
        except Exception:
            continue
    return ImageFont.load_default()


def make_text_card(
    filename: str,
    lines: list[tuple[str, bool]],
    pos: tuple[int, int] = (96, 86),
    font_size: int = 56,
    dark_bg: bool = False,
    sub_note: str | None = None,
    center_endcard: bool = False,
    mark_key: str = "a",
) -> Path:
    im = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    f_reg = load_hn(font_size, bold=False)
    f_bold = load_hn(font_size, bold=True)
    c_strong = (244, 246, 250, 255) if dark_bg else (20, 22, 26, 255)
    c_muted = (146, 154, 166, 255) if dark_bg else (130, 134, 144, 255)

    if center_endcard:
        has_mark = False
        if mark_key in ("a", "b", "c"):
            mark_path = BRAND_DIR / f"limes_mark_{mark_key}.png"
            if mark_path.exists():
                mk = Image.open(mark_path).convert("RGBA").resize((240, 240), Image.Resampling.LANCZOS)
                im.alpha_composite(mk, ((1920 - 240) // 2, 245))
                has_mark = True
        y_t = 515 if has_mark else 430
        f_title = load_hn(132, bold=True)
        f_tag = load_hn(32, bold=False)
        title = "Limes"
        tag = "Unified Field-Barrier Control"
        tb = draw.textbbox((0, 0), title, font=f_title)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.text(((1920 - tw) // 2, y_t), title, font=f_title, fill=(20, 22, 26, 255))
        gb = draw.textbbox((0, 0), tag, font=f_tag)
        gw = gb[2] - gb[0]
        draw.text(((1920 - gw) // 2, y_t + tb[3] + 42), tag, font=f_tag, fill=(118, 122, 132, 255))
    else:
        x, y = pos
        lh = int(font_size * 1.18)
        for text, is_bold in lines:
            draw.text((x, y), text, font=(f_bold if is_bold else f_reg), fill=(c_strong if is_bold else c_muted))
            y += lh
        if sub_note:
            f_sub = load_hn(24, bold=False)
            sb = draw.textbbox((0, 0), sub_note, font=f_sub)
            draw.text((1920 - (sb[2] - sb[0]) - 90, 1080 - 78), sub_note, font=f_sub, fill=(120, 124, 134, 255))

    p = CARD_DIR / filename
    im.save(p)
    return p


def make_diptych_shot(left_mp4: Path, right_mp4: Path, out_mp4: Path, divider_labels: tuple[str, str]) -> None:
    label_png = CARD_DIR / f"{out_mp4.stem}_labels.png"
    im = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # Hairline center divider
    draw.rectangle([959, 64, 961, 1016], fill=(214, 211, 204, 235))
    f_lbl = load_hn(22, bold=False)
    for lx, txt in ((96, divider_labels[0]), (960 + 48, divider_labels[1])):
        draw.text((lx, 1080 - 72), txt, font=f_lbl, fill=(116, 120, 128, 240))
    im.save(label_png)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(left_mp4), "-i", str(right_mp4), "-i", str(label_png),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[h];[h][2:v]overlay=0:0[v]",
        "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[DIPTYCH] {out_mp4}")


def overlay_card_on_shot(src_mp4: Path, card_png: Path, dst_mp4: Path, dur: float, t_in: float = 0.6, t_out: float | None = None, white_fade_out: bool = False) -> None:
    if t_out is None:
        t_out = max(t_in + 1.5, dur - 0.8)
    fade_in = f"fade=t=in:st={t_in:.2f}:d=0.65:alpha=1"
    fade_out = f"fade=t=out:st={t_out:.2f}:d=0.65:alpha=1"
    extra = ""
    if white_fade_out:
        # Soft luminous fade to pure alabaster white on the final logo hold
        extra = f",fade=t=out:st={dur - 1.6:.2f}:d=1.4:color=#FCFCFA"
    fc = (
        f"[1:v]loop=loop=-1:size=1:start=0,fps=24,trim=duration={dur:.2f},"
        f"format=rgba,{fade_in},{fade_out}[ov];"
        f"[0:v][ov]overlay=0:0:shortest=1{extra}[v]"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_mp4), "-i", str(card_png),
        "-filter_complex", fc, "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[TYPED] {dst_mp4}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mark", choices=["none", "a", "b", "c"], default="none")
    args = ap.parse_args()

    # Build diptych raw shots
    make_diptych_shot(SHOT_DIR / "shot_06a.mp4", SHOT_DIR / "shot_06b.mp4", SHOT_DIR / "shot_06.mp4",
                      ("Volumetric search", "Persistent patrol"))
    make_diptych_shot(SHOT_DIR / "shot_08a.mp4", SHOT_DIR / "shot_08b.mp4", SHOT_DIR / "shot_08.mp4",
                      ("Heterogeneous teaming", "Closed-loop herding"))

    # Render Swiss typography cards + overlay onto shots
    plan = [
        ("shot_01.mp4", 6.0,  [("What if a swarm", False), ("moved like a field?", True)], (96, 86), 60, False, None, False, False),
        ("shot_02.mp4", 8.0,  [("No waypoints.", True), ("No modes.", False)], (96, 86), 60, False, None, False, False),
        ("shot_03.mp4", 10.0, [("Walls don\u2019t block the plan.", False), ("They shape the flow.", True)], (96, 86), 50, False, None, False, False),
        ("shot_04.mp4", 8.0,  [("As the world appears,", False), ("the field adapts.", True)], (96, 86), 56, False, None, False, False),
        ("shot_05.mp4", 9.0,  [("Real inertia.", False), ("Exact stopping.", True)], (96, 86), 60, True, None, False, False),
        ("shot_06.mp4", 5.0,  [("One dial", False), ("from memory to motion.", True)], (96, 86), 50, False, None, False, False),
        ("shot_07.mp4", 5.0,  [("Loses members.", False), ("Never loses balance.", True)], (96, 86), 54, False, None, False, False),
        ("shot_08.mp4", 5.0,  [("Different roles.", False), ("Different worlds.", True)], (96, 86), 50, False, None, False, False),
        ("shot_09.mp4", 12.0, [("One equation.", True), ("Every mission.", False)], (96, 86), 60, False, "Decentralized  \u00b7  Real-time in C++", False, False),
    ]

    typed_clips = []
    for idx, (src_name, dur, lines, pos, fsz, dark, sub, endc, wf) in enumerate(plan):
        card = make_text_card(f"card_{idx:02d}.png", lines, pos=pos, font_size=fsz, dark_bg=dark, sub_note=sub, center_endcard=endc)
        dst = CARD_DIR / f"typed_{idx:02d}.mp4"
        overlay_card_on_shot(SHOT_DIR / src_name, card, dst, dur=dur, t_in=0.45, t_out=dur - 0.65, white_fade_out=wf)
        typed_clips.append(dst)

    # Shot 10: glass knot dissolving softly into clean white Limes wordmark card
    end_card = make_text_card("card_10_limes.png", [], center_endcard=True, mark_key=args.mark)
    # Create soft translucent white backdrop wash fading in smoothly on top of glass knot before logo appears
    s10_dst = CARD_DIR / "typed_10.mp4"
    fc10 = (
        f"[0:v]format=rgba,drawbox=x=0:y=0:w=iw:h=ih:color=#FCFCFA@0.0:t=fill[base];"
        f"color=c=#FCFCFA:s=1920x1080:r=24:d=7.0,format=rgba,fade=t=in:st=3.2:d=1.4:alpha=1[wash];"
        f"[1:v]loop=loop=-1:size=1:start=0,fps=24,trim=duration=7.0,format=rgba,"
        f"fade=t=in:st=4.0:d=0.8:alpha=1,fade=t=out:st=6.2:d=0.7:alpha=1[logo];"
        f"[base][wash]overlay=0:0:shortest=1[bw];[bw][logo]overlay=0:0:shortest=1,format=yuv420p[v]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(SHOT_DIR / "shot_10.mp4"), "-i", str(end_card),
        "-filter_complex", fc10, "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        str(s10_dst),
    ], check=True)
    typed_clips.append(s10_dst)

    # Concatenate all 10 shots and mux ambient stereo score
    concat_txt = CARD_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in typed_clips) + "\n")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(SCORE_WAV),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[MASTER FILM SAVED] {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
