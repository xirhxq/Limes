"""Typography sits on the final image plane. All positions in 1920 × 1080."""

import math
import os
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from stage import ease, rgb

FONT = os.getenv("LIMES_FONT", "/System/Library/Fonts/SFNS.ttf")


@lru_cache(80)
def face(px, wt):
    f = ImageFont.truetype(FONT, px)
    if FONT.endswith("/SFNS.ttf"):
        f.set_variation_by_axes([100, 58, 400, wt])
    return f


@lru_cache(96)
def stamp(s, px, wt, kern):
    f = face(px, wt)
    a = 0
    pos = []
    for i, ch in enumerate(s):
        if i:
            a += f.getlength(s[i - 1] + ch) - f.getlength(ch) - f.getlength(s[i - 1]) + kern * px
        pos.append(a)
        a += f.getlength(ch)
    im = Image.new("L", (math.ceil(a + px * 0.65), int(px * 1.6)), 0)
    d = ImageDraw.Draw(im)
    for x, ch in zip(pos, s):
        d.text((px * 0.26 + x, px), ch, 255, font=f, anchor="ls")
    left, t, right, b = im.getbbox()
    return im.crop((left, t, right, b)), px - t


def letter(canvas, s, x, y, size, alpha=1, wt=610, tint="0e1020", align=0.0, tracking=-0.032, base=False):
    if alpha < 0.002:
        return
    f = canvas.width / 1920
    up = 2
    im, b = stamp(s, round(size * up), wt, tracking)
    dx = x * f - align * im.width * f / up
    dy = y * f - (b if base else 0) * f / up
    # Draw at subpixel positions before downsampling.
    iw = round(im.width * f / up) + 4
    ih = round(im.height * f / up) + 4
    phase = lambda x: (x - int(x)) * up / f
    mask = im.transform(
        (int(iw * up / f), int(ih * up / f)),
        Image.Transform.AFFINE,
        (1, 0, -phase(dx), 0, 1, -phase(dy)),
        resample=Image.Resampling.BICUBIC,
    )
    mask = mask.resize((iw, ih), Image.Resampling.LANCZOS)
    if alpha < 0.999:
        mask = mask.point([round(i * alpha) for i in range(256)])
    canvas.paste(tuple((255 * rgb(tint)).astype(int)), (int(dx), int(dy), int(dx) + iw, int(dy) + ih), mask)


def words(
    im, t, rows, x, top, size, begin, end, delay=0.53, colors=("0d0e1d", "0d0e1d"), align=0.0, weight=606
):
    if t < begin or t > end:
        return
    for i, s in enumerate(rows):
        enter = ease(t, begin + delay * i, begin + delay * i + 0.53)
        out = ease(t, end - 0.49, end)
        letter(
            im,
            s,
            x,
            top + size * (0.997 * i + 0.18 * (1 - enter) - 0.083 * out),
            size,
            enter * (1 - out),
            weight,
            colors[i % len(colors)],
            align,
        )


def type_end(im, t):
    a = ease(t, 66.84, 67.76)
    b = ease(t, 67.43, 68.35)
    letter(im, "Limes", 1090 + 130 * (1 - a) ** 2, 404 + 26 * (1 - a), 216, a, 632, "0b0d15", tracking=-0.026)
    letter(
        im,
        "Unified Field–Barrier Control",
        1096 + 24 * (1 - b) ** 2,
        613 + 15 * (1 - b),
        52,
        b,
        486,
        "252738",
        tracking=-0.013,
    )
