"""Render an optional compact contact sheet from compare.py --export. No new simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build import REFERENCE, digest
from metrics import CENTER, at, goals, measure, rotate

S = 2
DARK, GRAY, BG, FIELD = "#132034", "#51647A", "#FAFBFE", "#F0F4FA"
BLUE, AMBER, VIOLET = "#146FBC", "#B95315", "#8163AF"
ROWS = (
    ("unknown_maze", "未知迷宫", 19.36, [4], "中心越过第二道墙"),
    ("narrow_passage", "窄门", 7.20, [0, 6], "中心越过窄门"),
    ("grand_choreography", "单环分双环", 13.20, [15, 2], "距最近环线的最大距离"),
    ("crossing_14", "交会后归位", 6.44, [2], "全段最大径向超调"),
    ("dropout_join", "离队与重组", 16.0, [0], "末两秒距环线的最大距离"),
    ("grand_choreography", "追随移动环", 28.0, [2, 11], "末帧距移动环的最大距离"),
)


def diagram(d, data, j, x0, y0, color):
    name, _, sec, marked, _ = ROWS[j]
    t = np.asarray(data["times"])
    k = at(t, sec)
    start = [0, 0, 6.2, 0, 11.0, 21.8][j]
    p = np.asarray(data["pos"])
    active = np.asarray(data.get("active", np.ones(p.shape[:2])), dtype=bool)
    m = measure(name, data)
    scale = [33, 33, 39, 37, 53, 33][j]

    def xy(q):
        return ((x0 + 218 + scale * q[0]) * S, (y0 + 209 - scale * q[1]) * S)

    def path(points, ink, width=1):
        d.line([xy(q) for q in points], ink, width=round(S * width), joint="curve")

    def circle(point, radius, shade, border=BG, width=2):
        a, b = xy(point)
        r = radius * S
        d.ellipse((a - r, b - r, a + r, b + r), shade, border, round(width * S))

    def ring(c, axis, deg, r):
        a = np.linspace(0, 2 * np.pi, 181)
        pts = c + rotate(r * np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)]), axis, deg)
        path(pts, "#E6E0F1", 14)
        for i in range(0, 180, 6):
            path(pts[i : i + 4], VIOLET, 1.5)

    d.rounded_rectangle((x0 * S, y0 * S, (x0 + 436) * S, (y0 + 418) * S), 12 * S, FIELD)
    for i in range(-int(207 / scale), int(207 / scale) + 1):
        for a in range(-int(216 / scale), int(216 / scale) + 1):
            circle([a, i], 1.2, "#CFD8E5", None, 0)
    for i, o in enumerate(data["obstacles"]):
        left, b = xy(o["lo"])
        r, u = xy(o["hi"])
        if i == 2:
            d.rectangle((left, u, r, b), "#E7ECF6")
            for a in np.arange(u, b - 4 * S, 7 * S):
                d.line((left, a, r, a + 4 * S), "#B4C1D6", S)
        else:
            d.rectangle((left, u, r, b), "#B6C7DC", "#869CB6", S)
    if j == 0:
        circle(data["goal_center"], 1.35 * scale, None, VIOLET, 1.5)
    if j == 1:
        ring([3.35, 0, 2.75], [0, 1, 0], 55, 1.85)
    if j == 2:
        ring([-2.95, -0.5, 3.3], [0, 1, 0], 32, 1.95)
        ring([2.95, 0.5, 3.1], [0, 1, 0], -32, 1.95)
    if j == 3:
        for goal in goals():
            circle(goal, 8, None, VIOLET, 2)
    if j == 4:
        ring(CENTER, [1, 0.25, 0], 22, 3.25)
    if j == 5:
        ring(data["target"][k], [0.3, 1, 0], 20 * np.sin(0.6 * t[k]), 2.25)
    ids = sorted(np.flatnonzero(active[k]), key=lambda i: i in marked)
    for i in ids:
        track = p[(t >= start) & (t <= sec) & active[:, i], i]
        path(
            track,
            color if i in marked else ("#95BADE" if color == BLUE else "#E3BA9F"),
            3.2 if i in marked else 1.25,
        )
    for i in ids:
        q = p[k, i]
        if i in marked:
            circle(q, 12, BG, DARK, 2.4)
        circle(q, 8, color)
    if j < 2:
        end = f"{m['all_at']:.2f} s 全过" if m["all_at"] is not None else "26 s 未全过"
        return f"{m['count']}/{data['N']} 架    {end}"
    if j == 2:
        return f"{m['nearest_left']} + {m['nearest_right']}    {m['farthest']:.3f} m"
    if j == 3:
        return f"{100 * m['overshoot']:.2f} cm"
    if j == 4:
        return f"{100 * m['last_2s_peak_error']:.1f} cm"
    return f"{m['moving_final_id']} 号    {m['moving_final_max']:.2f} m"


def main():
    p = argparse.ArgumentParser(description="从原始初值的对照导出目录生成一张 PNG 图版")
    p.add_argument("export", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/Hiragino Sans GB.ttc"))
    o = p.parse_args()
    if o.out.suffix.lower() != ".png" or o.out.exists() or o.out.is_symlink():
        p.error("请指定新的 PNG 文件")
    if not o.font.is_file():
        p.error("请用 --font 指定中文字体")
    for name, h in REFERENCE.items():
        if digest(o.export / "reference" / (name + ".json")) != h:
            p.error("此图版需要与影片输入匹配的原版数据")
    im = Image.new("RGB", (1992 * S, 2180 * S), BG)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size, ink=DARK, heavy=False, anchor="lm"):
        ft = ImageFont.truetype(str(o.font), size * S)
        d.text((x * S, y * S), s, font=ft, anchor=anchor, fill=ink, stroke_width=1 if heavy else 0)

    label(65, 78, "Una   /   机群轨迹对照", 53, heavy=True)
    label(1924, 78, "原片初值     同一仿真时钟     等比例俯视", 27, GRAY, anchor="rm")
    for j, (name, title, sec, ids, unit) in enumerate(ROWS):
        x = 66 + 954 * (j % 2)
        y = 154 + 625 * (j // 2)
        d.line((x * S, y * S, (x + 890) * S, y * S), "#C2CEDE", 2 * S)
        label(x, y + 47, f"0{j + 1}    {title}", 35, heavy=True)
        label(x + 889, y + 47, f"{sec:.2f} s", 28, GRAY, anchor="rm")
        label(x, y + 95, unit + "    /    标记 " + "、".join(map(str, ids)) + " 号", 25, GRAY)
        for i, (folder, color, variant) in enumerate(
            [("reference", BLUE, "原版"), ("candidate", AMBER, "候选")]
        ):
            data = json.loads((o.export / folder / (name + ".json")).read_bytes())
            a = x + 454 * i
            value = diagram(d, data, j, a, y + 130, color)
            label(a, y + 581, variant, 25, color, True)
            label(a + 435, y + 581, value, 25, DARK, anchor="rm")
    label(
        66,
        2062,
        "深色外圈标出两版中的同一机号，紫色表示目标。斜纹区有高度限制，俯视重叠不能判断三维间距。",
        26,
        GRAY,
    )
    label(
        66,
        2116,
        "通过数按机体中心判定。双环按最近中心线分组。轨迹为数值仿真，未用于替换正式影片。",
        26,
        GRAY,
    )
    with o.out.open("xb") as f:
        im.resize((1992, 2180), Image.Resampling.LANCZOS).save(f, "PNG", optimize=True)


if __name__ == "__main__":
    main()
