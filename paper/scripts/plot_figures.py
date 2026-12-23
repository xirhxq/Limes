#!/usr/bin/env python3
"""Rebuild the Una paper's individual, print-sized vector panels.

Run from any directory with Python, NumPy, Matplotlib, Arial (or Helvetica),
pdfcrop and Poppler. Pass panel IDs (e.g. fig1c fig6b) to rebuild a subset.
Without multiseed_10.json only the two seed-dependent panels are deferred.
No simulation is run. The trace files are representative seed-zero exports.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch,
                                Patch, Polygon, Rectangle)
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs" / "paper_data"
ADMM = ROOT / "outputs" / "cpp_admm_study"
OUT = ROOT / "paper" / "figures"
SEEDS = DATA / "multiseed_10.json"
EXACT = "Una (exact-SCP)"

# All coordinates outside quantitative axes are in PDF points (1/72 inch).
UNA, BLUE, CORAL = "#483E8C", "#1B76D2", "#DC8969"
SLATE, SOFT, EDGE = "#64748B", "#94A3B8", "#CBD5E1"
INK, WHITE = "#253049", "#FFFFFF"
DASH = (0, (3.5, 2.1))
DOT = (0, (1.0, 1.8))
DASHDOT = (0, (4.1, 1.8, 1.0, 1.8))


def configure():
    families = {f.name for f in font_manager.fontManager.ttflist}
    family = next((x for x in ("Arial", "Helvetica") if x in families), None)
    if family is None:
        raise RuntimeError("Install Arial or Helvetica before rebuilding the paper figures.")
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold", "mathtext.bfit": family + ":bold:italic",
        "mathtext.sf": family, "mathtext.cal": family, "mathtext.fallback": None,
        "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.labelsize": 8, "axes.labelpad": 3.4, "axes.linewidth": .74,
        "axes.edgecolor": SOFT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.facecolor": WHITE, "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE, "savefig.transparent": False,
        "xtick.labelsize": 7.25, "ytick.labelsize": 7.25,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelcolor": INK,
        "ytick.labelcolor": INK, "xtick.major.width": .7, "ytick.major.width": .7,
        "xtick.major.size": 2.3, "ytick.major.size": 2.3, "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5, "grid.color": EDGE, "grid.linestyle": (0, (2, 2.7)),
        "grid.alpha": .60, "grid.linewidth": .7, "lines.linewidth": 1.05,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "round", "path.simplify": False,
        "legend.fontsize": 7.2, "legend.frameon": False, "legend.borderaxespad": 0,
        "legend.borderpad": 0, "legend.handlelength": 1.65, "legend.handletextpad": .54,
        "legend.columnspacing": 1.45, "legend.labelspacing": .54,
    })


def blend(a, b, t):
    return (1 - t) * np.array(to_rgb(a)) + t * np.array(to_rgb(b))


def data(name):
    return json.loads((DATA / f"fig_{name}.json").read_text(encoding="utf-8"))


def axes(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() * 72
    return fig.add_axes((left/w, bottom/h, width/w, height/h))


def canvas(fig):
    w, h = fig.get_size_inches() * 72
    ax = axes(fig, 0, 0, w, h)
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()
    return ax


def label(ax, x, y, text, color=INK, size=7.6, ha="center", **kwargs):
    return ax.text(x, y, text, fontsize=size, ha=ha, va="center", color=color,
                   zorder=12, **kwargs)


def arrow(ax, start, end, color=SLATE, lw=.86, size=6, **kwargs):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", shrinkA=0, shrinkB=0,
                                 mutation_scale=size, lw=lw, color=color,
                                 joinstyle="round", zorder=9, **kwargs))


def key(text, color, style="-", width=1.15, **kwargs):
    return Line2D([], [], label=text, color=color, ls=style, lw=width, **kwargs)


def legend(fig, handles, rows=1, y=5.0, **kwargs):
    h = fig.get_figheight() * 72
    return fig.legend(handles=handles, ncols=(len(handles) + rows - 1) // rows,
                      loc="upper center", bbox_to_anchor=(.5, 1 - y/h), **kwargs)


def time_axis(ax, end, ticks, ylabel, xlabels=True):
    ax.set(xlim=(0, end), xticks=ticks, ylabel=ylabel)
    ax.grid(axis="y")
    if xlabels:
        ax.set_xlabel("Time (s)")
    else:
        ax.tick_params(axis="x", labelbottom=False, length=0)


def log_ticks(ax, ticks, labels):
    ax.set_yscale("log")
    ax.set_yticks(ticks, labels)
    ax.yaxis.set_minor_locator(NullLocator())


def plot_series(ax, series, handles, field, convert=None):
    # Paint the baselines first. No filtering or smoothing of the samples.
    for idx, (name, handle) in reversed(list(enumerate(handles.items()))):
        s = series[name]
        x, y = np.asarray(s["t"]), np.asarray(s[field], float)
        if convert is not None:
            y = convert(y)
        draw_line(ax, handle, x, y, 3 + len(handles) - idx)


def draw_line(ax, handle, x, y, zorder):
    line = copy(handle)
    line.set_data(x, y)
    line.set_zorder(zorder)
    ax.add_line(line)


# 1. Continuous input, one execution path, and observed task coverage.
def panel_inputs(fig):
    ax = canvas(fig)
    arrow(ax, (9, 13), (9, 112), size=6.5)
    label(ax, 19, 123, r"$\lambda_g$ (s$^{-1}$)", size=7.7)
    label(ax, 97, 123, r"$(\tilde{\phi}_g,\ \lambda_g,\ \mathbf{v}_{\mathrm{flux},g})$",
          color=UNA, size=9.2)
    # Axonometric projection, with thin front faces on the two visible edges.
    proj = np.array([[31., -8.5], [20.5, 12.]])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ proj
    for j, (x, y, tone, tick) in enumerate(((84, 26, BLUE, "0"),
                                             (92, 59, UNA, "0.25"),
                                             (100, 92, BLUE, r"$\infty$"))):
        layer = 2 + 2*j
        base = np.array([x, y])
        pts = corners + base
        ax.plot([7.1, 11.0], [y, y], color=SLATE, lw=.8)
        label(ax, 14.5, y, tick, size=7.6, ha="left")
        for k, a in enumerate((.21, .32)):
            edge = pts[k:k+2]
            ax.add_patch(Polygon(np.vstack([edge, edge[::-1] - (0, 2.35)]),
                                 fc=to_rgba(tone, a), ec="none", zorder=layer))
        sheet = Polygon(pts, ec=blend(tone, WHITE, .45), lw=.76, joinstyle="round",
                        fc=to_rgba(blend(WHITE, tone, .073), .83), zorder=layer+.1)
        ax.add_patch(sheet)
        ax.plot(*((pts[:3] + [0, .75]).T), color=WHITE, lw=.7, alpha=.88, zorder=layer+.2)
        if j < 2:
            # Analytic, vector-only density fields. The three focal areas in
            # the patrol slice scale with the 0.5 / 0.3 / 0.2 site weights.
            if j == 0:
                pools = [(-.40, -.14, .76, BLUE), (.39, .15, .68, UNA)]
            else:
                pools = [(-.40, -.34, .49, UNA), (-.04, .51, .38, BLUE),
                         (.53, -.34, .31, CORAL)]
            for u, v, radius, color in pools:
                center = base + [u, v] @ proj
                radii, rot = (38, 15), 1.0
                for r in np.linspace(1, .025, 42):
                    # Progressively darker contours, clipped to the glass.
                    patch = Ellipse(center, *(2*radius*r*np.array(radii)), angle=rot,
                                    ec="none", fc=to_rgba(color, .062*(1-r)**.8),
                                    zorder=layer+.3)
                    patch.set_clip_path(sheet)
                    ax.add_patch(patch)
                if j == 1:
                    r = .74
                    rim = Ellipse(center, *(2*radius*r*np.array(radii)), angle=rot,
                                  ec=to_rgba(color, .47), lw=.7, fill=False, zorder=layer+.4)
                    rim.set_clip_path(sheet)
                    ax.add_patch(rim)
                    ax.add_patch(Circle(center, 4.7*radius, fc=color, ec=WHITE,
                                        lw=.7, zorder=layer+.5))
            if j == 0:
                grid = np.linspace(-1., 1., 105)
                u, v = np.meshgrid(grid, grid)
                xy = np.stack((u, v), axis=-1) @ proj + base
                rho = sum(np.exp(-3.4*((u-uc)**2+(v-vc)**2)/radius**2)
                          for uc, vc, radius, _ in pools)
                ax.contour(xy[..., 0], xy[..., 1], rho, levels=[.285, .666],
                           colors=[to_rgba(BLUE, .40), to_rgba(UNA, .43)],
                           linewidths=.7, zorder=layer+.4)
        else:
            # A hollow, tilted torus with a tangent flux arrow.
            a = np.deg2rad(11)
            rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            def orbit(t, offset=0):
                return np.stack(((24+offset)*np.cos(t), (8.7+offset)*np.sin(t)),
                                axis=-1) @ rot + base + [-5.4, 2.95]
            t = np.linspace(0, 2*np.pi, 181)
            for lo, hi, c in [(-2.25, 2.25, blend(BLUE, WHITE, .61)),
                              (-1.55, 1.10, blend(UNA, BLUE, .46)),
                              (-.20, .60, blend(BLUE, WHITE, .54))]:
                band = np.vstack((orbit(t, hi), orbit(t[::-1], lo)))
                ax.add_patch(Polygon(band, fc=c, ec="none", zorder=layer+.5))
            phi = np.linspace(3.35, 5.65, 44)
            ax.plot(*orbit(phi, 3.7).T, lw=1, color=UNA, zorder=layer+.6)
            arrow(ax, orbit(5.62, 3.7), orbit(5.87, 3.7), color=UNA, size=6.2)
            label(ax, 129.3, 90.35, r"$\mathbf{v}_{\mathrm{flux}}$", color=UNA, size=7.8)


def panel_kernel(fig):
    ax = canvas(fig)
    # Equal geometry emphasizes the fixed sequence of operators.
    steps = [(114, "ZOH Memory", BLUE),
             (81, "Neumann Poisson + Damp", BLUE),
             (48, "Exact Stop-Curve SOCP", UNA)]
    for y, text, tone in steps:
        ax.add_patch(Rectangle((14, y-10), 134, 20, fc=to_rgba(tone, .043),
                               ec=blend(tone, WHITE, .61), lw=.78))
        ax.add_patch(Rectangle((14, y-10), 134, 1.45, fc=to_rgba(tone, .11), ec="none"))
        label(ax, 81, y+.1, text, color=UNA if tone == UNA else INK, size=8.15)
        arrow(ax, (81, y-12.1), (81, y-20.9), color=SLATE, lw=.85, size=6.3)
    label(ax, 81, 16.2, r"$\mathbf{a}_1,\ldots,\mathbf{a}_N\quad"
          r"(\Vert\mathbf{a}_i\Vert\leq a_{\max})$", size=8.2)


# 2. Adjacent normals and representative time-grid clearances.
def panel_geometry(fig):
    ax = canvas(fig)
    center = np.array([82., 88.])
    r = 65.
    count = 12
    # Use the reported radii (rounded independently in the manuscript).
    radii = (2.177, 1.594, 1.391)
    styles = [(UNA, "-", 1.1), (CORAL, DASH, 1.05), (SLATE, "-", .78)]
    angles = np.deg2rad(15 + 360/count*np.arange(count))
    nodes = center + r*np.column_stack([np.cos(angles), np.sin(angles)])
    ax.add_patch(Polygon(nodes, closed=True, ec=EDGE, lw=.8, fc="none", zorder=1))
    for radius, (c, style, lw) in zip(radii, styles):
        ax.add_patch(Circle(center, r*radius/radii[0], ec=c, lw=lw, ls=style, fill=False))
    ax.scatter(*nodes.T, s=13, color=WHITE, edgecolor=UNA, lw=.97, zorder=4)
    # i+1 is counterclockwise from i. n_(i,i+1) points to i.
    i, ip = nodes[2], nodes[3]
    ax.scatter(*nodes[[2, 3]].T, s=22, c=UNA, lw=0, zorder=6)
    ax.plot(*np.array([ip, i]).T, color=UNA, lw=.93)
    arrow(ax, ip+[4.7, 8.2], i+[-4.7, 8.2], color=UNA, lw=1.22, size=7.7)
    label(ax, ip[0]-4, ip[1]+8.1, r"$i+1$", size=8)
    label(ax, i[0]+3.5, i[1]+8.1, r"$i$", size=8)
    label(ax, center[0], 169.3, r"$\mathbf{n}_{i,i+1}$", color=UNA, size=8.7)
    for pt in (ip, i):
        arrow(ax, pt + .067*(center-pt), pt + .214*(center-pt), color=BLUE, lw=.94)
    label(ax, *center+[0, 9], r"$N=12$", size=8.3)
    label(ax, *center-[0, 8], r"$2a_{\max}\sin(\pi/12)$", color=UNA, size=8.1)
    anchors = [(34, 128, r"$R_{\mathrm{brake}}^{\mathrm{ring}}$"),
               (0, 88, r"$R_{\mathrm{brake}}^{\mathrm{pair}}$"),
               (-35, 48, r"$R_{\min}$")]
    for radius, (angle, y, name), (color, _, _) in zip(radii, anchors, styles):
        phi = np.deg2rad(angle)
        pt = center + (r*radius/radii[0])*np.array([np.cos(phi), np.sin(phi)])
        ax.plot([pt[0], 153.5, 161], [pt[1], y, y], color=blend(color, WHITE, .24), lw=.73)
        ax.add_patch(Circle(pt, 1.38, fc=color, ec="none", zorder=5))
        label(ax, 166, y, name + f" = {radius:.3f} m", ha="left", size=7.8)
    label(ax, 115.2, 8.1,
          r"$d_{\mathrm{safe}}=0.72$ m       $a_{\max}=4.5$ m/s²       $v_{\mathrm{rad}}=2.66$ m/s",
          size=7.5)


def panel_clearance(fig):
    d = data("swap_nocurl")
    handles = {"una_exact": key(EXACT, UNA, width=1.3),
               "una_legacy": key("Una (1-shot)", BLUE, DASH, 1.06),
               "backup_cbf": key("BackupCBF-2021", CORAL, "-", 1.1),
               "cbf2017_pd": key(r"CBF-2017 (PD, $h_3$)", SOFT, DASHDOT, 1.1)}
    ax = axes(fig, 36, 28, 201.8, 103)
    ax.set_yscale("symlog", linthresh=2.5, linscale=1.0)
    ax.set(ylim=(-1100, 2300), yticks=[-500, -50, -5, 0, 5, 50, 500])
    ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    time_axis(ax, 16, np.arange(0, 17, 2), "Pair clearance (mm)")
    ax.axhline(0, color=SLATE, lw=.78)
    # These are endpoint samples, not the continuous between-step audit bounds.
    def scale(dmin):
        return 1000*(dmin - d["d_safe"])

    plot_series(ax, d["series"], handles, "d_min", scale)
    for name, handle in handles.items():
        trace = d["series"][name]
        y = scale(np.asarray(trace["d_min"]))
        j = np.argmin(y)
        ax.plot(trace["t"][j], y[j], "o", color=handle.get_color(), ms=3.6,
                mec=WHITE, mew=.72, zorder=9)
    legend(fig, list(handles.values()), rows=2, columnspacing=3.2)


# 3. True planimetric projections: both panels have one-to-one x/y scaling.
def plan(fig, limits, ticks):
    ax = axes(fig, 29, 28, 146.5, 146.5)
    ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks,
           xlabel=r"$x$ (m)", ylabel=r"$y$ (m)", aspect="equal")
    ax.grid(alpha=.46)
    return ax


def side_key(fig, handles, spacing):
    # Keep all labels outside the actual flight envelope.
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=(185/(fig.get_figwidth()*72), .55),
               handlelength=1.45, handletextpad=.6, labelspacing=spacing, fontsize=7.25)


def ribbon(ax, path, primary):
    # Render the exported polyline in traversal order. The hue flows from
    # the start (blue) to the assigned antipode (indigo), with no smoothing.
    n = len(path)
    segments = np.stack((path[:-1], path[1:]), axis=1)
    ds = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = ((ds[:-1]+ds[1:])/(2*ds[-1]))[:, None]
    colors = blend(BLUE, UNA, u)
    if primary:
        ax.plot(*path.T, lw=1.4, color=WHITE, zorder=5)
    else:
        colors = .6*colors + .40
    stroke = LineCollection(segments, colors=colors, linewidths=(1.02 if primary else .73) + (.38 if primary else .21)*np.sin(np.pi*u[:, 0]),
                            capstyle="round", joinstyle="round", zorder=6 if primary else 3)
    ax.add_collection(stroke)
    if primary:
        # Use the observed tangent, not a heading inferred from a goal.
        j = min(n-2, np.searchsorted(ds, .79*ds[-1]))
        arrow(ax, path[j-1], path[j+1], color=UNA, lw=.95, size=6.6)


def panel_crossing(fig):
    d = data("crossing14")
    s = d["series"]
    paths = np.array(s["una_exact"]["frames_pos"])[:, :, :2]
    stopped = np.array(s["orca_2p5"]["frames_pos"])[:, :, :2]
    goals = np.array(d["goals"])[:, :2]
    ax = plan(fig, (-4.6, 4.6), [-4, -2, 0, 2, 4])
    for path in stopped.transpose(1, 0, 2):
        ax.plot(*path.T, color=CORAL, ls=DASH, lw=.87, alpha=.86, zorder=2)
    for j, path in enumerate(paths.transpose(1, 0, 2)):
        ribbon(ax, path, j in (0, 4, 9))
    # Each goal coincides with another vehicle's start in this projection.
    ax.scatter(*goals.T, s=13, edgecolors=UNA, facecolors=WHITE, lw=.95, zorder=9)
    ax.scatter(*stopped[-1].T, s=6.8, edgecolors=CORAL, facecolors=WHITE, lw=.95, zorder=8)
    side_key(fig, [key("Una\n(exact-SCP)", UNA, width=1.3),
                   key("ORCA-3D\n" + r"($\tau=2.5$ s)", CORAL, DASH, 1.0),
                   key("Goal", UNA, "none", marker="o", mfc=WHITE, ms=3.8, mew=.95),
                   key("ORCA end", CORAL, "none", marker="o", mfc=WHITE, ms=3.1, mew=.95)], 1.14)


def panel_maze(fig):
    d = data("maze3d")
    ax = plan(fig, (d["lo"][0], d["hi"][0]), [-6, -3, 0, 3, 6])
    low = []
    for box in d["obstacles"]:
        a, b = np.array(box["lo"]), np.array(box["hi"])
        sill = b[2] < d["hi"][2]
        if sill:
            low.append(b[2])
        ax.add_patch(FancyBboxPatch(a[:2], *(b-a)[:2],
                     boxstyle=f"round,pad=0,rounding_size={box['rounding']}",
                     ec=SOFT, lw=.73, ls=DASH if sill else "-",
                     fc=to_rgba(EDGE, .29 if sill else .82), zorder=1.8))
    handles = []
    for name, text, c, ls, lw, alpha, z in [
        ("una_exact", "Una", UNA, "-", .89, .53, 5),
        ("hedac", "HEDAC", BLUE, DASH, .74, .42, 4),
        ("bvc", "BVC", CORAL, "-", .78, .68, 3),
    ]:
        series = d["series"][name]
        p = np.array(series["frames_pos"])[:, :, :2]
        crossed = int(series["crossed"][-1])
        handles.append(key(f"{text}\n{crossed}/{p.shape[1]}", c, ls, max(.95, lw)))
        for path in p.transpose(1, 0, 2):
            ax.plot(*path.T, color=c, lw=lw, ls=ls, alpha=alpha, zorder=z)
        ax.scatter(*p[-1].T, s=5.5, facecolor=c, edgecolor=WHITE, lw=.7, zorder=z+4)
    # In the x-y view the passable lower sill would otherwise look like a
    # solid floor-to-ceiling wall. Retain its actual exported height.
    if low:
        handles.append(Patch(ec=SOFT, fc=to_rgba(EDGE, .29), lw=.75, ls=DASH,
                             label=f"Low sill\n{low[0]:g} m"))
    side_key(fig, handles, 1.05)


# 4. Coverage quality, visible volume, and observed patrol duty.
def panel_energy(fig):
    series = data("ergodic")["series"]
    handles = {"una_exact": key("Una", UNA, width=1.29),
               "hedac_025": key(r"HEDAC ($0.25L$)", BLUE, DASH, 1.04),
               "smc_damped": key("SMC (damped)", CORAL, "-", 1.08),
               "lloyd": key("Lloyd-CVT", SLATE, DASHDOT, .94)}
    # Synchronized strips avoid encoding unrelated units on a second y-axis.
    energy = axes(fig, 36, 72, 204.5, 75)
    visibility = axes(fig, 36, 27.5, 204.5, 33.5)
    log_ticks(energy, [1e-5, 1e-4, 1e-3], [r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$"])
    energy.set_ylim(3e-6, 1.12e-3)
    visibility.set(ylim=(0, 65), yticks=[0, 30, 60])
    ticks = [0, 4, 8, 12, 16, 20]
    time_axis(energy, 20, ticks, r"$E_{\mathrm{SMC}}$", xlabels=False)
    time_axis(visibility, 20, ticks, "Visibility (%)")
    for strip in (energy, visibility):
        strip.yaxis.set_label_coords((12.8-36)/204.5, .5)
    plot_series(energy, series, handles, "E_smc")
    plot_series(visibility, series, handles, "vis_pct")
    legend(fig, list(handles.values()), columnspacing=1.22, handlelength=1.55)


def panel_patrol(fig):
    duty = data("patrol_duty")
    ax = axes(fig, 30, 27.5, 201, 119.5)
    centers = np.arange(len(duty["target"]))
    ax.set(xlim=(-.54, 2.54), ylim=(0, .60), ylabel="Visitation share",
           yticks=np.arange(0, .61, .1))
    ax.set_xticks(centers, [f"Site {i+1}" for i in centers])
    ax.tick_params(axis="x", length=0, pad=7.2)
    ax.grid(axis="y")
    items = [("una", "Una", UNA), ("hedac", "HEDAC", BLUE),
             ("smc", "SMC", CORAL), ("lloyd", "Lloyd", SOFT)]
    handles = []
    for j, (name, display, color) in enumerate(items):
        x = centers + (j-1.5)*.178
        ax.bar(x, duty[name], width=.147, fc=blend(color, WHITE, .09),
               linewidth=0, zorder=2)
        handles.append(Patch(fc=blend(color, WHITE, .09), label=display))
    for x, target in zip(centers, duty["target"]):
        for color, width in [(WHITE, 1.4), (INK, .84)]:
            ax.plot([x-.385, x+.385], [target]*2, color=color, lw=width, zorder=4)
    handles.append(key("Target", INK, width=.96))
    legend(fig, handles, handlelength=1.25, columnspacing=1.52)


# 5. Tracking a changing reference, then the external flock's response.
def panel_choreo(fig):
    series = data("choreo")["series"]
    handles = {"una_exact": key("Una", UNA, width=1.3),
               "hedac": key("HEDAC", BLUE, DASH, 1.08),
               "lloyd_4": key(r"Lloyd ($4\omega_0^2$)", SLATE, DASHDOT, 1.04)}
    ax = axes(fig, 34, 27.5, 207, 105)
    log_ticks(ax, [.05, .1, .2, .5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.set_ylim(.04, 3.5)
    time_axis(ax, 28, np.arange(0, 29, 4), "Ring error (m)")
    # These are the metric windows in the exporter, not interpolation knots.
    # The stored zero during the uniform phase means no active torus.
    phases = [(0, 8.2, "1-ring", BLUE), (8.2, 14, "2-ring", UNA),
              (14, 21.84, "Ergodic", SLATE), (21.84, 28, "Moving", CORAL)]
    for lo, hi, name, c in phases:
        ax.axvspan(lo, hi, color=c, alpha=.055, lw=0, zorder=0)
        label(ax, (lo+hi)/2, 1.074, name, color=SLATE, size=7.2,
              transform=ax.get_xaxis_transform())
        if name == "Ergodic":
            continue
        for j, (k, handle) in enumerate(handles.items()):
            x = np.array(series[k]["t"])
            y = np.array(series[k]["ring_err"], dtype=float)
            active = (x >= lo) & ((x < hi) if hi < 28 else (x <= hi))
            y[~np.isfinite(y) | (y <= 0)] = np.nan
            draw_line(ax, handle, x[active], y[active], 5-j)
    legend(fig, list(handles.values()), columnspacing=2.05)


def panel_herding(fig):
    series = data("herding")["series"]
    handles = {}
    for k, text, c, style in [("una_exact", EXACT, UNA, "-"),
                              ("strombom", "Strömbom-2014", CORAL, DASH)]:
        final = int(series[k]["herd_cap"][-1])
        handles[k] = key(f"{text}  {final}/10", c, style, 1.25 if k=="una_exact" else 1.1)
    ax = axes(fig, 28, 27.5, 202, 117.5)
    ax.set(ylim=(.85, 6.75), yticks=np.arange(1, 7))
    time_axis(ax, 26, [0, 5, 10, 15, 20, 25], "Mean flock distance (m)")
    # Leave an opening in the reference line for its direct label.
    ax.hlines([1.7, 1.7], [0, 18.7], [10.4, 26], ls=DASH, lw=.83, color=SOFT)
    label(ax, 14.55, 1.68, "Goal radius 1.7 m", color=SLATE, size=7.15)
    plot_series(ax, series, handles, "herd_d")
    for k, line in handles.items():
        ax.plot(series[k]["t"][-1], series[k]["herd_d"][-1], "o", ms=3,
                color=line.get_color(), clip_on=False, zorder=7)
    legend(fig, list(handles.values()), columnspacing=1.9)


# 6. Communication cost in the 13-point study versus centralized timings.
def panel_admm(fig):
    trials = []
    for name in ["summary.json", "edge_dt2.json"]:
        trials.extend(json.loads((ADMM / name).read_text(encoding="utf-8")))
    styles = [("cold_std", "Cold", SLATE, DOT, "s"),
              ("warm_std", "Warm", BLUE, DASH, "o"),
              ("warm_edge", "Warm edge", UNA, "-", "o"),
              ("edge+dt2", r"Edge + $dt^2$", CORAL, "-", "D")]
    handles = {v: key(text, c, ls, 1, marker=m, ms={"edge+dt2": 2.1, "cold_std": 2.4}.get(v, 2.55),
                      mfc=c if v == "edge+dt2" else WHITE, mew=.78)
               for v, text, c, ls, m in styles}
    for j, (task, text) in enumerate([("antipodal_swap_curl", "Swap with curl"),
                                        ("crossing_14_a3.2", "14-UAV crossing")]):
        ax = axes(fig, 36 + 108*j, 28, 98, 101)
        ks = [5, 10, 20, 30, 50, 200]
        ax.set_xticks(np.arange(len(ks)), [str(k) for k in ks])
        ax.set_xticks(np.arange(len(ks)-1) + .5, minor=True)
        ax.tick_params(axis="x", which="minor", length=0)
        log_ticks(ax, [10.**e for e in range(-3, 3)],
                  [rf"$10^{{{e}}}$" for e in range(-3, 3)])
        ax.set(xlim=(-.5, 5.5), ylim=(.001, 125))
        ax.grid(axis="y")
        ax.grid(axis="x", which="minor", alpha=.43)
        label(ax, .5, 1.101, text, transform=ax.transAxes, size=7.55)
        if j:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Max stop-curve residual (mm)")
        for n, (variant, handle) in enumerate(handles.items()):
            pairs = sorted((r["K"], r["max_viol_m"]*1000) for r in trials
                           if r["variant"] == variant and r["scenario"] == task)
            if not pairs or len({k for k, _ in pairs}) != len(pairs):
                raise ValueError(f"Missing or duplicate ADMM observations for {task}/{variant}")
            k, mm = np.array(pairs, float).T
            if np.any(mm < 0) or not np.all(np.isfinite(mm)):
                raise ValueError("Invalid ADMM residual")
            # Dodge markers within each discrete K group to make nearly equal
            # values legible. Positions are categorical, not intermediate K.
            k = np.array([ks.index(value) for value in k]) + [-.334, -.111, .111, .334][n]
            # No imputation at unsampled K. Zero, if present, is shown at the
            # bottom as a downward triangle rather than treated as log(0).
            if np.any(mm == 0):
                ax.scatter(k[mm == 0], np.full(np.sum(mm == 0), .001), marker="v",
                           s=11, color=handle.get_color(), clip_on=False)
                mm[mm == 0] = np.nan
            curve = copy(handle)
            curve.set_marker("none")
            draw_line(ax, curve, k, mm, 3+n)
            marks = copy(handle)
            marks.set_linestyle("none")
            draw_line(ax, marks, k, mm, 8+n)
    fig.text(139/248.4, 7.7/169.2, r"Communication rounds $K$",
             fontsize=8, ha="center", va="center")
    legend(fig, list(handles.values()), columnspacing=1.5)


# The same row order and task abbreviations are used for the two seed panels.
TASKS = {
    "antipodal_swap_curl": "Swap",
    "antipodal_swap_nocurl": "No curl",
    "crossing_14_a3.2": "Crossing",
    "narrow_passage": "Narrow",
    "maze_3d": "Maze",
    "ergodic_search": "Ergodic",
    "persistent_patrol": "Patrol",
    "grand_choreography": "Choreo.",
    "dropout_join": "Drop/join",
    "heterogeneous_dual": "Mixed",
    "herding_3d": "Herding",
}
# Each family is represented by its best SINGLE fixed configuration on the
# task. Never mix the successful seeds of different settings, e.g. ORCA taus.
FAMILIES = [
    ("Una", (EXACT,)),
    ("HEDAC", ("HEDAC-",)),
    ("SMC\nLloyd", ("SMC-", "Lloyd-CVT")),
    ("ORCA", ("ORCA-",)),
    ("BVC\nCBF", ("BVC-", "CBF-", "HOCBF-")),
    ("Backup\nStrömbom", ("BackupCBF-", "Strombom-")),
]

# Specialty metrics highlighted in the manuscript table. A star denotes
# a gain on that metric over exact-SCP, NOT a higher overall adaptation rate.
# One mark per cell even when two specialists lead on different measures.
SPECIALTIES = {
    "antipodal_swap_curl": {"ORCA-": "gerr"},
    "narrow_passage": {"HEDAC-": "t_cross"},
    "ergodic_search": {"SMC-": "E_smc", "Lloyd-": "J_cvt"},
    "persistent_patrol": {"HEDAC-": "duty_tv", "SMC-": "duty_tv", "Lloyd-": "J_cvt"},
    "grand_choreography": {"HEDAC-": "mov_rms_m"},
    "heterogeneous_dual": {"Lloyd-": "J_cvt"},
}


def load_seeds(path):
    """Check for a complete, paired experiment before computing either figure."""
    source = path.read_text(encoding="utf-8")
    try:
        records = json.loads(source)
    except json.JSONDecodeError as e:
        if not source.rstrip().endswith("]"):
            return None  # The exporter may still be streaming the final JSON.
        raise ValueError(f"Malformed {path.name}") from e
    runs = {task: {} for task in TASKS}
    for row in records:
        if not isinstance(row["adapted"], bool):
            raise ValueError("The adapted flag must be boolean.")
        group = runs[row["task"]].setdefault(row["method"], {})
        if row["seed"] in group:
            raise ValueError(f"Duplicate seed for {row['task']}/{row['method']}")
        group[row["seed"]] = row
    reference = set(runs[next(iter(TASKS))].get(EXACT, {}))
    if len(reference) != 10:
        raise ValueError("The adaptation matrix requires ten distinct seeds.")
    for task, methods in runs.items():
        if EXACT not in methods or any(set(group) != reference for group in methods.values()):
            raise ValueError(f"Incomplete or unpaired seeds for {task}")
    return runs


def mean_stat(group, metric):
    return float(np.mean([row[metric] for row in group.values()]))


def specialist_gain(task, method, group, una):
    for prefix, metric in SPECIALTIES.get(task, {}).items():
        if not method.startswith(prefix):
            continue
        if any(r[metric] < 0 for r in group.values()):
            return False  # e.g. -1 encodes an unfinished crossing
        return mean_stat(group, metric) < mean_stat(una, metric)
    return False


def adaptation(runs):
    counts = np.full((len(TASKS), len(FAMILIES)), np.nan)
    stars = np.zeros(counts.shape, bool)
    for i, task in enumerate(TASKS):
        methods = runs[task]
        for j, (_, prefixes) in enumerate(FAMILIES):
            candidates = [(name, group) for name, group in methods.items()
                          if name.startswith(prefixes)]
            if candidates:
                counts[i, j] = max(sum(row["adapted"] for row in group.values())
                                   for _, group in candidates)
                stars[i, j] = any(specialist_gain(task, name, group, methods[EXACT])
                                  for name, group in candidates)
    return counts, stars


def panel_matrix(fig, runs):
    counts, stars = adaptation(runs)
    ax = canvas(fig)
    xs = np.array([35.25, 50.65, 78.25, 98.6, 121.2, 140.6, 173.2])
    top, step = 111.1, 8.65
    cmap = LinearSegmentedColormap.from_list("adapted", [WHITE, "#DCD8F2", UNA], N=11)
    for j, (heading, _) in enumerate(FAMILIES):
        label(ax, (xs[j]+xs[j+1])/2, 122.2, heading, size=7.02,
              color=UNA if j == 0 else INK, weight="bold" if j == 0 else "normal",
              linespacing=1.13)
    for i, short in enumerate(TASKS.values()):
        y = top - (i+.5)*step
        label(ax, xs[0]-3.25, y-.43, short, size=7.02, ha="right")
        for j, val in enumerate(counts[i]):
            if np.isnan(val):
                continue  # untested combinations are blank, not failures
            ax.add_patch(Rectangle((xs[j]+.82, y-step/2+.64),
                                   xs[j+1]-xs[j]-1.64, step-1.28, fc=cmap(int(val)),
                                   ec=EDGE if val == 0 else "none", lw=.7))
            if stars[i, j]:
                ax.scatter((xs[j]+xs[j+1])/2, y, marker="*", s=32, lw=0,
                           color=WHITE if val >= 7 else UNA, zorder=5)
            elif 0 < val < 10:
                label(ax, (xs[j]+xs[j+1])/2, y-.76, str(int(val)), size=7,
                      color=WHITE if val >= 7 else UNA)
    label(ax, 4, 7.7, "Adapted (family best)", ha="left", size=7.1)
    label(ax, 81, 7.7, "0/10", size=7.1)
    for k in range(11):
        ax.add_patch(Rectangle((91+5.45*k, 5), 5.25, 5.4, fc=cmap(k),
                               ec=EDGE if k == 0 else "none", lw=.7))
    label(ax, 163, 7.7, "10/10", size=7.1)


def panel_timing(fig, runs):
    # Match the table: mean of per-seed means and mean of per-seed p95s.
    # A pooled step percentile cannot be recovered from per-run summaries.
    mean, p95 = np.array([[mean_stat(runs[t][EXACT], field)
                           for field in ("mean_step_ms", "p95_step_ms")]
                          for t in TASKS]).T
    if not np.all(np.isfinite([mean, p95])) or np.any(mean < 0) or np.any(p95 < 0):
        raise ValueError("Invalid step timings")
    ax = axes(fig, 41.8, 27.5, 190, 119)
    y = np.arange(len(TASKS))
    ax.set(xlim=(0, max(42, 1.05*p95.max())), ylim=(len(y)-.5, -.5),
           xticks=[0, 10, 20, 30, 40], xlabel="Step runtime (ms)")
    ax.set_yticks(y, TASKS.values())
    ax.tick_params(axis="y", length=0, pad=4.2)
    ax.spines["left"].set_color(EDGE)
    ax.grid(axis="x")
    ax.hlines(y, 0, mean, colors=EDGE, lw=.78)
    ax.hlines(y, mean, p95, colors=blend(BLUE, WHITE, .37), lw=1.06)
    ax.plot(mean, y, "o", color=UNA, ms=3.55, mew=0)
    ax.plot(p95, y, "|", color=BLUE, ms=5.2, mew=1.22)
    ax.axvline(40, color=CORAL, ls=DASH, lw=1.15)
    legend(fig, [key("Mean", UNA, "none", marker="o", ms=3.55, mew=0),
                 key("p95", BLUE, "none", marker="|", ms=5.2, mew=1.22),
                 key(r"$dt=40$ ms", CORAL, DASH, 1.15)], columnspacing=2)


# Fixed trim boxes keep text at 1:1 scale, including the small overview panels.
PANELS = {
    "fig1a_inputs": (2.25, 1.85, panel_inputs),
    "fig1b_kernel": (2.25, 1.85, panel_kernel),
    "fig1c_matrix": (2.45, 1.85, panel_matrix),
    "fig2a_ring_geometry": (3.20, 2.55, panel_geometry),
    "fig2b_nocurl_clearance": (3.40, 2.25, panel_clearance),
    "fig3a_crossing14": (3.40, 2.55, panel_crossing),
    "fig3b_maze3d": (3.40, 2.55, panel_maze),
    "fig4a_ergodic_energy": (3.45, 2.35, panel_energy),
    "fig4b_patrol_duty": (3.30, 2.35, panel_patrol),
    "fig5a_choreo_error": (3.45, 2.35, panel_choreo),
    "fig5b_herding_dist": (3.30, 2.35, panel_herding),
    "fig6a_admm_sweep": (3.45, 2.35, panel_admm),
    "fig6b_step_timing": (3.30, 2.35, panel_timing),
}


def run(tool, *args, cwd):
    exe = shutil.which(tool)
    if not exe:
        raise RuntimeError(f"{tool} missing. Add TeX Live and Poppler to PATH.")
    result = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True,
                            env={**os.environ, "LC_ALL": "C"})
    if result.returncode:
        raise RuntimeError(f"{tool} failed\n{result.stdout}\n{result.stderr}")
    return result.stdout


def inspect_pdf(pdf, w, h):
    info = run("pdfinfo", pdf.name, cwd=pdf.parent)
    box = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    if (not box or not re.search(r"Pages:\s+1\b", info) or
            not np.allclose([float(x) for x in box.groups()], [w, h], rtol=0, atol=.01)):
        raise RuntimeError(f"{pdf.name}: unexpected page count or size\n{info}")
    report = run("pdffonts", pdf.name, cwd=pdf.parent)
    lines = [line for line in report.splitlines()[2:] if line.strip()]
    if not lines or any("Type 3" in s or s.split()[-5] != "yes" for s in lines):
        raise RuntimeError(f"{pdf.name}: expected embedded fonts without Type 3\n{report}")
    images = run("pdfimages", "-list", pdf.name, cwd=pdf.parent)
    if any(line.strip() for line in images.splitlines()[2:]):
        raise RuntimeError(f"{pdf.name}: unexpected bitmap\n{images}")
    return len(lines)


def export(fig, name, work):
    width, height = fig.get_size_inches()
    w, h = width*72, height*72
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Fail before trimming if a tick label, legend entry, or annotation is outside.
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bounds = text.get_window_extent(renderer)
        corners = bounds.get_points()
        if bounds.width and bounds.height and not all(fig.bbox.padded(.1).contains(*xy)
                                                     for xy in corners):
            raise RuntimeError(f"{name}: text outside page: {text.get_text()!r}")
    # Export with a 6 bp bleed. Trim it explicitly instead of changing the
    # physical scale of labels according to each plot's ink bounding box.
    raw = work / "bleed.pdf"
    trimmed = work / (name + ".pdf")
    bleed = 6/72
    bbox = Bbox.from_extents(-bleed, -bleed, width+bleed, height+bleed)
    fig.savefig(raw, format="pdf", bbox_inches=bbox, pad_inches=0,
                metadata={"CreationDate": None, "ModDate": None, "Title": name})
    run("pdfcrop", "--quiet", "--clip", "--bbox", f"6 6 {w+6:.4f} {h+6:.4f}",
        raw.name, trimmed.name, cwd=work)
    fonts = inspect_pdf(trimmed, w, h)
    print(f"{trimmed.name:30s} {width:.2f} x {height:.2f} in   {fonts} embedded font(s)")
    return trimmed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*", help="panel IDs, e.g. fig3a fig3b (default all)")
    requested = set(parser.parse_args().panels)
    unknown = requested.difference(name.split("_")[0] for name in PANELS)
    if unknown:
        parser.error("unknown panel IDs: " + ", ".join(sorted(unknown)))
    configure()
    need = {"fig1c", "fig6b"}
    seeds = None
    if (not requested or need & requested) and SEEDS.is_file():
        seeds = load_seeds(SEEDS)
    with tempfile.TemporaryDirectory(prefix="una-paper-") as folder:
        ready = []
        for name, (w, h, plot) in PANELS.items():
            panel = name.split("_")[0]
            if requested and panel not in requested:
                continue
            if panel in need and seeds is None:
                print(f"Deferred {name}.pdf: {SEEDS.name} is not ready.")
                continue
            fig = plt.figure(figsize=(w, h), dpi=288, layout=None)
            try:
                if panel in need:
                    plot(fig, seeds)
                else:
                    plot(fig)
                ready.append(export(fig, name, Path(folder)))
            finally:
                plt.close(fig)
        OUT.mkdir(parents=True, exist_ok=True)
        for pdf in ready:
            shutil.copyfile(pdf, OUT / pdf.name)


if __name__ == "__main__":
    main()
