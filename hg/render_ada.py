"""Ada-inspired light architectural 3D renderer for HolyGrail2027 (.npz -> PNG / MP4).

Pure Python (numpy, scipy, matplotlib, Pillow, ffmpeg). Designed to match the crisp
editorial drafting aesthetic: warm alabaster canvas, hairline 3D coordinate grids,
stratified translucent contour slices, delicate streamline ribbons, and minimal Swiss type.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np


# ── Ada Architectural Editorial Palette ───────────────────────────────────────
BG = "#F5F4EF"
GRID_FLOOR = "#D5DAE4"
GRID_WALL = "#E3E6EE"
GRID_FRAME = "#A8B2C5"
INK = "#1B2130"
MUTED = "#68738A"
FIELD_DEEP = "#3B58CC"
FIELD_MID = "#7690EA"
FIELD_SOFT = "#C6D3FB"
FLUX_COLOR = "#CF4E6E"
MEM_DEEP = "#1D9477"
MEM_MID = "#6DC7AF"
MEM_SOFT = "#D3EFE6"
AMBER = "#D9722A"
OBS_FILL = "#BCC6DB"
OBS_EDGE = "#5E6E91"
TRAIL_BASE = "#28334D"

# Distinct muted editorial colors for labeled multi-group tests (e.g. antipodal swap)
GROUP_PALETTE = [
    "#3B58CC", "#CF4E6E", "#1D9477", "#D9722A",
    "#6B53C8", "#2B88B8", "#B5488A", "#6A9434",
    "#C86240", "#4A667E", "#8A5BC0", "#2E9A96",
]


def _setup_font():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _lerp_color(c0: str, c1: str, t: float) -> Tuple[float, float, float]:
    a = np.array(mcolors.to_rgb(c0))
    b = np.array(mcolors.to_rgb(c1))
    return tuple((1.0 - t) * a + t * b)


def _regime_color(lam: float) -> Tuple[float, float, float]:
    # lam=0 -> emerald (search), lam=10 -> periwinkle (patrol), lam>=60 -> amber-indigo (formation)
    s = float(np.clip(lam / 60.0, 0.0, 1.0))
    if s < 0.45:
        return _lerp_color(MEM_DEEP, FIELD_DEEP, s / 0.45)
    return _lerp_color(FIELD_DEEP, AMBER, (s - 0.45) / 0.55)


def _draw_drafting_grid(ax, bounds):
    (x0, x1), (y0, y1), (z0, z1) = bounds
    # Floor base plane
    floor_poly = [[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]]
    c_floor = Poly3DCollection(floor_poly, facecolors=["#EFECE5"], edgecolors=[GRID_FRAME], linewidths=0.75, alpha=0.70)
    c_floor.set_zorder(1)
    ax.add_collection3d(c_floor)
    # Fine floor drafting grid (1 m spacing)
    lines = []
    for x in np.arange(np.ceil(x0), np.floor(x1) + 0.01, 1.0):
        lines.append([(x, y0, z0), (x, y1, z0)])
    for y in np.arange(np.ceil(y0), np.floor(y1) + 0.01, 1.0):
        lines.append([(x0, y, z0), (x1, y, z0)])
    c_grid = Line3DCollection(lines, colors=[GRID_FLOOR], linewidths=0.45, alpha=0.85)
    c_grid.set_zorder(1.2)
    ax.add_collection3d(c_grid)

    # Subtle concentric architectural reference circles on floor
    th = np.linspace(0, 2 * np.pi, 96)
    circles = []
    for R in (2.0, 4.0):
        if R < min(x1 - x0, y1 - y0) * 0.48:
            circles.append(np.stack([R * np.cos(th), R * np.sin(th), np.full_like(th, z0 + 0.005)], axis=-1))
    if circles:
        c_circ = Line3DCollection(circles, colors=[GRID_FRAME], linewidths=0.40, linestyles="--", alpha=0.45)
        c_circ.set_zorder(1.3)
        ax.add_collection3d(c_circ)

    # Faint vertical back-wall ticks (only two back planes for open architectural feel)
    back_lines = []
    for z in np.arange(z0 + 1.0, z1, 1.0):
        back_lines.append([(x0, y1, z), (x1, y1, z)])
        back_lines.append([(x0, y0, z), (x0, y1, z)])
    for x in np.arange(np.ceil(x0), np.floor(x1) + 0.01, 2.0):
        back_lines.append([(x, y1, z0), (x, y1, z1)])
    for y in np.arange(np.ceil(y0), np.floor(y1) + 0.01, 2.0):
        back_lines.append([(x0, y, z0), (x0, y, z1)])
    c_back = Line3DCollection(back_lines, colors=[GRID_WALL], linewidths=0.38, alpha=0.80)
    c_back.set_zorder(0.5)
    ax.add_collection3d(c_back)

    # Delicate corner vertical risers
    risers = [
        [(x0, y0, z0), (x0, y0, z1)],
        [(x1, y1, z0), (x1, y1, z1)],
        [(x0, y1, z0), (x0, y1, z1)],
    ]
    c_rise = Line3DCollection(risers, colors=[GRID_FRAME], linewidths=0.55, alpha=0.45)
    c_rise.set_zorder(0.6)
    ax.add_collection3d(c_rise)


def _draw_obstacles(ax, obstacles: List[dict]):
    strata_lines = []
    faces = []
    for obs in obstacles:
        if obs["type"] == "box":
            x0, y0, z0 = obs["lo"]
            x1, y1, z1 = obs["hi"]
            verts = np.array([
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ])
            quads = [
                [0, 1, 2, 3], [4, 5, 6, 7],
                [0, 1, 5, 4], [1, 2, 6, 5],
                [2, 3, 7, 6], [3, 0, 4, 7],
            ]
            for q in quads:
                faces.append(verts[q])
            # Horizontal Ada-style contour strata rings
            for z in np.arange(z0, z1 + 0.01, 0.45):
                strata_lines.append([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0, y0, z)])
            # Corner edges
            for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                strata_lines.append([(cx, cy, z0), (cx, cy, z1)])
        elif obs["type"] == "cylinder":
            cx, cy, r = obs["cx"], obs["cy"], obs["radius"]
            z0, z1 = max(obs["z_lo"], 0.0), obs["z_hi"]
            th = np.linspace(0, 2 * np.pi, 36)
            xs = cx + r * np.cos(th)
            ys = cy + r * np.sin(th)
            for i in range(len(th) - 1):
                faces.append([
                    (xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0),
                    (xs[i + 1], ys[i + 1], z1), (xs[i], ys[i], z1),
                ])
            faces.append([(xs[i], ys[i], z1) for i in range(len(th) - 1)])
            for z in np.arange(z0, z1 + 0.01, 0.45):
                strata_lines.append(np.stack([xs, ys, np.full_like(xs, z)], axis=-1))
    if faces:
        cf = Poly3DCollection(faces, facecolors=[OBS_FILL], edgecolors="none", alpha=0.30, zsort="average")
        cf.set_zorder(5)
        ax.add_collection3d(cf)
    if strata_lines:
        cl = Line3DCollection(strata_lines, colors=[OBS_EDGE], linewidths=0.48, alpha=0.52)
        cl.set_zorder(5.5)
        ax.add_collection3d(cl)


def _draw_stratified_field(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    field: np.ndarray,
    cmap_colors: Tuple[str, str],
    rim_color: str,
    alpha_scale: float = 0.22,
    rel_thresholds: Tuple[float, ...] = (0.34, 0.62, 0.84),
    stride: int = 1,
):
    """Draw Ada-inspired stratified horizontal translucent contour slices for a 3D scalar field."""
    fmax = float(np.max(field))
    fmin = float(np.min(field))
    if fmax - fmin < 1e-8:
        return
    fn = (field - fmin) / (fmax - fmin)

    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    for iz in range(0, len(zs), stride):
        sl = fn[:, :, iz]
        if float(np.max(sl)) < rel_thresholds[0]:
            continue
        zval = float(zs[iz])
        for ti, thr in enumerate(rel_thresholds):
            if float(np.max(sl)) < thr:
                continue
            col = _lerp_color(cmap_colors[0], cmap_colors[1], (ti + 1) / len(rel_thresholds))
            # Filled translucent contour band
            hi = rel_thresholds[ti + 1] if ti + 1 < len(rel_thresholds) else 1.05
            c_fill = ax.contourf(
                XX, YY, sl,
                levels=[thr, hi],
                zdir="z",
                offset=zval,
                colors=[col],
                alpha=alpha_scale * (0.65 + 0.35 * ti),
                antialiased=True,
            )
            c_fill.set_zorder(6.0)
            # Crisp hairline contour rim (Ada topographic slice signature)
            c_rim = ax.contour(
                XX, YY, sl,
                levels=[thr],
                zdir="z",
                offset=zval,
                colors=[rim_color],
                linewidths=0.55 if ti > 0 else 0.40,
                alpha=min(0.60, alpha_scale * 2.5),
            )
            c_rim.set_zorder(6.2)


def _draw_floor_memory(ax, xs: np.ndarray, ys: np.ndarray, rho_bar: np.ndarray, z_floor: float, lam: float):
    """Project average coverage/memory density onto the architectural floor as emerald contours."""
    if lam >= 35.0:
        return
    w = float(np.clip(1.0 - lam / 35.0, 0.0, 1.0))
    proj = np.mean(rho_bar, axis=2)
    pmax = float(np.max(proj))
    if pmax < 1e-8:
        return
    pn = proj / pmax
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    levels = [0.22, 0.42, 0.62, 0.80, 1.05]
    cols = [MEM_SOFT, "#9CDACB", MEM_MID, MEM_DEEP]
    cf_m = ax.contourf(XX, YY, pn, levels=levels, zdir="z", offset=z_floor + 0.02, colors=cols, alpha=0.46 * w)
    cf_m.set_zorder(2.0)
    cl_m = ax.contour(XX, YY, pn, levels=levels[:-1], zdir="z", offset=z_floor + 0.022, colors=[MEM_DEEP], linewidths=0.52, alpha=0.52 * w)
    cl_m.set_zorder(2.2)


def _sample_vec_fast(vec: np.ndarray, origin, steps, shape, pts: np.ndarray) -> np.ndarray:
    u = np.clip((pts - origin) / steps, 0.0, shape - 1.0 - 1e-6)
    i0 = np.floor(u).astype(np.int32)
    f = u - i0
    out = np.zeros_like(pts)
    for ox in (0, 1):
        wx = f[:, 0] if ox else (1.0 - f[:, 0])
        ix = np.clip(i0[:, 0] + ox, 0, shape[0] - 1)
        for oy in (0, 1):
            wy = f[:, 1] if oy else (1.0 - f[:, 1])
            iy = np.clip(i0[:, 1] + oy, 0, shape[1] - 1)
            for oz in (0, 1):
                wz = f[:, 2] if oz else (1.0 - f[:, 2])
                iz = np.clip(i0[:, 2] + oz, 0, shape[2] - 1)
                w = wx * wy * wz
                out += w[:, None] * vec[ix, iy, iz]
    return out


def _draw_streamlines(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    vec_field: np.ndarray,
    seed_pts: np.ndarray,
    color: str,
    n_steps: int = 18,
    step_len: float = 0.16,
    lw: float = 0.72,
    alpha: float = 0.36,
    normalize_dir: bool = True,
):
    if seed_pts.shape[0] == 0:
        return
    if float(np.max(np.abs(vec_field))) < 1e-5:
        return
    origin = np.array([xs[0], ys[0], zs[0]], dtype=np.float64)
    steps = np.array([xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]], dtype=np.float64)
    shape = np.array([len(xs), len(ys), len(zs)], dtype=np.int32)
    lo = np.array([xs[0], ys[0], zs[0]])
    hi = np.array([xs[-1], ys[-1], zs[-1]])

    trajs = np.zeros((n_steps + 1, seed_pts.shape[0], 3), dtype=np.float64)
    trajs[0] = seed_pts
    cur = seed_pts.copy()
    alive = np.ones(seed_pts.shape[0], dtype=bool)
    for k in range(n_steps):
        v = _sample_vec_fast(vec_field, origin, steps, shape, cur)
        mag = np.linalg.norm(v, axis=-1, keepdims=True)
        alive &= mag[:, 0] > 0.08 * float(np.max(np.linalg.norm(vec_field, axis=-1)))
        if not np.any(alive):
            trajs[k + 1 :] = cur
            break
        if normalize_dir:
            dv = v / np.maximum(mag, 1e-8) * step_len
        else:
            dv = v * step_len
        cur_next = cur.copy()
        cur_next[alive] = cur[alive] + dv[alive]
        in_box = np.all((cur_next >= lo) & (cur_next <= hi), axis=-1)
        alive &= in_box
        cur[alive] = cur_next[alive]
        trajs[k + 1] = cur

    segs = []
    cols = []
    rgb = mcolors.to_rgb(color)
    for s in range(n_steps):
        for j in range(seed_pts.shape[0]):
            p0, p1 = trajs[s, j], trajs[s + 1, j]
            if np.sum((p1 - p0) ** 2) > 1e-6:
                segs.append([p0, p1])
                fade = alpha * (0.25 + 0.75 * (1.0 - s / n_steps))
                cols.append((*rgb, fade))
    if segs:
        lc = Line3DCollection(segs, colors=cols, linewidths=lw)
        lc.set_zorder(8.0)
        ax.add_collection3d(lc)


def _draw_quadrotors(ax, pos: np.ndarray, active: np.ndarray, trails: np.ndarray, gids: np.ndarray, n_groups: int, lam: float, z_floor: float):
    act_idx = np.flatnonzero(active)
    if act_idx.size == 0:
        return

    # 1. Trajectory ribbons (alpha-tapered)
    trail_segs = []
    trail_cols = []
    L = trails.shape[0]
    for idx in act_idx:
        tr = trails[:, idx, :]
        valid = np.all(np.isfinite(tr), axis=-1)
        base_col = GROUP_PALETTE[int(gids[idx]) % len(GROUP_PALETTE)] if n_groups > 1 else _regime_color(lam)
        rgb = mcolors.to_rgb(base_col)
        for s in range(L - 1):
            if valid[s] and valid[s + 1]:
                trail_segs.append([tr[s], tr[s + 1]])
                frac = (s + 1) / L
                trail_cols.append((*rgb, 0.08 + 0.46 * (frac ** 1.7)))
    if trail_segs:
        c_tr = Line3DCollection(trail_segs, colors=trail_cols, linewidths=1.25)
        c_tr.set_zorder(12.0)
        ax.add_collection3d(c_tr)

    # 2. Floor shadows + delicate vertical drop-lines
    p_act = pos[act_idx]
    drops = [[(p[0], p[1], z_floor + 0.01), (p[0], p[1], p[2])] for p in p_act]
    c_dr = Line3DCollection(drops, colors=["#8D98AD"], linewidths=0.42, linestyles=":", alpha=0.45)
    c_dr.set_zorder(3.0)
    ax.add_collection3d(c_dr)
    sc_sh = ax.scatter(p_act[:, 0], p_act[:, 1], np.full(p_act.shape[0], z_floor + 0.015), s=22, c="#7B859A", alpha=0.28, depthshade=False, edgecolors="none")
    sc_sh.set_zorder(3.1)

    # 3. Crisp 4-arm geometric quadrotor glyphs + glowing core dot
    arm = 0.24
    arms = []
    for p in p_act:
        arms.append([(p[0] - arm, p[1] - arm, p[2]), (p[0] + arm, p[1] + arm, p[2])])
        arms.append([(p[0] - arm, p[1] + arm, p[2]), (p[0] + arm, p[1] - arm, p[2])])
    c_arm = Line3DCollection(arms, colors=[INK], linewidths=1.35, alpha=0.95)
    c_arm.set_zorder(19.0)
    ax.add_collection3d(c_arm)

    core_cols = [
        GROUP_PALETTE[int(gids[idx]) % len(GROUP_PALETTE)] if n_groups > 1 else _regime_color(lam)
        for idx in act_idx
    ]
    sc_uav = ax.scatter(p_act[:, 0], p_act[:, 1], p_act[:, 2], s=42, c=core_cols, edgecolors=INK, linewidths=0.65, depthshade=False, alpha=1.0)
    sc_uav.set_zorder(20.0)


def _draw_target(ax, target_pt: np.ndarray, z_floor: float):
    if target_pt is None or not np.all(np.isfinite(target_pt)):
        return
    tx, ty, tz = float(target_pt[0]), float(target_pt[1]), float(target_pt[2])
    l1 = ax.plot([tx, tx], [ty, ty], [z_floor + 0.01, tz], color=AMBER, lw=0.8, ls="--", alpha=0.65)[0]
    l1.set_zorder(17.0)
    th = np.linspace(0, 2 * np.pi, 48)
    l2 = ax.plot(tx + 0.48 * np.cos(th), ty + 0.48 * np.sin(th), np.full_like(th, z_floor + 0.02), color=AMBER, lw=1.0, alpha=0.55)[0]
    l2.set_zorder(3.5)
    st = ax.scatter([tx], [ty], [tz], s=110, c=AMBER, marker="D", edgecolors=INK, linewidths=0.75, depthshade=False, alpha=1.0)
    st.set_zorder(21.0)


def _pick_snap_idx(snap_indices: np.ndarray, k: int) -> int:
    return int(np.argmin(np.abs(snap_indices - k)))


def _active_act_label(act_labels: List, t: float) -> str:
    for t0, t1, txt in act_labels:
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            return txt
    return ""


def _render_scene_into_ax(ax, data, k: int, elev: float, azim: float, trail_len: int = 38, show_phi: bool = True):
    bounds = data["bounds"]
    (x0, x1), (y0, y1), (z0, z1) = bounds
    nx, ny, nz = data["shape"]
    xs = np.linspace(x0 + 0.5 * (x1 - x0) / nx, x1 - 0.5 * (x1 - x0) / nx, nx)
    ys = np.linspace(y0 + 0.5 * (y1 - y0) / ny, y1 - 0.5 * (y1 - y0) / ny, ny)
    zs = np.linspace(z0 + 0.5 * (z1 - z0) / nz, z1 - 0.5 * (z1 - z0) / nz, nz)
    obstacles = json.loads(str(data["obstacles_json"]))

    snap_indices = data["snap_indices"]
    si = _pick_snap_idx(snap_indices, k)
    phi = data["phi_snaps"][si]
    rho_bar = data["rho_bar_snaps"][si]
    grad_psi = data["grad_psi_snaps"][si]
    flux = data["flux_snaps"][si]
    lam = float(data["lam"][k])

    ax.set_facecolor(BG)
    ax.set_axis_off()
    ax.computed_zorder = False
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, (z1 - z0) * 1.15))
    ax.view_init(elev=elev, azim=azim)
    ax.dist = 8.4 if hasattr(ax, "dist") else None

    _draw_drafting_grid(ax, bounds)
    _draw_floor_memory(ax, xs, ys, rho_bar, z0, lam)

    if show_phi:
        if lam < 5.0:
            # Search mode: gentle emerald-blue atmospheric slices for deficit/target
            _draw_stratified_field(ax, xs, ys, zs, phi, (MEM_SOFT, FIELD_MID), FIELD_DEEP, alpha_scale=0.10, rel_thresholds=(0.35, 0.65, 0.88), stride=2)
        else:
            _draw_stratified_field(ax, xs, ys, zs, phi, (FIELD_SOFT, FIELD_MID), FIELD_DEEP, alpha_scale=0.14, rel_thresholds=(0.32, 0.60, 0.84), stride=1)

    _draw_obstacles(ax, obstacles)

    # Seed streamlines cleanly inside active regions of flux & gradient
    flux_mag = np.linalg.norm(flux, axis=-1)
    if float(np.max(flux_mag)) > 0.15:
        pts_grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
        cand = pts_grid[flux_mag > 0.55 * float(np.max(flux_mag))]
        if cand.shape[0] > 0:
            step = max(1, cand.shape[0] // 42)
            _draw_streamlines(ax, xs, ys, zs, flux, cand[::step][:42], FLUX_COLOR, n_steps=16, step_len=0.22, lw=0.90, alpha=0.45)

    # Subtle potential gradient streamlines for obstacle / portal guidance
    grad_mag = np.linalg.norm(grad_psi, axis=-1)
    if float(np.max(grad_mag)) > 1e-4:
        pts_grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
        # Seed sparsely on a regular lattice in high-gradient free space
        sub = (slice(1, nx, 5), slice(1, ny, 5), slice(1, nz, 4))
        sp_pts = pts_grid[sub].reshape(-1, 3)
        sp_mag = grad_mag[sub].reshape(-1)
        keep = sp_mag > 0.35 * float(np.max(grad_mag))
        if np.any(keep):
            _draw_streamlines(ax, xs, ys, zs, grad_psi, sp_pts[keep][:40], FIELD_DEEP, n_steps=12, step_len=0.22, lw=0.55, alpha=0.24)

    # Dynamic target if present (and optional sheep flock for herding_3d)
    tgt = data["target_pos"][k]
    _draw_target(ax, tgt, z0)
    if "sheep_pos" in data.files:
        sp = data["sheep_pos"][k]
        valid_s = np.all(np.isfinite(sp), axis=-1)
        if np.any(valid_s):
            spv = sp[valid_s]
            sc_sheep = ax.scatter(spv[:, 0], spv[:, 1], spv[:, 2], s=32, c="#FFFFFF", edgecolors=INK, linewidths=0.85, depthshade=False, alpha=0.98)
            sc_sheep.set_zorder(18.5)
            # Floor shadows for sheep
            ax.scatter(spv[:, 0], spv[:, 1], np.full(spv.shape[0], z0 + 0.015), s=10, c="#9AA3B5", alpha=0.22, depthshade=False, edgecolors="none").set_zorder(2.9)
        if "herding_goal_radius" in data.files and np.all(np.isfinite(tgt)):
            rad_g = float(data["herding_goal_radius"])
            th = np.linspace(0, 2 * np.pi, 48)
            l_gf = ax.plot(tgt[0] + rad_g * np.cos(th), tgt[1] + rad_g * np.sin(th), np.full_like(th, z0 + 0.03), color=AMBER, lw=1.2, alpha=0.75)[0]
            l_gf.set_zorder(3.6)
            lg = ax.plot(tgt[0] + rad_g * np.cos(th), tgt[1] + rad_g * np.sin(th), np.full_like(th, tgt[2]), color=AMBER, lw=0.9, ls="--", alpha=0.55)[0]
            lg.set_zorder(16.0)
    if "patrol_sites_json" in data.files:
        sites = json.loads(str(data["patrol_sites_json"]))
        for (cx, cy, cz), srad, sw in sites:
            ax.scatter([cx], [cy], [cz], s=140 * sw + 30, c=AMBER, marker="o", alpha=0.28, edgecolors=AMBER, linewidths=0.9, depthshade=False).set_zorder(15.0)
            ax.plot([cx, cx], [cy, cy], [z0 + 0.01, cz], color=AMBER, lw=0.55, ls=":", alpha=0.45)[0].set_zorder(3.2)

    # Drones & trajectory ribbons
    k0 = max(0, k - trail_len)
    summary = json.loads(str(data["summary_json"]))
    n_groups = int(summary.get("n_groups", int(np.max(data["group_ids"])) + 1))
    _draw_quadrotors(
        ax,
        data["positions"][k],
        data["active"][k],
        data["positions"][k0 : k + 1],
        data["group_ids"],
        n_groups,
        lam,
        z0,
    )


def _draw_hud(fig, data, k: int, act_labels: List):
    t = float(data["t"][k])
    T = float(data["t"][-1])
    lam = float(data["lam"][k])
    E = float(data["energy"][k])
    dmin = float(data["min_pair"][k])
    n_act = int(np.sum(data["active"][k]))
    title = str(data["title"])
    subtitle = str(data["subtitle"])
    act_txt = _active_act_label(act_labels, t)

    # Top-left editorial header
    fig.text(0.045, 0.935, title, fontsize=18, fontweight="bold", color=INK, va="top")
    fig.text(0.045, 0.893, act_txt if act_txt else subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.text(0.045, 0.868, f"HolyGrail2027  ·  Screened-Poisson + Pure 3D CBF-QP", fontsize=8.0, color="#8D97AA", va="top")

    # Top-right minimal hairline telemetry
    fig.lines.append(plt.Line2D([0.72, 0.955], [0.895, 0.895], color=GRID_FRAME, lw=0.7, transform=fig.transFigure))
    stats = f"t = {t:5.2f} s     N = {n_act:2d}     E = {E:6.3f}     d_min = {dmin:4.2f} m"
    fig.text(0.955, 0.918, stats, fontsize=9.2, color=INK, ha="right", va="bottom", family="monospace")
    fig.text(0.955, 0.880, f"progress {100.0 * t / max(T, 1e-6):5.1f}%   ·   d_safe = {float(data['d_safe']):.2f} m", fontsize=8.0, color=MUTED, ha="right", va="top")

    # Bottom-left sleek lambda regime indicator
    ax_bar = fig.add_axes([0.045, 0.055, 0.25, 0.025], facecolor="none")
    ax_bar.set_xlim(-0.04, 1.04)
    ax_bar.set_ylim(-0.1, 1.05)
    ax_bar.axis("off")
    ax_bar.plot([0.0, 1.0], [0.42, 0.42], color=GRID_FRAME, lw=2.2, solid_capstyle="round")
    pos_lam = float(np.clip(np.log1p(lam) / np.log1p(80.0), 0.0, 1.0))
    col_lam = _regime_color(lam)
    ax_bar.plot([0.0, pos_lam], [0.42, 0.42], color=col_lam, lw=2.5, solid_capstyle="round")
    ax_bar.scatter([pos_lam], [0.42], s=55, color=col_lam, edgecolors=INK, linewidths=0.7, zorder=5)
    ax_bar.text(0.0, 0.82, r"SEARCH  $\lambda=0$", fontsize=7.2, color=MUTED, ha="left", va="bottom")
    ax_bar.text(1.0, 0.82, r"FORMATION  $\lambda\to\infty$", fontsize=7.2, color=MUTED, ha="right", va="bottom")
    ax_bar.text(0.5, -0.05, rf"$\lambda = {lam:.1f}$", fontsize=7.8, color=INK, ha="center", va="top")

    # Bottom-right micro legend (pure mathtext symbols -> zero missing glyphs)
    swatches = [
        (FIELD_MID, r"target density $\tilde{\phi}$", "s", 0.000),
        (FLUX_COLOR, r"flux $v_{\mathrm{flux}}$", "-", 0.112),
        (MEM_DEEP, r"memory $\bar{\rho}_\lambda$", "s", 0.200),
        (INK, "UAV / trail", "o", 0.292),
    ]
    x0 = 0.585
    for c, label, kind, dx in swatches:
        xx = x0 + dx
        if kind == "-":
            fig.lines.append(plt.Line2D([xx, xx + 0.014], [0.068, 0.068], color=c, lw=2.0, transform=fig.transFigure))
        elif kind == "s":
            fig.patches.append(Rectangle((xx, 0.062), 0.011, 0.012, facecolor=c, edgecolor="none", alpha=0.75, transform=fig.transFigure))
        else:
            fig.patches.append(Circle((xx + 0.005, 0.068), 0.005, facecolor=AMBER, edgecolor=c, lw=0.9, transform=fig.transFigure))
        fig.text(xx + 0.018, 0.068, label, fontsize=7.8, color=MUTED, va="center", ha="left")


def render_hero(npz_path: Path, out_png: Path, frac: float = 0.65) -> None:
    _setup_font()
    data = np.load(npz_path, allow_pickle=False)
    n_frames = data["t"].shape[0]
    k = int(np.clip(round(frac * (n_frames - 1)), 0, n_frames - 1))
    elev, azim = float(data["camera"][0]), float(data["camera"][1])
    act_labels = json.loads(str(data["act_labels_json"]))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=BG)
    ax = fig.add_axes([0.0, 0.02, 1.0, 0.96], projection="3d")
    _render_scene_into_ax(ax, data, k, elev=elev, azim=azim, trail_len=45)
    _draw_hud(fig, data, k, act_labels)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG, dpi=150)
    plt.close(fig)


def render_sheet(npz_path: Path, out_png: Path, fracs: Tuple[float, ...] = (0.18, 0.42, 0.68, 0.96), minimal: bool = True) -> None:
    """Render a clean, low-text 2x2 diagnostic sheet (final videos will be Blender)."""
    _setup_font()
    data = np.load(npz_path, allow_pickle=False)
    n_frames = data["t"].shape[0]
    elev, azim = float(data["camera"][0]), float(data["camera"][1])
    title = str(data["title"])
    summary = json.loads(str(data["summary_json"]))

    fig = plt.figure(figsize=(13.6, 8.2), dpi=130, facecolor=BG)
    fig.text(0.032, 0.968, title, fontsize=15, fontweight="bold", color=INK, va="top")
    infeas = summary.get("qp_infeas_events", summary.get("qp_fallbacks", 0))
    status_str = f"d_min {summary['min_pair_dist_m']:.2f}/{summary['d_safe_m']:.2f} m   obs {summary['min_obs_clear_m']:.2f} m   infeas {infeas}"
    if summary.get("crossed"):
        status_str += f"   crossed {summary['crossed']}"
    if summary.get("herding"):
        h = summary["herding"]
        status_str += f"   captured {h['captured']} ({h['mean_dist_init']}->{h['mean_dist_final']} m)"
    if summary.get("patrol_duty"):
        status_str += f"   duty {summary['patrol_duty']}"
    fig.text(0.968, 0.964, status_str, fontsize=8.4, color=MUTED, ha="right", va="top", family="monospace")
    fig.lines.append(plt.Line2D([0.032, 0.968], [0.924, 0.924], color=GRID_FRAME, lw=0.65, transform=fig.transFigure))

    positions = [
        [0.015, 0.465, 0.475, 0.445],
        [0.510, 0.465, 0.475, 0.445],
        [0.015, 0.015, 0.475, 0.445],
        [0.510, 0.015, 0.475, 0.445],
    ]
    for i, (rect, fr) in enumerate(zip(positions, fracs)):
        k = int(np.clip(round(fr * (n_frames - 1)), 0, n_frames - 1))
        ax = fig.add_axes(rect, projection="3d")
        _render_scene_into_ax(ax, data, k, elev=elev, azim=azim + 8.0 * (i - 1.5), trail_len=40)
        t = float(data["t"][k])
        E = float(data["energy"][k])
        fig.text(rect[0] + 0.022, rect[1] + rect[3] - 0.022, f"t = {t:5.1f} s    E = {E:.4f}", fontsize=8.2, color=MUTED, va="top", family="monospace")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG, dpi=130)
    plt.close(fig)


def render_mp4(npz_path: Path, out_mp4: Path, fps: int = 20, frame_stride: int = 2, orbit_deg: float = 28.0) -> None:
    """Render a smooth Ada-style MP4 preview using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")
    _setup_font()
    data = np.load(npz_path, allow_pickle=False)
    n_frames = data["t"].shape[0]
    elev0, azim0 = float(data["camera"][0]), float(data["camera"][1])
    act_labels = json.loads(str(data["act_labels_json"]))

    frame_ks = list(range(0, n_frames, frame_stride))
    if frame_ks[-1] != n_frames - 1:
        frame_ks.append(n_frames - 1)

    with tempfile.TemporaryDirectory(prefix="hg_frames_") as tmp:
        tmp_dir = Path(tmp)
        for fi, k in enumerate(frame_ks):
            frac = fi / max(len(frame_ks) - 1, 1)
            azim = azim0 + orbit_deg * (frac - 0.5)
            elev = elev0 + 3.0 * np.sin(np.pi * frac)
            fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
            ax = fig.add_axes([0.0, 0.02, 1.0, 0.96], projection="3d")
            _render_scene_into_ax(ax, data, k, elev=elev, azim=azim, trail_len=42)
            _draw_hud(fig, data, k, act_labels)
            fig.savefig(tmp_dir / f"frame_{fi:04d}.png", facecolor=BG, dpi=100)
            plt.close(fig)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
