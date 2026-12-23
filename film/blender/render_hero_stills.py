"""Render 3 refined 1920x1080 Cycles Metal GPU look-dev hero stills for Limes.

Driven 100% by real C++20 trajectories & streamlines in film/data/*.json:
  1. hero_03_portal.png    — Shot 03: Frosted Acrylic Slit Wall (narrow_passage)
  2. hero_05_crossing.png  — Shot 05: Obsidian Optical Crossing (crossing_14_a3.2)
  3. hero_09_choreo.png    — Shot 09: Alabaster 4-Act Choreography Act II Split (grand_choreography)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "film" / "blender"))
import scene_core as sc

DATA_DIR = ROOT / "film" / "data"
OUT_DIR = ROOT / "outputs" / "film_lookdev"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def render_hero_03_portal(samples: int = 64) -> None:
    data = json.loads((DATA_DIR / "narrow_passage.json").read_text())
    scene = sc.reset_scene()
    sc.configure_cycles_metal(scene, 1920, 1080, samples=samples, exposure=0.28)
    sc.build_alabaster_studio(scene, floor_z=0.0, grid_extent=8.5, grid_step=1.0, show_grid=True)

    wall_colors = [
        ("Lilac", sc.PALETTE["lilac"]),
        ("Coral", sc.PALETTE["coral"]),
        ("Teal", sc.PALETTE["teal"]),
    ]
    for oi, obs in enumerate(data["obstacles"]):
        cname, crgb = wall_colors[oi % len(wall_colors)]
        mat = sc.make_frosted_acrylic_mat(f"WallGlass_{cname}", crgb, roughness=0.14, edge_glow=0.05)
        sc.create_rounded_box(f"PortalBlock_{oi}", obs["lo"], obs["hi"], obs.get("rounding", 0.12), mat)

    times = data["times"]
    pos_all = data["pos"]
    vel_all = data["vel"]
    # Pick mid-crossing moment with drones clearly straddling BOTH sides of the slit!
    best_f = min(range(len(times)), key=lambda idx: abs(times[idx] - 4.4))

    # Curated subset of real Poisson+flux streamlines that flow gracefully through the slit
    snap = data["streamlines"][1] if len(data["streamlines"]) > 1 else data["streamlines"][0]
    stream_mats = [
        sc.make_glass_ribbon_mat("StreamIndigo", sc.PALETTE["indigo"], transmission=0.78, roughness=0.06, emission_strength=0.22),
        sc.make_glass_ribbon_mat("StreamTeal", sc.PALETTE["teal"], transmission=0.80, roughness=0.06, emission_strength=0.20),
    ]
    kept = 0
    for li, line in enumerate(snap["lines"]):
        passes_gap = any(-0.6 <= p[0] <= 0.6 and abs(p[1]) < 1.25 for p in line)
        if not passes_gap:
            continue
        if kept >= 18:
            break
        mat = stream_mats[0 if kept % 3 != 0 else 1]
        sc.create_curve_tube(f"Flow_{li}", line, 0.024, mat, taper_ends=True, end_scale=0.14)
        kept += 1

    # Crisp glass trajectories for all 14 real drones
    tail_start = max(0, best_f - 48)
    tail_mat_a = sc.make_glass_ribbon_mat("TailCoral", sc.PALETTE["coral"], transmission=0.66, roughness=0.05, emission_strength=0.28)
    tail_mat_b = sc.make_glass_ribbon_mat("TailIndigo", sc.PALETTE["indigo"], transmission=0.66, roughness=0.05, emission_strength=0.26)
    for i in range(data["N"]):
        pts = [pos_all[f][i] for f in range(tail_start, best_f + 1)]
        sc.create_curve_tube(f"Tail_{i}", pts, 0.026, tail_mat_a if i % 2 == 0 else tail_mat_b, taper_ends=True, end_scale=0.14)
        accent = ("coral", sc.PALETTE["coral"]) if i % 2 == 0 else ("indigo", sc.PALETTE["indigo"])
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[best_f][i], vel_all[best_f][i], accent[0], accent[1], scale=0.88)

    # Wide architectural 3/4 view overlooking the entry side, slit, and re-forming ring beyond
    sc.aim_camera(eye=(-8.8, -11.6, 8.2), target=(0.35, 0.1, 2.25), lens_mm=34.0, fstop=7.1, use_dof=True)
    out = str(OUT_DIR / "hero_03_portal.png")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f"[RENDERED] {out} (frame t={times[best_f]:.2f}s, {kept} streamlines)")


def render_hero_05_crossing(samples: int = 72) -> None:
    data = json.loads((DATA_DIR / "crossing_14.json").read_text())
    scene = sc.reset_scene()
    sc.configure_cycles_metal(scene, 1920, 1080, samples=samples, exposure=0.45)
    # Raise reflective slate floor slightly closer so glass knot reflects cleanly beneath!
    sc.build_obsidian_studio(scene, floor_z=0.55)

    pos_all = data["pos"]
    vel_all = data["vel"]
    times = data["times"]
    # Right near peak braid so ALL 14 drones & halos sit comfortably inside the frame!
    k_hero = min(len(times) - 1, data["closest_rec_idx"] + 26)
    t0_idx = max(0, k_hero - 96)

    swatches = [
        ("indigo", sc.PALETTE["indigo"]),
        ("teal", sc.PALETTE["teal"]),
        ("coral", sc.PALETTE["coral"]),
        ("lilac", sc.PALETTE["lilac"]),
        ("gold", sc.PALETTE["gold"]),
    ]
    # True 3D Fresnel-rimmed crystal glass tubes (rich jewel glow + crisp specular edges!)
    ribbon_mats = [
        sc.make_glass_ribbon_mat(f"ObsRib_{n}", rgb, transmission=0.80, roughness=0.04, emission_strength=1.05, dark_stage=True)
        for n, rgb in swatches
    ]
    halo_mat = sc.make_emissive_hairline_mat("StoppingHalo", sc.PALETTE["teal"], strength=1.7)

    a_max = float(data["a_max"])
    for i in range(data["N"]):
        sname, srgb = swatches[i % len(swatches)]
        pts = [pos_all[f][i] for f in range(t0_idx, k_hero + 1, 2)]
        sc.create_curve_tube(f"Braid_{i}", pts, 0.040, ribbon_mats[i % len(swatches)], taper_ends=True, end_scale=0.14, bevel_res=6)
        p_now = pos_all[k_hero][i]
        v_now = vel_all[k_hero][i]
        sc.create_limes_quadrotor(f"UAV_{i}", p_now, v_now, sname, srgb, scale=0.82)
        spd2 = v_now[0] ** 2 + v_now[1] ** 2 + v_now[2] ** 2
        r_stop = 0.25 + min(0.24, 0.42 * spd2 / (2.0 * a_max))
        sc.create_stopping_halo(f"Halo_{i}", p_now, r_stop, halo_mat, minor_radius=0.008)

    sc.aim_camera(eye=(0.0, -11.8, 6.9), target=(0.0, 0.0, 3.05), lens_mm=38.0, fstop=5.6, use_dof=True)
    out = str(OUT_DIR / "hero_05_crossing.png")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f"[RENDERED] {out} (frame k={k_hero}, t={times[k_hero]:.2f}s, d_min={data['min_pair_global']:.4f}m)")


def render_hero_09_choreo(samples: int = 64) -> None:
    data = json.loads((DATA_DIR / "grand_choreography.json").read_text())
    scene = sc.reset_scene()
    sc.configure_cycles_metal(scene, 1920, 1080, samples=samples, exposure=0.25)
    sc.build_alabaster_studio(scene, floor_z=0.0, grid_extent=9.0, grid_step=1.0, show_grid=True)

    times = data["times"]
    pos_all = data["pos"]
    vel_all = data["vel"]
    # t = 12.6 s: all 18 drones have cleanly settled into the twin counter-rotating split!
    k_hero = min(range(len(times)), key=lambda idx: abs(times[idx] - 12.6))
    t0_idx = max(0, k_hero - 60)

    snap = min(data["streamlines"], key=lambda s: abs(s["t"] - 10.8))
    stream_indigo = sc.make_glass_ribbon_mat("ChStreamI", sc.PALETTE["indigo"], transmission=0.84, roughness=0.06, emission_strength=0.18)
    stream_teal = sc.make_glass_ribbon_mat("ChStreamT", sc.PALETTE["teal"], transmission=0.84, roughness=0.06, emission_strength=0.18)
    # Keep only every 3rd streamline so the halos stay airy, minimal, and sculptural
    n_kept = 0
    for li, line in enumerate(snap["lines"]):
        if li % 3 != 0:
            continue
        mean_x = sum(p[0] for p in line) / len(line)
        sc.create_curve_tube(
            f"ChFlow_{li}", line, 0.015, stream_indigo if mean_x < 0 else stream_teal, taper_ends=True, end_scale=0.15
        )
        n_kept += 1

    mat_left = sc.make_glass_ribbon_mat("ChLeft", sc.PALETTE["indigo"], transmission=0.68, roughness=0.04, emission_strength=0.30)
    mat_right = sc.make_glass_ribbon_mat("ChRight", sc.PALETTE["teal"], transmission=0.68, roughness=0.04, emission_strength=0.30)
    mat_link = sc.make_glass_ribbon_mat("ChLilac", sc.PALETTE["lilac"], transmission=0.68, roughness=0.04, emission_strength=0.28)

    for side_name, cx, cy, cz, tilt_deg, rgb in (
        ("RingGuideL", -2.95, -0.5, 3.3, 32.0, sc.PALETTE["indigo"]),
        ("RingGuideR", 2.95, 0.5, 3.1, -32.0, sc.PALETTE["teal"]),
    ):
        rmat = sc.make_frosted_acrylic_mat(f"{side_name}Mat", rgb, roughness=0.16, edge_glow=0.06)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=1.95, minor_radius=0.022, major_segments=96, minor_segments=14, location=(cx, cy, cz)
        )
        tor = bpy.context.active_object
        tor.name = side_name
        tor.rotation_euler = (0.0, tilt_deg * 3.14159265 / 180.0, 0.0)
        bpy.ops.object.shade_smooth()
        tor.data.materials.append(rmat)

    for i in range(data["N"]):
        p_now = pos_all[k_hero][i]
        is_left = p_now[0] < 0.0
        pts = [pos_all[f][i] for f in range(t0_idx, k_hero + 1)]
        rm = mat_left if is_left else (mat_right if i % 3 != 0 else mat_link)
        sc.create_curve_tube(f"ChTrail_{i}", pts, 0.028, rm, taper_ends=True, end_scale=0.14)
        accent = ("indigo", sc.PALETTE["indigo"]) if is_left else ("teal", sc.PALETTE["teal"])
        sc.create_limes_quadrotor(f"UAV_{i}", p_now, vel_all[k_hero][i], accent[0], accent[1], scale=0.84)

    # Pull back generously for clean Swiss negative space around both halos!
    sc.aim_camera(eye=(0.0, -14.8, 7.6), target=(0.0, 0.0, 3.2), lens_mm=36.0, fstop=7.1, use_dof=True)
    out = str(OUT_DIR / "hero_09_choreo.png")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f"[RENDERED] {out} (frame t={times[k_hero]:.2f}s, {n_kept} streamlines)")


def main() -> None:
    which = os.environ.get("LIMES_STILL", "all")
    samples = int(os.environ.get("LIMES_SAMPLES", "64"))
    if which in ("all", "03"):
        render_hero_03_portal(samples=samples)
    if which in ("all", "05"):
        render_hero_05_crossing(samples=max(samples, 72))
    if which in ("all", "09"):
        render_hero_09_choreo(samples=samples)


if __name__ == "__main__":
    main()
