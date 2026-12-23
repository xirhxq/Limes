"""Full 10-shot animated Blender 4.0 renderer for Limes (1920x1080 @ 24 fps, 75.0 s).

Uses fast, crisp BLENDER_EEVEE with GTAO + SSR + Refraction + AgX for fluid animation
(and optional Cycles Metal GPU on hero shot 05 if LIMES_USE_CYCLES_05=1).
Streams each shot directly to H.264 MP4 via ffmpeg and purges temporary PNG frames immediately.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "film" / "blender"))
import scene_core as sc

DATA_DIR = ROOT / "film" / "data"
TEX_DIR = DATA_DIR / "density_tex"
SHOT_DIR = ROOT / "outputs" / "film" / "shots"
TMP_DIR = ROOT / "outputs" / "film" / "_tmp_frames"
SHOT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

FPS = 24


def configure_eevee(
    scene: bpy.types.Scene,
    width: int = 1920,
    height: int = 1080,
    samples: int = 16,
    exposure: float = 0.15,
) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    ee = scene.eevee
    ee.taa_render_samples = samples
    ee.use_gtao = True
    ee.gtao_distance = 1.6
    ee.use_ssr = True
    ee.use_ssr_refraction = True
    ee.use_ssr_halfres = False
    ee.use_bloom = True
    ee.bloom_threshold = 1.15
    ee.bloom_intensity = 0.035
    ee.bloom_radius = 4.5
    ee.shadow_cube_size = "1024"
    ee.shadow_cascade_size = "1024"
    ee.use_soft_shadows = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0


def set_eevee_glass_flags(mat: bpy.types.Material, is_transparent: bool = True) -> None:
    if is_transparent:
        mat.blend_method = "BLEND"
        mat.shadow_method = "NONE"
        if hasattr(mat, "use_screen_refraction"):
            mat.use_screen_refraction = True


def make_eevee_acrylic(name: str, tint_srgb: Sequence[float], alpha: float = 0.42, glow: float = 0.08) -> bpy.types.Material:
    mat = sc.make_principled_mat(
        name, tint_srgb, roughness=0.14, coat=0.55, transmission=0.65,
        emission_srgb=tint_srgb, emission_strength=glow, alpha=alpha,
    )
    set_eevee_glass_flags(mat, True)
    return mat


def make_eevee_ribbon(name: str, tint_srgb: Sequence[float], glow: float = 0.35, alpha: float = 0.90) -> bpy.types.Material:
    mat = sc.make_principled_mat(
        name, tint_srgb, roughness=0.08, coat=0.90, transmission=0.25,
        emission_srgb=tint_srgb, emission_strength=glow, alpha=alpha,
    )
    if alpha < 0.99:
        set_eevee_glass_flags(mat, True)
    return mat


def make_density_plane(name: str, tex_paths: list[str], bounds_lo, bounds_hi, z: float, emission_strength: float = 0.25):
    """Create a horizontal plane displaying an animated sequence of smooth contour RGBA PNGs."""
    w = bounds_hi[0] - bounds_lo[0]
    h = bounds_hi[1] - bounds_lo[1]
    cx = 0.5 * (bounds_lo[0] + bounds_hi[0])
    cy = 0.5 * (bounds_lo[1] + bounds_hi[1])
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, z))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    mat = bpy.data.materials.new(f"{name}Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(tex_paths[0])
    tex.image = img
    tex.extension = "CLIP"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    sc.set_input(bsdf, "Roughness", 0.90)
    sc.set_input(bsdf, "Specular IOR Level", 0.05)
    if emission_strength > 0.0:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        sc.set_input(bsdf, "Emission Strength", emission_strength)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    set_eevee_glass_flags(mat, True)
    obj.data.materials.append(mat)
    return obj, tex


def swap_tex_image(tex_node, path: str) -> None:
    if tex_node.image and tex_node.image.filepath == path:
        return
    name = Path(path).parent.name + "_" + Path(path).name
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(path)
        img.name = name
    tex_node.image = img


def interp_pos_vel(pos_all, vel_all, times, t_query: float, idx: int):
    if t_query <= times[0]:
        return Vector(pos_all[0][idx]), Vector(vel_all[0][idx])
    if t_query >= times[-1]:
        return Vector(pos_all[-1][idx]), Vector(vel_all[-1][idx])
    # Binary search / direct stride lookup
    dt = max(times[1] - times[0], 1e-6)
    f = min(len(times) - 2, max(0, int(t_query / dt)))
    while f < len(times) - 2 and times[f + 1] < t_query:
        f += 1
    while f > 0 and times[f] > t_query:
        f -= 1
    u = max(0.0, min(1.0, (t_query - times[f]) / max(times[f + 1] - times[f], 1e-6)))
    p = Vector(pos_all[f][idx]).lerp(Vector(pos_all[f + 1][idx]), u)
    v = Vector(vel_all[f][idx]).lerp(Vector(vel_all[f + 1][idx]), u)
    return p, v


def set_drone_pose(parent: bpy.types.Object, loc: Vector, vel: Vector, base_scale: float = 0.80, vis_scale: float = 1.0) -> None:
    parent.location = loc
    v_xy = Vector((vel.x, vel.y, 0.0))
    sp = v_xy.length
    if sp > 0.15:
        yaw = math.atan2(vel.y, vel.x)
        pitch = min(0.24, sp * 0.075)
        parent.rotation_euler = (Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y")).to_euler()
    s = base_scale * max(0.0001, vis_scale)
    parent.scale = (s, s, s)
    parent.hide_render = (vis_scale <= 0.02)


def set_cam_pose(cam: bpy.types.Object, eye: Vector, target: Vector, lens_mm: float = 40.0) -> None:
    cam.location = eye
    direction = target - eye
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens_mm
    if cam.data.dof.use_dof:
        cam.data.dof.focus_distance = direction.length


def smooth01(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def render_and_encode(scene: bpy.types.Scene, shot_name: str, n_frames: int, frame_fn) -> Path:
    shot_tmp = TMP_DIR / shot_name
    if shot_tmp.exists():
        shutil.rmtree(shot_tmp)
    shot_tmp.mkdir(parents=True, exist_ok=True)
    out_mp4 = SHOT_DIR / f"{shot_name}.mp4"

    for f in range(n_frames):
        frame_fn(f, n_frames)
        scene.render.filepath = str(shot_tmp / f"f_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        if f == 0 or (f + 1) % 48 == 0 or f + 1 == n_frames:
            print(f"  [{shot_name}] {f + 1}/{n_frames}", flush=True)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(FPS),
        "-i", str(shot_tmp / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(shot_tmp)
    print(f"[ENCODED] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out_mp4


def build_base_alabaster(scene: bpy.types.Scene, grid_extent: float = 8.5, show_grid: bool = True, samples: int = 16, exposure: float = 0.08):
    configure_eevee(scene, scene.render.resolution_x, scene.render.resolution_y, samples=samples, exposure=exposure)
    sc.build_alabaster_studio(scene, floor_z=0.0, grid_extent=grid_extent, grid_step=1.0, show_grid=show_grid)


# ---------------------------------------------------------------------------
# SHOT 01: Opening Ink (00-06s, 144 fr) — Real streamlines growing on empty paper
# ---------------------------------------------------------------------------
def shot_01_opening(n_frames: int = 144) -> None:
    data = json.loads((DATA_DIR / "grand_choreography.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=9.0, show_grid=True, samples=16, exposure=0.14)

    mats = [
        make_eevee_ribbon("OpInd", sc.PALETTE["indigo"], glow=0.35),
        make_eevee_ribbon("OpTea", sc.PALETTE["teal"], glow=0.35),
        make_eevee_ribbon("OpCor", sc.PALETTE["coral"], glow=0.32),
        make_eevee_ribbon("OpLil", sc.PALETTE["lilac"], glow=0.30),
    ]
    snap = data["streamlines"][1]
    curves = []
    for li, line in enumerate(snap["lines"]):
        if li % 2 != 0:
            continue
        obj = sc.create_curve_tube(f"OpRib_{li}", line, 0.032, mats[len(curves) % len(mats)], taper_ends=True, end_scale=0.12)
        if obj:
            curves.append(obj)

    cam = sc.aim_camera((-1.2, -13.5, 8.8), (0.0, 0.0, 3.0), lens_mm=38.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        for idx, c in enumerate(curves):
            delay = 0.03 * (idx % 10)
            grow = smooth01((u - delay) / max(0.72 - delay * 0.4, 0.25))
            c.data.bevel_factor_end = max(0.01, grow)
            c.data.bevel_factor_start = max(0.0, (u - 0.65) * 0.45)
        ang = -0.18 + 0.34 * smooth01(u)
        r = 13.8 - 1.6 * smooth01(u)
        set_cam_pose(cam, Vector((r * math.sin(ang), -r * math.cos(ang), 8.8 - 1.4 * u)), Vector((0.0, 0.0, 3.1)), 38.0)

    render_and_encode(scene, "shot_01", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 02: Macro Drone -> Act I Ring (06-14s, 192 fr)
# ---------------------------------------------------------------------------
def shot_02_drone_field(n_frames: int = 192) -> None:
    data = json.loads((DATA_DIR / "grand_choreography.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=8.5, show_grid=True, samples=16, exposure=0.10)

    times, pos_all, vel_all = data["times"], data["pos"], data["vel"]
    N = data["N"]
    drones = [
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "indigo" if i % 2 == 0 else "teal",
                                  sc.PALETTE["indigo"] if i % 2 == 0 else sc.PALETTE["teal"], scale=0.88)
        for i in range(N)
    ]
    halo_mat = make_eevee_acrylic("MacroHaloMat", sc.PALETTE["indigo"], alpha=0.55, glow=0.45)
    guide_mat = make_eevee_acrylic("Act1RingMat", sc.PALETTE["lilac"], alpha=0.28, glow=0.22)
    bpy.ops.mesh.primitive_torus_add(major_radius=3.3, minor_radius=0.04, major_segments=96, minor_segments=14, location=(0.0, 0.0, 3.2))
    ring = bpy.context.active_object
    ring.rotation_euler = (math.radians(24.0), 0.0, 0.0)
    bpy.ops.object.shade_smooth()
    ring.data.materials.append(guide_mat)

    hero_halo = sc.create_stopping_halo("HeroHalo", pos_all[0][0], 0.56, halo_mat, minor_radius=0.014)
    cam = sc.aim_camera((0.0, -3.0, 2.0), (0.0, 0.0, 2.0), lens_mm=50.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = 0.4 + 6.4 * u
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.88)
        p0 = drones[0].location.copy()
        hero_halo.location = p0
        # Smooth pull-back from hero drone macro (UAV_0) to full 18-drone tilted ring
        pull = smooth01((u - 0.12) / 0.82)
        eye_macro = p0 + Vector((-1.05, -1.65, 0.65))
        eye_wide = Vector((-3.6, -12.6, 6.8))
        tgt = p0.lerp(Vector((0.0, 0.0, 3.0)), pull)
        set_cam_pose(cam, eye_macro.lerp(eye_wide, pull), tgt, 52.0 - 14.0 * pull)

    render_and_encode(scene, "shot_02", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 03: Frosted Portal (14-24s, 240 fr, narrow_passage)
# ---------------------------------------------------------------------------
def shot_03_portal(n_frames: int = 240) -> None:
    data = json.loads((DATA_DIR / "narrow_passage.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=8.5, show_grid=True, samples=16, exposure=0.14)

    wall_cols = [sc.PALETTE["lilac"], sc.PALETTE["coral"], sc.PALETTE["teal"]]
    for oi, obs in enumerate(data["obstacles"]):
        mat = make_eevee_acrylic(f"PortalW_{oi}", wall_cols[oi % 3], alpha=0.40, glow=0.06)
        sc.create_rounded_box(f"Portal_{oi}", obs["lo"], obs["hi"], obs.get("rounding", 0.12), mat)

    snap = data["streamlines"][1]
    smat_i = make_eevee_ribbon("PStI", sc.PALETTE["indigo"], glow=0.35, alpha=0.78)
    smat_t = make_eevee_ribbon("PStT", sc.PALETTE["teal"], glow=0.30, alpha=0.72)
    scurves = []
    for li, line in enumerate(snap["lines"]):
        if not any(-0.6 <= p[0] <= 0.6 and abs(p[1]) < 1.25 for p in line):
            continue
        if len(scurves) >= 18:
            break
        o = sc.create_curve_tube(f"PF_{li}", line, 0.022, smat_i if len(scurves) % 3 != 0 else smat_t, taper_ends=True, end_scale=0.14)
        if o:
            scurves.append(o)

    times, pos_all, vel_all = data["times"], data["pos"], data["vel"]
    N = data["N"]
    drones = [
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "coral" if i % 2 == 0 else "indigo",
                                  sc.PALETTE["coral"] if i % 2 == 0 else sc.PALETTE["indigo"], scale=0.88)
        for i in range(N)
    ]
    tail_a = make_eevee_ribbon("PTa", sc.PALETTE["coral"], glow=0.32, alpha=0.85)
    tail_b = make_eevee_ribbon("PTb", sc.PALETTE["indigo"], glow=0.32, alpha=0.85)
    tails = []
    for i in range(N):
        full_pts = [pos_all[f][i] for f in range(len(times))]
        t_obj = sc.create_curve_tube(f"PTail_{i}", full_pts, 0.024, tail_a if i % 2 == 0 else tail_b, taper_ends=False)
        tails.append(t_obj)

    cam = sc.aim_camera((-8.6, -11.4, 8.0), (0.3, 0.0, 2.3), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = 0.5 + (data["T"] - 1.5) * u
        frac = min(1.0, max(0.01, tq / data["T"]))
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.88)
            tails[i].data.bevel_factor_end = frac
            tails[i].data.bevel_factor_start = max(0.0, frac - 0.16)
        for c in scurves:
            c.data.bevel_factor_end = min(1.0, 0.15 + 1.15 * u)
        # Gentle arc across the portal from entry side toward exit halo
        e0 = Vector((-8.8, -11.4, 8.0))
        e1 = Vector((8.6, -10.4, 6.8))
        set_cam_pose(cam, e0.lerp(e1, smooth01(u)), Vector((0.35 + 1.1 * u, 0.0, 2.35)), 34.0)

    render_and_encode(scene, "shot_03", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 04: Unknown 3D Maze (24-32s, 192 fr) — Voxels crystallize at real disc_t
# ---------------------------------------------------------------------------
def shot_04_maze(n_frames: int = 192) -> None:
    data = json.loads((DATA_DIR / "unknown_maze.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=8.5, show_grid=True, samples=16, exposure=0.12)

    # Subsample voxels 2x horizontally/vertically for crisp architectural acrylic bricks (fast!)
    vsize = data["vox_size"]
    vmat_a = make_eevee_acrylic("MazeA", sc.PALETTE["lilac"], alpha=0.45, glow=0.10)
    vmat_b = make_eevee_acrylic("MazeB", sc.PALETTE["teal"], alpha=0.45, glow=0.10)
    bricks = []
    # Group contiguous/every-other voxels cleanly
    raw_vox = [v for v in data["voxels"] if v[3] >= 0.0]
    mesh_template = None
    for idx, (vx, vy, vz, dt_disc) in enumerate(raw_vox):
        if idx % 2 != 0:
            continue
        if mesh_template is None:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(vx, vy, vz))
            obj = bpy.context.active_object
            mesh_template = obj.data
            obj.data.materials.append(vmat_a)
        else:
            obj = bpy.data.objects.new(f"MVox_{idx}", mesh_template)
            bpy.context.collection.objects.link(obj)
            obj.location = (vx, vy, vz)
            if idx % 4 == 0:
                obj.data = obj.data.copy()
                obj.data.materials.clear()
                obj.data.materials.append(vmat_b)
        obj.scale = (vsize[0] * 1.15, vsize[1] * 1.15, vsize[2] * 1.05)
        bricks.append((obj, dt_disc, (vsize[0] * 1.15, vsize[1] * 1.15, vsize[2] * 1.05)))

    # Goal halo ring
    gc = data["goal_center"]
    gmat = make_eevee_acrylic("MazeGoal", sc.PALETTE["gold"], alpha=0.6, glow=0.6)
    bpy.ops.mesh.primitive_torus_add(major_radius=data["goal_ring_r"], minor_radius=0.04, location=gc)
    gr = bpy.context.active_object
    gr.data.materials.append(gmat)

    times, pos_all, vel_all = data["times"], data["pos"], data["vel"]
    N = data["N"]
    drones = [
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "indigo", sc.PALETTE["indigo"], scale=0.82)
        for i in range(N)
    ]
    tmat = make_eevee_ribbon("MazeTail", sc.PALETTE["indigo"], glow=0.35, alpha=0.85)
    tails = [sc.create_curve_tube(f"MT_{i}", [pos_all[f][i] for f in range(len(times))], 0.022, tmat, taper_ends=False) for i in range(N)]

    cam = sc.aim_camera((-9.5, -10.8, 10.2), (0.0, 0.0, 2.2), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        frac = min(1.0, max(0.01, tq / data["T"]))
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.82)
            tails[i].data.bevel_factor_end = frac
            tails[i].data.bevel_factor_start = max(0.0, frac - 0.14)
        for obj, dt_disc, (sx, sy, sz) in bricks:
            g = smooth01((tq - dt_disc) / 0.65)
            obj.hide_render = (g <= 0.02)
            obj.scale = (sx * g, sy * g, sz * g)
        e0 = Vector((-9.6, -10.8, 10.2))
        e1 = Vector((6.2, -10.6, 8.6))
        set_cam_pose(cam, e0.lerp(e1, smooth01(u)), Vector((-0.6 + 1.8 * u, 0.2, 2.3)), 34.0)

    render_and_encode(scene, "shot_04", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 05: Obsidian Optical Crossing (32-41s, 216 fr, crossing_14_a3.2)
# ---------------------------------------------------------------------------
def shot_05_crossing(n_frames: int = 216) -> None:
    data = json.loads((DATA_DIR / "crossing_14.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    use_cycles = os.environ.get("LIMES_USE_CYCLES_05", "0") == "1"
    if use_cycles:
        sc.configure_cycles_metal(scene, 1920, 1080, samples=20, exposure=0.45)
    else:
        configure_eevee(scene, 1920, 1080, samples=20, exposure=0.35)
    sc.build_obsidian_studio(scene, floor_z=0.55)

    swatches = [("indigo", sc.PALETTE["indigo"]), ("teal", sc.PALETTE["teal"]), ("coral", sc.PALETTE["coral"]),
                ("lilac", sc.PALETTE["lilac"]), ("gold", sc.PALETTE["gold"])]
    if use_cycles:
        rmats = [sc.make_glass_ribbon_mat(f"OR_{n}", rgb, transmission=0.80, roughness=0.04, emission_strength=1.05, dark_stage=True) for n, rgb in swatches]
    else:
        rmats = [make_eevee_ribbon(f"OR_{n}", rgb, glow=1.35, alpha=0.92) for n, rgb in swatches]
    hmat = sc.make_emissive_hairline_mat("OptHalo", sc.PALETTE["teal"], strength=2.2)

    times, pos_all, vel_all = data["times"], data["pos"], data["vel"]
    N = data["N"]
    a_max = float(data["a_max"])
    drones = [sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], swatches[i % 5][0], swatches[i % 5][1], scale=0.82) for i in range(N)]
    halos = [sc.create_stopping_halo(f"Halo_{i}", pos_all[0][i], 0.35, hmat, minor_radius=0.0085) for i in range(N)]
    braids = [
        sc.create_curve_tube(f"Braid_{i}", [pos_all[f][i] for f in range(0, len(times), 2)], 0.036, rmats[i % 5], taper_ends=False, bevel_res=5)
        for i in range(N)
    ]

    cam = sc.aim_camera((0.0, -11.6, 6.8), (0.0, 0.0, 3.05), lens_mm=38.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        # Slow-motion focus spanning the intense braid crossing (t = 0.6 -> 6.8s)
        tq = 0.6 + 6.2 * u
        frac = min(1.0, max(0.01, tq / data["T"]))
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.82)
            halos[i].location = p
            spd2 = v.length_squared
            r_stop = 0.25 + min(0.24, 0.42 * spd2 / (2.0 * a_max))
            sc_h = r_stop / 0.35
            halos[i].scale = (sc_h, sc_h, 1.0)
            braids[i].data.bevel_factor_end = frac
            braids[i].data.bevel_factor_start = max(0.0, frac - 0.30)
        ang = -0.35 + 0.72 * u
        r = 11.4 - 1.2 * math.sin(math.pi * u)
        set_cam_pose(cam, Vector((r * math.sin(ang), -r * math.cos(ang), 6.6 - 0.8 * u)), Vector((0.0, 0.0, 3.1)), 38.0)

    render_and_encode(scene, "shot_05", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 06A: Ergodic Search (960x1080, 120 fr) — Real fading teal ink rho_bar!
# ---------------------------------------------------------------------------
def shot_06a_ergodic(n_frames: int = 120) -> None:
    data = json.loads((DATA_DIR / "ergodic_search.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 960, 1080
    build_base_alabaster(scene, grid_extent=7.5, show_grid=True, samples=16, exposure=0.14)

    pmat = make_eevee_acrylic("ErgPillar", sc.PALETTE["lilac"], alpha=0.45, glow=0.06)
    for oi, obs in enumerate(data["obstacles"]):
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=obs["radius"], depth=obs["z_hi"] - obs["z_lo"],
                                            location=(obs["cx"], obs["cy"], 0.5 * (obs["z_lo"] + obs["z_hi"])))
        c = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        c.data.materials.append(pmat)

    tex_paths = sorted(str(p) for p in (TEX_DIR / "ergodic_rb").glob("*.png"))
    _, tex_node = make_density_plane("ErgInk", tex_paths, data["bounds"]["lo"], data["bounds"]["hi"], z=0.04, emission_strength=0.0)

    times, pos_all, vel_all = data["times"], data["pos"], data["vel"]
    N = data["N"]
    drones = [sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "teal", sc.PALETTE["teal"], scale=0.86) for i in range(N)]
    cam = sc.aim_camera((0.0, -10.8, 12.6), (0.0, 0.0, 1.4), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.86)
        sidx = min(len(tex_paths) - 1, int(u * (len(tex_paths) - 1)))
        swap_tex_image(tex_node, tex_paths[sidx])
        set_cam_pose(cam, Vector((-1.2 + 2.4 * u, -10.8, 12.6)), Vector((0.0, 0.0, 1.4)), 34.0)

    render_and_encode(scene, "shot_06a", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 06B: Persistent Patrol (960x1080, 120 fr) — 3 breathing mineral domes!
# ---------------------------------------------------------------------------
def shot_06b_patrol(n_frames: int = 120) -> None:
    data = json.loads((DATA_DIR / "persistent_patrol.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 960, 1080
    build_base_alabaster(scene, grid_extent=7.5, show_grid=True, samples=16, exposure=0.14)

    wmat = make_eevee_acrylic("PatWall", sc.PALETTE["lilac"], alpha=0.40, glow=0.05)
    for oi, obs in enumerate(data["obstacles"]):
        sc.create_rounded_box(f"PW_{oi}", obs["lo"], obs["hi"], obs.get("rounding", 0.12), wmat)

    site_cols = [sc.PALETTE["indigo"], sc.PALETTE["coral"], sc.PALETTE["teal"]]
    domes = []
    for si, st in enumerate(data["patrol_sites"]):
        dm = make_eevee_acrylic(f"SiteDome_{si}", site_cols[si % 3], alpha=0.32, glow=0.6)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=20, radius=st["r"], location=st["c"])
        dobj = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        dobj.data.materials.append(dm)
        domes.append((dobj, dm))

    times, pos_all, vel_all, glows = data["times"], data["pos"], data["vel"], data["site_glow"]
    N = data["N"]
    drones = [sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "coral", sc.PALETTE["coral"], scale=0.92) for i in range(N)]
    cam = sc.aim_camera((0.0, -11.4, 10.6), (0.0, 0.0, 2.2), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        fi = min(len(glows) - 1, int(u * (len(glows) - 1)))
        for si, (dobj, dm) in enumerate(domes):
            g = float(glows[fi][si])
            sc_d = 0.88 + 0.24 * g
            dobj.scale = (sc_d, sc_d, sc_d)
            for node in dm.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    sc.set_input(node, "Emission Strength", 0.12 + 1.25 * g)
                    sc.set_input(node, "Alpha", 0.16 + 0.36 * g)
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.92)
        set_cam_pose(cam, Vector((1.4 - 2.8 * u, -11.4, 10.6)), Vector((0.0, 0.0, 2.2)), 34.0)

    render_and_encode(scene, "shot_06b", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 07: Dropout & Join Resilience (46-51s, 120 fr)
# ---------------------------------------------------------------------------
def shot_07_resilience(n_frames: int = 120) -> None:
    data = json.loads((DATA_DIR / "dropout_join.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=8.5, show_grid=True, samples=16, exposure=0.14)

    rmat = make_eevee_acrylic("DropGuide", sc.PALETTE["indigo"], alpha=0.26, glow=0.18)
    bpy.ops.mesh.primitive_torus_add(major_radius=3.25, minor_radius=0.032, major_segments=96, location=(0.0, 0.0, 3.2))
    ring = bpy.context.active_object
    ring.rotation_euler = (math.radians(22.0), 0.0, 0.0)
    ring.data.materials.append(rmat)

    times, pos_all, vel_all, act_all = data["times"], data["pos"], data["vel"], data["active"]
    N = data["N"]
    drones = []
    for i in range(N):
        is_join = (i >= 14)
        cname = "teal" if is_join else ("coral" if i in (1, 3, 5, 7, 9, 11) else "indigo")
        drones.append(sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], cname, sc.PALETTE[cname], scale=0.88))

    cam = sc.aim_camera((0.0, -11.4, 6.8), (0.0, 0.0, 2.9), lens_mm=38.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        fi = min(len(times) - 1, int(u * (len(times) - 1)))
        for i, d in enumerate(drones):
            is_act = bool(act_all[fi][i])
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            if is_act:
                vis = smooth01((tq - 11.0) / 0.6) if i >= 14 else 1.0
            else:
                vis = 1.0 - smooth01((tq - 5.5) / 0.45) if (i in (1, 3, 5, 7, 9, 11) and tq >= 5.5) else 0.0
            set_drone_pose(d, p, v, 0.88, vis)
        ang = -0.25 + 0.50 * u
        set_cam_pose(cam, Vector((11.4 * math.sin(ang), -11.4 * math.cos(ang), 6.8)), Vector((0.0, 0.0, 2.9)), 38.0)

    render_and_encode(scene, "shot_07", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 08A: Heterogeneous Teaming (960x1080, 120 fr)
# ---------------------------------------------------------------------------
def shot_08a_hetero(n_frames: int = 120) -> None:
    data = json.loads((DATA_DIR / "heterogeneous_dual.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 960, 1080
    build_base_alabaster(scene, grid_extent=7.5, show_grid=True, samples=16, exposure=0.14)

    pmat = make_eevee_acrylic("HetPillar", sc.PALETTE["lilac"], alpha=0.45, glow=0.06)
    for obs in data["obstacles"]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=obs["radius"], depth=obs["z_hi"] - obs["z_lo"],
                                            location=(obs["cx"], obs["cy"], 0.5 * (obs["z_lo"] + obs["z_hi"])))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(pmat)

    gmat = sc.make_emissive_hairline_mat("HetTarget", sc.PALETTE["gold"], strength=2.6)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.22, location=(0, 0, 3))
    tgt_obj = bpy.context.active_object
    tgt_obj.data.materials.append(gmat)

    times, pos_all, vel_all, gids, tgts = data["times"], data["pos"], data["vel"], data["group_ids"], data["target"]
    drones = [
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i],
                                  "indigo" if gids[i] == 0 else "coral",
                                  sc.PALETTE["indigo"] if gids[i] == 0 else sc.PALETTE["coral"], scale=0.84)
        for i in range(data["N"])
    ]
    cam = sc.aim_camera((0.0, -12.6, 8.8), (0.0, 0.0, 2.5), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        fi = min(len(tgts) - 1, int(u * (len(tgts) - 1)))
        tgt_obj.location = Vector(tgts[fi])
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.84)
        set_cam_pose(cam, Vector((-1.5 + 3.0 * u, -12.6, 8.8)), Vector((0.0, 0.0, 2.5)), 34.0)

    render_and_encode(scene, "shot_08a", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 08B: Herding 3D (960x1080, 120 fr) — Gold crescent density herding amber flock
# ---------------------------------------------------------------------------
def shot_08b_herding(n_frames: int = 120) -> None:
    data = json.loads((DATA_DIR / "herding_3d.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 960, 1080
    build_base_alabaster(scene, grid_extent=7.5, show_grid=True, samples=16, exposure=0.14)

    tex_paths = sorted(str(p) for p in (TEX_DIR / "herding_phi").glob("*.png"))
    _, tex_node = make_density_plane("HerdWave", tex_paths, data["bounds"]["lo"], data["bounds"]["hi"], z=0.05, emission_strength=0.05)

    gmat = make_eevee_acrylic("HerdGoal", sc.PALETTE["gold"], alpha=0.45, glow=0.45)
    bpy.ops.mesh.primitive_torus_add(major_radius=data["herding_goal_radius"], minor_radius=0.04, location=data["herding_goal"])
    bpy.context.active_object.data.materials.append(gmat)

    smat = sc.make_principled_mat("AmberFlock", sc.PALETTE["gold"], roughness=0.18, coat=0.6, emission_srgb=sc.PALETTE["gold"], emission_strength=0.65)
    sheep_objs = []
    for j in range(len(data["sheep"][0])):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.19, location=data["sheep"][0][j])
        so = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        so.data.materials.append(smat)
        sheep_objs.append(so)

    times, pos_all, vel_all, sheep_all = data["times"], data["pos"], data["vel"], data["sheep"]
    drones = [sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i], "indigo", sc.PALETTE["indigo"], scale=0.90) for i in range(data["N"])]
    cam = sc.aim_camera((0.0, -11.8, 10.6), (0.5, 0.5, 2.2), lens_mm=34.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        fi = min(len(sheep_all) - 1, int(u * (len(sheep_all) - 1)))
        for j, so in enumerate(sheep_objs):
            so.location = Vector(sheep_all[fi][j])
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.90)
        sidx = min(len(tex_paths) - 1, int(u * (len(tex_paths) - 1)))
        swap_tex_image(tex_node, tex_paths[sidx])
        set_cam_pose(cam, Vector((-1.0 + 2.0 * u, -11.8, 10.6)), Vector((0.5, 0.5, 2.2)), 34.0)

    render_and_encode(scene, "shot_08b", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 09: 4-Act Choreography Finale (56-68s, 288 fr)
# ---------------------------------------------------------------------------
def shot_09_choreo(n_frames: int = 288) -> None:
    data = json.loads((DATA_DIR / "grand_choreography.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=9.0, show_grid=True, samples=16, exposure=0.14)

    tex_paths = sorted(str(p) for p in (TEX_DIR / "choreo_rb").glob("*.png"))
    _, tex_node = make_density_plane("ChoreoWash", tex_paths, data["bounds"]["lo"], data["bounds"]["hi"], z=0.04, emission_strength=0.0)

    gmat = sc.make_emissive_hairline_mat("ChoreoTarget", sc.PALETTE["gold"], strength=2.6)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.20, location=(0, 0, 3))
    tgt_obj = bpy.context.active_object
    tgt_obj.data.materials.append(gmat)

    times, pos_all, vel_all, tgts = data["times"], data["pos"], data["vel"], data["target"]
    N = data["N"]
    drones = [
        sc.create_limes_quadrotor(f"UAV_{i}", pos_all[0][i], vel_all[0][i],
                                  "indigo" if i % 2 == 0 else "teal",
                                  sc.PALETTE["indigo"] if i % 2 == 0 else sc.PALETTE["teal"], scale=0.86)
        for i in range(N)
    ]
    mat_i = make_eevee_ribbon("ChI", sc.PALETTE["indigo"], glow=0.35, alpha=0.85)
    mat_t = make_eevee_ribbon("ChT", sc.PALETTE["teal"], glow=0.35, alpha=0.85)
    tails = [
        sc.create_curve_tube(f"ChTr_{i}", [pos_all[f][i] for f in range(0, len(times), 2)], 0.025,
                             mat_i if i % 2 == 0 else mat_t, taper_ends=False)
        for i in range(N)
    ]

    cam = sc.aim_camera((0.0, -14.2, 7.6), (0.0, 0.0, 3.0), lens_mm=36.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        tq = u * data["T"]
        frac = min(1.0, max(0.01, tq / data["T"]))
        fi = min(len(tgts) - 1, int(u * (len(tgts) - 1)))
        tgt_obj.hide_render = (tq < 19.6)
        tgt_obj.location = Vector(tgts[fi])
        for i, d in enumerate(drones):
            p, v = interp_pos_vel(pos_all, vel_all, times, tq, i)
            set_drone_pose(d, p, v, 0.86)
            tails[i].data.bevel_factor_end = frac
            tails[i].data.bevel_factor_start = max(0.0, frac - 0.14)
        sidx = min(len(tex_paths) - 1, int(u * (len(tex_paths) - 1)))
        swap_tex_image(tex_node, tex_paths[sidx])
        ang = -0.32 + 0.68 * u
        set_cam_pose(cam, Vector((14.2 * math.sin(ang), -14.2 * math.cos(ang), 7.6 - 0.8 * math.sin(math.pi * u))), Vector((0.0, 0.0, 3.0)), 36.0)

    render_and_encode(scene, "shot_09", n_frames, upd)


# ---------------------------------------------------------------------------
# SHOT 10: Limes Glass Mark (68-75s, 168 fr) — Glass knot in sunlight -> alabaster
# ---------------------------------------------------------------------------
def shot_10_mark(n_frames: int = 168) -> None:
    data = json.loads((DATA_DIR / "crossing_14.json").read_text())
    scene = sc.reset_scene()
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    build_base_alabaster(scene, grid_extent=8.0, show_grid=False, samples=16, exposure=0.22)

    swatches = [sc.PALETTE["indigo"], sc.PALETTE["teal"], sc.PALETTE["coral"], sc.PALETTE["lilac"], sc.PALETTE["gold"]]
    rmats = [make_eevee_ribbon(f"MK_{i}", c, glow=0.28, alpha=0.80) for i, c in enumerate(swatches)]
    pos_all = data["pos"]
    k_end = min(len(pos_all) - 1, 210)
    for i in range(data["N"]):
        pts = [pos_all[f][i] for f in range(20, k_end, 3)]
        sc.create_curve_tube(f"MarkBraid_{i}", pts, 0.036, rmats[i % 5], taper_ends=True, end_scale=0.14)

    cam = sc.aim_camera((0.0, -10.8, 6.2), (0.0, 0.0, 3.2), lens_mm=44.0, use_dof=False)

    def upd(f, nf):
        u = f / max(nf - 1, 1)
        ang = -0.3 + 0.85 * smooth01(u)
        r = 10.8 + 3.2 * smooth01(u)
        set_cam_pose(cam, Vector((r * math.sin(ang), -r * math.cos(ang), 6.2 + 2.8 * u)), Vector((0.0, 0.0, 3.2)), 44.0)

    render_and_encode(scene, "shot_10", n_frames, upd)


SHOT_FUNCS = {
    "01": shot_01_opening,
    "02": shot_02_drone_field,
    "03": shot_03_portal,
    "04": shot_04_maze,
    "05": shot_05_crossing,
    "06a": shot_06a_ergodic,
    "06b": shot_06b_patrol,
    "07": shot_07_resilience,
    "08a": shot_08a_hetero,
    "08b": shot_08b_herding,
    "09": shot_09_choreo,
    "10": shot_10_mark,
}


def main() -> None:
    req = os.environ.get("LIMES_SHOTS", "all")
    names = list(SHOT_FUNCS.keys()) if req == "all" else [s.strip() for s in req.split(",") if s.strip()]
    for name in names:
        print(f"=== RENDERING SHOT {name} ===", flush=True)
        SHOT_FUNCS[name]()


if __name__ == "__main__":
    main()
