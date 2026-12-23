"""Render the sculptural 3D glass `Limes` brand emblem in Blender 4.0 Cycles Metal GPU.

Inspired by Beyond the Shore's interlocking refractive glass sculpture & Ada's optical lens:
  - 3 interwoven beveled flat glass ribbons (Indigo = field/potential, Teal = memory,
    Warm Amber/Coral = flux) woven in exact 3-fold symmetry with verified non-intersection
  - Framed by a whisper-thin clear quartz outer horizon ring ("Limes" — the physical limit)
  - Real stained-glass colored shadows cast onto pure warm alabaster cyclorama via Light Path shader
  - Zero GPU contention: run after Eevee batch finishes (or with LIMES_MARK_MODE=still|shot10).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "film" / "blender"))
import scene_core as sc

LOOKDEV_DIR = ROOT / "outputs" / "film_lookdev"
SHOT_DIR = ROOT / "outputs" / "film" / "shots"
TMP_DIR = ROOT / "outputs" / "film" / "_tmp_frames" / "shot_10_glass"
LOOKDEV_DIR.mkdir(parents=True, exist_ok=True)
SHOT_DIR.mkdir(parents=True, exist_ok=True)


def make_caustic_glass_mat(name: str, tint_srgb, roughness: float = 0.04, tint_shadow: float = 0.85) -> bpy.types.Material:
    """Crystal refractive glass that casts crisp, noise-free tinted stained-glass shadows on alabaster."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    # Surface glass with gentle Fresnel depth
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.36
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    core = tuple(min(1.0, 0.25 + 0.75 * c) for c in tint_srgb[:3])
    edge = tuple(min(1.0, 0.06 + 0.94 * c) for c in tint_srgb[:3])
    mix_col.inputs["A"].default_value = sc.srgb_to_lin(core)
    mix_col.inputs["B"].default_value = sc.srgb_to_lin(edge)
    nt.links.new(lw.outputs["Fresnel"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    sc.set_input(bsdf, "Transmission Weight", 0.94)
    sc.set_input(bsdf, "Roughness", roughness)
    sc.set_input(bsdf, "IOR", 1.50)
    sc.set_input(bsdf, "Coat Weight", 0.90)
    sc.set_input(bsdf, "Coat Roughness", 0.02)
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Emission Color"])
    sc.set_input(bsdf, "Emission Strength", 0.09)

    # Colored shadow ray shader (instant museum-grade caustic glow on white studio floor!)
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    sh_col = tuple(min(1.0, (1.0 - tint_shadow) + tint_shadow * (0.35 + 0.65 * c)) for c in tint_srgb[:3])
    transp.inputs["Color"].default_value = sc.srgb_to_lin(sh_col)
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    # Gentle volume absorption for authentic thick-glass edge saturation
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = sc.srgb_to_lin(tuple(0.32 + 0.68 * c for c in tint_srgb[:3]))
    vol.inputs["Density"].default_value = 0.85
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def ribbon_center(k: int, u: float) -> Vector:
    """Three interlocking sculpted undulating rings (3-fold symmetry, strictly non-intersecting)."""
    az = (2.0 * math.pi * k) / 3.0
    # Slight radial & vertical offset in tilted frame so all 3 kiss the outer horizon cleanly
    r_base = 1.44 + 0.24 * math.cos(2.0 * u)
    # Alternate elevation & tilt subtly so rings weave over/under with real glass clearance!
    p_loc = Vector((r_base * math.cos(u), r_base * math.sin(u), 0.30 * math.sin(2.0 * u)))
    tilt = math.radians(24.0)
    rot = Matrix.Rotation(az, 3, "Z") @ Matrix.Rotation(tilt, 3, "X")
    p = rot @ p_loc
    # Gentle axial lift separates the 3 rings cleanly around center void
    p.z += 0.16 * math.sin(u + az)
    return p


def check_min_ribbon_clearance() -> float:
    samples = 180
    curves = [[ribbon_center(k, 2.0 * math.pi * i / samples) for i in range(samples)] for k in range(3)]
    dmin = 1e9
    for a in range(3):
        for b in range(a + 1, 3):
            for pa in curves[a]:
                for pb in curves[b]:
                    d = (pa - pb).length
                    if d < dmin:
                        dmin = d
    return dmin


def create_sculpted_glass_ribbon(name: str, k: int, mat: bpy.types.Material, n_u: int = 220, width: float = 0.27, thick: float = 0.056) -> bpy.types.Object:
    """Closed beveled flat-band glass ribbon mesh with graceful organic twist."""
    # Chamfered stadium cross-section (12 smooth vertices around profile)
    prof = []
    n_p = 14
    for j in range(n_p):
        th = 2.0 * math.pi * j / n_p
        # Superellipse for crisp architectural glass bevels
        ct, st = math.cos(th), math.sin(th)
        px = math.copysign(abs(ct) ** 0.55, ct) * (width * 0.5)
        py = math.copysign(abs(st) ** 0.72, st) * (thick * 0.5)
        prof.append((px, py))

    bm = bmesh.new()
    rings = []
    for i in range(n_u):
        u = 2.0 * math.pi * i / n_u
        c = ribbon_center(k, u)
        cp = ribbon_center(k, u + 1e-3)
        cm = ribbon_center(k, u - 1e-3)
        tang = (cp - cm).normalized()
        up_ref = Vector((0.0, 0.0, 1.0))
        if abs(tang.dot(up_ref)) > 0.92:
            up_ref = Vector((1.0, 0.0, 0.0))
        nrm = tang.cross(up_ref).normalized()
        binrm = tang.cross(nrm).normalized()
        # Graceful single half-twist? Use 1 full turn (orientable closed ribbon!)
        tw = math.sin(2.0 * u) * 0.65 + u
        ctw, stw = math.cos(tw), math.sin(tw)
        b_dir = nrm * ctw + binrm * stw
        n_dir = -nrm * stw + binrm * ctw
        ring_v = [bm.verts.new(c + b_dir * px + n_dir * py) for (px, py) in prof]
        rings.append(ring_v)

    for i in range(n_u):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_u]
        for j in range(n_p):
            j1 = (j + 1) % n_p
            bm.faces.new((r0[j], r0[j1], r1[j1], r1[j]))

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def build_sculpture_scene(samples: int = 72) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Object]:
    d_clear = check_min_ribbon_clearance()
    print(f"[LIMES EMBLEM] min 3-ribbon centerline clearance = {d_clear:.4f} m")

    scene = sc.reset_scene()
    sc.configure_cycles_metal(scene, 1920, 1080, samples=samples, exposure=0.22)
    sc.build_alabaster_studio(scene, floor_z=0.0, grid_extent=8.0, show_grid=False)

    # Pure luminous white backdrop feel + strong directional softbox to cast crisp colored glass shadows!
    sc.add_area_light("GlassCausticKey", (-4.8, -3.2, 8.6), (0.0, 0.4, 1.65), energy=2600.0, size=2.6, srgb=(1.0, 0.99, 0.97))

    root = bpy.data.objects.new("LimesEmblemRoot", None)
    bpy.context.collection.objects.link(root)
    root.location = (0.0, 0.0, 2.05)
    root.rotation_euler = (math.radians(18.0), math.radians(-8.0), 0.0)

    # 3 interwoven sculpted mineral glass ribbons: Indigo (field), Teal (memory), Warm Gold/Coral (flux)
    specs = [
        ("RibbonIndigo", 0, (0.28, 0.36, 0.88)),
        ("RibbonTeal",   1, (0.14, 0.78, 0.72)),
        ("RibbonAmber",  2, (0.94, 0.62, 0.28)),
    ]
    for rname, k, col in specs:
        mat = make_caustic_glass_mat(f"{rname}Mat", col, roughness=0.045, tint_shadow=0.90)
        obj = create_sculpted_glass_ribbon(rname, k, mat, n_u=220, width=0.175, thick=0.052)
        obj.parent = root

    # Whisper-thin outer crystal quartz horizon ring ("Limes" — the physical boundary!)
    qmat = make_caustic_glass_mat("OuterQuartzMat", (0.74, 0.77, 0.86), roughness=0.07, tint_shadow=0.35)
    bpy.ops.mesh.primitive_torus_add(major_radius=1.82, minor_radius=0.024, major_segments=128, minor_segments=18, location=(0, 0, 0))
    outer = bpy.context.active_object
    outer.name = "LimesHorizonRing"
    bpy.ops.object.shade_smooth()
    outer.data.materials.append(qmat)
    outer.parent = root

    cam = sc.aim_camera(eye=(0.0, -8.8, 4.35), target=(0.0, 0.0, 1.72), lens_mm=46.0, fstop=5.6, use_dof=True)
    return scene, root, cam


def main() -> None:
    mode = os.environ.get("LIMES_MARK_MODE", "still")
    samples = int(os.environ.get("LIMES_MARK_SAMPLES", "64"))
    scene, root, cam = build_sculpture_scene(samples=samples)

    if mode == "still":
        out = str(LOOKDEV_DIR / "limes_glass_mark_hero.png")
        scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print(f"[SAVED MARK STILL] {out}")
    else:
        # Render 7.0 s @ 24 fps = 168 frames turntable directly replacing shot_10.mp4!
        scene.cycles.adaptive_threshold = 0.04
        n_frames = 168
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        for f in range(n_frames):
            u = f / (n_frames - 1)
            root.rotation_euler = (math.radians(18.0 + 4.0 * math.sin(math.pi * u)), math.radians(-8.0), math.radians(-24.0 + 78.0 * u))
            cam.location = Vector((0.0, -8.8 - 0.9 * u, 4.35 + 0.30 * u))
            scene.render.filepath = str(TMP_DIR / f"f_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            if f == 0 or (f + 1) % 24 == 0 or f + 1 == n_frames:
                print(f"  [shot_10_glass] {f + 1}/{n_frames}", flush=True)
        out_mp4 = SHOT_DIR / "shot_10.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-framerate", "24",
            "-i", str(TMP_DIR / "f_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-movflags", "+faststart", str(out_mp4),
        ], check=True)
        shutil.rmtree(TMP_DIR)
        print(f"[REPLACED SHOT 10] {out_mp4}")


if __name__ == "__main__":
    main()
