"""Limes — Museum-grade Blender 4.0 Cycles/Metal visual core.

Aesthetic DNA:
  - Alabaster editorial cyclorama + hairline drafting grid (inspired by OpenAI Ada & Beyond the Shore)
  - Frosted acrylic architectural baffles + refractive glass trajectory braids + mineral color palette
  - Single cohesive industrial-design quadrotor asset (matte porcelain white + mineral-tinted arms)
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import bpy
from mathutils import Matrix, Vector

# Editorial mineral palette (sRGB -> linear helper below)
PALETTE = {
    "alabaster": (0.955, 0.949, 0.928),
    "grid_line": (0.805, 0.795, 0.768),
    "obsidian": (0.025, 0.028, 0.036),
    "porcelain": (0.96, 0.955, 0.94),
    "slate": (0.14, 0.155, 0.19),
    "indigo": (0.294, 0.345, 0.847),
    "teal": (0.157, 0.722, 0.678),
    "coral": (0.910, 0.435, 0.318),
    "lilac": (0.608, 0.525, 0.910),
    "gold": (0.898, 0.702, 0.290),
    "rose": (0.880, 0.420, 0.620),
}


def srgb_to_lin(rgb: Sequence[float]) -> Tuple[float, float, float, float]:
    out = []
    for c in rgb[:3]:
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2], 1.0)


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    return scene


def configure_cycles_metal(
    scene: bpy.types.Scene,
    width: int = 1920,
    height: int = 1080,
    samples: int = 48,
    exposure: float = 0.0,
) -> None:
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    # Try Apple Silicon Metal GPU cleanly, fallback to CPU if unavailable
    use_metal = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            if dev.type == "METAL":
                dev.use = True
                use_metal = True
    except Exception:
        use_metal = False

    scene.cycles.device = "GPU" if use_metal else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 8.0

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0


def set_input(bsdf, name: str, value) -> None:
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def make_principled_mat(
    name: str,
    srgb: Sequence[float],
    roughness: float = 0.35,
    metallic: float = 0.0,
    coat: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.48,
    emission_srgb: Sequence[float] | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    set_input(bsdf, "Base Color", srgb_to_lin(srgb))
    set_input(bsdf, "Roughness", roughness)
    set_input(bsdf, "Metallic", metallic)
    set_input(bsdf, "IOR", ior)
    set_input(bsdf, "Coat Weight", coat)
    set_input(bsdf, "Coat Roughness", 0.08)
    set_input(bsdf, "Transmission Weight", transmission)
    set_input(bsdf, "Alpha", alpha)
    if emission_srgb is not None and emission_strength > 0.0:
        set_input(bsdf, "Emission Color", srgb_to_lin(emission_srgb))
        set_input(bsdf, "Emission Strength", emission_strength)
    return mat


def make_frosted_acrylic_mat(
    name: str,
    tint_srgb: Sequence[float],
    roughness: float = 0.19,
    edge_glow: float = 0.05,
) -> bpy.types.Material:
    """Translucent pastel frosted polycarbonate/glass baffle with clean Fresnel rim."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    # Soft pastel face tint darkening/saturating gently toward Fresnel edges
    light_tint = tuple(min(1.0, 0.58 + 0.42 * c) for c in tint_srgb[:3])
    rich_tint = tuple(0.75 * c for c in tint_srgb[:3])
    mix.inputs["A"].default_value = srgb_to_lin(light_tint)
    mix.inputs["B"].default_value = srgb_to_lin(rich_tint)
    nt.links.new(lw.outputs["Facing"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    set_input(bsdf, "Transmission Weight", 0.86)
    set_input(bsdf, "Roughness", roughness)
    set_input(bsdf, "IOR", 1.49)
    set_input(bsdf, "Coat Weight", 0.35)
    set_input(bsdf, "Coat Roughness", 0.06)
    set_input(bsdf, "Emission Color", srgb_to_lin(tint_srgb))
    set_input(bsdf, "Emission Strength", edge_glow)

    # Gentle volume absorption for colored glass depth
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = srgb_to_lin(tuple(0.50 + 0.50 * c for c in tint_srgb[:3]))
    vol.inputs["Density"].default_value = 0.16
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def make_glass_ribbon_mat(
    name: str,
    tint_srgb: Sequence[float],
    transmission: float = 0.85,
    roughness: float = 0.05,
    emission_strength: float = 0.22,
    dark_stage: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.36
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    if dark_stage:
        # Deep jewel core with luminous mineral Fresnel rim (prevents flat neon spaghetti!)
        core = tuple(0.28 * c for c in tint_srgb[:3])
        rim = tuple(min(1.0, 0.16 + 0.96 * c) for c in tint_srgb[:3])
    else:
        core = tuple(min(1.0, 0.12 + 0.88 * c) for c in tint_srgb[:3])
        rim = tuple(min(1.0, 0.04 + 0.96 * c) for c in tint_srgb[:3])
    mix.inputs["A"].default_value = srgb_to_lin(core)
    mix.inputs["B"].default_value = srgb_to_lin(rim)
    nt.links.new(lw.outputs["Fresnel"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    set_input(bsdf, "Transmission Weight", transmission)
    set_input(bsdf, "Roughness", roughness)
    set_input(bsdf, "IOR", 1.54)
    set_input(bsdf, "Coat Weight", 1.0)
    set_input(bsdf, "Coat Roughness", 0.025)
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Emission Color"])
    if dark_stage:
        em_math = nt.nodes.new("ShaderNodeMath")
        em_math.operation = "MULTIPLY"
        nt.links.new(lw.outputs["Fresnel"], em_math.inputs[0])
        em_math.inputs[1].default_value = emission_strength
        nt.links.new(em_math.outputs["Value"], bsdf.inputs["Emission Strength"])
    else:
        set_input(bsdf, "Emission Strength", emission_strength)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emissive_hairline_mat(name: str, srgb: Sequence[float], strength: float = 2.0) -> bpy.types.Material:
    return make_principled_mat(
        name, srgb, roughness=0.2, transmission=0.35, emission_srgb=srgb, emission_strength=strength
    )


def add_area_light(
    name: str,
    location: Sequence[float],
    target: Sequence[float],
    energy: float,
    size: float,
    srgb: Sequence[float] = (1.0, 1.0, 1.0),
    size_y: float | None = None,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type="AREA")
    ldata.energy = energy
    ldata.color = srgb_to_lin(srgb)[:3]
    if size_y is not None:
        ldata.shape = "RECTANGLE"
        ldata.size = size
        ldata.size_y = size_y
    else:
        ldata.shape = "DISK"
        ldata.size = size
    obj = bpy.data.objects.new(name, ldata)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def set_world_bg(scene: bpy.types.Scene, srgb: Sequence[float], strength: float = 1.0) -> None:
    world = bpy.data.worlds.new("LimesWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = srgb_to_lin(srgb)
        bg.inputs["Strength"].default_value = strength


def build_alabaster_studio(
    scene: bpy.types.Scene,
    floor_z: float = 0.0,
    grid_extent: float = 8.0,
    grid_step: float = 1.0,
    show_grid: bool = True,
) -> None:
    set_world_bg(scene, (0.985, 0.982, 0.972), strength=0.98)

    # Seamless curved studio cyclorama (no harsh horizon band!)
    mesh_c = bpy.data.meshes.new("AlabasterCyc")
    cyc = bpy.data.objects.new("AlabasterCyc", mesh_c)
    bpy.context.collection.objects.link(cyc)
    verts_c, faces_c = [], []
    prof = []
    # Flat floor from y=-20 to y=14, smooth quarter-circle curve up to z=24
    for y in (-26.0, -12.0, 0.0, 10.0, 14.0):
        prof.append((y, floor_z))
    r_curve = 11.0
    for s in range(1, 17):
        ang = (math.pi / 2.0) * (s / 16.0)
        prof.append((14.0 + r_curve * math.sin(ang), floor_z + r_curve * (1.0 - math.cos(ang))))
    prof.append((14.0 + r_curve, floor_z + r_curve + 18.0))
    for y, z in prof:
        verts_c.append((-36.0, y, z))
        verts_c.append((36.0, y, z))
    for i in range(len(prof) - 1):
        a = 2 * i
        faces_c.append((a, a + 1, a + 3, a + 2))
    mesh_c.from_pydata(verts_c, [], faces_c)
    mesh_c.update()
    for poly in mesh_c.polygons:
        poly.use_smooth = True
    floor_mat = make_principled_mat("AlabasterFloorMat", (0.968, 0.964, 0.948), roughness=0.76, coat=0.06)
    cyc.data.materials.append(floor_mat)

    if show_grid:
        mesh = bpy.data.meshes.new("DraftingGrid")
        obj = bpy.data.objects.new("DraftingGrid", mesh)
        bpy.context.collection.objects.link(obj)
        verts = []
        faces = []
        hw = 0.009
        gz = floor_z + 0.004
        n_lines = int(round(grid_extent / grid_step))
        for k in range(-n_lines, n_lines + 1):
            c = k * grid_step
            b = len(verts)
            verts.extend([(-grid_extent, c - hw, gz), (grid_extent, c - hw, gz), (grid_extent, c + hw, gz), (-grid_extent, c + hw, gz)])
            faces.append((b, b + 1, b + 2, b + 3))
            b = len(verts)
            verts.extend([(c - hw, -grid_extent, gz), (c + hw, -grid_extent, gz), (c + hw, grid_extent, gz), (c - hw, grid_extent, gz)])
            faces.append((b, b + 1, b + 2, b + 3))
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        grid_mat = make_principled_mat("GridLineMat", (0.835, 0.825, 0.798), roughness=0.88)
        obj.data.materials.append(grid_mat)

    # Soft editorial three-point lighting
    add_area_light("KeyLight", (-9.0, -11.5, 13.0), (0.0, 0.0, 2.4), energy=1900.0, size=10.5, srgb=(1.0, 0.982, 0.955))
    add_area_light("FillLight", (12.0, -5.5, 8.5), (0.0, 0.0, 2.2), energy=900.0, size=12.0, srgb=(0.93, 0.96, 1.0))
    add_area_light("RimLight", (2.5, 11.5, 10.5), (0.0, 0.0, 2.4), energy=1200.0, size=9.0, srgb=(0.99, 0.99, 1.0))


def build_obsidian_studio(scene: bpy.types.Scene, floor_z: float = 0.0) -> None:
    set_world_bg(scene, (0.024, 0.029, 0.042), strength=0.45)

    bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 0.0, floor_z))
    floor = bpy.context.active_object
    floor.name = "ObsidianFloor"
    floor_mat = make_principled_mat(
        "ObsidianFloorMat", (0.042, 0.048, 0.064), roughness=0.52, metallic=0.14, coat=0.0
    )
    floor.data.materials.append(floor_mat)

    # Dramatic museum-grade specular lighting for 3D refractive glass ribbons
    # (Hide giant area-light discs from direct glossy mirror blobs in the floor!)
    l_top = add_area_light("ObsTop", (0.0, -1.5, 11.0), (0.0, 0.0, 3.1), energy=1250.0, size=11.0, size_y=4.0, srgb=(0.93, 0.96, 1.0))
    l_l = add_area_light("ObsRimL", (-11.0, -5.5, 6.2), (0.0, 0.0, 3.1), energy=1550.0, size=6.0, srgb=(0.66, 0.78, 1.0))
    l_r = add_area_light("ObsRimR", (10.5, 6.5, 5.8), (0.0, 0.0, 3.1), energy=1300.0, size=5.5, srgb=(1.0, 0.79, 0.66))
    l_b = add_area_light("ObsBack", (0.0, 11.0, 4.5), (0.0, 0.0, 3.0), energy=850.0, size=10.0, srgb=(0.35, 0.45, 0.68))
    for lo in (l_b,):
        lo.visible_glossy = False


def create_rounded_box(
    name: str,
    lo: Sequence[float],
    hi: Sequence[float],
    rounding: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    size = Vector(hi) - Vector(lo)
    center = (Vector(hi) + Vector(lo)) * 0.5
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = max(rounding, 0.04)
    bev.segments = 5
    bev.limit_method = "NONE"
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)
    return obj


def create_curve_tube(
    name: str,
    pts: Sequence[Sequence[float]],
    radius: float,
    mat: bpy.types.Material,
    taper_ends: bool = True,
    end_scale: float = 0.22,
    bevel_res: int = 4,
) -> bpy.types.Object | None:
    if len(pts) < 2:
        return None
    cdata = bpy.data.curves.new(name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = radius
    cdata.bevel_resolution = bevel_res
    cdata.fill_mode = "FULL"
    cdata.use_fill_caps = True

    spline = cdata.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    n = len(pts)
    for i, p in enumerate(pts):
        spline.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
        if taper_ends and n >= 4:
            u = i / (n - 1)
            # Smooth bell-taper at head/tail
            head = min(1.0, u / 0.14)
            tail = min(1.0, (1.0 - u) / 0.10)
            w = min(head, tail)
            spline.points[i].radius = end_scale + (1.0 - end_scale) * math.sqrt(max(w, 0.0))
        else:
            spline.points[i].radius = 1.0

    obj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def create_stopping_halo(
    name: str,
    loc: Sequence[float],
    radius: float,
    mat: bpy.types.Material,
    minor_radius: float = 0.0085,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_radius=max(radius, 0.18),
        minor_radius=minor_radius,
        major_segments=64,
        minor_segments=12,
        location=loc,
    )
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)
    return obj


def build_drone_prototype_mats(accent_name: str, accent_srgb: Sequence[float]):
    body = bpy.data.materials.get("LimesBodyMat") or make_principled_mat(
        "LimesBodyMat", PALETTE["porcelain"], roughness=0.22, coat=0.35
    )
    slate = bpy.data.materials.get("LimesSlateMat") or make_principled_mat(
        "LimesSlateMat", PALETTE["slate"], roughness=0.32, metallic=0.65
    )
    arm_name = f"LimesArm_{accent_name}"
    arm = bpy.data.materials.get(arm_name) or make_principled_mat(
        arm_name, accent_srgb, roughness=0.28, metallic=0.12, coat=0.35
    )
    led_name = f"LimesLed_{accent_name}"
    led = bpy.data.materials.get(led_name) or make_emissive_hairline_mat(led_name, accent_srgb, strength=4.2)
    disc_name = f"LimesDisc_{accent_name}"
    disc = bpy.data.materials.get(disc_name) or make_principled_mat(
        disc_name, tuple(0.55 + 0.45 * c for c in accent_srgb[:3]), roughness=0.18, transmission=0.82, alpha=0.40
    )
    return body, slate, arm, led, disc


def create_limes_quadrotor(
    name: str,
    loc: Sequence[float],
    vel: Sequence[float],
    accent_name: str,
    accent_srgb: Sequence[float],
    scale: float = 0.78,
) -> bpy.types.Object:
    """Clean industrial-design matte porcelain quadrotor oriented gently into its velocity vector."""
    body_mat, slate_mat, arm_mat, led_mat, disc_mat = build_drone_prototype_mats(accent_name, accent_srgb)
    parent = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(parent)
    parent.location = Vector(loc)

    # Gentle physical tilt into velocity (purely visual orientation of real 2nd-order velocity)
    v = Vector(vel)
    v_xy = Vector((v.x, v.y, 0.0))
    speed_xy = v_xy.length
    if speed_xy > 0.15:
        yaw = math.atan2(v.y, v.x)
        pitch = min(0.24, speed_xy * 0.075)
        rot = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y")
        parent.rotation_euler = rot.to_euler()
    parent.scale = (scale, scale, scale)

    def _attach(obj, mat):
        obj.parent = parent
        bpy.ops.object.shade_smooth()
        obj.data.materials.append(mat)

    # Porcelain capsule body
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.115, location=(0, 0, 0))
    body = bpy.context.active_object
    body.name = f"{name}_body"
    body.scale = (1.35, 0.88, 0.56)
    _attach(body, body_mat)

    # Subtle top crown LED dot
    bpy.ops.mesh.primitive_torus_add(major_radius=0.048, minor_radius=0.008, major_segments=28, minor_segments=8, location=(0, 0, 0.062))
    crown = bpy.context.active_object
    crown.name = f"{name}_crown"
    _attach(crown, led_mat)

    # Front optical sensor eye
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.036, location=(0.135, 0, -0.008))
    eye = bpy.context.active_object
    eye.name = f"{name}_eye"
    _attach(eye, slate_mat)

    # 4 mineral-tinted X-arms + motors + spinning translucent rotor discs + crisp slim blades
    arm_len = 0.245
    for idx, ang_deg in enumerate((42, 138, 222, 318)):
        ang = math.radians(ang_deg)
        mx, my = arm_len * math.cos(ang), arm_len * math.sin(ang)

        bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.014, depth=arm_len * 0.96, location=(0.5 * mx, 0.5 * my, 0.006))
        arm = bpy.context.active_object
        arm.name = f"{name}_arm{idx}"
        arm.rotation_euler = (0.0, math.pi / 2, ang)
        _attach(arm, arm_mat)

        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.026, depth=0.034, location=(mx, my, 0.022))
        motor = bpy.context.active_object
        motor.name = f"{name}_motor{idx}"
        _attach(motor, slate_mat)

        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.118, depth=0.0025, location=(mx, my, 0.044))
        disc = bpy.context.active_object
        disc.name = f"{name}_disc{idx}"
        _attach(disc, disc_mat)

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx, my, 0.046))
        blade = bpy.context.active_object
        blade.name = f"{name}_blade{idx}"
        blade.scale = (0.215, 0.018, 0.003)
        blade.rotation_euler = (0.0, 0.0, ang + 0.55 * idx)
        _attach(blade, arm_mat)

    # Twin sleek landing skids
    for side in (-1.0, 1.0):
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.007, depth=0.22, location=(0.0, side * 0.085, -0.095))
        skid = bpy.context.active_object
        skid.name = f"{name}_skid_{int(side)}"
        skid.rotation_euler = (0.0, math.pi / 2, 0.0)
        _attach(skid, slate_mat)

    return parent


def aim_camera(
    eye: Sequence[float],
    target: Sequence[float],
    lens_mm: float = 48.0,
    fstop: float = 5.6,
    use_dof: bool = True,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new("HeroCam")
    cdata.lens = lens_mm
    cdata.clip_start = 0.05
    cdata.clip_end = 250.0
    cam = bpy.data.objects.new("HeroCam", cdata)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(eye)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    if use_dof:
        cdata.dof.use_dof = True
        cdata.dof.focus_distance = direction.length
        cdata.dof.aperture_fstop = fstop
    bpy.context.scene.camera = cam
    return cam
