"""Generate museum-grade mineral-ink & topographic contour RGBA textures from real C++20 density grids.

Instead of murky fog or rainbow heatmaps, Limes visualizes densities as:
  - Soft translucent mineral watercolor wash proportional to normalized density
  - Crisp hairline topographic contour bands (inspired by OpenAI Ada & architectural drafting plates)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "film" / "data"
TEX_DIR = ROOT / "film" / "data" / "density_tex"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def render_contour_rgba(
    grid_2d: np.ndarray,
    rgb: tuple[int, int, int],
    line_rgb: tuple[int, int, int],
    out_size: int = 512,
    n_levels: int = 6,
    max_alpha: float = 0.62,
    gamma: float = 0.78,
) -> Image.Image:
    # grid_2d is stored row-major (nx, ny) where axis 0 = X, axis 1 = Y; transpose so image X=world X, image Y=world Y
    arr = np.clip(grid_2d.T, 0.0, 1.0)
    sy = out_size / arr.shape[0]
    sx = out_size / arr.shape[1]
    up = np.clip(zoom(arr, (sy, sx), order=3), 0.0, 1.0)
    # Flip vertically because Blender UV V=0 is bottom of image
    up = np.flipud(up)

    # Soft mineral wash alpha + gentle gamma so low visited areas read cleanly on alabaster
    wash = np.power(up, gamma)
    alpha = np.clip(wash * max_alpha, 0.0, 1.0)

    # Crisp hairline topographic contour lines via level-crossing band
    gy, gx = np.gradient(up)
    grad_mag = np.hypot(gx, gy) + 1e-6
    line_mask = np.zeros_like(up)
    for k in range(1, n_levels + 1):
        lvl = k / (n_levels + 1)
        dist_px = np.abs(up - lvl) / grad_mag
        # Anti-aliased ~1.4 px hairline contour
        band = np.clip(1.0 - dist_px / 1.5, 0.0, 1.0)
        line_mask = np.maximum(line_mask, band)

    out = np.zeros((up.shape[0], up.shape[1], 4), dtype=np.float32)
    for c in range(3):
        out[..., c] = rgb[c] * (1.0 - 0.85 * line_mask) + line_rgb[c] * (0.85 * line_mask)
    out[..., 3] = np.clip(np.maximum(alpha, line_mask * (0.28 + 0.55 * wash)), 0.0, 1.0) * 255.0
    out[..., :3] = np.clip(out[..., :3], 0.0, 255.0)
    return Image.fromarray(out.astype(np.uint8), mode="RGBA")


def build_tex_sequence(json_name: str, key: str, prefix: str, rgb, line_rgb, max_alpha: float = 0.65) -> list[str]:
    data = json.loads((DATA_DIR / json_name).read_text())
    nx, ny = int(data["nx"]), int(data["ny"])
    slices = data.get(key, [])
    paths = []
    out_sub = TEX_DIR / prefix
    out_sub.mkdir(parents=True, exist_ok=True)
    for idx, flat in enumerate(slices):
        g = np.asarray(flat, dtype=np.float32).reshape(nx, ny)
        im = render_contour_rgba(g, rgb=rgb, line_rgb=line_rgb, out_size=512, n_levels=6, max_alpha=max_alpha)
        p = out_sub / f"{idx:03d}.png"
        im.save(p)
        paths.append(str(p))
    print(f"[TEX] {prefix}: {len(paths)} contours -> {out_sub}")
    return paths


def main() -> None:
    # 1. Ergodic search: Glacier Teal fading ink spreading around 2 pillars (rich mineral tone!)
    build_tex_sequence("ergodic_search.json", "rb_xy", "ergodic_rb", (38, 174, 166), (14, 102, 98), max_alpha=0.88)
    # 2. Grand choreography Act III mist / target density wash
    build_tex_sequence("grand_choreography.json", "rb_xy", "choreo_rb", (68, 84, 214), (32, 42, 146), max_alpha=0.68)
    build_tex_sequence("grand_choreography.json", "phi_xy", "choreo_phi", (226, 168, 52), (168, 112, 20), max_alpha=0.58)
    # 3. Herding: Warm Gold live pushing crescent behind flock
    build_tex_sequence("herding_3d.json", "phi_xy", "herding_phi", (228, 166, 48), (164, 102, 18), max_alpha=0.82)


if __name__ == "__main__":
    main()
