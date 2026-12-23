"""CLI entry point for HolyGrail2027 simulations and Ada-style rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
import sys
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sim", "render"], required=True)
    parser.add_argument("--scenario", nargs="+", required=True)
    parser.add_argument("--mp4", action="store_true", help="Also render MP4 preview (with --mode render)")
    parser.add_argument("--hero-frac", type=float, default=0.55)
    parser.add_argument("--stride", type=int, default=3, help="Simulation frame stride for MP4")
    args = parser.parse_args()

    if args.mode == "sim":
        from hg.sim import run_scenario
        from hg.tasks import SCENARIOS

        for name in args.scenario:
            if name not in SCENARIOS:
                raise SystemExit(f"Unknown scenario: {name}. Available: {sorted(SCENARIOS)}")
            spec = SCENARIOS[name]()
            out_npz = OUT_DIR / f"{name}.npz"
            print(f"[SIM] Running {name} (T={spec.T}s, dt={spec.dt}s, shape={spec.shape})...")
            summary = run_scenario(spec, out_npz, n_field_snaps=36)
            print("[DONE]", json.dumps(summary, ensure_ascii=False))

    elif args.mode == "render":
        from hg.render_ada import render_hero, render_mp4, render_sheet

        hero_fracs = {
            "grand_choreography": 0.42,
            "narrow_passage": 0.50,
            "ergodic_search": 0.85,
            "antipodal_swap": 0.42,
            "antipodal_swap_noswirl": 0.50,
            "dropout_join": 0.82,
        }
        sheet_fracs = {
            "grand_choreography": (0.20, 0.44, 0.69, 0.96),
            "narrow_passage": (0.04, 0.30, 0.56, 0.96),
            "ergodic_search": (0.06, 0.32, 0.64, 0.98),
            "antipodal_swap": (0.04, 0.34, 0.58, 0.96),
            "antipodal_swap_noswirl": (0.04, 0.34, 0.62, 0.96),
            "dropout_join": (0.26, 0.56, 0.72, 0.98),
            "persistent_patrol": (0.08, 0.35, 0.65, 0.96),
            "heterogeneous_dual": (0.08, 0.36, 0.68, 0.96),
            "maze_3d": (0.04, 0.30, 0.60, 0.98),
            "herding_3d": (0.04, 0.32, 0.65, 0.98),
            "narrow_passage_2nd_hocbf": (0.04, 0.30, 0.58, 0.98),
            "narrow_passage_2nd_brk": (0.04, 0.30, 0.58, 0.98),
            "crossing_2nd_hocbf": (0.04, 0.28, 0.56, 0.98),
            "crossing_2nd_brk": (0.04, 0.28, 0.56, 0.98),
            "choreography_2nd_brk": (0.20, 0.44, 0.69, 0.96),
        }
        for name in args.scenario:
            npz = OUT_DIR / f"{name}.npz"
            if not npz.exists():
                raise SystemExit(f"Missing {npz}. Run --mode sim first.")
            s_out = OUT_DIR / f"{name}_sheet.png"
            print(f"[RENDER] Sheet -> {s_out.name}")
            render_sheet(npz, s_out, fracs=sheet_fracs.get(name, (0.15, 0.40, 0.68, 0.96)))
            if args.mp4:
                h_out = OUT_DIR / f"{name}_hero.png"
                render_hero(npz, h_out, frac=hero_fracs.get(name, args.hero_frac))
                m_out = OUT_DIR / f"{name}.mp4"
                print(f"[RENDER] MP4   -> {m_out.name}")
                render_mp4(npz, m_out, fps=20, frame_stride=args.stride)
            print(f"[OK] {name}")


if __name__ == "__main__":
    main()
