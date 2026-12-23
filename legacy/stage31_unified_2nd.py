"""Stage 3.1: Unified 2nd-order dynamics across ALL tasks + portal failure phase diagram.

Compares three pure mechanisms under bounded-acceleration p_ddot = a, ||a|| <= a_max:
  1. hocbf:               standard relative-degree-2 exponential HOCBF
  2. braking:             closed-form physical braking-distance barrier h - v_c^2 / (2 a_brk)
  3. braking_congestion:  braking barrier + fluid forward-crowding mobility throttling
No gamma* margin feedback and no Backup-CBF rollout are used anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import BoxObstacle
from hg.sim import run_scenario
from hg.tasks import (
    make_dropout_join,
    make_grand_choreography,
    make_herding_3d,
    make_heterogeneous_dual,
    make_maze_3d,
    make_narrow_passage,
    make_persistent_patrol,
)

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage31"
OUT.mkdir(parents=True, exist_ok=True)


def run_unified_2nd_tasks() -> List[Dict]:
    """Run all core 3D tasks under unified 2nd-order bounded-acceleration dynamics."""
    builders = [
        ("persistent_patrol_2nd", make_persistent_patrol, "braking", 4.5, 3.2),
        ("heterogeneous_dual_2nd", make_heterogeneous_dual, "braking", 5.0, 3.6),
        ("maze_3d_2nd_hocbf", make_maze_3d, "hocbf", 4.5, 3.2),
        ("maze_3d_2nd_brk", make_maze_3d, "braking", 4.5, 3.2),
        ("maze_3d_2nd_brk_cong", make_maze_3d, "braking", 4.5, 3.2),
        ("herding_3d_2nd", make_herding_3d, "braking", 5.0, 3.4),
        ("dropout_join_2nd", make_dropout_join, "braking", 4.5, 3.0),
        ("choreography_2nd_hocbf", make_grand_choreography, "hocbf", 5.0, 3.4),
    ]
    results = []
    for name, fn, cbf_form, a_max, u_max in builders:
        spec = fn()
        spec.name = name
        spec.cbf.dynamics = "second_order"
        spec.cbf.cbf_form = cbf_form
        spec.cbf.a_max = a_max
        spec.cbf.u_max = u_max
        spec.cbf.k_v = 2.5
        spec.cbf.hocbf_lam1 = 1.6
        spec.cbf.hocbf_lam2 = 1.6
        spec.cbf.brk_alpha = 1.8
        spec.cbf.brk_pair_frac = 0.55
        spec.cbf.brk_obs_frac = 0.85
        if name.endswith("_cong"):
            spec.cbf.congestion_gain = 1.35
        print(f"[3.1 TASK] {name} (a_max={a_max}, {cbf_form}, cong={spec.cbf.congestion_gain})...", flush=True)
        res = run_scenario(spec, OUT / f"{name}.npz", n_field_snaps=16)
        results.append(res)
        print("  ->", json.dumps(res), flush=True)
    return results


def _make_portal_cell(a_max: float, half_w: float, mode: str):
    spec = make_narrow_passage()
    spec.shape = (24, 24, 12)  # isotropic 0.5 m grid for fast clean 27-cell sweep
    spec.obstacles = [
        BoxObstacle(lo=(-0.45, -6.0, 0.0), hi=(0.45, -half_w, 6.4), rounding=0.10),
        BoxObstacle(lo=(-0.45, half_w, 0.0), hi=(0.45, 6.0, 6.4), rounding=0.10),
        BoxObstacle(lo=(-0.45, -half_w, 4.35), hi=(0.45, half_w, 6.4), rounding=0.10),
    ]
    spec.T = 18.0
    spec.dt = 0.04
    spec.cbf.dynamics = "second_order"
    spec.cbf.a_max = a_max
    spec.cbf.u_max = 3.2
    spec.cbf.k_v = 2.6
    spec.cbf.hocbf_lam1 = 1.6
    spec.cbf.hocbf_lam2 = 1.6
    spec.cbf.brk_alpha = 1.8
    spec.cbf.brk_pair_frac = 0.55
    spec.cbf.brk_obs_frac = 0.85
    if mode == "hocbf":
        spec.cbf.cbf_form = "hocbf"
    elif mode == "braking":
        spec.cbf.cbf_form = "braking"
    elif mode == "braking_cong":
        spec.cbf.cbf_form = "braking"
        spec.cbf.congestion_gain = 1.5
    spec.name = f"portal_a{a_max:.1f}_w{half_w:.2f}_{mode}"
    return spec


def run_phase_diagram() -> List[Dict]:
    a_vals = [2.0, 3.0, 4.5]
    hw_vals = [0.75, 1.05, 1.40]  # full doorway width = 1.5, 2.1, 2.8 m
    modes = ["hocbf", "braking", "braking_cong"]
    rows = []
    for mode in modes:
        for a_max in a_vals:
            for hw in hw_vals:
                spec = _make_portal_cell(a_max, hw, mode)
                print(f"[3.1 PHASE] {spec.name}...", flush=True)
                res = run_scenario(spec, OUT / f"{spec.name}.npz", n_field_snaps=4)
                res["a_max"] = a_max
                res["portal_width"] = round(2.0 * hw, 2)
                res["mode"] = mode
                rows.append(res)
                print(
                    f"  crossed={res['crossed']}  infeas={res['qp_infeas_events']}  "
                    f"d_min={res['min_pair_dist_m']:.2f}  obs={res['min_obs_clear_m']:.2f}",
                    flush=True,
                )

    # Render minimal editorial phase diagram (no clutter)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=150, facecolor="#F5F4EF")
    mode_titles = {"hocbf": "HOCBF", "braking": "Braking CBF", "braking_cong": "Braking + Congestion"}
    for ax, mode in zip(axes, modes):
        mat = np.zeros((len(a_vals), len(hw_vals)))
        labels = [[""] * len(hw_vals) for _ in a_vals]
        for r in rows:
            if r["mode"] != mode:
                continue
            ia = a_vals.index(r["a_max"])
            iw = hw_vals.index(round(r["portal_width"] / 2.0, 2))
            mat[ia, iw] = np.log1p(r["qp_infeas_events"])
            labels[ia][iw] = f"{r['qp_infeas_events']}\n{r['crossed']}\n{r['min_pair_dist_m']:.2f}m"
        im = ax.imshow(mat, origin="lower", cmap="RdYlGn_r", vmin=0.0, vmax=np.log1p(80), aspect="auto")
        ax.set_xticks(range(len(hw_vals)))
        ax.set_xticklabels([f"{2*w:.1f} m" for w in hw_vals], fontsize=8.5)
        ax.set_yticks(range(len(a_vals)))
        ax.set_yticklabels([f"{a:.1f}" for a in a_vals], fontsize=8.5)
        ax.set_xlabel("Portal width", fontsize=9)
        if mode == "hocbf":
            ax.set_ylabel(r"$a_{\max}$ (m/s$^2$)", fontsize=9)
        ax.set_title(mode_titles[mode], fontsize=10.5, fontweight="bold", color="#1B2130")
        for ia in range(len(a_vals)):
            for iw in range(len(hw_vals)):
                ax.text(iw, ia, labels[ia][iw], ha="center", va="center", fontsize=7.6, color="#1B2130", family="monospace")
        ax.set_facecolor("#F5F4EF")
    fig.suptitle("2nd-Order Portal Sweep: infeasible QPs / crossed / min pair dist", fontsize=11, fontweight="bold", color="#1B2130", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "stage31_phase_diagram.png", facecolor="#F5F4EF", dpi=150)
    plt.close(fig)
    return rows


def main():
    task_res = run_unified_2nd_tasks()
    phase_res = run_phase_diagram()
    summary = {"tasks": task_res, "phase": phase_res}
    (OUT / "stage31_summary.json").write_text(json.dumps(summary, indent=2))
    print("[3.1 COMPLETE] Saved", OUT / "stage31_summary.json")


if __name__ == "__main__":
    main()
