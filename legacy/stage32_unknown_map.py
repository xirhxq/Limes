"""Stage 3.2: Unknown-environment online Neumann PDE mapping (2nd-order dynamics).

Agents start with an EMPTY belief map (known_free = True everywhere).
With finite spherical sensor radius R_sens:
  - Occupied voxels discovered within R_sens of any UAV are carved out of known_free,
    triggering an immediate rebuild of the masked Neumann Laplacian (d_n psi = 0).
  - The CBF obstacle filter sees true obstacle faces only once within R_sens (lidar-like).
Compares R_sens in {2.0, 3.0, 4.5, inf} on the 3D S-baffle climb maze under 2nd-order braking CBF.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.cbf import solve_single_agent_cbf_qp
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.sim import _clip_norm, _sat_norm
from hg.tasks import make_maze_3d

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage32"
OUT.mkdir(parents=True, exist_ok=True)


def run_unknown_maze(R_sens: float) -> Dict:
    t0 = time.perf_counter()
    spec = make_maze_3d()
    spec.shape = (24, 24, 12)
    spec.T = 30.0
    spec.dt = 0.05
    spec.cbf.dynamics = "second_order"
    spec.cbf.cbf_form = "braking"
    spec.cbf.a_max = 4.5
    spec.cbf.u_max = 3.2
    spec.cbf.k_v = 2.5
    spec.cbf.brk_alpha = 1.8
    spec.cbf.brk_pair_frac = 0.55
    spec.cbf.brk_obs_frac = 0.85

    # Ground-truth obstacle geometry
    true_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    true_free = true_grid.free
    n_true_occ = int(np.sum(~true_free))

    # Belief map starts EMPTY (if finite R_sens) or oracle (if inf)
    oracle = not np.isfinite(R_sens)
    known_occ = (~true_free).copy() if oracle else np.zeros_like(true_free, dtype=bool)
    belief_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=[])
    if oracle:
        belief_grid.free = true_free.copy()
        belief_grid.free_idx = np.flatnonzero(belief_grid.free)
        belief_grid.n_free = int(belief_grid.free_idx.size)
        belief_grid.node_id = np.full(spec.shape, -1, dtype=np.int32)
        belief_grid.node_id[belief_grid.free] = np.arange(belief_grid.n_free, dtype=np.int32)
        belief_grid.free_pts = belief_grid.pts[belief_grid.free]
        belief_grid._L = belief_grid._build_neumann_laplacian()
        belief_grid._op_cache.clear()

    def _rebuild_belief_operator(new_occ: np.ndarray, psi_old: np.ndarray | None):
        belief_grid.free = ~new_occ
        belief_grid.free_idx = np.flatnonzero(belief_grid.free)
        belief_grid.n_free = int(belief_grid.free_idx.size)
        belief_grid.node_id = np.full(spec.shape, -1, dtype=np.int32)
        belief_grid.node_id[belief_grid.free] = np.arange(belief_grid.n_free, dtype=np.int32)
        belief_grid.free_pts = belief_grid.pts[belief_grid.free]
        belief_grid._L = belief_grid._build_neumann_laplacian()
        belief_grid._op_cache.clear()
        if psi_old is not None:
            psi_new = psi_old.copy()
            psi_new[~belief_grid.free] = 0.0
            return psi_new
        return None

    gtask = spec.groups[0]
    n_steps = int(round(spec.T / spec.dt))
    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    mem = ForgettingMemory(belief_grid)
    psi_prev = None

    rebuilds = 0
    infeas_events = 0
    min_pair = float("inf")
    min_obs = float("inf")
    crossed_hist = []
    disc_hist = []
    t_hist = []
    E_hist = []
    pos_snaps = []

    pts_flat = belief_grid.pts.reshape(-1, 3)
    true_occ_flat = (~true_free).ravel()

    for k in range(n_steps + 1):
        t = k * spec.dt
        # Sense & discover occupied voxels within R_sens of any UAV
        if not oracle:
            new_disc = np.zeros_like(true_occ_flat, dtype=bool)
            for i in range(N):
                d2 = np.sum((pts_flat - pos[i]) ** 2, axis=-1)
                new_disc |= (d2 <= R_sens * R_sens) & true_occ_flat
            new_disc_3d = new_disc.reshape(spec.shape)
            added = new_disc_3d & (~known_occ)
            if np.any(added):
                known_occ |= added
                psi_prev = _rebuild_belief_operator(known_occ, psi_prev)
                rebuilds += 1

        # Evaluate task potential on CURRENT belief map (Neumann BC on discovered walls!)
        phi_tilde = belief_grid.normalize(gtask.phi_fn(belief_grid.pts, t))
        rho = belief_grid.deposit_agents(pos, sigma=gtask.sigma)
        rho_bar = mem.update(rho, float(gtask.lam_fn(t)), spec.dt)
        psi = belief_grid.solve_potential(phi_tilde - rho_bar, kappa=gtask.kappa, D=gtask.D, x0=psi_prev)
        psi_prev = psi
        grad_psi = belief_grid.gradient_grid(psi)
        E_val = compute_ergodic_energy(belief_grid, phi_tilde, rho_bar, psi)

        vol_scale = belief_grid.n_free * belief_grid.dV
        g_samp = belief_grid.sample_vector_field(grad_psi, pos)
        u_nom = _clip_norm(_sat_norm((gtask.k_f * vol_scale) * g_samp, spec.cbf.u_max), spec.cbf.u_max)

        # Lidar-like obstacle sensing for CBF filter: only true obstacles within R_sens (always recorded for safety audit)
        true_obs_sdf = true_grid.eval_obstacles_sdf(pos)
        if oracle:
            cbf_obs_sdf = true_obs_sdf
        else:
            cbf_obs_sdf = []
            for d_arr, g_arr in true_obs_sdf:
                d_masked = np.where(d_arr <= R_sens, d_arr, 1e6)
                cbf_obs_sdf.append((d_masked, g_arr))

        acc = np.zeros_like(pos)
        for i in range(N):
            # Evaluate true obstacle clearance for honest audit
            for d_arr, _ in true_obs_sdf:
                min_obs = min(min_obs, float(d_arr[i] - spec.cbf.r_safe))
            a_i, info = solve_single_agent_cbf_qp(i, pos, u_nom[i], true_grid, spec.cbf, cbf_obs_sdf, velocities=vel)
            acc[i] = a_i
            if info["infeasible"]:
                infeas_events += 1
            min_pair = min(min_pair, info["min_pair_dist"])

        crossed = int(np.sum(pos[:, 0] > 2.3))
        disc_frac = float(np.sum(known_occ)) / max(n_true_occ, 1)
        t_hist.append(t)
        crossed_hist.append(crossed)
        disc_hist.append(disc_frac)
        E_hist.append(E_val)
        if k % 20 == 0 or k == n_steps:
            pos_snaps.append(pos.copy())

        if k < n_steps:
            v_next = vel + spec.dt * acc
            pos = pos + spec.dt * vel + 0.5 * (spec.dt ** 2) * acc
            vel = v_next

    tag = "oracle" if oracle else f"R{R_sens:.1f}"
    res = {
        "tag": tag,
        "R_sens": None if oracle else R_sens,
        "crossed": f"{crossed_hist[-1]}/{N}",
        "discovered_pct": round(100.0 * disc_hist[-1], 1),
        "rebuilds": rebuilds,
        "qp_infeas": infeas_events,
        "d_min": round(min_pair, 3),
        "d_safe": spec.cbf.d_safe,
        "obs_min": round(min_obs, 3),
        "E_final": round(float(E_hist[-1]), 5),
        "wall_s": round(time.perf_counter() - t0, 2),
        "t": t_hist,
        "crossed_hist": crossed_hist,
        "disc_hist": disc_hist,
    }
    print(f"[3.2] {tag:6s} | crossed={res['crossed']} | disc={res['discovered_pct']:5.1f}% | rebuilds={rebuilds:3d} | infeas={infeas_events:3d} | d_min={res['d_min']:.2f} | obs={res['obs_min']:.2f} | E={res['E_final']:.5f} | {res['wall_s']:.1f}s", flush=True)
    return res


def main():
    rows = [run_unknown_maze(r) for r in (2.0, 3.0, 4.5, float("inf"))]
    compact = [{k: v for k, v in r.items() if k not in ("t", "crossed_hist", "disc_hist")} for r in rows]
    (OUT / "stage32_summary.json").write_text(json.dumps(compact, indent=2))

    # Minimal comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150, facecolor="#F5F4EF")
    colors = ["#CF4E6E", "#D9722A", "#3B58CC", "#1D9477"]
    for r, c in zip(rows, colors):
        lbl = f"R_sens = {r['R_sens']:.1f} m" if r["R_sens"] is not None else "Oracle (∞)"
        axes[0].plot(r["t"], r["crossed_hist"], lw=2.0, color=c, label=lbl)
        axes[1].plot(r["t"], [100.0 * x for x in r["disc_hist"]], lw=2.0, color=c, label=lbl)
    for ax in axes:
        ax.set_facecolor("#F5F4EF")
        ax.grid(True, color="#D5DAE4", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("t (s)", fontsize=9)
    axes[0].set_ylabel("Crossed UAVs (/12)", fontsize=9)
    axes[0].set_ylim(-0.3, 12.6)
    axes[1].set_ylabel("Discovered obstacle voxels (%)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Stage 3.2: Unknown 3D S-Baffle Maze (2nd-Order Braking CBF)", fontsize=10.5, fontweight="bold", color="#1B2130")
    fig.tight_layout()
    fig.savefig(OUT / "stage32_unknown_maze.png", facecolor="#F5F4EF", dpi=150)
    plt.close(fig)
    print("[3.2 COMPLETE] Saved", OUT / "stage32_summary.json")


if __name__ == "__main__":
    main()
