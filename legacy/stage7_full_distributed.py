"""Stage 7: End-to-End Fully Distributed Zero-Heuristic Prototype (Gossip PDE + ADMM Stop-Curve SOCP).

Zero central server anywhere in the control loop:
  1. Each UAV i maintains ONLY its own visited-density belief `rho_bar_i` (depositing only p_i)
     and runs 1-hop synchronous Gossip averaging over neighbors within finite `R_comm`.
  2. Each UAV i solves its OWN local pure Neumann Poisson PDE `-Delta psi_i = phi_tilde - rho_bar_i`
     and computes its local passivity nominal acceleration `a_nom_i`.
  3. Safety filtering runs Distributed Edge-Consensus ADMM (`rho = 1.0`, cold-start, `K_max = 200`)
     using ONLY edges `(i, j)` within `R_comm` (honestly logging any `missed_pairs` whose braking
     reach exceeded `R_comm`, and any `cap_steps` / residual violations).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.tasks import (
    ScenarioSpec,
    _rot_matrix,
    make_antipodal_swap,
    make_ergodic_search,
    make_maze_3d,
    make_narrow_passage,
)
from stage33_distributed_and_conn import _graph_stats
from stage4_zero_heuristic import _solve_pure_neumann_poisson
from stage5_unified_socp import _compute_passivity_nom
from stage5b_stop_curve_swap import _brk_pos_and_M
from stage6_distributed_admm import _solve_distributed_admm

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage7"
OUT.mkdir(parents=True, exist_ok=True)


def run_full_distributed(
    name: str,
    spec: ScenarioSpec,
    a_max: float,
    T: float,
    shape: Tuple[int, int, int],
    R_comm: float,
    max_iter: int = 200,
    rho: float = 1.0,
    n_samples: int = 13,
) -> Dict:
    t0 = time.perf_counter()
    spec.shape = shape
    dt = 0.04
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    n_steps = int(round(T / dt))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    gids = np.asarray(spec.init_group_ids, dtype=np.int32)
    n_groups = len(spec.groups)
    per_agent_task = n_groups == N

    # Evaluation-only global memory for measuring true global ergodic error E
    global_mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_glob_prev: List[Optional[np.ndarray]] = [None] * n_groups

    # Fully local per-agent memory & potential state
    local_mems = [ForgettingMemory(grid) for _ in range(N)]
    psi_local_prev: List[Optional[np.ndarray]] = [None] * N

    min_pair = float("inf")
    min_obs = float("inf")
    max_viol = 0.0
    iter_hist: List[int] = []
    cap_steps = 0
    active_steps = 0
    viol_steps = 0
    missed_pairs = 0
    degs, comps = [], []
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    t_cross_all = None

    for k in range(n_steps + 1):
        t = k * dt
        for i in range(N):
            for j in range(i + 1, N):
                min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
        for d_arr, _ in grid.eval_obstacles_sdf(pos):
            min_obs = min(min_obs, float(np.min(d_arr) - r_safe))

        if t_cross_all is None:
            if name == "narrow_passage" and int(np.sum(pos[:, 0] > 0.5)) == N:
                t_cross_all = round(t, 2)
            elif name == "maze_3d" and int(np.sum(pos[:, 0] > 2.3)) == N:
                t_cross_all = round(t, 2)

        # Global evaluation oracle (NOT fed into any controller!)
        E_tot = 0.0
        phi_cache = []
        lam_cache = []
        for gid, gt in enumerate(spec.groups):
            idx = np.flatnonzero(gids == gid)
            phi_t = grid.normalize(gt.phi_fn(grid.pts, t))
            lam_t = float(gt.lam_fn(t))
            phi_cache.append(phi_t)
            lam_cache.append(lam_t)
            rb_g = global_mems[gid].update(grid.deposit_agents(pos[idx], sigma=sigma), lam_t, dt)
            psi_g = _solve_pure_neumann_poisson(grid, phi_t - rb_g, x0=psi_glob_prev[gid])
            psi_glob_prev[gid] = psi_g
            E_tot += compute_ergodic_energy(grid, phi_t, rb_g, psi_g)
        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg
        E_min = min(E_min, E_avg)

        # 1. Local communication graph over R_comm
        avg_deg, n_comp, adj = _graph_stats(pos, R_comm)
        degs.append(avg_deg)
        comps.append(n_comp)

        # 2. Local memory update (self-deposit only) + 1-hop synchronous Gossip within SAME group
        for i in range(N):
            gid = int(gids[i])
            rho_i = grid.deposit_agents(pos[i : i + 1], sigma=sigma)
            local_mems[i].update(rho_i, lam_cache[gid], dt)
        if not per_agent_task:
            new_rbs = []
            for i in range(N):
                gid = int(gids[i])
                nbrs = [int(j) for j in np.flatnonzero(adj[i]) if int(gids[j]) == gid]
                acc_rb = local_mems[i].rho_bar.copy()
                for j in nbrs:
                    acc_rb += local_mems[j].rho_bar
                new_rbs.append(acc_rb / float(1 + len(nbrs)))
            for i in range(N):
                local_mems[i].rho_bar = new_rbs[i]

        # 3. Each UAV solves its OWN local Neumann Poisson PDE & nominal acc
        a_nom = np.zeros_like(pos)
        for i in range(N):
            gid = int(gids[i])
            psi_i = _solve_pure_neumann_poisson(grid, phi_cache[gid] - local_mems[i].rho_bar, x0=psi_local_prev[i])
            psi_local_prev[i] = psi_i
            vf_i = spec.groups[gid].flux_fn(pos[i : i + 1], t)
            a_nom[i] = _compute_passivity_nom(grid, psi_i, pos[i : i + 1], vel[i : i + 1], vf_i, a_max, L_dom)[0]

        # 4. Build ADMM pairwise edges ONLY for neighbors within R_comm (audit any missed pairs!)
        t_stops = np.linalg.norm(vel, axis=-1) / a_max_vec
        edges: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
        local_cons: List[Tuple[List[np.ndarray], List[float]]] = [([], []) for _ in range(N)]

        for i in range(N):
            for j in range(i + 1, N):
                t_max = max(float(t_stops[i]), float(t_stops[j]))
                d_now = float(np.linalg.norm(pos[i] - pos[j]))
                reach = float((np.linalg.norm(vel[i]) + np.linalg.norm(vel[j])) * t_max + 0.5 * (a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt))
                if d_now > d_safe + reach + 0.25:
                    continue
                if not adj[i, j]:
                    missed_pairs += 1
                    continue
                ts = np.array([0.0], dtype=np.float64) if t_max < 1e-6 else np.linspace(0.0, t_max, n_samples)
                pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
                pbj, Mj = _brk_pos_and_M(pos[j], vel[j], float(a_max_vec[j]), dt, ts)
                diff = pbi - pbj
                dists = np.linalg.norm(diff, axis=-1)
                check_idxs = {int(np.argmin(dists))}
                if dists[0] < d_safe + 0.35:
                    check_idxs.add(0)
                if dists[-1] < d_safe + 0.35:
                    check_idxs.add(len(ts) - 1)
                for m in check_idxs:
                    dm = float(dists[m])
                    if dm > d_safe + 2.0 * float(a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt) + 0.2:
                        continue
                    nm = diff[m] / max(dm, 1e-8)
                    edges.append((i, j, nm @ Mi[m], nm @ Mj[m], d_safe - dm))

        for i in range(N):
            ti = float(t_stops[i])
            ts = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, n_samples)
            pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
            for d_arr, g_arr in grid.eval_obstacles_sdf(pbi):
                m = int(np.argmin(d_arr))
                dm = float(d_arr[m])
                if dm > r_safe + 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                    continue
                local_cons[i][0].append(g_arr[m] @ Mi[m])
                local_cons[i][1].append(r_safe - dm)
            for ax in range(3):
                for sgn, bval in ((1.0, grid.lo[ax] + r_safe), (-1.0, grid.hi[ax] - r_safe)):
                    hs = sgn * (pbi[:, ax] - bval)
                    m = int(np.argmin(hs))
                    hm = float(hs[m])
                    if hm > 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                        continue
                    e = np.zeros(3)
                    e[ax] = sgn
                    local_cons[i][0].append(e @ Mi[m])
                    local_cons[i][1].append(-hm)

        acc, nit, hit_cap, v_k, _ = _solve_distributed_admm(a_nom, a_max_vec, edges, local_cons, rho=rho, max_iter=max_iter, tol=1e-4)
        if nit > 0:
            active_steps += 1
            iter_hist.append(nit)
        if hit_cap:
            cap_steps += 1
        if v_k > 1e-3:
            viol_steps += 1
        max_viol = max(max_viol, v_k)

        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    crossed = None
    if name == "narrow_passage":
        crossed = f"{int(np.sum(pos[:, 0] > 0.5))}/{N}"
    elif name == "maze_3d":
        crossed = f"{int(np.sum(pos[:, 0] > 2.3))}/{N}"

    true_gerr = None
    if name == "antipodal_swap_curl":
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
        rot = _rot_matrix(np.array([1.0, 0.3, 0.0]), np.deg2rad(18.0))
        goals = np.array([0.0, 0.0, 3.2]) - (rot @ np.stack([3.8 * np.cos(angles), 3.8 * np.sin(angles), np.zeros(N)], axis=-1).T).T
        true_gerr = round(float(np.mean(np.linalg.norm(pos - goals, axis=-1))), 3)

    row = {
        "scenario": name,
        "R_comm": R_comm,
        "shape": list(shape),
        "calls": n_steps + 1,
        "avg_deg": round(float(np.mean(degs)), 2),
        "max_comps": int(np.max(comps)),
        "mean_comps": round(float(np.mean(comps)), 2),
        "missed_pairs": missed_pairs,
        "active_steps": active_steps,
        "mean_iter_act": round(float(np.mean(iter_hist)), 1) if iter_hist else 0.0,
        "max_iter_seen": int(np.max(iter_hist)) if iter_hist else 0,
        "cap_steps": cap_steps,
        "viol_steps_gt1e3": viol_steps,
        "max_viol": round(max_viol, 5),
        "d_min": round(min_pair, 3),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 3),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "true_gerr": true_gerr,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[S7] {name:20s} | R={R_comm:.1f} | deg={row['avg_deg']:4.1f} comps={row['max_comps']}/{row['mean_comps']:.2f} "
        f"| miss={missed_pairs:3d} | act={active_steps:3d} it={row['mean_iter_act']:5.1f} (cap={cap_steps:2d}) "
        f"| viol>1e-3={viol_steps:2d} max={row['max_viol']:.5f} | d={row['d_min']:.3f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} "
        f"| E={row['E_init']:.4f}->{row['E_final']:.5f} | cross={crossed} gerr={true_gerr} | {row['wall_s']}s",
        flush=True,
    )
    return row


def main():
    rows = [
        run_full_distributed("ergodic_search", make_ergodic_search(), 4.5, 20.0, (18, 18, 10), R_comm=2.5),
        run_full_distributed("ergodic_search", make_ergodic_search(), 4.5, 20.0, (18, 18, 10), R_comm=4.0),
        run_full_distributed("ergodic_search", make_ergodic_search(), 4.5, 20.0, (18, 18, 10), R_comm=6.0),
        run_full_distributed("narrow_passage", make_narrow_passage(), 4.5, 20.0, (18, 18, 10), R_comm=4.0),
        run_full_distributed("maze_3d", make_maze_3d(), 4.5, 28.0, (18, 18, 10), R_comm=4.5),
        run_full_distributed("antipodal_swap_curl", make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10), R_comm=4.0),
    ]
    (OUT / "stage7_full_distributed.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 7 COMPLETE] Saved", OUT / "stage7_full_distributed.json")


if __name__ == "__main__":
    main()
