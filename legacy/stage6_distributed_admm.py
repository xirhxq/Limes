"""Stage 6: Distributed Edge-Consensus ADMM for the Coupled Analytic Stop-Curve SOCP.

Replaces Stage 5b/5c's centralized 3N-variable SLSQP solver with fully distributed,
neighbor-only message passing that solves the EXACT SAME convex SOCP:
    min  sum_i 0.5 ||a_i - a_nom_i||^2
    s.t. a_i in A_i = { ||a_i||_2 <= a_max_i, G_i a_i >= h_i }   (local ball + walls/obs)
         g_i^T a_i - g_j^T a_j >= l_e   for each active edge e = (i, j)

By introducing edge-copy variables (z_{e,i}, z_{e,j}) and scaled duals (u_{e,i}, u_{e,j})
with normalized edge rows (||g_i||^2 + ||g_j||^2 = 1) and unit penalty rho = 1.0:
  1. a-update (parallel per agent i): exact 3-var local ball (+ local wall/obs) projection
     (closed-form ball clip when no walls/obs are active!).
  2. z-update (parallel per edge e): exact 3-line closed-form halfspace projection!
  3. u-update (neighbor-only exchange of 3 floats): u += a - z.

Benchmarks K_max in {20, 50, 200} (cold-start, fixed rho=1.0) on antipodal_swap_curl,
crossing_14_a3.2, narrow_passage, and maze_3d, comparing directly against Stage 5b
centralized SLSQP.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D
from hg.tasks import (
    ScenarioSpec,
    _rot_matrix,
    make_antipodal_swap,
    make_crossing_3d_2nd,
    make_maze_3d,
    make_narrow_passage,
)
from stage4_zero_heuristic import _solve_exact_ball_qcqp, _solve_pure_neumann_poisson
from stage5_unified_socp import _compute_passivity_nom
from stage5b_stop_curve_swap import _brk_pos_and_M

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage6"
OUT.mkdir(parents=True, exist_ok=True)


def _solve_distributed_admm(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    edges: List[Tuple[int, int, np.ndarray, np.ndarray, float]],
    local_cons: List[Tuple[List[np.ndarray], List[float]]],
    rho: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, int, bool, float, float]:
    """Distributed edge-consensus ADMM.

    Returns (acc, n_iters, hit_cap, max_viol_raw_units, max_res_primal).
    Note: `max_viol_raw_units` is evaluated against the ORIGINAL unscaled rows in meters
    (exact same units as Stage 5b `viol`, except normalized rows divided by ||w||).
    Here we report normalized constraint violation (matching Stage 5b's `A @ x - l` scaling!).
    """
    N = a_nom.shape[0]

    def _proj_local(idx_i: int, tgt: np.ndarray) -> np.ndarray:
        A_rows, l_vals = local_cons[idx_i]
        ai_max = float(a_max_vec[idx_i])
        if not A_rows:
            nrm = float(np.linalg.norm(tgt))
            return tgt if nrm <= ai_max else tgt * (ai_max / nrm)
        a_p, _, _ = _solve_exact_ball_qcqp(tgt, A_rows, l_vals, ai_max)
        return a_p

    # Step 0: Each agent independently projects a_nom onto its own local set A_i
    a = np.vstack([_proj_local(i, a_nom[i]) for i in range(N)])
    M = len(edges)
    if M == 0:
        return a, 0, False, 0.0, 0.0

    # Normalize each edge row so ||gi||^2 + ||gj||^2 = 1
    ei = np.empty(M, dtype=np.int32)
    ej = np.empty(M, dtype=np.int32)
    gi = np.empty((M, 3), dtype=np.float64)
    gj = np.empty((M, 3), dtype=np.float64)
    le = np.empty(M, dtype=np.float64)
    r = 0
    for i, j, g_i, g_j, lv in edges:
        nrm = float(np.sqrt(np.dot(g_i, g_i) + np.dot(g_j, g_j)))
        if nrm <= 1e-12:
            continue
        ei[r] = i
        ej[r] = j
        gi[r] = g_i / nrm
        gj[r] = g_j / nrm
        le[r] = lv / nrm
        r += 1
    M = r
    if M == 0:
        return a, 0, False, 0.0, 0.0
    ei, ej, gi, gj, le = ei[:M], ej[:M], gi[:M], gj[:M], le[:M]

    # Fast path: zero-round check if independent local projections satisfy all pair constraints
    viol0 = le - (np.sum(gi * a[ei], axis=-1) - np.sum(gj * a[ej], axis=-1))
    if float(np.max(viol0)) <= 1e-7:
        return a, 0, False, 0.0, 0.0

    # Precompute node degrees for exact local quadratic denominator (1 + rho * deg_i)
    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, ei, 1.0)
    np.add.at(deg, ej, 1.0)
    inv_denom = 1.0 / (1.0 + rho * deg)

    zi = a[ei].copy()
    zj = a[ej].copy()
    ui = np.zeros((M, 3), dtype=np.float64)
    uj = np.zeros((M, 3), dtype=np.float64)

    n_iters = 0
    r_prim = 0.0
    hit_cap = False
    for it in range(1, max_iter + 1):
        n_iters = it
        # 1. Parallel local a-update per agent i
        rhs_sum = a_nom.copy()
        np.add.at(rhs_sum, ei, rho * (zi - ui))
        np.add.at(rhs_sum, ej, rho * (zj - uj))
        targets = rhs_sum * inv_denom[:, None]
        # Fast vectorized ball clip for agents without wall/obs constraints
        a_new = np.empty_like(a)
        for i in range(N):
            if deg[i] == 0.0 and not local_cons[i][0]:
                a_new[i] = a[i]
            elif not local_cons[i][0]:
                nrm = float(np.linalg.norm(targets[i]))
                ai_max = float(a_max_vec[i])
                a_new[i] = targets[i] if nrm <= ai_max else targets[i] * (ai_max / nrm)
            else:
                a_new[i] = _proj_local(i, targets[i])
        a = a_new

        # 2. Parallel closed-form edge z-update (exact 1-halfspace projection in R^6!)
        zi_prev = zi.copy()
        zj_prev = zj.copy()
        vi = a[ei] + ui
        vj = a[ej] + uj
        delta = np.maximum(0.0, le - (np.sum(gi * vi, axis=-1) - np.sum(gj * vj, axis=-1)))
        zi = vi + delta[:, None] * gi
        zj = vj - delta[:, None] * gj

        # 3. Neighbor-only dual update
        di = a[ei] - zi
        dj = a[ej] - zj
        ui += di
        uj += dj

        # Check Boyd primal/dual residual norms
        r_prim = float(np.sqrt(np.sum(di * di) + np.sum(dj * dj)))
        d_dual = np.zeros((N, 3), dtype=np.float64)
        np.add.at(d_dual, ei, zi - zi_prev)
        np.add.at(d_dual, ej, zj - zj_prev)
        r_dual = float(rho * np.sqrt(np.sum(d_dual * d_dual)))
        if r_prim <= tol and r_dual <= tol:
            break
    else:
        hit_cap = True

    # Honest audit against all normalized pair inequalities (and local ball already exact)
    viol_vec = le - (np.sum(gi * a[ei], axis=-1) - np.sum(gj * a[ej], axis=-1))
    max_viol = max(0.0, float(np.max(viol_vec)))
    # Also audit local wall/obs constraints
    for i in range(N):
        Ar, lv = local_cons[i]
        for row, lval in zip(Ar, lv):
            rn = float(np.linalg.norm(row))
            if rn > 1e-12:
                max_viol = max(max_viol, float((lval - np.dot(row, a[i])) / rn))
    return a, n_iters, hit_cap, max_viol, r_prim


def run_admm_scenario(
    name: str,
    spec: ScenarioSpec,
    a_max: float,
    T: float,
    shape: Tuple[int, int, int],
    max_iter: int,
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
    mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_prev: List[Optional[np.ndarray]] = [None] * n_groups

    min_pair = float("inf")
    min_obs = float("inf")
    max_viol = 0.0
    max_rprim = 0.0
    iter_hist: List[int] = []
    cap_steps = 0
    active_steps = 0
    viol_steps = 0
    t_cross_all = None

    for k in range(n_steps + 1):
        t = k * dt
        for i in range(N):
            for j in range(i + 1, N):
                min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
        obs_now = grid.eval_obstacles_sdf(pos)
        for d_arr, _ in obs_now:
            min_obs = min(min_obs, float(np.min(d_arr) - r_safe))

        if t_cross_all is None:
            if name == "narrow_passage" and int(np.sum(pos[:, 0] > 0.5)) == N:
                t_cross_all = round(t, 2)
            elif name == "maze_3d" and int(np.sum(pos[:, 0] > 2.3)) == N:
                t_cross_all = round(t, 2)

        a_nom = np.zeros_like(pos)
        for gid, gt in enumerate(spec.groups):
            idx = np.flatnonzero(gids == gid)
            phi = grid.normalize(gt.phi_fn(grid.pts, t))
            rho_f = grid.deposit_agents(pos[idx], sigma=sigma)
            rb = mems[gid].update(rho_f, float(gt.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi - rb, x0=psi_prev[gid])
            psi_prev[gid] = psi
            a_nom[idx] = _compute_passivity_nom(grid, psi, pos[idx], vel[idx], gt.flux_fn(pos[idx], t), a_max, L_dom)

        # Build pairwise edges & per-agent local constraints (EXACT same stop-curve equations as S5b!)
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

        acc, nit, hit_cap, v_k, rp = _solve_distributed_admm(a_nom, a_max_vec, edges, local_cons, rho=rho, max_iter=max_iter, tol=1e-4)
        if nit > 0:
            active_steps += 1
            iter_hist.append(nit)
        if hit_cap:
            cap_steps += 1
        if v_k > 1e-3:
            viol_steps += 1
        max_viol = max(max_viol, v_k)
        max_rprim = max(max_rprim, rp)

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
    elif name == "crossing_14_a3.2":
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
        rot = _rot_matrix(np.array([1.0, 0.25, 0.0]), np.deg2rad(16.0))
        goals = np.array([0.0, 0.0, 3.2]) - (rot @ np.stack([4.1 * np.cos(angles), 4.1 * np.sin(angles), np.zeros(N)], axis=-1).T).T
        true_gerr = round(float(np.mean(np.linalg.norm(pos - goals, axis=-1))), 3)

    row = {
        "scenario": name,
        "max_iter": max_iter,
        "rho": rho,
        "calls": n_steps + 1,
        "active_steps": active_steps,
        "mean_iter_act": round(float(np.mean(iter_hist)), 1) if iter_hist else 0.0,
        "max_iter_seen": int(np.max(iter_hist)) if iter_hist else 0,
        "cap_steps": cap_steps,
        "viol_steps_gt1e3": viol_steps,
        "max_viol": round(max_viol, 5),
        "max_rprim": round(max_rprim, 5),
        "d_min": round(min_pair, 3),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 3),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "true_gerr": true_gerr,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[ADMM] {name:20s} | K={max_iter:3d} | act={active_steps:3d} | it={row['mean_iter_act']:5.1f}/{row['max_iter_seen']:3d} (cap={cap_steps:3d}) "
        f"| viol>1e-3={viol_steps:2d} max={row['max_viol']:.5f} | d={row['d_min']:.3f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} "
        f"| cross={crossed} gerr={true_gerr} | {row['wall_s']}s",
        flush=True,
    )
    return row


def main():
    rows = []
    for name, fn, a_max, T, sh in (
        ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10)),
        ("crossing_14_a3.2", lambda: make_crossing_3d_2nd("braking"), 3.2, 16.0, (18, 18, 10)),
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (24, 24, 12)),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (24, 24, 12)),
    ):
        for K in (20, 50, 200):
            rows.append(run_admm_scenario(name, fn(), a_max, T, sh, max_iter=K, rho=1.0))
    (OUT / "stage6_admm_summary.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 6 COMPLETE] Saved", OUT / "stage6_admm_summary.json")


if __name__ == "__main__":
    main()
