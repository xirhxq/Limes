"""Stage 7b: Controlled Root-Cause Diagnostics for Stage 7 `narrow_passage` Violations.

Zero heuristic tuning, zero modification of existing scripts. Reproduces the exact Stage 7
`narrow_passage` failure (`R_comm=4.0`, grid `(18, 18, 10)`), dumps full state and
feasibility diagnostics at the first violation / negative obstacle clearance / cap steps,
and runs a controlled ablation matrix separating:
  - grid shape: (18, 18, 10) vs (24, 24, 12)
  - R_comm (both Gossip and ADMM edge cutoff): 4.0 vs 6.0 vs inf
  - memory mode: local 1-hop Gossip (lam=80) vs global rho_bar (holding ADMM edges fixed)
    plus the cross-check (Gossip R=4.0 + global ADMM edges)
  - ADMM max_iter: 200 vs 600 (automatically executed for any config with cap_steps > 0)

Outputs: outputs/stage7/stage7b_narrow_diag.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.tasks import make_narrow_passage
from stage33_distributed_and_conn import _graph_stats
from stage4_zero_heuristic import _solve_exact_ball_qcqp, _solve_pure_neumann_poisson
from stage5_unified_socp import _compute_passivity_nom
from stage5b_stop_curve_swap import _brk_pos_and_M, _solve_general_coupled_ball_socp
from stage6_distributed_admm import _solve_distributed_admm

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "stage7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "stage7b_narrow_diag.json"


def _r_label(r: float) -> str:
    return "inf" if math.isinf(r) else f"{r:.1f}"


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def _grid_portal_summary(shape: Tuple[int, int, int]) -> Dict:
    spec = make_narrow_passage()
    spec.shape = shape
    grid = Grid3D(bounds=spec.bounds, shape=shape, obstacles=spec.obstacles)
    L_dom = float((grid.n_free * grid.dV) ** (1.0 / 3.0))
    wall_x_mask = (grid.xs >= -0.45) & (grid.xs <= 0.45)
    wall_x_indices = np.flatnonzero(wall_x_mask)
    portal_slices = {}
    for ix in wall_x_indices:
        slice_free = grid.free[ix]
        ys_free = grid.ys[np.any(slice_free, axis=1)]
        zs_free = grid.zs[np.any(slice_free, axis=0)]
        portal_slices[f"x={grid.xs[ix]:.4f}"] = {
            "free_voxels": int(np.sum(slice_free)),
            "y_free_range": [round(float(ys_free[0]), 4), round(float(ys_free[-1]), 4)] if ys_free.size else [],
            "z_free_range": [round(float(zs_free[0]), 4), round(float(zs_free[-1]), 4)] if zs_free.size else [],
        }
    return {
        "shape": list(shape),
        "dx": round(float(grid.dx), 5),
        "dy": round(float(grid.dy), 5),
        "dz": round(float(grid.dz), 5),
        "dV": round(float(grid.dV), 6),
        "n_free": int(grid.n_free),
        "L_dom": round(L_dom, 5),
        "wall_x_voxels": portal_slices,
    }


def _describe_local_cons_and_rows(
    i: int,
    pos_i: np.ndarray,
    vel_i: np.ndarray,
    a_nom_i: np.ndarray,
    a_acc_i: np.ndarray,
    a_max_i: float,
    dt: float,
    r_safe: float,
    grid: Grid3D,
    local_meta: List[Dict],
    local_rows: List[np.ndarray],
    local_lvals: List[float],
) -> Dict:
    ti = float(np.linalg.norm(vel_i) / a_max_i)
    ts = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.array([0.0, ti], dtype=np.float64)
    pbi, _ = _brk_pos_and_M(pos_i, vel_i, a_max_i, dt, ts)
    obs_now = grid.eval_obstacles_sdf(pos_i[None, :])
    obs_clear_now = [round(float(d[0] - r_safe), 6) for d, _ in obs_now]
    obs_clear_brk_min = [round(float(np.min(d) - r_safe), 6) for d, _ in grid.eval_obstacles_sdf(pbi)]
    wall_clear_now = {}
    for ax, ax_name in enumerate(("x", "y", "z")):
        wall_clear_now[f"{ax_name}_lo"] = round(float(pos_i[ax] - (grid.lo[ax] + r_safe)), 6)
        wall_clear_now[f"{ax_name}_hi"] = round(float((grid.hi[ax] - r_safe) - pos_i[ax]), 6)

    a_loc, loc_infeas, loc_viol = _solve_exact_ball_qcqp(a_nom_i, local_rows, local_lvals, a_max_i)
    vn = float(np.linalg.norm(vel_i))
    a_brk_i = (-a_max_i * vel_i / vn) if vn > 1e-8 else np.zeros(3, dtype=np.float64)

    rows_detail = []
    for meta, row, lval in zip(local_meta, local_rows, local_lvals):
        rn = float(np.linalg.norm(row))
        viol_acc = float((lval - np.dot(row, a_acc_i)) / rn) if rn > 1e-12 else 0.0
        viol_loc = float((lval - np.dot(row, a_loc)) / rn) if rn > 1e-12 else 0.0
        viol_brk = float((lval - np.dot(row, a_brk_i)) / rn) if rn > 1e-12 else 0.0
        req_norm_l = float(lval / rn) if rn > 1e-12 else 0.0
        rows_detail.append(
            {
                **meta,
                "row_raw": [round(float(v), 6) for v in row],
                "row_norm": round(rn, 6),
                "l_raw": round(float(lval), 6),
                "l_normalized": round(req_norm_l, 6),
                "req_exceeds_a_max": bool(req_norm_l > a_max_i),
                "viol_at_admm_acc_norm": round(viol_acc, 6),
                "viol_at_local_proj_norm": round(viol_loc, 6),
                "viol_at_a_brk_norm": round(viol_brk, 6),
            }
        )

    return {
        "agent": int(i),
        "pos": [round(float(v), 6) for v in pos_i],
        "vel": [round(float(v), 6) for v in vel_i],
        "speed": round(vn, 6),
        "t_stop": round(ti, 6),
        "a_nom": [round(float(v), 6) for v in a_nom_i],
        "a_nom_norm": round(float(np.linalg.norm(a_nom_i)), 6),
        "a_admm": [round(float(v), 6) for v in a_acc_i],
        "a_admm_norm": round(float(np.linalg.norm(a_acc_i)), 6),
        "a_brk": [round(float(v), 6) for v in a_brk_i],
        "obs_clear_now": obs_clear_now,
        "obs_clear_brk_min": obs_clear_brk_min,
        "wall_clear_now": wall_clear_now,
        "local_cons_count": len(local_rows),
        "local_cons_infeasible_before_admm": bool(loc_infeas),
        "local_cons_min_viol_before_admm": round(float(loc_viol), 6),
        "local_proj_sol": [round(float(v), 6) for v in a_loc],
        "local_cons_rows": rows_detail,
    }


def _recompute_r_dual_and_details(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    edges: List[Tuple[int, int, np.ndarray, np.ndarray, float]],
    local_cons: List[Tuple[List[np.ndarray], List[float]]],
    acc: np.ndarray,
) -> Dict:
    edge_viols = []
    for idx_e, (i, j, gi, gj, lv) in enumerate(edges):
        nrm = float(np.sqrt(np.dot(gi, gi) + np.dot(gj, gj)))
        if nrm <= 1e-12:
            continue
        viol_n = float((lv - (np.dot(gi, acc[i]) - np.dot(gj, acc[j]))) / nrm)
        edge_viols.append((viol_n, idx_e, i, j, lv, nrm))
    edge_viols.sort(key=lambda x: x[0], reverse=True)

    loc_viols = []
    for i, (Ar, lv) in enumerate(local_cons):
        for r_idx, (row, lval) in enumerate(zip(Ar, lv)):
            rn = float(np.linalg.norm(row))
            if rn <= 1e-12:
                continue
            viol_n = float((lval - np.dot(row, acc[i])) / rn)
            loc_viols.append((viol_n, i, r_idx, lval, rn))
    loc_viols.sort(key=lambda x: x[0], reverse=True)

    # Check exact brake fallback a_brk across all edges and local_cons
    N = a_nom.shape[0]
    gen_rows = []
    for i, j, gi, gj, lv in edges:
        row = np.zeros(3 * N, dtype=np.float64)
        row[3 * i : 3 * i + 3] = gi
        row[3 * j : 3 * j + 3] = -gj
        gen_rows.append((row, lv))
    for i, (Ar, lv) in enumerate(local_cons):
        for row_i, lval in zip(Ar, lv):
            row = np.zeros(3 * N, dtype=np.float64)
            row[3 * i : 3 * i + 3] = row_i
            gen_rows.append((row, lval))
    _, coupled_infeas, coupled_viol = _solve_general_coupled_ball_socp(a_nom, a_max_vec, gen_rows)

    return {
        "max_edge_viol_norm": round(float(edge_viols[0][0]), 6) if edge_viols else 0.0,
        "top_edge_viols": [
            {
                "edge_idx": int(idx_e),
                "i": int(i),
                "j": int(j),
                "viol_norm": round(float(v), 6),
                "l_raw": round(float(lv), 6),
                "row_norm": round(float(nrm), 6),
            }
            for v, idx_e, i, j, lv, nrm in edge_viols[:5]
        ],
        "max_local_viol_norm": round(float(loc_viols[0][0]), 6) if loc_viols else 0.0,
        "top_local_viols": [
            {
                "agent": int(i),
                "row_idx": int(r_idx),
                "viol_norm": round(float(v), 6),
                "l_raw": round(float(lv), 6),
                "row_norm": round(float(rn), 6),
            }
            for v, i, r_idx, lv, rn in loc_viols[:5]
        ],
        "coupled_socp_oracle_infeasible": bool(coupled_infeas),
        "coupled_socp_oracle_viol_norm": round(float(coupled_viol), 6),
    }


def _run_narrow_diag(
    shape: Tuple[int, int, int],
    R_comm_gossip: float,
    R_comm_admm: float,
    use_gossip: bool,
    max_iter: int = 200,
    rho: float = 1.0,
    n_samples: int = 13,
    obs_n_samples: int = 2,
    record_events: bool = False,
    T: float = 20.0,
    a_max: float = 4.5,
) -> Dict:
    t0 = time.perf_counter()
    spec = make_narrow_passage()
    spec.shape = shape
    dt = 0.04
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = float((grid.n_free * grid.dV) ** (1.0 / 3.0))
    n_steps = int(round(T / dt))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    gids = np.asarray(spec.init_group_ids, dtype=np.int32)
    n_groups = len(spec.groups)

    global_mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_glob_prev: List[Optional[np.ndarray]] = [None] * n_groups
    local_mems = [ForgettingMemory(grid) for _ in range(N)]
    psi_local_prev: List[Optional[np.ndarray]] = [None] * N

    min_pair = float("inf")
    min_obs = float("inf")
    max_viol = 0.0
    max_rprim = 0.0
    max_speed = 0.0
    iter_hist: List[int] = []
    cap_steps = 0
    active_steps = 0
    viol_steps = 0
    local_infeas_steps = 0
    local_infeas_agent_events = 0
    missed_pairs_buf = 0
    missed_pairs_strict = 0
    degs_admm, comps_admm = [], []
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    t_cross_all = None

    first_viol_diag = None
    first_obs_neg_diag = None
    first_local_infeas_diag = None
    max_viol_diag = None
    event_log: List[Dict] = []

    for k in range(n_steps + 1):
        t = k * dt
        step_min_pair = float("inf")
        for i in range(N):
            for j in range(i + 1, N):
                step_min_pair = min(step_min_pair, float(np.linalg.norm(pos[i] - pos[j])))
        min_pair = min(min_pair, step_min_pair)

        obs_now = grid.eval_obstacles_sdf(pos)
        step_min_obs = float("inf")
        step_min_obs_agent = -1
        step_min_obs_idx = -1
        for o_idx, (d_arr, _) in enumerate(obs_now):
            ai = int(np.argmin(d_arr))
            clr = float(d_arr[ai] - r_safe)
            if clr < step_min_obs:
                step_min_obs = clr
                step_min_obs_agent = ai
                step_min_obs_idx = o_idx
        min_obs = min(min_obs, step_min_obs)
        step_max_speed = float(np.max(np.linalg.norm(vel, axis=-1)))
        max_speed = max(max_speed, step_max_speed)

        if t_cross_all is None and int(np.sum(pos[:, 0] > 0.5)) == N:
            t_cross_all = round(t, 2)

        # Global memory & PDE (evaluation oracle, also used as controller when use_gossip=False)
        E_tot = 0.0
        phi_cache = []
        lam_cache = []
        rb_glob_cache = []
        psi_glob_cache = []
        for gid, gt in enumerate(spec.groups):
            idx = np.flatnonzero(gids == gid)
            phi_t = grid.normalize(gt.phi_fn(grid.pts, t))
            lam_t = float(gt.lam_fn(t))
            phi_cache.append(phi_t)
            lam_cache.append(lam_t)
            rb_g = global_mems[gid].update(grid.deposit_agents(pos[idx], sigma=sigma), lam_t, dt)
            psi_g = _solve_pure_neumann_poisson(grid, phi_t - rb_g, x0=psi_glob_prev[gid])
            psi_glob_prev[gid] = psi_g
            rb_glob_cache.append(rb_g)
            psi_glob_cache.append(psi_g)
            E_tot += compute_ergodic_energy(grid, phi_t, rb_g, psi_g)
        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg
        E_min = min(E_min, E_avg)

        # Communication graphs
        _, _, adj_gossip = _graph_stats(pos, R_comm_gossip)
        avg_deg_admm, n_comp_admm, adj_admm = _graph_stats(pos, R_comm_admm)
        degs_admm.append(avg_deg_admm)
        comps_admm.append(n_comp_admm)

        # Nominal acceleration
        a_nom = np.zeros_like(pos)
        if use_gossip:
            for i in range(N):
                gid = int(gids[i])
                rho_i = grid.deposit_agents(pos[i : i + 1], sigma=sigma)
                local_mems[i].update(rho_i, lam_cache[gid], dt)
            new_rbs = []
            for i in range(N):
                gid = int(gids[i])
                nbrs = [int(j) for j in np.flatnonzero(adj_gossip[i]) if int(gids[j]) == gid]
                acc_rb = local_mems[i].rho_bar.copy()
                for j in nbrs:
                    acc_rb += local_mems[j].rho_bar
                new_rbs.append(acc_rb / float(1 + len(nbrs)))
            for i in range(N):
                local_mems[i].rho_bar = new_rbs[i]
            for i in range(N):
                gid = int(gids[i])
                psi_i = _solve_pure_neumann_poisson(grid, phi_cache[gid] - local_mems[i].rho_bar, x0=psi_local_prev[i])
                psi_local_prev[i] = psi_i
                vf_i = spec.groups[gid].flux_fn(pos[i : i + 1], t)
                a_nom[i] = _compute_passivity_nom(grid, psi_i, pos[i : i + 1], vel[i : i + 1], vf_i, a_max, L_dom)[0]
        else:
            for gid, gt in enumerate(spec.groups):
                idx = np.flatnonzero(gids == gid)
                a_nom[idx] = _compute_passivity_nom(
                    grid, psi_glob_cache[gid], pos[idx], vel[idx], gt.flux_fn(pos[idx], t), a_max, L_dom
                )

        # Build ADMM edges & local constraints (exact match to stage7_full_distributed.py)
        t_stops = np.linalg.norm(vel, axis=-1) / a_max_vec
        edges: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
        local_cons: List[Tuple[List[np.ndarray], List[float]]] = [([], []) for _ in range(N)]
        local_meta: List[List[Dict]] = [[] for _ in range(N)]
        missed_buf_list = []
        missed_strict_list = []

        for i in range(N):
            for j in range(i + 1, N):
                t_max = max(float(t_stops[i]), float(t_stops[j]))
                d_now = float(np.linalg.norm(pos[i] - pos[j]))
                reach = float(
                    (np.linalg.norm(vel[i]) + np.linalg.norm(vel[j])) * t_max
                    + 0.5 * (a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt)
                )
                if d_now > d_safe + reach + 0.25:
                    continue
                if not adj_admm[i, j]:
                    missed_pairs_buf += 1
                    missed_buf_list.append(
                        {"i": int(i), "j": int(j), "d_now": round(d_now, 4), "d_safe_plus_reach": round(d_safe + reach, 4), "strict": bool(d_now <= d_safe + reach)}
                    )
                    if d_now <= d_safe + reach:
                        missed_pairs_strict += 1
                        missed_strict_list.append(
                            {"i": int(i), "j": int(j), "d_now": round(d_now, 4), "d_safe_plus_reach": round(d_safe + reach, 4)}
                        )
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
            if ti < 1e-6:
                ts = np.array([0.0], dtype=np.float64)
            elif obs_n_samples <= 2:
                ts = np.array([0.0, ti], dtype=np.float64)
            else:
                ts = np.linspace(0.0, ti, obs_n_samples)
            pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
            for o_idx, (d_arr, g_arr) in enumerate(grid.eval_obstacles_sdf(pbi)):
                m = int(np.argmin(d_arr))
                dm = float(d_arr[m])
                if dm > r_safe + 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                    continue
                local_cons[i][0].append(g_arr[m] @ Mi[m])
                local_cons[i][1].append(r_safe - dm)
                if record_events:
                    local_meta[i].append(
                        {
                            "kind": "obs",
                            "obs_idx": int(o_idx),
                            "sample_m": int(m),
                            "sample_t": round(float(ts[m]), 6),
                            "d_m": round(dm, 6),
                            "clearance_m": round(dm - r_safe, 6),
                            "grad_sdf": [round(float(v), 6) for v in g_arr[m]],
                        }
                    )
            for ax, ax_name in enumerate(("x", "y", "z")):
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
                    if record_events:
                        local_meta[i].append(
                            {
                                "kind": "wall",
                                "axis": ax_name,
                                "sgn": float(sgn),
                                "sample_m": int(m),
                                "sample_t": round(float(ts[m]), 6),
                                "h_m": round(hm, 6),
                            }
                        )

        # Check per-agent local_cons feasibility BEFORE ADMM
        step_local_infeas = []
        for i in range(N):
            Ar, lv = local_cons[i]
            if Ar:
                _, loc_fl, loc_v = _solve_exact_ball_qcqp(a_nom[i], Ar, lv, float(a_max_vec[i]))
                if loc_fl:
                    step_local_infeas.append((i, float(loc_v)))
                    local_infeas_agent_events += 1
        if step_local_infeas:
            local_infeas_steps += 1

        acc, nit, hit_cap, v_k, r_prim = _solve_distributed_admm(
            a_nom, a_max_vec, edges, local_cons, rho=rho, max_iter=max_iter, tol=1e-4
        )
        if nit > 0:
            active_steps += 1
            iter_hist.append(nit)
        if hit_cap:
            cap_steps += 1
        if v_k > 1e-3:
            viol_steps += 1
        max_rprim = max(max_rprim, r_prim)

        # Detailed event capture for reproduction run
        is_interesting = record_events and (v_k > 1e-3 or step_min_obs < 0.0 or hit_cap or bool(step_local_infeas))
        if is_interesting:
            details = _recompute_r_dual_and_details(a_nom, a_max_vec, edges, local_cons, acc)
            # Check a_brk feasibility across all edges and local_cons
            a_brk_all = np.zeros_like(pos)
            for i in range(N):
                vn = float(np.linalg.norm(vel[i]))
                if vn > 1e-8:
                    a_brk_all[i] = -float(a_max_vec[i]) * (vel[i] / vn)
            max_abrk_edge_viol = 0.0
            for i, j, gi, gj, lv in edges:
                nrm = float(np.sqrt(np.dot(gi, gi) + np.dot(gj, gj)))
                if nrm > 1e-12:
                    max_abrk_edge_viol = max(
                        max_abrk_edge_viol, float((lv - (np.dot(gi, a_brk_all[i]) - np.dot(gj, a_brk_all[j]))) / nrm)
                    )
            max_abrk_local_viol = 0.0
            for i, (Ar, lv) in enumerate(local_cons):
                for row, lval in zip(Ar, lv):
                    rn = float(np.linalg.norm(row))
                    if rn > 1e-12:
                        max_abrk_local_viol = max(max_abrk_local_viol, float((lval - np.dot(row, a_brk_all[i])) / rn))

            ev_summary = {
                "step": int(k),
                "t": round(float(t), 4),
                "n_edges": len(edges),
                "admm_nit": int(nit),
                "admm_hit_cap": bool(hit_cap),
                "admm_r_prim": round(float(r_prim), 6),
                "admm_max_viol_norm": round(float(v_k), 6),
                "step_min_pair": round(float(step_min_pair), 5),
                "step_min_obs": round(float(step_min_obs), 6),
                "step_min_obs_agent": int(step_min_obs_agent),
                "step_min_obs_idx": int(step_min_obs_idx),
                "step_max_speed": round(float(step_max_speed), 5),
                "missed_pairs_buf_count": len(missed_buf_list),
                "missed_pairs_strict_count": len(missed_strict_list),
                "local_infeas_agents": [{"agent": int(a), "min_viol_norm": round(float(v), 6)} for a, v in step_local_infeas],
                "max_abrk_edge_viol_norm": round(float(max_abrk_edge_viol), 6),
                "max_abrk_local_viol_norm": round(float(max_abrk_local_viol), 6),
                **details,
            }
            event_log.append(ev_summary)

            focus_agents = set()
            for a, _ in step_local_infeas:
                focus_agents.add(int(a))
            if details["top_local_viols"]:
                focus_agents.add(int(details["top_local_viols"][0]["agent"]))
            if step_min_obs < 0.0 and step_min_obs_agent >= 0:
                focus_agents.add(int(step_min_obs_agent))

            def _build_full_snapshot(extra_agents):
                agents_snap = [
                    _describe_local_cons_and_rows(
                        i,
                        pos[i],
                        vel[i],
                        a_nom[i],
                        acc[i],
                        float(a_max_vec[i]),
                        dt,
                        r_safe,
                        grid,
                        local_meta[i],
                        local_cons[i][0],
                        local_cons[i][1],
                    )
                    for i in sorted(extra_agents)
                ]
                return {
                    **ev_summary,
                    "missed_pairs_strict_examples": missed_strict_list[:10],
                    "missed_pairs_buf_examples": missed_buf_list[:10],
                    "agents_detail": agents_snap,
                }

            if v_k > 1e-3 and first_viol_diag is None:
                first_viol_diag = _build_full_snapshot(focus_agents)
            if step_min_obs < 0.0 and first_obs_neg_diag is None:
                first_obs_neg_diag = _build_full_snapshot(focus_agents)
            if step_local_infeas and first_local_infeas_diag is None:
                first_local_infeas_diag = _build_full_snapshot(focus_agents)
            if v_k > max_viol:
                max_viol_diag = _build_full_snapshot(focus_agents)

        max_viol = max(max_viol, v_k)

        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    crossed = f"{int(np.sum(pos[:, 0] > 0.5))}/{N}"
    row = {
        "shape": list(shape),
        "R_comm_gossip": "inf" if math.isinf(R_comm_gossip) else float(R_comm_gossip),
        "R_comm_admm": "inf" if math.isinf(R_comm_admm) else float(R_comm_admm),
        "mem_mode": "gossip" if use_gossip else "global",
        "max_iter": int(max_iter),
        "obs_n_samples": int(obs_n_samples),
        "rho": float(rho),
        "calls": n_steps + 1,
        "avg_deg_admm": round(float(np.mean(degs_admm)), 2),
        "max_comps_admm": int(np.max(comps_admm)),
        "mean_comps_admm": round(float(np.mean(comps_admm)), 2),
        "missed_pairs_buf": int(missed_pairs_buf),
        "missed_pairs_strict": int(missed_pairs_strict),
        "local_infeas_steps": int(local_infeas_steps),
        "local_infeas_agent_events": int(local_infeas_agent_events),
        "active_steps": int(active_steps),
        "mean_iter_act": round(float(np.mean(iter_hist)), 1) if iter_hist else 0.0,
        "max_iter_seen": int(np.max(iter_hist)) if iter_hist else 0,
        "cap_steps": int(cap_steps),
        "viol_steps_gt1e3": int(viol_steps),
        "max_viol": round(float(max_viol), 5),
        "max_rprim": round(float(max_rprim), 5),
        "d_min": round(float(min_pair), 3),
        "d_safe": float(d_safe),
        "obs_min": round(float(min_obs), 3),
        "v_max": round(float(max_speed), 3),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "wall_s": round(time.perf_counter() - t0, 1),
    }

    print(
        f"[S7b] shape={shape} Rg={_r_label(R_comm_gossip):>3s} Ra={_r_label(R_comm_admm):>3s} mem={row['mem_mode']:6s} K={max_iter:3d} obsN={obs_n_samples:2d} "
        f"| miss={missed_pairs_buf:3d}(strict={missed_pairs_strict:3d}) | locInf={local_infeas_steps:2d} "
        f"| act={active_steps:2d} it={row['mean_iter_act']:5.1f}/{row['max_iter_seen']:3d} cap={cap_steps:2d} "
        f"| viol>1e-3={viol_steps:2d} max={row['max_viol']:.5f} rp={row['max_rprim']:.5f} "
        f"| d={row['d_min']:.3f} obs={row['obs_min']:6.3f} v={row['v_max']:.2f} "
        f"| cross={crossed} t={t_cross_all} | {row['wall_s']}s",
        flush=True,
    )

    if record_events:
        row["diagnostics"] = {
            "first_viol_gt1e3": first_viol_diag,
            "first_obs_neg": first_obs_neg_diag,
            "first_local_infeas": first_local_infeas_diag,
            "max_viol_step": max_viol_diag,
            "event_log": event_log,
        }
    return row


def _trace_interior_obs_misses(
    shape: Tuple[int, int, int],
    R_comm: float,
    use_gossip: bool,
    k_limit: int = 120,
    trace_pairs: Optional[List[Tuple[int, int]]] = None,
    trace_k_min: int = 24,
    trace_k_max: int = 35,
    a_max: float = 4.5,
) -> Dict:
    """Run exact Stage 7 2-endpoint obstacle filter and compare vs 50-point brake curve."""
    spec = make_narrow_passage()
    spec.shape = shape
    dt = 0.04
    grid = Grid3D(bounds=spec.bounds, shape=shape, obstacles=spec.obstacles)
    L_dom = float((grid.n_free * grid.dV) ** (1.0 / 3.0))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    gmem = ForgettingMemory(grid)
    psi_gp: Optional[np.ndarray] = None
    lmems = [ForgettingMemory(grid) for _ in range(N)]
    psi_lp: List[Optional[np.ndarray]] = [None] * N

    trace_rows: List[Dict] = []
    missed_interior_count = 0
    worst_missed_interior = None

    for k in range(k_limit + 1):
        t = k * dt
        phi_t = grid.normalize(spec.groups[0].phi_fn(grid.pts, t))
        lam_t = float(spec.groups[0].lam_fn(t))
        _, _, adj = _graph_stats(pos, R_comm)
        a_nom = np.zeros_like(pos)
        if use_gossip:
            for i in range(N):
                lmems[i].update(grid.deposit_agents(pos[i : i + 1], sigma=sigma), lam_t, dt)
            new_rbs = []
            for i in range(N):
                nbrs = [int(j) for j in np.flatnonzero(adj[i])]
                acc_rb = lmems[i].rho_bar.copy()
                for j in nbrs:
                    acc_rb += lmems[j].rho_bar
                new_rbs.append(acc_rb / float(1 + len(nbrs)))
            for i in range(N):
                lmems[i].rho_bar = new_rbs[i]
            for i in range(N):
                psi_i = _solve_pure_neumann_poisson(grid, phi_t - lmems[i].rho_bar, x0=psi_lp[i])
                psi_lp[i] = psi_i
                vf_i = spec.groups[0].flux_fn(pos[i : i + 1], t)
                a_nom[i] = _compute_passivity_nom(grid, psi_i, pos[i : i + 1], vel[i : i + 1], vf_i, a_max, L_dom)[0]
        else:
            rb = gmem.update(grid.deposit_agents(pos, sigma=sigma), lam_t, dt)
            psi_g = _solve_pure_neumann_poisson(grid, phi_t - rb, x0=psi_gp)
            psi_gp = psi_g
            a_nom = _compute_passivity_nom(grid, psi_g, pos, vel, spec.groups[0].flux_fn(pos, t), a_max, L_dom)

        t_stops = np.linalg.norm(vel, axis=-1) / a_max_vec
        edges: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
        local_cons: List[Tuple[List[np.ndarray], List[float]]] = [([], []) for _ in range(N)]
        for i in range(N):
            for j in range(i + 1, N):
                t_max = max(float(t_stops[i]), float(t_stops[j]))
                d_now = float(np.linalg.norm(pos[i] - pos[j]))
                reach = float((np.linalg.norm(vel[i]) + np.linalg.norm(vel[j])) * t_max + 0.5 * (2.0 * a_max) * dt * (t_max + dt))
                if d_now > d_safe + reach + 0.25 or not adj[i, j]:
                    continue
                ts = np.array([0.0], dtype=np.float64) if t_max < 1e-6 else np.linspace(0.0, t_max, 13)
                pbi, Mi = _brk_pos_and_M(pos[i], vel[i], a_max, dt, ts)
                pbj, Mj = _brk_pos_and_M(pos[j], vel[j], a_max, dt, ts)
                diff = pbi - pbj
                dists = np.linalg.norm(diff, axis=-1)
                cidxs = {int(np.argmin(dists))}
                if dists[0] < d_safe + 0.35:
                    cidxs.add(0)
                if dists[-1] < d_safe + 0.35:
                    cidxs.add(len(ts) - 1)
                for m in cidxs:
                    dm = float(dists[m])
                    if dm > d_safe + 2.0 * (2.0 * a_max) * dt * (t_max + dt) + 0.2:
                        continue
                    nm = diff[m] / max(dm, 1e-8)
                    edges.append((i, j, nm @ Mi[m], nm @ Mj[m], d_safe - dm))

        obs_now_all = grid.eval_obstacles_sdf(pos)
        for i in range(N):
            ti = float(t_stops[i])
            ts2 = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.array([0.0, ti], dtype=np.float64)
            ts50 = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, 50)
            pb2, Mi2 = _brk_pos_and_M(pos[i], vel[i], a_max, dt, ts2)
            pb50, _ = _brk_pos_and_M(pos[i], vel[i], a_max, dt, ts50)
            obs2 = grid.eval_obstacles_sdf(pb2)
            obs50 = grid.eval_obstacles_sdf(pb50)
            for o_idx, ((d2, g2), (d50, _)) in enumerate(zip(obs2, obs50)):
                m2 = int(np.argmin(d2))
                dm2 = float(d2[m2])
                if dm2 <= r_safe + 1.5 * a_max * dt * (ti + dt) + 0.25:
                    local_cons[i][0].append(g2[m2] @ Mi2[m2])
                    local_cons[i][1].append(r_safe - dm2)
                c2_min = float(np.min(d2) - r_safe)
                m50 = int(np.argmin(d50))
                c50_min = float(d50[m50] - r_safe)
                if c2_min >= 0.0 and c50_min < 0.0:
                    missed_interior_count += 1
                    rec = {
                        "step": int(k),
                        "t": round(float(t), 4),
                        "agent": int(i),
                        "obs_idx": int(o_idx),
                        "clr_2pt_t0": round(float(d2[0] - r_safe), 5),
                        "clr_2pt_tend": round(float(d2[-1] - r_safe), 5),
                        "clr_50pt_min": round(c50_min, 5),
                        "t_50pt_min": round(float(ts50[m50]), 4),
                    }
                    if worst_missed_interior is None or c50_min < worst_missed_interior["clr_50pt_min"]:
                        worst_missed_interior = rec
            for ax in range(3):
                for sgn, bval in ((1.0, grid.lo[ax] + r_safe), (-1.0, grid.hi[ax] - r_safe)):
                    hs = sgn * (pb2[:, ax] - bval)
                    m = int(np.argmin(hs))
                    hm = float(hs[m])
                    if hm > 1.5 * a_max * dt * (ti + dt) + 0.25:
                        continue
                    e = np.zeros(3)
                    e[ax] = sgn
                    local_cons[i][0].append(e @ Mi2[m])
                    local_cons[i][1].append(-hm)

        acc, _, hit_cap, v_k, _ = _solve_distributed_admm(a_nom, a_max_vec, edges, local_cons, rho=1.0, max_iter=200, tol=1e-4)

        if trace_pairs and trace_k_min <= k <= trace_k_max:
            for ai, oi in trace_pairs:
                ti = float(t_stops[ai])
                ts2 = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.array([0.0, ti], dtype=np.float64)
                ts50 = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, 50)
                pb2, _ = _brk_pos_and_M(pos[ai], vel[ai], a_max, dt, ts2)
                pb50, _ = _brk_pos_and_M(pos[ai], vel[ai], a_max, dt, ts50)
                d2, _ = grid.eval_obstacles_sdf(pb2)[oi]
                d50, _ = grid.eval_obstacles_sdf(pb50)[oi]
                dnow, gnow = obs_now_all[oi]
                m50 = int(np.argmin(d50))
                trace_rows.append(
                    {
                        "step": int(k),
                        "t": round(float(t), 4),
                        "agent": int(ai),
                        "obs_idx": int(oi),
                        "clr_now": round(float(dnow[ai] - r_safe), 5),
                        "clr_2pt_t0": round(float(d2[0] - r_safe), 5),
                        "clr_2pt_tend": round(float(d2[-1] - r_safe), 5),
                        "clr_50pt_min": round(float(d50[m50] - r_safe), 5),
                        "t_50pt_min": round(float(ts50[m50]), 4),
                        "v_into_obs": round(float(-np.dot(gnow[ai], vel[ai])), 4),
                        "speed": round(float(np.linalg.norm(vel[ai])), 4),
                        "acc_norm": round(float(np.linalg.norm(acc[ai])), 4),
                        "admm_viol_norm": round(float(v_k), 5),
                        "admm_hit_cap": bool(hit_cap),
                    }
                )

        vn = vel + dt * acc
        pos = pos + dt * vel + 0.5 * (dt * dt) * acc
        vel = vn

    return {
        "shape": list(shape),
        "R_comm": "inf" if math.isinf(R_comm) else float(R_comm),
        "mem_mode": "gossip" if use_gossip else "global",
        "k_limit": int(k_limit),
        "missed_interior_agent_step_obs": int(missed_interior_count),
        "worst_missed_interior": worst_missed_interior,
        "trace": trace_rows,
    }


def _fix_legacy_bools(payload: Dict) -> Dict:
    """Restore real JSON booleans if loaded from a run before _json_safe bool ordering fix."""
    bool_keys = {
        "admm_hit_cap",
        "coupled_socp_oracle_infeasible",
        "local_cons_infeasible_before_admm",
        "req_exceeds_a_max",
    }

    def _walk(x):
        if isinstance(x, dict):
            return {k: (bool(v) if k in bool_keys else _walk(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [_walk(v) for v in x]
        return x

    payload = _walk(payload)
    if "reproduction_check_vs_stage7" in payload:
        payload["reproduction_check_vs_stage7"] = {
            k: [v[0], v[1], bool(v[2])] for k, v in payload["reproduction_check_vs_stage7"].items()
        }
    for sec in ("ablation_k200", "ablation_k600"):
        for r in payload.get(sec, []):
            r.setdefault("obs_n_samples", 2)
    return payload


def _run_obs_sampling_followup() -> Dict:
    print("\n=== Step 4: 2-Endpoint Obstacle Sampling Root-Cause Follow-up ===", flush=True)
    trace_18_gossip = _trace_interior_obs_misses(
        shape=(18, 18, 10),
        R_comm=4.0,
        use_gossip=True,
        k_limit=120,
        trace_pairs=[(8, 0), (12, 1)],
        trace_k_min=24,
        trace_k_max=35,
    )
    trace_24_gossip = _trace_interior_obs_misses(
        shape=(24, 24, 12),
        R_comm=4.0,
        use_gossip=True,
        k_limit=120,
    )
    trace_24_global = _trace_interior_obs_misses(
        shape=(24, 24, 12),
        R_comm=float("inf"),
        use_gossip=False,
        k_limit=200,
    )
    print(
        f"[OBS-TRACE] 18x18x10 gossip R=4.0 missed_interior={trace_18_gossip['missed_interior_agent_step_obs']} worst={trace_18_gossip['worst_missed_interior']}\n"
        f"[OBS-TRACE] 24x24x12 gossip R=4.0 missed_interior={trace_24_gossip['missed_interior_agent_step_obs']} worst={trace_24_gossip['worst_missed_interior']}\n"
        f"[OBS-TRACE] 24x24x12 global R=inf missed_interior={trace_24_global['missed_interior_agent_step_obs']} worst={trace_24_global['worst_missed_interior']}",
        flush=True,
    )
    obs13_ablation = [
        _run_narrow_diag((18, 18, 10), 4.0, 4.0, True, max_iter=200, obs_n_samples=13),
        _run_narrow_diag((18, 18, 10), float("inf"), float("inf"), False, max_iter=200, obs_n_samples=13),
        _run_narrow_diag((24, 24, 12), 4.0, 4.0, True, max_iter=200, obs_n_samples=13),
    ]
    return {
        "interior_miss_traces": {
            "18x18x10_gossip_R4": trace_18_gossip,
            "24x24x12_gossip_R4": trace_24_gossip,
            "24x24x12_global_Rinf": trace_24_global,
        },
        "obs_n_samples_13_ablation": obs13_ablation,
    }


def main():
    import sys

    if "--update-obs-only" in sys.argv and OUT_JSON.exists():
        t_all = time.perf_counter()
        payload = _fix_legacy_bools(json.loads(OUT_JSON.read_text()))
        payload["obs_sampling_root_cause"] = _run_obs_sampling_followup()
        payload["obs_followup_wall_s"] = round(time.perf_counter() - t_all, 1)
        OUT_JSON.write_text(json.dumps(_json_safe(payload), indent=2))
        print(f"\n[STAGE 7b UPDATED] Saved {OUT_JSON} (followup {payload['obs_followup_wall_s']}s)", flush=True)
        return

    t_all = time.perf_counter()

    # Load published Stage 6 and Stage 7 reference rows (read-only)
    s6_path = ROOT / "outputs" / "stage6" / "stage6_admm_summary.json"
    s7_path = ROOT / "outputs" / "stage7" / "stage7_full_distributed.json"
    s6_ref = [r for r in json.loads(s6_path.read_text()) if r["scenario"] == "narrow_passage"]
    s7_ref = [r for r in json.loads(s7_path.read_text()) if r["scenario"] == "narrow_passage"]

    print("=== Grid Portal Geometry ===")
    grid_info = {
        "18x18x10": _grid_portal_summary((18, 18, 10)),
        "24x24x12": _grid_portal_summary((24, 24, 12)),
    }
    print(json.dumps(grid_info, indent=2), flush=True)

    print("\n=== Step 1: Exact Stage 7 Reproduction + Detailed First-Violation Diagnostics ===")
    repro = _run_narrow_diag(
        shape=(18, 18, 10),
        R_comm_gossip=4.0,
        R_comm_admm=4.0,
        use_gossip=True,
        max_iter=200,
        record_events=True,
    )
    diag = repro["diagnostics"]
    print("\n--- First viol>1e-3 snapshot ---")
    print(json.dumps(_json_safe(diag["first_viol_gt1e3"]), indent=2), flush=True)
    if diag["first_obs_neg"] is not None and (
        diag["first_viol_gt1e3"] is None or diag["first_obs_neg"]["step"] != diag["first_viol_gt1e3"]["step"]
    ):
        print("\n--- First obs<0 snapshot ---")
        print(json.dumps(_json_safe(diag["first_obs_neg"]), indent=2), flush=True)
    if diag["first_local_infeas"] is not None and (
        diag["first_viol_gt1e3"] is None or diag["first_local_infeas"]["step"] != diag["first_viol_gt1e3"]["step"]
    ):
        print("\n--- First local_cons infeasible snapshot ---")
        print(json.dumps(_json_safe(diag["first_local_infeas"]), indent=2), flush=True)

    # Check reproduction match against Stage 7 JSON
    s7_row = s7_ref[0]
    repro_match = {
        "viol_steps_gt1e3": (repro["viol_steps_gt1e3"], s7_row["viol_steps_gt1e3"], repro["viol_steps_gt1e3"] == s7_row["viol_steps_gt1e3"]),
        "max_viol": (repro["max_viol"], s7_row["max_viol"], abs(repro["max_viol"] - s7_row["max_viol"]) <= 1e-4),
        "obs_min": (repro["obs_min"], s7_row["obs_min"], repro["obs_min"] == s7_row["obs_min"]),
        "missed_pairs": (repro["missed_pairs_buf"], s7_row["missed_pairs"], repro["missed_pairs_buf"] == s7_row["missed_pairs"]),
        "cap_steps": (repro["cap_steps"], s7_row["cap_steps"], repro["cap_steps"] == s7_row["cap_steps"]),
        "d_min": (repro["d_min"], s7_row["d_min"], repro["d_min"] == s7_row["d_min"]),
        "t_cross_all": (repro["t_cross_all"], s7_row["t_cross_all"], repro["t_cross_all"] == s7_row["t_cross_all"]),
    }

    print("\n=== Step 2: Controlled Ablation Matrix (K_max=200) ===")
    ablation_k200: List[Dict] = []
    # Reuse the exact Stage 7 reproduction summary row (without duplicating event payload)
    repro_summary = {k: v for k, v in repro.items() if k != "diagnostics"}
    ablation_k200.append(repro_summary)

    # Full matrix across shape x R_comm_admm x mem_mode, plus cross-check (gossip R=4.0 + global ADMM edges)
    configs = [
        # (18, 18, 10): matched R_comm (4.0, 6.0, inf) with gossip vs global rho_bar holding ADMM edges fixed
        ((18, 18, 10), 4.0, 4.0, False),
        ((18, 18, 10), 6.0, 6.0, True),
        ((18, 18, 10), 6.0, 6.0, False),
        ((18, 18, 10), float("inf"), float("inf"), True),
        ((18, 18, 10), float("inf"), float("inf"), False),
        ((18, 18, 10), 4.0, float("inf"), True),
        # (24, 24, 12): matched R_comm (4.0, 6.0, inf) with gossip vs global rho_bar holding ADMM edges fixed
        ((24, 24, 12), 4.0, 4.0, True),
        ((24, 24, 12), 4.0, 4.0, False),
        ((24, 24, 12), 6.0, 6.0, True),
        ((24, 24, 12), 6.0, 6.0, False),
        ((24, 24, 12), float("inf"), float("inf"), True),
        ((24, 24, 12), float("inf"), float("inf"), False),
        ((24, 24, 12), 4.0, float("inf"), True),
    ]
    for sh, rg, ra, ug in configs:
        ablation_k200.append(
            _run_narrow_diag(
                shape=sh,
                R_comm_gossip=rg,
                R_comm_admm=ra,
                use_gossip=ug,
                max_iter=200,
                record_events=False,
            )
        )

    print("\n=== Step 3: K_max=600 Ablation for Every K_max=200 Config with cap_steps > 0 ===")
    ablation_k600: List[Dict] = []
    for row in ablation_k200:
        if row["cap_steps"] > 0:
            sh = tuple(row["shape"])
            rg = float("inf") if row["R_comm_gossip"] == "inf" else float(row["R_comm_gossip"])
            ra = float("inf") if row["R_comm_admm"] == "inf" else float(row["R_comm_admm"])
            ug = row["mem_mode"] == "gossip"
            ablation_k600.append(
                _run_narrow_diag(
                    shape=sh,
                    R_comm_gossip=rg,
                    R_comm_admm=ra,
                    use_gossip=ug,
                    max_iter=600,
                    record_events=False,
                )
            )

    obs_followup = _run_obs_sampling_followup()

    payload = {
        "scenario": "narrow_passage",
        "params": {"dt": 0.04, "T": 20.0, "a_max": 4.5, "rho": 1.0, "n_samples": 13, "tol": 1e-4},
        "references": {
            "stage6_narrow_passage": s6_ref,
            "stage7_narrow_passage": s7_ref,
        },
        "grid_portal_geometry": grid_info,
        "reproduction_check_vs_stage7": repro_match,
        "reproduction_diagnostics": diag,
        "ablation_k200": ablation_k200,
        "ablation_k600": ablation_k600,
        "obs_sampling_root_cause": obs_followup,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(_json_safe(payload), indent=2))
    print(f"\n[STAGE 7b COMPLETE] Saved {OUT_JSON} (total {payload['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
