"""Stage 8: C-native QOCO SOCP + ADMM Warm-Start + O(dt^2) Margin + Conservative s_glob.

Experiments:
  8A. Centralized coupled stop-curve SOCP: C-native `QOCO` vs SciPy `SLSQP`
      (narrow_passage, maze_3d, antipodal_swap_curl, crossing_14_a3.2).
  8B. Full distributed Stage 7 (`Gossip + local PDE + R_comm ADMM`, local wall proj via QOCO):
      cold-start vs cross-step warm-start `(z, u)` keyed by `(i, j, role)`.
  8C. Exact zero-heuristic O(dt^2) second-order linearization margin:
      e_obs = 0.5 * a_max_i * dt^2, e_pair = 0.5 * (a_max_i + a_max_j) * dt^2
      tested on the exact cases that showed 1-4 mm dips (antipodal_swap_nocurl,
      unknown_maze R2.0, gossip R2.5, S7 ergodic_search R=2.5).
  8D. Local vector saturation `sat(F_scale * grad psi, a_max)` vs strictly conservative
      global scaling `s_glob(t) = min(1, a_max / max_{free} ||F_scale * grad psi||)`
      (exact curl=0 and exact frozen-field Lyapunov H_dot = -2*omega0*||v||^2 <= 0).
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
from hg.socp_qoco import solve_coupled_ball_socp_qoco, solve_local_ball_socp_qoco
from hg.tasks import (
    ScenarioSpec,
    _rot_matrix,
    make_antipodal_swap,
    make_crossing_3d_2nd,
    make_ergodic_search,
    make_grand_choreography,
    make_maze_3d,
    make_narrow_passage,
)
from stage33_distributed_and_conn import _graph_stats
from stage4_zero_heuristic import _solve_pure_neumann_poisson
from stage5_unified_socp import _rebuild_grid_inplace
from stage5b_stop_curve_swap import _brk_pos_and_M, _solve_general_coupled_ball_socp

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage8"
OUT.mkdir(parents=True, exist_ok=True)


def _compute_nom(
    grid: Grid3D,
    psi: np.ndarray,
    p_g: np.ndarray,
    v_g: np.ndarray,
    v_flux: np.ndarray,
    a_max_g: float,
    L_dom: float,
    sat_mode: str = "local_sat",
) -> Tuple[np.ndarray, float]:
    omega0 = float(np.sqrt(a_max_g / L_dom))
    c_damp = 2.0 * omega0
    force_scale = a_max_g * (L_dom ** 2)
    grad_psi = grid.gradient_grid(psi)
    g_samp = grid.sample_vector_field(grad_psi, p_g)
    f_pois = force_scale * g_samp

    if sat_mode == "global_conservative":
        g_free_nrm = float(np.max(np.linalg.norm(grad_psi[grid.free], axis=-1)))
        f_max = force_scale * g_free_nrm
        s_val = min(1.0, a_max_g / max(f_max, 1e-12))
        f_drv = s_val * f_pois
    else:
        f_nrm = np.linalg.norm(f_pois, axis=-1, keepdims=True)
        sc = np.where(f_nrm > a_max_g, a_max_g / np.maximum(f_nrm, 1e-12), 1.0)
        f_drv = f_pois * sc
        s_val = float(np.min(sc)) if sc.size else 1.0

    f_gyro = np.zeros_like(p_g)
    if v_flux.size > 0 and float(np.max(np.abs(v_flux))) > 1e-6:
        vn = np.linalg.norm(v_g, axis=-1, keepdims=True)
        vhat = np.where(vn > 1e-4, v_g / np.maximum(vn, 1e-4), 0.0)
        flux_perp = v_flux - np.sum(v_flux * vhat, axis=-1, keepdims=True) * vhat
        f_gyro = omega0 * flux_perp * np.minimum(vn, 1.0)
    return f_drv + f_gyro - c_damp * v_g, s_val


def _build_stop_curve_cons(
    pos: np.ndarray,
    vel: np.ndarray,
    a_max_vec: np.ndarray,
    d_safe: float,
    r_safe: float,
    dt: float,
    grid: Grid3D,
    obs_sdf_fn,
    n_samples: int = 13,
    adj: Optional[np.ndarray] = None,
    use_dt2_margin: bool = False,
    sense_mask_now: Optional[List[np.ndarray]] = None,
) -> Tuple[List[Tuple[int, int, str, np.ndarray, np.ndarray, float]], List[Tuple[List[np.ndarray], List[float]]]]:
    N = pos.shape[0]
    t_stops = np.linalg.norm(vel, axis=-1) / a_max_vec
    edges: List[Tuple[int, int, str, np.ndarray, np.ndarray, float]] = []
    local_cons: List[Tuple[List[np.ndarray], List[float]]] = [([], []) for _ in range(N)]

    for i in range(N):
        for j in range(i + 1, N):
            if adj is not None and not adj[i, j]:
                continue
            t_max = max(float(t_stops[i]), float(t_stops[j]))
            e_pair = 0.5 * float(a_max_vec[i] + a_max_vec[j]) * dt * dt if use_dt2_margin else 0.0
            d_eff = d_safe + e_pair
            d_now = float(np.linalg.norm(pos[i] - pos[j]))
            reach = float((np.linalg.norm(vel[i]) + np.linalg.norm(vel[j])) * t_max + 0.5 * (a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt))
            if d_now > d_eff + reach + 0.25:
                continue
            ts = np.array([0.0], dtype=np.float64) if t_max < 1e-6 else np.linspace(0.0, t_max, n_samples)
            pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
            pbj, Mj = _brk_pos_and_M(pos[j], vel[j], float(a_max_vec[j]), dt, ts)
            diff = pbi - pbj
            dists = np.linalg.norm(diff, axis=-1)
            idx_min = int(np.argmin(dists))
            tagged_idxs: List[Tuple[int, str]] = [(idx_min, "min")]
            seen = {idx_min}
            if dists[0] < d_eff + 0.35 and 0 not in seen:
                tagged_idxs.append((0, "t0"))
                seen.add(0)
            if dists[-1] < d_eff + 0.35 and (len(ts) - 1) not in seen:
                tagged_idxs.append((len(ts) - 1, "tend"))
            for m, role in tagged_idxs:
                dm = float(dists[m])
                if dm > d_eff + 2.0 * float(a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt) + 0.2:
                    continue
                nm = diff[m] / max(dm, 1e-8)
                edges.append((i, j, role, nm @ Mi[m], nm @ Mj[m], d_eff - dm))

    for i in range(N):
        ti = float(t_stops[i])
        e_obs = 0.5 * float(a_max_vec[i]) * dt * dt if use_dt2_margin else 0.0
        r_eff = r_safe + e_obs
        ts = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, n_samples)
        pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
        for oi, (d_arr, g_arr) in enumerate(obs_sdf_fn(pbi)):
            if sense_mask_now is not None and not bool(sense_mask_now[oi][i]):
                continue
            m = int(np.argmin(d_arr))
            dm = float(d_arr[m])
            if dm > r_eff + 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                continue
            local_cons[i][0].append(g_arr[m] @ Mi[m])
            local_cons[i][1].append(r_eff - dm)
        for ax in range(3):
            for sgn, bval in ((1.0, grid.lo[ax] + r_eff), (-1.0, grid.hi[ax] - r_eff)):
                hs = sgn * (pbi[:, ax] - bval)
                m = int(np.argmin(hs))
                hm = float(hs[m])
                if hm > 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                    continue
                e = np.zeros(3)
                e[ax] = sgn
                local_cons[i][0].append(e @ Mi[m])
                local_cons[i][1].append(-hm)

    return edges, local_cons


def _edges_local_to_gen(N: int, edges, local_cons) -> List[Tuple[np.ndarray, float]]:
    gen: List[Tuple[np.ndarray, float]] = []
    for i, j, _, gi, gj, lv in edges:
        row = np.zeros(3 * N, dtype=np.float64)
        row[3 * i : 3 * i + 3] = gi
        row[3 * j : 3 * j + 3] = -gj
        gen.append((row, lv))
    for i in range(N):
        for r, lv in zip(*local_cons[i]):
            row = np.zeros(3 * N, dtype=np.float64)
            row[3 * i : 3 * i + 3] = r
            gen.append((row, lv))
    return gen


def _solve_admm_qoco_warm(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    edges: List[Tuple[int, int, str, np.ndarray, np.ndarray, float]],
    local_cons: List[Tuple[List[np.ndarray], List[float]]],
    warm_cache: Optional[Dict] = None,
    rho: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, int, bool, float, Dict]:
    N = a_nom.shape[0]

    def _proj_local(idx_i: int, tgt: np.ndarray) -> np.ndarray:
        Ar, lv = local_cons[idx_i]
        a_p, _, _ = solve_local_ball_socp_qoco(tgt, Ar, lv, float(a_max_vec[idx_i]))
        return a_p

    a = np.vstack([_proj_local(i, a_nom[i]) for i in range(N)])
    new_warm: Dict = {}
    if not edges:
        return a, 0, False, 0.0, new_warm

    keys = []
    ei_l, ej_l, gi_l, gj_l, le_l = [], [], [], [], []
    for i, j, role, g_i, g_j, lv in edges:
        nrm = float(np.sqrt(np.dot(g_i, g_i) + np.dot(g_j, g_j)))
        if nrm <= 1e-12:
            continue
        keys.append((i, j, role))
        ei_l.append(i)
        ej_l.append(j)
        gi_l.append(g_i / nrm)
        gj_l.append(g_j / nrm)
        le_l.append(lv / nrm)
    M = len(keys)
    if M == 0:
        return a, 0, False, 0.0, new_warm

    ei = np.asarray(ei_l, dtype=np.int32)
    ej = np.asarray(ej_l, dtype=np.int32)
    gi = np.vstack(gi_l)
    gj = np.vstack(gj_l)
    le = np.asarray(le_l, dtype=np.float64)

    viol0 = le - (np.sum(gi * a[ei], axis=-1) - np.sum(gj * a[ej], axis=-1))
    if float(np.max(viol0)) <= 1e-7:
        return a, 0, False, 0.0, new_warm

    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, ei, 1.0)
    np.add.at(deg, ej, 1.0)
    inv_denom = 1.0 / (1.0 + rho * deg)

    zi = a[ei].copy()
    zj = a[ej].copy()
    ui = np.zeros((M, 3), dtype=np.float64)
    uj = np.zeros((M, 3), dtype=np.float64)
    if warm_cache:
        for idx_e, k_e in enumerate(keys):
            if k_e in warm_cache:
                zi[idx_e], zj[idx_e], ui[idx_e], uj[idx_e] = warm_cache[k_e]

    n_iters = 0
    hit_cap = False
    for it in range(1, max_iter + 1):
        n_iters = it
        rhs_sum = a_nom.copy()
        np.add.at(rhs_sum, ei, rho * (zi - ui))
        np.add.at(rhs_sum, ej, rho * (zj - uj))
        targets = rhs_sum * inv_denom[:, None]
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

        zi_prev = zi.copy()
        zj_prev = zj.copy()
        vi = a[ei] + ui
        vj = a[ej] + uj
        delta = np.maximum(0.0, le - (np.sum(gi * vi, axis=-1) - np.sum(gj * vj, axis=-1)))
        zi = vi + delta[:, None] * gi
        zj = vj - delta[:, None] * gj

        di = a[ei] - zi
        dj = a[ej] - zj
        ui += di
        uj += dj

        r_prim = float(np.sqrt(np.sum(di * di) + np.sum(dj * dj)))
        d_dual = np.zeros((N, 3), dtype=np.float64)
        np.add.at(d_dual, ei, zi - zi_prev)
        np.add.at(d_dual, ej, zj - zj_prev)
        r_dual = float(rho * np.sqrt(np.sum(d_dual * d_dual)))
        if r_prim <= tol and r_dual <= tol:
            break
    else:
        hit_cap = True

    if warm_cache is not None:
        for idx_e, k_e in enumerate(keys):
            new_warm[k_e] = (zi[idx_e].copy(), zj[idx_e].copy(), ui[idx_e].copy(), uj[idx_e].copy())

    viol_vec = le - (np.sum(gi * a[ei], axis=-1) - np.sum(gj * a[ej], axis=-1))
    max_viol = max(0.0, float(np.max(viol_vec)))
    for i in range(N):
        for row, lval in zip(*local_cons[i]):
            rn = float(np.linalg.norm(row))
            if rn > 1e-12:
                max_viol = max(max_viol, float((lval - np.dot(row, a[i])) / rn))
    return a, n_iters, hit_cap, max_viol, new_warm


def _true_goal_err(name: str, pos: np.ndarray) -> Optional[float]:
    N = pos.shape[0]
    if name.startswith("antipodal_swap"):
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
        rot = _rot_matrix(np.array([1.0, 0.3, 0.0]), np.deg2rad(18.0))
        goals = np.array([0.0, 0.0, 3.2]) - (rot @ np.stack([3.8 * np.cos(angles), 3.8 * np.sin(angles), np.zeros(N)], axis=-1).T).T
        return round(float(np.mean(np.linalg.norm(pos - goals, axis=-1))), 3)
    if name == "crossing_14_a3.2":
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
        rot = _rot_matrix(np.array([1.0, 0.25, 0.0]), np.deg2rad(16.0))
        goals = np.array([0.0, 0.0, 3.2]) - (rot @ np.stack([4.1 * np.cos(angles), 4.1 * np.sin(angles), np.zeros(N)], axis=-1).T).T
        return round(float(np.mean(np.linalg.norm(pos - goals, axis=-1))), 3)
    return None


def run_coupled_exp(
    name: str,
    spec: ScenarioSpec,
    a_max: float,
    T: float,
    shape: Tuple[int, int, int],
    backend: str = "qoco",
    use_dt2_margin: bool = False,
    sat_mode: str = "local_sat",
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

    infeas = 0
    max_viol = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    vmax = 0.0
    s_vals = []
    solve_ms = []
    qoco_iters = []
    t_cross_all = None
    E_init = 0.0
    E_final = 0.0
    prev_acc = None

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

        a_nom = np.zeros_like(pos)
        E_tot = 0.0
        for gid, gt in enumerate(spec.groups):
            idx = np.flatnonzero(gids == gid)
            phi = grid.normalize(gt.phi_fn(grid.pts, t))
            rho_f = grid.deposit_agents(pos[idx], sigma=sigma)
            rb = mems[gid].update(rho_f, float(gt.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi - rb, x0=psi_prev[gid])
            psi_prev[gid] = psi
            E_tot += compute_ergodic_energy(grid, phi, rb, psi)
            a_nom[idx], sv = _compute_nom(grid, psi, pos[idx], vel[idx], gt.flux_fn(pos[idx], t), a_max, L_dom, sat_mode=sat_mode)
            s_vals.append(sv)
        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg

        edges, local_cons = _build_stop_curve_cons(pos, vel, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, n_samples=13, use_dt2_margin=use_dt2_margin)
        gen = _edges_local_to_gen(N, edges, local_cons)
        ts0 = time.perf_counter()
        if backend == "qoco":
            acc, fl, viol, nit = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen)
            if nit > 0:
                qoco_iters.append(nit)
        else:
            acc, fl, viol = _solve_general_coupled_ball_socp(a_nom, a_max_vec, gen, x0_hint=prev_acc)
        if gen:
            solve_ms.append(1000.0 * (time.perf_counter() - ts0))
        prev_acc = acc
        if fl:
            infeas += 1
        max_viol = max(max_viol, viol)
        vmax = max(vmax, float(np.max(np.linalg.norm(vel, axis=-1))))

        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    crossed = None
    if name == "narrow_passage":
        crossed = f"{int(np.sum(pos[:, 0] > 0.5))}/{N}"
    elif name == "maze_3d":
        crossed = f"{int(np.sum(pos[:, 0] > 2.3))}/{N}"

    row = {
        "scenario": name,
        "backend": backend,
        "dt2_margin": use_dt2_margin,
        "sat_mode": sat_mode,
        "infeas": infeas,
        "calls": n_steps + 1,
        "max_viol": round(max_viol, 6),
        "d_min": round(min_pair, 4),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 4),
        "v_max": round(vmax, 2),
        "mean_s": round(float(np.mean(s_vals)), 3),
        "min_s": round(float(np.min(s_vals)), 3),
        "E_final": round(float(E_final), 5),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "true_gerr": _true_goal_err(name, pos),
        "mean_solve_ms": round(float(np.mean(solve_ms)), 3) if solve_ms else 0.0,
        "mean_qoco_iter": round(float(np.mean(qoco_iters)), 1) if qoco_iters else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[8-CPL] {name:22s} | {backend:5s} dt2={int(use_dt2_margin)} {sat_mode:19s} | inf={infeas:2d}/{row['calls']} viol={row['max_viol']:.5f} | d={row['d_min']:.4f}/{d_safe:.2f} obs={row['obs_min']:7.4f} | v={row['v_max']:.2f} s={row['mean_s']:.2f} | cross={crossed} gerr={row['true_gerr']} | ms={row['mean_solve_ms']:.2f} wall={row['wall_s']}s", flush=True)
    return row


def run_dist_admm_exp(
    name: str,
    spec: ScenarioSpec,
    a_max: float,
    T: float,
    shape: Tuple[int, int, int],
    R_comm: float,
    warm: bool,
    use_dt2_margin: bool = False,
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
    per_agent = len(spec.groups) == N
    local_mems = [ForgettingMemory(grid) for _ in range(N)]
    psi_prev: List[Optional[np.ndarray]] = [None] * N
    warm_cache: Optional[Dict] = {} if warm else None

    min_pair = float("inf")
    min_obs = float("inf")
    max_viol = 0.0
    viol_steps = 0
    cap_steps = 0
    iter_hist = []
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

        phi_cache = [grid.normalize(gt.phi_fn(grid.pts, t)) for gt in spec.groups]
        lam_cache = [float(gt.lam_fn(t)) for gt in spec.groups]
        _, _, adj = _graph_stats(pos, R_comm)
        for i in range(N):
            gid = int(gids[i])
            local_mems[i].update(grid.deposit_agents(pos[i : i + 1], sigma=sigma), lam_cache[gid], dt)
        if not per_agent:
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

        a_nom = np.zeros_like(pos)
        for i in range(N):
            gid = int(gids[i])
            psi_i = _solve_pure_neumann_poisson(grid, phi_cache[gid] - local_mems[i].rho_bar, x0=psi_prev[i])
            psi_prev[i] = psi_i
            a_nom[i], _ = _compute_nom(grid, psi_i, pos[i : i + 1], vel[i : i + 1], spec.groups[gid].flux_fn(pos[i : i + 1], t), a_max, L_dom)

        edges, local_cons = _build_stop_curve_cons(pos, vel, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, n_samples=13, adj=adj, use_dt2_margin=use_dt2_margin)
        acc, nit, hit_cap, v_k, new_warm = _solve_admm_qoco_warm(a_nom, a_max_vec, edges, local_cons, warm_cache=warm_cache, rho=1.0, max_iter=200, tol=1e-4)
        if warm:
            warm_cache = new_warm
        if nit > 0:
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

    row = {
        "scenario": name,
        "R_comm": R_comm,
        "warm": warm,
        "dt2_margin": use_dt2_margin,
        "act_steps": len(iter_hist),
        "mean_iter": round(float(np.mean(iter_hist)), 1) if iter_hist else 0.0,
        "max_iter_seen": int(np.max(iter_hist)) if iter_hist else 0,
        "cap_steps": cap_steps,
        "viol_gt1e3": viol_steps,
        "max_viol": round(max_viol, 6),
        "d_min": round(min_pair, 4),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 4),
        "crossed": crossed,
        "true_gerr": _true_goal_err(name, pos),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[8B-ADMM] {name:20s} | R={R_comm:.1f} warm={int(warm)} dt2={int(use_dt2_margin)} | act={row['act_steps']:2d} it={row['mean_iter']:5.1f}/{row['max_iter_seen']:3d} cap={cap_steps:2d} | v>1e-3={viol_steps:2d} max={row['max_viol']:.5f} | d={row['d_min']:.4f}/{d_safe:.2f} obs={row['obs_min']:7.4f} | cross={crossed} gerr={row['true_gerr']} | {row['wall_s']}s", flush=True)
    return row


def run_ext_dt2(kind: str, use_dt2_margin: bool) -> Dict:
    t0 = time.perf_counter()
    dt, a_max = 0.04, 4.5
    if kind == "unknown_maze_R2.0":
        spec = make_maze_3d()
        spec.shape = (24, 24, 12)
        T, R_sens = 30.0, 2.0
        true_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
        true_free = true_grid.free
        known_occ = np.zeros_like(true_free, dtype=bool)
        belief_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=[])
        d_safe, r_safe, sigma = spec.cbf.d_safe, spec.cbf.r_safe, 0.5 * spec.cbf.d_safe
        gt = spec.groups[0]
        n_steps = int(round(T / dt))
        pos, vel = spec.init_positions.copy(), np.zeros_like(spec.init_positions)
        N = pos.shape[0]
        a_max_vec = np.full(N, a_max)
        mem, psi_prev = ForgettingMemory(belief_grid), None
        pts_flat, true_occ_flat = belief_grid.pts.reshape(-1, 3), (~true_free).ravel()
        infeas, max_viol, min_pair, min_obs = 0, 0.0, float("inf"), float("inf")
        for k in range(n_steps + 1):
            t = k * dt
            new_disc = np.zeros_like(true_occ_flat, dtype=bool)
            for i in range(N):
                new_disc |= (np.sum((pts_flat - pos[i]) ** 2, axis=-1) <= R_sens * R_sens) & true_occ_flat
            added = new_disc.reshape(spec.shape) & (~known_occ)
            if np.any(added):
                known_occ |= added
                psi_prev = _rebuild_grid_inplace(belief_grid, known_occ, psi_prev)
            L_dom = (belief_grid.n_free * belief_grid.dV) ** (1.0 / 3.0)
            phi = belief_grid.normalize(gt.phi_fn(belief_grid.pts, t))
            rb = mem.update(belief_grid.deposit_agents(pos, sigma=sigma), float(gt.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(belief_grid, phi - rb, x0=psi_prev)
            psi_prev = psi
            a_nom, _ = _compute_nom(belief_grid, psi, pos, vel, gt.flux_fn(pos, t), a_max, L_dom)
            obs_now = true_grid.eval_obstacles_sdf(pos)
            for d_arr, _ in obs_now:
                min_obs = min(min_obs, float(np.min(d_arr) - r_safe))
            for i in range(N):
                for j in range(i + 1, N):
                    min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
            smask = [(d_arr <= R_sens) for d_arr, _ in obs_now]
            edges, lcons = _build_stop_curve_cons(pos, vel, a_max_vec, d_safe, r_safe, dt, true_grid, true_grid.eval_obstacles_sdf, n_samples=13, use_dt2_margin=use_dt2_margin, sense_mask_now=smask)
            acc, fl, viol, _ = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, _edges_local_to_gen(N, edges, lcons))
            infeas += int(fl)
            max_viol = max(max_viol, viol)
            if k < n_steps:
                vn = vel + dt * acc
                pos = pos + dt * vel + 0.5 * (dt * dt) * acc
                vel = vn
        row = {"kind": kind, "dt2_margin": use_dt2_margin, "infeas": infeas, "calls": n_steps + 1, "max_viol": round(max_viol, 6), "d_min": round(min_pair, 4), "obs_min": round(min_obs, 4), "crossed": f"{int(np.sum(pos[:,0]>2.3))}/{N}", "wall_s": round(time.perf_counter() - t0, 1)}
    else:
        spec = make_ergodic_search()
        spec.shape = (18, 18, 10)
        T, R_comm = 20.0, 2.5
        grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
        L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
        d_safe, r_safe, sigma = spec.cbf.d_safe, spec.cbf.r_safe, 0.5 * spec.cbf.d_safe
        phi = grid.normalize(spec.groups[0].phi_fn(grid.pts, 0.0))
        N = spec.init_positions.shape[0]
        a_max_vec = np.full(N, a_max)
        n_steps = int(round(T / dt))
        pos, vel = spec.init_positions.copy(), np.zeros_like(spec.init_positions)
        lmems = [ForgettingMemory(grid) for _ in range(N)]
        psip: List[Optional[np.ndarray]] = [None] * N
        infeas, max_viol, min_pair, min_obs = 0, 0.0, float("inf"), float("inf")
        for k in range(n_steps + 1):
            _, _, adj = _graph_stats(pos, R_comm)
            for i in range(N):
                lmems[i].update(grid.deposit_agents(pos[i : i + 1], sigma=sigma), 0.0, dt)
            nrbs = [(lmems[i].rho_bar + sum(lmems[j].rho_bar for j in np.flatnonzero(adj[i]))) / float(1 + len(np.flatnonzero(adj[i]))) for i in range(N)]
            for i in range(N):
                lmems[i].rho_bar = nrbs[i]
            a_nom = np.zeros_like(pos)
            for i in range(N):
                pi = _solve_pure_neumann_poisson(grid, phi - lmems[i].rho_bar, x0=psip[i])
                psip[i] = pi
                a_nom[i], _ = _compute_nom(grid, pi, pos[i : i + 1], vel[i : i + 1], np.zeros((1, 3)), a_max, L_dom)
            for d_arr, _ in grid.eval_obstacles_sdf(pos):
                min_obs = min(min_obs, float(np.min(d_arr) - r_safe))
            for i in range(N):
                for j in range(i + 1, N):
                    min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
            edges, lcons = _build_stop_curve_cons(pos, vel, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, n_samples=13, use_dt2_margin=use_dt2_margin)
            acc, fl, viol, _ = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, _edges_local_to_gen(N, edges, lcons))
            infeas += int(fl)
            max_viol = max(max_viol, viol)
            if k < n_steps:
                vn = vel + dt * acc
                pos = pos + dt * vel + 0.5 * (dt * dt) * acc
                vel = vn
        row = {"kind": kind, "dt2_margin": use_dt2_margin, "infeas": infeas, "calls": n_steps + 1, "max_viol": round(max_viol, 6), "d_min": round(min_pair, 4), "obs_min": round(min_obs, 4), "wall_s": round(time.perf_counter() - t0, 1)}
    print(f"[8C-EXT] {kind:20s} | dt2={int(use_dt2_margin)} | inf={row['infeas']}/{row['calls']} viol={row['max_viol']:.5f} | d={row['d_min']:.4f} obs={row['obs_min']:7.4f} | {row['wall_s']}s", flush=True)
    return row


def main():
    res: Dict = {"exp8a_qoco_vs_slsqp": [], "exp8b_admm_warm": [], "exp8c_dt2_margin": [], "exp8d_sat_vs_sglob": []}

    # 8A: QOCO vs SLSQP
    for name, fn, amax, T, sh in (
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (24, 24, 12)),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (24, 24, 12)),
        ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10)),
        ("crossing_14_a3.2", lambda: make_crossing_3d_2nd("braking"), 3.2, 16.0, (18, 18, 10)),
    ):
        for be in ("slsqp", "qoco"):
            res["exp8a_qoco_vs_slsqp"].append(run_coupled_exp(name, fn(), amax, T, sh, backend=be))

    # 8B: ADMM cold vs warm (local proj via QOCO!)
    for name, fn, amax, T, sh, Rc in (
        ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10), 4.0),
        ("crossing_14_a3.2", lambda: make_crossing_3d_2nd("braking"), 3.2, 16.0, (18, 18, 10), 4.0),
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (18, 18, 10), 4.0),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (18, 18, 10), 4.5),
    ):
        for w in (False, True):
            res["exp8b_admm_warm"].append(run_dist_admm_exp(name, fn(), amax, T, sh, Rc, warm=w))

    # 8C: O(dt^2) exact margin
    for mflag in (False, True):
        res["exp8c_dt2_margin"].append(run_coupled_exp("antipodal_swap_nocurl", make_antipodal_swap(False), 4.5, 16.0, (18, 18, 10), backend="qoco", use_dt2_margin=mflag))
        res["exp8c_dt2_margin"].append(run_ext_dt2("unknown_maze_R2.0", use_dt2_margin=mflag))
        res["exp8c_dt2_margin"].append(run_ext_dt2("gossip_R2.5", use_dt2_margin=mflag))
        res["exp8c_dt2_margin"].append(run_dist_admm_exp("ergodic_search", make_ergodic_search(), 4.5, 20.0, (18, 18, 10), 2.5, warm=True, use_dt2_margin=mflag))

    # 8D: local_sat vs global_conservative (curl=0, exact frozen Lyapunov)
    for name, fn, amax, T, sh in (
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (24, 24, 12)),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (24, 24, 12)),
        ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10)),
        ("grand_choreography", make_grand_choreography, 5.0, 28.0, (24, 24, 12)),
    ):
        for sm in ("local_sat", "global_conservative"):
            res["exp8d_sat_vs_sglob"].append(run_coupled_exp(name, fn(), amax, T, sh, backend="qoco", sat_mode=sm))

    (OUT / "stage8_summary.json").write_text(json.dumps(res, indent=2))
    print("[STAGE 8 COMPLETE] Saved", OUT / "stage8_summary.json")


if __name__ == "__main__":
    main()
