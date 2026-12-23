"""Stage 5c: One Centralized Zero-Heuristic Method (S5b Coupled Stop-Curve SOCP) Across ALL Remaining Scenarios.

Runs every scenario NOT yet tested with S5b `coupled` analytic stop-curve SOCP:
  - rest: persistent_patrol, grand_choreography, ergodic_search, heterogeneous_dual,
          herding_3d, dropout_join
  - ext:  unknown_maze (R_sens in {2.0, 3.0, 4.5, inf}),
          gossip (R_comm in {2.5, 4.0, 6.0, inf}),
          connectivity (no_conn_cbf vs exact global coupled lambda_2(L) CBF)

Together with Stage 5b's already-verified 4 scenarios (antipodal_swap_curl, crossing_14_a3.2,
narrow_passage, maze_3d — plus antipodal_swap_nocurl), 100% of HolyGrail2027 scenarios are
evaluated under the exact same zero-heuristic centralized S5b `coupled` SOCP.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.sim import _herding_phi_and_flux, _step_sheep
from hg.tasks import (
    ScenarioSpec,
    make_dropout_join,
    make_ergodic_search,
    make_grand_choreography,
    make_herding_3d,
    make_heterogeneous_dual,
    make_maze_3d,
    make_persistent_patrol,
)
from stage33_distributed_and_conn import _graph_stats, _smooth_lambda2_and_grad
from stage4_zero_heuristic import _solve_pure_neumann_poisson
from stage5_unified_socp import _compute_passivity_nom, _rebuild_grid_inplace
from stage5b_stop_curve_swap import _brk_pos_and_M, _solve_general_coupled_ball_socp

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)


def _coupled_stop_curve_step(
    pos: np.ndarray,
    vel: np.ndarray,
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    d_safe: float,
    r_safe: float,
    dt: float,
    grid: Grid3D,
    obs_sdf_fn,
    prev_acc: Optional[np.ndarray] = None,
    n_samples: int = 13,
    sense_mask_now: Optional[List[np.ndarray]] = None,
    lam2_row: Optional[Tuple[np.ndarray, float]] = None,
) -> Tuple[np.ndarray, int, float, float, float, float]:
    N = pos.shape[0]
    min_pair = float("inf")
    for i in range(N):
        for j in range(i + 1, N):
            min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
    obs_now = obs_sdf_fn(pos)
    min_obs = float("inf")
    for d_arr, _ in obs_now:
        min_obs = min(min_obs, float(np.min(d_arr) - r_safe))

    # Precompute stop-curve samples once per agent when needed
    t_stops = np.linalg.norm(vel, axis=-1) / a_max_vec
    gen_rows: List[Tuple[np.ndarray, float]] = []

    # 1. Pairwise stop-curve separation
    for i in range(N):
        for j in range(i + 1, N):
            t_max = max(float(t_stops[i]), float(t_stops[j]))
            # Quick spatial cull before building curve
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
                row = np.zeros(3 * N, dtype=np.float64)
                row[3 * i : 3 * i + 3] = nm @ Mi[m]
                row[3 * j : 3 * j + 3] = -(nm @ Mj[m])
                gen_rows.append((row, d_safe - dm))

    # 2. Static obstacle & box wall stop-curve constraints (multi-sample for convex SDF interior dips)
    for i in range(N):
        ti = float(t_stops[i])
        ts = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, n_samples)
        pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
        obs_pts = obs_sdf_fn(pbi)
        for oi, (d_arr, g_arr) in enumerate(obs_pts):
            if sense_mask_now is not None and not bool(sense_mask_now[oi][i]):
                continue
            m = int(np.argmin(d_arr))
            dm = float(d_arr[m])
            if dm > r_safe + 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                continue
            row = np.zeros(3 * N, dtype=np.float64)
            row[3 * i : 3 * i + 3] = g_arr[m] @ Mi[m]
            gen_rows.append((row, r_safe - dm))

        for ax in range(3):
            for sgn, bval in ((1.0, grid.lo[ax] + r_safe), (-1.0, grid.hi[ax] - r_safe)):
                hs = sgn * (pbi[:, ax] - bval)
                m = int(np.argmin(hs))
                hm = float(hs[m])
                if hm > 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                    continue
                e = np.zeros(3)
                e[ax] = sgn
                row = np.zeros(3 * N, dtype=np.float64)
                row[3 * i : 3 * i + 3] = e @ Mi[m]
                gen_rows.append((row, -hm))

    # 3. Optional exact global algebraic connectivity row (NO w_share heuristic!)
    if lam2_row is not None:
        gen_rows.append(lam2_row)

    acc, fl, viol = _solve_general_coupled_ball_socp(a_nom, a_max_vec, gen_rows, x0_hint=prev_acc)
    return acc, int(fl), viol, (0.0 if fl else viol), min_pair, min_obs


def run_core_coupled(name: str, spec: ScenarioSpec, a_max_groups: List[float], T: float, shape: Tuple[int, int, int], dt: float = 0.04) -> Dict:
    t0 = time.perf_counter()
    spec.shape = shape
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    n_steps = int(round(T / dt))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe

    n_init = spec.init_positions.shape[0]
    n_join = sum(ev.new_positions.shape[0] for ev in spec.pop_events if ev.kind == "join" and ev.new_positions is not None)
    n_cap = n_init + n_join
    pos = np.zeros((n_cap, 3), dtype=np.float64)
    vel = np.zeros((n_cap, 3), dtype=np.float64)
    pos[:n_init] = spec.init_positions
    active = np.zeros(n_cap, dtype=bool)
    active[:n_init] = True
    gids = np.zeros(n_cap, dtype=np.int32)
    gids[:n_init] = np.asarray(spec.init_group_ids, dtype=np.int32)
    n_spawned = n_init
    triggered = [False] * len(spec.pop_events)

    sheep = spec.sheep_init.copy() if spec.sheep_init is not None else None
    sheep_d0 = float(np.mean(np.linalg.norm(sheep - spec.herding_goal, axis=-1))) if (sheep is not None and spec.herding_goal is not None) else None
    site_visits = np.zeros(len(spec.patrol_sites)) if spec.patrol_sites else None

    n_groups = len(spec.groups)
    mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_prev: List[Optional[np.ndarray]] = [None] * n_groups

    infeas = 0
    mv = 0.0
    mvf = 0.0
    mp = float("inf")
    mo = float("inf")
    vmax = 0.0
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    first_infeas_t = None
    prev_acc = None

    for k in range(n_steps + 1):
        t = k * dt
        for ei, ev in enumerate(spec.pop_events):
            if (not triggered[ei]) and t >= ev.t - 1e-9:
                triggered[ei] = True
                if ev.kind == "drop":
                    for di in ev.indices:
                        if 0 <= di < n_cap:
                            active[di] = False
                elif ev.kind == "join" and ev.new_positions is not None:
                    m = ev.new_positions.shape[0]
                    pos[n_spawned : n_spawned + m] = ev.new_positions
                    vel[n_spawned : n_spawned + m] = 0.0
                    active[n_spawned : n_spawned + m] = True
                    gids[n_spawned : n_spawned + m] = np.asarray(ev.new_group_ids, dtype=np.int32)
                    n_spawned += m
                prev_acc = None

        act_idx = np.flatnonzero(active)
        p_act, v_act, g_act = pos[act_idx], vel[act_idx], gids[act_idx]
        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                site_visits[si] += float(np.sum(np.linalg.norm(p_act - np.array(sc), axis=-1) <= srad * 1.35))

        a_nom = np.zeros_like(p_act)
        a_max_vec = np.array([a_max_groups[int(g)] for g in g_act], dtype=np.float64)
        E_tot = 0.0
        for gid, gt in enumerate(spec.groups):
            idx_g = np.flatnonzero(g_act == gid)
            if idx_g.size == 0:
                continue
            if spec.context_aware and sheep is not None and spec.herding_goal is not None:
                phi_raw, flux_grid = _herding_phi_and_flux(grid.pts, sheep, spec.herding_goal)
                v_flux = grid.sample_vector_field(flux_grid, p_act[idx_g])
            else:
                phi_raw = gt.phi_fn(grid.pts, t)
                v_flux = gt.flux_fn(p_act[idx_g], t)
            phi_tilde = grid.normalize(phi_raw)
            rho = grid.deposit_agents(p_act[idx_g], sigma=sigma)
            rb = mems[gid].update(rho, float(gt.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi_tilde - rb, x0=psi_prev[gid])
            psi_prev[gid] = psi
            E_tot += compute_ergodic_energy(grid, phi_tilde, rb, psi)
            a_nom[idx_g] = _compute_passivity_nom(grid, psi, p_act[idx_g], v_act[idx_g], v_flux, float(a_max_groups[gid]), L_dom)

        acc, inf_k, v_k, vf_k, mp_k, mo_k = _coupled_stop_curve_step(
            p_act, v_act, a_nom, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, prev_acc=prev_acc
        )
        prev_acc = acc
        infeas += inf_k
        if inf_k > 0 and first_infeas_t is None:
            first_infeas_t = round(t, 2)
        mv = max(mv, v_k)
        mvf = max(mvf, vf_k)
        mp = min(mp, mp_k)
        mo = min(mo, mo_k)
        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg
        E_min = min(E_min, E_avg)
        vmax = max(vmax, float(np.max(np.linalg.norm(v_act, axis=-1))))

        if k < n_steps:
            vn = v_act + dt * acc
            pos[act_idx] = p_act + dt * v_act + 0.5 * (dt * dt) * acc
            vel[act_idx] = vn
            if sheep is not None and spec.herding_goal is not None:
                sheep = _step_sheep(sheep, pos[act_idx], spec.bounds, dt, spec.herding_goal)

    duty = [round(float(x), 3) for x in (site_visits / np.sum(site_visits))] if (site_visits is not None and np.sum(site_visits) > 0) else None
    herding = None
    if sheep is not None and spec.herding_goal is not None and sheep_d0 is not None:
        d1 = float(np.mean(np.linalg.norm(sheep - spec.herding_goal, axis=-1)))
        cap = int(np.sum(np.linalg.norm(sheep - spec.herding_goal, axis=-1) <= spec.herding_goal_radius))
        herding = {"d0": round(sheep_d0, 2), "d1": round(d1, 2), "captured": f"{cap}/{sheep.shape[0]}"}

    row = {
        "scenario": name,
        "mode": "coupled_stopcurve",
        "d_safe": d_safe,
        "infeas": infeas,
        "calls": n_steps + 1,
        "first_infeas_t": first_infeas_t,
        "max_viol": round(mv, 4),
        "max_viol_feas": round(mvf, 6),
        "d_min": round(mp, 3),
        "obs_min": round(mo, 3),
        "v_max": round(vmax, 2),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "duty": duty,
        "herding": herding,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5c] {name:20s} | infeas={infeas:2d}/{row['calls']:3d} | viol={row['max_viol']:.3f} (f={row['max_viol_feas']:.5f}) | d={row['d_min']:.3f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | v={row['v_max']:.2f} | E={row['E_init']:.4f}->{row['E_final']:.5f} | duty={duty} herd={herding} | {row['wall_s']}s", flush=True)
    return row


def run_unknown_maze_s5c(R_sens: float) -> Dict:
    t0 = time.perf_counter()
    spec = make_maze_3d()
    spec.shape = (24, 24, 12)
    T, dt, a_max = 30.0, 0.04, 4.5
    true_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    true_free = true_grid.free
    n_true_occ = int(np.sum(~true_free))
    oracle = not np.isfinite(R_sens)
    known_occ = (~true_free).copy() if oracle else np.zeros_like(true_free, dtype=bool)
    belief_grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=[])
    if oracle:
        _rebuild_grid_inplace(belief_grid, known_occ, None)

    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    gt = spec.groups[0]
    n_steps = int(round(T / dt))
    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    mem = ForgettingMemory(belief_grid)
    psi_prev = None
    pts_flat = belief_grid.pts.reshape(-1, 3)
    true_occ_flat = (~true_free).ravel()

    rebuilds = 0
    infeas = 0
    mv = 0.0
    mp = float("inf")
    mo = float("inf")
    E_final = 0.0
    prev_acc = None

    for k in range(n_steps + 1):
        t = k * dt
        if not oracle:
            new_disc = np.zeros_like(true_occ_flat, dtype=bool)
            for i in range(N):
                new_disc |= (np.sum((pts_flat - pos[i]) ** 2, axis=-1) <= R_sens * R_sens) & true_occ_flat
            added = new_disc.reshape(spec.shape) & (~known_occ)
            if np.any(added):
                known_occ |= added
                psi_prev = _rebuild_grid_inplace(belief_grid, known_occ, psi_prev)
                rebuilds += 1

        L_dom = (belief_grid.n_free * belief_grid.dV) ** (1.0 / 3.0)
        phi_tilde = belief_grid.normalize(gt.phi_fn(belief_grid.pts, t))
        rho = belief_grid.deposit_agents(pos, sigma=sigma)
        rb = mem.update(rho, float(gt.lam_fn(t)), dt)
        psi = _solve_pure_neumann_poisson(belief_grid, phi_tilde - rb, x0=psi_prev)
        psi_prev = psi
        E_final = compute_ergodic_energy(belief_grid, phi_tilde, rb, psi)
        a_nom = _compute_passivity_nom(belief_grid, psi, pos, vel, gt.flux_fn(pos, t), a_max, L_dom)

        obs_now = true_grid.eval_obstacles_sdf(pos)
        sense_mask = None if oracle else [(d_arr <= R_sens) for d_arr, _ in obs_now]
        acc, inf_k, v_k, _, mp_k, mo_k = _coupled_stop_curve_step(
            pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, true_grid, true_grid.eval_obstacles_sdf,
            prev_acc=prev_acc, sense_mask_now=sense_mask,
        )
        prev_acc = acc
        infeas += inf_k
        mv = max(mv, v_k)
        mp = min(mp, mp_k)
        mo = min(mo, mo_k)
        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    tag = "oracle" if oracle else f"R{R_sens:.1f}"
    row = {
        "tag": tag,
        "R_sens": None if oracle else R_sens,
        "crossed": f"{int(np.sum(pos[:, 0] > 2.3))}/{N}",
        "discovered_pct": round(100.0 * float(np.sum(known_occ)) / max(n_true_occ, 1), 1),
        "rebuilds": rebuilds,
        "infeas": infeas,
        "calls": n_steps + 1,
        "max_viol": round(mv, 4),
        "d_min": round(mp, 3),
        "d_safe": d_safe,
        "obs_min": round(mo, 3),
        "E_final": round(float(E_final), 5),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5c-3.2] {tag:6s} | cross={row['crossed']} | disc={row['discovered_pct']:5.1f}% | reb={rebuilds:3d} | infeas={infeas:2d}/{row['calls']} | viol={row['max_viol']:.3f} | d={row['d_min']:.3f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | E={row['E_final']:.5f} | {row['wall_s']}s", flush=True)
    return row


def run_gossip_s5c(R_comm: float) -> Dict:
    t0 = time.perf_counter()
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)
    T, dt, a_max = 20.0, 0.04, 4.5
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    phi_tilde = grid.normalize(spec.groups[0].phi_fn(grid.pts, 0.0))
    N = spec.init_positions.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    n_steps = int(round(T / dt))
    oracle = not np.isfinite(R_comm)

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    global_mem = ForgettingMemory(grid)
    local_mems = [ForgettingMemory(grid) for _ in range(N)]
    psi_local_prev: List[Optional[np.ndarray]] = [None] * N
    psi_global_prev: Optional[np.ndarray] = None
    infeas = 0
    mv = 0.0
    mp = float("inf")
    mo = float("inf")
    E_init = 0.0
    E_final = 0.0
    degs, comps = [], []
    prev_acc = None

    for k in range(n_steps + 1):
        rb_g = global_mem.update(grid.deposit_agents(pos, sigma=sigma), 0.0, dt)
        psi_g = _solve_pure_neumann_poisson(grid, phi_tilde - rb_g, x0=psi_global_prev)
        psi_global_prev = psi_g
        E_g = compute_ergodic_energy(grid, phi_tilde, rb_g, psi_g)
        if k == 0:
            E_init = E_g
        E_final = E_g
        if oracle:
            degs.append(N - 1.0)
            comps.append(1)
            a_nom = _compute_passivity_nom(grid, psi_g, pos, vel, np.zeros_like(pos), a_max, L_dom)
        else:
            avg_deg, n_comp, adj = _graph_stats(pos, R_comm)
            degs.append(avg_deg)
            comps.append(n_comp)
            for i in range(N):
                local_mems[i].update(grid.deposit_agents(pos[i : i + 1], sigma=sigma), 0.0, dt)
            new_rbs = []
            for i in range(N):
                nbrs = np.flatnonzero(adj[i])
                acc_rb = local_mems[i].rho_bar.copy()
                for j in nbrs:
                    acc_rb += local_mems[j].rho_bar
                new_rbs.append(acc_rb / float(1 + nbrs.size))
            for i in range(N):
                local_mems[i].rho_bar = new_rbs[i]
            a_nom = np.zeros_like(pos)
            for i in range(N):
                psi_i = _solve_pure_neumann_poisson(grid, phi_tilde - local_mems[i].rho_bar, x0=psi_local_prev[i])
                psi_local_prev[i] = psi_i
                a_nom[i] = _compute_passivity_nom(grid, psi_i, pos[i : i + 1], vel[i : i + 1], np.zeros((1, 3)), a_max, L_dom)[0]

        acc, inf_k, v_k, _, mp_k, mo_k = _coupled_stop_curve_step(
            pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, prev_acc=prev_acc
        )
        prev_acc = acc
        infeas += inf_k
        mv = max(mv, v_k)
        mp = min(mp, mp_k)
        mo = min(mo, mo_k)
        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    tag = "global" if oracle else f"R{R_comm:.1f}"
    row = {
        "tag": tag,
        "R_comm": None if oracle else R_comm,
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "avg_deg": round(float(np.mean(degs)), 2),
        "max_comps": int(np.max(comps)),
        "mean_comps": round(float(np.mean(comps)), 2),
        "infeas": infeas,
        "calls": n_steps + 1,
        "max_viol": round(mv, 4),
        "d_min": round(mp, 3),
        "d_safe": d_safe,
        "obs_min": round(mo, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5c-3.3a] {tag:6s} | E={row['E_init']:.4f}->{row['E_final']:.5f} | deg={row['avg_deg']:4.1f} | comps={row['max_comps']}/{row['mean_comps']:.2f} | infeas={infeas:2d}/{row['calls']} | viol={row['max_viol']:.3f} | d={row['d_min']:.3f} | obs={row['obs_min']:6.3f} | {row['wall_s']}s", flush=True)
    return row


def run_connectivity_s5c(use_conn: bool) -> Dict:
    t0 = time.perf_counter()
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)
    T, dt, a_max = 20.0, 0.04, 4.5
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    omega0 = float(np.sqrt(a_max / L_dom))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    phi_tilde = grid.normalize(spec.groups[0].phi_fn(grid.pts, 0.0))
    N = spec.init_positions.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    n_steps = int(round(T / dt))
    r_comm, lam2_eps = 3.8, 0.35

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    mem = ForgettingMemory(grid)
    psi_prev = None
    infeas = 0
    mv = 0.0
    mp = float("inf")
    mo = float("inf")
    lam2_hist, comp_hist = [], []
    E_final = 0.0
    prev_acc = None

    for k in range(n_steps + 1):
        rb = mem.update(grid.deposit_agents(pos, sigma=sigma), 0.0, dt)
        psi = _solve_pure_neumann_poisson(grid, phi_tilde - rb, x0=psi_prev)
        psi_prev = psi
        E_final = compute_ergodic_energy(grid, phi_tilde, rb, psi)
        a_nom = _compute_passivity_nom(grid, psi, pos, vel, np.zeros_like(pos), a_max, L_dom)

        lam2, g_lam2 = _smooth_lambda2_and_grad(pos, r_c=r_comm * 0.88, w_s=0.45)
        _, n_comp, _ = _graph_stats(pos, r_comm)
        lrow = None
        if use_conn and float(np.linalg.norm(g_lam2)) > 1e-6:
            # Exact GLOBAL 2nd-order linear constraint (NO w_share split!)
            gf = g_lam2.reshape(-1)
            vf = vel.reshape(-1)
            rhs = -2.0 * omega0 * float(np.dot(gf, vf)) - (omega0 * omega0) * (lam2 - lam2_eps)
            lrow = (gf, rhs)

        acc, inf_k, v_k, _, mp_k, mo_k = _coupled_stop_curve_step(
            pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf,
            prev_acc=prev_acc, lam2_row=lrow,
        )
        prev_acc = acc
        infeas += inf_k
        mv = max(mv, v_k)
        mp = min(mp, mp_k)
        mo = min(mo, mo_k)
        lam2_hist.append(lam2)
        comp_hist.append(n_comp)
        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    tag = "with_global_lambda2" if use_conn else "no_conn_cbf"
    row = {
        "tag": tag,
        "lam2_min": round(float(np.min(lam2_hist)), 3),
        "lam2_final": round(float(lam2_hist[-1]), 3),
        "max_comps": int(np.max(comp_hist)),
        "pct_connected": round(100.0 * float(np.mean(np.array(comp_hist) == 1)), 1),
        "E_final": round(float(E_final), 5),
        "infeas": infeas,
        "calls": n_steps + 1,
        "max_viol": round(mv, 4),
        "d_min": round(mp, 3),
        "obs_min": round(mo, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5c-3.3b] {tag:19s} | lam2_min={row['lam2_min']:.3f} | conn={row['pct_connected']:5.1f}% (max_c={row['max_comps']}) | E={row['E_final']:.5f} | infeas={infeas:2d}/{row['calls']} | viol={row['max_viol']:.3f} | d={row['d_min']:.3f} | obs={row['obs_min']:6.3f} | {row['wall_s']}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["rest", "ext"], required=True)
    args = ap.parse_args()
    res: Dict = {}
    if args.part == "rest":
        specs = [
            ("persistent_patrol", make_persistent_patrol(), [4.5], 36.0, (24, 24, 12)),
            ("grand_choreography", make_grand_choreography(), [5.0], 28.0, (24, 24, 12)),
            ("ergodic_search", make_ergodic_search(), [4.5], 20.0, (24, 24, 12)),
            ("heterogeneous_dual", make_heterogeneous_dual(), [4.5, 2.5], 22.0, (24, 24, 12)),
            ("herding_3d", make_herding_3d(), [4.5], 26.0, (24, 24, 12)),
            ("dropout_join", make_dropout_join(), [4.5], 18.0, (24, 24, 12)),
        ]
        res["rest"] = [run_core_coupled(n, spc, ams, T, sh) for n, spc, ams, T, sh in specs]
    else:
        res["unknown_maze"] = [run_unknown_maze_s5c(r) for r in (2.0, 3.0, 4.5, float("inf"))]
        res["gossip"] = [run_gossip_s5c(r) for r in (2.5, 4.0, 6.0, float("inf"))]
        res["connectivity"] = [run_connectivity_s5c(u) for u in (False, True)]

    out_file = OUT / f"stage5c_{args.part}.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"[STAGE 5c {args.part.upper()} COMPLETE] Saved {out_file}")


if __name__ == "__main__":
    main()
