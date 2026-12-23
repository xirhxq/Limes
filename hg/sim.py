"""Unified zero-switch simulation engine for HolyGrail2027 (1st- and 2nd-order)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .cbf import solve_single_agent_cbf_qp
from .field import (
    BoxObstacle,
    CylinderObstacle,
    ForgettingMemory,
    Grid3D,
    compute_ergodic_energy,
)
from .tasks import ScenarioSpec


def _sat_norm(vec: np.ndarray, vmax: float) -> np.ndarray:
    n = np.linalg.norm(vec, axis=-1, keepdims=True)
    scale = np.where(n > 1e-12, vmax * np.tanh(n / max(vmax, 1e-6)) / np.maximum(n, 1e-12), 0.0)
    return vec * scale


def _clip_norm(vec: np.ndarray, vmax: float) -> np.ndarray:
    n = np.linalg.norm(vec, axis=-1, keepdims=True)
    scale = np.where(n > vmax, vmax / np.maximum(n, 1e-12), 1.0)
    return vec * scale


def _serialize_obstacles(obstacles) -> str:
    items = []
    for obs in obstacles:
        if isinstance(obs, BoxObstacle):
            items.append({"type": "box", "lo": list(obs.lo), "hi": list(obs.hi), "rounding": obs.rounding})
        elif isinstance(obs, CylinderObstacle):
            items.append(
                {
                    "type": "cylinder",
                    "cx": obs.cx,
                    "cy": obs.cy,
                    "radius": obs.radius,
                    "z_lo": obs.z_lo,
                    "z_hi": obs.z_hi,
                }
            )
    return json.dumps(items)


def _step_sheep(
    sheep: np.ndarray,
    shepherds: np.ndarray,
    bounds,
    dt: float,
    goal: np.ndarray,
) -> np.ndarray:
    """Simple flocking + shepherd-fleeing non-cooperative agents (for herding_3d)."""
    n = sheep.shape[0]
    vel = np.zeros_like(sheep)
    center = np.mean(sheep, axis=0)
    lo = np.array([bounds[0][0] + 0.65, bounds[1][0] + 0.65, bounds[2][0] + 0.65])
    hi = np.array([bounds[0][1] - 0.65, bounds[1][1] - 0.65, bounds[2][1] - 0.65])

    for i in range(n):
        p = sheep[i]
        v = np.zeros(3, dtype=np.float64)
        # Weak cohesion toward flock centroid
        v += 0.35 * (center - p)
        # Pairwise separation among sheep
        for j in range(n):
            if j == i:
                continue
            diff = p - sheep[j]
            d = float(np.linalg.norm(diff))
            if 1e-6 < d < 1.15:
                v += 1.4 * (1.15 - d) * (diff / d)
        # Strong flee away from nearby shepherds
        for s in shepherds:
            diff = p - s
            d = float(np.linalg.norm(diff))
            if 1e-6 < d < 3.0:
                v += 4.2 * ((3.0 - d) / 3.0) ** 1.4 * (diff / d)
        # Soft wall repulsion
        for ax in range(3):
            if p[ax] < lo[ax] + 0.8:
                v[ax] += 2.5 * (lo[ax] + 0.8 - p[ax])
            if p[ax] > hi[ax] - 0.8:
                v[ax] -= 2.5 * (p[ax] - (hi[ax] - 0.8))
        nrm = float(np.linalg.norm(v))
        if nrm > 1.85:
            v = v * (1.85 / nrm)
        vel[i] = v

    return np.clip(sheep + dt * vel, lo, hi)


def _herding_phi_and_flux(pts: np.ndarray, sheep: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth blend from behind-flock pushing crescent to goal-holding containment ring."""
    c = np.mean(sheep, axis=0)
    to_goal = goal - c
    dist_g = float(np.linalg.norm(to_goal))
    d_hat = to_goal / max(dist_g, 1e-6)
    up = np.array([0.0, 0.0, 1.0]) if abs(d_hat[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d_hat, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d_hat, e1)

    # Pushing crescent behind the flock (pushes flock toward goal)
    r_arc = 2.05
    rel = pts - c
    proj_d = np.sum(rel * d_hat, axis=-1)
    rad = np.linalg.norm(rel, axis=-1)
    cos_behind = -proj_d / np.maximum(rad, 1e-6)
    phi_push = np.exp(-((rad - r_arc) ** 2) / (2.0 * 0.45 ** 2) - ((cos_behind - 0.72) ** 2) / (2.0 * 0.36 ** 2))

    # Containment ring around goal (holds flock smoothly inside goal pen without overshooting!)
    rel_g = pts - goal
    rad_g = np.linalg.norm(rel_g, axis=-1)
    phi_hold = np.exp(-((rad_g - 2.65) ** 2) / (2.0 * 0.48 ** 2) - ((rel_g[..., 2]) ** 2) / (2.0 * 0.9 ** 2))

    # Smooth continuous transition weight w_hold in [0, 1] as flock enters the pen
    w_hold = float(np.exp(-((dist_g / 1.55) ** 2)))
    phi = (1.0 - w_hold) * phi_push + w_hold * phi_hold + 1e-4

    # Gentle swirl when holding, lateral sweep when pushing
    r_perp = np.hypot(np.sum(rel * e1, axis=-1), np.sum(rel * e2, axis=-1))
    flux_push = 0.35 * (np.cross(d_hat, rel) / np.maximum(r_perp[..., None], 0.4)) * np.exp(-((rad - r_arc) ** 2) / (2.0 * 0.8 ** 2))[..., None] * np.clip(cos_behind, 0.0, 1.0)[..., None]
    ax_z = np.array([0.0, 0.0, 1.0])
    tang_g = np.cross(ax_z, rel_g)
    flux_hold = 0.75 * (tang_g / np.maximum(np.linalg.norm(tang_g, axis=-1, keepdims=True), 1e-6)) * np.exp(-((rad_g - 2.65) ** 2) / (2.0 * 0.7 ** 2))[..., None]
    flux = (1.0 - w_hold) * flux_push + w_hold * flux_hold
    return phi, flux


def run_scenario(spec: ScenarioSpec, out_path: Path, n_field_snaps: int = 36) -> Dict:
    t0_wall = time.perf_counter()
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles, obstacle_pad=0.0)
    n_steps = int(round(spec.T / spec.dt))
    snap_every = max(1, n_steps // max(n_field_snaps - 1, 1))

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

    sheep = spec.sheep_init.copy() if spec.sheep_init is not None else None
    sheep_hist = np.full((n_steps + 1, sheep.shape[0], 3), np.nan, dtype=np.float32) if sheep is not None else None

    memories = [ForgettingMemory(grid) for _ in spec.groups]
    psi_prev = [None for _ in spec.groups]

    ts = np.zeros(n_steps + 1, dtype=np.float64)
    pos_hist = np.full((n_steps + 1, n_cap, 3), np.nan, dtype=np.float32)
    vel_hist = np.zeros((n_steps + 1, n_cap, 3), dtype=np.float32)
    act_hist = np.zeros((n_steps + 1, n_cap), dtype=bool)
    lam_hist = np.zeros(n_steps + 1, dtype=np.float32)
    energy_hist = np.zeros(n_steps + 1, dtype=np.float32)
    min_pair_hist = np.full(n_steps + 1, np.inf, dtype=np.float32)
    min_obs_hist = np.full(n_steps + 1, np.inf, dtype=np.float32)
    target_hist = np.full((n_steps + 1, 3), np.nan, dtype=np.float32)
    infeas_steps = 0
    infeas_events = 0
    max_saf_viol = 0.0
    first_infeas_t = None
    first_infeas_info = None
    n_qp_calls = 0

    # Patrol site duty accounting
    site_visits = np.zeros(len(spec.patrol_sites), dtype=np.float64) if spec.patrol_sites else None

    snap_indices: List[int] = []
    phi_snaps: List[np.ndarray] = []
    rho_bar_snaps: List[np.ndarray] = []
    psi_snaps: List[np.ndarray] = []
    flux_snaps: List[np.ndarray] = []
    grad_psi_snaps: List[np.ndarray] = []

    triggered = [False] * len(spec.pop_events)
    n_groups = len(spec.groups)
    is_2nd = spec.cbf.dynamics == "second_order"
    vol_scale = grid.n_free * grid.dV

    for k in range(n_steps + 1):
        t = k * spec.dt
        ts[k] = t

        for e_idx, ev in enumerate(spec.pop_events):
            if (not triggered[e_idx]) and t >= ev.t - 1e-9:
                triggered[e_idx] = True
                if ev.kind == "drop":
                    for di in ev.indices:
                        if 0 <= di < n_cap:
                            active[di] = False
                elif ev.kind == "join" and ev.new_positions is not None:
                    m = ev.new_positions.shape[0]
                    pos[n_spawned : n_spawned + m] = ev.new_positions
                    vel[n_spawned : n_spawned + m] = 0.0
                    active[n_spawned : n_spawned + m] = True
                    if ev.new_group_ids is not None:
                        gids[n_spawned : n_spawned + m] = np.asarray(ev.new_group_ids, dtype=np.int32)
                    n_spawned += m

        act_idx = np.flatnonzero(active)
        p_act = pos[act_idx]
        v_act = vel[act_idx]
        g_act = gids[act_idx]

        # Record patrol site duty
        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                dists = np.linalg.norm(p_act - np.array(sc), axis=-1)
                site_visits[si] += float(np.sum(dists <= srad * 1.35))

        u_nom_act = np.zeros_like(p_act)
        E_total = 0.0
        phi_agg = np.zeros(grid.free.shape, dtype=np.float32)
        rho_bar_agg = np.zeros(grid.free.shape, dtype=np.float32)
        psi_agg = np.zeros(grid.free.shape, dtype=np.float32)
        flux_agg = np.zeros(grid.free.shape + (3,), dtype=np.float32)
        grad_agg = np.zeros(grid.free.shape + (3,), dtype=np.float32)

        save_snap = (k % snap_every == 0) or (k == n_steps)

        for g_id, gtask in enumerate(spec.groups):
            mask_g = g_act == g_id
            idx_g = np.flatnonzero(mask_g)
            if idx_g.size == 0 and not save_snap:
                continue

            p_g = p_act[idx_g]
            if spec.context_aware and sheep is not None and spec.herding_goal is not None:
                phi_raw, flux_grid = _herding_phi_and_flux(grid.pts, sheep, spec.herding_goal)
                v_flux_g = grid.sample_vector_field(flux_grid, p_g) if idx_g.size > 0 else np.zeros((0, 3))
            else:
                phi_raw = gtask.phi_fn(grid.pts, t)
                flux_grid = gtask.flux_fn(grid.pts, t) if save_snap else None
                v_flux_g = gtask.flux_fn(p_g, t) if idx_g.size > 0 else np.zeros((0, 3))

            phi_tilde = grid.normalize(phi_raw)
            lam = float(gtask.lam_fn(t))
            rho = grid.deposit_agents(p_g, sigma=gtask.sigma)
            rho_bar = memories[g_id].update(rho, lam, spec.dt)

            rhs = phi_tilde - rho_bar
            psi = grid.solve_potential(rhs, kappa=gtask.kappa, D=gtask.D, x0=psi_prev[g_id])
            psi_prev[g_id] = psi
            grad_psi = grid.gradient_grid(psi)
            E_total += compute_ergodic_energy(grid, phi_tilde, rho_bar, psi)

            g_umax = spec.group_u_max[g_id] if (spec.group_u_max and g_id < len(spec.group_u_max)) else spec.cbf.u_max
            if idx_g.size > 0:
                g_samp = grid.sample_vector_field(grad_psi, p_g)
                v_field = _sat_norm((gtask.k_f * vol_scale) * g_samp, g_umax)
                u_nom_act[idx_g] = _clip_norm(v_field + gtask.k_j * v_flux_g, g_umax)

            if save_snap:
                w = 1.0 / n_groups
                phi_agg += (w * phi_tilde).astype(np.float32)
                rho_bar_agg += (w * rho_bar).astype(np.float32)
                psi_agg += (w * psi).astype(np.float32)
                grad_agg += (w * grad_psi).astype(np.float32)
                if flux_grid is not None:
                    flux_agg += (w * flux_grid).astype(np.float32)

        obs_sdf = grid.eval_obstacles_sdf(p_act)

        # Optional fluid congestion throttling (planning-level compressibility; zero gamma*, zero Backup-CBF)
        if spec.cbf.congestion_gain > 0.0:
            c_gain = spec.cbf.congestion_gain
            inv2r2 = 1.0 / (2.0 * spec.cbf.congestion_radius ** 2)
            inv2rw2 = 1.0 / (2.0 * spec.cbf.congestion_wall_radius ** 2)
            for loc_i in range(p_act.shape[0]):
                vd = u_nom_act[loc_i]
                spd = float(np.linalg.norm(vd))
                if spd < 1e-4:
                    continue
                u_hat = vd / spd
                crowd = 0.0
                for loc_j in range(p_act.shape[0]):
                    if loc_j == loc_i:
                        continue
                    rel = p_act[loc_j] - p_act[loc_i]
                    d = float(np.linalg.norm(rel))
                    if 1e-6 < d < 3.0 * spec.cbf.congestion_radius:
                        align = max(0.0, float(np.dot(u_hat, rel / d)))
                        crowd += align * float(np.exp(-d * d * inv2r2))
                for dist_arr, grad_arr in obs_sdf:
                    d_o = max(float(dist_arr[loc_i]) - spec.cbf.r_safe, 0.0)
                    if d_o < 2.8 * spec.cbf.congestion_wall_radius:
                        # Positive when nominal velocity points straight into the obstacle face
                        into = max(0.0, float(-np.dot(u_hat, grad_arr[loc_i])))
                        crowd += 1.5 * into * float(np.exp(-d_o * d_o * inv2rw2))
                u_nom_act[loc_i] = vd / (1.0 + c_gain * crowd)

        ctrl_act = np.zeros_like(p_act)
        min_pair = float("inf")
        min_obs = float("inf")
        step_had_infeas = False
        for loc_i in range(p_act.shape[0]):
            c_i, info = solve_single_agent_cbf_qp(
                loc_i, p_act, u_nom_act[loc_i], grid, spec.cbf, obs_sdf,
                velocities=v_act if is_2nd else None,
            )
            ctrl_act[loc_i] = c_i
            n_qp_calls += 1
            if info["infeasible"]:
                infeas_events += 1
                step_had_infeas = True
                if first_infeas_t is None:
                    first_infeas_t = round(t, 3)
                    first_infeas_info = {
                        "t": round(t, 3),
                        "agent": int(act_idx[loc_i]),
                        "n_coll": info["n_coll"],
                        "n_obs": info["n_obs"],
                        "min_pair": round(info["min_pair_dist"], 3),
                        "min_obs": round(info["min_obs_clear"], 3),
                        "max_viol": round(info["max_viol"], 4),
                    }
            if info["max_viol"] > max_saf_viol:
                max_saf_viol = info["max_viol"]
            if info["min_pair_dist"] < min_pair:
                min_pair = info["min_pair_dist"]
            if info["min_obs_clear"] < min_obs:
                min_obs = info["min_obs_clear"]
        if step_had_infeas:
            infeas_steps += 1

        # Record frame
        pos_hist[k, act_idx] = p_act.astype(np.float32)
        vel_hist[k, act_idx] = v_act.astype(np.float32) if is_2nd else ctrl_act.astype(np.float32)
        act_hist[k] = active
        lam_hist[k] = float(spec.groups[0].lam_fn(t))
        energy_hist[k] = float(E_total / n_groups)
        min_pair_hist[k] = min_pair
        min_obs_hist[k] = min_obs
        if sheep is not None and sheep_hist is not None:
            sheep_hist[k] = sheep.astype(np.float32)
            target_hist[k] = spec.herding_goal.astype(np.float32)
        elif spec.target_fn is not None:
            target_hist[k] = np.asarray(spec.target_fn(t), dtype=np.float32)

        if save_snap:
            snap_indices.append(k)
            phi_snaps.append(phi_agg)
            rho_bar_snaps.append(rho_bar_agg)
            psi_snaps.append(psi_agg)
            grad_psi_snaps.append(grad_agg)
            flux_snaps.append(flux_agg)

        # Advance state
        if k < n_steps:
            if is_2nd:
                v_next = v_act + spec.dt * ctrl_act
                pos[act_idx] = p_act + spec.dt * v_act + 0.5 * (spec.dt ** 2) * ctrl_act
                vel[act_idx] = v_next
            else:
                pos[act_idx] = p_act + spec.dt * ctrl_act
                vel[act_idx] = ctrl_act
            if sheep is not None and spec.herding_goal is not None:
                sheep = _step_sheep(sheep, pos[act_idx], spec.bounds, spec.dt, spec.herding_goal)

    wall_s = time.perf_counter() - t0_wall
    finite_pair = min_pair_hist[np.isfinite(min_pair_hist)]
    finite_obs = min_obs_hist[np.isfinite(min_obs_hist)]

    final_goal_err = None
    if len(spec.groups) == n_init and n_join == 0:
        errs = []
        for i in range(n_init):
            p_end = pos[i]
            phi_end = spec.groups[i].phi_fn(grid.pts, spec.T)
            g_est = grid.pts[np.unravel_index(int(np.argmax(phi_end)), phi_end.shape)]
            errs.append(float(np.linalg.norm(p_end - g_est)))
        final_goal_err = float(np.mean(errs))

    # Herding diagnostic
    herding_stats = None
    if sheep is not None and spec.herding_goal is not None and sheep_hist is not None:
        d0 = float(np.mean(np.linalg.norm(sheep_hist[0] - spec.herding_goal, axis=-1)))
        d1 = float(np.mean(np.linalg.norm(sheep_hist[-1] - spec.herding_goal, axis=-1)))
        in_goal = int(np.sum(np.linalg.norm(sheep_hist[-1] - spec.herding_goal, axis=-1) <= spec.herding_goal_radius))
        herding_stats = {"mean_dist_init": round(d0, 2), "mean_dist_final": round(d1, 2), "captured": f"{in_goal}/{sheep.shape[0]}"}

    # Patrol duty ratios
    patrol_duty = None
    if site_visits is not None and float(np.sum(site_visits)) > 0:
        ratios = site_visits / float(np.sum(site_visits))
        patrol_duty = [round(float(x), 3) for x in ratios]

    # Maze crossing count (x > 2.3)
    maze_crossed = None
    if spec.name == "maze_3d":
        maze_crossed = f"{int(np.sum(pos[active, 0] > 2.3))}/{int(np.sum(active))}"
    elif "narrow_passage" in spec.name:
        maze_crossed = f"{int(np.sum(pos[active, 0] > 0.5))}/{int(np.sum(active))}"

    summary = {
        "scenario": spec.name,
        "dynamics": spec.cbf.dynamics,
        "cbf_form": spec.cbf.cbf_form if is_2nd else "1st_order",
        "n_groups": n_groups,
        "n_steps": n_steps,
        "wall_s": round(wall_s, 2),
        "qp_calls": n_qp_calls,
        "qp_infeas_events": infeas_events,
        "qp_infeas_steps": infeas_steps,
        "first_infeas": first_infeas_info,
        "max_saf_viol": round(max_saf_viol, 4),
        "min_pair_dist_m": round(float(np.min(finite_pair)) if finite_pair.size else float("inf"), 4),
        "d_safe_m": spec.cbf.d_safe,
        "min_obs_clear_m": round(float(np.min(finite_obs)) if finite_obs.size else float("inf"), 4),
        "energy_init": round(float(energy_hist[0]), 5),
        "energy_final": round(float(energy_hist[-1]), 5),
        "energy_min": round(float(np.min(energy_hist)), 5),
        "final_goal_err_m": round(final_goal_err, 3) if final_goal_err is not None else None,
        "crossed": maze_crossed,
        "patrol_duty": patrol_duty,
        "herding": herding_stats,
        "max_speed": round(float(np.max(np.linalg.norm(vel_hist, axis=-1))), 2),
    }

    extra = {}
    if sheep_hist is not None:
        extra["sheep_pos"] = sheep_hist
        extra["herding_goal_radius"] = np.float64(spec.herding_goal_radius)
    if spec.patrol_sites is not None:
        extra["patrol_sites_json"] = json.dumps(spec.patrol_sites)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        name=spec.name,
        title=spec.title,
        subtitle=spec.subtitle,
        bounds=np.asarray(spec.bounds, dtype=np.float64),
        shape=np.asarray(spec.shape, dtype=np.int32),
        obstacles_json=_serialize_obstacles(spec.obstacles),
        act_labels_json=json.dumps(spec.act_labels),
        camera=np.asarray(spec.camera, dtype=np.float64),
        d_safe=np.float64(spec.cbf.d_safe),
        t=ts,
        positions=pos_hist,
        velocities=vel_hist,
        active=act_hist,
        group_ids=gids,
        lam=lam_hist,
        energy=energy_hist,
        min_pair=min_pair_hist,
        min_obs=min_obs_hist,
        target_pos=target_hist,
        snap_indices=np.asarray(snap_indices, dtype=np.int32),
        phi_snaps=np.stack(phi_snaps, axis=0),
        rho_bar_snaps=np.stack(rho_bar_snaps, axis=0),
        psi_snaps=np.stack(psi_snaps, axis=0),
        grad_psi_snaps=np.stack(grad_psi_snaps, axis=0),
        flux_snaps=np.stack(flux_snaps, axis=0),
        free_mask=grid.free,
        summary_json=json.dumps(summary),
        **extra,
    )
    return summary
