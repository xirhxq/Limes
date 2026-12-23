"""Stage 4b: Zero-Heuristic Pure Poisson-Newton + Exact 1-Step Stopping-Viability Law.

Replaces Stage 4a's overly conservative always-on `v_c^2 / (4 h)` (which froze every drone
at `v_max = a_max * dt` via global gridlock) with the exact zero-parameter 1-step
discrete-time stopping-viability inequality for constant-acc step `dt`:

  Obs/wall (max brake a_max):
      h + (-v_c dt + 0.5 a_n dt^2) >= (v_c - a_n dt)^2 / (2 a_max)
  <=> a_n >= (v_c + 0.5 a_max dt - sqrt(2 a_max h - a_max v_c dt + 0.25 (a_max dt)^2)) / dt

  Pairwise (shared max brake 2 a_max, symmetric half per agent):
      a_i,n >= 0.5 * (v_c + a_max dt - sqrt(4 a_max h - 2 a_max v_c dt + (a_max dt)^2)) / dt

Zero alpha, zero 1/v_c singularity, zero 0.55/0.85, zero kappa/D, zero sigma, zero k_f/k_v/u_max,
zero tanh/clip, zero 42-face polytope.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.tasks import (
    make_antipodal_swap,
    make_grand_choreography,
    make_maze_3d,
    make_narrow_passage,
    make_persistent_patrol,
)
from stage4_zero_heuristic import _solve_exact_ball_qcqp, _solve_pure_neumann_poisson

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage4"
OUT.mkdir(parents=True, exist_ok=True)


def _exact_viability_bound(h: float, vc: float, a_eff: float, dt: float) -> float:
    """Minimum normal acceleration along outward unit normal to stay inside B_stop(t+dt) >= 0."""
    disc = 2.0 * a_eff * h - a_eff * vc * dt + 0.25 * (a_eff * dt) ** 2
    if disc < 0.0:
        return a_eff
    return (vc + 0.5 * a_eff * dt - float(np.sqrt(disc))) / dt


def run_viability_scenario(
    name: str,
    builder,
    use_pressure: bool,
    a_max: float = 4.5,
    T_override: float | None = None,
    shape_override=None,
    save_npz: bool = False,
) -> Dict:
    t0 = time.perf_counter()
    spec = builder()
    if shape_override is not None:
        spec.shape = shape_override
    T = T_override if T_override is not None else spec.T
    dt = 0.04
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    n_steps = int(round(T / dt))
    d_safe = spec.cbf.d_safe
    r_safe = spec.cbf.r_safe
    sigma = 0.5 * d_safe  # ZERO-PARAM: physical half-spacing
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    omega0 = float(np.sqrt(a_max / L_dom))
    c_damp = 2.0 * omega0  # ZERO-PARAM: exact critical damping
    force_scale = a_max * (L_dom ** 2)  # ZERO-PARAM: dimensional scaling
    n_max = 1.0 / (d_safe ** 3)  # ZERO-PARAM: hard-sphere cubic packing limit
    k_self_0 = 1.0 / (((2.0 * np.pi) ** 1.5) * (sigma ** 3))

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    N = pos.shape[0]
    gids = np.asarray(spec.init_group_ids, dtype=np.int32)
    n_groups = len(spec.groups)
    mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_prev = [None] * n_groups

    infeas_events = 0
    max_viol = 0.0
    max_viol_feas = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    max_speed = 0.0
    mu_min = 1.0
    n_excl_max = 0.0
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    site_visits = np.zeros(len(spec.patrol_sites)) if spec.patrol_sites else None
    t_cross_all = None
    first_infeas = None
    pos_hist = [] if save_npz else None

    for k in range(n_steps + 1):
        t = k * dt
        if save_npz:
            pos_hist.append(pos.copy())
        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                site_visits[si] += float(np.sum(np.linalg.norm(pos - np.array(sc), axis=-1) <= srad * 1.35))
        if t_cross_all is None:
            if name == "narrow_passage" and int(np.sum(pos[:, 0] > 0.5)) == N:
                t_cross_all = round(t, 2)
            elif name == "maze_3d" and int(np.sum(pos[:, 0] > 2.3)) == N:
                t_cross_all = round(t, 2)

        a_nom = np.zeros_like(pos)
        E_tot = 0.0
        for g_id, gtask in enumerate(spec.groups):
            idx_g = np.flatnonzero(gids == g_id)
            p_g = pos[idx_g]
            v_g = vel[idx_g]
            phi_tilde = grid.normalize(gtask.phi_fn(grid.pts, t))
            rho = grid.deposit_agents(p_g, sigma=sigma)
            rb = mems[g_id].update(rho, float(gtask.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi_tilde - rb, x0=psi_prev[g_id])
            psi_prev[g_id] = psi
            grad_psi = grid.gradient_grid(psi)
            E_tot += compute_ergodic_energy(grid, phi_tilde, rb, psi)

            g_samp = grid.sample_vector_field(grad_psi, p_g)
            f_pois = force_scale * g_samp

            if use_pressure:
                rho_samp = grid.sample_vector_field(np.repeat(rho[..., None], 3, axis=-1), p_g)[:, 0]
                n_excl = np.maximum(0.0, p_g.shape[0] * rho_samp - k_self_0)
                mu = np.clip(1.0 - n_excl / n_max, 0.0, 1.0)
                mu_min = min(mu_min, float(np.min(mu)))
                n_excl_max = max(n_excl_max, float(np.max(n_excl)))
                f_pois = f_pois * mu[:, None]

            v_flux = gtask.flux_fn(p_g, t)
            f_gyro = np.zeros_like(p_g)
            if float(np.max(np.abs(v_flux))) > 1e-6:
                vn = np.linalg.norm(v_g, axis=-1, keepdims=True)
                vhat = np.where(vn > 1e-4, v_g / np.maximum(vn, 1e-4), 0.0)
                flux_perp = v_flux - np.sum(v_flux * vhat, axis=-1, keepdims=True) * vhat
                f_gyro = omega0 * flux_perp * np.minimum(vn, 1.0)

            a_nom[idx_g] = f_pois + f_gyro - c_damp * v_g

        obs_sdf = grid.eval_obstacles_sdf(pos)
        acc = np.zeros_like(pos)
        for i in range(N):
            p_i = pos[i]
            v_i = vel[i]
            A_rows: List[np.ndarray] = []
            l_vals: List[float] = []

            # Pairwise: shared max braking 2 * a_max, symmetric half per agent
            for j in range(N):
                if j == i:
                    continue
                r = p_i - pos[j]
                d = float(np.linalg.norm(r))
                min_pair = min(min_pair, d)
                n = r / max(d, 1e-8)
                vc = float(-np.dot(n, v_i - vel[j]))
                h_gap = d - d_safe
                if h_gap <= 0.0:
                    req = _exact_viability_bound(0.0, max(vc, 0.0), 2.0 * a_max, dt)
                    A_rows.append(n)
                    l_vals.append(0.5 * req)
                elif vc > 0.0:
                    req = 0.5 * _exact_viability_bound(h_gap, vc, 2.0 * a_max, dt)
                    if req > -a_max:
                        A_rows.append(n)
                        l_vals.append(req)

            for d_arr, g_arr in obs_sdf:
                d_o = float(d_arr[i])
                h_o = d_o - r_safe
                min_obs = min(min_obs, h_o)
                g = g_arr[i]
                vc = float(-np.dot(g, v_i))
                if h_o <= 0.0:
                    req = _exact_viability_bound(0.0, max(vc, 0.0), a_max, dt)
                    A_rows.append(g)
                    l_vals.append(req)
                elif vc > 0.0:
                    req = _exact_viability_bound(h_o, vc, a_max, dt)
                    if req > -a_max:
                        A_rows.append(g)
                        l_vals.append(req)

            for ax in range(3):
                for sgn, h_w in ((1.0, float(p_i[ax] - (grid.lo[ax] + r_safe))), (-1.0, float((grid.hi[ax] - r_safe) - p_i[ax]))):
                    e = np.zeros(3)
                    e[ax] = sgn
                    vc = -sgn * float(v_i[ax])
                    if h_w <= 0.0:
                        req = _exact_viability_bound(0.0, max(vc, 0.0), a_max, dt)
                        A_rows.append(e)
                        l_vals.append(req)
                    elif vc > 0.0:
                        req = _exact_viability_bound(h_w, vc, a_max, dt)
                        if req > -a_max:
                            A_rows.append(e)
                            l_vals.append(req)

            a_i, infeas, viol = _solve_exact_ball_qcqp(a_nom[i], A_rows, l_vals, a_max)
            acc[i] = a_i
            if infeas:
                infeas_events += 1
                if first_infeas is None:
                    first_infeas = {"t": round(t, 2), "agent": int(i), "n_cons": len(l_vals), "viol": round(viol, 4), "max_l": round(max(l_vals), 3)}
                max_viol = max(max_viol, viol)
            else:
                max_viol_feas = max(max_viol_feas, viol)
                max_viol = max(max_viol, viol)

        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg
        E_min = min(E_min, E_avg)
        max_speed = max(max_speed, float(np.max(np.linalg.norm(vel, axis=-1))))

        if k < n_steps:
            v_next = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = v_next

    crossed = None
    if name == "narrow_passage":
        crossed = f"{int(np.sum(pos[:, 0] > 0.5))}/{N}"
    elif name == "maze_3d":
        crossed = f"{int(np.sum(pos[:, 0] > 2.3))}/{N}"

    goal_err = None
    if n_groups == N:
        errs = []
        for i in range(N):
            pe = spec.groups[i].phi_fn(grid.pts, T)
            ge = grid.pts[np.unravel_index(int(np.argmax(pe)), pe.shape)]
            errs.append(float(np.linalg.norm(pos[i] - ge)))
        goal_err = round(float(np.mean(errs)), 3)

    duty = None
    if site_visits is not None and np.sum(site_visits) > 0:
        duty = [round(float(x), 3) for x in (site_visits / np.sum(site_visits))]

    variant = "pressure" if use_pressure else "bare"
    row = {
        "scenario": name,
        "variant": variant,
        "d_safe": d_safe,
        "a_max": a_max,
        "infeas": infeas_events,
        "qp_calls": (n_steps + 1) * N,
        "first_infeas": first_infeas,
        "max_viol": round(max_viol, 4),
        "max_viol_feas": round(max_viol_feas, 6),
        "d_min": round(min_pair, 3),
        "obs_min": round(min_obs, 3),
        "max_speed": round(max_speed, 2),
        "mu_min": round(mu_min, 3),
        "n_excl_max": round(n_excl_max, 3),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "goal_err": goal_err,
        "duty": duty,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    if save_npz:
        np.savez_compressed(OUT / f"{name}_{variant}.npz", pos=np.asarray(pos_hist, dtype=np.float32))
    print(
        f"[S4b] {name:18s} | {variant:8s} | infeas={infeas_events:4d}/{row['qp_calls']} "
        f"| viol={row['max_viol']:.3f} (f={row['max_viol_feas']:.5f}) "
        f"| d_min={row['d_min']:.2f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} "
        f"| v={row['max_speed']:.2f} | mu={row['mu_min']:.2f} "
        f"| E={row['E_init']:.4f}->{row['E_final']:.5f} (min={row['E_min']:.5f}) "
        f"| cross={crossed} (t={t_cross_all}) | gerr={goal_err} | duty={duty}",
        flush=True,
    )
    return row


def main():
    tasks = [
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (24, 24, 12)),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (24, 24, 12)),
        ("persistent_patrol", make_persistent_patrol, 4.5, 36.0, (24, 24, 12)),
        ("grand_choreography", make_grand_choreography, 5.0, 28.0, (24, 24, 12)),
        ("antipodal_swap", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10)),
    ]
    rows = []
    for name, fn, a_max, T, sh in tasks:
        for use_p in (False, True):
            rows.append(run_viability_scenario(name, fn, use_p, a_max=a_max, T_override=T, shape_override=sh))
    (OUT / "stage4b_viability_summary.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 4b COMPLETE] Saved", OUT / "stage4b_viability_summary.json")


if __name__ == "__main__":
    main()
