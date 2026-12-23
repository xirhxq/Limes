"""Stage 4c: Zero-New-Theory Geometric & Passivity Fixes over Stage 4b.

Adds NO new framework and NO heuristic parameters. Isolates three pure
mathematical / implementation fixes for the three failures exposed by Stage 4b:

  1. `passivity`: Saturate the conservative Poisson force BEFORE subtracting
     damping: `a_nom = sat(f_pois, a_max) + f_gyro - c_damp * v` so strong
     far-field gradients cannot drown out `-c_damp * v` and blow up cruise speed.
  2. `passivity_cube`: Also apply the exact 3D inscribed-cube theorem inside
     the Euclidean acceleration ball `||a||_2 <= a_max`: orthogonal walls and
     obstacles use `a_eff = a_max / sqrt(3)` so up to 3 orthogonal boundary
     braking demands remain jointly feasible inside `||a||_2 <= a_max`.
     (Pairwise stays `2 * a_max` shared symmetrically to isolate the change.)
  3. `passivity_cube_allrho`: Same as (2), plus evaluates the exact analytic
     cross-group exclusion density `n_excl(p_i) = sum_{j!=i} K_sigma(p_i - p_j)`
     directly at `p_i` (fixing Stage 4b's per-group blind spot and voxel smearing
     while keeping `sigma = d_safe / 2` and `n_max = 1 / d_safe^3` untouched).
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
from stage4b_viability import _exact_viability_bound

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage4"
OUT.mkdir(parents=True, exist_ok=True)

_INV_SQRT3 = 1.0 / float(np.sqrt(3.0))


def _analytic_excl_density(pos: np.ndarray, sigma: float) -> np.ndarray:
    """Exact cross-group Gaussian exclusion density at each agent (zero self term, no voxel blur)."""
    diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 3)
    d2 = np.sum(diff * diff, axis=-1)
    norm_c = 1.0 / (((2.0 * np.pi) ** 1.5) * (sigma ** 3))
    K = norm_c * np.exp(-d2 / (2.0 * sigma * sigma))
    np.fill_diagonal(K, 0.0)
    return np.sum(K, axis=1)


def run_stage4c_scenario(
    name: str,
    builder,
    variant: str,
    a_max: float = 4.5,
    T_override: float | None = None,
    shape_override=None,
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
    sigma = 0.5 * d_safe  # physical half-spacing
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    omega0 = float(np.sqrt(a_max / L_dom))
    c_damp = 2.0 * omega0  # exact critical damping
    force_scale = a_max * (L_dom ** 2)  # dimensional Poisson scaling
    n_max = 1.0 / (d_safe ** 3)  # hard-sphere cubic packing density

    use_cube = variant in ("passivity_cube", "passivity_cube_allrho")
    use_allrho = variant == "passivity_cube_allrho"
    a_obs_eff = (a_max * _INV_SQRT3) if use_cube else a_max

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

    for k in range(n_steps + 1):
        t = k * dt
        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                site_visits[si] += float(np.sum(np.linalg.norm(pos - np.array(sc), axis=-1) <= srad * 1.35))
        if t_cross_all is None:
            if name == "narrow_passage" and int(np.sum(pos[:, 0] > 0.5)) == N:
                t_cross_all = round(t, 2)
            elif name == "maze_3d" and int(np.sum(pos[:, 0] > 2.3)) == N:
                t_cross_all = round(t, 2)

        if use_allrho:
            n_excl_all = _analytic_excl_density(pos, sigma)
            mu_all = np.clip(1.0 - n_excl_all / n_max, 0.0, 1.0)
            mu_min = min(mu_min, float(np.min(mu_all)))
            n_excl_max = max(n_excl_max, float(np.max(n_excl_all)))
        else:
            mu_all = np.ones(N, dtype=np.float64)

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
            if use_allrho:
                f_pois = f_pois * mu_all[idx_g, None]

            # Passivity fix: saturate driving force BEFORE subtracting damping `-c_damp * v`
            f_nrm = np.linalg.norm(f_pois, axis=-1, keepdims=True)
            f_sat = np.where(f_nrm > a_max, f_pois * (a_max / np.maximum(f_nrm, 1e-12)), f_pois)

            v_flux = gtask.flux_fn(p_g, t)
            f_gyro = np.zeros_like(p_g)
            if float(np.max(np.abs(v_flux))) > 1e-6:
                vn = np.linalg.norm(v_g, axis=-1, keepdims=True)
                vhat = np.where(vn > 1e-4, v_g / np.maximum(vn, 1e-4), 0.0)
                flux_perp = v_flux - np.sum(v_flux * vhat, axis=-1, keepdims=True) * vhat
                f_gyro = omega0 * flux_perp * np.minimum(vn, 1.0)

            a_nom[idx_g] = f_sat + f_gyro - c_damp * v_g

        obs_sdf = grid.eval_obstacles_sdf(pos)
        acc = np.zeros_like(pos)
        for i in range(N):
            p_i = pos[i]
            v_i = vel[i]
            A_rows: List[np.ndarray] = []
            l_vals: List[float] = []
            tags: List[str] = []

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
                    req = 0.5 * _exact_viability_bound(0.0, max(vc, 0.0), 2.0 * a_max, dt)
                    A_rows.append(n)
                    l_vals.append(req)
                    tags.append(f"p{j}(h={h_gap:.3f},vc={vc:.2f})")
                elif vc > 0.0:
                    req = 0.5 * _exact_viability_bound(h_gap, vc, 2.0 * a_max, dt)
                    if req > -a_max:
                        A_rows.append(n)
                        l_vals.append(req)
                        tags.append(f"p{j}(h={h_gap:.3f},vc={vc:.2f})")

            for oi, (d_arr, g_arr) in enumerate(obs_sdf):
                d_o = float(d_arr[i])
                h_o = d_o - r_safe
                min_obs = min(min_obs, h_o)
                g = g_arr[i]
                vc = float(-np.dot(g, v_i))
                if h_o <= 0.0:
                    req = _exact_viability_bound(0.0, max(vc, 0.0), a_obs_eff, dt)
                    A_rows.append(g)
                    l_vals.append(req)
                    tags.append(f"o{oi}(h={h_o:.3f},vc={vc:.2f})")
                elif vc > 0.0:
                    req = _exact_viability_bound(h_o, vc, a_obs_eff, dt)
                    if req > -a_max:
                        A_rows.append(g)
                        l_vals.append(req)
                        tags.append(f"o{oi}(h={h_o:.3f},vc={vc:.2f})")

            for ax in range(3):
                for sgn, h_w in ((1.0, float(p_i[ax] - (grid.lo[ax] + r_safe))), (-1.0, float((grid.hi[ax] - r_safe) - p_i[ax]))):
                    e = np.zeros(3)
                    e[ax] = sgn
                    vc = -sgn * float(v_i[ax])
                    if h_w <= 0.0:
                        req = _exact_viability_bound(0.0, max(vc, 0.0), a_obs_eff, dt)
                        A_rows.append(e)
                        l_vals.append(req)
                        tags.append(f"w{ax}(h={h_w:.3f},vc={vc:.2f})")
                    elif vc > 0.0:
                        req = _exact_viability_bound(h_w, vc, a_obs_eff, dt)
                        if req > -a_max:
                            A_rows.append(e)
                            l_vals.append(req)
                            tags.append(f"w{ax}(h={h_w:.3f},vc={vc:.2f})")

            a_i, infeas, viol = _solve_exact_ball_qcqp(a_nom[i], A_rows, l_vals, a_max)
            acc[i] = a_i
            if infeas:
                infeas_events += 1
                if first_infeas is None:
                    first_infeas = {
                        "t": round(t, 2),
                        "agent": int(i),
                        "n_cons": len(l_vals),
                        "viol": round(viol, 4),
                        "max_l": round(max(l_vals), 3),
                        "speed": round(float(np.linalg.norm(v_i)), 2),
                        "tags": tags,
                    }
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
    print(
        f"[S4c] {name:18s} | {variant:21s} | infeas={infeas_events:4d}/{row['qp_calls']} "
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
        for var in ("passivity", "passivity_cube", "passivity_cube_allrho"):
            rows.append(run_stage4c_scenario(name, fn, var, a_max=a_max, T_override=T, shape_override=sh))
    (OUT / "stage4c_clean_physics_summary.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 4c COMPLETE] Saved", OUT / "stage4c_clean_physics_summary.json")


if __name__ == "__main__":
    main()
