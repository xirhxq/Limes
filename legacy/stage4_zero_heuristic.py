"""Stage 4: Zero-Heuristic Stripping Experiment ("零补丁剥皮实验").

Eliminates ~16 heuristic knobs from Stage 3:
  - NO kappa, NO D        -> pure Neumann Poisson: -Delta psi = phi_tilde - rho_bar, int psi = 0
  - NO sigma               -> physical footprint: sigma = d_safe / 2
  - NO k_f, k_v, u_max     -> dimensional force: a_max * L_dom^2 * grad(psi) - 2*omega_0 * v
  - NO tanh, NO clip       -> velocity settles naturally via critical damping (omega_0 = sqrt(a_max / L_dom))
  - NO 42-face / 0.94      -> exact Euclidean ball constraint ||a_i||_2 <= a_max (SLSQP QCQP)
  - NO brk_alpha, NO 1/v_c -> exact kinematic stopping law: n^T a >= v_c^2 / (2 h_gap)  [obs]
                                                            n^T a >= v_c^2 / (4 h_gap)  [pair]
  - NO crowd/wall magic #s -> Variant B uses ONLY physical hard-sphere packing n_max = 1 / d_safe^3

Task inputs remain strictly (Omega_free, d_safe, r_safe, a_max, phi_tilde, lambda, optional zero-work B).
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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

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

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage4"
OUT.mkdir(parents=True, exist_ok=True)


def _solve_pure_neumann_poisson(
    grid: Grid3D,
    rhs_density: np.ndarray,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Solve pure -Delta psi = rhs with d_n psi = 0 and mean(psi) = 0 (ZERO kappa, ZERO D)."""
    b = rhs_density[grid.free].copy()
    b -= float(np.mean(b))  # enforce exact compatibility 1^T b = 0
    L = grid._L  # discrete (-Delta), symmetric PSD

    # Tiny Jacobi preconditioner for the zero-free diagonal
    inv_diag = 1.0 / np.maximum(L.diagonal(), 1e-12)
    M = spla.LinearOperator(L.shape, matvec=lambda v: inv_diag * (v - np.mean(v)))
    # Shift by microscopic gauge pin 1e-8 only for numerical conditioning of CG (cancels in grad)
    A = L + 1e-8 * sp.eye(grid.n_free, format="csr")
    init = (x0[grid.free] - float(np.mean(x0[grid.free]))) if x0 is not None else None
    x, _ = spla.cg(A, b, x0=init, rtol=1e-4, atol=1e-9, maxiter=250, M=M)
    x -= float(np.mean(x))
    psi = np.zeros(grid.free.shape, dtype=np.float64)
    psi[grid.free] = x
    return psi


def _solve_exact_ball_qcqp(
    a_nom: np.ndarray,
    A_rows: List[np.ndarray],
    l_vals: List[float],
    a_max: float,
) -> tuple[np.ndarray, bool, float]:
    """Exact 3D projection: min 0.5||a - a_nom||^2 s.t. A a >= l, ||a||_2 <= a_max."""
    if A_rows:
        A_raw = np.vstack(A_rows)
        l_raw = np.asarray(l_vals, dtype=np.float64)
        norms = np.linalg.norm(A_raw, axis=-1)
        keep = norms > 1e-12
        A = A_raw[keep] / norms[keep, None]
        l = l_raw[keep] / norms[keep]
    else:
        A = np.zeros((0, 3), dtype=np.float64)
        l = np.zeros(0, dtype=np.float64)

    # Fast path 1: unconstrained inside ball & feasible
    nrm_nom = float(np.linalg.norm(a_nom))
    a_clip = a_nom if nrm_nom <= a_max else a_nom * (a_max / nrm_nom)
    if A.shape[0] == 0 or float(np.min(A @ a_clip - l)) >= -1e-7:
        return a_clip, False, 0.0

    # Exact primal QCQP via SLSQP with analytic Jacobians
    cons = [
        {"type": "ineq", "fun": lambda a: a_max * a_max - float(np.dot(a, a)), "jac": lambda a: -2.0 * a},
        {"type": "ineq", "fun": lambda a: A @ a - l, "jac": lambda a: A},
    ]
    res = minimize(
        lambda a: 0.5 * float(np.dot(a - a_nom, a - a_nom)),
        x0=np.zeros(3, dtype=np.float64),
        jac=lambda a: a - a_nom,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-11, "maxiter": 180},
    )
    if np.all(np.isfinite(res.x)) and float(np.linalg.norm(res.x)) <= a_max + 1e-4:
        viol = float(np.max(l - A @ res.x))
        if viol <= 1e-3:
            a_star = res.x
            if np.linalg.norm(a_star) > a_max:
                a_star = a_star * (a_max / np.linalg.norm(a_star))
            return a_star, False, max(0.0, float(np.max(l - A @ a_star)))

    # Truly infeasible: diagnostic least-violation direction strictly inside ||a|| <= a_max
    def _vobj(x):
        return 0.5 * float(np.dot(x[:3] - a_nom, x[:3] - a_nom)) + 1e4 * x[3] * x[3] + 1e3 * x[3]

    vcons = [
        {"type": "ineq", "fun": lambda x: a_max * a_max - float(np.dot(x[:3], x[:3])), "jac": lambda x: np.array([-2*x[0], -2*x[1], -2*x[2], 0.0])},
        {"type": "ineq", "fun": lambda x: A @ x[:3] + x[3] - l, "jac": lambda x: np.hstack([A, np.ones((A.shape[0], 1))])},
        {"type": "ineq", "fun": lambda x: x[3]},
    ]
    r2 = minimize(_vobj, x0=np.array([0.0, 0.0, 0.0, 1.0]), method="SLSQP", constraints=vcons, options={"maxiter": 120})
    a_fb = r2.x[:3] if np.all(np.isfinite(r2.x[:3])) else np.zeros(3)
    if np.linalg.norm(a_fb) > a_max:
        a_fb = a_fb * (a_max / np.linalg.norm(a_fb))
    viol = max(0.0, float(np.max(l - A @ a_fb)))
    return a_fb, True, viol


def run_pure_scenario(name: str, builder, use_pressure: bool, a_max: float = 4.5, T_override: float | None = None, shape_override=None) -> Dict:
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
    min_pair = float("inf")
    min_obs = float("inf")
    max_speed = 0.0
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    site_visits = np.zeros(len(spec.patrol_sites)) if spec.patrol_sites else None

    for k in range(n_steps + 1):
        t = k * dt
        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                site_visits[si] += float(np.sum(np.linalg.norm(pos - np.array(sc), axis=-1) <= srad * 1.35))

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

            # Variant B: single physical packing mobility mu = max(0, 1 - n_excl / n_max)
            if use_pressure:
                rho_samp = grid.sample_vector_field(np.repeat(rho[..., None], 3, axis=-1), p_g)[:, 0]
                n_excl = np.maximum(0.0, p_g.shape[0] * rho_samp - k_self_0)
                mu = np.clip(1.0 - n_excl / n_max, 0.0, 1.0)
                f_pois = f_pois * mu[:, None]

            # Pure zero-work gyroscopic force B(p) x v (if task specifies circulation flux!)
            v_flux = gtask.flux_fn(p_g, t)
            # Construct B along cross-axis of target flow direction for smooth zero-work swirl
            f_gyro = np.zeros_like(p_g)
            if float(np.max(np.abs(v_flux))) > 1e-6:
                # Minimal zero-work curl projection orthogonal to v: preserves kinetic energy strictly!
                # Add gentle torque proportional to v_flux_perp = v_flux - (v_flux·v̂)v̂ (zero power!)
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

            # Exact kinematic stopping law: ZERO alpha, ZERO 1/v_c, ZERO 0.55/0.85!
            for j in range(N):
                if j == i:
                    continue
                r = p_i - pos[j]
                d = float(np.linalg.norm(r))
                min_pair = min(min_pair, d)
                n = r / max(d, 1e-8)
                vc = float(-np.dot(n, v_i - vel[j]))
                h_gap = d - d_safe
                if vc > 0.0:
                    if h_gap > 1e-4:
                        A_rows.append(n)
                        l_vals.append((vc * vc) / (4.0 * h_gap))
                    else:
                        A_rows.append(n)
                        l_vals.append(a_max)
                elif h_gap <= 0.0:
                    A_rows.append(n)
                    l_vals.append(0.0)

            for d_arr, g_arr in obs_sdf:
                d_o = float(d_arr[i])
                h_o = d_o - r_safe
                min_obs = min(min_obs, h_o)
                g = g_arr[i]
                vc = float(-np.dot(g, v_i))
                if vc > 0.0:
                    if h_o > 1e-4:
                        A_rows.append(g)
                        l_vals.append((vc * vc) / (2.0 * h_o))
                    else:
                        A_rows.append(g)
                        l_vals.append(a_max)
                elif h_o <= 0.0:
                    A_rows.append(g)
                    l_vals.append(0.0)

            for ax in range(3):
                for sgn, h_w in ((1.0, float(p_i[ax] - (grid.lo[ax] + r_safe))), (-1.0, float((grid.hi[ax] - r_safe) - p_i[ax]))):
                    e = np.zeros(3)
                    e[ax] = sgn
                    vc = -sgn * float(v_i[ax])
                    if vc > 0.0:
                        if h_w > 1e-4:
                            A_rows.append(e)
                            l_vals.append((vc * vc) / (2.0 * h_w))
                        else:
                            A_rows.append(e)
                            l_vals.append(a_max)
                    elif h_w <= 0.0:
                        A_rows.append(e)
                        l_vals.append(0.0)

            a_i, infeas, viol = _solve_exact_ball_qcqp(a_nom[i], A_rows, l_vals, a_max)
            acc[i] = a_i
            if infeas:
                infeas_events += 1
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
        "max_viol": round(max_viol, 4),
        "d_min": round(min_pair, 3),
        "obs_min": round(min_obs, 3),
        "max_speed": round(max_speed, 2),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "crossed": crossed,
        "goal_err": goal_err,
        "duty": duty,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S4] {name:18s} | {variant:8s} | infeas={infeas_events:4d}/{row['qp_calls']} | d_min={row['d_min']:.2f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | v_max={row['max_speed']:.2f} | E={row['E_init']:.4f}->{row['E_final']:.5f} | cross={crossed} | gerr={goal_err} | duty={duty}", flush=True)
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
            rows.append(run_pure_scenario(name, fn, use_p, a_max=a_max, T_override=T, shape_override=sh))
    (OUT / "stage4_summary.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 4 COMPLETE] Saved", OUT / "stage4_summary.json")


if __name__ == "__main__":
    main()
