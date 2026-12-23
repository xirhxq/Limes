"""Pure 3D CBF-QP safety filters (1st-order velocity & 2nd-order bounded-acceleration).

No gamma* margin feedback, no Backup-CBF rollout, no MIQP.
All infeasible 2nd-order steps are counted and logged honestly (never silently hidden).

Supported modes:
  - dynamics="first_order":  p_dot = u, ||u|| <= u_max
  - dynamics="second_order": p_dot = v, v_dot = a, ||a|| <= a_max
      * cbf_form="hocbf":   relative-degree-2 exponential HOCBF (lambda1, lambda2)
      * cbf_form="braking": closed-form physical braking-distance barrier h - v_c^2 / (2 a_brk)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

from .field import Grid3D

try:
    import osqp
    import scipy.sparse as sp
    _HAS_OSQP = True
    _P_ID = sp.eye(3, format="csc")
except Exception:
    osqp = None
    sp = None
    _HAS_OSQP = False
    _P_ID = None


def _unit_sphere_polyhedron_normals(n_pts: int = 42) -> np.ndarray:
    """Fibonacci-sphere unit normals for tight outer polytope approximation of ||u|| <= r."""
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1)


_BALL_NORMALS = _unit_sphere_polyhedron_normals(42)
# Inscribed radius ratio so polytope sits strictly inside the Euclidean ball ||u|| <= r
_POLY_INSC = 0.94


@dataclass
class CBFConfig:
    d_safe: float = 0.62
    r_safe: float = 0.28
    u_max: float = 2.6
    alpha_coll: float = 2.2
    alpha_obs: float = 2.6
    alpha_wall: float = 2.8
    interact_radius: float = 3.2
    obs_margin_filter: float = 2.8
    # 2nd-order bounded-acceleration parameters
    dynamics: str = "first_order"  # "first_order" or "second_order"
    cbf_form: str = "hocbf"        # "hocbf" or "braking"
    a_max: float = 4.5
    k_v: float = 2.6               # nominal velocity tracking gain a_nom = k_v * (v_des - v)
    hocbf_lam1: float = 1.8
    hocbf_lam2: float = 1.8
    brk_alpha: float = 1.8
    brk_pair_frac: float = 0.60    # combined pairwise braking budget = frac * 2 * a_max -> each <= frac * a_max
    brk_obs_frac: float = 0.85     # wall/obstacle braking budget = frac * a_max
    vel_damp_wall: float = 1.2     # unused unless needed
    # Optional fluid congestion throttling (zero gamma*, zero Backup-CBF)
    congestion_gain: float = 0.0   # >0 slows trailing agents based on forward crowding
    congestion_radius: float = 1.45
    congestion_wall_radius: float = 0.90


def _solve_3d_projection_qp(
    u_nom: np.ndarray,
    A_rows: List[np.ndarray],
    l_vals: List[float],
    u_vals: List[float],
    bound_norm: float,
    hard_row_count: int,
) -> Tuple[np.ndarray, bool, int, float]:
    """Solve min 0.5||u - u_nom||^2 s.t. A u in [l, u].

    Returns (u_star, is_infeasible, status_val, max_safety_viol).
    When strictly infeasible (possible in 2nd-order bounded-acc), logs infeasible=True
    and computes a bounded least-violation direction strictly for diagnostic continuation.
    """
    A_ge_list = []
    l_ge_list = []
    is_safety = []
    for idx, (row, lo, hi) in enumerate(zip(A_rows, l_vals, u_vals)):
        nrm = float(np.linalg.norm(row))
        if nrm < 1e-12:
            continue
        rn = row / nrm
        saf = idx < hard_row_count
        if np.isfinite(lo):
            A_ge_list.append(rn)
            l_ge_list.append(lo / nrm)
            is_safety.append(saf)
        if np.isfinite(hi):
            A_ge_list.append(-rn)
            l_ge_list.append(-hi / nrm)
            is_safety.append(saf)

    A_ge = np.vstack(A_ge_list)
    l_ge = np.asarray(l_ge_list, dtype=np.float64)
    saf_mask = np.asarray(is_safety, dtype=bool)
    u_nom = np.asarray(u_nom, dtype=np.float64)

    # Fast path: unconstrained optimum is strictly feasible
    if float(np.min(A_ge @ u_nom - l_ge)) >= -1e-9:
        return u_nom.copy(), False, 1, 0.0

    infeasible = False
    status_val = 1
    u_star = None

    if _HAS_OSQP:
        solver = osqp.OSQP()
        solver.setup(
            P=_P_ID,
            q=-u_nom,
            A=sp.csc_matrix(A_ge),
            l=l_ge,
            u=np.full(l_ge.shape, np.inf, dtype=np.float64),
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=2000,
            polish=True,
            verbose=False,
        )
        res = solver.solve()
        status_val = int(res.info.status_val)
        if status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
            u_star = np.asarray(res.x, dtype=np.float64)
    else:
        m = A_ge.shape[0]

        def _dual_obj_grad(nu: np.ndarray):
            u = u_nom + A_ge.T @ nu
            val = 0.5 * float(np.dot(u, u)) - float(np.dot(l_ge, nu))
            grad = A_ge @ u - l_ge
            return val, grad

        res = minimize(
            _dual_obj_grad,
            x0=np.zeros(m, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * m,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 400},
        )
        u_cand = u_nom + A_ge.T @ res.x
        if np.all(np.isfinite(u_cand)) and float(np.max(l_ge - A_ge @ u_cand)) <= 1e-4:
            u_star = u_cand
            status_val = 1
        else:
            # Verify via primal SLSQP before declaring infeasible
            res2 = minimize(
                lambda u: 0.5 * float(np.dot(u - u_nom, u - u_nom)),
                x0=np.zeros(3, dtype=np.float64),
                jac=lambda u: u - u_nom,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda u: A_ge @ u - l_ge, "jac": lambda u: A_ge},
                options={"ftol": 1e-11, "maxiter": 200},
            )
            if res2.success and np.all(np.isfinite(res2.x)) and float(np.max(l_ge - A_ge @ res2.x)) <= 1e-4:
                u_star = np.asarray(res2.x, dtype=np.float64)
                status_val = 1

    if u_star is None:
        # Truly infeasible hard QP! Compute diagnostic least-violation control within actuator bound.
        infeasible = True
        status_val = -1
        A_s = A_ge[saf_mask]
        l_s = l_ge[saf_mask]
        A_b = A_ge[~saf_mask]
        l_b = l_ge[~saf_mask]

        def _viol_obj(x):
            u = x[:3]
            s = x[3]
            return 0.5 * float(np.dot(u - u_nom, u - u_nom)) + 1e4 * s * s + 1e3 * s

        cons = []
        if A_s.shape[0] > 0:
            cons.append({
                "type": "ineq",
                "fun": lambda x: A_s @ x[:3] + x[3] - l_s,
                "jac": lambda x: np.hstack([A_s, np.ones((A_s.shape[0], 1))]),
            })
        if A_b.shape[0] > 0:
            cons.append({
                "type": "ineq",
                "fun": lambda x: A_b @ x[:3] - l_b,
                "jac": lambda x: np.hstack([A_b, np.zeros((A_b.shape[0], 1))]),
            })
        cons.append({"type": "ineq", "fun": lambda x: x[3]})
        res_r = minimize(_viol_obj, x0=np.array([0.0, 0.0, 0.0, 1.0]), method="SLSQP", constraints=cons, options={"maxiter": 120})
        if np.all(np.isfinite(res_r.x[:3])):
            u_star = np.asarray(res_r.x[:3], dtype=np.float64)
        else:
            u_star = np.zeros(3, dtype=np.float64)

    nrm_u = float(np.linalg.norm(u_star))
    if nrm_u > bound_norm * (1.0 + 1e-3):
        u_star = u_star * (bound_norm / nrm_u)

    max_saf_viol = float(np.max(l_ge[saf_mask] - A_ge[saf_mask] @ u_star)) if np.any(saf_mask) else 0.0
    return u_star, infeasible, status_val, max(0.0, max_saf_viol)


def solve_single_agent_cbf_qp(
    idx: int,
    positions: np.ndarray,
    u_nom: np.ndarray,
    grid: Grid3D,
    cfg: CBFConfig,
    obs_sdf_grads: List[Tuple[np.ndarray, np.ndarray]],
    velocities: np.ndarray | None = None,
) -> Tuple[np.ndarray, dict]:
    """Solve the 3-variable local CBF-QP for agent `idx` (1st- or 2nd-order)."""
    p_i = positions[idx]
    A_rows: List[np.ndarray] = []
    l_vals: List[float] = []
    u_vals: List[float] = []

    n_coll_active = 0
    n_obs_active = 0
    min_pair_dist = float("inf")
    min_obs_clear = float("inf")

    if cfg.dynamics == "first_order":
        diffs = p_i - positions
        dists2 = np.sum(diffs * diffs, axis=-1)
        for j in range(positions.shape[0]):
            if j == idx:
                continue
            d2 = float(dists2[j])
            d = float(np.sqrt(d2))
            if d < min_pair_dist:
                min_pair_dist = d
            if d < cfg.interact_radius:
                h = d2 - cfg.d_safe * cfg.d_safe
                A_rows.append(2.0 * diffs[j])
                l_vals.append(-0.5 * cfg.alpha_coll * h)
                u_vals.append(np.inf)
                n_coll_active += 1

        for dist_arr, grad_arr in obs_sdf_grads:
            d_obs = float(dist_arr[idx])
            h_obs = d_obs - cfg.r_safe
            if h_obs < min_obs_clear:
                min_obs_clear = h_obs
            if d_obs < cfg.obs_margin_filter:
                A_rows.append(grad_arr[idx])
                l_vals.append(-cfg.alpha_obs * h_obs)
                u_vals.append(np.inf)
                n_obs_active += 1

        for axis in range(3):
            h_lo = float(p_i[axis] - (grid.lo[axis] + cfg.r_safe))
            e_lo = np.zeros(3)
            e_lo[axis] = 1.0
            A_rows.append(e_lo)
            l_vals.append(-cfg.alpha_wall * h_lo)
            u_vals.append(np.inf)

            h_hi = float((grid.hi[axis] - cfg.r_safe) - p_i[axis])
            e_hi = np.zeros(3)
            e_hi[axis] = -1.0
            A_rows.append(e_hi)
            l_vals.append(-cfg.alpha_wall * h_hi)
            u_vals.append(np.inf)

        hard_count = len(A_rows)
        bound_norm = cfg.u_max
        for nvec in _BALL_NORMALS:
            A_rows.append(nvec)
            l_vals.append(-np.inf)
            u_vals.append(bound_norm * _POLY_INSC)

        ctrl_nom = u_nom

    elif cfg.dynamics == "second_order":
        assert velocities is not None, "velocities required for second_order CBF"
        v_i = velocities[idx]
        ctrl_nom = cfg.k_v * (u_nom - v_i)
        l1, l2 = cfg.hocbf_lam1, cfg.hocbf_lam2
        k_sum = l1 + l2
        k_prod = l1 * l2
        a_pair_share = cfg.brk_pair_frac * cfg.a_max  # each agent's share; combined pair decel = 2 * a_pair_share
        a_pair_tot = 2.0 * a_pair_share
        a_obs_brk = cfg.brk_obs_frac * cfg.a_max
        ab = cfg.brk_alpha

        # 1. Pairwise collision avoidance
        diffs = p_i - positions
        dists2 = np.sum(diffs * diffs, axis=-1)
        for j in range(positions.shape[0]):
            if j == idx:
                continue
            r = diffs[j]
            d2 = float(dists2[j])
            d = float(np.sqrt(d2))
            if d < min_pair_dist:
                min_pair_dist = d
            if d < cfg.interact_radius:
                w = v_i - velocities[j]
                if cfg.cbf_form == "hocbf":
                    h = d2 - cfg.d_safe * cfg.d_safe
                    hdot = 2.0 * float(np.dot(r, w))
                    w2 = float(np.dot(w, w))
                    # 2 r^T a_i >= -w^2 - 0.5*(l1+l2)*hdot - 0.5*l1*l2*h
                    A_rows.append(2.0 * r)
                    l_vals.append(-w2 - 0.5 * k_sum * hdot - 0.5 * k_prod * h)
                    u_vals.append(np.inf)
                else:
                    # Analytic braking-distance CBF (zero rollout, zero Backup-CBF)
                    n = r / max(d, 1e-8)
                    vc = float(-np.dot(n, w))
                    if vc > 1e-4:
                        h_gap = d - cfg.d_safe
                        h_brk = h_gap - (vc * vc) / (2.0 * a_pair_tot)
                        rhs = a_pair_share - 0.5 * ab * a_pair_tot * h_brk / vc
                        A_rows.append(n)
                        l_vals.append(rhs)
                        u_vals.append(np.inf)
                    elif d - cfg.d_safe < 0.0:
                        # Already inside safety margin while separating -> keep separating
                        A_rows.append(n)
                        l_vals.append(0.0)
                        u_vals.append(np.inf)
                n_coll_active += 1

        # 2. Static SDF obstacles (convex outside => v^T H v >= 0 dropped conservatively)
        for dist_arr, grad_arr in obs_sdf_grads:
            d_obs = float(dist_arr[idx])
            h_obs = d_obs - cfg.r_safe
            if h_obs < min_obs_clear:
                min_obs_clear = h_obs
            if d_obs < cfg.obs_margin_filter:
                g = grad_arr[idx]
                gv = float(np.dot(g, v_i))
                if cfg.cbf_form == "hocbf":
                    A_rows.append(g)
                    l_vals.append(-k_sum * gv - k_prod * h_obs)
                    u_vals.append(np.inf)
                else:
                    vc = -gv
                    if vc > 1e-4:
                        h_brk = h_obs - (vc * vc) / (2.0 * a_obs_brk)
                        rhs = a_obs_brk - ab * a_obs_brk * h_brk / vc
                        A_rows.append(g)
                        l_vals.append(rhs)
                        u_vals.append(np.inf)
                    elif h_obs < 0.0:
                        A_rows.append(g)
                        l_vals.append(0.0)
                        u_vals.append(np.inf)
                n_obs_active += 1

        # 3. Workspace box walls
        for axis in range(3):
            for sgn, h_w in (
                (1.0, float(p_i[axis] - (grid.lo[axis] + cfg.r_safe))),
                (-1.0, float((grid.hi[axis] - cfg.r_safe) - p_i[axis])),
            ):
                e = np.zeros(3)
                e[axis] = sgn
                gv = sgn * float(v_i[axis])
                if cfg.cbf_form == "hocbf":
                    A_rows.append(e)
                    l_vals.append(-k_sum * gv - k_prod * h_w)
                    u_vals.append(np.inf)
                else:
                    vc = -gv
                    if vc > 1e-4:
                        h_brk = h_w - (vc * vc) / (2.0 * a_obs_brk)
                        rhs = a_obs_brk - ab * a_obs_brk * h_brk / vc
                        A_rows.append(e)
                        l_vals.append(rhs)
                        u_vals.append(np.inf)
                    elif h_w < 0.0:
                        A_rows.append(e)
                        l_vals.append(0.0)
                        u_vals.append(np.inf)

        hard_count = len(A_rows)
        bound_norm = cfg.a_max
        for nvec in _BALL_NORMALS:
            A_rows.append(nvec)
            l_vals.append(-np.inf)
            u_vals.append(bound_norm * _POLY_INSC)
    else:
        raise ValueError(f"Unknown dynamics mode: {cfg.dynamics}")

    ctrl_star, infeasible, status_val, max_viol = _solve_3d_projection_qp(
        ctrl_nom, A_rows, l_vals, u_vals, bound_norm=bound_norm, hard_row_count=hard_count
    )

    info = {
        "n_coll": n_coll_active,
        "n_obs": n_obs_active,
        "min_pair_dist": min_pair_dist,
        "min_obs_clear": min_obs_clear,
        "deviation": float(np.linalg.norm(ctrl_star - ctrl_nom)),
        "fallback": infeasible,
        "infeasible": infeasible,
        "max_viol": max_viol,
        "status": status_val,
    }
    return ctrl_star, info
