"""Stage 5: One Single Zero-Heuristic Method Across ALL Scenarios + Coupled SOCP Showdown.

Every scenario in HolyGrail2027 runs through the EXACT SAME Stage 4c `passivity` core:
  - Physical scales only: sigma = d_safe/2, L_dom = Vol^{1/3}, omega0 = sqrt(a_max/L_dom),
    c_damp = 2*omega0, F_scale = a_max * L_dom^2.
  - Memory: Z_dot = 1 - lam(t)*Z, backward-Euler rho_bar (mass-conserving).
  - Guidance: pure Neumann Poisson -Delta psi = phi_tilde - rho_bar (d_n psi = 0, mean=0).
  - Nominal acc: a_nom = sat(F_scale * grad psi, a_max) + f_gyro - 2*omega0 * v.
  - Safety filter (exact Euclidean ball SOCP, solved via analytic-Jacobian SLSQP):
      * decentralized: pairwise n_ij^T a_i >= (a_i/(a_i+a_j)) * b(h, v_c, a_i+a_j, dt)
      * coupled:       pairwise n_ij^T (a_i - a_j) >= b(h, v_c, a_i+a_j, dt) across all i<j
      * obs / walls:   g^T a_i >= b(h, v_c, a_i, dt)
      * ball:          ||a_i||_2 <= a_i_max   (ONLY non-QP constraint!)

No kappa, D, sigma, k_f, k_v, u_max, tanh, clip, alpha, 1/v_c, 0.55/0.85, 42-face polytope,
gamma*, MIQP, or Backup-CBF.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.sim import _herding_phi_and_flux, _step_sheep
from hg.tasks import (
    ScenarioSpec,
    make_antipodal_swap,
    make_crossing_3d_2nd,
    make_dropout_join,
    make_ergodic_search,
    make_grand_choreography,
    make_herding_3d,
    make_heterogeneous_dual,
    make_maze_3d,
    make_narrow_passage,
    make_persistent_patrol,
)
from stage33_distributed_and_conn import _graph_stats, _smooth_lambda2_and_grad
from stage4_zero_heuristic import _solve_exact_ball_qcqp, _solve_pure_neumann_poisson
from stage4b_viability import _exact_viability_bound

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)


def _solve_coupled_ball_socp(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    pair_rows: List[Tuple[int, int, np.ndarray, float]],
    uni_rows: List[Tuple[int, np.ndarray, float]],
    x0_hint: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool, float, int]:
    """Solve joint convex SOCP over all N agents:
        min 0.5 sum_i ||a_i - a_nom_i||^2
        s.t. n_ij^T (a_i - a_j) >= l_ij   (coupled pairwise)
             g_k^T a_i >= l_k             (obs / wall / optional conn)
             ||a_i||_2 <= a_max_i         (exact Euclidean ball)
    """
    N = a_nom.shape[0]
    n_var = 3 * N
    x_nom = a_nom.reshape(-1)
    nrms = np.linalg.norm(a_nom, axis=-1)
    scale = np.where(nrms > a_max_vec, a_max_vec / np.maximum(nrms, 1e-12), 1.0)
    a_clip = a_nom * scale[:, None]
    x_clip = a_clip.reshape(-1)

    m_lin = len(pair_rows) + len(uni_rows)
    if m_lin == 0:
        return a_clip, False, 0.0, 0

    # Assemble dense linear matrix A (m_lin, 3N) and lower bound l (m_lin,)
    A = np.zeros((m_lin, n_var), dtype=np.float64)
    l = np.zeros(m_lin, dtype=np.float64)
    r = 0
    for i, j, nvec, lv in pair_rows:
        inv_s = 1.0 / np.sqrt(2.0)
        A[r, 3 * i : 3 * i + 3] = nvec * inv_s
        A[r, 3 * j : 3 * j + 3] = -nvec * inv_s
        l[r] = lv * inv_s
        r += 1
    for i, gvec, lv in uni_rows:
        nrm = float(np.linalg.norm(gvec))
        if nrm > 1e-12:
            A[r, 3 * i : 3 * i + 3] = gvec / nrm
            l[r] = lv / nrm
            r += 1
    A = A[:r]
    l = l[:r]

    # Fast path: clipped nominal satisfies all constraints
    if r == 0 or float(np.min(A @ x_clip - l)) >= -1e-7:
        return a_clip, False, 0.0, r

    # Vectorized ball constraints: a_max_i^2 - ||a_i||^2 >= 0
    r2_max = a_max_vec * a_max_vec

    def _ball_fun(x):
        X = x.reshape(N, 3)
        return r2_max - np.sum(X * X, axis=-1)

    def _ball_jac(x):
        J = np.zeros((N, n_var), dtype=np.float64)
        X = x.reshape(N, 3)
        for ii in range(N):
            J[ii, 3 * ii : 3 * ii + 3] = -2.0 * X[ii]
        return J

    cons = [
        {"type": "ineq", "fun": _ball_fun, "jac": _ball_jac},
        {"type": "ineq", "fun": lambda x: A @ x - l, "jac": lambda x: A},
    ]

    def _try_slsqp(init_x: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        res = minimize(
            lambda x: 0.5 * float(np.dot(x - x_nom, x - x_nom)),
            x0=init_x,
            jac=lambda x: x - x_nom,
            method="SLSQP",
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 220},
        )
        if np.all(np.isfinite(res.x)):
            X = res.x.reshape(N, 3)
            bn = np.linalg.norm(X, axis=-1)
            # Project tiny numerical overshoot <= 1e-3 onto ball
            if float(np.max(bn - a_max_vec)) <= 2e-3:
                sc = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
                Xp = X * sc[:, None]
                viol = float(np.max(l - A @ Xp.reshape(-1)))
                if viol <= 1e-3:
                    return Xp, max(0.0, viol)
        return None, float("inf")

    for init in (x_clip, np.zeros(n_var, dtype=np.float64)):
        cand, viol = _try_slsqp(init)
        if cand is not None:
            return cand, False, viol, r
    if x0_hint is not None:
        cand, viol = _try_slsqp(x0_hint.reshape(-1))
        if cand is not None:
            return cand, False, viol, r

    # Truly infeasible (or extreme tight corner): diagnostic least-slack solution strictly inside balls
    def _vobj(y):
        x = y[:n_var]
        s = y[n_var]
        return 0.5 * float(np.dot(x - x_nom, x - x_nom)) + 1e4 * s * s + 1e3 * s

    def _vjac(y):
        g = np.empty(n_var + 1, dtype=np.float64)
        g[:n_var] = y[:n_var] - x_nom
        g[n_var] = 2e4 * y[n_var] + 1e3
        return g

    def _vb_fun(y):
        X = y[:n_var].reshape(N, 3)
        return r2_max - np.sum(X * X, axis=-1)

    def _vb_jac(y):
        J = np.zeros((N, n_var + 1), dtype=np.float64)
        X = y[:n_var].reshape(N, 3)
        for ii in range(N):
            J[ii, 3 * ii : 3 * ii + 3] = -2.0 * X[ii]
        return J

    A_aug = np.hstack([A, np.ones((r, 1), dtype=np.float64)])
    s0 = max(0.1, float(np.max(l - A @ x_clip)) + 0.1)
    y0 = np.concatenate([x_clip, [s0]])
    vcons = [
        {"type": "ineq", "fun": _vb_fun, "jac": _vb_jac},
        {"type": "ineq", "fun": lambda y: A_aug @ y - l, "jac": lambda y: A_aug},
        {"type": "ineq", "fun": lambda y: y[n_var], "jac": lambda y: np.eye(1, n_var + 1, n_var).ravel()},
    ]
    r2 = minimize(_vobj, x0=y0, jac=_vjac, method="SLSQP", constraints=vcons, options={"ftol": 1e-8, "maxiter": 180})
    Xfb = r2.x[:n_var].reshape(N, 3) if np.all(np.isfinite(r2.x[:n_var])) else np.zeros((N, 3))
    bn = np.linalg.norm(Xfb, axis=-1)
    sc = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
    Xfb = Xfb * sc[:, None]
    viol = max(0.0, float(np.max(l - A @ Xfb.reshape(-1))))
    return Xfb, True, viol, r


def _compute_passivity_nom(
    grid: Grid3D,
    psi: np.ndarray,
    p_g: np.ndarray,
    v_g: np.ndarray,
    v_flux: np.ndarray,
    a_max_g: float,
    L_dom: float,
) -> np.ndarray:
    """Exact Stage 4c passivity nominal acceleration (zero heuristics)."""
    omega0 = float(np.sqrt(a_max_g / L_dom))
    c_damp = 2.0 * omega0
    force_scale = a_max_g * (L_dom ** 2)
    grad_psi = grid.gradient_grid(psi)
    g_samp = grid.sample_vector_field(grad_psi, p_g)
    f_pois = force_scale * g_samp
    f_nrm = np.linalg.norm(f_pois, axis=-1, keepdims=True)
    f_sat = np.where(f_nrm > a_max_g, f_pois * (a_max_g / np.maximum(f_nrm, 1e-12)), f_pois)
    f_gyro = np.zeros_like(p_g)
    if v_flux.size > 0 and float(np.max(np.abs(v_flux))) > 1e-6:
        vn = np.linalg.norm(v_g, axis=-1, keepdims=True)
        vhat = np.where(vn > 1e-4, v_g / np.maximum(vn, 1e-4), 0.0)
        flux_perp = v_flux - np.sum(v_flux * vhat, axis=-1, keepdims=True) * vhat
        f_gyro = omega0 * flux_perp * np.minimum(vn, 1.0)
    return f_sat + f_gyro - c_damp * v_g


def _rebuild_grid_inplace(grid: Grid3D, new_occ: np.ndarray, psi_old: Optional[np.ndarray]) -> Optional[np.ndarray]:
    grid.free = ~new_occ
    grid.free_idx = np.flatnonzero(grid.free)
    grid.n_free = int(grid.free_idx.size)
    grid.node_id = np.full((grid.nx, grid.ny, grid.nz), -1, dtype=np.int32)
    grid.node_id[grid.free] = np.arange(grid.n_free, dtype=np.int32)
    grid.free_pts = grid.pts[grid.free]
    grid._L = grid._build_neumann_laplacian()
    grid._op_cache.clear()
    if psi_old is not None:
        pn = psi_old.copy()
        pn[~grid.free] = 0.0
        return pn
    return None


def _run_safety_filter(
    pos: np.ndarray,
    vel: np.ndarray,
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    d_safe: float,
    r_safe: float,
    dt: float,
    grid: Grid3D,
    obs_sdf,
    mode: str = "decentralized",
    lam2: Optional[float] = None,
    grad_lam2: Optional[np.ndarray] = None,
    lam2_eps: float = 0.35,
    conn_gain: float = 1.0,
    prev_acc: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, float, float, float, float]:
    """Returns (acc, infeas_count, max_viol, max_viol_feas, min_pair, min_obs)."""
    N = pos.shape[0]
    min_pair = float("inf")
    min_obs = float("inf")
    infeas = 0
    max_viol = 0.0
    max_viol_feas = 0.0

    # Precompute pairwise min_pair and obs min_obs
    for i in range(N):
        for j in range(i + 1, N):
            min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
        for d_arr, _ in obs_sdf:
            if float(d_arr[i]) < 1e5:
                min_obs = min(min_obs, float(d_arr[i] - r_safe))

    if mode == "coupled":
        pair_rows: List[Tuple[int, int, np.ndarray, float]] = []
        uni_rows: List[Tuple[int, np.ndarray, float]] = []
        for i in range(N):
            for j in range(i + 1, N):
                r = pos[i] - pos[j]
                d = float(np.linalg.norm(r))
                n = r / max(d, 1e-8)
                vc = float(-np.dot(n, vel[i] - vel[j]))
                h_gap = d - d_safe
                a_eff = float(a_max_vec[i] + a_max_vec[j])
                if h_gap <= 0.0:
                    req = _exact_viability_bound(0.0, max(vc, 0.0), a_eff, dt)
                    pair_rows.append((i, j, n, req))
                elif vc > 0.0:
                    req = _exact_viability_bound(h_gap, vc, a_eff, dt)
                    if req > -a_eff:
                        pair_rows.append((i, j, n, req))
            for d_arr, g_arr in obs_sdf:
                d_o = float(d_arr[i])
                if d_o > 1e5:
                    continue
                h_o = d_o - r_safe
                g = g_arr[i]
                vc = float(-np.dot(g, vel[i]))
                if h_o <= 0.0:
                    uni_rows.append((i, g, _exact_viability_bound(0.0, max(vc, 0.0), float(a_max_vec[i]), dt)))
                elif vc > 0.0:
                    req = _exact_viability_bound(h_o, vc, float(a_max_vec[i]), dt)
                    if req > -float(a_max_vec[i]):
                        uni_rows.append((i, g, req))
            for ax in range(3):
                for sgn, h_w in ((1.0, float(pos[i, ax] - (grid.lo[ax] + r_safe))), (-1.0, float((grid.hi[ax] - r_safe) - pos[i, ax]))):
                    e = np.zeros(3)
                    e[ax] = sgn
                    vc = -sgn * float(vel[i, ax])
                    if h_w <= 0.0:
                        uni_rows.append((i, e, _exact_viability_bound(0.0, max(vc, 0.0), float(a_max_vec[i]), dt)))
                    elif vc > 0.0:
                        req = _exact_viability_bound(h_w, vc, float(a_max_vec[i]), dt)
                        if req > -float(a_max_vec[i]):
                            uni_rows.append((i, e, req))
        acc, fl, viol, _ = _solve_coupled_ball_socp(a_nom, a_max_vec, pair_rows, uni_rows, x0_hint=prev_acc)
        if fl:
            infeas = 1
            max_viol = viol
        else:
            max_viol = viol
            max_viol_feas = viol
        return acc, infeas, max_viol, max_viol_feas, min_pair, min_obs

    # Decentralized exact-ball SOCP per agent
    acc = np.zeros_like(pos)
    for i in range(N):
        p_i = pos[i]
        v_i = vel[i]
        ai_max = float(a_max_vec[i])
        A_rows: List[np.ndarray] = []
        l_vals: List[float] = []
        for j in range(N):
            if j == i:
                continue
            r = p_i - pos[j]
            d = float(np.linalg.norm(r))
            n = r / max(d, 1e-8)
            vc = float(-np.dot(n, v_i - vel[j]))
            h_gap = d - d_safe
            a_eff = ai_max + float(a_max_vec[j])
            share = ai_max / a_eff
            if h_gap <= 0.0:
                A_rows.append(n)
                l_vals.append(share * _exact_viability_bound(0.0, max(vc, 0.0), a_eff, dt))
            elif vc > 0.0:
                req = share * _exact_viability_bound(h_gap, vc, a_eff, dt)
                if req > -ai_max:
                    A_rows.append(n)
                    l_vals.append(req)
        for d_arr, g_arr in obs_sdf:
            d_o = float(d_arr[i])
            if d_o > 1e5:
                continue
            h_o = d_o - r_safe
            g = g_arr[i]
            vc = float(-np.dot(g, v_i))
            if h_o <= 0.0:
                A_rows.append(g)
                l_vals.append(_exact_viability_bound(0.0, max(vc, 0.0), ai_max, dt))
            elif vc > 0.0:
                req = _exact_viability_bound(h_o, vc, ai_max, dt)
                if req > -ai_max:
                    A_rows.append(g)
                    l_vals.append(req)
        for ax in range(3):
            for sgn, h_w in ((1.0, float(p_i[ax] - (grid.lo[ax] + r_safe))), (-1.0, float((grid.hi[ax] - r_safe) - p_i[ax]))):
                e = np.zeros(3)
                e[ax] = sgn
                vc = -sgn * float(v_i[ax])
                if h_w <= 0.0:
                    A_rows.append(e)
                    l_vals.append(_exact_viability_bound(0.0, max(vc, 0.0), ai_max, dt))
                elif vc > 0.0:
                    req = _exact_viability_bound(h_w, vc, ai_max, dt)
                    if req > -ai_max:
                        A_rows.append(e)
                        l_vals.append(req)
        if lam2 is not None and grad_lam2 is not None:
            g_i = grad_lam2[i]
            if float(np.linalg.norm(g_i)) > 1e-6:
                h_c = lam2 - lam2_eps
                g_sq_sum = float(np.sum(grad_lam2 * grad_lam2)) + 1e-9
                w_share = float(np.dot(g_i, g_i)) / g_sq_sum
                A_rows.append(g_i)
                l_vals.append(-2.0 * conn_gain * float(np.dot(g_i, v_i)) - (conn_gain * conn_gain) * w_share * h_c)
        a_i, fl, viol = _solve_exact_ball_qcqp(a_nom[i], A_rows, l_vals, ai_max)
        acc[i] = a_i
        if fl:
            infeas += 1
            max_viol = max(max_viol, viol)
        else:
            max_viol = max(max_viol, viol)
            max_viol_feas = max(max_viol_feas, viol)
    return acc, infeas, max_viol, max_viol_feas, min_pair, min_obs


def run_unified_scenario(
    name: str,
    spec: ScenarioSpec,
    a_max_groups: List[float],
    T: float,
    shape: Tuple[int, int, int],
    dt: float = 0.04,
    mode: str = "decentralized",
    save_npz: bool = False,
) -> Dict:
    t0 = time.perf_counter()
    spec.shape = shape
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    n_steps = int(round(T / dt))
    d_safe = spec.cbf.d_safe
    r_safe = spec.cbf.r_safe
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
    sheep_init_d = float(np.mean(np.linalg.norm(sheep - spec.herding_goal, axis=-1))) if (sheep is not None and spec.herding_goal is not None) else None

    n_groups = len(spec.groups)
    mems = [ForgettingMemory(grid) for _ in spec.groups]
    psi_prev: List[Optional[np.ndarray]] = [None] * n_groups
    site_visits = np.zeros(len(spec.patrol_sites)) if spec.patrol_sites else None

    infeas_total = 0
    qp_calls = 0
    max_viol = 0.0
    max_viol_feas = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    max_speed = 0.0
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    t_cross_all = None
    first_infeas_t = None
    prev_acc = None
    pos_hist = [] if save_npz else None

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
        p_act = pos[act_idx]
        v_act = vel[act_idx]
        g_act = gids[act_idx]
        N_act = p_act.shape[0]
        if save_npz:
            frame = np.full((n_cap, 3), np.nan, dtype=np.float32)
            frame[act_idx] = p_act.astype(np.float32)
            pos_hist.append(frame)

        if site_visits is not None and spec.patrol_sites:
            for si, (sc, srad, _) in enumerate(spec.patrol_sites):
                site_visits[si] += float(np.sum(np.linalg.norm(p_act - np.array(sc), axis=-1) <= srad * 1.35))
        if t_cross_all is None:
            if name.startswith("narrow_passage") and int(np.sum(p_act[:, 0] > 0.5)) == N_act:
                t_cross_all = round(t, 2)
            elif name.startswith("maze_3d") and int(np.sum(p_act[:, 0] > 2.3)) == N_act:
                t_cross_all = round(t, 2)

        a_nom = np.zeros_like(p_act)
        a_max_vec = np.array([a_max_groups[int(g)] for g in g_act], dtype=np.float64)
        E_tot = 0.0
        for g_id, gtask in enumerate(spec.groups):
            idx_g = np.flatnonzero(g_act == g_id)
            if idx_g.size == 0:
                continue
            p_g = p_act[idx_g]
            v_g = v_act[idx_g]
            if spec.context_aware and sheep is not None and spec.herding_goal is not None:
                phi_raw, flux_grid = _herding_phi_and_flux(grid.pts, sheep, spec.herding_goal)
                v_flux = grid.sample_vector_field(flux_grid, p_g)
            else:
                phi_raw = gtask.phi_fn(grid.pts, t)
                v_flux = gtask.flux_fn(p_g, t)
            phi_tilde = grid.normalize(phi_raw)
            rho = grid.deposit_agents(p_g, sigma=sigma)
            rb = mems[g_id].update(rho, float(gtask.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi_tilde - rb, x0=psi_prev[g_id])
            psi_prev[g_id] = psi
            E_tot += compute_ergodic_energy(grid, phi_tilde, rb, psi)
            a_nom[idx_g] = _compute_passivity_nom(grid, psi, p_g, v_g, v_flux, float(a_max_groups[g_id]), L_dom)

        obs_sdf = grid.eval_obstacles_sdf(p_act)
        acc, inf_k, mv, mvf, mp, mo = _run_safety_filter(
            p_act, v_act, a_nom, a_max_vec, d_safe, r_safe, dt, grid, obs_sdf, mode=mode, prev_acc=prev_acc
        )
        prev_acc = acc
        infeas_total += inf_k
        qp_calls += 1 if mode == "coupled" else N_act
        if inf_k > 0 and first_infeas_t is None:
            first_infeas_t = round(t, 2)
        max_viol = max(max_viol, mv)
        max_viol_feas = max(max_viol_feas, mvf)
        min_pair = min(min_pair, mp)
        min_obs = min(min_obs, mo)

        E_avg = E_tot / n_groups
        if k == 0:
            E_init = E_avg
        E_final = E_avg
        E_min = min(E_min, E_avg)
        max_speed = max(max_speed, float(np.max(np.linalg.norm(v_act, axis=-1))))

        if k < n_steps:
            v_next = v_act + dt * acc
            pos[act_idx] = p_act + dt * v_act + 0.5 * (dt * dt) * acc
            vel[act_idx] = v_next
            if sheep is not None and spec.herding_goal is not None:
                sheep = _step_sheep(sheep, pos[act_idx], spec.bounds, dt, spec.herding_goal)

    act_idx = np.flatnonzero(active)
    p_end = pos[act_idx]
    crossed = None
    if name.startswith("narrow_passage"):
        crossed = f"{int(np.sum(p_end[:, 0] > 0.5))}/{p_end.shape[0]}"
    elif name.startswith("maze_3d"):
        crossed = f"{int(np.sum(p_end[:, 0] > 2.3))}/{p_end.shape[0]}"

    goal_err = None
    if n_groups == n_init and n_join == 0:
        errs = []
        for i in range(n_init):
            pe = spec.groups[i].phi_fn(grid.pts, T)
            ge = grid.pts[np.unravel_index(int(np.argmax(pe)), pe.shape)]
            errs.append(float(np.linalg.norm(pos[i] - ge)))
        goal_err = round(float(np.mean(errs)), 3)

    duty = None
    if site_visits is not None and np.sum(site_visits) > 0:
        duty = [round(float(x), 3) for x in (site_visits / np.sum(site_visits))]

    herding = None
    if sheep is not None and spec.herding_goal is not None and sheep_init_d is not None:
        d1 = float(np.mean(np.linalg.norm(sheep - spec.herding_goal, axis=-1)))
        cap = int(np.sum(np.linalg.norm(sheep - spec.herding_goal, axis=-1) <= spec.herding_goal_radius))
        herding = {"d0": round(sheep_init_d, 2), "d1": round(d1, 2), "captured": f"{cap}/{sheep.shape[0]}"}

    if save_npz and pos_hist is not None:
        np.savez_compressed(OUT / f"{name}_{mode}.npz", positions=np.stack(pos_hist, axis=0), d_safe=np.float64(d_safe), dt=np.float64(dt))

    row = {
        "scenario": name,
        "mode": mode,
        "d_safe": d_safe,
        "infeas": infeas_total,
        "calls": qp_calls,
        "first_infeas_t": first_infeas_t,
        "max_viol": round(max_viol, 4),
        "max_viol_feas": round(max_viol_feas, 6),
        "d_min": round(min_pair, 3),
        "obs_min": round(min_obs, 3),
        "v_max": round(max_speed, 2),
        "E_init": round(float(E_init), 5),
        "E_final": round(float(E_final), 5),
        "E_min": round(float(E_min), 5),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "goal_err": goal_err,
        "duty": duty,
        "herding": herding,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[S5] {name:26s} | {mode:13s} | infeas={infeas_total:3d}/{qp_calls:5d} "
        f"| viol={row['max_viol']:.3f} (f={row['max_viol_feas']:.5f}) "
        f"| d={row['d_min']:.2f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | v={row['v_max']:.2f} "
        f"| E={row['E_init']:.4f}->{row['E_final']:.5f} | cross={crossed} gerr={goal_err} duty={duty} herd={herding} | {row['wall_s']}s",
        flush=True,
    )
    return row


def run_unknown_maze_s5(R_sens: float) -> Dict:
    t0 = time.perf_counter()
    spec = make_maze_3d()
    spec.shape = (24, 24, 12)
    T = 30.0
    dt = 0.04
    a_max = 4.5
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
    gtask = spec.groups[0]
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
    max_viol = 0.0
    max_viol_feas = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    E_final = 0.0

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
        phi_tilde = belief_grid.normalize(gtask.phi_fn(belief_grid.pts, t))
        rho = belief_grid.deposit_agents(pos, sigma=sigma)
        rb = mem.update(rho, float(gtask.lam_fn(t)), dt)
        psi = _solve_pure_neumann_poisson(belief_grid, phi_tilde - rb, x0=psi_prev)
        psi_prev = psi
        E_final = compute_ergodic_energy(belief_grid, phi_tilde, rb, psi)
        a_nom = _compute_passivity_nom(belief_grid, psi, pos, vel, gtask.flux_fn(pos, t), a_max, L_dom)

        true_obs_sdf = true_grid.eval_obstacles_sdf(pos)
        for d_arr, _ in true_obs_sdf:
            min_obs = min(min_obs, float(np.min(d_arr) - r_safe))
        cbf_obs = true_obs_sdf if oracle else [(np.where(d_arr <= R_sens, d_arr, 1e6), g_arr) for d_arr, g_arr in true_obs_sdf]
        acc, inf_k, mv, mvf, mp, _ = _run_safety_filter(pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, true_grid, cbf_obs, mode="decentralized")
        infeas += inf_k
        max_viol = max(max_viol, mv)
        max_viol_feas = max(max_viol_feas, mvf)
        min_pair = min(min_pair, mp)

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
        "calls": (n_steps + 1) * N,
        "max_viol": round(max_viol, 4),
        "max_viol_feas": round(max_viol_feas, 6),
        "d_min": round(min_pair, 3),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 3),
        "E_final": round(float(E_final), 5),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5-3.2] {tag:6s} | cross={row['crossed']} | disc={row['discovered_pct']:5.1f}% | reb={rebuilds:3d} | infeas={infeas:3d}/{row['calls']} | d={row['d_min']:.2f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | E={row['E_final']:.5f} | {row['wall_s']}s", flush=True)
    return row


def run_gossip_s5(R_comm: float) -> Dict:
    t0 = time.perf_counter()
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)
    T = 20.0
    dt = 0.04
    a_max = 4.5
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    gtask = spec.groups[0]
    phi_tilde = grid.normalize(gtask.phi_fn(grid.pts, 0.0))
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
    max_viol = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    E_init = 0.0
    E_final = 0.0
    E_min = float("inf")
    degs, comps = [], []

    for k in range(n_steps + 1):
        rho_g = grid.deposit_agents(pos, sigma=sigma)
        rb_g = global_mem.update(rho_g, 0.0, dt)
        psi_g = _solve_pure_neumann_poisson(grid, phi_tilde - rb_g, x0=psi_global_prev)
        psi_global_prev = psi_g
        E_g = compute_ergodic_energy(grid, phi_tilde, rb_g, psi_g)
        if k == 0:
            E_init = E_g
        E_final = E_g
        E_min = min(E_min, E_g)

        if oracle:
            degs.append(N - 1.0)
            comps.append(1)
            a_nom = _compute_passivity_nom(grid, psi_g, pos, vel, np.zeros_like(pos), a_max, L_dom)
        else:
            avg_deg, n_comp, adj = _graph_stats(pos, R_comm)
            degs.append(avg_deg)
            comps.append(n_comp)
            for i in range(N):
                rho_i = grid.deposit_agents(pos[i : i + 1], sigma=sigma)
                local_mems[i].update(rho_i, 0.0, dt)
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

        obs_sdf = grid.eval_obstacles_sdf(pos)
        acc, inf_k, mv, _, mp, mo = _run_safety_filter(pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, grid, obs_sdf, mode="decentralized")
        infeas += inf_k
        max_viol = max(max_viol, mv)
        min_pair = min(min_pair, mp)
        min_obs = min(min_obs, mo)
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
        "E_min": round(float(E_min), 5),
        "avg_deg": round(float(np.mean(degs)), 2),
        "max_comps": int(np.max(comps)),
        "mean_comps": round(float(np.mean(comps)), 2),
        "infeas": infeas,
        "calls": (n_steps + 1) * N,
        "max_viol": round(max_viol, 4),
        "d_min": round(min_pair, 3),
        "d_safe": d_safe,
        "obs_min": round(min_obs, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5-3.3a] {tag:6s} | E={row['E_init']:.4f}->{row['E_final']:.5f} (min={row['E_min']:.5f}) | deg={row['avg_deg']:4.1f} | comps={row['max_comps']}/{row['mean_comps']:.2f} | infeas={infeas}/{row['calls']} | d={row['d_min']:.2f} | obs={row['obs_min']:6.3f} | {row['wall_s']}s", flush=True)
    return row


def run_connectivity_s5(use_conn: bool) -> Dict:
    t0 = time.perf_counter()
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)
    T = 20.0
    dt = 0.04
    a_max = 4.5
    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    L_dom = (grid.n_free * grid.dV) ** (1.0 / 3.0)
    omega0 = float(np.sqrt(a_max / L_dom))
    d_safe, r_safe = spec.cbf.d_safe, spec.cbf.r_safe
    sigma = 0.5 * d_safe
    gtask = spec.groups[0]
    phi_tilde = grid.normalize(gtask.phi_fn(grid.pts, 0.0))
    N = spec.init_positions.shape[0]
    a_max_vec = np.full(N, a_max, dtype=np.float64)
    n_steps = int(round(T / dt))
    r_comm = 3.8
    lam2_eps = 0.35

    pos = spec.init_positions.copy()
    vel = np.zeros_like(pos)
    mem = ForgettingMemory(grid)
    psi_prev = None
    infeas = 0
    max_viol = 0.0
    min_pair = float("inf")
    min_obs = float("inf")
    lam2_hist, comp_hist = [], []
    E_final = 0.0

    for k in range(n_steps + 1):
        rho = grid.deposit_agents(pos, sigma=sigma)
        rb = mem.update(rho, 0.0, dt)
        psi = _solve_pure_neumann_poisson(grid, phi_tilde - rb, x0=psi_prev)
        psi_prev = psi
        E_final = compute_ergodic_energy(grid, phi_tilde, rb, psi)
        a_nom = _compute_passivity_nom(grid, psi, pos, vel, np.zeros_like(pos), a_max, L_dom)

        lam2, g_lam2 = _smooth_lambda2_and_grad(pos, r_c=r_comm * 0.88, w_s=0.45)
        _, n_comp, _ = _graph_stats(pos, r_comm)
        obs_sdf = grid.eval_obstacles_sdf(pos)
        acc, inf_k, mv, _, mp, mo = _run_safety_filter(
            pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, grid, obs_sdf, mode="decentralized",
            lam2=lam2 if use_conn else None,
            grad_lam2=g_lam2 if use_conn else None,
            lam2_eps=lam2_eps,
            conn_gain=omega0,
        )
        infeas += inf_k
        max_viol = max(max_viol, mv)
        min_pair = min(min_pair, mp)
        min_obs = min(min_obs, mo)
        lam2_hist.append(lam2)
        comp_hist.append(n_comp)
        if k < n_steps:
            vn = vel + dt * acc
            pos = pos + dt * vel + 0.5 * (dt * dt) * acc
            vel = vn

    tag = "with_lambda2_cbf" if use_conn else "no_conn_cbf"
    row = {
        "tag": tag,
        "lam2_min": round(float(np.min(lam2_hist)), 3),
        "lam2_final": round(float(lam2_hist[-1]), 3),
        "max_comps": int(np.max(comp_hist)),
        "pct_connected": round(100.0 * float(np.mean(np.array(comp_hist) == 1)), 1),
        "E_final": round(float(E_final), 5),
        "infeas": infeas,
        "calls": (n_steps + 1) * N,
        "max_viol": round(max_viol, 4),
        "d_min": round(min_pair, 3),
        "obs_min": round(min_obs, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5-3.3b] {tag:16s} | lam2_min={row['lam2_min']:.3f} | conn={row['pct_connected']:5.1f}% (max_c={row['max_comps']}) | E={row['E_final']:.5f} | infeas={infeas}/{row['calls']} | d={row['d_min']:.2f} | obs={row['obs_min']:6.3f} | {row['wall_s']}s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["swap", "core", "ext", "all"], default="all")
    args = parser.parse_args()

    out_file = OUT / f"stage5_{args.part}.json"
    result: Dict = {}

    if args.part in ("swap", "all"):
        rows = []
        for label, builder, a_max, T in (
            ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0),
            ("antipodal_swap_nocurl", lambda: make_antipodal_swap(False), 4.5, 16.0),
            ("crossing_14_a3.2", lambda: make_crossing_3d_2nd("braking"), 3.2, 16.0),
        ):
            for mode in ("decentralized", "coupled"):
                rows.append(run_unified_scenario(label, builder(), [a_max] * 14, T=T, shape=(18, 18, 10), mode=mode, save_npz=True))
        result["swap"] = rows

    if args.part in ("core", "all"):
        rows = []
        specs = [
            ("narrow_passage", make_narrow_passage(), [4.5], 20.0, (24, 24, 12)),
            ("maze_3d", make_maze_3d(), [4.5], 28.0, (24, 24, 12)),
            ("persistent_patrol", make_persistent_patrol(), [4.5], 36.0, (24, 24, 12)),
            ("grand_choreography", make_grand_choreography(), [5.0], 28.0, (24, 24, 12)),
            ("ergodic_search", make_ergodic_search(), [4.5], 20.0, (24, 24, 12)),
            ("heterogeneous_dual", make_heterogeneous_dual(), [4.5, 2.5], 22.0, (24, 24, 12)),
            ("herding_3d", make_herding_3d(), [4.5], 26.0, (24, 24, 12)),
            ("dropout_join", make_dropout_join(), [4.5], 18.0, (24, 24, 12)),
        ]
        for label, spc, ams, T, sh in specs:
            rows.append(run_unified_scenario(label, spc, ams, T=T, shape=sh, mode="decentralized"))
        result["core"] = rows

    if args.part in ("ext", "all"):
        result["unknown_maze"] = [run_unknown_maze_s5(r) for r in (2.0, 3.0, 4.5, float("inf"))]
        result["gossip"] = [run_gossip_s5(r) for r in (2.5, 4.0, 6.0, float("inf"))]
        result["connectivity"] = [run_connectivity_s5(u) for u in (False, True)]

    out_file.write_text(json.dumps(result, indent=2))
    print(f"[STAGE 5 {args.part.upper()} COMPLETE] Saved {out_file}")


if __name__ == "__main__":
    main()
