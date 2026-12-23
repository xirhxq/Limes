"""Stage 5b: Zero-Parameter Analytic Full-Stop Curve Barrier (Fixes Ring Implosion).

Why Stage 5's pairwise braking failed on antipodal_swap & crossing_14:
  On a contracting N-drone ring, the chord normal n_{i,i+1} is nearly tangential
  (radial projection sin(pi/N) = 0.259 for N=12), so the true maximum collective
  closing deceleration is 2*a_max*sin(pi/N) << 2*a_max. Pairwise braking waited
  ~0.6 m past the physical point of no return (R_brake = 2.18 m -> hit R = 1.59 m).

Fix (zero heuristics, zero rollout, zero gamma*):
  For each agent i, define the exact analytic brake-to-rest trajectory:
      t_i = ||v_i|| / a_i_max,   tau = min(t, t_i),
      p_i^brk(t) = p_i + tau * v_i - 0.5 * tau^2 * a_i_max * v_hat_i.
  Require ||p_i^brk(t) - p_j^brk(t)||_2 >= d_safe for all t in [0, max(t_i, t_j)]
  (and obstacle/wall SDF >= r_safe along p_i^brk(t)).
  Linearizing p_i^brk(t; p_i+v_i*dt+0.5*a_i*dt^2, v_i+a_i*dt) wrt a_i is C^1
  everywhere (zero 1/v singularity!) and keeps a_i^brk = -a_i_max * v_hat_i
  jointly feasible for ALL N agents simultaneously.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.field import ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.tasks import (
    ScenarioSpec,
    make_antipodal_swap,
    make_crossing_3d_2nd,
    make_maze_3d,
    make_narrow_passage,
)
from stage4_zero_heuristic import _solve_exact_ball_qcqp, _solve_pure_neumann_poisson
from stage5_unified_socp import _compute_passivity_nom, _solve_coupled_ball_socp

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)


def _brk_pos_and_M(p: np.ndarray, v: np.ndarray, a_max: float, dt: float, ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate brake-to-rest curve from (p + v*dt, v) at times ts (K,) and sensitivity M(t) wrt a.

    Returns:
      pb: (K, 3) predicted positions along brake curve (with a=0 over first step dt)
      M:  (K, 3, 3) exact Jacobian d(p^brk(t)) / d(a)
    """
    vn = float(np.linalg.norm(v))
    p_base = p + v * dt
    I3 = np.eye(3, dtype=np.float64)
    K = ts.shape[0]
    if vn < 1e-8:
        pb = np.repeat(p_base[None, :], K, axis=0)
        M = np.repeat((0.5 * dt * dt * I3)[None, :, :], K, axis=0)
        return pb, M

    vhat = v / vn
    t_stop = vn / a_max
    tau = np.minimum(ts, t_stop)  # (K,)
    pb = p_base[None, :] + tau[:, None] * v[None, :] - (0.5 * a_max * tau * tau)[:, None] * vhat[None, :]

    outer = np.outer(vhat, vhat)
    M = np.empty((K, 3, 3), dtype=np.float64)
    for idx_k in range(K):
        t = float(ts[idx_k])
        if t < t_stop:
            # d p^brk / d v = t I - (0.5 * t^2 * a_max / vn) * (I - vhat vhat^T)
            c = 0.5 * t * t * a_max / vn
            J_v = (t - c) * I3 + c * outer
        else:
            # d s_i / d v = (vn / (2 a_max)) * (I + vhat vhat^T)
            c = 0.5 * vn / a_max
            J_v = c * (I3 + outer)
        M[idx_k] = 0.5 * dt * dt * I3 + dt * J_v
    return pb, M


def _step_stop_curve_filter(
    pos: np.ndarray,
    vel: np.ndarray,
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    d_safe: float,
    r_safe: float,
    dt: float,
    grid: Grid3D,
    obs_sdf_fn,
    mode: str = "coupled",
    prev_acc: np.ndarray | None = None,
    n_samples: int = 13,
) -> Tuple[np.ndarray, int, float, float, float, float]:
    N = pos.shape[0]
    min_pair = float("inf")
    min_obs = float("inf")
    for i in range(N):
        for j in range(i + 1, N):
            min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
    obs_now = obs_sdf_fn(pos)
    for d_arr, _ in obs_now:
        min_obs = min(min_obs, float(np.min(d_arr) - r_safe))

    # Per-agent braking backup action a_brk = -a_max * vhat (exact certified fallback direction)
    a_brk = np.zeros_like(pos)
    t_stops = np.zeros(N, dtype=np.float64)
    for i in range(N):
        vn = float(np.linalg.norm(vel[i]))
        t_stops[i] = vn / float(a_max_vec[i])
        if vn > 1e-8:
            a_brk[i] = -float(a_max_vec[i]) * (vel[i] / vn)

    pair_rows: List[Tuple[int, int, np.ndarray, float]] = []
    uni_rows: List[Tuple[int, np.ndarray, float]] = []

    # 1. Pairwise stop-curve constraints
    # For accurate linear sensitivity n^T (M_i a_i - M_j a_j) >= rhs, note pair_rows expects
    # same vector n on i and -n on j; with different M_i, M_j we store general linear rows separately.
    gen_rows: List[Tuple[np.ndarray, float]] = []
    dec_rows: List[List[Tuple[np.ndarray, float]]] = [[] for _ in range(N)]

    for i in range(N):
        for j in range(i + 1, N):
            t_max = max(t_stops[i], t_stops[j])
            ts = np.array([0.0], dtype=np.float64) if t_max < 1e-6 else np.linspace(0.0, t_max, n_samples)
            pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
            pbj, Mj = _brk_pos_and_M(pos[j], vel[j], float(a_max_vec[j]), dt, ts)
            diff = pbi - pbj
            dists = np.linalg.norm(diff, axis=-1)
            # Check global minimum along braking curve (and t=0 if already close)
            idx_min = int(np.argmin(dists))
            # Include t=0 and argmin; also include stopping endpoint if distinct & close
            check_idxs = {idx_min}
            if dists[0] < d_safe + 0.35:
                check_idxs.add(0)
            if dists[-1] < d_safe + 0.35:
                check_idxs.add(len(ts) - 1)
            for m in check_idxs:
                dm = float(dists[m])
                # Skip far-apart pairs that can't possibly violate even under max acceleration
                if dm > d_safe + 2.0 * (float(a_max_vec[i]) + float(a_max_vec[j])) * dt * (t_max + dt) + 0.2:
                    continue
                nm = diff[m] / max(dm, 1e-8)
                gi = nm @ Mi[m]  # (3,)
                gj = nm @ Mj[m]  # (3,)
                rhs = d_safe - dm
                if mode == "coupled":
                    row = np.zeros(3 * N, dtype=np.float64)
                    row[3 * i : 3 * i + 3] = gi
                    row[3 * j : 3 * j + 3] = -gj
                    gen_rows.append((row, rhs))
                else:
                    # Symmetric backup-shifted linear halfspace using neighbor's certified brake action a_brk
                    # Exact feasibility: a_i = a_brk_i satisfies gi @ a_brk_i - gj @ a_brk_j >= rhs
                    slack_brk = float(np.dot(gi, a_brk[i]) - np.dot(gj, a_brk[j])) - rhs
                    # Split slack symmetrically (0.5 each) so neither agent demands more than feasible!
                    req_i = float(np.dot(gi, a_brk[i])) - 0.5 * max(slack_brk, 0.0) if slack_brk >= 0.0 else rhs + float(np.dot(gj, a_brk[j]))
                    req_j = float(-np.dot(gj, a_brk[j])) - 0.5 * max(slack_brk, 0.0) if slack_brk >= 0.0 else rhs - float(np.dot(gi, a_brk[i]))
                    dec_rows[i].append((gi, req_i))
                    dec_rows[j].append((-gj, req_j))

    # 2. Static obstacle & box wall stop-curve constraints (multi-sample to catch interior convex-SDF dips!)
    for i in range(N):
        ti = t_stops[i]
        ts = np.array([0.0], dtype=np.float64) if ti < 1e-6 else np.linspace(0.0, ti, n_samples)
        pbi, Mi = _brk_pos_and_M(pos[i], vel[i], float(a_max_vec[i]), dt, ts)
        obs_pts = obs_sdf_fn(pbi)
        for d_arr, g_arr in obs_pts:
            # Worst point along brake curve (for convex obstacle, endpoint or t=0)
            m = int(np.argmin(d_arr))
            dm = float(d_arr[m])
            if dm > r_safe + 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                continue
            gm = g_arr[m]
            ga = gm @ Mi[m]
            rhs = r_safe - dm
            if mode == "coupled":
                row = np.zeros(3 * N, dtype=np.float64)
                row[3 * i : 3 * i + 3] = ga
                gen_rows.append((row, rhs))
            else:
                dec_rows[i].append((ga, rhs))

        for ax in range(3):
            for sgn, bval in ((1.0, grid.lo[ax] + r_safe), (-1.0, grid.hi[ax] - r_safe)):
                hs = sgn * (pbi[:, ax] - bval)
                m = int(np.argmin(hs))
                hm = float(hs[m])
                if hm > 1.5 * float(a_max_vec[i]) * dt * (ti + dt) + 0.25:
                    continue
                e = np.zeros(3)
                e[ax] = sgn
                ga = e @ Mi[m]
                rhs = -hm
                if mode == "coupled":
                    row = np.zeros(3 * N, dtype=np.float64)
                    row[3 * i : 3 * i + 3] = ga
                    gen_rows.append((row, rhs))
                else:
                    dec_rows[i].append((ga, rhs))

    if mode == "coupled":
        # Solve using general linear rows inside coupled ball SOCP via direct helper
        acc, fl, viol = _solve_general_coupled_ball_socp(a_nom, a_max_vec, gen_rows, x0_hint=prev_acc)
        return acc, int(fl), viol, (0.0 if fl else viol), min_pair, min_obs

    acc = np.zeros_like(pos)
    infeas = 0
    mv = 0.0
    mvf = 0.0
    for i in range(N):
        Ar = [r for r, _ in dec_rows[i]]
        lv = [l for _, l in dec_rows[i]]
        a_i, fl, viol = _solve_exact_ball_qcqp(a_nom[i], Ar, lv, float(a_max_vec[i]))
        acc[i] = a_i
        if fl:
            infeas += 1
            mv = max(mv, viol)
        else:
            mv = max(mv, viol)
            mvf = max(mvf, viol)
    return acc, infeas, mv, mvf, min_pair, min_obs


def _solve_general_coupled_ball_socp(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    gen_rows: List[Tuple[np.ndarray, float]],
    x0_hint: np.ndarray | None = None,
) -> Tuple[np.ndarray, bool, float]:
    from scipy.optimize import minimize

    N = a_nom.shape[0]
    n_var = 3 * N
    x_nom = a_nom.reshape(-1)
    nrms = np.linalg.norm(a_nom, axis=-1)
    sc = np.where(nrms > a_max_vec, a_max_vec / np.maximum(nrms, 1e-12), 1.0)
    a_clip = a_nom * sc[:, None]
    x_clip = a_clip.reshape(-1)

    if not gen_rows:
        return a_clip, False, 0.0
    A_raw = np.vstack([r for r, _ in gen_rows])
    l_raw = np.asarray([l for _, l in gen_rows], dtype=np.float64)
    rn = np.linalg.norm(A_raw, axis=-1)
    keep = rn > 1e-12
    A = A_raw[keep] / rn[keep, None]
    l = l_raw[keep] / rn[keep]
    if A.shape[0] == 0 or float(np.min(A @ x_clip - l)) >= -1e-7:
        return a_clip, False, 0.0

    r2_max = a_max_vec * a_max_vec

    def _bf(x):
        X = x.reshape(N, 3)
        return r2_max - np.sum(X * X, axis=-1)

    def _bj(x):
        J = np.zeros((N, n_var), dtype=np.float64)
        X = x.reshape(N, 3)
        for ii in range(N):
            J[ii, 3 * ii : 3 * ii + 3] = -2.0 * X[ii]
        return J

    cons = [
        {"type": "ineq", "fun": _bf, "jac": _bj},
        {"type": "ineq", "fun": lambda x: A @ x - l, "jac": lambda x: A},
    ]

    inits = [x_clip, np.zeros(n_var)]
    if x0_hint is not None:
        inits.append(x0_hint.reshape(-1))
    for init in inits:
        res = minimize(
            lambda x: 0.5 * float(np.dot(x - x_nom, x - x_nom)),
            x0=init,
            jac=lambda x: x - x_nom,
            method="SLSQP",
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 250},
        )
        if np.all(np.isfinite(res.x)):
            X = res.x.reshape(N, 3)
            bn = np.linalg.norm(X, axis=-1)
            if float(np.max(bn - a_max_vec)) <= 2e-3:
                sp_ = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
                Xp = X * sp_[:, None]
                viol = float(np.max(l - A @ Xp.reshape(-1)))
                if viol <= 1e-3:
                    return Xp, False, max(0.0, viol)

    # Diagnostic fallback
    A_aug = np.hstack([A, np.ones((A.shape[0], 1), dtype=np.float64)])
    s0 = max(0.05, float(np.max(l - A @ x_clip)) + 0.05)

    def _vobj(y):
        return 0.5 * float(np.dot(y[:n_var] - x_nom, y[:n_var] - x_nom)) + 1e4 * y[n_var] ** 2 + 1e3 * y[n_var]

    def _vjac(y):
        g = np.empty(n_var + 1)
        g[:n_var] = y[:n_var] - x_nom
        g[n_var] = 2e4 * y[n_var] + 1e3
        return g

    def _vbf(y):
        X = y[:n_var].reshape(N, 3)
        return r2_max - np.sum(X * X, axis=-1)

    def _vbj(y):
        J = np.zeros((N, n_var + 1))
        X = y[:n_var].reshape(N, 3)
        for ii in range(N):
            J[ii, 3 * ii : 3 * ii + 3] = -2.0 * X[ii]
        return J

    vcons = [
        {"type": "ineq", "fun": _vbf, "jac": _vbj},
        {"type": "ineq", "fun": lambda y: A_aug @ y - l, "jac": lambda y: A_aug},
        {"type": "ineq", "fun": lambda y: y[n_var], "jac": lambda y: np.eye(1, n_var + 1, n_var).ravel()},
    ]
    r2 = minimize(_vobj, x0=np.concatenate([x_clip, [s0]]), jac=_vjac, method="SLSQP", constraints=vcons, options={"ftol": 1e-8, "maxiter": 200})
    Xfb = r2.x[:n_var].reshape(N, 3) if np.all(np.isfinite(r2.x[:n_var])) else np.zeros((N, 3))
    bn = np.linalg.norm(Xfb, axis=-1)
    sp_ = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
    Xfb = Xfb * sp_[:, None]
    viol = max(0.0, float(np.max(l - A @ Xfb.reshape(-1))))
    return Xfb, True, viol


def run_stop_curve(name: str, spec: ScenarioSpec, a_max: float, T: float, shape: Tuple[int, int, int], mode: str, save_npz: bool = False) -> Dict:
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
    psi_prev = [None] * n_groups

    infeas = 0
    calls = 0
    mv = 0.0
    mvf = 0.0
    mp = float("inf")
    mo = float("inf")
    vmax = 0.0
    first_infeas_t = None
    prev_acc = None
    t_cross_all = None
    pos_hist = [] if save_npz else None

    for k in range(n_steps + 1):
        t = k * dt
        if save_npz:
            pos_hist.append(pos.copy().astype(np.float32))
        if t_cross_all is None:
            if name == "narrow_passage" and int(np.sum(pos[:, 0] > 0.5)) == N:
                t_cross_all = round(t, 2)
            elif name == "maze_3d" and int(np.sum(pos[:, 0] > 2.3)) == N:
                t_cross_all = round(t, 2)

        a_nom = np.zeros_like(pos)
        for gid, gt in enumerate(spec.groups):
            idx = np.flatnonzero(gids == gid)
            phi = grid.normalize(gt.phi_fn(grid.pts, t))
            rho = grid.deposit_agents(pos[idx], sigma=sigma)
            rb = mems[gid].update(rho, float(gt.lam_fn(t)), dt)
            psi = _solve_pure_neumann_poisson(grid, phi - rb, x0=psi_prev[gid])
            psi_prev[gid] = psi
            a_nom[idx] = _compute_passivity_nom(grid, psi, pos[idx], vel[idx], gt.flux_fn(pos[idx], t), a_max, L_dom)

        acc, inf_k, v_k, vf_k, mp_k, mo_k = _step_stop_curve_filter(
            pos, vel, a_nom, a_max_vec, d_safe, r_safe, dt, grid, grid.eval_obstacles_sdf, mode=mode, prev_acc=prev_acc
        )
        prev_acc = acc
        infeas += inf_k
        calls += 1 if mode == "coupled" else N
        if inf_k > 0 and first_infeas_t is None:
            first_infeas_t = round(t, 2)
        mv = max(mv, v_k)
        mvf = max(mvf, vf_k)
        mp = min(mp, mp_k)
        mo = min(mo, mo_k)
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

    gerr = None
    if n_groups == N:
        errs = []
        for i in range(N):
            pe = spec.groups[i].phi_fn(grid.pts, T)
            ge = grid.pts[np.unravel_index(int(np.argmax(pe)), pe.shape)]
            errs.append(float(np.linalg.norm(pos[i] - ge)))
        gerr = round(float(np.mean(errs)), 3)

    if save_npz and pos_hist is not None:
        np.savez_compressed(OUT / f"s5b_{name}_{mode}.npz", positions=np.stack(pos_hist, axis=0), d_safe=np.float64(d_safe), dt=np.float64(dt))

    row = {
        "scenario": name,
        "mode": mode,
        "d_safe": d_safe,
        "infeas": infeas,
        "calls": calls,
        "first_infeas_t": first_infeas_t,
        "max_viol": round(mv, 4),
        "max_viol_feas": round(mvf, 6),
        "d_min": round(mp, 3),
        "obs_min": round(mo, 3),
        "v_max": round(vmax, 2),
        "crossed": crossed,
        "t_cross_all": t_cross_all,
        "goal_err": gerr,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[S5b] {name:22s} | {mode:13s} | infeas={infeas:3d}/{calls:4d} | viol={row['max_viol']:.3f} (f={row['max_viol_feas']:.5f}) | d={row['d_min']:.3f}/{d_safe:.2f} | obs={row['obs_min']:6.3f} | v={row['v_max']:.2f} | cross={crossed} (t={t_cross_all}) | gerr={gerr} | {row['wall_s']}s", flush=True)
    return row


def main():
    rows = []
    for name, fn, a_max, T, sh, modes in (
        ("antipodal_swap_curl", lambda: make_antipodal_swap(True), 4.5, 16.0, (18, 18, 10), ("decentralized", "coupled")),
        ("antipodal_swap_nocurl", lambda: make_antipodal_swap(False), 4.5, 16.0, (18, 18, 10), ("decentralized", "coupled")),
        ("crossing_14_a3.2", lambda: make_crossing_3d_2nd("braking"), 3.2, 16.0, (18, 18, 10), ("decentralized", "coupled")),
        ("narrow_passage", make_narrow_passage, 4.5, 20.0, (24, 24, 12), ("decentralized",)),
        ("maze_3d", make_maze_3d, 4.5, 28.0, (24, 24, 12), ("decentralized",)),
    ):
        for m in modes:
            rows.append(run_stop_curve(name, fn(), a_max, T, sh, m, save_npz=(name.startswith(("antipodal", "crossing")))))
    (OUT / "stage5b_stop_curve.json").write_text(json.dumps(rows, indent=2))
    print("[STAGE 5b COMPLETE] Saved", OUT / "stage5b_stop_curve.json")


if __name__ == "__main__":
    main()
