"""Native C quadratic-objective SOCP backend powered by QOCO (BSD-3-Clause, ANSI-C, library-free).

Solves:
    min  0.5 * sum_i ||a_i - a_nom_i||_2^2
    s.t. A a >= l                       (linear safety halfspaces)
         ||a_i||_2 <= a_max_i           (exact Euclidean ball second-order cones)

QOCO standard form:
    min  0.5 * x^T P x + c^T x
    s.t. G x + s = h,   s in R_+^l x Q^{q_0} x ... x Q^{q_{N-1}}.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import qoco
import scipy.sparse as sp


def _build_ball_cone_blocks(n_agents: int, n_vars: int, a_max_vec: np.ndarray) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Build conic rows for ||x[3i:3i+3]||_2 <= a_max_vec[i] in QOCO's G x + s = h form."""
    rows = np.empty(3 * n_agents, dtype=np.int32)
    cols = np.empty(3 * n_agents, dtype=np.int32)
    vals = np.full(3 * n_agents, -1.0, dtype=np.float64)
    h_soc = np.zeros(4 * n_agents, dtype=np.float64)
    for i in range(n_agents):
        base = 4 * i
        h_soc[base] = float(a_max_vec[i])
        rows[3 * i : 3 * i + 3] = [base + 1, base + 2, base + 3]
        cols[3 * i : 3 * i + 3] = [3 * i, 3 * i + 1, 3 * i + 2]
    G_soc = sp.csc_matrix((vals, (rows, cols)), shape=(4 * n_agents, n_vars))
    q_dims = np.full(n_agents, 4, dtype=np.int64)
    return G_soc, h_soc, q_dims


def solve_coupled_ball_socp_qoco(
    a_nom: np.ndarray,
    a_max_vec: np.ndarray,
    gen_rows: List[Tuple[np.ndarray, float]],
) -> Tuple[np.ndarray, bool, float, int]:
    """Solve coupled 3N-variable quadratic-objective SOCP natively in C via QOCO.

    Returns (acc, is_infeasible, max_norm_viol, total_qoco_iters).
    """
    N = a_nom.shape[0]
    n_var = 3 * N
    x_nom = a_nom.reshape(-1)
    nrms = np.linalg.norm(a_nom, axis=-1)
    sc = np.where(nrms > a_max_vec, a_max_vec / np.maximum(nrms, 1e-12), 1.0)
    a_clip = a_nom * sc[:, None]
    x_clip = a_clip.reshape(-1)

    if not gen_rows:
        return a_clip, False, 0.0, 0

    A_raw = np.vstack([r for r, _ in gen_rows])
    l_raw = np.asarray([lv for _, lv in gen_rows], dtype=np.float64)
    rn = np.linalg.norm(A_raw, axis=-1)
    keep = rn > 1e-12
    A = A_raw[keep] / rn[keep, None]
    l = l_raw[keep] / rn[keep]
    m_lin = A.shape[0]
    if m_lin == 0 or float(np.min(A @ x_clip - l)) >= -1e-7:
        return a_clip, False, 0.0, 0

    # Primary exact SOCP: G_lin = -A, h_lin = -l so s_lin = A x - l >= 0
    P = sp.eye(n_var, format="csc", dtype=np.float64)
    c = -x_nom.copy()
    G_soc, h_soc, q_dims = _build_ball_cone_blocks(N, n_var, a_max_vec)
    G = sp.vstack([sp.csc_matrix(-A), G_soc], format="csc")
    h = np.concatenate([-l, h_soc])

    solver = qoco.QOCO()
    solver.setup(
        n=n_var,
        m=G.shape[0],
        p=0,
        P=P,
        c=c,
        A=None,
        b=None,
        G=G,
        h=h,
        l=m_lin,
        nsoc=N,
        q=q_dims,
        verbose=False,
    )
    res = solver.solve()
    iters = int(res.iters) if res.iters is not None else 0

    if res.status in ("QOCO_SOLVED", "QOCO_SOLVED_INACCURATE") and res.x is not None and np.all(np.isfinite(res.x)):
        X = np.asarray(res.x, dtype=np.float64).reshape(N, 3)
        bn = np.linalg.norm(X, axis=-1)
        if float(np.max(bn - a_max_vec)) <= 1e-3:
            sp_ = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
            Xp = X * sp_[:, None]
            viol = float(np.max(l - A @ Xp.reshape(-1)))
            if viol <= 1e-3:
                return Xp, False, max(0.0, viol), iters

    # Truly infeasible: solve least-slack diagnostic SOCP strictly inside ||a_i|| <= a_max_i via QOCO
    n_aug = n_var + 1
    p_diag = np.ones(n_aug, dtype=np.float64)
    p_diag[n_var] = 2e4
    P_aug = sp.diags(p_diag, format="csc")
    c_aug = np.concatenate([-x_nom, [1e3]])
    # A x + s >= l <=> [-A, -1] y + slack = -l; plus s >= 0 <=> [0, -1] y + slack = 0
    A_s = np.hstack([-A, -np.ones((m_lin, 1), dtype=np.float64)])
    s_nonneg = np.zeros((1, n_aug), dtype=np.float64)
    s_nonneg[0, n_var] = -1.0
    G_soc_aug, h_soc_aug, q_dims_aug = _build_ball_cone_blocks(N, n_aug, a_max_vec)
    G_aug = sp.vstack([sp.csc_matrix(A_s), sp.csc_matrix(s_nonneg), G_soc_aug], format="csc")
    h_aug = np.concatenate([-l, [0.0], h_soc_aug])

    s2 = qoco.QOCO()
    s2.setup(
        n=n_aug,
        m=G_aug.shape[0],
        p=0,
        P=P_aug,
        c=c_aug,
        A=None,
        b=None,
        G=G_aug,
        h=h_aug,
        l=m_lin + 1,
        nsoc=N,
        q=q_dims_aug,
        verbose=False,
    )
    r2 = s2.solve()
    iters += int(r2.iters) if r2.iters is not None else 0
    if r2.x is not None and np.all(np.isfinite(r2.x[:n_var])):
        Xfb = np.asarray(r2.x[:n_var], dtype=np.float64).reshape(N, 3)
    else:
        Xfb = np.zeros((N, 3), dtype=np.float64)
    bn = np.linalg.norm(Xfb, axis=-1)
    sp_ = np.where(bn > a_max_vec, a_max_vec / np.maximum(bn, 1e-12), 1.0)
    Xfb = Xfb * sp_[:, None]
    viol = max(0.0, float(np.max(l - A @ Xfb.reshape(-1))))
    return Xfb, True, viol, iters


def solve_local_ball_socp_qoco(
    a_nom: np.ndarray,
    A_rows: List[np.ndarray],
    l_vals: List[float],
    a_max: float,
) -> Tuple[np.ndarray, bool, float]:
    """Solve single-agent 3-variable local ball + linear halfspace SOCP in C via QOCO."""
    if not A_rows:
        nrm = float(np.linalg.norm(a_nom))
        return (a_nom if nrm <= a_max else a_nom * (a_max / nrm)), False, 0.0
    gen = [(r, lv) for r, lv in zip(A_rows, l_vals)]
    X, fl, viol, _ = solve_coupled_ball_socp_qoco(a_nom[None, :], np.array([a_max], dtype=np.float64), gen)
    return X[0], fl, viol
