"""Stage 3.3: Finite-radius local Gossip memory + Algebraic Connectivity lambda_2(L) CBF.

Two cleanly separated experiments under unified 2nd-order dynamics:
  3.3a  Local-communication Gossip ergodic search (lambda = 0) across R_comm in {2.5, 4.0, 6.0, inf}.
        Each UAV i tracks its own local visited-density belief rho_bar_i, depositing ONLY itself
        and averaging with neighbors within R_comm at each step.
  3.3b  Smooth algebraic connectivity CBF lambda_2(L(x)) >= eps added to 2nd-order braking CBF
        on a split-risk dual-group / wide-search task (comparing WITHOUT vs WITH lambda_2 CBF).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hg.cbf import CBFConfig, _BALL_NORMALS, _POLY_INSC, _solve_3d_projection_qp
from hg.field import CylinderObstacle, ForgettingMemory, Grid3D, compute_ergodic_energy
from hg.sim import _clip_norm, _sat_norm
from hg.tasks import make_ergodic_search

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stage33"
OUT.mkdir(parents=True, exist_ok=True)


def _graph_stats(pos: np.ndarray, r_comm: float) -> Tuple[float, int, np.ndarray]:
    """Return (avg_degree, n_connected_components, adjacency_bool)."""
    n = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist < r_comm) & (~np.eye(n, dtype=bool))
    avg_deg = float(np.mean(np.sum(adj, axis=1)))
    seen = np.zeros(n, dtype=bool)
    comps = 0
    for i in range(n):
        if seen[i]:
            continue
        comps += 1
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]):
                if not seen[v]:
                    seen[v] = True
                    stack.append(int(v))
    return avg_deg, comps, adj


def _smooth_lambda2_and_grad(pos: np.ndarray, r_c: float, w_s: float = 0.45) -> Tuple[float, np.ndarray]:
    """Differentiable proximity-graph algebraic connectivity lambda_2(L) and exact gradient wrt pos.

    w_ij(d) = 0.5 * (1 - tanh((d - r_c) / w_s))
    d(lambda_2)/d(p_i) = sum_j (v2_i - v2_j)^2 * (dw_ij/dd) * (p_i - p_j) / d
    """
    n = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    d_safe = np.maximum(d, 1e-8)

    z = (d - r_c) / w_s
    th = np.tanh(z)
    W = 0.5 * (1.0 - th)
    np.fill_diagonal(W, 0.0)
    dW_dd = -0.5 * (1.0 - th * th) / w_s
    np.fill_diagonal(dW_dd, 0.0)

    L = np.diag(np.sum(W, axis=1)) - W
    evals, evecs = np.linalg.eigh(L)
    lam2 = float(evals[1])
    v2 = evecs[:, 1]
    dv2 = (v2[:, None] - v2[None, :]) ** 2  # (N, N)
    coeff = dv2 * dW_dd / d_safe  # (N, N)
    grad = np.sum(coeff[:, :, None] * diff, axis=1)  # (N, 3)
    return lam2, grad


def _solve_2nd_cbf_with_conn(
    idx: int,
    pos: np.ndarray,
    vel: np.ndarray,
    v_des: np.ndarray,
    grid: Grid3D,
    cfg: CBFConfig,
    obs_sdf,
    lam2: float | None = None,
    grad_lam2: np.ndarray | None = None,
    lam2_eps: float = 0.35,
    conn_gain: float = 1.6,
) -> Tuple[np.ndarray, bool]:
    """2nd-order analytic braking CBF + optional smooth lambda_2(L) connectivity HOCBF."""
    p_i = pos[idx]
    v_i = vel[idx]
    a_nom = cfg.k_v * (v_des - v_i)
    A_rows: List[np.ndarray] = []
    l_vals: List[float] = []
    u_vals: List[float] = []

    a_pair_share = cfg.brk_pair_frac * cfg.a_max
    a_pair_tot = 2.0 * a_pair_share
    a_obs_brk = cfg.brk_obs_frac * cfg.a_max
    ab = cfg.brk_alpha

    # Pairwise collision braking
    diffs = p_i - pos
    dists = np.linalg.norm(diffs, axis=-1)
    for j in range(pos.shape[0]):
        if j == idx:
            continue
        d = float(dists[j])
        if d < cfg.interact_radius:
            n = diffs[j] / max(d, 1e-8)
            vc = float(-np.dot(n, v_i - vel[j]))
            if vc > 1e-4:
                h_brk = (d - cfg.d_safe) - (vc * vc) / (2.0 * a_pair_tot)
                A_rows.append(n)
                l_vals.append(a_pair_share - 0.5 * ab * a_pair_tot * h_brk / vc)
                u_vals.append(np.inf)
            elif d < cfg.d_safe:
                A_rows.append(n)
                l_vals.append(0.0)
                u_vals.append(np.inf)

    # Static obstacles braking
    for d_arr, g_arr in obs_sdf:
        d_obs = float(d_arr[idx])
        h_obs = d_obs - cfg.r_safe
        if d_obs < cfg.obs_margin_filter:
            g = g_arr[idx]
            vc = float(-np.dot(g, v_i))
            if vc > 1e-4:
                h_brk = h_obs - (vc * vc) / (2.0 * a_obs_brk)
                A_rows.append(g)
                l_vals.append(a_obs_brk - ab * a_obs_brk * h_brk / vc)
                u_vals.append(np.inf)
            elif h_obs < 0.0:
                A_rows.append(g)
                l_vals.append(0.0)
                u_vals.append(np.inf)

    # Workspace walls braking
    for ax in range(3):
        for sgn, h_w in ((1.0, float(p_i[ax] - (grid.lo[ax] + cfg.r_safe))), (-1.0, float((grid.hi[ax] - cfg.r_safe) - p_i[ax]))):
            e = np.zeros(3)
            e[ax] = sgn
            vc = -sgn * float(v_i[ax])
            if vc > 1e-4:
                h_brk = h_w - (vc * vc) / (2.0 * a_obs_brk)
                A_rows.append(e)
                l_vals.append(a_obs_brk - ab * a_obs_brk * h_brk / vc)
                u_vals.append(np.inf)
            elif h_w < 0.0:
                A_rows.append(e)
                l_vals.append(0.0)
                u_vals.append(np.inf)

    # Optional algebraic connectivity lambda_2(L) >= eps (2nd-order linear share)
    if lam2 is not None and grad_lam2 is not None:
        g_i = grad_lam2[idx]
        gn = float(np.linalg.norm(g_i))
        if gn > 1e-6:
            # Global h = lam2 - eps; hdot = sum_k g_k^T v_k; share proportional to 1/N
            # Approximate per-agent share: g_i^T a_i >= -2*conn_gain*(g_i^T v_i) - (conn_gain^2)*(lam2 - eps)/N_eff
            h_c = lam2 - lam2_eps
            # Weight share by gradient magnitude share so inactive agents don't carry dead burden
            g_sq_sum = float(np.sum(grad_lam2 * grad_lam2)) + 1e-9
            w_share = float(np.dot(g_i, g_i)) / g_sq_sum
            A_rows.append(g_i)
            l_vals.append(-2.0 * conn_gain * float(np.dot(g_i, v_i)) - (conn_gain * conn_gain) * w_share * h_c)
            u_vals.append(np.inf)

    hard_count = len(A_rows)
    for nv in _BALL_NORMALS:
        A_rows.append(nv)
        l_vals.append(-np.inf)
        u_vals.append(cfg.a_max * _POLY_INSC)

    a_star, infeas, _, _ = _solve_3d_projection_qp(a_nom, A_rows, l_vals, u_vals, cfg.a_max, hard_count)
    return a_star, infeas


def run_gossip_sweep() -> List[Dict]:
    """3.3a: Ergodic search (lambda=0) with finite R_comm local-Gossip memory averaging."""
    rows = []
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)  # compact 3D grid so N=12 local PDE solves run fast
    spec.T = 20.0
    spec.dt = 0.05
    spec.cbf.dynamics = "second_order"
    spec.cbf.cbf_form = "braking"
    spec.cbf.a_max = 4.5
    spec.cbf.u_max = 3.0
    spec.cbf.k_v = 2.5

    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    gtask = spec.groups[0]
    phi_tilde = grid.normalize(gtask.phi_fn(grid.pts, 0.0))
    vol_scale = grid.n_free * grid.dV
    N = spec.init_positions.shape[0]
    n_steps = int(round(spec.T / spec.dt))

    for R_comm in (2.5, 4.0, 6.0, float("inf")):
        t0 = time.perf_counter()
        pos = spec.init_positions.copy()
        vel = np.zeros_like(pos)
        global_mem = ForgettingMemory(grid)
        local_mems = [ForgettingMemory(grid) for _ in range(N)]
        psi_local_prev = [None] * N
        psi_global_prev = None

        E_global_hist = []
        t_hist = []
        deg_hist = []
        comp_hist = []
        infeas = 0
        min_pair = float("inf")
        min_obs = float("inf")
        oracle = not np.isfinite(R_comm)

        for k in range(n_steps + 1):
            t = k * spec.dt
            # True global coverage error (evaluation oracle only)
            rho_glob = grid.deposit_agents(pos, sigma=gtask.sigma)
            rb_glob = global_mem.update(rho_glob, 0.0, spec.dt)
            psi_g = grid.solve_potential(phi_tilde - rb_glob, kappa=gtask.kappa, D=gtask.D, x0=psi_global_prev)
            psi_global_prev = psi_g
            E_glob = compute_ergodic_energy(grid, phi_tilde, rb_glob, psi_g)

            if oracle:
                avg_deg, n_comp, adj = N - 1.0, 1, np.ones((N, N), dtype=bool)
                np.fill_diagonal(adj, False)
                grad_g = grid.gradient_grid(psi_g)
                v_des = _clip_norm(_sat_norm((gtask.k_f * vol_scale) * grid.sample_vector_field(grad_g, pos), spec.cbf.u_max), spec.cbf.u_max)
            else:
                avg_deg, n_comp, adj = _graph_stats(pos, R_comm)
                # Step 1: Each UAV updates its OWN local memory using ONLY its own footprint
                for i in range(N):
                    rho_i = grid.deposit_agents(pos[i : i + 1], sigma=gtask.sigma)
                    local_mems[i].update(rho_i, 0.0, spec.dt)
                # Step 2: One-hop synchronous Gossip averaging over R_comm neighbors
                new_rbs = []
                for i in range(N):
                    nbrs = np.flatnonzero(adj[i])
                    acc_rb = local_mems[i].rho_bar.copy()
                    for j in nbrs:
                        acc_rb += local_mems[j].rho_bar
                    new_rbs.append(acc_rb / float(1 + nbrs.size))
                for i in range(N):
                    local_mems[i].rho_bar = new_rbs[i]

                # Step 3: Each UAV solves its own local Screened-Poisson potential
                v_des = np.zeros_like(pos)
                for i in range(N):
                    psi_i = grid.solve_potential(phi_tilde - local_mems[i].rho_bar, kappa=gtask.kappa, D=gtask.D, x0=psi_local_prev[i])
                    psi_local_prev[i] = psi_i
                    gi = grid.gradient_grid(psi_i)
                    gs = grid.sample_vector_field(gi, pos[i : i + 1])[0]
                    v_des[i] = _clip_norm(_sat_norm((gtask.k_f * vol_scale) * gs, spec.cbf.u_max), spec.cbf.u_max)

            obs_sdf = grid.eval_obstacles_sdf(pos)
            acc = np.zeros_like(pos)
            for i in range(N):
                a_i, inf_i = _solve_2nd_cbf_with_conn(i, pos, vel, v_des[i], grid, spec.cbf, obs_sdf)
                acc[i] = a_i
                if inf_i:
                    infeas += 1
                for j in range(i + 1, N):
                    min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
                for d_arr, _ in obs_sdf:
                    min_obs = min(min_obs, float(d_arr[i] - spec.cbf.r_safe))

            t_hist.append(t)
            E_global_hist.append(E_glob)
            deg_hist.append(avg_deg)
            comp_hist.append(n_comp)
            if k < n_steps:
                v_next = vel + spec.dt * acc
                pos = pos + spec.dt * vel + 0.5 * (spec.dt ** 2) * acc
                vel = v_next

        tag = "global" if oracle else f"R{R_comm:.1f}"
        row = {
            "tag": tag,
            "R_comm": None if oracle else R_comm,
            "E_init": round(float(E_global_hist[0]), 5),
            "E_final": round(float(E_global_hist[-1]), 5),
            "E_min": round(float(np.min(E_global_hist)), 5),
            "avg_deg": round(float(np.mean(deg_hist)), 2),
            "max_comps": int(np.max(comp_hist)),
            "mean_comps": round(float(np.mean(comp_hist)), 2),
            "qp_infeas": infeas,
            "d_min": round(min_pair, 3),
            "obs_min": round(min_obs, 3),
            "wall_s": round(time.perf_counter() - t0, 2),
            "t": t_hist,
            "E_hist": E_global_hist,
        }
        rows.append(row)
        print(f"[3.3a] {tag:6s} | E: {row['E_init']:.5f}->{row['E_final']:.5f} | deg={row['avg_deg']:4.1f} | comps max/mean={row['max_comps']}/{row['mean_comps']:.2f} | infeas={infeas} | d_min={row['d_min']:.2f} | {row['wall_s']:.1f}s", flush=True)
    return rows


def run_connectivity_cbf_ablation() -> List[Dict]:
    """3.3b: Compare 2nd-order ergodic search WITH vs WITHOUT lambda_2(L) >= eps CBF."""
    spec = make_ergodic_search()
    spec.shape = (18, 18, 10)
    spec.T = 20.0
    spec.dt = 0.05
    spec.cbf.dynamics = "second_order"
    spec.cbf.cbf_form = "braking"
    spec.cbf.a_max = 4.5
    spec.cbf.u_max = 3.0
    spec.cbf.k_v = 2.5

    grid = Grid3D(bounds=spec.bounds, shape=spec.shape, obstacles=spec.obstacles)
    gtask = spec.groups[0]
    phi_tilde = grid.normalize(gtask.phi_fn(grid.pts, 0.0))
    vol_scale = grid.n_free * grid.dV
    N = spec.init_positions.shape[0]
    n_steps = int(round(spec.T / spec.dt))
    r_comm = 3.8
    lam2_eps = 0.35

    rows = []
    for use_conn in (False, True):
        t0 = time.perf_counter()
        pos = spec.init_positions.copy()
        vel = np.zeros_like(pos)
        mem = ForgettingMemory(grid)
        psi_prev = None
        infeas = 0
        min_pair = float("inf")
        min_obs = float("inf")
        lam2_hist = []
        comp_hist = []
        E_hist = []
        t_hist = []

        for k in range(n_steps + 1):
            t = k * spec.dt
            rho = grid.deposit_agents(pos, sigma=gtask.sigma)
            rb = mem.update(rho, 0.0, spec.dt)
            psi = grid.solve_potential(phi_tilde - rb, kappa=gtask.kappa, D=gtask.D, x0=psi_prev)
            psi_prev = psi
            grad_psi = grid.gradient_grid(psi)
            E_val = compute_ergodic_energy(grid, phi_tilde, rb, psi)
            v_des = _clip_norm(_sat_norm((gtask.k_f * vol_scale) * grid.sample_vector_field(grad_psi, pos), spec.cbf.u_max), spec.cbf.u_max)

            lam2, g_lam2 = _smooth_lambda2_and_grad(pos, r_c=r_comm * 0.88, w_s=0.45)
            _, n_comp, _ = _graph_stats(pos, r_comm)
            obs_sdf = grid.eval_obstacles_sdf(pos)

            acc = np.zeros_like(pos)
            for i in range(N):
                a_i, inf_i = _solve_2nd_cbf_with_conn(
                    i, pos, vel, v_des[i], grid, spec.cbf, obs_sdf,
                    lam2=lam2 if use_conn else None,
                    grad_lam2=g_lam2 if use_conn else None,
                    lam2_eps=lam2_eps,
                    conn_gain=1.6,
                )
                acc[i] = a_i
                if inf_i:
                    infeas += 1
                for j in range(i + 1, N):
                    min_pair = min(min_pair, float(np.linalg.norm(pos[i] - pos[j])))
                for d_arr, _ in obs_sdf:
                    min_obs = min(min_obs, float(d_arr[i] - spec.cbf.r_safe))

            t_hist.append(t)
            lam2_hist.append(lam2)
            comp_hist.append(n_comp)
            E_hist.append(E_val)
            if k < n_steps:
                v_next = vel + spec.dt * acc
                pos = pos + spec.dt * vel + 0.5 * (spec.dt ** 2) * acc
                vel = v_next

        tag = "with_lambda2_cbf" if use_conn else "no_conn_cbf"
        row = {
            "tag": tag,
            "use_conn": use_conn,
            "r_comm": r_comm,
            "lam2_eps": lam2_eps,
            "lam2_min": round(float(np.min(lam2_hist)), 3),
            "lam2_final": round(float(lam2_hist[-1]), 3),
            "max_comps": int(np.max(comp_hist)),
            "pct_connected": round(100.0 * float(np.mean(np.array(comp_hist) == 1)), 1),
            "E_final": round(float(E_hist[-1]), 5),
            "qp_infeas": infeas,
            "d_min": round(min_pair, 3),
            "obs_min": round(min_obs, 3),
            "wall_s": round(time.perf_counter() - t0, 2),
            "t": t_hist,
            "lam2_hist": lam2_hist,
            "E_hist": E_hist,
        }
        rows.append(row)
        print(f"[3.3b] {tag:16s} | lam2 min={row['lam2_min']:.3f} | connected={row['pct_connected']:5.1f}% (max_comps={row['max_comps']}) | E={row['E_final']:.5f} | infeas={infeas} | d_min={row['d_min']:.2f} | obs={row['obs_min']:.2f}", flush=True)
    return rows


def main():
    gossip = run_gossip_sweep()
    conn = run_connectivity_cbf_ablation()

    compact = {
        "gossip": [{k: v for k, v in r.items() if k not in ("t", "E_hist")} for r in gossip],
        "connectivity": [{k: v for k, v in r.items() if k not in ("t", "lam2_hist", "E_hist")} for r in conn],
    }
    (OUT / "stage33_summary.json").write_text(json.dumps(compact, indent=2))

    # Minimal 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), dpi=150, facecolor="#F5F4EF")
    cols = ["#CF4E6E", "#D9722A", "#3B58CC", "#1D9477"]
    for r, c in zip(gossip, cols):
        lbl = f"R_comm={r['R_comm']:.1f}m" if r["R_comm"] is not None else "Global (∞)"
        axes[0].plot(r["t"], r["E_hist"], lw=1.9, color=c, label=lbl)
    axes[0].set_title("3.3a  Local Gossip Memory", fontsize=10, fontweight="bold", color="#1B2130")
    axes[0].set_ylabel("Global ergodic error E", fontsize=9)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)

    for r, c in zip(conn, ["#68738A", "#3B58CC"]):
        lbl = r"with $\lambda_2$ CBF" if r["use_conn"] else "no conn CBF"
        axes[1].plot(r["t"], r["lam2_hist"], lw=2.0, color=c, label=lbl)
    axes[1].axhline(conn[0]["lam2_eps"], color="#CF4E6E", ls="--", lw=1.0, label=r"$\varepsilon = 0.35$")
    axes[1].set_title("3.3b  Algebraic Connectivity CBF", fontsize=10, fontweight="bold", color="#1B2130")
    axes[1].set_ylabel(r"Smooth $\lambda_2(L)$", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.set_facecolor("#F5F4EF")
        ax.grid(True, color="#D5DAE4", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("t (s)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "stage33_gossip_and_conn.png", facecolor="#F5F4EF", dpi=150)
    plt.close(fig)
    print("[3.3 COMPLETE] Saved", OUT / "stage33_summary.json")


if __name__ == "__main__":
    main()
