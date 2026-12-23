"""3D free-space grid, SDF obstacles, forgetting density, and Screened-Poisson solver.

Core equations:
    Z_dot = 1 - lambda(t) * Z,   Z(0) = 0
    rho_bar^k = (1 - eta_k) * rho_bar^{k-1} + eta_k * rho^k,   eta_k = dt / (Z^{k-1} + dt)
    (kappa * I - D * Delta) * psi = phi_tilde - rho_bar    with d_n psi = 0 on dOmega_free
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class BoxObstacle:
    """Axis-aligned box obstacle defined by min and max corners (x, y, z)."""

    lo: Tuple[float, float, float]
    hi: Tuple[float, float, float]
    rounding: float = 0.08  # gentle rounding for smooth SDF gradient

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        """Signed distance (positive outside, negative inside) for pts shape (..., 3)."""
        lo = np.asarray(self.lo, dtype=np.float64)
        hi = np.asarray(self.hi, dtype=np.float64)
        center = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo) - self.rounding, 1e-4)
        q = np.abs(pts - center) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside - self.rounding

    def sdf_and_grad(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact signed distance and outward unit gradient for pts shape (..., 3)."""
        lo = np.asarray(self.lo, dtype=np.float64)
        hi = np.asarray(self.hi, dtype=np.float64)
        center = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo) - self.rounding, 1e-4)
        rel = pts - center
        sgn = np.where(rel >= 0.0, 1.0, -1.0)
        q = np.abs(rel) - half
        q_pos = np.maximum(q, 0.0)
        out_norm = np.linalg.norm(q_pos, axis=-1)
        outside_mask = out_norm > 1e-9

        grad = np.zeros_like(pts, dtype=np.float64)
        # Outside: gradient along q_pos * sign
        if np.any(outside_mask):
            g_out = q_pos[outside_mask] * sgn[outside_mask]
            grad[outside_mask] = g_out / out_norm[outside_mask, None]
        # Inside: along dominant face normal
        inside_mask = ~outside_mask
        if np.any(inside_mask):
            qi = q[inside_mask]
            si = sgn[inside_mask]
            idx = np.argmax(qi, axis=-1)
            gi = np.zeros_like(qi)
            gi[np.arange(qi.shape[0]), idx] = si[np.arange(qi.shape[0]), idx]
            grad[inside_mask] = gi

        d = out_norm + np.minimum(np.max(q, axis=-1), 0.0) - self.rounding
        return d, grad


@dataclass
class CylinderObstacle:
    """Vertical cylinder obstacle centered at (cx, cy) from z_lo to z_hi."""

    cx: float
    cy: float
    radius: float
    z_lo: float = -1.0
    z_hi: float = 10.0

    def sdf_and_grad(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dx = pts[..., 0] - self.cx
        dy = pts[..., 1] - self.cy
        r = np.hypot(dx, dy)
        d_rad = r - self.radius
        zc = 0.5 * (self.z_lo + self.z_hi)
        zh = 0.5 * (self.z_hi - self.z_lo)
        dz = pts[..., 2] - zc
        d_z = np.abs(dz) - zh

        # Combined capped-cylinder SDF
        qr = np.maximum(d_rad, 0.0)
        qz = np.maximum(d_z, 0.0)
        out = np.hypot(qr, qz)
        ins = np.minimum(np.maximum(d_rad, d_z), 0.0)
        d = out + ins

        r_safe = np.maximum(r, 1e-8)
        ux = dx / r_safe
        uy = dy / r_safe
        uz = np.where(dz >= 0.0, 1.0, -1.0)

        grad = np.zeros_like(pts, dtype=np.float64)
        out_mask = out > 1e-9
        if np.any(out_mask):
            inv = 1.0 / out[out_mask]
            grad[out_mask, 0] = qr[out_mask] * ux[out_mask] * inv
            grad[out_mask, 1] = qr[out_mask] * uy[out_mask] * inv
            grad[out_mask, 2] = qz[out_mask] * uz[out_mask] * inv
        in_mask = ~out_mask
        if np.any(in_mask):
            use_r = d_rad[in_mask] >= d_z[in_mask]
            gi = np.zeros((np.sum(in_mask), 3), dtype=np.float64)
            gi[use_r, 0] = ux[in_mask][use_r]
            gi[use_r, 1] = uy[in_mask][use_r]
            gi[~use_r, 2] = uz[in_mask][~use_r]
            grad[in_mask] = gi
        return d, grad

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        return self.sdf_and_grad(pts)[0]


Obstacle = BoxObstacle | CylinderObstacle


class Grid3D:
    """Isotropic 3D voxel grid with exact masked-Neumann Screened-Poisson solver."""

    def __init__(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        shape: Tuple[int, int, int] = (30, 30, 16),
        obstacles: Optional[List[Obstacle]] = None,
        obstacle_pad: float = 0.0,
    ) -> None:
        self.bounds = bounds
        self.nx, self.ny, self.nz = shape
        self.obstacles: List[Obstacle] = list(obstacles or [])

        (x0, x1), (y0, y1), (z0, z1) = bounds
        self.lo = np.array([x0, y0, z0], dtype=np.float64)
        self.hi = np.array([x1, y1, z1], dtype=np.float64)

        self.dx = (x1 - x0) / self.nx
        self.dy = (y1 - y0) / self.ny
        self.dz = (z1 - z0) / self.nz
        self.dV = self.dx * self.dy * self.dz

        self.xs = np.linspace(x0 + 0.5 * self.dx, x1 - 0.5 * self.dx, self.nx)
        self.ys = np.linspace(y0 + 0.5 * self.dy, y1 - 0.5 * self.dy, self.ny)
        self.zs = np.linspace(z0 + 0.5 * self.dz, z1 - 0.5 * self.dz, self.nz)
        X, Y, Z = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        self.pts = np.stack([X, Y, Z], axis=-1)  # (nx, ny, nz, 3)

        # Free-space mask on voxels
        self.free = np.ones(shape, dtype=bool)
        for obs in self.obstacles:
            self.free &= obs.sdf(self.pts) > obstacle_pad
        if not np.any(self.free):
            raise ValueError("Free space is empty!")

        self.free_idx = np.flatnonzero(self.free)
        self.n_free = int(self.free_idx.size)
        self.node_id = np.full(shape, -1, dtype=np.int32)
        self.node_id[self.free] = np.arange(self.n_free, dtype=np.int32)
        self.free_pts = self.pts[self.free]  # (n_free, 3)

        # Prebuild symmetric positive semi-definite 7-point Neumann Laplacian on free voxels
        self._L = self._build_neumann_laplacian()
        # Cache factorized/preconditioned operator per (kappa, D)
        self._op_cache = {}
        self._grad_cache_psi: Optional[np.ndarray] = None

    def _build_neumann_laplacian(self) -> sp.csr_matrix:
        """Assemble discrete (-Delta) with zero-flux Neumann BCs on all missing faces."""
        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []
        diag = np.zeros(self.n_free, dtype=np.float64)

        nid = self.node_id
        for axis, step in ((0, self.dx), (1, self.dy), (2, self.dz)):
            w = 1.0 / (step * step)
            sl_a = [slice(None)] * 3
            sl_b = [slice(None)] * 3
            sl_a[axis] = slice(0, -1)
            sl_b[axis] = slice(1, None)
            a = nid[tuple(sl_a)]
            b = nid[tuple(sl_b)]
            valid = (a >= 0) & (b >= 0)
            va = a[valid]
            vb = b[valid]
            if va.size == 0:
                continue
            ww = np.full(va.size, -w, dtype=np.float64)
            rows.extend([va, vb])
            cols.extend([vb, va])
            vals.extend([ww, ww])
            np.add.at(diag, va, w)
            np.add.at(diag, vb, w)

        ar = np.arange(self.n_free, dtype=np.int32)
        rows.append(ar)
        cols.append(ar)
        vals.append(diag)

        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_free, self.n_free),
        )

    def _get_operator(self, kappa: float, D: float):
        key = (round(float(kappa), 10), round(float(D), 10))
        if key not in self._op_cache:
            A = (kappa * sp.eye(self.n_free, format="csr") + D * self._L).tocsc()
            # 3D sparse LU has heavy fill-in; warm-started Jacobi-CG is instant to set up
            # and converges in a few iterations because psi varies smoothly between steps.
            if self.n_free <= 2500:
                lu = spla.splu(A)
                self._op_cache[key] = ("lu", lu, A)
            else:
                inv_diag = 1.0 / np.maximum(A.diagonal(), 1e-12)
                M = spla.LinearOperator(A.shape, matvec=lambda v: inv_diag * v)
                self._op_cache[key] = ("cg", M, A)
        return self._op_cache[key]

    def normalize(self, field: np.ndarray) -> np.ndarray:
        """Mask to free space and normalize discrete integral sum(field * dV) = 1."""
        out = np.zeros_like(field, dtype=np.float64)
        f = np.maximum(field[self.free], 0.0)
        mass = float(np.sum(f) * self.dV)
        if mass <= 1e-15:
            out[self.free] = 1.0 / (self.n_free * self.dV)
        else:
            out[self.free] = f / mass
        return out

    def deposit_agents(self, positions: np.ndarray, sigma: float = 0.65) -> np.ndarray:
        """Normalized instantaneous Gaussian occupancy density rho(q, t) on free voxels."""
        if positions.shape[0] == 0:
            rho = np.zeros(self.free.shape, dtype=np.float64)
            rho[self.free] = 1.0 / (self.n_free * self.dV)
            return rho

        inv2s2 = 1.0 / (2.0 * sigma * sigma)
        accum = np.zeros(self.n_free, dtype=np.float64)
        fp = self.free_pts
        for p in positions:
            d2 = np.sum((fp - p) ** 2, axis=-1)
            k = np.exp(-d2 * inv2s2)
            s = float(np.sum(k) * self.dV)
            if s > 1e-15:
                accum += k / s
        accum /= float(positions.shape[0])
        rho = np.zeros(self.free.shape, dtype=np.float64)
        rho[self.free] = accum
        return rho

    def solve_potential(
        self,
        rhs_free_density: np.ndarray,
        kappa: float = 0.15,
        D: float = 2.0,
        x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve (kappa - D * Delta) * psi = rhs with d_n psi = 0."""
        b = rhs_free_density[self.free]
        kind, solver, A = self._get_operator(kappa, D)
        if kind == "lu":
            x = solver.solve(b)
        else:
            init = x0[self.free] if x0 is not None else None
            x, _ = spla.cg(A, b, x0=init, rtol=1e-4, atol=1e-7, maxiter=160, M=solver)
        psi = np.zeros(self.free.shape, dtype=np.float64)
        psi[self.free] = x
        return psi

    def gradient_grid(self, psi: np.ndarray) -> np.ndarray:
        """Obstacle-aware finite-difference gradient on grid, shape (nx, ny, nz, 3)."""
        grad = np.zeros(self.free.shape + (3,), dtype=np.float64)
        free = self.free
        for axis, step in ((0, self.dx), (1, self.dy), (2, self.dz)):
            g = np.zeros(self.free.shape, dtype=np.float64)
            n = self.free.shape[axis]
            for i in range(n):
                sl_c = [slice(None)] * 3
                sl_c[axis] = i
                tc = tuple(sl_c)
                fc = free[tc]
                pc = psi[tc]

                has_m = i > 0
                has_p = i < n - 1
                if has_m:
                    sl_m = [slice(None)] * 3
                    sl_m[axis] = i - 1
                    tm = tuple(sl_m)
                    fm = free[tm]
                    pm = psi[tm]
                else:
                    fm = np.zeros_like(fc, dtype=bool)
                    pm = pc
                if has_p:
                    sl_p = [slice(None)] * 3
                    sl_p[axis] = i + 1
                    tp = tuple(sl_p)
                    fp_m = free[tp]
                    pp = psi[tp]
                else:
                    fp_m = np.zeros_like(fc, dtype=bool)
                    pp = pc

                both = fc & fm & fp_m
                only_p = fc & (~fm) & fp_m
                only_m = fc & fm & (~fp_m)
                gi = np.zeros_like(pc)
                gi[both] = (pp[both] - pm[both]) / (2.0 * step)
                gi[only_p] = (pp[only_p] - pc[only_p]) / step
                gi[only_m] = (pc[only_m] - pm[only_m]) / step
                g[tc] = gi
            grad[..., axis] = g
        return grad

    def sample_vector_field(self, vec_grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Masked trilinear interpolation of a grid vector field (nx,ny,nz,3) at pts (M,3)."""
        steps = np.array([self.dx, self.dy, self.dz], dtype=np.float64)
        shape = np.array([self.nx, self.ny, self.nz], dtype=np.int32)
        origin = np.array([self.xs[0], self.ys[0], self.zs[0]], dtype=np.float64)

        u = np.clip((pts - origin) / steps, 0.0, shape - 1.0 - 1e-9)
        idx0 = np.floor(u).astype(np.int32)
        frac = u - idx0

        out = np.zeros((pts.shape[0], 3), dtype=np.float64)
        wsum = np.zeros(pts.shape[0], dtype=np.float64)
        for ox in (0, 1):
            wx = frac[:, 0] if ox else (1.0 - frac[:, 0])
            ix = np.clip(idx0[:, 0] + ox, 0, self.nx - 1)
            for oy in (0, 1):
                wy = frac[:, 1] if oy else (1.0 - frac[:, 1])
                iy = np.clip(idx0[:, 1] + oy, 0, self.ny - 1)
                for oz in (0, 1):
                    wz = frac[:, 2] if oz else (1.0 - frac[:, 2])
                    iz = np.clip(idx0[:, 2] + oz, 0, self.nz - 1)
                    valid = self.free[ix, iy, iz].astype(np.float64)
                    w = wx * wy * wz * valid
                    out += w[:, None] * vec_grid[ix, iy, iz]
                    wsum += w
        nonzero = wsum > 1e-12
        out[nonzero] /= wsum[nonzero, None]
        return out

    def eval_obstacles_sdf(self, pts: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return list of (distance, unit_gradient) per obstacle at pts (M, 3)."""
        return [obs.sdf_and_grad(pts) for obs in self.obstacles]


class ForgettingMemory:
    """Exact mass-conserving backward-Euler forgetting density rho_bar_lambda.

    Tracks Z_dot = 1 - lambda(t) * Z cleanly across arbitrary time-varying lambda(t) in [0, inf].
    """

    def __init__(self, grid: Grid3D) -> None:
        self.grid = grid
        self.rho_bar: Optional[np.ndarray] = None
        self.Z: float = 0.0

    def update(self, rho: np.ndarray, lam: float, dt: float) -> np.ndarray:
        if self.rho_bar is None:
            self.rho_bar = rho.copy()
            if lam >= 1e4:
                self.Z = 0.0
            elif lam <= 0.0:
                self.Z = dt
            else:
                self.Z = (1.0 - np.exp(-lam * dt)) / lam
            return self.rho_bar

        if lam >= 1e4:
            eta = 1.0
            self.Z = 0.0
        elif lam <= 0.0:
            z_new = self.Z + dt
            eta = dt / z_new
            self.Z = z_new
        else:
            e = float(np.exp(-lam * dt))
            w_new = (1.0 - e) / lam
            z_new = self.Z * e + w_new
            eta = w_new / z_new
            self.Z = z_new

        self.rho_bar = (1.0 - eta) * self.rho_bar + eta * rho
        return self.rho_bar


def compute_ergodic_energy(
    grid: Grid3D, phi_tilde: np.ndarray, rho_bar: np.ndarray, psi: np.ndarray
) -> float:
    """H^{-1}-like distribution error E = 0.5 * int (phi_tilde - rho_bar) * psi dV >= 0."""
    diff = phi_tilde[grid.free] - rho_bar[grid.free]
    return float(0.5 * np.sum(diff * psi[grid.free]) * grid.dV)
