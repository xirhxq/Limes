"""Unified 3D multi-UAV scenarios defined purely by (phi_tilde, lambda, v_flux) triples.

No mode-switching logic exists in the controller. Every scenario constructs a
`ScenarioSpec` with per-group task callables and static obstacles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from .cbf import CBFConfig
from .field import BoxObstacle, CylinderObstacle, Grid3D, Obstacle


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    u = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) * c + s * K + (1.0 - c) * np.outer(a, a)


def _torus_density_and_flux(
    pts: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
    tube_width: float,
    swirl_speed: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth Gaussian torus density and unit tangential circulation field."""
    n = normal / np.linalg.norm(normal)
    rel = pts - center
    z_loc = np.sum(rel * n, axis=-1)
    proj = rel - z_loc[..., None] * n
    r_loc = np.linalg.norm(proj, axis=-1)
    d2 = (r_loc - radius) ** 2 + z_loc ** 2
    phi = np.exp(-d2 / (2.0 * tube_width ** 2))

    # Tangential swirl n x proj / |proj| localized softly near the torus tube
    tang = np.cross(n, proj)
    t_norm = np.linalg.norm(tang, axis=-1, keepdims=True)
    tang_unit = tang / np.maximum(t_norm, 1e-6)
    gate = np.exp(-d2 / (2.0 * (2.2 * tube_width) ** 2))
    flux = swirl_speed * tang_unit * gate[..., None]
    return phi, flux


def _gaussian_peak(pts: np.ndarray, center: np.ndarray, width: float) -> np.ndarray:
    d2 = np.sum((pts - center) ** 2, axis=-1)
    return np.exp(-d2 / (2.0 * width ** 2))


@dataclass
class PopulationEvent:
    """Drop or inject agents mid-flight (for resilience tests)."""

    t: float
    kind: str  # "drop" or "join"
    indices: List[int] = field(default_factory=list)
    new_positions: Optional[np.ndarray] = None
    new_group_ids: Optional[List[int]] = None


@dataclass
class GroupTask:
    phi_fn: Callable[[np.ndarray, float], np.ndarray]
    lam_fn: Callable[[float], float]
    flux_fn: Callable[[np.ndarray, float], np.ndarray]
    kappa: float = 0.08
    D: float = 2.6
    k_f: float = 1.2  # dimensionless gain (multiplied by free-space volume in sim.py)
    k_j: float = 0.85
    sigma: float = 0.62


@dataclass
class ScenarioSpec:
    name: str
    title: str
    subtitle: str
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    shape: Tuple[int, int, int]
    obstacles: List[Obstacle]
    init_positions: np.ndarray
    init_group_ids: List[int]
    groups: List[GroupTask]
    T: float
    dt: float
    cbf: CBFConfig
    target_fn: Optional[Callable[[float], np.ndarray]] = None
    pop_events: List[PopulationEvent] = field(default_factory=list)
    act_labels: List[Tuple[float, float, str]] = field(default_factory=list)
    camera: Tuple[float, float] = (24.0, -52.0)  # (elev, azim)
    # Optional dynamic non-cooperative flock (for closed-loop herding!)
    sheep_init: Optional[np.ndarray] = None
    herding_goal: Optional[np.ndarray] = None
    herding_goal_radius: float = 1.6
    # Optional dynamic-context hook: lets a group's phi/flux read current sheep state
    context_aware: bool = False
    # Optional per-group speed overrides (for heterogeneous swarms)
    group_u_max: Optional[List[float]] = None
    # Optional patrol site descriptors [(pos, radius, weight), ...] for duty diagnostics
    patrol_sites: Optional[List[Tuple[Tuple[float, float, float], float, float]]] = None


def _default_bounds_and_shape():
    return ((-6.0, 6.0), (-6.0, 6.0), (0.0, 6.4)), (28, 28, 16)


def make_grand_choreography() -> ScenarioSpec:
    """One-shot 4-act 3D mission with ZERO controller mode switching:
      Act 1 (0-7s):   Tilted spinning 3D torus formation (lambda = 80)
      Act 2 (7-14s):  Split into twin counter-rotating halos (lambda = 80)
      Act 3 (14-21s): Dissolve into full 3D ergodic search (lambda = 0)
      Act 4 (21-28s): Coalesce into dynamic moving-target escort (lambda = 55)
    """
    bounds, shape = _default_bounds_and_shape()
    rng = np.random.default_rng(2027)
    N = 18
    # Ground-level launch grid near one edge
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 6), np.linspace(-1.6, 1.6, 3))
    init = np.stack(
        [
            gx.ravel() + rng.uniform(-0.15, 0.15, N),
            gy.ravel() + rng.uniform(-0.15, 0.15, N),
            0.75 + rng.uniform(0.0, 0.45, N),
        ],
        axis=-1,
    )

    n1 = _rot_matrix(np.array([1.0, 0.4, 0.0]), np.deg2rad(24.0)) @ np.array([0.0, 0.0, 1.0])
    nL = _rot_matrix(np.array([0.0, 1.0, 0.0]), np.deg2rad(32.0)) @ np.array([0.0, 0.0, 1.0])
    nR = _rot_matrix(np.array([0.0, 1.0, 0.0]), np.deg2rad(-32.0)) @ np.array([0.0, 0.0, 1.0])

    def target_pos(t: float) -> np.ndarray:
        s = max(0.0, t - 20.5)
        return np.array([2.2 * np.sin(0.55 * s), 1.9 * np.sin(1.1 * s), 3.1 + 0.5 * np.cos(0.7 * s)])

    def weights(t: float):
        w12 = _smoothstep(6.2, 8.2, t)
        w23 = _smoothstep(13.2, 15.0, t)
        w34 = _smoothstep(19.8, 21.8, t)
        w1 = (1.0 - w12)
        w2 = w12 * (1.0 - w23)
        w3 = w23 * (1.0 - w34)
        w4 = w34
        return w1, w2, w3, w4

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        w1, w2, w3, w4 = weights(t)
        out = np.zeros(pts.shape[:-1], dtype=np.float64)
        if w1 > 1e-4:
            p1, _ = _torus_density_and_flux(pts, np.array([0.0, 0.0, 3.2]), n1, 3.3, 0.52)
            out += w1 * p1 / max(float(np.mean(p1)), 1e-9)
        if w2 > 1e-4:
            cL = np.array([-2.95, -0.5, 3.3])
            cR = np.array([2.95, 0.5, 3.1])
            pL, _ = _torus_density_and_flux(pts, cL, nL, 1.95, 0.48)
            pR, _ = _torus_density_and_flux(pts, cR, nR, 1.95, 0.48)
            p2 = 0.5 * (pL + pR)
            out += w2 * p2 / max(float(np.mean(p2)), 1e-9)
        if w3 > 1e-4:
            out += w3 * np.ones_like(out)
        if w4 > 1e-4:
            cT = target_pos(t)
            nT = _rot_matrix(np.array([0.3, 1.0, 0.0]), np.deg2rad(20.0) * np.sin(0.6 * t)) @ np.array([0.0, 0.0, 1.0])
            p4, _ = _torus_density_and_flux(pts, cT, nT, 2.25, 0.48)
            out += w4 * p4 / max(float(np.mean(p4)), 1e-9)
        return out + 1e-4

    def lam_fn(t: float) -> float:
        _, _, w3, _ = weights(t)
        # Smoothly drops to exact 0 during search act, large elsewhere
        lam = 80.0 * (1.0 - w3)
        return 0.0 if lam < 0.15 else lam

    def flux_fn(pts: np.ndarray, t: float) -> np.ndarray:
        w1, w2, _, w4 = weights(t)
        out = np.zeros_like(pts, dtype=np.float64)
        if w1 > 1e-4:
            _, f1 = _torus_density_and_flux(pts, np.array([0.0, 0.0, 3.2]), n1, 3.3, 0.55, 1.15)
            out += w1 * f1
        if w2 > 1e-4:
            _, fL = _torus_density_and_flux(pts, np.array([-2.95, -0.5, 3.3]), nL, 1.95, 0.50, 1.35)
            _, fR = _torus_density_and_flux(pts, np.array([2.95, 0.5, 3.1]), nR, 1.95, 0.50, -1.35)
            out += w2 * (fL + fR)
        if w4 > 1e-4:
            cT = target_pos(t)
            nT = _rot_matrix(np.array([0.3, 1.0, 0.0]), np.deg2rad(20.0) * np.sin(0.6 * t)) @ np.array([0.0, 0.0, 1.0])
            _, f4 = _torus_density_and_flux(pts, cT, nT, 2.25, 0.50, 1.55)
            out += w4 * f4
        return out

    return ScenarioSpec(
        name="grand_choreography",
        title="One-Shot 3D Choreography",
        subtitle="Ring Formation -> Twin Split -> Ergodic Search -> Moving-Target Escort",
        bounds=bounds,
        shape=shape,
        obstacles=[],
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[GroupTask(phi_fn=phi_fn, lam_fn=lam_fn, flux_fn=flux_fn, kappa=0.10, D=2.8, k_f=1.4, k_j=0.95, sigma=0.62)],
        T=28.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.65, r_safe=0.30, u_max=3.4, alpha_coll=2.6, alpha_obs=2.6, alpha_wall=3.0),
        target_fn=lambda t: target_pos(t) if t >= 19.8 else np.array([np.nan, np.nan, np.nan]),
        act_labels=[
            (0.0, 7.0, "I  ·  Tilted Halo Formation"),
            (7.0, 14.0, "II  ·  Twin Counter-Rotating Split"),
            (14.0, 21.0, "III  ·  3D Ergodic Volumetric Search"),
            (21.0, 28.0, "IV  ·  Dynamic Target Encircling"),
        ],
        camera=(23.0, -50.0),
    )


def make_narrow_passage() -> ScenarioSpec:
    """14 drones cross a solid dividing wall through a single narrow vertical portal.

    Zero path planning, zero waypoints: homogeneous Neumann BC (d_n psi = 0) guides
    the Screened-Poisson gradient straight through the slit and re-forms the halo.
    """
    bounds, shape = _default_bounds_and_shape()
    obstacles: List[Obstacle] = [
        BoxObstacle(lo=(-0.45, -6.0, 0.0), hi=(0.45, -1.05, 6.4), rounding=0.12),
        BoxObstacle(lo=(-0.45, 1.05, 0.0), hi=(0.45, 6.0, 6.4), rounding=0.12),
        BoxObstacle(lo=(-0.45, -1.05, 4.35), hi=(0.45, 1.05, 6.4), rounding=0.12),
    ]
    N = 14
    ys = np.linspace(-3.6, 3.6, 7)
    xs = np.array([-4.0, -2.5])
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    rng = np.random.default_rng(7)
    init = np.stack(
        [
            XX.ravel() + rng.uniform(-0.1, 0.1, N),
            YY.ravel() + rng.uniform(-0.1, 0.1, N),
            2.1 + 0.5 * np.sin(np.linspace(0, 3.1, N)) + rng.uniform(-0.15, 0.15, N),
        ],
        axis=-1,
    )
    normal = _rot_matrix(np.array([0.0, 1.0, 0.0]), np.deg2rad(-35.0)) @ np.array([1.0, 0.0, 0.0])

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        p, _ = _torus_density_and_flux(pts, np.array([3.35, 0.0, 2.75]), normal, 1.85, 0.45)
        return p + 1e-4

    def flux_fn(pts: np.ndarray, t: float) -> np.ndarray:
        _, f = _torus_density_and_flux(pts, np.array([3.35, 0.0, 2.75]), normal, 1.85, 0.48, 0.85)
        return f

    return ScenarioSpec(
        name="narrow_passage",
        title="Neumann Portal Crossing",
        subtitle="14 UAVs funnel through a narrow slit with zero path planner",
        bounds=bounds,
        shape=shape,
        obstacles=obstacles,
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[GroupTask(phi_fn=phi_fn, lam_fn=lambda t: 80.0, flux_fn=flux_fn, kappa=0.03, D=3.4, k_f=2.4, k_j=0.75, sigma=0.58)],
        T=18.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.60, r_safe=0.30, u_max=3.2, alpha_coll=2.6, alpha_obs=3.2, alpha_wall=3.0),
        act_labels=[(0.0, 18.0, "Zero-Flux Neumann Guidance  ·  lambda = 80")],
        camera=(27.0, -56.0),
    )


def make_ergodic_search() -> ScenarioSpec:
    """Pure 3D ergodic coverage (lambda = 0) with two pillars and dual asymmetric hotspots."""
    bounds, shape = _default_bounds_and_shape()
    obstacles: List[Obstacle] = [
        CylinderObstacle(cx=-2.55, cy=-2.35, radius=0.85, z_lo=0.0, z_hi=6.4),
        CylinderObstacle(cx=2.55, cy=2.35, radius=0.85, z_lo=0.0, z_hi=6.4),
    ]
    N = 12
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    # Adjacent spacing on R=1.60 with N=12 is ~0.83 m > d_safe (0.68 m)
    init = np.stack([1.60 * np.cos(angles), 1.60 * np.sin(angles), 1.2 + 0.2 * np.sin(3 * angles)], axis=-1)

    c1 = np.array([-3.3, 3.1, 4.1])
    c2 = np.array([3.3, -3.1, 2.3])

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        p1 = _gaussian_peak(pts, c1, 1.35)
        p2 = _gaussian_peak(pts, c2, 1.35)
        return 0.14 + 1.0 * p1 + 1.0 * p2

    return ScenarioSpec(
        name="ergodic_search",
        title="3D Ergodic Search (lambda = 0)",
        subtitle="Time-averaged distribution tracks dual hotspots around two pillars",
        bounds=bounds,
        shape=shape,
        obstacles=obstacles,
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[
            GroupTask(
                phi_fn=phi_fn,
                lam_fn=lambda t: 0.0,
                flux_fn=lambda pts, t: np.zeros_like(pts),
                kappa=0.08,
                D=2.8,
                k_f=1.6,
                k_j=0.0,
                sigma=0.72,
            )
        ],
        T=20.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.68, r_safe=0.30, u_max=3.0, alpha_coll=2.5, alpha_obs=2.8, alpha_wall=3.0),
        act_labels=[(0.0, 20.0, "Memory Integral Coverage  ·  lambda = 0")],
        camera=(25.0, -48.0),
    )


def make_antipodal_swap(with_swirl: bool = True) -> ScenarioSpec:
    """12 labeled UAVs swap antipodally through the origin (classic CBF deadlock test)."""
    bounds, shape = ((-6.0, 6.0), (-6.0, 6.0), (0.0, 6.4)), (18, 18, 10)
    N = 12
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    center = np.array([0.0, 0.0, 3.2])
    R = 3.8
    # Slightly tilted 3D ring so antipodal rays intersect sharply at center
    rot = _rot_matrix(np.array([1.0, 0.3, 0.0]), np.deg2rad(18.0))
    init_local = np.stack([R * np.cos(angles), R * np.sin(angles), np.zeros(N)], axis=-1)
    init = center + (rot @ init_local.T).T
    goals = center - (rot @ init_local.T).T
    axis = rot @ np.array([0.0, 0.0, 1.0])

    groups: List[GroupTask] = []
    for i in range(N):
        goal_i = goals[i].copy()

        def _make_phi(g):
            return lambda pts, t: _gaussian_peak(pts, g, 0.55) + 1e-4

        if with_swirl:
            def _make_flux(g, ax=axis, c=center):
                def _flux(pts: np.ndarray, t: float) -> np.ndarray:
                    rel = pts - c
                    tang = np.cross(ax, rel)
                    tn = np.linalg.norm(tang, axis=-1, keepdims=True)
                    d_goal = np.linalg.norm(pts - g, axis=-1, keepdims=True)
                    # Smooth curl that fades near the goal & far from origin
                    r_rel = np.linalg.norm(rel, axis=-1, keepdims=True)
                    gate = np.exp(-(r_rel / 3.2) ** 2) * np.tanh(d_goal / 0.8)
                    return (tang / np.maximum(tn, 1e-6)) * gate
                return _flux
            flux_fn = _make_flux(goal_i)
            k_j = 1.25
        else:
            flux_fn = lambda pts, t: np.zeros_like(pts)
            k_j = 0.0

        groups.append(
            GroupTask(
                phi_fn=_make_phi(goal_i),
                lam_fn=lambda t: 80.0,
                flux_fn=flux_fn,
                kappa=0.06,
                D=3.2,
                k_f=1.6,
                k_j=k_j,
                sigma=0.68,
            )
        )

    suffix = "curl" if with_swirl else "nocurl"
    return ScenarioSpec(
        name=f"antipodal_swap_{suffix}",
        title="Antipodal Swap + Curl" if with_swirl else "Antipodal Swap (No Curl)",
        subtitle="Divergence-free curl breaks symmetry deadlock" if with_swirl else "Pure gradient baseline hits symmetric deadlock",
        bounds=bounds,
        shape=shape,
        obstacles=[],
        init_positions=init,
        init_group_ids=list(range(N)),
        groups=groups,
        T=12.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.72, r_safe=0.30, u_max=2.8, alpha_coll=2.5, alpha_obs=2.5, alpha_wall=3.0),
        act_labels=[(0.0, 14.0, "12 Labeled Groups  ·  " + ("With Divergence-Free Curl" if with_swirl else "Zero Curl Baseline"))],
        camera=(28.0, -52.0),
    )


def make_dropout_join() -> ScenarioSpec:
    """Mid-flight dropout (14 -> 8) and reinforcement (8 -> 16) with zero reassignment."""
    bounds, shape = _default_bounds_and_shape()
    N = 14
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    n1 = _rot_matrix(np.array([1.0, 0.25, 0.0]), np.deg2rad(22.0)) @ np.array([0.0, 0.0, 1.0])
    init = np.stack([3.2 * np.cos(angles), 3.2 * np.sin(angles), 3.2 + 0.3 * np.cos(2 * angles)], axis=-1)

    new_ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    new_pos = np.stack([1.6 * np.cos(new_ang), 1.6 * np.sin(new_ang), np.full(8, 0.75)], axis=-1)

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        p, _ = _torus_density_and_flux(pts, np.array([0.0, 0.0, 3.2]), n1, 3.25, 0.48)
        return p + 1e-4

    def flux_fn(pts: np.ndarray, t: float) -> np.ndarray:
        _, f = _torus_density_and_flux(pts, np.array([0.0, 0.0, 3.2]), n1, 3.25, 0.52, 0.75)
        return f

    return ScenarioSpec(
        name="dropout_join",
        title="Zero-Reassignment Resilience",
        subtitle="14 -> 8 -> 16 UAVs self-balance on a 3D ring with zero ID assignment",
        bounds=bounds,
        shape=shape,
        obstacles=[],
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[GroupTask(phi_fn=phi_fn, lam_fn=lambda t: 80.0, flux_fn=flux_fn, kappa=0.10, D=2.6, k_f=1.3, k_j=0.75, sigma=0.62)],
        T=18.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.65, r_safe=0.30, u_max=3.0, alpha_coll=2.6, alpha_obs=2.6, alpha_wall=3.0),
        pop_events=[
            PopulationEvent(t=5.5, kind="drop", indices=[1, 3, 5, 7, 9, 11]),
            PopulationEvent(t=11.0, kind="join", new_positions=new_pos, new_group_ids=[0] * 8),
        ],
        act_labels=[
            (0.0, 5.5, "14 Active UAVs"),
            (5.5, 11.0, "6 Dropped  ->  8 UAVs Self-Rebalance"),
            (11.0, 18.0, "8 Joined  ->  16 UAVs Auto-Integrate"),
        ],
        camera=(24.0, -52.0),
    )


def make_persistent_patrol() -> ScenarioSpec:
    """Finite-lambda 3D persistent surveillance: 5 UAVs over 3 unequal-weight sites (0.50 / 0.30 / 0.20)."""
    bounds, shape = _default_bounds_and_shape()
    obstacles: List[Obstacle] = [
        BoxObstacle(lo=(-0.4, -2.5, 0.0), hi=(0.4, 2.5, 4.2), rounding=0.12),
    ]
    sites = [
        ((-3.4, 2.8, 3.3), 1.05, 0.50),
        ((3.5, 2.2, 2.4), 1.05, 0.30),
        ((0.4, -3.7, 3.8), 1.05, 0.20),
    ]
    N = 5
    init = np.stack([
        np.linspace(-2.4, 2.4, N),
        np.full(N, -4.6),
        np.full(N, 2.2),
    ], axis=-1)

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        out = np.full(pts.shape[:-1], 0.02, dtype=np.float64)
        for (cx, cy, cz), rad, w in sites:
            out += w * _gaussian_peak(pts, np.array([cx, cy, cz]), rad)
        return out

    return ScenarioSpec(
        name="persistent_patrol",
        title="Persistent Patrol (λ = 0.25)",
        subtitle="5 UAVs revisit 3 unequal-weight sites (50% / 30% / 20%) across a wall",
        bounds=bounds,
        shape=shape,
        obstacles=obstacles,
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[GroupTask(phi_fn=phi_fn, lam_fn=lambda t: 0.25, flux_fn=lambda pts, t: np.zeros_like(pts), kappa=0.06, D=3.2, k_f=1.7, k_j=0.0, sigma=0.75)],
        T=36.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.68, r_safe=0.30, u_max=3.2, alpha_coll=2.5, alpha_obs=2.8, alpha_wall=3.0),
        patrol_sites=sites,
        camera=(27.0, -52.0),
    )


def make_heterogeneous_dual() -> ScenarioSpec:
    """Two coupled heterogeneous groups sharing one 3D CBF layer:
      Group 0 (8 fast UAVs, u_max=3.6, lambda=0): volumetric search around 2 pillars
      Group 1 (6 slow UAVs, u_max=2.4, lambda=60): dynamic tilted-ring target escort
    """
    bounds, shape = _default_bounds_and_shape()
    obstacles: List[Obstacle] = [
        CylinderObstacle(cx=-2.8, cy=2.4, radius=0.80, z_lo=0.0, z_hi=6.4),
        CylinderObstacle(cx=2.8, cy=-2.4, radius=0.80, z_lo=0.0, z_hi=6.4),
    ]
    ang0 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    init0 = np.stack([1.8 * np.cos(ang0), 1.8 * np.sin(ang0), np.full(8, 1.3)], axis=-1)
    ang1 = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    init1 = np.stack([3.4 * np.cos(ang1), 3.4 * np.sin(ang1), np.full(6, 3.8)], axis=-1)
    init = np.vstack([init0, init1])

    def target_pos(t: float) -> np.ndarray:
        return np.array([2.7 * np.sin(0.38 * t), 2.1 * np.sin(0.76 * t), 3.1 + 0.8 * np.cos(0.45 * t)])

    def escort_phi(pts: np.ndarray, t: float) -> np.ndarray:
        c = target_pos(t)
        n = _rot_matrix(np.array([0.4, 1.0, 0.0]), np.deg2rad(25.0) * np.sin(0.5 * t)) @ np.array([0.0, 0.0, 1.0])
        p, _ = _torus_density_and_flux(pts, c, n, 1.95, 0.48)
        return p + 1e-4

    def escort_flux(pts: np.ndarray, t: float) -> np.ndarray:
        c = target_pos(t)
        n = _rot_matrix(np.array([0.4, 1.0, 0.0]), np.deg2rad(25.0) * np.sin(0.5 * t)) @ np.array([0.0, 0.0, 1.0])
        _, f = _torus_density_and_flux(pts, c, n, 1.95, 0.52, 1.3)
        return f

    return ScenarioSpec(
        name="heterogeneous_dual",
        title="Heterogeneous Search + Escort",
        subtitle="8 fast searchers (λ=0) + 6 slow escorts (λ=60)",
        bounds=bounds,
        shape=shape,
        obstacles=obstacles,
        init_positions=init,
        init_group_ids=[0] * 8 + [1] * 6,
        group_u_max=[3.6, 2.5],
        groups=[
            GroupTask(phi_fn=lambda pts, t: np.ones(pts.shape[:-1]), lam_fn=lambda t: 0.0, flux_fn=lambda pts, t: np.zeros_like(pts), kappa=0.08, D=2.8, k_f=1.6, k_j=0.0, sigma=0.72),
            GroupTask(phi_fn=escort_phi, lam_fn=lambda t: 60.0, flux_fn=escort_flux, kappa=0.10, D=2.6, k_f=1.8, k_j=0.95, sigma=0.60),
        ],
        T=22.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.66, r_safe=0.30, u_max=3.6, alpha_coll=2.5, alpha_obs=2.8, alpha_wall=3.0),
        target_fn=target_pos,
        camera=(25.0, -50.0),
    )


def make_maze_3d() -> ScenarioSpec:
    """12 UAVs navigate a 3D staggered S-baffle + vertical climb gap with ZERO path planner."""
    bounds, shape = _default_bounds_and_shape()
    obstacles: List[Obstacle] = [
        # Baffle 1 at x=-2.0: blocks y in [-6, 1.8], open gap on +y (1.8..6.0)
        BoxObstacle(lo=(-2.35, -6.0, 0.0), hi=(-1.65, 1.8, 6.4), rounding=0.10),
        # Baffle 2 at x=+1.9: blocks y in [-1.8, 6.0], AND floor block under gap so drones climb over z=2.8
        BoxObstacle(lo=(1.55, -1.8, 0.0), hi=(2.25, 6.0, 6.4), rounding=0.10),
        BoxObstacle(lo=(1.55, -6.0, 0.0), hi=(2.25, -1.8, 2.7), rounding=0.10),
    ]
    N = 12
    xs = np.linspace(-5.0, -3.2, 3)
    ys = np.linspace(-4.2, -1.2, 4)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    init = np.stack([XX.ravel(), YY.ravel(), np.full(N, 1.4)], axis=-1)

    def phi_fn(pts: np.ndarray, t: float) -> np.ndarray:
        c = np.array([4.15, 2.2, 4.1])
        d = np.linalg.norm(pts - c, axis=-1)
        return np.exp(-((d - 1.35) ** 2) / (2.0 * 0.48 ** 2)) + 1e-4

    return ScenarioSpec(
        name="maze_3d",
        title="3D S-Baffle Climb Maze",
        subtitle="Zero path planner · Neumann PDE guides through 2 baffles + vertical shelf",
        bounds=bounds,
        shape=shape,
        obstacles=obstacles,
        init_positions=init,
        init_group_ids=[0] * N,
        groups=[GroupTask(phi_fn=phi_fn, lam_fn=lambda t: 80.0, flux_fn=lambda pts, t: np.zeros_like(pts), kappa=0.015, D=3.8, k_f=3.0, k_j=0.0, sigma=0.58)],
        T=26.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.58, r_safe=0.28, u_max=3.4, alpha_coll=2.6, alpha_obs=3.2, alpha_wall=3.0),
        camera=(28.0, -58.0),
    )


def make_herding_3d() -> ScenarioSpec:
    """Closed-loop 3D herding: 6 shepherd UAVs drive 10 fleeing flock agents into a goal zone.

    Shepherds run the EXACT same Screened-Poisson + CBF-QP controller. Only phi(q,t)
    reads the live flock centroid and places a crescent pushing arc behind the flock.
    """
    bounds, shape = _default_bounds_and_shape()
    rng = np.random.default_rng(42)
    N_shep = 6
    N_sheep = 10
    goal = np.array([3.6, 3.0, 2.8])

    # Flock starts near (-1.2, -1.0, 2.5)
    sheep_init = np.array([-1.2, -1.0, 2.5]) + rng.uniform(-0.85, 0.85, (N_sheep, 3))
    sheep_init[:, 2] = np.clip(sheep_init[:, 2], 1.7, 3.5)

    # Shepherds start behind flock with pairwise spacing strictly > d_safe (0.62 m)
    ang = np.linspace(0, 2 * np.pi, N_shep, endpoint=False)
    shep_init = np.stack([-3.8 + 0.95 * np.cos(ang), -3.2 + 0.95 * np.sin(ang), 2.5 + 0.4 * np.cos(2 * ang)], axis=-1)

    # Placeholder phi/flux (overridden dynamically by live flock context in sim.py)
    return ScenarioSpec(
        name="herding_3d",
        title="Closed-Loop 3D Herding",
        subtitle="6 shepherds drive 10 fleeing agents into target zone",
        bounds=bounds,
        shape=shape,
        obstacles=[],
        init_positions=shep_init,
        init_group_ids=[0] * N_shep,
        groups=[GroupTask(phi_fn=lambda pts, t: np.ones(pts.shape[:-1]), lam_fn=lambda t: 80.0, flux_fn=lambda pts, t: np.zeros_like(pts), kappa=0.10, D=2.6, k_f=2.4, k_j=0.85, sigma=0.60)],
        T=26.0,
        dt=0.05,
        cbf=CBFConfig(d_safe=0.62, r_safe=0.30, u_max=3.4, alpha_coll=2.6, alpha_obs=2.6, alpha_wall=3.0),
        sheep_init=sheep_init,
        herding_goal=goal,
        herding_goal_radius=1.7,
        context_aware=True,
        camera=(27.0, -52.0),
    )


def make_narrow_passage_2nd(cbf_form: str = "hocbf") -> ScenarioSpec:
    """2nd-order bounded-acceleration narrow portal crossing (NO gamma*, NO Backup-CBF)."""
    base = make_narrow_passage()
    base.name = f"narrow_passage_2nd_{cbf_form}"
    base.title = f"2nd-Order Portal ({cbf_form.upper()})"
    base.subtitle = f"a_max = 4.5 m/s² · pure {cbf_form} (no γ*, no Backup-CBF)"
    base.cbf.dynamics = "second_order"
    base.cbf.cbf_form = cbf_form
    base.cbf.a_max = 4.5
    base.cbf.k_v = 2.4
    base.cbf.hocbf_lam1 = 1.6
    base.cbf.hocbf_lam2 = 1.6
    base.cbf.brk_alpha = 1.8
    base.cbf.brk_pair_frac = 0.55
    base.cbf.brk_obs_frac = 0.85
    base.cbf.u_max = 2.8
    return base


def make_crossing_3d_2nd(cbf_form: str = "hocbf") -> ScenarioSpec:
    """Brutal 2nd-order stress test: 14 UAVs crossing head-on in 3D with bounded acceleration."""
    bounds, shape = ((-6.0, 6.0), (-6.0, 6.0), (0.0, 6.4)), (18, 18, 10)
    N = 14
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    center = np.array([0.0, 0.0, 3.2])
    R = 4.1
    rot = _rot_matrix(np.array([1.0, 0.25, 0.0]), np.deg2rad(16.0))
    init_local = np.stack([R * np.cos(angles), R * np.sin(angles), np.zeros(N)], axis=-1)
    init = center + (rot @ init_local.T).T
    goals = center - (rot @ init_local.T).T
    axis = rot @ np.array([0.0, 0.0, 1.0])

    groups: List[GroupTask] = []
    for i in range(N):
        g_i = goals[i].copy()
        groups.append(
            GroupTask(
                phi_fn=lambda pts, t, g=g_i: _gaussian_peak(pts, g, 0.55) + 1e-4,
                lam_fn=lambda t: 80.0,
                flux_fn=lambda pts, t, g=g_i, ax=axis, c=center: (
                    np.cross(ax, pts - c)
                    / np.maximum(np.linalg.norm(np.cross(ax, pts - c), axis=-1, keepdims=True), 1e-6)
                    * np.exp(-(np.linalg.norm(pts - c, axis=-1, keepdims=True) / 3.4) ** 2)
                    * np.tanh(np.linalg.norm(pts - g, axis=-1, keepdims=True) / 0.8)
                ),
                kappa=0.06,
                D=3.2,
                k_f=1.9,
                k_j=1.1,
                sigma=0.68,
            )
        )

    return ScenarioSpec(
        name=f"crossing_2nd_{cbf_form}",
        title=f"2nd-Order Dense Swap ({cbf_form.upper()})",
        subtitle=f"14 UAVs · a_max = 3.2 m/s² · u_max = 3.4 m/s (braking limit test)",
        bounds=bounds,
        shape=shape,
        obstacles=[],
        init_positions=init,
        init_group_ids=list(range(N)),
        groups=groups,
        T=14.0,
        dt=0.04,
        cbf=CBFConfig(
            d_safe=0.72,
            r_safe=0.30,
            u_max=3.4,
            dynamics="second_order",
            cbf_form=cbf_form,
            a_max=3.2,
            k_v=2.6,
            hocbf_lam1=2.0,
            hocbf_lam2=2.0,
            brk_alpha=1.8,
            brk_pair_frac=0.55,
            brk_obs_frac=0.85,
            interact_radius=4.0,
        ),
        camera=(28.0, -52.0),
    )


def make_choreography_2nd_brk() -> ScenarioSpec:
    """Full 18-UAV 4-act choreography with real 2nd-order inertia & analytic braking CBF."""
    base = make_grand_choreography()
    base.name = "choreography_2nd_brk"
    base.title = "2nd-Order 3D Choreography (Braking CBF)"
    base.subtitle = "18 UAVs · a_max = 5.0 m/s² · pure braking barrier"
    base.cbf.dynamics = "second_order"
    base.cbf.cbf_form = "braking"
    base.cbf.a_max = 5.0
    base.cbf.k_v = 2.6
    base.cbf.brk_alpha = 1.9
    base.cbf.brk_pair_frac = 0.55
    base.cbf.brk_obs_frac = 0.85
    base.cbf.u_max = 3.4
    return base


SCENARIOS = {
    "grand_choreography": make_grand_choreography,
    "narrow_passage": make_narrow_passage,
    "ergodic_search": make_ergodic_search,
    "antipodal_swap": lambda: make_antipodal_swap(True),
    "antipodal_swap_noswirl": lambda: make_antipodal_swap(False),
    "dropout_join": make_dropout_join,
    # Stage 2: Hard new tasks + 2nd-order stress tests
    "persistent_patrol": make_persistent_patrol,
    "heterogeneous_dual": make_heterogeneous_dual,
    "maze_3d": make_maze_3d,
    "herding_3d": make_herding_3d,
    "narrow_passage_2nd_hocbf": lambda: make_narrow_passage_2nd("hocbf"),
    "narrow_passage_2nd_brk": lambda: make_narrow_passage_2nd("braking"),
    "crossing_2nd_hocbf": lambda: make_crossing_3d_2nd("hocbf"),
    "crossing_2nd_brk": lambda: make_crossing_3d_2nd("braking"),
    "choreography_2nd_brk": make_choreography_2nd_brk,
}
