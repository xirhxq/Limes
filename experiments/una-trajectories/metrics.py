"""Measures of the exported positions, plus solver diagnostics at control rate."""

import json

import numpy as np

from build import REFERENCE, digest

CENTER = np.array([0.0, 0.0, 3.2])
GATES = {"narrow_passage": (0.50, 7.20), "unknown_maze": (2.30, 19.37)}
AUDIT = (
    "calls max_row_violation max_unscaled_deficit vmax amax pair pair_lower_bound "
    "box box_min obstacle obstacle_lower_bound d_safe r_safe a_limit "
    "obstacle_seen obstacle_at obstacle_agent obstacle_index"
).split()


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rotate(v, axis, deg):
    u = np.asarray(axis) / norm(axis)
    a = np.deg2rad(deg)
    return v * np.cos(a) + np.cross(u, v) * np.sin(a) + np.expand_dims(v @ u, -1) * u * (1 - np.cos(a))


def ring(p, center, axis, deg, radius):
    n = rotate(np.array([0.0, 0.0, 1.0]), axis, deg)
    r = p - center
    z = r @ n
    return np.hypot(norm(r - z[..., None] * n) - radius, z)


def moving_ring(t, p):
    """Exact ring geometry after transition to the moving torus in make_grand_choreography."""
    u = np.maximum(0.0, t - 20.5)
    target = np.column_stack(
        [2.2 * np.sin(0.55 * u), 1.9 * np.sin(1.1 * u), 3.1 + 0.5 * np.cos(0.7 * u)]
    )
    return np.stack(
        [
            ring(q, c, [0.3, 1.0, 0.0], 20 * np.sin(0.6 * at_time), 2.25)
            for q, c, at_time in zip(p, target, t, strict=True)
        ]
    )


def goals():
    # make_swap rotates the nominal initial polygon before negating its offset.
    a = np.arange(14) * (2 * np.pi / 14)
    polygon = 4.1 * np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
    return CENTER - rotate(polygon, [1, 0.25, 0], 16)


def at(t, value):
    return int(np.searchsorted(t, value, side="right")) - 1


def first(t, test):
    indices = np.flatnonzero(test)
    return float(t[indices[0]]) if len(indices) else None


def measure(name, data):
    t, p, v = (np.array(data[a], dtype=float) for a in ("times", "pos", "vel"))
    active = np.array(data.get("active", np.ones(p.shape[:2])), dtype=bool)
    if not (
        p.shape == v.shape == (len(t), data["N"], 3)
        and active.shape == p.shape[:2]
        and np.all(np.isfinite(p + v))
        and np.allclose(t, np.arange(len(t)) * data["dt_rec"])
        and t[-1] == data["T"]
    ):
        raise ValueError(f"轨迹或时钟异常 {name}")
    speed = norm(v)
    if name in GATES:
        x, cut = GATES[name]
        i = at(t, cut)
        passed = p[:, :, 0] > x
        return dict(
            cut=t[i],
            count=passed[i].sum(),
            final=passed[-1].sum(),
            behind=np.flatnonzero(~passed[i]).tolist(),
            all_at=first(t, passed.all(axis=1)),
            first_per_id=[first(t, col) for col in passed.T],
            first_wall_all_at=first(t, (p[:, :, 0] > -1.6).all(axis=1))
            if name == "unknown_maze"
            else None,
        )
    if name == "grand_choreography":
        i = at(t, 13.2)
        left = ring(p[i], [-2.95, -0.5, 3.3], [0, 1, 0], 32, 1.95)
        right = ring(p[i], [2.95, 0.5, 3.1], [0, 1, 0], -32, 1.95)
        err = np.minimum(left, right)
        moving = t >= 21.8
        tail = moving_ring(t[moving], p[moving])
        return dict(
            moving_from=t[moving][0],
            moving_rms=np.sqrt(np.mean(tail**2)),
            moving_final_max=tail[-1].max(),
            moving_final_id=tail[-1].argmax(),
            moving_final_inside=(tail[-1] <= 0.48).sum(),
            cut=t[i],
            nearest_left=(left < right).sum(),
            nearest_right=(left >= right).sum(),
            inside=(err <= 0.48).sum(),
            farthest=err.max(),
            rms=np.sqrt(np.mean(err**2)),
            distance_per_id=err.tolist(),
            outside=np.flatnonzero(err > 0.48).tolist(),
        )
    if name == "crossing_14":
        g = goals()
        error = norm(p - g)
        radial = ((p - g) * ((g - CENTER) / 4.1)).sum(axis=-1)
        i, j = np.unravel_index(radial.argmax(), radial.shape)
        good = (error.max(axis=1) <= 0.10) & (speed.max(axis=1) <= 0.15)
        return dict(
            overshoot=max(0.0, radial[i, j]),
            peak_at=t[i],
            peak_id=j,
            last_8s_peak_error=error[t >= 8].max(),
            final_error=error[-1].max(),
            final_speed=speed[-1].max(),
            settled_at=first(t, np.logical_and.accumulate(good[::-1])[::-1]),
            min_sample=data["min_pair_global"],
            min_at=t[data["closest_rec_idx"]],
        )
    if name == "dropout_join":
        err = ring(p, CENTER, [1, 0.25, 0], 22, 3.25)
        err[~active] = 0
        return dict(
            active=active[-1].sum(),
            farthest=err[-1].max(),
            farthest_id=err[-1].argmax(),
            last_2s_peak_error=err[t >= 16].max(),
            final_speed=speed[-1, active[-1]].max(),
        )
    raise ValueError(name)


def audit(file, data):
    values, events = file.read_text().splitlines()
    stats = dict(zip(AUDIT, map(float, values.split()), strict=True))
    if not np.isfinite(list(stats.values())).all() or stats["calls"] != round(data["T"] / 0.04) + 1:
        raise ValueError(f"控制步统计异常 {file}")
    if not data["obstacles"]:
        for key in AUDIT:
            if key.startswith("obstacle"):
                stats[key] = None
    else:
        for key in ("obstacle_agent", "obstacle_index"):
            stats[key] = int(stats[key])
    stats["fallback_times"] = [round(int(s) * 0.04, 2) for s in events.split()]
    return stats


def evaluate(folder):
    results, aligned = {}, []
    for name in REFERENCE:
        path = folder / (name + ".json")
        data = json.loads(path.read_bytes())
        stats = audit(path.with_suffix(".json.audit"), data)
        results[name] = {"sha256": digest(path), "audit": stats, "metrics": measure(name, data)}
        aligned.append([data[k] for k in ("times", "bounds", "obstacles")])
        aligned.append([data.get("active"), data["pos"][0], data["vel"][0]])
        if name == "crossing_14":
            last = at(np.array(data["times"]), 2.80) + 1
            aligned.append([data["pos"][:last], data["vel"][:last]])
    return results, aligned
