#!/usr/bin/env python3
"""Offline controls for Una. Run with --help for individual operations."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SRC = BASE / "src"
BLENDER = Path("/Applications/Blender.app/Contents/Resources/lib")
REFERENCE = {
    "crossing_14": "58a075b2b4cd20474137f099b9903f4b9945236f9f65d6203da28676107e209a",
    "dropout_join": "3a08a78520a383a8a7b56240033437ba16cd1f145cdf545daff029fa1d5caf59",
    "ergodic_search": "db6b1ef0667fa8dadb7f327b1927d71833064fa899636e276b7358293aba4c8a",
    "grand_choreography": "1cd93424708710f67638bcd58023b62d0301a859ded72e12f955fa9b12a95ea1",
    "herding_3d": "0911437539b914041a8cbf11cec3772f5baacc0468e55a5f95ce1ac8061da565",
    "heterogeneous_dual": "898f7416f5d900a7191642ed48d45a1ec86b31d27e564512d90fc9ec620cac1a",
    "narrow_passage": "33273d6eac36d7bf5de37222faaf2c90f9a40f100ec3717ff8a4b55eb1085624",
    "persistent_patrol": "3d7399937b477a60b89e9289a178b52d7d5084acbf5d63f7bae596317d3026db",
    "unknown_maze": "086909d8721b29e07374c092f30cd2098079b19dd478ef03b045cd4cbcc0c0ab",
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))


def run(*cmd):
    subprocess.run(cmd, check=True)


def arguments():
    import delivery

    parser = argparse.ArgumentParser(description="Una · 离线重建")
    modes = parser.add_subparsers(dest="mode", required=True)
    desc = {"check": "导出仿真并试渲代表帧", "still": "单帧 PNG", "all": "重建全片并检查音画"}
    for name, brief in desc.items():
        mode = modes.add_parser(name, help=brief)
        mode.add_argument("--cpp", type=Path, default=ROOT / "cpp", help="仿真源码目录")
        if name == "all":
            output = mode.add_mutually_exclusive_group()
            output.add_argument("--compact", action="store_true", help="仅生成 10 位 HEVC 分发版")
            output.add_argument(
                "--compact-out", type=Path, help="同时生成 HEVC 分发版，与高清母版共用一次渲染"
            )
        if name == "still":
            mode.add_argument("--time", type=float, required=True, help="片中秒数，取最近的整帧")
        if name != "check":
            mode.add_argument("--out", type=Path, required=True, help="新文件路径，不能覆盖已有文件")
    verify = modes.add_parser("verify", help="只读检查已有成片")
    verify.add_argument(
        "movie", nargs="?", type=Path, default=ROOT / "outputs" / "film" / delivery.OUTPUT
    )
    args = parser.parse_args()

    def new_file(path, suffix):
        path = path.expanduser().absolute()
        if path.exists() or path.is_symlink():
            parser.error(f"请指定新路径，文件已存在 {path}")
        if path.suffix.lower() != suffix:
            parser.error(f"输出文件应使用 {suffix} 后缀")
        return path

    if args.mode == "all":
        args.out = new_file(args.out, ".mp4")
        if args.compact_out is not None:
            args.compact_out = new_file(args.compact_out, ".mp4")
            if str(args.out.resolve()).casefold() == str(args.compact_out.resolve()).casefold():
                parser.error("请为高清母版和分发版分别指定文件名")
    if args.mode == "still":
        args.out = new_file(args.out, ".png")
        if not (0 <= args.time < delivery.SECONDS):
            parser.error(f"时间范围为 [0, {delivery.SECONDS}) 秒")
    return args


def compile_and_export(work, cpp):
    """QOCO configures generated headers. Keep even these in the scratch tree."""
    native = Path(os.environ.get("UNA_EMBREE", BLENDER)).expanduser().resolve()
    if not (native / "libembree4.dylib").is_file():
        raise SystemExit("请用 UNA_EMBREE 指定含 libembree4.dylib 的 Blender 4 库目录")
    if not (cpp / "src/hg_film_export.cpp").is_file():
        raise SystemExit(f"缺少 hg_film_export.cpp，请检查 --cpp 目录 {cpp}")
    (work / "bin").mkdir()
    os.environ["UNA_WORK"] = str(work)
    data = work / "tmp/data"
    os.environ["UNA_DATA"] = str(data)
    run(
        "clang++",
        "-std=c++17",
        "-mcpu=native",
        "-fno-math-errno",
        "-ffp-contract=fast",
        "-O3",
        f"-L{native}",
        f"-Wl,-rpath,{native}",
        "-lembree4",
        "-fPIC",
        "-dynamiclib",
        SRC / "optics.cpp",
        "-o",
        work / "bin/optics.dylib",
    )
    target = work / "engine"
    tree = work / "cpp"
    shutil.copytree(
        cpp,
        tree,
        ignore=shutil.ignore_patterns("build", "cmake-build-*", ".git", ".DS_Store", "__pycache__"),
    )
    run("cmake", "-S", tree, "-B", target, "-DCMAKE_BUILD_TYPE=Release", "-DUNA_ENABLE_NATIVE_OPT=OFF")
    run("cmake", "--build", target, "--target", "hg_film_export", "--parallel", "4")
    run(target / "hg_film_export", data, "all")
    for key, expected in REFERENCE.items():
        digest = hashlib.sha256((data / (key + ".json")).read_bytes()).hexdigest()
        print(
            key,
            digest,
            "OK" if digest == expected else "与 Una 的参考导出不同，请复核版本和平台",
            flush=True,
        )


def flight_check():
    import numpy as np

    import ensemble
    import grand
    import iris
    import reunion
    from cross import DT, FLY, PAIR, T0, T1, T2, T3, brakes, gap0, gap1, timewarp
    from delivery import require
    from discover import clock
    from engrave import C0, PLANE, THETA
    from passage import moves
    from stage import arc, data, norm

    def ring_error(p, center, basis, radius):
        q = (p - center) @ basis
        return np.hypot(norm(q[..., :2]) - radius, q[..., 2])

    def check_passage(key, plane, cut, first):
        d = data(key)
        t = np.asarray(d["times"])
        through = (np.asarray(d["pos"])[:, :, 0] > plane).all(axis=1)
        idx = np.searchsorted(t, cut, side="right") - 1
        require(through[idx] and t[through][0] == first, key + " passage")
        print(f"{key}  {d['N']}/{d['N']} at {t[idx]:.2f} s, first all at {first:.2f} s", flush=True)

    expected = {
        # Fleet capacity, duration, centre-distance threshold, sampled minimum.
        "grand_choreography": (18, 28, 0.65, 0.7096),
        "ergodic_search": (12, 20, 0.68, 0.6872),
        "persistent_patrol": (5, 36, 0.68, 0.7126),
        "unknown_maze": (12, 26, 0.58, 0.6020),
        "narrow_passage": (14, 20, 0.60, 0.6076),
        "dropout_join": (22, 18, 0.65, 0.8229),
        "crossing_14": (14, 16, 0.72, 0.7251),
        "heterogeneous_dual": (14, 22, 0.66, 0.6656),
        "herding_3d": (6, 26, 0.62, 0.9500),
    }
    for key, (n, duration, limit, minimum) in expected.items():
        d = data(key)
        times = np.asarray(d["times"])
        require((d["N"], d["T"]) == (n, duration), key)
        step = DT if key == "crossing_14" else 0.08
        require(
            d["dt_rec"] == step and len(times) == round(duration / step) + 1
            and np.allclose(times, np.arange(len(times)) * step, rtol=0, atol=1e-9),
            key + " sample clock",
        )
        for field in ("pos", "vel"):
            a = np.asarray(d[field])
            require(a.shape == (len(times), n, 3) and np.isfinite(a).all(), key + " " + field)
        if key == "unknown_maze":
            # This exporter omits min_pair_global and d_safe. The threshold
            # comes from make_maze_3d, the measured distance from the JSON.
            i, j = np.triu_indices(n, 1)
            p = np.asarray(d["pos"])
            measured = norm(p[:, i] - p[:, j]).min()
        else:
            require(d["d_safe"] == limit, key + " threshold")
            measured = d["min_pair_global"]
        require(measured >= limit and round(float(measured), 4) == minimum, key + " spacing")

    # The 0.65_smooth clock changes only translation. Tilt uses simulation time.
    flight = grand.FLIGHT
    elapsed = np.maximum(flight.t - 20.5, 0)
    x = np.minimum(elapsed / 1.5, 1)
    u = 0.65 * np.where(elapsed < 1.5, 1.5 * x**3 * (1 - x / 2), elapsed - 0.75)
    centers = np.column_stack(
        [2.2 * np.sin(0.55 * u), 1.9 * np.sin(1.1 * u), 3.1 + 0.5 * np.cos(0.7 * u)]
    )
    require(np.allclose(flight.d["target"], centers, rtol=0, atol=5.01e-5), "moving ring clock")
    require(grand.now(40.51) == 13.2 and grand.now(49.13) == flight.t[-1], "formation shot times")
    split = flight.p[flight.t == 13.20][0]
    left, right = (ring_error(split, *ring[:3]) for ring in (grand.LEFT, grand.RIGHT))
    err = np.minimum(left, right)
    require(
        (left < right).sum() == (right < left).sum() == 9
        and (err <= 0.48).all() and round(float(err.max()), 4) == 0.0779,
        "double ring",
    )
    tail = ring_error(flight.p[-1], *grand.target(flight.t[-1])[:3])
    require(
        np.flatnonzero(tail > 0.48).tolist() == [13, 16] and round(float(tail.max()), 4) == 0.6316,
        "moving ring",
    )
    for k, stride in (("ergodic_search", 4), ("persistent_patrol", 6)):
        d = data(k)
        require(d["slice_t"] == d["times"][::stride], k + " slice clock")
        for field in ("rb_xy", "phi_xy"):
            samples = np.asarray(d[field])
            require(
                samples.shape == (len(d["slice_t"]), d["nx"] * d["ny"])
                and np.all((samples >= 0) & (samples <= 1)),
                k + " " + field,
            )
    patrol = data("persistent_patrol")
    require(
        len(patrol["patrol_sites"]) == 3 and np.shape(patrol["site_glow"]) == (451, 3), "patrol memory"
    )
    maze = np.array(data("unknown_maze")["voxels"])
    require(
        maze.shape == (616, 4)
        and np.count_nonzero(maze[:, 3] == 0) == 218
        and np.unique(maze[:, :3], axis=0).shape[0] == 616
        and np.unique(maze[:, 3]).size == 138
        and maze[:, 3].min() == 0
        and maze[maze[:, 3] > 0, 3].min() == 0.08
        and maze[:, 3].max() == 7.16,
        "map clock",
    )
    require(np.allclose([clock(84), moves(32)], [19.37, 7.20]), "passage cut times")
    check_passage("unknown_maze", 2.30, clock(84), 10.32)
    check_passage("narrow_passage", 0.50, moves(32), 4.00)
    pops = data("dropout_join")
    count = np.sum(pops["active"], axis=1)
    events = np.nonzero(np.diff(count))[0] + 1
    require(
        count[0] == 14
        and list(count[events]) == [8, 16]
        and list(np.array(pops["times"])[events]) == [5.52, 11.04]
        and reunion.step(reunion.T_A) == 5.52 and reunion.step(reunion.T_B) == 11.04
        and reunion.LOST.tolist() == [1, 3, 5, 7, 9, 11]
        and reunion.FRESH.tolist() == list(range(14, 22)),
        "active population changes",
    )
    active = np.asarray(pops["active"], bool) & (np.asarray(pops["times"])[:, None] >= 16)
    error = ring_error(np.asarray(pops["pos"])[active], C0, reunion.NORMAL, 3.25)
    require(round(float(error.max()), 4) == 0.0723, "reunion ring")
    dual = data("heterogeneous_dual")
    require(
        dual["group_ids"] == [0] * 8 + [1] * 6
        and sorted(ensemble.MIGRATE) == list(range(dual["N"]))
        and np.isclose(ensemble.duo(144.32), dual["T"], rtol=0, atol=1e-9),
        "group order and transfer",
    )
    herd = data("herding_3d")
    ranges = np.linalg.norm(np.asarray(herd["sheep"][-1]) - herd["herding_goal"], axis=1)
    require(
        np.shape(herd["sheep"]) == (326, 10, 3)
        and herd["herding_goal_radius"] == 1.70
        and np.flatnonzero(ranges > herd["herding_goal_radius"]).tolist() == [5, 7, 9]
        and ranges[iris.PEARL] <= herd["herding_goal_radius"]
        and np.allclose(ensemble.IRIS_CENTER, herd["sheep"][-1][iris.PEARL])
        and np.isclose(ensemble.herd(155.61), herd["T"], rtol=0, atol=1e-9),
        "herd endpoint",
    )
    flow = data("narrow_passage")
    left, right, lintel = flow["obstacles"]
    # The chase shot follows UAV 3 through the physical opening, with the
    # first streamline snapshot at 2 s. Test the centre in the doorway.
    positions = np.asarray(flow["pos"])[:, 3]
    x, y, z = positions[np.flatnonzero(positions[:, 0] >= 0)[0]]
    require(
        flow["streamlines"][0]["t"] == 2.0
        and right["lo"][1] - left["hi"][1] == 2.10
        and x < lintel["hi"][0] and left["hi"][1] < y < right["lo"][1]
        and 0.0 < z < lintel["lo"][2],
        "doorway tracking shot",
    )
    require(
        FLY.n == 14 and FLY.d["d_safe"] == 0.72 and FLY.a == 3.2 and FLY.d["dt_rec"] == DT, "crossing_14"
    )
    require(timewarp(T0) == timewarp(T1) == 1.64 and PAIR == [5, 6], "brake shot")
    goals = C0 - 4.1 * arc(THETA) @ PLANE.T
    delta = FLY.p - goals
    radial = np.sum(delta * (goals - C0) / 4.1, axis=-1)
    require(
        round(float(radial.max()), 4) == 0.0097 and round(float(norm(delta[-1]).mean()), 4) == 0.0096,
        "crossing arrival",
    )
    q = brakes(FLY(1.64), FLY(1.64, 1))
    distances = np.linalg.norm(q[0] - q[1], axis=-1)
    require(np.argmin(distances) == 12 and round(float(gap0), 6) == 0.692537, "braking prediction")
    i, j = np.triu_indices(FLY.n, k=1)
    distances = np.linalg.norm(FLY.p[:, i] - FLY.p[:, j], axis=-1)
    # hg_film_export locates the fleet minimum *before* rounding positions to
    # 0.1 mm. Re-ranking those positions can change both the pair and the tick.
    # Each coordinate of a relative vector contributes at most 0.1 mm error.
    tick = FLY.d["closest_rec_idx"]
    require(tick == 70 and FLY.t[tick] == timewarp(T2) == timewarp(T3) == 2.80, "fleet sample time")
    require(gap1 == 0.725120, "fleet sample distance")
    pair = np.linalg.norm(FLY.p[:, PAIR[0]] - FLY.p[:, PAIR[1]], axis=1)
    tolerance = np.sqrt(3.0) * 0.0001 + 0.0000005
    require(
        abs(distances.min() - gap1) <= tolerance and abs(distances[tick].min() - gap1) <= tolerance,
        "fleet closest distance",
    )
    require(
        all(round(float(d), 3) == 0.725 for d in (pair.min(), pair[tick], gap1)),
        "pair and fleet no longer agree at the displayed precision",
    )
    print(f"brake {gap0:.6f} m   sampled {gap1:.6f} m   threshold {FLY.d['d_safe']:.3f} m", flush=True)
    print(f"herding_3d  {np.count_nonzero(ranges <= herd['herding_goal_radius'])}/{len(ranges)} in sphere")
    print("N_sqrtConc_sat · 0.65_smooth · 九组场景核验通过", flush=True)


def export_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as f, dest.open("xb") as out:
        shutil.copyfileobj(f, out)
    with source.open("rb") as a, dest.open("rb") as b:
        same = hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()
    if not same:
        raise IOError(dest)
    print(dest, flush=True)


def finish(args, work, parts):
    """Conform once. Both encodes use the RGB rolls and the original stereo mix."""
    import delivery

    files = [(args.out, args.compact)]
    if args.compact_out is not None:
        files.append((args.compact_out, True))
    for dest, compact in files:
        movie = work / (delivery.OUTPUT if compact else "Una.mp4")
        delivery.encode(work, parts, movie, compact=compact)
        delivery.verify(movie)
        export_file(movie, dest)


def render(args, work):
    import delivery
    import timeline as c

    flight_check()
    if args.mode == "check":
        import tune

        poses = (
            0.281,
            2.41,
            6.78,
            13.62,
            15.44,
            18.35,
            21.6666666667,
            21.84,
            22.03,
            25.39,
            27.34,
            30.4,
            33.5,
            37.6,
            41.23,
            43.0,
            49.13,
            50.6,
            54.73,
            59.9,
            63.8,
            69.83,
            70.17,
            75.1,
            79.18,
            84.14,
            84.8666666667,
            88.1,
            94.1,
            97.61,
            99.67,
            101.0,
            101.5,
            103.7333333333,
            104.06,
            108.5,
            112.3,
            118.55,
            122.47,
            124.6,
            130.22,
            134.1,
            138.1,
            142.38,
            145.06,
            149.5,
            153.8,
            156.72,
            157.66,
            157.67,
            159.62,
            163.94,
            166.86,
            168.04,
            169.28,
            171.3,
            175.82,
        )
        for t in poses:
            im = c.shot(t, 640, 2)
            delivery.require(
                im.size == (640, 360) and max(hi - lo for lo, hi in im.getextrema()) > 24,
                f"empty image {t}",
            )
        print(f"{len(poses)} 处画面通过，音色库含 {len(tune.stats)} 个单音", flush=True)
    elif args.mode == "still":
        f = min(round(args.time * c.RATE), c.LENGTH * c.RATE - 1)
        tmp = work / "image.png"
        c.shot(f / c.RATE).save(tmp)
        export_file(tmp, args.out)
    else:
        delivery.require(
            c.LENGTH == delivery.SECONDS and c.RATE == delivery.FRAME_RATE, "timeline mismatch"
        )
        run(sys.executable, "-B", SRC / "conductor.py")
        parts = []
        for start, stop in zip(c.CUTS, c.CUTS[1:]):
            c.clip(start, stop, 1920)
            parts.append(c.dest(start, stop, 1920))
        finish(args, work, parts)


def main():
    import delivery

    args = arguments()
    if args.mode == "verify":
        delivery.verify(args.movie.expanduser())
        return
    with tempfile.TemporaryDirectory(prefix="una-") as tmp:
        work = Path(tmp).resolve()
        print(f"暂存目录 {work}", flush=True)
        compile_and_export(work, args.cpp.expanduser().resolve())
        render(args, work)


if __name__ == "__main__":
    main()
