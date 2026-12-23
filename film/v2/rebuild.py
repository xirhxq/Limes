#!/usr/bin/env python3
"""Offline controls for Limes v2. Run with --help for individual operations."""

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
    "narrow_passage": "337a983153296d02221cebdd7ed63c84011bc2b8cff281836e0cced2e7e415f0",
    "crossing_14": "911289be44ed1d1308fa8fee6db85e4af2400f790309ea20f51bde3347ddc8da",
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))


def run(*cmd):
    subprocess.run(cmd, check=True)


def arguments():
    import delivery

    parser = argparse.ArgumentParser(description="Limes v2 · 离线重建")
    modes = parser.add_subparsers(dest="mode", required=True)
    desc = {"check": "导出仿真并试渲代表帧", "still": "单帧 PNG", "all": "重建全片并检查音画"}
    for name, brief in desc.items():
        mode = modes.add_parser(name, help=brief)
        mode.add_argument("--cpp", type=Path, default=ROOT / "cpp", help="仿真源码目录")
        if name == "still":
            mode.add_argument("--time", type=float, required=True, help="片中秒数，取最近的整帧")
        if name != "check":
            mode.add_argument("--out", type=Path, required=True, help="新文件路径，不能覆盖已有文件")
    verify = modes.add_parser("verify", help="只读检查已有成片")
    verify.add_argument("movie", nargs="?", type=Path, default=ROOT / "outputs" / "film" / delivery.OUTPUT)
    args = parser.parse_args()
    if args.mode in ("all", "still"):
        args.out = args.out.expanduser().absolute()
        if args.out.exists() or args.out.is_symlink():
            parser.error(f"请指定新路径，文件已存在 {args.out}")
        suffix = ".mp4" if args.mode == "all" else ".png"
        if args.out.suffix.lower() != suffix:
            parser.error(f"输出文件应使用 {suffix} 后缀")
        if args.mode == "still" and not (0 <= args.time < delivery.SECONDS):
            parser.error(f"时间范围为 [0, {delivery.SECONDS}) 秒")
    return args


def compile_and_export(work, cpp):
    """QOCO configures generated headers. Keep even these in the scratch tree."""
    native = Path(os.environ.get("LIMES_EMBREE", BLENDER)).expanduser().resolve()
    if not (native / "libembree4.dylib").is_file():
        raise SystemExit("请用 LIMES_EMBREE 指定含 libembree4.dylib 的 Blender 4 库目录")
    if not (cpp / "src/hg_film_export.cpp").is_file():
        raise SystemExit(f"缺少 hg_film_export.cpp，请检查 --cpp 目录 {cpp}")
    (work / "bin").mkdir()
    os.environ["LIMES_WORK"] = str(work)
    data = work / "tmp/data"
    os.environ["LIMES_DATA"] = str(data)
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
        cpp, tree, ignore=shutil.ignore_patterns("build", "cmake-build-*", ".git", ".DS_Store", "__pycache__")
    )
    run("cmake", "-S", tree, "-B", target, "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", target, "--target", "hg_film_export", "--parallel", "4")
    run(target / "hg_film_export", data, "heroes")
    for key, expected in REFERENCE.items():
        digest = hashlib.sha256((data / (key + ".json")).read_bytes()).hexdigest()
        print(
            key, digest, "OK" if digest == expected else "与首版导出不完全一致，请复核版本和平台", flush=True
        )


def flight_check():
    import numpy as np
    from delivery import require

    from cross import DT, FLY, PAIR, brakes, gap0, gap1
    from stage import data

    flow = data("narrow_passage")
    require(flow["N"] == 14 and len(flow["obstacles"]) == 3 and flow["d_safe"] == 0.60, "narrow_passage")
    require(FLY.n == 14 and FLY.d["d_safe"] == 0.72 and FLY.a == 3.2 and FLY.d["dt_rec"] == DT, "crossing_14")
    q = brakes(FLY(1.64), FLY(1.64, 1))
    distances = np.linalg.norm(q[0] - q[1], axis=-1)
    require(np.argmin(distances) == 12 and round(float(gap0), 3) == 0.693, "braking prediction")
    i, j = np.triu_indices(FLY.n, k=1)
    distances = np.linalg.norm(FLY.p[:, i] - FLY.p[:, j], axis=-1)
    # hg_film_export locates the fleet minimum *before* rounding positions to
    # 0.1 mm. Re-ranking those positions can change both the pair and the tick.
    # Each coordinate of a relative vector contributes at most 0.1 mm error.
    tick = FLY.d["closest_rec_idx"]
    require(tick == 70 and FLY.t[tick] == 2.80, "fleet sample time changed")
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


def export_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as f, dest.open("xb") as out:
        shutil.copyfileobj(f, out)
    if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(dest.read_bytes()).digest():
        raise IOError(dest)
    print(dest, flush=True)


def render(args, work):
    import delivery

    import clockwork as c

    flight_check()
    if args.mode == "check":
        import tune

        for t in (
            1.23,
            7.49,
            14.5,
            22.02,
            25.04,
            31.99,
            32.01,
            38.25,
            42.48,
            46.53,
            49.45,
            53.32,
            57.1,
            64.2,
            67.5,
            69.7,
        ):
            im = c.shot(t, 640, 2)
            delivery.require(
                im.size == (640, 360) and max(hi - lo for lo, hi in im.getextrema()) > 24, f"empty image {t}"
            )
        print(f"16 处画面通过，音色库含 {len(tune.stats)} 个单音", flush=True)
    elif args.mode == "still":
        f = min(round(args.time * c.RATE), c.LENGTH * c.RATE - 1)
        tmp = work / "image.png"
        c.shot(f / c.RATE).save(tmp)
        export_file(tmp, args.out)
    else:
        delivery.require(c.LENGTH == delivery.SECONDS and c.RATE == delivery.FRAME_RATE, "timeline mismatch")
        run(sys.executable, "-B", SRC / "conductor.py")
        parts = []
        for start, stop in zip(c.CUTS, c.CUTS[1:]):
            c.clip(start, stop, 1920)
            parts.append(c.dest(start, stop, 1920))
        movie = delivery.encode(work, parts, work / delivery.OUTPUT)
        delivery.verify(movie)
        export_file(movie, args.out)


def main():
    import delivery

    args = arguments()
    if args.mode == "verify":
        delivery.verify(args.movie.expanduser())
        return
    with tempfile.TemporaryDirectory(prefix="limes-v2-") as tmp:
        work = Path(tmp).resolve()
        print(f"暂存目录 {work}", flush=True)
        compile_and_export(work, args.cpp.expanduser().resolve())
        render(args, work)


if __name__ == "__main__":
    main()
