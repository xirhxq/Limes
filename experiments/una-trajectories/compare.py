#!/usr/bin/env python3
"""Una 五场景对照试验。默认只在临时目录中工作。"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build import PIN, REFERENCE, build, digest
from metrics import evaluate

HERE = Path(__file__).resolve().parent
PAIR = ("reference", "candidate")
LABEL = {
    "reference": "原版",
    "gain": "仅增益",
    "damping": "仅阻尼",
    "initial": "初版候选",
    "candidate": "修订候选",
}
DEVELOPMENT = tuple(range(1001, 1017))
TEST_SEEDS = tuple(range(2001, 2017))
COUNTEREXAMPLE = 502


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[1], help="含固定版本的 HolyGrail 仓库")
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 9), help="并发进程数")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--full", action="store_true", help="加入消融、反例 502、16 组开发测试和 16 组留出测试"
    )
    choice.add_argument(
        "--seed", type=int, default=0, help="只对比一对初值。0 为原始初值，正整数为扰动种子"
    )
    p.add_argument("--initial", action="store_true", help="主对照也保留不含速度附加项的初版候选")
    p.add_argument("--report", type=Path, help="可选，保存完整指标到新 JSON 文件")
    p.add_argument("--export", type=Path, help="可选，将主对照的仿真 JSON 和诊断导出至新目录")
    p.add_argument(
        "--allow-drift",
        action="store_true",
        help="允许同一源码在不同工具链上产生不同的原版字节，标记为未对齐",
    )
    args = p.parse_args()
    if not 0 <= args.seed < 2**32:
        p.error("种子须为 32 位非负整数")
    if args.report and args.report.suffix.lower() != ".json":
        p.error("--report 需要新的 .json 路径")
    for path in (args.report, args.export):
        if path and (path.exists() or path.is_symlink() or not path.parent.is_dir()):
            p.error(f"请在已有目录下指定新路径 {path}")
    if args.report and args.export and args.report.resolve() == args.export.resolve():
        p.error("请分开指定报告文件和轨迹目录")
    return args


def plans(opt):
    if opt.full:
        yield 0, PAIR + ("gain", "damping", "initial")
        yield COUNTEREXAMPLE, PAIR
        for seed in DEVELOPMENT:
            yield seed, PAIR + ("initial",)
        for seed in TEST_SEEDS:
            yield seed, PAIR
    else:
        yield opt.seed, PAIR + (("initial",) if opt.initial else ())


def simulate(exe, work, task):
    seed, mode = task
    folder = work / f"{mode}{seed}"
    subprocess.run([exe, folder, "all", mode, str(seed)], check=True, stdout=subprocess.DEVNULL)
    return evaluate(folder)


def pair(seed, modes, raw, allow_drift):
    base = raw[0][1]
    variants = {}
    for mode, (results, aligned) in zip(modes, raw, strict=True):
        if aligned != base:
            raise RuntimeError(f"时钟、场景、初值、在队标记或交会前 2.80 秒不一致 {seed} {mode}")
        variants[mode] = results
    matched = None
    if not seed:
        bad = [
            name
            for name, expected in REFERENCE.items()
            if variants["reference"][name]["sha256"] != expected
        ]
        matched = not bad
        if bad:
            print("原版与影片数据的哈希不同", bad, file=sys.stderr)
            if not allow_drift:
                raise RuntimeError("无法确认为同一组影片输入。跨平台探索可显式使用 --allow-drift")
    return dict(seed=seed, film_input_match=matched, variants=variants)


def headline(row):
    return [
        row[k]["metrics"]
        for k in ("narrow_passage", "unknown_maze", "grand_choreography", "crossing_14", "dropout_join")
    ]


def passage(values):
    t = values["all_at"]
    return f"{t:.2f} s" if t is not None else "全程未齐"


def summary(case, *, quiet=False):
    seed = case["seed"]
    for mode, row in case["variants"].items():
        n, m, g, x, d = headline(row)
        if not quiet:
            print(
                f"种子 {seed} {LABEL[mode]}   窄门 {n['count']}/14（{passage(n)}）   "
                f"迷宫 {m['count']}/12（{passage(m)}）   双环 {g['nearest_left']} + {g['nearest_right']} "
                f"最远 {g['farthest']:.4f} m   超调 {x['overshoot']:.4f} m   "
                f"重组末两秒 {d['last_2s_peak_error']:.4f} m   移动环末帧最远 {g['moving_final_max']:.4f} m",
                flush=True,
            )
        for name, record in row.items():
            audit = record["audit"]
            if audit["fallback_times"]:
                print(
                    f"  回退种子 {seed} {LABEL[mode]} {name} {audit['fallback_times']} s   "
                    f"最大归一化行残差 {audit['max_row_violation']:.7f} m/s²",
                    flush=True,
                )
            margins = [audit[k] for k in ("pair_lower_bound", "box_min", "obstacle_lower_bound")]
            if min(z for z in margins if z is not None) <= 0 or audit["amax"] > audit["a_limit"] + 1e-8:
                print(f"  需复查间距界或加速度 {seed} {mode} {name} {margins}", flush=True)
            if audit["obstacle_seen"] is not None and audit["obstacle_seen"] < 0:
                print(
                    f"  障碍净余量 {audit['obstacle_seen'] * 1000:.3f} mm   {audit['obstacle_at']:.5f} s  "
                    f"{audit['obstacle_agent']} 号机   障碍 {audit['obstacle_index']}",
                    flush=True,
                )


def batch_summary(cases, label, seeds, modes):
    for mode in modes:
        runs = [headline(case["variants"][mode]) for case in cases if case["seed"] in seeds]
        n, m, g, x, d = zip(*runs)
        split = sum(row["inside"] == 18 and row["nearest_left"] == 9 for row in g)
        print(
            f"{LABEL[mode]}  {label} {len(runs)} 组   窄门全过 {sum(r['count'] == 14 for r in n)}   "
            f"迷宫全过 {sum(r['count'] == 12 for r in m)}   双环均分且全入带 {split}   "
            f"超调最大 {max(r['overshoot'] for r in x):.4f} m   "
            f"重组末两秒最远 {max(r['last_2s_peak_error'] for r in d):.4f} m   "
            f"移动环末帧最远 {max(r['moving_final_max'] for r in g):.4f} m"
        )


def main():
    opt = options()
    cases = []
    print("隔离构建", PIN, flush=True)
    with TemporaryDirectory(prefix="una-study-") as folder:
        work = Path(folder)
        exe = build(opt.repo, work, opt.jobs)
        with ThreadPoolExecutor(opt.jobs) as pool:
            futures = {
                (seed, mode): pool.submit(simulate, exe, work, (seed, mode))
                for seed, modes in plans(opt)
                for mode in modes
            }
            for seed, modes in plans(opt):
                raw = [futures[seed, mode].result() for mode in modes]
                case = pair(seed, modes, raw, opt.allow_drift)
                if case["film_input_match"]:
                    print("原版五份影片输入 SHA-256 全部吻合")
                summary(case, quiet=opt.full and seed in (*DEVELOPMENT, *TEST_SEEDS))
                cases.append(case)
        if opt.full:
            batch_summary(cases, "开发", DEVELOPMENT, PAIR + ("initial",))
            batch_summary(cases, "留出", TEST_SEEDS, PAIR)
        if opt.export:
            opt.export.mkdir()
            for mode in PAIR + (("initial",) if opt.initial else ()):
                shutil.copytree(work / f"{mode}{opt.seed}", opt.export / mode)
        if opt.report:
            report = dict(
                source=PIN,
                platform=platform.platform(),
                experiment="Una trajectories 1",
                command=sys.argv[1:],
                python=platform.python_version(),
                numpy=np.__version__,
                development_seeds=DEVELOPMENT if opt.full else [],
                test_seeds=TEST_SEEDS if opt.full else [],
                scripts={
                    p.name: digest(p)
                    for p in (HERE / f for f in ("compare.py", "metrics.py", "build.py", "response.hpp"))
                },
                cases=cases,
            )
            with opt.report.open("x") as stream:
                json.dump(report, stream, default=lambda x: x.item(), allow_nan=False, indent=2)
                stream.write("\n")


if __name__ == "__main__":
    main()
