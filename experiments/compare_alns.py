"""Python/C++ ALNS 配对实验：统一 checker 重算质量，并比较单位时间迭代数。

默认约 5 分钟（3 算例 × 5 seeds × 2 实现 × 10 秒）：
    uv run python experiments/compare_alns.py --tag alns_compare

正式计时使用墙钟停止；严格复现测试由 tests/test_alns_cpp.py 的固定迭代模式负责。
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from run import run_method
from vrptw import check, load_solomon
from vrptw.alns_py import ALNS_CONFIGS
from vrptw.bks import gap, get_bks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "solomon"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--instances", nargs="+", default=["c101", "r101", "rc101"])
    parser.add_argument("--configs", nargs="+", default=["full"],
                        choices=list(ALNS_CONFIGS))
    parser.add_argument("--methods", nargs="+", default=["alns", "alns_cpp"],
                        choices=["alns", "alns_cpp"])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[42, 43, 44, 45, 46])
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--dist-mode", default="truncate1",
                        choices=["truncate1", "double"])
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    if args.time_limit <= 0:
        parser.error("--time-limit 必须大于 0")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds 不能重复")

    names = [name.lower() for name in args.instances]
    missing = [name for name in names if not (DATA / f"{name}.txt").exists()]
    if missing:
        parser.error(f"缺少算例文件：{missing}")
    tag = args.tag or f"alns_compare_{datetime.now():%Y%m%d_%H%M%S}"
    sol_dir = ROOT / "results" / tag
    sol_dir.mkdir(parents=True, exist_ok=True)

    total = len(names) * len(args.configs) * len(args.seeds) * len(args.methods)
    print(f"共 {total} 次求解，纯求解预算约 {total * args.time_limit / 60:.1f} 分钟。",
          flush=True)
    rows = []
    run_index = 0
    for name in names:
        inst = load_solomon(DATA / f"{name}.txt", n=args.n,
                            dist_mode=args.dist_mode)
        bks = get_bks(name, args.n, args.dist_mode)
        for config in args.configs:
            for seed in args.seeds:
                for method in args.methods:
                    run_index += 1
                    wall_start = time.perf_counter()
                    sol = run_method(method, inst, args.time_limit, seed, config)
                    wall_time = time.perf_counter() - wall_start
                    result = check(inst, sol.routes)
                    obj = result.distance if result.feasible else None
                    meta = sol.meta
                    row = {
                        "instance": name, "n": args.n, "method": method,
                        "config": config, "seed": seed,
                        "feasible": result.feasible, "obj": obj,
                        "vehicles": result.n_vehicles, "bks": bks,
                        "gap_pct": gap(obj, bks) if obj is not None else None,
                        "status": meta["status"],
                        "time_s": meta["runtime"],
                        "wall_time_s": wall_time,
                        "time_to_best_s": (meta["trace"][-1][0]
                                           if meta.get("trace") else None),
                        "time_limit": args.time_limit,
                        "dist_mode": args.dist_mode,
                        "iterations": meta["iterations"],
                        "accepted": meta["accepted"],
                        "iterations_per_second": (
                            meta["iterations"] / meta["runtime"]
                            if meta["runtime"] > 0 else 0.0
                        ),
                        "initial_obj": meta["initial_obj"],
                    }
                    rows.append(row)
                    _print_progress(run_index, total, row, result.errors)
                    filename = f"{method}_{config}_{name}_{args.n}_seed{seed}.json"
                    (sol_dir / filename).write_text(json.dumps({
                        "routes": sol.routes, "row": row,
                        "trace": meta.get("trace", []), "meta": meta,
                    }))

    raw = pd.DataFrame(rows)
    raw_path = ROOT / "results" / f"{tag}.csv"
    raw.to_csv(raw_path, index=False)
    summary = _summarize(raw)
    summary_path = ROOT / "results" / f"{tag}_summary.csv"
    summary.to_csv(summary_path, index=False)
    (ROOT / "results" / f"{tag}.meta.json").write_text(json.dumps({
        "args": vars(args), "machine": platform.platform(),
        "processor": platform.processor(), "python": platform.python_version(),
    }, indent=2))

    print("\n=== 平均 gap（%）===")
    print(summary.pivot(index=["instance", "config"], columns="method",
                        values="mean_gap_pct").round(3).to_string())
    print("\n=== 平均每秒迭代数 ===")
    print(summary.pivot(index=["instance", "config"], columns="method",
                        values="mean_iterations_per_second").round(1).to_string())
    if {"alns", "alns_cpp"}.issubset(summary["method"].values):
        cpp = summary[summary["method"] == "alns_cpp"]
        print("\n=== C++ 相对 Python 的迭代吞吐加速比 ===")
        print(cpp[["instance", "config", "speedup_vs_python"]]
              .round(2).to_string(index=False))
    print(f"\n原始结果：{raw_path}\n汇总结果：{summary_path}\n解 JSON：{sol_dir}")


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["instance", "n", "config"]
    summary = raw.groupby(keys + ["method"], sort=False).agg(
        runs=("seed", "size"),
        feasible_runs=("feasible", "sum"),
        mean_gap_pct=("gap_pct", "mean"),
        best_gap_pct=("gap_pct", "min"),
        std_gap_pct=("gap_pct", "std"),
        mean_time_s=("time_s", "mean"),
        mean_wall_time_s=("wall_time_s", "mean"),
        mean_iterations=("iterations", "mean"),
        mean_iterations_per_second=("iterations_per_second", "mean"),
        mean_time_to_best_s=("time_to_best_s", "mean"),
    ).reset_index()
    summary["feasible_rate_pct"] = 100.0 * summary["feasible_runs"] / summary["runs"]
    summary["speedup_vs_python"] = float("nan")
    python = summary[summary["method"] == "alns"].set_index(keys)
    for idx, row in summary[summary["method"] == "alns_cpp"].iterrows():
        key = tuple(row[k] for k in keys)
        if key in python.index:
            baseline = python.loc[key, "mean_iterations_per_second"]
            summary.loc[idx, "speedup_vs_python"] = (
                row["mean_iterations_per_second"] / baseline if baseline > 0 else float("nan")
            )
    return summary


def _print_progress(run_index: int, total: int, row: dict, errors: list[str]) -> None:
    obj = f"{row['obj']:.1f}" if row["obj"] is not None else "—"
    gap_text = f"{row['gap_pct']:+.2f}%" if row["gap_pct"] is not None else "—"
    print(f"[{run_index:02d}/{total}] {row['instance']:6s} {row['method']:8s} "
          f"{row['config']:12s} seed={row['seed']} obj={obj:>7s} "
          f"gap={gap_text:>7s} iterations={row['iterations']}", flush=True)
    if errors:
        print(f"  !! checker 判定不可行：{errors[:3]}", flush=True)


if __name__ == "__main__":
    main()
