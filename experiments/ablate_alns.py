"""ALNS 多种子消融实验：输出逐次原始结果和按配置汇总。

在 WSL 项目根目录运行（默认约 15 分钟，不含环境启动开销）：
    uv run python experiments/ablate_alns.py --tag alns_ablation

默认：c101/r101/rc101，n=25，truncate1，6 配置，seed=42..46，每次 10 秒。
所有目标值均由 checker 重算；汇总同时报告平均 gap 和最优 gap。
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd

from vrptw import check, load_solomon
from vrptw.alns_py import ALNS_CONFIGS, solve
from vrptw.bks import gap, get_bks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "solomon"
DEFAULT_CONFIGS = list(ALNS_CONFIGS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--instances", nargs="+", default=["c101", "r101", "rc101"])
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                        choices=list(ALNS_CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[42, 43, 44, 45, 46])
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--dist-mode", default="truncate1",
                        choices=["truncate1", "double"])
    parser.add_argument("--tag", default=None,
                        help="输出前缀，默认 alns_ablation_时间戳")
    args = parser.parse_args()

    if args.time_limit <= 0:
        parser.error("--time-limit 必须大于 0")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds 不能重复，否则解 JSON 会互相覆盖")
    names = [name.lower() for name in args.instances]
    missing = [name for name in names if not (DATA / f"{name}.txt").exists()]
    if missing:
        parser.error(f"缺少算例文件：{missing}")

    tag = args.tag or f"alns_ablation_{datetime.now():%Y%m%d_%H%M%S}"
    sol_dir = ROOT / "results" / tag
    sol_dir.mkdir(parents=True, exist_ok=True)
    total_runs = len(names) * len(args.configs) * len(args.seeds)
    print(f"共 {total_runs} 次求解，串行运行；纯求解预算约 "
          f"{total_runs * args.time_limit / 60:.1f} 分钟。", flush=True)

    rows = []
    run_index = 0
    for name in names:
        inst = load_solomon(DATA / f"{name}.txt", n=args.n, dist_mode=args.dist_mode)
        bks = get_bks(name, args.n, args.dist_mode)
        for config in args.configs:
            for seed in args.seeds:
                run_index += 1
                sol = solve(inst, time_limit=args.time_limit, seed=seed, config=config)
                result = check(inst, sol.routes)
                feasible = result.feasible
                obj = result.distance if feasible else None
                meta = sol.meta
                row = {
                    "instance": name,
                    "n": args.n,
                    "method": "alns",
                    "config": config,
                    "seed": seed,
                    "feasible": feasible,
                    "obj": obj,
                    "vehicles": result.n_vehicles,
                    "bks": bks,
                    "gap_pct": gap(obj, bks) if obj is not None else None,
                    "status": meta["status"],
                    "time_s": round(meta["runtime"], 2),
                    "time_to_best_s": (round(meta["trace"][-1][0], 2)
                                       if meta.get("trace") else None),
                    "time_limit": args.time_limit,
                    "dist_mode": args.dist_mode,
                    "iterations": meta["iterations"],
                    "accepted": meta["accepted"],
                    "initial_obj": meta["initial_obj"],
                }
                rows.append(row)
                _print_progress(run_index, total_runs, row, result.errors)

                filename = f"{config}_{name}_{args.n}_seed{seed}.json"
                (sol_dir / filename).write_text(json.dumps({
                    "routes": [list(map(int, route)) for route in sol.routes],
                    "row": row,
                    "trace": meta.get("trace", []),
                    "meta": meta,
                }))

    raw = pd.DataFrame(rows)
    raw_path = ROOT / "results" / f"{tag}.csv"
    raw.to_csv(raw_path, index=False)
    summary = _summarize(raw)
    summary_path = ROOT / "results" / f"{tag}_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n=== 平均 gap（%）===")
    print(summary.pivot(index="instance", columns="config",
                        values="mean_gap_pct").round(3).to_string())
    print("\n=== 最优 gap（%，跨 seeds 取最小）===")
    print(summary.pivot(index="instance", columns="config",
                        values="best_gap_pct").round(3).to_string())
    print(f"\n原始结果：{raw_path}")
    print(f"汇总结果：{summary_path}")
    print(f"解 JSON：{sol_dir}")


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """按算例 x 配置汇总"""
    summary = raw.groupby(["instance", "n", "config"], sort=False).agg(
        runs=("seed", "size"),
        feasible_runs=("feasible", "sum"),
        mean_gap_pct=("gap_pct", "mean"),
        best_gap_pct=("gap_pct", "min"),
        std_gap_pct=("gap_pct", "std"),
        mean_iterations=("iterations", "mean"),
        mean_time_to_best_s=("time_to_best_s", "mean"),
    ).reset_index()
    summary["feasible_rate_pct"] = 100.0 * summary["feasible_runs"] / summary["runs"]
    return summary


def _print_progress(run_index: int, total_runs: int, row: dict,
                    errors: list[str]) -> None:
    obj = f"{row['obj']:.1f}" if row["obj"] is not None else "—"
    gap_text = f"{row['gap_pct']:+.2f}%" if row["gap_pct"] is not None else "—"
    print(f"[{run_index:02d}/{total_runs}] {row['instance']:6s} "
          f"{row['config']:12s} seed={row['seed']} obj={obj:>8s} "
          f"gap={gap_text:>7s} iterations={row['iterations']}", flush=True)
    if errors:
        print(f"  !! checker 判定不可行：{errors[:3]}", flush=True)


if __name__ == "__main__":
    main()
