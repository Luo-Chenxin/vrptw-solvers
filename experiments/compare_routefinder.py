"""RouteFinder 独立推理与 C++ ALNS 的质量—时间配对实验。

示例（checkpoint 路径中的 {n} 会替换为 50/100）：
    uv run python experiments/compare_routefinder.py \
        --checkpoint-template 'checkpoints/{n}/rf-transformer.ckpt' \
        --n 50 --instances c101 r101 rc101 --tag routefinder_smoke

RouteFinder greedy/dihedral8 各跑一次；ALNS 使用 seeds=42..46。
每个规模的 checkpoint 和 decode 先在首个算例预热一次，不计入正式结果。
matched 配置逐算例使用对应 RouteFinder runtime 作为预算，full 默认 10 秒。
模型加载与预热不计入 runtime，单实例转换、推理和路线还原计入。
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from vrptw import check, load_solomon
from vrptw.bks import gap, get_bks
from vrptw.routefinder_adapter import ROUTEFINDER_COMMIT, ROUTEFINDER_VERSION

try:  # 既可 python experiments/xxx.py，也可作为 experiments.xxx 导入测试
    from .run import _expand, run_method
except ImportError:
    from run import _expand, run_method

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "solomon"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-template", required=True,
                        help="RF-TE checkpoint 路径模板，例如 checkpoints/{n}/rf-transformer.ckpt")
    parser.add_argument("--n", nargs="+", type=int, default=[50])
    parser.add_argument("--instances", nargs="+", default=["c101", "r101", "rc101"],
                        help="算例名或类别前缀，如 c1 r1 rc1")
    parser.add_argument("--decodes", nargs="+", default=["greedy", "dihedral8"],
                        choices=["greedy", "dihedral8"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--full-time-limit", type=float, default=10.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dist-mode", default="truncate1", choices=["truncate1", "double"])
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    if args.full_time_limit <= 0:
        parser.error("--full-time-limit 必须大于 0")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds 不能重复")
    if len(set(args.decodes)) != len(args.decodes):
        parser.error("--decodes 不能重复")

    names = _expand(args.instances)
    tag = args.tag or f"routefinder_compare_{datetime.now():%Y%m%d_%H%M%S}"
    sol_dir = ROOT / "results" / tag
    plot_dir = ROOT / "results" / "plots" / tag
    sol_dir.mkdir(parents=True, exist_ok=True)
    total = len(args.n) * len(names) * (
        len(args.decodes) * (1 + len(args.seeds)) + len(args.seeds)
    )
    print(f"共 {total} 次正式求解（含确定性的 RouteFinder 单次推理）。", flush=True)
    print(f"预热：每个规模在 {names[0]} 上按 {args.decodes} 各推理 1 次，不计入结果。",
          flush=True)

    rows = []
    run_index = 0
    for n in args.n:
        checkpoint = args.checkpoint_template.format(n=n)
        # CUDA kernel 和缓存的首次初始化不能污染正式计时；每种 batch 形状分别预热。
        warmup_inst = load_solomon(
            DATA / f"{names[0]}.txt", n=n, dist_mode=args.dist_mode
        )
        for decode in args.decodes:
            run_method(
                "routefinder", warmup_inst, 0.0, seed=42, alns_config="full",
                routefinder_checkpoint=checkpoint, routefinder_decode=decode,
                routefinder_device=args.device,
            )
        for name in names:
            inst = load_solomon(DATA / f"{name}.txt", n=n, dist_mode=args.dist_mode)
            bks = get_bks(name, n, args.dist_mode)
            for decode in args.decodes:
                wall_start = time.perf_counter()
                rf_sol = run_method(
                    "routefinder", inst, 0.0, seed=42, alns_config="full",
                    routefinder_checkpoint=checkpoint, routefinder_decode=decode,
                    routefinder_device=args.device,
                )
                wall_time = time.perf_counter() - wall_start
                label = f"RouteFinder {decode}"
                row = _record(name, n, inst, rf_sol, wall_time, bks, args.dist_mode,
                                label=label, config=decode, seed=None, time_limit=None)
                rows.append(row)
                run_index += 1
                _save_json(sol_dir, row, rf_sol)
                _print_progress(run_index, total, row)

                matched_budget = rf_sol.meta["runtime"]
                for seed in args.seeds:
                    alns_sol, wall_time = _run_alns(inst, matched_budget, seed)
                    row = _record(
                        name, n, inst, alns_sol, wall_time, bks, args.dist_mode,
                        label=f"C++ ALNS matched ({decode})",
                        config=f"matched_{decode}", seed=seed,
                        time_limit=matched_budget, matched_to=decode,
                    )
                    rows.append(row)
                    run_index += 1
                    _save_json(sol_dir, row, alns_sol)
                    _print_progress(run_index, total, row)

            # 充足时间基线每个算例/种子只跑一次，不随 RouteFinder 解码配置重复。
            for seed in args.seeds:
                alns_sol, wall_time = _run_alns(inst, args.full_time_limit, seed)
                config = f"full_{args.full_time_limit:g}s"
                row = _record(
                    name, n, inst, alns_sol, wall_time, bks, args.dist_mode,
                    label=f"C++ ALNS {args.full_time_limit:g}s",
                    config=config, seed=seed, time_limit=args.full_time_limit,
                )
                rows.append(row)
                run_index += 1
                _save_json(sol_dir, row, alns_sol)
                _print_progress(run_index, total, row)

    raw = pd.DataFrame(rows)
    raw_path = ROOT / "results" / f"{tag}.csv"
    summary_path = ROOT / "results" / f"{tag}_summary.csv"
    raw.to_csv(raw_path, index=False)
    summary = _summarize(raw)
    summary.to_csv(summary_path, index=False)
    for n in args.n:
        from vrptw.plot import plot_quality_time
        plot_quality_time(
            raw[raw["n"] == n],
            path=plot_dir / f"quality_time_n{n}.png",
            title=(f"RouteFinder vs C++ ALNS | n={n} | {args.dist_mode} | "
                   "points=runs, diamonds=means"),
        )
    (ROOT / "results" / f"{tag}.meta.json").write_text(json.dumps({
        "args": vars(args), "machine": platform.platform(),
        "processor": platform.processor(), "python": platform.python_version(),
        "routefinder_version": ROUTEFINDER_VERSION,
        "routefinder_commit": ROUTEFINDER_COMMIT,
        "timing": "batch=1; model loading and warmup excluded; conversion+inference+route restore included",
        "warmup": f"one unrecorded run per n/decode on {names[0]} before measured runs",
        "objective": "independent checker on original-scale Solomon instance",
    }, indent=2))

    print("\n=== 质量—时间汇总 ===")
    print(summary[["instance", "n", "label", "runs", "feasible_rate_pct",
                   "mean_gap_pct", "mean_time_s"]].round(4).to_string(index=False))
    print(f"\n原始结果：{raw_path}\n汇总结果：{summary_path}\n图：{plot_dir}")


def _run_alns(inst, time_limit: float, seed: int):
    wall_start = time.perf_counter()
    sol = run_method("alns_cpp", inst, time_limit, seed=seed, alns_config="full")
    return sol, time.perf_counter() - wall_start


def _record(name: str, n: int, inst, sol, wall_time: float, bks: float | None,
            dist_mode: str, label: str, config: str, seed: int | None,
            time_limit: float | None, matched_to: str | None = None) -> dict:
    result = check(inst, sol.routes)
    obj = result.distance if result.feasible else None
    meta = sol.meta
    return {
        "instance": name, "n": n, "method": sol.method, "label": label,
        "config": config, "alns_config": "full" if sol.method == "alns_cpp" else None,
        "seed": seed, "matched_to": matched_to,
        "feasible": result.feasible, "obj": obj, "vehicles": result.n_vehicles,
        "bks": bks, "gap_pct": gap(obj, bks) if obj is not None else None,
        "status": meta["status"], "time_s": meta["runtime"],
        "wall_time_s": wall_time,
        "inference_time_s": meta.get("inference_time_s"),
        "model_load_time_s": meta.get("model_load_time_s"),
        "time_to_best_s": (meta["trace"][-1][0] if meta.get("trace") else None),
        "time_limit": time_limit, "dist_mode": dist_mode,
        "iterations": meta.get("iterations"),
        "checkpoint": meta.get("checkpoint"),
        "checkpoint_sha256": meta.get("checkpoint_sha256"),
        "device": meta.get("device"), "gpu_name": meta.get("gpu_name"),
        "num_augment": meta.get("num_augment"), "num_starts": meta.get("num_starts"),
        "batch_size": meta.get("batch_size"), "errors": " | ".join(result.errors),
    }


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["instance", "n", "method", "config", "label"]
    summary = raw.groupby(keys, sort=False, dropna=False).agg(
        runs=("feasible", "size"), feasible_runs=("feasible", "sum"),
        mean_gap_pct=("gap_pct", "mean"), best_gap_pct=("gap_pct", "min"),
        std_gap_pct=("gap_pct", "std"), mean_time_s=("time_s", "mean"),
        median_time_s=("time_s", "median"), mean_wall_time_s=("wall_time_s", "mean"),
    ).reset_index()
    summary["feasible_rate_pct"] = 100 * summary["feasible_runs"] / summary["runs"]
    return summary


def _save_json(directory: Path, row: dict, sol) -> None:
    seed = "single" if row["seed"] is None else row["seed"]
    config = row["config"].replace(".", "p")
    filename = (f"{row['method']}_{config}_{row['instance']}_{row['n']}_"
                f"seed{seed}.json")
    directory.joinpath(filename).write_text(json.dumps({
        "routes": sol.routes, "row": row,
        "trace": sol.meta.get("trace", []), "meta": sol.meta,
    }, indent=2, default=str))


def _print_progress(run_index: int, total: int, row: dict) -> None:
    obj = f"{row['obj']:.1f}" if row["obj"] is not None else "—"
    gap_text = f"{row['gap_pct']:+.2f}%" if row["gap_pct"] is not None else "—"
    print(f"[{run_index:03d}/{total}] {row['instance']:6s} n={row['n']:<3d} "
          f"{row['label']:30s} obj={obj:>7s} gap={gap_text:>8s} "
          f"time={row['time_s']:.6f}s", flush=True)
    if not row["feasible"]:
        print(f"  !! checker 不可行：{row['errors']}", flush=True)


if __name__ == "__main__":
    main()
