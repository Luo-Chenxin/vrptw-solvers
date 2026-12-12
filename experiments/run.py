"""统一实验入口：对选定的算例 x 规模 x 方法求解，所有解都经 checker 校验和重算目标值。

例子：
    # 25 客户，每类第一个算例，三种方法，各 60 秒
    uv run python experiments/run.py --n 25 --methods mip ortools alns --time-limit 60
    # 50 客户，Python / C++ ALNS 同配置对比
    uv run python experiments/run.py --n 50 --instances c101 r101 rc101 \
        --methods alns alns_cpp --alns-config full --seed 42
    # 指定算例，画全部三种图（路线图 / 时间线图 / 收敛曲线对比）
    uv run python experiments/run.py --n 50 --instances c101 r101 rc101 --methods mip ortools \
        --plot routes timeline convergence

输出：
    results/<tag>.csv                     每行一次求解
    results/solutions/<tag>/*.json        路线（之后画图、做 warm start 用）
    results/plots/<tag>/*.png             图（加 --plot 时）
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd

from vrptw import check, load_solomon
from vrptw.bks import gap, get_bks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "solomon"
DEFAULT_INSTANCES = ["c101", "c201", "r101", "r201", "rc101", "rc201"]


def run_method(method: str, inst, time_limit: float, seed: int,
               alns_config: str, routefinder_checkpoint=None,
               routefinder_decode: str = "greedy",
               routefinder_device: str = "auto"):
    # 按需导入：没装 gurobipy / torch 的机器也能只跑其余方法
    if method == "mip":
        from vrptw.mip_gurobi import solve
        return solve(inst, time_limit=time_limit)
    if method == "ortools":
        from vrptw.ortools_routing import solve
        return solve(inst, time_limit=time_limit)
    if method == "alns":
        from vrptw.alns_py import solve
        return solve(inst, time_limit=time_limit, seed=seed, config=alns_config)
    if method == "alns_cpp":
        from vrptw.alns_cpp import solve
        return solve(inst, time_limit=time_limit, seed=seed, config=alns_config)
    if method == "routefinder":
        from vrptw.learned import solve
        return solve(inst, checkpoint=routefinder_checkpoint,
                     decode=routefinder_decode, device=routefinder_device, seed=seed)
    raise ValueError(f"未知方法 {method}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[25])
    ap.add_argument("--methods", nargs="+", default=["mip", "ortools"])
    ap.add_argument("--instances", nargs="+", default=None,
                    help="算例名，或类别前缀如 c1 r2 rc1（会匹配该类全部算例）")
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--seed", type=int, default=42, help="ALNS 随机种子")
    ap.add_argument("--alns-config", default="baseline",
                    help="ALNS 配置：baseline / full / no_shaw / no_regret / "
                         "equal_weight / improve_only")
    ap.add_argument("--routefinder-checkpoint", default=None,
                    help="RF-TE 官方 checkpoint 路径；methods 含 routefinder 时必填")
    ap.add_argument("--routefinder-decode", default="greedy",
                    choices=["greedy", "dihedral8"], help="单次贪心或官方 8 增强解码")
    ap.add_argument("--routefinder-device", default="auto",
                    help="auto / cpu / cuda / cuda:0 等；auto默认有 GPU 时用 GPU")
    ap.add_argument("--dist-mode", default="truncate1", choices=["truncate1", "double"])
    ap.add_argument("--tag", default=None, help="输出文件名，默认用时间戳")
    ap.add_argument("--plot", nargs="*", default=None,
                    choices=["routes", "timeline", "convergence"],
                    help="画图开关兼图种选择：不带 --plot 不画任何图；"
                         "--plot 后面接什么画什么（routes 路线图 / timeline 时间线图 / "
                         "convergence 各方法收敛曲线对比）")
    args = ap.parse_args()
    if "routefinder" in args.methods and not args.routefinder_checkpoint:
        ap.error("--methods 含 routefinder 时必须提供 --routefinder-checkpoint")

    names = _expand(args.instances or DEFAULT_INSTANCES)
    tag = args.tag or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    sol_dir = ROOT / "results" / "solutions" / tag
    plot_dir = ROOT / "results" / "plots" / tag
    sol_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in args.n:
        for name in names:
            inst = load_solomon(DATA / f"{name}.txt", n=n, dist_mode=args.dist_mode)
            bks = get_bks(name, n, args.dist_mode)
            traces = {}                     # 本算例各方法的收敛轨迹，画 convergence 用
            for method in args.methods:
                sol = run_method(
                    method, inst, args.time_limit, seed=args.seed,
                    alns_config=args.alns_config,
                    routefinder_checkpoint=args.routefinder_checkpoint,
                    routefinder_decode=args.routefinder_decode,
                    routefinder_device=args.routefinder_device,
                )
                res = check(inst, sol.routes) if sol.routes else None
                feasible = bool(res and res.feasible)
                obj = res.distance if feasible else None     # 目标值以裁判为准
                m = sol.meta
                row = {
                    "instance": name, "n": n, "method": method,
                    "feasible": feasible, "obj": obj,
                    "vehicles": res.n_vehicles if res else None,
                    "bks": bks, "gap_pct": gap(obj, bks) if obj is not None else None,
                    "bound": m.get("bound"), "status": m.get("status"),
                    # 保留微秒级精度：神经推理可能远快于 0.01 秒。
                    "time_s": round(m["runtime"], 6),
                    # 最后一次改进的时刻：OR-Tools 总会用满时间，这一列才看得出它多快收敛
                    "time_to_best_s": (round(m["trace"][-1][0], 6)
                                       if m.get("trace") else None),
                    "time_limit": m.get("time_limit", args.time_limit),
                    "seed": m.get("seed"),
                    "dist_mode": args.dist_mode,
                }
                rows.append(row)
                if res and not res.feasible:
                    print(f"  !! {method} 在 {name}-{n} 上给出了不可行解: {res.errors[:3]}")
                _print_row(row)

                (sol_dir / f"{method}_{name}_{n}.json").write_text(json.dumps(
                    {"routes": [list(map(int, r)) for r in sol.routes], "row": row,
                     "trace": m.get("trace", []), "meta": m}))
                traces[method] = [tuple(p) for p in m.get("trace") or []]
                if args.plot is not None and feasible:
                    g = f"{row['gap_pct']:.2f}%" if row["gap_pct"] is not None else "n/a"
                    if "routes" in args.plot:
                        from vrptw.plot import plot_routes
                        plot_routes(inst, sol.routes,
                                    f"{name.upper()}-{n} {method}: {obj:.1f} (gap {g}, {res.n_vehicles} veh)",
                                    plot_dir / f"{method}_{name}_{n}.png")
                    if "timeline" in args.plot:
                        from vrptw.plot import plot_timeline
                        plot_timeline(inst, sol.routes,
                                      f"{name.upper()}-{n} {method}: {obj:.1f} (gap {g})",
                                      plot_dir / f"timeline_{method}_{name}_{n}.png")

            # 收敛曲线是每个算例一张的跨方法对比图，要等方法循环跑完
            if args.plot is not None and "convergence" in args.plot:
                from vrptw.plot import plot_convergence
                plot_convergence(traces, bks=bks,
                                 title=f"{name.upper()}-{n} convergence",
                                 path=plot_dir / f"conv_{name}_{n}.png")

    df = pd.DataFrame(rows)
    out = ROOT / "results" / f"{tag}.csv"
    df.to_csv(out, index=False)
    (ROOT / "results" / f"{tag}.meta.json").write_text(json.dumps({
        "args": vars(args), "machine": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version()}, indent=2))

    print("\n=== 汇总（gap 相对同口径 BKS，%）===")
    print(df.pivot_table(index=["n", "instance"], columns="method",
                         values="gap_pct", aggfunc="first").round(2).to_string())
    print(f"\n写入 {out}")


def _expand(items: list[str]) -> list[str]:
    """c1 → c101..c109 这样的类别前缀展开成具体算例名。"""
    all_names = sorted(p.stem for p in DATA.glob("*.txt"))
    out = []
    for it in items:
        it = it.lower()
        if it in all_names:
            out.append(it)
        else:
            matched = [nm for nm in all_names if nm.startswith(it) and len(nm) == len(it) + 2]
            if not matched:
                raise SystemExit(f"找不到算例 {it}")
            out.extend(matched)
    return out


def _print_row(r: dict):
    obj = f"{r['obj']:.1f}" if r["obj"] is not None else "—"
    g = f"{r['gap_pct']:+.2f}%" if r["gap_pct"] is not None else "—"
    print(f"{r['instance']:6s} n={r['n']:<3d} {r['method']:8s} obj={obj:>8s} gap={g:>7s} "
          f"veh={r['vehicles']} status={r['status']} {r['time_s']}s (best@{r['time_to_best_s']}s)", flush=True)


if __name__ == "__main__":
    main()
