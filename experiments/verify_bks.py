"""用 Gurobi 独立核对 bks.csv：证明最优的算例，目标值必须等于 BKS；
没证明最优的，必须满足 下界 ≤ BKS（否则说明 BKS 表或模型有错）。

用法：uv run python experiments/verify_bks.py --n 25 --time-limit 60
结果写到 results/verify_bks_n{n}.csv
"""

import argparse
import csv
from pathlib import Path

from vrptw import check, load_solomon
from vrptw.bks import get_bks
from vrptw.mip_gurobi import solve

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--instances", nargs="*", help="只跑这些算例，例如 c101 r101")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / "solomon").glob("*.txt"))
    if args.instances:
        files = [f for f in files if f.stem in args.instances]

    out = ROOT / "results" / f"verify_bks_n{args.n}.csv"
    out.parent.mkdir(exist_ok=True)
    problems = []
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "status", "obj", "bound", "bks", "feasible", "solver_time", "verdict"])
        for f in files:
            inst = load_solomon(f, n=args.n)
            sol = solve(inst, time_limit=args.time_limit)
            m, bks = sol.meta, get_bks(f.stem, args.n)
            feasible = check(inst, sol.routes).feasible if sol.routes else False
            if m["status"] == "optimal":
                verdict = "match" if abs(m["obj"] - bks) < 1e-6 else "MISMATCH"
            elif m["bound"] is None or bks is None:
                verdict = "unknown"
            else:
                verdict = "consistent" if m["bound"] <= bks + 1e-6 else "BOUND_ABOVE_BKS"
            if verdict in ("MISMATCH", "BOUND_ABOVE_BKS") or (sol.routes and not feasible):
                problems.append(f.stem)
            w.writerow([f.stem, m["status"], m["obj"], m["bound"], bks, feasible,
                        round(m["solver_time"], 2), verdict])
            print(f"{f.stem:6s} {m['status']:10s} obj={m['obj']} bound={m['bound']} "
                  f"bks={bks} {verdict}", flush=True)
    print(f"\n结果写到 {out}；有问题的算例：{problems or '无'}")


if __name__ == "__main__":
    main()
