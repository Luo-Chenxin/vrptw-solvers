"""已知最优解（BKS）查询与 gap 计算。gap 只和同一口径的 BKS 比较。"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

BKS_PATH = Path(__file__).resolve().parents[1] / "data" / "bks.csv"


@lru_cache(maxsize=None)
def _table(path: str) -> dict[tuple[str, int, str], dict]:
    with open(path, newline="") as f:
        return {(r["instance"], int(r["n"]), r["dist_mode"]): r for r in csv.DictReader(f)}


def get_bks(instance: str, n: int, dist_mode: str = "truncate1",
            path: str | Path = BKS_PATH) -> float | None:
    """返回 BKS 目标值；表里没有或值为空时返回 None（不要拿另一种口径的数字凑数）。"""
    row = _table(str(path)).get((instance.lower(), n, dist_mode))
    if row is None or not row["obj"]:
        return None
    return float(row["obj"])


def gap(obj: float, bks: float | None) -> float | None:
    """gap = (obj - BKS) / BKS × 100%。没有 BKS 时返回 None。"""
    if bks is None:
        return None
    g = (obj - bks) / bks * 100
    return 0.0 if abs(g) < 1e-9 else g     # 浮点误差会产生 -0.00%，归零
