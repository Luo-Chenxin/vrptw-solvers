"""独立的可行性校验器：整个项目的裁判。

只依赖 Instance，不依赖任何求解器代码。所有方法的解都要过它，目标值也由它统一计算。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .instance import Instance

EPS = 1e-6


@dataclass
class CheckResult:
    feasible: bool
    distance: float
    n_vehicles: int
    errors: list[str] = field(default_factory=list)


def check(inst: Instance, routes: list[list[int]], eps: float = EPS) -> CheckResult:
    errors: list[str] = []

    # 1. 每个客户恰好出现一次
    seen = [c for r in routes for c in r]
    bad = [c for c in seen if not 1 <= c <= inst.n]
    if bad:
        # 编号非法时后面的计算会越界，直接返回
        return CheckResult(False, float("nan"), len(routes), [f"非法客户编号 {bad[:5]}"])
    missing = set(range(1, inst.n + 1)) - set(seen)
    dup = {c for c, k in Counter(seen).items() if k > 1}
    if missing:
        errors.append(f"客户缺失 {sorted(missing)[:10]}")
    if dup:
        errors.append(f"客户重复 {sorted(dup)[:10]}")

    # 2. 车辆数
    if len(routes) > inst.K:
        errors.append(f"车辆数 {len(routes)} > {inst.K}")

    total = 0.0
    for k, r in enumerate(routes):
        if not r:
            errors.append(f"路线 {k} 为空")
            continue
        # 3. 容量
        load = sum(inst.q[c] for c in r)
        if load > inst.Q + eps:
            errors.append(f"路线 {k} 超载 {load:g} > {inst.Q:g}")
        # 4. 时间窗：早到等待，晚到不可行；最后回仓库也要检查（c = 0）
        t, prev = inst.a[0], 0
        for c in [*r, 0]:
            t = max(t + inst.s[prev] + inst.c[prev, c], inst.a[c])
            if t > inst.b[c] + eps:
                where = "回仓库" if c == 0 else f"客户 {c}"
                errors.append(f"路线 {k} 在{where}迟到 {t - inst.b[c]:.2f}")
            total += inst.c[prev, c]
            prev = c

    return CheckResult(not errors, float(total), len(routes), errors)
