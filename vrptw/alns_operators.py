"""Python ALNS 的破坏与修复算子。

所有算子都只依赖 Instance 和标准库；插入可行性始终通过完整路线模拟判断，
与独立 checker 使用同一套容量、等待、服务时间和回仓库递推语义。
"""

from __future__ import annotations

import math
import random

from .checker import EPS
from .instance import Instance

RANK_EXPONENT = 3.0
SHAW_WEIGHTS = (0.5, 0.3, 0.2)  # 距离、时间窗、需求


def random_removal(inst: Instance, routes: list[list[int]], k: int,
                   rng: random.Random) -> tuple[list[list[int]], list[int]]:
    """从全部客户中无放回随机删除 k 个"""
    _check_removal_size(inst, k)
    removed = rng.sample(range(1, inst.n + 1), k)
    return _remove_customers(routes, removed), removed


def worst_removal(inst: Instance, routes: list[list[int]], k: int,
                  rng: random.Random) -> tuple[list[list[int]], list[int]]:
    """按删除收益降序做排名偏置选择，每删一个客户就重新计算收益。"""
    _check_removal_size(inst, k)
    partial = [route.copy() for route in routes]
    removed = []

    while len(removed) < k:
        ranked = []
        for route in partial:
            for pos, customer in enumerate(route):
                prev = route[pos - 1] if pos else 0
                nxt = route[pos + 1] if pos + 1 < len(route) else 0
                saving = (inst.c[prev, customer] + inst.c[customer, nxt]
                          - inst.c[prev, nxt])
                ranked.append((float(saving), customer))
        ranked.sort(key=lambda item: item[0], reverse=True)
        index = _ranked_index(len(ranked), rng)
        customer = ranked[index][1]
        removed.append(customer)
        # 重算而不是一次性取前 k 名：删除相邻客户后，其他客户的收益会变。
        partial = _remove_customers(partial, [customer])

    return partial, removed


def shaw_removal(inst: Instance, routes: list[list[int]], k: int,
                 rng: random.Random) -> tuple[list[list[int]], list[int]]:
    """围绕随机参考客户删除[距离、时间窗和需求]都相近的一组客户。"""
    _check_removal_size(inst, k)
    relatedness = _relatedness(inst)
    remaining = set(range(1, inst.n + 1))
    first = rng.choice(sorted(remaining))
    removed = [first]
    remaining.remove(first)

    while len(removed) < k:
        reference = rng.choice(removed)
        ranked = sorted(remaining, key=lambda c: (relatedness[reference][c], c))
        customer = ranked[_ranked_index(len(ranked), rng)]
        removed.append(customer)
        remaining.remove(customer)

    return _remove_customers(routes, removed), removed


def route_removal(inst: Instance, routes: list[list[int]], k: int,
                  rng: random.Random) -> tuple[list[list[int]], list[int]]:
    """整条删除一条不超过 k 人的路线，不足部分随机补足；无合适路线则随机移除。"""
    _check_removal_size(inst, k)
    eligible = [idx for idx, route in enumerate(routes) if len(route) <= k]
    if not eligible:
        return random_removal(inst, routes, k, rng)

    route_idx = rng.choice(eligible)
    removed = routes[route_idx].copy()
    partial = [route.copy() for idx, route in enumerate(routes) if idx != route_idx]
    if len(removed) < k:
        remaining = sorted(c for route in partial for c in route)  # 排序保证可复现性
        removed.extend(rng.sample(remaining, k - len(removed)))
    return _remove_customers(partial, removed), removed


def greedy_repair(inst: Instance, routes: list[list[int]], removed: list[int],
                  rng: random.Random) -> list[list[int]] | None:
    """随机决定客户修复顺序，每个客户插入增量距离最小的可行位置。"""
    rng.shuffle(removed)
    for customer in removed:
        candidate = _best_insertion(inst, routes, customer)
        if candidate is None:
            return None
        routes = candidate
    return routes


def regret_2_repair(inst: Instance, routes: list[list[int]], removed: list[int],
                    rng: random.Random) -> list[list[int]] | None:
    return _regret_repair(inst, routes, removed, rng, degree=2)


def regret_3_repair(inst: Instance, routes: list[list[int]], removed: list[int],
                    rng: random.Random) -> list[list[int]] | None:
    return _regret_repair(inst, routes, removed, rng, degree=3)


def _regret_repair(inst: Instance, routes: list[list[int]], removed: list[int],
                   rng: random.Random, degree: int) -> list[list[int]] | None:
    """每轮优先插入 regret 最大的客户，并在插入后重算全部剩余选项。"""
    pending = removed.copy()
    rng.shuffle(pending)  # 相同 regret 时由这个随机顺序打破并列

    while pending:
        best_index = None
        best_regret = -math.inf
        best_options = None
        for idx, customer in enumerate(pending):
            options = _insertion_options(inst, routes, customer)
            if not options:
                return None
            regret = _regret_value(options, degree)
            # 严格大于才替换，从而与之前的随机顺序一起实现regret相同时随机选择一个插入的机制
            if regret > best_regret:
                best_index, best_regret, best_options = idx, regret, options

        # pending 非空且每个客户都有选项，因此这里必然已选中一个客户。
        routes = best_options[0][1]
        pending.pop(best_index)

    return routes


def _insertion_options(inst: Instance, routes: list[list[int]],
                       customer: int) -> list[tuple[float, list[list[int]]]]:
    """每条路线只返回最优插入位置；新路线（若允许）也占一个 regret 选项。"""
    options = []
    for route_idx, route in enumerate(routes):
        base_distance = _route_distance(inst, route)
        best_delta = math.inf
        best_candidate = None
        for pos in range(len(route) + 1):
            new_route = route[:pos] + [customer] + route[pos:]
            delta = _route_distance(inst, new_route) - base_distance
            if delta >= best_delta - EPS:
                continue
            if _route_feasible(inst, new_route):
                candidate = [r.copy() for r in routes]
                candidate[route_idx] = new_route
                best_delta, best_candidate = delta, candidate
        if best_candidate is not None:
            options.append((best_delta, best_candidate))

    if len(routes) < inst.K:
        new_route = [customer]
        if _route_feasible(inst, new_route):
            options.append((_route_distance(inst, new_route),
                            [r.copy() for r in routes] + [new_route]))

    options.sort(key=lambda option: option[0])
    return options


def _regret_value(options: list[tuple[float, list[list[int]]]], degree: int) -> float:
    """可选路线数不足 degree 时用无穷大优先处理受限客户。"""
    if not options:
        raise ValueError("regret 至少需要 1 个可行插入选项")
    if len(options) < degree:
        return math.inf
    best = options[0][0]
    return float(sum(options[idx][0] - best for idx in range(1, degree)))


def _best_insertion(inst: Instance, routes: list[list[int]],
                    customer: int) -> list[list[int]] | None:
    """枚举所有间隙和一条新路线，返回总距离增量最小的可行解。"""
    best_routes = None
    best_delta = math.inf

    for route_idx, route in enumerate(routes):
        base_distance = _route_distance(inst, route)
        for pos in range(len(route) + 1):
            new_route = route[:pos] + [customer] + route[pos:]
            delta = _route_distance(inst, new_route) - base_distance
            if delta >= best_delta - EPS:
                continue
            # 做全量模拟，避免增量可行性公式和 checker 不一致。
            if _route_feasible(inst, new_route):
                candidate = [r.copy() for r in routes]
                candidate[route_idx] = new_route
                best_routes, best_delta = candidate, delta

    if len(routes) < inst.K:
        new_route = [customer]
        delta = _route_distance(inst, new_route)
        if delta < best_delta - EPS and _route_feasible(inst, new_route):
            best_routes = [r.copy() for r in routes] + [new_route]

    return best_routes


def _relatedness(inst: Instance) -> list[list[float]]:
    """构造客户间 Shaw 相关性矩阵；值越小越相似。"""
    n = inst.n
    max_distance = max((float(inst.c[i, j])
                        for i in range(1, n + 1) for j in range(1, n + 1)),
                       default=0.0)
    distance_denominator = max_distance if max_distance > EPS else 1.0
    horizon = float(inst.b[0] - inst.a[0])
    time_denominator = 2.0 * horizon if horizon > EPS else 1.0
    demand_denominator = float(inst.Q) if inst.Q > EPS else 1.0
    distance_weight, time_weight, demand_weight = SHAW_WEIGHTS

    result = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            distance_term = float(inst.c[i, j]) / distance_denominator
            time_term = (abs(float(inst.a[i] - inst.a[j]))
                         + abs(float(inst.b[i] - inst.b[j]))) / time_denominator
            demand_term = abs(float(inst.q[i] - inst.q[j])) / demand_denominator
            value = (distance_weight * distance_term + time_weight * time_term
                     + demand_weight * demand_term)
            result[i][j] = result[j][i] = value
    return result


def _ranked_index(size: int, rng: random.Random) -> int:
    """random()**3 偏向排名靠前者，同时保留选择其他候选的概率。"""
    if size <= 0:
        raise ValueError("排名候选列表不能为空")
    return min(int((rng.random() ** RANK_EXPONENT) * size), size - 1)


def _remove_customers(routes: list[list[int]], removed: list[int]) -> list[list[int]]:
    removed_set = set(removed)
    return [[c for c in route if c not in removed_set] for route in routes
            if any(c not in removed_set for c in route)]


def _check_removal_size(inst: Instance, k: int) -> None:
    if not 1 <= k <= inst.n:
        raise ValueError(f"移除数 k={k} 必须在 [1, {inst.n}] 内")


def _route_feasible(inst: Instance, route: list[int]) -> bool:
    """完整模拟一条路线：容量、客户服务时间窗和回仓库截止时间。"""
    if not route or sum(inst.q[c] for c in route) > inst.Q + EPS:
        return False
    t, prev = inst.a[0], 0
    for c in [*route, 0]:
        t = max(t + inst.s[prev] + inst.c[prev, c], inst.a[c])
        if t > inst.b[c] + EPS:
            return False
        prev = c
    return True


def _route_distance(inst: Instance, route: list[int]) -> float:
    return float(sum(inst.c[prev, c] for prev, c in zip([0, *route], [*route, 0])))


def objective(inst: Instance, routes: list[list[int]]) -> float:
    return sum(_route_distance(inst, route) for route in routes)
