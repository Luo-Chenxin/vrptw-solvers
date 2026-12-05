"""最小 Python ALNS：随机移除 + 贪心插入 + 模拟退火。

这一版刻意保持简单，作为后续 C++ 实现的正确性参照：
- 所有插入都通过完整路线模拟检查容量和时间窗（含回仓库）；
- 只优化总距离，不额外惩罚车辆数；
- current 可能因模拟退火而变差，best 始终单独保存历史最优可行解。
"""

from __future__ import annotations

import math
import random
import time

from .checker import EPS, check
from .instance import Instance
from .solution import Solution


def solve(inst: Instance, time_limit: float, seed: int) -> Solution:
    """在时间预算内运行 ALNS，返回历史最优解及最优值改进轨迹。"""
    if time_limit <= 0:
        raise ValueError("time_limit 必须大于 0")

    start = time.perf_counter()
    rng = random.Random(seed)
    current = _initial_solution(inst, rng)
    current_obj = _objective(inst, current)
    best = [r.copy() for r in current]
    best_obj = current_obj
    initial_obj = current_obj
    trace = [(time.perf_counter() - start, best_obj)]

    # 让初始解变差 5% 时有 50% 接受概率：exp(-0.05*f0/T0) = 1/2。
    temperature0 = 0.05 * current_obj / math.log(2) if current_obj > EPS else 0.0
    k_min, k_max = _removal_bounds(inst.n)
    iterations = accepted = 0

    while (elapsed := time.perf_counter() - start) < time_limit:
        # 线性降温只依赖已用时间，因而相同时间预算下容易复现实验。
        temperature = temperature0 * max(0.0, 1.0 - elapsed / time_limit)
        k = rng.randint(k_min, k_max)
        removed = rng.sample(range(1, inst.n + 1), k)
        destroyed = _random_destroy(current, removed)

        candidate = _greedy_repair(inst, destroyed, removed, rng)
        iterations += 1
        if candidate is None:
            continue
        candidate_obj = _objective(inst, candidate)
        delta = candidate_obj - current_obj

        # 局部贪心容易困在局部最优，模拟退火提供上坡逃逸能力。
        if delta <= EPS or (temperature > EPS
                            and rng.random() < math.exp(-delta / temperature)):
            current, current_obj = candidate, candidate_obj
            accepted += 1
            if current_obj < best_obj - EPS:
                best = [r.copy() for r in current]
                best_obj = current_obj
                trace.append((time.perf_counter() - start, best_obj))

    # 求解器内部目标只用于搜索；对外仍由独立 checker 重算并确认可行性。
    result = check(inst, best)
    return Solution(best, method="alns", meta={
        "status": "feasible" if result.feasible else "infeasible",
        "runtime": time.perf_counter() - start,
        "trace": trace,
        "time_limit": time_limit,
        "seed": seed,
        "iterations": iterations,
        "accepted": accepted,
        "initial_obj": initial_obj,
        "temperature0": temperature0,
    })


def _initial_solution(inst: Instance, rng: random.Random) -> list[list[int]]:
    """用同一个贪心插入过程构造初始解；优先按截止时间，失败则换随机顺序重试。"""
    customers = list(range(1, inst.n + 1))
    orders = [sorted(customers, key=lambda c: (inst.b[c], inst.a[c], c))]
    if inst.n <= inst.K:
        # n<=K 时每步至少还能开 singleton 路线，不会构造失败，无需浪费重试。
        attempts = 1
    else:
        attempts = 50
        orders.extend(customers.copy() for _ in range(attempts - 1))

    for attempt, order in enumerate(orders):
        if attempt: # 如果不是第一个计划
            rng.shuffle(order) # 就把这个计划打乱
        routes = _greedy_repair(inst, [], order, rng)
        if routes is not None:
            return routes
    raise RuntimeError("贪心构造未找到可行初始解；请检查算例本身是否可行")


def _greedy_repair(inst: Instance, routes: list[list[int]], removed: list[int],
                   rng: random.Random) -> list[list[int]] | None:
    """随机决定客户修复顺序，每个客户插入增量距离最小的可行位置。"""
    rng.shuffle(removed)
    for customer in removed:
        candidate = _best_insertion(inst, routes, customer)
        if candidate is None:
            return None
        routes = candidate
    return routes


def _best_insertion(inst: Instance, routes: list[list[int]],
                    customer: int) -> list[list[int]] | None:
    """枚举现有路线的所有间隙以及一条新路线，返回距离增量最小的可行解。"""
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


def _random_destroy(routes: list[list[int]], removed: list[int]) -> list[list[int]]:
    """随机选出的客户从当前解中删除，并丢弃因此变空的路线。"""
    return [r for r in ([c for c in route if c not in removed] for route in routes) if r]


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


def _objective(inst: Instance, routes: list[list[int]]) -> float:
    return sum(_route_distance(inst, r) for r in routes)


def _removal_bounds(n: int) -> tuple[int, int]:
    """k∈[max(4,0.1n), min(40,0.4n)]；小算例收缩上下界，必要时固定为同一个 k。"""
    k_min = min(n, max(4, math.ceil(0.1 * n)))
    k_max = min(n, max(k_min, min(40, math.floor(0.4 * n))))
    return k_min, k_max
