"""可配置的 Python ALNS：破坏/修复算子、自适应权重和模拟退火。

这一版是后续 C++ 实现的正确性参照：
- 默认 baseline 保留第 1 步的随机移除 + 贪心插入 + 模拟退火；
- 所有插入都通过完整路线模拟检查容量和时间窗（含回仓库）；
- 只优化总距离，不额外惩罚车辆数；
- current 可能因模拟退火而变差，best 始终单独保存历史最优可行解。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from .alns_operators import (
    RANK_EXPONENT,
    SHAW_WEIGHTS,
    objective,
    greedy_repair,
    random_removal,
    regret_2_repair,
    regret_3_repair,
    route_removal,
    shaw_removal,
    worst_removal,
)
from .checker import EPS, check
from .instance import Instance
from .solution import Solution

SEGMENT_SIZE = 50
REACTION_FACTOR = 0.1


@dataclass(frozen=True)
class ALNSConfig:
    """一次消融所需的全部算法开关；算子内部参数固定。"""

    destroy_operators: tuple[str, ...]
    repair_operators: tuple[str, ...]
    adaptive: bool = True
    acceptance: str = "sa"


ALL_DESTROYS = ("random", "worst", "shaw", "route")
ALL_REPAIRS = ("greedy", "regret2", "regret3")
ALNS_CONFIGS = {
    "baseline": ALNSConfig(("random",), ("greedy",), adaptive=False),
    "full": ALNSConfig(ALL_DESTROYS, ALL_REPAIRS),
    "no_shaw": ALNSConfig(("random", "worst", "route"), ALL_REPAIRS),
    "no_regret": ALNSConfig(ALL_DESTROYS, ("greedy",)),
    "equal_weight": ALNSConfig(ALL_DESTROYS, ALL_REPAIRS, adaptive=False),
    "improve_only": ALNSConfig(ALL_DESTROYS, ALL_REPAIRS, acceptance="improve_only"),
}

_DESTROY_OPERATORS = {
    "random": random_removal,
    "worst": worst_removal,
    "shaw": shaw_removal,
    "route": route_removal,
}
_REPAIR_OPERATORS = {
    "greedy": greedy_repair,
    "regret2": regret_2_repair,
    "regret3": regret_3_repair,
}


def solve(inst: Instance, time_limit: float, seed: int,
          config: str) -> Solution:
    """在时间预算内运行 ALNS，返回历史最优解及最优值改进轨迹。"""
    if time_limit <= 0:
        raise ValueError("time_limit 必须大于 0")
    config_name, cfg = _resolve_config(config)
    _validate_config(cfg)

    start = time.perf_counter()
    rng = random.Random(seed)
    current = _initial_solution(inst, rng)
    current_obj = objective(inst, current)
    best = [route.copy() for route in current]
    best_obj = current_obj
    initial_obj = current_obj
    trace = [(time.perf_counter() - start, best_obj)]

    # 让初始解变差 5% 时有 50% 接受概率：exp(-0.05*f0/T0) = 1/2。
    temperature0 = 0.05 * current_obj / math.log(2) if current_obj > EPS else 0.0
    k_min, k_max = _removal_bounds(inst.n)
    iterations = accepted = 0

    weights = {
        "destroy": {name: 1.0 for name in cfg.destroy_operators},
        "repair": {name: 1.0 for name in cfg.repair_operators},
    }
    segment_usage = {kind: {name: 0 for name in names}
                     for kind, names in (("destroy", cfg.destroy_operators),
                                         ("repair", cfg.repair_operators))}
    segment_scores = {kind: {name: 0.0 for name in names}
                      for kind, names in (("destroy", cfg.destroy_operators),
                                          ("repair", cfg.repair_operators))}
    operator_stats = {}
    for kind, names in (("destroy", cfg.destroy_operators),
                        ("repair", cfg.repair_operators)):
        for name in names:
            operator_stats[f"{kind}.{name}"] = {
                "selected": 0, "accepted": 0, "new_best": 0, "score": 0.0,
            }
    if "route" in cfg.destroy_operators:
        operator_stats["destroy.route"]["fallbacks"] = 0

    while (elapsed := time.perf_counter() - start) < time_limit:
        # 线性降温只依赖已用时间，因而相同时间预算下容易复现实验。
        temperature = temperature0 * max(0.0, 1.0 - elapsed / time_limit)
        k = rng.randint(k_min, k_max)
        destroy_name = _select_operator(cfg.destroy_operators, weights["destroy"], rng)
        repair_name = _select_operator(cfg.repair_operators, weights["repair"], rng)

        for kind, name in (("destroy", destroy_name), ("repair", repair_name)):
            operator_stats[f"{kind}.{name}"]["selected"] += 1
            segment_usage[kind][name] += 1

        if destroy_name == "route" and all(len(route) > k for route in current):
            operator_stats["destroy.route"]["fallbacks"] += 1
        destroyed, removed = _DESTROY_OPERATORS[destroy_name](inst, current, k, rng)
        candidate = _REPAIR_OPERATORS[repair_name](inst, destroyed, removed, rng)
        iterations += 1

        score = 0.0
        accepted_candidate = False
        new_best = False
        if candidate is not None:
            candidate_obj = objective(inst, candidate)
            delta = candidate_obj - current_obj
            improves_current = delta < -EPS

            if _accept(delta, temperature, rng, cfg.acceptance):
                accepted_candidate = True
                accepted += 1
                if candidate_obj < best_obj - EPS:
                    score = 3.0
                    new_best = True
                    best = [route.copy() for route in candidate]
                    best_obj = candidate_obj
                    trace.append((time.perf_counter() - start, best_obj))
                elif improves_current:
                    score = 2.0
                else:
                    score = 1.0
                current, current_obj = candidate, candidate_obj

        # 一对 destroy/repair 共同产生该结果，因此给二者相同 credit。
        for kind, name in (("destroy", destroy_name), ("repair", repair_name)):
            stats = operator_stats[f"{kind}.{name}"]
            stats["score"] += score
            segment_scores[kind][name] += score
            if accepted_candidate:
                stats["accepted"] += 1
            if new_best:
                stats["new_best"] += 1

        if cfg.adaptive and iterations % SEGMENT_SIZE == 0:
            for kind in ("destroy", "repair"):
                _update_weights(weights[kind], segment_usage[kind], segment_scores[kind])

    # 求解器内部目标只用于搜索；对外仍由独立 checker 重算并确认可行性。
    result = check(inst, best)
    return Solution(best, method="alns", meta={
        "status": "feasible" if result.feasible else "infeasible",
        "runtime": time.perf_counter() - start,
        "trace": trace,
        "time_limit": time_limit,
        "seed": seed,
        "config": config_name,
        "destroy_operators": list(cfg.destroy_operators),
        "repair_operators": list(cfg.repair_operators),
        "adaptive": cfg.adaptive,
        "acceptance": cfg.acceptance,
        "iterations": iterations,
        "accepted": accepted,
        "initial_obj": initial_obj,
        "temperature0": temperature0,
        "operator_parameters": {
            "rank_exponent": RANK_EXPONENT,
            "shaw_weights": {
                "distance": SHAW_WEIGHTS[0],
                "time_window": SHAW_WEIGHTS[1],
                "demand": SHAW_WEIGHTS[2],
            },
            "segment_size": SEGMENT_SIZE,
            "reaction_factor": REACTION_FACTOR,
        },
        "operator_stats": operator_stats,
        "final_weights": weights,
    })


def _initial_solution(inst: Instance, rng: random.Random) -> list[list[int]]:
    """所有配置共用同一个贪心初始解；优先按截止时间，失败则换随机顺序重试。"""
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
        routes = greedy_repair(inst, [], order, rng)
        if routes is not None:
            return routes
    raise RuntimeError("贪心构造未找到可行初始解；请检查算例本身是否可行")


def _resolve_config(config: str) -> tuple[str, ALNSConfig]:
    if isinstance(config, str):
        if config not in ALNS_CONFIGS:
            raise ValueError(f"未知 ALNS 配置 {config!r}；可选 {list(ALNS_CONFIGS)}")
        return config, ALNS_CONFIGS[config]
    raise TypeError("config 必须是string类型配置名")


def _validate_config(cfg: ALNSConfig) -> None:
    if not cfg.destroy_operators or not cfg.repair_operators:
        raise ValueError("destroy 和 repair 算子池都不能为空")
    if any(name not in _DESTROY_OPERATORS for name in cfg.destroy_operators):
        raise ValueError(f"未知 destroy 算子：{cfg.destroy_operators}")
    if any(name not in _REPAIR_OPERATORS for name in cfg.repair_operators):
        raise ValueError(f"未知 repair 算子：{cfg.repair_operators}")
    if len(set(cfg.destroy_operators)) != len(cfg.destroy_operators):
        raise ValueError("destroy 算子不能重复")
    if len(set(cfg.repair_operators)) != len(cfg.repair_operators):
        raise ValueError("repair 算子不能重复")
    if cfg.acceptance not in {"sa", "improve_only"}:
        raise ValueError(f"未知接受准则 {cfg.acceptance!r}")


def _select_operator(names: tuple[str, ...], weights: dict[str, float],
                     rng: random.Random) -> str:
    """按正权重轮盘赌选择；单算子直接返回"""
    if len(names) == 1:
        return names[0]
    threshold = rng.random() * sum(weights[name] for name in names)
    cumulative = 0.0
    for name in names:
        cumulative += weights[name]
        if threshold < cumulative:
            return name
    return names[-1]  # 仅处理浮点累计恰好落在右端点的情况


def _update_weights(weights: dict[str, float], usage: dict[str, int],
                    scores: dict[str, float]) -> None:
    """segment 末更新使用过的算子；未使用者保持原权重。"""
    for name in weights:
        if usage[name]:
            mean_score = scores[name] / usage[name]
            weights[name] = ((1.0 - REACTION_FACTOR) * weights[name]
                             + REACTION_FACTOR * mean_score)
        usage[name] = 0
        scores[name] = 0.0


def _accept(delta: float, temperature: float, rng: random.Random,
            acceptance: str) -> bool:
    if acceptance == "improve_only":
        return delta < -EPS
        
    # 局部贪心容易困在局部最优，模拟退火提供上坡逃逸能力。
    return delta <= EPS or (temperature > EPS
                            and rng.random() < math.exp(-delta / temperature))


def _removal_bounds(n: int) -> tuple[int, int]:
    """k∈[max(4,0.1n), min(40,0.4n)]；小算例收缩上下界，必要时固定为同一个 k。"""
    k_min = min(n, max(4, math.ceil(0.1 * n)))
    k_max = min(n, max(k_min, min(40, math.floor(0.4 * n))))
    return k_min, k_max
