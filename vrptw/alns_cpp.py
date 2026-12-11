"""C++ ALNS 的薄 Python 封装：配置复用、统一 Solution、独立 checker 复核。"""

from __future__ import annotations

import alns_cpp as _native

from .alns_operators import RANK_EXPONENT, SHAW_WEIGHTS
from .alns_py import ALNS_CONFIGS, REACTION_FACTOR, SEGMENT_SIZE
from .checker import check
from .instance import Instance
from .solution import Solution


def solve(inst: Instance, time_limit: float, seed: int, config: str,
          iteration_limit: int | None = None) -> Solution:
    """运行 C++ ALNS；iteration_limit 仅用于可严格复现的固定迭代测试。"""
    if not isinstance(config, str):
        raise TypeError("config 必须是string类型配置名")
    if config not in ALNS_CONFIGS:
        raise ValueError(f"未知 ALNS 配置 {config!r}；可选 {list(ALNS_CONFIGS)}")
    cfg = ALNS_CONFIGS[config]

    raw = dict(_native.solve(
        demand=inst.q, ready=inst.a, due=inst.b, service=inst.s,
        distance=inst.c, max_vehicles=inst.K, capacity=inst.Q,
        time_limit=time_limit, seed=seed,
        destroy_operators=list(cfg.destroy_operators),
        repair_operators=list(cfg.repair_operators),
        adaptive=cfg.adaptive, acceptance=cfg.acceptance,
        iteration_limit=iteration_limit or 0,
    ))
    routes = raw.pop("routes")
    raw.update({
        "config": config,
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
    })
    raw["iterations_per_second"] = (
        raw["iterations"] / raw["runtime"] if raw["runtime"] > 0 else 0.0
    )
    result = check(inst, routes)
    raw["status"] = "feasible" if result.feasible else "infeasible"
    return Solution(routes, method="alns_cpp", meta=raw)
