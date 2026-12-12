"""Solomon 与 RouteFinder v0.4.0 MTVRP 输入/输出之间的纯数据适配。

本模块不导入 torch，未安装学习求解器依赖时也能使用其余求解器和运行测试。
归一化依据固定版本的 MTVRPGenerator：坐标位于 [0, 1]，速度为 1，
需求除以车辆容量。坐标和全部时间量必须除以同一个尺度。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .instance import Instance

ROUTEFINDER_VERSION = "0.4.0"
ROUTEFINDER_COMMIT = "fe0e45b6df118af03c5f42db8b93a351f7629131"
DEFAULT_COORDINATE_SCALE = 100.0


def instance_to_arrays(inst: Instance, coordinate_scale: float = DEFAULT_COORDINATE_SCALE,
                       ) -> dict[str, np.ndarray]:
    """把单个 Solomon 实例转换为 batch_size=1 的 MTVRP 输入数组。

    RouteFinder 从坐标直接计算连续欧氏距离，无法表达 truncate1 的截断矩阵。
    因此模型用连续距离做决策，最终目标仍必须由 checker 按 inst.dist_mode 重算。
    连续距离不小于 truncate1 距离，模型的时间窗判断在该口径下偏保守。
    """
    if coordinate_scale <= 0:
        raise ValueError("coordinate_scale 必须大于 0")
    if inst.a[0] != 0:
        raise ValueError("RouteFinder MTVRP 从时刻 0 出车，暂不支持非零仓库 ready time")
    if inst.Q <= 0:
        raise ValueError("车辆容量必须大于 0")

    n = inst.n
    locs = np.column_stack((inst.x, inst.y)) / coordinate_scale
    time_windows = np.column_stack((inst.a, inst.b)) / coordinate_scale
    arrays = {
        "locs": locs[None, :, :],
        # 生成器的客户需求不含仓库，env.reset() 会自动在前面补 0。
        "demand_linehaul": (inst.q[1:] / inst.Q)[None, :],
        "demand_backhaul": np.zeros((1, n)),
        "backhaul_class": np.ones((1, 1)),
        # VRPTW = Capacity + TW；关闭 open、backhaul 和 duration limit。
        "distance_limit": np.full((1, 1), np.inf),
        "time_windows": time_windows[None, :, :],
        "service_time": (inst.s / coordinate_scale)[None, :],
        "vehicle_capacity": np.ones((1, 1)),
        "capacity_original": np.full((1, 1), inst.Q),
        "open_route": np.zeros((1, 1), dtype=bool),
        "speed": np.ones((1, 1)),
    }
    for key, value in arrays.items():
        if key != "open_route":
            arrays[key] = np.asarray(value, dtype=np.float32)
    return arrays


def normalization_metadata(inst: Instance,
                           coordinate_scale: float = DEFAULT_COORDINATE_SCALE) -> dict:
    """随结果落盘的尺度说明，避免把模型成本误当成项目目标值。"""
    return {
        "coordinate_and_time_scale": float(coordinate_scale),
        "demand_scale": float(inst.Q),
        "generator": "RouteFinder v0.4.0 MTVRPGenerator",
        "model_distance": "continuous_euclidean",
        "objective_distance": inst.dist_mode,
    }


def actions_to_routes(actions: Iterable[int], n: int) -> list[list[int]]:
    """把含 0 分隔符的动作序列还原为不含仓库的路线。

    不补齐遗漏客户、不去重、不修复约束，这些问题留给独立 checker 报告。
    批量解码会等所有候选结束，提前完成的候选以连续 0 补齐尾部；这些 0 不是空路线。
    序列中间的连续 0 仍保留为空路线，不会被静默删除。
    """
    if n < 1:
        raise ValueError("n 必须大于 0")
    raw = (actions.detach().cpu().reshape(-1).tolist()
           if hasattr(actions, "detach") else list(actions))
    while raw and raw[-1] == 0:
        raw.pop()
    if not raw:
        return []
    routes: list[list[int]] = []
    route: list[int] = []
    for value in raw:
        node = int(value)
        if node != value or not 0 <= node <= n:
            raise ValueError(f"RouteFinder 输出了非法节点 {value!r}；客户数 n={n}")
        if node == 0:
            routes.append(route)
            route = []
        else:
            route.append(node)
    if route or raw[-1] != 0:
        routes.append(route)
    return routes
