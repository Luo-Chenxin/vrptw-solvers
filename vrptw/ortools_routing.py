"""OR-Tools Routing 求解 VRPTW（工业界常用的启发式基线）。

OR-Tools 只接受整数的距离和时间，所以要先放大成整数：
- truncate1 口径：距离只有一位小数，乘 10 后正好是整数，没有误差。
- double 口径：乘 SCALE_DOUBLE 后取整。成本四舍五入；行驶时间向上取整（ceil），
  这样 OR-Tools 认为可行的解，在真实距离下也一定可行（保守近似）。
无论哪种口径，最终目标值都由 checker 按真实距离重算，不用 OR-Tools 报告的整数。

搜索策略：先构造初始解，再用引导局部搜索（GLS）改进到时间用完。
初始解默认用 PARALLEL_CHEAPEST_INSERTION：实测 PATH_CHEAPEST_ARC（以及 AUTOMATIC）
在 R101/RC101/R105/RC105 这类紧时间窗的 100 客户算例上连可行解都构造不出来，
贪心地“接最近的点”很容易把后面的客户逼进死角；插入法每步都检查时间窗，更稳。
"""

from __future__ import annotations

import math
import time

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from .instance import Instance
from .solution import Solution

SCALE_DOUBLE = 1000


def solve(inst: Instance, time_limit: float = 30.0, first_solution: str = "PARALLEL_CHEAPEST_INSERTION",
          verbose: bool = False) -> Solution:
    t0 = time.perf_counter()
    N = inst.n + 1
    if inst.dist_mode == "truncate1":
        scale = 10
        cost = [[round(inst.c[i, j] * scale) for j in range(N)] for i in range(N)]
        travel = cost
    else:
        scale = SCALE_DOUBLE
        cost = [[round(inst.c[i, j] * scale) for j in range(N)] for i in range(N)]
        travel = [[math.ceil(inst.c[i, j] * scale - 1e-9) for j in range(N)] for i in range(N)]
    a = [round(v * scale) for v in inst.a]
    b = [round(v * scale) for v in inst.b]
    s = [round(v * scale) for v in inst.s]
    q = [int(v) for v in inst.q]

    # 节点编号 0..n，K 辆车，都从 0 出发回到 0
    manager = pywrapcp.RoutingIndexManager(N, inst.K, 0)
    routing = pywrapcp.RoutingModel(manager)

    # OR-Tools 内部用 index，和节点编号不同，回调里要用 manager 转换
    def cost_cb(fi, ti):
        return cost[manager.IndexToNode(fi)][manager.IndexToNode(ti)]

    def time_cb(fi, ti):
        i, j = manager.IndexToNode(fi), manager.IndexToNode(ti)
        return s[i] + travel[i][j]          # 服务时间算在出发节点上，和 checker 一致

    def demand_cb(fi):
        return q[manager.IndexToNode(fi)]

    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(cost_cb))

    # 时间维度：slack 允许早到等待；不强制从 0 时刻出发
    horizon = b[0]
    routing.AddDimension(routing.RegisterTransitCallback(time_cb),
                         horizon, horizon, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    for node in range(1, N):
        time_dim.CumulVar(manager.NodeToIndex(node)).SetRange(a[node], b[node])
    for v in range(inst.K):
        time_dim.CumulVar(routing.Start(v)).SetRange(a[0], b[0])
        time_dim.CumulVar(routing.End(v)).SetRange(a[0], b[0])     # 按时回仓库

    # 容量维度
    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterUnaryTransitCallback(demand_cb), 0, [int(inst.Q)] * inst.K, True, "Load")

    # 记录每次找到更好解的 (时间, 目标值)，单位换回原始距离。
    # 回调在每个被接受的解上都会触发（GLS 会接受变差的解），所以只记录变好的。
    trace: list[tuple[float, float]] = []

    def on_solution():
        obj = routing.CostVar().Value() / scale
        if not trace or obj < trace[-1][1] - 1e-9:
            trace.append((time.perf_counter() - t0, obj))

    routing.AddAtSolutionCallback(on_solution)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = getattr(routing_enums_pb2.FirstSolutionStrategy, first_solution)
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(time_limit * 1000))
    params.log_search = verbose

    assignment = routing.SolveWithParameters(params)

    routes: list[list[int]] = []
    if assignment is not None:
        for v in range(inst.K):
            idx = routing.Start(v)
            route = []
            idx = assignment.Value(routing.NextVar(idx))
            while not routing.IsEnd(idx):
                route.append(manager.IndexToNode(idx))
                idx = assignment.Value(routing.NextVar(idx))
            if route:                       # 没用到的车不算一条路线
                routes.append(route)

    meta = {
        "status": "feasible" if assignment is not None else "no_solution",
        "obj": assignment.ObjectiveValue() / scale if assignment is not None else None,
        "runtime": time.perf_counter() - t0,
        "trace": trace,
        "time_limit": time_limit,
        "first_solution": first_solution,
    }
    return Solution(routes, method="ortools", meta=meta)
