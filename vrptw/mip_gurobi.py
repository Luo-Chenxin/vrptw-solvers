"""VRPTW 两下标弧流 MIP（Gurobi）。

模型（仓库拆成出发点 0 和返回点 n+1，客户 C = 1..n）：

    min  Σ c_ij x_ij
    s.t. Σ_j x_ij = 1                       ∀ i ∈ C        (1) 每个客户出去一次
         Σ_i x_ij = 1                       ∀ j ∈ C        (2) 每个客户进来一次
         Σ_j x_0j ≤ K                                      (3) 车辆数上限
         t_j ≥ t_i + s_i + c_ij - M_ij (1 - x_ij)  ∀ (i,j) (4) 时间传递，同时消除子回路
         a_i ≤ t_i ≤ b_i                                   (5) 时间窗（作为变量上下界）
         u_j ≥ u_i + q_j - Q (1 - x_ij)   ∀ i,j ∈ C        (6) 载重传递
         q_i ≤ u_i ≤ Q                                     (7) 容量
    M_ij = max{0, b_i + s_i + c_ij - a_j}   逐弧收紧的 big-M

弧集合只包含 Instance.arc_feasible 判定可能出现的弧（预处理删弧）。
"""

from __future__ import annotations

import time

import gurobipy as gp
from gurobipy import GRB

from .instance import Instance
from .solution import Solution


def build_model(inst: Instance, env: gp.Env | None = None):
    """建模。返回 (model, x, t, u, arcs)，单独拆出来方便测试和查看模型规模。"""
    n = inst.n
    end = n + 1                     # 返回仓库的节点编号
    C = range(1, n + 1)

    # 把节点 end 映射回原始数据里的仓库 0
    def node(k: int) -> int:
        return 0 if k == end else k

    def dist(i: int, j: int) -> float:
        return float(inst.c[node(i), node(j)])

    # 弧集合：从 {0}∪C 出发，到 C∪{end}，并且通过删弧检查
    arcs = [(i, j) for i in [0, *C] for j in [*C, end]
            if i != j and not (i == 0 and j == end)
            and inst.arc_feasible(node(i), node(j))]

    m = gp.Model(f"vrptw_{inst.name}_{n}", env=env)
    x = m.addVars(arcs, vtype=GRB.BINARY, name="x")
    t = m.addVars([0, *C, end], name="t",
                  lb={k: float(inst.a[node(k)]) for k in [0, *C, end]},
                  ub={k: float(inst.b[node(k)]) for k in [0, *C, end]})       # (5)
    u = m.addVars(C, name="u",
                  lb={i: float(inst.q[i]) for i in C}, ub=inst.Q)              # (7)

    m.setObjective(gp.quicksum(dist(i, j) * x[i, j] for i, j in arcs), GRB.MINIMIZE)

    m.addConstrs((x.sum(i, "*") == 1 for i in C), name="out")                 # (1)
    m.addConstrs((x.sum("*", j) == 1 for j in C), name="in")                  # (2)
    m.addConstr(x.sum(0, "*") <= inst.K, name="fleet")                         # (3)

    for i, j in arcs:                                                          # (4)
        a_j = float(inst.a[node(j)])
        b_i = float(inst.b[node(i)])
        s_i = float(inst.s[node(i)])
        M = max(0.0, b_i + s_i + dist(i, j) - a_j)
        if M > 0:   # M = 0 说明约束对所有 t 都自动成立，不用加
            m.addConstr(t[j] >= t[i] + s_i + dist(i, j) - M * (1 - x[i, j]),
                        name=f"time[{i},{j}]")

    for i, j in arcs:                                                          # (6)
        if i != 0 and j != end:
            m.addConstr(u[j] >= u[i] + float(inst.q[j]) - inst.Q * (1 - x[i, j]),
                        name=f"load[{i},{j}]")

    return m, x, t, u, arcs


def solve(inst: Instance, time_limit: float = 60.0, warm_start: Solution | None = None,
          threads: int = 0, verbose: bool = False, env: gp.Env | None = None) -> Solution:
    """求解并返回 Solution。meta 里记录上下界、gap、状态和收敛轨迹。

    超时没证明最优时，routes 是当前最好可行解（可能为空），meta["bound"] 是下界。
    """
    t0 = time.perf_counter()
    m, x, t, u, arcs = build_model(inst, env)
    m.Params.OutputFlag = int(verbose)      # 先关输出，否则后面的参数设置会打印日志
    m.Params.TimeLimit = time_limit
    m.Params.Threads = threads

    n = inst.n
    if warm_start is not None:
        start_arcs = warm_start.arcs(n)
        for a in arcs:
            x[a].Start = 1.0 if a in start_arcs else 0.0

    # 回调：每找到一个更好的可行解，记录 (时间, 上界, 下界)，之后画收敛曲线用
    trace: list[tuple[float, float, float]] = []

    def callback(model, where):
        if where == GRB.Callback.MIPSOL:
            trace.append((model.cbGet(GRB.Callback.RUNTIME),
                          model.cbGet(GRB.Callback.MIPSOL_OBJBST),
                          model.cbGet(GRB.Callback.MIPSOL_OBJBND)))

    m.optimize(callback)

    status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit",
              GRB.INFEASIBLE: "infeasible"}.get(m.Status, f"status_{m.Status}")
    routes = _extract_routes(x, arcs, n) if m.SolCount > 0 else []
    meta = {
        "status": status,
        "obj": m.ObjVal if m.SolCount > 0 else None,
        "bound": m.ObjBound if m.Status != GRB.INFEASIBLE else None,
        "mip_gap": m.MIPGap if m.SolCount > 0 else None,
        "runtime": time.perf_counter() - t0,       # 含建模时间
        "solver_time": m.Runtime,
        "nodes": int(m.NodeCount),
        "n_arcs": len(arcs),
        "n_arcs_full": (n + 1) * n,                 # 不删弧时 0→C、C→C、C→end 的弧数
        "trace": trace,
    }
    return Solution(routes, method="mip_gurobi", meta=meta)


def _extract_routes(x, arcs, n: int) -> list[list[int]]:
    """从 x 的取值还原路线：从仓库 0 的每条出弧开始，顺着后继走到 n+1。"""
    succ = {i: j for (i, j) in arcs if x[i, j].X > 0.5 and i != 0}
    routes = []
    for (i, j) in arcs:
        if i == 0 and x[i, j].X > 0.5:
            route, k = [], j
            while k != n + 1:
                route.append(k)
                k = succ[k]
            routes.append(route)
    return routes
