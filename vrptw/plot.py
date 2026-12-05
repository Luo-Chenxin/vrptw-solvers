"""路线图、时间线图和收敛曲线。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # 无图形界面也能保存图片（WSL 里没有显示器）
import matplotlib.pyplot as plt  # noqa: E402

from .instance import Instance  # noqa: E402


def plot_routes(inst: Instance, routes: list[list[int]], title: str = "",
                path: str | Path | None = None, ax=None):
    """画出仓库、客户和每条路线。给了 path 就保存成图片。"""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 6))
    # ≤10 条路线用 tab10（颜色区分度高）；更多时用 tab20
    cmap, ncol = (plt.get_cmap("tab10"), 10) if len(routes) <= 10 else (plt.get_cmap("tab20"), 20)
    for k, r in enumerate(routes):
        path_nodes = [0, *r, 0]
        ax.plot(inst.x[path_nodes], inst.y[path_nodes], "-", lw=1.2,
                color=cmap(k % ncol), alpha=0.9)
    ax.scatter(inst.x[1:], inst.y[1:], s=14, c="black", zorder=3)
    ax.scatter([inst.x[0]], [inst.y[0]], s=120, marker="s", c="red", zorder=4, label="depot")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if own_fig and path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return ax


def plot_convergence(traces: dict[str, list], bks: float | None = None,
                     title: str = "", path: str | Path | None = None):
    """收敛曲线：每种方法一条线，横轴时间（秒），纵轴目标值。

    traces: {方法名: trace}，trace 的每个元素是
        - (t, obj)        —— OR-Tools / ALNS 这种只有上界的
        - (t, best, bound)—— MIP 这种同时有上下界的（bound 画成同色虚线）
    bks: 已知最优解，画成水平参考线，方便一眼看出离最优还有多远。
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, tr in traces.items():
        if not tr:
            continue
        ts = [p[0] for p in tr]
        objs = [p[1] for p in tr]
        line, = ax.plot(ts, objs, "-", lw=1.4, label=label)
        if len(tr[0]) >= 3:                      # MIP：补下界虚线
            ax.plot(ts, [p[2] for p in tr], "--", lw=1.2, color=line.get_color(),
                    label=f"{label} bound")
    if bks is not None:
        ax.axhline(bks, color="black", ls=":", lw=1, label=f"BKS {bks}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("objective")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return ax


def plot_timeline(inst: Instance, routes: list[list[int]], title: str = "",
                  path: str | Path | None = None):
    """时间线图：每辆车一行，画出行驶、等待、服务三种状态。

    能一眼看出"窄时间窗导致大量等待"。只依赖 Instance 和 routes，
    时间从 checker 同样的递推规则算（早到等待）。
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.5 * len(routes) + 1)))
    horizon = inst.b[0]

    # ── 统一配色方案 ──
    C_TRAVEL = "#666666"      # 深灰：行驶
    C_WAIT   = "#FFD966"      # 明黄：等待
    C_SERVE  = "#3498DB"      # 深蓝：服务

    for k, r in enumerate(routes):
        y = len(routes) - k                     # 第一辆车画在最上面
        t, prev = inst.a[0], 0
        for c in [*r, 0]:
            arrive = t + inst.s[prev] + inst.c[prev, c]
            start = max(arrive, inst.a[c])      # 早到就等
            # 行驶段（prev → c）
            ax.plot([t + inst.s[prev], arrive], [y, y], color=C_TRAVEL, lw=1)
            # 等待段
            if start > arrive + 1e-9:
                ax.barh(y, start - arrive, left=arrive, height=0.5,
                        color=C_WAIT, edgecolor="none")
            # 服务段（回仓库时 s[0]=0，不显示）
            if inst.s[c] > 0:
                ax.barh(y, inst.s[c], left=start, height=0.5,
                        color=C_SERVE, edgecolor="none")
            t, prev = start, c

    ax.legend(handles=[Line2D([0], [0], color=C_TRAVEL, lw=1, label="travel"),
                       Patch(fc=C_WAIT, label="wait"),
                       Patch(fc=C_SERVE, label="service")],
              fontsize=8, loc="upper right")
    ax.set_yticks([len(routes) - k for k in range(len(routes))],
                  [f"veh {k + 1}" for k in range(len(routes))], fontsize=8)
    ax.set_xlim(0, horizon)
    ax.set_xlabel("time")
    ax.set_title(title, fontsize=10)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return ax
