"""路线图和收敛曲线。"""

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
