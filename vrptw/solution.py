"""所有求解器统一输出的解格式。

routes: 路线列表，每条路线是不含仓库的客户编号序列，例如 [[3, 1], [2]]。
目标值不信任求解器自己报告的数字，统一由 checker.check() 重新计算。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Solution:
    routes: list[list[int]]
    method: str = ""
    meta: dict = field(default_factory=dict)   # 求解时间、种子、MIP bound 等

    @property
    def n_vehicles(self) -> int:
        return len(self.routes)

    def arcs(self, n: int) -> set[tuple[int, int]]:
        """转成 MIP 两下标模型的弧集合。返回仓库用节点 n+1 表示（与 MIP 模型一致）。"""
        result = set()
        for r in self.routes:
            path = [0, *r, n + 1]
            result.update(zip(path[:-1], path[1:]))
        return result
