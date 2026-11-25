"""Solomon VRPTW 算例读取。

约定（全项目统一）：
- 节点 0 是仓库，1..n 是客户。
- 距离 = 欧氏距离，行驶时间 = 距离（速度为 1）。
- dist_mode:
    "truncate1": 截断到一位小数（精确算法文献口径，如 C101-100 最优 827.3）
    "double":    双精度（启发式文献口径，如 C101-100 BKS 828.94）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIST_MODES = ("truncate1", "double")


@dataclass
class Instance:
    name: str
    n: int              # 客户数（不含仓库）
    K: int              # 可用车辆数上限
    Q: float            # 车辆容量
    x: np.ndarray       # 以下数组长度均为 n+1，下标 0 是仓库
    y: np.ndarray
    q: np.ndarray       # 需求
    a: np.ndarray       # 时间窗开始 (READY TIME)
    b: np.ndarray       # 时间窗结束 (DUE DATE)
    s: np.ndarray       # 服务时长
    c: np.ndarray       # (n+1)x(n+1) 距离矩阵 = 行驶时间矩阵
    dist_mode: str

    def arc_feasible(self, i: int, j: int) -> bool:
        """弧 (i, j) 是否可能出现在某个可行解里（预处理删弧用）。

        i、j 都是 0..n 的节点编号，0 表示仓库。三条规则：
        1. 最早从 i 出发也赶不上 j 的时间窗
        2. i、j 两个客户的需求加起来就超载
        3. 服务完 j 立刻返回仓库也赶不上仓库关门
        """
        if i == j:
            return False
        a, b, s, c, q = self.a, self.b, self.s, self.c, self.q
        if a[i] + s[i] + c[i, j] > b[j]:
            return False
        if i != 0 and j != 0 and q[i] + q[j] > self.Q:
            return False
        if j != 0:
            # 到达 j 的最早服务开始时刻，再加服务和返程
            t_j = max(a[j], a[i] + s[i] + c[i, j])
            if t_j + s[j] + c[j, 0] > b[0]:
                return False
        return True


def distance_matrix(x: np.ndarray, y: np.ndarray, dist_mode: str) -> np.ndarray:
    if dist_mode not in DIST_MODES:
        raise ValueError(f"dist_mode 必须是 {DIST_MODES} 之一，收到 {dist_mode!r}")
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    if dist_mode == "truncate1":
        # 截断（不是四舍五入）。加 1e-9 防止 7.0 这类值因浮点误差变成 6.9
        d = np.floor(d * 10 + 1e-9) / 10
    return d


def load_solomon(path: str | Path, n: int | None = None,
                 dist_mode: str = "truncate1") -> Instance:
    """读取 Solomon 格式文件。n 不为 None 时只保留前 n 个客户（25/50 客户版本）。"""
    path = Path(path)
    lines = path.read_text().splitlines()

    name = lines[0].strip().lower()
    K = Q = None
    rows = []
    for k, line in enumerate(lines):
        if line.strip().upper().startswith("NUMBER") and K is None:
            K, Q = (int(v) for v in lines[k + 1].split())
        parts = line.split()
        # 数据行：7 个数字（编号 x y 需求 ready due service）
        if len(parts) == 7 and all(_is_number(p) for p in parts):
            rows.append([float(p) for p in parts])
    if K is None or not rows:
        raise ValueError(f"{path} 不是可识别的 Solomon 格式")

    data = np.array(rows)
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError(f"{path} 的客户编号不是 0..N 连续的")

    n_total = len(data) - 1
    if n is None:
        n = n_total
    if not 1 <= n <= n_total:
        raise ValueError(f"n={n} 超出范围 1..{n_total}")
    data = data[: n + 1]

    x, y = data[:, 1], data[:, 2]
    return Instance(
        name=name, n=n, K=K, Q=float(Q),
        x=x, y=y, q=data[:, 3], a=data[:, 4], b=data[:, 5], s=data[:, 6],
        c=distance_matrix(x, y, dist_mode), dist_mode=dist_mode,
    )


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False
