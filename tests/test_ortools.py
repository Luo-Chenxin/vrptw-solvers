from pathlib import Path

import pytest

pytest.importorskip("ortools")

from vrptw import check, load_solomon  # noqa: E402
from vrptw.ortools_routing import solve  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "solomon"


def test_tiny_optimum(tiny):
    sol = solve(tiny, time_limit=1)
    res = check(tiny, sol.routes)
    assert res.feasible and res.distance == pytest.approx(18)


@pytest.mark.skipif(not (DATA / "r101.txt").exists(), reason="缺少数据")
def test_tight_windows_feasible():
    """R101-100 时间窗很紧：默认的插入法初始解必须能找到可行解（PATH_CHEAPEST_ARC 找不到）。"""
    inst = load_solomon(DATA / "r101.txt")
    res = check(inst, solve(inst, time_limit=3).routes)
    assert res.feasible, res.errors


@pytest.mark.skipif(not (DATA / "r101.txt").exists(), reason="缺少数据")
def test_double_mode_feasible():
    """double 口径：行驶时间向上取整，OR-Tools 的解在真实距离下也必须可行。"""
    inst = load_solomon(DATA / "r101.txt", n=50, dist_mode="double")
    res = check(inst, solve(inst, time_limit=3).routes)
    assert res.feasible, res.errors
