from pathlib import Path

import pytest

gp = pytest.importorskip("gurobipy")

from vrptw import check, load_solomon  # noqa: E402
from vrptw.bks import get_bks  # noqa: E402
from vrptw.mip_gurobi import solve  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "solomon"


def test_tiny_optimum(tiny):
    # 手工枚举：[[1],[3,2]] = 6 + 12 = 18 是最优（[[1,2],[3]] = 20 不是）
    sol = solve(tiny, time_limit=10)
    assert sol.meta["status"] == "optimal"
    assert sol.meta["obj"] == pytest.approx(18)
    res = check(tiny, sol.routes)
    assert res.feasible and res.distance == pytest.approx(18)


def test_tiny_fleet_limit(tiny):
    # 只给 1 辆车：三个客户总需求 12 > 容量 10，必然不可行
    tiny.K = 1
    sol = solve(tiny, time_limit=10)
    assert sol.meta["status"] == "infeasible" and sol.routes == []


def test_warm_start_accepted(tiny):
    from vrptw import Solution
    sol = solve(tiny, time_limit=10, warm_start=Solution([[1, 2], [3]]))
    assert sol.meta["obj"] == pytest.approx(18)
    assert sol.meta["trace"], "回调应至少记录到一个可行解"


@pytest.mark.skipif(not (DATA / "c101.txt").exists(), reason="缺少数据")
@pytest.mark.parametrize("name", ["c101", "r101", "rc101", "c201"])
def test_25_customers_match_bks(name):
    """Gurobi 证明最优后，目标值必须等于 bks.csv（独立验证 BKS 表）。"""
    inst = load_solomon(DATA / f"{name}.txt", n=25)
    sol = solve(inst, time_limit=60)
    assert sol.meta["status"] == "optimal"
    assert sol.meta["obj"] == pytest.approx(get_bks(name, 25), abs=1e-6)  # 求解器最优值 = bks
    res = check(inst, sol.routes)
    assert res.feasible, res.errors
    assert res.distance == pytest.approx(sol.meta["obj"], abs=1e-6)  # 求解器报告值 = 裁判重算值
