from pathlib import Path

import pytest

from vrptw import check, load_solomon

DATA = Path(__file__).resolve().parents[1] / "data" / "solomon"

# 手工构造的 3 客户小算例。距离都是整数，两种口径结果相同。
#   仓库 (0,0)，客户1 (3,0)，客户2 (3,4)，客户3 (0,4)
#   容量 10，每个客户需求 4，客户3 的时间窗很窄 [0, 6]
TINY = """TINY

VEHICLE
NUMBER     CAPACITY
  3         10

CUSTOMER
CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE   TIME

    0       0          0          0          0        100          0
    1       3          0          4          0         20          1
    2       3          4          4          0         50          1
    3       0          4          4          0          6          1
"""


@pytest.fixture
def tiny(tmp_path):
    p = tmp_path / "tiny.txt"
    p.write_text(TINY)
    return load_solomon(p)


def test_tiny_instance_parsed(tiny):
    assert (tiny.n, tiny.K, tiny.Q) == (3, 3, 10)
    assert tiny.c[1, 2] == 4 and tiny.c[0, 2] == 5


def test_feasible(tiny):
    # 路线1: 0 -3-> 1 -4-> 2 -5-> 0 = 12；路线2: 0 -4-> 3 -4-> 0 = 8
    res = check(tiny, [[1, 2], [3]])
    assert res.feasible, res.errors
    assert res.distance == pytest.approx(20)
    assert res.n_vehicles == 2


def test_overload(tiny):
    res = check(tiny, [[1, 2, 3]])
    assert not res.feasible
    assert any("超载" in e for e in res.errors)


def test_late(tiny):
    # 到客户3 的时刻 = 5(到2) + 1(服务) + 3 = 9 > 6
    res = check(tiny, [[2, 3], [1]])
    assert not res.feasible
    assert any("客户 3" in e and "迟到" in e for e in res.errors)


def test_waiting_causes_late(tiny):
    # 客户1 的时间窗改成 [10, 20]：3 时刻到达，要等到 10 才能开始服务。
    # 服务完是 11，再走 4 到客户2 是 15 > 12，迟到。
    # 如果校验器忘了“早到要等待”，会算成 8 到达客户2，误判为可行。
    tiny.a[1], tiny.b[2] = 10, 12
    res = check(tiny, [[1, 2], [3]])
    assert not res.feasible
    assert any("客户 2" in e and "迟到 3.00" in e for e in res.errors)


def test_missing_and_duplicate(tiny):
    assert any("缺失" in e for e in check(tiny, [[1, 2]]).errors)
    assert any("重复" in e for e in check(tiny, [[1, 2], [3, 1]]).errors)


def test_invalid_id(tiny):
    assert not check(tiny, [[1, 2, 3, 4]]).feasible


def test_too_many_vehicles(tiny):
    tiny.K = 2
    res = check(tiny, [[1], [2], [3]])
    assert any("车辆数" in e for e in res.errors)


def test_depot_deadline(tiny):
    # 把仓库关门时间改成 10：路线 [1,2] 回仓库时刻 = 8 + 1 + 5 = 14 > 10
    tiny.b[0] = 10
    res = check(tiny, [[1, 2], [3]])
    assert any("回仓库" in e for e in res.errors)


# SINTEF 公布的 C101（100 客户）BKS 路线：10 辆车，双精度距离 828.94
C101_BKS = [
    [81, 78, 76, 71, 70, 73, 77, 79, 80],
    [57, 55, 54, 53, 56, 58, 60, 59],
    [98, 96, 95, 94, 92, 93, 97, 100, 99],
    [32, 33, 31, 35, 37, 38, 39, 36, 34],
    [13, 17, 18, 19, 15, 16, 14, 12],
    [90, 87, 86, 83, 82, 84, 85, 88, 89, 91],
    [43, 42, 41, 40, 44, 46, 45, 48, 51, 50, 52, 49, 47],
    [67, 65, 63, 62, 74, 72, 61, 64, 68, 66, 69],
    [5, 3, 7, 8, 10, 11, 9, 6, 4, 2, 1, 75],
    [20, 24, 25, 27, 29, 30, 28, 26, 23, 22, 21],
]


@pytest.mark.skipif(not (DATA / "c101.txt").exists(), reason="缺少 c101.txt")
@pytest.mark.parametrize("dist_mode, expected", [("double", 828.94), ("truncate1", 827.3)])
def test_c101_bks_route(dist_mode, expected):
    """验证距离口径：同一组路线，两种口径算出的距离分别等于两类文献公布的值。"""
    inst = load_solomon(DATA / "c101.txt", dist_mode=dist_mode)
    res = check(inst, C101_BKS)
    assert res.feasible, res.errors
    assert res.n_vehicles == 10
    assert res.distance == pytest.approx(expected, abs=0.005)
