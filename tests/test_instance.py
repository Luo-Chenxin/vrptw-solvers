from pathlib import Path

import numpy as np
import pytest

from vrptw import load_solomon
from vrptw.instance import distance_matrix

DATA = Path(__file__).resolve().parents[1] / "data" / "solomon"
ALL_FILES = sorted(DATA.glob("*.txt"))


def test_truncate_not_round():
    # (0,0)-(1,2.9)：sqrt(1 + 8.41) = 3.0675... → 截断得 3.0，四舍五入会得 3.1
    x, y = np.array([0.0, 1.0]), np.array([0.0, 2.9])
    assert distance_matrix(x, y, "truncate1")[0, 1] == pytest.approx(3.0)
    assert distance_matrix(x, y, "double")[0, 1] == pytest.approx(3.0675723)


def test_integer_distance_not_lost():
    # 3-4-5 三角形：整数距离截断后必须保持不变。
    # 注意：这个用例里 5.0*10 恰好是精确的 50，去掉 instance.py 的 +1e-9 它也能通过；
    # Solomon 坐标都是整数，实测 56 个算例没有距离受浮点误差影响。+1e-9 是防御性写法。
    x, y = np.array([0.0, 3.0]), np.array([0.0, 4.0])
    assert distance_matrix(x, y, "truncate1")[0, 1] == 5.0


def test_bad_dist_mode():
    with pytest.raises(ValueError):
        distance_matrix(np.zeros(2), np.zeros(2), "round")


@pytest.mark.skipif(not ALL_FILES, reason="没有 Solomon 数据")
def test_all_files_parse():
    assert len(ALL_FILES) == 56
    for f in ALL_FILES:
        inst = load_solomon(f)
        assert inst.n == 100, f.name
        assert inst.c.shape == (101, 101)
        assert np.allclose(np.diag(inst.c), 0)
        assert inst.a[0] == 0 and inst.q[0] == 0


@pytest.mark.skipif(not (DATA / "c101.txt").exists(), reason="缺少 c101.txt")
def test_c101_header_and_subset():
    inst = load_solomon(DATA / "c101.txt", n=25)
    assert (inst.name, inst.n, inst.K, inst.Q) == ("c101", 25, 25, 200)
    assert inst.b[0] == 1236
    assert len(inst.a) == 26 and inst.c.shape == (26, 26)
    # 客户 1: 45 68 10 912 967 90
    assert (inst.x[1], inst.y[1], inst.q[1], inst.a[1], inst.b[1], inst.s[1]) == (45, 68, 10, 912, 967, 90)


def test_n_out_of_range():
    if not (DATA / "c101.txt").exists():
        pytest.skip()
    with pytest.raises(ValueError):
        load_solomon(DATA / "c101.txt", n=101)


@pytest.mark.skipif(not (DATA / "c101.txt").exists(), reason="缺少 c101.txt")
def test_arc_preprocessing_keeps_bks_arcs():
    """预处理删掉的弧绝不能出现在已知最优解里（删弧必须是安全的）。"""
    from .test_checker import C101_BKS
    inst = load_solomon(DATA / "c101.txt")
    for r in C101_BKS:
        path = [0, *r, 0]
        for i, j in zip(path[:-1], path[1:]):
            assert inst.arc_feasible(i, j), (i, j)
