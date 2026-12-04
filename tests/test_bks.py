from pathlib import Path

import pytest

from vrptw.bks import BKS_PATH, _table, gap, get_bks

DATA = Path(__file__).resolve().parents[1] / "data" / "solomon"


def test_table_covers_all_instances():
    names = {p.stem for p in DATA.glob("*.txt")}
    if not names:
        pytest.skip("没有 Solomon 数据")
    keys = _table(str(BKS_PATH))
    for name in names:
        for n in (25, 50, 100):
            assert (name, n, "truncate1") in keys, (name, n)


def test_known_values():
    assert get_bks("c101", 25) == 191.3
    assert get_bks("C101", 100) == 827.3          # 大小写不敏感
    assert get_bks("r204", 100) == 731.3          # 另一个来源
    assert get_bks("c101", 100, "double") is None  # 没有这个口径就返回 None


def test_gap():
    assert gap(110, 100) == pytest.approx(10)
    assert gap(100, None) is None


def test_gap_no_negative_zero():
    assert str(round(gap(191.29999999999998, 191.3), 2)) == "0.0"
