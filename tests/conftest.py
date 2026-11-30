import pytest
from vrptw import load_solomon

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