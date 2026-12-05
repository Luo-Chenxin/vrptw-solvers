import pytest

from vrptw import check
from vrptw.alns_py import _removal_bounds, solve


def test_tiny_optimum(tiny):
    sol = solve(tiny, time_limit=0.2, seed=42)
    res = check(tiny, sol.routes)
    assert res.feasible, res.errors
    assert res.distance == pytest.approx(18)
    assert sol.method == "alns"
    assert sol.meta["status"] == "feasible"


def test_seed_reproducible(tiny):
    a = solve(tiny, time_limit=0.05, seed=7)
    b = solve(tiny, time_limit=0.05, seed=7)
    assert a.routes == b.routes
    assert a.meta["seed"] == b.meta["seed"] == 7


def test_trace_records_only_global_improvements(tiny):
    sol = solve(tiny, time_limit=0.1, seed=42)
    trace = sol.meta["trace"]
    assert trace
    assert all(trace[i][1] > trace[i + 1][1] for i in range(len(trace) - 1))
    assert trace[-1][1] == pytest.approx(check(tiny, sol.routes).distance)
    assert all(0 <= t <= sol.meta["runtime"] for t, _ in trace)


@pytest.mark.parametrize("n, expected", [(3, (3, 3)), (25, (4, 10)), (100, (10, 40))])
def test_removal_bounds(n, expected):
    assert _removal_bounds(n) == expected
