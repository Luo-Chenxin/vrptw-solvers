import pytest
import random

from vrptw import check
from vrptw.alns_py import (
    ALNS_CONFIGS,
    _accept,
    _removal_bounds,
    _update_weights,
    solve,
)


def test_tiny_optimum(tiny):
    sol = solve(tiny, time_limit=0.2, seed=42, config='baseline')
    res = check(tiny, sol.routes)
    assert res.feasible, res.errors
    assert res.distance == pytest.approx(18)
    assert sol.method == "alns"
    assert sol.meta["status"] == "feasible"
    assert sol.meta["config"] == "baseline"


def test_seed_reproducible(tiny):
    a = solve(tiny, time_limit=0.05, seed=7, config='baseline')
    b = solve(tiny, time_limit=0.05, seed=7, config='baseline')
    assert a.routes == b.routes
    assert a.meta["seed"] == b.meta["seed"] == 7


def test_trace_records_only_global_improvements(tiny):
    sol = solve(tiny, time_limit=0.1, seed=42, config='baseline')
    trace = sol.meta["trace"]
    assert trace
    assert all(trace[i][1] > trace[i + 1][1] for i in range(len(trace) - 1))
    assert trace[-1][1] == pytest.approx(check(tiny, sol.routes).distance)
    assert all(0 <= t <= sol.meta["runtime"] for t, _ in trace)


@pytest.mark.parametrize("n, expected", [(3, (3, 3)), (25, (4, 10)), (100, (10, 40))])
def test_removal_bounds(n, expected):
    assert _removal_bounds(n) == expected


@pytest.mark.parametrize("config", list(ALNS_CONFIGS))
def test_each_config_returns_checked_solution(tiny, config):
    sol = solve(tiny, time_limit=0.05, seed=7, config=config)
    result = check(tiny, sol.routes)
    assert result.feasible, result.errors
    assert sol.meta["config"] == config
    assert sol.meta["trace"][-1][1] == pytest.approx(result.distance)
    assert sol.meta["destroy_operators"] == list(ALNS_CONFIGS[config].destroy_operators)
    assert sol.meta["repair_operators"] == list(ALNS_CONFIGS[config].repair_operators)
    if not ALNS_CONFIGS[config].adaptive:
        assert all(weight == 1.0 for group in sol.meta["final_weights"].values()
                   for weight in group.values())


def test_full_operator_statistics_account_for_every_iteration(tiny):
    sol = solve(tiny, time_limit=0.1, seed=42, config="full")
    stats = sol.meta["operator_stats"]
    iterations = sol.meta["iterations"]
    assert iterations > 0
    assert sum(v["selected"] for k, v in stats.items()
               if k.startswith("destroy.")) == iterations
    assert sum(v["selected"] for k, v in stats.items()
               if k.startswith("repair.")) == iterations
    assert all(weight > 0 for group in sol.meta["final_weights"].values()
               for weight in group.values())


def test_weight_update_ignores_unused_operator_and_resets_segment():
    weights = {"used": 1.0, "unused": 1.0}
    usage = {"used": 2, "unused": 0}
    scores = {"used": 3.0, "unused": 0.0}
    _update_weights(weights, usage, scores)
    assert weights["used"] == pytest.approx(1.05)
    assert weights["unused"] == 1.0
    assert usage == {"used": 0, "unused": 0}
    assert scores == {"used": 0.0, "unused": 0.0}


def test_improve_only_rejects_equal_and_worse_solutions():
    rng = random.Random(42)
    assert _accept(-1e-3, temperature=0.0, rng=rng, acceptance="improve_only")
    assert not _accept(0.0, temperature=100.0, rng=rng, acceptance="improve_only")
    assert not _accept(1.0, temperature=100.0, rng=rng, acceptance="improve_only")


def test_unknown_config_fails_before_search(tiny):
    with pytest.raises(ValueError, match="未知 ALNS 配置"):
        solve(tiny, time_limit=0.1, seed=42, config="not_a_config")
