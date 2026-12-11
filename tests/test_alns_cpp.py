import pytest

from vrptw import check
from vrptw.alns_cpp import solve
from vrptw.alns_py import ALNS_CONFIGS


def test_cpp_tiny_optimum(tiny):
    sol = solve(tiny, time_limit=10.0, seed=42, config="baseline",
                iteration_limit=200)
    result = check(tiny, sol.routes)
    assert result.feasible, result.errors
    assert result.distance == pytest.approx(18)
    assert sol.method == "alns_cpp"
    assert sol.meta["status"] == "feasible"
    assert sol.meta["config"] == "baseline"
    assert sol.meta["objective"] == pytest.approx(result.distance)


@pytest.mark.parametrize("config", list(ALNS_CONFIGS))
def test_cpp_each_config_returns_checked_solution(tiny, config):
    sol = solve(tiny, time_limit=10.0, seed=7, config=config,
                iteration_limit=200)
    result = check(tiny, sol.routes)
    assert result.feasible, result.errors
    assert sol.meta["config"] == config
    assert sol.meta["iterations"] == 200
    assert sol.meta["destroy_operators"] == list(ALNS_CONFIGS[config].destroy_operators)
    assert sol.meta["repair_operators"] == list(ALNS_CONFIGS[config].repair_operators)
    assert sol.meta["objective"] == pytest.approx(result.distance)
    assert sol.meta["trace"][-1][1] == pytest.approx(result.distance)


def test_cpp_fixed_iterations_are_strictly_reproducible(tiny):
    a = solve(tiny, time_limit=10.0, seed=7, config="full", iteration_limit=500)
    b = solve(tiny, time_limit=10.0, seed=7, config="full", iteration_limit=500)
    assert a.routes == b.routes
    assert a.meta["iterations"] == b.meta["iterations"] == 500
    assert a.meta["accepted"] == b.meta["accepted"]
    assert a.meta["operator_stats"] == b.meta["operator_stats"]
    assert a.meta["final_weights"] == b.meta["final_weights"]
    assert a.meta["weight_history"] == b.meta["weight_history"]
    # 时间戳不属于可复现内容；目标值改进序列必须一致。
    assert [obj for _, obj in a.meta["trace"]] == [obj for _, obj in b.meta["trace"]]


def test_cpp_trace_records_only_global_improvements(tiny):
    sol = solve(tiny, time_limit=10.0, seed=42, config="full",
                iteration_limit=300)
    trace = sol.meta["trace"]
    assert trace
    assert all(trace[i][1] > trace[i + 1][1] for i in range(len(trace) - 1))
    assert trace[-1][1] == pytest.approx(check(tiny, sol.routes).distance)
    assert all(0 <= t <= sol.meta["runtime"] for t, _ in trace)


def test_cpp_operator_statistics_and_weight_history(tiny):
    sol = solve(tiny, time_limit=10.0, seed=42, config="full",
                iteration_limit=200)
    stats = sol.meta["operator_stats"]
    assert sum(v["selected"] for k, v in stats.items()
               if k.startswith("destroy.")) == 200
    assert sum(v["selected"] for k, v in stats.items()
               if k.startswith("repair.")) == 200
    assert all(weight > 0 for group in sol.meta["final_weights"].values()
               for weight in group.values())
    assert [record[0] for record in sol.meta["weight_history"]["destroy"]] == [
        50, 100, 150, 200
    ]
    assert sol.meta["iterations_per_second"] > 0


def test_cpp_nonadaptive_weights_stay_at_one(tiny):
    sol = solve(tiny, time_limit=10.0, seed=42, config="equal_weight",
                iteration_limit=200)
    assert all(weight == 1.0 for group in sol.meta["final_weights"].values()
               for weight in group.values())


def test_cpp_unknown_config_fails_before_native_search(tiny):
    with pytest.raises(ValueError, match="未知 ALNS 配置"):
        solve(tiny, time_limit=0.1, seed=42, config="not_a_config",
              iteration_limit=10)


def test_cpp_rejects_negative_iteration_limit(tiny):
    with pytest.raises(ValueError, match="iteration_limit"):
        solve(tiny, time_limit=1.0, seed=42, config="baseline",
              iteration_limit=-1)
