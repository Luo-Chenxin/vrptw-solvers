import math
import random
from dataclasses import replace

import pytest

import vrptw.alns_operators as operators
from vrptw import check
from vrptw.alns_operators import (
    _insertion_options,
    _ranked_index,
    _regret_value,
    _relatedness,
    greedy_repair,
    random_removal,
    regret_2_repair,
    regret_3_repair,
    route_removal,
    shaw_removal,
    worst_removal,
)


class FixedRandom(random.Random):
    """提供排名选择需要的 random()"""

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def choice(self, seq):                     # 永远取第一个
        return seq[0]

    def sample(self, population, k, *, counts=None):   # 永远取前 k 个
        return list(population[:k])

    def shuffle(self, x, random=None):         # 固定做"反转"而不是不动
        x.reverse()


@pytest.mark.parametrize("destroy", [random_removal, worst_removal, shaw_removal, route_removal])
def test_destroy_preserves_customers_and_input(tiny, destroy):
    routes = [[3, 1], [2]]
    original = [route.copy() for route in routes]
    partial, removed = destroy(tiny, routes, 2, random.Random(42))

    assert routes == original
    assert len(removed) == len(set(removed)) == 2
    assert sorted(removed + [c for route in partial for c in route]) == [1, 2, 3]
    assert set(removed).isdisjoint(c for route in partial for c in route)
    assert all(partial)


def test_worst_removal_recomputes_and_prefers_largest_saving(tiny):
    # 路线 [1,2] 中删除客户 1/2 的距离收益分别为 2/6。
    partial, removed = worst_removal(tiny, [[1, 2]], 1, FixedRandom(0.0))
    assert removed == [2]
    assert partial == [[1]]


def test_rank_randomization_covers_both_ends():
    assert _ranked_index(5, FixedRandom(0.0)) == 0
    assert _ranked_index(5, FixedRandom(1.0 - 1e-12)) == 4


def test_shaw_relatedness_combines_distance_time_and_demand(tiny):
    relatedness = _relatedness(tiny)
    # 客户 1 与 2 距离更近；所有客户需求相同，因此需求项为 0。
    assert relatedness[1][2] < relatedness[1][3]
    assert relatedness[1][2] == pytest.approx(relatedness[2][1])
    assert relatedness[1][1] == 0.0
    assert all(math.isfinite(value) for row in relatedness for value in row)


def test_shaw_normalization_handles_zero_denominators(tiny):
    due = tiny.b.copy()
    due[0] = tiny.a[0]
    degenerate = replace(tiny, Q=0.0, b=due)
    relatedness = _relatedness(degenerate)
    assert all(math.isfinite(value) for row in relatedness for value in row)


def test_route_removal_removes_a_whole_eligible_route(tiny):
    routes = [[3, 1], [2]]
    partial, removed = route_removal(tiny, routes, 2, random.Random(42))
    assert any(set(route).issubset(removed) for route in routes)
    assert len(removed) == 2
    assert all(partial)


def test_route_removal_falls_back_when_every_route_is_too_long(tiny):
    routes = [[1, 2, 3]]
    partial, removed = route_removal(tiny, routes, 1, random.Random(42))
    assert len(removed) == 1
    assert len(partial) == 1
    assert len(partial[0]) == 2


def test_regret_definition_and_insufficient_options():
    options = [(2.0, []), (5.0, []), (11.0, [])]
    assert _regret_value(options, 2) == pytest.approx(3.0)
    assert _regret_value(options, 3) == pytest.approx(12.0)
    assert _regret_value(options[:1], 2) == math.inf
    with pytest.raises(ValueError, match="至少需要 1 个"):
        _regret_value([], 2)


def test_regret_prioritizes_customer_with_too_few_options(tiny, monkeypatch):
    def fake_options(_inst, routes, customer):
        if not routes:
            if customer == 1:
                return [(5.0, [[1]])]  # 不足 2 个选项，regret-2 为无穷大
            return [(0.0, [[2]]), (1.0, [[2]])]
        # repair 还会继续插入第二个客户，测试桩必须基于第一轮结果构造候选。
        if routes == [[1]] and customer == 2:
            return [(0.0, [[1, 2]])]
        if routes == [[2]] and customer == 1:
            return [(0.0, [[2, 1]])]
        raise AssertionError(f"意外的修复状态：routes={routes}, customer={customer}")

    monkeypatch.setattr(operators, "_insertion_options", fake_options)
    result = regret_2_repair(tiny, [], [1, 2], random.Random(42))
    assert result == [[1, 2]]


def test_regret_fails_when_any_customer_has_no_feasible_option(tiny, monkeypatch):
    monkeypatch.setattr(operators, "_insertion_options", lambda *args: [])
    assert regret_2_repair(tiny, [], [1], random.Random(42)) is None


def test_regret_options_keep_only_best_position_per_route(tiny):
    options = _insertion_options(tiny, [[1]], customer=2)
    # 一条现有路线 + 一条新路线，而不是同一路线的多个间隙重复计为 regret 选项。
    assert len(options) == 2
    assert options[0][0] <= options[1][0]


@pytest.mark.parametrize("repair", [greedy_repair, regret_2_repair, regret_3_repair])
def test_repair_constructs_complete_feasible_solution(tiny, repair):
    routes = repair(tiny, [], [1, 2, 3], random.Random(42))
    assert routes is not None
    result = check(tiny, routes)
    assert result.feasible, result.errors
