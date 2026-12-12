import numpy as np
import pandas as pd
import pytest

import experiments.compare_routefinder as compare_routefinder
from experiments.compare_routefinder import _record, _save_json, _summarize
from experiments.run import run_method
from vrptw import Solution, check
from vrptw.learned import _load_official_checkpoint, solve
from vrptw.plot import plot_quality_time
from vrptw.routefinder_adapter import (
    actions_to_routes,
    instance_to_arrays,
    normalization_metadata,
)


class FakeRunner:
    """不依赖 torch 的推理桩，只验证适配、计时和 checker 边界。"""

    def __init__(self, actions):
        self.actions = actions
        self.metadata = {
            "model": "RF-TE-fake", "checkpoint": "fake.ckpt",
            "device": "cpu", "model_load_time_s": 0.0,
        }
        self.received = None

    def infer(self, arrays, decode, seed):
        self.received = (arrays, decode, seed)
        return self.actions, {
            "decode": decode, "inference_time_s": 0.001,
            "num_augment": 1 if decode == "greedy" else 8,
            "num_starts": 1, "batch_size": 1,
        }


def test_instance_to_arrays_uses_generator_scales(tiny):
    arrays = instance_to_arrays(tiny, coordinate_scale=100)
    assert arrays["locs"].shape == (1, 4, 2)
    assert arrays["locs"][0, 1].tolist() == pytest.approx([0.03, 0.0])
    assert arrays["demand_linehaul"].shape == (1, 3)
    assert arrays["demand_linehaul"][0].tolist() == pytest.approx([0.4, 0.4, 0.4])
    assert arrays["demand_backhaul"].sum() == 0
    assert arrays["vehicle_capacity"].item() == 1
    assert arrays["capacity_original"].item() == tiny.Q
    assert arrays["time_windows"][0, 1].tolist() == pytest.approx([0, 0.2])
    assert arrays["time_windows"][0, 0, 1] == pytest.approx(1.0)
    assert arrays["service_time"][0, 1] == pytest.approx(0.01)
    assert arrays["speed"].item() == 1
    assert not arrays["open_route"].item()
    assert np.isinf(arrays["distance_limit"]).all()

    meta = normalization_metadata(tiny)
    assert meta["coordinate_and_time_scale"] == 100
    assert meta["demand_scale"] == tiny.Q
    assert meta["model_distance"] == "continuous_euclidean"
    assert meta["objective_distance"] == "truncate1"


def test_adapter_rejects_nonzero_depot_ready_time(tiny):
    tiny.a[0] = 1
    with pytest.raises(ValueError, match="时刻 0"):
        instance_to_arrays(tiny)


def test_actions_to_routes_preserves_customer_coverage_problems():
    assert actions_to_routes([3, 2, 0, 1], n=3) == [[3, 2], [1]]
    assert actions_to_routes([3, 2, 0, 1, 0], n=3) == [[3, 2], [1]]
    assert actions_to_routes([3, 2, 0, 1, 0, 0, 0], n=3) == [[3, 2], [1]]
    assert actions_to_routes([0, 0, 0], n=3) == []
    assert actions_to_routes([], n=3) == []
    # 中间的空路线和缺失/重复客户不在这里被静默修复。
    assert actions_to_routes([0, 1, 0, 0, 2, 0], n=3) == [[], [1], [], [2]]
    assert actions_to_routes([1, 1], n=3) == [[1, 1]]
    with pytest.raises(ValueError, match="非法节点"):
        actions_to_routes([1, 4], n=3)


def test_solve_with_fake_runner_returns_checked_solution(tiny):
    runner = FakeRunner([3, 2, 0, 1])
    sol = solve(tiny, decode="greedy", seed=7, runner=runner)
    result = check(tiny, sol.routes)
    assert sol.method == "routefinder"
    assert sol.routes == [[3, 2], [1]]
    assert result.feasible, result.errors
    assert result.distance == pytest.approx(18)
    assert sol.meta["status"] == "feasible"
    assert sol.meta["objective"] == pytest.approx(18)
    assert sol.meta["runtime"] > 0
    assert sol.meta["trace"][-1][1] == pytest.approx(18)
    assert sol.meta["normalization"]["model_distance"] == "continuous_euclidean"
    arrays, decode, seed = runner.received
    assert arrays["locs"].shape == (1, 4, 2)
    assert decode == "greedy" and seed == 7


def test_solve_keeps_infeasible_run_without_fake_objective(tiny):
    sol = solve(tiny, runner=FakeRunner([1, 2]))
    assert sol.routes == [[1, 2]]
    assert sol.meta["status"] == "infeasible"
    assert sol.meta["objective"] is None
    assert sol.meta["trace"] == []
    assert any("客户缺失" in error for error in sol.meta["errors"])


def test_routefinder_run_method_is_lightweight_dispatch(tiny, monkeypatch):
    import vrptw.learned as learned

    captured = {}

    def fake_solve(inst, checkpoint, **kwargs):
        captured.update(checkpoint=checkpoint, **kwargs)
        return Solution([[3, 2], [1]], method="routefinder",
                        meta={"runtime": 0.01, "status": "feasible"})

    monkeypatch.setattr(learned, "solve", fake_solve)
    sol = run_method(
        "routefinder", tiny, time_limit=999, seed=5, alns_config="full",
        routefinder_checkpoint="model.ckpt", routefinder_decode="dihedral8",
        routefinder_device="cpu",
    )
    assert sol.method == "routefinder"
    assert captured == {
        "checkpoint": "model.ckpt", "decode": "dihedral8",
        "device": "cpu", "seed": 5,
    }


def test_routefinder_requires_checkpoint_without_runner(tiny):
    with pytest.raises(ValueError, match="checkpoint"):
        solve(tiny)
    with pytest.raises(ValueError, match="解码方式"):
        solve(tiny, checkpoint="unused.ckpt", decode="unknown")


def test_checkpoint_loader_does_not_forward_weights_only():
    captured = {}

    class FakeModel:
        @classmethod
        def load_from_checkpoint(cls, checkpoint, **kwargs):
            captured["checkpoint"] = checkpoint
            captured.update(kwargs)
            return "loaded"

    assert _load_official_checkpoint(FakeModel, "official.ckpt") == "loaded"
    assert captured == {
        "checkpoint": "official.ckpt", "map_location": "cpu", "strict": False,
        "load_baseline": False,
    }


def test_quality_time_plot_skips_infeasible_points(tmp_path):
    path = tmp_path / "quality_time.png"
    plot_quality_time([
        {"label": "RF", "feasible": True, "time_s": 0.01, "gap_pct": 2.0},
        {"label": "RF", "feasible": False, "time_s": 0.001, "gap_pct": None},
        {"label": "ALNS", "feasible": True, "time_s": 0.1, "gap_pct": 0.0},
    ], path=path)
    assert path.is_file() and path.stat().st_size > 0


def test_summary_counts_infeasible_runs_in_feasible_rate():
    raw = pd.DataFrame([
        {"instance": "x", "n": 50, "method": "routefinder", "config": "greedy",
         "label": "RF", "feasible": True, "gap_pct": 1.0,
         "time_s": 0.1, "wall_time_s": 0.1},
        {"instance": "x", "n": 50, "method": "routefinder", "config": "greedy",
         "label": "RF", "feasible": False, "gap_pct": None,
         "time_s": 0.2, "wall_time_s": 0.2},
    ])
    row = _summarize(raw).iloc[0]
    assert row["runs"] == 2
    assert row["feasible_runs"] == 1
    assert row["feasible_rate_pct"] == 50
    assert row["mean_gap_pct"] == 1
    assert row["mean_time_s"] == pytest.approx(0.15)


def test_record_preserves_infeasible_run_and_json_extension(tiny, tmp_path):
    sol = Solution([[1, 2]], method="routefinder",
                   meta={"runtime": 0.01, "status": "infeasible", "trace": []})
    row = _record(tiny.name, tiny.n, tiny, sol, wall_time=0.02, bks=18,
                  dist_mode="truncate1", label="RF", config="full_2.5s",
                  seed=42, time_limit=None)
    assert not row["feasible"]
    assert row["obj"] is None and row["gap_pct"] is None
    assert "客户缺失" in row["errors"]

    _save_json(tmp_path, row, sol)
    expected = tmp_path / "routefinder_full_2p5s_tiny_3_seed42.json"
    assert expected.is_file()


def test_compare_main_end_to_end_with_mock_solvers(tiny, tmp_path, monkeypatch):
    budgets = []
    rf_decodes = []

    def fake_run_method(method, inst, time_limit, seed, alns_config, **kwargs):
        if method == "alns_cpp":
            budgets.append(time_limit)
        else:
            rf_decodes.append(kwargs["routefinder_decode"])
        meta = {
            "runtime": 0.01 if method == "routefinder" else time_limit,
            "status": "feasible", "trace": [(0.01, 18.0)],
            "iterations": 10 if method == "alns_cpp" else None,
        }
        return Solution([[3, 2], [1]], method=method, meta=meta)

    monkeypatch.setattr(compare_routefinder, "ROOT", tmp_path)
    monkeypatch.setattr(compare_routefinder, "run_method", fake_run_method)
    monkeypatch.setattr(compare_routefinder, "_expand", lambda names: ["tiny"])
    monkeypatch.setattr(compare_routefinder, "load_solomon", lambda *args, **kwargs: tiny)
    monkeypatch.setattr(compare_routefinder, "get_bks", lambda *args, **kwargs: 18.0)
    monkeypatch.setattr("sys.argv", [
        "compare_routefinder.py", "--checkpoint-template", "fake/{n}.ckpt",
        "--n", "3", "--instances", "tiny", "--decodes", "greedy",
        "--seeds", "42", "--full-time-limit", "0.02", "--tag", "mock",
    ])
    compare_routefinder.main()

    assert budgets == pytest.approx([0.01, 0.02])
    # 第一次 greedy 是未计入结果的预热，第二次才是正式测量。
    assert rf_decodes == ["greedy", "greedy"]
    raw = pd.read_csv(tmp_path / "results" / "mock.csv")
    assert len(raw) == 3
    assert raw["feasible"].all()
    assert (tmp_path / "results" / "mock_summary.csv").is_file()
    assert (tmp_path / "results" / "plots" / "mock" / "quality_time_n3.png").is_file()
    assert len(list((tmp_path / "results" / "mock").glob("*.json"))) == 3
