"""Tests for the headless experiment pipeline and the contract mocks."""

import csv
import json
import subprocess
import sys

import pytest

from experiments import benchmark as B
from experiments.mocks import MockEnvironment, MockLookaheadAgent, MockReactiveAgent

KEYS = {"lane": int, "visible_rows": list, "distance": int, "coins": int,
        "speed": float, "done": bool}


# ----- mock environment honours the Issue #1 contract ------------------------

def test_mock_state_matches_contract():
    s = MockEnvironment().reset(1)
    assert set(s) == set(KEYS)
    for k, t in KEYS.items():
        assert isinstance(s[k], t)
    assert len(s["visible_rows"]) == 5
    assert all(len(r) == 3 and set(r) <= {"empty", "coin", "obstacle"} for r in s["visible_rows"])


def test_mock_get_state_is_a_copy():
    env = MockEnvironment()
    env.reset(1)
    s = env.get_state()
    s["visible_rows"][0][0] = "obstacle"
    s["lane"] = 0
    assert env.get_state() != s


def test_mock_boundaries_and_invalid_action():
    env = MockEnvironment()
    env.reset(1)
    assert env.get_valid_actions() == [-1, 0, 1]
    env.step(-1)
    assert env.get_valid_actions() == [0, 1]
    with pytest.raises(ValueError):
        env.step(-1)


def test_mock_crash_pops_row_without_advancing():
    class WallEnv(MockEnvironment):
        def _generate_row(self):
            return ["obstacle", "obstacle", "empty"]

    env = WallEnv()
    env.reset(0)
    env.step(0)
    env.step(0)  # first two rows are always empty
    before = env.get_state()
    state, reward, done = env.step(0)  # lane 1 hits an obstacle
    assert done and state["done"]
    assert len(state["visible_rows"]) == 4
    assert state["visible_rows"] == before["visible_rows"][1:]
    assert state["distance"] == before["distance"] and state["coins"] == before["coins"]


def test_mock_reset_is_reproducible():
    a, b = MockEnvironment(), MockEnvironment()
    assert a.reset(42) == b.reset(42)
    for _ in range(20):
        sa, *_ = a.step(0) if not a.get_state()["done"] else (a.get_state(),)
        sb, *_ = b.step(0) if not b.get_state()["done"] else (b.get_state(),)
        assert sa == sb


# ----- benchmark ----------------------------------------------------------------

def test_run_episode_is_reproducible():
    r1, _ = B.run_episode(MockEnvironment(), MockLookaheadAgent(3), seed=7)
    r2, _ = B.run_episode(MockEnvironment(), MockLookaheadAgent(3), seed=7)
    for k in ("distance", "coins", "steps", "termination", "total_reward", "total_evaluated_states"):
        assert r1[k] == r2[k]


def test_run_episode_records_metrics():
    row, failure = B.run_episode(MockEnvironment(), MockReactiveAgent(), seed=3, agent_name="reactive")
    assert set(B.RUN_FIELDS) <= set(row)
    assert row["mean_decision_ms"] >= 0
    assert row["mean_evaluated_states"] != ""
    assert row["env_modified_by_agent"] is False
    if row["termination"] == "collision":
        assert failure["state_before_crash"]["lane"] in (0, 1, 2)


def test_max_steps_cap():
    class Stay:
        def choose_action(self, state):
            return 0

    class SafeEnv(MockEnvironment):
        def _generate_row(self):
            return ["empty"] * 3

    row, failure = B.run_episode(SafeEnv(), Stay(), seed=0, max_steps=25)
    assert row["termination"] == "max_steps" and row["steps"] == 25 and failure is None


def test_illegal_action_is_recorded_not_corrected():
    class AlwaysLeft:
        def choose_action(self, state):
            return -1

    row, failure = B.run_episode(MockEnvironment(), AlwaysLeft(), seed=0)
    assert row["termination"] in ("invalid_action", "collision")
    if row["termination"] == "invalid_action":
        assert failure["classification"] == "illegal action returned"


def test_agent_that_touches_live_env_is_flagged():
    env = MockEnvironment()

    class Cheater:
        def choose_action(self, state):
            env._state["coins"] += 1  # tampering with the real environment
            return 0

    row, _ = B.run_episode(env, Cheater(), seed=0, max_steps=3)
    assert row["env_modified_by_agent"] is True


def test_all_configs_use_same_seeds():
    configs = B.build_configs([1, 2])
    runs, _, source = B.run_experiment(configs, [5, 6, 7], 500, use_mock=True, progress=False)
    assert source == "mock"
    by_cfg = {}
    for r in runs:
        by_cfg.setdefault((r["agent"], r["depth"]), []).append(r["seed"])
    assert all(s == [5, 6, 7] for s in by_cfg.values()) and len(by_cfg) == 3


def test_aggregate_math():
    base = {k: 0 for k in B.RUN_FIELDS}
    runs = [dict(base, agent="reactive", depth="", distance=d, coins=c, termination="collision",
                 mean_evaluated_states=2, env_modified_by_agent=False)
            for d, c in [(10, 1), (20, 3)]]
    (s,) = B.aggregate(runs)
    assert s["mean_distance"] == 15 and s["mean_coins"] == 2
    assert s["collision_rate"] == 1.0 and s["episodes"] == 2


def test_failure_classification():
    trapped = {"lane": 0, "visible_rows": [["obstacle", "obstacle", "empty"]]}
    assert B.classify_failure(trapped, 0).startswith("trapped")
    avoidable = {"lane": 1, "visible_rows": [["empty", "obstacle", "empty"]]}
    assert B.classify_failure(avoidable, 0).startswith("avoidable")


def test_main_writes_all_outputs(tmp_path):
    out = tmp_path / "res"
    B.main(["--mock", "--episodes", "5", "--depths", "1", "3", "--out", str(out)])
    for name in ("runs.csv", "summary.csv", "summary.md", "failures.json",
                 "failure_cases.md", "metadata.json"):
        assert (out / name).exists(), name
    for name in ("survival_distance.png", "coins_collected.png",
                 "search_cost_by_depth.png", "distance_distribution.png"):
        assert (out / "plots" / name).stat().st_size > 1000
    with open(out / "runs.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 5 * 3
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["seeds"] == list(range(1000, 1005)) and meta["source"] == "mock"


def test_benchmark_never_imports_pygame():
    code = ("import sys, experiments.benchmark, experiments.plots; "
            "assert 'pygame' not in sys.modules, 'pygame imported'")
    subprocess.run([sys.executable, "-c", code], check=True)
