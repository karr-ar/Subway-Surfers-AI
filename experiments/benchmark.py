"""Headless performance experiments (no Pygame, no window).

Runs every agent configuration on the SAME list of seeds, so every agent
faces identical obstacle/coin sequences. Writes:

    <out>/runs.csv          one row per (agent config, seed)
    <out>/summary.csv       aggregate per agent config
    <out>/summary.md        the same table in Markdown, ready for the report
    <out>/failures.json     the last observed state before each crash
    <out>/failure_cases.md  auto-selected interesting failures to discuss
    <out>/metadata.json     seeds, depths, parameters, code source (real/mock)
    <out>/plots/*.png       charts (unless --no-plots)

Example:
    python -m experiments.benchmark --episodes 100 --depths 1 2 3 4 5
    python -m experiments.benchmark --mock --episodes 20 --out results/mock_run

Fairness rules enforced here:
  * agents receive only env.get_state() (a copy of the observable state);
    they never get a reference to the environment;
  * after every decision we check that the live environment did not change
    (Issue #1: "Lookahead must not alter the real environment");
  * an illegal action is recorded as a failure, not silently corrected.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python experiments/benchmark.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import load_components

RUN_FIELDS = [
    "agent", "depth", "seed", "distance", "coins", "total_reward", "steps",
    "termination", "mean_decision_ms", "max_decision_ms", "total_decision_ms",
    "mean_evaluated_states", "total_evaluated_states", "env_modified_by_agent",
]


def evaluated_states(agent):
    """Read the agent's per-decision search counter, if it exposes one."""
    for attr in ("last_evaluated_states", "evaluated_states", "nodes_evaluated", "nodes_expanded"):
        value = getattr(agent, attr, None)
        if isinstance(value, (int, float)):
            return value
    return None


def run_episode(env, agent, seed, max_steps=2000, agent_name="agent", depth=""):
    """Play one episode headlessly. Returns (run_row, failure_record_or_None)."""
    state = env.reset(seed)
    total_reward, steps, termination = 0.0, 0, "max_steps"
    times, evals = [], []
    env_modified = False
    last_obs, last_action, failure = None, None, None

    while not state["done"] and steps < max_steps:
        obs = env.get_state()
        before = env.get_state()
        t0 = time.perf_counter()
        action = agent.choose_action(obs)
        times.append((time.perf_counter() - t0) * 1000.0)
        if env.get_state() != before:
            env_modified = True
        ev = evaluated_states(agent)
        if ev is not None:
            evals.append(ev)
        last_obs, last_action = before, action
        try:
            state, reward, done = env.step(action)
        except ValueError:
            termination = "invalid_action"
            break
        total_reward += reward
        steps += 1
        if done:
            termination = "collision"

    final = env.get_state()
    if termination in ("collision", "invalid_action") and last_obs is not None:
        failure = {
            "agent": agent_name, "depth": depth, "seed": seed,
            "termination": termination, "distance": final["distance"],
            "coins": final["coins"], "action": last_action,
            "state_before_crash": last_obs,
            "classification": classify_failure(last_obs, last_action),
        }

    row = {
        "agent": agent_name, "depth": depth, "seed": seed,
        "distance": final["distance"], "coins": final["coins"],
        "total_reward": round(total_reward, 3), "steps": steps,
        "termination": termination,
        "mean_decision_ms": round(statistics.fmean(times), 5) if times else 0.0,
        "max_decision_ms": round(max(times), 5) if times else 0.0,
        "total_decision_ms": round(sum(times), 3),
        "mean_evaluated_states": round(statistics.fmean(evals), 3) if evals else "",
        "total_evaluated_states": sum(evals) if evals else "",
        "env_modified_by_agent": env_modified,
    }
    return row, failure


def classify_failure(state, action):
    """Explain a crash using only what the agent could see at that moment."""
    lane, row0 = state["lane"], state["visible_rows"][0]
    safe = [a for a in (-1, 0, 1) if 0 <= lane + a < 3 and row0[lane + a] != "obstacle"]
    if action not in (-1, 0, 1) or not 0 <= lane + action < 3:
        return "illegal action returned"
    if not safe:
        return ("trapped: no reachable safe lane in the nearest row "
                "(an earlier move led here - horizon/greed problem)")
    return f"avoidable: chose {action} although {safe} were safe (evaluation error)"


def build_configs(depths, include_reactive=True):
    configs = [("reactive", "")] if include_reactive else []
    configs += [("lookahead", d) for d in depths]
    return configs


def run_experiment(configs, seeds, max_steps, use_mock=False, progress=True):
    env_f, rea_f, look_f, source = load_components(use_mock)
    runs, failures = [], []
    for name, depth in configs:
        t0 = time.perf_counter()
        for seed in seeds:
            env = env_f()
            agent = rea_f() if name == "reactive" else look_f(depth)
            row, fail = run_episode(env, agent, seed, max_steps, name, depth)
            runs.append(row)
            if fail:
                failures.append(fail)
        if progress:
            label = name if depth == "" else f"{name}(d={depth})"
            print(f"  {label:<16} {len(seeds)} episodes in {time.perf_counter() - t0:.1f}s")
    return runs, failures, source


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def aggregate(runs):
    groups = {}
    for r in runs:
        groups.setdefault((r["agent"], r["depth"]), []).append(r)
    out = []
    for (agent, depth), rs in groups.items():
        dist = [r["distance"] for r in rs]
        coins = [r["coins"] for r in rs]
        ev = [r["mean_evaluated_states"] for r in rs if r["mean_evaluated_states"] != ""]
        out.append({
            "agent": agent, "depth": depth, "episodes": len(rs),
            "mean_distance": round(statistics.fmean(dist), 2),
            "std_distance": round(statistics.stdev(dist), 2) if len(dist) > 1 else 0.0,
            "ci95_distance": round(_ci95(dist), 2),
            "median_distance": statistics.median(dist),
            "max_distance": max(dist),
            "mean_coins": round(statistics.fmean(coins), 2),
            "ci95_coins": round(_ci95(coins), 2),
            "collision_rate": round(sum(r["termination"] == "collision" for r in rs) / len(rs), 3),
            "max_steps_rate": round(sum(r["termination"] == "max_steps" for r in rs) / len(rs), 3),
            "invalid_action_runs": sum(r["termination"] == "invalid_action" for r in rs),
            "mean_decision_ms": round(statistics.fmean(r["mean_decision_ms"] for r in rs), 5),
            "mean_evaluated_states": round(statistics.fmean(ev), 2) if ev else "",
            "env_modified_runs": sum(bool(r["env_modified_by_agent"]) for r in rs),
        })
    return out


def select_failure_cases(runs, failures, limit=5):
    """Pick failures worth discussing in the report."""
    by_key = {(r["agent"], r["depth"], r["seed"]): r for r in runs}
    lookahead_depths = sorted({r["depth"] for r in runs if r["agent"] == "lookahead"})
    cases = []

    # 1. Seeds where the deepest lookahead did WORSE than reactive.
    if lookahead_depths:
        d = lookahead_depths[-1]
        for f in failures:
            if f["agent"] == "lookahead" and f["depth"] == d:
                rea = by_key.get(("reactive", "", f["seed"]))
                if rea and rea["distance"] > f["distance"]:
                    cases.append(("Lookahead (deepest) lost to reactive on the same seed",
                                  f, rea["distance"]))
    cases.sort(key=lambda c: c[2] - c[1]["distance"], reverse=True)
    cases = cases[:2]

    # 2. Earliest crash of each lookahead depth and of reactive.
    seen = {(c[1]["agent"], c[1]["depth"], c[1]["seed"]) for c in cases}
    for (agent, depth) in sorted({(f["agent"], str(f["depth"])) for f in failures}):
        fs = [f for f in failures if f["agent"] == agent and str(f["depth"]) == depth]
        worst = min(fs, key=lambda f: f["distance"])
        if (worst["agent"], worst["depth"], worst["seed"]) not in seen:
            label = agent if depth == "" else f"{agent}(d={depth})"
            cases.append((f"Earliest crash of {label}", worst, None))
    return cases[:limit]


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summary_markdown(summary, meta):
    head = ("| Agent | Depth | Episodes | Mean distance (±95% CI) | Median | Mean coins | "
            "Collision rate | Decision time (ms) | States / decision |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    lines = [
        f"| {s['agent']} | {s['depth'] or '-'} | {s['episodes']} | "
        f"{s['mean_distance']} ± {s['ci95_distance']} | {s['median_distance']} | "
        f"{s['mean_coins']} | {s['collision_rate']:.0%} | {s['mean_decision_ms']:.4f} | "
        f"{s['mean_evaluated_states'] or 'n/a'} |"
        for s in summary
    ]
    note = (f"\nSource: **{meta['source']}** modules · seeds {meta['seeds'][0]}–{meta['seeds'][-1]} "
            f"({len(meta['seeds'])} per agent) · max_steps {meta['max_steps']} · "
            f"generated {meta['timestamp']}\n")
    if meta["source"] == "mock":
        note += "\n> These numbers come from MOCK env/agents and are for pipeline testing only.\n"
    return "# Agent comparison\n\n" + head + "\n".join(lines) + "\n" + note


def failure_markdown(cases):
    out = ["# Failure cases\n",
           "Each case shows what the agent could see one step before the crash "
           "(row 0 = nearest). Replay it with:\n",
           "`python -m visualization.demo --agent <agent> --depth <d> --seed <seed>`\n"]
    for i, (title, f, rea_dist) in enumerate(cases, 1):
        st = f["state_before_crash"]
        out.append(f"\n## Case {i}: {title}\n")
        out.append(f"- agent: `{f['agent']}` depth: `{f['depth'] or '-'}` seed: `{f['seed']}`")
        out.append(f"- crashed at distance {f['distance']} with {f['coins']} coins"
                   + (f" (reactive reached {rea_dist})" if rea_dist is not None else ""))
        out.append(f"- player lane {st['lane']}, chosen action {f['action']}")
        out.append(f"- diagnosis: {f['classification']}\n")
        out.append("```")
        sym = {"empty": ".", "coin": "c", "obstacle": "#"}
        for idx in range(len(st["visible_rows"]) - 1, -1, -1):
            out.append(f"row {idx}  " + " ".join(sym[c] for c in st["visible_rows"][idx]))
        out.append("player " + " ".join("P" if l == st["lane"] else " " for l in range(3)))
        out.append("```")
    if not cases:
        out.append("\nNo crashes recorded.\n")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Headless agent benchmark")
    p.add_argument("--episodes", type=int, default=50, help="episodes per agent config")
    p.add_argument("--seed-start", type=int, default=1000, help="first seed; seeds are consecutive")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--max-steps", type=int, default=2000, help="cap per episode")
    p.add_argument("--out", default="results/latest")
    p.add_argument("--mock", action="store_true", help="force mock env/agents")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    configs = build_configs(args.depths)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Running {len(configs)} configs x {len(seeds)} seeds ...")
    runs, failures, source = run_experiment(configs, seeds, args.max_steps, args.mock)
    summary = aggregate(runs)
    meta = {
        "source": source, "seeds": seeds, "episodes_per_config": len(seeds),
        "configs": [{"agent": a, "depth": d} for a, d in configs],
        "max_steps": args.max_steps,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "python": platform.python_version(), "platform": platform.platform(),
        "command": " ".join(sys.argv),
    }

    write_csv(out / "runs.csv", runs, RUN_FIELDS)
    write_csv(out / "summary.csv", summary, list(summary[0].keys()))
    (out / "summary.md").write_text(summary_markdown(summary, meta))
    (out / "failures.json").write_text(json.dumps(failures, indent=1))
    (out / "failure_cases.md").write_text(failure_markdown(select_failure_cases(runs, failures)))
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))

    if not args.no_plots:
        from experiments.plots import make_plots
        make_plots(summary, runs, out / "plots", source)

    print(summary_markdown(summary, meta))
    print(f"Results written to {out}/")


if __name__ == "__main__":
    main()
