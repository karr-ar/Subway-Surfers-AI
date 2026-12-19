# Headless performance experiments (Issue #4, owner: Muhammad Hassan)

Runs agents **without Pygame** (no window, `pygame` is never imported) and compares
them on survival distance, coins, decision time and evaluated states.

| File | Purpose |
|---|---|
| `benchmark.py` | Runs episodes, writes CSV/Markdown/JSON, calls the plots |
| `plots.py` | Static PNG charts for the report (matplotlib, Agg backend) |
| `registry.py` | Finds the real env/agent classes; falls back to mocks if they are not merged yet |
| `mocks.py` | Contract-compliant mock env and agents, **for testing the pipeline only** |

## Run it

```bash
python -m experiments.benchmark                                   # defaults below
python -m experiments.benchmark --episodes 100 --depths 1 2 3 4 5 --out results/final
python -m experiments.benchmark --mock --episodes 20 --out results/mock   # pipeline test
```

## Default parameters (record any change in the report)

| Parameter | Default | Meaning |
|---|---|---|
| `--episodes` | 50 | episodes per agent configuration |
| `--seed-start` | 1000 | seeds are `seed-start … seed-start+episodes-1` |
| `--depths` | 1 2 3 4 5 | lookahead depths compared (5 = all visible rows) |
| `--max-steps` | 2000 | cap so a perfect agent still terminates; counted as `max_steps` |

The exact seeds, configs, timestamp, Python version and command are saved in
`metadata.json` for every run.

## Fairness / reproducibility rules

* Every configuration plays **the same seeds**, so all agents face identical rows.
* Agents only receive `env.get_state()` (a copy). They never get the env object.
* After every decision the benchmark checks that the live env is unchanged and
  records `env_modified_by_agent` (Issue #1: lookahead must not alter the real game).
* An illegal action ends the run as `invalid_action`; it is never silently fixed.
* Decision time is measured with `time.perf_counter()` around `choose_action` only.

## Outputs (`--out` folder)

| File | Contents |
|---|---|
| `runs.csv` | one row per (agent, depth, seed): distance, coins, reward, steps, termination, decision ms, evaluated states |
| `summary.csv` / `summary.md` | per-config means, 95% CI, median, collision rate, decision time, states/decision |
| `failures.json` | the last observed state + action before every crash |
| `failure_cases.md` | auto-picked cases for the report, with a diagnosis and an ASCII picture |
| `metadata.json` | seeds and parameters |
| `plots/` | `survival_distance.png`, `coins_collected.png`, `search_cost_by_depth.png`, `distance_distribution.png` |

Failure diagnosis uses only what the agent could see:
*trapped* = no reachable safe lane in the nearest row (an earlier choice or the
limited horizon led there); *avoidable* = a safe move existed but was not chosen
(evaluation bug). Replay any case with
`python -m visualization.demo --agent lookahead --depth <d> --seed <seed>`.

## Interface expectations for integration

`registry.py` looks for `game/environment.py` (class with `reset/get_state/step`),
`agents/reactive.py` (`ReactiveAgent`) and `agents/lookahead.py` (`LookaheadAgent`
taking `depth=`). To report evaluated states, the agents should set
`self.last_evaluated_states` inside `choose_action`. If names differ, edit the
tuples at the top of `registry.py`.
