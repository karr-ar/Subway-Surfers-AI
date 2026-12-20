# Subway Surfers-Lite AI Agent

**CS272 — Artificial Intelligence | Fall 2026**  
**NUST — School of Electrical Engineering and Computer Science**

## Overview

A simplified three-lane endless runner in Python for comparing a **reactive baseline agent** with a **depth-limited lookahead agent**. The environment handles movement, coin collection and collisions; the AI selects lane changes; and a separate Pygame renderer animates the game. A headless benchmarking system produces reproducible comparisons and plots.

**This is not the full commercial Subway Surfers game.** For this AI project, the only actions are LEFT, STAY and RIGHT; jumping and sliding are not implemented.

## Gameplay and AI

- Lanes: `0` = left, `1` = middle, `2` = right. Actions: `-1` = LEFT, `0` = STAY, `1` = RIGHT.
- Each AI decision advances **one logical row**; an action can change position by at most one lane.
- Each upcoming row has three cells (`empty`, `coin`, `obstacle`). The AI can observe up to five upcoming rows, nearest first.
- Hitting an obstacle ends the episode. Surviving an empty cell gives **+1**, collecting a coin **+6**, and collision **-100**.
- Distance counts rows survived. Game speed increases as distance grows, while the Pygame renderer smoothly animates the step-based environment.
- **ReactiveAgent** (`agents/reactive.py`): avoids immediate obstacles, collects reachable coins and otherwise prefers to stay.
- **LookaheadAgent** (`agents/lookahead.py`): recursively evaluates possible lane choices over a configurable depth using the visible rows and accumulated rewards. It executes only the best **first action**, then replans next step. Search depth never reveals hidden future rows.
- Q-learning was considered as an optional extension but is **not implemented**.

## Project structure

```text
Subway-Surfers-AI/
├── agents/
│   ├── reactive.py
│   └── lookahead.py
├── game/
│   └── environment.py
├── visualization/
│   ├── renderer.py
│   ├── demo.py
│   └── assets/              # player, obstacles and coin sprites
├── experiments/
│   ├── benchmark.py
│   ├── registry.py
│   ├── mocks.py
│   └── plots.py
├── tests/
├── requirements.txt
└── README.md
```

## Setup

Python 3.15 on Windows was used for local testing. `pygame-ce` is the Pygame-compatible distribution in `requirements.txt` (the source code still uses `import pygame`).

From the repository root in **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

You can run all commands below using `.\.venv\Scripts\python.exe` instead of `python` without activating the environment. If the virtual environment is activated, `python` will use it.

## Run the game

```powershell
# Improved agent (four-row lookahead)
.\.venv\Scripts\python.exe -m visualization.demo --agent lookahead --depth 4 --seed 42

# Reactive baseline
.\.venv\Scripts\python.exe -m visualization.demo --agent reactive --seed 42

# Browse sample display states without playing a full episode
.\.venv\Scripts\python.exe -m visualization.demo --samples
```

**During gameplay:** `1` reactive / `2` lookahead; `R` restart the current seed; `N` increment the seed; `Space` pause; `↑`/`↓` animation speed; `Esc` quit.

The renderer is separate from game logic: it reads observable states and animates them. The environment and AI can run without opening a game window.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover game mechanics and reproducibility, sprite rendering, headless benchmarking, and AI behavior (including a two-step trap, legal actions and not mutating the state). The complete suite passed in the team's Windows environment before submission.

## Run benchmark experiments

```powershell
.\.venv\Scripts\python.exe -m experiments.benchmark --episodes 10 --seed-start 0 --depths 1 2 3 4 5 --max-steps 1000 --out results/preliminary
```

This runs the reactive baseline and lookahead depths 1–5 on seeds **0–9**, with a maximum of **1,000 decisions per episode**. The output directory contains:

- `runs.csv` — each run's distance, coins, runtime and search effort.
- `summary.csv` and `summary.md` — aggregated results, including collision rates.
- `failures.json` and `failure_cases.md` — recorded crash cases.
- `metadata.json` — seeds, parameters, environment and module source.
- `plots/` — graphs for distance, coins and search cost.

**Check that the benchmark prints `Source: real modules`.** The experiment registry can fall back to mock classes if a real component is missing; mock results are only for pipeline testing and are not final AI results.

### Interpretation of results

A preliminary 10-seed experiment using real modules found that the depth-4 and depth-5 agents both reached the **1,000-step cutoff** on all 10 seeds. This means those episodes were **capped**, not that the agent can survive indefinitely. Greater depth generally costs more computation. The full analysis belongs in the separate technical report.

For more details, see [`visualization/README.md`](visualization/README.md) and [`experiments/README.md`](experiments/README.md).

## Team contributions

| Member | CMS ID | Main responsibility |
|---|---|---|
| Muhammad Karrar Haider | 574866 | Reactive and lookahead AI agents; integration |
| Asfandyar Kamran | 556160 | Headless game environment and mechanics |
| Muhammad Hassan | 544023 | Pygame visualization, tests and benchmarking |

All members participated in integration, testing, and preparing the demonstration.

## AI assistance disclosure

AI assistants were used to help explain algorithms, draft and revise code and documentation, troubleshoot integration, and plan tests. Team members reviewed and executed the project and are responsible for understanding and presenting the implementation.
