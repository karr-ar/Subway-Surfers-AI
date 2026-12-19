# Visualization (Issue #4, owner: Muhammad Hassan)

Pygame 2D display for Subway Surfers-Lite. It **only draws** the Issue #1
observable state; it never changes game state or chooses moves.

| File | Purpose |
|---|---|
| `renderer.py` | `Renderer.draw(state, prev_state, progress, agent_label, info)` plus the `play()` loop |
| `sample_states.py` | Hand-made states used to build and test the renderer before the env existed |
| `demo.py` | Command-line demo (sample browser or live agent play) |

## Run it

```bash
python -m visualization.demo --samples                     # browse sample states (←/→, L = lane change, C = crash)
python -m visualization.demo --agent reactive --seed 3     # watch the reactive agent
python -m visualization.demo --agent lookahead --depth 4   # watch lookahead at depth 4
python -m visualization.demo --mock                        # force mock env/agents
```

Keys while an agent plays: **1** reactive · **2** lookahead · **R** restart same seed ·
**N** next seed · **SPACE** pause · **↑/↓** animation speed · **ESC** quit.

## How the animation maps to the step-based environment

One `env.step()` = one row. Between two states the renderer animates `progress` 0→1:
rows slide down one slot and the player glides to the new lane (lane change finishes
in the first half). `state["speed"]` shortens the animation (`frames_for_step`), so a
faster game *looks* faster without changing how many rows one action advances.
On a crash the environment pops the row that was hit without adding a new one (5 → 4 rows) and
distance stays the same. The renderer slides the remaining rows down and draws the popped row
onto the player, so the game-over screen shows the obstacle that caused the crash.

The HUD shows distance, coins, speed, agent name, decision time, evaluated-state
count (if the agent exposes `last_evaluated_states`) and the seed.
