"""Contract-compliant stand-ins for the environment and agents.

These exist ONLY so visualization and experiments can be built and tested
before the real modules land (Issue #4: "Start with mock states while the
other modules are being built"). They follow the Issue #1 contract exactly:

* state = {"lane": int, "visible_rows": list[list[str]], "distance": int,
           "coins": int, "speed": float, "done": bool}
* cells are "empty" | "coin" | "obstacle", nearest row at index 0
* actions LEFT=-1, STAY=0, RIGHT=1; illegal actions raise ValueError
* step order: move at most one lane -> nearest row reaches player ->
  collision/collection -> distance (only if survived) and rows advance
* on a crash the nearest row is popped without a replacement (4 rows left)
  and distance does not change

The real implementations are game/environment.py (Asfandyar) and
agents/*.py (Karrar). Nothing in this file is imported by them.
"""

from __future__ import annotations

import copy
import random

NUM_LANES = 3
VISIBLE_ROWS = 5
LEFT, STAY, RIGHT = -1, 0, 1
ACTIONS = (LEFT, STAY, RIGHT)
EMPTY, COIN, OBSTACLE = "empty", "coin", "obstacle"

# Placeholder rewards (Issue #1 says these are still to be finalized).
REWARD_SURVIVE = 1.0
REWARD_COIN = 5.0
REWARD_CRASH = -100.0


class MockEnvironment:
    """Headless 3-lane runner that follows the Issue #1 contract."""

    def __init__(self, visible_rows: int = VISIBLE_ROWS):
        self.n_visible = visible_rows
        self._rng = random.Random(0)
        self._state: dict = {}
        self.reset(0)

    # ----- contract -------------------------------------------------------
    def reset(self, seed=None):
        self._rng = random.Random(seed)
        self._state = {
            "lane": 1,
            "visible_rows": [],
            "distance": 0,
            "coins": 0,
            "speed": 1.0,
            "done": False,
        }
        # First two rows are empty so no agent dies before it can react.
        rows = [[EMPTY] * NUM_LANES for _ in range(2)]
        while len(rows) < self.n_visible:
            rows.append(self._generate_row())
        self._state["visible_rows"] = rows
        return self.get_state()

    def get_state(self):
        return copy.deepcopy(self._state)

    def get_valid_actions(self):
        lane = self._state["lane"]
        return [a for a in ACTIONS if 0 <= lane + a < NUM_LANES]

    def step(self, action):
        if self._state["done"]:
            raise RuntimeError("step() called after episode ended; call reset()")
        if action not in self.get_valid_actions():
            raise ValueError(f"Illegal action {action!r} in lane {self._state['lane']}")

        s = self._state
        s["lane"] += action
        arriving = s["visible_rows"][0]
        cell = arriving[s["lane"]]

        if cell == OBSTACLE:
            # Matches game/environment.py (confirmed by Asfandyar): the current
            # row is popped and not replaced (5 -> 4 rows); distance unchanged.
            s["visible_rows"] = s["visible_rows"][1:]
            s["done"] = True
            return self.get_state(), REWARD_CRASH, True

        reward = REWARD_SURVIVE
        if cell == COIN:
            s["coins"] += 1
            reward += REWARD_COIN
        s["distance"] += 1
        s["speed"] = round(min(3.0, 1.0 + 0.01 * s["distance"]), 4)
        s["visible_rows"] = s["visible_rows"][1:] + [self._generate_row()]
        return self.get_state(), reward, False

    # ----- generation -----------------------------------------------------
    def _generate_row(self):
        d = self._state["distance"]
        p_obstacle = min(0.55, 0.20 + 0.003 * d)  # difficulty grows with distance
        row = []
        for _ in range(NUM_LANES):
            r = self._rng.random()
            if r < p_obstacle:
                row.append(OBSTACLE)
            elif r < p_obstacle + 0.15:
                row.append(COIN)
            else:
                row.append(EMPTY)
        if all(c == OBSTACLE for c in row):  # always leave one gap
            row[self._rng.randrange(NUM_LANES)] = EMPTY
        return row


# ---------------------------------------------------------------------------
# Mock agents. They only ever see the observable `state` dict.
# ---------------------------------------------------------------------------

def _legal(lane):
    return [a for a in ACTIONS if 0 <= lane + a < NUM_LANES]


class MockReactiveAgent:
    """Looks at the nearest row only: avoid obstacles, prefer coins."""

    name = "reactive"

    def __init__(self):
        self.last_evaluated_states = 0

    def choose_action(self, state):
        lane, row = state["lane"], state["visible_rows"][0]
        best, best_score = STAY, float("-inf")
        self.last_evaluated_states = 0
        for a in _legal(lane):
            self.last_evaluated_states += 1
            cell = row[lane + a]
            score = {OBSTACLE: -100, COIN: 5, EMPTY: 0}[cell] - 0.1 * abs(a)
            if score > best_score:
                best, best_score = a, score
        return best


class MockLookaheadAgent:
    """Depth-limited search over a LOCAL copy of the visible rows."""

    name = "lookahead"

    def __init__(self, depth: int = 3):
        self.depth = depth
        self.last_evaluated_states = 0

    def choose_action(self, state):
        rows = [list(r) for r in state["visible_rows"]]  # local copy only
        self.last_evaluated_states = 0
        best, best_val = STAY, float("-inf")
        for a in _legal(state["lane"]):
            v = self._value(rows, state["lane"] + a, 0) - 0.01 * abs(a)
            if v > best_val:
                best, best_val = a, v
        return best

    def _value(self, rows, lane, i):
        self.last_evaluated_states += 1
        cell = rows[i][lane]
        if cell == OBSTACLE:
            return -100.0
        gain = 1.0 + (5.0 if cell == COIN else 0.0)
        if i + 1 >= min(self.depth, len(rows)):
            return gain
        return gain + max(self._value(rows, lane + a, i + 1) for a in _legal(lane))
