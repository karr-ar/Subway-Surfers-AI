"""Hand-made observable states (Issue #1 format) for building and testing the
renderer before the real environment exists."""

E, C, O = "empty", "coin", "obstacle"


def _state(lane, rows, distance=0, coins=0, speed=1.0, done=False):
    return {"lane": lane, "visible_rows": [list(r) for r in rows],
            "distance": distance, "coins": coins, "speed": speed, "done": done}


# Each entry: (caption, state)
SAMPLE_STATES = [
    ("Start: middle lane, empty road",
     _state(1, [[E, E, E]] * 5)),
    ("Coin ahead in the middle lane",
     _state(1, [[E, C, E], [O, E, O], [E, E, E], [C, C, C], [E, O, E]], distance=10, coins=2)),
    ("Player in left lane, obstacles right",
     _state(0, [[E, E, O], [E, O, O], [C, E, E], [E, E, E], [O, E, C]], distance=25, coins=4, speed=1.25)),
    ("Player in right lane, coin row",
     _state(2, [[C, C, C], [O, E, E], [E, O, E], [E, E, O], [E, E, E]], distance=60, coins=9, speed=1.6)),
    ("Fewer than 5 rows visible (edge case)",
     _state(1, [[E, O, E], [C, E, C]], distance=3, coins=0)),
    # After a crash the environment pops the row that was hit (5 -> 4 rows).
    ("Game over after crash",
     _state(1, [[E, E, E], [O, E, O], [E, C, E], [E, E, E]],
            distance=42, coins=7, speed=1.42, done=True)),
]

# The step that produced the game-over sample: player in lane 1 hits row 0.
CRASH_SEQUENCE = [
    _state(1, [[E, O, E], [E, E, E], [O, E, O], [E, C, E], [E, E, E]],
           distance=42, coins=7, speed=1.42),
    SAMPLE_STATES[-1][1],
]

# A short scripted sequence demonstrating a lane change LEFT then RIGHT.
LANE_CHANGE_SEQUENCE = [
    _state(1, [[E, O, E], [E, E, O], [C, E, E], [E, E, E], [E, E, E]], distance=5),
    _state(0, [[E, E, O], [C, E, E], [E, E, E], [E, E, E], [O, E, E]], distance=6),
    _state(1, [[C, E, E], [E, E, E], [E, E, E], [O, E, E], [E, C, E]], distance=7),
]
