"""Renderer tests. Run off-screen: no window is opened."""

import copy
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

from visualization import renderer as R  # noqa: E402
from visualization.sample_states import LANE_CHANGE_SEQUENCE, SAMPLE_STATES  # noqa: E402

E, C, O = "empty", "coin", "obstacle"


def make_state(lane=1, rows=None, distance=0, coins=0, speed=1.0, done=False):
    rows = rows if rows is not None else [[E, E, E]] * 5
    return {"lane": lane, "visible_rows": [list(r) for r in rows], "distance": distance,
            "coins": coins, "speed": speed, "done": done}


@pytest.fixture(scope="module")
def renderer():
    pygame.init()
    yield R.Renderer(pygame.Surface((R.WIDTH, R.HEIGHT)))
    pygame.quit()


def px(surface, x, y):
    return tuple(surface.get_at((x, y)))[:3]


# ----- pure layout ----------------------------------------------------------

def test_lanes_are_ordered_and_inside_road():
    xs = [R.lane_center_x(l) for l in range(3)]
    assert xs == sorted(xs) and len(set(xs)) == 3
    assert R.ROAD_LEFT < xs[0] and xs[2] < R.ROAD_LEFT + 3 * R.LANE_WIDTH


def test_nearest_row_is_closest_to_player():
    ys = [R.row_center_y(i) for i in range(5)]
    assert all(a > b for a, b in zip(ys, ys[1:]))
    assert ys[0] < R.PLAYER_Y


def test_rows_slide_one_slot_during_animation():
    for i in range(4):
        assert R.row_center_y(i, progress=0.0) == R.row_center_y(i + 1, progress=1.0)


def test_lane_interpolation():
    assert R.interpolated_lane(1, 0, 0.0) == 1
    assert R.interpolated_lane(1, 0, 1.0) == 0
    assert 0 < R.interpolated_lane(1, 0, 0.25) < 1


def test_higher_speed_means_shorter_animation():
    assert R.frames_for_step(1.0) > R.frames_for_step(2.0) >= 3


@pytest.mark.parametrize("bad", [
    {"lane": 1},
    make_state(lane=3),
    make_state(rows=[[E, E]]),
    make_state(rows=[[E, "wall", E]]),
    {**make_state(), "done": "no"},
])
def test_invalid_states_are_rejected(bad):
    with pytest.raises(ValueError):
        R.validate_state(bad)


# ----- pixels ---------------------------------------------------------------

def test_obstacles_coins_and_empty_cells_render_in_correct_cells(renderer):
    s = make_state(rows=[[O, C, E]] + [[E, E, E]] * 4)
    surf = renderer.draw(s)
    y = R.row_center_y(0)
    assert px(surf, R.lane_center_x(0), y) == R.COLORS["obstacle"]
    assert px(surf, R.lane_center_x(1), y) == R.COLORS["coin"]
    assert px(surf, R.lane_center_x(2), y) == R.COLORS["road"]


def test_far_rows_render_at_their_own_position(renderer):
    s = make_state(rows=[[E, E, E]] * 4 + [[E, E, O]])
    surf = renderer.draw(s)
    assert px(surf, R.lane_center_x(2), R.row_center_y(4)) == R.COLORS["obstacle"]
    assert px(surf, R.lane_center_x(2), R.row_center_y(0)) == R.COLORS["road"]


@pytest.mark.parametrize("lane", [0, 1, 2])
def test_player_drawn_in_its_lane(renderer, lane):
    surf = renderer.draw(make_state(lane=lane))
    assert px(surf, R.lane_center_x(lane), R.PLAYER_Y + 10) == R.COLORS["player"]
    for other in {0, 1, 2} - {lane}:
        assert px(surf, R.lane_center_x(other), R.PLAYER_Y + 10) != R.COLORS["player"]


def test_lane_change_animation(renderer):
    prev, new = LANE_CHANGE_SEQUENCE[0], LANE_CHANGE_SEQUENCE[1]  # lane 1 -> 0
    mid_x = R.lane_center_x(R.interpolated_lane(1, 0, 0.25))
    surf = renderer.draw(new, prev, progress=0.25)
    assert px(surf, mid_x, R.PLAYER_Y + 10) == R.COLORS["player"]
    surf = renderer.draw(new, prev, progress=1.0)
    assert px(surf, R.lane_center_x(0), R.PLAYER_Y + 10) == R.COLORS["player"]


def test_game_over_screen_differs_and_dims(renderer):
    alive = make_state(distance=4)
    normal = renderer.draw(alive).copy()
    over = renderer.draw({**alive, "done": True})
    probe = (R.lane_center_x(0), R.row_center_y(4))  # empty road, away from the text
    assert sum(px(over, *probe)) < sum(px(normal, *probe))  # overlay darkens
    r, g, b = px(over, R.lane_center_x(1), R.PLAYER_Y + 10)
    assert r > g and r > b  # player shown in red (crashed)


# Crash behaviour of game/environment.py (confirmed by Asfandyar): the row that
# was hit is popped and not replaced (5 -> 4 rows) and distance does not change.

def _crash_pair():
    prev = make_state(rows=[[E, O, E], [O, E, E], [E, E, E], [E, E, E], [E, E, E]], distance=7)
    crashed = make_state(rows=[[O, E, E], [E, E, E], [E, E, E], [E, E, E]], distance=7, done=True)
    return prev, crashed


def test_four_row_crash_state_renders_alone(renderer):
    _, crashed = _crash_pair()
    renderer.draw(crashed)


def test_crash_shows_the_obstacle_that_was_hit(renderer):
    prev, crashed = _crash_pair()
    baseline = renderer.draw(crashed).copy()             # no prev: popped row unknown
    shown = renderer.draw(crashed, prev, progress=1.0)   # popped row drawn on the player
    probe = (R.lane_center_x(1) + 40, R.PLAYER_Y)        # beside the player, inside the obstacle
    assert px(shown, *probe) != px(baseline, *probe)


def test_rows_slide_down_after_crash_pop(renderer):
    prev, crashed = _crash_pair()
    probe = (R.lane_center_x(0), R.row_center_y(0))
    start = renderer.draw(crashed, prev, progress=0.0).copy()
    end = renderer.draw(crashed, prev, progress=1.0)
    # The lane-0 obstacle (old row 1, new row 0) moves into the row-0 slot.
    assert px(start, *probe) != px(end, *probe)


def test_draw_does_not_modify_state(renderer):
    s = SAMPLE_STATES[1][1]
    before = copy.deepcopy(s)
    renderer.draw(s, agent_label="x", info={"decision_ms": 1.0, "evaluated_states": 3})
    assert s == before


@pytest.mark.parametrize("caption,state", SAMPLE_STATES)
def test_all_sample_states_render(renderer, caption, state):
    renderer.draw(state, agent_label=caption)
