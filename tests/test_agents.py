
import copy

from agents.reactive import ReactiveAgent
from agents.lookahead import LookaheadAgent


def make_state(lane, rows):
    return {
        "lane": lane,
        "visible_rows": rows,
        "distance": 0,
        "coins": 0,
        "speed": 1.0,
        "done": False
    }


def test_reactive_collects_coin():
    state = make_state(
        1,
        [["coin", "empty", "obstacle"]]
    )

    agent = ReactiveAgent()

    assert agent.choose_action(state) == -1


def test_reactive_avoids_obstacle():
    state = make_state(
        1,
        [["empty", "obstacle", "empty"]]
    )

    agent = ReactiveAgent()

    assert agent.choose_action(state) == -1


def test_reactive_respects_boundaries():
    state = make_state(
        0,
        [["empty", "obstacle", "coin"]]
    )

    agent = ReactiveAgent()

    assert agent.choose_action(state) == 0


def test_lookahead_avoids_two_step_trap():
    state = make_state(
        1,
        [
            ["empty", "empty", "coin"],
            ["empty", "obstacle", "obstacle"]
        ]
    )

    reactive = ReactiveAgent()
    lookahead = LookaheadAgent(depth=2)

    assert reactive.choose_action(state) == 1
    assert lookahead.choose_action(state) == 0


def test_lookahead_collects_safe_coin():
    state = make_state(
        1,
        [
            ["coin", "empty", "empty"],
            ["empty", "empty", "empty"]
        ]
    )

    agent = LookaheadAgent(depth=2)

    assert agent.choose_action(state) == -1


def test_lookahead_does_not_modify_state():
    state = make_state(
        1,
        [
            ["empty", "coin", "empty"],
            ["obstacle", "empty", "coin"]
        ]
    )

    original = copy.deepcopy(state)

    agent = LookaheadAgent(depth=3)
    agent.choose_action(state)

    assert state == original


def test_evaluation_counter_resets():
    state = make_state(
        1,
        [
            ["empty", "empty", "coin"],
            ["empty", "obstacle", "obstacle"]
        ]
    )

    agent = LookaheadAgent(depth=2)

    agent.choose_action(state)
    first_count = agent.last_evaluated_states

    agent.choose_action(state)
    second_count = agent.last_evaluated_states

    assert first_count == 10
    assert second_count == 10
