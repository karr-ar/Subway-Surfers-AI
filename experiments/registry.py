"""Locates the environment and agent classes (real ones if merged, mocks otherwise).

No pygame import here, so headless experiments never need a display.

Expected real modules (Issue #1 folder layout):
    game/environment.py   -> a class with reset/get_state/get_valid_actions/step
    agents/reactive.py    -> a class with choose_action(state)
    agents/lookahead.py   -> a class with choose_action(state), depth configurable
If class names differ, edit ENV_CLASS_NAMES / *_CLASS_NAMES below.
"""

from __future__ import annotations

import importlib
import inspect

ENV_CLASS_NAMES = ("SubwayEnvironment", "SubwaySurfersEnv", "GameEnvironment", "Environment")
REACTIVE_CLASS_NAMES = ("ReactiveAgent",)
LOOKAHEAD_CLASS_NAMES = ("LookaheadAgent", "DepthLimitedLookaheadAgent")
DEPTH_KWARGS = ("depth", "max_depth", "search_depth")


def _find_class(module_name, preferred, required_methods):
    module = importlib.import_module(module_name)
    for name in preferred:
        if hasattr(module, name):
            return getattr(module, name)
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ == module.__name__ and all(hasattr(obj, m) for m in required_methods):
            return obj
    raise ImportError(f"No suitable class in {module_name}")


def _make_lookahead(cls, depth):
    params = inspect.signature(cls).parameters
    for kw in DEPTH_KWARGS:
        if kw in params:
            return cls(**{kw: depth})
    return cls(depth)


def load_components(use_mock: bool = False):
    """Return (env_factory, reactive_factory, lookahead_factory(depth), source).

    source is "real" or "mock" so results can be labeled honestly.
    """
    if not use_mock:
        try:
            env_cls = _find_class("game.environment", ENV_CLASS_NAMES, ("reset", "step", "get_state"))
            rea_cls = _find_class("agents.reactive", REACTIVE_CLASS_NAMES, ("choose_action",))
            look_cls = _find_class("agents.lookahead", LOOKAHEAD_CLASS_NAMES, ("choose_action",))
            return (env_cls, rea_cls, lambda depth: _make_lookahead(look_cls, depth), "real")
        except ImportError:
            pass
    from experiments.mocks import MockEnvironment, MockLookaheadAgent, MockReactiveAgent
    return (MockEnvironment, MockReactiveAgent, lambda depth: MockLookaheadAgent(depth=depth), "mock")
