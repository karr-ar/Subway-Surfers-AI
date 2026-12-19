"""Demonstration entry point for the renderer.

    python -m visualization.demo --samples              # browse states (L lane change, C crash)
    python -m visualization.demo --agent reactive       # watch an agent play
    python -m visualization.demo --agent lookahead --depth 4 --seed 7
    python -m visualization.demo --mock ...             # force mock env/agents

In the agent view: 1 = reactive, 2 = lookahead, R restart, N next seed,
SPACE pause, UP/DOWN animation speed, ESC quit.
"""

from __future__ import annotations

import argparse

import pygame

from visualization.renderer import Renderer
from visualization.sample_states import CRASH_SEQUENCE, LANE_CHANGE_SEQUENCE, SAMPLE_STATES


def browse_samples():
    """LEFT/RIGHT flip through sample states; L plays a lane change, C plays a crash."""
    r = Renderer()
    r.open_window("Renderer sample states")
    clock = pygame.time.Clock()
    idx, clip_frame = 0, None
    seq, clip_name = LANE_CHANGE_SEQUENCE, "lane-change clip"
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_RIGHT:
                    idx, clip_frame = (idx + 1) % len(SAMPLE_STATES), None
                elif e.key == pygame.K_LEFT:
                    idx, clip_frame = (idx - 1) % len(SAMPLE_STATES), None
                elif e.key == pygame.K_l:
                    seq, clip_name, clip_frame = LANE_CHANGE_SEQUENCE, "lane-change clip", 0
                elif e.key == pygame.K_c:
                    seq, clip_name, clip_frame = CRASH_SEQUENCE, "crash clip", 0
        if clip_frame is not None:
            step, sub = divmod(clip_frame, 30)
            if step + 1 < len(seq):
                r.draw(seq[step + 1], seq[step], sub / 30, agent_label=clip_name)
                clip_frame += 1
            else:
                r.draw(seq[-1], seq[-2], 1.0, agent_label=clip_name)
        else:
            caption, state = SAMPLE_STATES[idx]
            r.draw(state, agent_label=f"sample {idx + 1}/{len(SAMPLE_STATES)}: {caption}")
        pygame.display.flip()
        clock.tick(60)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", action="store_true", help="browse hand-made sample states")
    p.add_argument("--agent", default="lookahead", choices=["reactive", "lookahead"])
    p.add_argument("--depth", type=int, default=3, help="lookahead depth")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mock", action="store_true", help="use mock env/agents even if real ones exist")
    args = p.parse_args(argv)

    if args.samples:
        browse_samples()
        return

    from experiments.registry import load_components  # pygame-free loader
    from visualization.renderer import play
    env_f, rea_f, look_f, source = load_components(args.mock)
    print(f"Using {source} environment/agents")
    agents = {
        "reactive": rea_f,
        f"lookahead(d={args.depth})": lambda: look_f(args.depth),
    }
    start = "reactive" if args.agent == "reactive" else f"lookahead(d={args.depth})"
    play(env_f, agents, start, seed=args.seed)


if __name__ == "__main__":
    main()
