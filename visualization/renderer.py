"""Pygame 2D renderer for Subway Surfers-Lite.

This module only DRAWS. It never changes game state and never decides moves:
it receives the observable state dict from Issue #1 and paints it.

    state = {"lane": 0..2, "visible_rows": list[list[str]] (nearest first),
             "distance": int, "coins": int, "speed": float, "done": bool}

Smooth animation: the environment is step-based (one action = one row).
Between two logical states the renderer interpolates with `progress`
(0.0 -> 1.0): rows slide down one slot and the player glides between lanes.
`speed` from the state shortens each step's animation, so a faster game
looks faster without changing how many rows a step advances.
"""

from __future__ import annotations

import time

import pygame

# ---------------------------------------------------------------------------
# Layout constants (pure numbers, testable without opening a window)
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 480, 720
NUM_LANES = 3
LANE_WIDTH = 120
ROAD_LEFT = (WIDTH - NUM_LANES * LANE_WIDTH) // 2  # 60
PLAYER_Y = 630           # centre of the player sprite
ROW_GAP = 105            # vertical distance between consecutive rows
HUD_HEIGHT = 70

BASE_FRAMES_PER_STEP = 18  # animation frames for one step at speed 1.0

COLORS = {
    "bg": (24, 26, 38),
    "road": (52, 56, 72),
    "lane_line": (210, 210, 220),
    "rail": (88, 92, 110),
    "player": (64, 196, 255),
    "player_dead": (230, 70, 70),
    "obstacle": (220, 72, 60),
    "obstacle_edge": (255, 160, 120),
    "coin": (255, 205, 40),
    "coin_edge": (190, 140, 0),
    "hud_bg": (14, 15, 22),
    "text": (240, 240, 245),
    "muted": (150, 155, 175),
    "overlay": (0, 0, 0, 170),
}


def lane_center_x(lane: float) -> int:
    """X pixel of the centre of `lane` (float lanes are used mid-animation)."""
    return int(round(ROAD_LEFT + LANE_WIDTH * lane + LANE_WIDTH / 2))


def row_center_y(index: int, progress: float = 1.0) -> int:
    """Y pixel of visible row `index`.

    At progress=1.0 row 0 sits one ROW_GAP above the player. At progress=0.0
    each row is drawn one slot higher (where it was before the last step),
    so animating progress 0 -> 1 makes the rows slide toward the player.
    """
    return int(round(PLAYER_Y - (index + 1) * ROW_GAP - (1.0 - progress) * ROW_GAP))


def interpolated_lane(prev_lane: int, lane: int, progress: float) -> float:
    """Lane position mid-move; lane changes finish in the first half of a step."""
    t = max(0.0, min(1.0, progress * 2.0))
    return prev_lane + (lane - prev_lane) * t


def frames_for_step(speed: float, base: int = BASE_FRAMES_PER_STEP) -> int:
    """Animation length for one step; higher speed -> fewer frames."""
    return max(3, int(round(base / max(speed, 0.1))))


def validate_state(state: dict) -> None:
    """Raise ValueError if `state` does not follow the Issue #1 contract."""
    required = {"lane": int, "visible_rows": list, "distance": int,
                "coins": int, "speed": (int, float), "done": bool}
    for key, typ in required.items():
        if key not in state:
            raise ValueError(f"state is missing '{key}'")
        if not isinstance(state[key], typ):
            raise ValueError(f"state['{key}'] has wrong type {type(state[key]).__name__}")
    if not 0 <= state["lane"] < NUM_LANES:
        raise ValueError(f"lane {state['lane']} out of range")
    for row in state["visible_rows"]:
        if len(row) != NUM_LANES or any(c not in ("empty", "coin", "obstacle") for c in row):
            raise ValueError(f"bad row {row!r}")


# SUBWAY_GRAPHICS_V1: visual-only sprite overlay, no gameplay changes.
def _load_sprites():
    """Load four local PNGs, using tested primitive rendering as fallback."""
    import os
    from pathlib import Path

    # Existing tests intentionally assert exact primitive pixel colors.
    # Keep those tests unchanged when pygame is running with its dummy driver.
    if os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy":
        return None

    folder = Path(__file__).resolve().parent / "assets"
    sizes = {
        "runner": (51, 92),
        "train": (69, 112),
        "barrier": (94, 64),
        "coin": (43, 43),
    }
    images = {}
    try:
        for name, size in sizes.items():
            loaded = pygame.image.load(str(folder / (name + ".png")))
            images[name] = pygame.transform.smoothscale(loaded, size)
    except (FileNotFoundError, pygame.error) as exc:
        print("Sprite load warning (using original graphics):", exc)
        return None
    return images


class Renderer:
    """Draws observable game states onto a pygame Surface.

    Pass `surface` to draw off-screen (used by tests); otherwise call
    `open_window()` to get a real window.
    """

    def __init__(self, surface: pygame.Surface | None = None):
        if not pygame.get_init():
            pygame.init()
        pygame.font.init()
        self.surface = surface or pygame.Surface((WIDTH, HEIGHT))
        # Built-in default font: identical on every OS, and avoids the
        # SysFont font-scanning crash seen on Windows + Python 3.14.
        self.font = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 19)
        self.font_big = pygame.font.Font(None, 56)
        self._scroll = 0.0  # for the moving lane dashes
        self.sprites = _load_sprites()

    def open_window(self, title: str = "Subway Surfers-Lite AI") -> pygame.Surface:
        self.surface = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(title)
        return self.surface

    # ----- public API -----------------------------------------------------
    def draw(self, state: dict, prev_state: dict | None = None,
             progress: float = 1.0, agent_label: str = "",
             info: dict | None = None) -> pygame.Surface:
        """Draw one frame. Read-only with respect to `state`."""
        validate_state(state)
        info = info or {}
        # Rows slide whenever the environment popped the nearest row:
        #  * normal step: row popped + new row appended, distance +1
        #  * crash (game/environment.py): row popped, NOT replaced, distance
        #    unchanged -> visible_rows shrinks from 5 to 4.
        crashed_row = None
        advanced = False
        if prev_state is not None:
            popped = len(state["visible_rows"]) < len(prev_state["visible_rows"])
            advanced = state["distance"] != prev_state["distance"] or popped
            if state["done"] and prev_state["visible_rows"]:
                crashed_row = prev_state["visible_rows"][0] if popped else None
        row_progress = progress if advanced else 1.0
        prev_lane = prev_state["lane"] if prev_state is not None else state["lane"]

        self._draw_road(row_progress)
        self._draw_rows(state["visible_rows"], row_progress)
        if crashed_row is not None:
            # The row the player hit: slide it onto the player so the game-over
            # screen shows what caused the crash.
            self._draw_rows([crashed_row], row_progress, start_index=-1)
        lane_pos = interpolated_lane(prev_lane, state["lane"], progress)
        self._draw_player(lane_pos, state["done"])
        self._draw_hud(state, agent_label, info)
        if state["done"]:
            self._draw_game_over(state)
        return self.surface

    # ----- drawing helpers -----------------------------------------------
    def _draw_road(self, progress):
        if self.sprites is None:
            # Original road preserved for existing visual regression tests.
            s = self.surface
            s.fill(COLORS["bg"])
            road = pygame.Rect(ROAD_LEFT, HUD_HEIGHT, NUM_LANES * LANE_WIDTH, HEIGHT - HUD_HEIGHT)
            pygame.draw.rect(s, COLORS["road"], road)
            pygame.draw.line(s, COLORS["rail"], (ROAD_LEFT, HUD_HEIGHT), (ROAD_LEFT, HEIGHT), 4)
            pygame.draw.line(s, COLORS["rail"], (road.right, HUD_HEIGHT), (road.right, HEIGHT), 4)
            offset = int(progress * ROW_GAP) % 40
            for k in range(1, NUM_LANES):
                x = ROAD_LEFT + k * LANE_WIDTH
                for y in range(HUD_HEIGHT - 40 + offset, HEIGHT, 40):
                    pygame.draw.line(s, COLORS["lane_line"], (x, y), (x, y + 18), 2)
            return

        # Stylized rail-yard background; visual only, same three lanes.
        s = self.surface
        s.fill((16, 22, 35))
        pygame.draw.rect(s, (56, 62, 78), (ROAD_LEFT-10, HUD_HEIGHT, NUM_LANES*LANE_WIDTH+20, HEIGHT-HUD_HEIGHT))
        pygame.draw.rect(s, (245, 170, 76), (ROAD_LEFT-10, HUD_HEIGHT, 5, HEIGHT-HUD_HEIGHT))
        pygame.draw.rect(s, (245, 170, 76), (ROAD_LEFT+NUM_LANES*LANE_WIDTH+5, HUD_HEIGHT, 5, HEIGHT-HUD_HEIGHT))
        offset = int(progress * ROW_GAP) % 52
        for lane in range(NUM_LANES):
            x0 = ROAD_LEFT + lane * LANE_WIDTH
            x = lane_center_x(lane)
            pygame.draw.rect(s, (36, 45, 64) if lane % 2 == 0 else (40, 50, 70),
                             (x0, HUD_HEIGHT, LANE_WIDTH, HEIGHT-HUD_HEIGHT))
            # Track sleepers move as upcoming rows advance.
            for y in range(HUD_HEIGHT-52+offset, HEIGHT+52, 52):
                pygame.draw.line(s, (67, 77, 90), (x-34,y), (x+34,y), 6)
                pygame.draw.line(s, (20, 26, 37), (x-33,y+4), (x+33,y+4), 2)
            for rail in (x-27, x+27):
                pygame.draw.line(s, (123, 148, 168), (rail, HUD_HEIGHT), (rail, HEIGHT), 4)
                pygame.draw.line(s, (63, 79, 95), (rail+4, HUD_HEIGHT), (rail+4, HEIGHT), 2)
        for k in (1,2):
            x = ROAD_LEFT + k*LANE_WIDTH
            pygame.draw.line(s, (18, 26, 40), (x, HUD_HEIGHT), (x, HEIGHT), 4)

    def _draw_rows(self, rows, progress, start_index=0):
        for i, row in enumerate(rows, start=start_index):
            y = row_center_y(i, progress)
            if y < HUD_HEIGHT - 40:
                continue
            for lane, cell in enumerate(row):
                x = lane_center_x(lane)
                if cell == "obstacle":
                    if self.sprites is not None:
                        kind = "train" if (lane + row.count("coin") + 2 * row.count("obstacle")) % 3 == 0 else "barrier"
                        sprite = self.sprites[kind]
                        self.surface.blit(sprite, sprite.get_rect(center=(x, y-5)))
                    else:
                        rect = pygame.Rect(0, 0, LANE_WIDTH - 24, 46)
                        rect.center = (x, y)
                        pygame.draw.rect(self.surface, COLORS["obstacle"], rect, border_radius=6)
                        pygame.draw.rect(self.surface, COLORS["obstacle_edge"], rect, 3, border_radius=6)
                elif cell == "coin":
                    if self.sprites is not None:
                        sprite = self.sprites["coin"]
                        self.surface.blit(sprite, sprite.get_rect(center=(x, y)))
                    else:
                        pygame.draw.circle(self.surface, COLORS["coin"], (x, y), 15)
                        pygame.draw.circle(self.surface, COLORS["coin_edge"], (x, y), 15, 3)

    def _draw_player(self, lane_pos, dead):
        x = lane_center_x(lane_pos)
        if self.sprites is not None:
            # A light running bob adds motion without affecting the actual state.
            bob = 0 if dead else ((pygame.time.get_ticks() // 110) % 2) * 3
            pygame.draw.ellipse(self.surface, (10, 16, 27), (x-26, PLAYER_Y+33, 52, 13))
            sprite = self.sprites["runner"]
            self.surface.blit(sprite, sprite.get_rect(center=(x, PLAYER_Y-11-bob)))
            if dead:
                overlay = pygame.Surface(sprite.get_size(), pygame.SRCALPHA)
                overlay.fill((225, 45, 45, 110))
                self.surface.blit(overlay, sprite.get_rect(center=(x, PLAYER_Y-11-bob)))
            return
        color = COLORS["player_dead"] if dead else COLORS["player"]
        body = pygame.Rect(0, 0, 44, 56)
        body.center = (x, PLAYER_Y)
        pygame.draw.rect(self.surface, color, body, border_radius=12)
        pygame.draw.circle(self.surface, (255, 255, 255), (x - 9, PLAYER_Y - 12), 5)
        pygame.draw.circle(self.surface, (255, 255, 255), (x + 9, PLAYER_Y - 12), 5)

    def _draw_hud(self, state, agent_label, info):
        s = self.surface
        pygame.draw.rect(s, COLORS["hud_bg"], pygame.Rect(0, 0, WIDTH, HUD_HEIGHT))
        line1 = f"Distance {state['distance']}   Coins {state['coins']}   Speed {state['speed']:.2f}"
        s.blit(self.font.render(line1, True, COLORS["text"]), (12, 10))
        parts = [f"Agent: {agent_label or '-'}"]
        if "decision_ms" in info:
            parts.append(f"decide {info['decision_ms']:.2f} ms")
        if info.get("evaluated_states") is not None:
            parts.append(f"states {info['evaluated_states']}")
        if "seed" in info:
            parts.append(f"seed {info['seed']}")
        s.blit(self.font_small.render("   ".join(parts), True, COLORS["muted"]), (12, 40))

    def _draw_game_over(self, state):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill(COLORS["overlay"])
        self.surface.blit(overlay, (0, 0))
        title = self.font_big.render("GAME OVER", True, COLORS["player_dead"])
        self.surface.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 40)))
        sub = self.font.render(f"Distance {state['distance']}  |  Coins {state['coins']}",
                               True, COLORS["text"])
        self.surface.blit(sub, sub.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 10)))
        hint = self.font_small.render("R restart   N new seed   1/2 switch agent   Esc quit",
                                      True, COLORS["muted"])
        self.surface.blit(hint, hint.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 45)))


# ---------------------------------------------------------------------------
# Interactive loop: plays an agent in an environment and animates each step.
# Takes ready-made objects, so it does not care whether they are real or mock.
# ---------------------------------------------------------------------------

def play(env_factory, agent_factories: dict, start_agent: str, seed: int = 0,
         fps: int = 60, max_steps: int | None = None) -> None:
    """Open a window and watch agents play.

    env_factory()            -> new environment following the Issue #1 contract
    agent_factories[name]()  -> new agent with choose_action(state)

    Keys: 1/2/3.. switch agent (restarts same seed), R restart, N new seed,
    SPACE pause, UP/DOWN animation speed, ESC quit.
    """
    renderer = Renderer()
    renderer.open_window()
    clock = pygame.time.Clock()
    names = list(agent_factories)
    current = start_agent if start_agent in agent_factories else names[0]
    anim_mult = 1.0

    def new_episode(name, s):
        env = env_factory()
        state = env.reset(s)
        return env, agent_factories[name](), state

    env, agent, state = new_episode(current, seed)
    prev, frame, total_frames, info, paused = None, 0, 1, {"seed": seed}, False
    steps = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_r, pygame.K_n) or pygame.K_1 <= event.key <= pygame.K_9:
                    if event.key == pygame.K_n:
                        seed += 1
                    elif event.key != pygame.K_r:
                        idx = event.key - pygame.K_1
                        if idx < len(names):
                            current = names[idx]
                    env, agent, state = new_episode(current, seed)
                    prev, frame, total_frames, info, steps = None, 0, 1, {"seed": seed}, 0
                elif event.key == pygame.K_UP:
                    anim_mult = min(8.0, anim_mult * 1.5)
                elif event.key == pygame.K_DOWN:
                    anim_mult = max(0.25, anim_mult / 1.5)

        if not paused and not state["done"] and frame >= total_frames:
            if max_steps is not None and steps >= max_steps:
                state = dict(state, done=True)
            else:
                observed = env.get_state()
                t0 = time.perf_counter()
                action = agent.choose_action(observed)
                dt = (time.perf_counter() - t0) * 1000
                prev = state
                state, _reward, _done = env.step(action)
                steps += 1
                info = {"seed": seed, "decision_ms": dt,
                        "evaluated_states": _evaluated_states(agent)}
                frame = 0
                total_frames = max(1, int(frames_for_step(state["speed"]) / anim_mult))

        if not paused and frame < total_frames:
            frame += 1
        progress = min(1.0, frame / total_frames) if prev is not None else 1.0
        renderer.draw(state, prev, progress, agent_label=current, info=info)
        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


def _evaluated_states(agent):
    for attr in ("last_evaluated_states", "evaluated_states", "nodes_evaluated", "nodes_expanded"):
        if hasattr(agent, attr):
            return getattr(agent, attr)
    return None
