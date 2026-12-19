import unittest
from game.environment import GameEnvironment


class TestGameEnvironment(unittest.TestCase):

    def setUp(self):
        self.env = GameEnvironment(seed=42)

    def test_initial_state(self):
        state = self.env.get_state()
        self.assertEqual(set(state), {
            "lane", "visible_rows", "distance",
            "coins", "speed", "done"
        })
        self.assertEqual(state["lane"], 1)
        self.assertEqual(state["distance"], 0)
        self.assertEqual(state["coins"], 0)
        self.assertEqual(state["speed"], 1.0)
        self.assertIsInstance(state["speed"], float)
        self.assertFalse(state["done"])
        self.assertEqual(len(state["visible_rows"]), 5)

    def test_generated_rows(self):
        for distance in (0, 100):
            self.env.distance = distance

            for _ in range(200):
                row = self.env.generate_row()
                self.assertEqual(len(row), 3)
                self.assertTrue(all(
                    cell in ("empty", "coin", "obstacle")
                    for cell in row
                ))
                self.assertLess(row.count("obstacle"), 3)

    def test_movement(self):
        for action in (-1, 0, 1):
            with self.subTest(action=action):
                self.env.reset(42)
                self.env.visible_rows[0] = [
                    "empty", "empty", "empty"
                ]

                state, reward, done = self.env.step(action)

                self.assertEqual(state["lane"], 1 + action)
                self.assertEqual(state["distance"], 1)
                self.assertEqual(reward, 1)
                self.assertFalse(done)

    def test_valid_actions(self):
        for lane, expected in [
            (0, [0, 1]),
            (1, [-1, 0, 1]),
            (2, [-1, 0])
        ]:
            self.env.lane = lane
            self.assertEqual(
                self.env.get_valid_actions(), expected
            )

    def test_invalid_actions(self):
        for lane, action in [(0, -1), (2, 1), (1, 3)]:
            with self.subTest(lane=lane, action=action):
                self.env.lane = lane
                before = self.env.get_state()

                with self.assertRaises(ValueError):
                    self.env.step(action)

                self.assertEqual(
                    self.env.get_state(), before
                )

    def test_row_advancement(self):
        self.env.visible_rows[0] = [
            "empty", "empty", "empty"
        ]

        before = self.env.get_state()["visible_rows"]
        state, _, _ = self.env.step(0)

        self.assertEqual(len(state["visible_rows"]), 5)
        self.assertEqual(
            state["visible_rows"][:-1], before[1:]
        )

    def test_coin_collection(self):
        self.env.visible_rows[0] = [
            "coin", "empty", "empty"
        ]

        state, reward, done = self.env.step(-1)

        self.assertEqual(state["coins"], 1)
        self.assertEqual(state["distance"], 1)
        self.assertEqual(reward, 6)
        self.assertFalse(done)

    def test_collision(self):
        self.env.visible_rows[0] = [
            "empty", "empty", "obstacle"
        ]

        state, reward, done = self.env.step(1)

        self.assertEqual(state["lane"], 2)
        self.assertTrue(done)
        self.assertTrue(state["done"])
        self.assertEqual(reward, -100)
        self.assertEqual(state["distance"], 0)
        self.assertEqual(len(state["visible_rows"]), 4)

    def test_step_after_game_over(self):
        self.env.visible_rows[0] = [
            "empty", "obstacle", "empty"
        ]

        self.env.step(0)
        before = self.env.get_state()

        state, reward, done = self.env.step(0)

        self.assertEqual(state, before)
        self.assertEqual(reward, 0)
        self.assertTrue(done)

    def test_reset(self):
        initial = self.env.get_state()

        self.env.visible_rows[0] = [
            "empty", "coin", "empty"
        ]
        self.env.step(0)

        self.env.visible_rows[0] = [
            "empty", "obstacle", "empty"
        ]
        self.env.step(0)

        self.assertEqual(
            self.env.reset(42), initial
        )

    def test_state_is_independent_copy(self):
        original = self.env.get_state()
        state = self.env.get_state()

        state["lane"] = 0
        state["visible_rows"][0][0] = "changed"
        state["visible_rows"].clear()

        self.assertEqual(
            self.env.get_state(), original
        )

    def test_deterministic_episodes(self):
        for seed in (0, 42, 123, 456):
            with self.subTest(seed=seed):
                first = GameEnvironment(seed)
                second = GameEnvironment(seed)

                self.assertEqual(
                    first.get_state(), second.get_state()
                )

                for _ in range(150):
                    state = first.get_state()

                    safe = [
                        a for a in first.get_valid_actions()
                        if state["visible_rows"][0][
                            state["lane"] + a
                        ] != "obstacle"
                    ]

                    action = safe[0] if safe else 0

                    result1 = first.step(action)
                    result2 = second.step(action)

                    self.assertEqual(result1, result2)

                    if result1[2]:
                        break

    def test_speed_scaling(self):
        cases = [
            (0, 1.0),
            (14, 1.0),
            (15, 1.5),
            (29, 1.5),
            (30, 2.0),
            (45, 2.5),
            (60, 3.0),
            (100, 3.0)
        ]

        for distance, expected in cases:
            with self.subTest(distance=distance):
                self.env.distance = distance
                self.env.update_difficulty()

                self.assertEqual(
                    self.env.speed, expected
                )

    def test_difficulty_updates_during_step(self):
        self.env.distance = 14

        self.env.visible_rows[0] = [
            "empty", "empty", "empty"
        ]

        state, _, _ = self.env.step(0)

        self.assertEqual(state["distance"], 15)
        self.assertEqual(state["speed"], 1.5)

    def test_survivable_path(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                env = GameEnvironment(seed)
                reachable = {1}
                rows = env.get_state()["visible_rows"]

                for distance in range(1, 301):
                    env.distance = distance
                    rows.append(env.generate_row())

                for index, row in enumerate(rows):
                    reachable = {
                        i for i in range(3)
                        for lane in reachable
                        if abs(i - lane) <= 1
                        and row[i] != "obstacle"
                    }

                    self.assertTrue(
                        reachable,
                        f"No survivable path at row {index}, seed {seed}"
                    )


if __name__ == "__main__":
    unittest.main()