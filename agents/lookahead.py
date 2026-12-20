
class LookaheadAgent:

    def __init__(self, depth=2):
        self.depth = depth
        self.last_evaluated_states = 0

    def search(self, rows, lane, row_index, depth_remaining):

        if depth_remaining == 0 or row_index >= len(rows):
            return 0

        best_score = float("-inf")

        for action in [-1, 0, 1]:
            new_lane = lane + action

            if new_lane < 0 or new_lane > 2:
                continue

            self.last_evaluated_states += 1

            cell = rows[row_index][new_lane]

            if cell == "obstacle":
                score = -100

            else:
                reward = 6 if cell == "coin" else 1

                future_score = self.search(
                    rows,
                    new_lane,
                    row_index + 1,
                    depth_remaining - 1
                )

                score = reward + future_score

            best_score = max(best_score, score)

        return best_score


    def choose_action(self, state):

        rows = state["visible_rows"]
        lane = state["lane"]

        self.last_evaluated_states = 0

        best_score = float("-inf")
        best_action = 0

        for action in [0, -1, 1]:

            new_lane = lane + action

            if new_lane < 0 or new_lane > 2:
                continue

            self.last_evaluated_states += 1

            cell = rows[0][new_lane]

            if cell == "obstacle":
                score = -100

            else:
                reward = 6 if cell == "coin" else 1

                future_score = self.search(
                    rows,
                    new_lane,
                    1,
                    self.depth - 1
                )

                score = reward + future_score

            if score > best_score:
                best_score = score
                best_action = action

        return best_action
