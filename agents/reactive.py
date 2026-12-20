
class ReactiveAgent:

    def __init__(self):
        self.last_evaluated_states = 0

    def choose_action(self, state):
        lane = state["lane"]
        row = state["visible_rows"][0]

        actions = [0, -1, 1]
        safe_actions = []

        self.last_evaluated_states = 0

        for action in actions:
            new_lane = lane + action

            if new_lane < 0 or new_lane > 2:
                continue

            self.last_evaluated_states += 1

            if row[new_lane] == "obstacle":
                continue

            safe_actions.append(action)

        for action in safe_actions:
            new_lane = lane + action

            if row[new_lane] == "coin":
                return action

        if safe_actions:
            return safe_actions[0]

        return 0