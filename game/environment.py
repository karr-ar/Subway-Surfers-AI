"""Headless environment for a three-lane endless runner.

visible_rows contains up to five upcoming rows, with the
nearest row at index 0. Each row contains three cells
representing the left, middle and right lanes.

Row generation preserves at least one survivable path
from the initial player position.

Each action advances one row. Distance counts survived rows.
Speed controls animation pace rather than logical step size.
"""
import random
import copy

class GameEnvironment:
   
    def __init__(self,seed=None):
            self.reset(seed)
            
    def generate_row(self):
          row=self.rng.choices(["empty", "coin", "obstacle"], weights=[55, 35, min(25+(self.distance//1.5),45)], k=3)
          new_reachable_lanes={i for i in range(3) for l in self.reachable_lanes if abs(i-l)<2 and row[i]!="obstacle"}
          if not new_reachable_lanes:
               clear_spot=self.rng.choice(sorted(self.reachable_lanes))
               row[clear_spot]='empty'
               new_reachable_lanes.add(clear_spot)
          self.reachable_lanes=new_reachable_lanes

          return row
    def get_state(self):
        return {
        "lane": self.lane,
        "visible_rows": copy.deepcopy(self.visible_rows),
        "distance": self.distance,
        "coins": self.coins,
        "speed": self.speed,
        "done": self.done
        }
    def reset(self,seed=None):
          self.reachable_lanes={1}
          self.rng = random.Random(seed)
          self.lane=1
          self.distance=0
          self.coins=0
          self.speed=1.0
          self.done=False
          self.visible_rows=[self.generate_row() for i in range(5)]

          return self.get_state()

    
    def get_valid_actions(self):
          return [a for a in [-1, 0, 1] if 0 <= self.lane + a <= 2]

    def step(self,action):
          reward=0
          if self.done:
            return (self.get_state(), 0, True)

          if type(action) is not int or action not in self.get_valid_actions():
            raise ValueError("Invalid action")

          self.lane+=action
          next_row=self.visible_rows.pop(0)
          if next_row[self.lane]=="obstacle":
               self.done=True
               reward=-100

          elif next_row[self.lane]=="empty":
               reward=1
           
          elif next_row[self.lane]=="coin":
               reward=6
               self.coins+=1
             
          if not self.done:
            self.distance+=1
            self.update_difficulty()
            self.visible_rows.append(self.generate_row())
            

          return (self.get_state(),reward,self.done)
    def update_difficulty(self):
         self.speed=min(1.0 + 0.5 * (self.distance // 15),3.0)

        
          
          

    
