import matplotlib.pyplot as plt
from collections import deque
from heapq import heapify, heappush, heappop
from collections import defaultdict
from numpy import random
import queue
import numpy as np

# Functions for path planning

# let say node = (1,1)

def getNeighbors(node, grid_map):
       neighors = []
       
       for delta in ((0,1), (0, -1), (1,0), (-1,0), (1,1), (-1,-1), (1,-1), (-1,1)):
              cand = (node[0] + delta[0], node[1]+delta[1])
              cost = np.sqrt(delta[0]**2 + delta[1]**2) 
              if (cand[0]>=0 and cand[0]<len(grid_map) and cand[1]>=0 and cand[1]<len(grid_map[0]) and grid_map[cand[0]] [cand[1]] <0.3):
                     neighors.append((cand, cost))
       return neighors

def heuristic(a, b):
    return np.sqrt((b[0] - a[0])**2 + (b[1] - a[1])**2)


def BFS(start, goal, grid_map):
       fig, ax = plt.subplots(figsize=(8, 6))
       ax.imshow(grid_map, cmap='binary', origin='upper')  # White = free, Black = obstacle
       plt.ion()

       # Plot Start and Goal with distinct, visible markers
       ax.plot(start[1], start[0], 'go', markersize=9, label='Start')
       ax.plot(goal[1], goal[0], 'r*', markersize=12, label='Goal')
       ax.set_title("BFS Path Planning (Exploring...)")
       ax.set_xlabel("X (Cols)")
       ax.set_ylabel("Y (Rows)")
       ax.legend(loc='upper right')
       plt.pause(0.01)

       if start == goal:
              plt.ioff()
              plt.show()
              return [start]
       
       # 1. Initialize queue and visited
       p_queue = deque([start])
       visited = {start}
       parent = {}
       found = False

       while p_queue:
              v = p_queue.popleft()

              # Animate explored nodes (skip overwriting start & goal markers)
              if v != start and v != goal:
                     ax.plot(v[1], v[0], '.', color='deepskyblue', markersize=6)
                     plt.pause(0.001)

              # 2. Early exit when goal is popped
              if v == goal:
                     found = True
                     break

              for (neighbor, _) in getNeighbors(v, grid_map):
                     if neighbor not in visited:
                            visited.add(neighbor)
                            parent[neighbor] =  v
                            p_queue.append(neighbor)

       # 3. Handle unreachable goal
       if not found and goal not in parent:
              ax.set_title("BFS Path Planning - No Path Found!")
              plt.ioff()
              plt.show()
              print("No path found!")
              return None

       # 4. Reconstruct path
       path = []
       curr = goal
       while curr != start:
              path.append(curr)
              curr = parent[curr]
       path.append(start)
       path.reverse()

       # 5. Plot final path as a clear, connected line
       path_y = [p[0] for p in path]
       path_x = [p[1] for p in path]
       ax.plot(path_x, path_y, color='crimson', linewidth=2.5, label='Path')
       ax.set_title("BFS Path Planning - Path Found!")
       ax.legend(loc='upper right')

       plt.ioff()
       plt.show()
       
       return path


def Disktra(start, goal, grid_map, animate=False, save_figure="path_planned.png"):
       fig, ax = plt.subplots(figsize=(8, 6))
       ax.imshow(grid_map, cmap='binary', origin='upper')  # White = free, Black = obstacle

       # Plot Start and Goal with distinct, visible markers
       ax.plot(start[1], start[0], 'go', markersize=9, label='Start')
       ax.plot(goal[1], goal[0], 'r*', markersize=12, label='Goal')
       ax.set_title("Dijkstra Path Planning")
       ax.set_xlabel("X (Cols)")
       ax.set_ylabel("Y (Rows)")
       ax.legend(loc='upper right')

       if animate:
              plt.ion()
              plt.pause(0.01)

       distances = defaultdict(lambda: float("inf"))
       distances[start] = 0

       if start == goal:
              if save_figure:
                     plt.savefig(save_figure, dpi=150)
              plt.close(fig)
              return [start]

       # 1. Initialize queue and visited
       p_queue = [(heuristic(start, goal), 0, start)]
       heapify(p_queue)
       visited = set()
       parent = {}
       found = False

       while p_queue:
              f_score, dist, v = heappop(p_queue)

              if animate and v != start and v != goal:
                     ax.plot(v[1], v[0], '.', color='deepskyblue', markersize=6)
                     plt.pause(0.001)

              # 2. Early exit when goal is popped
              if v == goal:
                     found = True
                     break

              if dist > distances[v]:
                     continue

              if v in visited:
                     continue

              visited.add(v)
              for (neighbor, costvu) in getNeighbors(v, grid_map):
                     if neighbor not in visited:
                            newcost = distances[v] + costvu
                            if newcost < distances[neighbor]:
                                   distances[neighbor] = newcost
                                   f_score = newcost + heuristic(neighbor, goal)
                                   heappush(p_queue, (f_score, newcost, neighbor))
                                   parent[neighbor] = v

       # 3. Handle unreachable goal
       if not found and goal not in parent:
              ax.set_title("Dijkstra Path Planning - No Path Found!")
              if save_figure:
                     plt.savefig(save_figure, dpi=150)
              plt.close(fig)
              print("[planner] No path found!")
              return None

       # 4. Reconstruct path
       path = []
       curr = goal
       while curr != start:
              path.append(curr)
              curr = parent[curr]
       path.append(start)
       path.reverse()

       # 5. Plot final path
       path_y = [p[0] for p in path]
       path_x = [p[1] for p in path]
       ax.plot(path_x, path_y, color='crimson', linewidth=2.5, label='Path')
       ax.set_title("Dijkstra Path Planning - Path Found!")
       ax.legend(loc='upper right')

       if save_figure:
              plt.savefig(save_figure, dpi=150)
              print(f"[planner] Saved planned path to {save_figure}")

       if animate:
              plt.ioff()
              plt.show()
       else:
              plt.close(fig)

       return path


if __name__ == "__main__":
    rows = 20
    cols = 30
    test_map = np.random.rand(rows, cols) < 0.1

    start = (random.randint(0, rows - 1), random.randint(0, cols - 1))
    goal  = (random.randint(0, rows - 1), random.randint(0, cols - 1))

    while test_map[start[0], start[1]]:
        start = (random.randint(0, rows - 1), random.randint(0, cols - 1))
    while test_map[goal[0], goal[1]] or goal == start:
        goal = (random.randint(0, rows - 1), random.randint(0, cols - 1))

    print("Testing Dijkstra...")
    result = Disktra(start, goal, test_map)
    print(f"Result path length: {len(result) if result else 'No path'}")