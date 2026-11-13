from time import sleep
from room_explorer import world2grid
from room_explorer import grid2world
import py_trees
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from heapq import heapify, heappush, heappop
from collections import defaultdict
from numpy import random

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


# what if we make it directional priority. such that given a direc, the robot rotates until it aligns with the direction
class Planning(py_trees.behaviour.Behaviour):
    def __init__(self, name, blackboard, goal):
        super(Planning, self).__init__(name)
        self.robot=blackboard.read("robot")
        self.blackboard=blackboard
        self.g=goal
        self.map = np.load('cspace.npy')
        self.px, self.py = world2grid(self.g[0], self.g[1])
        self.goal=(self.px, self.py)


    def setup(self):
        self.logger.debug(" %s [Planner::setup()]   " % self.name)

    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        
        self.gps = self.robot.getDevice('gps')
        self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)


        self.logger.debug(" %s [Planning::initialise()]" % self.name)

    def update(self):

        self.xw = self.gps.getValues()[0]
        self.yw = self.gps.getValues()[1]
        self.start = world2grid(self.xw, self.yw)


        self.p_queue = [(heuristic(self.start, self.goal), 0, self.start)]
        heapify(self.p_queue)
        self.visited = set()
        self.parent = {}
        self.found = False

        distances = defaultdict(lambda: float("inf"))
        distances[self.start] = 0


        if self.start == self.goal:
                return [self.start]

        while self.p_queue:
                f_score, dist, v = heappop(self.p_queue)

                # 2. Early exit when self.goal is popped
                if v == self.goal:
                        self.found = True
                        break

                if dist > distances[v]:
                        continue

                if v in self.visited:
                        continue

                self.visited.add(v)
                for (neighbor, costvu) in getNeighbors(v, self.map):
                        if neighbor not in self.visited:
                                newcost = distances[v] + costvu
                                if newcost < distances[neighbor]:
                                    distances[neighbor] = newcost
                                    f_score = newcost + heuristic(neighbor, self.goal)
                                    heappush(self.p_queue, (f_score, newcost, neighbor))
                                    self.parent[neighbor] = v

        # 3. Handle unreachable self.goal
        if not self.found and self.goal not in self.parent:
                # ax.set_title("Dijkstra Path Planning - No Path Found!")
                # plt.savefig(save_figure, dpi=150)
                # plt.close(fig)
                print("[planner] No path found!")
                return py_trees.common.Status.FAILURE

        # 4. Reconstruct path
        path = []
        curr = self.goal
        while curr != self.start:
                path.append(curr)
                curr = self.parent[curr]
        path.append(self.start)
        path.reverse()

        # 5. Plot final path
        path_y = [p[0] for p in path]
        path_x = [p[1] for p in path]
        # ax.plot(path_x, path_y, color='crimson', linewidth=2.5, label='Path')
        # ax.set_title("Dijkstra Path Planning - Path Found!")
        # ax.legend(loc='upper right')
        # plt.savefig(save_figure, dpi=150)
        # plt.close(fig)

        path_world = [grid2world(r, c) for r, c in path]
        smooth_waypoints = path_world[::10]
        if path_world[-1] not in smooth_waypoints:
            smooth_waypoints.append(path_world[-1])


        self.blackboard.write('waypoints', np.array(smooth_waypoints))
        print("Planned path for {}".format(self.name))
        return py_trees.common.Status.SUCCESS