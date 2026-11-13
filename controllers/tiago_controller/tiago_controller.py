"""tiago_controller controller."""

from controller import Supervisor
import numpy as np
from room_explorer import (
    explore_room,
    follow_path,
    world2grid,
    grid2world,
    world2map,
    map2world,
    X_MIN, X_MAX, Y_MIN, Y_MAX,
    MAP_W, MAP_H,
    DEFAULT_WP
)
from planner import Disktra, BFS


def main():
    robot = Supervisor()

    # Step 1: Explore room and build C-Space
    print("=== Step 1: Exploring room and generating C-Space ===")
    cspace, occupancy_map = explore_room(robot, waypoints=DEFAULT_WP, save_plots=True)
    
    print(f"Exploration complete! C-Space shape: {cspace.shape}")
    

    # Step 2: Path Planning on C-Space
    start_world = (0.70, 0.02)
    goal_world  = (-1.71, -3.45)

    # Convert continuous world coordinates (m) to grid cell tuples (row, col)
    start_cell = world2grid(*start_world)
    goal_cell  = world2grid(*goal_world)

    print(f"Planning path from {start_world} (cell {start_cell}) to {goal_world} (cell {goal_cell})...")
    path_grid = Disktra(start_cell, goal_cell, cspace)

    if path_grid:
        # Convert planned grid cells back to continuous world coordinates (in meters)
        path_world = [grid2world(r, c) for r, c in path_grid]

        # Downsample path (every 10th cell + final goal) for smooth robot motion
        smooth_waypoints = path_world[::10]
        if path_world[-1] not in smooth_waypoints:
            smooth_waypoints.append(path_world[-1])

        # Step 3: Drive along the planned path
        print(f"=== Step 3: Following planned path ({len(smooth_waypoints)} waypoints) ===")
        follow_path(robot, smooth_waypoints)
    else:
        print("No path found between start and goal!")

    # Keep robot standing idle so the Webots controller stays active
    timestep = int(robot.getBasicTimeStep())
    while robot.step(timestep) != -1:
        pass


if __name__ == "__main__":
    main()