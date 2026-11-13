"""
room_explorer.py - Room exploration, occupancy grid mapping, and C-space generation for TiagoLite.
"""

import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation

# Room and map configuration
MAP_W = 350
MAP_H = 350

# Room boundaries (5.6666 m X-axis, 8.0 m Y-axis)
X_MIN = -5.6666 / 2.0  # -2.8333 m
X_MAX =  5.6666 / 2.0  # +2.8333 m
Y_MIN = -8.0 / 2.0     # -4.0 m
Y_MAX =  8.0 / 2.0     # +4.0 m

# Cell resolutions (m per pixel)
res_x = (X_MAX - X_MIN) / MAP_W  # ~0.01889 m/pixel
res_y = (Y_MAX - Y_MIN) / MAP_H  # ~0.02286 m/pixel

# Robot radius for C-space obstacle inflation (TiagoLite base radius ~0.27 m)
ROBOT_RADIUS_M = 0.27

# Structuring disk matched to exact metric distance
rx_pix = int(np.ceil(ROBOT_RADIUS_M / res_x))
ry_pix = int(np.ceil(ROBOT_RADIUS_M / res_y))
y_grid, x_grid = np.ogrid[-ry_pix:ry_pix+1, -rx_pix:rx_pix+1]
inflation_disk = ((x_grid * res_x)**2 + (y_grid * res_y)**2 <= ROBOT_RADIUS_M**2)

# Safe calibrated exploration waypoints (centered in hallways with clear wall margins)
DEFAULT_WP = [
    ( 0.70,  0.02),    # 0 start
    ( 0.65, -3.10),    # 1 bottom right (centered in hallway, 50cm wall clearance)
    (-1.70, -3.10),    # 2 bottom left (centered in hallway, 45cm wall clearance)
    (-1.70, -1.50),    # 3 clears left wall obstacle
    (-1.70,  0.147),   # 4 top left
    (-0.535,  0.304),  # 5 midpoint — completes CW
    (-1.70,  0.15),    # 6 top left
    (-1.70, -1.50),    # 7 mirror for CCW
    (-1.70, -3.10),    # 8 bottom left
    ( 0.65, -3.10),    # 9 bottom right
    ( 0.70,  0.02),    # 10 back to start — completes CCW
]


def world2map(xw, yw):
    """Converts continuous world coordinates (xw, yw in meters) to map pixel indices (px, py).
    Returns None if point is outside configured bounds to avoid artificial border clamping."""
    if np.isnan(xw) or np.isnan(yw):
        return None

    if xw < X_MIN or xw > X_MAX or yw < Y_MIN or yw > Y_MAX:
        return None
    px = int((xw - X_MIN) / (X_MAX - X_MIN) * (MAP_W - 1))
    py = int((yw - Y_MIN) / (Y_MAX - Y_MIN) * (MAP_H - 1))
    px = int(np.clip(px, 0, MAP_W - 1))
    py = int(np.clip(py, 0, MAP_H - 1))
    py = (MAP_H - 1) - py  # Flip so py=0 is top (Y_MAX)
    return (px, py)


def map2world(px, py):
    """Converts map pixel indices (px, py) back to continuous world coordinates (xw, yw in meters)."""
    xw = X_MIN + (px / (MAP_W - 1)) * (X_MAX - X_MIN)
    yw = Y_MAX - (py / (MAP_H - 1)) * (Y_MAX - Y_MIN)
    return (xw, yw)


def world2grid(xw, yw):
    """Converts world coordinates (xw, yw in meters) to a hashable (row, col) tuple for planner.py."""
    res = world2map(xw, yw)
    if res is None:
        return None
    px, py = res
    return (py, px)  # (row, col)


def grid2world(row, col):
    """Converts a (row, col) grid cell from planner.py back to (xw, yw in meters)."""
    return map2world(col, row)


def explore_room(robot, waypoints=None, save_plots=True, blackboard=None):
    """
    Executes room exploration by driving the robot through waypoints, mapping the
    environment with LiDAR, and generating the Configuration Space (C-Space).

    Parameters:
        robot: Supervisor or Robot instance
        waypoints: List of (x, y) tuples. Defaults to DEFAULT_WP.
        save_plots: If True, saves 'cspace.png', 'trajectory_map.png', and 'cspace.npy'.
        blackboard: shared block for decision tree

    Returns:
        cspace (np.ndarray): 2D boolean array (True = obstacle/inflated, False = free)
        occupancy_map (np.ndarray): 2D float array with occupancy probabilities [0, 1]
    """
    if waypoints is None:
        waypoints = DEFAULT_WP

    timestep = int(robot.getBasicTimeStep())

    # Motor setup
    leftMotor = robot.getDevice("wheel_left_joint")
    rightMotor = robot.getDevice("wheel_right_joint")
    leftMotor.setPosition(float('inf'))
    rightMotor.setPosition(float('inf'))
    leftMotor.setVelocity(0.0)
    rightMotor.setVelocity(0.0)

    # Sensor setup
    lidar = robot.getDevice("Hokuyo URG-04LX-UG01")
    lidar.enable(timestep)
    lidar.enablePointCloud()

    gps = robot.getDevice('gps')
    gps.enable(timestep)

    compass = robot.getDevice('compass')
    compass.enable(timestep)

    display = robot.getDevice("display")

    marker_field = None
    try:
        marker_node = robot.getFromDef("marker")
        if marker_node:
            marker_field = marker_node.getField("translation")
    except Exception:
        marker_field = None

    # Map initialization
    occupancy_map = np.zeros((MAP_H, MAP_W), dtype=np.float32)

    if display:
        display.setColor(0x000000)
        display.fillRects(0, 0, MAP_W, MAP_H)

    # Controller gains & thresholds
    lidar_x = 0.202
    p1 = 1.5
    p2 = 4.0
    MAX_RHO_CONTRIB = 4.0
    ALPHA_THRESHOLD = 0.15
    ALPHA_REENTER   = 0.30
    ALPHA_DEADBAND  = 0.05
    WAYPOINT_REACH_DIST = 0.3

    index = 0
    mode = 'turn'
    path_x, path_y = [], []
    cspace = None

    print(f"[room_explorer] Starting exploration through {len(waypoints)} waypoints...")

    while robot.step(timestep) != -1:
        # Read robot pose
        gps_x, gps_y = gps.getValues()[0], gps.getValues()[1]
        c = compass.getValues()
        theta = np.arctan2(c[0], c[1])


        # True robot center
        xw = gps_x
        yw = gps_y 

        

        path_x.append(xw)
        path_y.append(yw)

        # Update visual waypoint marker
        if marker_field:
            marker_field.setSFVec3f([*waypoints[index], 0.05])

        rho   = np.sqrt((xw - waypoints[index][0])**2 + (yw - waypoints[index][1])**2)
        alpha = np.arctan2(waypoints[index][1] - yw, waypoints[index][0] - xw) - theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))

        print(f"mode={mode}  wp={index}/{len(waypoints)-1}  rho={rho:.3f}  alpha={math.degrees(alpha):.1f}deg  pos=({xw:.3f},{yw:.3f})")

        # Waypoint reach check
        if rho < WAYPOINT_REACH_DIST:
            if index < len(waypoints) - 1:
                index += 1
                mode = 'turn'
                print(f"--- advancing to waypoint {index} ---")
            else:
                leftMotor.setVelocity(0.0)
                rightMotor.setVelocity(0.0)
                print("[room_explorer] All exploration waypoints completed.")
                break

        # Steering mode transitions
        if mode == 'drive' and abs(alpha) > ALPHA_REENTER:
            mode = 'turn'
        elif mode == 'turn' and abs(alpha) < ALPHA_THRESHOLD:
            mode = 'drive'

        if mode == 'turn':
            turn_speed = max(min(p1 * alpha, 2.0), -2.0)
            leftSpeed  = -turn_speed
            rightSpeed =  turn_speed
        else:
            effective_alpha = alpha if abs(alpha) > ALPHA_DEADBAND else 0.0
            rho_contrib     = min(p2 * rho, MAX_RHO_CONTRIB)
            leftSpeed  = -p1 * effective_alpha + rho_contrib
            rightSpeed =  p1 * effective_alpha + rho_contrib

        leftSpeed  = max(min(leftSpeed,  6.28), -6.28)
        rightSpeed = max(min(rightSpeed, 6.28), -6.28)

        leftMotor.setVelocity(leftSpeed)
        rightMotor.setVelocity(rightSpeed)

        # LiDAR obstacle mapping
        w_T_r = np.array([
            [np.cos(theta), -np.sin(theta), gps_x + lidar_x * np.cos(theta)],
            [np.sin(theta),  np.cos(theta), gps_y  + lidar_x * np.sin(theta)],
            [0, 0, 1]
        ])

        ranges_full       = np.array(lidar.getRangeImage())
        lidar_angles_full = np.linspace(lidar.getFov()/2, -lidar.getFov()/2, len(ranges_full))

        cut = 80
        ranges       = ranges_full[cut:-cut]
        lidar_angles = lidar_angles_full[cut:-cut]
        ranges[ranges == np.inf] = 100

        X_r = np.array([
            ranges * np.cos(lidar_angles),
            ranges * np.sin(lidar_angles),
            np.ones(len(lidar_angles))
        ])
        D = w_T_r @ X_r

        # Draw robot center in red on Display
        if display:
            r_pos = world2map(xw, yw)
            if r_pos is not None:
                display.setColor(0xFF0000)
                display.drawPixel(r_pos[0], r_pos[1])

        # Map LiDAR hits
        for i in range(len(lidar_angles)):
            if ranges[i] < 4.5:
                res = world2map(D[0][i], D[1][i])
                if res is not None:
                    l_px, l_py = res
                    occupancy_map[l_py, l_px] = min(occupancy_map[l_py, l_px] + 0.01, 1.0)
                    if display:
                        v = int(occupancy_map[l_py, l_px] * 255)
                        display.setColor(v * 65536 + v * 256 + v)
                        display.drawPixel(l_px, l_py)

    # Stop motors
    leftMotor.setVelocity(0.0)
    rightMotor.setVelocity(0.0)

    # Generate C-Space
    print("[room_explorer] Inflating obstacles with robot radius to compute C-Space...")
    cspace = binary_dilation(occupancy_map > 0.5, structure=inflation_disk)

    if save_plots:
        # Save cspace.png
        fig, ax = plt.subplots(figsize=(8, 10))
        ax.imshow(
            cspace,
            cmap='RdYlBu',
            origin='upper',
            extent=[X_MIN, X_MAX, Y_MIN, Y_MAX],
            aspect='auto'
        )
        ax.set_title("Configuration Space")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xlim(X_MIN, X_MAX)
        ax.set_ylim(Y_MIN, Y_MAX)
        plt.tight_layout()
        plt.savefig("cspace.png", dpi=150)
        plt.close(fig)

        # Save trajectory_map.png
        fig2, axes = plt.subplots(1, 2, figsize=(14, 8))

        axes[0].set_title("Probabilistic Occupancy Map + Robot Path")
        axes[0].imshow(
            occupancy_map,
            cmap='gray', origin='upper',
            extent=[X_MIN, X_MAX, Y_MIN, Y_MAX],
            aspect='auto', vmin=0, vmax=1
        )
        axes[0].plot(path_x, path_y, 'r-', linewidth=1.5, label='robot path')
        axes[0].scatter(waypoints[0][0], waypoints[0][1], color='lime', s=80, zorder=5, label='start')
        axes[0].set_xlabel("x (m)")
        axes[0].set_ylabel("y (m)")
        axes[0].set_xlim(X_MIN, X_MAX)
        axes[0].set_ylim(Y_MIN, Y_MAX)
        axes[0].legend()

        axes[1].set_title("C-Space (inflated obstacles)")
        axes[1].imshow(
            cspace.astype(float),
            cmap='RdYlBu', origin='upper',
            extent=[X_MIN, X_MAX, Y_MIN, Y_MAX],
            aspect='auto', vmin=0, vmax=1
        )
        axes[1].plot(path_x, path_y, 'r-', linewidth=1.5, label='robot path')
        axes[1].scatter(waypoints[0][0], waypoints[0][1], color='lime', s=80, zorder=5, label='start')
        axes[1].set_xlabel("x (m)")
        axes[1].set_ylabel("y (m)")
        axes[1].set_xlim(X_MIN, X_MAX)
        axes[1].set_ylim(Y_MIN, Y_MAX)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig("trajectory_map.png", dpi=150)
        plt.close(fig2)

        np.save('cspace', cspace)
        print("[room_explorer] Saved cspace.png, trajectory_map.png, and cspace.npy")

    return cspace, occupancy_map


def follow_path(robot, waypoints, reach_dist=0.25):
    """
    Drives the robot through a sequence of waypoints in continuous world coordinates (xw, yw in meters).

    Parameters:
        robot: Supervisor or Robot instance
        waypoints: List of (xw, yw) coordinate tuples in meters
        reach_dist: Distance in meters to consider a waypoint reached
    """
    if not waypoints:
        print("[follow_path] Waypoints list is empty.")
        return

    timestep = int(robot.getBasicTimeStep())

    leftMotor = robot.getDevice("wheel_left_joint")
    rightMotor = robot.getDevice("wheel_right_joint")
    leftMotor.setPosition(float('inf'))
    rightMotor.setPosition(float('inf'))

    gps = robot.getDevice('gps')
    gps.enable(timestep)

    compass = robot.getDevice('compass')
    compass.enable(timestep)

    marker_field = None
    try:
        marker_node = robot.getFromDef("marker")
        if marker_node:
            marker_field = marker_node.getField("translation")
    except Exception:
        marker_field = None

    lidar_x = 0.202
    p1 = 1.5
    p2 = 3.5
    MAX_RHO_CONTRIB = 3.5
    ALPHA_THRESHOLD = 0.20
    ALPHA_REENTER   = 0.35
    ALPHA_DEADBAND  = 0.05

    index = 0
    mode = 'turn'
    print(f"[follow_path] Navigating along planned path ({len(waypoints)} waypoints)...")

    while robot.step(timestep) != -1:
        gps_x, gps_y = gps.getValues()[0], gps.getValues()[1]
        c = compass.getValues()
        theta = np.arctan2(c[0], c[1])

        xw = gps_x - lidar_x * np.cos(theta)
        yw = gps_y - lidar_x * np.sin(theta)

        target_x, target_y = waypoints[index]

        if marker_field:
            marker_field.setSFVec3f([target_x, target_y, 0.05])

        rho   = np.sqrt((xw - target_x)**2 + (yw - target_y)**2)
        alpha = np.arctan2(target_y - yw, target_x - xw) - theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))

        if rho < reach_dist:
            if index < len(waypoints) - 1:
                index += 1
                mode = 'turn'
                print(f"[follow_path] Waypoint {index}/{len(waypoints)-1} reached -> next ({waypoints[index][0]:.2f}, {waypoints[index][1]:.2f})")
            else:
                leftMotor.setVelocity(0.0)
                rightMotor.setVelocity(0.0)
                print("[follow_path] Goal reached successfully!")
                break

        if mode == 'drive' and abs(alpha) > ALPHA_REENTER:
            mode = 'turn'
        elif mode == 'turn' and abs(alpha) < ALPHA_THRESHOLD:
            mode = 'drive'

        if mode == 'turn':
            turn_speed = max(min(p1 * alpha, 2.0), -2.0)
            leftSpeed  = -turn_speed
            rightSpeed =  turn_speed
        else:
            effective_alpha = alpha if abs(alpha) > ALPHA_DEADBAND else 0.0
            rho_contrib     = min(p2 * rho, MAX_RHO_CONTRIB)
            leftSpeed  = -p1 * effective_alpha + rho_contrib
            rightSpeed =  p1 * effective_alpha + rho_contrib

        leftSpeed  = max(min(leftSpeed,  6.28), -6.28)
        rightSpeed = max(min(rightSpeed, 6.28), -6.28)

        leftMotor.setVelocity(leftSpeed)
        rightMotor.setVelocity(rightSpeed)

    leftMotor.setVelocity(0.0)
    rightMotor.setVelocity(0.0)

