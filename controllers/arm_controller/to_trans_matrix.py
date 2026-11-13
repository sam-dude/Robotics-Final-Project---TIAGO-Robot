import numpy as np

def build_transformation_matrix(position, rotation):
    """
    Builds a 4x4 transformation matrix from position [X, Y, Z, W]
    and Axis-Angle rotation [x, y, z, angle_in_radians].
    """
    # 1. Extract position (ignoring homogeneous coordinate W)
    tx, ty, tz = position[0], position[1], position[2]
    
    # 2. Extract rotation axis and angle
    rx, ry, rz, theta = rotation
    
    # Normalize the rotation axis to ensure unit length
    axis_norm = np.linalg.norm([rx, ry, rz])
    if axis_norm > 0:
        rx, ry, rz = rx / axis_norm, ry / axis_norm, rz / axis_norm

    # 3. Axis-Angle math (Rodrigues' formula components)
    c = np.cos(theta)
    s = np.sin(theta)
    C = 1.0 - c

    # 4. Construct the full 4x4 matrix
    T = np.array([
        [rx*rx*C + c,    rx*ry*C - rz*s, rx*rz*C + ry*s, tx],
        [ry*rx*C + rz*s, ry*ry*C + c,    ry*rz*C - rx*s, ty],
        [rz*rx*C - ry*s, rz*ry*C + rx*s, rz*rz*C + c,    tz],
        [0.0,            0.0,            0.0,            1.0]
    ])
    
    return T
