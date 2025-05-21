import numpy as np


def R_x(phi: float) -> np.ndarray:
    """
    Rotation matrix about body x-axis by angle phi.
    """
    return np.array([
        [1.0,          0.0,           0.0],
        [0.0,  np.cos(phi), -np.sin(phi)],
        [0.0,  np.sin(phi),  np.cos(phi)],
    ])


def R_y(theta: float) -> np.ndarray:
    """
    Rotation matrix about body y-axis by angle theta.
    """
    return np.array([
        [ np.cos(theta), 0.0, np.sin(theta)],
        [            0.0, 1.0,            0.0],
        [-np.sin(theta), 0.0, np.cos(theta)],
    ])


def R_z(psi: float) -> np.ndarray:
    """
    Rotation matrix about body z-axis by angle psi.
    """
    return np.array([
        [ np.cos(psi), -np.sin(psi), 0.0],
        [ np.sin(psi),  np.cos(psi), 0.0],
        [          0.0,           0.0, 1.0],
    ])


def e2b(v_e: np.ndarray, roll: float, pitch: float, heading: float) -> np.ndarray:
    """
    Convert a vector from Earth (ENU) frame to body frame.
    v_e: array_like of shape (3,) in ENU coordinates
    roll, pitch, heading: Euler angles in radians
    """
    # body-to-earth rotation
    R_be = R_z(heading) @ R_y(pitch) @ R_x(roll)
    # invert to get Earth-to-body
    R_eb = R_be.T
    return R_eb.dot(v_e)


def b2e(v_b: np.ndarray, roll: float, pitch: float, heading: float) -> np.ndarray:
    """
    Convert a vector from body frame to Earth (ENU) frame.
    v_b: array_like of shape (3,) in body coordinates
    roll, pitch, heading: Euler angles in radians
    """
    R_be = R_z(heading) @ R_y(pitch) @ R_x(roll)
    return R_be.dot(v_b)
