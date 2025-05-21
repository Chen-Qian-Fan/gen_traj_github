import numpy as np
from coords import e2b, b2e
from aero_table import lookup_coeff

__all__ = ["compute_forces", "step_euler"]

# Physical constants defaults
DEFAULT_RHO = 1.225    # air density (kg/m^3)
DEFAULT_A   = 0.01     # foil area (m^2)
DEFAULT_M0  = 0.5      # mass (kg)
DEFAULT_G   = 9.80665  # gravity (m/s^2)


def compute_forces(v_e: np.ndarray,
                   roll: float,
                   pitch: float,
                   heading: float,
                   table: tuple,
                   rho: float = DEFAULT_RHO,
                   area: float = DEFAULT_A,
                   mass: float = DEFAULT_M0,
                   g: float = DEFAULT_G) -> np.ndarray:
    """
    Compute total acceleration in ENU frame given current velocity and attitude.

    v_e: np.array shape (3,) -- velocity in ENU frame
    roll, pitch, heading: Euler angles in radians
    table: single CL/CD table tuple (alpha_arr, CL_arr, CD_arr)
    returns: a_e np.array shape (3,), acceleration in ENU
    """
    # Transform velocity to body frame
    v_b = e2b(v_e, roll, pitch, heading)
    # Compute angle of attack
    alpha = np.arctan2(v_b[2], v_b[0])
    # Lookup lift and drag coefficients
    CL, CD = lookup_coeff(alpha, table)
    # Compute dynamic pressure term
    speed = np.linalg.norm(v_e)
    q = 0.5 * rho * area * speed**2
    # Lift force along body z, drag along -body x
    L = CL * q
    D = CD * q
    # Body-frame acceleration (exclude gravity)
    a_b_aero = np.array([-D, 0.0, L]) / mass
    # Gravity in body frame
    g_e = np.array([0.0, 0.0, -g])
    g_b = e2b(g_e, roll, pitch, heading)
    # Total body-frame acceleration
    a_b = a_b_aero + g_b
    # Convert back to ENU
    a_e = b2e(a_b, roll, pitch, heading)
    return a_e


def step_euler(state: np.ndarray,
               dt: float,
               roll: float,
               pitch: float,
               heading: float,
               table: tuple,
               rho: float = DEFAULT_RHO,
               area: float = DEFAULT_A,
               mass: float = DEFAULT_M0,
               g: float = DEFAULT_G) -> np.ndarray:
    """
    Advance state by one Euler integration step.

    state: np.array shape (6,) => [E,N,U, vE,vN,vU]
    dt: time step (s)
    roll,pitch,heading: current attitude (rad)
    table: CL/CD table tuple
    returns: new_state np.array shape (6,)
    """
    # Unpack
    r_e = state[0:3]
    v_e = state[3:6]
    # Compute acceleration in ENU
    a_e = compute_forces(v_e, roll, pitch, heading, table,
                          rho=rho, area=area, mass=mass, g=g)
    # Euler integrate
    v_new = v_e + a_e * dt
    r_new = r_e + v_e * dt
    return np.hstack((r_new, v_new))
