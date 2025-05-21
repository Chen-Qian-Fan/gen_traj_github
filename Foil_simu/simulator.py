import numpy as np
from io_utils import load_aircraft_trajectory, load_launch_params_csv
from attitude import load_attitude_from_df
from aero_table import load_aero_table
from dynamics import step_euler
from coords import b2e, R_y

__all__ = ["simulate_all_cases"]


def simulate_case(t_launch: float,
                  dir_body: np.ndarray,
                  v_eject: float,
                  table: tuple,
                  traj_df,
                  dt: float = 0.02,
                  duration: float = 3.0):
    """
    Simulate one foil trajectory given a single launch parameter and CL/CD table.

    Returns times (s) and positions (E,N,U) arrays.
    """
    # Attitude interpolators
    interp_roll, interp_pitch, interp_heading = load_attitude_from_df(traj_df)

    # Fixed simulation horizon: 3 seconds after launch
    n_steps = int(np.floor(duration / dt))
    # Initial aircraft state at launch
    arr = traj_df
    # Interpolate position and velocity
    E0 = np.interp(t_launch, arr['Time'], arr['East'])
    N0 = np.interp(t_launch, arr['Time'], arr['North'])
    U0 = np.interp(t_launch, arr['Time'], arr['Up'])
    vE = np.interp(t_launch, arr['Time'], arr['VE'])
    vN = np.interp(t_launch, arr['Time'], arr['VN'])
    vU = np.interp(t_launch, arr['Time'], arr['VU'])
    # Initial body relative velocity
    v_body0 = dir_body * v_eject
    # Initial absolute velocity in ENU
    roll0, pitch0, yaw0 = interp_roll(t_launch), interp_pitch(t_launch), interp_heading(t_launch)
    v_rel0 = b2e(v_body0, roll0, pitch0, yaw0)
    v0 = np.array([vE, vN, vU]) + v_rel0
    # Initial state vector
    state = np.hstack(([E0, N0, U0], v0))

    # Record
    times = []
    positions = []
    for i in range(n_steps+1):
        t_cur = t_launch + i*dt
        # Save
        times.append(t_cur)
        positions.append(state[0:3].copy())
        # Attitude at current time
        roll = interp_roll(t_cur)
        pitch = interp_pitch(t_cur)
        heading = interp_heading(t_cur)
        # Step
        state = step_euler(state, dt, roll, pitch, heading, table)

    return np.array(times), np.array(positions)


def simulate_all_cases(launch_csv: str,
                       traj_txt: str,
                       alpha0_list=None,
                       dt: float = 0.02,
                       duration: float = 3.0):
    """
    Simulate trajectories for multiple launch events, AoA values, and CL/CD tables.

    Parameters:
      launch_csv   – Path to CSV of launch parameters with columns
                     [t_launch, dirR, dirH, dirU, v_eject].
      traj_txt     – Path to aircraft trajectory TXT file.
      alpha0_list  – List of initial AoA values in degrees
                     (default: [0, 30, 50, 70, 90]).
      dt           – Time step for simulation in seconds (default: 0.02).
      duration     – Duration after each launch to simulate in seconds (default: 3.0).

    Returns:
      A dict mapping (launch_index, alpha0, table_index) →
      (times: np.ndarray, positions: np.ndarray of shape (N_steps+1, 3)).
    """
    # Load inputs
    traj_df  = load_aircraft_trajectory(traj_txt)
    launches = load_launch_params_csv(launch_csv)
    tables   = load_aero_table()

    # Default AoA list if none provided
    if alpha0_list is None:
        alpha0_list = [0, 30, 50, 70, 90]

    results = {}
    # Enumerate each launch event
    for li, (t_launch, dir_body_base, v_eject) in enumerate(launches):
        # Enumerate each CL/CD table
        for ti, table in enumerate(tables):
            # Enumerate each initial AoA
            for alpha0 in alpha0_list:
                # Build body-frame direction vector from AoA in x–z plane
                a0 = np.deg2rad(alpha0)  # α0 转成弧度
                dir_body = R_y(a0).dot(dir_body_base)  # 仍在机体坐标系
                dir_body /= np.linalg.norm(dir_body)  # 归一化

                # Key identifies (which launch, which AoA, which table)
                key = (li, alpha0, ti)

                # Run the single-case simulation
                times, positions = simulate_case(
                    t_launch=t_launch,
                    dir_body=dir_body,
                    v_eject=v_eject,
                    table=table,
                    traj_df=traj_df,
                    dt=dt,
                    duration=duration
                )
                results[key] = (times, positions)

    return results
