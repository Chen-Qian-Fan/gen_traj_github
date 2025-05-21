import numpy as np
from io_utils import load_aircraft_trajectory, load_launch_params_csv
from attitude import load_attitude_from_df
from aero_table import load_aero_table
from dynamics import step_euler
from coords import b2e

__all__ = ["simulate_all_cases"]


def simulate_case(t_launch: float,
                  dir_body: np.ndarray,
                  v_eject: float,
                  table: tuple,
                  traj_df,
                  dt: float = 0.02):
    """
    Simulate one foil trajectory given a single launch parameter and CL/CD table.

    Returns times (s) and positions (E,N,U) arrays.
    """
    # Attitude interpolators
    interp_roll, interp_pitch, interp_heading = load_attitude_from_df(traj_df)

    # Determine simulation horizon
    times_full = traj_df['Time'].values
    t_max = times_full[-1]
    # Number of steps from launch to end
    n_steps = int(np.floor((t_max - t_launch) / dt))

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
                       dt: float = 0.02):
    """
    Simulate for all combinations of initial angles and two tables.
    alpha0_list: list of deg, default [0,30,50,70,90]
    Returns dict of results: key=(alpha0,table_index), value=(times,positions)
    """
    if alpha0_list is None:
        alpha0_list = [0,30,50,70,90]
    # Load inputs
    traj_df = load_aircraft_trajectory(traj_txt)
    launches = load_launch_params_csv(launch_csv)
    tables = load_aero_table()

    results = {}
    # Expect one launch param
    t_launch, dir_body_base, v_eject = launches[0]

    for ti, table in enumerate(tables):
        for alpha0 in alpha0_list:
            # Build body direction from AoA in x-z plane
            a0 = np.deg2rad(alpha0)
            dir_body = np.array([np.cos(a0), 0.0, np.sin(a0)])
            key = (alpha0, ti)
            results[key] = simulate_case(t_launch, dir_body, v_eject, table, traj_df, dt)
    return results
