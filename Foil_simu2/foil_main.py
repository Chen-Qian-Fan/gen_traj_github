#!/usr/bin/env python3
"""
foil_main.py

Unified main for foil simulation:
- Generate initial conditions for N foils
- Convert ENU direction to paper coords (East, Up, South)
- Integrate coupled dynamics + attitude + position via foil_dynamics.integrate_rk4
- Post-process aerodynamic angles α, γ and forces L, D
- Convert outputs back to ENU
- Plot: α(t), γ(t), L(t), D(t), Position (East, North, Up), Velocity (East, North, Up)
"""

import numpy as np
import matplotlib.pyplot as plt
from init_foil_attitudes import generate_foil_initial_conditions, compute_alpha_gamma
from foil_aero_forces import compute_lift_drag
from foil_dynamics import integrate_rk4

# === Simulation parameters ===
count   = 5             # number of foils
t_max   = 6.0           # total time [s]
dt      = 0.01         # time step [s]
t_vec   = np.arange(0, t_max + dt, dt)

# Physical constants
m       = 0.00065       # foil mass [kg]
g       = 9.81         # gravity [m/s^2]
S       = 0.002         # foil area [m^2]
table_idx = 0           # use single CL/CD table

def main():
    # ENU definitions
    # initial position and base movement in ENU
    init_pos_enu = np.array([0.0, 0.0, 1000.0])  # East, North, Up
    base_speed = 200.0                             # m/s
    base_dir_enu = np.array([0.0, 1.0, 0.0])      # due north
    # total base velocity vector
    base_speed_vec = base_speed * base_dir_enu

# 1. generate initial conditions
    cond = generate_foil_initial_conditions(count=count)
    base_speed     = 200.0
    V0_rand        = cond['V']
    V0             = base_speed + V0_rand
    theta_s0       = cond['theta_s0']
    psi_s0         = cond['psi_s0']
    omega_th_s     = cond['omega_theta_s']
    omega_ps_s     = cond['omega_psi_s']
    direction_enu  = cond['direction']  # (E, N, U)

    # preallocate trajectories
    V_traj        = np.zeros((count, t_vec.size))
    theta_fp_traj = np.zeros_like(V_traj)
    psi_fp_traj   = np.zeros_like(V_traj)
    theta_s_traj  = np.zeros_like(V_traj)
    psi_s_traj    = np.zeros_like(V_traj)
    xg_traj       = np.zeros_like(V_traj)
    yg_traj       = np.zeros_like(V_traj)
    zg_traj       = np.zeros_like(V_traj)

    alpha_traj    = np.zeros_like(V_traj)
    gamma_traj    = np.zeros_like(V_traj)
    L_traj        = np.zeros_like(V_traj)
    D_traj        = np.zeros_like(V_traj)

    # loop each foil
    for i in range(count):
                # input conversion ENU -> paper coords
        E, N, U    = direction_enu
        dx, dy, dz = E, U, -N
        # initial flight-path angles
        theta_fp0 = np.arctan2(dz, np.hypot(dx, dy))
        psi_fp0   = np.arctan2(dy, dx)
        # initial position offset in paper coords: convert init_pos_enu (E,N,U)
        xg0 = init_pos_enu[0]          # East
        yg0 = init_pos_enu[2]          # Up
        zg0 = -init_pos_enu[1]         # South = -North
        # initial state vector with paper coords position from init_pos_enu
        state0 = np.array([V0[i], theta_fp0, psi_fp0,
                           theta_s0[i], psi_s0[i],
                           xg0, yg0, zg0])  # (East,Up,South)
        params = (m, g, S, table_idx, omega_th_s[i], omega_ps_s[i])
        # integrate
        res = integrate_rk4(state0, params, t_vec)
        V_traj[i], theta_fp_traj[i], psi_fp_traj[i], \
        theta_s_traj[i], psi_s_traj[i], \
        xg_traj[i], yg_traj[i], zg_traj[i] = res

        # post-process α, γ
        alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(
            theta_fp_traj[i], psi_fp_traj[i],
            theta_s_traj[i], psi_s_traj[i]
        )
        # post-process L, D
        L_traj[i], D_traj[i] = compute_lift_drag(
            V_traj[i], alpha_traj[i], S,
            table_idx=[table_idx], a_L=1.0, a_D=1.0
        )

    # output conversion paper coords -> ENU
    east_pos   = xg_traj
    up_pos     = yg_traj
    north_pos  = -zg_traj
    # velocity ENU
    vel_east   = V_traj * np.cos(theta_fp_traj) * np.cos(psi_fp_traj)
    vel_up     = V_traj * np.sin(theta_fp_traj)
    vel_north  = -V_traj * np.cos(theta_fp_traj) * np.sin(psi_fp_traj)

    # 1. α(t)
    plt.figure()
    for i in range(count): plt.plot(t_vec, alpha_traj[i], label=f'Foil{i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('α [rad]'); plt.title('Angle of Attack'); plt.grid(); plt.legend();

    # 2. γ(t)
    plt.figure()
    for i in range(count): plt.plot(t_vec, gamma_traj[i], label=f'Foil{i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('γ [rad]'); plt.title('Roll Angle'); plt.grid(); plt.legend();

    # 3. L & D
    plt.figure()
    for i in range(count): plt.plot(t_vec, L_traj[i], '--', label=f'L{i+1}')
    for i in range(count): plt.plot(t_vec, D_traj[i], '-', label=f'D{i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('Force [N]'); plt.title('Lift (dashed) & Drag'); plt.grid(); plt.legend();

    # 4. Position ENU
    plt.figure()
    for i in range(count): plt.plot(t_vec, east_pos[i], label=f'E{i+1}')
    for i in range(count): plt.plot(t_vec, north_pos[i], '--', label=f'N{i+1}')
    for i in range(count): plt.plot(t_vec, up_pos[i], '-.', label=f'U{i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('Position [m]'); plt.title('Position ENU'); plt.grid(); plt.legend();

    # 5. Velocity ENU
    plt.figure()
    for i in range(count): plt.plot(t_vec, vel_east[i], label=f'Ve{i+1}')
    for i in range(count): plt.plot(t_vec, vel_north[i], '--', label=f'Vn{i+1}')
    for i in range(count): plt.plot(t_vec, vel_up[i], '-.', label=f'Vu{i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('Velocity [m/s]'); plt.title('Velocity ENU'); plt.grid(); plt.legend();

    plt.show()

if __name__ == '__main__':
    main()
