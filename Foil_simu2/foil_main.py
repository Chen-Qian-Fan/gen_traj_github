#!/usr/bin/env python3
"""
foil_main.py

Main script for foil simulation with 3D position plotting:
- Generate initial conditions for N foils (all with V0 = 25 m/s due north)
- Compute α, γ, L, D
- Plot α, γ, L, D over time
- Integrate full dynamics (including 3D position in ENU)
- Every 0.1 s, produce a 3D scatter of positions and mark all initial points with triangles
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from init_foil_attitudes import (
    generate_foil_initial_conditions,
    compute_fullburn_attitude,
    compute_alpha_gamma
)
from foil_aero_forces import choose_tables, compute_lift_drag
from foil_dynamics import integrate_rk4

def main():
    # === Simulation parameters ===
    count = 10
    t_max = 0.5     # total simulation time [s]
    dt    = 0.01    # time step [s]
    t_vec = np.arange(0.0, t_max + dt, dt)
    nt    = t_vec.size

    # === 1. Generate initial conditions, override all V0 = 25 m/s due north ===
    cond = generate_foil_initial_conditions(count=count)
    theta_s0      = cond['theta_s0']
    psi_s0        = cond['psi_s0']
    omega_theta_s = cond['omega_theta_s']
    omega_psi_s   = cond['omega_psi_s']
    V0            = np.full(count, 25.0)        # override speeds
    direction     = (0.0, 1.0, 0.0)             # due north in ENU

    # randomly assign interpolation tables
    table_idx = choose_tables(count)

    # compute constant flight-path angles from direction
    dx, dy, dz = direction
    psi0   = np.arctan2(dx, dy)
    theta0 = np.arctan2(dz, np.hypot(dx, dy))
    theta = np.full(nt, theta0)
    psi   = np.full(nt, psi0)

    # === 2. Preallocate trajectories ===
    alpha_traj = np.zeros((count, nt))
    gamma_traj = np.zeros((count, nt))
    L_traj     = np.zeros((count, nt))
    D_traj     = np.zeros((count, nt))
    xg_traj    = np.zeros((count, nt))
    yg_traj    = np.zeros((count, nt))
    zg_traj    = np.zeros((count, nt))

    # initial positions are all zero
    xg0 = yg0 = zg0 = 0.0

    # === 3. Loop over each foil ===
    for i in range(count):
        # 3.1 compute attitude evolution
        th_s, ps_s = compute_fullburn_attitude(
            theta_s0[i], psi_s0[i],
            omega_theta_s[i], omega_psi_s[i],
            t_vec
        )

        # 3.2 compute alpha and gamma
        alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(
            theta, psi, th_s, ps_s
        )

        # 3.3 compute lift and drag
        V_arr = np.full(nt, V0[i])
        L_traj[i], D_traj[i] = compute_lift_drag(
            V_arr,
            alpha_traj[i],
            S=0.02,
            table_idx=[table_idx[i]],
            a_L=1.0,
            a_D=1.0
        )

        # 3.4 integrate full dynamics (V, θ, ψ, xg, yg, zg)
        initial_state = np.array([V0[i], theta0, psi0, xg0, yg0, zg0])
        params = (
            0.01,    # m [kg]
            9.81,    # g [m/s^2]
            0.02,    # S [m^2]
            table_idx[i],
            theta_s0[i], psi_s0[i],
            omega_theta_s[i], omega_psi_s[i]
        )
        state = integrate_rk4(initial_state, params, t_vec)
        xg_traj[i] = state[3]
        yg_traj[i] = state[4]
        zg_traj[i] = state[5]

    # === 4. Plot α (angle of attack) ===
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, alpha_traj[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Angle of Attack α [rad]')
    plt.title('Foil α(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

    # === 5. Plot γ (roll angle) ===
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, gamma_traj[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Roll Angle γ [rad]')
    plt.title('Foil γ(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

    # === 6. Plot Lift L ===
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, L_traj[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Lift L [N]')
    plt.title('Foil L(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

    # === 7. Plot Drag D ===
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, D_traj[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Drag D [N]')
    plt.title('Foil D(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

    # === 8. 3D Position plots every 0.1 s ===
    interval = 0.1
    step = int(interval / dt)
    times = t_vec[::step]
    for idx, t in zip(range(0, nt, step), times):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        # plot positions
        ax.scatter(
            xg_traj[:, idx],
            zg_traj[:, idx],
            yg_traj[:, idx],
            c='blue',
            marker='o',
            s=30,
            label='Foil positions'
        )
        # mark initial positions with triangle
        ax.scatter(
            np.zeros(count),
            np.zeros(count),
            np.zeros(count),
            c='red',
            marker='^',
            s=60,
            label='Start'
        )
        ax.set_xlabel('East [m]')
        ax.set_ylabel('North [m]')
        ax.set_zlabel('Up [m]')
        ax.set_title(f'Foil Positions at t = {t:.1f} s (ENU)')
        ax.legend()
        plt.show()

if __name__ == "__main__":
    main()
