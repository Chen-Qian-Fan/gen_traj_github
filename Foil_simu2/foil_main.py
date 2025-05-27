#!/usr/bin/env python3
"""
foil_main.py

Main script for foil simulation with 3D position plotting:
- Generate initial conditions for N foils (all with V0 = 25 m/s due north)
- Compute α, γ, L, D
- Plot α, γ, L, D over time
- Integrate full dynamics (including 3D position in ENU)
- Every 0.1 s, produce a 3D scatter of positions and mark all initial points with triangles
- Axes limited to 0–50 meters for East, North, Up
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from init_foil_attitudes import (
    generate_foil_initial_conditions,
    compute_fullburn_attitude,
    compute_alpha_gamma
)
from foil_aero_forces import choose_tables, compute_lift_drag
from foil_dynamics import integrate_rk4

# === Simulation parameters ===
count = 5
t_max = 0.5     # total simulation time [s]
dt    = 0.01    # time step [s]
t_vec = np.arange(0.0, t_max + dt, dt)
nt    = t_vec.size

# === 1. Generate initial conditions and combine base speed with random variation ===
# Define a uniform base speed for all foils (e.g., 25 m/s)
base_speed = 200.0
# Generate random variations
cond = generate_foil_initial_conditions(count=count)
theta_s0      = cond['theta_s0']
psi_s0        = cond['psi_s0']
omega_theta_s = cond['omega_theta_s']
omega_psi_s   = cond['omega_psi_s']
V_random      = cond['V']                # random component from generate_foil_initial_conditions
# Total initial speed is base + random
V0            = base_speed + V_random
# Direction unchanged: due north in ENU
# old: direction = (0.0, 1.0, 0.0)
direction     = (0.0, 1.0, 0.0)

table_idx = choose_tables(count)

# Compute constant flight-path angles
dx, dy, dz = direction
psi0   = np.arctan2(dx, dy)
theta0 = np.arctan2(dz, np.hypot(dx, dy))
theta  = np.full(nt, theta0)
psi    = np.full(nt, psi0)

# === 2. Preallocate trajectories ===
alpha_traj = np.zeros((count, nt))
gamma_traj = np.zeros((count, nt))
L_traj     = np.zeros((count, nt))
D_traj     = np.zeros((count, nt))
xg_traj    = np.zeros((count, nt))
yg_traj    = np.zeros((count, nt))
zg_traj    = np.zeros((count, nt))

# initial position
xg0 = yg0 = zg0 = 0.0

# === 3. Loop over each foil ===
for i in range(count):
    # Attitude
    th_s, ps_s = compute_fullburn_attitude(
        theta_s0[i], psi_s0[i],
        omega_theta_s[i], omega_psi_s[i],
        t_vec
    )
    alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(
        theta, psi, th_s, ps_s
    )
    # Aerodynamics
    V_arr = np.full(nt, V0[i])
    L_traj[i], D_traj[i] = compute_lift_drag(
        V_arr, alpha_traj[i], S=0.02,
        table_idx=[table_idx[i]],
        a_L=1.0, a_D=1.0
    )
    # Dynamics + Position via RK4
    initial_state = np.array([V0[i], theta0, psi0, xg0, yg0, zg0])
    params = (
        0.01, 9.81, 0.02,
        table_idx[i],
        theta_s0[i], psi_s0[i],
        omega_theta_s[i], omega_psi_s[i]
    )
    state = integrate_rk4(initial_state, params, t_vec)
    xg_traj[i] = state[3]
    yg_traj[i] = state[4]
    zg_traj[i] = state[5]

# === 4. Plot α, γ, L, D ===
for data, ylabel, title in [
    (alpha_traj, 'α [rad]', 'Angle of Attack'),
    (gamma_traj, 'γ [rad]', 'Roll Angle'),
    (L_traj,     'L [N]',   'Lift Force'),
    (D_traj,     'D [N]',   'Drag Force')
]:
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, data[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel(ylabel)
    plt.title(f'Foil {title}(t)')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

# === 5. 3D Position plots every 0.1 s with fixed axes 0–50 m ===
interval = 0.1
step = int(interval / dt)
indices = np.arange(0, nt, step)
for idx in indices:
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    t_current = t_vec[idx]
    # scatter foil positions in fixed ENU coords
    ax.scatter(
        xg_traj[:, idx],  # East
        zg_traj[:, idx],  # North
        yg_traj[:, idx],  # Up
        c='blue', marker='o', s=30, label='Foils'
    )
    # compute triangle marker position along North
    triangle_x = 0.0
    triangle_y = base_speed * t_current  # North direction displacement
    triangle_z = 0.0
    ax.scatter(
        triangle_x,
        triangle_y,
        triangle_z,
        c='red', marker='^', s=60,
        label='Trajectory origin marker'
    )
    ax.set_xlabel('East [m]')
    ax.set_ylabel('North [m]')
    ax.set_zlabel('Up [m]')
    ax.set_title(f'Foil Positions at t = {t_current:.1f} s')
    # fixed axes limits 0–50 meters
    ax.set_xlim(-100, 150)
    ax.set_ylim(-100, 150)
    ax.set_zlim(-100, 150)
    ax.legend()
    plt.show()

if __name__ == '__main__':
    main()
