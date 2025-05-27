#!/usr/bin/env python3
"""
foil_main.py

Main script for foil simulation with 3D position plotting:
- Generate initial conditions for N foils (base + random speed)
- Compute and store attitude angles θ_s (pitch) and ψ_s (yaw)
- Integrate full dynamics (including 3D position in ENU)
- Plot attitude θ_s and ψ_s over time
- Every 0.1 s, produce a 3D scatter of positions and mark a moving marker
- Axes limited to 0–50 meters for East, North, Up
- Finally, plot 2D time series of East, North, Up positions for each foil
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from init_foil_attitudes import (
    generate_foil_initial_conditions,
    compute_fullburn_attitude
)
from foil_dynamics import integrate_rk4
from foil_aero_forces import choose_tables

# === Simulation parameters ===
count = 10
t_max = 6    # total simulation time [s]
dt    = 0.01   # time step [s]
t_vec = np.arange(0.0, t_max + dt, dt)
nt    = t_vec.size

# Base speed for all foils
base_speed = 200.0  # m/s

# === 1. Generate initial conditions and combine speed components ===
cond = generate_foil_initial_conditions(count=count)
theta_s0      = cond['theta_s0']
psi_s0        = cond['psi_s0']
omega_theta_s = cond['omega_theta_s']
omega_psi_s   = cond['omega_psi_s']
V_random      = cond['V']            # random speed component
V0            = base_speed + V_random  # total initial speed per foil
table_idx     = choose_tables(count)

direction = (0.0, 1.0, 0.0)  # due north in ENU
# Compute constant flight-path angles from direction
dx, dy, dz = direction
psi0   = np.arctan2(dx, dy)
theta0 = np.arctan2(dz, np.hypot(dx, dy))

# === 2. Preallocate trajectories ===
# Attitude trajectories
theta_s_traj = np.zeros((count, nt))  # pitch
psi_s_traj   = np.zeros((count, nt))  # yaw
# Position trajectories
xg_traj = np.zeros((count, nt))
yg_traj = np.zeros((count, nt))
zg_traj = np.zeros((count, nt))

# initial state position
xg0 = 0.0    # East initial position [m]
yg0 = 0.0    # North initial position [m]
zg0 = 1000.0 # Up initial position [m] (1 km altitude)

# === 3. Loop over each foil ===
for i in range(count):
    # Attitude evolution
    th_s, ps_s = compute_fullburn_attitude(
        theta_s0[i], psi_s0[i],
        omega_theta_s[i], omega_psi_s[i],
        t_vec
    )
    theta_s_traj[i] = th_s
    psi_s_traj[i]   = ps_s

    # Integrate full dynamics (V, θ, ψ, xg, yg, zg)
    initial_state = np.array([V0[i], theta0, psi0, xg0, yg0, zg0])
    params = (
        0.01, 9.81, 0.02,        # m, g, S
        table_idx[i],             # coefficient table index
        theta_s0[i], psi_s0[i],   # initial attitudes
        omega_theta_s[i], omega_psi_s[i]  # rotation rates
    )
    state = integrate_rk4(initial_state, params, t_vec)
    xg_traj[i] = state[3]
    yg_traj[i] = state[4]
    zg_traj[i] = state[5]

# === 4. Plot attitude θ_s and ψ_s ===
plt.figure()
for i in range(count):
    plt.plot(t_vec, theta_s_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Pitch θ_s [rad]')
plt.title('Pitch Attitude θ_s(t)')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

plt.figure()
for i in range(count):
    plt.plot(t_vec, psi_s_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Yaw ψ_s [rad]')
plt.title('Yaw Attitude ψ_s(t)')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# === 5. 3D Position plots every 0.5 s with fixed axes -100–300 m ===
interval = 0.5  # plot every 0.5 seconds
step = int(interval / dt)
indices = np.arange(0, nt, step)
for idx in indices:
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    t_current = t_vec[idx]
    # scatter foil positions
    ax.scatter(
        xg_traj[:, idx],  # East
        yg_traj[:, idx],  # North
        zg_traj[:, idx],  # Up
        c='blue', marker='o', s=30, label='Foils'
    )
    # moving reference marker along North at base speed
    tri_x = 0.0
    tri_y = base_speed * t_current
    tri_z = 1000.0  # reference at initial altitude
    ax.scatter(tri_x, tri_y, tri_z, c='red', marker='^', s=60, label='Reference')
    ax.set_xlabel('East [m]')
    ax.set_ylabel('North [m]')
    ax.set_zlabel('Up [m]')
    ax.set_title(f'Foil Positions at t = {t_current:.1f} s')
    # fixed axes limits -100–300 meters
    ax.set_xlim(-100, 300)
    ax.set_ylim(-100, 300)
    ax.set_zlim(800, 1300)
    ax.legend()
    plt.show()

# === 6. Plot position components over time ===
# East (xg)
plt.figure()
for i in range(count):
    plt.plot(t_vec, xg_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('East Position [m]')
plt.title('East Position vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# North (yg)
plt.figure()
for i in range(count):
    plt.plot(t_vec, yg_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('North Position [m]')
plt.title('North Position vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# Up (zg)
plt.figure()
for i in range(count):
    plt.plot(t_vec, zg_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Up Position [m]')
plt.title('Up Position vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

if __name__ == '__main__':
    main()
