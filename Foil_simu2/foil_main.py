#!/usr/bin/env python3
"""
foil_main.py

Main script for foil simulation:
- Generate initial conditions for N foils (base + random speed)
- Compute and store attitude θ_s (pitch), ψ_s (yaw)
- Compute α (angle of attack), γ (roll angle)
- Compute lift L and drag D
- Integrate full dynamics (V, θ, ψ, x_g, y_g, z_g)
- Plot α, γ, L, D over time
"""

import numpy as np
import matplotlib.pyplot as plt

from init_foil_attitudes import (
    generate_foil_initial_conditions,
    compute_fullburn_attitude,
    compute_alpha_gamma
)
from foil_aero_forces import choose_tables, compute_lift_drag
from foil_dynamics import integrate_rk4

# === Simulation parameters ===
count = 5
t_max = 0.5    # total simulation time [s]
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
# Correct definition: psi0 = arctan2(dy, dx), theta0 = arctan2(dz, sqrt(dx^2 + dy^2))
dx, dy, dz = direction
psi0   = np.arctan2(dy, dx)                     # heading: 0 = east, +pi/2 = north
theta0 = np.arctan2(dz, np.hypot(dx, dy))        # flight-path elevation angle

# === 2. Preallocate trajectories ===
theta_s_traj = np.zeros((count, nt))  # pitch
psi_s_traj   = np.zeros((count, nt))  # yaw
alpha_traj   = np.zeros((count, nt))  # angle of attack
gamma_traj   = np.zeros((count, nt))  # roll angle
L_traj       = np.zeros((count, nt))  # lift force
D_traj       = np.zeros((count, nt))  # drag force
V_traj       = np.zeros((count, nt))  # speed trajectory
xg_traj      = np.zeros((count, nt))  # East position
yg_traj      = np.zeros((count, nt))  # North position
zg_traj      = np.zeros((count, nt))  # Up position
# Flight-path angles from dynamics
theta_fp_traj = np.zeros((count, nt))  # flight-path angle θ(t)
psi_fp_traj   = np.zeros((count, nt))  # heading angle ψ(t)

# initial state for integration (positions included)
xg0 = 0.0; yg0 = 0.0; zg0 = 1000.0  # starting at 1 km altitude

# === 3. Loop over each foil ===
for i in range(count):
    # 3.1 Attitude evolution
    th_s, ps_s = compute_fullburn_attitude(
        theta_s0[i], psi_s0[i],
        omega_theta_s[i], omega_psi_s[i],
        t_vec
    )
    theta_s_traj[i] = th_s
    psi_s_traj[i]   = ps_s

    # 3.2 Compute alpha and gamma
    alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(
        theta0, psi0,
        th_s, ps_s
    )

    # 3.3 Compute lift and drag
    V_arr = np.full(nt, V0[i])
    L_traj[i], D_traj[i] = compute_lift_drag(
        V_arr, alpha_traj[i], S=0.02,
        table_idx=[table_idx[i]], a_L=1.0, a_D=1.0
    )

    # 3.4 Integrate full dynamics and extract trajectories
    initial_state = np.array([V0[i], theta0, psi0, xg0, yg0, zg0])
    params = (
        0.01, 9.81, 0.02,        # m, g, S
        table_idx[i],             # table index
        theta_s0[i], psi_s0[i],   # initial attitudes
        omega_theta_s[i], omega_psi_s[i]  # rotation rates
    )
    state = integrate_rk4(initial_state, params, t_vec)
    V_traj[i]      = state[0]   # speed over time
    theta_fp_traj[i] = state[1] # flight-path angle
    psi_fp_traj[i]   = state[2] # heading angle
    xg_traj[i]     = state[3]   # East position
    yg_traj[i]     = state[4]   # North position
    zg_traj[i]     = state[5]   # Up position

# === 4. Plot results: α, γ, L, D ===: α, γ, L, D ===
plot_specs = [
    (alpha_traj, 'α [rad]',    'Angle of Attack α(t)'),
    (gamma_traj, 'γ [rad]',    'Roll Angle γ(t)'),
    (L_traj,     'L [N]',      'Lift Force L(t)'),
    (D_traj,     'D [N]',      'Drag Force D(t)')
]
for data, ylabel, title in plot_specs:
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, data[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

# === 5. Plot speed and velocity components vs time ===
# Compute components based on constant flight-path angles
vel_east  = np.zeros_like(V_traj)
vel_north = np.zeros_like(V_traj)
vel_up    = np.zeros_like(V_traj)
for i in range(count):
    vel_east[i] = V_traj[i] * np.cos(theta_fp_traj[i]) * np.cos(psi_fp_traj[i])
    vel_north[i] = V_traj[i] * np.cos(theta_fp_traj[i]) * np.sin(psi_fp_traj[i])
    vel_up[i] = V_traj[i] * np.sin(theta_fp_traj[i])

# Plot East component
plt.figure()
for i in range(count):
    plt.plot(t_vec, vel_east[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Velocity East [m/s]')
plt.title('Velocity East Component vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)

# Plot North component
plt.figure()
for i in range(count):
    plt.plot(t_vec, vel_north[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Velocity North [m/s]')
plt.title('Velocity North Component vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)

# Plot Up component
plt.figure()
for i in range(count):
    plt.plot(t_vec, vel_up[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Velocity Up [m/s]')
plt.title('Velocity Up Component vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# === 6. Plot position components over time ===
plt.figure()
for i in range(count):
    plt.plot(t_vec, V_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Speed V [m/s]')
plt.title('Speed V(t)')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# === 6. Plot attitude trajectories: pitch (θ_s), yaw (ψ_s), roll (γ) ===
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

plt.figure()
for i in range(count):
    plt.plot(t_vec, gamma_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('Roll Angle γ [rad]')
plt.title('Roll Angle γ(t)')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)
plt.show()

# === 6. Plot position components over time ===
# East position
plt.figure()
for i in range(count):
    plt.plot(t_vec, xg_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('East Position [m]')
plt.title('East Position vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)

# North position
plt.figure()
for i in range(count):
    plt.plot(t_vec, yg_traj[i], label=f'Foil {i+1}')
plt.xlabel('Time [s]')
plt.ylabel('North Position [m]')
plt.title('North Position vs Time')
plt.legend(loc='upper right', ncol=2, fontsize='small')
plt.grid(True)

# Up position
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
