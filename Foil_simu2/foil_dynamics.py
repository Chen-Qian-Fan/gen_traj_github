#!/usr/bin/env python3
"""
foil_dynamics.py

Integrate flight dynamics V, θ (flight-path angle), ψ (heading angle),
and position x_g, y_g, z_g over time using the reference formulas:

  m dV/dt = -D - m g sinθ
  m V dθ/dt = L cosγ - m g cosθ
  m V cosθ dψ/dt = -L sinγ

  dx_g/dt = V cosθ cosψ
  dy_g/dt = V sinθ
  dz_g/dt = -V cosθ sinψ

This script uses RK4 integration and leverages existing modules:
- init_foil_attitudes.py for attitude (θ_s, ψ_s)
- foil_aero_forces.py    for aerodynamic forces (L, D)

Constants defined below: m, g, S.

Runs a single-foil example and plots V(t), θ(t), ψ(t), and x_g/y_g/z_g trajectories.
"""

import numpy as np
import matplotlib.pyplot as plt
from init_foil_attitudes import generate_foil_initial_conditions, compute_fullburn_attitude, compute_alpha_gamma
from foil_aero_forces import compute_lift_drag, choose_tables

# ---- Constants ----
m = 0.01    # foil mass [kg]
g = 9.81    # gravitational acceleration [m/s^2]
S = 0.02    # projected foil area [m^2]


def derivatives(state, t, params):
    """
    Compute time derivatives [dV, dθ, dψ, dx_g, dy_g, dz_g] at time t.

    state : array_like, shape (6,)  => [V, θ, ψ, x_g, y_g, z_g]
    params: tuple of length 8:
        (m, g, S, table_idx,
         θ_s0, ψ_s0, ω_θ_s, ω_ψ_s)

    Returns
    -------
    dstate : ndarray, shape (6,)
    """
    V, theta, psi, xg, yg, zg = state
    m_, g_, S_, idx, theta_s0, psi_s0, omega_theta_s, omega_psi_s = params

    # Attitude angles at time t
    theta_s, psi_s = compute_fullburn_attitude(
        theta_s0, psi_s0, omega_theta_s, omega_psi_s, t
    )

    # Compute alpha and gamma
    alpha, gamma = compute_alpha_gamma(theta, psi, theta_s, psi_s)

    # Compute lift L and drag D
    # compute_lift_drag expects array inputs; wrap V and alpha as 2D
    L_arr, D_arr = compute_lift_drag(
        np.atleast_2d(V),     # shape (1,)
        np.atleast_2d(alpha), # shape (1,)
        S_,                   # area
        [idx],                # single-element list
        a_L=1.0, a_D=1.0,
        rho=1.205
    )
    L = float(L_arr)
    D = float(D_arr)

    # Equations (9)
    dV_dt     = (-D - m_ * g_ * np.sin(theta)) / m_
    dtheta_dt = (L * np.cos(gamma) - m_ * g_ * np.cos(theta)) / (m_ * V)
    dpsi_dt   = (-L * np.sin(gamma)) / (m_ * V * np.cos(theta))

    # 修正后的 ENU 映射
    # dx_g/dt = V · cosθ · cosψ       （East）
    # dy_g/dt = V · cosθ · sinψ       （North）
    # dz_g/dt = V · sinθ             （Up）
    dxg_dt = V * np.cos(theta) * np.cos(psi)
    dyg_dt = V * np.cos(theta) * np.sin(psi)
    dzg_dt = V * np.sin(theta)

    return np.array([dV_dt, dtheta_dt, dpsi_dt, dxg_dt, dyg_dt, dzg_dt])


def integrate_rk4(initial_state, params, t_vec):
    """
    Integrate state = [V, θ, ψ, x_g, y_g, z_g] over time using RK4.

    initial_state : array_like, shape (6,)
    params        : tuple as in derivatives()
    t_vec         : 1D array of time points

    Returns ndarray of shape (6, len(t_vec)).
    """
    n = len(t_vec)
    state = np.zeros((6, n))
    state[:, 0] = initial_state

    for i in range(n - 1):
        t = t_vec[i]
        dt = t_vec[i+1] - t
        y = state[:, i]
        k1 = derivatives(y, t, params)
        k2 = derivatives(y + 0.5*dt*k1, t + 0.5*dt, params)
        k3 = derivatives(y + 0.5*dt*k2, t + 0.5*dt, params)
        k4 = derivatives(y + dt*k3,       t + dt,      params)
        state[:, i+1] = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    return state


if __name__ == "__main__":
    # Generate one foil's initial conditions
    cond = generate_foil_initial_conditions(count=1)
    V0            = cond['V'][0]
    theta_s0      = cond['theta_s0'][0]
    psi_s0        = cond['psi_s0'][0]
    omega_theta_s = cond['omega_theta_s'][0]
    omega_psi_s   = cond['omega_psi_s'][0]
    direction     = cond['direction']

    # Initial flight-path and heading angles from direction
    dx, dy, dz = direction
    psi0   = np.arctan2(dx, dy)
    theta0 = np.arctan2(dz, np.hypot(dx, dy))

    # Initial position
    xg0, yg0, zg0 = 0.0, 0.0, 0.0

    # Randomly select coefficient table
    table_idx = choose_tables(1)[0]

    # Pack parameters
    params = (
        m, g, S,
        table_idx,
        theta_s0, psi_s0,
        omega_theta_s, omega_psi_s
    )

    # Initial state vector
    initial_state = np.array([V0, theta0, psi0, xg0, yg0, zg0])

    # Time vector
    t_vec = np.linspace(0.0, 0.5, 101)

    # Integrate dynamics
    result = integrate_rk4(initial_state, params, t_vec)
    V_traj, theta_traj, psi_traj, xg_traj, yg_traj, zg_traj = result

    # Plot results
    plt.figure()
    plt.plot(t_vec, V_traj)
    plt.xlabel('Time [s]'); plt.ylabel('Speed V [m/s]')
    plt.title('Foil Speed vs Time'); plt.grid(True)

    plt.figure()
    plt.plot(t_vec, theta_traj)
    plt.xlabel('Time [s]'); plt.ylabel('Flight-path angle θ [rad]')
    plt.title('θ vs Time'); plt.grid(True)

    plt.figure()
    plt.plot(t_vec, psi_traj)
    plt.xlabel('Time [s]'); plt.ylabel('Heading ψ [rad]')
    plt.title('ψ vs Time'); plt.grid(True)

    plt.figure()
    plt.plot(t_vec, xg_traj, label='x_g')
    plt.plot(t_vec, yg_traj, label='y_g')
    plt.plot(t_vec, zg_traj, label='z_g')
    plt.xlabel('Time [s]'); plt.ylabel('Position [m]')
    plt.title('Position vs Time'); plt.legend(); plt.grid(True)

    plt.show()
