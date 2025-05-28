#!/usr/bin/env python3
"""
foil_dynamics.py

Coupled integration of foil flight dynamics and attitude:
State vector X = [V, θ_fp, ψ_fp, θ_s, ψ_s, x_g, y_g, z_g]
# x_g: East component, y_g: Up component, z_g: South component

Equations:
  m dV/dt = -D - m g sin(θ_fp)
  m V dθ_fp/dt = L cos(γ) - m g cos(θ_fp)
  m V cos(θ_fp) dψ_fp/dt = -L sin(γ)
  dθ_s/dt = ω_θ_s
  dψ_s/dt = ω_ψ_s
  dx_g/dt = V cos(θ_fp) cos(ψ_fp)
  dy_g/dt = V cos(θ_fp) sin(ψ_fp)
  dz_g/dt = V sin(θ_fp)

Uses RK4 for integration.
"""

import numpy as np
from init_foil_attitudes import compute_alpha_gamma
from foil_aero_forces import compute_lift_drag

# Physical constants
m = 0.00065   # foil mass [kg]
g = 9.81   # gravitational acceleration [m/s^2]
S = 0.002  # projected foil area [m^2]


def derivatives(state, t, params):
    """
    Compute time derivatives of the 8-dimensional state.

    state: [V, θ_fp, ψ_fp, θ_s, ψ_s, x_g, y_g, z_g]
    params: (m, g, S, table_idx, ω_θ_s, ω_ψ_s)
    returns dstate (8,)
    """
    V, theta_fp, psi_fp, theta_s, psi_s, xg, yg, zg = state
    m_, g_, S_, table_idx, omega_theta_s, omega_psi_s = params

    # Attitude intrinsic rotation
    dtheta_s_dt = omega_theta_s
    dpsi_s_dt   = omega_psi_s

    # Aerodynamic angles of attack and roll angle
    alpha, gamma = compute_alpha_gamma(theta_fp, psi_fp, theta_s, psi_s)

    # Aerodynamic forces
    L_arr, D_arr = compute_lift_drag(
        np.atleast_2d(V),       # shape (1,)
        np.atleast_2d(alpha),   # shape (1,)
        S_,                     # area
        [table_idx],            # table index
        a_L=1.0, a_D=1.0,
        rho=1.205
    )
    L = float(L_arr)
    D = float(D_arr)

    # Flight dynamics
    dV_dt = (-D - m_ * g_ * np.sin(theta_fp)) / m_
    dtheta_fp_dt = (L * np.cos(gamma) - m_ * g_ * np.cos(theta_fp)) / (m_ * V)
    dpsi_fp_dt   = (-L * np.sin(gamma)) / (m_ * V * np.cos(theta_fp))

    # 论文原始公式 (14) 映射到 (East, Up, South):
# dx_g/dt = V cos(θ_fp) cos(ψ_fp)
# dy_g/dt = V sin(θ_fp)
# dz_g/dt = -V cos(θ_fp) sin(ψ_fp)
    dxg_dt = V * np.cos(theta_fp) * np.cos(psi_fp)    # x_g: East
    dyg_dt = V * np.sin(theta_fp)                    # y_g: Up
    dzg_dt = -V * np.cos(theta_fp) * np.sin(psi_fp)  # z_g: South (negative North)

    return np.array([
        dV_dt,
        dtheta_fp_dt,
        dpsi_fp_dt,
        dtheta_s_dt,
        dpsi_s_dt,
        dxg_dt,
        dyg_dt,
        dzg_dt
    ])


def integrate_rk4(initial_state, params, t_vec):
    """
    RK4 integration of an 8-D state over time t_vec.

    initial_state: shape (8,)
    params: as for derivatives
    t_vec: 1D array of time points
    returns state trajectory shape (8, len(t_vec))
    """
    n = len(t_vec)
    state = np.zeros((8, n))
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
    import matplotlib.pyplot as plt
    from init_foil_attitudes import generate_foil_initial_conditions

    # Example for one foil
    cond = generate_foil_initial_conditions(count=1)
    V0            = cond['V'][0]
    theta_s0      = cond['theta_s0'][0]
    psi_s0        = cond['psi_s0'][0]
    omega_theta_s = cond['omega_theta_s'][0]
    omega_psi_s   = cond['omega_psi_s'][0]
    direction     = cond['direction']

    # Compute initial flight-path angles
    dx, dy, dz = direction
    psi_fp0   = np.arctan2(dy, dx)                # heading: east=0, north=π/2
    theta_fp0 = np.arctan2(dz, np.hypot(dx, dy))  # elevation

    # Initial state: V, θ_fp, ψ_fp, θ_s, ψ_s, xg, yg, zg
    initial_state = np.array([
        V0,
        theta_fp0,
        psi_fp0,
        theta_s0,
        psi_s0,
        0.0, 0.0, 0.0
    ])

    # Table index and params
    table_idx = 0
    params = (
        m, g, S,
        table_idx,
        omega_theta_s,
        omega_psi_s
    )

    # Time vector
    t_vec = np.linspace(0.0, 0.5, 101)

    # Integrate dynamics
    res = integrate_rk4(initial_state, params, t_vec)
    # Unpack trajectories
    V_traj, theta_fp_traj, psi_fp_traj, \
    theta_s_traj, psi_s_traj, \
    xg_traj, yg_traj, zg_traj = res

    # Compute angle of attack α over time
    alpha_traj, _ = compute_alpha_gamma(
        theta_fp_traj, psi_fp_traj,
        theta_s_traj, psi_s_traj
    )

        # Plot α(t)
    plt.figure()
    plt.plot(t_vec, alpha_traj, label='α (angle of attack)')
    plt.xlabel('Time [s]')
    plt.ylabel('Angle of Attack α [rad]')
    plt.title('Angle of Attack vs Time')
    plt.grid(True)
    plt.legend()

    # Plot Position in XYZ coordinate system
    plt.figure()
    plt.plot(t_vec, xg_traj, label='X (East)')
    plt.plot(t_vec, yg_traj, label='Y (Up)')
    plt.plot(t_vec, zg_traj, label='Z (South)')
    plt.xlabel('Time [s]')
    plt.ylabel('Position [m]')
    plt.title('Position in XYZ Coordinate System')
    plt.legend()
    plt.grid(True)

    # Plot Velocity components in XYZ
    vel_x = V_traj * np.cos(theta_fp_traj) * np.cos(psi_fp_traj)
    vel_y = V_traj * np.sin(theta_fp_traj)
    vel_z = -V_traj * np.cos(theta_fp_traj) * np.sin(psi_fp_traj)
    plt.figure()
    plt.plot(t_vec, vel_x, label='Vx (East)')
    plt.plot(t_vec, vel_y, label='Vy (Up)')
    plt.plot(t_vec, vel_z, label='Vz (South)')
    plt.xlabel('Time [s]')
    plt.ylabel('Velocity [m/s]')
    plt.title('Velocity Components in XYZ')
    plt.legend()
    plt.grid(True)

    plt.show()
