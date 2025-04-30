import numpy as np
from aircraft_attitude_calc import compute_attitude_from_controls
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

def generate_control_inputs(steps, dt):
    """
    Generate control inputs with smooth transitions:
    1. Straight flight
    2. Smooth transition to 3G steady left turn
    3. 3G steady left turn
    4. Smooth transition to 3G pull-up climb
    5. 3G pull-up climb
    """
    phase1 = 500
    trans1 = 50
    phase2 = 500
    trans2 = 50
    phase3 = 500
    total = phase1 + trans1 + phase2 + trans2 + phase3

    gamma_s = np.zeros(total)
    ny = np.ones(total)
    nx = np.zeros(total)

    gamma_s[phase1:phase1+trans1] = np.linspace(0.0, -np.arccos(1.0/3.0), trans1)
    ny[phase1:phase1+trans1] = np.linspace(1.0, 3.0, trans1)

    gamma_s[phase1+trans1:phase1+trans1+phase2] = -np.arccos(1.0/3.0)
    ny[phase1+trans1:phase1+trans1+phase2] = 3.0

    gamma_s[phase1+trans1+phase2:phase1+trans1+phase2+trans2] = np.linspace(-np.arccos(1.0/3.0), 0.0, trans2)
    ny[phase1+trans1+phase2:phase1+trans1+phase2+trans2] = 3.0

    ny[-phase3:] = 3.0

    control_inputs = np.vstack((gamma_s, ny, nx)).T
    np.savetxt("control_inputs.txt", control_inputs, header="gamma_s(rad) ny(nx) nx", fmt="%.6f")
    return control_inputs

def simulate_flight(control_inputs, dt, v0=150.0, theta0=0.0, psi_s0=0.0, z0=1000.0):
    g = 9.81
    steps = len(control_inputs)
    gamma_s = control_inputs[:, 0]
    ny = control_inputs[:, 1]
    nx = control_inputs[:, 2]

    v = np.zeros(steps)
    theta = np.zeros(steps)
    psi_s = np.zeros(steps)
    x = np.zeros(steps)
    y = np.zeros(steps)
    z = np.zeros(steps)

    v[0], theta[0], psi_s[0], z[0] = v0, theta0, psi_s0, z0

    for i in range(steps-1):
        theta_dot = g / v[i] * (ny[i]*np.cos(gamma_s[i]) - np.cos(theta[i]))
        v_dot = g * (nx[i] - np.sin(theta[i]))
        psi_s_dot = -g / v[i] * (ny[i]*np.sin(gamma_s[i])) / np.cos(theta[i])

        theta[i+1] = theta[i] + theta_dot * dt
        v[i+1] = v[i] + v_dot * dt
        psi_s[i+1] = psi_s[i] + psi_s_dot * dt

        vx = v[i]*np.cos(theta[i])*np.cos(psi_s[i])
        vy = v[i]*np.cos(theta[i])*np.sin(psi_s[i])
        vz = v[i]*np.sin(theta[i])

        x[i+1] = x[i] + vx*dt
        y[i+1] = y[i] + vy*dt
        z[i+1] = z[i] + vz*dt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z, label='Trajectory')
    ax.scatter(x[0], y[0], z[0], color='black', s=50, label='Start Point')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Flight Trajectory (No Arrows)')
    ax.grid(True)
    ax.legend()
    plt.show()

if __name__ == "__main__":
    dt = 0.01
    steps = 1600
    control_inputs = generate_control_inputs(steps, dt)

    # 调用姿态计算函数（来自 aircraft_attitude_calc.py）
    attitude = compute_attitude_from_controls(control_inputs, dt)

    # 可选：仿真轨迹并绘图
    simulate_flight(control_inputs, dt)
