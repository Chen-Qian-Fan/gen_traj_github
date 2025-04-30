import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

def generate_control_inputs(steps, dt):
    """
    Generate control inputs with smooth transitions (50 steps for each transition):
    1. Straight flight
    2. Smooth transition to 3G steady left turn
    3. 3G steady left turn
    4. Smooth transition to 3G pull-up climb
    5. 3G pull-up climb
    """
    phase1_steps = 500
    transition1_steps = 50
    phase2_steps = 500
    transition2_steps = 50
    phase3_steps = 500

    total_steps = phase1_steps + transition1_steps + phase2_steps + transition2_steps + phase3_steps

    gamma_s = np.zeros(total_steps)
    ny = np.ones(total_steps)
    nx = np.zeros(total_steps)

    # Phase 1: Straight flight
    gamma_s[:phase1_steps] = 0.0
    ny[:phase1_steps] = 1.0

    # Transition 1: Smooth transition to 3G left turn
    gamma_s[phase1_steps:phase1_steps+transition1_steps] = np.linspace(0.0, -np.arccos(1.0 / 3.0), transition1_steps)
    ny[phase1_steps:phase1_steps+transition1_steps] = np.linspace(1.0, 3.0, transition1_steps)

    # Phase 2: 3G steady left turn
    gamma_s[phase1_steps+transition1_steps:phase1_steps+transition1_steps+phase2_steps] = -np.arccos(1.0 / 3.0)
    ny[phase1_steps+transition1_steps:phase1_steps+transition1_steps+phase2_steps] = 3.0

    # Transition 2: Smooth transition to pull-up climb
    gamma_s[phase1_steps+transition1_steps+phase2_steps:phase1_steps+transition1_steps+phase2_steps+transition2_steps] = np.linspace(-np.arccos(1.0 / 3.0), 0.0, transition2_steps)
    ny[phase1_steps+transition1_steps+phase2_steps:phase1_steps+transition1_steps+phase2_steps+transition2_steps] = 3.0

    # Phase 3: 3G pull-up climb
    gamma_s[-phase3_steps:] = 0.0
    ny[-phase3_steps:] = 3.0

    control_inputs = np.vstack((gamma_s, ny, nx)).T
    np.savetxt('control_inputs.txt', control_inputs, header='gamma_s(rad) ny(nx) nx', fmt='%.6f')
    return control_inputs

def simulate_flight(control_inputs, dt, v0=150.0, theta0=0.0, psi_s0=np.deg2rad(0.0), z0=1000.0):
    g = 9.81
    steps = control_inputs.shape[0]

    gamma_s = control_inputs[:, 0]
    ny = control_inputs[:, 1]
    nx = control_inputs[:, 2]

    v = np.zeros(steps)
    theta = np.zeros(steps)
    psi_s = np.zeros(steps)
    x = np.zeros(steps)
    y = np.zeros(steps)
    z = np.zeros(steps)

    v[0] = v0
    theta[0] = theta0
    psi_s[0] = psi_s0
    z[0] = z0

    for i in range(steps-1):
        theta_dot = g / v[i] * (ny[i] * np.cos(gamma_s[i]) - np.cos(theta[i]))
        v_dot = g * (nx[i] - np.sin(theta[i]))
        psi_s_dot = -g / v[i] * (ny[i] * np.sin(gamma_s[i])) / np.cos(theta[i])

        theta[i+1] = theta[i] + theta_dot * dt
        v[i+1] = v[i] + v_dot * dt
        psi_s[i+1] = psi_s[i] + psi_s_dot * dt

        vx = v[i] * np.cos(theta[i]) * np.cos(psi_s[i])
        vy = v[i] * np.cos(theta[i]) * np.sin(psi_s[i])
        vz = v[i] * np.sin(theta[i])

        x[i+1] = x[i] + vx * dt
        y[i+1] = y[i] + vy * dt
        z[i+1] = z[i] + vz * dt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z, label='Trajectory')

    for i in range(0, steps, 100):
        cp = np.cos(theta[i])
        sp = np.sin(theta[i])
        cy = np.cos(psi_s[i])
        sy = np.sin(psi_s[i])
        cr = np.cos(gamma_s[i])
        sr = np.sin(gamma_s[i])

        # Use trajectory-based method from the cited paper:
        # Construct velocity vector (forward) from v, theta, psi_s
        forward = np.array([
            np.cos(theta[i]) * np.cos(psi_s[i]),
            np.cos(theta[i]) * np.sin(psi_s[i]),
            np.sin(theta[i])
        ])

        # Build trajectory-based up vector assuming gravity down (0, 0, -1)
        down = np.array([0, 0, -1])
        right = np.cross(down, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)

        # Apply roll rotation around forward axis
        R_roll = np.array([
            [1, 0, 0],
            [0, cr, -sr],
            [0, sr,  cr]
        ])
        attitude_matrix = np.column_stack((forward, right, up))
        rotated = attitude_matrix @ R_roll

        f_vec = rotated[:, 0]
        r_vec = rotated[:, 1]
        u_vec = rotated[:, 2]

        ax.quiver(x[i], y[i], z[i], f_vec[0], f_vec[1], f_vec[2], length=20, color='green')
        ax.quiver(x[i], y[i], z[i], r_vec[0], r_vec[1], r_vec[2], length=20, color='red')
        ax.quiver(x[i], y[i], z[i], u_vec[0], u_vec[1], u_vec[2], length=20, color='blue')

    ax.scatter(x[0], y[0], z[0], color='black', s=50, label='Start Point')

    pitch_arrow = mlines.Line2D([], [], color='green', marker='|', linestyle='None', markersize=15, label='Pitch Axis (Forward)')
    yaw_arrow = mlines.Line2D([], [], color='red', marker='|', linestyle='None', markersize=15, label='Yaw Axis (Right)')
    roll_arrow = mlines.Line2D([], [], color='blue', marker='|', linestyle='None', markersize=15, label='Roll Axis (Up)')
    start_point = mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=8, label='Start Point')

    ax.legend(handles=[start_point, pitch_arrow, yaw_arrow, roll_arrow])
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Aircraft Trajectory with Attitude Axes')
    ax.grid(True)
    plt.show()

if __name__ == "__main__":
    dt = 0.01
    steps = 1600  # 500 + 50 + 500 + 50 + 500
    control_inputs = generate_control_inputs(steps, dt)
    simulate_flight(control_inputs, dt)
