import numpy as np

def compute_attitude_from_controls(control_inputs, dt, v0=150.0, theta0=0.0, psi_s0=0.0):
    """
    Compute aircraft attitude using gamma_s, ny, nx control inputs and trajectory-based method.
    Returns attitude array: each row contains [time, theta, psi_s, gamma_s, f_x, f_y, f_z, r_x, r_y, r_z, u_x, u_y, u_z]
    """
    g = 9.81
    steps = control_inputs.shape[0]
    gamma_s = control_inputs[:, 0]
    ny = control_inputs[:, 1]
    nx = control_inputs[:, 2]

    theta = np.zeros(steps)
    psi_s = np.zeros(steps)
    v = np.zeros(steps)

    theta[0] = theta0
    psi_s[0] = psi_s0
    v[0] = v0

    # Initialize attitude output array
    attitude_array = np.zeros((steps, 1 + 3 + 1 + 9))  # time + theta/psi_s/gamma_s + f/r/u vectors

    for i in range(steps):
        if i < steps - 1:
            theta_dot = g / v[i] * (ny[i] * np.cos(gamma_s[i]) - np.cos(theta[i]))
            v_dot = g * (nx[i] - np.sin(theta[i]))
            psi_s_dot = -g / v[i] * (ny[i] * np.sin(gamma_s[i])) / np.cos(theta[i])

            theta[i+1] = theta[i] + theta_dot * dt
            v[i+1] = v[i] + v_dot * dt
            psi_s[i+1] = psi_s[i] + psi_s_dot * dt

        cp = np.cos(theta[i])
        sp = np.sin(theta[i])
        cy = np.cos(psi_s[i])
        sy = np.sin(psi_s[i])
        cr = np.cos(gamma_s[i])
        sr = np.sin(gamma_s[i])

        forward = np.array([cp * cy, cp * sy, sp])
        down = np.array([0, 0, -1])
        right = np.cross(down, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)

        R_roll = np.array([
            [1, 0, 0],
            [0, cr, -sr],
            [0, sr, cr]
        ])
        R_body = np.column_stack((forward, right, up)) @ R_roll

        f_vec = R_body[:, 0]
        r_vec = R_body[:, 1]
        u_vec = R_body[:, 2]

        attitude_array[i, 0] = i * dt
        attitude_array[i, 1] = theta[i]
        attitude_array[i, 2] = psi_s[i]
        attitude_array[i, 3] = gamma_s[i]
        attitude_array[i, 4:7] = f_vec
        attitude_array[i, 7:10] = r_vec
        attitude_array[i, 10:13] = u_vec

    np.savetxt('aircraft_attitude_vectors.txt', attitude_array, fmt='%.6f',
               header='time theta psi_s gamma_s f_x f_y f_z r_x r_y r_z u_x u_y u_z')
    return attitude_array
