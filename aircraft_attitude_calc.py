import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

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


def simulate_from_attitude(attitude_array, dt, init_pos=(0.0, 0.0, 1000.0)):
    """
    simulate_from_attitude 函数用于根据 compute_attitude_from_controls 输出的姿态向量数组，重构飞机的三维飞行轨迹并进行可视化。

    该函数不再使用原始控制量积分航迹，而是通过对 f⃗（机头方向向量）按恒定速度 v 进行逐步积分，生成位置序列。

    主要步骤如下：
    1. 初始位置设定为 [x, y, z] = [0, 0, 1000] 米；
    2. 使用 f⃗（forward）向量方向，每步以常数速度乘以 dt 得出位移增量；
    3. 累积得出整条轨迹曲线；
    4. 可选绘制姿态角变化图（θ、ψ、γ）随时间变化。

    该函数适合用于：
    - 可视化真实姿态下的飞行轨迹；
    - 三轴姿态箭头的空间布置验证；
    - 验证姿态输出是否与轨迹一致。
    """
    x, y, z = [init_pos[0]], [init_pos[1]], [init_pos[2]]

    for i in range(1, len(attitude_array)):
        f = attitude_array[i-1, 4:7]  # 使用上一帧的机头方向
        v = 150.0  # 速度恒定
        dx, dy, dz = v * f * dt
        x.append(x[-1] + dx)
        y.append(y[-1] + dy)
        z.append(z[-1] + dz)

    x, y, z = np.array(x), np.array(y), np.array(z)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z, label='Trajectory')

    ax.scatter(x[0], y[0], z[0], color='black', s=50, label='Start Point')
    start_point = mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=8, label='Start Point')

    ax.legend(handles=[start_point])
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Flight Trajectory')
    ax.grid(True)
    plt.show()

    # 新增姿态角随时间变化图
    time = attitude_array[:, 0]
    theta = np.rad2deg(attitude_array[:, 1])
    psi = np.rad2deg(attitude_array[:, 2])
    gamma = np.rad2deg(attitude_array[:, 3])

    plt.figure(figsize=(10, 5))
    plt.plot(time, theta, label='Pitch θ (deg)', color='green')
    plt.plot(time, psi, label='Yaw ψ (deg)', color='red')
    plt.plot(time, gamma, label='Roll γ (deg)', color='blue')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (degrees)')
    plt.title('Attitude Angles over Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('attitude_angles_plot.png')
    plt.show()
    # 输出轨迹数组为 txt 文件
    trajectory = np.vstack((x, y, z)).T
    np.savetxt('aircraft_position_trajectory.txt', trajectory, fmt='%.3f', header='x(m) y(m) z(m)')

