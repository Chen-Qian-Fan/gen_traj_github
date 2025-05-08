import numpy as np
import matplotlib.pyplot as plt
import numpy as np

def simulate_with_attitude(trajectory: np.ndarray,
                           dt: float,
                           init_pos: tuple = (0.0, 0.0, 1000.0),
                           init_speed: float = 150.0,
                           init_pitch: float = 0.0,
                           init_heading: float = 0.0,
                           g: float = 9.81):
    """
    输入:
      trajectory : (N,3) ndarray，每行 [bank, n_y, n_x]
      dt         : 时间步长 (s)
      init_*     : 初始速度/角度/位置
      g          : 重力加速度 (m/s^2)
    输出:
      velocities : (N,3) ndarray ENU 速度 [v_E, v_N, v_U]
      accelerations : (N,3) ndarray ENU 加速度
      positions  : (N,3) ndarray ENU 位置 [x_E, x_N, z_U]
      attitudes  : (N,3) ndarray 姿态角 [bank, pitch, heading]
    """
    N = trajectory.shape[0]
    velocities   = np.zeros((N, 3))
    positions    = np.zeros((N, 3))
    attitudes    = np.zeros((N, 3))

    v     = init_speed
    theta = init_pitch
    psi   = init_heading
    pos   = np.array(init_pos, dtype=float)

    for i, (bank, ny, nx) in enumerate(trajectory):
        # 切向加速度积分速度
        v += (nx * g - g * np.sin(theta)) * dt

        # 俯仰角和航向角的变化率
        theta += ((ny * g * np.cos(bank) - g * np.cos(theta)) / v) * dt
        psi   += (ny * g * np.sin(bank) / (v * np.cos(theta))) * dt

        # 记录姿态
        attitudes[i] = (bank, theta, psi)

        # 投影到 ENU 速度
        v_e = v * np.cos(theta) * np.sin(psi)
        v_n = v * np.cos(theta) * np.cos(psi)
        v_u = v * np.sin(theta)
        velocities[i] = (v_e, v_n, v_u)

        # 更新并记录位置
        pos = pos + velocities[i] * dt
        positions[i] = pos

    # 差分近似加速度
    accelerations = np.zeros_like(velocities)
    accelerations[1:] = (velocities[1:] - velocities[:-1]) / dt
    accelerations[0]  = accelerations[1]

    return velocities, accelerations, positions, attitudes


import numpy as np
import matplotlib.pyplot as plt


def plot_attitude(attitudes, dt=None, time=None, in_degrees=True):
    """
    Plot roll, pitch, and heading over time in a single figure.

    Parameters
    ----------
    attitudes : ndarray, shape (N, 3)
        Attitude angles: columns are [roll, pitch, heading] in radians.
    dt : float, optional
        Time step in seconds. Required if time is None.
    time : ndarray, shape (N,), optional
        Explicit time vector. If provided, dt is ignored.
    in_degrees : bool, default True
        Whether to convert angles to degrees for plotting.
    """
    N = attitudes.shape[0]

    # Determine time axis
    if time is None:
        if dt is None:
            raise ValueError("You must provide either a time array or dt.")
        time = np.arange(N) * dt

    # Extract individual angles
    roll = attitudes[:, 0]
    pitch = attitudes[:, 1]
    heading = attitudes[:, 2]

    # Convert to degrees if requested
    if in_degrees:
        roll = np.degrees(roll)
        pitch = np.degrees(pitch)
        heading = np.degrees(heading)
        ylabel = "Angle (°)"
    else:
        ylabel = "Angle (rad)"

    # Plot
    plt.figure()
    plt.plot(time, roll)
    plt.plot(time, pitch)
    plt.plot(time, heading)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.legend(["Roll", "Pitch", "Heading"])
    plt.title("Aircraft Attitude Over Time")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# 示例用法（假设 att 为（N,3）的姿态数组，时间步长 dt = 0.01 s）：
# plot_attitude(att, dt=0.01)


def plot_enu_trajectory(pos):
    """
    Plot 3D trajectory in ENU coordinate system.

    Parameters
    ----------
    pos : ndarray, shape (N, 3)
        Position array: columns correspond to East, North, Up (in meters).
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2])
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_zlabel('Up (m)')
    plt.show()

def save_position_trajectory(positions: np.ndarray,
                             filename: str = "aircraft_position_trajectory.txt"):
    np.savetxt(filename, positions, fmt="%.6f", header="East North Up", comments="")

import numpy as np

def save_full_trajectory(positions: np.ndarray,
                         velocities: np.ndarray,
                         attitudes: np.ndarray,
                         dt: float,
                         filename: str = "aircraft_full_trajectory.txt"):
    """
    将时间、位置、速度、姿态保存到同一个文本文件。

    参数
    ----
    positions : ndarray, shape (N,3)
        ENU 位置 [East, North, Up]（米）
    velocities : ndarray, shape (N,3)
        ENU 速度 [VE, VN, VU]（米/秒）
    attitudes : ndarray, shape (N,3)
        姿态角 [Roll, Pitch, Heading]（弧度）
    dt : float
        采样时间步长（秒）
    filename : str
        输出文件名，默认为 "aircraft_full_trajectory.txt"

    文件格式
    ----
    每行 1+3+3+3 = 10 列：
       Time  East  North  Up  VE  VN  VU  Roll  Pitch  Heading
    """
    N = positions.shape[0]
    # 构造时间列
    time = np.arange(N) * dt

    # 合并所有数据
    data = np.hstack([
        time.reshape(N, 1),
        positions,
        velocities,
        attitudes
    ])

    # 写文件：保留 6 位小数，加上表头
    header = "Time East North Up VE VN VU Roll Pitch Heading"
    np.savetxt(filename, data,
               fmt="%.6f",
               header=header,
               comments="")

