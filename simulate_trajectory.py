# ===== simulate_trajectory.py =====
import numpy as np

def simulate_trajectory(pos0, acc, dt=0.02, n_steps=100):
    """
    模拟目标轨迹（匀加速三维运动）

    参数:
        pos0: 初始位置 (x, y, z)，单位 km
        acc: 三维加速度 (ax, ay, az)，单位 km/s^2
        dt: 帧间间隔（单位：秒），默认 0.02s 即 50Hz
        n_steps: 模拟帧数

    返回:
        positions: 每一帧的目标位置 (n_steps + 1, 3)
    """
    pos_list = [np.array(pos0)]
    vel = np.zeros(3)  # 初始速度为 0
    acc = np.array(acc)

    for _ in range(n_steps):
        last_pos = pos_list[-1]
        new_pos = last_pos + vel * dt + 0.5 * acc * dt ** 2
        vel = vel + acc * dt
        pos_list.append(new_pos)

    return np.array(pos_list)
