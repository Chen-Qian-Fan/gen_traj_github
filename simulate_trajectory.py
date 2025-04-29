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


import numpy as np

def pn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N=4.0):
    """
    使用PN导引律进行单步位置更新

    输入:
        A_pos: 导引体当前位置 (np.array 3,)
        A_vel: 导引体当前速度 (np.array 3,)
        B_pos: 目标物体当前位置 (np.array 3,)
        B_vel: 目标物体当前速度 (np.array 3,)
        B_acc: 目标物体当前加速度 (np.array 3,)
        dt: 时间步长 (float, 单位秒)
        N: 导引率 (float, 默认4.0)

    输出:
        next_A_pos, next_A_vel, next_B_pos, next_B_vel
    """

    # --- 更新目标状态 ---
    next_B_vel = B_vel + B_acc * dt
    next_B_pos = B_pos + B_vel * dt + 0.5 * B_acc * dt**2

    # --- 计算连线与相对运动 ---
    d_vec = B_pos - A_pos
    d_norm = np.linalg.norm(d_vec)
    if d_norm < 1e-6:
        raise ValueError("导引体与目标位置过近，无法计算视线角速度。")

    d_unit = d_vec / d_norm
    V_rel = B_vel - A_vel

    # --- 闭合速度 ---
    V_c = -np.dot(V_rel, d_unit)

    # --- LOS角速度 ---
    lambda_dot = np.cross(d_vec, V_rel) / (d_norm**2)

    # --- PN导引加速度 ---
    a_A = N * V_c * lambda_dot

    # --- 更新导引体状态 ---
    next_A_vel = A_vel + a_A * dt
    next_A_pos = A_pos + A_vel * dt + 0.5 * a_A * dt**2

    return next_A_pos, next_A_vel, next_B_pos, next_B_vel
