import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from apn_guidance_core import apn_guidance_step, interpolate_parameter

def load_B_trajectory(filepath):
    return np.loadtxt(filepath, skiprows=1)
def run_apn_simulation(B_trajectory, A_pos_init, A_vel_init, dt=0.1, hit_threshold=400.0):
    """
    模拟拦截器A对目标B进行APN拦截。
    - A只能看到前方90度视野内的B
    - B的速度和加速度自动从轨迹导出（无需人工设定）

    参数：
        B_trajectory (ndarray): B的位置轨迹，shape = (N, 3)
        A_pos_init (ndarray): A的初始位置
        A_vel_init (ndarray): A的初始速度
        dt (float): 时间步长
        hit_threshold (float): 命中阈值（单位：米）

    返回：
        hit_detected (bool): 是否命中
    """

    steps = len(B_trajectory)

    # 从轨迹中计算B的速度和加速度（真实轨迹推导）
    B_vels = np.gradient(B_trajectory, dt, axis=0)
    B_accs = np.gradient(B_vels, dt, axis=0)

    # 导引律参数设置
    # === 导引律参数调试建议 ===
    # N（比例导引系数）决定拦截器的转弯响应强度：
    #   - N_far 控制远距离反应能力，数值越大，越早拐弯、更积极追踪；
    #   - N_near 控制近距离修正能力，数值过小可能拦不住，过大可能振荡。
    #   - 推荐范围：2.5 ~ 5.0（远），1.5 ~ 3.0（近）
    #
    # Ka（目标加速度补偿系数）决定是否补偿目标机动：
    #   - 当目标轨迹中出现加速度（如爬升、机动）时，Ka 应适当增加；
    #   - Ka_far 不宜过大，否则远程引入不必要振荡；
    #   - 推荐范围：0.5 ~ 1.5（远），1.0 ~ 2.0（近）
    #
    # d_switch_start / d_switch_end 控制参数切换区间：
    #   - 起点宜覆盖绝大多数拦截距离（如1200m）
    #   - 终点应留足近距离响应空间（如300~500m）
    #
    # 调试建议：
    #   1. 若经常“拐不过去”打不中，增大 N_far 和 Ka_far；
    #   2. 若近距离“发散”，减小 N_near，增加 d_switch_end；
    #   3. 若目标加速或机动明显，应提高 Ka_near；

    N_far, Ka_far = 4.5, 1.0
    N_near, Ka_near = 2.0, 1.5
    d_switch_start, d_switch_end = 3000.0, 1200.0

    A_pos = A_pos_init.copy()
    A_vel = A_vel_init.copy()

    # 记录变量
    A_positions, B_positions = [], []
    distances, A_speeds, B_speeds, Vc_records = [], [], [], []
    hit_detected = False
    lost_visual = False
    visibility_threshold = 0.0  # 90度视野：cos(90°) = 0

    for step in range(steps):
        B_pos = B_trajectory[step]
        B_vel = B_vels[step]
        B_acc = B_accs[step]

        A_positions.append(A_pos.copy())
        B_positions.append(B_pos.copy())

        d = np.linalg.norm(B_pos - A_pos)
        distances.append(d)
        A_speeds.append(np.linalg.norm(A_vel))
        B_speeds.append(np.linalg.norm(B_vel))

        # 命中判定
        if d <= hit_threshold:
            print(f"Hit at step {step} ({step * dt:.1f} s), distance = {d:.2f} m")
            hit_detected = True
            break

        # 视野判定（仅当前方锥形90度内才继续追踪）
        tgt_dir = B_pos - A_pos
        tgt_dir /= np.linalg.norm(tgt_dir)
        v_hat = A_vel / np.linalg.norm(A_vel)
        dot_product = np.dot(v_hat, tgt_dir)
        if dot_product < visibility_threshold:
            print(f"Target lost at step {step} ({step * dt:.1f} s): outside 90° field of view.")
            lost_visual = True
            break

        # 导引律插值
        N_now = interpolate_parameter(d, d_switch_start, d_switch_end, N_far, N_near)
        Ka_now = interpolate_parameter(d, d_switch_start, d_switch_end, Ka_far, Ka_near)

        # 更新A的状态（APN核心）
        A_pos, A_vel, _, _, Vc = apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N_now, Ka_now)
        Vc_records.append(Vc)

    # === 绘图数据整理 ===
    A_positions = np.array(A_positions)
    B_positions = np.array(B_positions)
    distances = np.array(distances)
    A_speeds = np.array(A_speeds)
    B_speeds = np.array(B_speeds)
    Vc_records = np.array(Vc_records)

    # === 可视化 ===
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(A_positions[:, 0], A_positions[:, 1], A_positions[:, 2], label='Interceptor A', color='blue')
    ax.plot(B_positions[:, 0], B_positions[:, 1], B_positions[:, 2], label='Target B', color='red', linestyle='--')
    ax.scatter(A_positions[0, 0], A_positions[0, 1], A_positions[0, 2], color='blue', marker='o', label='A Start')
    ax.scatter(B_positions[0, 0], B_positions[0, 1], B_positions[0, 2], color='red', marker='x', label='B Start')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()
    title = 'APN Interception'
    if lost_visual:
        title += ' (Target Lost)'
    elif hit_detected:
        title += ' (Hit)'
    else:
        title += ' (Missed)'
    ax.set_title(title)
    plt.tight_layout()
    plt.show()

    # 距离曲线
    plt.figure()
    plt.plot(np.arange(len(distances)) * dt, distances)
    plt.xlabel('Time (s)')
    plt.ylabel('Distance (m)')
    plt.title('Distance Between A and B')
    plt.grid(True)
    plt.show()

    # 速度曲线
    plt.figure()
    plt.plot(np.arange(len(A_speeds)) * dt, A_speeds, label='A Speed')
    plt.plot(np.arange(len(B_speeds)) * dt, B_speeds, label='B Speed', linestyle='--')
    plt.xlabel('Time (s)')
    plt.ylabel('Speed (m/s)')
    plt.title('Speed of A and B')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 闭合速度
    plt.figure()
    plt.plot(np.arange(len(Vc_records)) * dt, Vc_records)
    plt.xlabel('Time (s)')
    plt.ylabel('Closing Velocity (m/s)')
    plt.title('Closing Velocity Over Time')
    plt.grid(True)
    plt.show()
    # —— 在这里插入：保存时间、A、B 坐标和它们之间距离到 txt ——
    # times: 基于 dt 计算的时间序列
    times = np.arange(len(distances)) * dt
    # data: 一次性把 time | A_x A_y A_z | B_x B_y B_z | distance 合并
    data = np.column_stack((times, A_positions, B_positions, distances))
    # 写入文件
    np.savetxt(
        'AB_trajectory_with_distance.txt',
        data,
        header='time A_x A_y A_z B_x B_y B_z distance',
        comments='',
        fmt='%.6f'
    )

    return hit_detected



if __name__ == "__main__":
    B_trajectory = load_B_trajectory("aircraft_position_trajectory.txt")
    A_pos_init = np.array([0.0, -5000.0, 1000.0])
    A_vel_init = np.array([0, 500.0, 0.0])
    dt = 0.01
    hit_threshold = 100.0
    run_apn_simulation(B_trajectory, A_pos_init, A_vel_init, dt, hit_threshold)