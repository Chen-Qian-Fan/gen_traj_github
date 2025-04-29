import numpy as np
import matplotlib.pyplot as plt

def apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N=3.0, Ka=0.5):
    """
    使用APN导引律进行单步位置更新（Augmented Proportional Navigation）

    输入:
        A_pos: 导引体当前位置 (np.array 3,)
        A_vel: 导引体当前速度 (np.array 3,)
        B_pos: 目标物体当前位置 (np.array 3,)
        B_vel: 目标物体当前速度 (np.array 3,)
        B_acc: 目标物体当前加速度 (np.array 3,)
        dt: 时间步长 (float, 单位秒)
        N: 导引率 (float, 默认3.0)
        Ka: 目标加速度补偿系数 (float, 默认0.5)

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

    # --- APN导引加速度 ---
    a_A = N * V_c * lambda_dot + Ka * (B_acc - np.dot(B_acc, d_unit) * d_unit)

    # --- 更新导引体状态 ---
    next_A_vel = A_vel + a_A * dt
    next_A_pos = A_pos + A_vel * dt + 0.5 * a_A * dt**2

    return next_A_pos, next_A_vel, next_B_pos, next_B_vel

if __name__ == "__main__":
    # 初始参数
    A_pos = np.array([0.0, 0.0, 0.0])
    A_vel = np.array([300.0, 50.0, 0.0])
    B_pos = np.array([6000.0, -1000.0, 1000.0])
    B_vel = np.array([100.0, 0.0, 0.0])
    B_acc = np.array([0.0, 5.0, 0.0])
    dt = 0.1
    N = 3.0
    Ka = 0.5

    steps = 1000
    A_positions = []
    B_positions = []
    distances = []

    hit_threshold = 500  # 命中判定阈值（米）

    for step in range(steps):
        A_positions.append(A_pos.copy())
        B_positions.append(B_pos.copy())
        distance = np.linalg.norm(B_pos - A_pos)
        distances.append(distance)

        if distance <= hit_threshold:
            print(f"Hit detected at step {step}, time {step * dt:.1f}s, distance = {distance:.2f}m")
            break

        A_pos, A_vel, B_pos, B_vel = apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N, Ka)

    A_positions = np.array(A_positions)
    B_positions = np.array(B_positions)
    distances = np.array(distances)

    # 绘制轨迹图
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(A_positions[:,0], A_positions[:,1], A_positions[:,2], label='Interceptor (A)', color='blue')
    ax.plot(B_positions[:,0], B_positions[:,1], B_positions[:,2], label='Target (B)', color='red', linestyle='--')
    ax.scatter(A_positions[0,0], A_positions[0,1], A_positions[0,2], color='blue', marker='o', label='A Start')
    ax.scatter(B_positions[0,0], B_positions[0,1], B_positions[0,2], color='red', marker='x', label='B Start')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()
    ax.set_title('APN Guidance 3D Trajectory')
    plt.show()

    # 绘制实时距离曲线
    plt.figure()
    plt.plot(np.arange(len(distances)) * dt, distances)
    plt.xlabel('Time (s)')
    plt.ylabel('Distance (m)')
    plt.title('Distance Between Interceptor and Target Over Time (APN)')
    plt.grid(True)
    plt.show()