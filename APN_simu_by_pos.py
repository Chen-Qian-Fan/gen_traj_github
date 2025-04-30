import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from apn_guidance_core import apn_guidance_step, interpolate_parameter

# === 加载B的轨迹 ===
def load_B_trajectory(filepath):
    return np.loadtxt(filepath)

if __name__ == "__main__":
    # === 参数设置 ===
    dt = 0.01
    # === 加载B的轨迹作为目标输入 ===
    B_trajectory = load_B_trajectory("aircraft_position_trajectory.txt")
    steps = len(B_trajectory)
    hit_threshold = 500.0

    # 导引律参数设置
    N_far, Ka_far = 3.0, 0.5
    N_near, Ka_near = 1.5, 1.2
    d_switch_start, d_switch_end = 800.0, 200.0

    # === A 的初始状态 ===
    A_pos = np.array([-1000.0, 0.0, 1500.0])
    A_vel = np.array([500.0, 0.0, 0.0])

    # === 加载B的轨迹作为目标输入 ===
    B_trajectory = load_B_trajectory("aircraft_position_trajectory.txt")
    B_vel = (B_trajectory[1] - B_trajectory[0]) / dt  # 初始速度估计

    A_positions, B_positions = [], []
    distances, A_speeds, B_speeds, Vc_records = [], [], [], []
    hit_detected = False

    for step in range(steps):
        B_pos = B_trajectory[step]
        A_positions.append(A_pos.copy())
        B_positions.append(B_pos.copy())

        d = np.linalg.norm(B_pos - A_pos)
        distances.append(d)
        A_speeds.append(np.linalg.norm(A_vel))
        B_speeds.append(np.linalg.norm(B_vel))

        if d <= hit_threshold:
            print(f"Hit at step {step} ({step * dt:.1f} s), distance = {d:.2f} m")
            hit_detected = True
            break

        N_now = interpolate_parameter(d, d_switch_start, d_switch_end, N_far, N_near)
        Ka_now = interpolate_parameter(d, d_switch_start, d_switch_end, Ka_far, Ka_near)

        # 加速度由轨迹估计或默认值（可选）
        B_acc = np.array([0.0, 0.0, 0.0])  # 可改为插值或数值微分估计

        A_pos, A_vel, _, _, Vc = apn_guidance_step(
            A_pos, A_vel, B_pos, B_vel, B_acc, dt, N_now, Ka_now)
        Vc_records.append(Vc)

    # === 可视化 ===
    A_positions = np.array(A_positions)
    B_positions = np.array(B_positions)
    distances = np.array(distances)
    A_speeds = np.array(A_speeds)
    B_speeds = np.array(B_speeds)
    Vc_records = np.array(Vc_records)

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
    ax.set_title('APN Interception: A vs B (Trajectory Loaded)')
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(np.arange(len(distances)) * dt, distances)
    plt.xlabel('Time (s)')
    plt.ylabel('Distance (m)')
    plt.title('Distance Between A and B')
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(np.arange(len(A_speeds)) * dt, A_speeds, label='A Speed')
    plt.plot(np.arange(len(B_speeds)) * dt, B_speeds, label='B Speed', linestyle='--')
    plt.xlabel('Time (s)')
    plt.ylabel('Speed (m/s)')
    plt.title('Speed of A and B')
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(np.arange(len(Vc_records)) * dt, Vc_records)
    plt.xlabel('Time (s)')
    plt.ylabel('Closing Velocity (m/s)')
    plt.title('Closing Velocity Over Time')
    plt.grid(True)
    plt.show()
