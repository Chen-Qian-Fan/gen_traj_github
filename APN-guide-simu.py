import numpy as np
import matplotlib.pyplot as plt

def apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N, Ka):
    """
    使用动态APN导引律进行单步位置更新（Augmented Proportional Navigation with Dynamic Switching）
    """
    next_B_vel = B_vel + B_acc * dt
    next_B_pos = B_pos + B_vel * dt + 0.5 * B_acc * dt**2

    d_vec = B_pos - A_pos
    d_norm = np.linalg.norm(d_vec)
    if d_norm < 1e-6:
        raise ValueError("导引体与目标位置过近，无法计算视线角速度。")

    d_unit = d_vec / d_norm
    V_rel = B_vel - A_vel

    V_c = -np.dot(V_rel, d_unit)
    lambda_dot = np.cross(d_vec, V_rel) / (d_norm**2)

    a_A = N * V_c * lambda_dot + Ka * (B_acc - np.dot(B_acc, d_unit) * d_unit)

    next_A_vel = A_vel + a_A * dt
    next_A_pos = A_pos + A_vel * dt + 0.5 * a_A * dt**2

    return next_A_pos, next_A_vel, next_B_pos, next_B_vel, V_c

def interpolate_parameter(d_current, d_switch_start, d_switch_end, param_far, param_near):
    if d_current > d_switch_start:
        return param_far
    elif d_current < d_switch_end:
        return param_near
    else:
        ratio = (d_switch_start - d_current) / (d_switch_start - d_switch_end)
        return param_far + ratio * (param_near - param_far)

if __name__ == "__main__":
    A_pos = np.array([0.0, 0.0, 0.0])
    A_vel = np.array([600.0, 100.0, 0.0])  # 调整Y方向速度
    B_pos = np.array([4000.0, 1000.0, 0.0])
    B_vel = np.array([300.0, 5.0, 5.0])
    B_acc = np.array([0.0, 5.0, 0.0])
    dt = 0.1

    N_far = 3.0
    Ka_far = 0.5
    N_near = 1.5
    Ka_near = 1.2  # 增强末段Ka

    d_switch_start = 800.0
    d_switch_end = 300.0

    steps = 1000
    A_positions = []
    B_positions = []
    distances = []
    A_speeds = []
    B_speeds = []
    Vc_records = []

    hit_threshold = 400.0
    hit_detected = False

    for step in range(steps):
        A_positions.append(A_pos.copy())
        B_positions.append(B_pos.copy())
        distances.append(np.linalg.norm(B_pos - A_pos))
        A_speeds.append(np.linalg.norm(A_vel))
        B_speeds.append(np.linalg.norm(B_vel))

        if distances[-1] <= hit_threshold:
            print(f"Hit detected at step {step}, time {step * dt:.1f}s, distance = {distances[-1]:.2f}m")
            hit_detected = True
            break

        N_current = interpolate_parameter(distances[-1], d_switch_start, d_switch_end, N_far, N_near)
        Ka_current = interpolate_parameter(distances[-1], d_switch_start, d_switch_end, Ka_far, Ka_near)

        A_pos, A_vel, B_pos, B_vel, V_c = apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N_current, Ka_current)
        Vc_records.append(V_c)

    if hit_detected:
        A_positions = np.array(A_positions)
        B_positions = np.array(B_positions)
        distances = np.array(distances)
        A_speeds = np.array(A_speeds)
        B_speeds = np.array(B_speeds)
        Vc_records = np.array(Vc_records)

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
        ax.set_title('Dynamic APN Guidance 3D Trajectory')
        plt.show()

        plt.figure()
        plt.plot(np.arange(len(distances)) * dt, distances)
        plt.xlabel('Time (s)')
        plt.ylabel('Distance (m)')
        plt.title('Distance Between Interceptor and Target Over Time (Dynamic APN)')
        plt.grid(True)
        plt.show()

        plt.figure()
        plt.plot(np.arange(len(A_speeds)) * dt, A_speeds, label='Interceptor Speed')
        plt.plot(np.arange(len(B_speeds)) * dt, B_speeds, label='Target Speed', linestyle='--')
        plt.xlabel('Time (s)')
        plt.ylabel('Speed (m/s)')
        plt.title('Speed of Interceptor and Target Over Time')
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