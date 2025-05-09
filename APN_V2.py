#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apn_guidance.py

基于比例导航(APN)的导弹追踪仿真：
- 读取目标飞机 B 的位置序列
- 计算 B 的速度、加速度及姿态角（航向、俯仰）
- 定义导弹 A 的初始状态
- 迭代应用 APN 法更新导弹状态
- 输出 A、B 位置信息及相对距离
"""

import numpy as np
import matplotlib.pyplot as plt
import shutil
from mpl_toolkits.mplot3d import Axes3D
import os
from datetime import datetime
def read_trajectory(file_path):
    """
    读取飞机位置轨迹文件
    第一行跳过（标题），后续每行 [x, y, z]
    返回：positions (N×3 数组)
    """
    data = np.loadtxt(file_path, skiprows=1)
    return data  # shape (N,3)

def compute_kinematics(positions, dt):
    """
    由位置求速度与加速度
    positions: (N,3)，dt: 采样时间间隔
    返回：velocities (N,3)、accelerations (N,3)
    """
    # 速度
    v = np.zeros_like(positions)
    v[1:] = (positions[1:] - positions[:-1]) / dt
    v[0]  = v[1]  # 第一帧用第二帧速度近似

    # 加速度
    a = np.zeros_like(positions)
    a[1:] = (v[1:] - v[:-1]) / dt
    a[0]  = a[1]

    return v, a

def compute_attitude(velocities):
    """
    简单计算航向(Heading)与俯仰(Pitch)
    Heading = arctan2(v_y, v_x)
    Pitch   = arctan2(v_z, sqrt(v_x^2+v_y^2))
    角度输出为度 (deg)
    """
    headings = np.degrees(np.arctan2(velocities[:,1], velocities[:,0]))
    horizontal_speed = np.linalg.norm(velocities[:,:2], axis=1)
    pitches  = np.degrees(np.arctan2(velocities[:,2], horizontal_speed))
    return headings, pitches
def apn_guidance(B_pos, B_vel, dt, A0, vA0, N=3.0, intercept_threshold=10.0):
    """
    添加拦截判断：当 ||B_pos - A_pos|| < intercept_threshold 时停止
    返回：A_pos (M,3)、A_vel (M,3)、intercept_idx (int or None)
    """
    num = B_pos.shape[0]
    A_pos = np.zeros((num, 3))
    A_vel = np.zeros((num, 3))
    A_pos[0], A_vel[0] = A0, vA0
    speed = np.linalg.norm(vA0)

    LOS_prev = (B_pos[0] - A0)
    LOS_prev /= np.linalg.norm(LOS_prev)

    intercept_idx = None

    for i in range(1, num):
        # 1) LOS
        r_rel = B_pos[i-1] - A_pos[i-1]
        LOS    = r_rel / np.linalg.norm(r_rel)

        # 2) 闭合速度 Vc
        v_rel = B_vel[i-1] - A_vel[i-1]
        Vc    = np.dot(v_rel, LOS)

        # 3) LOS 旋转率（带负号同向跟随）
        lambda_dot = (LOS_prev - LOS) / dt

        # 4) 指令加速度
        a_cmd = N * Vc * lambda_dot

        # 5) 更新速度、保持速率恒定
        v_new = A_vel[i-1] + a_cmd * dt
        v_new = v_new / np.linalg.norm(v_new) * speed

        # 6) 更新位置
        p_new = A_pos[i-1] + v_new * dt

        # 存储
        A_vel[i], A_pos[i], LOS_prev = v_new, p_new, LOS

        # 7) 判断拦截
        dist = np.linalg.norm(B_pos[i] - p_new)
        if dist < intercept_threshold:
            intercept_idx = i
            # 截断数组
            A_pos = A_pos[:i+1]
            A_vel = A_vel[:i+1]
            break

    return A_pos, A_vel, intercept_idx


def write_AB_trajectory(file_path, times, A_pos, B_pos, intercept_idx=None):
    """
    写入：time A_x A_y A_z B_x B_y B_z distance hit
    hit 列：1 表示拦截点，0 表示其他时刻
    """
    with open(file_path, 'w') as f:
        f.write("time A_x A_y A_z B_x B_y B_z distance hit\n")
        for i, (t, a, b) in enumerate(zip(times, A_pos, B_pos)):
            dist = np.linalg.norm(b - a)
            hit  = 1 if (intercept_idx is not None and i == intercept_idx) else 0
            f.write(f"{t:.6f} {a[0]:.6f} {a[1]:.6f} {a[2]:.6f} "
                    f"{b[0]:.6f} {b[1]:.6f} {b[2]:.6f} "
                    f"{dist:.6f} {hit}\n")


if __name__ == "__main__":
    # 配置
    input_file   = "aircraft_position_trajectory.txt"
    output_file  = "AB_trajectory_with_distance.txt"
    # —— 在写入文本和显示图像之前，先创建带时间戳的输出文件夹 ——
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"APN_{timestamp}"
    sampling_hz  = 100.0
    dt           = 1.0 / sampling_hz

    # 读取并处理 B 机轨迹
    B_pos = read_trajectory(input_file)
    B_vel, _ = compute_kinematics(B_pos, dt)

    # A 机初始状态
    A0  = np.array([ 0.0, -10000.0, 1000.0])
    vA0 = np.array([ 0.0,   1000.0,    0.0])
    N   = 3.0
    thresh = 10.0  # 拦截阈值 (m)

    # 调用 APN 并获得拦点
    A_pos, A_vel, idx_hit = apn_guidance(
        B_pos, B_vel, dt, A0, vA0, N, intercept_threshold=thresh)

    # 生成时间数组（截断到拦点）
    times = np.arange(A_pos.shape[0]) * dt

    # 写入文件，并打印拦截信息
    #write_AB_trajectory(output_file, times, A_pos, B_pos, intercept_idx=idx_hit)
    if idx_hit is not None:
        print(f"拦截发生在 t = {times[idx_hit]:.3f} s，"
              f"位置 A = {A_pos[idx_hit]}, B = {B_pos[idx_hit]}")
    else:
        print("未在阈值内完成拦截，仿真至末尾。")

    # Load the A-B trajectory data
    data = np.loadtxt('AB_trajectory_with_distance.txt', skiprows=1)
    t = data[:, 0]
    Ax, Ay, Az = data[:, 1], data[:, 2], data[:, 3]
    Bx, By, Bz = data[:, 4], data[:, 5], data[:, 6]
    dist = data[:, 7]

    # 1. 3D Trajectory Plot for A and B
    fig1 = plt.figure()
    ax = fig1.add_subplot(111, projection='3d')
    ax.plot(Ax, Ay, Az)
    ax.plot(Bx, By, Bz)
    ax.scatter(Ax[0], Ay[0], Az[0])
    ax.scatter(Bx[0], By[0], Bz[0])
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('3D Trajectories of Missile (A) and Aircraft (B)')
    ax.legend(['A Trajectory', 'B Trajectory', 'A Start', 'B Start'])

    # 2. Relative Distance vs Time Plot
    fig2 = plt.figure()
    plt.plot(t, dist)
    plt.xlabel('Time (s)')
    plt.ylabel('Distance (m)')
    plt.title('Relative Distance between A and B over Time')

    plt.show()

    # 2. 创建目录
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(input_file, os.path.join(out_dir, os.path.basename(input_file)))
    # —— 重新写入 AB 文本到该目录 ——
    # 假设 output_file 原来是 "AB_trajectory_with_distance.txt"
    new_txt_path = os.path.join(out_dir, output_file)
    write_AB_trajectory(new_txt_path, times, A_pos, B_pos, intercept_idx=idx_hit)

    # —— 保存两张图 ——
    fig1.savefig(os.path.join(out_dir, 'fig1_3D_trajectory.png'))

    fig2.savefig(os.path.join(out_dir, 'fig2_distance_time.png'))