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
import argparse
import os
import json
from datetime import datetime
def read_full_trajectory(file_path):
    """
    读取完整轨迹文件，只提取 Time, East, North, Up 四列
    返回：
      times    — (N,) 时间数组（s）
      positions— (N,3) 位置数组 [E, N, U]（m）
    """
    data = np.loadtxt(file_path,
                      skiprows=1,
                      usecols=(0,1,2,3))   # Time, East, North, Up :contentReference[oaicite:0]{index=0}:contentReference[oaicite:1]{index=1}
    times = data[:, 0]
    positions = data[:, 1:4]
    return times, positions

def compute_kinematics(positions, times):
    """
    由不等距时间序列计算速度与加速度
    positions: (N,3)，times: (N,)
    """
    N = positions.shape[0]
    v = np.zeros_like(positions)
    # 逐步计算速度
    dt = times[1:] - times[:-1]                       # 每步的实际Δt
    v[1:] = (positions[1:] - positions[:-1]) / dt[:,None]
    v[0]  = v[1]                                      # 首点用第二点近似
    # 逐步计算加速度
    a = np.zeros_like(positions)
    a[1:] = (v[1:] - v[:-1]) / dt[:,None]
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
def apn_guidance(times, B_pos, B_vel, A0, vA0, N=3.0, intercept_threshold=10.0):
    num = times.shape[0]
    A_pos = np.zeros((num,3))
    A_vel = np.zeros((num,3))
    A_pos[0], A_vel[0] = A0, vA0
    speed = np.linalg.norm(vA0)
    LOS_prev = (B_pos[0] - A0); LOS_prev /= np.linalg.norm(LOS_prev)
    intercept_idx = None

    for i in range(1, num):
        dt_i = times[i] - times[i-1]   # 动态步长

        # 1) 当前 LOS
        r_rel = B_pos[i-1] - A_pos[i-1]
        LOS    = r_rel / np.linalg.norm(r_rel)

        # 2) 闭合速度
        v_rel = B_vel[i-1] - A_vel[i-1]
        Vc    = np.dot(v_rel, LOS)

        # 3) LOS 旋转率
        lambda_dot = (LOS_prev - LOS) / dt_i

        # 4) 指令加速度
        a_cmd = N * Vc * lambda_dot

        # 5) 更新速度（保持模长不变）
        v_new = A_vel[i-1] + a_cmd * dt_i
        v_new = v_new / np.linalg.norm(v_new) * speed

        # 6) 更新位置
        p_new = A_pos[i-1] + v_new * dt_i

        # 存储并判断拦截
        A_vel[i], A_pos[i], LOS_prev = v_new, p_new, LOS
        dist = np.linalg.norm(B_pos[i] - p_new)
        if dist < intercept_threshold:
            intercept_idx = i
            A_pos = A_pos[:i+1]; A_vel = A_vel[:i+1]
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
    # 0) 读取配置
    config_file = "apn_config.json"
    with open(config_file, "r") as f:
        all_cfg = json.load(f)
    cfg = all_cfg["apn_sim"]
    A0     = np.array(cfg["A0"])      # 导弹初始位置
    vA0    = np.array(cfg["vA0"])     # 导弹初始速度
    N      = float(cfg["N"])          # 导航常数
    thresh = float(cfg["thresh"])     # 拦截阈值（m）

    # 配置
    input_file   = "aircraft_full_trajectory.txt"
    output_file  = "AB_trajectory_with_distance.txt"
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', required=True,
                        help="输出目录，脚本不会再自己创建带时间戳的目录")
    args = parser.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    sampling_hz  = 100.0
    dt           = 1.0 / sampling_hz

    # 1. 读取 times 与 B_pos
    times, B_pos = read_full_trajectory(input_file)
    B_vel, _ = compute_kinematics(B_pos, times)

    # 调用 APN 并获得拦点
    A_pos, A_vel, idx_hit = apn_guidance(times, B_pos, B_vel, A0, vA0, N, thresh)

    # 生成时间数组（截断到拦点）
    times = np.arange(A_pos.shape[0]) * dt

    # 写入文件，并打印拦截信息
    write_AB_trajectory(output_file, times, A_pos, B_pos, intercept_idx=idx_hit)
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
    # 复制配置文件
    shutil.copy(config_file,
                os.path.join(out_dir, os.path.basename(config_file)))
    # —— 重新写入 AB 文本到该目录 ——
    # 假设 output_file 原来是 "AB_trajectory_with_distance.txt"
    new_txt_path = os.path.join(out_dir, output_file)
    write_AB_trajectory(new_txt_path, times, A_pos, B_pos, intercept_idx=idx_hit)

    # —— 保存两张图 ——
    fig1.savefig(os.path.join(out_dir, 'fig1_3D_trajectory.png'))

    fig2.savefig(os.path.join(out_dir, 'fig2_distance_time.png'))