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
    data = np.loadtxt(
        file_path, skiprows=1, usecols=(0, 1, 2, 3)
    )  # Time, East, North, Up :contentReference[oaicite:0]{index=0}:contentReference[oaicite:1]{index=1}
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
    dt = times[1:] - times[:-1]  # 每步的实际Δt
    v[1:] = (positions[1:] - positions[:-1]) / dt[:, None]
    v[0] = v[1]  # 首点用第二点近似
    # 逐步计算加速度
    a = np.zeros_like(positions)
    a[1:] = (v[1:] - v[:-1]) / dt[:, None]
    a[0] = a[1]
    return v, a


def compute_attitude(velocities):
    """
    简单计算航向(Heading)与俯仰(Pitch)
    Heading = arctan2(v_y, v_x)
    Pitch   = arctan2(v_z, sqrt(v_x^2+v_y^2))
    角度输出为度 (deg)
    """
    headings = np.degrees(np.arctan2(velocities[:, 1], velocities[:, 0]))
    horizontal_speed = np.linalg.norm(velocities[:, :2], axis=1)
    pitches = np.degrees(np.arctan2(velocities[:, 2], horizontal_speed))
    return headings, pitches


def apn_guidance(
    times,
    B_pos,
    B_vel,
    A0,
    vA0,
    N=3.0,
    intercept_threshold=10.0,
    launch_time=0.0,
    duration=10,
):
    # 1. 找到发射时刻对应的索引
    start_idx = np.searchsorted(times, launch_time, side="left")
    end_idx = np.searchsorted(times, launch_time + duration, side="left")
    if start_idx >= len(times):
        raise ValueError("launch_time 超出轨迹范围")
    if end_idx > len(times):
        end_idx = len(times)

    # 2. 截断 arrays，从发射时刻开始
    t_sim = times[start_idx:end_idx]
    B_pos = B_pos[start_idx:end_idx]
    B_vel = B_vel[start_idx:end_idx]

    # 3. 为 A_pos/A_vel 分配和 B_pos 同样的形状
    A_pos = np.zeros_like(B_pos)  # 现在是 (K,3)
    A_vel = np.zeros_like(B_vel)

    # 4. 在索引 0 处设置初始状态
    A_pos[0] = A0
    A_vel[0] = vA0
    speed = np.linalg.norm(vA0)

    # 初始 LOS
    LOS_prev = B_pos[0] - A0
    LOS_prev /= np.linalg.norm(LOS_prev)

    intercept_idx = None

    # 5. 从 i=1 到末尾迭代
    for i in range(1, len(t_sim)):
        dt = t_sim[i] - t_sim[i - 1]

        # LOS 单位向量
        r_rel = B_pos[i - 1] - A_pos[i - 1]
        LOS = r_rel / np.linalg.norm(r_rel)

        # 闭合速度
        v_rel = B_vel[i - 1] - A_vel[i - 1]
        Vc = np.dot(v_rel, LOS)

        # LOS 旋转率
        lambda_dot = (LOS_prev - LOS) / dt

        # 导航加速度
        a_cmd = N * Vc * lambda_dot

        # 更新速度、位置
        v_new = A_vel[i - 1] + a_cmd * dt
        v_new = v_new / np.linalg.norm(v_new) * speed
        p_new = A_pos[i - 1] + v_new * dt

        A_vel[i], A_pos[i], LOS_prev = v_new, p_new, LOS

        # 拦截判断
        if np.linalg.norm(B_pos[i] - p_new) < intercept_threshold:
            intercept_idx = i
            break

    # 6. 截断到拦截点（如果有）
    end = intercept_idx + 1 if intercept_idx is not None else len(t_sim)
    t_sim = t_sim[:end]
    A_pos_sim = A_pos[:end]
    A_vel_sim = A_vel[:end]
    B_pos_sim = B_pos[:end]

    return t_sim, A_pos_sim, A_vel_sim, B_pos_sim, intercept_idx


def write_AB_trajectory(file_path, times, A_pos, B_pos, intercept_idx=None):
    """
    写入：time A_x A_y A_z B_x B_y B_z distance hit
    hit 列：1 表示拦截点，0 表示其他时刻
    """
    with open(file_path, "w") as f:
        f.write("time A_x A_y A_z B_x B_y B_z distance hit\n")
        for i, (t, a, b) in enumerate(zip(times, A_pos, B_pos)):
            dist = np.linalg.norm(b - a)
            hit = 1 if (intercept_idx is not None and i == intercept_idx) else 0
            f.write(
                f"{t:.6f} {a[0]:.6f} {a[1]:.6f} {a[2]:.6f} "
                f"{b[0]:.6f} {b[1]:.6f} {b[2]:.6f} "
                f"{dist:.6f} {hit}\n"
            )


if __name__ == "__main__":
    # 0) 读取配置

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to apn_config.json")
    parser.add_argument(
        "--traj", required=True, help="path to aircraft_full_trajectory.txt"
    )
    parser.add_argument("--out_dir", required=True, help="output directory")
    args = parser.parse_args()

    # 把 config 路径传给 load
    with open(args.config, "r", encoding="utf-8") as f:
        all_cfg = json.load(f)
    config_file = args.config
    # 确保输出目录可用
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = all_cfg["apn_sim"]
    A0 = np.array(cfg["A0"])  # 导弹初始位置
    vA0 = np.array(cfg["vA0"])  # 导弹初始速度
    N = float(cfg["N"])  # 导航常数
    thresh = float(cfg["thresh"])  # 拦截阈值（m）
    launch_time = float(cfg["launch_time"])
    # sim_duration = float(cfg.get("sim_duration", 10))
    sim_duration = float(cfg["sim_duration"])

    # 配置
    input_file = args.traj
    output_file = "AB_trajectory_with_distance.txt"

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    sampling_hz = 100.0
    dt = 1.0 / sampling_hz

    # 1. 读取 times 与 B_pos
    times, B_pos = read_full_trajectory(input_file)
    B_vel, _ = compute_kinematics(B_pos, times)

    # 调用 APN 并获得拦点
    t_sim, A_pos, A_vel, B_pos_sim, idx_hit = apn_guidance(
        times,
        B_pos,
        B_vel,
        A0,
        vA0,
        N=N,
        intercept_threshold=thresh,
        launch_time=launch_time,
        duration=sim_duration,
    )
    # 生成时间数组（截断到拦点）
    times = np.arange(A_pos.shape[0]) * dt

    # 1. 3D Trajectory Plot for A and B
    # 1. 计算距离
    dist = np.linalg.norm(B_pos_sim - A_pos, axis=1)
    # 2. 三维轨迹图
    fig1 = plt.figure()
    ax = fig1.add_subplot(111, projection="3d")
    ax.plot(A_pos[:, 0], A_pos[:, 1], A_pos[:, 2], label="Missile")
    ax.plot(B_pos_sim[:, 0], B_pos_sim[:, 1], B_pos_sim[:, 2], label="Target")
    ax.scatter(
        A_pos[0, 0],
        A_pos[0, 1],
        A_pos[0, 2],
        marker="o",
        color="red",
        label="Missile Launch point",
    )
    ax.scatter(
        B_pos_sim[0, 0],
        B_pos_sim[0, 1],
        B_pos_sim[0, 2],
        marker="^",
        color="blue",
        label="Target init position",
    )
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.legend()
    #ax.set_title("3D Trajectories of Missile and Aircraft")
    #ax.set_aspect("equal")
    plt.show()

    # 3. 距离-时间曲线
    fig2 = plt.figure()
    plt.plot(t_sim, dist, label="Distance A–B")
    if idx_hit is not None:
        plt.axvline(t_sim[idx_hit], color="r", linestyle="--", label="Intercept")
    plt.xlabel("Time (s)")
    plt.ylabel("Distance (m)")
    plt.title("Relative Distance over Time")
    plt.legend()
    plt.grid(True)

    # —— 重新写入 AB 文本到该目录 ——
    # 假设 output_file 原来是 "AB_trajectory_with_distance.txt"
    new_txt_path = os.path.join(out_dir, output_file)
    # 写入文件，并打印拦截信息
    write_AB_trajectory(new_txt_path, t_sim, A_pos, B_pos_sim, intercept_idx=idx_hit)
    # —— 保存两张图 ——
    fig1.savefig(os.path.join(out_dir, "fig1_3D_trajectory.png"))

    fig2.savefig(os.path.join(out_dir, "fig2_distance_time.png"))
