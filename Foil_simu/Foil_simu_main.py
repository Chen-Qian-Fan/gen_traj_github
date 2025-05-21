#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Foil_simu_main.py

主脚本：执行面源箔片（foil）仿真，生成多组初始迎角的轨迹数据并绘制三维比较图。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from simulator import simulate_all_cases
from io_utils import load_aircraft_trajectory, load_launch_params_csv
def generate_snapshots_display(results, traj_df, t_launch, duration, dt_snap):
    """
    每隔 dt_snap（秒）生成一次快照图，直接 plt.show() 显示当前时刻飞机和干扰弹位置。
    """
    t_end = t_launch + duration
    for t in np.arange(t_launch, t_end + 1e-6, dt_snap):
        # --- 飞机位置（插值） ---
        E_air = np.interp(t, traj_df['Time'], traj_df['East'])
        N_air = np.interp(t, traj_df['Time'], traj_df['North'])
        U_air = np.interp(t, traj_df['Time'], traj_df['Up'])

        # --- 弹体位置 ---
        decoy_pts = []
        for (alpha0, table_idx), (times, positions) in results.items():
            idx = np.abs(times - t).argmin()
            decoy_pts.append((alpha0, table_idx, positions[idx]))

        # --- 绘图 ---
        fig = plt.figure(figsize=(6,6))
        ax  = fig.add_subplot(111, projection='3d')
        ax.scatter(E_air, N_air, U_air,
                   c='k', s=60, marker='^', label='Aircraft')
        for alpha0, table_idx, pos in decoy_pts:
            ax.scatter(pos[0], pos[1], pos[2],
                       s=30,
                       label=f'α{alpha0}° set{table_idx}')
        ax.set_title(f'Time = {t:.1f}s')
        ax.set_xlabel('East (m)')
        ax.set_ylabel('North (m)')
        ax.set_zlabel('Up (m)')
        ax.legend(loc='upper right', fontsize='small')
        plt.tight_layout()

        # 不保存，直接显示
        plt.show()
        # 若想下一张继续，请手动关闭当前弹出的窗口


def main():
    # 输入文件路径
    traj_txt   = 'aircraft_full_trajectory.txt'
    launch_csv = 'launch_params.csv'

    # 输出目录配置
    out_dir = 'FoilSim_Results'
    os.makedirs(out_dir, exist_ok=True)

    # 仿真参数：初始迎角列表、时间步长
    alpha0_list = [0, 30, 50, 70, 90]
    dt = 0.02  # 50 Hz

    # 执行批量仿真
    results = simulate_all_cases(launch_csv, traj_txt, alpha0_list, dt)

    # 保存并记录每条轨迹
    for (alpha0, table_idx), (times, positions) in results.items():
        filename = f'trajectory_alpha{alpha0}_set{table_idx}.txt'
        filepath = os.path.join(out_dir, filename)
        # 以时间、East、North、Up 列保存
        header = 'time,East,North,Up'
        data = np.hstack((
            times.reshape(-1,1),
            positions
        ))
        np.savetxt(filepath, data, fmt='%.6f', delimiter=',', header=header, comments='')
        print(f"Saved {filepath}")
    # 加载飞机轨迹
    traj_df = load_aircraft_trajectory(traj_txt)
    t_launch = 8  # 你的发射时刻
    t_end = t_launch + 2.0

    # 过滤飞机轨迹
    mask_air = (traj_df['Time'] >= t_launch) & (traj_df['Time'] <= t_end)
    E_air_f = traj_df.loc[mask_air, 'East'].values
    N_air_f = traj_df.loc[mask_air, 'North'].values
    U_air_f = traj_df.loc[mask_air, 'Up'].values
    # 绘制三维轨迹对比图
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')

    # 先画飞机
    ax.plot(E_air_f, N_air_f, U_air_f, 'k--', label='Aircraft')
    for (alpha0, table_idx), (times, positions) in results.items():
        mask = (times >= t_launch) & (times <= t_end)
        E, N, U = positions[mask].T
        ax.plot(E, N, U, label=f'α{alpha0}° set{table_idx}')

    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_zlabel('Up (m)')
    ax.set_title('Foil Trajectories for Different AoA and Tables')
    ax.legend(loc='best')
    plt.tight_layout()

    traj_txt   = 'aircraft_full_trajectory.txt'
    launch_csv = 'launch_params.csv'
    # ←—— 新增：加载发射时刻和参数
    launches = load_launch_params_csv(launch_csv)
    t_launch, dir_body_unit, v_eject = launches[0]

    # 输出目录
    out_dir = 'FoilSim_Results'
    os.makedirs(out_dir, exist_ok=True)

    # 批量仿真
    results = simulate_all_cases(launch_csv, traj_txt, alpha0_list, dt)

    # … 原有的整条轨迹图 …

    # 新增：生成快照
    traj_df = load_aircraft_trajectory(traj_txt)
    # 替代之前的 generate_snapshots 调用
    generate_snapshots_display(
        results, traj_df,
        t_launch=t_launch,
        duration=2.0,
        dt_snap=0.1
    )

    # 保存图像
    img_path = os.path.join(out_dir, 'foil_trajectories_3d.png')
    plt.savefig(img_path, dpi=300)
    print(f"Saved figure {img_path}")
    plt.show()


if __name__ == '__main__':
    main()
