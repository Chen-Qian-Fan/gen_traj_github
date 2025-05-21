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
from io_utils import load_aircraft_trajectory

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

    # 保存图像
    img_path = os.path.join(out_dir, 'foil_trajectories_3d.png')
    plt.savefig(img_path, dpi=300)
    print(f"Saved figure {img_path}")
    plt.show()


if __name__ == '__main__':
    main()
