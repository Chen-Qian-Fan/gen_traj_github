#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Foil_simu_main.py

主脚本：执行面源箔片仿真，支持多次发射、多个迎角和两套CL/CD查表，
输出轨迹文件、绘制全程3D对比图，并按0.1s显示快照。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from io_utils   import load_aircraft_trajectory, load_launch_params_csv
from simulator  import simulate_all_cases
from attitude   import load_attitude_from_df
from aero_table import load_aero_table
# 如果你把快照显示函数放在 visual.py:
# from visual import generate_snapshots_display

def generate_snapshots_display(results, traj_df, launches, duration, dt_snap=0.1):
    """
    每隔 dt_snap(s) 弹出一张快照，显示当前时刻所有飞机和干扰弹的位置。
      results: simulate_all_cases 返回的 dict
      traj_df: 飞机轨迹 DataFrame
      launches: list of (t_launch, dir_body, v_eject)
      duration: 自各发射起持续时长
    """
    for li, (t_launch, *_ ) in enumerate(launches):
        t_end = t_launch + duration
        for t in np.arange(t_launch, t_end + 1e-6, dt_snap):
            # 飞机位置插值
            E_air = np.interp(t, traj_df['Time'], traj_df['East'])
            N_air = np.interp(t, traj_df['Time'], traj_df['North'])
            U_air = np.interp(t, traj_df['Time'], traj_df['Up'])

            fig = plt.figure(figsize=(6,6))
            ax  = fig.add_subplot(111, projection='3d')
            # 画飞机
            ax.scatter(E_air, N_air, U_air,
                       c='k', s=60, marker='^', label=f'Aircraft (launch {li})')

            # 画各弹
            for (x_li, alpha0, ti), (times, poses) in results.items():
                if x_li != li:
                    continue
                idx = np.abs(times - t).argmin()
                pos = poses[idx]
                ax.scatter(pos[0], pos[1], pos[2],
                           s=30, label=f'α{alpha0}° set{ti}')

            ax.set_title(f'Launch {li} @ t={t:.1f}s')
            ax.set_xlabel('East (m)')
            ax.set_ylabel('North (m)')
            ax.set_zlabel('Up (m)')
            ax.legend(loc='upper right', fontsize='small')
            plt.tight_layout()
            plt.show()
            # 关闭后手动继续到下一帧

def main():
    # 输入文件
    traj_txt   = 'aircraft_full_trajectory.txt'
    launch_csv = 'launch_params.csv'

    # 输出目录
    out_dir = 'FoilSim_Results'
    os.makedirs(out_dir, exist_ok=True)

    # 加载输入
    traj_df  = load_aircraft_trajectory(traj_txt)
    launches = load_launch_params_csv(launch_csv)

    # 仿真参数
    alpha0_list = [0, 30, 50, 70, 90]  # 初始迎角（deg）
    dt          = 0.02                # 50 Hz
    duration    = 3.0                 # 每次发射仿真 3 秒

    # 批量仿真
    results = simulate_all_cases(
        launch_csv=launch_csv,
        traj_txt=traj_txt,
        alpha0_list=alpha0_list,
        dt=dt,
        duration=duration
    )

    # 保存每条轨迹
    for (li, alpha0, table_idx), (times, positions) in results.items():
        fname = f'launch{li}_alpha{alpha0}_set{table_idx}.txt'
        path  = os.path.join(out_dir, fname)
        header = 'time,East,North,Up'
        data = np.hstack((times.reshape(-1,1), positions))
        np.savetxt(path, data, fmt='%.6f', delimiter=',', header=header, comments='')
        print(f"Saved {path}")
    # 假设你已经有：
    #   traj_df       = load_aircraft_trajectory(traj_txt)
    #   launches      = load_launch_params_csv(launch_csv)
    #   duration, dt  = 3.0, 0.02
    #   results       = simulate_all_cases(...)
    # 这里只取第一个发射事件的起始时间
    t_launch = launches[0][0]
    t_end = t_launch + duration

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # —— 先画飞机轨迹 ——
    mask_air = (traj_df['Time'] >= t_launch) & (traj_df['Time'] <= t_end)
    E_air = traj_df.loc[mask_air, 'East'].values
    N_air = traj_df.loc[mask_air, 'North'].values
    U_air = traj_df.loc[mask_air, 'Up'].values
    ax.plot(E_air, N_air, U_air, 'k--', label='Aircraft')

    # 再画各组箔片轨迹
    for (li, alpha0, table_idx), (times, positions) in results.items():
        # 如果只想对某次发射，可加 if li==0:
        # mask 保证只画 0→3s
        mask = (times >= t_launch) & (times <= t_end)
        E, N, U = positions[mask].T
        ax.plot(E, N, U, label=f'L{li} α{alpha0}° set{table_idx}')

    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_zlabel('Up (m)')
    ax.set_title('Foil Trajectories vs. Aircraft')
    ax.legend(loc='best')
    plt.tight_layout()
    plt.show()

    # 快照显示：每 0.1 s 展示飞机及所有弹位置
    generate_snapshots_display(
        results=results,
        traj_df=traj_df,
        launches=launches,
        duration=duration,
        dt_snap=0.1
    )

if __name__ == '__main__':
    main()
