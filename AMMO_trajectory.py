#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulate_decoy_trajectory.py

读取飞机全轨迹，模拟在 t=1s 和 t=2s 时各抛射一枚干扰弹（竖直向上），
并将飞机与干扰弹轨迹输出到TXT，并绘制同图。

依赖：
  numpy, pandas, scipy, matplotlib
"""

import numpy as np
import pandas as pd
from AMMO_core import decoy_dynamics, simulate_one_decoy, plot_3d

# 抛射参数
# 例如：t=1 时沿 [1,0,1] 抛射；t=2 时沿 [0,1,1] 抛射
launch_params = [
    (6.0, np.array([1.0, 0.0, 0.0])),
    (8.0, np.array([0.0, 1.0, 0.0])),
]
v_eject = 50.0                # 弹体相对飞机的发射初速度 (m/s)


def load_aircraft_trajectory(filename):
    """读取飞机轨迹文件，返回 pandas.DataFrame 包含 Time, East, North, Up, VE, VN, VU."""
    df = pd.read_csv(filename, delim_whitespace=True)
    return df


def main():
    traj = load_aircraft_trajectory('aircraft_full_trajectory.txt')
    t_air = traj['Time'].values
    E_air, N_air, U_air = traj['East'].values, traj['North'].values, traj['Up'].values
    VE, VN, VU = traj['VE'].values, traj['VN'].values, traj['VU'].values

    records = []
    for idx, (t_launch, dir_vec) in enumerate(launch_params, start=1):
        # 1. 获取飞机状态
        r0 = np.array([
            np.interp(t_launch, t_air, E_air),
            np.interp(t_launch, t_air, N_air),
            np.interp(t_launch, t_air, U_air),
        ])
        v_air = np.array([
            np.interp(t_launch, t_air, VE),
            np.interp(t_launch, t_air, VN),
            np.interp(t_launch, t_air, VU),
        ])

        # 2. 规范化方向向量并计算弹体初速度
        norm = np.linalg.norm(dir_vec)
        if norm < 1e-8:
            raise ValueError(f"第 {idx} 个方向向量近似为零向量：{dir_vec}")
        dir_unit = dir_vec / norm
        v0 = v_air + v_eject * dir_unit

        # 3. 仿真
        times, poses = simulate_one_decoy(t_launch, r0, v0)
        for t, (Ex, Nx, Ux) in zip(times, poses):
            records.append((idx, t, Ex, Nx, Ux))

    # 4. 输出 TXT 文件
    out_df = pd.DataFrame(records, columns=['decoy_id', 'Time', 'East', 'North', 'Up'])
    out_df.to_csv('decoy_trajectories.txt', index=False, float_format='%.3f')
    print("已写入 decoy_trajectories.txt")

    # 定义你要显示的时间窗口：
    t_start = 6
    t_end = 11.0

    plot_3d(out_df, traj, t_start, t_end)


if __name__ == '__main__':
    main()
