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
import os
import shutil
from datetime import datetime

v_eject = 50.0                # 弹体相对飞机的发射初速度 (m/s)
def load_launch_params_csv(filename):
    """
    从 CSV 里读发射参数，返回 [(t_launch, dir_vec), ...]
    """
    df = pd.read_csv(filename)
    params = []
    for _, row in df.iterrows():
        vec = np.array([row['dirE'], row['dirN'], row['dirU']], dtype=float)
        params.append((float(row['t_launch']), vec))
    return params


def load_aircraft_trajectory(filename):
    """读取飞机轨迹文件，返回 pandas.DataFrame 包含 Time, East, North, Up, VE, VN, VU."""
    df = pd.read_csv(filename, delim_whitespace=True)
    return df


def main():
    # —— 1. 创建输出目录，并拷贝输入文件 ——
    date_str = datetime.now().strftime('%m%d%H%M')
    out_dir = f"AMMO_{date_str}"
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy('aircraft_full_trajectory.txt', out_dir)
    shutil.copy('launch_params.csv', out_dir)
    traj = load_aircraft_trajectory('aircraft_full_trajectory.txt')
    t_air = traj['Time'].values
    E_air, N_air, U_air = traj['East'].values, traj['North'].values, traj['Up'].values
    VE, VN, VU = traj['VE'].values, traj['VN'].values, traj['VU'].values

    launch_params = load_launch_params_csv('launch_params.csv')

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
    txt_path = os.path.join(out_dir, 'decoy_trajectories.txt')
    out_df.to_csv(txt_path, index=False, float_format='%.3f')
    print(f"已写入 {txt_path}")

    # 定义你要显示的时间窗口：
    t_start = 6
    t_end = 11.0

    plot_3d(out_df, traj, t_start, t_end, out_dir)


if __name__ == '__main__':
    main()
