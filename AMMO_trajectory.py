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
import os
import shutil
from datetime import datetime
from AMMO_core import simulate_one_decoy, plot_3d, R_x, R_y, R_z
from body_to_enu import body_to_enu   # 导入转换函数
def load_launch_params_csv(filename):
    """
    从 CSV 里读发射参数，返回列表
      [(t_launch, dir_body, v_eject), ...]
    其中 dir_body 是机体坐标系下的速度向量 [H, R, U]。
    """
    df = pd.read_csv(filename)
    # 校验
    required = {'t_launch','dirR','dirH','dirU','v_eject'}
    if not required.issubset(df.columns):
        raise ValueError(f"缺少列: {required - set(df.columns)}")

    params = []
    for _, row in df.iterrows():
        t_launch = float(row['t_launch'])
        # 注意顺序：[前向(机鼻), 右向(机翼), 上向]
        dir_body = np.array([
            row['dirH'],   # 前向
            row['dirR'],   # 右向
            row['dirU'],   # 上向
        ], dtype=float)
        v_eject = float(row['v_eject'])
        params.append((t_launch, dir_body, v_eject))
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
    for idx, (t_launch, dir_body, v_eject) in enumerate(launch_params, start=1):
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
        # 2. 从机体系到 ENU 系的方向变换
        # 2.1 取出 Roll, Pitch, Heading（rad）
        idx = (np.abs(traj['Time'] - t_launch)).argmin()
        row = traj.iloc[idx]
        roll = (row['Roll'])
        pitch = (row['Pitch'])
        yaw = (row['Heading'])
        # 插入：打印当前 roll（单位：弧度）
        print(f"Decoy {idx} @ t={t_launch:.2f}s  roll = {roll:.2f}rad")
        # 2.2 构造机体系下的相对初速度向量 v_body
        #    dir_body 已经是机体坐标系下的单位方向 [H, R, U]
        v_body = v_eject * np.asarray(dir_body)
        # 2.3 通过 body_to_enu 函数把相对速度转换到 ENU
        #    函数内部会自动做 deg→rad 并构造旋转矩阵
        v_rel_enu = body_to_enu(v_body, roll, pitch, yaw, degrees=False)
        # 2.4 与飞机大地系速度叠加，得到弹体大地系初速度
        v0 = v_air + v_rel_enu
        # 计算并打印 v0 与水平面的仰角
        horiz_speed = np.hypot(v0[0], v0[1])  # 水平分量大小
        elev_angle = np.degrees(np.arctan2(v0[2], horiz_speed))
        print(f"Decoy {idx} 弹道与水平面夹角 = {elev_angle:.2f}°")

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
    t_start = 4
    t_end = 7.0

    plot_3d(out_df, traj, t_start, t_end, out_dir)


if __name__ == '__main__':
    main()
