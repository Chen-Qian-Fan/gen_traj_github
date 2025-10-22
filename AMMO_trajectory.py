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
import json
import os
import shutil
from datetime import datetime
from AMMO_core import simulate_one_decoy, plot_3d, R_x, R_y, R_z
from body_to_enu import body_to_enu   # 导入转换函数
import argparse

def load_config(filename):
    """一次性读取整个 JSON 配置，返回 dict。"""
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_launch_params_json(filename):
    """
    从 JSON 中读取发射参数，格式应为顶层 key "launch_params": [[t, H, R, U, v], …]
    返回列表 [(t_launch, dir_body: np.array, v_eject), …]
    """
    cfg = load_config(filename)
    raw = cfg['launch_params']
    params = []
    for entry in raw:
        if len(entry) != 5:
            raise ValueError(f"每条记录必须有 5 个数字，收到 {len(entry)} 个")
        t_launch, h, r, u, v_eject = entry
        dir_body = np.array([h, r, u], dtype=float)
        params.append((float(t_launch), dir_body, float(v_eject)))
    return params
def load_foil_params_json(filename):
    """
    从 JSON 中读取发射参数，格式应为顶层 key "foil_params": [[t, H, R, U, v], …]
    对于每条记录，将其展开成 30 条：
      - dir_body 保持不变
      - n_eject = floor(原始 n_eject / 30)，30 条都一样（转为 float）
      - t_launch 从原始值开始，每条递增 0.01，共 30 条
    返回列表 [(t_launch, dir_body: np.array, v_eject), …]
    """
    cfg = load_config(filename)
    raw = cfg['foil_params']
    if not raw:
        # 如果没有任何发射参数，直接返回空列表
        return []
    params = []

    for entry in raw:
        if len(entry) != 5:
            raise ValueError(f"每条记录必须有 5 个数字，收到 {len(entry)} 个")
        t_launch, h, r, u, n_eject = entry

        dir_body = np.array([h, r, u], dtype=float)
        params.append((float(t_launch), dir_body, float(n_eject)))

    return params

def load_aircraft_trajectory(filename):
    """读取飞机轨迹文件，返回 pandas.DataFrame 包含 Time, East, North, Up, VE, VN, VU."""
    df = pd.read_csv(filename, delim_whitespace=True)
    return df

def main(config_file, traj_file, out_dir):
    # 1) 准备输出目录 & 备份输入文件
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(traj_file,   os.path.join(out_dir, "aircraft_full_trajectory.txt"))
    #shutil.copy(config_file, os.path.join(out_dir, os.path.basename(config_file)))

    # 2) 读取飞机全轨迹
    traj = pd.read_csv(traj_file, delim_whitespace=True)

    t_air = traj['Time'].values
    E_air, N_air, U_air = traj['East'].values, traj['North'].values, traj['Up'].values
    VE, VN, VU = traj['VE'].values, traj['VN'].values, traj['VU'].values

    launch_params = load_launch_params_json(config_file)  # 只读取 "launch_params" 部分
    foil_params = load_foil_params_json(config_file)  # 只读取 "foil_params" 部分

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
            # 只保留发射后 6 秒内的数据
            if t - t_launch > 6.0:
                break
            records.append((idx, t, Ex, Nx, Ux))

    # 4. 输出 TXT 文件
    out_df = pd.DataFrame(records, columns=['decoy_id', 'Time', 'East', 'North', 'Up'])
    txt_path = os.path.join(out_dir, 'decoy_trajectories.txt')
    out_df.to_csv(txt_path, index=False, float_format='%.3f', sep=' ')
    print(f"已写入 {txt_path}")

    plot_3d(out_df, traj, out_dir, foil_params)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Simulate AMMO (decoy) trajectories")
    parser.add_argument('--config',   required=True,
                        help="path to apn_config.json")
    parser.add_argument('--traj',     required=True,
                        help="path to aircraft_full_trajectory.txt")
    parser.add_argument('--out_dir',  required=True,
                        help="output directory (same as APN_V2)")
    args = parser.parse_args()

    main(
        config_file=args.config,
        traj_file=args.traj,
        out_dir=args.out_dir,
    )
