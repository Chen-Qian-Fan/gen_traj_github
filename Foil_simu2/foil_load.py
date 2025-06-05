#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
foil_load.py

读取飞机全轨迹，
依赖：
  numpy, pandas, scipy, matplotlib
"""
import numpy as np
import pandas as pd
import json


def load_config(filename):
    """一次性读取整个 JSON 配置，返回 dict。"""
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

import numpy as np

def load_launch_params_json(filename):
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
        t_launch0, h, r, u, n_eject0 = entry

        # 方向向量保持不变
        dir_body = np.array([h, r, u], dtype=float)

        # 计算新的 n_eject，向下取整后转为 float
        new_n_eject = float(int(n_eject0) // 30)

        # 将这一条展开成 30 条，t_launch 每次 +0.01
        for i in range(30):
            t_i = float(t_launch0) + i * 0.01
            params.append((t_i, dir_body, new_n_eject))

    return params

def load_aircraft_trajectory(filename):
    """读取飞机轨迹文件，返回 pandas.DataFrame 包含 Time, East, North, Up, VE, VN, VU."""
    df = pd.read_csv(filename, delim_whitespace=True)
    return df

def body_to_enu(v_body, roll, pitch, yaw, degrees=True):
    """
    Transform velocity vector from body frame to ENU frame.

    Parameters
    ----------
    v_body : array-like of float
        Velocity vector [vx, vy, vz] in body frame:
        vx: rightward (x)
        vy: forward (y)
        vz: upward (z)
    roll : float
        Roll angle φ (right wing down positive)
    pitch : float
        Pitch angle θ (nose up positive)
    yaw : float
        Yaw angle ψ (clockwise from North)
    degrees : bool, optional
        If True, input angles are in degrees. Otherwise in radians.

    Returns
    -------
    v_enu : ndarray of float
        Velocity vector [vE, vN, vU] in ENU frame:
        vE: eastward, vN: northward, vU: upward
    """
    if degrees:
        phi = np.deg2rad(roll)
        theta = np.deg2rad(pitch)
        psi = np.deg2rad(yaw)
    else:
        phi, theta, psi = roll, pitch, yaw

    c_phi = np.cos(phi);
    s_phi = np.sin(phi)
    c_theta = np.cos(theta);
    s_theta = np.sin(theta)
    c_psi = np.cos(psi);
    s_psi = np.sin(psi)

    # Composite rotation matrix from body to ENU
    M = np.array([
        [c_phi * c_psi - s_phi * s_theta * s_psi,
         c_phi * s_psi + s_phi * s_theta * c_psi,
         s_phi * c_theta],
        [-c_theta * s_psi,
         c_theta * c_psi,
         -s_theta],
        [-s_phi * c_psi - c_phi * s_theta * s_psi,
         -s_phi * s_psi + c_phi * s_theta * c_psi,
         c_phi * c_theta]
    ])

    return M.dot(np.asarray(v_body))

