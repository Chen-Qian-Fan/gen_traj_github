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

def load_aircraft_trajectory(filename):
    """读取飞机轨迹文件，返回 pandas.DataFrame 包含 Time, East, North, Up, VE, VN, VU."""
    df = pd.read_csv(filename, delim_whitespace=True)
    return df
