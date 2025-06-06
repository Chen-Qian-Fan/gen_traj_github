#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apn_pre_calc.py

从 `apn_config.json` 中读取 apn_pre 参数组，预计算拦截时间，再：
  1. 计算新的 launch_time = 30 - intercept_time（<0 时报错）
  2. 在 new_launch 时间点取 B_vel，更新 A0 = 原 A0 + new_launch * B_vel
  3. 将 vA0, N, thresh=5, launch_time, 新 A0 写入 apn_sim 参数组并持久化
"""

import json, argparse
import numpy as np
import os
import sys

from APN_V2 import read_full_trajectory, compute_kinematics, apn_guidance


def main(cfg_file, traj_override):
    if not os.path.exists(cfg_file):
        raise FileNotFoundError(f"配置文件 {cfg_file} 不存在")

    # 1. 加载 JSON
    with open(cfg_file, "r") as f:
        cfg = json.load(f)

    # 2. 提取 apn_pre 参数组
    pre = cfg.get("apn_pre")
    if pre is None:
        raise KeyError("`apn_pre` 参数组在配置文件中未找到")

    A0_pre = np.array(pre["A0"], dtype=float)
    vA0_pre = np.array(pre["vA0"], dtype=float)
    N_pre = float(pre["N"])
    threshold = float(pre["thresh"])
    # 如果用户在命令行给了 --traj，就用它；否则退回到 JSON 里的 input_file 字段
    input_file = traj_override or pre.get("input_file", "aircraft_full_trajectory.txt")
    duration = float(pre.get("sim_duration", 9000))

    original_launch = float(pre.get("launch_time", 0.0))

    # 3. 读取目标轨迹 & 计算速度
    times, B_pos = read_full_trajectory(input_file)
    B_vel, _ = compute_kinematics(B_pos, times)

    # 4. 先用 apn_guidance 计算拦截时刻（暂用阈值 10）
    _, _, _, B_pos_sim, idx_hit = apn_guidance(
        times,
        B_pos,
        B_vel,
        A0_pre,
        vA0_pre,
        N=N_pre,
        intercept_threshold=threshold,
        launch_time=original_launch,
        duration=10000
    )

    if idx_hit is None:
        print("未发生拦截，无法计算 launch_time")
        sys.exit(1)

    # 5. 计算绝对拦截时间
    intercept_time = float(times[idx_hit])
    # 6. 计算新的发射时刻
    new_launch = 30.0 - intercept_time
    if new_launch < 0.0:
        raise ValueError(f"计算得到的 launch_time={new_launch:.3f}<0，参数非法")

    # 7. 根据 new_launch 时刻修正 A0
    idx_launch = np.searchsorted(times, new_launch, side="left")
    if idx_launch >= len(times):
        raise ValueError(f"new_launch={new_launch:.3f} 超出轨迹时间范围")
    B_vel_launch = B_vel[idx_launch]
    new_A0 = A0_pre + new_launch * B_vel_launch

    thresh2 = cfg["apn_pre"]["thresh_2"]
    # 8. 更新 apn_sim 参数组
    cfg["apn_sim"] = {
        "A0": new_A0.tolist(),
        "vA0": vA0_pre.tolist(),
        "N": N_pre,
        "thresh": thresh2,
        "sim_duration": duration,
        "launch_time": new_launch,
        "input_file": input_file,
    }

    # 9. 写回配置文件
    with open(cfg_file, "w") as f:
        json.dump(cfg, f, indent=2)

    # 10. 打印结果
    print(f"拦截发生在 t = {intercept_time:.3f} s")
    print(f"计算出的 new_launch_time = {new_launch:.3f} s")
    print(f"修正后的 A0 = [{new_A0[0]:.3f}, {new_A0[1]:.3f}, {new_A0[2]:.3f}]")
    print(f"已写回 `apn_sim` 参数组到 {cfg_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="APN 预计算：根据 apn_pre 配置算出 new_launch 并更新 apn_sim"
    )
    parser.add_argument(
        "--config", "-c", required=True, help="path to your apn_config.json"
    )
    parser.add_argument(
        "--traj",
        "-t",
        default=None,
        help="(optional) override trajectory file, e.g. aircraft_full_trajectory.txt",
    )
    args = parser.parse_args()
    main(args.config, args.traj)
