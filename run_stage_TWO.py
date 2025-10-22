#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
功能：
1. 从 prefig.json 读取配置并生成 apn_config.json（包含 launch_params 与 foil_params）
2. 输出到 prefig["output_dir"] 指定路径，并备份输入文件
3. 自动调用外部脚本：
   - apn_pre_calc.py
   - APN_V2.py
   - AMMO_trajectory.py
   - Foil_simu2/foil_trajectory.py
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
import pandas as pd

GRID = 0.02


def to_ticks(t): return int(round(t / GRID))
def from_ticks(ticks): return float(f"{ticks * GRID:.2f}")
def is_on_grid(t, eps=1e-9): return abs((t / GRID) - round(t / GRID)) < eps
def ensure_step_ticks(step): return max(1, round(max(step, GRID) / GRID))


def find_t_window(df, start_dist):
    df_on_grid = df[df["time"].apply(is_on_grid)]
    if df_on_grid.empty:
        raise ValueError("轨迹中没有 time 为 0.02 倍数的行")
    idx_min = (df_on_grid["distance"] - start_dist).abs().idxmin()
    t_min = float(df_on_grid.loc[idx_min, "time"])
    return to_ticks(t_min), to_ticks(float(df["time"].max()))


def gen_launch_params(df, DY):
    start_dist, v = float(DY["start_dist"]), float(DY["v"])
    step_ticks = ensure_step_ticks(float(DY.get("step", GRID)))
    per_set = int(DY.get("per_set", 1))
    t_min_ticks, t_max_ticks = find_t_window(df, start_dist)

    params = []
    tick = t_min_ticks
    while tick <= t_max_ticks:
        for k in range(per_set):
            cur_tick = tick + k
            if cur_tick > t_max_ticks:
                break
            t_val = from_ticks(cur_tick)
            if per_set < 3:
                p2, p3, p4 = 0, 0, -1
            else:
                p2 = 1 if (k % 2 == 0) else -1
                p3, p4 = 0, 0
            params.append([t_val, p2, p3, p4, v])
        tick += step_ticks
    return params


def gen_foil_params(df, MY):
    start_dist, num = float(MY["start_dist"]), float(MY["num"])
    step_ticks = ensure_step_ticks(float(MY.get("step", GRID)))
    per_set = int(MY.get("per_set", 1))
    t_min_ticks, t_max_ticks = find_t_window(df, start_dist)

    params = []
    tick = t_min_ticks
    while tick <= t_max_ticks:
        for k in range(per_set):
            cur_tick = tick + k
            if cur_tick > t_max_ticks:
                break
            params.append([from_ticks(cur_tick), 0, 0, 1, num])
        tick += step_ticks
    return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefig", required=True)
    args = parser.parse_args()

    prefig_path = Path(args.prefig).resolve()
    prefig_dir = prefig_path.parent
    prefig = json.loads(prefig_path.read_text(encoding="utf-8"))

    DY, MY = prefig["DY"], prefig["MY"]
    ab_path = (prefig_dir / prefig["AB_trajectory"]).resolve()
    aircraft_path = (prefig_dir / prefig["aircraft_full_trajectory"]).resolve()
    output_dir = prefig.get("output_dir", "output")
    out_dir = (prefig_dir / output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ab_path, sep=r"\s+", engine="python")
    # ---------- 有效性判断 ----------
    launch_params, foil_params = [], []

    # DY部分：start_dist != 0 才生成
    if float(DY.get("start_dist", 0)) != 0:
        launch_params = gen_launch_params(df, DY)
    else:
        print("[INFO] DY.start_dist = 0，跳过 launch_params 生成。")

    # MY部分：start_dist != 0 才生成
    if float(MY.get("start_dist", 0)) != 0:
        foil_params = gen_foil_params(df, MY)
    else:
        print("[INFO] MY.start_dist = 0，跳过 foil_params 生成。")

    config_path = out_dir / "apn_config.json"
    config_path.write_text(json.dumps({
        "launch_params": launch_params,
        "foil_params": foil_params
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 备份输入文件
    shutil.copy2(prefig_path, out_dir / "prefig.json")
    shutil.copy2(ab_path, out_dir / "AB_trajectory_with_distance.txt")
    if aircraft_path.exists():
        shutil.copy2(aircraft_path, out_dir / "aircraft_full_trajectory.txt")

    print(f"[OK] apn_config.json 已生成于 {out_dir}")

    # ------------------ 调用关联脚本 ------------------
    traj_path = str(aircraft_path)
    out_dir_str = str(out_dir)
    config_str = str(config_path)

    calls = [
        ("apn_pre_calc.py", ["--config", config_str, "--traj", traj_path]),
        ("APN_V2.py", ["--config", config_str, "--traj", traj_path, "--out_dir", out_dir_str]),
        ("AMMO_trajectory.py", ["--config", config_str, "--traj", traj_path, "--out_dir", out_dir_str]),
        ("Foil_simu2/foil_trajectory.py", ["--config", config_str, "--traj", traj_path, "--out_dir", out_dir_str]),
    ]

    for script, args_list in calls[-2:]:  # 只执行最后两个
        print(f"\n[RUN] {script} {' '.join(args_list)}")
        try:
            subprocess.run(["python", script] + args_list, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] {script} 运行失败: {e}")

    print("\n全部任务完成 ✅")


if __name__ == "__main__":
    main()
