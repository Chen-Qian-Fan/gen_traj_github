# run_apn_ammo.py
import argparse, subprocess, os, sys, json
from datetime import datetime

traj_dict = {
    1: "my_traj_dict/1.txt",
    2: "my_traj_dict/2.txt"
}
def main(config_path):
    # 先 run pre
    #subprocess.run([sys.executable, "apn_pre_calc.py"], check=True)

    # 2) 读 config，生成输出目录
    cfg = json.load(open(config_path, 'r', encoding='utf-8'))
    out_dir = cfg.get("output_dir") or f"Combined_{datetime.now():%m%d%H%M}"
    path_id = cfg.get("traj_id")
    traj_path = traj_dict[path_id]

    os.makedirs(out_dir, exist_ok=True)

    # 3) 依次调用两个脚本
    #    APN_V2 不需要 traj，AMMO_trajectory.py 需要
    calls = [
        ( "apn_pre_calc.py",     ["--config", config_path, "--traj", traj_path] ),
        ( "APN_V2.py",           ["--config", config_path, "--traj", traj_path, "--out_dir", out_dir] ),
        ( "AMMO_trajectory.py",  ["--config", config_path, "--traj", traj_path, "--out_dir", out_dir] ),
    ]
    for script, args in calls:
        cmd = [sys.executable, script] + args
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    print("Done. outputs in", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help="path to apn_config.json")
    args = parser.parse_args()
    main(args.config)