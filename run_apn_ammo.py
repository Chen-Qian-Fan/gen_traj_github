# run_apn_ammo.py
import argparse, subprocess, os, sys, json
from datetime import datetime

traj_dict = {
    0: "my_traj_dict/0.txt",
    1: "my_traj_dict/1.txt",
    2: "my_traj_dict/2.txt",
    3: "my_traj_dict/3.txt",
    4: "my_traj_dict/4.txt",
    5: "my_traj_dict/5.txt",
    6: "my_traj_dict/6.txt",
    7: "my_traj_dict/7.txt",
    8: "my_traj_dict/8.txt",
    9: "my_traj_dict/9.txt",
    10: "my_traj_dict/10.txt",
    11: "my_traj_dict/11.txt",
    12: "my_traj_dict/12.txt",
    13: "my_traj_dict/13.txt",
    14: "my_traj_dict/14.txt",
    15: "my_traj_dict/15.txt",
    16: "my_traj_dict/16.txt",
    17: "my_traj_dict/17.txt",
    18: "my_traj_dict/18.txt"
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
        ( "Foil_simu2/AMMO_trajectory.py",  ["--config", config_path, "--traj", traj_path, "--out_dir", out_dir] ),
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