import argparse
import os
import shutil
import json
import subprocess as sp
import numpy as np
import json
import datetime

launch_set = {
    "step0.5s_set4_modeL1R1": [
        [0.0, 1.0, 0.0, 0.0, 40.0],
        [0.01, -1.0, 0.0, 0.0, 40.0],
        [0.5, 1.0, 0.0, 0.0, 40.0],
        [0.51, -1.0, 0.0, 0.0, 40.0],
        [1.0, 1.0, 0.0, 0.0, 40.0],
        [1.01, -1.0, 0.0, 0.0, 40.0],
        [1.5, 1.0, 0.0, 0.0, 40.0],
        [1.51, -1.0, 0.0, 0.0, 40.0],
    ],
    "step1s_set2_modeL1R1": [
        [0.0, 1.0, 0.0, 0.0, 40.0],
        [0.01, -1.0, 0.0, 0.0, 40.0],
        [1.0, 1.0, 0.0, 0.0, 40.0],
        [1.01, -1.0, 0.0, 0.0, 40.0],
    ],
}


def addLaunchOffset(pre_set, offset):
    for i in range(len(pre_set)):
        pre_set[i][0] = pre_set[i][0] + offset
    return pre_set


def calc_pos_v_rear_end(angle, center, dist, vmag):
    sint = np.sin(np.deg2rad(angle))
    cost = np.cos(np.deg2rad(angle))
    height = dist * sint
    d = dist * cost
    pos = [center[0], center[1] - d, center[2] + height]
    v = [0, vmag * cost, -vmag * sint]
    return pos, v


def calc_pos_v_head_on(angle, center, dist, vmag):
    sint = np.sin(np.deg2rad(angle))
    cost = np.cos(np.deg2rad(angle))
    height = dist * sint
    d = dist * cost
    pos = [center[0], center[1] + d, center[2] + height]
    v = [0, -vmag * cost, -vmag * sint]
    return pos, v


def gen_path(cfg, set_name, flight_id, launch_dist, launch_offset, angle, dst_dir):
    config = {}
    apn_pre = {}

    start_dist = launch_dist + cfg["common"]["start_dist_offset"]
    velocity = cfg["common"]["velocity"]
    situation = cfg["common"]["situation"]

    out_dir = f"{set_name}_offset{launch_offset}_dist{start_dist}_{launch_dist}_flightid{flight_id}_angle{angle}_{situation}"
    config["output_dir"] = os.path.join(dst_dir, out_dir)
    config["traj_id"] = flight_id
    if situation == "rear-end":
        pos, v = calc_pos_v_rear_end(angle, (0, 0, 1000), start_dist, velocity)
    elif situation == "head-on":
        pos, v = calc_pos_v_head_on(angle, (0, 0, 1000), start_dist, velocity)
    else:
        print(f"situation={situation} illegal")
        exit(-1)
    apn_pre["A0"] = pos
    apn_pre["vA0"] = v
    apn_pre["N"] = cfg["common"]["guidance"]
    apn_pre["thresh"] = launch_dist
    apn_pre["sim_duration"] = cfg["common"]["sim_duration"]
    apn_pre["launch_time"] = 0

    config["apn_pre"] = apn_pre
    config["apn_sim"] = {"thresh": 5}
    launch_params = np.array(launch_set[set_name])
    launch_params = addLaunchOffset(launch_params, launch_offset)
    config["launch_params"] = launch_params.tolist()

    out_path = os.path.join(dst_dir, f"{out_dir}.json")
    with open(out_path, "w") as ofile:
        json.dump(config, ofile, indent=2)
    print(f"genearted {out_path}")

    sp.call(f"python3 run_apn_ammo.py {out_path}", shell=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path_to_cfg", help="")
    args = parser.parse_args()

    cfg = json.load(open(args.path_to_cfg, "r", encoding="utf-8"))

    dst_dir = cfg.get("dst_dir") or f"Combined_{datetime.datetime.now():%m%d%H%M}"
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)

    for flight_id in cfg["flight_ids"]:
        for l_dist in cfg["launch_dist"]:
            for l_offset in cfg["launch_offset"]:
                for angle in cfg["angles"]:
                    for set_name in cfg["set_names"]:
                        gen_path(
                            cfg, set_name, flight_id, l_dist, l_offset, angle, dst_dir
                        )


if __name__ == "__main__":
    main()
