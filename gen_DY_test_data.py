import argparse
import os
import shutil
import json
import subprocess as sp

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
    ]
}


def addLaunchOffset(pre_set, offset):
    for i in range(len(pre_set)):
        pre_set[i][0] += offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dst_dir", help="")
    args = parser.parse_args()

    dst_dir = args.dst_dir
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)

    flight_ids = [1, 3, 4, 5, 7, 8]
    start_dist = 8500
    launch_dist = 8000
    launch_offset = 29

    launch_set_name = "step0.5s_set4_modeL1R1"
    launch_params = launch_set[launch_set_name]
    addLaunchOffset(launch_params, launch_offset)

    config = {}
    apn_pre = {}
    for flight_id in flight_ids:
        out_dir = f"{launch_set_name}_offset{launch_offset}_dist{start_dist}_{launch_dist}_flightid{flight_id}"
        config["output_dir"] = os.path.join(dst_dir, out_dir)
        config["traj_id"] = flight_id
        apn_pre["A0"] = [0, -start_dist, 1000.0]
        apn_pre["vA0"] = [0, 600, 0]
        apn_pre["N"] = 3
        apn_pre["thresh"] = launch_dist
        apn_pre["sim_duration"] = 8
        apn_pre["launch_time"] = 0

        config["apn_pre"] = apn_pre
        config["apn_sim"] = {}
        config["launch_params"] = launch_params

        out_path = os.path.join(dst_dir, f"{out_dir}.json")
        with open(out_path, "w") as ofile:
            json.dump(config, ofile, indent=2)
        print(f"genearted {out_path}")

        sp.call(f"python3 run_apn_ammo.py {out_path}", shell=True)


if __name__ == "__main__":
    main()
