import argparse
import os
import shutil
import json
import subprocess as sp
import math
import numpy as np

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
    "null": [],
}


def sample_sphere(angle_step, radius, center):
    """
    Sample points on a sphere and compute unit vectors from points to the center.

    Parameters:
    - angle_step (float): Sampling interval in degrees for theta and phi.
    - radius (float): Radius of the sphere.
    - center (tuple): (x_c, y_c, z_c) coordinates of the sphere's center.

    Returns:
    - points (list): List of (x, y, z) coordinates of sampled points.
    - unit_vectors (list): List of unit vectors from each point to the center.
    """
    # Convert center to numpy array for vector operations
    center = np.array(center, dtype=float)

    # Generate theta and phi values (in degrees)
    thetas = list(range(0, 181, angle_step))  # 0, angle_step, ..., 180
    phis = list(range(0, 360, angle_step))  # 0, angle_step, ..., 360-angle_step

    points = []
    unit_vectors = []
    angles = []

    for theta in thetas:
        theta_rad = math.radians(theta)
        sin_theta = math.sin(theta_rad)
        cos_theta = math.cos(theta_rad)

        if theta == 0 or theta == 180:
            # North pole (theta = 0) or South pole (theta = 180): single point
            x = center[0]
            y = center[1]
            z = center[2] + radius * cos_theta
            point = np.array([x, y, z])
            points.append(point)

            # Unit vector: (center - point) / ||center - point||
            vector = center - point
            norm = np.linalg.norm(vector)
            unit_vector = vector / norm if norm != 0 else np.zeros(3)
            unit_vectors.append(unit_vector)
            angles.append((theta, 0))
        else:
            # Intermediate latitudes: sample phi values
            for phi in phis:
                phi_rad = math.radians(phi)
                x = center[0] + radius * sin_theta * math.cos(phi_rad)
                y = center[1] + radius * sin_theta * math.sin(phi_rad)
                z = center[2] + radius * cos_theta
                point = np.array([x, y, z])
                points.append(point)

                # Unit vector: (center - point) / ||center - point||
                vector = center - point
                norm = np.linalg.norm(vector)
                unit_vector = vector / norm if norm != 0 else np.zeros(3)
                unit_vectors.append(unit_vector)
                angles.append((theta, phi))

    return points, unit_vectors, angles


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

    flight_id = 0
    start_dist = 8000
    launch_dist = 8000
    launch_offset = 0
    end_dist = 3000

    launch_set_name = "null"
    launch_params = launch_set[launch_set_name]
    addLaunchOffset(launch_params, launch_offset)

    config = {}
    apn_pre = {}

    start_pts, vs, angles = sample_sphere(45, 8000, (0, 0, 1000))

    v_mag = 1000
    for _start_pt, _v, angle in zip(start_pts, vs, angles):
        start_pt = list(_start_pt)
        v = list(_v * v_mag)
        out_dir = f"{launch_set_name}_offset{launch_offset}_dist{start_dist}_{end_dist}_theta{angle[0]}_psi{angle[1]}"
        config["output_dir"] = os.path.join(dst_dir, out_dir)
        config["traj_id"] = flight_id
        apn_pre["A0"] = start_pt
        apn_pre["vA0"] = v
        apn_pre["N"] = 3
        apn_pre["thresh"] = launch_dist
        apn_pre["sim_duration"] = 60
        apn_pre["launch_time"] = 0

        config["apn_pre"] = apn_pre
        config["apn_sim"] = {"thresh": end_dist}
        config["launch_params"] = launch_params

        out_path = os.path.join(dst_dir, f"{out_dir}.json")
        with open(out_path, "w") as ofile:
            json.dump(config, ofile, indent=2)
        print(f"genearted {out_path}")

        sp.call(f"python3 run_apn_ammo.py {out_path}", shell=True)


if __name__ == "__main__":
    main()
