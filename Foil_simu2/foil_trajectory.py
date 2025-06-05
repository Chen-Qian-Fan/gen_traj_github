#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from foil_load import load_launch_params_json, load_aircraft_trajectory, body_to_enu
from init_foil_attitudes import generate_foil_initial_conditions, compute_alpha_gamma
from foil_dynamics import integrate_euler, m, g, S
from foil_aero_forces import compute_lift_drag
import pandas as pd
import argparse
import os
import shutil


def simulate_release(t_launch, init_pos_enu, base_vel_enu, inj_dir_enu,
                     n=10, T_total=3.0, dt=0.01, start_id: int = 0,
                     output_file="simulation_output.txt",
                     plot=False) -> int:
    """
    Simulate release of foils at t_launch from init_pos_enu position in ENU coordinates.
    Outputs a txt file with space-delimited columns:
        foil_id time E N U theta_s psi_s
    """
    # Convert ENU inputs to internal East-Up-South coordinate system
    init_pos = np.array(init_pos_enu)[[0,2,1]] * np.array([1, 1, -1])
    base_vel = base_vel_enu
    inj_dir  = inj_dir_enu
    #base_vel = np.array(base_vel_enu)[[0,2,1]] * np.array([1, 1, -1])
    #inj_dir  = np.array(inj_dir_enu)[[0,2,1]] * np.array([1, 1, -1])
    inj_dir  = inj_dir / np.linalg.norm(inj_dir)

    # Time vector (relative)
    t_vec = np.arange(0.0, T_total + dt, dt)
    nt = len(t_vec)

    # Generate initial conditions
    cond = generate_foil_initial_conditions(direction=inj_dir, count=n)
    V_inj_arr         = cond['V']
    theta_s0_arr      = cond['theta_s0']
    psi_s0_arr        = cond['psi_s0']
    omega_theta_s_arr = cond['omega_theta_s']
    omega_psi_s_arr   = cond['omega_psi_s']

    if plot:
        coords = np.zeros((n, nt, 3))  # 每个箔片的 [x, y, z]
        vels   = np.zeros((n, nt, 3))   # 每个箔片的 [Vx, Vy, Vz]
        agams  = np.zeros((n, nt, 2))   # [α, γ]
        LD     = np.zeros((n, nt, 2))   # [L, D]

    mode = 'w' if start_id == 0 else 'a'
    with open(output_file, mode) as f:
        if start_id == 0:
            f.write("# foil_id time E N U theta_s psi_s\n")
        for i in range(n):
            V_inj      = V_inj_arr[i]
            theta_s0   = theta_s0_arr[i]
            psi_s0     = psi_s0_arr[i]
            omega_th_s = omega_theta_s_arr[i]
            omega_ps_s = omega_psi_s_arr[i]

            # Initial velocity (East-Up-South)
            v0 = base_vel + V_inj * inj_dir
            V0 = np.linalg.norm(v0)
            dx, dy, dz = v0
            psi_fp0   = np.arctan2(dy, dx)
            theta_fp0 = np.arctan2(dz, np.hypot(dx, dy))

            # Initial state [V, θ_fp, ψ_fp, θ_s, ψ_s, x, y, z]
            state0 = np.array([V0, theta_fp0, psi_fp0,
                               theta_s0, psi_s0,
                               init_pos[0], init_pos[1], init_pos[2]])

            params = (m, g, S, 0, omega_th_s, omega_ps_s)
            sol = integrate_euler(state0, params, t_vec)  # shape=(8, len(t_vec))

            if plot:
                # 计算速度分量
                V_traj = sol[0, :]
                theta_traj = sol[1, :]
                psi_traj = sol[2, :]
                # 提取位置
                theta_s_tr = sol[3, :]
                psi_s_tr   = sol[4, :]
                coords[i, :, 0] = sol[5, :]  # x (East)
                coords[i, :, 1] = sol[6, :]  # y (Up)
                coords[i, :, 2] = sol[7, :]  # z (South)
                vels[i, :, 0] = V_traj * np.cos(theta_traj) * np.cos(psi_traj)
                vels[i, :, 1] = V_traj * np.sin(theta_traj)
                vels[i, :, 2] = -V_traj * np.cos(theta_traj) * np.sin(psi_traj)
                # 计算迎角 α 和滚转角 γ
                alpha_traj, gamma_traj = compute_alpha_gamma(theta_traj, psi_traj, theta_s_tr,
                                                             psi_s_tr)  # :contentReference[oaicite:0]{index=0}
                agams[i, :, 0] = alpha_traj
                agams[i, :, 1] = gamma_traj

                # 计算升力 L 和阻力 D
                # compute_lift_drag 接受二维输入，返回 shape=(1, nt)
                L_arr, D_arr = compute_lift_drag(
                    V_traj[np.newaxis, :],
                    alpha_traj[np.newaxis, :],
                    S, [0],
                    a_L=1.0, a_D=1.0, rho=1.205
                )  # :contentReference[oaicite:1]{index=1}
                LD[i, :, 0] = L_arr[0]
                LD[i, :, 1] = D_arr[0]

            #写入文件
            for idx, t_rel in enumerate(t_vec):
                time_abs = t_launch + t_rel
                east  = sol[5, idx]
                up    = sol[6, idx]
                south = sol[7, idx]
                # Convert to ENU
                E = east
                N = -south
                U = up
                theta_s = sol[3, idx]
                psi_s   = sol[4, idx]
                foil_id = start_id + i
                f.write(f"{foil_id} {time_abs:.6f} {E:.6f} {N:.6f} {U:.6f} {theta_s:.6f} {psi_s:.6f}\n")
    if plot:
        # ----------------------------
        # 可视化：位置
        # ----------------------------
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
        axes_labels = ['X (East)', 'Y (Up)', 'Z (South)']
        for ax, dim in zip(axs, range(3)):
            for i in range(n):
                ax.plot(t_vec, coords[i, :, dim], label=f'Foil {i + 1}')
            ax.set_ylabel(axes_labels[dim])
            ax.grid(True)
        axs[-1].set_xlabel('Time [s]')
        axs[0].set_title('Foil Positions vs. Time')
        axs[0].legend(loc='upper right')
        plt.tight_layout()
        plt.show()
        # ----------------------------
        # 可视化：速度
        # ----------------------------
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
        vel_labels = ['Vx (East)', 'Vy (Up)', 'Vz (South)']
        for ax, dim in zip(axs, range(3)):
            for i in range(n):
                ax.plot(t_vec, vels[i, :, dim], label=f'Foil {i + 1}')
            ax.set_ylabel(vel_labels[dim])
            ax.grid(True)
        axs[-1].set_xlabel('Time [s]')
        axs[0].set_title('Foil Velocities vs. Time')
        axs[0].legend(loc='upper right')
        plt.tight_layout()
        plt.show()
        # ----------------------------
        # 可视化：迎角 α 和滚转角 γ
        # ----------------------------
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        ax = axs[0]
        for i in range(n):
            ax.plot(t_vec, agams[i, :, 0], label=f'Foil {i + 1}')
        ax.set_ylabel('α (rad)')
        ax.set_title('Angle of Attack α vs. Time')
        ax.grid(True)
        ax.legend(loc='upper right')

        ax = axs[1]
        for i in range(n):
            ax.plot(t_vec, agams[i, :, 1], label=f'Foil {i + 1}')
        ax.set_ylabel('γ (rad)')
        ax.set_xlabel('Time [s]')
        ax.set_title('Roll Angle γ vs. Time')
        ax.grid(True)
        plt.tight_layout()
        plt.show()

        # ----------------------------
        # 可视化：升力 L 和阻力 D
        # ----------------------------
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        ax = axs[0]
        for i in range(n):
            ax.plot(t_vec, LD[i, :, 0], label=f'Foil {i + 1}')
        ax.set_ylabel('L (N)')
        ax.set_title('Lift L vs. Time')
        ax.grid(True)
        ax.legend(loc='upper right')

        ax = axs[1]
        for i in range(n):
            ax.plot(t_vec, LD[i, :, 1], label=f'Foil {i + 1}')
        ax.set_ylabel('D (N)')
        ax.set_xlabel('Time [s]')
        ax.set_title('Drag D vs. Time')
        ax.grid(True)
        plt.tight_layout()
        plt.show()

        # 3) 3D scatter every 0.5 s in ENU
        # convert coords to ENU
        coords_enu = coords[..., [0, 2, 1]] * np.array([1, -1, 1])
        frame_times = np.arange(t_launch, t_launch + T_total + dt/2, 0.5)
        # axis limits
        mn = coords_enu.min((0, 1));
        mx = coords_enu.max((0, 1))
        for t_abs in frame_times:
            idx = int(round((t_abs - t_launch) / dt))
            if idx < 0 or idx >= nt:
                continue
            fig = plt.figure(figsize=(6, 6));
            ax = fig.add_subplot(111, projection='3d')
            ax.set_xlim(mn[0], mx[0]);
            ax.set_ylim(mn[1], mx[1]);
            ax.set_zlim(mn[2], mx[2])
            for i in range(n):
                E, N, U = coords_enu[i, idx]
                ax.scatter(E, N, U, c='b', s=20)
            # injection point
            elapsed = t_abs - t_launch
            inj_pt = np.array(init_pos_enu) + np.array(base_vel_enu) * elapsed
            ax.scatter(inj_pt[0], inj_pt[1], inj_pt[2], c='r', marker='^', s=100)
            ax.set_xlabel('E')
            ax.set_ylabel('N');
            ax.set_zlabel('U')
            ax.set_title(f'Time {t_abs:.1f}s');
            plt.tight_layout();
            #plt.show()

    return start_id + n


def main(config_file, traj_file, out_dir):
    # 1) 准备输出目录 & 备份输入文件
    os.makedirs(out_dir, exist_ok=True)
    # 2) 读取飞机全轨迹
    traj = pd.read_csv(traj_file, delim_whitespace=True)

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    output_file = os.path.join(out_dir, "foil_simulation_output.txt")

    t_air = traj['Time'].values
    E_air, N_air, U_air = traj['East'].values, traj['North'].values, traj['Up'].values
    VE, VN, VU = traj['VE'].values, traj['VN'].values, traj['VU'].values

    foil_params = load_launch_params_json(config_file)  # 只读取 "launch_params" 部分
    next_id = 0

    for idx, (t_launch, dir_body, n_eject) in enumerate(foil_params, start=1):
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
        #    dir_body 已经是机体坐标系下的单位方向 [R, H, U]
        v_body = 1 * np.asarray(dir_body)
        # 2.3 通过 body_to_enu 函数把相对速度转换到 ENU
        #    函数内部会自动做 deg→rad 并构造旋转矩阵
        v_rel_enu = body_to_enu(v_body, roll, pitch, yaw, degrees=False)

        init_pos_enu = r0
        base_vel_enu = v_air
        inj_dir_enu  = v_rel_enu
        simu_cnt = int(n_eject)
        next_id = simulate_release(t_launch, init_pos_enu, base_vel_enu, inj_dir_enu,
                         n=simu_cnt, T_total=3.0, dt=0.01, start_id = next_id,
                         output_file=output_file,
                         plot=0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Simulate AMMO (decoy) trajectories")
    parser.add_argument('--config', required=True,
                        help="path to apn_config.json")
    parser.add_argument('--traj', required=True,
                        help="path to aircraft_full_trajectory.txt")
    parser.add_argument('--out_dir', required=True,
                        help="output directory (same as APN_V2)")
    args = parser.parse_args()

    main(
        config_file=args.config,
        traj_file=args.traj,
        out_dir=args.out_dir,
    )
