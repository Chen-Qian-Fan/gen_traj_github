#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from init_foil_attitudes import generate_foil_initial_conditions
from foil_dynamics import integrate_rk4, m, g, S


def simulate_release(t_launch, init_pos_enu, base_vel_enu, inj_dir_enu,
                     n=10, T_total=3.0, dt=0.01,
                     output_file="simulation_output.txt",
                     plot=False):
    """
    Simulate release of foils at t_launch from init_pos_enu position in ENU coordinates.
    Outputs a txt file with space-delimited columns:
        foil_id time E N U theta_s psi_s
    """
    # Convert ENU inputs to internal East-Up-South coordinate system
    init_pos = np.array(init_pos_enu)[[0,2,1]] * np.array([1, 1, -1])
    base_vel = base_vel_enu
    inj_dir  = inj_dir_enu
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

    coords = np.zeros((n, nt, 3))  # 每个箔片的 [x, y, z]
    vels   = np.zeros((n, nt, 3))   # 每个箔片的 [Vx, Vy, Vz]

    # Open output file
    with open(output_file, 'w') as f:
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
            sol = integrate_rk4(state0, params, t_vec)  # shape=(8, len(t_vec))

            # 提取位置
            coords[i, :, 0] = sol[5, :]  # x (East)
            coords[i, :, 1] = sol[6, :]  # y (Up)
            coords[i, :, 2] = sol[7, :]  # z (South)
            # 计算速度分量
            V_traj = sol[0, :]
            theta_traj = sol[1, :]
            psi_traj = sol[2, :]
            vels[i, :, 0] = V_traj * np.cos(theta_traj) * np.cos(psi_traj)
            vels[i, :, 1] = V_traj * np.sin(theta_traj)
            vels[i, :, 2] = -V_traj * np.cos(theta_traj) * np.sin(psi_traj)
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
                f.write(f"{i} {time_abs:.6f} {E:.6f} {N:.6f} {U:.6f} {theta_s:.6f} {psi_s:.6f}\n")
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

        # 3) 3D scatter every 0.1 s in ENU
        # convert coords to ENU
        coords_enu = coords[..., [0, 2, 1]] * np.array([1, -1, 1])
        frame_times = np.arange(0, T_total + dt, 0.5)
        # axis limits
        mn = coords_enu.min((0, 1));
        mx = coords_enu.max((0, 1))
        for t_abs in frame_times:
            idx = int(round((t_abs - t_launch) / dt))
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
            ax.set_xlabel('E');
            ax.set_ylabel('N');
            ax.set_zlabel('U')
            ax.set_title(f'Time {t_abs:.1f}s');
            plt.tight_layout();
            plt.show()

    return output_file, t_vec  # return file path and time vector


if __name__ == "__main__":
    # Example usage
    t_launch     = 0.0
    init_pos_enu = [0.0, 0.0, 1000.0]
    base_vel_enu = [0.0, 100.0, 0.0]
    inj_dir_enu  = [0.0, 1.0, 0.0]
    simulate_release(t_launch, init_pos_enu, base_vel_enu, inj_dir_enu,
                     n=5, T_total=3.0, dt=0.01,
                     output_file="simulation_output.txt",
                     plot=True)