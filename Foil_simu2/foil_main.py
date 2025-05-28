#!/usr/bin/env python3
# foil_main.py
import numpy as np
import matplotlib.pyplot as plt

from init_foil_attitudes import generate_foil_initial_conditions, compute_alpha_gamma
from foil_dynamics import integrate_rk4, m, g, S
from foil_aero_forces import compute_lift_drag

# ----------------------------
# 可修改参数
# ----------------------------
n = 5                   # 箔片数量
T_total = 5.0           # 总仿真时长 [s]
dt = 0.01               # 时间步长 [s]
init_pos = np.array([0.0, 1000.0, 0.0])    # 初始三维位置 (East, Up, South)
base_vel = np.array([0.0, 100.0, 0.0])   # 基流速度向量 [East, North, Up]

# 喷射速度方向（单位向量），所有箔片一致
inj_dir = np.array([0.0, 1.0, 0.0])     # e.g. 沿 Up 方向

table_idx = 0          # 气动力插值表索引

# ----------------------------
# 构建时间序列
# ----------------------------
t_vec = np.arange(0.0, T_total + dt, dt)
nt = len(t_vec)

# ----------------------------
# 生成初始姿态与喷射速度大小
# cond 返回 dict，包含 'V', 'theta_s0', 'psi_s0', 'omega_theta_s', 'omega_psi_s'
# ----------------------------
cond = generate_foil_initial_conditions(direction=inj_dir, count=n)
V_inj_arr         = cond['V']
theta_s0_arr      = cond['theta_s0']
psi_s0_arr        = cond['psi_s0']
omega_theta_s_arr = cond['omega_theta_s']
omega_psi_s_arr   = cond['omega_psi_s']

# ----------------------------
# 存储位置与速度
# ----------------------------
coords = np.zeros((n, nt, 3))   # 每个箔片的 [x, y, z]
vels   = np.zeros((n, nt, 3))   # 每个箔片的 [Vx, Vy, Vz]
angles = np.zeros((n, nt, 3))   # [V, θ_fp, ψ_fp]
agams  = np.zeros((n, nt, 2))   # [α, γ]
LD     = np.zeros((n, nt, 2))   # [L, D]

# ----------------------------
# 循环仿真
# ----------------------------
for i in range(n):
    # 初始姿态参数
    V_inj      = V_inj_arr[i]
    theta_s0   = theta_s0_arr[i]
    psi_s0     = psi_s0_arr[i]
    omega_th_s = omega_theta_s_arr[i]
    omega_ps_s = omega_psi_s_arr[i]

    # 计算喷射速度向量（大小：V_inj，方向：inj_dir）
    v_inj = V_inj * inj_dir

    # 初始总速度 = 基流 + 喷射速度
    v0 = base_vel + v_inj
    V0 = np.linalg.norm(v0)

    # 初始航迹角
    dx, dy, dz = v0
    psi_fp0   = np.arctan2(dy, dx)
    theta_fp0 = np.arctan2(dz, np.hypot(dx, dy))

    # 初始状态向量 [V, θ_fp, ψ_fp, θ_s, ψ_s, x, y, z]
    state0 = np.array([
        V0, theta_fp0, psi_fp0,
        theta_s0, psi_s0,
        init_pos[0], init_pos[1], init_pos[2]
    ])

    # 参数元组 (m, g, S, table_idx, ω_θ_s, ω_ψ_s)
    params = (m, g, S, table_idx, omega_th_s, omega_ps_s)

    # RK4 数值积分，返回 shape=(8, nt)
    sol = integrate_rk4(state0, params, t_vec)

    # 提取位置
    coords[i, :, 0] = sol[5, :]  # x (East)
    coords[i, :, 1] = sol[6, :]  # y (Up)
    coords[i, :, 2] = sol[7, :]  # z (South)
    # 存储 V, θ_fp, ψ_fp
    angles[i, :, 0] = sol[0, :]
    angles[i, :, 1] = sol[1, :]
    angles[i, :, 2] = sol[2, :]
    # 计算速度分量
    V_traj     = sol[0, :]
    theta_traj = sol[1, :]
    psi_traj   = sol[2, :]
    theta_s_tr = sol[3, :]
    psi_s_tr   = sol[4, :]
    vels[i, :, 0] = V_traj * np.cos(theta_traj) * np.cos(psi_traj)
    vels[i, :, 1] = V_traj * np.sin(theta_traj)
    vels[i, :, 2] = -V_traj * np.cos(theta_traj) * np.sin(psi_traj)

    # 计算迎角 α 和滚转角 γ
    alpha_traj, gamma_traj = compute_alpha_gamma(theta_traj, psi_traj, theta_s_tr, psi_s_tr)  # :contentReference[oaicite:0]{index=0}
    agams[i, :, 0] = alpha_traj
    agams[i, :, 1] = gamma_traj

    # 计算升力 L 和阻力 D
    # compute_lift_drag 接受二维输入，返回 shape=(1, nt)
    L_arr, D_arr = compute_lift_drag(
        V_traj[np.newaxis, :],
        alpha_traj[np.newaxis, :],
        S, [table_idx],
        a_L=1.0, a_D=1.0, rho=1.205
    )  # :contentReference[oaicite:1]{index=1}
    LD[i, :, 0] = L_arr[0]
    LD[i, :, 1] = D_arr[0]

# ----------------------------
# 可视化：位置
# ----------------------------
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
axes_labels = ['X (East)', 'Y (Up)', 'Z (South)']
for ax, dim in zip(axs, range(3)):
    for i in range(n):
        ax.plot(t_vec, coords[i, :, dim], label=f'Foil {i+1}')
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
        ax.plot(t_vec, vels[i, :, dim], label=f'Foil {i+1}')
    ax.set_ylabel(vel_labels[dim])
    ax.grid(True)
axs[-1].set_xlabel('Time [s]')
axs[0].set_title('Foil Velocities vs. Time')
axs[0].legend(loc='upper right')
plt.tight_layout()
plt.show()

# ----------------------------
# 可视化：Speed, θ_fp, ψ_fp
# ----------------------------
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
angle_labels = ['Speed V (m/s)', 'Flight-path θ_fp (rad)', 'Heading ψ_fp (rad)']
for ax, dim, lbl in zip(axs, range(3), angle_labels):
    for i in range(n):
        ax.plot(t_vec, angles[i, :, dim], label=f'Foil {i+1}')
    ax.set_ylabel(lbl)
    ax.grid(True)
axs[-1].set_xlabel('Time [s]')
axs[0].set_title('Foil Speed and Angles vs. Time')
axs[0].legend(loc='upper right')
plt.tight_layout()
plt.show()


# ----------------------------
# 可视化：迎角 α 和滚转角 γ
# ----------------------------
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
ax = axs[0]
for i in range(n):
    ax.plot(t_vec, agams[i, :, 0], label=f'Foil {i+1}')
ax.set_ylabel('α (rad)')
ax.set_title('Angle of Attack α vs. Time')
ax.grid(True)
ax.legend(loc='upper right')

ax = axs[1]
for i in range(n):
    ax.plot(t_vec, agams[i, :, 1], label=f'Foil {i+1}')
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
    ax.plot(t_vec, LD[i, :, 0], label=f'Foil {i+1}')
ax.set_ylabel('L (N)')
ax.set_title('Lift L vs. Time')
ax.grid(True)
ax.legend(loc='upper right')

ax = axs[1]
for i in range(n):
    ax.plot(t_vec, LD[i, :, 1], label=f'Foil {i+1}')
ax.set_ylabel('D (N)')
ax.set_xlabel('Time [s]')
ax.set_title('Drag D vs. Time')
ax.grid(True)
plt.tight_layout()
plt.show()