
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import numpy as np
import os

sim_duration = 20.0  # 每枚弹仿真时长（s）
dt_save = 0.01  # 数据保存时间步长
# 物理常数与干扰弹参数
g = 9.80665  # 重力加速度（m/s^2）
rho = 1.225  # 空气密度（kg/m^3）
C_d = 0.75  # 阻力系数（假定）
A = 0.01  # 弹体迎风面积（m^2）
m0 = 0.5  # 干扰弹初始质量（kg）
mdot = 0.0  # 燃烧质量消耗率（kg/s），若无燃烧可设为0
def R_x(phi):
    return np.array([
        [1,           0,            0],
        [0,  np.cos(phi), -np.sin(phi)],
        [0,  np.sin(phi),  np.cos(phi)],
    ])

def R_y(theta):
    return np.array([
        [ np.cos(theta), 0, np.sin(theta)],
        [             0, 1,           0],
        [-np.sin(theta), 0, np.cos(theta)],
    ])

def R_z(psi):
    return np.array([
        [ np.cos(psi), -np.sin(psi), 0],
        [ np.sin(psi),  np.cos(psi), 0],
        [           0,            0, 1],
    ])

def decoy_dynamics(t, y):
    """
    干扰弹动力学 ODE:
    y = [x, y, z, vx, vy, vz]
    """
    x, y_pos, z, vx, vy, vz = y
    v = np.array([vx, vy, vz])
    speed = np.linalg.norm(v) + 1e-8
    # 空气阻力
    F_drag = 0.5 * C_d * rho * A * speed ** 2
    a_drag = -F_drag / (m0 - mdot * t) * (v / speed)
    # 重力加速度向量
    a_grav = np.array([0.0, 0.0, -g])
    ax, ay, az = a_drag + a_grav
    return [vx, vy, vz, ax, ay, az]


def simulate_one_decoy(t0, r0, v0):
    """从 t0 时刻开始仿真一枚干扰弹，返回时间和位置数组。"""
    y0 = [r0[0], r0[1], r0[2], v0[0], v0[1], v0[2]]
    t_span = (0.0, sim_duration)
    # —— 下面一行修改 ——
    num_steps = int(sim_duration / dt_save) + 1
    t_eval = np.linspace(0.0, sim_duration, num_steps)
    sol = solve_ivp(decoy_dynamics, t_span, y0, t_eval=t_eval, rtol=1e-6)
    # —— 其余保持不变 ——
    times = sol.t + t0
    positions = sol.y[:3].T
    return times, positions
# AMMO_core.py 中，修改后的 plot_3d
def plot_3d(out_df, traj, out_dir, foil_params):
    """
    - out_df: DataFrame，列 ['decoy_id','Time','East','North','Up']
    - traj:   DataFrame，列 ['Time','East','North','Up']
    - out_dir: 输出目录
    - foil_params: [(t_launch, dir_body, n_eject), …]
    """

    # 1) 从 out_df 里找每个 decoy 的首次出现时间（也就是各干扰弹的发射时间）
    #    out_df.groupby('decoy_id')['Time'].min() 会返回一个 Series，
    #    index 是 decoy_id，value 是该 decoy 最早的 Time。
    decoy_starts = out_df.groupby('decoy_id')['Time'].min()
    earliest_decoy = decoy_starts.min()
    latest_decoy   = decoy_starts.max()

    # 2) 从 foil_params 提取所有 t_launch
    foil_times = [fp[0] for fp in foil_params]  # 例如 fp = (t_launch, dir_body, n_eject)
    if foil_times:
        earliest_foil = min(foil_times)
        latest_foil   = max(foil_times)
    else:
        # 如果没有 foil_params，就让它们取一个不影响范围的默认值
        earliest_foil = float('inf')
        latest_foil   = float('-inf')

    # 3) 计算最终的 t_start, t_end
    #    要让 t_start 比最早发射（干扰弹或foil）提前 1 秒，
    #    t_end 比最晚发射（干扰弹或foil）晚 3 秒
    t_start = min(earliest_decoy, earliest_foil) - 1.0
    t_end   = max(latest_decoy,   latest_foil)   + 2.0

    # 4) 加一下保护：
    t_start = max(t_start, 0.0)

    # 接下来就像原来一样，用 t_start / t_end 先过滤 DataFrame，再画图
    mask_air = (traj['Time'] >= t_start) & (traj['Time'] <= t_end)
    E_air_f  = traj.loc[mask_air, 'East'].values
    N_air_f  = traj.loc[mask_air, 'North'].values
    U_air_f  = traj.loc[mask_air, 'Up'].values

    df_f = out_df[(out_df['Time'] >= t_start) & (out_df['Time'] <= t_end)]

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')

    # 5) 画飞机轨迹
    ax.plot(E_air_f, N_air_f, U_air_f, 'k-', label='Aircraft')

    # 6) 画所有干扰弹
    decoy_cnt = 1
    for decoy_id, group in df_f.groupby('decoy_id'):
        ax.plot(group['East'], group['North'], group['Up'], '-')
        # 标注该干扰弹的发射点
        pt = group.iloc[0]
        ax.scatter(pt['East'], pt['North'], pt['Up'], s=60, marker='o', color='red')
        decoy_cnt += 1

    # 7) 在飞机轨迹上对每个 foil 的 t_launch 加标记和文字
    for (t_launch, dir_body, n_eject) in foil_params:
        # 7.1 找 traj DataFrame 里最接近 t_launch 的行
        idx_closest = (traj['Time'] - t_launch).abs().idxmin()
        row_closest = traj.loc[idx_closest]
        x0, y0, z0 = row_closest['East'], row_closest['North'], row_closest['Up']

        # 7.2 如果该 t_launch 在 [t_start, t_end] 范围内，就画
        if t_start <= t_launch <= t_end:
            ax.scatter(x0, y0, z0, s=100, c='blue', marker='X')

    # 8) 设置标签、图例、保存
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_zlabel('Up (m)')
    ax.set_title(f'3D Trajectories [{t_start:.1f}s to {t_end:.1f}s]')

    ax.legend(loc='best')
    plt.tight_layout()

    save_name = f'trajectory_3d_{t_start:.1f}_{t_end:.1f}.png'
    save_path = os.path.join(out_dir, save_name)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"3D 图已保存到: {save_path}")
