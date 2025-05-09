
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
def plot_3d(out_df, traj, t_start, t_end, out_dir):
    """
    三维绘图，只显示 [t_start, t_end] 时间段内的数据，并保存到指定目录。
    - out_df: decoy DataFrame，含 ['decoy_id','Time','East','North','Up']
    - traj: 原始飞机轨迹 DataFrame，含 ['Time','East','North','Up']
    - out_dir: 输出目录路径字符串
    """
    # 过滤飞机轨迹
    mask_air = (traj['Time'] >= t_start) & (traj['Time'] <= t_end)
    E_air_f = traj.loc[mask_air, 'East'].values
    N_air_f = traj.loc[mask_air, 'North'].values
    U_air_f = traj.loc[mask_air, 'Up'].values

    # 过滤干扰弹轨迹
    df_f = out_df[(out_df['Time'] >= t_start) & (out_df['Time'] <= t_end)]

    # 开始绘图
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(E_air_f, N_air_f, U_air_f, 'k-', label='Aircraft')

    for decoy_id, group in df_f.groupby('decoy_id'):
        ax.plot(group['East'], group['North'], group['Up'], '-', label=f'Decoy {decoy_id}')
        # 标注发射点（如果在窗口内）
        pt = group.iloc[0]
        ax.scatter(pt['East'], pt['North'], pt['Up'], s=60, marker='o',
                   label=f'Launch {decoy_id}')

    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_zlabel('Up (m)')
    ax.set_title(f'3D Trajectories [{t_start}s to {t_end}s]')
    ax.legend(loc='best')
    plt.tight_layout()

    # 保存到指定目录
    filename = f'trajectory_3d_{t_start:.1f}_{t_end:.1f}.png'
    save_path = os.path.join(out_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.show()
