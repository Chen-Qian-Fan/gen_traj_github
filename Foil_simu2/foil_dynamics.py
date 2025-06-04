import numpy as np
from init_foil_attitudes import compute_alpha_gamma
from foil_aero_forces import compute_lift_drag

# ------------------------------------------------------------
# 物理常量
# ------------------------------------------------------------
m = 0.00065    # 箔片质量 [kg]
g = 9.81       # 重力加速度 [m/s²]
S = 0.0005     # 箔片投影面积 [m²]


def derivatives(state: np.ndarray, t: float, params: tuple) -> np.ndarray:
    """
    计算当前状态的时间导数 dX/dt。
    输入:
      state: 长度为 8 的向量 [V, θ_fp, ψ_fp, θ_s, ψ_s, x, y, z]
        - V      : 当前速度大小 [m/s]
        - θ_fp   : 航迹俯仰角 (弧度)
        - ψ_fp   : 航向角 (弧度)
        - θ_s    : 箔片自身俯仰姿态角 (弧度)
        - ψ_s    : 箔片自身偏航姿态角 (弧度)
        - x, y, z: 地面坐标系下位置 (East, Up, South) [m]
      t: 当前绝对时间 [s]（仅传递到 compute_alpha_gamma 时使用，可用于时变力场等）
      params: 参数元组 (m, g, S, table_idx, ω_θ_s, ω_ψ_s)
        - m         : 质量 [kg]
        - g         : 重力加速度 [m/s²]
        - S         : 投影面积 [m²]
        - table_idx : 气动力系数查表索引 (整型)
        - ω_θ_s     : 箔片俯仰角速度 [rad/s]
        - ω_ψ_s     : 箔片偏航角速度 [rad/s]

    返回:
      dstate: 长度为 8 的向量，对应 [dV/dt, dθ_fp/dt, dψ_fp/dt, dθ_s/dt, dψ_s/dt, dx/dt, dy/dt, dz/dt]
        - dV/dt       : 速度变化率
        - dθ_fp/dt    : 航迹俯仰角变化率
        - dψ_fp/dt    : 航向角变化率
        - dθ_s/dt, dψ_s/dt: 箔片自身姿态角变化率
        - dx/dt, dy/dt, dz/dt: 算得的地面速度分量
    备注:
      1. 为防止数值出现 NaN 或 Inf，对可能的非法值做了 clip/替换处理；
      2. 将所有三角函数的输入限制在合法区间；对分母增加 eps 保护，避免除以 0；
      3. 以 East-Up-South 坐标系作为地面坐标，x->东, y->升, z->南。
    """
    # ----------------------------
    # 1. 检查并修复非法输入
    # ----------------------------
    # 如果 state 中包含 NaN 或 Inf，就将其替换为一个小正数 eps。
    if not np.all(np.isfinite(state)):
        state = np.where(np.isfinite(state), state, 1e-8)

    # 解包状态量
    V, theta_fp, psi_fp, theta_s, psi_s, xg, yg, zg = state
    m_, g_, S_, table_idx, omega_theta_s, omega_psi_s = params

    # ----------------------------
    # 2. 箔片自身姿态角变化率（燃烧充分阶段假设角速度恒定）
    # ----------------------------
    dtheta_s_dt = omega_theta_s
    dpsi_s_dt   = omega_psi_s

    # ----------------------------
    # 3. 计算迎角 α 和滚转角 γ
    # ----------------------------
    # compute_alpha_gamma 内部会对点积 / 夹角进行裁剪，确保传入 arccos 的值在 [-1,1]
    alpha, gamma = compute_alpha_gamma(theta_fp, psi_fp, theta_s, psi_s)

    # ----------------------------
    # 4. 使用当前速度 V 和迎角 α 查表获取升力 L、阻力 D
    # ----------------------------
    # 先保护速度，确保传给 compute_lift_drag 的 V 不为零或负数
    V_safe = max(V, 1e-8)
    V_arr     = np.atleast_2d(V_safe)    # 形状 (1,1)
    alpha_arr = np.atleast_2d(alpha)     # 形状 (1,1)
    # 计算气动力系数并求升力、阻力
    L_arr, D_arr = compute_lift_drag(
        V_arr, alpha_arr, S_, [table_idx],
        a_L=1.0, a_D=1.0, rho=1.205
    )
    L = float(L_arr)  # 提取标量
    D = float(D_arr)

    # ----------------------------
    # 5. 计算运动方程导数 dV/dt, dθ_fp/dt, dψ_fp/dt
    # ----------------------------
    # 为避免除以 0，对分母做 eps 保护
    eps = 1e-8
    cos_theta_fp = np.cos(theta_fp)
    cos_theta_safe = cos_theta_fp if abs(cos_theta_fp) > eps else eps

    # 5.1 dV/dt = (-D - m*g*sin(theta_fp)) / m
    dV_dt = (-D - m_ * g_ * np.sin(theta_fp)) / m_

    # 5.2 dθ_fp/dt = [L*cos(gamma) - m*g*cos(theta_fp)] / (m * V_safe)
    dtheta_fp_dt = (L * np.cos(gamma) - m_ * g_ * np.cos(theta_fp)) / (m_ * V_safe)

    # 5.3 dψ_fp/dt = -L*sin(gamma) / [m * V_safe * cos(theta_fp_safe)]
    dpsi_fp_dt = (-L * np.sin(gamma)) / (m_ * V_safe * cos_theta_safe)

    # ----------------------------
    # 6. 运动学：地面坐标系 (East, Up, South) 下的速度分量
    #    dx/dt = V * cos(theta_fp) * cos(psi_fp)
    #    dy/dt = V * sin(theta_fp)
    #    dz/dt = -V * cos(theta_fp) * sin(psi_fp)
    # ----------------------------
    dxg_dt = V * cos_theta_fp * np.cos(psi_fp)
    dyg_dt = V * np.sin(theta_fp)
    dzg_dt = -V * cos_theta_fp * np.sin(psi_fp)

    # 返回导数向量
    dstate = np.array([
        dV_dt,
        dtheta_fp_dt,
        dpsi_fp_dt,
        dtheta_s_dt,
        dpsi_s_dt,
        dxg_dt,
        dyg_dt,
        dzg_dt
    ])

    # 再次检查并修复可能的 NaN/Inf
    if not np.all(np.isfinite(dstate)):
        dstate = np.where(np.isfinite(dstate), dstate, 0.0)

    return dstate


def integrate_euler(initial_state: np.ndarray,
                    params: tuple,
                    t_vec: np.ndarray) -> np.ndarray:
    """
    用显式欧拉（RK1）方法来积分 8 维微分方程。
    输入:
      initial_state: shape (8,) 的初始状态向量
      params       : 同 derivatives 的参数元组
      t_vec        : 1D 时间数组，形如 [0, dt, 2*dt, ..., T_total]
    输出:
      state_traj: shape (8, len(t_vec))，每一列是对应时刻下的状态向量
    实现思路:
      对于每个时间步 k = 0..(nt-2):
        - t_k = t_vec[k]
        - X_k = state_traj[:, k]
        - 先用 derivatives(X_k, t_k, params) 计算 dX
        - 令 X_{k+1} = X_k + dX * (t_vec[k+1] - t_k)
        - 如果 X_{k+1} 中出现 NaN/Inf，就回退到 X_k 保持不变
    备注:
      1. 相比 RK4，显式欧拉只在每步调用一次 derivatives，从而速度大幅提升；
         但全局误差为 O(dt)，要求 dt 足够小才能保证精度可接受；
      2. 如果某一步预测出 X_{k+1} 非有限，将其等于 X_k，相当于“保持不动”。
    """
    nt = len(t_vec)
    state = np.zeros((8, nt))
    # 1. 初始化第 0 列为给定初始状态
    state[:, 0] = np.where(np.isfinite(initial_state), initial_state, 1e-8)

    # 2. 逐步前推
    for k in range(nt - 1):
        t_k = t_vec[k]
        dt  = t_vec[k + 1] - t_k
        X_k = state[:, k].copy()

        # 2.1 计算 dX = f(X_k, t_k)
        dX = derivatives(X_k, t_k, params)

        # 2.2 用欧拉公式更新
        X_next = X_k + dX * dt

        # 2.3 如果出现非有限值，则退回 X_k
        if not np.all(np.isfinite(X_next)):
            X_next = X_k.copy()

        # 2.4 存入第 k+1 列
        state[:, k + 1] = X_next

    return state

if __name__ == "__main__":

    # Example for one foil
    cond = generate_foil_initial_conditions(count=1)
    V0            = cond['V'][0]
    theta_s0      = cond['theta_s0'][0]
    psi_s0        = cond['psi_s0'][0]
    omega_theta_s = cond['omega_theta_s'][0]
    omega_psi_s   = cond['omega_psi_s'][0]
    direction     = cond['direction']

    # Compute initial flight-path angles
    dx, dy, dz = direction
    psi_fp0   = np.arctan2(dy, dx)                # heading: east=0, north=π/2
    theta_fp0 = np.arctan2(dz, np.hypot(dx, dy))  # elevation

    # Initial state: V, θ_fp, ψ_fp, θ_s, ψ_s, xg, yg, zg
    initial_state = np.array([
        V0,
        theta_fp0,
        psi_fp0,
        theta_s0,
        psi_s0,
        0.0, 0.0, 0.0
    ])

    # Table index and params
    table_idx = 0
    params = (
        m, g, S,
        table_idx,
        omega_theta_s,
        omega_psi_s
    )

    # Time vector
    t_vec = np.linspace(0.0, 0.5, 101)

    # Integrate dynamics
    res = integrate_rk4(initial_state, params, t_vec)
    # Unpack trajectories
    V_traj, theta_fp_traj, psi_fp_traj, \
    theta_s_traj, psi_s_traj, \
    xg_traj, yg_traj, zg_traj = res

    # Compute angle of attack α over time
    alpha_traj, _ = compute_alpha_gamma(
        theta_fp_traj, psi_fp_traj,
        theta_s_traj, psi_s_traj
    )

        # Plot α(t)
    plt.figure()
    plt.plot(t_vec, alpha_traj, label='α (angle of attack)')
    plt.xlabel('Time [s]')
    plt.ylabel('Angle of Attack α [rad]')
    plt.title('Angle of Attack vs Time')
    plt.grid(True)
    plt.legend()

    # Plot Position in XYZ coordinate system
    plt.figure()
    plt.plot(t_vec, xg_traj, label='X (East)')
    plt.plot(t_vec, yg_traj, label='Y (Up)')
    plt.plot(t_vec, zg_traj, label='Z (South)')
    plt.xlabel('Time [s]')
    plt.ylabel('Position [m]')
    plt.title('Position in XYZ Coordinate System')
    plt.legend()
    plt.grid(True)

    # Plot Velocity components in XYZ
    vel_x = V_traj * np.cos(theta_fp_traj) * np.cos(psi_fp_traj)
    vel_y = V_traj * np.sin(theta_fp_traj)
    vel_z = -V_traj * np.cos(theta_fp_traj) * np.sin(psi_fp_traj)
    plt.figure()
    plt.plot(t_vec, vel_x, label='Vx (East)')
    plt.plot(t_vec, vel_y, label='Vy (Up)')
    plt.plot(t_vec, vel_z, label='Vz (South)')
    plt.xlabel('Time [s]')
    plt.ylabel('Velocity [m/s]')
    plt.title('Velocity Components in XYZ')
    plt.legend()
    plt.grid(True)

    plt.show()
