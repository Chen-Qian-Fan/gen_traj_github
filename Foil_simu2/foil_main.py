import numpy as np
import matplotlib.pyplot as plt
from init_foil_attitudes import generate_foil_initial_conditions, compute_fullburn_attitude, compute_alpha_gamma

def main():
    # 1. 参数
    count = 10
    t_max = 0.5    # 模拟总时长 [s]
    dt    = 0.01   # 时间步长 [s]
    t_vec = np.arange(0.0, t_max + dt, dt)

    # 2. 生成初始条件
    cond = generate_foil_initial_conditions(count=count)
    theta_s0      = cond['theta_s0']
    psi_s0        = cond['psi_s0']
    omega_theta_s = cond['omega_theta_s']
    omega_psi_s   = cond['omega_psi_s']
    direction     = cond['direction']

    # 3. 计算恒定航迹角 θ, ψ（假设方向不变）
    dx, dy, dz = direction
    psi0   = np.arctan2(dx, dy)                                 # 航向角 ψ0
    theta0 = np.arctan2(dz, np.hypot(dx, dy))                   # 航迹仰角 θ0
    theta  = np.full_like(t_vec, theta0)
    psi    = np.full_like(t_vec, psi0)

    # 4. 预分配结果数组
    alpha_traj = np.zeros((count, t_vec.size))
    gamma_traj = np.zeros((count, t_vec.size))

    # 5. 计算每个箔片的 θs(t), ψs(t) → α(t), γ(t)
    for i in range(count):
        th_s, ps_s = compute_fullburn_attitude(
            theta_s0[i], psi_s0[i],
            omega_theta_s[i], omega_psi_s[i],
            t_vec
        )
        alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(
            theta, psi,
            th_s, ps_s
        )

    # 6. 绘图：所有箔片的 α 曲线
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, alpha_traj[i], label=f'foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Angle of Attack α [rad]')
    plt.title('Foil α(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

    # 7. 绘图：所有箔片的 γ 曲线
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, gamma_traj[i], label=f'foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Roll Angle γ [rad]')
    plt.title('Foil γ(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
