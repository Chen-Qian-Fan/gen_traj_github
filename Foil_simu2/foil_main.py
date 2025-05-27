import numpy as np
import matplotlib.pyplot as plt
from init_foil_attitudes import generate_foil_initial_conditions, compute_fullburn_attitude, compute_alpha_gamma
from foil_aero_forces import choose_tables, compute_lift_drag

def main():
    count = 10
    t_max = 0.5; dt = 0.01
    t_vec = np.arange(0.0, t_max + dt, dt)

    # 2. 初始条件 + 查表索引
    cond       = generate_foil_initial_conditions(count=count)
    theta_s0   = cond['theta_s0']
    psi_s0     = cond['psi_s0']
    omega_ts   = cond['omega_theta_s']
    omega_ps   = cond['omega_psi_s']
    direction  = cond['direction']
    V0         = cond['V']
    table_idx  = choose_tables(count)

    # 3. 假设恒定航迹角
    dx, dy, dz = direction
    psi0       = np.arctan2(dx, dy)
    theta0     = np.arctan2(dz, np.hypot(dx, dy))
    theta      = np.full_like(t_vec, theta0)
    psi        = np.full_like(t_vec, psi0)

    # 4. 预分配
    alpha_traj = np.zeros((count, t_vec.size))
    gamma_traj = np.zeros((count, t_vec.size))
    L_traj     = np.zeros((count, t_vec.size))
    D_traj     = np.zeros((count, t_vec.size))

    # 5. 主循环：姿态→迎角/滚转→升力/阻力
    for i in range(count):
        th_s, ps_s = compute_fullburn_attitude(theta_s0[i], psi_s0[i],
                                               omega_ts[i], omega_ps[i],
                                               t_vec)
        alpha_traj[i], gamma_traj[i] = compute_alpha_gamma(theta, psi, th_s, ps_s)

        V_arr = np.full_like(t_vec, V0[i])
        L_traj[i], D_traj[i] = compute_lift_drag(
            V_arr,
            alpha_traj[i],
            S=0.02,
            table_idx=[table_idx[i]],
            a_L=1.0,
            a_D=1.0
        )

    # 6-7. 绘制 α, γ 同前略...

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

    # 8. 绘制 L
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, L_traj[i], label=f'foil {i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('Lift L [N]')
    plt.title('Foil L(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small'); plt.grid(True)
    plt.show()

    # 9. 绘制 D
    plt.figure()
    for i in range(count):
        plt.plot(t_vec, D_traj[i], label=f'foil {i+1}')
    plt.xlabel('Time [s]'); plt.ylabel('Drag D [N]')
    plt.title('Foil D(t) over 0.5 s')
    plt.legend(loc='upper right', ncol=2, fontsize='small'); plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
