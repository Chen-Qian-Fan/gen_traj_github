import numpy as np
from aircraft_turn_genetation import generate_level_turn_segment, generate_pitch_up_segment, generate_dive_segment
from flight_attitude_calc import simulate_with_attitude, plot_enu_trajectory, plot_attitude,save_position_trajectory, save_full_trajectory

if __name__ == "__main__":
    from pathlib import Path
    dt = 0.01
    init_pos = (0.0, 0.0, 1000.0)  # 起始高度
    turn_segment = generate_level_turn_segment(ny_max=3, duration=400, transition=100, direction="left")    #最大过载的转弯航迹
    #turn_segment = generate_level_turn_segment(ny_max=2.8, duration=900, transition=100, direction="left")    #最大过载的转弯航迹
    pitch_segment = generate_pitch_up_segment(ny_max=5.8, duration=600, transition=100)      #最大过载的拉升航迹
    dive_down = generate_dive_segment(ny_min=-5.8, duration=1500, transition=100)             #最大过载俯冲航迹
    straight = np.tile([[0.0, 1.0, 0.0]], (200, 1))  # 匀速直飞段
    straight2 = np.tile([[0.0, 1.0, 0.0]], (1200, 1))  # 匀速直飞段
    #trajectory = np.vstack([straight, dive_down, straight])  # 总轨迹拼接 俯冲
    trajectory = np.vstack([straight, straight2, straight2])  # 总轨迹拼接 转弯
    #trajectory = np.vstack([straight, pitch_segment, straight])  # 总轨迹拼接 抬头
    np.savetxt("control_inputs.txt", trajectory, header="gamma_s(rad) ny(nx) nx", fmt="%.6f") #保存飞机过载参数

    vel, acc, pos, att = simulate_with_attitude(
        trajectory,
        dt=0.01,
        init_pos=(0.0, 0.0, 10.0),
        init_speed=100.0,
        init_pitch=0.0,
        init_heading=0.0
    )

    plot_enu_trajectory(pos)
    #save_position_trajectory(pos)
    plot_attitude(att, dt=0.01)
    save_full_trajectory(pos, vel, att, dt=0.01, filename="aircraft_full_trajectory.txt")

