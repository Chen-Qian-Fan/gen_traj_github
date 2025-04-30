import numpy as np
from aircraft_attitude_calc import compute_attitude_from_controls
from aircraft_attitude_calc import simulate_from_attitude
from aircraft_turn_genetation import generate_level_turn_segment, generate_pitch_up_segment, generate_dive_segment


if __name__ == "__main__":
    from pathlib import Path
    dt = 0.01
    init_pos = (0.0, 0.0, 1000.0)  # 起始高度
    #turn_segment = generate_level_turn_segment(ny_max=9.0, duration=300, transition=100)    #最大过载的转弯航迹
    #pitch_segment = generate_pitch_up_segment(ny_max=3.0, duration=300, transition=100)      #最大过载的拉升航迹
    dive_down = generate_dive_segment(ny_min=0.7, duration=300, transition=100)             #最大过载俯冲航迹
    straight = np.tile([[0.0, 1.0, 0.0]], (300, 1))  # 匀速直飞段
    trajectory = np.vstack([straight, dive_down, straight])  # 总轨迹拼接
    np.savetxt("control_inputs.txt", trajectory, header="gamma_s(rad) ny(nx) nx", fmt="%.6f") #保存飞机过载参数

    attitude = compute_attitude_from_controls(trajectory, dt)   #存飞机姿态
    simulate_from_attitude(attitude, dt, init_pos=init_pos)     #存飞机位置
