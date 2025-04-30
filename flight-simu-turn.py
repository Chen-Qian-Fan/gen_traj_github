import numpy as np
from aircraft_attitude_calc import compute_attitude_from_controls
from aircraft_attitude_calc import simulate_from_attitude

def generate_control_inputs(steps, dt):
    phase1, trans1, phase2, trans2, phase3 = 500, 50, 500, 50, 500
    total = phase1 + trans1 + phase2 + trans2 + phase3

    gamma_s = np.zeros(total)
    ny = np.ones(total)
    nx = np.zeros(total)

    gamma_s[phase1:phase1+trans1] = np.linspace(0.0, -np.arccos(1.0/3.0), trans1)
    ny[phase1:phase1+trans1] = np.linspace(1.0, 3.0, trans1)

    gamma_s[phase1+trans1:phase1+trans1+phase2] = -np.arccos(1.0/3.0)
    ny[phase1+trans1:phase1+trans1+phase2] = 3.0

    gamma_s[phase1+trans1+phase2:phase1+trans1+phase2+trans2] = np.linspace(-np.arccos(1.0/3.0), 0.0, trans2)
    ny[phase1+trans1+phase2:phase1+trans1+phase2+trans2] = 3.0

    ny[-phase3:] = 3.0

    control_inputs = np.vstack((gamma_s, ny, nx)).T
    np.savetxt("control_inputs.txt", control_inputs, header="gamma_s(rad) ny(nx) nx", fmt="%.6f")
    return control_inputs

if __name__ == "__main__":
    dt = 0.01
    steps = 1600
    init_pos = (0.0, 0.0, 1000.0)  # 飞机起始位置

    control_inputs = generate_control_inputs(steps, dt) #生成了过载的数组
    attitude = compute_attitude_from_controls(control_inputs, dt) #根据过载的数组生成姿态
    simulate_from_attitude(attitude, dt, init_pos=init_pos) #根据姿态和初始位置绘制航迹
