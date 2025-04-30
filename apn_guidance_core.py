import numpy as np
def apn_guidance_step(A_pos, A_vel, B_pos, B_vel, B_acc, dt, N, Ka):
    """
    使用动态APN导引律进行单步位置更新（Augmented Proportional Navigation with Dynamic Switching）
    """
    next_B_vel = B_vel + B_acc * dt
    next_B_pos = B_pos + B_vel * dt + 0.5 * B_acc * dt**2

    d_vec = B_pos - A_pos
    d_norm = np.linalg.norm(d_vec)
    if d_norm < 1e-6:
        raise ValueError("导引体与目标位置过近，无法计算视线角速度。")

    d_unit = d_vec / d_norm
    V_rel = B_vel - A_vel

    V_c = -np.dot(V_rel, d_unit)
    lambda_dot = np.cross(d_vec, V_rel) / (d_norm**2)

    a_A = N * V_c * lambda_dot + Ka * (B_acc - np.dot(B_acc, d_unit) * d_unit)

    next_A_vel = A_vel + a_A * dt
    next_A_pos = A_pos + A_vel * dt + 0.5 * a_A * dt**2

    return next_A_pos, next_A_vel, next_B_pos, next_B_vel, V_c

def interpolate_parameter(d_current, d_switch_start, d_switch_end, param_far, param_near):
    if d_current > d_switch_start:
        return param_far
    elif d_current < d_switch_end:
        return param_near
    else:
        ratio = (d_switch_start - d_current) / (d_switch_start - d_switch_end)
        return param_far + ratio * (param_near - param_far)
