import numpy as np
import numpy as np

def generate_level_turn_segment(ny_max=3.0, duration=300, transition=100, direction="right"):
    """
    生成一个保持海拔不变的水平转弯航迹段，可选左转或右转。

    参数：
        ny_max (float): 转弯段的最大法向过载（例如 3.0）
        duration (int): 保持转弯的时间步数（单位：帧）
        transition (int): 过渡帧数，ny从1.0逐步过渡到ny_max
        direction (str): 转向方向，"right" 表示右转，"left" 表示左转

    返回：
        control_inputs_segment (ndarray): shape=(duration + 2 * transition, 3)
            每行格式：[gamma_s, ny, nx]，其中 gamma_s 的正负决定左右转
    """
    # 根据 direction 确定符号：右转 sign=+1，左转 sign=-1
    if direction.lower() == "left":
        sign = -1.0
    else:
        sign = +1.0

    # === 过渡段（转入）：ny 从 1.0 → ny_max
    ny_in = np.linspace(1.0, ny_max, transition)
    # 滚转角（带符号）：右转为正，左转为负
    gamma_in = sign * np.arccos(1.0 / ny_in)
    # 侧向过载 n_x 始终为 0（水平转弯只关心法向过载 n_y）
    nx_in = np.zeros_like(ny_in)

    # === 恒定转弯段：ny 保持 ny_max
    ny_main = np.full(duration, ny_max)
    gamma_main_val = sign * np.arccos(1.0 / ny_max)
    gamma_main = np.full(duration, gamma_main_val)
    nx_main = np.zeros_like(ny_main)

    # === 过渡段（转出）：ny 从 ny_max → 1.0
    ny_out = np.linspace(ny_max, 1.0, transition)
    gamma_out = sign * np.arccos(1.0 / ny_out)
    nx_out = np.zeros_like(ny_out)

    # === 拼接所有阶段
    gamma_s = np.concatenate([gamma_in, gamma_main, gamma_out])
    ny = np.concatenate([ny_in, ny_main, ny_out])
    nx = np.concatenate([nx_in, nx_main, nx_out])

    control_inputs_segment = np.vstack((gamma_s, ny, nx)).T
    return control_inputs_segment


def generate_pitch_up_segment(ny_max=2.0, duration=300, transition=100):
    """
    生成一个飞机拉升动作的航迹段（通过增加法向过载 ny 实现仰角上升）。

    参数：
        ny_max (float): 最大法向过载（建议 1.5 ~ 3.0，用于拉头）
        duration (int): 保持抬头状态的帧数
        transition (int): 上升/回落的过渡段帧数

    返回：
        control_inputs_segment (ndarray): shape=(duration + 2*transition, 3)
        每行格式为 [gamma_s, ny, nx]
    """
    # === Transition in: ny 从 1.0 → ny_max
    ny_in = np.linspace(1.0, ny_max, transition)
    ny_main = np.full(duration, ny_max)
    ny_out = np.linspace(ny_max, 1.0, transition)

    # === gamma_s = 0（不滚转），nx = 1.0（恒速）
    gamma_s = np.zeros(duration + 2 * transition)
    nx = np.ones(duration + 2 * transition)
    ny = np.concatenate([ny_in, ny_main, ny_out])

    control_inputs_segment = np.vstack((gamma_s, ny, nx)).T
    return control_inputs_segment

def generate_dive_segment(ny_min=0.7, duration=300, transition=100):
    """
    生成一个俯冲动作的航迹段（通过降低法向过载 ny 实现俯仰角下降）。

    参数：
        ny_min (float): 最小法向过载（建议 0.6 ~ 0.9，用于控制下压幅度）
        duration (int): 保持俯冲状态的帧数
        transition (int): 进入和回到平飞的过渡帧数

    返回：
        control_inputs_segment (ndarray): shape=(duration + 2*transition, 3)
        每行格式为 [gamma_s, ny, nx]
    """
    # === Transition in: ny 从 1.0 → ny_min
    ny_in = np.linspace(1.0, ny_min, transition)
    ny_main = np.full(duration, ny_min)
    ny_out = np.linspace(ny_min, 1.0, transition)

    # === gamma_s = 0（无滚转），nx = 1.0（恒速）
    gamma_s = np.zeros(duration + 2 * transition)
    nx = np.ones(duration + 2 * transition)
    ny = np.concatenate([ny_in, ny_main, ny_out])

    control_inputs_segment = np.vstack((gamma_s, ny, nx)).T
    return control_inputs_segment
