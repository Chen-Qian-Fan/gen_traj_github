import numpy as np
import matplotlib.pyplot as plt
from simulate_trajectory import simulate_trajectory  # 新增导入

# ===== 图像仿真脚本版本 v3.1 =====
# 特性：
# - 相机俯仰角以水平为0度基准，向上为正，向下为负
# - 图像顶部 v=0 对应视场上缘（角度大），底部 v=H-1 对应视场下缘（角度小）
# - 固定视场角建模，不使用焦距
# ===================================

def construct_camera_matrix_with_pitch(tgt_angle, tgt_dist=1.0):
    """
    构造相机坐标系（以水平为 0 度，向上为正，向下为负）

    参数:
        tgt_angle: 目标方向角（度），水平为0，向上为正，向下为负
        tgt_dist: 距离，单位km

    返回:
        R: 相机旋转矩阵
        z_vec: 目标方向向量（长度为 tgt_dist）
    """
    theta_rad = np.radians(tgt_angle)
    z_cam = np.array([0, -np.cos(theta_rad), np.sin(theta_rad)])
    z_cam /= np.linalg.norm(z_cam)
    z_vec = z_cam * tgt_dist

    up = np.array([0, 0, 1])
    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)

    R = np.stack([x_cam, y_cam, z_cam], axis=1)
    return R, z_vec

def simulate_far_target_image(A_km, B_km, tgt_angle=0, fov_deg=3, width=256, height=256):
    """
    仿真目标图像（俯仰角以水平为基准，图像顶部为视场上缘）

    参数:
        A_km: 相机位置
        B_km: 目标位置
        tgt_angle: 相机朝向角度（以水平为0度）
        fov_deg: 视场角（默认3度）
        width, height: 图像尺寸
    """
    R, _ = construct_camera_matrix_with_pitch(tgt_angle)
    B_rel = B_km - A_km
    B_cam = R.T @ B_rel
    x_c, y_c, z_c = B_cam

    if z_c <= 0:
        print("Target is behind the camera.")
        return

    half_angle_rad = np.radians(fov_deg / 2)
    scale = (width / 2) / np.tan(half_angle_rad)

    u = scale * (x_c / z_c) + width / 2
    v = -scale * (y_c / z_c) + height / 2  # 👈 关键修正：让图像顶部对应角度大

    u_pix = int(round(u))
    v_pix = int(round(v))

    image = np.zeros((height, width), dtype=np.uint8)
    for i in range(-1, 2):
        for j in range(-1, 2):
            if 0 <= v_pix + i < height and 0 <= u_pix + j < width:
                image[v_pix + i, u_pix + j] = 255

    distance_km = np.linalg.norm(B_km - A_km)

    plt.imshow(image, cmap='gray')
    plt.title(f'Image Simulation v3.1 (cam angle = {tgt_angle}° from horizontal)')
    plt.xlabel('Pixel (u)')
    plt.ylabel('Pixel (v)')
    plt.text(10, 20, f'Distance = {distance_km:.2f} km', color='white',
             fontsize=9, bbox=dict(facecolor='black', alpha=0.6))
    plt.axis('on')
    plt.show()

def main():
    fov = 3                              # 视场角
    A_km = np.array([0.0, 0.0, 0.0])   # 相机位置（单位：km）
    cam_angle = -30                   # 相机向下30°
    tgt_angle = -30                   # 目标比相机视线更向下2°
    tgt_dist = 1.2                    # 目标距离
    acc = [0.00, 0.1, -0.00]             # 示例加速度（单位 km/s²，向下加速）

    R, z_vec = construct_camera_matrix_with_pitch(tgt_angle, tgt_dist)
    B_km = A_km + z_vec               # 目标在视线方向上

    #simulate_far_target_image(A_km, B_km, tgt_angle=cam_angle)

    trajectory = simulate_trajectory(B_km, acc, dt=0.2, n_steps=5)

    for i, B_km in enumerate(trajectory):
        print(f"Frame {i:03d}: Target at {B_km}")
        simulate_far_target_image(A_km, B_km, tgt_angle=cam_angle, fov_deg=fov, width=256, height=256)

main()
