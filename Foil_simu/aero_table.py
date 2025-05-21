import numpy as np

__all__ = ["load_aero_table", "lookup_coeff", "lookup_all"]

def load_aero_table():
    """
    返回两组 (alpha, C_L, C_D) 查表数组（angle 单位：rad 或 deg 任选一致）。
    这里数据为占位示例，请替换为表 3 中的实际数值。
    """
    # 第一组系数（示例）
    alpha1 = np.deg2rad(np.array([0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90]))
    CL1    = np.array([0, 0.4, 0.8, 1.0, 1.0, 0.9, 0.9, 0.7, 0.5, 0.3, 0])
    CD1    = np.array([0, 0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.3, 1.5, 1.7, 1.9])

    # 第二组系数（示例）
    alpha2 = np.deg2rad(np.array([0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90]))
    CL2    = np.array([0, 0.3, 0.4, 0.3, 0, -0.2, -0.3, -0.15, 0, 0.1, 0])
    CD2    = np.array([0, 0, 0.15, 0.16, 0, -0.2, -0.4, -0.3, 0.03, 0.6, 1])

    return [
        (alpha1, CL1, CD1),
        (alpha2, CL2, CD2),
    ]

def lookup_coeff(alpha_rad, table):
    """
    在单组查表中对 alpha 做线性插值，返回 (C_L, C_D)。
    alpha_rad: 待查的迎角（弧度）
    table: (alpha_array, CL_array, CD_array)
    """
    alpha_arr, CL_arr, CD_arr = table
    # clip to table range
    alpha_clipped = np.clip(alpha_rad, alpha_arr[0], alpha_arr[-1])
    CL = np.interp(alpha_clipped, alpha_arr, CL_arr)
    CD = np.interp(alpha_clipped, alpha_arr, CD_arr)
    return CL, CD

def lookup_all(alpha_rad):
    """
    对两组表同时查值，返回 [(CL1,CD1),(CL2,CD2)]。
    """
    tables = load_aero_table()
    return [lookup_coeff(alpha_rad, tbl) for tbl in tables]
