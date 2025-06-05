import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_multiple_times(file_path, times_to_plot, eps=1e-3):
    """
    读取 file_path 文件，然后针对 times_to_plot 列表里的每个时间点，
    在同一个窗口中横向排列子图，分别画出该时刻所有 foil 的 (E, U) 分布。
    返回：绘制完成后的 Figure 对象（便于外部保存）。
    """
    # ——— 1. 读取数据 ———
    df = pd.read_csv(
        file_path,
        delim_whitespace=True,
        comment='#',
        header=None,
        names=['foil_id', 'time', 'E', 'N', 'U', 'theta_s', 'psi_s']
    )

    # ——— 2. 预先收集所有待绘时刻的 E/U 值，用于统一坐标轴范围 ———
    all_E = []
    all_U = []
    for t0 in times_to_plot:
        df_t = df[abs(df['time'] - t0) < eps]
        if not df_t.empty:
            all_E.append(df_t['E'])
            all_U.append(df_t['U'])

    if len(all_E) == 0:
        raise ValueError("在指定的所有时间点都没有找到满足时刻的数据，请检查文件或调整 eps。")

    # 合并后求最小/最大
    E_concat = pd.concat(all_E)
    U_concat = pd.concat(all_U)
    E_min, E_max = E_concat.min(), E_concat.max()
    U_min, U_max = U_concat.min(), U_concat.max()

    # 在两侧各留 5% 空白
    E_pad = (E_max - E_min) * 0.05
    U_pad = (U_max - U_min) * 0.05
    global_xlim = (E_min - E_pad, E_max + E_pad)
    global_ylim = (U_min - U_pad, U_max + U_pad)

    # ——— 3. 创建子图：1 行 len(times_to_plot) 列 ———
    n_plots = len(times_to_plot)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5), squeeze=False)

    for idx, t0 in enumerate(times_to_plot):
        ax = axes[0][idx]

        # 筛选“接近 t0” 的行
        df_t0 = df[abs(df['time'] - t0) < eps]
        if df_t0.empty:
            # 该时刻没有数据：在子图中央写提示
            ax.text(
                0.5, 0.5,
                f"No data\nat t ≈ {t0:.3f}s",
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='red'
            )
            ax.set_title(f"t = {t0:.3f} s")
            ax.set_xlim(global_xlim)
            ax.set_ylim(global_ylim)
            ax.set_xlabel("E (m)")
            ax.set_ylabel("U (m)")
            ax.grid(True)
            continue

        # 绘制散点：横轴 = E，纵轴 = U
        ax.scatter(df_t0['E'], df_t0['U'], s=40, c='blue', marker='o')

        # 参考线：E=0（竖线）、U=1000（横线）
        ax.axvline(0, color='gray', linestyle='--', linewidth=1)
        ax.axhline(1000, color='gray', linestyle='--', linewidth=1)

        # 标题与坐标轴
        ax.set_title(f"t = {t0:.3f} s")
        ax.set_xlabel("E (m)")
        ax.set_ylabel("U (m)")
        ax.set_xlim(global_xlim)
        ax.set_ylim(global_ylim)
        ax.set_aspect("equal")
        ax.grid(True)

    plt.tight_layout()

    # 不使用 plt.show()，直接返回 fig，以便 main 函数中保存
    return fig


def plot_multiple_times_NU(file_path, times_to_plot, eps=1e-3):
    """
    读取 file_path 文件，然后针对 times_to_plot 列表里的每个时间点，
    在同一个窗口中横向排列子图，分别画出该时刻所有 foil 的 (N, U) 分布。
    返回：绘制完成后的 Figure 对象（便于外部保存）。
    """
    # ——— 1. 读取数据 ———
    df = pd.read_csv(
        file_path,
        delim_whitespace=True,
        comment='#',
        header=None,
        names=['foil_id', 'time', 'E', 'N', 'U', 'theta_s', 'psi_s']
    )

    # ——— 2. 预先收集所有待绘时刻的 N/U 值，用于统一坐标轴范围 ———
    all_N = []
    all_U = []
    for t0 in times_to_plot:
        df_t = df[abs(df['time'] - t0) < eps]
        if not df_t.empty:
            all_N.append(df_t['N'])
            all_U.append(df_t['U'])

    if len(all_N) == 0:
        raise ValueError("在指定的所有时间点都没有找到满足时刻的数据，请检查文件或调整 eps。")

    # 合并后求最小/最大
    N_concat = pd.concat(all_N)
    U_concat = pd.concat(all_U)
    N_min, N_max = N_concat.min(), N_concat.max()
    U_min, U_max = U_concat.min(), U_concat.max()

    # 在两侧各留 5% 空白
    N_pad = (N_max - N_min) * 0.05
    U_pad = (U_max - U_min) * 0.05
    global_xlim = (N_min - N_pad, N_max + N_pad)
    global_ylim = (U_min - U_pad, U_max + U_pad)

    # ——— 3. 创建子图：1 行 len(times_to_plot) 列 ———
    n_plots = len(times_to_plot)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5), squeeze=False)

    for idx, t0 in enumerate(times_to_plot):
        ax = axes[0][idx]

        # 筛选“接近 t0” 的行
        df_t0 = df[abs(df['time'] - t0) < eps]
        if df_t0.empty:
            # 该时刻没有数据：在子图中央写提示
            ax.text(
                0.5, 0.5,
                f"No data\nat t ≈ {t0:.3f}s",
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='red'
            )
            ax.set_title(f"t = {t0:.3f} s")
            ax.set_xlim(global_xlim)
            ax.set_ylim(global_ylim)
            ax.set_xlabel("N (m)")
            ax.set_ylabel("U (m)")
            ax.grid(True)
            continue

        # 绘制散点：横轴 = N，纵轴 = U
        ax.scatter(df_t0['N'], df_t0['U'], s=40, c='blue', marker='o')

        # 参考线：N=0（竖线）、U=1000（横线）
        ax.axvline(0, color='gray', linestyle='--', linewidth=1)
        ax.axhline(1000, color='gray', linestyle='--', linewidth=1)

        # 标题与坐标轴
        ax.set_title(f"t = {t0:.3f} s")
        ax.set_xlabel("N (m)")
        ax.set_ylabel("U (m)")
        ax.set_xlim(global_xlim)
        ax.set_ylim(global_ylim)
        ax.set_aspect("equal")
        ax.grid(True)

    plt.tight_layout()

    # 不使用 plt.show()，直接返回 fig，以便 main 函数中保存
    return fig


if __name__ == "__main__":
    # ———————— 用户只需修改下面两行就能画不同时间点的三图 ————————
    file_path = "Combined_06041708/foil_simulation_output.txt"  # 数据文件名
    t0 = 29.0
    times_to_plot = [t0 + 0.8, t0 + 1.9, t0 + 3.0]  # 要绘制的时刻（秒）
    # ——————————————————————————————————————————————————————————

    # 先绘制 E–U 平面的图，并拿到对应的 Figure 对象
    fig_eu = plot_multiple_times(file_path, times_to_plot)
    # 再绘制 N–U 平面的图，并拿到对应的 Figure 对象
    fig_nu = plot_multiple_times_NU(file_path, times_to_plot)

    # ————— 4. 将两个 Figure 分别保存到 file_path 同目录下 —————
    # 取出 file_path 的目录部分。如果 file_path = "Combined_06041334/foil_simulation_output.txt"
    # 那么 base_dir 就是 "Combined_06041334"
    base_dir = os.path.dirname(file_path)
    if base_dir == "":
        # 如果 file_path 只是文件名，没有目录，则使用当前工作目录
        base_dir = "."

    # 构造两个要保存的文件名
    save_eu = os.path.join(base_dir, "foil_EU_times.png")
    save_nu = os.path.join(base_dir, "foil_NU_times.png")

    # 保存图片
    fig_eu.savefig(save_eu)
    fig_nu.savefig(save_nu)

    print(f"已将 E–U 平面图保存在：{save_eu}")
    print(f"已将 N–U 平面图保存在：{save_nu}")
