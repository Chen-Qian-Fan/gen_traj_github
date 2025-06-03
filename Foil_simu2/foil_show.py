import pandas as pd
import matplotlib.pyplot as plt


def plot_multiple_times(file_path, times_to_plot, eps=1e-3):
    """
    读取 file_path 文件，然后针对 times_to_plot 列表里的每个时间点，
    在同一个窗口中横向排列子图，分别画出该时刻所有 foil 的 (E, U) 分布。

    参数：
        file_path (str): txt 数据文件路径（例如 "foil_simulation_output.txt"）。
        times_to_plot (list of float): 想要绘制的时刻列表（秒）。例如 [0.5, 1.0, 2.0]。
        eps (float): 时间比较的小容差，用于筛选与 times_to_plot 中时间“接近”的行。
    """
    # 读取数据：跳过以“#”开头的行，用空白字符分列
    df = pd.read_csv(
        file_path,
        delim_whitespace=True,
        comment='#',
        header=None,
        names=['foil_id', 'time', 'E', 'N', 'U', 'theta_s', 'psi_s']
    )

    # 准备子图：一行，子图数 = len(times_to_plot)
    n_plots = len(times_to_plot)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5), squeeze=False)
    # axes.shape == (1, n_plots)，故取 axes[0][i] 来访问第 i 个子图

    # 先算出所有待画时间的 E、U 极值（可选，用于统一坐标轴范围）
    all_E = []
    all_U = []
    for t0 in times_to_plot:
        df_t = df[abs(df['time'] - t0) < eps]
        if not df_t.empty:
            all_E.append(df_t['E'])
            all_U.append(df_t['U'])
    if len(all_E) == 0:
        raise ValueError("在指定的所有时间点都没有找到满足时刻的数据，请检查文件或调整 eps。")

    # 合并求全局最小／最大
    E_concat = pd.concat(all_E)
    U_concat = pd.concat(all_U)
    E_min, E_max = E_concat.min(), E_concat.max()
    U_min, U_max = U_concat.min(), U_concat.max()

    # 在坐标轴两边留一些空白，使图看着不那么挤
    E_pad = (E_max - E_min) * 0.05
    U_pad = (U_max - U_min) * 0.05
    global_xlim = (E_min - E_pad, E_max + E_pad)
    global_ylim = (U_min - U_pad, U_max + U_pad)

    # 逐个时间绘制
    for idx, t0 in enumerate(times_to_plot):
        ax = axes[0][idx]

        # 筛选“近似等于” t0 的行
        df_t0 = df[abs(df['time'] - t0) < eps]
        if df_t0.empty:
            ax.text(
                0.5, 0.5,
                f"No data at t ≈ {t0:.3f}s",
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

        # 绘制散点
        ax.scatter(df_t0['E'], df_t0['U'], s=40, c='blue', marker='o')

        # 参考线：E=0 (竖线)、U=1000 (横线)
        ax.axvline(0, color='gray', linestyle='--', linewidth=1)
        ax.axhline(1000, color='gray', linestyle='--', linewidth=1)

        # 标题和坐标轴标签
        ax.set_title(f"t = {t0:.3f} s")
        ax.set_xlabel("E (m)")
        ax.set_ylabel("U (m)")
        ax.set_xlim(global_xlim)
        ax.set_ylim(global_ylim)
        ax.grid(True)

    # 调整子图之间的间距
    plt.tight_layout()
    plt.show()


def plot_multiple_times_NU(file_path, times_to_plot, eps=1e-3):
    """
    读取 file_path 文件，然后针对 times_to_plot 列表里的每个时间点，
    在同一个窗口中横向排列子图，分别画出该时刻所有 foil 的 (N, U) 分布。

    参数：
        file_path (str): txt 数据文件路径（例如 "foil_simulation_output.txt"）。
        times_to_plot (list of float): 想要绘制的时刻列表（秒），例如 [0.5, 1.0, 2.0]。
        eps (float): 时间比较的小容差，用于筛选与 times_to_plot 中时间“接近”的行。
    """
    # ————— 1. 读取数据 —————
    # 跳过以“#”开头的行，用空白字符分隔列
    # 我们后面只会用到 'foil_id', 'time', 'E', 'N', 'U'
    df = pd.read_csv(
        file_path,
        delim_whitespace=True,
        comment='#',
        header=None,
        names=['foil_id', 'time', 'E', 'N', 'U', 'theta_s', 'psi_s']
    )

    # ————— 2. 预先收集所有待绘时刻的 N/U 值，用于统一坐标轴范围 —————
    all_N = []
    all_U = []
    for t0 in times_to_plot:
        df_t = df[abs(df['time'] - t0) < eps]
        if not df_t.empty:
            all_N.append(df_t['N'])
            all_U.append(df_t['U'])

    if len(all_N) == 0:
        raise ValueError("在指定的所有时间点都没有找到满足时刻的数据，"
                         "请检查文件或调整 eps。")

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

    # ————— 3. 创建子图：1 行 N_fig 列 —————
    n_plots = len(times_to_plot)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5), squeeze=False)

    for idx, t0 in enumerate(times_to_plot):
        ax = axes[0][idx]

        # 筛选“接近 t0” 的行
        df_t0 = df[abs(df['time'] - t0) < eps]
        if df_t0.empty:
            # 如果该时刻没有数据，就在子图中央写提示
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

        # 绘制散点：横轴 N，纵轴 U
        ax.scatter(df_t0['N'], df_t0['U'], s=40, c='blue', marker='o')

        # 参考线：N=0（竖线）、U=1000（横线）
        ax.axvline(0, color='gray', linestyle='--', linewidth=1)
        ax.axhline(1000, color='gray', linestyle='--', linewidth=1)

        # 标题与坐标轴标签
        ax.set_title(f"t = {t0:.3f} s")
        ax.set_xlabel("N (m)")
        ax.set_ylabel("U (m)")

        # 统一坐标轴范围
        ax.set_xlim(global_xlim)
        ax.set_ylim(global_ylim)
        ax.grid(True)

    # 自动调整子图间距
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ———————— 用户只需修改下面两行就能画不同时间点的三图 ————————
    file_path = "Combined_06031345/foil_simulation_output.txt"  # 数据文件名
    t0 = 29
    times_to_plot = [t0 + 0.5, t0 + 1.0, t0 + 2.0]  # 要绘制的时刻（秒）
    # ——————————————————————————————————————————————————————————

    plot_multiple_times(file_path, times_to_plot)
    plot_multiple_times_NU(file_path, times_to_plot)
