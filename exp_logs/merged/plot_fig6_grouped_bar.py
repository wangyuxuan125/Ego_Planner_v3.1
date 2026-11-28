import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def load_and_filter(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = {
        "group_name",
        "d_sample_y", "d_sample_z",
        "d_minvo_y", "d_minvo_z",
        "d_bar_y", "d_bar_z",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要字段: {missing}")

    # 只分析本文方法
    df = df[df["group_name"] == "full"].copy()

    numeric_cols = [
        "d_sample_y", "d_sample_z",
        "d_minvo_y", "d_minvo_z",
        "d_bar_y", "d_bar_z",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_cols).copy()
    return df


def robust_stats(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    q1 = np.percentile(arr, 25)
    med = np.percentile(arr, 50)
    q3 = np.percentile(arr, 75)
    return q1, med, q3


def get_bar_stats(df: pd.DataFrame, col: str):
    q1, med, q3 = robust_stats(df[col].values)
    lower = med - q1
    upper = q3 - med
    return med, lower, upper


def print_basic_stats(df: pd.DataFrame):
    print("=== 图6 grouped bar 统计（仅 full） ===")
    print(f"piece 数量: {len(df)}")
    for col in [
        "d_sample_y", "d_minvo_y", "d_bar_y",
        "d_sample_z", "d_minvo_z", "d_bar_z",
    ]:
        q1, med, q3 = robust_stats(df[col].values)
        print(f"{col}: Q1={q1:.6f}, median={med:.6f}, Q3={q3:.6f}")


def plot_fig6(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    colors = {
        "ds": "#4C78A8",   # 蓝
        "dm": "#F58518",   # 橙
        "db": "#54A24B",   # 绿
    }

    # 统计量
    y_ds = get_bar_stats(df, "d_sample_y")
    y_dm = get_bar_stats(df, "d_minvo_y")
    y_db = get_bar_stats(df, "d_bar_y")

    z_ds = get_bar_stats(df, "d_sample_z")
    z_dm = get_bar_stats(df, "d_minvo_z")
    z_db = get_bar_stats(df, "d_bar_z")

    # 两组：y方向、z方向；每组3根柱
    group_centers = np.array([0, 1.8])
    width = 0.22

    x_ds = group_centers - width
    x_dm = group_centers
    x_db = group_centers + width

    med_ds = [y_ds[0], z_ds[0]]
    med_dm = [y_dm[0], z_dm[0]]
    med_db = [y_db[0], z_db[0]]

    err_ds = np.array([[y_ds[1], z_ds[1]], [y_ds[2], z_ds[2]]])
    err_dm = np.array([[y_dm[1], z_dm[1]], [y_dm[2], z_dm[2]]])
    err_db = np.array([[y_db[1], z_db[1]], [y_db[2], z_db[2]]])

    # 柱状图
    ax.bar(
        x_ds, med_ds, width=width,
        color=colors["ds"], edgecolor="black", linewidth=0.8,
        label=r"$d_s$", zorder=2
    )
    ax.bar(
        x_dm, med_dm, width=width,
        color=colors["dm"], edgecolor="black", linewidth=0.8,
        label=r"$d_m$", zorder=2
    )
    ax.bar(
        x_db, med_db, width=width,
        color=colors["db"], edgecolor="black", linewidth=0.8,
        label=r"$\bar d$", zorder=2
    )

    # 误差线：Q1~Q3
    ax.errorbar(
        x_ds, med_ds, yerr=err_ds,
        fmt="none", ecolor="black", elinewidth=1.4, capsize=4, zorder=3
    )
    ax.errorbar(
        x_dm, med_dm, yerr=err_dm,
        fmt="none", ecolor="black", elinewidth=1.4, capsize=4, zorder=3
    )
    ax.errorbar(
        x_db, med_db, yerr=err_db,
        fmt="none", ecolor="black", elinewidth=1.4, capsize=4, zorder=3
    )

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["y方向", "z方向"])
    ax.set_ylabel("尺度 / m")
    ax.set_title("采样尺度、先验尺度与调节后尺度对比", pad=10)

    # 浅网格
    ax.grid(axis="y", linestyle="--", alpha=0.18, zorder=0)

    # 如果 d_m 长尾太高，建议启用这一行
    # ax.set_ylim(0, 1.5)

    legend_handles = [
        Patch(facecolor=colors["ds"], edgecolor="black", label=r"$d_s$"),
        Patch(facecolor=colors["dm"], edgecolor="black", label=r"$d_m$"),
        Patch(facecolor=colors["db"], edgecolor="black", label=r"$\bar d$"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)

    fig.tight_layout()

    out_dir = Path(save_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    input_csv = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/all_piece_logs.csv"
    output_png = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/fig6_grouped_bar.png"

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    df = load_and_filter(input_csv)
    print_basic_stats(df)
    plot_fig6(df, output_png)

    print(f"图已保存到: {output_png}")
