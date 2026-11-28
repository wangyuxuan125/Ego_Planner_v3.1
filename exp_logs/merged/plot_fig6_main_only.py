import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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


def draw_median_iqr(ax, x, values, color, label=None):
    q1, med, q3 = robust_stats(values)
    if np.isnan(med):
        return

    ax.errorbar(
        x, med,
        yerr=[[med - q1], [q3 - med]],
        fmt='o',
        color=color,
        ecolor=color,
        elinewidth=2.2,
        capsize=6,
        markersize=7,
        label=label
    )


def print_basic_stats(df: pd.DataFrame):
    print("=== 图6 主稿版基础统计（仅 full） ===")
    print(f"piece 数量: {len(df)}")
    for col in [
        "d_sample_y", "d_minvo_y", "d_bar_y",
        "d_sample_z", "d_minvo_z", "d_bar_z",
    ]:
        q1, med, q3 = robust_stats(df[col].values)
        print(f"{col}: Q1={q1:.6f}, median={med:.6f}, Q3={q3:.6f}")


def plot_fig6_main(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    colors = {
        "ds": "#4C78A8",   # 蓝
        "dm": "#F58518",   # 橙
        "db": "#54A24B",   # 绿
    }

    # y方向一组，z方向一组
    x_y = np.array([1, 2, 3])
    x_z = np.array([5, 6, 7])

    draw_median_iqr(ax, x_y[0], df["d_sample_y"].values, colors["ds"], label=r"采样尺度 $d_s$")
    draw_median_iqr(ax, x_y[1], df["d_minvo_y"].values, colors["dm"], label=r"几何先验尺度 $d_m$")
    draw_median_iqr(ax, x_y[2], df["d_bar_y"].values, colors["db"], label=r"调节后尺度 $\bar d$")

    draw_median_iqr(ax, x_z[0], df["d_sample_z"].values, colors["ds"])
    draw_median_iqr(ax, x_z[1], df["d_minvo_z"].values, colors["dm"])
    draw_median_iqr(ax, x_z[2], df["d_bar_z"].values, colors["db"])

    ax.set_xticks([2, 6])
    ax.set_xticklabels(["y方向", "z方向"])
    ax.set_ylabel("尺度 / m")
    ax.set_title("图6 本文方法下采样尺度、先验尺度与调节后尺度对比")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    legend_handles = [
        Line2D([0], [0], marker='o', color=colors["ds"], label=r"采样尺度 $d_s$",
               markersize=7, linewidth=2),
        Line2D([0], [0], marker='o', color=colors["dm"], label=r"几何先验尺度 $d_m$",
               markersize=7, linewidth=2),
        Line2D([0], [0], marker='o', color=colors["db"], label=r"调节后尺度 $\bar d$",
               markersize=7, linewidth=2),
    ]
    ax.legend(handles=legend_handles, loc="upper right")

    fig.tight_layout()

    out_dir = Path(save_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    input_csv = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/all_piece_logs.csv"
    output_png = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/fig6_main_only.png"

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    df = load_and_filter(input_csv)
    print_basic_stats(df)
    plot_fig6_main(df, output_png)

    print(f"图已保存到: {output_png}")
