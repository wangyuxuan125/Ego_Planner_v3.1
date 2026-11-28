import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import matplotlib
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Serif CJK SC",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def load_and_filter(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = {"group_name", "obs_count", "avg_shift", "beta"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要字段: {missing}")

    # 只分析本文方法
    df = df[df["group_name"] == "full"].copy()

    for col in ["obs_count", "avg_shift", "beta"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["obs_count", "avg_shift", "beta"]).copy()
    df = df[np.isfinite(df["obs_count"]) & np.isfinite(df["avg_shift"]) & np.isfinite(df["beta"])].copy()

    # obs_count 至少非负
    df = df[df["obs_count"] >= 0].copy()

    return df


def make_log_bins(x, n_bins=9):
    """
    对 obs_count 做对数分箱，用于画趋势线。
    0 单独作为一个区间，正数部分做 logspace 分箱。
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.array([])

    x_pos = x[x > 0]
    if len(x_pos) == 0:
        return np.array([0, 1])

    xmin = max(np.min(x_pos), 1e-6)
    xmax = np.max(x_pos)

    if xmin == xmax:
        return np.array([0, xmin, xmax + 1])

    bins = np.logspace(np.log10(xmin), np.log10(xmax), n_bins)
    bins = np.unique(np.concatenate(([0], bins)))
    return bins


def compute_trend(df: pd.DataFrame, n_bins=9, min_samples=15):
    """
    按 obs_count 对数分箱，统计每箱 avg_shift 中位数，用于趋势线。
    """
    bins = make_log_bins(df["obs_count"].values, n_bins=n_bins)
    if len(bins) < 2:
        return np.array([]), np.array([])

    xs = []
    ys = []

    for i in range(len(bins) - 1):
        left = bins[i]
        right = bins[i + 1]

        if i == 0:
            sub = df[(df["obs_count"] >= left) & (df["obs_count"] <= right)]
        else:
            sub = df[(df["obs_count"] > left) & (df["obs_count"] <= right)]

        if len(sub) < min_samples:
            continue

        x_mid = np.median(sub["obs_count"].values)
        y_mid = np.median(sub["avg_shift"].values)

        xs.append(x_mid)
        ys.append(y_mid)

    return np.asarray(xs), np.asarray(ys)


def print_basic_stats(df: pd.DataFrame):
    print("=== 图5 散点趋势版基础统计（仅 full） ===")
    print(f"piece 数量: {len(df)}")
    print(f"obs_count: mean={df['obs_count'].mean():.6f}, median={df['obs_count'].median():.6f}")
    print(f"avg_shift: mean={df['avg_shift'].mean():.6f}, median={df['avg_shift'].median():.6f}")
    print(f"beta: mean={df['beta'].mean():.6f}, median={df['beta'].median():.6f}")


def plot_fig5(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(8.2, 5.6))

    # 散点：颜色映射 beta
    sc = ax.scatter(
        df["obs_count"].values,
        df["avg_shift"].values,
        c=df["beta"].values,
        cmap="viridis",
        s=28,
        alpha=0.45,
        edgecolors="none",
        zorder=2
    )

    # 趋势线：按 obs_count 对数分箱后的中位数
    x_trend, y_trend = compute_trend(df, n_bins=9, min_samples=15)
    if len(x_trend) > 1:
        ax.plot(
            x_trend,
            y_trend,
            color="#D62728",
            linewidth=4,
            marker="o",
            markersize=5,
            zorder=5,
            label="Median trend"
        )
        ax.legend(loc="upper left", frameon=True)

    # 横轴对数显示，更适合障碍数量跨度大的情况
    ax.set_xscale("symlog", linthresh=1.0)

    ax.set_xlabel("Obstacle count")
    ax.set_ylabel("Average shift (m)")
    ax.set_title("图5 局部障碍复杂度与初始化修正行为关系")
    ax.grid(True, linestyle="--", alpha=0.15)

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"Guidance gain $\beta$")

    fig.tight_layout()

    out_dir = Path(save_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    input_csv = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/all_piece_logs.csv"
    output_png = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/fig5_scatter_trend.png"

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    df = load_and_filter(input_csv)
    print_basic_stats(df)
    plot_fig5(df, output_png)

    print(f"图已保存到: {output_png}")
