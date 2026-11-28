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


def series_to_bxp_stats(values, label):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return {
            "label": label,
            "med": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "whislo": np.nan,
            "whishi": np.nan,
            "fliers": [],
        }

    q1 = np.percentile(arr, 25)
    med = np.percentile(arr, 50)
    q3 = np.percentile(arr, 75)
    iqr = q3 - q1

    if iqr == 0:
        whislo = np.min(arr)
        whishi = np.max(arr)
        fliers = []
    else:
        low_bound = q1 - 1.5 * iqr
        high_bound = q3 + 1.5 * iqr
        within = arr[(arr >= low_bound) & (arr <= high_bound)]
        whislo = np.min(within) if within.size > 0 else np.min(arr)
        whishi = np.max(within) if within.size > 0 else np.max(arr)
        fliers = arr[(arr < whislo) | (arr > whishi)].tolist()

    return {
        "label": label,
        "med": med,
        "q1": q1,
        "q3": q3,
        "whislo": whislo,
        "whishi": whishi,
        "fliers": fliers,
    }


def load_and_filter(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = {"group_name", "rho", "beta", "avg_shift", "max_shift"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要字段: {missing}")

    df = df[df["group_name"] == "full"].copy()

    for col in ["rho", "beta", "avg_shift", "max_shift"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["rho", "beta", "avg_shift", "max_shift"]).copy()
    return df


def add_complexity_bins(df: pd.DataFrame):
    q1 = df["rho"].quantile(1 / 3)
    q2 = df["rho"].quantile(2 / 3)

    def bin_rho(x):
        if x <= q1:
            return "低复杂度"
        elif x <= q2:
            return "中复杂度"
        else:
            return "高复杂度"

    df = df.copy()
    df["complexity_level"] = df["rho"].apply(bin_rho)
    levels = ["低复杂度", "中复杂度", "高复杂度"]
    return df, levels


def build_stats(df: pd.DataFrame, field: str, levels):
    stats = []
    for lv in levels:
        arr = df[df["complexity_level"] == lv][field].dropna().values
        stats.append(series_to_bxp_stats(arr, lv))
    return stats


def style_bxp(bp, facecolor="#DDDDDD", edgecolor="black"):
    for box in bp["boxes"]:
        box.set(facecolor=facecolor, edgecolor=edgecolor, linewidth=1.0)
    for whisker in bp["whiskers"]:
        whisker.set(color=edgecolor, linewidth=1.0)
    for cap in bp["caps"]:
        cap.set(color=edgecolor, linewidth=1.0)
    for median in bp["medians"]:
        median.set(color="black", linewidth=1.5)
    for flier in bp["fliers"]:
        flier.set(marker="o", markersize=2, markerfacecolor=edgecolor,
                  markeredgecolor=edgecolor, alpha=0.3)


def plot_fig5(df: pd.DataFrame, save_path: str):
    df, levels = add_complexity_bins(df)

    beta_stats = build_stats(df, "beta", levels)
    avg_stats = build_stats(df, "avg_shift", levels)
    max_stats = build_stats(df, "max_shift", levels)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a)
    bp0 = axes[0].bxp(beta_stats, showfliers=False, patch_artist=True)
    style_bxp(bp0, facecolor="#D9EAF7")
    axes[0].set_title("(a) 不同复杂度层级下的引导增益")
    axes[0].set_ylabel(r"引导增益 $\beta$")
    axes[0].set_xticklabels(levels)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    # (b)
    pos_avg = [1, 4, 7]
    pos_max = [2, 5, 8]

    bp1 = axes[1].bxp(avg_stats, positions=pos_avg, widths=0.7, showfliers=False, patch_artist=True)
    style_bxp(bp1, facecolor="#CFE8CF")

    bp2 = axes[1].bxp(max_stats, positions=pos_max, widths=0.7, showfliers=False, patch_artist=True)
    style_bxp(bp2, facecolor="#F7D7C4")

    xticks = [(a + b) / 2 for a, b in zip(pos_avg, pos_max)]
    axes[1].set_xticks(xticks)
    axes[1].set_xticklabels(levels)
    axes[1].set_title("(b) 不同复杂度层级下的初始化修正量")
    axes[1].set_ylabel("修正量 / m")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    legend_handles = [
        Patch(facecolor="#CFE8CF", edgecolor="black", label="avg_shift"),
        Patch(facecolor="#F7D7C4", edgecolor="black", label="max_shift"),
    ]
    axes[1].legend(handles=legend_handles, loc="upper left")

    fig.tight_layout()

    out_dir = Path(save_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    input_csv = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/all_piece_logs.csv"
    output_png = "/home/wyx/Ego_Planner_v3.1/exp_logs/merged/fig5_complexity_shift_v2.png"

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    df = load_and_filter(input_csv)
    plot_fig5(df, output_png)
    print(f"图已保存到: {output_png}")
