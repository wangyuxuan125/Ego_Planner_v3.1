import csv
import math
from collections import defaultdict

MAIN_CSV = "/home/wyx/Ego_Planner_v3.1/exp_logs/ego_replan_log.csv"
PIECE_CSV = "/home/wyx/Ego_Planner_v3.1/exp_logs/ego_replan_log_piece.csv"


def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def mean(vals):
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))


def summarize_main(csv_path):
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    total = len(rows)
    success_rows = [r for r in rows if safe_int(r["success"]) == 1]
    fail_rows = [r for r in rows if safe_int(r["success"]) == 0]

    total_ms_all = [safe_float(r["total_ms"]) for r in rows]
    total_ms_success = [safe_float(r["total_ms"]) for r in success_rows]
    init_ms_success = [safe_float(r["init_ms"]) for r in success_rows]
    opt_ms_success = [safe_float(r["opt_ms"]) for r in success_rows]

    print("========== MAIN CSV SUMMARY ==========")
    print(f"total replans            : {total}")
    print(f"success count            : {len(success_rows)}")
    print(f"failure count            : {len(fail_rows)}")
    print(f"success rate             : {100.0 * len(success_rows) / max(total, 1):.2f}%")
    print(f"mean total_ms (all)      : {mean(total_ms_all):.4f}")
    print(f"mean total_ms (success)  : {mean(total_ms_success):.4f}")
    print(f"mean init_ms (success)   : {mean(init_ms_success):.4f}")
    print(f"mean opt_ms (success)    : {mean(opt_ms_success):.4f}")
    print()


def summarize_piece(csv_path):
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    obs_vals = [safe_int(r["obs_count"]) for r in rows]
    beta_vals = [safe_float(r["beta"]) for r in rows]
    avg_shift_vals = [safe_float(r["avg_shift"]) for r in rows]
    max_shift_vals = [safe_float(r["max_shift"]) for r in rows]

    print("========== PIECE CSV SUMMARY ==========")
    print(f"total piece records      : {len(rows)}")
    print(f"mean obs_count           : {mean(obs_vals):.4f}")
    print(f"mean beta                : {mean(beta_vals):.4f}")
    print(f"mean avg_shift           : {mean(avg_shift_vals):.6f}")
    print(f"mean max_shift           : {mean(max_shift_vals):.6f}")
    print()

    by_piece = defaultdict(list)
    for r in rows:
        pid = safe_int(r["piece_id"])
        by_piece[pid].append(r)

    print("========== PER-PIECE-ID SUMMARY ==========")
    for pid in sorted(by_piece.keys()):
        sub = by_piece[pid]
        sub_obs = [safe_int(r["obs_count"]) for r in sub]
        sub_beta = [safe_float(r["beta"]) for r in sub]
        sub_avg_shift = [safe_float(r["avg_shift"]) for r in sub]
        sub_max_shift = [safe_float(r["max_shift"]) for r in sub]
        print(
            f"piece_id={pid:2d} | n={len(sub):3d} | "
            f"obs_mean={mean(sub_obs):8.3f} | "
            f"beta_mean={mean(sub_beta):.4f} | "
            f"avg_shift_mean={mean(sub_avg_shift):.6f} | "
            f"max_shift_mean={mean(sub_max_shift):.6f}"
        )
    print()

    # obs_count 分桶
    bins = [
        ("obs=0", lambda x: x == 0),
        ("1<=obs<50", lambda x: 1 <= x < 50),
        ("50<=obs<150", lambda x: 50 <= x < 150),
        ("150<=obs<400", lambda x: 150 <= x < 400),
        ("obs>=400", lambda x: x >= 400),
    ]

    print("========== OBS-COUNT BIN SUMMARY ==========")
    for name, cond in bins:
        sub = [r for r in rows if cond(safe_int(r["obs_count"]))]
        if not sub:
            print(f"{name:12s} | n=0")
            continue

        sub_beta = [safe_float(r["beta"]) for r in sub]
        sub_avg_shift = [safe_float(r["avg_shift"]) for r in sub]
        sub_max_shift = [safe_float(r["max_shift"]) for r in sub]
        print(
            f"{name:12s} | n={len(sub):4d} | "
            f"beta_mean={mean(sub_beta):.4f} | "
            f"avg_shift_mean={mean(sub_avg_shift):.6f} | "
            f"max_shift_mean={mean(sub_max_shift):.6f}"
        )
    print()


if __name__ == "__main__":
    summarize_main(MAIN_CSV)
    summarize_piece(PIECE_CSV)
