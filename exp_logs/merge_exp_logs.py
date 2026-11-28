from pathlib import Path
import argparse
import pandas as pd
import re

SCENE_MAP = {
    '1': 'narrow_passage',
    '2': 'obstacle_turn',
    '3': 'random_clutter',
}

GROUP_LABELS = {
    'baseline': 'baseline',
    'multi_guidance': 'multi_guidance',
    'safe_guidance': 'safe_guidance',
    'full': 'full',
}

FILE_RE = re.compile(r'^(?P<scene>[123])s(?P<seed>\d+)$')


def parse_case_name(stem: str):
    m = FILE_RE.match(stem)
    if not m:
        return None
    scene_id = m.group('scene')
    seed_id = int(m.group('seed'))
    return {
        'case_name': stem,
        'scene_id': int(scene_id),
        'seed_id': seed_id,
        'scene_name': SCENE_MAP.get(scene_id, f'scene_{scene_id}'),
    }


def load_logs(root: Path, piece: bool = False) -> pd.DataFrame:
    rows = []
    for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        group_name = GROUP_LABELS.get(group_dir.name, group_dir.name)
        pattern = '*_piece.csv' if piece else '*.csv'
        for csv_path in sorted(group_dir.glob(pattern)):
            if not piece and csv_path.name.endswith('_piece.csv'):
                continue
            if csv_path.name in {'ego_replan_log.csv', 'ego_replan_log_piece.csv'}:
                continue

            stem = csv_path.stem.replace('_piece', '')
            meta = parse_case_name(stem)
            if meta is None:
                print(f'[skip] Unrecognized case filename: {csv_path}')
                continue

            df = pd.read_csv(csv_path)
            df.insert(0, 'group_name', group_name)
            df.insert(1, 'group_dir', group_dir.name)

            for k, v in meta.items():
                df[k] = v

            rows.append(df)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def aggregate_piece_to_replan(piece_df: pd.DataFrame) -> pd.DataFrame:
    if piece_df.empty:
        return piece_df

    group_cols = [
        'group_name', 'group_dir', 'case_name',
        'scene_id', 'scene_name', 'seed_id', 'replan_id'
    ]

    agg = piece_df.groupby(group_cols, dropna=False).agg(
        piece_count=('piece_id', 'count'),
        obs_count_sum=('obs_count', 'sum'),
        obs_count_mean=('obs_count', 'mean'),
        rho_mean=('rho', 'mean'),
        rho_max=('rho', 'max'),
        kappa_mean=('kappa', 'mean'),
        kappa_max=('kappa', 'max'),
        clearance_min=('clearance', 'min'),
        clearance_mean=('clearance', 'mean'),
        delta_mean=('delta', 'mean'),
        delta_max=('delta', 'max'),
        beta_mean=('beta', 'mean'),
        beta_max=('beta', 'max'),
        avg_shift_mean=('avg_shift', 'mean'),
        avg_shift_max=('avg_shift', 'max'),
        max_shift_max=('max_shift', 'max'),
        safe_shift_mean=('safe_shift', 'mean'),
        safe_shift_max=('safe_shift', 'max'),
        safe_dir_valid_sum=('safe_dir_valid', 'sum'),
        d_sample_y_mean=('d_sample_y', 'mean'),
        d_sample_z_mean=('d_sample_z', 'mean'),
        d_minvo_y_mean=('d_minvo_y', 'mean'),
        d_minvo_z_mean=('d_minvo_z', 'mean'),
        d_raw_y_mean=('d_raw_y', 'mean'),
        d_raw_z_mean=('d_raw_z', 'mean'),
        d_bar_y_mean=('d_bar_y', 'mean'),
        d_bar_z_mean=('d_bar_z', 'mean'),
        d_bar_y_max=('d_bar_y', 'max'),
        d_bar_z_max=('d_bar_z', 'max'),
        clip_x_count=('clip_x', 'sum'),
        clip_y_count=('clip_y', 'sum'),
        clip_z_count=('clip_z', 'sum'),
        w_sample_mean=('w_sample', 'mean'),
        w_minvo_mean=('w_minvo', 'mean'),
    ).reset_index()

    agg['clip_x_ratio'] = agg['clip_x_count'] / agg['piece_count']
    agg['clip_y_ratio'] = agg['clip_y_count'] / agg['piece_count']
    agg['clip_z_ratio'] = agg['clip_z_count'] / agg['piece_count']
    return agg


def main():
    parser = argparse.ArgumentParser(description='Merge experiment logs under exp_logs/')
    parser.add_argument('root', type=Path, help='Path to exp_logs root')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='Directory to write merged CSVs (default: root/merged)')
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    out_dir = args.out_dir or (root / 'merged')
    out_dir.mkdir(parents=True, exist_ok=True)

    replan_df = load_logs(root, piece=False)
    piece_df = load_logs(root, piece=True)

    if replan_df.empty:
        raise SystemExit('No replan-level CSV files found.')
    if piece_df.empty:
        raise SystemExit('No piece-level CSV files found.')

    piece_replan_df = aggregate_piece_to_replan(piece_df)

    merge_keys = [
        'group_name', 'group_dir', 'case_name',
        'scene_id', 'scene_name', 'seed_id', 'replan_id'
    ]
    replan_enriched_df = replan_df.merge(piece_replan_df, on=merge_keys, how='left')

    replan_df.to_csv(out_dir / 'all_replan_logs.csv', index=False)
    piece_df.to_csv(out_dir / 'all_piece_logs.csv', index=False)
    piece_replan_df.to_csv(out_dir / 'piece_aggregated_to_replan.csv', index=False)
    replan_enriched_df.to_csv(out_dir / 'all_replan_logs_enriched.csv', index=False)

    summary = replan_enriched_df.groupby(['scene_name', 'group_name'], dropna=False).agg(
        n_replans=('replan_id', 'count'),
        success_rate=('success', 'mean'),
        total_ms_mean=('total_ms', 'mean'),
        path_length_mean=('path_length', 'mean'),
        traj_duration_mean=('traj_duration', 'mean'),
        clearance_min_mean=('clearance_min', 'mean'),
        beta_mean=('beta_mean', 'mean'),
        avg_shift_mean=('avg_shift_mean', 'mean'),
        max_shift_max=('max_shift_max', 'mean'),
    ).reset_index()

    summary.to_csv(out_dir / 'summary_by_scene_and_method.csv', index=False)

    print(f'Merged replan logs: {len(replan_df)} rows')
    print(f'Merged piece logs: {len(piece_df)} rows')
    print(f'Piece->replan aggregates: {len(piece_replan_df)} rows')
    print(f'Enriched replan logs: {len(replan_enriched_df)} rows')
    print(f'Output directory: {out_dir}')


if __name__ == '__main__':
    main()
