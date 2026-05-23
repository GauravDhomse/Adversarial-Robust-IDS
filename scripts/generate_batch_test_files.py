"""
Generate batch-analysis test CSVs for the Midway IDS dashboard.

Produces six CICIDS-format CSVs under data/processed/:
  - batch_clean_*.csv               (untouched stratified samples)
  - batch_fgsm_*.csv                (FGSM-perturbed)
  - batch_pgd_*.csv                 (PGD-perturbed)
  - batch_cw_*.csv                  (Carlini-Wagner perturbed, gradient-based fallback)
  - batch_deepfool_*.csv            (DeepFool-perturbed)
  - batch_mixed_*.csv               (concatenation of all five with an attack_method column)

Perturbations are applied in raw CICIDS feature space (delta is scaled back via
the saved StandardScaler) so the existing dashboard pipeline (scaler + feature
selector) can ingest the files without modification.

Usage:
    python scripts/generate_batch_test_files.py
    python scripts/generate_batch_test_files.py --clean 80000 --fgsm 40000 --pgd 40000 --cw 30000 --deepfool 10000
"""

import argparse
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

# Make src/ importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.utils.config import load_config, resolve_path
from src.preprocessing.data_loader import DataLoader, CICIDS_ATTACK_MAP, CATEGORY_MAP
from src.adversarial_attacks.attack_utils import (
    PyTorchDNN, cw_attack_pytorch, deepfool_attack_pytorch,
)
from src.adversarial_attacks.fgsm import fgsm_attack
from src.adversarial_attacks.pgd import pgd_attack


CATEGORY_TO_LABEL_NAME = {0: 'BENIGN', 1: 'DoS', 2: 'Probe', 3: 'R2L', 4: 'U2R'}


def stratified_sample(df, n_total, seed=42):
    """Stratified sample across attack categories. Oversamples rare classes with replacement."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df['_cat'] = df['attack_category'].map(CATEGORY_MAP).fillna(0).astype(int)

    cats = sorted(df['_cat'].unique())
    per_class = max(n_total // len(cats), 1)
    parts = []
    for c in cats:
        pool = df[df['_cat'] == c]
        if len(pool) == 0:
            continue
        replace = len(pool) < per_class
        idx = rng.choice(len(pool), size=per_class, replace=replace)
        parts.append(pool.iloc[idx])
    out = pd.concat(parts, ignore_index=True)

    # Top up if rounding short of n_total
    if len(out) < n_total:
        extra = df.sample(n=n_total - len(out), replace=True, random_state=seed)
        out = pd.concat([out, extra], ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out = out.drop(columns=['_cat'])
    return out


def load_artifacts():
    """Load saved scaler + feature_selector that the dashboard uses."""
    art_dir = resolve_path('models/preprocessing')
    scaler = joblib.load(os.path.join(art_dir, 'scaler.pkl'))
    selector = joblib.load(os.path.join(art_dir, 'feature_selector.pkl'))
    return scaler, selector


def to_preprocessed(df_raw, scaler, selector):
    """Replicate _preprocess_cicids: numeric only, scale, select."""
    df = df_raw.copy()
    df.columns = df.columns.str.strip()

    has_label = 'Label' in df.columns
    if has_label:
        df_no_label = df.drop(columns=['Label'])
    else:
        df_no_label = df

    df_num = df_no_label.select_dtypes(include=[np.number])
    df_num = df_num.replace([np.inf, -np.inf], np.nan)
    df_num = df_num.fillna(df_num.median(numeric_only=True))
    X_raw = df_num.values.astype(np.float32)

    n_in = scaler.n_features_in_
    if X_raw.shape[1] < n_in:
        # Pad with zeros to match scaler input dim
        pad = np.zeros((X_raw.shape[0], n_in - X_raw.shape[1]), dtype=np.float32)
        X_raw_padded = np.concatenate([X_raw, pad], axis=1)
    else:
        X_raw_padded = X_raw[:, :n_in]

    X_scaled = scaler.transform(X_raw_padded)
    X_sel = selector.transform(X_scaled)
    return X_sel.astype(np.float32), df_num.columns.tolist(), X_raw_padded


def apply_perturbation_to_raw(df_raw, X_sel, X_adv_sel, scaler, selector):
    """Map a delta in selected/scaled space back to raw CICIDS columns.

    Uses StandardScaler property: delta_raw = delta_scaled * std (mean cancels).
    Only the selected features are perturbed; unselected columns are unchanged.
    """
    delta_sel = X_adv_sel - X_sel  # (n, 35)

    # Selector is SelectKBest — get_support returns boolean mask over the n_in features
    mask = selector.get_support()
    n_in = scaler.n_features_in_
    delta_full_scaled = np.zeros((delta_sel.shape[0], n_in), dtype=np.float32)
    delta_full_scaled[:, mask] = delta_sel

    std = scaler.scale_  # (n_in,)
    delta_full_raw = delta_full_scaled * std  # (n, n_in)

    df_out = df_raw.copy()
    df_out.columns = df_out.columns.str.strip()

    # Apply delta only to numeric columns that match scaler's input order
    if 'Label' in df_out.columns:
        df_no_label = df_out.drop(columns=['Label'])
        label_col = df_out['Label']
    else:
        df_no_label = df_out
        label_col = None

    df_num = df_no_label.select_dtypes(include=[np.number])
    df_num = df_num.replace([np.inf, -np.inf], np.nan)
    df_num = df_num.fillna(df_num.median(numeric_only=True))
    numeric_cols = df_num.columns.tolist()
    n_take = min(len(numeric_cols), n_in)
    df_num.iloc[:, :n_take] = df_num.iloc[:, :n_take].values + delta_full_raw[:, :n_take]

    # Re-assemble: numeric perturbed, plus any non-numeric (originals)
    non_numeric_cols = [c for c in df_no_label.columns if c not in numeric_cols]
    df_out_final = pd.concat(
        [df_num.reset_index(drop=True),
         df_no_label[non_numeric_cols].reset_index(drop=True)],
        axis=1,
    )
    if label_col is not None:
        df_out_final['Label'] = label_col.reset_index(drop=True)
    return df_out_final


def write_csv(df, label_to_name_map, out_path, attack_method=None):
    df = df.copy()
    if 'Label' in df.columns:
        # Already a string label — keep as-is.
        pass
    elif 'attack_category' in df.columns:
        df['Label'] = df['attack_category'].apply(
            lambda c: 'BENIGN' if c == 'Normal' else c
        )
        df = df.drop(columns=['attack_category'])
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
    if attack_method is not None:
        df['attack_method'] = attack_method
    df.to_csv(out_path, index=False)
    return out_path, len(df), os.path.getsize(out_path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--clean',    type=int, default=80000, help='rows in batch_clean_*.csv (default 80000)')
    p.add_argument('--fgsm',     type=int, default=40000, help='rows in batch_fgsm_*.csv (default 40000)')
    p.add_argument('--pgd',      type=int, default=40000, help='rows in batch_pgd_*.csv (default 40000)')
    p.add_argument('--cw',       type=int, default=30000, help='rows in batch_cw_*.csv (default 30000)')
    p.add_argument('--deepfool', type=int, default=10000, help='rows in batch_deepfool_*.csv (default 10000)')
    p.add_argument('--batch-size', type=int, default=512, help='attack batch size (default 512)')
    p.add_argument('--config',   type=str, default='config/config.yaml')
    p.add_argument('--output-dir', type=str, default='data/processed')
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    print('=' * 70)
    print('Midway IDS — Batch Test File Generator')
    print('=' * 70)

    config = load_config(args.config)
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load raw CICIDS data
    print('\n[1/6] Loading raw CICIDS2017 data...')
    loader = DataLoader()
    df_raw = loader.load(config)
    print(f'      Loaded {len(df_raw):,} rows × {df_raw.shape[1]} columns.')

    # 2. Load scaler + selector
    print('\n[2/6] Loading saved preprocessing artifacts...')
    try:
        scaler, selector = load_artifacts()
    except FileNotFoundError as e:
        print(f'      ERROR: preprocessing artifacts missing — run training first.\n      {e}')
        sys.exit(1)
    print(f'      scaler.n_features_in_={scaler.n_features_in_}, '
          f'selector.k={selector.k}')

    # 3. Load Tier 3 PyTorch surrogate
    print('\n[3/6] Loading Tier 3 PyTorch surrogate...')
    tier3_path = resolve_path(config['tier3']['robust_model_path'])
    if not os.path.exists(tier3_path):
        print(f'      ERROR: Tier 3 model missing at {tier3_path}.')
        sys.exit(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_features = selector.k
    n_classes = len(CATEGORY_MAP)
    model = PyTorchDNN(input_dim=n_features, num_classes=n_classes)
    state = torch.load(tier3_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f'      Loaded model on {device}.')

    # Re-fix the original raw column names so the CICIDS Label is recoverable.
    # `loader.load_cicids2017` renames Label→label and adds attack_category.
    # We reconstruct a CSV where the label column is back to string Label.

    # 4. Stratified sample big pool — pick the largest pool we'll need
    pool_size = max(args.clean, args.fgsm, args.pgd, args.cw, args.deepfool)
    print(f'\n[4/6] Stratified-sampling {pool_size:,} rows for the perturbation pool...')
    pool_df = stratified_sample(df_raw, pool_size, seed=42)

    # Recover raw CICIDS columns. loader renamed Label→label; restore it.
    pool_df = pool_df.rename(columns={'label': 'Label'})
    if 'attack_category' in pool_df.columns:
        pool_df = pool_df.drop(columns=['attack_category'])

    # Pre-compute X_sel for the full pool (used by all attacks)
    X_sel_pool, numeric_cols, _ = to_preprocessed(pool_df, scaler, selector)
    y_cat = pool_df['Label'].str.strip().map(CICIDS_ATTACK_MAP).fillna('Normal')
    y_pool = y_cat.map(CATEGORY_MAP).fillna(0).astype(int).values
    print(f'      Preprocessed pool shape: {X_sel_pool.shape}')

    files_written = []

    # 5. Clean baseline
    print(f'\n[5/6] Writing clean baseline ({args.clean:,} rows)...')
    df_clean = stratified_sample(df_raw, args.clean, seed=43)
    df_clean = df_clean.rename(columns={'label': 'Label'})
    if 'attack_category' in df_clean.columns:
        df_clean = df_clean.drop(columns=['attack_category'])
    p, n, sz = write_csv(df_clean, CATEGORY_TO_LABEL_NAME,
                         os.path.join(out_dir, f'batch_clean_{args.clean//1000}k.csv'))
    files_written.append((p, n, sz, 'clean'))
    print(f'      → {os.path.basename(p)} ({n:,} rows, {sz/1e6:.1f} MB)')

    # 6. Adversarial files
    def _attack_file(name, n_rows, attack_fn, attack_kwargs):
        print(f'\n[6/6] Generating {name.upper()} adversarial samples ({n_rows:,} rows)...')
        sub = pool_df.iloc[:n_rows].reset_index(drop=True)
        X_sel = X_sel_pool[:n_rows]
        y = y_pool[:n_rows]

        x_t = torch.FloatTensor(X_sel)
        y_t = torch.LongTensor(y)
        bs = args.batch_size
        adv_chunks = []
        n_batches = (len(x_t) + bs - 1) // bs
        for bi in range(n_batches):
            xb = x_t[bi*bs:(bi+1)*bs].to(device)
            yb = y_t[bi*bs:(bi+1)*bs].to(device)
            with torch.enable_grad():
                xb_adv = attack_fn(model, xb, yb, **attack_kwargs)
            adv_chunks.append(xb_adv.detach().cpu().numpy())
            if (bi + 1) % max(1, n_batches // 10) == 0:
                print(f'        batch {bi+1}/{n_batches}')
        X_adv_sel = np.concatenate(adv_chunks, axis=0).astype(np.float32)

        df_adv = apply_perturbation_to_raw(sub, X_sel, X_adv_sel, scaler, selector)
        out_name = f'batch_{name}_{n_rows//1000}k.csv'
        p, n, sz = write_csv(df_adv, CATEGORY_TO_LABEL_NAME, os.path.join(out_dir, out_name))
        print(f'      → {out_name} ({n:,} rows, {sz/1e6:.1f} MB)')
        return p, n, sz, name, df_adv

    fgsm_eps = config['adversarial_attacks']['fgsm']['epsilon']
    pgd_cfg = config['adversarial_attacks']['pgd']

    p, n, sz, _, df_fgsm = _attack_file('fgsm', args.fgsm,
                                         fgsm_attack,
                                         dict(epsilon=fgsm_eps))
    files_written.append((p, n, sz, 'fgsm'))

    p, n, sz, _, df_pgd = _attack_file('pgd', args.pgd,
                                        pgd_attack,
                                        dict(epsilon=pgd_cfg['epsilon'],
                                             alpha=pgd_cfg['alpha'],
                                             num_iterations=min(pgd_cfg['num_iterations'], 20)))
    files_written.append((p, n, sz, 'pgd'))

    p, n, sz, _, df_cw = _attack_file('cw', args.cw,
                                       cw_attack_pytorch,
                                       dict(c=1.0, lr=0.01, max_iter=30))
    files_written.append((p, n, sz, 'cw'))

    p, n, sz, _, df_df = _attack_file('deepfool', args.deepfool,
                                       deepfool_attack_pytorch,
                                       dict(max_iter=20, overshoot=0.02))
    files_written.append((p, n, sz, 'deepfool'))

    # Mixed file
    print('\n[7/7] Writing mixed test file...')
    df_clean_for_mix = df_clean.copy()
    df_clean_for_mix['attack_method'] = 'clean'
    df_fgsm['attack_method'] = 'fgsm'
    df_pgd['attack_method'] = 'pgd'
    df_cw['attack_method'] = 'cw'
    df_df['attack_method'] = 'deepfool'

    # Align columns across all parts (union, fillna 0)
    all_parts = [df_clean_for_mix, df_fgsm, df_pgd, df_cw, df_df]
    all_cols = []
    seen = set()
    for part in all_parts:
        for c in part.columns:
            if c not in seen:
                seen.add(c)
                all_cols.append(c)
    aligned = []
    for part in all_parts:
        aligned.append(part.reindex(columns=all_cols, fill_value=0))
    df_mixed = pd.concat(aligned, ignore_index=True)
    df_mixed = df_mixed.sample(frac=1.0, random_state=42).reset_index(drop=True)

    mixed_total = len(df_mixed)
    mixed_name = f'batch_mixed_{mixed_total//1000}k.csv'
    mixed_path = os.path.join(out_dir, mixed_name)
    df_mixed.to_csv(mixed_path, index=False)
    files_written.append((mixed_path, mixed_total, os.path.getsize(mixed_path), 'mixed'))
    print(f'      → {mixed_name} ({mixed_total:,} rows, {os.path.getsize(mixed_path)/1e6:.1f} MB)')

    # Summary
    print('\n' + '=' * 70)
    print('Summary')
    print('=' * 70)
    total_size = 0
    for path, n, sz, kind in files_written:
        print(f'  [{kind:<8}] {os.path.basename(path):<35} {n:>10,} rows  {sz/1e6:>8.1f} MB')
        total_size += sz
    print(f'\nTotal disk: {total_size/1e6:.1f} MB.   Elapsed: {time.time()-t_start:.1f}s')
    print(f'\nFiles written to: {out_dir}/')
    print('Upload any of them to the Streamlit dashboard → Batch Analysis.')


if __name__ == '__main__':
    main()
