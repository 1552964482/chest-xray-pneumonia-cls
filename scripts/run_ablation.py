from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run ablation study for chest xray pipeline (recommended: pass a manifest protocol dir)')
    p.add_argument('--python', type=str, default=sys.executable)
    p.add_argument('--data-root', type=str, default='archive/chest_xray')
    p.add_argument('--out-dir', type=str, default='outputs/ablation')
    p.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'densenet121', 'efficientnet_b0'])
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--require-cuda', action='store_true')
    p.add_argument('--no-pretrained', action='store_true')
    return p.parse_args()


def run_one(cmd: list[str]) -> None:
    print('[Run]', ' '.join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed: {proc.returncode}')


def load_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def plot_bar(rows: list[dict], metric: str, out: Path, title: str) -> None:
    labels = [r['name'] for r in rows]
    vals = [float(r[metric]) for r in rows]
    x = np.arange(len(labels))
    plt.figure(figsize=(10, 4.8))
    bars = plt.bar(x, vals)
    plt.xticks(x, labels, rotation=20, ha='right')
    plt.ylabel(metric)
    plt.title(title)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full method: medium + hflip off + threshold optimization
    experiments = [
        {
            'name': 'full_method',
            'desc': 'medium, hflip off, threshold=f1',
            'aug_level': 'medium',
            'disable_hflip': True,
            'threshold_mode': 'f1',
        },
        {
            'name': 'w_o_hflip_off',
            'desc': 'enable hflip, keep others same',
            'aug_level': 'medium',
            'disable_hflip': False,
            'threshold_mode': 'f1',
        },
        {
            'name': 'w_o_threshold_opt',
            'desc': 'fixed threshold=0.5, keep hflip off',
            'aug_level': 'medium',
            'disable_hflip': True,
            'threshold_mode': 'fixed',
        },
        {
            'name': 'w_light_aug',
            'desc': 'light augment, keep hflip off + threshold=f1',
            'aug_level': 'light',
            'disable_hflip': True,
            'threshold_mode': 'f1',
        },
        {
            'name': 'w_strong_aug',
            'desc': 'strong augment, keep hflip off + threshold=f1',
            'aug_level': 'strong',
            'disable_hflip': True,
            'threshold_mode': 'f1',
        },
    ]

    rows: list[dict] = []
    for exp in experiments:
        exp_out = out_dir / exp['name']
        cmd = [
            args.python,
            'scripts/train.py',
            '--data-root', args.data_root,
            '--output-dir', str(exp_out),
            '--arch', args.arch,
            '--epochs', str(args.epochs),
            '--batch-size', str(args.batch_size),
            '--num-workers', str(args.num_workers),
            '--image-size', str(args.image_size),
            '--seed', str(args.seed),
            '--aug-level', exp['aug_level'],
            '--threshold-mode', exp['threshold_mode'],
            '--fixed-threshold', '0.5',
            '--gradcam-per-group', '2',
        ]
        if args.require_cuda:
            cmd.append('--require-cuda')
        if exp['disable_hflip']:
            cmd.append('--disable-hflip')
        if args.no_pretrained:
            cmd.append('--no-pretrained')

        run_one(cmd)
        summary = load_json(exp_out / 'summary.json')

        row = {
            'name': exp['name'],
            'desc': exp['desc'],
            'aug_level': exp['aug_level'],
            'hflip_enabled': not exp['disable_hflip'],
            'threshold_mode': exp['threshold_mode'],
            'best_val_auc': float(summary.get('best_val_auc', float('nan'))),
            'test_auc': float(summary.get('test_auc', float('nan'))),
            'test_auprc': float(summary.get('test_auprc', float('nan'))),
            'test_f1': float(summary.get('test_f1', float('nan'))),
            'test_recall': float(summary.get('test_recall', float('nan'))),
            'test_specificity': float(summary.get('test_specificity', float('nan'))),
            'test_ppv': float(summary.get('test_ppv', float('nan'))),
            'test_npv': float(summary.get('test_npv', float('nan'))),
            'selected_threshold': float(summary.get('selected_threshold', float('nan'))),
            'trial_dir': str(exp_out),
        }
        rows.append(row)

    full = next(r for r in rows if r['name'] == 'full_method')
    for r in rows:
        r['delta_auc_vs_full'] = float(r['test_auc']) - float(full['test_auc'])
        r['delta_f1_vs_full'] = float(r['test_f1']) - float(full['test_f1'])
        r['delta_recall_vs_full'] = float(r['test_recall']) - float(full['test_recall'])

    csv_path = out_dir / 'ablation_results.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (out_dir / 'ablation_summary.json').open('w', encoding='utf-8') as f:
        json.dump({'rows': rows, 'full_method': full}, f, indent=2)

    plot_bar(rows, 'test_auc', out_dir / 'ablation_auc.png', 'Ablation - Test AUC')
    plot_bar(rows, 'test_f1', out_dir / 'ablation_f1.png', 'Ablation - Test F1')
    plot_bar(rows, 'test_recall', out_dir / 'ablation_recall.png', 'Ablation - Test Recall')
    plot_bar(rows, 'test_specificity', out_dir / 'ablation_specificity.png', 'Ablation - Test Specificity')

    print('[Done] ablation finished')
    print(f'[Done] results: {csv_path}')


if __name__ == '__main__':
    main()
