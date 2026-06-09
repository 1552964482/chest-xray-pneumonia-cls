from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_csv_list(raw: str, cast):
    vals = [x.strip() for x in raw.split(',') if x.strip()]
    return [cast(v) for v in vals]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Hyperparameter tuning for chest_xray_cls.train (recommended: pass a manifest protocol dir)')
    p.add_argument('--python', type=str, default=sys.executable)
    p.add_argument('--data-root', type=str, default='archive/chest_xray')
    p.add_argument('--out-dir', type=str, default='outputs/tuning')
    p.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'densenet121', 'efficientnet_b0'])

    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-train-batches', type=int, default=0)
    p.add_argument('--max-eval-batches', type=int, default=0)

    p.add_argument('--lrs', type=str, default='3e-4,1e-4,5e-4')
    p.add_argument('--weight-decays', type=str, default='1e-4,5e-5')
    p.add_argument('--batch-sizes', type=str, default='32,64')
    p.add_argument('--aug-levels', type=str, default='medium,strong')
    p.add_argument('--hflip-options', type=str, default='on,off', help='comma list of on/off')

    p.add_argument('--max-trials', type=int, default=0, help='0 means run all combinations')
    p.add_argument('--shuffle', action='store_true')
    p.add_argument('--objective', type=str, default='best_val_auc', choices=['best_val_auc', 'test_auc', 'test_f1', 'test_auprc'])
    p.add_argument('--minimize', action='store_true', help='if set, choose lower objective as better')
    p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--require-cuda', action='store_true')
    return p.parse_args()


def run_cmd(cmd: list[str]) -> None:
    print('[Run]', ' '.join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed with code {proc.returncode}')


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lrs = parse_csv_list(args.lrs, float)
    wds = parse_csv_list(args.weight_decays, float)
    bss = parse_csv_list(args.batch_sizes, int)
    augs = parse_csv_list(args.aug_levels, str)
    hflips = parse_csv_list(args.hflip_options, str)

    combos = list(itertools.product(lrs, wds, bss, augs, hflips))
    if args.shuffle:
        rnd = random.Random(args.seed)
        rnd.shuffle(combos)
    if args.max_trials > 0:
        combos = combos[: args.max_trials]

    rows: list[dict[str, Any]] = []

    for i, (lr, wd, bs, aug, hflip) in enumerate(combos, start=1):
        trial_dir = out_dir / f'trial_{i:03d}'
        cmd = [
            args.python,
            'scripts/train.py',
            '--data-root', args.data_root,
            '--output-dir', str(trial_dir),
            '--arch', args.arch,
            '--epochs', str(args.epochs),
            '--batch-size', str(bs),
            '--lr', str(lr),
            '--weight-decay', str(wd),
            '--num-workers', str(args.num_workers),
            '--image-size', str(args.image_size),
            '--aug-level', aug,
            '--seed', str(args.seed),
            '--threshold-mode', 'f1',
            '--gradcam-per-group', '2',
        ]
        if args.require_cuda:
            cmd += ['--require-cuda']
        if args.max_train_batches > 0:
            cmd += ['--max-train-batches', str(args.max_train_batches)]
        if args.max_eval_batches > 0:
            cmd += ['--max-eval-batches', str(args.max_eval_batches)]
        if hflip.lower() == 'off':
            cmd.append('--disable-hflip')
        if args.no_pretrained:
            cmd.append('--no-pretrained')

        run_cmd(cmd)

        summary_path = trial_dir / 'summary.json'
        with summary_path.open('r', encoding='utf-8') as f:
            summary = json.load(f)

        best_val_auc = summary.get('best_val_auc')
        if isinstance(best_val_auc, float) and (best_val_auc != best_val_auc):
            best_val_auc = -1.0

        row = {
            'trial': i,
            'lr': lr,
            'weight_decay': wd,
            'batch_size': bs,
            'aug_level': aug,
            'hflip': hflip.lower(),
            **summary,
            'best_val_auc': best_val_auc,
            'trial_dir': str(trial_dir),
        }
        rows.append(row)

    if not rows:
        raise RuntimeError('No trials executed.')

    result_csv = out_dir / 'tuning_results.csv'
    fieldnames = list(rows[0].keys())
    with result_csv.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    obj = args.objective
    best_row = min(rows, key=lambda r: float(r.get(obj, float('inf')))) if args.minimize else max(rows, key=lambda r: float(r.get(obj, float('-inf'))))
    best = {
        'objective': obj,
        'minimize': args.minimize,
        'best_trial': best_row,
    }
    with (out_dir / 'best_config.json').open('w', encoding='utf-8') as f:
        json.dump(best, f, indent=2)

    print('[Done] tuning finished')
    print('[Done] results:', result_csv)
    print('[Done] best:', out_dir / 'best_config.json')
    print(json.dumps({'best_trial': best_row['trial'], obj: best_row[obj]}, indent=2))


if __name__ == '__main__':
    main()
