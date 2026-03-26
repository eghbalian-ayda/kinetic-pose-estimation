"""
Compute and save z-score normalisation statistics (crit_mean, crit_std)
from the BioModule training subjects (S1, S5, S6, S7, S8).

Run this once after training to produce checkpoint/bio_gt/norm_stats.json,
which is required by run_bio_eval.py.

Usage
-----
  python3.10 save_norm_stats.py \
      --pose-3d       /path/to/positions_3d.npy \
      --processed-dir /path/to/processed_all/processed_all \
      --checkpoint-dir checkpoint/bio_gt
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bio_module.dataset import BioDataset, SUBJECTS_TRAIN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pose-3d',        required=True)
    p.add_argument('--processed-dir',  required=True)
    p.add_argument('--checkpoint-dir', default='checkpoint/bio_gt')
    p.add_argument('--bio-win',        type=int, default=27)
    p.add_argument('--stride',         type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()

    print("Loading training dataset to compute normalisation stats …")
    ds = BioDataset(
        processed_dir = args.processed_dir,
        bio_win       = args.bio_win,
        stride        = args.stride,
        subjects      = SUBJECTS_TRAIN,
        pose_3d_path  = args.pose_3d,
    )

    stats = {
        'criteria':  ds.criteria_names,
        'crit_mean': ds.crit_mean,
        'crit_std':  ds.crit_std,
    }

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    out = os.path.join(args.checkpoint_dir, 'norm_stats.json')
    with open(out, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved norm stats for {len(ds.criteria_names)} criteria → {out}")


if __name__ == '__main__':
    main()
