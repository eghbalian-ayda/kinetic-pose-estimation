#!/bin/bash
# Evaluate BioModule with any 3D pose estimator output.
#
# Usage:
#   ./run_bio_eval.sh /path/to/my_model_poses.npy [subject1 subject2 ...]
#
# The poses file must be a .npy containing a nested dict:
#   {subject: {action: np.ndarray (T, J, 3)}}
# where J is 17 (H36M 17-joint) or 32 (full H36M, joints auto-selected).
# Poses are root-centred automatically.
#
# Defaults to evaluating S9 and S11 if no subjects are specified.

VENV_SITE="/home/ayda/Documents/Githubs/MHFormer/venv/lib/python3.10/site-packages"
PROC_DIR="/home/ayda/Documents/Githubs/MHFormer/dataset/processed_all/processed_all"
CHECKPOINT="checkpoint/bio_gt/bio_gt_best.pth"
NORM_STATS="checkpoint/bio_gt/norm_stats.json"

POSES="${1:?Usage: $0 /path/to/poses.npy [S9 S11 ...]}"
shift
SUBJECTS="${@:-S9 S11}"

cd "$(dirname "$0")"

PYTHONPATH="$VENV_SITE" python3.10 run_bio_eval.py \
    --poses         "$POSES"          \
    --processed-dir "$PROC_DIR"       \
    --norm-stats    "$NORM_STATS"     \
    --checkpoint    "$CHECKPOINT"     \
    --subjects      $SUBJECTS         \
    --bio-win       27                \
    --stride        1                 \
    --batch-size    64                \
    --num-workers   4                 \
    --gpu           0                 \
    --out-json      bio_eval_results.json
