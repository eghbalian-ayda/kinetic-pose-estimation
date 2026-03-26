#!/bin/bash
# Train BioModule on GT 3D keypoints (S1,S5,S6,S7,S8).
# Test  on S9 + S11 using frozen MHFormer 3D pose estimates.
# Binary criteria (touch, seat) use BCE loss.

VENV_SITE="/home/ayda/Documents/Githubs/MHFormer/venv/lib/python3.10/site-packages"
DATASET_DIR="/home/ayda/Documents/Githubs/MHFormer/dataset"
MODEL_DIR="/home/ayda/Documents/Githubs/MHFormer/model"
PROC_DIR="/home/ayda/Documents/Githubs/MHFormer/dataset/processed_all/processed_all"
CACHE_DIR="/tmp/mhformer_bio_cache"

cd "$(dirname "$0")"

PYTHONPATH="$VENV_SITE" python3.10 -m bio_module.train \
    --pose-3d        "$DATASET_DIR/data_3d_h36m/positions_3d.npy"        \
    --pose-2d        "$DATASET_DIR/data_2d_h36m_cpn_ft_h36m_dbb.npz"     \
    --processed-dir  "$PROC_DIR"                                           \
    --model-weights  "$MODEL_DIR"                                          \
    --cache-dir      "$CACHE_DIR"                                          \
    --checkpoint-dir "checkpoint/bio_gt"                                   \
    --bio-win        27                                                    \
    --stride         1                                                     \
    --d-model        256                                                   \
    --nhead          8                                                     \
    --nlayers        4                                                     \
    --dropout        0.1                                                   \
    --epochs         50                                                    \
    --batch-size     64                                                    \
    --lr             3e-4                                                  \
    --weight-decay   1e-4                                                  \
    --val-ratio      0.1                                                   \
    --gpu            0                                                     \
    --mhf-batch      256                                                   \
    --num-workers    4
