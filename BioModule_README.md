# Kinetic Pose Estimation — BioModule

A biomechanical criteria prediction module that operates on top of a frozen 3D human pose estimator. Given a sequence of 3D skeletal poses, BioModule predicts 14 biomechanical criteria per frame, enabling downstream kinetic analysis without direct access to force plates or motion capture instrumentation.

---

## Overview

The pipeline decouples pose estimation from biomechanical inference. At training time, ground-truth 3D keypoints from Human3.6M are used as input. At test time, the module accepts 3D pose estimates from any pose estimator (demonstrated here with MHFormer), making it estimator-agnostic and applicable to new datasets or models without retraining.

---

## Data

### Pose Data — Human3.6M

3D skeletal poses are drawn from the Human3.6M dataset. The full 32-joint skeleton is reduced to the standard 17-joint subset used by video-based pose estimators:

```
Joints: [0,1,2,3,6,7,8,12,13,14,15,17,18,19,25,26,27]
```

All poses are root-centred at the pelvis joint (joint 0 set to the origin) prior to being fed into BioModule. The coordinate system follows the Human3.6M convention (Y-up, metres).

**Train/test split:**

| Split | Subjects | Source |
|-------|----------|--------|
| Train | S1, S5, S6, S7, S8 | Ground-truth 3D keypoints (`positions_3d.npy`) |
| Test  | S9, S11            | MHFormer estimates from CPN 2D detections       |

Training on ground-truth poses and testing on estimated poses introduces a deliberate domain gap that reflects real-world deployment conditions.

### Biomechanical Criteria

14 biomechanical criteria serve as prediction targets, derived from motion capture and instrumented measurements. They span torque, power, force, speed, and contact signals across multiple body segments:

| Criterion | Dim | Type | Range |
|-----------|-----|------|-------|
| `active_torque_angle_scaling_function` | 68 | continuous | [0.00, 1.13] |
| `active_torque_angular_velocity_scaling_function` | 68 | continuous | [0.00, 1.39] |
| `dimensionless_acceleration` | 34 | continuous | [−88.86, 90.75] |
| `dimensionless_active_torque` | 34 | continuous | [−12.08, 0.36] |
| `dimensionless_ground_reaction` | 12 | continuous | [−0.01, 1.07] |
| `dimensionless_ideal_torque` | 34 | continuous | [−0.35, 0.36] |
| `dimensionless_instantaneous_power` | 34 | continuous | [−54.82, 33.69] |
| `dimensionless_marker` | 60 | continuous | [−2.63, 2.62] |
| `dimensionless_passive_torque` | 34 | continuous | [−0.02, 11.43] |
| `dimensionless_seat_reaction` | 1 | continuous | [0.00, 1.38] |
| `dimensionless_speed` | 40 | continuous | [−10.68, 12.83] |
| `normalized_active_torque` | 68 | continuous | [0.00, 31.81] |
| `seat` | 1 | binary | {0, 1} |
| `touch` | 2 | binary | {0, 1} |

**Preprocessing:**
- Continuous criteria are z-score normalised using statistics computed over training subjects. Normalisation parameters are saved to `checkpoint/bio_gt/norm_stats.json`.
- Binary criteria (`seat`, `touch`) are thresholded at 0.5 to produce hard {0, 1} labels and are not normalised.

Sliding windows of 27 frames are extracted with stride 1, yielding approximately 386k training windows and 134k test windows.

---

## BioModule Architecture

BioModule is a Transformer-based temporal encoder with per-criterion output heads.

**Input:** a window of 27 frames of 17 3D joint coordinates, flattened to a 51-dimensional vector per frame → shape `(B, 27, 51)`

**Architecture:**
1. **Input projection:** `Linear(51 → 256)` + LayerNorm + sinusoidal positional encoding
2. **Temporal encoder:** 4-layer Pre-LN TransformerEncoder (8 attention heads, FFN dim 1024, dropout 0.1)
3. **Output heads:** one independent head per criterion:
   `Linear(256 → 128)` → GELU → Dropout(0.1) → `Linear(128 → dim)`

Predictions are produced for every frame in the window independently.

**Total output:** 491 values per frame across all 14 criteria.

---

## Training

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Learning rate | 3 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| LR schedule | ReduceLROnPlateau (factor 0.5, patience 5) |
| Batch size | 64 |
| Epochs | 50 |
| Window size | 27 frames |
| Stride | 1 |
| Validation split | 10% of training windows (random) |

**Loss function:**
- Continuous criteria: Mean Squared Error (MSE) on z-score normalised targets
- Binary criteria (`seat`, `touch`): Binary Cross-Entropy with logits (BCE)
- Total loss: uniform mean over all active criteria

The best checkpoint by validation loss is retained at `checkpoint/bio_gt/bio_gt_best.pth`.

---

## Pose Estimation at Test Time — MHFormer

At test time, 3D poses for S9 and S11 are produced by a frozen MHFormer model (Multi-Hypothesis Transformer). CPN 2D keypoint detections are reflection-padded to 351-frame windows, processed by MHFormer, and the centre frame is extracted to obtain per-frame 3D estimates. MHFormer parameters are frozen throughout and receive no gradient updates.

---

## Results

Evaluated on S9 and S11 using MHFormer 3D pose estimates as input to BioModule. Metrics are reported in original (un-normalised) units for continuous criteria and in sigmoid probability space for binary criteria. nMAE% denotes MAE as a percentage of the criterion's full data range.

| Criterion | S9 MAE | S9 nMAE% | S11 MAE | S11 nMAE% |
|-----------|--------|----------|---------|-----------|
| active_torque_angle_scaling_function | 0.211 | 18.6% | 0.201 | 17.7% |
| active_torque_angular_velocity_scaling_function | 0.177 | 12.7% | 0.170 | 12.2% |
| dimensionless_acceleration | 1.831 | 1.0% | 1.618 | 0.9% |
| dimensionless_active_torque | 0.010 | 0.1% | 0.009 | 0.1% |
| dimensionless_ground_reaction | 0.058 | 5.4% | 0.063 | 5.8% |
| dimensionless_ideal_torque | 0.009 | 1.2% | 0.009 | 1.3% |
| dimensionless_instantaneous_power | 0.004 | <0.1% | 0.002 | <0.1% |
| dimensionless_marker | 0.319 | 6.1% | 0.347 | 6.6% |
| dimensionless_passive_torque | 0.008 | 0.1% | 0.001 | <0.1% |
| dimensionless_seat_reaction | 0.113 | 8.2% | 0.118 | 8.5% |
| dimensionless_speed | 0.308 | 1.3% | 0.289 | 1.2% |
| normalized_active_torque | 0.097 | 0.3% | 0.069 | 0.2% |
| seat † | 0.165 | 16.5% | 0.168 | 16.8% |
| touch † | 0.548 | 54.8% | 0.570 | 57.0% |

† binary criteria: MAE in sigmoid probability space; nMAE% relative to [0, 1] range.

The majority of continuous criteria achieve nMAE below 10%, with torque and power criteria performing particularly well (<1%). The `touch` criterion (foot contact) shows the highest error, attributable to the sensitivity of binary contact events to small positional differences between estimated and ground-truth poses.

---

## Plug-in Evaluation with a New Pose Estimator

BioModule is designed to be estimator-agnostic. To evaluate with a different pose estimator:

**1. Save poses** in Human3.6M nested-dict format:
```python
import numpy as np
poses = {
    'S9':  {'Walking 1': array_T_17_3, ...},
    'S11': {'Directions': array_T_17_3, ...},
}
np.save('my_model_poses.npy', poses)
```
Joints must follow the H36M 17-joint ordering (`[0,1,2,3,6,7,8,12,13,14,15,17,18,19,25,26,27]`). Full 32-joint arrays are also accepted (joints are auto-selected). Poses are root-centred automatically.

**2. Run evaluation:**
```bash
./run_bio_eval.sh my_model_poses.npy S9 S11
```

Results are printed to stdout and saved to `bio_eval_results.json`.

---

## Repository Structure

```
bio_module/
  model.py              # BioModule Transformer architecture
  dataset.py            # BioDataset: sliding-window loader, normalisation
  loss.py               # Mixed MSE/BCE loss and evaluation metrics
  train.py              # Training script

checkpoint/bio_gt/
  bio_gt_best.pth       # Trained weights
  norm_stats.json       # Z-score normalisation parameters (crit_mean, crit_std)

run_bio_train.sh        # Train BioModule on Human3.6M ground-truth poses
run_bio_eval.sh         # Evaluate BioModule with any pose estimator output
run_bio_eval.py         # Generic evaluation script
save_norm_stats.py      # Recompute and save normalisation statistics
```
