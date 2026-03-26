"""
Compute per-criterion data ranges (min/max) from processed_all,
update the results text file with ranges, and regenerate the
MAE-in-range bar chart.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ---------------------------------------------------------------------------
PROC_DIR = Path('/home/ayda/Documents/Githubs/MHFormer/dataset/processed_all/processed_all')
RESULTS_IN  = Path('bio_module_results_mhf_test.txt')
RESULTS_OUT = Path('bio_module_results_mhf_test.txt')   # overwrite in-place
PLOT_OUT    = Path('bio_mae_in_range.png')

BINARY_CRITERIA = {'touch', 'seat'}

CRITERIA = [
    'active_torque_angle_scaling_function',
    'active_torque_angular_velocity_scaling_function',
    'dimensionless_acceleration',
    'dimensionless_active_torque',
    'dimensionless_ground_reaction',
    'dimensionless_ideal_torque',
    'dimensionless_instantaneous_power',
    'dimensionless_marker',
    'dimensionless_passive_torque',
    'dimensionless_seat_reaction',
    'dimensionless_speed',
    'normalized_active_torque',
    'seat',
    'touch',
]

# Results from bcsqhxnqy evaluation
RESULTS = {
    'S9': {
        'active_torque_angle_scaling_function':              {'MSE': 0.078869, 'MAE': 0.210776, 'RMSE': 0.280836},
        'active_torque_angular_velocity_scaling_function':   {'MSE': 0.059815, 'MAE': 0.176754, 'RMSE': 0.244572},
        'dimensionless_acceleration':                        {'MSE': 14.208900,'MAE': 1.830670, 'RMSE': 3.769469},
        'dimensionless_active_torque':                       {'MSE': 0.010179, 'MAE': 0.009967, 'RMSE': 0.100893},
        'dimensionless_ground_reaction':                     {'MSE': 0.027928, 'MAE': 0.058017, 'RMSE': 0.167117},
        'dimensionless_ideal_torque':                        {'MSE': 0.000458, 'MAE': 0.008517, 'RMSE': 0.021404},
        'dimensionless_instantaneous_power':                 {'MSE': 0.024682, 'MAE': 0.004420, 'RMSE': 0.157106},
        'dimensionless_marker':                              {'MSE': 0.176835, 'MAE': 0.318865, 'RMSE': 0.420517},
        'dimensionless_passive_torque':                      {'MSE': 0.044082, 'MAE': 0.008372, 'RMSE': 0.209956},
        'dimensionless_seat_reaction':                       {'MSE': 0.058339, 'MAE': 0.113025, 'RMSE': 0.241535},
        'dimensionless_speed':                               {'MSE': 0.365166, 'MAE': 0.308013, 'RMSE': 0.604290},
        'normalized_active_torque':                          {'MSE': 0.418302, 'MAE': 0.096605, 'RMSE': 0.646762},
        'seat':                                              {'MSE': 0.145146, 'MAE': 0.164764, 'RMSE': 0.380981},
        'touch':                                             {'MSE': 0.434760, 'MAE': 0.548428, 'RMSE': 0.659363},
    },
    'S11': {
        'active_torque_angle_scaling_function':              {'MSE': 0.076276, 'MAE': 0.201355, 'RMSE': 0.276182},
        'active_torque_angular_velocity_scaling_function':   {'MSE': 0.056314, 'MAE': 0.169514, 'RMSE': 0.237306},
        'dimensionless_acceleration':                        {'MSE': 11.473958,'MAE': 1.617807, 'RMSE': 3.387323},
        'dimensionless_active_torque':                       {'MSE': 0.000514, 'MAE': 0.008815, 'RMSE': 0.022675},
        'dimensionless_ground_reaction':                     {'MSE': 0.032646, 'MAE': 0.062704, 'RMSE': 0.180681},
        'dimensionless_ideal_torque':                        {'MSE': 0.000519, 'MAE': 0.008890, 'RMSE': 0.022784},
        'dimensionless_instantaneous_power':                 {'MSE': 0.000116, 'MAE': 0.002177, 'RMSE': 0.010784},
        'dimensionless_marker':                              {'MSE': 0.202179, 'MAE': 0.346536, 'RMSE': 0.449644},
        'dimensionless_passive_torque':                      {'MSE': 0.000110, 'MAE': 0.001496, 'RMSE': 0.010468},
        'dimensionless_seat_reaction':                       {'MSE': 0.060294, 'MAE': 0.118363, 'RMSE': 0.245548},
        'dimensionless_speed':                               {'MSE': 0.326818, 'MAE': 0.289382, 'RMSE': 0.571680},
        'normalized_active_torque':                          {'MSE': 0.045295, 'MAE': 0.069054, 'RMSE': 0.212826},
        'seat':                                              {'MSE': 0.144690, 'MAE': 0.167929, 'RMSE': 0.380382},
        'touch':                                             {'MSE': 0.473045, 'MAE': 0.570176, 'RMSE': 0.687782},
    },
    'S9+S11': {
        'active_torque_angle_scaling_function':              {'MSE': 0.077787, 'MAE': 0.206846, 'RMSE': 0.278903},
        'active_torque_angular_velocity_scaling_function':   {'MSE': 0.058361, 'MAE': 0.173711, 'RMSE': 0.241580},
        'dimensionless_acceleration':                        {'MSE': 13.073982,'MAE': 1.742087, 'RMSE': 3.615796},
        'dimensionless_active_torque':                       {'MSE': 0.006185, 'MAE': 0.009489, 'RMSE': 0.078642},
        'dimensionless_ground_reaction':                     {'MSE': 0.029870, 'MAE': 0.059934, 'RMSE': 0.172829},
        'dimensionless_ideal_torque':                        {'MSE': 0.000483, 'MAE': 0.008670, 'RMSE': 0.021987},
        'dimensionless_instantaneous_power':                 {'MSE': 0.014528, 'MAE': 0.003485, 'RMSE': 0.120530},
        'dimensionless_marker':                              {'MSE': 0.187393, 'MAE': 0.330302, 'RMSE': 0.432889},
        'dimensionless_passive_torque':                      {'MSE': 0.025907, 'MAE': 0.005531, 'RMSE': 0.160955},
        'dimensionless_seat_reaction':                       {'MSE': 0.059302, 'MAE': 0.115510, 'RMSE': 0.243520},
        'dimensionless_speed':                               {'MSE': 0.349135, 'MAE': 0.300152, 'RMSE': 0.590876},
        'normalized_active_torque':                          {'MSE': 0.264175, 'MAE': 0.085210, 'RMSE': 0.513979},
        'seat':                                              {'MSE': 0.145284, 'MAE': 0.166456, 'RMSE': 0.381162},
        'touch':                                             {'MSE': 0.450443, 'MAE': 0.557200, 'RMSE': 0.671150},
    },
}

TOTAL_LOSS = {'S9': 11.101947, 'S11': 1.168854, 'S9+S11': 6.996573}

# ---------------------------------------------------------------------------
# 1. Compute ranges from all subjects in processed_all
# ---------------------------------------------------------------------------
print("Computing data ranges from processed_all …")
ranges = {}   # {criterion: (global_min, global_max)}

for cname in CRITERIA:
    if cname in BINARY_CRITERIA:
        ranges[cname] = (0.0, 1.0)
        continue

    all_vals = []
    for subj_dir in sorted(PROC_DIR.iterdir()):
        if not subj_dir.is_dir() or not subj_dir.name.startswith('S'):
            continue
        for act_dir in sorted(subj_dir.iterdir()):
            if not act_dir.is_dir():
                continue
            p = act_dir / f'criterion_{cname}.npy'
            if p.exists():
                arr = np.load(str(p)).astype(np.float32).ravel()
                arr = arr[np.isfinite(arr)]
                if len(arr):
                    all_vals.append(arr)

    if all_vals:
        cat = np.concatenate(all_vals)
        ranges[cname] = (float(cat.min()), float(cat.max()))
        print(f"  {cname:55s}  [{ranges[cname][0]:.4f}, {ranges[cname][1]:.4f}]")
    else:
        ranges[cname] = (float('nan'), float('nan'))
        print(f"  {cname:55s}  NOT FOUND")

# ---------------------------------------------------------------------------
# 2. Write updated results text file
# ---------------------------------------------------------------------------
SUBJECTS = ['S9', 'S11', 'S9+S11']
col_w = 14
subj_col = 55

def fmt_row(label, vals_by_subj, is_binary=False):
    tag = ' *' if is_binary else ''
    row = f"{(label + tag):<{subj_col}}"
    for s in SUBJECTS:
        v = vals_by_subj.get(s, {})
        row += f"  {v.get('MSE', float('nan')):>{col_w}.6f}"
        row += f"{v.get('MAE', float('nan')):>{col_w}.6f}"
        row += f"{v.get('RMSE', float('nan')):>{col_w}.6f}"
    return row

header_width = subj_col + len(SUBJECTS) * (col_w * 3 + 2) + 4 + 2 * (col_w + 2)

lines = []
lines.append("BioModule evaluation results")
lines.append("============================")
lines.append("Training : GT 3D keypoints, subjects S1 S5 S6 S7 S8, 50 epochs")
lines.append("Testing  : Frozen MHFormer 3D pose estimates (CPN 2D → MHFormer), subjects S9 S11")
lines.append("Binary criteria (touch, seat): BCE loss, metrics in sigmoid probability space [0,1]")
lines.append("Checkpoint: checkpoint/bio_gt/bio_gt_best.pth")
lines.append("")

# subject header
subj_hdr = ' ' * subj_col
for s in SUBJECTS:
    subj_hdr += f"  {s:^{col_w * 4 + 2}}"
subj_hdr += f"  {'Range':^{col_w * 2 + 2}}"
lines.append(subj_hdr)

col_hdr = ' ' * subj_col
for _ in SUBJECTS:
    col_hdr += f"  {'MSE':>{col_w}}{'MAE':>{col_w}}{'RMSE':>{col_w}}{'nMAE%':>{col_w}}"
col_hdr += f"  {'Min':>{col_w}}{'Max':>{col_w}}"
lines.append(col_hdr)

sep_w = subj_col + len(SUBJECTS) * (col_w * 4 + 2) + (col_w * 2 + 4)
lines.append('-' * sep_w)

for cname in CRITERIA:
    is_bin = cname in BINARY_CRITERIA
    tag = ' *' if is_bin else ''
    row = f"{(cname + tag):<{subj_col}}"
    rmin, rmax = ranges[cname]
    rng = (rmax - rmin) if (rmax - rmin) > 0 else 1.0
    for s in SUBJECTS:
        v = RESULTS[s][cname]
        mae = v['MAE']
        nmae = (mae / rng) * 100   # percentage of range; binary: range=1 so nMAE% = MAE*100
        row += f"  {v['MSE']:>{col_w}.6f}{mae:>{col_w}.6f}{v['RMSE']:>{col_w}.6f}{nmae:>{col_w}.2f}"
    if is_bin:
        row += f"  {'[0, 1]':>{col_w*2+2}}"
    else:
        row += f"  {rmin:>{col_w}.4f}{rmax:>{col_w}.4f}"
    lines.append(row)

lines.append('-' * sep_w)
loss_row = f"{'Total loss':<{subj_col}}"
for s in SUBJECTS:
    loss_row += f"  {TOTAL_LOSS[s]:>{col_w}.6f}{'':>{col_w}}{'':>{col_w}}"
lines.append(loss_row)
lines.append("  * binary criteria: metrics in sigmoid probability space [0,1]")

RESULTS_OUT.write_text('\n'.join(lines) + '\n')
print(f"\nResults written to {RESULTS_OUT}")

# ---------------------------------------------------------------------------
# 3. Plot MAE within range
# ---------------------------------------------------------------------------
print("Generating plot …")

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_facecolor('#f8f8f8')

colors = {'S9': '#e07b39', 'S11': '#4878cf'}
bar_h  = 0.30
gap    = 0.12

y_positions = {}
y = 0
for cname in reversed(CRITERIA):
    y_positions[cname] = y
    y += 1

ax.set_ylim(-0.6, len(CRITERIA) - 0.4)

for cname in CRITERIA:
    yc    = y_positions[cname]
    rmin, rmax = ranges[cname]
    rng   = rmax - rmin if (rmax - rmin) > 0 else 1.0
    is_bin = cname in BINARY_CRITERIA

    # grey full-range bar (normalized [0,1])
    ax.barh(yc, 1.0, left=0, height=bar_h * 2 + gap,
            color='#d0d0d0', alpha=0.5, zorder=1)

    for i, s in enumerate(['S9', 'S11']):
        mae = RESULTS[s][cname]['MAE']
        if is_bin:
            frac = mae   # already in [0,1] probability space
        else:
            frac = mae / rng

        y_bar = yc + (0.5 - i) * (bar_h + gap / 2)
        ax.barh(y_bar, frac, height=bar_h, color=colors[s], alpha=0.85, zorder=2)

        # annotate with actual MAE value
        ax.text(frac + 0.01, y_bar, f'{mae:.3f}', va='center', ha='left',
                fontsize=7.5, color=colors[s])

    # range label on the right
    if is_bin:
        range_txt = '[0, 1]'
    else:
        range_txt = f'[{rmin:.2f}, {rmax:.2f}]'
    ax.text(1.02, yc, range_txt, va='center', ha='left', fontsize=7, color='#555')

# y-axis labels
label_names = []
for cname in reversed(CRITERIA):
    lbl = cname.replace('_', ' ')
    if cname in BINARY_CRITERIA:
        lbl += ' [bin]'
    label_names.append(lbl)

ax.set_yticks(list(range(len(CRITERIA))))
ax.set_yticklabels(label_names, fontsize=9)

ax.axvline(1.0, color='#999', linestyle='--', linewidth=0.8)
ax.set_xlabel('MAE as fraction of data range  (1.0 = full range)', fontsize=10)
ax.set_title('BioModule: MAE relative to criterion range\n'
             'Trained on GT poses (S1/S5/S6/S7/S8), tested with MHFormer poses (S9/S11)',
             fontsize=11)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
ax.set_xlim(0, 1.25)

legend = [
    mpatches.Patch(color=colors['S9'],  label='S9'),
    mpatches.Patch(color=colors['S11'], label='S11'),
    mpatches.Patch(color='#d0d0d0',     label='Full data range'),
]
ax.legend(handles=legend, loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig(str(PLOT_OUT), dpi=150, bbox_inches='tight')
print(f"Plot saved to {PLOT_OUT}")
