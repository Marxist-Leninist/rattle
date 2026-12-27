#!/usr/bin/env python3
"""Plot recorded held-out learning, without generating or smoothing samples."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pure', type=Path, required=True)
    ap.add_argument('--hybrid', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    pure = json.loads(a.pure.read_text())
    hybrid = json.loads(a.hybrid.read_text())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.7), constrained_layout=True)
    colors = {'rattle_direct_sass': '#0072B2', 'pytorch_autograd': '#D55E00',
              'pytorch': '#D55E00', 'hybrid': '#0072B2', 'shuffled_control': '#777777'}
    records = [r for r in pure['runs'] if r['B'] == 256 and r['D_including_bias'] == 64]
    for arm, label, style, marker in [('rattle_direct_sass', 'Rattle direct SASS', '-', 'o'),
                                      ('pytorch_autograd', 'PyTorch autograd', '--', 'x')]:
        curves = [r['training'][arm]['curve'] for r in records]
        steps = [x['step'] for x in curves[0]]
        values = np.array([[x['heldout_loss'] for x in curve] for curve in curves])
        axes[0].plot(steps, values.mean(axis=0), color=colors[arm], linestyle=style,
                     marker=marker, markersize=6, linewidth=1.8, label=label)
    axes[0].set_yscale('log')
    axes[0].set_title('Complete GPU training: held-out error', loc='left', fontweight='bold')
    axes[0].set_xlabel('SGD updates')
    axes[0].set_ylabel('Mean squared error · log scale')
    axes[0].grid(alpha=0.18, which='both')
    axes[0].legend(frameon=False, loc='upper right')
    axes[0].text(0.03, 0.06, 'Batch 256 · 64 input columns · 4 outputs\nMean of three seeds; curves overlap',
                 transform=axes[0].transAxes, fontsize=9,
                 bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9})
    run = next(r for r in hybrid['runs'] if r['case']['sequence'] == 128 and r['seed'] == 101)
    for arm, label, style, marker in [('pytorch', 'PyTorch', '--', 'x'),
                                      ('hybrid', 'Rattle-softmax hybrid', '-', 'o'),
                                      ('shuffled_control', 'Shuffled-label control', ':', None)]:
        curve = run['arms'][arm]['heldout']
        axes[1].plot([x['step'] for x in curve], [100 * x['accuracy'] for x in curve],
                     color=colors[arm], linestyle=style, marker=marker, markersize=6,
                     linewidth=1.8, label=label)
    axes[1].set_title('Attention training: the difficult seed', loc='left', fontweight='bold')
    axes[1].set_xlabel('AdamW updates')
    axes[1].set_ylabel('Held-out accuracy (%)')
    axes[1].set_ylim(0, 106)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].grid(alpha=0.18)
    axes[1].legend(frameon=False, loc='lower right')
    axes[1].text(0.03, 0.95, '128 tokens · seed 101 · 512 held-out examples\nBoth learn; intermediate trajectories differ',
                 transform=axes[1].transAxes, fontsize=9, va='top',
                 bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9})
    fig.suptitle('Rattle GPU training qualification · GTX 1660 SUPER · 27 December 2026',
                 fontsize=14, fontweight='bold')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=180, facecolor='white')
    plt.close(fig)
    print(a.output)


if __name__ == '__main__':
    main()
