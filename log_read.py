"""Plot hyperbolicity (mean +/- std) and SVM classification accuracy curves (Fig. 1a / 1b)."""

import argparse
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def parse_log(log_file_path: str, metric: str = 'lorentz'):
    with open(log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    if metric == 'lorentz':
        pat_txt = r'txt_inLorentz\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'
        pat_pts = r'pts_inLorentz\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'
        pat_img = r'img_inLorentz\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'
    else:
        pat_txt = r'delta_hyper-\s*txt\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'
        pat_pts = r'\|\s*pts\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'
        pat_img = r'\|\s*img\s*=\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)'

    series = {}
    for key, pat in [('txt', pat_txt), ('pts', pat_pts), ('img', pat_img)]:
        matches = re.findall(pat, content)
        means = np.array([float(m[0]) for m in matches], dtype=np.float64)
        stds = np.array([float(m[1]) for m in matches], dtype=np.float64)
        series[key] = (means, stds)

    acc_matches = re.findall(r'\[Validation\]\s+EPOCH:\s*(\d+)\s+svm acc\s*=\s*([0-9.]+)', content)
    if acc_matches:
        acc_epochs = np.array([int(m[0]) for m in acc_matches], dtype=np.int64)
        acc_vals = np.array([float(m[1]) for m in acc_matches], dtype=np.float64)
    else:
        raw_acc = re.findall(r'svm acc\s*=\s*([0-9.]+)', content)
        acc_epochs = np.arange(len(raw_acc), dtype=np.int64)
        acc_vals = np.array([float(v) for v in raw_acc], dtype=np.float64)

    return series, (acc_epochs, acc_vals)


def main():
    parser = argparse.ArgumentParser(description='Plot Fig. 1a/1b hyperbolicity & SVM accuracy curves from pretrain log.')
    parser.add_argument('--log_file', type=str, required=True, help='path to pretraining log file')
    parser.add_argument('--metric', choices=['lorentz', 'euclidean'], default='lorentz',
                        help='hyperbolicity metric logged via --eval_hyperbolicity')
    parser.add_argument('--title', type=str, default='Hyperbolicity Value and SVM Classification Accuracy')
    parser.add_argument('--out_path', type=str, default='experiments/fig1_hyperbolicity_curve.png')
    args = parser.parse_args()

    series, (acc_epochs, acc_vals) = parse_log(args.log_file, args.metric)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    colors = {'txt': '#d62728', 'pts': '#1f77b4', 'img': '#2ca02c'}
    for key in ['txt', 'pts', 'img']:
        means, stds = series[key]
        if len(means) == 0:
            continue
        xs = np.arange(len(means))
        ax1.errorbar(xs, means, yerr=stds, fmt='o-', ms=2.5, lw=1.0, capsize=2,
                     color=colors[key], alpha=0.85, label=key)

    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Hyperbolicity (Mean with Std)')
    ax1.set_title(args.title)
    ax1.grid(alpha=0.25)
    if any(len(series[k][0]) > 0 for k in series):
        ax1.legend(loc='lower left')

    ax2 = ax1.twinx()
    if len(acc_vals) > 0:
        ax2.plot(acc_epochs, acc_vals, color='#e6ab02', marker='*', lw=1.5, ms=4, label='SVM acc')
        ax2.legend(loc='upper right')
    ax2.set_ylabel('SVM Accuracy (%)', color='#b8860b')
    ax2.set_ylim(0, 100)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out_path, dpi=200)
    plt.close(fig)
    print(f'Saved curve plot to {args.out_path} (hyp points: {len(series["pts"][0])}, svm points: {len(acc_vals)})')


if __name__ == '__main__':
    main()
