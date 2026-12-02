"""
Generate publication-ready cross-modal (Paper Fig. 2b) and intra-modal (Paper Fig. 2a)
hyperbolic radial distance histograms for direct side-by-side comparison with the paper.

Extracts full ShapeNet-55 (all 409 batches) origin distances for a ReCon_meru checkpoint,
caches raw arrays to .npz for fast re-plotting without GPU, and renders:
  1. fig_cross_modal_radial.png  (matches Paper Fig. 2b: Image / Text / Point Clouds)
  2. fig_intra_modal_radial.png  (matches Paper Fig. 2a: Text vs Text_part, Pts vs Pts_part)
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.config import cfg_from_yaml_file
from datasets.build import build_dataset_from_cfg
import models.lorentz as L


@torch.no_grad()
def extract_radial_dists(ckpt_path: str, batch_size: int = 128, max_batches: int = 409,
                         num_workers: int = 8, seed: int = 0):
    from tools import builder

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    cfg = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
    cfg.dataset.train.others.whole = True
    cfg.model.fast_teacher = True
    cfg.model.use_part_forward = True

    dataset = build_dataset_from_cfg(cfg.dataset.train._base_, cfg.dataset.train.others)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
    )

    model = builder.model_builder(cfg.model).cuda().eval()
    sd = torch.load(ckpt_path, map_location='cpu')
    state = sd['base_model'] if 'base_model' in sd else sd
    clean = {k.replace('module.', ''): v for k, v in state.items()}
    msg = model.load_state_dict(clean, strict=False)
    curv = float(model.curv.exp().item())
    print(f'Loaded {ckpt_path} | curv={curv:.6f} | missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}')

    buckets = {
        'text': [], 'pts': [], 'img': [],
        'text_part': [], 'pts_part': [],
        'text_feat': [], 'img_feat': [],
    }
    cone_rates = {'txt_pts': [], 'pts_img': [], 'pts_part': []}

    n_batches = min(max_batches, len(loader))
    for b_idx, (_, _, pc, img, text, _) in enumerate(loader):
        if b_idx >= n_batches:
            break
        pts = pc.cuda(non_blocking=True)
        img_gpu = img.cuda(non_blocking=True)

        neighborhood, center = model.group_divider(pts)
        img_tok, txt_tok, x_full, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=True)
        _, txt_tok_part, x_part, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=False)

        img_feat = model.encode_image(img_gpu).float()
        txt_feat = model.encode_text(text).float()
        img_token = L.exp_map0(model.img_proj(img_tok) * model.visual_alpha.exp(), curv).float()
        text_token = L.exp_map0(model.text_proj(txt_tok) * model.textual_alpha.exp(), curv).float()
        pts_emb = L.exp_map0(model.pts_proj(x_full.mean(1)) * model.pts_alpha.exp(), curv).float()
        text_token_part = L.exp_map0(model.text_proj(txt_tok_part) * model.textual_alpha.exp(), curv).float()
        pts_part_emb = L.exp_map0(model.pts_proj(x_part.mean(1)) * model.pts_alpha.exp(), curv).float()

        buckets['text'].append(L.dist_to_origin(text_token, curv).cpu().numpy())
        buckets['pts'].append(L.dist_to_origin(pts_emb, curv).cpu().numpy())
        buckets['img'].append(L.dist_to_origin(img_token, curv).cpu().numpy())
        buckets['text_part'].append(L.dist_to_origin(text_token_part, curv).cpu().numpy())
        buckets['pts_part'].append(L.dist_to_origin(pts_part_emb, curv).cpu().numpy())
        buckets['text_feat'].append(L.dist_to_origin(txt_feat, curv).cpu().numpy())
        buckets['img_feat'].append(L.dist_to_origin(img_feat, curv).cpu().numpy())

        aper_txt = L.half_aperture(text_token, curv)
        aper_pts = L.half_aperture(pts_emb, curv)
        cone_rates['txt_pts'].append((L.exterior_angle(text_token, pts_emb, curv) <= aper_txt).float().mean().item())
        cone_rates['pts_img'].append((L.exterior_angle(pts_emb, img_token, curv) <= aper_pts).float().mean().item())
        cone_rates['pts_part'].append((L.exterior_angle(pts_emb, pts_part_emb, curv) <= aper_pts).float().mean().item())

        if (b_idx + 1) % 100 == 0 or (b_idx + 1) == n_batches:
            print(f'  Extracted {b_idx + 1}/{n_batches} batches ({time.time() - t0:.1f}s)')

    arrays = {k: np.concatenate(v) for k, v in buckets.items()}
    meta = {
        'curv': curv,
        'n_samples': int(len(arrays['pts'])),
        'cone_txt_pts': float(np.mean(cone_rates['txt_pts'])),
        'cone_pts_img': float(np.mean(cone_rates['pts_img'])),
        'cone_pts_part': float(np.mean(cone_rates['pts_part'])),
        'stats': {
            k: {'mean': float(np.mean(v)), 'std': float(np.std(v)),
                'p05': float(np.percentile(v, 5)), 'p50': float(np.percentile(v, 50)),
                'p95': float(np.percentile(v, 95))}
            for k, v in arrays.items()
        }
    }
    return arrays, meta


def style_axes(ax):
    ax.spines['top'].set_color('#cccccc')
    ax.spines['right'].set_color('#cccccc')
    ax.spines['left'].set_color('#888888')
    ax.spines['bottom'].set_color('#888888')
    ax.tick_params(axis='both', labelsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.25, color='#aaaaaa')
    ax.set_axisbelow(True)


def plot_figures(arrays, meta, out_dir: str, tag: str):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 9.5,
    })

    # Paper-matched palette (matching Fig. 2a & Fig. 2b of arXiv:2501.02285v2)
    c_img = '#4c78a8'       # steel blue (Image)
    c_txt = '#54a24b'       # muted green (Text)
    c_txt_part = '#54c5d0'  # cyan (Text_part)
    c_pts = '#e45756'       # coral red (Point Clouds / Pts)
    c_pts_part = '#f58518'  # orange (Pts_part)

    # ------------------------------------------------------------------
    # Figure 1: Cross-modal radial distribution (direct match to Paper Fig. 2b)
    # ------------------------------------------------------------------
    fig1, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    x_min, x_max = 0.40, 0.85
    bins_cm = np.linspace(x_min, x_max, 225)

    for key, col, lbl in [
        ('img', c_img, 'Image'),
        ('text', c_txt, 'Text'),
        ('pts', c_pts, 'Point Clouds'),
    ]:
        arr = arrays[key]
        w = np.ones_like(arr) / len(arr) * 100.0
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        ax.hist(arr, bins=bins_cm, weights=w, alpha=0.78, color=col,
                edgecolor='none', label=f'{lbl} ({mu:.3f} ± {sd:.3f})')
        ax.axvline(mu, color=col, linestyle='--', linewidth=1.0, alpha=0.85)

    ax.set_xlim(x_min, x_max)
    ax.set_xticks(np.arange(0.40, 0.86, 0.10))
    ax.set_xlabel('Distance from Origin')
    ax.set_ylabel('Percentage (%)')
    ax.set_title(f'Distribution of Embedding Distances ({tag})', fontsize=11.5, pad=8)
    style_axes(ax)

    # Place clean legend at top (matching Paper Fig. 2b layout)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.18)
    ax.legend(loc='upper center', ncol=3, frameon=True, framealpha=0.92,
              edgecolor='#dddddd', columnspacing=0.9, handlelength=1.3, fontsize=8.3)

    # Subtle summary note in upper-left blank zone (x around 0.41..0.54 is empty)
    note_cm = (
        f"Cone satisfaction:\n"
        f"  Text -> Pts: {meta['cone_txt_pts']*100:.1f}%\n"
        f"  Pts -> Img:  {meta['cone_pts_img']*100:.1f}%\n"
        f"MERU teacher mean:\n"
        f"  Text: {meta['stats']['text_feat']['mean']:.3f}\n"
        f"  Img:  {meta['stats']['img_feat']['mean']:.3f}"
    )
    ax.text(0.025, 0.80, note_cm, transform=ax.transAxes, fontsize=8.2,
            va='top', ha='left', color='#333333',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#fafafa', edgecolor='#dddddd', alpha=0.92))

    plt.tight_layout()
    p1 = os.path.join(out_dir, 'fig_cross_modal_radial.png')
    plt.savefig(p1, dpi=300, bbox_inches='tight', pad_inches=0.10)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # Figure 2: Intra-modal radial distribution (direct match to Paper Fig. 2a)
    # ------------------------------------------------------------------
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=300)

    # Left panel: Text vs Text_part (matching Paper Fig. 2a left: x in [0.40, 0.65])
    xl_min, xl_max = 0.42, 0.62
    bins_txt = np.linspace(xl_min, xl_max, 130)
    for key, col, lbl in [
        ('text', c_txt, 'Text'),
        ('text_part', c_txt_part, 'Text_part'),
    ]:
        arr = arrays[key]
        w = np.ones_like(arr) / len(arr) * 100.0
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        ax_l.hist(arr, bins=bins_txt, weights=w, alpha=0.78, color=col,
                  edgecolor='none', label=f'{lbl} ({mu:.3f} ± {sd:.3f})')
        ax_l.axvline(mu, color=col, linestyle='--', linewidth=1.0, alpha=0.85)

    ax_l.set_xlim(xl_min, xl_max)
    ax_l.set_xlabel('Distance from Origin')
    ax_l.set_ylabel('Percentage (%)')
    ax_l.set_title(f'Text vs Text_part ({tag})', fontsize=11.2, pad=8)
    style_axes(ax_l)
    ax_l.set_ylim(0, ax_l.get_ylim()[1] * 1.18)
    ax_l.legend(loc='upper center', ncol=2, frameon=True, framealpha=0.92,
                edgecolor='#dddddd', handlelength=1.3, fontsize=8.6)

    # Right panel: Pts (whole) vs Pts_part (masked) (matching Paper Fig. 2a right)
    xr_min = min(float(np.percentile(arrays['pts'], 0.2)), float(np.percentile(arrays['pts_part'], 0.2))) - 0.015
    xr_max = max(float(np.percentile(arrays['pts'], 99.8)), float(np.percentile(arrays['pts_part'], 99.8))) + 0.015
    xr_min = np.floor(xr_min * 50) / 50.0
    xr_max = np.ceil(xr_max * 50) / 50.0
    bins_pts = np.linspace(xr_min, xr_max, 130)
    for key, col, lbl in [
        ('pts', c_pts, 'Pts'),
        ('pts_part', c_pts_part, 'Pts_part'),
    ]:
        arr = arrays[key]
        w = np.ones_like(arr) / len(arr) * 100.0
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        ax_r.hist(arr, bins=bins_pts, weights=w, alpha=0.78, color=col,
                  edgecolor='none', label=f'{lbl} ({mu:.3f} ± {sd:.3f})')
        ax_r.axvline(mu, color=col, linestyle='--', linewidth=1.0, alpha=0.85)

    ax_r.set_xlim(xr_min, xr_max)
    ax_r.set_xlabel('Distance from Origin')
    ax_r.set_ylabel('Percentage (%)')
    ax_r.set_title(f'Pts vs Pts_part ({tag})', fontsize=11.2, pad=8)
    style_axes(ax_r)
    ax_r.set_ylim(0, ax_r.get_ylim()[1] * 1.22)
    ax_r.legend(loc='upper center', ncol=2, frameon=True, framealpha=0.92,
                edgecolor='#dddddd', handlelength=1.3, fontsize=8.6)
    pts_rel = '<' if meta['stats']['pts']['mean'] < meta['stats']['pts_part']['mean'] else '>='
    ax_r.text(
        0.03, 0.84,
        f"Whole -> Part:\n  Pts {pts_rel} Pts_part\n  Cone: {meta['cone_pts_part']*100:.1f}%",
        transform=ax_r.transAxes, fontsize=8.5, va='top', ha='left', color='#333333',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#fafafa', edgecolor='#dddddd', alpha=0.92),
    )

    plt.tight_layout()
    p2 = os.path.join(out_dir, 'fig_intra_modal_radial.png')
    plt.savefig(p2, dpi=300, bbox_inches='tight', pad_inches=0.10)
    plt.close(fig2)

    print(f'Saved: {p1}')
    print(f'Saved: {p2}')


def main():
    p = argparse.ArgumentParser(description='Plot Paper Fig. 2a & 2b style radial distributions.')
    p.add_argument('--ckpts', type=str, required=True)
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--tag', type=str, default='MERU modified - mean_radius')
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--max_batches', type=int, default=409)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--from_cache', action='store_true', default=False,
                   help='skip GPU extraction and re-plot from cached radial_dists.npz')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, 'radial_dists.npz')
    meta_path = os.path.join(args.out_dir, 'radial_meta.json')

    if args.from_cache and os.path.exists(npz_path) and os.path.exists(meta_path):
        arrays = dict(np.load(npz_path))
        with open(meta_path) as f:
            meta = json.load(f)
        print(f'Loaded cached arrays from {npz_path}')
    else:
        ckpt_path = args.ckpts if os.path.isabs(args.ckpts) else os.path.join(ROOT, args.ckpts)
        arrays, meta = extract_radial_dists(
            ckpt_path, args.batch_size, args.max_batches, args.num_workers, args.seed
        )
        np.savez_compressed(npz_path, **arrays)
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        print(f'Saved cache: {npz_path}')

    plot_figures(arrays, meta, args.out_dir, args.tag)


if __name__ == '__main__':
    main()
