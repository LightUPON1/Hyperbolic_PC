"""
Section V-B / Fig. 3: Dictionary Learning Analysis via Sparse Autoencoder (SAE).

Extracts 512-dim 3D point cloud embeddings from a pretrained ReCon_meru checkpoint
on ShapeNet-55, trains a 5x overcomplete Sparse Autoencoder (512 -> 2560 atoms),
and generates:
  - Fig. 3a: Log10-scale distributions of (left) pairwise cosine similarities
    between dictionary atoms and (right) activation frequencies of latent features.
  - Fig. 3b: Log10-scale sparse feature activation distributions across 10 randomly
    sampled ShapeNet-55 classes.
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.config import cfg_from_yaml_file
from datasets.build import build_dataset_from_cfg
import models.lorentz as L


class SparseAutoencoder(nn.Module):
    """Linear-decoder Sparse Autoencoder (512 -> 2560 dictionary atoms)."""

    def __init__(self, input_dim: int = 512, num_atoms: int = 2560):
        super().__init__()
        self.input_dim = input_dim
        self.num_atoms = num_atoms
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.encoder = nn.Linear(input_dim, num_atoms, bias=True)
        self.decoder = nn.Linear(num_atoms, input_dim, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity='relu')
        nn.init.zeros_(self.encoder.bias)
        nn.init.normal_(self.decoder.weight, std=0.02)
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self):
        # Each column of decoder.weight (shape: input_dim x num_atoms) is an atom.
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0, eps=1e-8)

    def forward(self, x: torch.Tensor):
        x_cent = x - self.b_dec
        z = F.relu(self.encoder(x_cent))
        x_hat = self.decoder(z) + self.b_dec
        return x_hat, z


@torch.no_grad()
def extract_features(ckpt_path: str, feature_space: str, max_batches: int, batch_size: int, num_workers: int):
    cfg = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
    cfg.dataset.train.others.whole = True
    cfg.model.fast_teacher = True
    dataset = build_dataset_from_cfg(cfg.dataset.train._base_, cfg.dataset.train.others)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
    )

    from tools import builder
    model = builder.model_builder(cfg.model).cuda().eval()
    sd = torch.load(ckpt_path, map_location='cpu')
    state = sd['base_model'] if 'base_model' in sd else sd
    clean = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(clean, strict=False)
    curv = float(model.curv.exp().item())
    print(f'[SAE] Loaded {ckpt_path} (curv={curv:.6f})')

    feats_all = []
    labels_all = []
    t0 = time.time()
    for b_idx, (_, _, pc, _, _, label) in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        pts = pc.cuda(non_blocking=True)
        neighborhood, center = model.group_divider(pts)
        _, _, x_full, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=True)
        pts_h = L.exp_map0(model.pts_proj(x_full.mean(1)) * model.pts_alpha.exp(), curv)
        if feature_space == 'tangent':
            pts_h = L.log_map0(pts_h, curv)
        feats_all.append(pts_h.float().cpu())
        labels_all.append(label.long().cpu())
        if (b_idx + 1) % 50 == 0:
            print(f'  Extracted {b_idx + 1}/{len(loader)} batches ({time.time() - t0:.1f}s)')

    feats = torch.cat(feats_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    print(f'[SAE] Extracted features: shape={tuple(feats.shape)}, classes={len(torch.unique(labels))}')
    return feats, labels


def train_sae(feats: torch.Tensor, num_atoms: int, l1_coef: float, epochs: int, batch_size: int, lr: float):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sae = SparseAutoencoder(input_dim=feats.shape[1], num_atoms=num_atoms).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    loader = DataLoader(TensorDataset(feats), batch_size=batch_size, shuffle=True, drop_last=False)
    for ep in range(epochs):
        sae.train()
        mse_sum = 0.0
        l1_sum = 0.0
        n_tot = 0
        for (x_b,) in loader:
            x_b = x_b.to(device, non_blocking=True)
            x_hat, z = sae(x_b)
            mse = F.mse_loss(x_hat, x_b)
            l1 = z.abs().mean()
            loss = mse + l1_coef * l1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae.normalize_decoder_()

            bs = x_b.shape[0]
            mse_sum += mse.item() * bs
            l1_sum += l1.item() * bs
            n_tot += bs
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0 or ep == epochs - 1:
            print(f'  [SAE Epoch {ep + 1:3d}/{epochs}] mse={mse_sum / n_tot:.6f} l1={l1_sum / n_tot:.6f}')
    return sae


@torch.no_grad()
def evaluate_and_plot(sae: SparseAutoencoder, feats: torch.Tensor, labels: torch.Tensor, out_dir: str, seed: int):
    os.makedirs(out_dir, exist_ok=True)
    device = next(sae.parameters()).device
    sae.eval()

    # Encode full dataset in chunks
    codes = []
    mse_total = 0.0
    for start in range(0, feats.shape[0], 1024):
        x_b = feats[start:start + 1024].to(device)
        x_hat, z = sae(x_b)
        mse_total += F.mse_loss(x_hat, x_b, reduction='sum').item()
        codes.append(z.cpu())
    Z = torch.cat(codes, dim=0)  # (N, num_atoms)
    recon_mse = mse_total / (feats.shape[0] * feats.shape[1])

    # Dictionary atom pairwise cosine similarities (upper triangle, excluding diagonal)
    W = F.normalize(sae.decoder.weight.detach().float().cpu(), dim=0)  # (512, 2560)
    cos_mat = (W.T @ W).abs()
    triu_idx = torch.triu_indices(W.shape[1], W.shape[1], offset=1)
    pair_cos = cos_mat[triu_idx[0], triu_idx[1]].clamp(min=1e-7).numpy()

    # Latent feature activation frequency across samples
    active_mask = (Z > 1e-4).float()
    atom_freq = active_mask.mean(dim=0).numpy()  # fraction of samples activating each atom
    l0_per_sample = active_mask.sum(dim=1).mean().item()
    active_atom_pct = float((atom_freq > 0.01).mean() * 100.0)
    dead_atom_pct = float((atom_freq == 0.0).mean() * 100.0)

    # Fig. 3a: Log10-scale cosine similarities & activation frequencies
    fig_a, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    log_cos = np.log10(pair_cos)
    w_cos = np.ones_like(log_cos) / len(log_cos) * 100.0
    ax1.hist(log_cos, bins=60, weights=w_cos, color='#4c72b0', alpha=0.8)
    ax1.set_title('Log10 Pairwise Cosine Similarities of Dictionary Atoms')
    ax1.set_xlabel('log10(|cos similarity|)')
    ax1.set_ylabel('Percentage (%)')
    ax1.grid(alpha=0.25)

    nonzero_freq = atom_freq[atom_freq > 0]
    log_freq = np.log10(np.clip(nonzero_freq, 1e-6, 1.0))
    w_freq = np.ones_like(log_freq) / len(atom_freq) * 100.0
    ax2.hist(log_freq, bins=50, weights=w_freq, color='#4c72b0', alpha=0.8)
    ax2.set_title(f'Log10 Activation Frequency (Active>1%: {active_atom_pct:.1f}%, Dead: {dead_atom_pct:.1f}%)')
    ax2.set_xlabel('log10(activation frequency)')
    ax2.set_ylabel('Percentage of Atoms (%)')
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig3a_path = os.path.join(out_dir, 'fig3a_sae_dictionary.png')
    plt.savefig(fig3a_path, dpi=200)
    plt.close(fig_a)

    # Fig. 3b: Sparse feature activation distribution of 10 randomly sampled ShapeNet-55 classes
    rng = np.random.RandomState(seed)
    uniq_classes = torch.unique(labels).numpy()
    chosen_classes = rng.choice(uniq_classes, size=min(10, len(uniq_classes)), replace=False)

    fig_b, ax = plt.subplots(figsize=(10, 4.5))
    cmap = plt.get_cmap('tab10')
    for idx, cls_id in enumerate(chosen_classes):
        cls_codes = Z[labels == int(cls_id)]
        cls_freq = (cls_codes > 1e-4).float().mean(dim=0).numpy()
        cls_nz = cls_freq[cls_freq > 0]
        if len(cls_nz) == 0:
            continue
        log_c = np.log10(np.clip(cls_nz, 1e-6, 1.0))
        w_c = np.ones_like(log_c) / len(cls_freq) * 100.0
        ax.hist(log_c, bins=40, weights=w_c, alpha=0.55, color=cmap(idx), label=f'Class {int(cls_id)}')
    ax.set_title('Sparse Feature Frequency Distribution Across 10 Sampled ShapeNet-55 Classes')
    ax.set_xlabel('log10(per-class atom activation frequency)')
    ax.set_ylabel('Percentage of Atoms (%)')
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig3b_path = os.path.join(out_dir, 'fig3b_sae_10classes.png')
    plt.savefig(fig3b_path, dpi=200)
    plt.close(fig_b)

    summary = {
        'num_samples': int(feats.shape[0]),
        'feature_dim': int(feats.shape[1]),
        'num_atoms': int(W.shape[1]),
        'recon_mse': float(recon_mse),
        'l0_per_sample': float(l0_per_sample),
        'active_atom_pct_gt_1pct': active_atom_pct,
        'dead_atom_pct': dead_atom_pct,
        'mean_abs_atom_cos': float(pair_cos.mean()),
        'p90_abs_atom_cos': float(np.percentile(pair_cos, 90)),
        'sampled_classes': [int(c) for c in chosen_classes],
    }
    json_path = os.path.join(out_dir, 'sae_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f'Saved Fig. 3a: {fig3a_path}')
    print(f'Saved Fig. 3b: {fig3b_path}')


def main():
    p = argparse.ArgumentParser(description='Train 512->2560 Sparse Autoencoder for Fig. 3 dictionary learning analysis.')
    p.add_argument('--ckpts', type=str, required=True, help='path to pretrained ReCon_meru checkpoint')
    p.add_argument('--feature_space', choices=['lorentz', 'tangent'], default='lorentz',
                   help='use Lorentz space components directly or tangent log_map0 embeddings')
    p.add_argument('--num_atoms', type=int, default=2560)
    p.add_argument('--l1_coef', type=float, default=1e-2)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--extract_bs', type=int, default=128)
    p.add_argument('--max_batches', type=int, default=0, help='0 = full ShapeNet-55 dataset')
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cache_feats', type=str, default='', help='optional .pt path to save/load extracted features')
    p.add_argument('--out_dir', type=str, default='experiments/sae_analysis')
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.cache_feats and os.path.exists(args.cache_feats):
        blob = torch.load(args.cache_feats, map_location='cpu')
        feats, labels = blob['feats'], blob['labels']
        print(f'[SAE] Loaded cached features from {args.cache_feats}: {tuple(feats.shape)}')
    else:
        ckpt_path = args.ckpts if os.path.isabs(args.ckpts) else os.path.join(ROOT, args.ckpts)
        feats, labels = extract_features(
            ckpt_path, args.feature_space, args.max_batches, args.extract_bs, args.num_workers
        )
        if args.cache_feats:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache_feats)), exist_ok=True)
            torch.save({'feats': feats, 'labels': labels}, args.cache_feats)

    sae = train_sae(feats, args.num_atoms, args.l1_coef, args.epochs, args.batch_size, args.lr)
    evaluate_and_plot(sae, feats, labels, args.out_dir, args.seed)


if __name__ == '__main__':
    main()
