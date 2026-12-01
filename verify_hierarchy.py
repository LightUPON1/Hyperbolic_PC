import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.config import cfg_from_yaml_file
from datasets.build import build_dataset_from_cfg
import models.lorentz as L


@torch.no_grad()
def delta_rel_from_dist(d: torch.Tensor) -> float:
    diam = torch.max(d)
    if diam <= 1e-12:
        return 0.0
    row = d[0, :].unsqueeze(0)
    col = d[:, 0].unsqueeze(-1)
    A = 0.5 * (row + col - d)
    maxmin = torch.max(torch.minimum(A.unsqueeze(2), A.unsqueeze(0)), dim=1).values
    delta = torch.max(maxmin - A)
    return float((2.0 * delta / diam).item())


@torch.no_grad()
def mean_pairwise_cos(emb: torch.Tensor) -> float:
    u = F.normalize(emb.float(), dim=-1)
    sim = u @ u.T
    n = emb.shape[0]
    if n <= 1:
        return 1.0
    return float(((sim.sum() - sim.trace()) / (n * (n - 1))).item())


def load_ckpt(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location='cpu')
    state = sd['base_model'] if 'base_model' in sd else sd
    clean = {k.replace('module.', ''): v for k, v in state.items()}
    msg = model.load_state_dict(clean, strict=False)
    print(f'Loaded {ckpt_path} | missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}')


def parse_model_specs(spec_list):
    """Parse specs of form 'name:kind:ckpt_path', where kind is 'clip' or 'meru'."""
    parsed = []
    for item in spec_list:
        parts = item.split(':', 2)
        if len(parts) != 3:
            raise ValueError(f"Expected 'name:kind:ckpt_path' (kind in clip|meru), got: {item}")
        name, kind, path = parts
        if kind not in ('clip', 'meru'):
            raise ValueError(f"Unknown model kind '{kind}' in '{item}'")
        parsed.append((name, kind == 'meru', path))
    return parsed


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Table I (Gromov delta), Fig. 1c/2b (3-modality origin distances), '
                    'Fig. 2a (whole->part distances), directional diversity, and entailment cone rates.'
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=[
            'CLIP-based:clip:experiments/base_b16/pretrain/base_clip_vitb16/ckpt-epoch-300.pth',
            'MERU-based:meru:experiments/base_meru/pretrain/meru_woHyploss/ckpt-epoch-300.pth',
            'Ours-orig:meru:experiments/base_meru/pretrain/meru_withHyploss2/ckpt-last-153.pth',
        ],
        help="List of 'name:kind:ckpt_path' specs (kind is 'clip' or 'meru')."
    )
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--max_batches', type=int, default=409)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out_dir', type=str, default='experiments/hierarchy_eval')
    parser.add_argument('--eval_part', action='store_true', default=True,
                        help='also evaluate whole->part distances (Fig. 2a) and cone satisfaction rates')
    parser.add_argument('--no_eval_part', action='store_false', dest='eval_part')
    args = parser.parse_args()
    from tools import builder

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    cfg_clip = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_b16.yaml'))
    cfg_meru = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
    cfg_meru.dataset.train.others.whole = True
    dataset = build_dataset_from_cfg(cfg_meru.dataset.train._base_, cfg_meru.dataset.train.others)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
    )

    specs = parse_model_specs(args.models)
    models = []
    for name, is_meru, ckpt_path in specs:
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(ROOT, ckpt_path)
        if is_meru:
            cfg_m = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
            cfg_m.model.fast_teacher = True
            cfg_m.model.use_part_forward = bool(args.eval_part)
            m = builder.model_builder(cfg_m.model).cuda().eval()
            # Clone scalar parameters that wrap shared MERU_pretrained_model tensors so
            # loading multiple checkpoints in one process cannot overwrite earlier models.
            for pname in ('curv', 'visual_alpha', 'textual_alpha', 'pts_alpha'):
                if hasattr(m, pname):
                    p = getattr(m, pname)
                    setattr(m, pname, torch.nn.Parameter(p.detach().clone(), requires_grad=False))
            load_ckpt(m, ckpt_path)
            curv = float(m.curv.exp().item())
        else:
            m = builder.model_builder(cfg_clip.model).cuda().eval()
            load_ckpt(m, ckpt_path)
            curv = 1.0
        models.append((name, m, is_meru, curv))

    keys = ['text_token', 'text_feature', 'pts', 'img_token', 'img_feature']
    deltas_euc = {n: {k: [] for k in keys} for n, _, _, _ in models}
    deltas_hyp = {n: {k: [] for k in keys} for n, _, _, _ in models}
    dists0 = {n: {'text': [], 'pts': [], 'img': [], 'text_part': [], 'pts_part': []} for n, _, _, _ in models}
    diag_stats = {
        n: {
            'cent_r_txt_tok': [], 'cent_r_pts': [], 'cent_r_img_tok': [],
            'cent_r_txt_feat': [], 'cent_r_img_feat': [],
            'cos_txt_tok': [], 'cos_pts': [], 'cos_img_tok': [],
            'cone_tok_txt_pts': [], 'cone_tok_pts_img': [],
            'cone_feat_txt_pts': [], 'cone_feat_pts_img': [],
            'cone_pts_part': [],
        }
        for n, _, _, _ in models
    }
    all_clip = {n: {'text': [], 'pts': [], 'img': []} for n, _, is_meru, _ in models if not is_meru}

    max_batches = min(args.max_batches, len(loader))
    print(f'Evaluating {len(models)} model(s) over {max_batches} batches (batch_size={args.batch_size})...')

    for b_idx, (_, _, pc, img, text, _) in enumerate(loader):
        if b_idx >= max_batches:
            break
        pts = pc.cuda(non_blocking=True)
        img_gpu = img.cuda(non_blocking=True)

        for name, model, is_meru, curv in models:
            if is_meru:
                neighborhood, center = model.group_divider(pts)
                if args.eval_part:
                    img_tok, txt_tok, x_full, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=True)
                    _, txt_tok_part, x_part, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=False)
                else:
                    img_tok, txt_tok, x_full, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=False)
                    txt_tok_part = x_part = None

                img_feat = model.encode_image(img_gpu)
                txt_feat = model.encode_text(text)
                img_token = L.exp_map0(model.img_proj(img_tok) * model.visual_alpha.exp(), curv)
                text_token = L.exp_map0(model.text_proj(txt_tok) * model.textual_alpha.exp(), curv)
                pts_emb = L.exp_map0(model.pts_proj(x_full.mean(1)) * model.pts_alpha.exp(), curv)

                if args.eval_part and x_part is not None:
                    text_token_part = L.exp_map0(model.text_proj(txt_tok_part) * model.textual_alpha.exp(), curv)
                    pts_part_emb = L.exp_map0(model.pts_proj(x_part.mean(1)) * model.pts_alpha.exp(), curv)
                else:
                    text_token_part = pts_part_emb = None
            else:
                neighborhood, center = model.group_divider(pts)
                _, img_tok, txt_tok, x_vis, mask = model.MAE_encoder(pts, neighborhood, center)
                B, _, _ = x_vis.shape
                mask_token = model.mask_token.expand(B, center[mask].shape[0] // B, -1)
                x_full = torch.cat([x_vis, mask_token], dim=1)
                pts_emb = x_full.mean(1)
                img_feat = model.img_encoder(img_gpu)
                img_token = model.img_proj(img_tok)
                txt_feat = model.text_encoder(text)
                text_token = model.text_proj(txt_tok)
                text_token_part = pts_part_emb = None

            feat_map = {
                'text_token': text_token.float(),
                'text_feature': txt_feat.float(),
                'pts': pts_emb.float(),
                'img_token': img_token.float(),
                'img_feature': img_feat.float(),
            }

            for k, v in feat_map.items():
                d_euc = torch.cdist(v, v)
                deltas_euc[name][k].append(delta_rel_from_dist(d_euc))
                if is_meru:
                    d_hyp = L.pairwise_dist(v, v, curv, eps=1e-7)
                    deltas_hyp[name][k].append(delta_rel_from_dist(d_hyp))

            if is_meru:
                dists0[name]['text'].append(L.dist_to_origin(feat_map['text_token'], curv).cpu().numpy())
                dists0[name]['pts'].append(L.dist_to_origin(feat_map['pts'], curv).cpu().numpy())
                dists0[name]['img'].append(L.dist_to_origin(feat_map['img_token'], curv).cpu().numpy())

                ds = diag_stats[name]
                ds['cent_r_txt_tok'].append(L.dist_to_origin(L.lorentz_centroid(feat_map['text_token'], curv), curv).item())
                ds['cent_r_pts'].append(L.dist_to_origin(L.lorentz_centroid(feat_map['pts'], curv), curv).item())
                ds['cent_r_img_tok'].append(L.dist_to_origin(L.lorentz_centroid(feat_map['img_token'], curv), curv).item())
                ds['cent_r_txt_feat'].append(L.dist_to_origin(L.lorentz_centroid(feat_map['text_feature'], curv), curv).item())
                ds['cent_r_img_feat'].append(L.dist_to_origin(L.lorentz_centroid(feat_map['img_feature'], curv), curv).item())
                ds['cos_txt_tok'].append(mean_pairwise_cos(feat_map['text_token']))
                ds['cos_pts'].append(mean_pairwise_cos(feat_map['pts']))
                ds['cos_img_tok'].append(mean_pairwise_cos(feat_map['img_token']))

                aper_txt_tok = L.half_aperture(feat_map['text_token'], curv)
                aper_txt_feat = L.half_aperture(feat_map['text_feature'], curv)
                aper_pts = L.half_aperture(feat_map['pts'], curv)
                ds['cone_tok_txt_pts'].append((L.exterior_angle(feat_map['text_token'], feat_map['pts'], curv) <= aper_txt_tok).float().mean().item())
                ds['cone_tok_pts_img'].append((L.exterior_angle(feat_map['pts'], feat_map['img_token'], curv) <= aper_pts).float().mean().item())
                ds['cone_feat_txt_pts'].append((L.exterior_angle(feat_map['text_feature'], feat_map['pts'], curv) <= aper_txt_feat).float().mean().item())
                ds['cone_feat_pts_img'].append((L.exterior_angle(feat_map['pts'], feat_map['img_feature'], curv) <= aper_pts).float().mean().item())

                if args.eval_part and pts_part_emb is not None:
                    dists0[name]['text_part'].append(L.dist_to_origin(text_token_part.float(), curv).cpu().numpy())
                    dists0[name]['pts_part'].append(L.dist_to_origin(pts_part_emb.float(), curv).cpu().numpy())
                    ds['cone_pts_part'].append((L.exterior_angle(feat_map['pts'], pts_part_emb.float(), curv) <= aper_pts).float().mean().item())
            else:
                all_clip[name]['text'].append(F.normalize(feat_map['text_token'], dim=-1).cpu())
                all_clip[name]['pts'].append(F.normalize(feat_map['pts'], dim=-1).cpu())
                all_clip[name]['img'].append(F.normalize(feat_map['img_token'], dim=-1).cpu())

        if (b_idx + 1) % 50 == 0 or (b_idx + 1) == max_batches:
            print(f'  Batch {b_idx + 1}/{max_batches} ({time.time() - t0:.1f}s)')

    all_res = {}
    all_dists = {}
    for name, _, is_meru, curv in models:
        res = {'name': name, 'curv': curv, 'euc': {}, 'hyp': {}, 'dist0_stats': {}, 'diag': {}}
        for k in keys:
            res['euc'][k] = [float(np.mean(deltas_euc[name][k])), float(np.std(deltas_euc[name][k]))]
            if is_meru:
                res['hyp'][k] = [float(np.mean(deltas_hyp[name][k])), float(np.std(deltas_hyp[name][k]))]

        if is_meru:
            dist_arrays = {
                m: np.concatenate(dists0[name][m])
                for m in ['text', 'pts', 'img', 'text_part', 'pts_part']
                if len(dists0[name][m]) > 0
            }
            for dk, dv in diag_stats[name].items():
                if len(dv) > 0:
                    res['diag'][dk] = [float(np.mean(dv)), float(np.std(dv))]
        else:
            t_all = torch.cat(all_clip[name]['text'], dim=0)
            i_all = torch.cat(all_clip[name]['img'], dim=0)
            p_all = torch.cat(all_clip[name]['pts'], dim=0)
            root_ti = F.normalize(torch.cat([t_all, i_all], dim=0).mean(0, keepdim=True), dim=-1)
            root_p = F.normalize(p_all.mean(0, keepdim=True), dim=-1)
            dist_arrays = {
                'text': (1.0 - (t_all @ root_ti.T).squeeze(-1)).numpy(),
                'img': (1.0 - (i_all @ root_ti.T).squeeze(-1)).numpy(),
                'pts': (1.0 - (p_all @ root_p.T).squeeze(-1)).numpy(),
            }

        for m, arr in dist_arrays.items():
            res['dist0_stats'][m] = {
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'p10': float(np.percentile(arr, 10)),
                'p50': float(np.percentile(arr, 50)),
                'p90': float(np.percentile(arr, 90)),
            }
        all_res[name] = res
        all_dists[name] = dist_arrays

    json_path = os.path.join(args.out_dir, 'verify_hierarchy_results.json')
    with open(json_path, 'w') as f:
        json.dump(all_res, f, indent=2)
    print(json.dumps(all_res, indent=2))

    # Plot 1: Three-modality origin distance distributions (Fig. 1c / Fig. 2b)
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]
    colors = {'text': '#2ca02c', 'pts': '#d62728', 'img': '#1f77b4'}
    labels = {'text': 'Text', 'pts': 'Point Clouds', 'img': 'Image'}
    for ax, (name, _, _, _) in zip(axes, models):
        for m in ['img', 'text', 'pts']:
            arr = all_dists[name][m]
            weights = np.ones_like(arr) / len(arr) * 100.0
            ax.hist(arr, bins=80, weights=weights, alpha=0.65, color=colors[m], label=labels[m])
        ax.set_title(f'Distance Distribution ({name})')
        ax.set_xlabel('Distance from Origin / [ROOT]')
        ax.set_ylabel('Percentage (%)')
        ax.legend()
        ax.grid(alpha=0.2)
    plt.tight_layout()
    fig_3mod = os.path.join(args.out_dir, 'fig_3modality_dist.png')
    plt.savefig(fig_3mod, dpi=200)
    plt.close(fig)

    # Plot 2: Whole -> Part distance distributions for MERU models (Fig. 2a)
    meru_names = [n for n, _, is_meru, _ in models if is_meru and 'pts_part' in all_dists[n]]
    if args.eval_part and meru_names:
        fig2, axes2 = plt.subplots(len(meru_names), 2, figsize=(11, 4.0 * len(meru_names)))
        if len(meru_names) == 1:
            axes2 = np.expand_dims(axes2, axis=0)
        for row_idx, name in enumerate(meru_names):
            # Text vs Text_part
            ax_t = axes2[row_idx, 0]
            for key, col, lbl in [('text', '#2ca02c', 'Text'), ('text_part', '#17becf', 'Text_part')]:
                arr = all_dists[name][key]
                w = np.ones_like(arr) / len(arr) * 100.0
                ax_t.hist(arr, bins=60, weights=w, alpha=0.65, color=col, label=lbl)
            ax_t.set_title(f'Whole vs Part Text ({name})')
            ax_t.set_xlabel('Distance from Origin')
            ax_t.set_ylabel('Percentage (%)')
            ax_t.legend()
            ax_t.grid(alpha=0.2)

            # Pts vs Pts_part
            ax_p = axes2[row_idx, 1]
            for key, col, lbl in [('pts', '#d62728', 'Pts (whole)'), ('pts_part', '#ff7f0e', 'Pts_part (masked)')]:
                arr = all_dists[name][key]
                w = np.ones_like(arr) / len(arr) * 100.0
                ax_p.hist(arr, bins=60, weights=w, alpha=0.65, color=col, label=lbl)
            ax_p.set_title(f'Whole vs Part Point Clouds ({name})')
            ax_p.set_xlabel('Distance from Origin')
            ax_p.set_ylabel('Percentage (%)')
            ax_p.legend()
            ax_p.grid(alpha=0.2)
        plt.tight_layout()
        fig_wp = os.path.join(args.out_dir, 'fig_whole_part_dist.png')
        plt.savefig(fig_wp, dpi=200)
        plt.close(fig2)
        print(f'Saved whole->part plot: {fig_wp}')

    print(f'Saved results JSON: {json_path}')
    print(f'Saved 3-modality plot: {fig_3mod}')
    print(f'ALL DONE in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
