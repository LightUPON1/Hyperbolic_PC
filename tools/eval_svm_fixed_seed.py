"""
Deterministic, paired fixed-seed ModelNet40 SVM evaluator for comparing multiple
pretrained ReCon_meru checkpoints on identical FPS point-cloud draws.

Why paired draws?
  ModelNetDataset.__getitem__ shuffles point order on the train split before CUDA FPS
  starts from index 0, causing +-0.4%-1.0% single-draw jitter during training-time
  validation. By pre-generating K fixed-seed FPS draws once and evaluating every
  checkpoint on the exact same K paired draws (with fixed LinearSVC random_state),
  we eliminate sampling luck and obtain clean mean +- std comparisons.
"""

import argparse
import json
import os
import random
import sys
import time
import numpy as np
import torch
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.config import cfg_from_yaml_file
from datasets.build import build_dataset_from_cfg
from utils import misc


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def build_fps_draw(dataset, npoints: int, batch_size: int, seed: int):
    set_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    pts_list = []
    lbl_list = []
    for _, _, data in loader:
        points = data[0].cuda(non_blocking=True)
        label = data[1].view(-1)
        points = misc.fps(points, npoints)
        pts_list.append(points.cpu())
        lbl_list.append(label.cpu())
    return torch.cat(pts_list, dim=0), torch.cat(lbl_list, dim=0)


@torch.no_grad()
def extract_features(model, pts_cpu: torch.Tensor, batch_size: int):
    feats = []
    n = pts_cpu.shape[0]
    for i in range(0, n, batch_size):
        batch = pts_cpu[i : i + batch_size].cuda(non_blocking=True)
        feats.append(model(batch).detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


def parse_specs(spec_list):
    parsed = []
    for item in spec_list:
        if ':' not in item:
            name = os.path.basename(os.path.dirname(item)) + '/' + os.path.basename(item)
            path = item
        else:
            name, path = item.split(':', 1)
        parsed.append((name, path))
    return parsed


def main():
    p = argparse.ArgumentParser(description='Paired fixed-seed ModelNet40 SVM evaluation.')
    p.add_argument('--ckpts', nargs='+', required=True, help="List of 'name:path' or 'path' checkpoints.")
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--svm_c', type=float, default=0.075)
    p.add_argument('--out_json', type=str, default='')
    args = p.parse_args()

    from tools import builder

    t0 = time.time()
    svm_cfg = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/svm/modelnet40.yaml'))
    npoints = int(svm_cfg.npoints)

    train_ds = build_dataset_from_cfg(svm_cfg.dataset.train._base_, svm_cfg.dataset.train.others)
    test_ds = build_dataset_from_cfg(svm_cfg.dataset.test._base_, svm_cfg.dataset.test.others)
    print(f'[SVM-EVAL] Loaded ModelNet40: train={len(train_ds)}, test={len(test_ds)}, npoints={npoints}')

    # Test split has deterministic point order in ModelNetDataset; build once.
    test_pts, test_lbl_t = build_fps_draw(test_ds, npoints, args.batch_size, seed=0)
    test_lbl = test_lbl_t.numpy()

    # Build paired train FPS draws for each seed.
    train_draws = {}
    for s in args.seeds:
        tr_pts, tr_lbl_t = build_fps_draw(train_ds, npoints, args.batch_size, seed=s)
        train_draws[s] = (tr_pts, tr_lbl_t.numpy())
    print(f'[SVM-EVAL] Pre-sampled {len(args.seeds)} paired train draws + 1 deterministic test draw in {time.time() - t0:.1f}s')

    model = builder.model_builder(svm_cfg.model).cuda().eval()

    results = []
    header = f"{'Name':<28} {'Ep':>4} {'SavedBest':>9} {'Mean+-Std (%)':>16}  Per-seed (%)"
    print('\n' + header)
    print('-' * len(header) + '-' * 24)

    for name, rel_path in parse_specs(args.ckpts):
        ckpt_path = rel_path if os.path.isabs(rel_path) else os.path.join(ROOT, rel_path)
        if not os.path.exists(ckpt_path):
            print(f'[SKIP] Missing checkpoint: {ckpt_path}')
            continue

        meta = torch.load(ckpt_path, map_location='cpu')
        ep = meta.get('epoch', -1)
        bm = meta.get('best_metrics', {})
        saved_best = float(bm['acc']) * 100.0 if isinstance(bm, dict) and 'acc' in bm else -1.0
        del meta

        model.load_model_from_ckpt(ckpt_path, log=False)
        model.eval()

        test_feats = extract_features(model, test_pts, args.batch_size)

        seed_accs = {}
        for s in args.seeds:
            tr_pts, tr_lbl = train_draws[s]
            tr_feats = extract_features(model, tr_pts, args.batch_size)
            clf = LinearSVC(C=args.svm_c, dual=False, random_state=s)
            clf.fit(tr_feats, tr_lbl)
            pred = clf.predict(test_feats)
            acc = float(np.mean(pred == test_lbl) * 100.0)
            seed_accs[str(s)] = acc

        vals = list(seed_accs.values())
        mean_acc = float(np.mean(vals))
        std_acc = float(np.std(vals))
        per_seed_str = ' / '.join(f's{s}={seed_accs[str(s)]:.4f}' for s in args.seeds)
        sb_str = f'{saved_best:8.4f}%' if saved_best >= 0 else '      N/A'
        print(f'{name:<28} {str(ep):>4} {sb_str:>9}  {mean_acc:7.4f} +- {std_acc:.4f}  [{per_seed_str}]')

        results.append({
            'name': name,
            'ckpt_path': ckpt_path,
            'epoch': ep,
            'saved_best_pct': saved_best,
            'mean_acc_pct': mean_acc,
            'std_acc_pct': std_acc,
            'per_seed_pct': seed_accs,
        })

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump({'seeds': args.seeds, 'svm_c': args.svm_c, 'results': results}, f, indent=2)
        print(f'\n[SVM-EVAL] Saved summary JSON to {args.out_json} (total {time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
