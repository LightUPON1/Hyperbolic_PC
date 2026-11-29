import argparse
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import models.lorentz as L


def reference_klein_einstein_midpoint(x: torch.Tensor, curv: float) -> torch.Tensor:
    """Exact textbook Klein-ball Einstein midpoint on L_c^D (float64 reference)."""
    x64 = x.double()
    c = float(curv)
    x_time = torch.sqrt(1.0 / c + torch.sum(x64 ** 2, dim=-1, keepdim=True))
    # Klein ball of radius 1 / sqrt(c)
    k = x64 / (np.sqrt(c) * x_time)
    gamma = 1.0 / torch.sqrt(1.0 - c * torch.sum(k ** 2, dim=-1, keepdim=True))
    k_mean = torch.sum(gamma * k, dim=0) / torch.sum(gamma, dim=0)
    # Back to Lorentz space component
    return (k_mean / torch.sqrt(1.0 - c * torch.sum(k_mean ** 2))).float()


def run_unit_tests():
    print('=== [1/3] Mathematical unit tests for lorentz_centroid & dist_to_origin ===')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for c in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        for B in [1, 16, 128]:
            # Mix isotropic + directional shift to test both small & large centroid norms
            raw = torch.randn(B, 512, device=device) * 0.08 + 0.02
            x = L.exp_map0(raw, c).detach().requires_grad_(True)

            m_ours = L.lorentz_centroid(x, c)
            m_ref = reference_klein_einstein_midpoint(x.detach(), c)
            err_m = (m_ours - m_ref).abs().max().item()
            assert err_m < 1e-4, f'Centroid mismatch at c={c}, B={B}: {err_m}'

            if B == 1:
                err_id = (m_ours - x[0]).abs().max().item()
                assert err_id < 1e-5, f'B=1 identity failed at c={c}: {err_id}'

            d_ours = L.dist_to_origin(x, c)
            zeros = torch.zeros(1, 512, device=device)
            d_ref = L.pairwise_dist(x.detach(), zeros, c, eps=1e-7).squeeze(-1)
            err_d = (d_ours - d_ref).abs().max().item()
            assert err_d < 1e-4, f'dist_to_origin mismatch at c={c}, B={B}: {err_d}'

            loss = (L.dist_to_origin(m_ours, c) - 0.5) ** 2 + d_ours.mean()
            loss.backward()
            assert torch.isfinite(x.grad).all(), f'Non-finite grad at c={c}, B={B}'

        # Check gradient finiteness right at origin x = 0
        x0 = torch.zeros(4, 512, device=device, requires_grad=True)
        d0 = L.dist_to_origin(x0, c)
        d0.sum().backward()
        assert torch.isfinite(d0).all() and torch.isfinite(x0.grad).all(), f'Origin grad failed at c={c}'

    print('  PASS: lorentz_centroid & dist_to_origin match float64 Klein reference across all c in [0.1, 5.0].')

    print('=== [2/3] ReCon_meru forward/backward smoke test across all 4 centroid_modes ===')
    from utils.config import cfg_from_yaml_file
    from tools import builder

    cfg = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
    cfg.model.use_part_forward = True
    cfg.model.use_entail_loss = True
    cfg.model.use_centroid_loss = True
    cfg.model.centroid_weight = 0.1
    cfg.model.centroid_scale = [0.45, 0.55, 0.65]
    cfg.model.fast_teacher = True

    pts = torch.randn(8, 1024, 3, device=device)
    img = torch.randn(8, 3, 224, 224, device=device)
    texts = ['chair', 'table', 'airplane', 'car', 'lamp', 'sofa', 'cabinet', 'guitar']

    model = builder.model_builder(cfg.model).to(device)
    model.train()

    # Compare fast_teacher FP16 vs FP32 teacher output numerical parity
    with torch.no_grad():
        model.fast_teacher = False
        img_fp32 = model.encode_image(img)
        txt_fp32 = model.encode_text(['chair'] * 8)
        model.fast_teacher = True
        img_fp16 = model.encode_image(img)
    img_diff = (img_fp32 - img_fp16).abs().max().item()
    print(f'  fast_teacher image max abs diff vs FP32: {img_diff:.6f} (curv={model.curv.exp().item():.6f})')
    assert img_diff < 5e-3, f'fast_teacher diff too large: {img_diff}'

    for mode in ['legacy', 'fixed', 'adaptive', 'mean_radius']:
        model.centroid_mode = mode
        model.centroid_scale = [1.0, 1.2, 2.0] if mode == 'legacy' else [0.45, 0.55, 0.65]
        model.zero_grad()
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            loss, feats = model(pts, img, texts)
        assert torch.isfinite(loss), f'Non-finite loss in mode={mode}: {loss}'
        loss.backward()
        nan_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not nan_grads, f'Non-finite grads in mode={mode}: {nan_grads[:5]}'
        print(f'  PASS mode={mode:11s} | total_loss={loss.item():.5f} | sub={model.last_loss_dict}')

    print('=== [3/3] ALL UNIT TESTS PASSED ===')


def run_calibration(max_batches: int = 80, bench_batches: int = 12):
    from torch.utils.data import DataLoader
    from utils.config import cfg_from_yaml_file
    from datasets.build import build_dataset_from_cfg
    from tools import builder

    device = torch.device('cuda')
    cfg = cfg_from_yaml_file(os.path.join(ROOT, 'cfgs/pretrain/base_meru.yaml'))
    cfg.dataset.train.others.whole = True
    cfg.model.use_part_forward = True
    cfg.model.use_entail_loss = True
    cfg.model.use_centroid_loss = True
    cfg.model.centroid_mode = 'adaptive'
    cfg.model.centroid_weight = 0.1
    cfg.model.fast_teacher = True

    dataset = build_dataset_from_cfg(cfg.dataset.train._base_, cfg.dataset.train.others)
    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=8, drop_last=True, pin_memory=True)

    model = builder.model_builder(cfg.model).to(device)
    ckpt_ours = os.path.join(ROOT, 'experiments/base_meru/pretrain/meru_withHyploss2/ckpt-last-153.pth')
    if os.path.exists(ckpt_ours):
        sd = torch.load(ckpt_ours, map_location='cpu')
        state = sd['base_model'] if 'base_model' in sd else sd
        clean = {k.replace('module.', ''): v for k, v in state.items()}
        model.load_state_dict(clean, strict=False)
        print(f'Loaded reference checkpoint: {ckpt_ours}')

    model.eval()
    curv = float(model.curv.exp().item())
    print(f'Frozen MERU curvature c = {curv:.6f} (log c = {model.curv.item():.6f})')
    print(f'visual_alpha = {model.visual_alpha.exp().item():.6f}, textual_alpha = {model.textual_alpha.exp().item():.6f}, pts_alpha = {model.pts_alpha.exp().item():.6f}')

    stats = {k: [] for k in [
        'txt_feat_cent_r', 'txt_feat_mean_r', 'txt_part_cent_r', 'txt_part_mean_r',
        'img_feat_cent_r', 'img_feat_mean_r',
        'pts_ours_cent_r', 'pts_ours_mean_r', 'pts_part_ours_mean_r',
        'txt_feat_cos', 'img_feat_cos', 'pts_ours_cos',
        'cone_txt_pts_ok', 'cone_pts_img_ok', 'cone_pts_part_ok',
    ]}

    t0 = time.time()
    with torch.no_grad():
        for b_idx, (_, _, pc, img, text, _) in enumerate(loader):
            if b_idx >= max_batches:
                break
            pts = pc.to(device, non_blocking=True)
            img = img.to(device, non_blocking=True)

            txt_f = model.encode_text(text)
            txt_pf = model.encode_text_part(text)
            img_f = model.encode_image(img)

            neighborhood, center = model.group_divider(pts)
            _, _, x_full, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=True)
            _, _, x_part, _, _ = model.forward_features(pts, neighborhood, center, mask_config_block=False)
            pts_h = L.exp_map0(model.pts_proj(x_full.mean(1)) * model.pts_alpha.exp(), curv)
            pts_ph = L.exp_map0(model.pts_proj(x_part.mean(1)) * model.pts_alpha.exp(), curv)

            stats['txt_feat_cent_r'].append(L.dist_to_origin(L.lorentz_centroid(txt_f, curv), curv).item())
            stats['txt_feat_mean_r'].append(L.dist_to_origin(txt_f, curv).mean().item())
            stats['txt_part_cent_r'].append(L.dist_to_origin(L.lorentz_centroid(txt_pf, curv), curv).item())
            stats['txt_part_mean_r'].append(L.dist_to_origin(txt_pf, curv).mean().item())
            stats['img_feat_cent_r'].append(L.dist_to_origin(L.lorentz_centroid(img_f, curv), curv).item())
            stats['img_feat_mean_r'].append(L.dist_to_origin(img_f, curv).mean().item())
            stats['pts_ours_cent_r'].append(L.dist_to_origin(L.lorentz_centroid(pts_h, curv), curv).item())
            stats['pts_ours_mean_r'].append(L.dist_to_origin(pts_h, curv).mean().item())
            stats['pts_part_ours_mean_r'].append(L.dist_to_origin(pts_ph, curv).mean().item())

            for key, emb in [('txt_feat_cos', txt_f), ('img_feat_cos', img_f), ('pts_ours_cos', pts_h)]:
                u = torch.nn.functional.normalize(emb, dim=-1)
                sim = u @ u.T
                off_diag = (sim.sum() - sim.trace()) / (emb.shape[0] * (emb.shape[0] - 1))
                stats[key].append(off_diag.item())

            aper_txt = L.half_aperture(txt_f, curv)
            aper_pts = L.half_aperture(pts_h, curv)
            ext_tp = L.exterior_angle(txt_f, pts_h, curv)
            ext_pi = L.exterior_angle(pts_h, img_f, curv)
            ext_pp = L.exterior_angle(pts_h, pts_ph, curv)
            stats['cone_txt_pts_ok'].append((ext_tp <= aper_txt).float().mean().item())
            stats['cone_pts_img_ok'].append((ext_pi <= aper_pts).float().mean().item())
            stats['cone_pts_part_ok'].append((ext_pp <= aper_pts).float().mean().item())

    print(f'\n=== Teacher & Reference Radius Calibration ({max_batches} batches x 128, {time.time()-t0:.1f}s) ===')
    for k, v in stats.items():
        print(f'  {k:22s}: {np.mean(v):.4f} +/- {np.std(v):.4f}')

    # Speed benchmark on real ShapeNet batches
    print(f'\n=== Training Step Speed Benchmark ({bench_batches} batches x 128) ===')
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    cached_batches = []
    for b_idx, (_, _, pc, img, text, _) in enumerate(loader):
        if b_idx >= bench_batches + 2:
            break
        cached_batches.append((pc.to(device), img.to(device), text))

    for label, fast_t, use_amp in [
        ('FP32 baseline (original)', False, False),
        ('fast_teacher (FP16 teacher)', True, False),
        ('fast_teacher + BF16 AMP', True, True),
    ]:
        model.fast_teacher = fast_t
        torch.cuda.synchronize()
        # warmup 2 batches
        for pts, img, text in cached_batches[:2]:
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16):
                loss, _ = model(pts, img, text)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ts = time.time()
        for pts, img, text in cached_batches[2:]:
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16):
                loss, _ = model(pts, img, text)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - ts) / bench_batches
        ep_s = dt * 409
        print(f'  {label:30s}: {dt:.3f} s/batch -> est {ep_s:.1f} s/epoch ({ep_s * 300 / 3600:.2f} h / 300ep)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['unit', 'calibrate', 'both'], default='both')
    p.add_argument('--batches', type=int, default=80)
    args = p.parse_args()
    if args.mode in ('unit', 'both'):
        run_unit_tests()
    if args.mode in ('calibrate', 'both'):
        run_calibration(max_batches=args.batches)
