"""
Helper parser & selector for the Plan 2 overnight downstream screening pipeline:
  - --mode stageA: parse MN40 1k 85/15 val-split logs, select mean_radius & fixed winners
    by last-10-epoch mean val accuracy (tie-break by best_acc), write stageA_summary.json.
  - --mode stageB: parse ShapeNetPart train/val 60-epoch logs, write stageB_summary.json.
  - --mode stageC: parse Few-shot 40-fold logs for each model, write stageC_fewshot_summary.json.
"""

import argparse
import glob
import json
import os
import re
import numpy as np


def parse_mn40_log(log_path):
    epochs = []
    accs = []
    best_acc = -1.0
    best_ep = -1
    pat = re.compile(r'\[Validation\]\s+EPOCH:\s*(\d+)\s+acc\s*=\s*([0-9.]+),\s*best_acc\s*=\s*([0-9.]+)')
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            m = pat.search(line)
            if m:
                ep = int(m.group(1))
                acc = float(m.group(2))
                epochs.append(ep)
                accs.append(acc)
                if acc > best_acc:
                    best_acc = acc
                    best_ep = ep
    if not accs:
        raise RuntimeError('No validation entries found in %s' % log_path)
    last10 = accs[-10:] if len(accs) >= 10 else accs
    return {
        'log_path': log_path,
        'num_val_epochs': len(accs),
        'last_epoch': epochs[-1],
        'last_acc': accs[-1],
        'last10_mean': float(np.mean(last10)),
        'last10_std': float(np.std(last10)),
        'best_acc': best_acc,
        'best_epoch': best_ep,
    }


def run_stageA(out_dir):
    specs = {
        'meanrad': [
            ('meanrad_ep275', 'experiments/base_meru/pretrain/centroid_meanrad_ew001_cw001/ckpt-epoch-275.pth'),
            ('meanrad_ep295', 'experiments/base_meru/pretrain/centroid_meanrad_ew001_cw001_from250/ckpt-last.pth'),
        ],
        'fixed': [
            ('fixed_ep250', 'experiments/base_meru/pretrain/centroid_fixed_ew001_cw0001/ckpt-epoch-250.pth'),
            ('fixed_ep300', 'experiments/base_meru/pretrain/centroid_fixed_ew001_cw0001/ckpt-epoch-300.pth'),
        ],
    }
    summary = {'runs': {}, 'winners': {}}
    for family, items in specs.items():
        best_choice = None
        for tag, ckpt in items:
            lp = os.path.join(out_dir, 'stageA_%s.log' % tag)
            res = parse_mn40_log(lp)
            res['tag'] = tag
            res['ckpt'] = ckpt
            summary['runs'][tag] = res
            score = (res['last10_mean'], res['best_acc'])
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, tag, ckpt, res)
        summary['winners'][family] = {
            'tag': best_choice[1],
            'ckpt': best_choice[2],
            'last10_mean': best_choice[3]['last10_mean'],
            'best_acc': best_choice[3]['best_acc'],
            'last_acc': best_choice[3]['last_acc'],
        }

    out_path = os.path.join(out_dir, 'stageA_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def parse_seg_log(log_path):
    ep_pat = re.compile(
        r'Epoch\s+(\d+)\s+test Accuracy:\s*([0-9.]+)\s+Class avg mIOU:\s*([0-9.]+)\s+Inctance avg mIOU:\s*([0-9.]+)'
    )
    insts, clss, eps = [], [], []
    best_inst, best_cls = -1.0, -1.0
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            m = ep_pat.search(line)
            if m:
                eps.append(int(m.group(1)))
                clss.append(float(m.group(3)) * 100.0)
                insts.append(float(m.group(4)) * 100.0)
            if 'Best class avg mIOU is:' in line:
                best_cls = float(line.strip().split()[-1]) * 100.0
            if 'Best inctance avg mIOU is:' in line:
                best_inst = float(line.strip().split()[-1]) * 100.0
    last5_inst = insts[-5:] if len(insts) >= 5 else insts
    last5_cls = clss[-5:] if len(clss) >= 5 else clss
    return {
        'log_path': log_path,
        'last_epoch': eps[-1] if eps else -1,
        'best_inst_miou': best_inst,
        'best_cls_miou': best_cls,
        'last5_inst_miou_mean': float(np.mean(last5_inst)) if last5_inst else -1.0,
        'last5_cls_miou_mean': float(np.mean(last5_cls)) if last5_cls else -1.0,
        'last_inst_miou': insts[-1] if insts else -1.0,
        'last_cls_miou': clss[-1] if clss else -1.0,
    }


def run_stageB(out_dir):
    logs = sorted(glob.glob(os.path.join(out_dir, 'stageB_*.log')))
    summary = {'runs': {}}
    for lp in logs:
        tag = os.path.basename(lp)[len('stageB_'):-len('.log')]
        summary['runs'][tag] = parse_seg_log(lp)
    out_path = os.path.join(out_dir, 'stageB_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def run_stageC(out_dir):
    # Logs stored as stageC_<model_tag>_<way>w<shot>s_f<fold>.log
    logs = sorted(glob.glob(os.path.join(out_dir, 'stageC_*.log')))
    pat = re.compile(r'^stageC_(.+)_(5w10s|5w20s|10w10s|10w20s)_f(\d+)\.log$')
    grouped = {}
    for lp in logs:
        m = pat.match(os.path.basename(lp))
        if not m:
            continue
        model_tag, setting, fold = m.group(1), m.group(2), int(m.group(3))
        res = parse_mn40_log(lp)
        grouped.setdefault(model_tag, {}).setdefault(setting, []).append({
            'fold': fold,
            'best_acc': res['best_acc'],
            'last_acc': res['last_acc'],
        })
    summary = {}
    for model_tag, settings in grouped.items():
        summary[model_tag] = {}
        for setting in ['5w10s', '5w20s', '10w10s', '10w20s']:
            items = sorted(settings.get(setting, []), key=lambda x: x['fold'])
            if not items:
                continue
            bests = [x['best_acc'] for x in items]
            lasts = [x['last_acc'] for x in items]
            summary[model_tag][setting] = {
                'num_folds': len(items),
                'best_mean': float(np.mean(bests)),
                'best_std': float(np.std(bests)),
                'last_mean': float(np.mean(lasts)),
                'last_std': float(np.std(lasts)),
                'per_fold_best': bests,
                'per_fold_last': lasts,
            }
    out_path = os.path.join(out_dir, 'stageC_fewshot_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['stageA', 'stageB', 'stageC'])
    p.add_argument('--out_dir', required=True)
    args = p.parse_args()
    if args.mode == 'stageA':
        run_stageA(args.out_dir)
    elif args.mode == 'stageB':
        run_stageB(args.out_dir)
    elif args.mode == 'stageC':
        run_stageC(args.out_dir)


if __name__ == '__main__':
    main()
