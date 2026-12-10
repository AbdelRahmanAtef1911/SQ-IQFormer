"""Train a full-precision model.

  # IQFormer with the released recipe
  python train.py --model iqformer --seed 1 --out runs/iqformer_s1
  # SQ-IQFormer (FP32): random carrier-phase rotation, 100 epochs, cosine schedule
  python train.py --model iqformer --recipe sq --seed 1 --out runs/sq_s1
  # SQ-IQFormer-Lite: half width, distilled from the five SQ-IQFormer models
  python train.py --model iqformer_lite --recipe sq --teachers runs/sq_s{1..5} --seed 1 --out runs/lite_s1

The best epoch on the validation set is kept. The test set is scored only with --test.
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sqiq.data import load_rml2016a, to_device, augment
from sqiq.metrics import predict, summarize, save_json
from sqiq.models import MODELS, build_model, count_params
from sqiq.runs import load_run

RECIPES = {
    'released': dict(epochs=60, sched='plateau', warmup=0, patience=10, aug='none'),
    'sq': dict(epochs=100, sched='cosine', warmup=5, patience=0, aug='phase'),
}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset/RML2016.10a_dict.pkl')
    p.add_argument('--model', default='iqformer', choices=MODELS)
    p.add_argument('--recipe', default='released', choices=list(RECIPES))
    p.add_argument('--epochs', type=int)
    p.add_argument('--sched', choices=['plateau', 'cosine'])
    p.add_argument('--warmup', type=int)
    p.add_argument('--patience', type=int, help='early stopping; 0 = off')
    p.add_argument('--aug', choices=['none', 'phase', 'rot90'])
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min-lr', type=float, default=5e-5)
    p.add_argument('--wd', type=float, default=0.01)
    p.add_argument('--input-norm', action='store_true', help='unit-RMS input scaling (MCLDNN)')
    p.add_argument('--teachers', nargs='*', default=[], help='run folders whose mean output teaches this model')
    p.add_argument('--kd-alpha', type=float, default=0.7)
    p.add_argument('--kd-t', type=float, default=3.0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--test', action='store_true', help='also score the test set')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args(argv)
    for k, v in RECIPES[a.recipe].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def kd_loss(student, teacher, T):
    return F.kl_div(F.log_softmax(student / T, 1), F.softmax(teacher / T, 1), reduction='batchmean') * T * T


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    dev = torch.device(a.device)
    d = load_rml2016a(a.data)
    t = to_device(d, dev)
    model = build_model(a.model, input_norm=a.input_norm).to(dev)
    print(f'{a.model}: {count_params(model):,} parameters, recipe {a.recipe}, device {dev}')
    with open(os.path.join(a.out, 'config.json'), 'w') as f:
        json.dump(vars(a), f, indent=1)

    teachers = [load_run(r, dev) for r in a.teachers]
    for tm in teachers:
        tm.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.sched == 'plateau':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=3, min_lr=a.min_lr)
    else:
        f_min = a.min_lr / a.lr

        def lr_factor(e):
            if e < a.warmup:
                return (e + 1) / a.warmup
            prog = (e - a.warmup) / max(1, a.epochs - a.warmup)
            return f_min + (1 - f_min) * 0.5 * (1 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    ce = nn.CrossEntropyLoss()
    best, bad, log = -1.0, 0, []
    ckpt = os.path.join(a.out, 'best.pt')
    n = len(t['ytr'])
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, device=dev)
        tot, corr = 0.0, 0
        for i in range(0, n, a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            xb, yb = augment(t['Xtr'][idx], a.aug), t['ytr'][idx]
            out = model(xb)
            loss = ce(out, yb)
            if teachers:
                with torch.no_grad():
                    tl = sum(tm(xb) for tm in teachers) / len(teachers)
                loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd_loss(out, tl, a.kd_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            corr += (out.argmax(1) == yb).sum().item()
        vlog = predict(model, t['Xva'])
        yva = torch.from_numpy(d['yva'])
        vl = ce(vlog, yva).item()
        va = (vlog.argmax(1) == yva).float().mean().item()
        sched.step(vl) if a.sched == 'plateau' else sched.step()
        row = dict(epoch=ep, train_loss=tot / n, train_acc=corr / n, val_loss=vl, val_acc=va,
                   lr=opt.param_groups[0]['lr'], sec=round(time.time() - t0, 1))
        log.append(row)
        mark = ''
        if va > best:
            best, bad, mark = va, 0, '  *'
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"ep {ep:3d}  train {row['train_loss']:.4f}/{row['train_acc']:.4f}  val {vl:.4f}/{va:.4f}  "
              f"lr {row['lr']:.2e}  {row['sec']}s{mark}", flush=True)
        if a.patience and bad >= a.patience:
            print(f'early stop at epoch {ep}')
            break
    with open(os.path.join(a.out, 'log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    res = summarize(predict(model, t['Xva']).argmax(1).numpy(), d['yva'], d['sva'])
    save_json(res, os.path.join(a.out, 'val_metrics.json'))
    print(f"validation {100 * res['overall']:.2f}%")
    if a.test:
        res = summarize(predict(model, t['Xte']).argmax(1).numpy(), d['yte'], d['ste'])
        save_json(res, os.path.join(a.out, 'test_metrics.json'))
        print(f"test {100 * res['overall']:.2f}%  (-20..0 dB {100 * res['mean_snr_le0']:.2f}%, "
              f"0..18 dB {100 * res['mean_snr_ge0']:.2f}%)")


if __name__ == '__main__':
    main()
