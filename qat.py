"""Quantization-aware training with learned step sizes (LSQ) and knowledge distillation.

Starts from a trained FP32 run: folds batch normalization, inserts the quantizers of --spec,
initializes the ranges with the bit-width-aware rule (4-bit activations clipped at the 99.9th
percentile, min-max otherwise) and fine-tunes weights and step sizes. The epoch with the best
validation accuracy is kept and tested against the same model in FP32.

  # SQ-IQFormer, 4-bit weights and activations
  python qat.py --run runs/sq_s1 --spec all=W4A4 --teachers runs/sq_s{1..5} --out runs/sq_w4a4_s1
  # mixed variant: stems, fusion and classifier at 8 bits
  python qat.py --run runs/sq_s1 --spec all=W4A4,STEM=W8A8,FUSION=W8A8,HEAD=W8A8 --aug phase \
                --teachers runs/sq_s{1..5} --out runs/sq_mixed_s1
  # control: the same fine-tuning without quantization
  python qat.py --run runs/iqformer_s1 --spec FP32 --teachers runs/iqformer_s{1..3} --out runs/control_s1
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sqiq.data import load_rml2016a, to_device, augment
from sqiq.metrics import predict, summarize, paired, save_json
from sqiq.quant import quantize_model, calibrate, set_learnable, ActQuant, WeightQuant
from sqiq.runs import load_run, read_config


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset/RML2016.10a_dict.pkl')
    p.add_argument('--run', required=True, help='trained FP32 run folder')
    p.add_argument('--spec', default='all=W4A4')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4, help='learning rate of the weights')
    p.add_argument('--lr-scale', type=float, default=1e-3, help='learning rate of the step sizes')
    p.add_argument('--aug', default='rot90', choices=['none', 'rot90', 'phase'])
    p.add_argument('--calib-method', default='auto', choices=['minmax', 'percentile', 'auto'])
    p.add_argument('--pct', type=float, default=99.9)
    p.add_argument('--calib-seed', type=int, default=0)
    p.add_argument('--teachers', nargs='*', default=[])
    p.add_argument('--kd-alpha', type=float, default=0.7)
    p.add_argument('--kd-t', type=float, default=3.0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(vars(args), model=read_config(args.run)['model'])
    with open(os.path.join(args.out, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    dev = torch.device(args.device)
    d = load_rml2016a(args.data)
    t = to_device(d, dev)

    fp_model = load_run(args.run, dev)
    fp_pred = predict(fp_model, t['Xte']).argmax(1).numpy()
    teachers = [load_run(r, dev) for r in args.teachers]
    if args.spec.upper() == 'FP32':
        q = copy.deepcopy(fp_model)
    else:
        q = quantize_model(fp_model, args.spec)
    rng = np.random.default_rng(args.calib_seed)
    cal = torch.from_numpy(rng.choice(len(d['ytr']), 1024, replace=False)).to(dev)
    calibrate(q, t['Xtr'][cal], args.calib_method, args.pct)
    ptq_acc = float((predict(q, t['Xte']).argmax(1).numpy() == d['yte']).mean())
    print(f'FP32 {100 * (fp_pred == d["yte"]).mean():.2f}%   PTQ {args.spec} {100 * ptq_acc:.2f}%', flush=True)

    set_learnable(q, True)
    steps_ = [m.scale for m in q.modules() if isinstance(m, (ActQuant, WeightQuant))
              and isinstance(getattr(m, 'scale', None), nn.Parameter) and m.scale.requires_grad]
    ids = set(id(s) for s in steps_)
    weights = [w for w in q.parameters() if id(w) not in ids and w.requires_grad]
    opt = torch.optim.AdamW([{'params': weights, 'lr': args.lr, 'weight_decay': 0.0},
                             {'params': steps_, 'lr': args.lr_scale, 'weight_decay': 0.0}])
    total = args.epochs * math.ceil(len(d['ytr']) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    ce = nn.CrossEntropyLoss()

    best, n, log = -1.0, len(d['ytr']), []
    ckpt = os.path.join(args.out, 'qat_best.pt')
    for ep in range(args.epochs):
        t0 = time.time()
        q.train()
        for m in q.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eval()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            if len(idx) < 2:
                continue
            xb = augment(t['Xtr'][idx], args.aug)
            out = q(xb)
            loss = ce(out, t['ytr'][idx])
            if teachers:
                with torch.no_grad():
                    tl = sum(tm(xb) for tm in teachers) / len(teachers)
                T = args.kd_t
                kd = F.kl_div(F.log_softmax(out / T, 1), F.softmax(tl / T, 1), reduction='batchmean') * T * T
                loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        va = float((predict(q, t['Xva']).argmax(1) == t['yva'].cpu()).float().mean())
        log.append(dict(epoch=ep, val_acc=va, sec=round(time.time() - t0, 1)))
        print(f'ep {ep:2d}  val {100 * va:.2f}%  {log[-1]["sec"]:.0f}s', flush=True)
        if va > best:
            best = va
            torch.save(q.state_dict(), ckpt)
    with open(os.path.join(args.out, 'log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)

    q.load_state_dict(torch.load(ckpt, map_location=dev))
    pr = predict(q, t['Xte']).argmax(1).numpy()
    res = summarize(pr, d['yte'], d['ste'])
    res['paired_vs_fp32'] = paired(fp_pred, pr, d['yte'], d['ste'])
    res['ptq_overall'] = ptq_acc
    res['fp32_overall'] = float((fp_pred == d['yte']).mean())
    res['best_val_acc'] = best
    save_json(res, os.path.join(args.out, 'test_metrics.json'))
    print(f"QAT {args.spec}: {100 * res['overall']:.2f}%  (PTQ {100 * ptq_acc:.2f}%, "
          f"change vs FP32 {res['paired_vs_fp32']['delta_pp']:+.2f} pp)")


if __name__ == '__main__':
    main()
