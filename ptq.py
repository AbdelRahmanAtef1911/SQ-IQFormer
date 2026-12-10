"""Post-training quantization of trained models, compared with each model's own FP32 version.

  python ptq.py --runs runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 --preset whole --out results/ptq_whole
  python ptq.py --runs runs/iqformer_s* --preset groups --out results/ptq_groups
  python ptq.py --runs runs/sq_s* --preset whole --calib-method auto --out results/ptq_sq

Specs: 'all=W4A8', 'CONV=W4A4', 'all=W4A4,FUSION=W8A8', ... Groups: STEM, FUSION, CONVENC, LOCAL,
FFN (family CONV), ATTN, LSTM, HEAD.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch

from sqiq.data import load_rml2016a, to_device
from sqiq.metrics import predict, summarize, paired, tost
from sqiq.quant import quantize_model, calibrate, QConv, QLinear, QLSTM
from sqiq.runs import load_run

PRESETS = {
    'whole': ['all=W8A8', 'all=W6A6', 'all=W4A8', 'all=W4A6', 'all=W4A4', 'all=W3A8', 'all=W2A2',
              'all=W8A32', 'all=W4A32'],
    'families': [f'{g}={q}' for g in ('CONV', 'ATTN', 'LSTM', 'HEAD')
                 for q in ('W8A8', 'W6A6', 'W4A4', 'W4A32', 'W32A4')],
    'groups': [f'{g}={q}' for g in ('STEM', 'FUSION', 'CONVENC', 'LOCAL', 'FFN', 'ATTN', 'LSTM', 'HEAD')
               for q in ('W4A4', 'W32A4')],
}


def weight_bytes(qmodel):
    """Quantized weights at their bit width, every other parameter at 32 bits."""
    bits, counted = 0, set()
    for m in qmodel.modules():
        if isinstance(m, (QConv, QLinear)):
            w = m.conv.weight if isinstance(m, QConv) else m.lin.weight
            bits += w.numel() * (m.wq.bits or 32)
            counted.add(id(w))
        elif isinstance(m, QLSTM):
            for name, p in m.lstm.named_parameters():
                if name.startswith('weight'):
                    bits += p.numel() * (m.wih_q[0].bits or 32)
                    counted.add(id(p))
    bits += sum(p.numel() * 32 for p in qmodel.parameters() if id(p) not in counted)
    return bits / 8


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset/RML2016.10a_dict.pkl')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--preset', default='whole', choices=list(PRESETS) + ['custom'])
    p.add_argument('--specs', nargs='*', default=[])
    p.add_argument('--calib', type=int, default=1024, help='calibration windows from the training set')
    p.add_argument('--calib-seed', type=int, default=0)
    p.add_argument('--calib-method', default='minmax', choices=['minmax', 'percentile', 'auto'],
                   help='auto: clip activations of 4 bits or fewer at --pct, min-max for wider ones')
    p.add_argument('--pct', type=float, default=99.9)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)

    runs = sorted(set(sum([glob.glob(r) or [r] for r in args.runs], [])))
    specs = args.specs if args.preset == 'custom' else PRESETS[args.preset] + args.specs
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    d = load_rml2016a(args.data)
    t = to_device(d, dev)
    rng = np.random.default_rng(args.calib_seed)
    x_cal = t['Xtr'][torch.from_numpy(rng.choice(len(d['ytr']), args.calib, replace=False)).to(dev)]

    rows, deltas = [], {}
    for run in runs:
        model = load_run(run, dev)
        fp = predict(model, t['Xte']).argmax(1).numpy()
        s = summarize(fp, d['yte'], d['ste'])
        rows.append(dict(run=run, spec='FP32', overall=s['overall'], delta_pp=0.0, changed=0, worse=0, better=0,
                         mcnemar_p=1.0, weight_MB=sum(q.numel() for q in model.parameters()) * 4 / 1e6,
                         per_snr=json.dumps(s['per_snr'])))
        print(f'\n{run}: FP32 {100 * s["overall"]:.2f}%')
        for spec in specs:
            q = quantize_model(model, spec)
            calibrate(q, x_cal, args.calib_method, args.pct)
            pr = predict(q, t['Xte']).argmax(1).numpy()
            s = summarize(pr, d['yte'], d['ste'])
            pc = paired(fp, pr, d['yte'], d['ste'])
            rows.append(dict(run=run, spec=spec, overall=s['overall'], delta_pp=pc['delta_pp'],
                             changed=pc['changed'], worse=pc['worse'], better=pc['better'],
                             mcnemar_p=pc['mcnemar_p'], weight_MB=weight_bytes(q) / 1e6,
                             per_snr=json.dumps(s['per_snr'])))
            deltas.setdefault(spec, []).append(pc['delta_pp'])
            print(f'  {spec:34s} {100 * s["overall"]:6.2f}%  change {pc["delta_pp"]:+7.2f} pp  '
                  f'McNemar p={pc["mcnemar_p"]:.3g}  {rows[-1]["weight_MB"]:.3f} MB')
            del q

    with open(os.path.join(args.out, 'ptq_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for spec, dl in deltas.items():
        acc = [r['overall'] for r in rows if r['spec'] == spec]
        tt = tost(dl)
        summary.append(dict(spec=spec, models=len(acc), acc_mean=100 * np.mean(acc),
                            change_pp=np.mean(dl), change_sd=np.std(dl, ddof=1) if len(dl) > 1 else 0.0,
                            tost_p=tt.get('p_tost')))
    with open(os.path.join(args.out, 'ptq_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f'\nwrote {args.out}/ptq_runs.csv and ptq_summary.csv')


if __name__ == '__main__':
    main()
