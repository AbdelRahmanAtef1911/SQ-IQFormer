"""Test accuracy at every SNR level for FP32 runs (train.py) or quantized runs (qat.py).

  python evaluate.py --runs checkpoints/sq_w4a4_s1 checkpoints/sq_w4a4_s2 checkpoints/sq_w4a4_s3
  python evaluate.py --runs runs/sq_s* --csv results/my_per_snr.csv

Several runs are averaged, as in the paper.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch

from sqiq.data import load_rml2016a, to_device
from sqiq.metrics import predict, summarize
from sqiq.runs import load_run, load_qat_run


def load_any(run, dev):
    if os.path.exists(os.path.join(run, 'qat_best.pt')):
        return load_qat_run(run, dev)
    return load_run(run, dev)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset/RML2016.10a_dict.pkl')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--csv', default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)
    runs = sorted(set(sum([glob.glob(r) or [r] for r in args.runs], [])))
    dev = torch.device(args.device)
    d = load_rml2016a(args.data)
    t = to_device(d, dev)

    cols = {}
    for run in runs:
        res = summarize(predict(load_any(run, dev), t['Xte']).argmax(1).numpy(), d['yte'], d['ste'])
        cols[os.path.basename(run.rstrip('/'))] = pd.Series(res['per_snr']) * 100
        print(f"{run}: {100 * res['overall']:.2f}%")
    table = pd.DataFrame(cols)
    table['mean'] = table.mean(axis=1)
    snr = table.index.values
    m = table['mean']
    print('\nSNR (dB)  accuracy (%)')
    for s, v in m.items():
        print(f'{s:8d}  {v:6.2f}')
    print(f"\n-20..0 dB {m[snr <= 0].mean():.2f}   -6..0 dB {m[(snr >= -6) & (snr <= 0)].mean():.2f}   "
          f"0..18 dB {m[snr >= 0].mean():.2f}   highest {m.max():.2f}   overall {m.mean():.2f}")
    if len(runs) > 1:
        print(f'overall, mean of {len(runs)} models: {np.mean(table.drop(columns="mean").mean()):.2f} '
              f'+- {np.std(table.drop(columns="mean").mean(), ddof=1):.2f}')
    if args.csv:
        table.round(3).to_csv(args.csv, index_label='SNR')


if __name__ == '__main__':
    main()
