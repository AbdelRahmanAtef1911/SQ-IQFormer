"""End-to-end check on a small synthetic dataset (CPU, about two minutes): python tests/test_pipeline.py"""
import os
import pickle
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import evaluate  # noqa: E402
import ptq  # noqa: E402
import qat  # noqa: E402
import train  # noqa: E402
from sqiq.data import CLASSES  # noqa: E402
from sqiq.models import build_model, count_params  # noqa: E402
from sqiq.quant import quantize_model, calibrate  # noqa: E402


def fake_dataset(path, per_cell=20):
    rng = np.random.default_rng(0)
    data = {(c, s): (0.01 * rng.standard_normal((per_cell, 2, 128))).astype(np.float32)
            for c in CLASSES for s in range(-20, 20, 2)}
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def main():
    assert count_params(build_model('iqformer')) == 355049
    assert count_params(build_model('iqformer_lite')) == 91133
    m = build_model('iqformer').eval()
    q = quantize_model(m, 'all=W4A4')
    calibrate(q, torch.randn(16, 2, 128) * 0.01, 'auto', 99.9)
    assert q(torch.randn(1, 2, 128)).shape == (1, 11)          # single-window inference

    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, 'rml.pkl')
        fake_dataset(data)
        common = ['--data', data, '--device', 'cpu']
        for k in (1, 2):
            train.main(['--model', 'iqformer', '--recipe', 'sq', '--epochs', '1', '--warmup', '1', '--seed', str(k),
                        '--test', '--out', f'{tmp}/sq_s{k}'] + common)
        train.main(['--model', 'iqformer_lite', '--recipe', 'sq', '--epochs', '1', '--warmup', '1',
                    '--teachers', f'{tmp}/sq_s1', f'{tmp}/sq_s2', '--out', f'{tmp}/lite_s1'] + common)
        ptq.main(['--runs', f'{tmp}/sq_s1', '--preset', 'custom', '--specs', 'all=W8A8', 'all=W4A4',
                  '--calib', '256', '--calib-method', 'auto', '--out', f'{tmp}/ptq'] + common)
        qat.main(['--run', f'{tmp}/sq_s1', '--spec', 'all=W4A4', '--epochs', '1', '--teachers', f'{tmp}/sq_s1',
                  f'{tmp}/sq_s2', '--out', f'{tmp}/sq_w4a4_s1'] + common)
        qat.main(['--run', f'{tmp}/sq_s1', '--spec', 'all=W4A4,STEM=W8A8,FUSION=W8A8,HEAD=W8A8', '--aug', 'phase',
                  '--epochs', '1', '--out', f'{tmp}/sq_mixed_s1'] + common)
        evaluate.main(['--runs', f'{tmp}/sq_s1', f'{tmp}/sq_w4a4_s1', f'{tmp}/sq_mixed_s1', f'{tmp}/lite_s1',
                       '--csv', f'{tmp}/per_snr.csv'] + common)
        assert os.path.exists(f'{tmp}/per_snr.csv')
    print('\nall checks passed')


if __name__ == '__main__':
    main()
