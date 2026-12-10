"""Run folders: config.json (how the model was built) and best.pt / qat_best.pt (weights)."""
import json
import os

import torch

from .models import build_model
from .quant import quantize_model, calibrate


def read_config(run):
    for name in ('config.json', 'metrics.json'):
        path = os.path.join(run, name)
        if os.path.exists(path):
            cfg = json.load(open(path))
            return cfg.get('args', cfg)
    raise FileNotFoundError(f'no config.json in {run}')


def model_from_config(cfg):
    name = cfg['model']
    if name == 'iqformer' and cfg.get('act', 'gelu') == 'relu':
        name = 'iqformer_relu'
    return build_model(name, input_norm=cfg.get('input_norm', False))


def load_run(run, device='cpu'):
    """Full-precision model of a run folder written by train.py."""
    model = model_from_config(read_config(run)).to(device)
    model.load_state_dict(torch.load(os.path.join(run, 'best.pt'), map_location=device))
    return model.eval()


def load_qat_run(run, device='cpu'):
    """Quantized model of a run folder written by qat.py. The learned step sizes are stored in the
    checkpoint, so no calibration data is needed."""
    cfg = read_config(run)
    q = quantize_model(model_from_config(cfg).to(device), cfg['spec'])
    calibrate(q, torch.randn(8, 2, 128, device=device))      # creates every quantizer parameter
    q.load_state_dict(torch.load(os.path.join(run, 'qat_best.pt'), map_location=device))
    return q.eval()
