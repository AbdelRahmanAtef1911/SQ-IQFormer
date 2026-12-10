"""RadioML 2016.10A: loading, the train/val/test split of the IQFormer code, STFT and augmentation."""
import os

import numpy as np
import torch
from scipy.signal import get_window
from sklearn.model_selection import train_test_split

CLASSES = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']


def load_rml2016a(path, seed=233, cache=True, verbose=True):
    """Return X (N,2,128) float32, y (N,) and snr (N,) for the 'tr', 'va' and 'te' parts.

    Every (class, SNR) cell is split 80/20 into train+val / test and the 80 % part 75/25 into
    train / val, both with random_state=233, as in the released IQFormer code:
    132,000 / 44,000 / 44,000 windows.
    """
    cache_file = f'{path}.split{seed}.npz'
    if cache and os.path.exists(cache_file):
        return dict(np.load(cache_file))
    import pandas as pd
    data = pd.read_pickle(path)
    parts = {k: ([], [], []) for k in ('tr', 'va', 'te')}
    for (label, snr), samples in data.items():
        labels = np.full(len(samples), CLASSES.index(label))
        snrs = np.full(len(samples), snr)
        X, x, Y, y, S, s = train_test_split(samples, labels, snrs, test_size=0.2, random_state=seed, stratify=labels)
        tr, va, ytr, yva, s_tr, s_va = train_test_split(X, Y, S, test_size=0.25, random_state=seed, stratify=Y)
        for key, arrays in (('tr', (tr, ytr, s_tr)), ('va', (va, yva, s_va)), ('te', (x, y, s))):
            for lst, a in zip(parts[key], arrays):
                lst.append(a)
    d = {}
    for key, (a, b, c) in parts.items():
        d['X' + key] = np.concatenate(a).astype(np.float32)
        d['y' + key] = np.concatenate(b).astype(np.int64)
        d['s' + key] = np.concatenate(c).astype(np.int64)
    if cache:
        np.savez(cache_file, **d)
    if verbose:
        print(f"train {len(d['ytr'])}  val {len(d['yva'])}  test {len(d['yte'])}")
    return d


def to_device(d, device):
    return {k: torch.from_numpy(v).to(device) for k, v in d.items()}


_WINDOWS = {}


def stft_real(i_row, nbins=32, nfft=128):
    """Real part of scipy.signal.stft(i_row, 1.0, 'blackman', 31, 30, nfft), lowest `nbins` bins.

    i_row: (B,128). Returns (B,1,nbins,128). Computed in torch so that it runs on the GPU.
    """
    key = str(i_row.device)
    if key not in _WINDOWS:
        _WINDOWS[key] = torch.from_numpy(get_window('blackman', 31).astype(np.float32)).to(i_row.device)
    w = _WINDOWS[key]
    frames = torch.nn.functional.pad(i_row, (15, 15)).unfold(-1, 31, 1) * w
    spec = torch.fft.rfft(frames, n=nfft) / w.sum()
    return spec[..., :nbins].transpose(1, 2).real.unsqueeze(1)


def phase_rotate(x):
    """Rotate every window by its own random carrier phase, uniform in [0, 2*pi)."""
    t = torch.rand(x.shape[0], 1, device=x.device) * (2 * np.pi)
    c, s = torch.cos(t), torch.sin(t)
    i, q = x[:, 0], x[:, 1]
    return torch.stack([i * c - q * s, i * s + q * c], 1)


def rotate90(x):
    """Rotate every window by a random multiple of 90 degrees."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    i, q = x[:, 0], x[:, 1]
    ri = torch.stack([i, -q, -i, q], 0)
    rq = torch.stack([q, i, -q, -i], 0)
    ar = torch.arange(x.shape[0], device=x.device)
    return torch.stack([ri[k, ar], rq[k, ar]], 1)


def augment(x, kind):
    if kind == 'phase':
        return phase_rotate(x)
    if kind == 'rot90':
        return rotate90(x)
    return x
