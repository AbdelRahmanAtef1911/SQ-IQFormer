"""SQ-IQFormer and the comparison networks.

SQIQFormer wraps the unchanged IQFormer of Shao et al. (model/IQFormer.py). It computes the STFT
input in torch and keeps the batch dimension for single-window inference. width=64 is the
original network (355,049 parameters), width=32 is SQ-IQFormer-Lite (91,133 parameters).
"""
import os
import sys

import torch
import torch.nn as nn

from .data import stft_real

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class SQIQFormer(nn.Module):
    def __init__(self, num_classes=11, width=64, act='gelu'):
        super().__init__()
        from model.IQFormer import IQFormer
        self.m = IQFormer([2, 3, 2], embed_dims=[width] * 3, mlp_ratios=4, act_layer=nn.GELU,
                          num_classes=num_classes, down_patch_size=3, down_stride=2, down_pad=1,
                          drop_rate=0.2, drop_path_rate=0., use_layer_scale=False,
                          layer_scale_init_value=1e-5, fork_feat=False, vit_num=1)
        if act == 'relu':
            _gelu_to_relu(self.m)

    def forward(self, x):
        m = self.m
        s = m.BN_stft(stft_real(x[:, 0]))
        x = m.BN(x)
        x = m.patch_embedIQ(x)
        s = m.patch_embedSTFT(s).squeeze(2)
        x = m.fusion(x, s)
        x, _ = m.patch_LSTM(x.permute(0, 2, 1))
        x = m.forward_tokens(x.permute(0, 2, 1))
        x = m.norm(x)
        return m.head(m.globalavgpool(x))


def _gelu_to_relu(module):
    for name, child in module.named_children():
        if isinstance(child, nn.GELU):
            setattr(module, name, nn.ReLU())
        else:
            _gelu_to_relu(child)


class MLP(nn.Module):
    def __init__(self, num_classes=11, hidden=(512, 256, 128), drop=0.3):
        super().__init__()
        layers, d = [nn.Flatten()], 256
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """VGG-style 1-D CNN: five conv-pool blocks and three dense layers."""
    def __init__(self, num_classes=11, ch=64, blocks=5, drop=0.3):
        super().__init__()
        layers, c = [], 2
        for _ in range(blocks):
            layers += [nn.Conv1d(c, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(2)]
            c = ch
        self.features = nn.Sequential(*layers)
        n = 128 // 2 ** blocks
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(ch * n, 128), nn.ReLU(), nn.Dropout(drop),
                                        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class InputNorm(nn.Module):
    """Scales every window to unit RMS before the network (used for MCLDNN)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
        return self.net(x / rms)


MODELS = ('iqformer', 'iqformer_lite', 'iqformer_relu', 'mlp', 'cnn', 'feat', 'mcldnn', 'petcgdnn', 'amcnet')


def build_model(name, num_classes=11, input_norm=False):
    if input_norm:
        return InputNorm(build_model(name, num_classes))
    name = name.lower()
    if name == 'iqformer':
        return SQIQFormer(num_classes)
    if name == 'iqformer_lite':
        return SQIQFormer(num_classes, width=32)
    if name == 'iqformer_relu':
        return SQIQFormer(num_classes, act='relu')
    if name == 'mlp':
        return MLP(num_classes)
    if name == 'cnn':
        return CNN1D(num_classes)
    if name == 'feat':
        from model.FEA_T128 import FEA_T
        return FEA_T(num_class=num_classes)
    if name == 'mcldnn':
        from model.MCLDNN import MCLDNN
        return MCLDNN(frame_length=128, num_classes=num_classes)
    if name == 'petcgdnn':
        from model.PETCGDNN import PETCGDNN
        return PETCGDNN(num_classes=num_classes, frame_length=128)
    if name == 'amcnet':
        from model.AMCNET import AMC_Net
        return AMC_Net(num_classes=num_classes, sig_len=128)
    raise ValueError(f'unknown model {name}; choose from {MODELS}')


def count_params(model):
    return sum(p.numel() for p in model.parameters())
