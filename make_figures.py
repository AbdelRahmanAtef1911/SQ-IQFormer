"""Draw the figures of the README from the CSV files in results/: python make_figures.py"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'figures')
BLUE, ORANGE, AQUA, GREY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'lines.linewidth': 1.6})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', dpi=200)
    plt.close(fig)


def accuracy_per_snr(c):
    snr = c.SNR.values
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw=dict(wspace=0.25))
    for ax in (a, b):
        ax.axvspan(-7, 1, color='#f3f3f3', zorder=0, lw=0)
        ax.set_xlabel('SNR (dB)')
        ax.set_xticks(range(-20, 20, 4))
    a.plot(snr, c['IQFormer_published'], color=ORANGE, marker='o', ms=3.5, label='IQFormer, published (FP32)')
    a.plot(snr, c['SQ-IQFormer_FP32'], color=BLUE, marker='s', ms=3.5, label='SQ-IQFormer, FP32')
    a.plot(snr, c['SQ-IQFormer_W4A4'], color=AQUA, marker='^', ms=3.5, ls='--', label='SQ-IQFormer, 4-bit')
    a.set_ylabel('test accuracy (%)')
    a.legend(loc='lower right', frameon=False)
    a.set_title('accuracy at each SNR level', loc='left')
    b.axhline(0, color=INK, lw=0.6)
    b.plot(snr, c['SQ-IQFormer_FP32'] - c['IQFormer_published'], color=BLUE, marker='s', ms=3.5, label='FP32')
    b.plot(snr, c['SQ-IQFormer_W4A4'] - c['IQFormer_published'], color=AQUA, marker='^', ms=3.5, ls='--', label='4-bit')
    b.set_ylabel('change (percentage points)')
    b.set_ylim(-4, 4)
    b.legend(loc='upper right', frameon=False)
    b.set_title('SQ-IQFormer minus published IQFormer', loc='left')
    save(fig, 'accuracy_per_snr.png')


def accuracy_vs_memory(s):
    published = [('IQFormer', 0.355, 64.19, False), ('STF-GCN', 0.28, 64.35, False), ('CV-TRN', 0.169, 64.18, False),
                 ('IQGCA', 0.05, 64.03, False), ('IDHNet', 0.17, 63.81, False), ('MCGDNN', 0.51, 63.0, False),
                 ('AMC-Net', 0.466, 62.40, False), ('MSTFFNet', 1.98, 67.33, True), ('IQCM-Net', 0.31, 65.72, True),
                 ('MC-IQFormer', 0.355, 68.52, True)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, p, acc, snr_input in published:
        ax.scatter(p * 4, acc, s=30, facecolors='white', edgecolors=ORANGE if snr_input else GREY,
                   marker='D' if snr_input else 'o', zorder=3)
        ax.annotate(name, (p * 4, acc), xytext=(-48, 3) if name == 'MSTFFNet' else (5, 3),
                    textcoords='offset points', fontsize=7, color=INK2)
    s = s.set_index('model')
    for prefix, color, marker in (('SQ-IQFormer', BLUE, 's'), ('SQ-IQFormer-Lite', AQUA, '^')):
        rows = [f'{prefix}_FP32', f'{prefix}_INT8', f'{prefix}_W4A4']
        ax.plot(s.loc[rows, 'MB'], s.loc[rows, 'overall'], color=color, marker=marker, ms=5, zorder=4,
                label=f'{prefix} (ours): FP32, INT8, 4-bit')
    ax.scatter([], [], s=30, facecolors='white', edgecolors=GREY, label='published, FP32, no SNR input')
    ax.scatter([], [], s=30, facecolors='white', edgecolors=ORANGE, marker='D', label='published, FP32, uses SNR')
    ax.set_xscale('log')
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('memory for the weights (MB, log scale)')
    ax.set_ylabel('overall accuracy (%)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
    save(fig, 'accuracy_vs_memory.png')


def precision(s):
    s = s.set_index('model')
    settings = ['FP32', 'INT8', 'W4A8_PTQ', 'W4A4', 'W4A4_mixed']
    labels = ['FP32\n1.42 MB', 'INT8\n0.39 MB', 'W4A8 PTQ\n0.22 MB', 'W4A4 QAT\n0.22 MB', 'W4A4 mixed\n0.22 MB']
    vals = [s.loc[f'SQ-IQFormer_{k}', 'overall'] for k in settings]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.grid(axis='x', visible=False)
    ax.plot(range(len(vals)), vals, ls='none', marker='o', ms=8, color=BLUE, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.07, f'{v:.2f}', ha='center', fontsize=8)
    ax.axhline(64.19, color=INK2, ls='--', lw=0.8)
    ax.text(4.3, 64.24, 'published IQFormer (FP32): 64.19', ha='right', fontsize=8, color=INK2)
    ax.set_ylim(62.5, 64.6)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.set_ylabel('test accuracy (%)')
    ax.set_title('SQ-IQFormer at each precision', loc='left')
    save(fig, 'precision.png')


def block_sensitivity(b):
    groups = ['FUSION', 'CONVENC', 'FFN', 'ATTN', 'STEM', 'LSTM', 'HEAD', 'LOCAL']
    fam = {'ATTN': AQUA, 'LSTM': ORANGE, 'HEAD': GREY}
    loss = [-b.set_index('spec').loc[f'{g}=W32A4', 'change_pp'] for g in groups]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.grid(axis='y', visible=False)
    y = np.arange(len(groups))[::-1]
    ax.barh(y, loss, color=[fam.get(g, BLUE) for g in groups], height=0.6, zorder=2)
    for yi, v in zip(y, loss):
        ax.text(v + 0.08, yi, f'-{v:.2f} pp', va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(groups)
    ax.set_xlabel('accuracy loss when only this group uses 4-bit activations (pp)')
    ax.legend(handles=[Patch(color=BLUE, label='convolution'), Patch(color=AQUA, label='attention'),
                       Patch(color=ORANGE, label='LSTM'), Patch(color=GREY, label='classifier')],
              loc='lower right', frameon=False)
    save(fig, 'block_sensitivity.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    summary = pd.read_csv(os.path.join(RES, 'summary_test.csv'))
    accuracy_per_snr(pd.read_csv(os.path.join(RES, 'per_snr_test.csv')))
    accuracy_vs_memory(summary)
    precision(summary)
    block_sensitivity(pd.read_csv(os.path.join(RES, 'iqformer_block_sensitivity.csv')))
    print('figures written to', OUT)
