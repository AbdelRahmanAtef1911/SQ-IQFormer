# SQ-IQFormer

Code and results of the paper *Evaluating Low-Precision Quantization of IQFormer for Real-Time Automatic Modulation
Classification* (A. Youssef, ICS 590 Deep Learning, KFUPM, 2026), including the proposed 4-bit model, SQ-IQFormer.

SQ-IQFormer is IQFormer (Shao et al., IEEE TCCN 2025) trained with random
carrier-phase rotation and converted to 4-bit integer arithmetic for FPGA deployment. The architecture is unchanged:
the gains come from training on phase-rotated signals and from a quantization pipeline that handles the outlier
activations that make IQFormer collapse at 4 bits.

On RadioML 2016.10A (same test split as the IQFormer paper):

- **4-bit weights and activations: 63.92 %** overall in **0.218 MB** of weights (6.5x less memory and 64x fewer bit
  operations than FP32). More accurate than the published FP32 IQFormer from -6 to 0 dB (79.44 vs 78.57 %) and from
  0 to 18 dB (93.32 vs 93.15 %).
- **Mixed 4/8-bit** (stems, fusion and classifier at 8 bits, 0.5 % of the computation): **64.03 %**.
- **FP32: 64.17 %**, equal to the published 64.19 % overall and +1.33 points between -6 and 0 dB.
- **INT8: 64.16 %**, no loss.
- **SQ-IQFormer-Lite** (half width, 26 % of the parameters): **63.73 % in INT8 with 0.110 MB**.

Every number is the mean of 3 (QAT) or 5 (FP32, PTQ) independently trained models. The published values are single runs.

## Results

Comparison in the format of Table II of the IQFormer paper:

| Model | Precision | Params | Weights (MB) | Highest | -20..0 dB | 0..18 dB | Overall |
|---|---|---:|---:|---:|---:|---:|---:|
| PET-CGDNN (published) | FP32 | 0.07 M | 0.28 | 90.77 | 36.21 | 89.45 | 60.38 |
| MCLDNN (published) | FP32 | 0.41 M | 1.64 | 92.86 | 37.27 | 91.68 | 61.93 |
| AMC-Net (published) | FP32 | 0.47 M | 1.88 | 92.82 | 38.56 | 91.32 | 62.40 |
| FEA-T (published) | FP32 | 0.17 M | 0.68 | 90.09 | 37.31 | 88.54 | 60.55 |
| IQFormer (published) | FP32 | 0.355 M | 1.42 | 93.91 | 40.33 | 93.15 | 64.19 |
| IQFormer (reproduced) | FP32 | 0.355 M | 1.420 | 93.44 | 39.84 | 92.84 | 63.79 |
| **SQ-IQFormer** | FP32 | 0.355 M | 1.420 | 93.86 | 40.09 | 93.47 | 64.17 |
| **SQ-IQFormer** | W8A8 | 0.355 M | 0.392 | 93.95 | 40.08 | 93.46 | 64.16 |
| **SQ-IQFormer** | W4A4 | 0.355 M | 0.218 | 93.74 | 39.76 | 93.32 | 63.92 |
| **SQ-IQFormer** | W4A4, 8-bit stems/fusion/head | 0.355 M | 0.220 | 93.77 | 39.83 | 93.46 | 64.03 |
| **SQ-IQFormer-Lite** | FP32 | 0.091 M | 0.365 | 94.09 | 39.40 | 93.48 | 63.80 |
| **SQ-IQFormer-Lite** | W8A8 | 0.091 M | 0.110 | 93.93 | 39.29 | 93.46 | 63.73 |
| **SQ-IQFormer-Lite** | W4A4 | 0.091 M | 0.066 | 93.06 | 38.53 | 92.40 | 62.87 |


Test accuracy (%) at every SNR level (bold: best in the row). Published: the per-SNR results released with IQFormer
(`results/per_snr_test.csv` has every model):

| SNR (dB) | IQFormer (published) | IQFormer (reproduced) | SQ-IQFormer FP32 | SQ-IQFormer INT8 | SQ-IQFormer 4-bit | SQ-IQFormer 4/8-bit mixed | Lite INT8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| weights (MB) | 1.42 | 1.42 | 1.42 | 0.39 | 0.22 | 0.22 | 0.11 |
| -20 | 9.45 | **9.67** | 9.51 | 9.48 | 9.45 | 9.44 | 9.53 |
| -18 | 9.86 | **9.95** | 9.24 | 9.26 | 9.15 | 9.15 | 9.14 |
| -16 | **10.55** | 10.18 | 10.06 | 10.12 | 9.55 | 9.82 | 9.48 |
| -14 | 13.14 | **13.64** | 11.66 | 11.69 | 11.29 | 11.89 | 11.67 |
| -12 | 17.91 | **18.53** | 15.07 | 15.12 | 15.18 | 14.68 | 14.17 |
| -10 | **27.86** | 26.15 | 24.86 | 25.00 | 24.41 | 24.14 | 23.60 |
| -8 | 40.59 | 40.03 | **40.98** | 40.84 | 40.58 | 40.62 | 39.47 |
| -6 | **61.45** | 59.18 | 61.30 | 61.25 | 61.06 | 61.23 | 60.13 |
| -4 | 75.68 | 74.27 | **77.99** | 77.94 | 76.59 | 77.21 | 76.01 |
| -2 | 85.86 | 85.74 | **88.07** | 87.97 | 87.89 | 87.74 | 86.88 |
| 0 | 91.27 | 90.91 | **92.25** | **92.25** | 92.21 | 92.17 | 92.05 |
| 2 | 93.27 | 92.70 | 93.54 | 93.50 | 93.30 | **93.70** | 93.35 |
| 4 | 92.86 | 92.56 | 93.04 | 93.05 | 93.06 | **93.08** | 92.97 |
| 6 | 93.36 | 93.18 | **93.82** | **93.82** | 93.53 | 93.70 | 93.79 |
| 8 | 93.36 | 92.97 | 93.74 | 93.68 | 93.59 | 93.74 | **93.75** |
| 10 | 93.05 | 93.05 | 93.33 | 93.22 | 93.36 | 93.42 | **93.52** |
| 12 | 93.50 | 93.26 | 93.80 | 93.75 | 93.44 | 93.70 | **93.93** |
| 14 | 93.45 | 93.44 | **93.86** | 93.69 | 93.50 | 93.61 | 93.79 |
| 16 | 93.41 | 93.14 | 93.60 | 93.69 | 93.48 | **93.76** | 93.53 |
| 18 | 93.91 | 93.18 | 93.75 | **93.95** | 93.74 | 93.77 | 93.92 |
| -20 to 0 | **40.33** | 39.84 | 40.09 | 40.08 | 39.76 | 39.83 | 39.29 |
| -6 to 0 | 78.57 | 77.53 | **79.90** | 79.85 | 79.44 | 79.59 | 78.77 |
| 0 to 18 | 93.15 | 92.84 | **93.47** | 93.46 | 93.32 | 93.46 | 93.46 |
| highest | 93.91 | 93.44 | 93.86 | **93.95** | 93.74 | 93.77 | 93.93 |
| **overall** | **64.19** | 63.79 | 64.17 | 64.16 | 63.92 | 64.03 | 63.73 |

![accuracy per SNR](figures/accuracy_per_snr.png)

![accuracy versus memory](figures/accuracy_vs_memory.png)

![precision](figures/precision.png)

Why plain 4-bit quantization fails: a few very large activations stretch the 16-level grid. Quantizing the activations
of one group of layers at a time shows that a fusion layer with 0.44 % of the computation causes the largest loss:

![block sensitivity](figures/block_sensitivity.png)

## What SQ-IQFormer changes

| Step | Setting |
|---|---|
| Training | random carrier-phase rotation of every window, uniform in [0, 2&pi;); 100 epochs, 5 warm-up epochs, cosine decay from 1e-3 to 5e-5; AdamW, batch 256, weight decay 0.01 |
| Quantization | weights: symmetric, per output channel; activations: affine, per tensor, at the input of every convolution, linear layer and LSTM product (the LSTM is unrolled); batch norm folded |
| Ranges | bit-width-aware: 4-bit activations clipped at the 99.9th percentile, min-max for 8-bit |
| QAT | 15 epochs, learned step sizes (LSQ) with the straight-through estimator, distillation from five FP32 models (0.3 CE + 0.7 KL, T = 3), random 90&deg; rotations |
| Lite | 32 instead of 64 channels (91,133 parameters, 11.2 M MACs), distilled from five SQ-IQFormer models |

## Installation

```bash
git clone https://github.com/AbdelRahmanAtef1911/SQ-IQFormer.git
cd SQ-IQFormer
pip install -r requirements.txt
```

Download `RML2016.10a_dict.pkl` from [DeepSig](https://www.deepsig.ai/datasets) and put it in `dataset/`.

## Evaluate the 4-bit models

The trained 4-bit checkpoints are included (`checkpoints/`):

```bash
python evaluate.py --runs checkpoints/sq_w4a4_s1 checkpoints/sq_w4a4_s2 checkpoints/sq_w4a4_s3
python evaluate.py --runs checkpoints/lite_w4a4_s1 checkpoints/lite_w4a4_s2 checkpoints/lite_w4a4_s3
```

This prints the accuracy at every SNR level, the -20..0, -6..0 and 0..18 dB means and the overall accuracy.

## Reproduce from scratch

`scripts/reproduce.sh` runs every step. The main ones:

```bash
# 1. SQ-IQFormer in FP32, five seeds
for s in 1 2 3 4 5; do python train.py --model iqformer --recipe sq --seed $s --out runs/sq_s$s; done
# 2. INT8 and other precisions without retraining
python ptq.py --runs runs/sq_s* --preset whole --calib-method auto --out results/ptq_sq
# 3. 4-bit with quantization-aware training and distillation
for s in 1 2 3; do
  python qat.py --run runs/sq_s$s --spec all=W4A4 --teachers runs/sq_s{1..5} --out runs/sq_w4a4_s$s
done
# 4. accuracy at every SNR level
python evaluate.py --runs runs/sq_w4a4_s1 runs/sq_w4a4_s2 runs/sq_w4a4_s3
```

On one laptop GPU an FP32 run takes about 1 hour and a QAT run about 80 minutes.

`python tests/test_pipeline.py` checks every script end to end on a small synthetic dataset (CPU).

## Repository layout

```
sqiq/            package: data split and STFT, models, simulated integer quantization, metrics
model/           IQFormer and the comparison networks as released by Shao et al. (unchanged, MIT)
train.py         FP32 training (released recipe or --recipe sq; --teachers for distillation)
ptq.py           post-training quantization, paired against each model's FP32 version
qat.py           quantization-aware training with LSQ and distillation
evaluate.py      test accuracy at every SNR level
make_figures.py  figures of this README from results/
checkpoints/     trained 4-bit SQ-IQFormer and SQ-IQFormer-Lite models (3 seeds each)
results/         per-SNR test results of every model, PTQ sweeps, block sensitivity, validation experiments
```

## Acknowledgment

The network definition in `model/` and the data split come from the IQFormer repository by Mingyuan Shao (MIT license):

> M. Shao, D. Li, S. Hong, J. Qi, and H. Sun, "IQFormer: A novel transformer-based model with multi-modality fusion for automatic modulation
> recognition," *IEEE Transactions on Cognitive Communications and Networking*, vol. 11, no. 3, pp. 1623-1634, 2025.

## License

MIT. See `LICENSE` and `model/LICENSE`.
