#!/usr/bin/env bash
# Every experiment of the paper on RadioML 2016.10A (dataset/RML2016.10a_dict.pkl). Run from the repository root.
set -e

# Reference: IQFormer with the released recipe (5 seeds; the first 3 are quantized) and the comparison networks
for s in 1 2 3 4 5; do python train.py --model iqformer --seed $s --test --out runs/iqformer_s$s; done
for s in 1 2 3; do
  for m in mlp cnn feat amcnet petcgdnn; do python train.py --model $m --seed $s --test --out runs/${m}_s$s; done
  python train.py --model mcldnn --input-norm --seed $s --test --out runs/mcldnn_s$s
done

# Precision sweep, block families and single groups (min-max ranges, then the bit-width-aware rule)
python ptq.py --runs runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 --preset whole --out results/ptq_whole
python ptq.py --runs runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 --preset families --out results/ptq_families
python ptq.py --runs runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 --preset groups --out results/ptq_groups
python ptq.py --runs runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 --preset whole --calib-method auto --out results/ptq_whole_auto
for m in mlp cnn feat amcnet petcgdnn mcldnn; do
  python ptq.py --runs runs/${m}_s1 runs/${m}_s2 runs/${m}_s3 --preset whole --calib-method auto --out results/ptq_$m
done

# 4-bit IQFormer: QAT, QAT with distillation, and the control without quantization
T="runs/iqformer_s1 runs/iqformer_s2 runs/iqformer_s3 runs/iqformer_s4 runs/iqformer_s5"
for s in 1 2 3; do
  python qat.py --run runs/iqformer_s$s --spec all=W4A4 --aug none --out runs/iqformer_w4a4_s$s
  python qat.py --run runs/iqformer_s$s --spec all=W4A4 --aug none --teachers $T --out runs/iqformer_w4a4kd_s$s
  python qat.py --run runs/iqformer_s$s --spec FP32 --aug none --teachers $T --out runs/iqformer_control_s$s
done

# SQ-IQFormer: FP32 (5 seeds), PTQ, 4-bit QAT with distillation, mixed 4/8-bit
for s in 1 2 3 4 5; do python train.py --model iqformer --recipe sq --seed $s --test --out runs/sq_s$s; done
T="runs/sq_s1 runs/sq_s2 runs/sq_s3 runs/sq_s4 runs/sq_s5"
python ptq.py --runs $T --preset whole --calib-method auto --out results/ptq_sq
for s in 1 2 3; do
  python qat.py --run runs/sq_s$s --spec all=W4A4 --teachers $T --out runs/sq_w4a4_s$s
  python qat.py --run runs/sq_s$s --spec all=W4A4,STEM=W8A8,FUSION=W8A8,HEAD=W8A8 --aug phase --teachers $T \
                --out runs/sq_mixed_s$s
done

# SQ-IQFormer-Lite: half width, distilled from the five SQ-IQFormer models
for s in 1 2 3 4 5; do
  python train.py --model iqformer_lite --recipe sq --teachers $T --seed $s --test --out runs/lite_s$s
done
python ptq.py --runs runs/lite_s* --preset whole --calib-method auto --out results/ptq_lite
for s in 1 2 3; do python qat.py --run runs/lite_s$s --spec all=W4A4 --teachers $T --out runs/lite_w4a4_s$s; done

# Accuracy at every SNR level
python evaluate.py --runs runs/sq_s* --csv results/sq_fp32_per_snr.csv
python evaluate.py --runs runs/sq_w4a4_s* --csv results/sq_w4a4_per_snr.csv
python evaluate.py --runs runs/sq_mixed_s* --csv results/sq_mixed_per_snr.csv
