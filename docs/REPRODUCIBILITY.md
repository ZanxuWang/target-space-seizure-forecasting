# Reproducibility Guide

This repository supports three levels of verification and reproduction.

## 1. Fast Benchmark Verification (No GPU Required, <1 s)

Validates all headline 19-animal nested LOMO ROC AUCs, accuracies, ablation/control metrics, independent target readouts, spectral fidelity (LSD and PSD correlation), continuous 1-Hz operational metrics, and single-GPU latency numbers directly from `results/benchmark/`:

```bash
conda env create -f environment.yml
conda activate target-space-seizure-forecasting
python -m scripts.verify_benchmark
```

Expected status: `"status": "PASS"` with exact matches for all 19 mice (9 thalamic + 10 external).

## 2. Processed Thalamic Snapshot Audit (No GPU Required)

Audits the included 9-mouse processed CSVs (`data/processed/`, 1,566 balanced events) and verifies the compact held-out probability snapshot in `results/paper/`:

```bash
python -m scripts.reproduce_paper --skip-figures
```

To also redraw the legacy snapshot panels under `results/paper/reproduced_figures/`:

```bash
python -m scripts.reproduce_paper
```

## 3. Full Strictly Nested LOMO Training & Evaluation (CUDA GPU Required)

### Step A: Causal Anti-Aliased Event Preparation (from Raw `.mat` Recordings)

Every 3 s subwindow (`[-18,-15), ..., [0,3) s`) is low-pass filtered independently with a zero-phase 100 Hz Kaiser FIR filter using only samples inside that subwindow before resampling to 256 Hz:

```bash
python -m scripts.prepare_data_aa \
  --raw_root data_raw/multimodal_mat \
  --out_aa data/processed_aa \
  --out_meta data/processed_meta

for M in M157 M158 M159 M160 M170 M171 M172 M173 M708 M709; do
  python -m scripts.prepare_gnb1eeg \
    --mouse "$M" \
    --out data/gnb1eeg_aa \
    --out_meta data/gnb1eeg_meta
done
```

### Step B: Strictly Nested Subject-Disjoint Training (Per Outer Test Mouse & Seed)

For each outer test mouse `FOLD` and rotating inner-validation mouse `VAL_MOUSE` (strictly excluded from gradient updates of **both** the frozen target classifier and the conditional diffusion model):

```bash
export TSSF_DATA_ROOT=data/processed_aa   # or data/gnb1eeg_aa for --region GNB1

# 1. Frozen target-window ResNet-18 classifier (0–3 s post-onset EEG)
python -m scripts.train_classifier \
  --region RT --fold M238 --val_mouse M229 --kind target \
  --select_best_by val_auc --no_test_during_training \
  --seed 0 --out_root outputs/nested_lomo_thalamic

# 2. Clean-target (x0) Target-Space Diffusion model (Table 2 recipe)
python -m scripts.v6_train \
  --region RT --fold M238 --val_holdout_mouse M229 --horizon_idx 0 \
  --include_emg --include_photometry \
  --cond_mode xattn_film --use_pos_emb --pred_mode x0 \
  --freq_weight_mode swd_harmonic --min_snr_gamma 5.0 --spec_loss_weight 0.5 \
  --aux_ce_weight 1.0 --aux_fm_weight 2.5 --aux_noise_decay \
  --past_ce_weight 0.5 --mouse_adv_weight 0.1 \
  --cond_drop_prob 0.10 --eval_guidance_scale 1.5 --eval_steps 25 --ddim_eta 0.2 \
  --batch_size 64 --ema_decay 0.99 --ema_warmup \
  --augment --mixup_prob 0.5 --cross_mouse_mixup --emg_norm train \
  --seeded_val_eval --no_test_during_training --save_test_samples \
  --classifier_ckpt outputs/nested_lomo_thalamic/classifiers/fold_M238/target/best.pth \
  --seed 0 --run_name v6p_mm__s0 --out_root outputs/nested_lomo_thalamic
```

For the 10-mouse external EEG/EMG cohort, set `TSSF_DATA_ROOT=data/gnb1eeg_aa`, `--region GNB1`, and pass `--include_emg` (omitting `--include_photometry`).

### Step C: Matched Baselines, Deterministic Controls & Ablations

- **Direct ResNet-18 (Pretrained / Scratch):** `scripts/train_classifier_mm.py` with `--augment --mixup_alpha 0.4 --label_smoothing 0.05` (add `--no_pretrained` for from-scratch initialization).
- **EEGNet-8,2:** `scripts/train_eegnet.py`.
- **Deterministic controls:** `scripts/train_control.py` with `--control regress_target`, `--control regress_feature`, or `--control direct_matched`.
- **Component ablations (Table 5):** Toggle `--pred_mode eps`, `--cond_mode film|xattn|concat`, `--spec_loss_weight 0`, `--aux_ce_weight 0`, `--aux_fm_weight 0`, `--past_ce_weight 0`, `--mouse_adv_weight 0`, `--cond_drop_prob 0`, or omit `--augment --mixup_prob 0`.

### Step D: Post-Training Evaluation Suite

```bash
python -m scripts.evaluation.eval_stats_and_calibration
python -m scripts.evaluation.eval_spectral_and_readouts --mode all
python -m scripts.evaluation.aggregate_ablations_and_splits
python -m scripts.evaluation.run_continuous_eval --dataset gnb1 --region GNB1 --fold M157
python -m scripts.evaluation.run_sensitivity_sweep --region RT --fold M238 --horizon_idx 0
python -m scripts.evaluation.measure_compute_cost
```

## 4. Environment & Determinism Scope

- **Tested environment:** Python 3.10, PyTorch 2.0.1, torchvision 0.15.2, CUDA 11.8, NumPy 1.26, SciPy 1.12, scikit-learn 1.7, pandas 1.5, Matplotlib 3.6.
- **Snapshot & benchmark verification (`verify_benchmark`, `reproduce_paper`):** Deterministic and exact across CPUs.
- **Full GPU retraining:** Uses fixed application seeds (`0–4`) and Common Random Numbers for validation sampling (`--seeded_val_eval`), while cuDNN benchmarking remains enabled for throughput; fresh GPU retraining is statistically reproducible rather than bitwise identical across GPU architectures and cuDNN builds.
