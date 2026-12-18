<div align="center">

# Target-Space Seizure Forecasting with Conditional Diffusion

**From Preictal Signals to Onset-Adjacent EEG: Target-Space Seizure Forecasting with Conditional Diffusion**

*Zanxu Wang · Yunhao Luo · Yueqing Peng · Xiaofu He*

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](environment.yml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-22863A.svg)](LICENSE)
[![Cohorts](https://img.shields.io/badge/Validation-19%20Mice%20%C2%B7%203%2C498%20Events%20%C2%B7%2076.8%20h-1F4E79.svg)](#benchmark-results)

</div>

<p align="center">
  <img src="docs/figures/figure1_pipeline.png" alt="Target-Space Seizure Forecasting Pipeline Overview" width="100%"/>
</p>

> **Core Idea:** Instead of mapping weak, nonstationary preictal signals directly to a binary seizure label, **Target-Space Diffusion** translates a 3 s preictal multimodal window (EEG, EMG, and optional thalamic $\mathrm{Ca}^{2+}$ fiber photometry) into a conditional distribution of **onset-adjacent $[0, 3)\,\mathrm{s}$ EEG spectrograms**. A frozen target-window classifier scores $S \times M = 80$ stochastic generations per event to produce both a calibrated seizure-risk estimate ($\hat{p}$) and an ensemble sample-spread uncertainty score ($\sigma_p$) from preictal inputs alone.

---

## Highlights

- **Strictly Nested 19-Animal Generalization:** Evaluated across **19 independent $Gnb1^{K78R/+}$ mice** from three cohorts—reticular thalamic (**RT**, $n = 5$), thalamocortical (**TC**, $n = 4$), and an external chronic EEG/EMG cohort ($n = 10$)—spanning **3,498 balanced event windows** and **76.8 h** of continuous recordings under strictly nested leave-one-mouse-out (LOMO) cross-validation with causal per-subwindow anti-aliasing.
- **Clean-Target ($x_0$) Conditional Diffusion:** Predicting clean spectrograms directly with Min-SNR-5 loss weighting, spectral-envelope anchoring, Dual-FiLM conditioning, and $\tanh$-gated cross-attention cuts log-spectral distance (LSD) from **8.24 dB** ($\epsilon$-diffusion) and **8.88 dB** (deterministic regression) down to **4.52 dB** (ictal PSD correlation $r = 0.977$).
- **Strong Discrimination & Complementary Dual-Space Fusion:** Immediately before onset ($h_0 = [-3, 0)\,\mathrm{s}$), Target-Space Diffusion achieves **0.825** mean ROC AUC across the 9 thalamic mice (outperforming EEGNet at **0.799** and deterministic spectrogram regression at **0.819**, and lifting accuracy over a from-scratch ResNet-18 from **69.4%** to **71.7%**), reaches **0.883** ROC AUC on the 10-mouse external EEG/EMG cohort, and elevates thalamic ROC AUC to **0.843** when fused with an ImageNet-pretrained direct ResNet-18 (**Dual-Space Ensemble**).
- **Classifier-Independent Target Fidelity:** Generated spectrograms preserve 6–32 Hz spike-wave discharge (SWD) harmonics and reach **0.800–0.824** ROC AUC across **three independent evaluator families (four evaluators)** never exposed to diffusion training—including a zero-parameter 6–10 Hz SWD band-power ratio (**0.824**).
- **Operational Continuous Monitoring Under Sub-Second Latency:** During causal 1-Hz monitoring on the 10 external mice (35.0 h), Target-Space Diffusion detects **71.0%** of lead seizures (+0.352 improvement over chance) while cutting false alarms by **22.5%** below Direct ResNet-18 (**2.86 vs. 3.69 FA/h**) and **29.4%** below EEGNet (**4.05 FA/h**), executing within a **<1 s** single-GPU latency budget (**798 ms** streaming at $K=10$; **354 ms/event** batched at $K=25$).

---

## Benchmark Results

### 1. Strictly Nested LOMO Generalization (19 Mice, 6 Preictal Horizons)

All models are evaluated as matched five-seed ensembles with strictly subject-disjoint inner validation (`results/benchmark/nested_lomo_stats_and_calibration.json`).

| Cohort | Model | $h_0$ $[-3,0)\,\mathrm{s}$ | $h_1$ $[-6,-3)\,\mathrm{s}$ | $h_2$ $[-9,-6)\,\mathrm{s}$ | $h_3$ $[-12,-9)\,\mathrm{s}$ | $h_4$ $[-15,-12)\,\mathrm{s}$ | $h_5$ $[-18,-15)\,\mathrm{s}$ | Mean AUC | $h_0$ Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Thalamic (9 mice)** | **Dual-Space Ensemble (Ours)** | **0.843** | **0.817** | **0.810** | **0.808** | **0.804** | **0.785** | **0.811** | 0.714 |
| | Target-Space Diffusion (Ours) | 0.825 | 0.793 | 0.790 | 0.786 | 0.779 | 0.761 | 0.789 | **0.717** |
| | Direct ResNet-18 (Pretrained) | 0.838 | 0.812 | 0.802 | 0.803 | 0.801 | 0.778 | 0.806 | 0.714 |
| | Direct ResNet-18 (Scratch) | 0.823 | 0.807 | 0.794 | 0.796 | 0.795 | 0.774 | 0.798 | 0.694 |
| | EEGNet-8,2 | 0.799 | 0.733 | 0.722 | 0.714 | 0.713 | 0.680 | 0.727 | 0.708 |
| **RT Thalamic (5 mice)** | **Dual-Space Ensemble (Ours)** | **0.803** | **0.780** | **0.776** | **0.772** | **0.767** | **0.742** | **0.773** | 0.680 |
| | Target-Space Diffusion (Ours) | 0.784 | 0.751 | 0.753 | 0.747 | 0.740 | 0.712 | 0.748 | **0.691** |
| | Direct ResNet-18 (Pretrained) | 0.799 | 0.775 | 0.768 | 0.768 | 0.766 | 0.737 | 0.769 | 0.685 |
| **TC Thalamic (4 mice)** | **Dual-Space Ensemble (Ours)** | **0.892** | **0.863** | **0.852** | **0.853** | **0.850** | **0.839** | **0.858** | **0.757** |
| | Target-Space Diffusion (Ours) | 0.876 | 0.845 | 0.836 | 0.835 | 0.827 | 0.823 | 0.840 | 0.750 |
| | Direct ResNet-18 (Pretrained) | 0.887 | 0.858 | 0.845 | 0.846 | 0.844 | 0.831 | 0.852 | 0.750 |
| **External EEG/EMG (10 mice)** | **Dual-Space Ensemble (Ours)** | 0.894 | **0.849** | **0.851** | **0.845** | **0.846** | **0.845** | **0.855** | 0.794 |
| | Target-Space Diffusion (Ours) | 0.883 | 0.837 | 0.842 | 0.835 | 0.836 | 0.834 | 0.845 | 0.791 |
| | Direct ResNet-18 (Pretrained) | **0.896** | 0.846 | 0.848 | 0.843 | 0.843 | 0.844 | 0.853 | **0.796** |
| | Direct ResNet-18 (Scratch) | 0.893 | 0.843 | 0.844 | 0.838 | 0.840 | 0.837 | 0.849 | 0.786 |
| | EEGNet-8,2 | 0.881 | 0.814 | 0.821 | 0.829 | 0.830 | 0.812 | 0.831 | 0.775 |

### 2. Spectral Fidelity, Independent Readouts & Continuous 1-Hz Warning

| Evaluation Axis | Metric | Target-Space Diffusion (Ours) | Best Baseline / Control | Key Takeaway |
|---|---|---:|---:|---|
| **Target Fidelity ($h_0$, 9 mice)** | Log-Spectral Distance (LSD ↓) | **4.52 dB** | 8.24 dB ($\epsilon$-diff.) / 8.88 dB (Det. Reg.) | 45.1%–49.1% lower spectral distortion; $r_{\mathrm{PSD}} = 0.977$ |
| **Independent Readouts ($h_0$, 9 mice)** | Unseen CNN / GBM / LogReg / SWD Ratio | **0.800 / 0.812 / 0.813 / 0.824** | 0.631–0.697 ($\epsilon$-diffusion) | Genuine 6–32 Hz SWD harmonic synthesis, not classifier overfitting |
| **Uncertainty Filtering ($h_0$, 9 mice)** | Accuracy at 40% Lowest-Spread ($\sigma_p$) | **83.6%** (from 71.7% all-event) | — | Monotonic +11.9 percentage-point gain without extra heads |
| **Continuous 1-Hz External (10 mice, 35 h)** | Sensitivity / IoC / False Alarms per hour | **0.710 / +0.352 / 2.86 FA/h** | 0.654 / +0.300 / 3.69 FA/h (Direct) | **22.5%** fewer false alarms vs. Direct ResNet-18 (**29.4%** vs. EEGNet) |
| **Single-GPU Inference (NVIDIA L40S)** | Real-Time 5-Seed ($K=10, S=8$) / Batched ($K=25$) | **798 ms ($B=1$)** / **354 ms/ev ($B=64$)** | 4.81 ms (Direct) / 0.89 ms (EEGNet) | Fits <1 s 1-Hz streaming budget while outputting EEG maps + $\sigma_p$ |

---

## Architecture & Generated Spectral Fidelity

<p align="center">
  <img src="docs/figures/figure2_architecture.png" alt="Conditional Cross-Attention and Dual-FiLM U-Net Architecture" width="100%"/>
</p>

<p align="center">
  <img src="docs/figures/figure5_target_visualizations.png" alt="Real vs Generated Onset-Adjacent SWD Spectrograms" width="100%"/>
</p>

<details>
<summary><b>Click to view additional benchmark figures (19-Mouse LOMO & Continuous 1-Hz Warning / Latency)</b></summary>
<br/>
<p align="center">
  <img src="docs/figures/figure3_nested_lomo_19mice.png" alt="19-Mouse Strictly Nested LOMO Generalization" width="100%"/>
</p>
<p align="center">
  <img src="docs/figures/figure7_continuous_and_latency.png" alt="Continuous 1-Hz Seizure Warning and Real-Time Latency Pareto" width="100%"/>
</p>
</details>

---

## Quickstart

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate target-space-seizure-forecasting
```

Alternatively, install into an existing Python 3.10 + PyTorch 2.0+ environment:

```bash
pip install -r requirements.txt
```

### 2. Verify All Headline Benchmark Results (No GPU Required, <1 s)

Recompute and assert all key 19-animal LOMO, ablation, independent-readout, continuous-monitoring, and latency metrics directly from the compact JSON artifacts in `results/benchmark/`:

```bash
python -m scripts.verify_benchmark
```

### 3. Verify the Included Processed Thalamic Snapshot

Audit the included 9-mouse processed event CSVs (`data/processed/`, 1,566 balanced events) and check the compact probability snapshot:

```bash
python -m scripts.reproduce_paper --skip-figures
```

---

## Training & Evaluation Recipes

### Causal Anti-Aliased Preprocessing (from Raw `.mat` Recordings)

```bash
# Thalamic multimodal cohorts (RT + TC/VPM; per-3-s-subwindow 100 Hz Kaiser FIR -> 256 Hz)
python -m scripts.prepare_data_aa \
  --raw_root data_raw/multimodal_mat \
  --out_aa data/processed_aa \
  --out_meta data/processed_meta

# External 10-mouse chronic EEG/EMG cohort
python -m scripts.prepare_gnb1eeg \
  --mouse M157 \
  --out data/gnb1eeg_aa \
  --out_meta data/gnb1eeg_meta
```

### Strictly Nested LOMO Training (Single Fold / Seed Example)

Set `TSSF_DATA_ROOT=data/processed_aa` (or `data/gnb1eeg_aa` with `--region GNB1` and `--include_emg` only):

```bash
# 1. Train frozen target-window ResNet-18 classifier (strictly excludes test + val mice)
TSSF_DATA_ROOT=data/processed_aa python -m scripts.train_classifier \
  --region RT --fold M238 --val_mouse M229 --kind target \
  --select_best_by val_auc --no_test_during_training --seed 0 \
  --out_root outputs/nested_lomo_thalamic

# 2. Train Clean-Target (x0) Conditional Diffusion Model (Min-SNR-5 + Spectral Anchor + Dual-FiLM + XAttn)
TSSF_DATA_ROOT=data/processed_aa python -m scripts.v6_train \
  --region RT --fold M238 --val_holdout_mouse M229 --horizon_idx 0 \
  --include_emg --include_photometry \
  --cond_mode xattn_film --use_pos_emb --pred_mode x0 \
  --freq_weight_mode swd_harmonic --min_snr_gamma 5.0 --spec_loss_weight 0.5 \
  --aux_ce_weight 1.0 --aux_fm_weight 2.5 --aux_noise_decay \
  --past_ce_weight 0.5 --mouse_adv_weight 0.1 \
  --cond_drop_prob 0.10 --eval_guidance_scale 1.5 --eval_steps 25 --ddim_eta 0.2 \
  --batch_size 64 --ema_decay 0.99 --ema_warmup --augment --mixup_prob 0.5 --cross_mouse_mixup \
  --emg_norm train --seeded_val_eval --no_test_during_training \
  --classifier_ckpt outputs/nested_lomo_thalamic/classifiers/fold_M238/target/best.pth \
  --seed 0 --run_name v6p_mm__s0 --out_root outputs/nested_lomo_thalamic

# 3. Matched discriminative & deterministic baselines
TSSF_DATA_ROOT=data/processed_aa python -m scripts.train_classifier_mm \
  --region RT --fold M238 --val_mouse M229 --horizon_idx 0 \
  --include_emg --include_photometry --augment --mixup_alpha 0.4 --label_smoothing 0.05 \
  --seed 0 --seed_subdir --out_root outputs/nested_lomo_thalamic

TSSF_DATA_ROOT=data/processed_aa python -m scripts.train_eegnet \
  --region RT --fold M238 --val_mouse M229 --horizon_idx 0 \
  --include_emg --include_photometry --seed 0 --out_root outputs/nested_lomo_thalamic

TSSF_DATA_ROOT=data/processed_aa python -m scripts.train_control \
  --control regress_target --region RT --fold M238 --val_holdout_mouse M229 --horizon_idx 0 \
  --include_emg --include_photometry --cond_mode xattn_film --use_pos_emb \
  --classifier_ckpt outputs/nested_lomo_thalamic/classifiers/fold_M238/target/best.pth \
  --seed 0 --run_name ctrl_regress_target__s0 --out_root outputs/nested_lomo_ablations
```

### Post-Training Evaluation Suite

```bash
python -m scripts.evaluation.eval_stats_and_calibration     # Exact sign-flip tests, hierarchical bootstrap, Platt ECE/Brier
python -m scripts.evaluation.eval_spectral_and_readouts     # LSD, band MAE, PSD r, 3 independent evaluator families
python -m scripts.evaluation.run_continuous_eval --dataset gnb1 --region GNB1 --fold M157
python -m scripts.evaluation.run_sensitivity_sweep --region RT --fold M238 --horizon_idx 0
python -m scripts.evaluation.measure_compute_cost           # Params, GFLOPs, streaming B=1 & batched B=64 latency
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the complete training, ablation, and evaluation guide.

---

## Repository Structure

```text
common/                         Core model, diffusion, STFT, dataset, and classifier modules
  ├── config.py                 Cohort definitions (RT, TC/VPM, GNB1), horizons, and nested splits
  ├── v6_diffusion.py           PastTokenEncoder + 4-stage Dual-FiLM & Cross-Attention U-Net (x0 / v / eps)
  ├── v6_datasets.py            Multimodal log-STFT loading, SpecAugment, and cross-mouse Mixup
  ├── spectrogram.py            Hann log-STFT (nFFT=128, hop=32, <=60 Hz -> 31x27)
  └── classifier*.py            ResNet-18 target and multimodal direct classifiers
scripts/                        Preprocessing, training, verification, and evaluation CLIs
  ├── prepare_data_aa.py        Causal per-3-s-subwindow 100 Hz FIR anti-aliased event extraction
  ├── prepare_gnb1eeg.py        External 10-mouse chronic EEG/EMG event extraction
  ├── v6_train.py               Conditional diffusion trainer & ablation suite
  ├── train_classifier*.py      Frozen target & direct ResNet-18 trainers (pretrained / scratch)
  ├── train_eegnet.py           EEGNet-8,2 direct preictal baseline
  ├── train_control.py          Deterministic spectrogram/feature regression & matched-encoder controls
  ├── make_splits.py            Random (RS) and chronological (TS) split comparison builder
  ├── verify_benchmark.py       Zero-GPU verifier for the 19-animal nested-LOMO benchmark JSONs
  ├── reproduce_paper.py        Zero-GPU verifier for the processed thalamic CSV snapshot
  └── evaluation/               Statistics, independent readouts, continuous 1-Hz warning, latency, sensitivity
results/
  ├── benchmark/                Compact 19-animal nested-LOMO JSON summaries (no weights, <1 MB)
  └── paper/                    Processed thalamic snapshot artifacts & reference panels
data/processed/                 Processed 9-mouse thalamic event CSVs (1,566 balanced events)
configs/                        Manifest of cohort splits and hyperparameters
docs/                           Code map, reproducibility guide, validation summary, and publication figures
```

> **Naming Note:** On disk, the thalamocortical cohort (**TC** in the manuscript) is stored under the region key `VPM`, and the 10-mouse external chronic EEG/EMG cohort is stored under `GNB1`.

---

## Documentation

- [Paper-to-Code & Artifact Map](docs/PAPER_CODE_MAP.md) — Maps Sections 1–5, Equations (1)–(7), Tables 1–8, and Figures 1–7 to exact source files and artifacts.
- [Reproducibility Guide](docs/REPRODUCIBILITY.md) — Environment details, exact training recipes, ablation flags, continuous evaluation, and determinism scope.
- [Validation Summary](docs/VALIDATION.md) — Automated benchmark and data-integrity checks.
- [Provenance](docs/PROVENANCE.md) — Cohort composition, preprocessing provenance, and artifact scope.
- [Data Use & Ethics](DATA_USE.md) — Licensing and ethical use boundaries for processed experimental signals.

---

## Ethics & Data Use

All animal recordings were conducted under protocols approved by the Institutional Animal Care and Use Committee (IACUC) of Columbia University. Software in this repository is released under the [MIT License](LICENSE); see [DATA_USE.md](DATA_USE.md) for terms governing the included processed event signals.

---

## Citation

If you find this code or target-space forecasting framework useful in your research, please cite:

```bibtex
@article{wang2026targetspace,
  title   = {From Preictal Signals to Onset-Adjacent EEG: Target-Space Seizure Forecasting with Conditional Diffusion},
  author  = {Wang, Zanxu and Luo, Yunhao and Peng, Yueqing and He, Xiaofu},
  journal = {Neural Networks},
  year    = {2026},
  note    = {Under review}
}
```
