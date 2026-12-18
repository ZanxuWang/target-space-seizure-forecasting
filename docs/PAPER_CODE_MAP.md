# Paper-to-Code & Artifact Map

This map links every methodological component, equation, table, and figure in **"From Preictal Signals to Onset-Adjacent EEG: Target-Space Seizure Forecasting with Conditional Diffusion"** to its implementation and verification artifacts in this repository.

## 1. Method & Model Components

| Manuscript Element | Active Source | Notes |
|---|---|---|
| Cohorts (19 $Gnb1^{K78R/+}$ mice: RT, TC/`VPM`, External `GNB1`) & 6 horizons $h_0\text{–}h_5$ | `common/config.py` | On-disk `VPM` = manuscript **TC**; `GNB1` = **External EEG/EMG** |
| Causal per-3-s-subwindow 100 Hz FIR anti-aliasing & event extraction (Sec. 2.2) | `scripts/prepare_data_aa.py`, `scripts/prepare_gnb1eeg.py` | Zero cross-boundary leakage across 3 s subwindows; resampled to 256 Hz |
| Hann log-STFT representation, nFFT = 128, hop = 32, $\le 60\,\mathrm{Hz}$ ($31\times 27$, Eq. 1) | `common/spectrogram.py`, `common/v6_datasets.py` | EEG, EMG STFTs + time-binned $\mathrm{Ca}^{2+}$ map ($C=3$ thalamic, $C=2$ external) |
| Preictal Token Encoder (`PastTokenEncoder`, 1.51M params, Sec. 2.4) | `common/v6_diffusion.py` | 32-ch stem, $3\times$ stride-2 blocks, $4\times 4$ 2D SinCos PE, $2\times$ 4-head self-attention |
| 4-stage 2D U-Net Denoiser with Dual-FiLM & $\tanh$-gated Cross-Attention (32.56M / 34.20M total) | `common/v6_diffusion.py` | Channels 64→128→256→512; supports `xattn_film`, `xattn`, `film`, `concat` |
| Clean-target ($x_0$) diffusion, Min-SNR-5 SWD weighting, spectral anchor, auxiliary CE/FM & GRL (Eqs. 2–5) | `common/diffusion.py`, `common/v6_diffusion.py`, `scripts/v6_train.py` | Cosine schedule ($T=1000$); `--pred_mode x0 --min_snr_gamma 5.0 --spec_loss_weight 0.5` |
| Stochastic DDIM sampling & label-free ensemble scoring ($S=16 \times M=5 = 80$, $\hat{p}$, $\sigma_p$, Eq. 6) | `common/v6_diffusion.py`, `scripts/v6_train.py` | Default $K=25$, $\eta=0.2$, CFG $w=1.5$; test-time inputs are preictal $c$ + noise only |
| Frozen target ResNet-18 ($f_\phi$, 11.30M params) & Direct ResNet-18 baselines (Pretrained & Scratch) | `common/classifier.py`, `common/classifier_mm.py`, `scripts/train_classifier*.py` | Strictly nested subject-disjoint `--val_mouse`; `--no_pretrained` for from-scratch |
| EEGNet-8,2 direct baseline (2,434 params/seed) | `scripts/train_eegnet.py` | Compact temporal-spatial EEG CNN baseline |
| Deterministic controls (`regress_target`, `regress_feature`, `direct_matched`) | `scripts/train_control.py` | Same U-Net / `PastTokenEncoder`, matched regularization & 5-seed ensembling |
| Dual-Space Ensemble fusion (Eq. 7) | `scripts/evaluation/eval_stats_and_calibration.py` | Validation-standardized $z$-score fusion of Target-Space Diffusion & Direct ResNet-18 |
| Within-subject random (RS) & chronological (TS) split builder | `scripts/make_splits.py` | Compares LOMO vs. event-level RS/TS splits (Supplementary Table S6) |

---

## 2. Tables & Quantitative Results

| Manuscript Table | Description | Benchmark Artifact / Script |
|---|---|---|
| **Table 1** | 19-animal cohort event counts (3,498) & continuous recording durations (76.8 h) | `results/benchmark/continuous_1hz_eval.json`, `data/processed/summary.csv` |
| **Table 2** | Architecture, training objective, and inference hyperparameters | `configs/nested_lomo_experiments.json`, `scripts/v6_train.py`, `common/v6_diffusion.py` |
| **Table 3** | Strictly nested LOMO subject partitions across RT, TC, and External cohorts | `common/config.py` |
| **Table 4** | 19-animal nested LOMO ROC AUC ($h_0\text{–}h_5$, Mean) & $h_0$ accuracy | `results/benchmark/nested_lomo_stats_and_calibration.json` (`scripts/verify_benchmark.py`) |
| **Table 5** | Deterministic controls, component ablations & loss-weight sensitivity ($h_0$) | `results/benchmark/ablations_and_splits.json` |
| **Table 6** | Three independent readout families (4 evaluators), LSD & PSD correlation ($h_0\text{–}h_5$) | `results/benchmark/spectral_and_readouts_thalamic.json` |
| **Table 7** | Continuous 1-Hz seizure warning across thalamic (41.8 h) & external (35.0 h) streams | `results/benchmark/continuous_1hz_eval.json` |
| **Table 8** | Model parameters, GFLOPs, single-GPU streaming ($B=1$) & batched ($B=64$) latency, VRAM | `results/benchmark/compute_cost.json` (`scripts/evaluation/measure_compute_cost.py`) |
| **Tables S1–S4** | Per-animal AUCs, secondary metrics (AUPRC/Acc/Sens/Spec/F1), exact sign-flip $p$ & BH-FDR $q$ | `results/benchmark/nested_lomo_stats_and_calibration.json` |
| **Table S5** | Probability calibration (raw & nested Platt ECE, Brier, MCE) & sample-spread uncertainty | `results/benchmark/nested_lomo_stats_and_calibration.json` |
| **Table S6** | LOMO vs. event-level Random Split (RS) & Chronological Split (TS) | `results/benchmark/ablations_and_splits.json` |
| **Table S7** | Inference sampler sensitivity ($w$, $K$, $\eta$) | `results/benchmark/sampler_sensitivity/` |
| **Table S8** | Per-animal continuous 1-Hz monitoring metrics & Snyder $p$-values (19 mice) | `results/benchmark/continuous_1hz_eval.json` |

---

## 3. Figures

| Manuscript Figure | Content | Repository Asset |
|---|---|---|
| **Figure 1** | Target-space seizure-forecasting pipeline overview | `docs/figures/figure1_pipeline.png` |
| **Figure 2** | Conditional Cross-Attention & Dual-FiLM U-Net architecture | `docs/figures/figure2_architecture.png` |
| **Figure 3** | Strictly nested LOMO generalization across all 19 animals | `docs/figures/figure3_nested_lomo_19mice.png` |
| **Figure 4** | Mechanism isolation, modality decomposition & uncertainty-guided selective accuracy | `docs/figures/figure4_ablations_and_modalities.png` |
| **Figure 5** | Visual & spectral fidelity of generated 0–3 s post-onset EEG spectrograms | `docs/figures/figure5_target_visualizations.png` |
| **Figure 6** | Classifier-independent target readouts & 7-band spectral error comparison | `docs/figures/figure6_independent_readouts.png` |
| **Figure 7** | Continuous 1-Hz operational warning (76.8 h) & single-GPU latency Pareto | `docs/figures/figure7_continuous_and_latency.png` |
