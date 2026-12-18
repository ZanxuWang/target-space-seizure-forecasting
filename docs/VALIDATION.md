# Release Validation Summary

This repository is verified at two independent levels prior to release.

## 1. 19-Animal Nested-LOMO Benchmark Verification (`scripts/verify_benchmark.py`)

| Check | Verified Value | Status |
|---|---:|---|
| Cohorts & held-out animals | 19 mice (5 RT, 4 TC/`VPM`, 10 External `GNB1`) | PASS |
| Total balanced event windows | 3,498 (1,566 thalamic + 1,932 external) | PASS |
| Evaluated continuous monitoring streams | 76.8 h (41.8 h thalamic + 35.0 h external) | PASS |
| All-Thalamic $h_0$ ROC AUC (Dual-Space / Diffusion / Direct Pretr. / Scratch / Det. Reg. / EEGNet) | 0.843 / 0.825 / 0.838 / 0.823 / 0.819 / 0.799 | PASS |
| All-Thalamic $h_0$ accuracy (Diffusion vs. Direct Scratch) | 71.7% vs. 69.4% | PASS |
| External 10-mouse $h_0$ ROC AUC (Dual-Space / Diffusion / Direct Pretr. / Scratch / EEGNet) | 0.894 / 0.883 / 0.896 / 0.893 / 0.881 | PASS |
| Target spectral fidelity ($h_0$ LSD: Diffusion vs. $\epsilon$-Diffusion vs. Det. Reg.) | 4.52 dB vs. 8.24 dB vs. 8.88 dB ($r_{\mathrm{PSD}} = 0.977$) | PASS |
| Independent readouts ($h_0$: CNN / GBM / LogReg / Zero-param SWD ratio) | 0.800 / 0.812 / 0.813 / 0.824 | PASS |
| Continuous 1-Hz external monitoring (Diffusion Sens / IoC / FA/h vs. Direct / EEGNet) | 0.710 / +0.352 / 2.86 vs. 3.69 / 4.05 FA/h | PASS |
| Single-GPU latency (L40S: 5-seed $K=10$ streaming / $K=25$ streaming / $K=25$ batched) | 798.05 ms / 1980.97 ms / 354.447 ms/ev | PASS |

## 2. Processed Thalamic CSV Snapshot & Code Compilation (`scripts/reproduce_paper.py`)

| Check | Result |
|---|---|
| Python bytecode compilation (`common/` and `scripts/`) | PASS |
| Processed thalamic CSV audit (`data/processed/`: 9 mice, 1,566 events, 5,376 samples/signal) | PASS |
| Compact probability snapshot checks (60 Table 4 cells, 24 paired delta rows, $5\times 16 = 80$ ensemble targets) | PASS |

Run both checks without a GPU:

```bash
python -m scripts.verify_benchmark
python -m scripts.reproduce_paper --skip-figures
```
