"""Classifier-independent spectral fidelity, feature-space geometry, and independent readouts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ["TSSF_ENABLE_GNB1"] = "1"

import numpy as np
import scipy.linalg
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.classifier import EEGClassifier, freeze
from common.config import GNB1_MICE, RT_MICE, TARGET_SEC, VPM_MICE, pick_inner_val_mouse
from common.datasets import extract_subwindow, load_mice_eeg
from common.loo_splits import fold_name
from common.spectrogram import signals_to_spectrograms, spec_to_classifier_input_torch

# Frequency resolution: FS=256, N_FFT=128 -> 2.0 Hz per bin (bins 0..30 = 0..60 Hz)
BANDS = [
    ("delta_2_4Hz", 1, 3),
    ("theta_4_6Hz", 2, 4),
    ("swd_fund_6_10Hz", 3, 6),
    ("spindle_10_14Hz", 5, 8),
    ("swd_harm1_14_24Hz", 7, 13),
    ("swd_harm2_24_36Hz", 12, 19),
    ("gamma_36_60Hz", 18, 31),
]


def fold_sub(reg: str, fold: str) -> str:
    return fold_name(fold) if reg == "RT" else f"{reg}/{fold_name(fold)}"


def logmag_to_psd_db(spec_logmag: np.ndarray) -> np.ndarray:
    """spec_logmag [..., 31, 27] -> time-averaged power [dB] per bin [..., 31]."""
    mag = np.expm1(np.clip(spec_logmag, 0.0, 12.0))
    return 10.0 * np.log10(np.mean(mag ** 2, axis=-1) + 1e-6)


def extract_biophysical_features(spec_logmag: np.ndarray) -> np.ndarray:
    """18 neurophysiological spectral/temporal features from [N, 31, 27] log1p(|S|) spectrograms."""
    mag = np.expm1(np.clip(spec_logmag, 0.0, 12.0))
    pwr = mag ** 2 + 1e-8  # [N, 31, 27]
    psd = pwr.mean(axis=-1)  # [N, 31]
    psd_db = 10.0 * np.log10(psd)
    tot = psd[:, 1:].sum(axis=-1, keepdims=True) + 1e-8

    band_db = []
    band_rel = []
    for _, b0, b1 in BANDS:
        bp = psd[:, b0:b1].mean(axis=-1)
        band_db.append(10.0 * np.log10(bp + 1e-8))
        band_rel.append(psd[:, b0:b1].sum(axis=-1) / tot[:, 0])

    # SWD harmonic index: (6-10 Hz + 14-32 Hz) vs flanking (2-4 Hz + 40-60 Hz)
    swd_num = psd[:, 3:6].mean(axis=-1) + psd[:, 7:17].mean(axis=-1)
    swd_den = psd[:, 1:3].mean(axis=-1) + psd[:, 20:31].mean(axis=-1) + 1e-8
    swd_ratio_db = 10.0 * np.log10(swd_num / swd_den)

    freqs = np.arange(1, 31, dtype=np.float32)[None, :] * 2.0
    p_norm = psd[:, 1:] / tot
    centroid = (p_norm * freqs).sum(axis=-1)
    entropy = -(p_norm * np.log(p_norm + 1e-12)).sum(axis=-1) / np.log(30.0)
    env_cv = pwr[:, 3:18, :].mean(axis=1).std(axis=-1) / (pwr[:, 3:18, :].mean(axis=(1, 2)) + 1e-8)

    return np.column_stack(band_db + band_rel + [swd_ratio_db, centroid, entropy, env_cv]).astype(np.float32)


def zero_param_swd_score(spec_logmag: np.ndarray) -> np.ndarray:
    """Zero-parameter physiological SWD fundamental + harmonic power score."""
    mag = np.expm1(np.clip(spec_logmag, 0.0, 12.0))
    psd = (mag ** 2).mean(axis=-1) + 1e-8
    swd = 10.0 * np.log10(psd[:, 3:18].mean(axis=-1))
    flank = 10.0 * np.log10(0.5 * (psd[:, 1:3].mean(axis=-1) + psd[:, 22:31].mean(axis=-1)))
    return swd - 0.5 * flank


def frechet_distance(X: np.ndarray, Y: np.ndarray) -> float:
    if len(X) < 3 or len(Y) < 3:
        return float("nan")
    mu1, mu2 = X.mean(0), Y.mean(0)
    s1 = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-5
    s2 = np.cov(Y, rowvar=False) + np.eye(Y.shape[1]) * 1e-5
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2.0 * covmean))


def rbf_mmd2(X: np.ndarray, Y: np.ndarray) -> float:
    Z = np.vstack([X, Y])
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
    gamma = 1.0 / (2.0 * max(med, 1e-6))
    Kxx = np.exp(-gamma * np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
    Kyy = np.exp(-gamma * np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1))
    Kxy = np.exp(-gamma * np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1))
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


class SmallSpecCNN(nn.Module):
    """Independent 3-stage depthwise-separable CNN readout on raw 31x27 spectrograms (no ResNet18!)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.Conv2d(32, 64, 1),
            nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1, groups=64), nn.Conv2d(64, 128, 1),
            nn.BatchNorm2d(128), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 2))

    def forward(self, x):
        # Per-sample standardize [B, 1, 31, 27] so readout is scale-robust
        mu = x.mean(dim=(2, 3), keepdim=True)
        sd = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
        return self.fc(self.net((x - mu) / sd))


def train_independent_cnn(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                          dev: torch.device, seed: int = 123) -> SmallSpecCNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = SmallSpecCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-3)
    xt = torch.from_numpy(X_tr[:, None].astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    xv = torch.from_numpy(X_va[:, None].astype(np.float32)).to(dev)
    best, best_sd = -1.0, None
    for ep in range(1, 46):
        m.train()
        perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            bx, by = xt[idx], yt[idx]
            # Mild SpecAugment for domain robustness
            bx = bx.clone()
            f0 = int(torch.randint(0, 26, (1,)).item())
            t0 = int(torch.randint(0, 22, (1,)).item())
            bx[:, :, f0:f0 + 4, :] = bx.mean(dim=(2, 3), keepdim=True)
            bx[:, :, :, t0:t0 + 4] = bx.mean(dim=(2, 3), keepdim=True)
            opt.zero_grad()
            F.cross_entropy(m(bx), by, label_smoothing=0.05).backward()
            opt.step()
        if ep >= 8:
            m.eval()
            with torch.no_grad():
                pv = torch.softmax(m(xv), dim=1)[:, 1].cpu().numpy()
            auc = float(roc_auc_score(y_va, pv))
            if auc > best + 1e-6:
                best = auc
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    if best_sd is not None:
        m.load_state_dict(best_sd)
    m.eval()
    return m


@torch.no_grad()
def score_cnn(m: SmallSpecCNN, specs: np.ndarray, dev: torch.device) -> np.ndarray:
    """specs: [N, M, 31, 27] or [N, 31, 27] -> per-event mean probability [N]."""
    if specs.ndim == 3:
        x = torch.from_numpy(specs[:, None].astype(np.float32)).to(dev)
        return torch.softmax(m(x), dim=1)[:, 1].cpu().numpy()
    N, K, F_d, T_d = specs.shape
    flat = specs.reshape(N * K, 1, F_d, T_d).astype(np.float32)
    ps = []
    for i in range(0, len(flat), 512):
        xb = torch.from_numpy(flat[i:i + 512]).to(dev)
        ps.append(torch.softmax(m(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(ps).reshape(N, K).mean(axis=1)


def evaluate_cohort(
    dtag: str, data_rel: str, cohorts: list[tuple[str, list[str]]],
    lomo_root: Path, run_prefix: str, horizons: list[int], dev: torch.device,
) -> dict:
    os.environ["TSSF_DATA_ROOT"] = str(REPO / data_rel)
    import importlib
    import common.config as cfg_mod
    import common.datasets as ds_mod
    cfg_mod.DATA_ROOT = str(REPO / data_rel)
    ds_mod.DATA_ROOT = str(REPO / data_rel)

    per_fold_rows = []
    for reg, mice in cohorts:
        for fold in mice:
            X_te_raw, y_te, _ = load_mice_eeg([fold], region=reg)
            real_te_spec = signals_to_spectrograms(extract_subwindow(X_te_raw, *TARGET_SEC))
            real_psd_db = logmag_to_psd_db(real_te_spec)

            # Train 2 independent readouts strictly on non-test mice (using seed 0 val_mouse for early stop)
            val_m0 = pick_inner_val_mouse(reg, fold, 0, mode="rotate")
            tr_mice0 = [m for m in mice if m not in (fold, val_m0)]
            X_tr_raw, y_tr, _ = load_mice_eeg(tr_mice0, region=reg)
            X_va_raw, y_va, _ = load_mice_eeg([val_m0], region=reg)
            tr_spec = signals_to_spectrograms(extract_subwindow(X_tr_raw, *TARGET_SEC))
            va_spec = signals_to_spectrograms(extract_subwindow(X_va_raw, *TARGET_SEC))

            cnn_ro = train_independent_cnn(tr_spec, y_tr, va_spec, y_va, dev, seed=100)
            X_bio_tr = extract_biophysical_features( np.concatenate([tr_spec, va_spec], axis=0) )
            y_bio_tr = np.concatenate([y_tr, y_va], axis=0)
            gbm_ro = HistGradientBoostingClassifier(max_depth=4, max_iter=150, min_samples_leaf=15, random_state=42)
            gbm_ro.fit(X_bio_tr, y_bio_tr)
            lr_ro = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
            lr_ro.fit(X_bio_tr, y_bio_tr)

            # Real post-onset ceiling AUCs of independent readouts
            real_cnn_auc = float(roc_auc_score(y_te, score_cnn(cnn_ro, real_te_spec, dev)))
            real_bio_te = extract_biophysical_features(real_te_spec)
            real_gbm_auc = float(roc_auc_score(y_te, gbm_ro.predict_proba(real_bio_te)[:, 1]))
            real_lr_auc = float(roc_auc_score(y_te, lr_ro.predict_proba(real_bio_te)[:, 1]))
            real_swd_auc = float(roc_auc_score(y_te, zero_param_swd_score(real_te_spec)))

            # Load seed-0 frozen ResNet18 target classifier for 512-d feature-space distance analysis
            t_ck = torch.load(
                lomo_root / "classifiers" / fold_sub(reg, fold) / "target" / "seed_0" / "best.pth",
                map_location=dev, weights_only=False,
            )
            clf0 = EEGClassifier(n_classes=2, pretrained=False).to(dev)
            clf0.load_state_dict(t_ck["model_state_dict"])
            clf0 = freeze(clf0)
            with torch.no_grad():
                f_real = clf0.encode(spec_to_classifier_input_torch(torch.from_numpy(real_te_spec).to(dev))).cpu().numpy()

            for h in horizons:
                gen_list, res_probs = [], []
                for s in range(5):
                    d_dir = lomo_root / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"{run_prefix}__s{s}"
                    sp_p = d_dir / "final_eval_samples.npz"
                    pr_p = d_dir / "final_eval_probs.npz"
                    if not sp_p.exists() or not pr_p.exists():
                        continue
                    sp = np.load(sp_p)
                    pr = np.load(pr_p)
                    # De-standardize to log1p(|S|)
                    g_lm = sp["test_samples"].astype(np.float32) * float(sp["spec_std"]) + float(sp["spec_mean"])
                    gen_list.append(g_lm)
                    res_probs.append(pr["test_probs"].astype(np.float32))

                if not gen_list:
                    continue
                all_gen = np.concatenate(gen_list, axis=1)  # [N, 80, 31, 27]
                mean_gen = all_gen.mean(axis=1)  # [N, 31, 27]
                p_resnet = np.mean(res_probs, axis=0)

                # 1) Spectral distances (per-sample & ensemble-mean)
                gen_psd_samples = logmag_to_psd_db(all_gen)  # [N, 80, 31]
                lsd_sample = float(np.sqrt(np.mean((gen_psd_samples[:, :, 1:] - real_psd_db[:, None, 1:]) ** 2, axis=-1)).mean())
                gen_psd_mean = gen_psd_samples.mean(axis=1)  # [N, 31]
                lsd_ens = float(np.sqrt(np.mean((gen_psd_mean[:, 1:] - real_psd_db[:, 1:]) ** 2, axis=-1)).mean())

                band_mae = {}
                for bname, b0, b1 in BANDS:
                    band_mae[bname] = float(np.abs(gen_psd_mean[:, b0:b1].mean(-1) - real_psd_db[:, b0:b1].mean(-1)).mean())

                # Ictal PSD profile correlation (2..60 Hz)
                ict = y_te == 1
                r_ictal_psd = float(np.corrcoef(gen_psd_mean[ict, 1:].mean(0), real_psd_db[ict, 1:].mean(0))[0, 1])

                # Spectral & Feature-space distribution distances
                fsd_spec = frechet_distance(gen_psd_mean[:, 1:], real_psd_db[:, 1:])
                mmd_spec = rbf_mmd2(gen_psd_mean[:, 1:], real_psd_db[:, 1:])
                with torch.no_grad():
                    # Sample 1 generated target per seed (5/event -> mean feature)
                    f_gen = clf0.encode(spec_to_classifier_input_torch(torch.from_numpy(all_gen[:, 0]).to(dev))).cpu().numpy()
                ffd_feat = frechet_distance(f_gen, f_real)
                mmd_feat = rbf_mmd2(f_gen, f_real)

                # 2) Independent Readouts on Generated Targets!
                p_cnn = score_cnn(cnn_ro, all_gen[:, :16], dev)  # 16 samples across seeds
                N_ev, K_tot = all_gen.shape[0], all_gen.shape[1]
                # Subsample 20 samples/event across the 5 seeds (4 per seed) for fast biophysical scoring
                idx_sub = np.linspace(0, K_tot - 1, min(20, K_tot), dtype=int)
                sub_flat = all_gen[:, idx_sub].reshape(-1, 31, 27)
                bio_flat = extract_biophysical_features(sub_flat)
                p_gbm = gbm_ro.predict_proba(bio_flat)[:, 1].reshape(N_ev, -1).mean(axis=1)
                p_lr = lr_ro.predict_proba(bio_flat)[:, 1].reshape(N_ev, -1).mean(axis=1)
                p_swd = zero_param_swd_score(sub_flat).reshape(N_ev, -1).mean(axis=1)

                per_fold_rows.append({
                    "dataset": dtag, "region": reg, "fold": fold, "horizon_idx": h,
                    "n_events": int(len(y_te)),
                    "auc_frozen_resnet": float(roc_auc_score(y_te, p_resnet)),
                    "auc_indep_cnn": float(roc_auc_score(y_te, p_cnn)),
                    "auc_indep_gbm": float(roc_auc_score(y_te, p_gbm)),
                    "auc_indep_logreg": float(roc_auc_score(y_te, p_lr)),
                    "auc_zeroparam_swd": float(roc_auc_score(y_te, p_swd)),
                    "rho_resnet_vs_cnn": float(spearmanr(p_resnet, p_cnn).statistic),
                    "rho_resnet_vs_gbm": float(spearmanr(p_resnet, p_gbm).statistic),
                    "real_ceiling_cnn": real_cnn_auc,
                    "real_ceiling_gbm": real_gbm_auc,
                    "real_ceiling_logreg": real_lr_auc,
                    "real_ceiling_swd": real_swd_auc,
                    "lsd_sample_db": lsd_sample,
                    "lsd_ens_db": lsd_ens,
                    "r_ictal_psd": r_ictal_psd,
                    "fsd_spectral": fsd_spec,
                    "mmd2_spectral": mmd_spec,
                    "ffd_feature": ffd_feat,
                    "mmd2_feature": mmd_feat,
                    "band_mae_db": band_mae,
                })
                print(f"[{dtag} {reg}/{fold} h{h}] ResNet={per_fold_rows[-1]['auc_frozen_resnet']:.3f} "
                      f"IndCNN={per_fold_rows[-1]['auc_indep_cnn']:.3f} BioGBM={per_fold_rows[-1]['auc_indep_gbm']:.3f} "
                      f"SWD0={per_fold_rows[-1]['auc_zeroparam_swd']:.3f} | LSD={lsd_sample:.2f}dB rPSD={r_ictal_psd:.3f}")
    return {"dataset": dtag, "rows": per_fold_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["aa", "wake", "gnb1", "abl_compare", "all"])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    if a.mode in ("aa", "all") and (REPO / "outputs" / "nested_lomo_thalamic").exists():
        results["aa_mm"] = evaluate_cohort(
            "aa_mm", "data/processed_aa", [("RT", RT_MICE), ("VPM", VPM_MICE)],
            REPO / "outputs" / "nested_lomo_thalamic", "v6p_mm", [0, 1, 2, 3, 4, 5], dev,
        )
        results["aa_eeg"] = evaluate_cohort(
            "aa_eeg", "data/processed_aa", [("RT", RT_MICE), ("VPM", VPM_MICE)],
            REPO / "outputs" / "nested_lomo_thalamic", "v6p_eeg", [0, 2, 4], dev,
        )
    if a.mode in ("wake", "all") and (REPO / "outputs" / "nested_lomo_filtered").exists():
        results["wake_mm"] = evaluate_cohort(
            "wake_mm", "data/processed_wake", [("RT", RT_MICE), ("VPM", VPM_MICE)],
            REPO / "outputs" / "nested_lomo_filtered", "v6p_mm", [0, 2, 4], dev,
        )
    if a.mode in ("gnb1", "all") and (REPO / "outputs" / "nested_lomo_external").exists():
        results["gnb1_eegemg"] = evaluate_cohort(
            "gnb1_eegemg", "data/gnb1eeg_aa", [("GNB1", GNB1_MICE)],
            REPO / "outputs" / "nested_lomo_external", "v6p_eegemg", [0, 2, 4], dev,
        )
    if a.mode in ("abl_compare", "all") and (REPO / "outputs" / "nested_lomo_ablations").exists():
        # Compare V6+ vs eps_orig vs no_spec_loss vs pure_denoise at h0!
        for vtag in ("abl_eps_orig", "abl_no_spec_loss", "abl_pure_denoise"):
            # Temporarily link or pass ablations root with classifiers from nested_lomo_thalamic
            abl_root = REPO / "outputs" / "nested_lomo_ablations"
            if not (abl_root / "classifiers").exists():
                os.symlink(REPO / "outputs" / "nested_lomo_thalamic" / "classifiers", abl_root / "classifiers")
            results[vtag] = evaluate_cohort(
                vtag, "data/processed_aa", [("RT", RT_MICE), ("VPM", VPM_MICE)],
                abl_root, vtag, [0], dev,
            )

    out_p = out_dir / f"spectral_and_readouts_{a.mode}.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
