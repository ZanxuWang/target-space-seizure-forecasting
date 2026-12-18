"""Inference sensitivity sweep over guidance scale w, DDIM steps K, eta, samples S, and ensemble size M."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TSSF_DATA_ROOT", str(REPO / "data" / "processed_aa"))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from common.classifier import EEGClassifier, freeze
from common.config import HORIZONS, RT_MICE, TARGET_SEC, VPM_MICE, pick_inner_val_mouse
from common.loo_splits import fold_name
from common.v6_datasets import V6MultimodalDataset, load_mice_multimodal
from common.v6_diffusion import XAttnTargetDiffusion, XAttnUNet2D
from scripts.v6_train import eval_generated_target_classifier_avg


def fold_sub(reg: str, fold: str) -> str:
    return fold_name(fold) if reg == "RT" else f"{reg}/{fold_name(fold)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lomo_root", default=str(REPO / "outputs" / "nested_lomo_thalamic"))
    ap.add_argument("--region", required=True, choices=["RT", "VPM"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--horizon_idx", type=int, default=0)
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()

    os.environ["TSSF_DATA_ROOT"] = str(REPO / "data" / "processed_aa")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mice = RT_MICE if a.region == "RT" else VPM_MICE
    lomo_root = Path(a.lomo_root)

    kw = dict(region=a.region, include_emg=True, include_photometry=True)
    bank_te = load_mice_multimodal([a.fold], **kw)

    # Load all 5 ensemble seeds + their paired nested target classifiers & train normalizers
    models = []
    for s in range(5):
        val_m = pick_inner_val_mouse(a.region, a.fold, s, mode="rotate")
        tr_mice = [m for m in mice if m not in (a.fold, val_m)]
        bank_tr = load_mice_multimodal(tr_mice, **kw)
        tr_ds = V6MultimodalDataset(
            bank_tr, cond_range=HORIZONS[a.horizon_idx], target_range=TARGET_SEC,
            norm_mode="global", include_emg=True, include_photometry=True,
        )
        te_ds = V6MultimodalDataset(
            bank_te, cond_range=HORIZONS[a.horizon_idx], target_range=TARGET_SEC,
            norm_mode="global", global_mean=tr_ds.mean, global_std=tr_ds.std,
            emg_mean=tr_ds.emg_mean, emg_std=tr_ds.emg_std,
            include_emg=True, include_photometry=True,
        )
        te_ld = DataLoader(te_ds, batch_size=64, shuffle=False)

        d_ckpt_p = lomo_root / "diffusion" / fold_sub(a.region, a.fold) / f"horizon_{a.horizon_idx}" / f"v6p_mm__s{s}" / "best_model.pth"
        t_ckpt_p = lomo_root / "classifiers" / fold_sub(a.region, a.fold) / "target" / f"seed_{s}" / "best.pth"
        ck = torch.load(d_ckpt_p, map_location=dev, weights_only=False)
        unet = XAttnUNet2D(**ck["model_params"])
        diff = XAttnTargetDiffusion(unet, num_timesteps=1000, device=dev, pred_mode=ck.get("pred_mode", "v"))
        diff.ema_model.load_state_dict(ck["ema_model_state_dict"])

        tck = torch.load(t_ckpt_p, map_location=dev, weights_only=False)
        clf = EEGClassifier(n_classes=2, pretrained=False).to(dev)
        clf.load_state_dict(tck["model_state_dict"])
        clf = freeze(clf)
        models.append((s, diff, clf, te_ld, float(ck["spec_mean"]), float(ck["spec_std"])))

    def eval_cfg(steps: int, guidance: float, eta: float, n_samp: int):
        seed_sample_probs = []
        lsds = []
        y_true = None
        for s, diff, clf, te_ld, g_mean, g_std in models:
            res = eval_generated_target_classifier_avg(
                diff, te_ld, clf, dev, steps=steps, num_samples=n_samp,
                guidance_scale=guidance, spec_mean=g_mean, spec_std=g_std,
                prefix="test", ddim_eta=eta, crn_seed=20000 + s, return_arrays=True,
            )
            seed_sample_probs.append(res["sample_probs"])  # [N, n_samp]
            lsds.append(res["test_lsd_db"])
            y_true = res["y"]
        stack = np.stack(seed_sample_probs, axis=0)  # [5, N, n_samp]
        ens_prob = stack.mean(axis=(0, 2))
        return {
            "auc_ens5": float(roc_auc_score(y_true, ens_prob)),
            "acc_ens5": float(((ens_prob >= 0.5).astype(int) == y_true).mean()),
            "auc_single_mean": float(np.mean([roc_auc_score(y_true, stack[i].mean(axis=1)) for i in range(5)])),
            "lsd_db": float(np.mean(lsds)),
            "stack": stack,
            "y": y_true,
        }

    out = {"region": a.region, "fold": a.fold, "horizon_idx": a.horizon_idx,
           "guidance_sweep": [], "steps_sweep": [], "eta_sweep": [], "sample_ensemble_grid": []}

    for w in [0.0, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]:
        r = eval_cfg(steps=25, guidance=w, eta=0.2, n_samp=8)
        out["guidance_sweep"].append({k: v for k, v in r.items() if k not in ("stack", "y")} | {"guidance": w})

    for K in [5, 10, 25, 50, 100]:
        r = eval_cfg(steps=K, guidance=1.5, eta=0.2, n_samp=8)
        out["steps_sweep"].append({k: v for k, v in r.items() if k not in ("stack", "y")} | {"steps": K})

    for eta in [0.0, 0.2, 0.5, 1.0]:
        r = eval_cfg(steps=25, guidance=1.5, eta=eta, n_samp=8)
        out["eta_sweep"].append({k: v for k, v in r.items() if k not in ("stack", "y")} | {"eta": eta})

    # Sample count S in {1,2,4,8,16,32} x Ensemble size M in {1,2,3,4,5} from a single S=32 pass!
    r32 = eval_cfg(steps=25, guidance=1.5, eta=0.2, n_samp=32)
    st, yt = r32["stack"], r32["y"]
    for M in [1, 2, 3, 4, 5]:
        for S in [1, 2, 4, 8, 16, 32]:
            p = st[:M, :, :S].mean(axis=(0, 2))
            out["sample_ensemble_grid"].append({
                "M_seeds": M, "S_samples": S, "total_samples": M * S,
                "auc": float(roc_auc_score(yt, p)),
                "acc": float(((p >= 0.5).astype(int) == yt).mean()),
            })

    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(out, indent=2))
    print(f"Saved sensitivity sweep -> {a.out_json}")


if __name__ == "__main__":
    main()
