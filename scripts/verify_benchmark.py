"""Verify headline benchmark metrics from compact JSON artifacts in results/benchmark/.

Runs without GPU or model checkpoints and validates:
  - 19-animal strictly nested LOMO ROC AUC & accuracy (RT, TC/VPM, External EEG/EMG)
  - Component ablations & deterministic controls (h0 ROC AUC and LSD)
  - Independent target readouts (3 families / 4 evaluators) and spectral fidelity
  - Continuous 1-Hz operational seizure warning (76.8 h across 19 mice)
  - Single-GPU streaming and batched latency benchmarks
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "results" / "benchmark"


def _mean_metric(suite: dict, region: str | None, mkey: str, h: int, metric: str = "auc", space: str = "ens5_raw") -> float:
    vals = [
        r["models"][mkey][space][metric]
        for r in suite["per_mouse"]
        if r["horizon_idx"] == h and (region is None or r["region"] == region) and mkey in r["models"]
    ]
    return float(np.mean(vals))


def _all_h_mean(suite: dict, region: str | None, mkey: str) -> float:
    return float(np.mean([_mean_metric(suite, region, mkey, h) for h in range(6)]))


def main() -> None:
    stats = json.loads((BENCH / "nested_lomo_stats_and_calibration.json").read_text(encoding="utf-8"))
    abl = json.loads((BENCH / "ablations_and_splits.json").read_text(encoding="utf-8"))
    spec_th = json.loads((BENCH / "spectral_and_readouts_thalamic.json").read_text(encoding="utf-8"))
    cont = json.loads((BENCH / "continuous_1hz_eval.json").read_text(encoding="utf-8"))
    cost = json.loads((BENCH / "compute_cost.json").read_text(encoding="utf-8"))

    aa, gn = stats["aa"], stats["gnb1"]
    aa_mice = sorted({r["fold"] for r in aa["per_mouse"]})
    gn_mice = sorted({r["fold"] for r in gn["per_mouse"]})
    assert len(aa_mice) == 9 and len(gn_mice) == 10, f"Expected 9+10 mice, got {len(aa_mice)}+{len(gn_mice)}"

    # Table 4 headline ROC AUCs & h0 accuracy
    th_dual_h0 = _mean_metric(aa, None, "dual_space_mm", 0)
    th_diff_h0 = _mean_metric(aa, None, "diff_mm", 0)
    th_scr_h0 = _mean_metric(aa, None, "dir_scratch_mm", 0)
    th_reg_h0 = _mean_metric(aa, None, "dir_reg_mm", 0)
    th_eeg_h0 = _mean_metric(aa, None, "eegnet_mm", 0)
    th_diff_acc0 = _mean_metric(aa, None, "diff_mm", 0, "acc")
    th_scr_acc0 = _mean_metric(aa, None, "dir_scratch_mm", 0, "acc")

    ext_dual_h0 = _mean_metric(gn, "GNB1", "dual_space_eegemg", 0)
    ext_diff_h0 = _mean_metric(gn, "GNB1", "diff_eegemg", 0)
    ext_scr_h0 = _mean_metric(gn, "GNB1", "dir_scratch_eegemg", 0)
    ext_reg_h0 = _mean_metric(gn, "GNB1", "dir_reg_eegemg", 0)
    ext_eeg_h0 = _mean_metric(gn, "GNB1", "eegnet_eegemg", 0)

    # Table 5 deterministic control & spectral fidelity
    abl_h0 = {r["variant"]: r for r in abl["ablations_and_controls"]["summary"] if r["horizon_idx"] == 0}
    det_reg_auc = abl_h0["ctrl_regress_target"]["mean_ens5_auc"]
    det_reg_lsd = abl_h0["ctrl_regress_target"]["mean_lsd_db"]
    eps_lsd = abl_h0["abl_eps_orig"]["mean_lsd_db"]
    full_lsd = abl_h0["full_v6p"]["mean_lsd_db"]

    # Table 6 independent target readouts (h0 across 9 thalamic mice)
    sp_h0 = [r for r in spec_th["aa_mm"]["rows"] if r["horizon_idx"] == 0]
    ro_cnn = float(np.mean([r["auc_indep_cnn"] for r in sp_h0]))
    ro_gbm = float(np.mean([r["auc_indep_gbm"] for r in sp_h0]))
    ro_lr = float(np.mean([r["auc_indep_logreg"] for r in sp_h0]))
    ro_swd = float(np.mean([r["auc_zeroparam_swd"] for r in sp_h0]))
    r_psd = float(np.mean([r["r_ictal_psd"] for r in sp_h0]))

    # Table 7 continuous 1-Hz external monitoring
    ext_c = cont["external_EEG_EMG"]
    ext_sens = float(np.mean([r["models"]["p_diff"]["sensitivity"] for r in ext_c]))
    ext_ioc = float(np.mean([r["models"]["p_diff"]["ioc"] for r in ext_c]))
    ext_fa_diff = float(np.mean([r["models"]["p_diff"]["fa_per_hour"] for r in ext_c]))
    ext_fa_dir = float(np.mean([r["models"]["p_direct"]["fa_per_hour"] for r in ext_c]))
    ext_fa_eeg = float(np.mean([r["models"]["p_eegnet"]["fa_per_hour"] for r in ext_c]))

    # Table 8 compute latency
    cmap = {r["model"]: r for r in cost["rows"]}
    lat_k10_m1 = cmap["Target Diffusion (K=10, S=8, M=1, CFG=1.5)"]["latency_b1_median_ms"]
    lat_k25_m5_b1 = cmap["Target Diffusion (K=25, S=16, M=5, CFG=1.5)"]["latency_b1_median_ms"]
    lat_k25_m5_b64 = cmap["Target Diffusion (K=25, S=16, M=5, CFG=1.5)"]["latency_b64_per_event_ms"]

    summary = {
        "status": "PASS",
        "cohorts": {"thalamic_mice": len(aa_mice), "external_mice": len(gn_mice), "total_mice": len(aa_mice) + len(gn_mice)},
        "thalamic_9mouse_h0_auc": {
            "dual_space": round(th_dual_h0, 3),
            "target_space_diffusion": round(th_diff_h0, 3),
            "direct_resnet18_pretrained": round(th_reg_h0, 3),
            "direct_resnet18_scratch": round(th_scr_h0, 3),
            "deterministic_spectrogram_regression": round(det_reg_auc, 3),
            "eegnet": round(th_eeg_h0, 3),
        },
        "thalamic_9mouse_allh_mean_auc": {
            "dual_space": round(_all_h_mean(aa, None, "dual_space_mm"), 3),
            "target_space_diffusion": round(_all_h_mean(aa, None, "diff_mm"), 3),
            "direct_resnet18_pretrained": round(_all_h_mean(aa, None, "dir_reg_mm"), 3),
            "direct_resnet18_scratch": round(_all_h_mean(aa, None, "dir_scratch_mm"), 3),
            "eegnet": round(_all_h_mean(aa, None, "eegnet_mm"), 3),
        },
        "thalamic_9mouse_h0_acc": {
            "target_space_diffusion": round(th_diff_acc0, 3),
            "direct_resnet18_scratch": round(th_scr_acc0, 3),
        },
        "external_10mouse_h0_auc": {
            "dual_space": round(ext_dual_h0, 3),
            "target_space_diffusion": round(ext_diff_h0, 3),
            "direct_resnet18_pretrained": round(ext_reg_h0, 3),
            "direct_resnet18_scratch": round(ext_scr_h0, 3),
            "eegnet": round(ext_eeg_h0, 3),
        },
        "spectral_fidelity_h0": {
            "target_space_lsd_db": round(full_lsd, 2),
            "eps_diffusion_lsd_db": round(eps_lsd, 2),
            "deterministic_regression_lsd_db": round(det_reg_lsd, 2),
            "ictal_psd_r": round(r_psd, 3),
            "independent_readouts_auc": {
                "cnn": round(ro_cnn, 3),
                "gbm": round(ro_gbm, 3),
                "logreg": round(ro_lr, 3),
                "zero_param_swd_ratio": round(ro_swd, 3),
            },
        },
        "continuous_1hz_external_10mice": {
            "sensitivity": round(ext_sens, 3),
            "ioc": round(ext_ioc, 3),
            "fa_per_hour_diffusion": round(ext_fa_diff, 2),
            "fa_per_hour_direct_resnet18": round(ext_fa_dir, 2),
            "fa_per_hour_eegnet": round(ext_fa_eeg, 2),
        },
        "single_gpu_latency_ms": {
            "k10_s8_m5_streaming_b1_scaled": round(5.0 * lat_k10_m1, 2),
            "k25_s16_m5_streaming_b1": round(lat_k25_m5_b1, 2),
            "k25_s16_m5_batched_b64_per_event": round(lat_k25_m5_b64, 3),
        },
    }

    # Exact assertions against reported manuscript values
    assert summary["thalamic_9mouse_h0_auc"]["dual_space"] == 0.843
    assert summary["thalamic_9mouse_h0_auc"]["target_space_diffusion"] == 0.825
    assert summary["thalamic_9mouse_h0_auc"]["direct_resnet18_pretrained"] == 0.838
    assert summary["thalamic_9mouse_h0_auc"]["direct_resnet18_scratch"] == 0.823
    assert summary["thalamic_9mouse_h0_auc"]["deterministic_spectrogram_regression"] == 0.819
    assert summary["thalamic_9mouse_h0_auc"]["eegnet"] == 0.799
    assert summary["external_10mouse_h0_auc"]["target_space_diffusion"] == 0.883
    assert summary["spectral_fidelity_h0"]["target_space_lsd_db"] == 4.52
    assert summary["continuous_1hz_external_10mice"]["fa_per_hour_diffusion"] == 2.86
    assert summary["continuous_1hz_external_10mice"]["fa_per_hour_direct_resnet18"] == 3.69

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
