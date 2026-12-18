"""Aggregate Modality Decomposition (EXP-02), Protocol Bridge (EXP-03), 15-way Ablations &
Deterministic Controls (EXP-06), Sampler Sensitivity (EXP-07), and Split Strategies (EXP-08).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
from sklearn.metrics import roc_auc_score

from common.config import RT_MICE, VPM_MICE
from common.loo_splits import fold_name
from scripts.evaluation.eval_stats_and_calibration import binary_all_metrics, exact_signflip_p, load_ensemble_npz


def fold_sub(reg: str, fold: str) -> str:
    return fold_name(fold) if reg == "RT" else f"{reg}/{fold_name(fold)}"


def collect_modality_decomposition() -> dict:
    lomo = REPO / "outputs" / "nested_lomo_thalamic"
    if not lomo.exists():
        return {}
    rows = []
    for reg, mice in [("RT", RT_MICE), ("VPM", VPM_MICE)]:
        for fold in mice:
            for h in (0, 2, 4):
                entry = {"region": reg, "fold": fold, "horizon_idx": h, "diffusion": {}, "direct_reg": {}}
                for mtag in ("eeg", "eegemg", "eegphoto", "mm"):
                    dp = [lomo / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"v6p_{mtag}__s{s}" / "final_eval_probs.npz"
                          for s in range(5)]
                    d = load_ensemble_npz(dp)
                    if d is not None:
                        entry["diffusion"][mtag] = binary_all_metrics(d["test_y"], d["test_probs_ens"])["auc"]

                    if mtag == "eeg":
                        cp = [lomo / "classifiers" / fold_sub(reg, fold) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                              for s in range(5)]
                    else:
                        mdir = {"eegemg": "eeg_emg", "eegphoto": "eeg_photo", "mm": "eeg_emg_photo"}[mtag]
                        cp = [lomo / "classifiers_mm" / reg / f"fold_{fold}" / mdir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                              for s in range(5)]
                    c = load_ensemble_npz(cp)
                    if c is not None:
                        entry["direct_reg"][mtag] = binary_all_metrics(c["test_y"], c["test_probs_ens"])["auc"]
                rows.append(entry)
    return {"rows": rows}


def collect_bridge() -> dict:
    br = REPO / "outputs" / "protocol_bridge_aa"
    lomo = REPO / "outputs" / "nested_lomo_thalamic"
    paper_art = REPO / "results" / "paper" / "artifacts"
    if not br.exists():
        return {}
    rows = []
    for reg, fold in [("RT", "M238"), ("VPM", "M710")]:
        for mtag in ("eeg", "mm"):
            for h in range(6):
                rec = {"region": reg, "fold": fold, "modality": mtag, "horizon_idx": h}
                # Paper original AUC if artifact exists
                p_sub = ("anchor_eeg" if mtag == "eeg" else ("anchor_b02" if reg == "RT" else "anchor_vpm"))
                # Check bridge steps
                for step_key, root_p, pref in [
                    ("aa_paperproto", br, f"br_aa_paperproto_{mtag}"),
                    ("aa_nested_orig_eps", br, f"br_aa_nested_orig_{mtag}"),
                    ("aa_nested_v6plus", lomo, f"v6p_{mtag}"),
                ]:
                    ps = [root_p / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"{pref}__s{s}" / "final_eval_probs.npz"
                          for s in range(5)]
                    d = load_ensemble_npz(ps)
                    if d is not None:
                        rec[step_key] = binary_all_metrics(d["test_y"], d["test_probs_ens"])["auc"]
                rows.append(rec)
    return {"rows": rows}


def collect_ablations() -> dict:
    lomo = REPO / "outputs" / "nested_lomo_thalamic"
    abl = REPO / "outputs" / "nested_lomo_ablations"
    if not abl.exists() or not lomo.exists():
        return {}

    variants = [
        ("full_v6p", "diff_lomo", "v6p_mm"),
        ("ctrl_regress_target", "ctrl", "regress_target"),
        ("ctrl_regress_feature", "ctrl", "regress_feature"),
        ("ctrl_direct_matched", "ctrl_lomo", "dm_mm"),
        ("abl_cond_xattn_only", "diff_abl", "abl_cond_xattn_only"),
        ("abl_cond_film", "diff_abl", "abl_cond_film"),
        ("abl_cond_concat", "diff_abl", "abl_cond_concat"),
        ("abl_no_aux_ce", "diff_abl", "abl_no_aux_ce"),
        ("abl_no_aux_fm", "diff_abl", "abl_no_aux_fm"),
        ("abl_pure_denoise", "diff_abl", "abl_pure_denoise"),
        ("abl_no_spec_loss", "diff_abl", "abl_no_spec_loss"),
        ("abl_no_past_ce", "diff_abl", "abl_no_past_ce"),
        ("abl_no_mouse_adv", "diff_abl", "abl_no_mouse_adv"),
        ("abl_no_cfg_drop", "diff_abl", "abl_no_cfg_drop"),
        ("abl_no_aug_mixup", "diff_abl", "abl_no_aug_mixup"),
        ("abl_scratch_conv_enc", "diff_abl", "abl_scratch_conv_enc"),
        ("abl_eps_orig", "diff_abl", "abl_eps_orig"),
        ("lw_ce05_fm10", "diff_abl", "lw_ce05_fm10"),
        ("lw_ce20_fm50", "diff_abl", "lw_ce20_fm50"),
    ]

    per_mouse = []
    summary_by_variant = []

    for h in (0, 2):
        ref_aucs = {}
        var_aucs = {v[0]: {} for v in variants}
        var_accs = {v[0]: {} for v in variants}
        var_lsds = {v[0]: {} for v in variants}
        var_single = {v[0]: {} for v in variants}

        for reg, mice in [("RT", RT_MICE), ("VPM", VPM_MICE)]:
            for fold in mice:
                m_id = f"{reg}/{fold}"
                for vname, kind, pref in variants:
                    if kind == "diff_lomo":
                        base = lomo / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}"
                        ps = [base / f"{pref}__s{s}" / "final_eval_probs.npz" for s in range(5)]
                        ss = [base / f"{pref}__s{s}" / "summary.json" for s in range(5)]
                    elif kind == "diff_abl":
                        base = abl / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}"
                        ps = [base / f"{pref}__s{s}" / "final_eval_probs.npz" for s in range(5)]
                        ss = [base / f"{pref}__s{s}" / "summary.json" for s in range(5)]
                    elif kind == "ctrl":
                        base = abl / "controls" / pref / fold_sub(reg, fold) / f"horizon_{h}"
                        ps = [base / f"{pref}__s{s}" / "final_eval_probs.npz" for s in range(5)]
                        ss = [base / f"{pref}__s{s}" / "summary.json" for s in range(5)]
                    else:
                        base = lomo / "controls" / "direct_matched" / fold_sub(reg, fold) / f"horizon_{h}"
                        ps = [base / f"{pref}__s{s}" / "final_eval_probs.npz" for s in range(5)]
                        ss = [base / f"{pref}__s{s}" / "summary.json" for s in range(5)]

                    d = load_ensemble_npz(ps)
                    if d is None:
                        continue
                    bm = binary_all_metrics(d["test_y"], d["test_probs_ens"])
                    var_aucs[vname][m_id] = bm["auc"]
                    var_accs[vname][m_id] = bm["acc"]
                    var_single[vname][m_id] = float(np.mean([roc_auc_score(d["test_y"], sp) for sp in d["test_probs_seeds"]]))

                    lsd_vals = []
                    for sp_json in ss:
                        if sp_json.exists():
                            js = json.loads(sp_json.read_text())
                            val_l = js.get("final_test_lsd_db", js.get("final_eval_metrics", {}).get("final_test_lsd_db", float("nan")))
                            if val_l is not None and np.isfinite(val_l):
                                lsd_vals.append(float(val_l))
                    var_lsds[vname][m_id] = float(np.mean(lsd_vals)) if lsd_vals else float("nan")
                    if vname == "full_v6p":
                        ref_aucs[m_id] = bm["auc"]

                per_mouse.append({
                    "horizon_idx": h, "mouse": m_id,
                    "aucs": {vn: var_aucs[vn].get(m_id) for vn, _, _ in variants if m_id in var_aucs[vn]},
                })

        for vname, _, _ in variants:
            common_m = [m for m in ref_aucs if m in var_aucs[vname]]
            if not common_m:
                continue
            a_vec = np.array([var_aucs[vname][m] for m in common_m])
            r_vec = np.array([ref_aucs[m] for m in common_m])
            deltas = a_vec - r_vec
            summary_by_variant.append({
                "horizon_idx": h,
                "variant": vname,
                "n_mice": len(common_m),
                "mean_ens5_auc": float(a_vec.mean()),
                "sd_ens5_auc": float(a_vec.std(ddof=1)) if len(a_vec) > 1 else 0.0,
                "mean_single_seed_auc": float(np.mean([var_single[vname][m] for m in common_m])),
                "ensemble_gain_auc": float(a_vec.mean() - np.mean([var_single[vname][m] for m in common_m])),
                "mean_ens5_acc": float(np.mean([var_accs[vname][m] for m in common_m])),
                "mean_lsd_db": float(np.nanmean([var_lsds[vname][m] for m in common_m])),
                "delta_vs_full_v6p": float(deltas.mean()),
                "p_signflip_vs_full": exact_signflip_p(deltas) if vname != "full_v6p" else 1.0,
            })
    return {"summary": summary_by_variant, "per_mouse": per_mouse}


def collect_splits() -> dict:
    out = {}
    for stag in ("aa", "wake"):
        root = REPO / "outputs" / f"split_eval_{stag}"
        if not root.exists():
            continue
        rows = []
        for base_reg in ("RT", "VPM"):
            for kind in ("RS", "TS"):
                reg = f"{base_reg}_{kind}"
                fold = f"Z_{reg}_TEST"
                for mtag in ("eeg", "mm"):
                    mm_dir = "eeg_emg_photo"
                    for h in (0, 2, 4):
                        dp = [root / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"v6p_{mtag}__s{s}" / "final_eval_probs.npz"
                              for s in range(5)]
                        cp = (
                            [root / "classifiers" / fold_sub(reg, fold) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz" for s in range(5)]
                            if mtag == "eeg" else
                            [root / "classifiers_mm" / reg / f"fold_{fold}" / mm_dir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz" for s in range(5)]
                        )
                        ep = [root / "eegnet" / reg / f"fold_{fold}" / ("eeg" if mtag == "eeg" else mm_dir) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                              for s in range(5)]
                        rec = {"dataset": stag, "cohort": base_reg, "split": kind, "modality": mtag, "horizon_idx": h}
                        for key, plist in [("diff", dp), ("dir_reg", cp), ("eegnet", ep)]:
                            d = load_ensemble_npz(plist)
                            if d is not None:
                                m = binary_all_metrics(d["test_y"], d["test_probs_ens"])
                                rec[f"{key}_auc"] = m["auc"]
                                rec[f"{key}_acc"] = m["acc"]
                        rows.append(rec)
        out[stag] = rows
    return out


def main():
    out_dir = REPO / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "modality_decomposition": collect_modality_decomposition(),
        "protocol_bridge": collect_bridge(),
        "ablations_and_controls": collect_ablations(),
        "split_strategies": collect_splits(),
    }
    p = out_dir / "ablations_splits_bridge.json"
    p.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {p}")


if __name__ == "__main__":
    main()
