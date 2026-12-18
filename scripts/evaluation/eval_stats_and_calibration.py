"""Multi-level statistical inference (exact sign-flip, Wilcoxon, mouse/session/event hierarchical bootstrap,
BH-FDR & Holm multiplicity), secondary accuracy metrics, probability calibration, and stochastic uncertainty
analysis.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC AUC with tie-averaging (matches sklearn roc_auc_score to 1e-15, ~30x faster)."""
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - 0.5 * n1 * (n1 + 1)) / (n1 * n0))

from common.config import GNB1_MICE, RT_MICE, VPM_MICE
from common.loo_splits import fold_name


def fold_sub(reg: str, fold: str) -> str:
    return fold_name(fold) if reg == "RT" else f"{reg}/{fold_name(fold)}"


def exact_signflip_p(deltas: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value across N subjects (exact up to N=20)."""
    d = np.asarray(deltas, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(d.mean()))
    if n <= 20:
        # Vectorized bitmask enumeration of all 2^n sign flips
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        means = np.abs((signs * d[None, :]).mean(axis=1))
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=(100000, n))
    means = np.abs((signs * d[None, :]).mean(axis=1))
    return float((np.sum(means >= obs - 1e-12) + 1) / (len(means) + 1))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return q.tolist()


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - k)))
        adj[idx] = val
        prev = val
    return adj.tolist()


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    rel = []
    N = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            gap = abs(acc - conf)
            ece += (cnt / N) * gap
            mce = max(mce, gap)
            rel.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "mean_pred": conf, "emp_pos": acc})
        else:
            rel.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": 0, "mean_pred": None, "emp_pos": None})
    return float(ece), float(mce), rel


def fit_platt_calibrator(val_y: np.ndarray, val_p: np.ndarray) -> tuple[float, float]:
    """Fit logistic calibration logit(p_cal) = a * logit(p) + b strictly on inner validation data."""
    z = logit(np.clip(val_p, 1e-5, 1.0 - 1e-5))
    y = val_y.astype(np.float64)

    def nll(params):
        a, b = params
        logits = a * z + b
        # Mild L2 prior around identity (a=1, b=0) prevents overfitting small val splits
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        return float(loss)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = res.x
    if a < 0.05:
        a = 0.05
    return float(a), float(b)


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    z = logit(np.clip(p, 1e-5, 1.0 - 1e-5))
    return expit(a * z + b).astype(np.float32)


def binary_all_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = (p >= thr).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    ece, mce, _ = compute_ece(y, p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "acc": float((pred == y).mean()),
        "bal_acc": float(0.5 * (sens + spec)),
        "sens": float(sens),
        "spec": float(spec),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "nll": float(log_loss(y, np.clip(p, 1e-5, 1.0 - 1e-5))),
        "ece": ece,
        "mce": mce,
    }


def hierarchical_delta_auc_bootstrap(
    records: list[dict], n_boot: int = 4000, seed: int = 42
) -> dict:
    """Two-stage/three-stage cluster bootstrap: resample mice -> sessions within mouse -> events within session."""
    rng = np.random.default_rng(seed)
    n_mice = len(records)
    mouse_deltas = np.array([
        roc_auc_score(r["y"], r["p_a"]) - roc_auc_score(r["y"], r["p_b"]) for r in records
    ])
    obs_mean = float(mouse_deltas.mean())

    # Pre-sample K=2000 independent (session -> event) bootstrap replicates per mouse using fast Mann-Whitney AUC
    n_within = 2000
    within_deltas = np.empty((n_mice, n_within), dtype=np.float64)
    for mi, r in enumerate(records):
        s_ids = r["sessions"]
        uniq = np.unique(s_ids)
        grps = [np.where(s_ids == u)[0] for u in uniq]
        n_s = len(grps)
        y_arr, pa_arr, pb_arr = r["y"], r["p_a"], r["p_b"]
        for k in range(n_within):
            if n_s == 1:
                g0 = grps[0]
                ev_idx = g0[rng.integers(0, len(g0), size=len(g0))]
            else:
                s_pick = rng.integers(0, n_s, size=n_s)
                ev_idx = np.concatenate([
                    grps[si][rng.integers(0, len(grps[si]), size=len(grps[si]))] for si in s_pick
                ])
            d_val = fast_auc(y_arr[ev_idx], pa_arr[ev_idx]) - fast_auc(y_arr[ev_idx], pb_arr[ev_idx])
            within_deltas[mi, k] = mouse_deltas[mi] if not np.isfinite(d_val) else d_val

    m_idx = rng.integers(0, n_mice, size=(n_boot, n_mice))
    w_idx = rng.integers(0, n_within, size=(n_boot, n_mice))
    boot_means = within_deltas[m_idx, w_idx].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value via centered null shift
    p_boot = float(np.mean(np.abs(boot_means - boot_means.mean()) >= abs(obs_mean) - 1e-12))
    return {
        "mean_delta_auc": obs_mean,
        "sd_across_mice": float(mouse_deltas.std(ddof=1)) if n_mice > 1 else 0.0,
        "hier_ci95_lo": float(lo),
        "hier_ci95_hi": float(hi),
        "p_hier_boot": p_boot,
        "p_exact_signflip": exact_signflip_p(mouse_deltas),
        "p_wilcoxon": float(wilcoxon(mouse_deltas).pvalue) if n_mice >= 5 and not np.allclose(mouse_deltas, 0) else float("nan"),
        "p_paired_t": float(ttest_rel(
            [roc_auc_score(r["y"], r["p_a"]) for r in records],
            [roc_auc_score(r["y"], r["p_b"]) for r in records],
        ).pvalue) if n_mice >= 2 else float("nan"),
        "wins": int(np.sum(mouse_deltas > 0)),
        "n_mice": n_mice,
    }


def load_session_ids(meta_dir: Path, reg: str, fold: str, n_expected: int) -> np.ndarray:
    p = meta_dir / reg / fold / "events.csv"
    if p.exists():
        df = pd.read_csv(p).sort_values("row")
        col = "session_id" if "session_id" in df.columns else ("file" if "file" in df.columns else None)
        if col and len(df) == n_expected:
            return df[col].astype(str).values
    return np.array(["s0"] * n_expected)


def load_ensemble_npz(paths: list[Path]) -> dict | None:
    tes, vas, tys, vys, samps = [], [], [], [], []
    for p in paths:
        if not p.exists():
            return None
        z = np.load(p)
        tes.append(z["test_probs"].astype(np.float32))
        tys.append(z["test_y"].astype(np.int64))
        if "val_probs" in z and len(z["val_probs"]) > 0:
            vas.append(z["val_probs"].astype(np.float32))
            vys.append(z["val_y"].astype(np.int64))
        if "test_sample_probs" in z and z["test_sample_probs"].size > 0:
            samps.append(z["test_sample_probs"].astype(np.float32))
    out = {
        "test_y": tys[0],
        "test_probs_ens": np.mean(tes, axis=0),
        "test_probs_seeds": np.stack(tes, axis=0),
        "val_y_concat": np.concatenate(vys) if vys else np.array([], dtype=np.int64),
        "val_probs_concat": np.concatenate(vas) if vas else np.array([], dtype=np.float32),
    }
    if samps:
        out["test_sample_probs"] = np.concatenate(samps, axis=1)  # [N, 80]
    return out


def analyze_cohort_suite(
    suite_name: str, lomo_root: Path, meta_dir: Path,
    cohorts: list[tuple[str, list[str]]], mm_mod: str, horizons: list[int],
) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    mm_cls_dir = "eeg_emg_photo" if mm_mod == "mm" else "eeg_emg"
    per_mouse = []
    uncertainty_rows = []
    cal_curves = {}
    orig_root = lomo_root.parent / f"{lomo_root.name}_origdir"
    has_orig = orig_root.exists()
    scratch_root = lomo_root.parent / f"{lomo_root.name}_scratchdir"
    has_scratch = scratch_root.exists()

    tasks = [(reg, fold, h) for reg, mice in cohorts for fold in mice for h in horizons]

    def _load_one_cell(item):
        reg, fold, h = item
        models_paths = {
            f"diff_{mm_mod}": [
                lomo_root / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"v6p_{mm_mod}__s{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
            "diff_eeg": [
                lomo_root / "diffusion" / fold_sub(reg, fold) / f"horizon_{h}" / f"v6p_eeg__s{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
            f"dir_reg_{mm_mod}": [
                lomo_root / "classifiers_mm" / reg / f"fold_{fold}" / mm_cls_dir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
            "dir_reg_eeg": [
                lomo_root / "classifiers" / fold_sub(reg, fold) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
            f"eegnet_{mm_mod}": [
                lomo_root / "eegnet" / reg / f"fold_{fold}" / mm_cls_dir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
            "eegnet_eeg": [
                lomo_root / "eegnet" / reg / f"fold_{fold}" / "eeg" / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ],
        }
        if has_orig:
            models_paths[f"dir_orig_{mm_mod}"] = [
                orig_root / "classifiers_mm" / reg / f"fold_{fold}" / mm_cls_dir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ]
            models_paths["dir_orig_eeg"] = [
                orig_root / "classifiers" / fold_sub(reg, fold) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ]
        if has_scratch:
            models_paths[f"dir_scratch_{mm_mod}"] = [
                scratch_root / "classifiers_mm" / reg / f"fold_{fold}" / mm_cls_dir / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ]
            models_paths["dir_scratch_eeg"] = [
                scratch_root / "classifiers" / fold_sub(reg, fold) / f"horizon_{h}" / f"seed_{s}" / "final_eval_probs.npz"
                for s in range(5)
            ]
        dm_p = [
            lomo_root / "controls" / "direct_matched" / fold_sub(reg, fold) / f"horizon_{h}" / f"dm_{mm_mod}__s{s}" / "final_eval_probs.npz"
            for s in range(5)
        ]
        if all(p.exists() for p in dm_p):
            models_paths[f"direct_matched_{mm_mod}"] = dm_p

        loaded = {k: load_ensemble_npz(ps) for k, ps in models_paths.items()}
        loaded = {k: v for k, v in loaded.items() if v is not None}
        if not loaded:
            return None
        if f"diff_{mm_mod}" in loaded and f"dir_reg_{mm_mod}" in loaded:
            dp, rp = loaded[f"diff_{mm_mod}"], loaded[f"dir_reg_{mm_mod}"]
            dv_m, dv_s = float(dp["val_probs_concat"].mean()), float(dp["val_probs_concat"].std() + 1e-6)
            rv_m, rv_s = float(rp["val_probs_concat"].mean()), float(rp["val_probs_concat"].std() + 1e-6)
            te_z = 0.5 * ((dp["test_probs_ens"] - dv_m) / dv_s) + 0.5 * ((rp["test_probs_ens"] - rv_m) / rv_s)
            va_d_n = min(len(dp["val_probs_concat"]), len(rp["val_probs_concat"]))
            va_z = 0.5 * ((dp["val_probs_concat"][:va_d_n] - dv_m) / dv_s) + 0.5 * ((rp["val_probs_concat"][:va_d_n] - rv_m) / rv_s)
            sd_z = 0.5 * ((dp["test_probs_seeds"] - dv_m) / dv_s) + 0.5 * ((rp["test_probs_seeds"] - rv_m) / rv_s)
            loaded[f"dual_space_{mm_mod}"] = {
                "test_y": dp["test_y"],
                "test_probs_ens": expit(te_z).astype(np.float32),
                "test_probs_seeds": expit(sd_z).astype(np.float32),
                "val_y_concat": dp["val_y_concat"][:va_d_n],
                "val_probs_concat": expit(va_z).astype(np.float32),
            }
        y_te = next(iter(loaded.values()))["test_y"]
        sess = load_session_ids(meta_dir, reg, fold, len(y_te))
        return reg, fold, h, y_te, sess, loaded

    print(f"[{suite_name}] Loading {len(tasks)} mouse-horizon cells with 24 threads...", flush=True)
    with ThreadPoolExecutor(max_workers=24) as ex:
        cell_results = [r for r in ex.map(_load_one_cell, tasks) if r is not None]
    print(f"[{suite_name}] Loaded {len(cell_results)} cells; computing metrics & hierarchical bootstrap...", flush=True)

    for reg, fold, h, y_te, sess, loaded in cell_results:
        row_entry = {"suite": suite_name, "region": reg, "fold": fold, "horizon_idx": h,
                     "n_test": int(len(y_te)), "models": {}, "_raw": {"y": y_te, "sessions": sess, "probs": {}}}
        for mname, d in loaded.items():
            p_raw = d["test_probs_ens"]
            raw_m = binary_all_metrics(y_te, p_raw)
            single_seed_auc = float(np.mean([fast_auc(y_te, sp) for sp in d["test_probs_seeds"]]))
            if len(d["val_y_concat"]) >= 10:
                ca, cb = fit_platt_calibrator(d["val_y_concat"], d["val_probs_concat"])
                p_cal = apply_platt(p_raw, ca, cb)
                cal_m = binary_all_metrics(y_te, p_cal)
            else:
                p_cal = p_raw
                cal_m = raw_m
            row_entry["models"][mname] = {
                "ens5_raw": raw_m,
                "ens5_platt_nested": {k: cal_m[k] for k in ("ece", "mce", "brier", "nll", "acc")},
                "single_seed_mean_auc": single_seed_auc,
            }
            row_entry["_raw"]["probs"][mname] = p_raw
            cal_curves.setdefault((h, mname), {"y": [], "p_raw": [], "p_cal": []})
            cal_curves[(h, mname)]["y"].append(y_te)
            cal_curves[(h, mname)]["p_raw"].append(p_raw)
            cal_curves[(h, mname)]["p_cal"].append(p_cal)

            if "test_sample_probs" in d:
                sp80 = d["test_sample_probs"]
                sd_ev = sp80.std(axis=1)
                err = ((p_raw >= 0.5).astype(np.int64) != y_te).astype(np.int64)
                err_auc = float(fast_auc(err, sd_ev)) if len(np.unique(err)) > 1 else float("nan")
                keep80 = np.argsort(sd_ev)[:max(10, int(0.8 * len(y_te)))]
                sel80_auc = float(fast_auc(y_te[keep80], p_raw[keep80])) if len(np.unique(y_te[keep80])) > 1 else float("nan")
                uncertainty_rows.append({
                    "region": reg, "fold": fold, "horizon_idx": h, "model": mname,
                    "mean_sample_sd": float(sd_ev.mean()),
                    "error_detection_auroc": err_auc,
                    "full_auc": raw_m["auc"],
                    "selective_80pct_auc": sel80_auc,
                })
        per_mouse.append(row_entry)

    # Pairwise hierarchical & exact sign-flip comparisons across horizons
    comparisons = []
    pair_specs = [
        (f"diff_{mm_mod}", f"dir_reg_{mm_mod}"),
        ("diff_eeg", "dir_reg_eeg"),
        (f"diff_{mm_mod}", f"dir_scratch_{mm_mod}"),
        ("diff_eeg", "dir_scratch_eeg"),
        (f"dir_reg_{mm_mod}", f"dir_scratch_{mm_mod}"),
        (f"diff_{mm_mod}", f"eegnet_{mm_mod}"),
        (f"diff_{mm_mod}", "diff_eeg"),
        (f"diff_{mm_mod}", f"dir_orig_{mm_mod}"),
        (f"diff_{mm_mod}", f"direct_matched_{mm_mod}"),
        (f"dual_space_{mm_mod}", f"dir_reg_{mm_mod}"),
        (f"dual_space_{mm_mod}", f"dir_scratch_{mm_mod}"),
    ]
    for scope_name, reg_filter in [("ALL", None)] + [(r, r) for r, _ in cohorts]:
        for ma, mb in pair_specs:
            h_stats = []
            for h in horizons:
                recs = []
                for e in per_mouse:
                    if e["horizon_idx"] != h:
                        continue
                    if reg_filter is not None and e["region"] != reg_filter:
                        continue
                    pr = e["_raw"]["probs"]
                    if ma in pr and mb in pr:
                        recs.append({
                            "fold": e["fold"], "y": e["_raw"]["y"],
                            "sessions": e["_raw"]["sessions"], "p_a": pr[ma], "p_b": pr[mb],
                        })
                if len(recs) >= 2:
                    st = hierarchical_delta_auc_bootstrap(recs)
                    st.update({"scope": scope_name, "model_a": ma, "model_b": mb, "horizon_idx": h})
                    h_stats.append(st)
            if h_stats:
                p_raw_list = [x["p_exact_signflip"] for x in h_stats]
                q_bh = bh_fdr(p_raw_list)
                p_holm = holm_bonferroni(p_raw_list)
                for x, qb, ph in zip(h_stats, q_bh, p_holm):
                    x["q_bh_fdr"] = qb
                    x["p_holm"] = ph
                    comparisons.append(x)

    # Pooled reliability curves at h0
    reliability_h0 = {}
    for (h, mname), d in cal_curves.items():
        if h == 0:
            yy = np.concatenate(d["y"])
            pr = np.concatenate(d["p_raw"])
            pc = np.concatenate(d["p_cal"])
            ece_r, mce_r, bins_r = compute_ece(yy, pr)
            ece_c, mce_c, bins_c = compute_ece(yy, pc)
            reliability_h0[mname] = {
                "raw": {"ece": ece_r, "mce": mce_r, "brier": float(brier_score_loss(yy, pr)), "bins": bins_r},
                "platt_nested": {"ece": ece_c, "mce": mce_c, "brier": float(brier_score_loss(yy, pc)), "bins": bins_c},
            }

    for e in per_mouse:
        e.pop("_raw", None)
    return {
        "suite": suite_name,
        "per_mouse": per_mouse,
        "comparisons": comparisons,
        "reliability_h0": reliability_h0,
        "uncertainty": uncertainty_rows,
    }


def main():
    out_dir = REPO / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_out = {}

    if (REPO / "outputs" / "nested_lomo_thalamic").exists():
        all_out["aa"] = analyze_cohort_suite(
            "aa", REPO / "outputs" / "nested_lomo_thalamic", REPO / "data" / "processed_meta",
            [("RT", RT_MICE), ("VPM", VPM_MICE)], "mm", [0, 1, 2, 3, 4, 5],
        )
    if (REPO / "outputs" / "nested_lomo_filtered").exists():
        all_out["wake"] = analyze_cohort_suite(
            "wake", REPO / "outputs" / "nested_lomo_filtered", REPO / "data" / "processed_wake_meta",
            [("RT", RT_MICE), ("VPM", VPM_MICE)], "mm", [0, 1, 2, 3, 4, 5],
        )
    if (REPO / "outputs" / "nested_lomo_external").exists():
        all_out["gnb1"] = analyze_cohort_suite(
            "gnb1", REPO / "outputs" / "nested_lomo_external", REPO / "data" / "gnb1eeg_meta",
            [("GNB1", GNB1_MICE)], "eegemg", [0, 1, 2, 3, 4, 5],
        )

    # Also compute paper-checkpoint calibration
    paper_art = REPO / "results" / "paper" / "artifacts"
    if paper_art.exists():
        paper_cal = {}
        for npz_p in sorted(paper_art.rglob("*.npz")):
            z = np.load(npz_p)
            if "test_y" in z and "test_probs" in z:
                y, p = z["test_y"], z["test_probs"]
                ece, mce, bins = compute_ece(y, p)
                rel_key = str(npz_p.relative_to(paper_art))
                paper_cal[rel_key] = {
                    "auc": float(roc_auc_score(y, p)),
                    "acc": float(((p >= 0.5).astype(int) == y).mean()),
                    "brier": float(brier_score_loss(y, p)),
                    "ece": ece, "mce": mce, "bins": bins,
                }
        all_out["paper_snapshot_calibration"] = paper_cal

    out_p = out_dir / "stats_and_calibration.json"
    out_p.write_text(json.dumps(all_out, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
