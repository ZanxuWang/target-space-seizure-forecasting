"""Continuous-recording imbalanced / operational seizure forecasting evaluation.

Two-stage design:
  1) --mode score_mouse : For one held-out LOMO test mouse, stream causal 3-s windows [t-3, t)
     at 1-s stride across all continuous recordings of that mouse (strictly anti-aliased within
     [t-3, t) only — zero future leakage) and score with the mouse's held-out 5-seed LOMO
     ensembles (EEGNet-8,2, Direct ResNet18, and Target-Space Conditional Diffusion).
  2) --mode aggregate   : Across all held-out mice, select causal EMA smoothing and alarm
     thresholds strictly on non-test mice of the same cohort (nested LOMO calibration) and
     compute Sensitivity, False Alarms/h (FA/h), Time in Warning (TiW), Improvement over
     Chance (IoC = Sens - TiW), Snyder et al. (2008) Poisson p-values, Effective Warning Time,
     and threshold-free AUC(Sens vs TiW), both full-recording and wake-conditioned.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ["TSSF_ENABLE_GNB1"] = "1"

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from common.config import FS


def _lazy_model_imports():
    import torch
    from common.classifier import EEGClassifier, freeze
    from common.classifier_mm import MMClassifier
    from common.config import CLASSIFIER_IMG_HW, GNB1_MICE, RT_MICE, VPM_MICE
    from common.spectrogram import signals_to_spectrograms, spec_to_classifier_input_torch
    from common.v6_datasets import _photometry_summary_channel
    from common.v6_diffusion import XAttnTargetDiffusion, XAttnUNet2D
    from scripts.prepare_data_aa import (
        MATFILE_REGISTRY, extract_window_resampled_aa, get_events_sec, load_multimodal_data, vigilance_at,
    )
    from scripts.prepare_gnb1eeg import load as load_gnb1_mat
    from scripts.train_classifier_mm import _per_sample_minmax_resize
    from scripts.train_eegnet import EEGNet
    return {
        "torch": torch, "EEGClassifier": EEGClassifier, "freeze": freeze, "MMClassifier": MMClassifier,
        "CLASSIFIER_IMG_HW": CLASSIFIER_IMG_HW, "GNB1_MICE": GNB1_MICE, "RT_MICE": RT_MICE, "VPM_MICE": VPM_MICE,
        "signals_to_spectrograms": signals_to_spectrograms, "spec_to_classifier_input_torch": spec_to_classifier_input_torch,
        "photometry_summary": _photometry_summary_channel, "XAttnTargetDiffusion": XAttnTargetDiffusion,
        "XAttnUNet2D": XAttnUNet2D, "MATFILE_REGISTRY": MATFILE_REGISTRY,
        "extract_window_resampled_aa": extract_window_resampled_aa, "get_events_sec": get_events_sec,
        "load_multimodal_data": load_multimodal_data, "vigilance_at": vigilance_at,
        "load_gnb1_mat": load_gnb1_mat, "per_sample_minmax_resize": _per_sample_minmax_resize, "EEGNet": EEGNet,
    }


def fold_sub(reg: str, fold: str) -> str:
    from common.loo_splits import fold_name
    return fold_name(fold) if reg == "RT" else f"{reg}/{fold_name(fold)}"


def extract_causal_3s_grid_thalamic(data: dict, stride_sec: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dur = float(min(data["eeg"][1][-1], data["emg"][1][-1], data["pht"][1][-1]))
    t_grid = np.arange(3.0, math.floor(dur) + 1e-6, stride_sec, dtype=np.float64)
    N = len(t_grid)
    eeg_w = np.zeros((N, 3 * FS), dtype=np.float32)
    emg_w = np.zeros((N, 3 * FS), dtype=np.float32)
    pht_w = np.zeros((N, 3 * FS), dtype=np.float32)
    states = np.zeros(N, dtype=np.float32)
    valid = np.ones(N, dtype=bool)

    for idx, t in enumerate(t_grid):
        ws, we = t - 3.0, t
        outs = []
        for key in ("eeg", "emg", "pht"):
            sig, tm, _ = data[key]
            i0 = max(0, int(np.searchsorted(tm, ws - 0.05, "left")))
            i1 = min(len(tm), int(np.searchsorted(tm, we + 0.05, "right")))
            arr = extract_window_resampled_aa(sig[i0:i1], tm[i0:i1], ws, we, FS)
            outs.append(arr)
        if any(o is None or len(o) != 3 * FS for o in outs):
            valid[idx] = False
            continue
        eeg_w[idx], emg_w[idx], pht_w[idx] = outs[0], outs[1], outs[2]
        states[idx] = vigilance_at(data, t)
    return t_grid[valid], states[valid], eeg_w[valid], emg_w[valid], pht_w[valid]


def extract_causal_3s_grid_gnb1(data: dict, max_hours: float = 4.0, stride_sec: float = 1.0):
    """Extract contiguous 4-hour continuous block (from recording start or first seizure-rich 4 h segment) per 24-h Gnb1 mouse."""
    t0 = float(max(data["eeg"][1][0], data["emg"][1][0]))
    t_end_max = float(min(data["eeg"][1][-1], data["emg"][1][-1]))
    if len(data["starts"]) > 0 and float(data["starts"][0]) >= t0 + max_hours * 3600.0 - 60.0:
        seg_start = max(t0, float(data["starts"][0]) - 1800.0)
    else:
        seg_start = t0
    seg_end = min(t_end_max, seg_start + max_hours * 3600.0)
    t_grid = np.arange(math.ceil(seg_start + 3.0), math.floor(seg_end) + 1e-6, stride_sec, dtype=np.float64)
    N = len(t_grid)
    eeg_w = np.zeros((N, 3 * FS), dtype=np.float32)
    emg_w = np.zeros((N, 3 * FS), dtype=np.float32)
    states = np.zeros(N, dtype=np.float32)
    valid = np.ones(N, dtype=bool)
    st_arr = data["state"]
    rel_dur = max(1.0, t_end_max - t0)
    for idx, t in enumerate(t_grid):
        ws, we = t - 3.0, t
        outs = []
        for key in ("eeg", "emg"):
            sig, tm = data[key]
            i0 = max(0, int(np.searchsorted(tm, ws - 0.05, "left")))
            i1 = min(len(tm), int(np.searchsorted(tm, we + 0.05, "right")))
            arr = extract_window_resampled_aa(sig[i0:i1], tm[i0:i1], ws, we, FS)
            outs.append(arr)
        if any(o is None or len(o) != 3 * FS for o in outs):
            valid[idx] = False
            continue
        eeg_w[idx], emg_w[idx] = outs[0], outs[1]
        st_idx = int(np.clip(np.floor((t - t0) * len(st_arr) / rel_dur) - 1, 0, len(st_arr) - 1))
        states[idx] = float(st_arr[st_idx])
    sz_mask = (data["starts"] >= seg_start) & (data["starts"] < seg_end)
    starts = data["starts"][sz_mask]
    ends = data["ends"][sz_mask]
    print(f"Extracted {int(valid.sum())}/{N} valid 3s windows, {len(starts)} SWDs in [{seg_start:.1f}, {seg_end:.1f}]s", flush=True)
    return t_grid[valid], states[valid], eeg_w[valid], emg_w[valid], starts, ends


def score_recording_windows(
    eeg_w: np.ndarray, emg_w: np.ndarray, pht_w: np.ndarray | None,
    eegnet_models: list, direct_models: list, diff_models: list,
    dev, diff_steps: int = 15, diff_samples: int = 4, diff_cfg: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = _lazy_model_imports()
    torch = m["torch"]
    with torch.no_grad():
        N = len(eeg_w)
        has_pht = pht_w is not None

        # 1) EEGNet-8,2 ensemble
        ch_raw = [eeg_w, emg_w] + ([pht_w] if has_pht else [])
        x_raw = np.stack(ch_raw, axis=1).astype(np.float32)
        x_raw = (x_raw - x_raw.mean(2, keepdims=True)) / (x_raw.std(2, keepdims=True) + 1e-6)
        p_eegnet = np.zeros(N, dtype=np.float32)
        for mod in eegnet_models:
            ps = []
            for i in range(0, N, 512):
                xb = torch.from_numpy(x_raw[i:i + 512]).to(dev)
                ps.append(torch.softmax(mod(xb), dim=1)[:, 1].cpu().numpy())
            p_eegnet += np.concatenate(ps) / len(eegnet_models)

        # 2) Direct ResNet18 MM ensemble
        eeg_specs = m["signals_to_spectrograms"](eeg_w)
        emg_specs = m["signals_to_spectrograms"](emg_w)
        F_d, T_d = eeg_specs.shape[1], eeg_specs.shape[2]
        ch_img = [m["per_sample_minmax_resize"](eeg_specs, m["CLASSIFIER_IMG_HW"]),
                  m["per_sample_minmax_resize"](emg_specs, m["CLASSIFIER_IMG_HW"])]
        if has_pht:
            pht_ch = m["photometry_summary"](pht_w, F_d, T_d)
            ch_img.append(m["per_sample_minmax_resize"](pht_ch, m["CLASSIFIER_IMG_HW"]))
        else:
            pht_ch = None
        x_img = np.stack(ch_img, axis=1).astype(np.float32)
        p_direct = np.zeros(N, dtype=np.float32)
        for mod in direct_models:
            ps = []
            for i in range(0, N, 256):
                xb = torch.from_numpy(x_img[i:i + 256]).to(dev)
                ps.append(torch.softmax(mod(xb), dim=1)[:, 1].cpu().numpy())
            p_direct += np.concatenate(ps) / len(direct_models)

        # 3) Target-Space Conditional Diffusion ensemble (batched S samples x B windows)
        p_diff = np.zeros(N, dtype=np.float32)
        for diff, clf, g_mean, g_std, emg_mean, emg_std in diff_models:
            c_eeg = (eeg_specs - g_mean) / (g_std + 1e-8)
            c_emg = (emg_specs - emg_mean) / (emg_std + 1e-8)
            cond_chs = [c_eeg, c_emg] + ([pht_ch] if has_pht else [])
            past_all = np.stack(cond_chs, axis=1).astype(np.float32)

            seed_ps = []
            B_chunk = 96
            gen_rng = torch.Generator(device=dev)
            gen_rng.manual_seed(31415)
            for i in range(0, N, B_chunk):
                pb = torch.from_numpy(past_all[i:i + B_chunk]).to(dev)
                b_cur = pb.shape[0]
                pb_rep = pb.repeat_interleave(diff_samples, dim=0)
                gen = diff.sample_target_ddim(
                    pb_rep, (F_d, T_d), steps=diff_steps, guidance_scale=diff_cfg,
                    progress=False, ddim_eta=0.2, generator=gen_rng,
                )
                gen_lm = gen * g_std + g_mean
                logits = clf(m["spec_to_classifier_input_torch"](gen_lm))
                probs_rep = torch.softmax(logits, dim=1)[:, 1].view(b_cur, diff_samples).mean(dim=1)
                seed_ps.append(probs_rep.cpu().numpy())
            p_diff += np.concatenate(seed_ps) / len(diff_models)

        return p_eegnet, p_direct, p_diff


def score_mouse_cmd(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_thalamic = a.dataset == "thalamic"
    data_rel = "data/processed_aa" if is_thalamic else "data/gnb1eeg_aa"
    os.environ["TSSF_DATA_ROOT"] = str(REPO / data_rel)
    import common.config as cfg_mod
    import common.datasets as ds_mod
    import common.v6_datasets as v6ds_mod
    cfg_mod.DATA_ROOT = ds_mod.DATA_ROOT = v6ds_mod.DATA_ROOT = str(REPO / data_rel)

    lomo_root = Path(a.lomo_root)
    mice = RT_MICE if a.region == "RT" else (VPM_MICE if a.region == "VPM" else GNB1_MICE)
    mm_tag = "mm" if is_thalamic else "eegemg"
    mm_dir = "eeg_emg_photo" if is_thalamic else "eeg_emg"
    n_ch = 3 if is_thalamic else 2

    # Load all 5 seeds of h0 models for this held-out test mouse
    eegnet_models, direct_models, diff_models = [], [], []
    for s in range(5):
        en_ck = torch.load(
            lomo_root / "eegnet" / a.region / f"fold_{a.fold}" / mm_dir / "horizon_0" / f"seed_{s}" / "best.pth",
            map_location=dev, weights_only=False,
        )
        en = EEGNet(n_ch=n_ch).to(dev).eval()
        en.load_state_dict(en_ck["model_state_dict"])
        eegnet_models.append(en)

        dr_ck = torch.load(
            lomo_root / "classifiers_mm" / a.region / f"fold_{a.fold}" / mm_dir / "horizon_0" / f"seed_{s}" / "best.pth",
            map_location=dev, weights_only=False,
        )
        dr = MMClassifier(n_classes=2, pretrained=False, in_channels=n_ch).to(dev).eval()
        dr.load_state_dict(dr_ck["model_state_dict"])
        direct_models.append(dr)

        df_dir = lomo_root / "diffusion" / fold_sub(a.region, a.fold) / "horizon_0" / f"v6p_{mm_tag}__s{s}"
        df_ck = torch.load(df_dir / "best_model.pth", map_location=dev, weights_only=False)
        df_cfg = json.loads((df_dir / "config.json").read_text())
        unet = XAttnUNet2D(**df_ck["model_params"])
        diff = XAttnTargetDiffusion(unet, num_timesteps=1000, device=dev, pred_mode=df_ck.get("pred_mode", "v"))
        diff.ema_model.load_state_dict(df_ck["ema_model_state_dict"])

        tg_ck = torch.load(
            lomo_root / "classifiers" / fold_sub(a.region, a.fold) / "target" / f"seed_{s}" / "best.pth",
            map_location=dev, weights_only=False,
        )
        clf = EEGClassifier(n_classes=2, pretrained=False).to(dev)
        clf.load_state_dict(tg_ck["model_state_dict"])
        clf = freeze(clf)
        diff_models.append((
            diff, clf, float(df_cfg["spec_mean"]), float(df_cfg["spec_std"]),
            float(df_cfg["emg_mean_train"]), float(df_cfg["emg_std_train"]),
        ))

    sessions_out = []
    if is_thalamic:
        raw_root = REPO / "data_raw" / "multimodal_mat"
        for f_idx, rel_p in enumerate(MATFILE_REGISTRY[(a.region, a.fold)]):
            d = load_multimodal_data(str(raw_root / rel_p))
            starts, ends = get_events_sec(d["events"])
            t_g, st_g, eeg_w, emg_w, pht_w = extract_causal_3s_grid_thalamic(d)
            pe, pd_r, pf = score_recording_windows(eeg_w, emg_w, pht_w, eegnet_models, direct_models, diff_models, dev)
            sessions_out.append({
                "session_idx": f_idx, "file": rel_p, "t": t_g, "state": st_g,
                "p_eegnet": pe, "p_direct": pd_r, "p_diff": pf,
                "sz_starts": starts, "sz_ends": ends,
            })
            print(f"Scored {a.region}/{a.fold} file {f_idx}: {len(t_g)}s, {len(starts)} SWDs", flush=True)
    else:
        d = load_gnb1_mat(a.fold)
        t_g, st_g, eeg_w, emg_w, starts, ends = extract_causal_3s_grid_gnb1(d, max_hours=4.0)
        pe, pd_r, pf = score_recording_windows(eeg_w, emg_w, None, eegnet_models, direct_models, diff_models, dev)
        sessions_out.append({
            "session_idx": 0, "file": d["file"], "t": t_g, "state": st_g,
            "p_eegnet": pe, "p_direct": pd_r, "p_diff": pf,
            "sz_starts": starts, "sz_ends": ends,
        })
        print(f"Scored GNB1/{a.fold}: {len(t_g)}s, {len(starts)} SWDs", flush=True)

    out_p = Path(a.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, dataset=a.dataset, region=a.region, fold=a.fold, sessions=np.array(sessions_out, dtype=object))
    print(f"Saved -> {out_p}")


def causal_ema(p: np.ndarray, alpha: float) -> np.ndarray:
    if alpha >= 0.999 or len(p) == 0:
        return p.astype(np.float64, copy=True)
    from scipy.signal import lfilter
    p64 = p.astype(np.float64, copy=False)
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], p64, zi=np.array([p64[0] * (1.0 - alpha)]))
    return y


def snyder_poisson_pvalue(k_hits: int, n_seizures: int, tiw: float) -> float:
    """Exact binomial/Poisson chance p-value for detecting >= k_hits of n_seizures at warning fraction tiw (Snyder et al., 2008)."""
    if n_seizures <= 0:
        return 1.0
    p0 = float(np.clip(tiw, 1e-6, 1.0 - 1e-6))
    from scipy.stats import binom
    return float(binom.sf(k_hits - 1, n_seizures, p0))


def _prepare_session_cache(sess: dict, T_w: float = 18.0, lead_sep_sec: float = 15.0) -> dict:
    if "_cache" in sess:
        return sess["_cache"]
    t = np.asarray(sess["t"], dtype=np.float64)
    st = np.asarray(sess["state"], dtype=np.float64)
    starts = np.asarray(sess["sz_starts"], dtype=np.float64)
    ends = np.asarray(sess["sz_ends"], dtype=np.float64)
    if len(t) == 0:
        c = {"empty": True}
        sess["_cache"] = c
        return c
    if len(starts) > 0:
        ictal_mask = np.any((t[:, None] >= starts[None, :]) & (t[:, None] <= ends[None, :] + 5.0), axis=1)
        dt_sz = starts[None, :] - t[:, None]
        y_step = np.any((dt_sz > 0.0) & (dt_sz <= T_w), axis=1).astype(np.int64)
    else:
        ictal_mask = np.zeros(len(t), dtype=bool)
        y_step = np.zeros(len(t), dtype=np.int64)

    lead_all, lead_wake = [], []
    last_end = -1e9
    for s0, e0 in zip(starts, ends):
        if s0 >= t[0] + 2.0 and (s0 - last_end) >= lead_sep_sec:
            lead_all.append(float(s0))
            idx_pre = int(np.clip(np.searchsorted(t, s0, "left") - 1, 0, len(t) - 1))
            if st[idx_pre] == 0.0:
                lead_wake.append(float(s0))
        last_end = max(last_end, e0)

    c = {
        "empty": False, "t": t, "starts": starts,
        "mon_all": ~ictal_mask, "mon_wake": (~ictal_mask) & (st == 0.0),
        "lead_all": lead_all, "lead_wake": lead_wake, "y_step": y_step,
        "ema": {},
    }
    sess["_cache"] = c
    return c


def evaluate_alarm_policy(
    sessions: list[dict], score_key: str, alpha: float, thr: float,
    T_w: float = 18.0, lead_sep_sec: float = 15.0, wake_only: bool = False,
    compute_step_metrics: bool = True,
) -> dict:
    """Causal alarm evaluation across sessions of one animal (cached fast episode simulation)."""
    tot_mon_sec = 0.0
    tot_warn_sec = 0.0
    tot_eps = 0
    false_alarms = 0
    n_lead_sz = 0
    n_detected = 0
    warn_times = []
    all_y_step, all_r_step = [], []

    for sess in sessions:
        c = _prepare_session_cache(sess, T_w=T_w, lead_sep_sec=lead_sep_sec)
        if c["empty"]:
            continue
        t = c["t"]
        starts = c["starts"]
        ekey = (score_key, float(alpha))
        if ekey not in c["ema"]:
            c["ema"][ekey] = causal_ema(np.asarray(sess[score_key], dtype=np.float64), alpha)
        r = c["ema"][ekey]
        mon_mask = c["mon_wake"] if wake_only else c["mon_all"]
        lead_onsets = c["lead_wake"] if wake_only else c["lead_all"]

        if compute_step_metrics and mon_mask.any():
            all_y_step.append(c["y_step"][mon_mask])
            all_r_step.append(r[mon_mask])

        trig = mon_mask & (r >= thr)
        last_trig_t = np.maximum.accumulate(np.where(trig, t, -1e9))
        in_warn = (last_trig_t > -1e8) & ((t - last_trig_t) <= T_w)
        warn_active = in_warn & mon_mask

        padded = np.concatenate([[False], in_warn, [False]])
        ep_s_idx = np.where(padded[1:] & (~padded[:-1]))[0]
        ep_e_idx = np.where((~padded[1:]) & padded[:-1])[0] - 1
        episodes = [(float(t[i0]), float(min(last_trig_t[i1] + T_w, t[-1]))) for i0, i1 in zip(ep_s_idx, ep_e_idx)]

        tot_mon_sec += float(mon_mask.sum())
        tot_warn_sec += float(warn_active.sum())
        tot_eps += len(episodes)

        for s0 in lead_onsets:
            n_lead_sz += 1
            hit_wt = None
            for es, ee in episodes:
                if es <= s0 - 1.0 and ee >= s0:
                    hit_wt = min(s0 - es, T_w)
                    break
            if hit_wt is not None:
                n_detected += 1
                warn_times.append(float(hit_wt))

        for es, ee in episodes:
            if not np.any((starts >= es) & (starts <= ee)):
                false_alarms += 1

    tot_raw_sec = float(sum(len(s["t"]) for s in sessions))
    tot_all_sz = int(sum(len(s["sz_starts"]) for s in sessions))
    tiw = tot_warn_sec / max(1.0, tot_mon_sec)
    sens = n_detected / max(1, n_lead_sz) if n_lead_sz > 0 else float("nan")
    mon_hours = tot_mon_sec / 3600.0
    fah = false_alarms / max(1e-6, mon_hours)
    lead_rate = n_lead_sz / max(1e-6, mon_hours)
    fa_per_lead = false_alarms / max(1, n_lead_sz) if n_lead_sz > 0 else float("nan")
    ep_prec = (tot_eps - false_alarms) / max(1, tot_eps) if tot_eps > 0 else float("nan")
    ioc = (sens - tiw) if np.isfinite(sens) else float("nan")
    pval = snyder_poisson_pvalue(n_detected, n_lead_sz, tiw) if n_lead_sz > 0 else 1.0

    if all_y_step and len(np.unique(np.concatenate(all_y_step))) > 1:
        yy, rr = np.concatenate(all_y_step), np.concatenate(all_r_step)
        cont_auroc = float(roc_auc_score(yy, rr))
        cont_auprc = float(average_precision_score(yy, rr))
        base_prev = float(yy.mean())
    else:
        cont_auroc = cont_auprc = base_prev = float("nan")

    return {
        "raw_stream_hours": tot_raw_sec / 3600.0,
        "total_seizures": tot_all_sz,
        "n_lead_seizures": n_lead_sz,
        "n_detected": n_detected,
        "monitoring_hours": mon_hours,
        "lead_swd_per_hour": lead_rate,
        "sensitivity": sens,
        "tiw": tiw,
        "ioc": ioc,
        "fa_per_hour": fah,
        "fa_per_lead_swd": fa_per_lead,
        "episode_precision": ep_prec,
        "mean_warning_sec": float(np.mean(warn_times)) if warn_times else float("nan"),
        "snyder_p": pval,
        "step_auroc": cont_auroc,
        "step_auprc": cont_auprc,
        "step_prevalence": base_prev,
    }


def auc_sens_vs_tiw(sessions: list[dict], score_key: str, alpha: float, T_w: float, wake_only: bool) -> tuple[float, dict]:
    """Sweep thresholds to compute threshold-free AUC(Sensitivity vs TiW), Sens at TiW=10/20/30%, and 21-point curve."""
    all_r = np.concatenate([causal_ema(np.asarray(s[score_key], float), alpha) for s in sessions if len(s["t"]) > 0])
    qs = np.unique(np.quantile(all_r, np.linspace(0.0, 1.0, 51)))
    pts = [(0.0, 0.0), (1.0, 1.0)]
    for thr in qs:
        m = evaluate_alarm_policy(sessions, score_key, alpha, float(thr), T_w=T_w, wake_only=wake_only, compute_step_metrics=False)
        if np.isfinite(m["sensitivity"]):
            pts.append((m["tiw"], m["sensitivity"]))
    pts.sort(key=lambda x: (x[0], x[1]))
    xs = np.array([x[0] for x in pts])
    ys = np.array([x[1] for x in pts])
    auc_tiw = float(np.trapz(ys, xs))
    at_fixed = {}
    for target_tiw in (0.10, 0.20, 0.30):
        at_fixed[f"sens_at_tiw_{int(target_tiw*100)}"] = float(np.interp(target_tiw, xs, ys))
    grid_x = np.linspace(0.0, 1.0, 21)
    at_fixed["curve_tiw_21"] = [round(float(v), 4) for v in grid_x]
    at_fixed["curve_sens_21"] = [round(float(v), 4) for v in np.interp(grid_x, xs, ys)]
    return auc_tiw, at_fixed


def _attach_dual_key(other_sessions: list[dict], test_sessions: list[dict], dual_key: str) -> None:
    """Compute equal-weight Dual-Space continuous scores standardized strictly on non-test sessions."""
    p_d_tr = np.concatenate([np.asarray(s["p_diff"], float) for s in other_sessions])
    p_r_tr = np.concatenate([np.asarray(s["p_direct"], float) for s in other_sessions])
    mu_d, sd_d = float(p_d_tr.mean()), float(p_d_tr.std() + 1e-6)
    mu_r, sd_r = float(p_r_tr.mean()), float(p_r_tr.std() + 1e-6)
    for s in other_sessions + test_sessions:
        if dual_key not in s:
            zd = (np.asarray(s["p_diff"], float) - mu_d) / sd_d
            zr = (np.asarray(s["p_direct"], float) - mu_r) / sd_r
            s[dual_key] = 1.0 / (1.0 + np.exp(-0.5 * (zd + zr)))


def aggregate_cmd(a):
    in_dir = Path(a.scores_dir)
    npzs = sorted(in_dir.glob("*.npz"))
    by_cohort = {}
    for p in npzs:
        z = np.load(p, allow_pickle=True)
        key = (str(z["dataset"]), str(z["region"]))
        by_cohort.setdefault(key, {})[str(z["fold"])] = [dict(s) for s in z["sessions"]]

    out_summary = {}
    alpha_grid = (0.05, 0.08, 0.15, 0.25, 0.40, 1.0)
    for (dset, reg), mouse_map in by_cohort.items():
        mice = sorted(mouse_map.keys())
        for m in mice:
            for s in mouse_map[m]:
                _prepare_session_cache(s, T_w=18.0, lead_sep_sec=15.0)
        for wake_flag, w_name in [(False, "all_states"), (True, "wake_only")]:
            rows = []
            for test_m in mice:
                other_mice = [m for m in mice if m != test_m]
                other_sessions = [s for m in other_mice for s in mouse_map[m]]
                test_sessions = mouse_map[test_m]
                dual_k = f"_p_dual_{test_m}"
                _attach_dual_key(other_sessions, test_sessions, dual_k)
                entry = {"dataset": dset, "region": reg, "fold": test_m, "condition": w_name, "models": {}}

                for out_k, mkey in [("p_eegnet", "p_eegnet"), ("p_direct", "p_direct"), ("p_diff", "p_diff"), ("p_dual", dual_k)]:
                    best_ioc, best_alpha, best_thr = -1e9, 0.15, 0.5
                    for alpha in alpha_grid:
                        r_pool = np.concatenate([
                            s["_cache"]["ema"].setdefault((mkey, float(alpha)), causal_ema(np.asarray(s[mkey], float), alpha))
                            for s in other_sessions if not s["_cache"]["empty"]
                        ])
                        for q in np.linspace(0.55, 0.96, 18):
                            thr = float(np.quantile(r_pool, q))
                            mv = evaluate_alarm_policy(other_sessions, mkey, alpha, thr, T_w=18.0, wake_only=wake_flag, compute_step_metrics=False)
                            if np.isfinite(mv["ioc"]) and mv["tiw"] <= 0.35 and mv["ioc"] > best_ioc:
                                best_ioc, best_alpha, best_thr = mv["ioc"], alpha, thr

                    mt = evaluate_alarm_policy(test_sessions, mkey, best_alpha, best_thr, T_w=18.0, wake_only=wake_flag)
                    auc_tiw, fixed_tiw = auc_sens_vs_tiw(test_sessions, mkey, best_alpha, T_w=18.0, wake_only=wake_flag)
                    mt.update({"val_alpha": best_alpha, "val_thr": best_thr, "auc_sens_tiw": auc_tiw, **fixed_tiw})
                    entry["models"][out_k] = mt
                rows.append(entry)
            out_summary[f"{dset}_{reg}_{w_name}"] = rows

    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_summary, indent=2))
    print(f"Saved continuous evaluation summary -> {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["score_mouse", "aggregate"])
    ap.add_argument("--dataset", default="thalamic", choices=["thalamic", "gnb1"])
    ap.add_argument("--region", default="RT")
    ap.add_argument("--fold", default="M238")
    ap.add_argument("--lomo_root", default=str(REPO / "outputs" / "nested_lomo_thalamic"))
    ap.add_argument("--out_npz", default="")
    ap.add_argument("--scores_dir", default=str(REPO / "outputs" / "continuous_scores"))
    ap.add_argument("--out_json", default=str(REPO / "results" / "benchmark" / "continuous_eval.json"))
    a = ap.parse_args()
    if a.mode == "score_mouse":
        score_mouse_cmd(a)
    else:
        aggregate_cmd(a)


if __name__ == "__main__":
    main()
