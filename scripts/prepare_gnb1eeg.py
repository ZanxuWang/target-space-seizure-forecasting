"""prepare_gnb1eeg.py — External chronic EEG/EMG (Gnb1K78R/+) event extraction with causal anti-aliasing.

Ten Gnb1K78R/+ mice, one 24 h continuous recording each (data_raw/Gnb1EEG/<mouse>/*.mat; read-only): EEG band-passed
0.5–50 Hz at ~254.3 Hz, raw EMG 3–300 Hz at ~1,015 Hz, no photometry, expert SWD annotations (szEvents = [index,
start s, end s, duration s]), and binary wakefulness/NREM vigilance scoring (`state_Sleep`: 0 wake, 1 NREM; 0.2 s bins).

Event extraction rules:
- ictal: paper rule — 21 s window [onset − 18, onset + 3] s free of other SWDs, inside the recording; greedy 15 s
  separation; then a random subset of at most 100 windows per mouse (numpy default_rng(42), per mouse).
- forecast-time vigilance state = the last `state_Sleep` bin ending at or before the end of the h0 conditioning window
  (ictal: the onset; non-ictal: window start + 18 s).
- non-ictal (matched, primary): paper rule (random 21 s windows; no SWD onset within 60 s of the window; no SWD
  overlap; 15 s separation between accepted windows), accepted until each vigilance state's quota equals the number of
  selected ictal windows in that state (wake/NREM distribution matched per mouse).
- non-ictal (unmatched, sensitivity): same rule with a single quota = number of ictal windows (paper behaviour).
Resampling: prepare_data_aa.extract_window_resampled_aa (per-3-s-subwindow zero-phase FIR, 100 Hz cut-off, exact
256 Hz sampling) for EEG and EMG; the signal is pre-sliced around the window (identical samples, faster).
Outputs: <out>/GNB1/<mouse>/{eeg,emg,labels}.csv (rows shuffled with the mouse's rng, as in the paper) and
<out_meta>/GNB1/<mouse>/events.csv (label, onset, window, forecast-time state, TSLS) for matched and unmatched sets.
Usage (CPU array, one mouse per task, ~16 GB): python -m scripts.prepare_gnb1eeg --mouse M157 \
    --out data/gnb1eeg_aa --out_unmatched data/gnb1eeg_aa_unmatched --out_meta data/gnb1eeg_meta
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import scipy.io as sio

from scripts.prepare_data_aa import PrepConfig, extract_window_resampled, extract_window_resampled_aa

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(os.path.dirname(REPO), "data_raw", "Gnb1EEG")
MICE = ["M157", "M158", "M159", "M160", "M170", "M171", "M172", "M173", "M708", "M709"]
REGION = "GNB1"
CAP = 100


def time_signal(arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] == 2:
        return a[0], a[1]
    if a.ndim == 2 and a.shape[1] == 2:
        return a[:, 0], a[:, 1]
    raise ValueError(f"unexpected time/signal layout {a.shape}")


def load(mouse):
    files = sorted(f for f in os.listdir(os.path.join(RAW, mouse)) if f.endswith(".mat"))
    assert len(files) == 1, files
    path = os.path.join(RAW, mouse, files[0])
    m = sio.loadmat(path, variable_names=["specDat", "emgAmpDat", "szEvents", "state_Sleep"], squeeze_me=True,
                    struct_as_record=False)
    et, ex = time_signal(m["specDat"].fEEG)
    mt, mx = time_signal(m["emgAmpDat"].fEMG)
    sz = np.asarray(m["szEvents"], float).reshape(-1, 4)
    o = np.argsort(sz[:, 1])
    st = np.asarray(m["state_Sleep"], float).ravel()
    return dict(file=files[0], eeg=(ex, et), emg=(mx, mt), starts=sz[o, 1], ends=sz[o, 2], state=st,
                dur=float(min(et[-1], mt[-1])))


def segment(sig, t, a, b, pad=1.0):
    i0, i1 = np.searchsorted(t, a - pad, "left"), np.searchsorted(t, b + pad, "left")
    return sig[i0:i1], t[i0:i1]


def resample(data, ws, we, sr):
    out = []
    for key in ("eeg", "emg"):
        x, t = segment(*data[key], ws, we)
        lin = extract_window_resampled(x, t, ws, we, sr)  # validity check identical to the paper pipeline
        aa = extract_window_resampled_aa(x, t, ws, we, sr) if lin is not None else None
        out.append(aa)
    return out


def vigilance_at(data, t):
    st = data["state"]
    fs = len(st) / data["dur"]
    return float(st[int(np.clip(np.floor(t * fs) - 1, 0, len(st) - 1))])


def tsls_at(data, t):
    prev = data["ends"][data["ends"] < t]
    return float(t - prev.max()) if len(prev) else np.nan


def ictal_windows(data, cfg):
    starts, ends, dur = data["starts"], data["ends"], data["dur"]
    cands = []
    for i, onset in enumerate(starts):
        ws, we = onset - cfg.pre_window_sec, onset + cfg.post_window_sec
        if ws < 0 or we > dur:
            continue
        ov = (starts < we) & (ends > ws)
        ov[i] = False
        if np.any(ov):
            continue
        cands.append((float(onset), ws, we, float(ends[i])))
    kept, last_end = [], -np.inf
    for c in sorted(cands):
        if c[1] >= last_end + cfg.ictal_min_separation_sec:
            kept.append(c)
            last_end = c[2]
    return kept


def nonictal_windows(data, quotas, cfg, rng, W):
    """quotas: dict state -> n (matched) or {None: n} (unmatched)."""
    starts, ends, dur = data["starts"], data["ends"], data["dur"]
    need = dict(quotas)
    out, accepted = [], []
    for _ in range(max(200_000, 4_000 * sum(quotas.values()))):
        if sum(need.values()) <= 0:
            break
        ws = float(rng.random() * (dur - cfg.win_sec))
        we = ws + cfg.win_sec
        if any(not (ws >= b + cfg.nonictal_min_separation_sec or a >= we + cfg.nonictal_min_separation_sec)
               for a, b in accepted):
            continue
        if np.any((starts >= ws - cfg.nonictal_onset_buffer_sec) & (starts <= we + cfg.nonictal_onset_buffer_sec)):
            continue
        if np.any((starts < we) & (ends > ws)):
            continue
        t_fc = ws + cfg.pre_window_sec
        s = vigilance_at(data, t_fc)
        key = s if None not in need else None
        if need.get(key, 0) <= 0:
            continue
        sig = resample(data, ws, we, cfg.target_sr)
        if any(x is None or len(x) != W for x in sig):
            continue
        out.append((sig, dict(label=0, onset_sec=np.nan, swd_end_sec=np.nan, window_start_sec=ws, window_end_sec=we,
                              state_fc=s, tsls_fc=tsls_at(data, t_fc))))
        accepted.append((ws, we))
        need[key] -= 1
    return out, need


def write(root, meta_root, mouse, items, rng, tag):
    labels = np.array([it[1]["label"] for it in items], np.int64)
    idx = rng.permutation(len(items))
    items, labels = [items[i] for i in idx], labels[idx]
    d = os.path.join(root, REGION, mouse)
    os.makedirs(d, exist_ok=True)
    for j, name in enumerate(("eeg.csv", "emg.csv")):
        pd.DataFrame(np.stack([it[0][j] for it in items])).to_csv(os.path.join(d, name), index=False, header=False)
    pd.DataFrame(labels).to_csv(os.path.join(d, "labels.csv"), index=False, header=False)
    md = os.path.join(meta_root, tag, REGION, mouse)
    os.makedirs(md, exist_ok=True)
    rows = [dict(row=r, mouse_id=mouse, **it[1]) for r, it in enumerate(items)]
    pd.DataFrame(rows).to_csv(os.path.join(md, "events.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouse", default=None)
    ap.add_argument("--task_id", type=int, default=None)
    ap.add_argument("--out", default="data/gnb1eeg_aa")
    ap.add_argument("--out_unmatched", default="data/gnb1eeg_aa_unmatched")
    ap.add_argument("--out_meta", default="data/gnb1eeg_meta")
    a = ap.parse_args()
    mouse = a.mouse or MICE[a.task_id]
    cfg = PrepConfig(seed=42)
    W = cfg.samples_per_window
    data = load(mouse)
    rng = np.random.default_rng(cfg.seed)
    kept = ictal_windows(data, cfg)
    n_all = len(kept)
    if len(kept) > CAP:
        kept = [kept[i] for i in sorted(rng.choice(len(kept), CAP, replace=False))]
    ictal = []
    for onset, ws, we, end in kept:
        sig = resample(data, ws, we, cfg.target_sr)
        if any(x is None or len(x) != W for x in sig):
            continue
        ictal.append((sig, dict(label=1, onset_sec=onset, swd_end_sec=end, window_start_sec=ws, window_end_sec=we,
                                state_fc=vigilance_at(data, onset), tsls_fc=tsls_at(data, onset))))
    states = pd.Series([it[1]["state_fc"] for it in ictal]).value_counts().to_dict()
    matched, short_m = nonictal_windows(data, {float(k): int(v) for k, v in states.items()}, cfg, rng, W)
    unmatched, short_u = nonictal_windows(data, {None: len(ictal)}, cfg, np.random.default_rng(cfg.seed + 1), W)
    write(a.out, a.out_meta, mouse, ictal + matched, np.random.default_rng(cfg.seed + 2), "matched")
    write(a.out_unmatched, a.out_meta, mouse, ictal + unmatched, np.random.default_rng(cfg.seed + 3), "unmatched")
    rep = dict(mouse=mouse, file=data["file"], n_ictal_eligible=n_all, n_ictal=len(ictal),
               ictal_states={str(k): int(v) for k, v in states.items()}, n_nonictal_matched=len(matched),
               matched_shortfall={str(k): int(v) for k, v in short_m.items()}, n_nonictal_unmatched=len(unmatched),
               unmatched_states={str(k): int(v) for k, v in pd.Series([m[1]["state_fc"] for m in unmatched])
                                 .value_counts().to_dict().items()},
               recording_hours=data["dur"] / 3600, n_swd=int(len(data["starts"])))
    os.makedirs(os.path.join(a.out_meta, "reports"), exist_ok=True)
    json.dump(rep, open(os.path.join(a.out_meta, "reports", f"{mouse}.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
