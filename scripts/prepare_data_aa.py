"""prepare_data_aa.py — Causal per-subwindow anti-aliased event extraction for multimodal recordings.

Extracts 21 s balanced event windows (18 s pre-onset + 3 s onset-adjacent target) from raw
multimodal .mat recordings and optionally writes both resampling variants in one pass:

  --out_linear  : linear interpolation baseline without anti-aliasing filter;
  --out_aa      : causal per-3-s-subwindow anti-aliased resampling: each 3 s subwindow
                  ([-18,-15), ..., [0,3) s) is low-pass filtered (zero-phase FIR, Kaiser,
                  cutoff 100 Hz < 128 Hz output Nyquist) using ONLY that subwindow's source
                  samples (odd-reflection edge padding), then resampled to 256 Hz. No
                  subwindow uses samples from outside itself (zero cross-boundary leakage).
  --out_meta    : per-event metadata in final (shuffled) row order: label, source file
                  (= recording session), onset/end of the indexed SWD, window start/end.

Usage:
  python -m scripts.prepare_data_aa --raw_root data_raw/multimodal_mat \
      --out_linear data/processed_linear_check --out_aa data/processed_aa --out_meta data/processed_meta
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import scipy.io
from scipy.interpolate import interp1d
from scipy.signal import filtfilt, firwin

# Registry: identical order to reference/prepare_data.py (the order drives the shared RNG).
MATFILE_REGISTRY = {
    ("RT", "M229"): [
        "RT/M229_het_PV_RT/EEGCamFP-190716-134143/eeg3_m0-120.mat",
        "RT/M229_het_PV_RT/EEGCamFP-190717-093811/eeg3_m0-119swd.mat",
        "RT/M229_het_PV_RT/EEGCamFP-190717-121140/eeg3_m0-119swd.mat",
    ],
    ("RT", "M233"): [
        "RT/M233_het_PV_RT/EEGCamFP-190716-154729/eeg3_m0-120swd.mat",
        "RT/M233_het_PV_RT/EEGCamFP-190719-095610/eeg3_m0-240swd.mat",
    ],
    ("RT", "M234"): [
        "RT/M234_het_PV_RT/EEGCamFP-190717-142155/eeg1_m0-120.mat",
    ],
    ("RT", "M237"): [
        "RT/M237_het_PV_RT/EEGCamFP-190722-095945/eeg2_m0-180.mat",
        "RT/M237_het_PV_RT/EEGCamFP-190725-093138/eeg2_m0-60.mat",
    ],
    ("RT", "M238"): [
        "RT/M238_het_PV_RT/EEGCamFP-190722-133936/eeg1_m0-180bin0.5step0.2.mat",
        "RT/M238_het_PV_RT/EEGCamFP-190731-234746/eeg1_m0-180.mat",
    ],
    ("VPM", "M710"): [
        "VPM/M710_het_CaMKII/EEGCamFP20210322-210323-185103/eeg3_m0-60.mat",
        "VPM/M710_het_CaMKII/EEGCamFP20210322-210323-205108/eeg3_m0-59.mat",
        "VPM/M710_het_CaMKII/EEGCamFP20210322-210324-005115/eeg3_m0-59.mat",
        "VPM/M710_het_CaMKII/EEGCamFP20210322-210324-025115/eeg3_m0-59.mat",
        "VPM/M710_het_CaMKII/EEGCamFP20210322-210324-045108/eeg3_m0-59.mat",
    ],
    ("VPM", "M711"): [
        "VPM/M711_het_CaMKII/EEGCamFP20210322-210323-100654/eeg3_m0-60_phot3dots.mat",
        "VPM/M711_het_CaMKII/EEGCamFP20210322-210323-113757/eeg3_m0-60.mat",
        "VPM/M711_het_CaMKII/EEGCamFP20210322-210323-130857/eeg3_m0-60.mat",
        "VPM/M711_het_CaMKII/EEGCamFP20210322-210323-161057/eeg3_m0-60.mat",
    ],
    ("VPM", "M1079"): [
        "VPM/M1079CaMKII/EEG_FP_Sasa-220314-084728/eeg3_m0-60.mat",
        "VPM/M1079CaMKII/EEG_FP_Sasa-220314-101740/eeg3_m0-59.mat",
        "VPM/M1079CaMKII/EEG_FP_Sasa-220314-114735/eeg3_m0-59.mat",
        "VPM/M1079CaMKII/EEG_FP_Sasa-220314-190244/eeg3_m0-59.5.mat",
    ],
    ("VPM", "M1080"): [
        "VPM/M1080CaMKII/EEG_FP_Sasa-220315-122317/eeg3_m0-60.mat",
        "VPM/M1080CaMKII/EEG_FP_Sasa-220315-142326/eeg3_m0-59.5.mat",
        "VPM/M1080CaMKII/EEG_FP_Sasa-220315-162328/eeg3_m0-59.5.mat",
        "VPM/M1080CaMKII/EEG_FP_Sasa-220316-062328/eeg3_m0-59.5.mat",
        "VPM/M1080CaMKII/EEG_FP_Sasa-220316-082323/eeg3_m0-59.5.mat",
    ],
}

SUBWIN_SEC = 3.0
AA_CUTOFF_HZ = 100.0
AA_NUMTAPS = 129
AA_KAISER_BETA = 8.6  # ~ -80 dB stop band per pass (filtfilt squares the magnitude)


@dataclass
class PrepConfig:
    pre_window_sec: float = 18.0
    post_window_sec: float = 3.0
    target_sr: int = 256
    ictal_min_separation_sec: float = 15.0
    nonictal_onset_buffer_sec: float = 60.0
    nonictal_min_separation_sec: float = 15.0
    seed: int = 42

    @property
    def win_sec(self) -> float:
        return self.pre_window_sec + self.post_window_sec

    @property
    def samples_per_window(self) -> int:
        return int(round(self.win_sec * self.target_sr))


# ----------------------------------------------------------------------------- loading
def load_multimodal_data(matfile: str) -> dict:
    """Identical parsing to reference/prepare_data.py::load_multimodal_data."""
    mat = scipy.io.loadmat(matfile)
    feeg = mat["specDat"][0]["fEEG"][0]
    eeg_time = feeg[0].astype(float).ravel()
    eeg_signal = feeg[1].astype(float).ravel()
    eeg_sr = 1.0 / np.diff(eeg_time[:2])[0]
    emg_dat = mat["emgAmpDat"][0, 0]
    fEMG_raw = emg_dat["fEMG"]
    fEMG = fEMG_raw[0] if fEMG_raw.ndim == 1 else fEMG_raw
    if fEMG.shape[0] != 2:
        raise ValueError(f"Unexpected fEMG shape: {fEMG.shape}")
    emg_time = fEMG[0].astype(float).ravel()
    emg_signal = fEMG[1].astype(float).ravel()
    emg_sr = len(emg_time) / emg_time[-1]
    pht_dat = mat["phtDat"][0, 0]
    pht_tm = pht_dat["tm"][0]
    pht_time = pht_tm[0].astype(float).ravel() if pht_tm.ndim == 2 else pht_tm.astype(float).ravel()
    pht_data = pht_dat["data"]
    pht_signal = pht_data[:, 0].astype(float).ravel() if pht_data.ndim == 2 else pht_data.astype(float).ravel()
    pht_sr = len(pht_time) / pht_time[-1]
    out = {"eeg": (eeg_signal, eeg_time, eeg_sr), "emg": (emg_signal, emg_time, emg_sr),
           "pht": (pht_signal, pht_time, pht_sr), "events": mat["szEvents"]}
    if "state" in mat:  # optional vigilance state vector, 0.2 s bins over the recording
        out["state"] = np.asarray(mat["state"], dtype=float).ravel()
    return out


def vigilance_at(data, t: float) -> float:
    """Last non-SWD state bin ending at or before t (0 wake, 1 NREM, 2 REM; 3 = SWD skipped)."""
    st = data.get("state")
    if st is None or len(st) == 0:
        return np.nan
    fs = len(st) / float(data["eeg"][1][-1])
    idx = int(np.clip(np.floor(t * fs) - 1, 0, len(st) - 1))
    while idx > 0 and st[idx] == 3:
        idx -= 1
    return float(st[idx])


def tsls_at(data, t: float) -> float:
    """Time since the end of the last SWD that ended before t (NaN if none in the recording)."""
    _, ends = get_events_sec(data["events"])
    prev = ends[ends < t]
    return float(t - prev.max()) if len(prev) else np.nan


# ----------------------------------------------------------------------------- resampling
def extract_window_resampled(signal, time, ws, we, target_sr):
    """ORIGINAL (verbatim logic): linear interpolation, no anti-alias filter."""
    mask = (time >= ws) & (time < we)
    if not np.any(mask):
        return None
    seg_time = time[mask]
    seg_signal = signal[mask]
    if len(seg_signal) < 2:
        return None
    n_target = int(round((we - ws) * target_sr))
    target_time = np.linspace(ws, we, n_target, endpoint=False)
    interp_fn = interp1d(seg_time, seg_signal, kind="linear", bounds_error=False, fill_value="extrapolate")
    return interp_fn(target_time).astype(np.float64)


_FIR_CACHE: dict = {}


def _aa_fir(fs: float) -> np.ndarray:
    key = round(fs, 6)
    if key not in _FIR_CACHE:
        _FIR_CACHE[key] = firwin(AA_NUMTAPS, AA_CUTOFF_HZ, fs=fs, window=("kaiser", AA_KAISER_BETA))
    return _FIR_CACHE[key]


def extract_window_resampled_aa(signal, time, ws, we, target_sr):
    """Anti-aliased: each 3 s subwindow low-passed with its own samples only, then sampled at
    the exact target times. Returns None under the same conditions as the original."""
    full = extract_window_resampled(signal, time, ws, we, target_sr)  # validity + length parity
    if full is None:
        return None
    n_sub = int(round((we - ws) / SUBWIN_SEC))
    out = np.empty_like(full)
    per = int(round(SUBWIN_SEC * target_sr))
    for k in range(n_sub):
        a, b = ws + k * SUBWIN_SEC, ws + (k + 1) * SUBWIN_SEC
        mask = (time >= a) & (time < b)
        seg_t, seg_x = time[mask], signal[mask]
        fs = 1.0 / np.median(np.diff(seg_t))
        if fs > 2.2 * AA_CUTOFF_HZ and len(seg_x) > AA_NUMTAPS:
            h = _aa_fir(fs)
            padlen = min(3 * len(h), len(seg_x) - 1)
            seg_f = filtfilt(h, [1.0], seg_x, padtype="odd", padlen=padlen)
        else:  # slowly sampled channel (no content above the output Nyquist to alias)
            seg_f = seg_x
        tt = np.linspace(a, b, per, endpoint=False)
        out[k * per:(k + 1) * per] = interp1d(seg_t, seg_f, kind="linear", bounds_error=False,
                                              fill_value="extrapolate")(tt)
    return out.astype(np.float64)


def get_events_sec(events):
    ev = np.asarray(events).squeeze()
    if ev.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if ev.ndim == 1:
        ev = ev.reshape(1, -1)
    if ev.ndim != 2 or ev.shape[1] < 3:
        raise ValueError(f"Unexpected szEvents shape: {ev.shape}")
    starts = ev[:, 1].astype(float)
    ends = ev[:, 2].astype(float)
    order = np.argsort(starts)
    return starts[order], ends[order]


def _resample_all(data, ws, we, sr, aa: bool):
    fn = extract_window_resampled_aa if aa else extract_window_resampled
    return tuple(fn(data[m][0], data[m][1], ws, we, sr) for m in ("eeg", "emg", "pht"))


def _valid(wins, W):
    return all(w is not None and len(w) == W for w in wins)


# ----------------------------------------------------------------------------- ictal
def extract_ictal_windows(data, cfg, file_idx, state_match: str = "none"):
    eeg_sig, eeg_time, _ = data["eeg"]
    dur_sec = eeg_time[-1]
    starts, ends = get_events_sec(data["events"])
    W = cfg.samples_per_window
    candidates = []
    for i in range(len(starts)):
        onset = float(starts[i])
        ws = onset - cfg.pre_window_sec
        we = onset + cfg.post_window_sec
        if ws < 0 or we > dur_sec:
            continue
        overlaps = (starts < we) & (ends > ws)
        overlaps[i] = False
        if np.any(overlaps):
            continue
        candidates.append((onset, ws, we, float(ends[i])))
    candidates.sort(key=lambda t: t[0])
    kept, last_end = [], -np.inf
    for onset, ws, we, end in candidates:
        if ws >= last_end + cfg.ictal_min_separation_sec:
            kept.append((onset, ws, we, end))
            last_end = we
    out = []
    for onset, ws, we, end in kept:
        if state_match == "wake" and vigilance_at(data, onset) != 0:
            continue  # optional vigilance-state filter
        lin = _resample_all(data, ws, we, cfg.target_sr, aa=False)
        if _valid(lin, W):
            aa = _resample_all(data, ws, we, cfg.target_sr, aa=True)
            meta = dict(label=1, file_idx=file_idx, onset_sec=onset, swd_end_sec=end,
                        swd_duration_sec=end - onset, window_start_sec=ws, window_end_sec=we)
            if state_match != "none":
                meta.update(state_fc=vigilance_at(data, onset), tsls_fc=tsls_at(data, onset))
            out.append((lin, aa, meta))
    return out


# ----------------------------------------------------------------------------- non-ictal
def sample_nonictal_windows(file_data_list, target_n, cfg, rng, state_match: str = "none"):
    W = cfg.samples_per_window
    caches = []
    for data in file_data_list:
        starts, ends = get_events_sec(data["events"])
        caches.append({"data": data, "dur_sec": data["eeg"][1][-1], "starts": starts, "ends": ends,
                       "onsets": starts.copy(), "accepted": []})
    out = []
    max_attempts = max(10_000, target_n * 2_000)
    valid_indices = [i for i, c in enumerate(caches) if c["dur_sec"] > cfg.win_sec]
    for _ in range(max_attempts):
        if len(out) >= target_n or not valid_indices:
            break
        ci = valid_indices[int(rng.integers(0, len(valid_indices)))]
        cache = caches[ci]
        ws = float(rng.random() * (cache["dur_sec"] - cfg.win_sec))
        we = ws + cfg.win_sec
        ok = True
        for a, b in cache["accepted"]:
            if not (ws >= b + cfg.nonictal_min_separation_sec or a >= we + cfg.nonictal_min_separation_sec):
                ok = False
                break
        if not ok:
            continue
        on = cache["onsets"]
        if on.size and np.any((on >= ws - cfg.nonictal_onset_buffer_sec) & (on <= we + cfg.nonictal_onset_buffer_sec)):
            continue
        if cache["starts"].size and np.any((cache["starts"] < we) & (cache["ends"] > ws)):
            continue
        t_fc = ws + cfg.pre_window_sec
        if state_match == "wake" and vigilance_at(cache["data"], t_fc) != 0:
            continue  # optional vigilance-state filter
        lin = _resample_all(cache["data"], ws, we, cfg.target_sr, aa=False)
        if _valid(lin, W):
            aa = _resample_all(cache["data"], ws, we, cfg.target_sr, aa=True)
            meta = dict(label=0, file_idx=ci, onset_sec=np.nan, swd_end_sec=np.nan, swd_duration_sec=np.nan,
                        window_start_sec=ws, window_end_sec=we)
            if state_match != "none":
                meta.update(state_fc=vigilance_at(cache["data"], t_fc), tsls_fc=tsls_at(cache["data"], t_fc))
            out.append((lin, aa, meta))
            cache["accepted"].append((ws, we))
    return out


# ----------------------------------------------------------------------------- per mouse
def _save(out_root, region, mouse, arrays, labels):
    d = os.path.join(out_root, region, mouse)
    os.makedirs(d, exist_ok=True)
    for name, arr in zip(("eeg.csv", "emg.csv", "photometry.csv"), arrays):
        pd.DataFrame(arr).to_csv(os.path.join(d, name), index=False, header=False)
    pd.DataFrame(labels).to_csv(os.path.join(d, "labels.csv"), index=False, header=False)


def process_mouse(region, mouse, rel_paths, raw_root, cfg, rng, outs, state_match: str = "none"):
    loaded, rels, durs = [], [], []
    n_events_total = 0
    for rel in rel_paths:
        p = os.path.join(raw_root, rel)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        data = load_multimodal_data(p)
        loaded.append(data)
        rels.append(rel)
        durs.append(float(data["eeg"][1][-1]))
        n_events_total += len(get_events_sec(data["events"])[0])
    ictal = []
    for fi, data in enumerate(loaded):
        ictal.extend(extract_ictal_windows(data, cfg, fi, state_match=state_match))
    nonictal = sample_nonictal_windows(loaded, len(ictal), cfg, rng, state_match=state_match)
    items = ictal + nonictal
    labels = np.concatenate([np.ones(len(ictal), np.int64), np.zeros(len(nonictal), np.int64)])
    idx = rng.permutation(len(labels))  # same RNG call as the original script
    items = [items[i] for i in idx]
    labels = labels[idx]
    for version, root in (("linear", outs.get("linear")), ("aa", outs.get("aa"))):
        if not root:
            continue
        k = 0 if version == "linear" else 1
        arrays = [np.stack([it[k][m] for it in items]) for m in range(3)]
        _save(root, region, mouse, arrays, labels)
    meta_rows = []
    for row, it in enumerate(items):
        m = dict(it[2])
        m.update(row=row, region=region, mouse_id=mouse, source_file=rels[m["file_idx"]],
                 session_id=os.path.dirname(rels[m["file_idx"]]).split("/")[-1],
                 recording_duration_sec=durs[m["file_idx"]])
        meta_rows.append(m)
    if outs.get("meta"):
        d = os.path.join(outs["meta"], region, mouse)
        os.makedirs(d, exist_ok=True)
        cols = ["row", "region", "mouse_id", "label", "file_idx", "source_file", "session_id",
                "recording_duration_sec", "onset_sec", "swd_end_sec", "swd_duration_sec",
                "window_start_sec", "window_end_sec"]
        if state_match != "none":
            cols += ["state_fc", "tsls_fc"]
        pd.DataFrame(meta_rows)[cols].to_csv(os.path.join(d, "events.csv"), index=False)
    return {"region": region, "mouse_id": mouse, "n_ictal": len(ictal), "n_nonictal": len(nonictal),
            "n_total": len(items), "n_files": len(loaded), "n_events": n_events_total,
            "source_files": rels, "recording_hours": float(np.sum(durs) / 3600)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", default="data_raw/multimodal_mat")
    ap.add_argument("--out_linear", default="data/processed_linear_check")
    ap.add_argument("--out_aa", default="data/processed_aa")
    ap.add_argument("--out_meta", default="data/processed_meta")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--state_match", default="none", choices=["none", "wake"],
                    help="optional vigilance-state filtering ('none' = all vigilance states, default)")
    a = ap.parse_args()
    cfg = PrepConfig(seed=a.seed)
    rng = np.random.default_rng(cfg.seed)
    outs = {"linear": a.out_linear, "aa": a.out_aa, "meta": a.out_meta}
    rows = []
    for (region, mouse), rels in MATFILE_REGISTRY.items():
        print(f"--- {region}/{mouse} ({len(rels)} files)", flush=True)
        m = process_mouse(region, mouse, rels, a.raw_root, cfg, rng, outs, state_match=a.state_match)
        print(f"    {m['n_ictal']} ictal + {m['n_nonictal']} non-ictal; {m['recording_hours']:.2f} h", flush=True)
        rows.append(m)
    for root in [r for r in (a.out_linear, a.out_aa, a.out_meta) if r]:
        os.makedirs(root, exist_ok=True)
        pd.DataFrame([{k: r[k] for k in ("region", "mouse_id", "n_ictal", "n_nonictal", "n_total", "n_files",
                                          "n_events", "recording_hours")} for r in rows]).to_csv(
            os.path.join(root, "summary.csv"), index=False)
        with open(os.path.join(root, "config.json"), "w") as fh:
            json.dump(asdict(cfg) | {"aa_cutoff_hz": AA_CUTOFF_HZ, "aa_numtaps": AA_NUMTAPS,
                                     "aa_kaiser_beta": AA_KAISER_BETA, "subwindow_sec": SUBWIN_SEC,
                                     "raw_root": a.raw_root, "state_match": a.state_match,
                                     "per_mouse": rows}, fh, indent=2)
    print("done")


if __name__ == "__main__":
    main()
