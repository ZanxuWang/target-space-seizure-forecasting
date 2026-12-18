"""make_splits.py — Within-subject random (RS) and chronological (TS) split builder.

For each cohort (RT, VPM) and split type:
  RS  event-level random split: within mouse x class, 70% train / 15% val / 15% test (seed 42)
  TS  within-mouse temporal split: within mouse x class, ordered by absolute time; first 70% train, next 15% val,
      last 15% test
Output layout (TSSF_DATA_ROOT = --out): <out>/<COHORT>_<RS|TS>/<mouse>/{eeg,emg,photometry,labels}.csv holding only
that mouse's TRAINING events, plus pseudo-mice A_<COHORT>_<RS|TS>_VAL and Z_<COHORT>_<RS|TS>_TEST pooling the
validation / test events of all mice. Rows are copied byte-identically (text lines) from the source CSVs.
<out>/mapping.csv: region, pseudo_mouse, row, mouse, src_row, label, part.
The regions are registered in common/config.py only when TSSF_ENABLE_SPLITS=1.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COHORTS = {"RT": ["M229", "M233", "M234", "M237", "M238"], "VPM": ["M710", "M711", "M1079", "M1080"]}
FILES = ["eeg", "emg", "photometry", "labels"]
FRAC_VAL, FRAC_TEST = 0.15, 0.15


def session_start(session_id: str) -> datetime:
    m = re.search(r"(\d{6})-(\d{6})$", session_id)
    if not m:
        raise ValueError(session_id)
    return datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")


def n_parts(n: int):
    n_val = max(1, int(round(FRAC_VAL * n)))
    n_test = max(1, int(round(FRAC_TEST * n)))
    return n - n_val - n_test, n_val, n_test


def assign(meta: pd.DataFrame, kind: str, rng) -> np.ndarray:
    part = np.empty(len(meta), dtype=object)
    for lab in (0, 1):
        idx = np.where(meta.label.values == lab)[0]
        if kind == "RS":
            idx = rng.permutation(idx)
        else:
            t = np.array([session_start(s).timestamp() for s in meta.session_id.values[idx]]) + \
                meta.window_start_sec.values[idx]
            idx = idx[np.argsort(t, kind="stable")]
        n_tr, n_va, _ = n_parts(len(idx))
        part[idx[:n_tr]] = "train"
        part[idx[n_tr:n_tr + n_va]] = "val"
        part[idx[n_tr + n_va:]] = "test"
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(REPO, "data", "processed_aa"))
    ap.add_argument("--meta", default=os.path.join(REPO, "data", "processed_meta"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "splits_aa"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    maps = []
    for cohort, mice in COHORTS.items():
        for kind in ("RS", "TS"):
            rng = np.random.default_rng(a.seed)
            region = f"{cohort}_{kind}"
            pooled = {"val": {f: [] for f in FILES}, "test": {f: [] for f in FILES}}
            pooled_map = {"val": [], "test": []}
            for m in mice:
                meta = pd.read_csv(os.path.join(a.meta, cohort, m, "events.csv")).sort_values("row")
                lines = {f: open(os.path.join(a.src, cohort, m, f"{f}.csv")).read().splitlines() for f in FILES}
                assert all(len(v) == len(meta) for v in lines.values()), m
                assert [int(x) for x in lines["labels"]] == meta.label.tolist(), m
                part = assign(meta, kind, rng)
                tr = np.where(part == "train")[0]
                d = os.path.join(a.out, region, m)
                os.makedirs(d, exist_ok=True)
                for f in FILES:
                    with open(os.path.join(d, f"{f}.csv"), "w") as fh:
                        fh.write("\n".join(lines[f][i] for i in tr) + "\n")
                for j, i in enumerate(tr):
                    maps.append((region, m, j, m, int(i), int(meta.label.values[i]), "train"))
                for p in ("val", "test"):
                    for i in np.where(part == p)[0]:
                        for f in FILES:
                            pooled[p][f].append(lines[f][i])
                        pooled_map[p].append((m, int(i), int(meta.label.values[i])))
            for p, prefix in (("val", "A"), ("test", "Z")):
                pm = f"{prefix}_{region}_{p.upper()}"
                d = os.path.join(a.out, region, pm)
                os.makedirs(d, exist_ok=True)
                for f in FILES:
                    with open(os.path.join(d, f"{f}.csv"), "w") as fh:
                        fh.write("\n".join(pooled[p][f]) + "\n")
                for j, (m, i, lab) in enumerate(pooled_map[p]):
                    maps.append((region, pm, j, m, i, lab, p))
    mp = pd.DataFrame(maps, columns=["region", "pseudo_mouse", "row", "mouse", "src_row", "label", "part"])
    mp.to_csv(os.path.join(a.out, "mapping.csv"), index=False)
    print(mp.groupby(["region", "part", "label"]).size().unstack())


if __name__ == "__main__":
    main()
