"""train_eegnet.py — EEGNet-8,2 (Lawhern et al., 2018) direct preictal baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from common.config import HORIZONS, REGIONS, mice_for_region, restrict_train_mice
from common.datasets import extract_subwindow
from common.v6_datasets import load_mice_multimodal


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_samples=768, F1=8, D=2, F2=16, k1=128, p=0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(p),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p),
        )
        with torch.no_grad():
            n = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_samples))).numel()
        self.fc = nn.Linear(n, 2)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x[:, None])).flatten(1))


def windows(bank, h, emg, pho):
    s, e = HORIZONS[h]
    chans = [extract_subwindow(bank["eeg"], s, e)]
    if emg:
        chans.append(extract_subwindow(bank["emg"], s, e))
    if pho:
        chans.append(extract_subwindow(bank["photometry"], s, e))
    x = np.stack(chans, 1).astype(np.float32)
    x = (x - x.mean(2, keepdims=True)) / (x.std(2, keepdims=True) + 1e-6)
    return torch.from_numpy(x), torch.from_numpy(bank["labels"].astype(np.int64))


@torch.no_grad()
def probs(model, x, bs=512, dev=torch.device("cpu")):
    model.eval()
    return torch.cat([torch.softmax(model(x[i:i + bs].to(dev)), 1)[:, 1].cpu() for i in range(0, len(x), bs)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, choices=sorted(REGIONS.keys()))
    ap.add_argument("--fold", required=True)
    ap.add_argument("--val_mouse", required=True)
    ap.add_argument("--train_mice", type=str, default=None)
    ap.add_argument("--horizon_idx", type=int, required=True)
    ap.add_argument("--include_emg", action="store_true")
    ap.add_argument("--include_photometry", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--min_epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--skip_test_eval", action="store_true")
    ap.add_argument("--out_root", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mice = mice_for_region(a.region)
    train = restrict_train_mice([m for m in mice if m not in (a.fold, a.val_mouse)], a.train_mice)
    kw = dict(region=a.region, include_emg=a.include_emg, include_photometry=a.include_photometry)
    Xtr, ytr = windows(load_mice_multimodal(train, **kw), a.horizon_idx, a.include_emg, a.include_photometry)
    Xva, yva = windows(load_mice_multimodal([a.val_mouse], **kw), a.horizon_idx, a.include_emg, a.include_photometry)

    model = EEGNet(Xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best, best_ep, best_state, wait = -1.0, 0, None, 0
    g = torch.Generator().manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = lossf(model(Xtr[idx].to(dev)), ytr[idx].to(dev))
            loss.backward()
            opt.step()
        v = float(roc_auc_score(yva.numpy(), probs(model, Xva, dev=dev)))
        if ep >= a.min_epochs and v > best + 1e-6:
            best, best_ep, wait = v, ep, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        elif ep >= a.min_epochs:
            wait += 1
            if wait >= a.patience:
                break

    model.load_state_dict(best_state)
    pv = probs(model, Xva, dev=dev)
    if not a.skip_test_eval:
        Xte, yte = windows(load_mice_multimodal([a.fold], **kw), a.horizon_idx, a.include_emg, a.include_photometry)
        pt = probs(model, Xte, dev=dev)
        test_auc = float(roc_auc_score(yte.numpy(), pt))
        test_acc = float(((pt >= 0.5).astype(int) == yte.numpy()).mean())
        yte_np = yte.numpy()
    else:
        pt = np.array([], dtype=np.float32)
        yte_np = np.array([], dtype=np.int64)
        test_auc = float("nan")
        test_acc = float("nan")

    tag = "eeg" + ("_emg" if a.include_emg else "") + ("_photo" if a.include_photometry else "")
    out = os.path.join(a.out_root, "eegnet", a.region, f"fold_{a.fold}", tag, f"horizon_{a.horizon_idx}",
                       f"seed_{a.seed}")
    os.makedirs(out, exist_ok=True)
    torch.save({"model_state_dict": best_state, "in_channels": int(Xtr.shape[1])}, os.path.join(out, "best.pth"))
    np.savez(os.path.join(out, "final_eval_probs.npz"), val_y=yva.numpy(), val_probs=pv, test_y=yte_np, test_probs=pt)
    summ = dict(
        region=a.region, fold=a.fold, val_mouse=a.val_mouse, train_mice=train,
        horizon_idx=a.horizon_idx, seed=a.seed, modality=tag,
        n_params=int(sum(p.numel() for p in model.parameters())),
        best_epoch=best_ep, best_val_auc=float(best),
        val_acc=float(((pv >= 0.5).astype(int) == yva.numpy()).mean()),
        test_auc=test_auc, test_acc=test_acc,
    )
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
