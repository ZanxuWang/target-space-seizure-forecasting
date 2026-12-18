"""train_classifier.py

Train an EEG classifier on a single sub-window (target or preictal horizon)
for one leave-one-out fold.

Roles:
- --kind target : 0-3s post-onset window. Becomes the frozen auxiliary
  classifier for diffusion training AND the fixed evaluator of generated
  spectrograms.
- --kind horizon --horizon_idx I : one of the six preictal horizons. Used
  solely to report baseline predictive signal from real preictal windows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.config import (
    HORIZONS, TARGET_SEC, OUTPUTS_ROOT, RT_REGION, REGIONS, DEFAULT_SEED,
    mice_for_region, restrict_train_mice,
)
from common.datasets import HorizonSpecDataset, load_mice_eeg
from common.classifier import EEGClassifier
from common.loo_splits import fold_name


def _augment_img_batch(x: torch.Tensor, freq_masks: int = 2, time_masks: int = 2) -> torch.Tensor:
    """In-batch 2D SpecAugment on [B, C, H, W] classifier inputs."""
    x = x.clone()
    B, C, H, W = x.shape
    max_fh = max(1, int(0.18 * H))
    max_tw = max(1, int(0.28 * W))
    for b in range(B):
        fill = float(x[b].mean().item())
        for _ in range(freq_masks):
            fh = int(torch.randint(0, max_fh + 1, (1,)).item())
            if 0 < fh < H:
                f0 = int(torch.randint(0, H - fh, (1,)).item())
                x[b, :, f0:f0 + fh, :] = fill
        for _ in range(time_masks):
            tw = int(torch.randint(0, max_tw + 1, (1,)).item())
            if 0 < tw < W:
                t0 = int(torch.randint(0, W - tw, (1,)).item())
                x[b, :, :, t0:t0 + tw] = fill
    return x


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", default=RT_REGION, choices=sorted(REGIONS.keys()),
                   help="Cohort region (RT, VPM, or GNB1).")
    p.add_argument("--fold", required=True,
                   help="Held-out mouse ID (leave-one-out test mouse).")
    p.add_argument("--kind", required=True, choices=["target", "horizon"])
    p.add_argument("--horizon_idx", type=int, default=None,
                   help="Horizon index 0..5 (required if --kind horizon)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--min_epochs", type=int, default=1,
                   help="Minimum epochs before early-stopping patience can trigger.")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--select_best_by", default="val_acc",
                   choices=["val_acc", "val_auc"])
    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--out_root", type=str, default=OUTPUTS_ROOT)
    # Nested cross-validation & regularization options (defaults preserve legacy behavior)
    p.add_argument("--val_mouse", type=str, default=None,
                   help="Subject-level validation mouse excluded from gradient training.")
    p.add_argument("--train_mice", type=str, default=None)
    p.add_argument("--no_test_during_training", action="store_true")
    p.add_argument("--skip_test_eval", action="store_true",
                   help="Inner-CV development mode: never load or evaluate the outer test mouse.")
    p.add_argument("--seed_subdir", action="store_true")
    p.add_argument("--keep_last_batch", action="store_true",
                   help="Use drop_last=False on train DataLoader so small cohorts keep all samples.")
    p.add_argument("--augment", action="store_true",
                   help="Apply SpecAugment time/frequency masking during classifier training.")
    p.add_argument("--mixup_alpha", type=float, default=0.0,
                   help="If >0, apply batch Mixup with soft cross-entropy targets.")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--no_pretrained", action="store_true",
                   help="Train ResNet-18 from random initialization instead of ImageNet weights.")
    p.add_argument("--no_save_ckpt", action="store_true",
                   help="Skip saving best.pth weights (still writes summary.json and final_eval_probs.npz).")
    args = p.parse_args()
    region_mice = mice_for_region(args.region)
    if args.fold not in region_mice:
        raise SystemExit(
            f"--fold {args.fold} not in region {args.region} cohort {region_mice}"
        )
    if args.val_mouse is not None:
        if args.val_mouse == args.fold or args.val_mouse not in region_mice:
            raise SystemExit(f"--val_mouse {args.val_mouse} must be a non-test mouse of {region_mice}")
    return args


def resolve_window(args) -> tuple[tuple, str]:
    if args.kind == "target":
        return TARGET_SEC, "target"
    if args.horizon_idx is None:
        raise SystemExit("--horizon_idx is required when --kind horizon")
    if not (0 <= args.horizon_idx < len(HORIZONS)):
        raise SystemExit(f"--horizon_idx must be in [0, {len(HORIZONS) - 1}]")
    h = HORIZONS[args.horizon_idx]
    return h, f"horizon_{args.horizon_idx}"


def make_splits(n: int, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    return idx[n_val:], idx[:n_val]


@torch.no_grad()
def collect_probs(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    y = np.concatenate(ys)
    prob = np.concatenate(probs)
    return y, prob


def evaluate(model: nn.Module, loader: DataLoader, device) -> dict:
    y, prob = collect_probs(model, loader, device)
    p = (prob >= 0.5).astype(np.int64)
    acc = float((p == y).mean())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    return {"acc": acc, "auc": auc}


def selection_score(metrics: dict, select_best_by: str) -> float:
    key = "auc" if select_best_by == "val_auc" else "acc"
    value = float(metrics.get(key, float("nan")))
    return value if np.isfinite(value) else -1.0


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    (start_sec, end_sec), sub_name = resolve_window(args)
    region_mice = mice_for_region(args.region)
    train_mice = [m for m in region_mice if m != args.fold]
    if args.val_mouse is not None:
        train_mice = [m for m in train_mice if m != args.val_mouse]
    train_mice = restrict_train_mice(train_mice, args.train_mice)
    test_mouse = args.fold

    print(f"[region={args.region} fold={args.fold}] kind={args.kind} window=({start_sec},{end_sec})s")
    print(f"  train mice: {train_mice} | val_mouse: {args.val_mouse} | skip_test={args.skip_test_eval}")

    X_trainmice, y_trainmice, _ = load_mice_eeg(train_mice, region=args.region)
    if args.val_mouse is not None:
        X_tr, y_tr = X_trainmice, y_trainmice
        X_va, y_va, _ = load_mice_eeg([args.val_mouse], region=args.region)
    else:
        tr_idx, val_idx = make_splits(len(X_trainmice), args.val_frac, args.seed)
        X_tr, y_tr = X_trainmice[tr_idx], y_trainmice[tr_idx]
        X_va, y_va = X_trainmice[val_idx], y_trainmice[val_idx]

    train_ds = HorizonSpecDataset(X_tr, y_tr, start_sec, end_sec)
    val_ds = HorizonSpecDataset(X_va, y_va, start_sec, end_sec)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=(not args.keep_last_batch),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    if not args.skip_test_eval:
        X_test, y_test, _ = load_mice_eeg([test_mouse], region=args.region)
        test_ds = HorizonSpecDataset(X_test, y_test, start_sec, end_sec)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
        n_test = int(len(X_test))
        pos_rate_test = float(y_test.mean())
    else:
        test_loader = None
        n_test = 0
        pos_rate_test = float("nan")

    print(f"  rows: train={len(X_tr)} val={len(X_va)} test={n_test}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EEGClassifier(n_classes=2, pretrained=(not args.no_pretrained)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    if args.region == RT_REGION:
        out_dir = os.path.join(args.out_root, "classifiers", fold_name(args.fold), sub_name)
    else:
        out_dir = os.path.join(args.out_root, "classifiers", args.region,
                               fold_name(args.fold), sub_name)
    if args.seed_subdir:
        out_dir = os.path.join(out_dir, f"seed_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.csv")
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,val_acc,val_auc,test_acc,test_auc,lr\n")

    best_val = -1.0
    best_ep = 0
    wait = 0
    best_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in tqdm(train_loader, desc=f"[{args.fold}/{sub_name}] epoch {ep}/{args.epochs}", disable=True):
            x = x.to(device)
            y = y.to(device)
            if args.augment:
                x = _augment_img_batch(x)
            opt.zero_grad()
            if args.mixup_alpha > 0.0 and x.shape[0] > 1:
                lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                perm = torch.randperm(x.shape[0], device=device)
                x_mix = lam * x + (1.0 - lam) * x[perm]
                logits = model(x_mix)
                loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
            else:
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        val_m = evaluate(model, val_loader, device)
        if args.skip_test_eval or args.no_test_during_training:
            test_m = {"acc": float("nan"), "auc": float("nan")}
        else:
            test_m = evaluate(model, test_loader, device)
        lr_now = float(sched.get_last_lr()[0])

        train_loss = float(np.mean(losses))
        print(f"  epoch {ep}: train_loss={train_loss:.4f} "
              f"val_acc={val_m['acc']:.3f} val_auc={val_m['auc']:.3f} "
              f"test_acc={test_m['acc']:.3f} test_auc={test_m['auc']:.3f}")

        with open(log_path, "a") as f:
            f.write(f"{ep},{train_loss:.6f},{val_m['acc']:.4f},{val_m['auc']:.4f},"
                    f"{test_m['acc']:.4f},{test_m['auc']:.4f},{lr_now:.6e}\n")

        val_score = selection_score(val_m, args.select_best_by)
        if ep >= args.min_epochs and val_score > best_val + 1e-6:
            best_val = val_score
            best_ep = ep
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep >= args.min_epochs:
            wait += 1
            if wait >= args.patience:
                print(f"  early stopping at epoch {ep} "
                      f"(best {args.select_best_by}={best_val:.3f} @ ep {best_ep})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_y, val_probs = collect_probs(model, val_loader, device)
    final_val = evaluate(model, val_loader, device)
    if not args.skip_test_eval:
        test_y, test_probs = collect_probs(model, test_loader, device)
        final_test = evaluate(model, test_loader, device)
    else:
        test_y = np.array([], dtype=np.int64)
        test_probs = np.array([], dtype=np.float32)
        final_test = {"acc": float("nan"), "auc": float("nan")}
    print(f"  [best ep {best_ep}] val_acc={final_val['acc']:.3f} val_auc={final_val['auc']:.3f} "
          f"test_acc={final_test['acc']:.3f} test_auc={final_test['auc']:.3f}")

    ckpt_path = os.path.join(out_dir, "best.pth")
    if not args.no_save_ckpt:
        torch.save({
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "region": args.region,
            "fold": args.fold,
            "val_mouse": args.val_mouse,
            "train_mice": train_mice,
            "kind": args.kind,
            "horizon_idx": args.horizon_idx,
            "window_sec": [start_sec, end_sec],
            "val_metrics": final_val,
            "test_metrics": final_test,
            "selection_metric": args.select_best_by,
            "best_selection_score": best_val,
            "best_epoch": best_ep,
        }, ckpt_path)
    np.savez(
        os.path.join(out_dir, "final_eval_probs.npz"),
        val_y=val_y.astype(np.int64),
        val_probs=val_probs.astype(np.float32),
        test_y=test_y.astype(np.int64),
        test_probs=test_probs.astype(np.float32),
    )
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({
            "region": args.region,
            "fold": args.fold,
            "val_mouse": args.val_mouse,
            "train_mice": train_mice,
            "seed": args.seed,
            "pretrained": (not args.no_pretrained),
            "kind": args.kind,
            "horizon_idx": args.horizon_idx,
            "window_sec": [start_sec, end_sec],
            "val": final_val,
            "test": final_test,
            "n_train": int(len(X_tr)),
            "n_val": int(len(X_va)),
            "n_test": n_test,
            "pos_rate_test": pos_rate_test,
            "selection_metric": args.select_best_by,
            "best_selection_score": float(best_val),
            "best_epoch": best_ep,
            "ckpt": None if args.no_save_ckpt else ckpt_path,
        }, f, indent=2)
    print(f"  saved -> {out_dir}")


if __name__ == "__main__":
    main()
