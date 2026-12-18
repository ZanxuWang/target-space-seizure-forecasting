"""train_control.py — Matched non-diffusion target-space and encoder controls.

Controls:
  --control regress_target   Deterministic 1-pass target spectrogram predictor using the same
                             XAttnUNet2D architecture, scored by the frozen target classifier.
  --control regress_feature  Deterministic predictor of frozen-classifier 512-d target features,
                             scored by the frozen classifier head.
  --control direct_matched   Discriminative preictal classifier sharing PastTokenEncoder,
                             cross-mouse mixup, SpecAugment, and mouse-adversarial regularization.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.classifier import EEGClassifier, freeze
from common.config import (
    DATA_ROOT, DEFAULT_SEED, HORIZONS, OUTPUTS_ROOT, REGIONS, RT_REGION,
    TARGET_SEC, VERSION, mice_for_region, pick_val_mouse, restrict_train_mice,
)
from common.loo_splits import fold_name
from common.spectrogram import spec_to_classifier_input_torch
from common.v6_datasets import V6MultimodalDataset, load_mice_multimodal
from common.v6_diffusion import PastTokenEncoder, ResNetPastTokenEncoder, XAttnUNet2D, grad_reverse
from scripts.v6_train import _batch_lsd_db, _binary_metrics, _git_short_sha, save_payload


class FeatureRegressor(nn.Module):
    def __init__(
        self, past_in_ch, base_ch=64, token_dim=256, past_encoder_depth=3,
        past_self_attn_layers=2, n_mice=4, feat_dim=512, use_pos_emb=False,
        past_backbone="conv", pretrained_past=False,
    ):
        super().__init__()
        if past_backbone == "resnet18":
            self.past_encoder = ResNetPastTokenEncoder(
                in_ch=past_in_ch, token_dim=token_dim,
                n_self_attn_layers=max(1, past_self_attn_layers - 1),
                use_pos_emb=use_pos_emb, pretrained=pretrained_past,
            )
        else:
            self.past_encoder = PastTokenEncoder(
                in_ch=past_in_ch, base_ch=max(base_ch // 2, 16), token_dim=token_dim,
                depth=past_encoder_depth, n_self_attn_layers=past_self_attn_layers,
                use_pos_emb=use_pos_emb,
            )
        self.past_logit_head = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU(),
            nn.Linear(token_dim, 2),
        )
        self.mouse_logit_head = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU(),
            nn.Linear(token_dim, max(2, n_mice)),
        )
        self.feat_head = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, feat_dim), nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )

    def encode_past(self, past):
        return self.past_encoder(past)

    def past_logits(self, tokens):
        return self.past_logit_head(tokens.mean(1))

    def mouse_logits(self, tokens, lam=1.0):
        return self.mouse_logit_head(grad_reverse(tokens.mean(1), lam))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--control", required=True, choices=["regress_target", "regress_feature", "direct_matched"])
    p.add_argument("--region", default=RT_REGION, choices=sorted(REGIONS.keys()))
    p.add_argument("--fold", required=True)
    p.add_argument("--horizon_idx", type=int, default=0)
    p.add_argument("--run_name", required=True)
    p.add_argument("--classifier_ckpt", default=None)
    p.add_argument("--val_holdout_mouse", default=None)
    p.add_argument("--train_mice", type=str, default=None)

    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--token_dim", type=int, default=256)
    p.add_argument("--past_encoder_depth", type=int, default=3)
    p.add_argument("--past_self_attn_layers", type=int, default=2)
    p.add_argument("--cond_mode", default="xattn", choices=["xattn", "xattn_film", "film", "concat"])
    p.add_argument("--use_pos_emb", action="store_true")
    p.add_argument("--past_backbone", default="conv", choices=["conv", "resnet18"])
    p.add_argument("--past_lr_mult", type=float, default=1.0)
    p.add_argument("--ema_warmup", action="store_true")
    p.add_argument("--include_emg", action="store_true")
    p.add_argument("--include_photometry", action="store_true")

    p.add_argument("--norm_mode", default="global", choices=["global", "per_sample"])
    p.add_argument("--emg_norm", default="train", choices=["partition", "train"])
    p.add_argument("--augment", action="store_true")
    p.add_argument("--mixup_prob", type=float, default=0.5)
    p.add_argument("--mixup_alpha", type=float, default=0.4)
    p.add_argument("--cross_mouse_mixup", action="store_true")

    p.add_argument("--eps_weight", type=float, default=0.25)
    p.add_argument("--aux_ce_weight", type=float, default=2.0)
    p.add_argument("--aux_fm_weight", type=float, default=10.0)
    p.add_argument("--past_ce_weight", type=float, default=1.0)
    p.add_argument("--mouse_adv_weight", type=float, default=0.5)
    p.add_argument("--mouse_adv_lambda_grl", type=float, default=1.0)
    p.add_argument("--fixed_t", type=int, default=999)

    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--min_epochs", type=int, default=1)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--keep_last_batch", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--clip_grad_norm", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=20)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--skip_test_eval", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out_root", default=OUTPUTS_ROOT)
    a = p.parse_args()

    mice = mice_for_region(a.region)
    if a.fold not in mice:
        raise SystemExit(f"--fold {a.fold} not in {mice}")
    a.val_holdout_mouse = a.val_holdout_mouse or pick_val_mouse(a.region, a.fold)
    if a.val_holdout_mouse == a.fold or a.val_holdout_mouse not in mice:
        raise SystemExit("bad --val_holdout_mouse")
    if a.control != "direct_matched" and a.classifier_ckpt is None:
        raise SystemExit("--classifier_ckpt required for regress_* controls")
    return a


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = dev.type == "cuda" and not a.no_amp

    cond_range, target_range = HORIZONS[a.horizon_idx], TARGET_SEC
    mice = mice_for_region(a.region)
    train_mice = restrict_train_mice([m for m in mice if m not in (a.fold, a.val_holdout_mouse)], a.train_mice)
    kw = dict(include_emg=a.include_emg, include_photometry=a.include_photometry, region=a.region)
    bank_tr = load_mice_multimodal(train_mice, **kw)
    bank_va = load_mice_multimodal([a.val_holdout_mouse], **kw)

    dkw = dict(cond_range=cond_range, target_range=target_range, norm_mode=a.norm_mode,
               include_emg=a.include_emg, include_photometry=a.include_photometry)
    tr_ds = V6MultimodalDataset(bank_tr, augment=a.augment, **dkw)
    ekw = {}
    if a.emg_norm == "train" and a.include_emg and a.norm_mode == "global":
        ekw = dict(emg_mean=tr_ds.emg_mean, emg_std=tr_ds.emg_std)
    va_ds = V6MultimodalDataset(bank_va, global_mean=tr_ds.mean, global_std=tr_ds.std, **ekw, **dkw)
    g_mean, g_std = tr_ds.mean, tr_ds.std

    tr_ld = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, drop_last=(not a.keep_last_batch))
    va_ld = DataLoader(va_ds, batch_size=a.batch_size, shuffle=False)

    if not a.skip_test_eval:
        bank_te = load_mice_multimodal([a.fold], **kw)
        te_ds = V6MultimodalDataset(bank_te, global_mean=g_mean, global_std=g_std, **ekw, **dkw)
        te_ld = DataLoader(te_ds, batch_size=a.batch_size, shuffle=False)
    else:
        te_ld = None

    n_mice = int(bank_tr["mouse_idx"].max()) + 1
    C = tr_ds.n_past_channels

    clf = None
    if a.classifier_ckpt:
        ck = torch.load(a.classifier_ckpt, map_location=dev, weights_only=False)
        clf = EEGClassifier(n_classes=2, pretrained=False).to(dev)
        clf.load_state_dict(ck["model_state_dict"])
        clf = freeze(clf)

    if a.control == "regress_target":
        model = XAttnUNet2D(
            in_ch=1, base_ch=a.base_ch, depth=a.depth, time_dim=a.time_dim, token_dim=a.token_dim,
            past_in_ch=C, past_encoder_depth=a.past_encoder_depth,
            past_self_attn_layers=a.past_self_attn_layers, n_mice=n_mice,
            cond_mode=a.cond_mode, use_pos_emb=a.use_pos_emb,
            past_backbone=a.past_backbone, pretrained_past=(a.past_backbone == "resnet18"),
        )
    else:
        model = FeatureRegressor(
            C, a.base_ch, a.token_dim, a.past_encoder_depth,
            a.past_self_attn_layers, n_mice, use_pos_emb=a.use_pos_emb,
            past_backbone=a.past_backbone, pretrained_past=(a.past_backbone == "resnet18"),
        )
    model = model.to(dev)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    if abs(a.past_lr_mult - 1.0) > 1e-6:
        past_ids = {id(p) for p in model.past_encoder.parameters()} | {id(p) for p in model.past_logit_head.parameters()}
        rem = [p for p in model.parameters() if id(p) not in past_ids]
        pg = ([{"params": rem, "lr": a.lr}] if rem else []) + [
            {"params": [p for p in model.parameters() if id(p) in past_ids], "lr": a.lr * a.past_lr_mult}
        ]
        opt = torch.optim.AdamW(pg, lr=a.lr, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    F_dim = tr_ds.freq_bins
    w_f = torch.ones((1, 1, F_dim, 1), device=dev)

    def forward_pred(m, past):
        tokens = m.encode_past(past)
        if a.control == "regress_target":
            B = past.shape[0]
            x0 = m(torch.zeros(B, 1, F_dim, tr_ds.target_frames, device=dev),
                   torch.full((B,), a.fixed_t, device=dev, dtype=torch.long),
                   past_spec=past, past_tokens=tokens)
            x0 = torch.clamp(x0, -3.0, 3.0)
            logits = clf(spec_to_classifier_input_torch(x0.squeeze(1).float() * g_std + g_mean))
            return torch.softmax(logits.float(), 1)[:, 1], x0.squeeze(1)
        if a.control == "regress_feature":
            f = m.feat_head(tokens.mean(1))
            return torch.softmax(clf.classifier(f.float()), 1)[:, 1], None
        return torch.softmax(m.past_logits(tokens).float(), 1)[:, 1], None

    @torch.no_grad()
    def evaluate(m, loader, keep=False):
        m.eval()
        ys, ps, xs, lsds = [], [], [], []
        for past, target, y, _ in loader:
            prob, x0 = forward_pred(m, past.to(dev))
            ys.append(y.numpy())
            ps.append(prob.cpu().numpy())
            if x0 is not None:
                gen_lm = x0.float().cpu().numpy() * g_std + g_mean
                real_lm = target.numpy() * g_std + g_mean
                lsds.append(_batch_lsd_db(gen_lm, real_lm))
                if keep:
                    xs.append(x0.to(torch.float16).cpu().numpy())
        y_arr, p_arr = np.concatenate(ys), np.concatenate(ps)
        lsd_mean = float(np.concatenate(lsds).mean()) if lsds else float("nan")
        return y_arr, p_arr, (np.concatenate(xs) if xs else None), lsd_mean

    sub = os.path.join(
        "controls", a.control,
        fold_name(a.fold) if a.region == RT_REGION else os.path.join(a.region, fold_name(a.fold)),
        f"horizon_{a.horizon_idx}", a.run_name,
    )
    out_dir = os.path.join(a.out_root, sub)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump({
            "version": VERSION, "git_sha": _git_short_sha(), "data_root": DATA_ROOT,
            "train_mice": train_mice, "val_mouse": a.val_holdout_mouse, "test_mouse": a.fold,
            "spec_mean": g_mean, "spec_std": g_std, "args": vars(a),
        }, fh, indent=2)
    log = open(os.path.join(out_dir, "training_log.csv"), "w")
    log.write("epoch,train_loss,train_mse,train_ce,train_fm,train_past_ce,train_adv,val_auc,val_acc,val_lsd_db,lr\n")
    best, best_ep, wait = -np.inf, -1, 0
    ema_step = 0

    for ep in range(1, a.epochs + 1):
        model.train()
        acc = {k: [] for k in ("loss", "mse", "ce", "fm", "past", "adv")}
        for past, target, label, mouse in tr_ld:
            past, target, label, mouse = past.to(dev), target.to(dev), label.to(dev), mouse.to(dev)
            if a.mixup_prob > 0 and torch.rand(1, device=dev).item() < a.mixup_prob and past.shape[0] > 1:
                B = past.shape[0]
                perm = torch.randperm(B, device=dev)
                if a.cross_mouse_mixup:
                    for _ in range(8):
                        if (mouse[perm] != mouse).all():
                            break
                        perm = torch.randperm(B, device=dev)
                lam = float(np.random.beta(a.mixup_alpha, a.mixup_alpha))
                past = lam * past + (1 - lam) * past[perm]
                target = lam * target + (1 - lam) * target[perm]
                label = label if lam >= 0.5 else label[perm]
                mouse = mouse if lam >= 0.5 else mouse[perm]

            with torch.cuda.amp.autocast(enabled=use_amp):
                tokens = model.encode_past(past)
                zero = torch.zeros((), device=dev)
                l_mse = l_ce = l_fm = zero
                l_past = F.cross_entropy(model.past_logits(tokens), label) if a.past_ce_weight > 0 else zero
                l_adv = (F.cross_entropy(model.mouse_logits(tokens, a.mouse_adv_lambda_grl), mouse)
                         if a.mouse_adv_weight > 0 else zero)
                if a.control == "regress_target":
                    B = past.shape[0]
                    x0 = model(torch.zeros(B, 1, F_dim, target.shape[-1], device=dev),
                               torch.full((B,), a.fixed_t, device=dev, dtype=torch.long),
                               past_spec=past, past_tokens=tokens)
                    l_mse = (F.mse_loss(x0, target.unsqueeze(1), reduction="none") * w_f).mean()
                    gen = spec_to_classifier_input_torch(torch.clamp(x0, -3, 3).squeeze(1) * g_std + g_mean)
                    real = spec_to_classifier_input_torch(target * g_std + g_mean)
                    if a.aux_ce_weight > 0:
                        l_ce = F.cross_entropy(clf(gen), label)
                    if a.aux_fm_weight > 0:
                        with torch.no_grad():
                            f_real = clf.encode(real)
                        l_fm = F.mse_loss(clf.encode(gen), f_real)
                    loss = (a.eps_weight * l_mse + a.aux_ce_weight * l_ce + a.aux_fm_weight * l_fm
                            + a.past_ce_weight * l_past + a.mouse_adv_weight * l_adv)
                elif a.control == "regress_feature":
                    f_hat = model.feat_head(tokens.mean(1))
                    with torch.no_grad():
                        f_real = clf.encode(spec_to_classifier_input_torch(target * g_std + g_mean))
                    l_fm = F.mse_loss(f_hat.float(), f_real.float())
                    l_ce = F.cross_entropy(clf.classifier(f_hat.float()), label)
                    loss = (a.aux_fm_weight * l_fm + a.aux_ce_weight * l_ce + a.past_ce_weight * l_past
                            + a.mouse_adv_weight * l_adv)
                else:
                    loss = a.past_ce_weight * l_past + a.mouse_adv_weight * l_adv

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
            scaler.step(opt)
            scaler.update()
            ema_step += 1
            eff_decay = min(a.ema_decay, (1.0 + ema_step) / (10.0 + ema_step)) if a.ema_warmup else a.ema_decay
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(eff_decay).add_(pm.detach(), alpha=1 - eff_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            for k, v in (("loss", loss), ("mse", l_mse), ("ce", l_ce), ("fm", l_fm), ("past", l_past), ("adv", l_adv)):
                acc[k].append(float(v))
        sched.step()

        if ep == 1 or ep % a.eval_every == 0 or ep == a.epochs:
            yv, pv, _, v_lsd = evaluate(ema, va_ld)
            mv = _binary_metrics(yv, pv, (pv >= 0.5).astype(int))
            log.write(
                f"{ep}," + ",".join(f"{np.mean(acc[k]):.6f}" for k in ("loss", "mse", "ce", "fm", "past", "adv"))
                + f",{mv['auc']:.6f},{mv['acc']:.6f},{v_lsd:.4f},{sched.get_last_lr()[0]:.6e}\n"
            )
            log.flush()
            score = mv["auc"] if np.isfinite(mv["auc"]) else -np.inf
            if ep >= a.min_epochs:
                if score > best + 1e-6:
                    best, best_ep, wait = score, ep, 0
                    save_payload(os.path.join(out_dir, "best_model.pth"), ema_model_state_dict=ema.state_dict(),
                                 epoch=ep, args=vars(a), spec_mean=g_mean, spec_std=g_std, best_score=best)
                else:
                    wait += 1
            print(f"[{a.control} {a.fold}/h{a.horizon_idx} s{a.seed}] ep {ep} val_auc={mv['auc']:.4f} lsd={v_lsd:.2f}dB best={best:.4f}@{best_ep}",
                  flush=True)
            if ep >= a.min_epochs and wait >= a.patience:
                break
    log.close()

    ck = torch.load(os.path.join(out_dir, "best_model.pth"), map_location=dev, weights_only=False)
    ema.load_state_dict(ck["ema_model_state_dict"])
    yv, pv, xv, v_lsd = evaluate(ema, va_ld, keep=True)
    mv = _binary_metrics(yv, pv, (pv >= 0.5).astype(int))
    if not a.skip_test_eval:
        yt, pt, xt, t_lsd = evaluate(ema, te_ld, keep=True)
        mt = _binary_metrics(yt, pt, (pt >= 0.5).astype(int))
    else:
        yt, pt, xt, t_lsd = np.array([], dtype=np.int64), np.array([], dtype=np.float32), None, float("nan")
        mt = {"auc": float("nan"), "acc": float("nan")}

    np.savez(
        os.path.join(out_dir, "final_eval_probs.npz"),
        val_y=yv, val_probs=pv.astype(np.float32), test_y=yt, test_probs=pt.astype(np.float32),
        region=np.array(a.region), fold=np.array(a.fold), val_mouse=np.array(a.val_holdout_mouse),
        horizon_idx=np.int64(a.horizon_idx), seed=np.int64(a.seed), control=np.array(a.control),
    )
    if xv is not None:
        np.savez_compressed(
            os.path.join(out_dir, "final_eval_samples.npz"),
            val_samples=xv[:, None], val_y=yv,
            test_samples=(xt[:, None] if xt is not None else np.zeros((0, 1, F_dim, tr_ds.target_frames), dtype=np.float16)),
            test_y=yt, spec_mean=np.float32(g_mean), spec_std=np.float32(g_std),
        )
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({
            "run_name": a.run_name, "control": a.control, "region": a.region, "fold": a.fold,
            "horizon_idx": a.horizon_idx, "seed": a.seed, "val_holdout_mouse": a.val_holdout_mouse,
            "train_mice": train_mice, "best_epoch": best_ep, "best_val_auc": best,
            "final_val_auc": mv["auc"], "final_val_lsd_db": v_lsd,
            "final_test_auc": mt["auc"], "final_test_acc": mt["acc"], "final_test_lsd_db": t_lsd,
            "args": vars(a),
        }, fh, indent=2)
    print(f"done {out_dir}: val_auc={mv['auc']:.4f} test_auc={mt['auc']:.4f} (best epoch {best_ep})")


if __name__ == "__main__":
    main()
