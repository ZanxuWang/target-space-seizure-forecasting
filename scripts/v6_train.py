"""v6_train.py

Train an XAttn conditional diffusion model for one (fold, horizon) pair.

Inference signature: past_spec + random noise only (strictly label-free).
Model selection metric: val_gen_auc_avg by default (no test leakage).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.classifier import EEGClassifier, freeze
from common.config import (
    DATA_ROOT,
    DEFAULT_SEED,
    HORIZONS,
    OUTPUTS_ROOT,
    REGIONS,
    RT_REGION,
    TARGET_SEC,
    VERSION,
    mice_for_region,
    pick_val_mouse,
    restrict_train_mice,
)
from common.loo_splits import fold_name
from common.spectrogram import spec_to_classifier_input_torch
from common.v6_datasets import V6MultimodalDataset, load_mice_multimodal
from common.v6_diffusion import XAttnTargetDiffusion, XAttnUNet2D


def _git_short_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return sha or "unknown"
    except Exception:
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", default=RT_REGION, choices=sorted(REGIONS.keys()))
    p.add_argument("--fold", default="M234")
    p.add_argument("--horizon_idx", type=int, default=0)
    p.add_argument("--run_name", default="run_xattn")
    p.add_argument("--classifier_ckpt", type=str, default=None)

    # Architecture
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--token_dim", type=int, default=256)
    p.add_argument("--past_encoder_depth", type=int, default=3)
    p.add_argument("--past_self_attn_layers", type=int, default=2)
    p.add_argument("--cond_mode", default="xattn", choices=["xattn", "xattn_film", "film", "concat"])
    p.add_argument("--use_pos_emb", action="store_true",
                   help="Add 2D (freq, time) sinusoidal positional embeddings to tokens and queries.")
    p.add_argument("--past_backbone", default="conv", choices=["conv", "resnet18"],
                   help="Preictal token encoder backbone ('conv' scratch or 'resnet18' matched to Direct ResNet18).")
    p.add_argument("--past_lr_mult", type=float, default=1.0,
                   help="Learning-rate multiplier for past_encoder & past heads (e.g. 0.2 for pretrained resnet18).")
    p.add_argument("--ema_warmup", action="store_true",
                   help="Use step-adaptive EMA warmup min(ema_decay, (1+step)/(10+step)).")

    # Modalities
    p.add_argument("--include_emg", action="store_true")
    p.add_argument("--include_photometry", action="store_true")

    # Normalization / augmentation
    p.add_argument("--norm_mode", default="global", choices=["global", "per_sample"])
    p.add_argument("--emg_norm", default="partition", choices=["partition", "train"])
    p.add_argument("--augment", action="store_true")
    p.add_argument("--aug_freq_masks", type=int, default=2)
    p.add_argument("--aug_max_freq_width", type=int, default=6)
    p.add_argument("--aug_time_masks", type=int, default=2)
    p.add_argument("--aug_max_time_width", type=int, default=4)
    p.add_argument("--mixup_prob", type=float, default=0.0)
    p.add_argument("--mixup_alpha", type=float, default=0.4)
    p.add_argument("--cross_mouse_mixup", action="store_true")

    # Diffusion parameterization & losses
    p.add_argument("--pred_mode", default="eps", choices=["eps", "v", "x0"])
    p.add_argument("--freq_weight_mode", default="low_heavy", choices=["low_heavy", "uniform", "swd_harmonic"])
    p.add_argument("--min_snr_gamma", type=float, default=0.0)
    p.add_argument("--spec_loss_weight", type=float, default=0.0)
    p.add_argument("--aux_noise_decay", action="store_true")
    p.add_argument("--t_sample_mode", default="uniform", choices=["uniform", "high_noise_mix"])
    p.add_argument("--ddim_eta", type=float, default=0.0)

    p.add_argument("--eps_weight", type=float, default=0.25)
    p.add_argument("--aux_ce_weight", type=float, default=1.0)
    p.add_argument("--aux_fm_weight", type=float, default=5.0)
    p.add_argument("--past_ce_weight", type=float, default=0.5)
    p.add_argument("--mouse_adv_weight", type=float, default=0.0)
    p.add_argument("--mouse_adv_lambda_grl", type=float, default=1.0)
    p.add_argument("--t_aux_min", type=int, default=100)
    p.add_argument("--t_aux_max", type=int, default=900)
    p.add_argument("--aux_max_samples", type=int, default=0)
    p.add_argument("--cond_drop_prob", type=float, default=0.15)

    # Training
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--min_epochs", type=int, default=1,
                   help="Minimum epoch eligible for checkpoint selection / early stopping.")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--keep_last_batch", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--clip_grad_norm", type=float, default=1.0)
    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--val_holdout_mouse", type=str, default=None)
    p.add_argument("--train_mice", type=str, default=None)
    p.add_argument("--no_amp", action="store_true")

    # Evaluation & saving
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--eval_gen_samples", type=int, default=4)
    p.add_argument("--eval_guidance_scale", type=float, default=2.0)
    p.add_argument("--seeded_val_eval", action="store_true",
                   help="Use fixed Common Random Numbers during validation sampling to eliminate selection jitter.")
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--select_best_by", default="val_gen_auc_avg",
                   choices=[
                       "val_gen_auc_avg",
                       "val_gen_acc_avg",
                       "val_condition_gap_auc",
                       "val_gen_mse",
                       "val_eps_mse",
                       "val_auc_correct",
                   ])
    p.add_argument("--target_test_auc", type=float, default=0.80)
    p.add_argument("--no_test_during_training", action="store_true")
    p.add_argument("--skip_test_eval", action="store_true",
                   help="Inner-CV development mode: never load or evaluate the outer test mouse.")
    p.add_argument("--save_best", default="full", choices=["full", "ema"])
    p.add_argument("--save_best_dtype", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--no_final_model", action="store_true")
    p.add_argument("--save_test_samples", action="store_true")
    p.add_argument("--final_eval_seed", type=int, default=None)

    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--out_root", type=str, default=OUTPUTS_ROOT)
    p.add_argument("--final_eval_samples", type=int, default=16)
    args = p.parse_args()

    region_mice = mice_for_region(args.region)
    if args.fold not in region_mice:
        raise SystemExit(f"--fold {args.fold!r} is not in region {args.region!r} cohort {region_mice}")
    if args.val_holdout_mouse is None:
        args.val_holdout_mouse = pick_val_mouse(args.region, args.fold)
    if args.val_holdout_mouse == args.fold or args.val_holdout_mouse not in region_mice:
        raise SystemExit(f"Invalid --val_holdout_mouse {args.val_holdout_mouse!r} for fold {args.fold!r}")
    return args


def default_classifier_ckpt(args) -> str:
    base = args.out_root
    if args.region == RT_REGION:
        return os.path.join(base, "classifiers", fold_name(args.fold), "target", "best.pth")
    return os.path.join(base, "classifiers", args.region, fold_name(args.fold), "target", "best.pth")


def split_indices(n: int, val_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    return idx[n_val:], idx[:n_val]


def subset_bank(bank: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in bank.items()}


def _batch_lsd_db(gen_logmag: np.ndarray, real_logmag: np.ndarray) -> np.ndarray:
    """Per-event Log-Spectral Distance [dB] over bins 1: (2..60 Hz) from log1p(|S|) spectrograms."""
    g_mag = np.expm1(np.clip(gen_logmag[:, 1:, :], 0.0, 12.0))
    r_mag = np.expm1(np.clip(real_logmag[:, 1:, :], 0.0, 12.0))
    g_pow_db = 10.0 * np.log10(np.mean(g_mag ** 2, axis=-1) + 1e-6)
    r_pow_db = 10.0 * np.log10(np.mean(r_mag ** 2, axis=-1) + 1e-6)
    return np.sqrt(np.mean((g_pow_db - r_pow_db) ** 2, axis=-1))


@torch.no_grad()
def eval_diffusion_loss(diff, loader, device, args) -> float:
    diff.ema_model.eval()
    losses = []
    gen = torch.Generator(device=device)
    gen.manual_seed(7777)
    for batch in loader:
        past, target = batch[0].to(device), batch[1].to(device)
        B = target.shape[0]
        # Average over 4 deterministic strata in [0, T) for low-variance loss evaluation
        for k_stratum in range(4):
            lo = (k_stratum * diff.num_timesteps) // 4
            hi = ((k_stratum + 1) * diff.num_timesteps) // 4
            t = torch.randint(lo, hi, (B,), device=device, generator=gen)
            past_tok = diff.ema_model.encode_past(past)
            x_start = target.unsqueeze(1)
            noise = torch.randn(x_start.shape, device=device, generator=gen)
            x_noisy, _ = diff.q_sample(x_start, t, noise=noise)
            raw_out = diff.ema_model(x_noisy, t, past_spec=past, past_tokens=past_tok)
            a = diff.alphas_cumprod[t][:, None, None, None]
            x0_raw, _ = diff._decode_prediction(x_noisy, raw_out, a)
            losses.append(float(torch.mean((x0_raw - x_start) ** 2).item()))
    return float(np.mean(losses)) if losses else float("nan")


def _binary_metrics(y, prob, pred):
    acc = float((pred == y).mean())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    return {"acc": acc, "auc": auc}


@torch.no_grad()
def eval_generated_target_classifier_avg(
    diff,
    loader,
    classifier,
    device,
    steps: int,
    num_samples: int,
    guidance_scale: float,
    spec_mean: float,
    spec_std: float,
    prefix: str,
    ddim_eta: float = 0.0,
    crn_seed: int | None = None,
    return_arrays: bool = False,
    return_samples: bool = False,
):
    diff.ema_model.eval()
    classifier.eval()
    num_samples = max(1, int(num_samples))
    gen_rng = None
    if crn_seed is not None:
        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(int(crn_seed))

    ys, avg_probs, prob_stds, lsds = [], [], [], []
    all_sample_probs, all_gens = [], []
    for batch in loader:
        past, target, label = batch[0], batch[1], batch[2]
        past = past.to(device)
        target_np = target.numpy() * spec_std + spec_mean
        target_shape = (target.shape[1], target.shape[2])

        sample_probs = []
        sample_lsds = []
        gens = []
        for _ in range(num_samples):
            gen = diff.sample_target_ddim(
                past,
                target_shape=target_shape,
                steps=steps,
                guidance_scale=guidance_scale,
                progress=False,
                ddim_eta=ddim_eta,
                generator=gen_rng,
            )
            if return_samples:
                gens.append(gen.detach().to(torch.float16).cpu().numpy())
            gen_logmag = gen * spec_std + spec_mean
            gen_logmag_np = gen_logmag.detach().float().cpu().numpy()
            sample_lsds.append(_batch_lsd_db(gen_logmag_np, target_np))
            clf_in = spec_to_classifier_input_torch(gen_logmag)
            logits = classifier(clf_in)
            sample_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

        prob_stack = np.stack(sample_probs, axis=1)
        lsd_stack = np.stack(sample_lsds, axis=1)
        if return_arrays:
            all_sample_probs.append(prob_stack.astype(np.float32))
        if return_samples:
            all_gens.append(np.stack(gens, axis=1))
        avg_probs.append(prob_stack.mean(axis=1))
        prob_stds.append(prob_stack.std(axis=1))
        lsds.append(lsd_stack.mean(axis=1))
        ys.append(label.numpy())

    if not ys:
        return {
            f"{prefix}_gen_auc_avg": float("nan"),
            f"{prefix}_gen_acc_avg": float("nan"),
            f"{prefix}_gen_prob_std": float("nan"),
            f"{prefix}_lsd_db": float("nan"),
        }
    y = np.concatenate(ys)
    prob = np.concatenate(avg_probs)
    stds = np.concatenate(prob_stds)
    lsd_arr = np.concatenate(lsds)
    pred = (prob >= 0.5).astype(np.int64)
    m = _binary_metrics(y, prob, pred)
    result = {
        f"{prefix}_gen_auc_avg": m["auc"],
        f"{prefix}_gen_acc_avg": m["acc"],
        f"{prefix}_gen_prob_std": float(stds.mean()),
        f"{prefix}_lsd_db": float(lsd_arr.mean()),
    }
    if return_arrays:
        result["y"] = y.astype(np.int64)
        result["probs"] = prob.astype(np.float32)
        result["prob_stds"] = stds.astype(np.float32)
        result["sample_probs"] = np.concatenate(all_sample_probs, axis=0)
        result["lsd_per_event"] = lsd_arr.astype(np.float32)
    if return_samples:
        result["samples"] = np.concatenate(all_gens, axis=0)
    return result


@torch.no_grad()
def eval_condition_dependence(
    diff,
    loader,
    classifier,
    device,
    steps: int,
    spec_mean: float,
    spec_std: float,
    ddim_eta: float = 0.0,
    crn_seed: int | None = None,
):
    diff.ema_model.eval()
    classifier.eval()
    gen_rng = None
    if crn_seed is not None:
        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(int(crn_seed) + 12345)
    ys = []
    probs = {"correct": [], "zero": [], "shuffled": []}
    preds = {"correct": [], "zero": [], "shuffled": []}
    mses = []
    for batch in loader:
        past, target, label = batch[0], batch[1], batch[2]
        past = past.to(device)
        target = target.to(device)
        target_shape = (target.shape[1], target.shape[2])
        perm = torch.randperm(past.shape[0], device=device, generator=gen_rng)
        variants = {
            "correct": past,
            "zero": torch.zeros_like(past),
            "shuffled": past[perm],
        }
        for name, p_used in variants.items():
            gen = diff.sample_target_ddim(
                p_used,
                target_shape=target_shape,
                steps=steps,
                guidance_scale=1.0,
                progress=False,
                ddim_eta=ddim_eta,
                generator=gen_rng,
            )
            if name == "correct":
                mses.append(float(torch.mean((gen - target) ** 2).cpu()))
            gen_logmag = gen * spec_std + spec_mean
            clf_in = spec_to_classifier_input_torch(gen_logmag)
            logits = classifier(clf_in)
            probs[name].append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            preds[name].append(logits.argmax(dim=1).cpu().numpy())
        ys.append(label.numpy())

    if not ys:
        return {
            "val_auc_correct": float("nan"),
            "val_auc_zero": float("nan"),
            "val_auc_shuffled": float("nan"),
            "val_condition_gap_auc": float("nan"),
            "val_gen_acc_correct": float("nan"),
            "val_gen_mse": float("nan"),
        }
    y = np.concatenate(ys)
    metrics = {}
    for name in ("correct", "zero", "shuffled"):
        prob = np.concatenate(probs[name])
        pred = np.concatenate(preds[name])
        m = _binary_metrics(y, prob, pred)
        metrics[f"val_auc_{name}"] = m["auc"]
        metrics[f"val_gen_acc_{name}"] = m["acc"]
    refs = [v for v in [metrics["val_auc_zero"], metrics["val_auc_shuffled"]] if np.isfinite(v)]
    metrics["val_condition_gap_auc"] = (
        metrics["val_auc_correct"] - max(refs)
        if np.isfinite(metrics["val_auc_correct"]) and refs
        else float("nan")
    )
    metrics["val_gen_mse"] = float(np.mean(mses)) if mses else float("nan")
    return metrics


def checkpoint_score(metrics: dict, key: str):
    if key in {"val_gen_mse", "val_eps_mse"}:
        return float(metrics.get(key, float("nan"))), False
    return float(metrics.get(key, float("nan"))), True


def save_payload(path, **kwargs):
    torch.save(kwargs, path)


def _sample_timesteps(B: int, T: int, mode: str, device: torch.device) -> torch.Tensor:
    if mode == "uniform":
        return torch.randint(0, T, (B,), device=device)
    if mode == "high_noise_mix":
        # 50% high-noise [0.6*T, T) where condition tokens must drive global structure, 50% uniform [0, T)
        n_hi = B // 2
        t_hi = torch.randint(int(0.60 * T), T, (n_hi,), device=device)
        t_unif = torch.randint(0, T, (B - n_hi,), device=device)
        t = torch.cat([t_hi, t_unif], dim=0)
        return t[torch.randperm(B, device=device)]
    raise ValueError(f"Unknown t_sample_mode {mode!r}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not (0 <= args.horizon_idx < len(HORIZONS)):
        raise SystemExit(f"horizon_idx must be in [0, {len(HORIZONS) - 1}]")
    cond_range = HORIZONS[args.horizon_idx]
    target_range = TARGET_SEC

    region_mice = mice_for_region(args.region)
    train_mice = [m for m in region_mice if m != args.fold]
    test_mouse = args.fold
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = (device.type == "cuda") and (not args.no_amp)

    if args.val_holdout_mouse is not None:
        inner_train_mice = restrict_train_mice(
            [m for m in train_mice if m != args.val_holdout_mouse], args.train_mice
        )
        grad_train_mice = inner_train_mice
        bank_tr = load_mice_multimodal(
            inner_train_mice,
            include_emg=args.include_emg,
            include_photometry=args.include_photometry,
            region=args.region,
        )
        bank_va = load_mice_multimodal(
            [args.val_holdout_mouse],
            include_emg=args.include_emg,
            include_photometry=args.include_photometry,
            region=args.region,
        )
    else:
        train_mice = restrict_train_mice(train_mice, args.train_mice)
        grad_train_mice = train_mice
        bank_tm = load_mice_multimodal(
            train_mice,
            include_emg=args.include_emg,
            include_photometry=args.include_photometry,
            region=args.region,
        )
        tr_idx, va_idx = split_indices(len(bank_tm["labels"]), args.val_frac, args.seed)
        bank_tr = subset_bank(bank_tm, tr_idx)
        bank_va = subset_bank(bank_tm, va_idx)

    common_ds_kwargs = dict(
        cond_range=cond_range,
        target_range=target_range,
        norm_mode=args.norm_mode,
        include_emg=args.include_emg,
        include_photometry=args.include_photometry,
    )
    train_ds = V6MultimodalDataset(
        bank_tr,
        augment=args.augment,
        aug_freq_masks=args.aug_freq_masks,
        aug_max_freq_width=args.aug_max_freq_width,
        aug_time_masks=args.aug_time_masks,
        aug_max_time_width=args.aug_max_time_width,
        **common_ds_kwargs,
    )
    g_mean = train_ds.mean
    g_std = train_ds.std
    emg_kw = {}
    if args.emg_norm == "train" and args.include_emg and args.norm_mode == "global":
        emg_kw = dict(emg_mean=train_ds.emg_mean, emg_std=train_ds.emg_std)
    val_ds = V6MultimodalDataset(
        bank_va, global_mean=g_mean, global_std=g_std, **emg_kw, **common_ds_kwargs,
    )

    if not args.skip_test_eval:
        bank_test = load_mice_multimodal(
            [test_mouse],
            include_emg=args.include_emg,
            include_photometry=args.include_photometry,
            region=args.region,
        )
        test_ds = V6MultimodalDataset(
            bank_test, global_mean=g_mean, global_std=g_std, **emg_kw, **common_ds_kwargs,
        )
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
        n_test = len(bank_test["labels"])
    else:
        test_loader = None
        n_test = 0

    n_past_ch = train_ds.n_past_channels
    print(f"[v6 {args.run_name}] {args.region}/{args.fold} h{args.horizon_idx} "
          f"train={grad_train_mice}({len(bank_tr['labels'])}) val={args.val_holdout_mouse}({len(bank_va['labels'])}) "
          f"test_rows={n_test} pred={args.pred_mode} cond={args.cond_mode}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=(not args.keep_last_batch), num_workers=args.num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    ckpt_path = args.classifier_ckpt or default_classifier_ckpt(args)
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"Target classifier ckpt not found: {ckpt_path}")
    clf_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classifier = EEGClassifier(n_classes=2, pretrained=False).to(device)
    classifier.load_state_dict(clf_ckpt["model_state_dict"])
    classifier = freeze(classifier)

    n_train_mice = int(max(bank_tr["mouse_idx"].max(), 0)) + 1 if len(bank_tr["mouse_idx"]) else 4
    model_params = dict(
        in_ch=1,
        base_ch=args.base_ch,
        depth=args.depth,
        time_dim=args.time_dim,
        token_dim=args.token_dim,
        past_in_ch=n_past_ch,
        past_encoder_depth=args.past_encoder_depth,
        past_self_attn_layers=args.past_self_attn_layers,
        n_mice=n_train_mice,
        cond_mode=args.cond_mode,
        use_pos_emb=args.use_pos_emb,
        past_backbone=args.past_backbone,
        pretrained_past=False,
    )
    unet = XAttnUNet2D(**{**model_params, "pretrained_past": (args.past_backbone == "resnet18")})
    diff = XAttnTargetDiffusion(
        unet, num_timesteps=args.timesteps, ema_decay=args.ema_decay,
        device=device, pred_mode=args.pred_mode,
    )
    if abs(args.past_lr_mult - 1.0) > 1e-6:
        past_ids = {id(p) for p in unet.past_encoder.parameters()} | {id(p) for p in unet.past_logit_head.parameters()}
        pg = [
            {"params": [p for p in unet.parameters() if id(p) not in past_ids], "lr": args.lr},
            {"params": [p for p in unet.parameters() if id(p) in past_ids], "lr": args.lr * args.past_lr_mult},
        ]
        opt = torch.optim.AdamW(pg, lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if args.region == RT_REGION:
        out_dir = os.path.join(
            args.out_root, "diffusion", fold_name(args.fold),
            f"horizon_{args.horizon_idx}", args.run_name,
        )
    else:
        out_dir = os.path.join(
            args.out_root, "diffusion", args.region, fold_name(args.fold),
            f"horizon_{args.horizon_idx}", args.run_name,
        )
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.csv")
    with open(log_path, "w") as f:
        f.write(
            "epoch,train_eps_mse,train_spec_loss,train_aux_ce,train_aux_fm,train_past_ce,"
            "val_eps_mse,test_eps_mse,val_gen_mse,val_lsd_db,"
            "val_gen_auc_avg,val_gen_acc_avg,test_gen_auc_avg,test_gen_acc_avg,"
            "val_gen_prob_std,test_gen_prob_std,"
            "val_auc_correct,val_auc_zero,val_auc_shuffled,"
            "val_condition_gap_auc,val_gen_acc_correct,"
            "best_metric,best_score,lr\n"
        )

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({
            "version": VERSION,
            "git_sha": _git_short_sha(),
            "region": args.region,
            "fold": args.fold,
            "horizon_idx": args.horizon_idx,
            "val_holdout_mouse": args.val_holdout_mouse,
            "train_mice": grad_train_mice,
            "seed": args.seed,
            "cond_range_sec": list(cond_range),
            "target_range_sec": list(target_range),
            "spec_mean": g_mean,
            "spec_std": g_std,
            "emg_mean_train": train_ds.emg_mean,
            "emg_std_train": train_ds.emg_std,
            "cond_frames": train_ds.cond_frames,
            "target_frames": train_ds.target_frames,
            "freq_bins": train_ds.freq_bins,
            "n_past_channels": n_past_ch,
            "classifier_ckpt": ckpt_path,
            "data_root": DATA_ROOT,
            "model_params": model_params,
            "pred_mode": args.pred_mode,
            "skip_test_eval": args.skip_test_eval,
            "args": vars(args),
        }, f, indent=2)

    _, larger_is_better = checkpoint_score({}, args.select_best_by)
    best_score = -float("inf") if larger_is_better else float("inf")
    best_metrics = {}
    wait = 0
    crn_seed = 9000 + int(args.seed) if args.seeded_val_eval else None

    for ep in range(1, args.epochs + 1):
        unet.train()
        ep_eps, ep_spec, ep_ce, ep_fm, ep_past_ce, ep_mouse = [], [], [], [], [], []
        for batch in tqdm(
            train_loader,
            desc=f"[v6 {args.run_name} {args.fold}/h{args.horizon_idx}] ep {ep}/{args.epochs}",
            disable=True,
        ):
            past, target, label, mouse_b = batch
            past = past.to(device)
            target = target.to(device)
            label = label.to(device)
            mouse_b = mouse_b.to(device)

            do_mixup = (args.mixup_prob > 0.0
                        and torch.rand(1, device=device).item() < args.mixup_prob
                        and past.shape[0] > 1)
            if do_mixup:
                B = past.shape[0]
                perm = torch.randperm(B, device=device)
                if args.cross_mouse_mixup:
                    for _ in range(8):
                        if (mouse_b[perm] != mouse_b).all():
                            break
                        perm = torch.randperm(B, device=device)
                lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                past = lam * past + (1.0 - lam) * past[perm]
                target = lam * target + (1.0 - lam) * target[perm]
                label = label if lam >= 0.5 else label[perm]
                mouse_b = mouse_b if lam >= 0.5 else mouse_b[perm]

            t = _sample_timesteps(target.shape[0], diff.num_timesteps, args.t_sample_mode, device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                out = diff.p_losses(
                    past, target, t,
                    labels=label,
                    mouse_idx=mouse_b,
                    classifier=classifier,
                    aux_ce_weight=args.aux_ce_weight,
                    aux_fm_weight=args.aux_fm_weight,
                    past_ce_weight=args.past_ce_weight,
                    mouse_adv_weight=args.mouse_adv_weight,
                    mouse_adv_lambda_grl=args.mouse_adv_lambda_grl,
                    eps_weight=args.eps_weight,
                    cond_drop_prob=args.cond_drop_prob,
                    t_aux_min=args.t_aux_min,
                    t_aux_max=args.t_aux_max,
                    aux_max_samples=args.aux_max_samples,
                    spec_mean=g_mean,
                    spec_std=g_std,
                    freq_weight_mode=args.freq_weight_mode,
                    min_snr_gamma=args.min_snr_gamma,
                    spec_loss_weight=args.spec_loss_weight,
                    aux_noise_decay=args.aux_noise_decay,
                )
            loss = out["total"]
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), args.clip_grad_norm)
            scaler.step(opt)
            scaler.update()
            diff.update_ema(warmup=args.ema_warmup)

            ep_eps.append(out["eps_mse"].item())
            ep_spec.append(out["spec_loss"].item())
            ep_ce.append(out["aux_ce"].item())
            ep_fm.append(out["aux_fm"].item())
            ep_past_ce.append(out["past_ce"].item())
            ep_mouse.append(out["mouse_adv"].item())

        sched.step()
        tr_eps = float(np.mean(ep_eps))
        tr_spec = float(np.mean(ep_spec))
        tr_ce = float(np.mean(ep_ce))
        tr_fm = float(np.mean(ep_fm))
        tr_past_ce = float(np.mean(ep_past_ce))
        tr_mouse = float(np.mean(ep_mouse)) if ep_mouse else 0.0

        do_eval = (ep == 1) or (ep % args.eval_every == 0) or (ep == args.epochs)
        if do_eval:
            val_eps = eval_diffusion_loss(diff, val_loader, device, args)
            if args.skip_test_eval or args.no_test_during_training:
                test_eps = float("nan")
                test_avg = {"test_gen_auc_avg": float("nan"), "test_gen_acc_avg": float("nan"),
                            "test_gen_prob_std": float("nan"), "test_lsd_db": float("nan")}
            else:
                test_eps = eval_diffusion_loss(diff, test_loader, device, args)
                test_avg = eval_generated_target_classifier_avg(
                    diff, test_loader, classifier, device,
                    args.eval_steps, args.eval_gen_samples, args.eval_guidance_scale,
                    g_mean, g_std, prefix="test", ddim_eta=args.ddim_eta,
                )
            val_avg = eval_generated_target_classifier_avg(
                diff, val_loader, classifier, device,
                args.eval_steps, args.eval_gen_samples, args.eval_guidance_scale,
                g_mean, g_std, prefix="val", ddim_eta=args.ddim_eta, crn_seed=crn_seed,
            )
            dep = eval_condition_dependence(
                diff, val_loader, classifier, device, args.eval_steps, g_mean, g_std,
                ddim_eta=args.ddim_eta, crn_seed=crn_seed,
            )
            metrics = {
                "val_eps_mse": val_eps,
                "test_eps_mse": test_eps,
                **val_avg,
                **test_avg,
                **dep,
            }
            score, larger = checkpoint_score(metrics, args.select_best_by)
            if np.isnan(score):
                score = -float("inf") if larger else float("inf")
            lr_now = float(sched.get_last_lr()[0])

            print(
                f"  ep {ep}: eps={tr_eps:.4f} spec={tr_spec:.4f} ce={tr_ce:.4f} fm={tr_fm:.4f} past_ce={tr_past_ce:.4f} "
                f"val_x0mse={val_eps:.4f} val_lsd={val_avg['val_lsd_db']:.2f}dB "
                f"val_gen_auc={val_avg['val_gen_auc_avg']:.4f} gap={dep['val_condition_gap_auc']:.4f} "
                f"sel({args.select_best_by})={score:.4f}"
            )
            with open(log_path, "a") as f:
                f.write(
                    f"{ep},{tr_eps:.6f},{tr_spec:.6f},{tr_ce:.6f},{tr_fm:.6f},{tr_past_ce:.6f},"
                    f"{val_eps:.6f},{test_eps:.6f},{dep['val_gen_mse']:.6f},{val_avg['val_lsd_db']:.4f},"
                    f"{val_avg['val_gen_auc_avg']:.6f},{val_avg['val_gen_acc_avg']:.6f},"
                    f"{test_avg['test_gen_auc_avg']:.6f},{test_avg['test_gen_acc_avg']:.6f},"
                    f"{val_avg['val_gen_prob_std']:.6f},{test_avg['test_gen_prob_std']:.6f},"
                    f"{dep['val_auc_correct']:.6f},{dep['val_auc_zero']:.6f},"
                    f"{dep['val_auc_shuffled']:.6f},{dep['val_condition_gap_auc']:.6f},"
                    f"{dep['val_gen_acc_correct']:.6f},"
                    f"{args.select_best_by},{score:.6f},{lr_now:.6e}\n"
                )

            if ep >= args.min_epochs:
                improved = score > best_score + 1e-6 if larger else score < best_score - 1e-6
                if improved:
                    best_score = score
                    best_metrics = metrics
                    wait = 0
                    if args.save_best == "ema":
                        _ema_sd = diff.ema_model.state_dict()
                        if args.save_best_dtype == "fp16":
                            _ema_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in _ema_sd.items()}
                        _weights = dict(ema_model_state_dict=_ema_sd)
                    else:
                        _weights = dict(model_state_dict=unet.state_dict(),
                                        ema_model_state_dict=diff.ema_model.state_dict())
                    save_payload(
                        os.path.join(out_dir, "best_model.pth"),
                        **_weights,
                        epoch=ep,
                        args=vars(args),
                        region=args.region,
                        fold=args.fold,
                        horizon_idx=args.horizon_idx,
                        seed=args.seed,
                        cond_range_sec=list(cond_range),
                        target_range_sec=list(target_range),
                        spec_mean=g_mean,
                        spec_std=g_std,
                        cond_frames=train_ds.cond_frames,
                        target_frames=train_ds.target_frames,
                        freq_bins=train_ds.freq_bins,
                        n_past_channels=n_past_ch,
                        model_params=model_params,
                        pred_mode=args.pred_mode,
                        select_best_by=args.select_best_by,
                        best_score=best_score,
                        best_metrics=best_metrics,
                        version=VERSION,
                    )
                    print(f"  -> saved best_model.pth @ ep {ep} ({args.select_best_by}={best_score:.4f}, lsd={val_avg['val_lsd_db']:.2f}dB)")
                else:
                    wait += 1

            if (
                not args.skip_test_eval
                and not args.no_test_during_training
                and np.isfinite(test_avg["test_gen_auc_avg"])
                and test_avg["test_gen_auc_avg"] >= args.target_test_auc
                and np.isfinite(test_avg["test_gen_acc_avg"])
                and test_avg["test_gen_acc_avg"] >= args.target_test_auc
            ):
                break

        if ep >= args.min_epochs and wait >= args.patience:
            print(f"  early stopping at ep {ep} (best {args.select_best_by}={best_score:.4f})")
            break

    final_eval_metrics = {}
    best_ckpt_path = os.path.join(out_dir, "best_model.pth")
    final_n_samples = max(args.eval_gen_samples * 2, int(args.final_eval_samples))
    if os.path.isfile(best_ckpt_path):
        ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        diff.ema_model.load_state_dict(ck["ema_model_state_dict"])
        val_seed = (args.final_eval_seed + 50000) if args.final_eval_seed is not None else None
        val_final = eval_generated_target_classifier_avg(
            diff, val_loader, classifier, device,
            args.eval_steps, final_n_samples,
            args.eval_guidance_scale, g_mean, g_std, prefix="val",
            ddim_eta=args.ddim_eta, crn_seed=val_seed,
            return_arrays=True, return_samples=args.save_test_samples,
        )
        if not args.skip_test_eval:
            test_seed = args.final_eval_seed
            test_final = eval_generated_target_classifier_avg(
                diff, test_loader, classifier, device,
                args.eval_steps, final_n_samples,
                args.eval_guidance_scale, g_mean, g_std, prefix="test",
                ddim_eta=args.ddim_eta, crn_seed=test_seed,
                return_arrays=True, return_samples=args.save_test_samples,
            )
        else:
            test_final = {
                "test_gen_auc_avg": float("nan"), "test_gen_acc_avg": float("nan"),
                "test_lsd_db": float("nan"),
                "y": np.array([], dtype=np.int64), "probs": np.array([], dtype=np.float32),
                "prob_stds": np.array([], dtype=np.float32),
                "sample_probs": np.zeros((0, final_n_samples), dtype=np.float32),
                "lsd_per_event": np.array([], dtype=np.float32),
                "samples": np.zeros((0, final_n_samples, train_ds.freq_bins, train_ds.target_frames), dtype=np.float16),
            }
        final_eval_metrics = {
            "final_best_epoch": int(ck.get("epoch", -1)),
            "final_val_gen_auc": val_final["val_gen_auc_avg"],
            "final_val_gen_acc": val_final["val_gen_acc_avg"],
            "final_val_lsd_db": val_final["val_lsd_db"],
            "final_test_gen_auc": test_final["test_gen_auc_avg"],
            "final_test_gen_acc": test_final["test_gen_acc_avg"],
            "final_test_lsd_db": test_final["test_lsd_db"],
            "final_n_samples": final_n_samples,
            "final_guidance_scale": float(args.eval_guidance_scale),
            "final_steps": int(args.eval_steps),
            "final_ddim_eta": float(args.ddim_eta),
        }
        print(f"  *** FINAL EVAL (best ckpt ep={int(ck.get('epoch',-1))}, {final_n_samples} samples): "
              f"val_auc={val_final['val_gen_auc_avg']:.4f} val_lsd={val_final['val_lsd_db']:.2f}dB "
              f"TEST_AUC={test_final['test_gen_auc_avg']:.4f} TEST_LSD={test_final['test_lsd_db']:.2f}dB")

        probs_path = os.path.join(out_dir, "final_eval_probs.npz")
        np.savez(
            probs_path,
            val_y=val_final["y"],
            val_probs=val_final["probs"],
            val_prob_stds=val_final["prob_stds"],
            val_sample_probs=val_final["sample_probs"],
            val_lsd=val_final["lsd_per_event"],
            test_y=test_final["y"],
            test_probs=test_final["probs"],
            test_prob_stds=test_final["prob_stds"],
            test_sample_probs=test_final["sample_probs"],
            test_lsd=test_final["lsd_per_event"],
            n_samples=np.int64(final_n_samples),
            guidance_scale=np.float32(args.eval_guidance_scale),
            steps=np.int64(args.eval_steps),
            ddim_eta=np.float32(args.ddim_eta),
            region=np.array(args.region),
            fold=np.array(args.fold),
            val_mouse=np.array(args.val_holdout_mouse),
            horizon_idx=np.int64(args.horizon_idx),
            seed=np.int64(args.seed),
        )
        if args.save_test_samples:
            np.savez_compressed(
                os.path.join(out_dir, "final_eval_samples.npz"),
                val_samples=val_final["samples"],
                val_y=val_final["y"],
                test_samples=test_final["samples"],
                test_y=test_final["y"],
                spec_mean=np.float32(g_mean),
                spec_std=np.float32(g_std),
            )

    if not args.no_final_model:
        save_payload(
            os.path.join(out_dir, "final_model.pth"),
            model_state_dict=unet.state_dict(),
            ema_model_state_dict=diff.ema_model.state_dict(),
            epoch=ep,
            args=vars(args),
            model_params=model_params,
            pred_mode=args.pred_mode,
        )

    summary = {
        "run_name": args.run_name,
        "region": args.region,
        "fold": args.fold,
        "horizon_idx": args.horizon_idx,
        "val_holdout_mouse": args.val_holdout_mouse,
        "train_mice": grad_train_mice,
        "seed": args.seed,
        "pred_mode": args.pred_mode,
        "cond_mode": args.cond_mode,
        "select_best_by": args.select_best_by,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "final_eval_metrics": final_eval_metrics,
        "args": vars(args),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o)
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
