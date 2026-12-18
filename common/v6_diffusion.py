"""v6_diffusion.py

Cross-attention conditional diffusion for spectrogram forecasting.

Key design choices vs. v5 (common/conditional_diffusion.py):

1.  Past encoder produces a SEQUENCE of spatial tokens [B, N, D] instead of a
    pooled FiLM vector. This preserves time-frequency structure of the past
    window, which the v5 condition_gap diagnostic showed was being squashed.

2.  Each UNet block does cross-attention from spatial target features to past
    tokens. The conditioning is forced through every level of the denoiser.

3.  Optional auxiliary classification head on past tokens (training-only)
    pushes the past encoder to produce class-discriminative features. This
    head is unused at inference - it just shapes representations.

4.  Inference is strictly label-free. Class label is never an input. We rely
    on classifier-free guidance (condition dropout during training, scale
    amplification during sampling) to amplify the past signal.

5.  Optional extra past channels: emg spectrogram + photometry envelope, all
    stacked along the spectrogram channel dim of the past encoder. EEG only
    is the default; multimodal is a flag.

Inference signature: model(x_target_noisy, t, past_spec)
  - past_spec shape: [B, C_past, F, T_cond] (C_past in {1, 2, 3})
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .diffusion import cosine_beta_schedule


# =============================================================================
# Building blocks
# =============================================================================


class GradientReversal(torch.autograd.Function):
    """Gradient-reversal layer for domain-adversarial training (DANN).

    Forward: identity. Backward: multiplies grad by ``-lambda``.
    """

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return GradientReversal.apply(x, lambda_)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim * 4)
        self.linear2 = nn.Linear(dim * 4, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        emb = self.linear1(emb)
        emb = F.gelu(emb)
        return self.linear2(emb)


def _make_2d_sincos_pos_emb(
    h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Scale-normalized 2D (freq, time) sinusoidal positional encoding [1, h*w, dim]."""
    half = dim // 2
    quarter = max(1, half // 2)
    omega = torch.exp(
        torch.arange(quarter, device=device, dtype=torch.float32)
        * -(math.log(100.0) / max(quarter - 1, 1))
    )
    fy = torch.linspace(0.0, 1.0, steps=h, device=device, dtype=torch.float32)
    tx = torch.linspace(0.0, 1.0, steps=w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(fy, tx, indexing="ij")
    ey = gy.reshape(-1, 1) * (omega[None, :] * math.pi * 2.0)
    ex = gx.reshape(-1, 1) * (omega[None, :] * math.pi * 2.0)
    pos = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    if pos.shape[-1] < dim:
        pos = F.pad(pos, (0, dim - pos.shape[-1]))
    elif pos.shape[-1] > dim:
        pos = pos[:, :dim]
    return pos.unsqueeze(0).to(dtype=dtype)


class PastTokenEncoder(nn.Module):
    """Encode past spectrogram(s) into a sequence of spatial tokens.

    Output: [B, N, token_dim]. The token grid covers the down-sampled past
    spectrogram, so each token corresponds to a (freq-band, time-segment)
    region of the past window.
    """

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 32,
        token_dim: int = 256,
        depth: int = 3,
        n_self_attn_layers: int = 2,
        n_heads: int = 4,
        use_pos_emb: bool = False,
    ):
        super().__init__()
        self.use_pos_emb = use_pos_emb
        layers = []
        c = base_ch
        layers.append(nn.Conv2d(in_ch, c, 3, padding=1))
        layers.append(nn.GroupNorm(8, c))
        layers.append(nn.GELU())
        for _ in range(depth):
            c_next = min(c * 2, token_dim)
            layers.append(nn.Conv2d(c, c_next, 3, stride=2, padding=1))
            layers.append(nn.GroupNorm(min(8, c_next), c_next))
            layers.append(nn.GELU())
            c = c_next
        layers.append(nn.Conv2d(c, token_dim, 1))
        self.net = nn.Sequential(*layers)
        self.token_dim = token_dim

        self.self_attn_blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(token_dim),
                "attn": nn.MultiheadAttention(token_dim, n_heads, batch_first=True),
                "ln2": nn.LayerNorm(token_dim),
                "mlp": nn.Sequential(
                    nn.Linear(token_dim, token_dim * 2),
                    nn.GELU(),
                    nn.Linear(token_dim * 2, token_dim),
                ),
            })
            for _ in range(n_self_attn_layers)
        ])

    def forward(self, past_spec: torch.Tensor) -> torch.Tensor:
        if past_spec.dim() == 3:
            past_spec = past_spec.unsqueeze(1)
        h = self.net(past_spec)
        B, D, H, W = h.shape
        tokens = h.view(B, D, H * W).transpose(1, 2)
        if self.use_pos_emb:
            tokens = tokens + _make_2d_sincos_pos_emb(H, W, D, tokens.device, tokens.dtype)
        for blk in self.self_attn_blocks:
            x = blk["ln1"](tokens)
            a, _ = blk["attn"](x, x, x)
            tokens = tokens + a
            x = blk["ln2"](tokens)
            tokens = tokens + blk["mlp"](x)
        return tokens


class ResNetPastTokenEncoder(nn.Module):
    """Backbone-matched ResNet18 spatial token encoder for 3-s preictal spectrograms.

    Uses the exact same per-event per-channel min-max 224x224 normalization and ResNet18
    stem..layer4 trunk as Direct ResNet18 (EEGClassifier / MMClassifier), projecting the
    7x7 spatial feature grid into [B, 49, token_dim] tokens while keeping null-dropped
    CFG inputs strictly zero.
    """

    def __init__(
        self,
        in_ch: int = 1,
        token_dim: int = 256,
        n_self_attn_layers: int = 1,
        n_heads: int = 4,
        use_pos_emb: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        from torchvision import models
        self.in_ch = int(in_ch)
        self.token_dim = int(token_dim)
        self.use_pos_emb = use_pos_emb

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        if self.in_ch == 1:
            self.conv1 = resnet.conv1  # 3-ch repeated grayscale, identical to EEGClassifier
        else:
            self.conv1 = nn.Conv2d(self.in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    gray = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
                    self.conv1.weight.data = gray.repeat(1, self.in_ch, 1, 1) / float(self.in_ch)

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.proj = nn.Sequential(
            nn.Conv2d(512, token_dim, kernel_size=1),
            nn.GroupNorm(8, token_dim),
            nn.GELU(),
            nn.Dropout2d(0.15),
        )
        self.null_token = nn.Parameter(torch.zeros(1, 49, token_dim))
        self.self_attn_blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(token_dim),
                "attn": nn.MultiheadAttention(token_dim, n_heads, batch_first=True),
                "ln2": nn.LayerNorm(token_dim),
                "mlp": nn.Sequential(
                    nn.Linear(token_dim, token_dim * 2),
                    nn.GELU(),
                    nn.Linear(token_dim * 2, token_dim),
                ),
            })
            for _ in range(n_self_attn_layers)
        ])

    def forward(self, past_spec: torch.Tensor) -> torch.Tensor:
        if past_spec.dim() == 3:
            past_spec = past_spec.unsqueeze(1)
        B, C, H, W = past_spec.shape
        flat = past_spec.float().view(B, C, -1)
        is_null = (flat.abs().amax(dim=(1, 2)) < 1e-6)
        mn = flat.min(dim=-1, keepdim=True).values.view(B, C, 1, 1)
        mx = flat.max(dim=-1, keepdim=True).values.view(B, C, 1, 1)
        span = (mx - mn).clamp(min=1e-6)
        x_norm = ((past_spec.float() - mn) / span).clamp(0.0, 1.0)
        x_img = F.interpolate(x_norm, size=(224, 224), mode="bilinear", align_corners=False)
        if self.in_ch == 1:
            x_img = x_img.repeat(1, 3, 1, 1)
        x_img = x_img.to(dtype=past_spec.dtype)

        h = self.conv1(x_img)
        h = self.bn1(h)
        h = self.relu(h)
        h = self.maxpool(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.proj(h)  # [B, D, 7, 7]
        _, D, Gh, Gw = h.shape
        tokens = h.view(B, D, Gh * Gw).transpose(1, 2)
        if is_null.any():
            null_tok = self.null_token.expand(B, -1, -1).to(dtype=tokens.dtype)
            tokens = torch.where(is_null[:, None, None], null_tok, tokens)
        if self.use_pos_emb:
            tokens = tokens + _make_2d_sincos_pos_emb(Gh, Gw, D, tokens.device, tokens.dtype)
        for blk in self.self_attn_blocks:
            x = blk["ln1"](tokens)
            a, _ = blk["attn"](x, x, x)
            tokens = tokens + a
            x = blk["ln2"](tokens)
            tokens = tokens + blk["mlp"](x)
        return tokens


class XAttnFiLMConvBlock(nn.Module):
    """Conv residual block with FiLM(time), optional FiLM(cond), and cross-attention to past tokens."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        token_dim: int,
        n_heads: int = 4,
        use_xattn: bool = True,
        use_cond_film: bool = False,
        use_pos_emb: bool = False,
    ):
        super().__init__()
        self.use_xattn = use_xattn
        self.use_cond_film = use_cond_film
        self.use_pos_emb = use_pos_emb
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.time_emb = nn.Linear(time_dim, out_ch * 2)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        if use_xattn:
            self.xattn_norm = nn.GroupNorm(8, out_ch)
            self.q_proj = nn.Linear(out_ch, out_ch)
            self.kv_proj = nn.Linear(token_dim, out_ch * 2)
            self.xattn = nn.MultiheadAttention(out_ch, n_heads, batch_first=True)
            self.xattn_out = nn.Linear(out_ch, out_ch)
            # Gate starts >0 so cross-attention contributes from epoch 1.
            self.xattn_gate = nn.Parameter(torch.full((1,), 0.5))
        if use_cond_film:
            self.cond_emb = nn.Linear(token_dim, out_ch * 2)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        past_tokens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.gelu(h)

        film = self.time_emb(t_emb)[:, :, None, None]
        scale, shift = film.chunk(2, dim=1)
        if self.use_cond_film and past_tokens is not None:
            c_scale, c_shift = self.cond_emb(past_tokens.mean(dim=1))[:, :, None, None].chunk(2, dim=1)
            scale = scale + c_scale
            shift = shift + c_shift
        h = h * (1 + scale) + shift

        h = self.conv2(h)
        h = self.norm2(h)
        h = F.gelu(h)
        h = h + self.shortcut(x)

        if self.use_xattn and past_tokens is not None:
            B, C, H, W = h.shape
            q_in = self.xattn_norm(h).view(B, C, H * W).transpose(1, 2)
            if self.use_pos_emb:
                q_in = q_in + _make_2d_sincos_pos_emb(H, W, C, q_in.device, q_in.dtype)
            q = self.q_proj(q_in)
            kv = self.kv_proj(past_tokens)
            k, v = kv.chunk(2, dim=-1)
            a, _ = self.xattn(q, k, v)
            a = self.xattn_out(a)
            # tanh keeps the gate in (-1, 1); init=0.5 -> ~0.46 from epoch 1.
            gate = torch.tanh(self.xattn_gate)
            h = h + gate * a.transpose(1, 2).view(B, C, H, W)
        return h


class XAttnUNet2D(nn.Module):
    """UNet denoiser for target spectrogram with past cross-attention."""

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 64,
        depth: int = 4,
        time_dim: int = 256,
        token_dim: int = 256,
        past_in_ch: int = 1,
        past_encoder_depth: int = 3,
        past_self_attn_layers: int = 2,
        n_mice: int = 4,
        cond_mode: str = "xattn",
        use_pos_emb: bool = False,
        past_backbone: str = "conv",
        pretrained_past: bool = False,
    ):
        super().__init__()
        if cond_mode not in ("xattn", "xattn_film", "film", "concat"):
            raise ValueError(f"Unknown cond_mode {cond_mode!r}")
        if past_backbone not in ("conv", "resnet18"):
            raise ValueError(f"Unknown past_backbone {past_backbone!r}")
        self.cond_mode = cond_mode
        self.use_pos_emb = use_pos_emb
        self.past_backbone = past_backbone
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.depth = depth
        self.time_dim = time_dim
        self.token_dim = token_dim
        self.past_in_ch = past_in_ch
        self.n_mice = n_mice

        self.time_embed = TimeEmbedding(time_dim)
        if past_backbone == "resnet18":
            self.past_encoder = ResNetPastTokenEncoder(
                in_ch=past_in_ch,
                token_dim=token_dim,
                n_self_attn_layers=max(1, past_self_attn_layers - 1),
                use_pos_emb=use_pos_emb,
                pretrained=pretrained_past,
            )
        else:
            self.past_encoder = PastTokenEncoder(
                in_ch=past_in_ch,
                base_ch=max(base_ch // 2, 16),
                token_dim=token_dim,
                depth=past_encoder_depth,
                n_self_attn_layers=past_self_attn_layers,
                use_pos_emb=use_pos_emb,
            )

        chs = [base_ch * (2 ** i) for i in range(depth)]
        init_in = in_ch + (past_in_ch if cond_mode == "concat" else 0)
        self.init_conv = nn.Conv2d(init_in, base_ch, 3, padding=1)
        blk_kw = dict(
            use_xattn=(cond_mode in ("xattn", "xattn_film")),
            use_cond_film=(cond_mode in ("film", "xattn_film")),
            use_pos_emb=use_pos_emb,
        )

        self.downs = nn.ModuleList()
        prev = base_ch
        for c in chs:
            self.downs.append(XAttnFiLMConvBlock(prev, c, time_dim, token_dim, **blk_kw))
            prev = c

        self.mid = XAttnFiLMConvBlock(prev, prev, time_dim, token_dim, **blk_kw)
        self.mid_self_attn = nn.MultiheadAttention(prev, num_heads=8, batch_first=True)

        self.ups = nn.ModuleList()
        for c in reversed(chs):
            self.ups.append(nn.ConvTranspose2d(prev, c, 2, 2))
            self.ups.append(XAttnFiLMConvBlock(c * 2, c, time_dim, token_dim, **blk_kw))
            prev = c

        self.final = nn.Sequential(
            nn.GroupNorm(8, prev),
            nn.GELU(),
            nn.Conv2d(prev, 1, 1),
        )

        self.past_logit_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, 2),
        )
        # Mouse-domain head: predicts which training mouse produced this past.
        # We attach it via gradient reversal so the past encoder is pushed
        # toward mouse-id-invariant representations (DANN-style).
        self.mouse_logit_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, max(2, n_mice)),
        )

    def encode_past(self, past_spec: torch.Tensor) -> torch.Tensor:
        return self.past_encoder(past_spec)

    def past_logits(self, past_tokens: torch.Tensor) -> torch.Tensor:
        pooled = past_tokens.mean(dim=1)
        return self.past_logit_head(pooled)

    def mouse_logits(self, past_tokens: torch.Tensor, lambda_grl: float = 1.0) -> torch.Tensor:
        pooled = past_tokens.mean(dim=1)
        pooled = grad_reverse(pooled, lambda_grl)
        return self.mouse_logit_head(pooled)

    def forward(
        self,
        x_target: torch.Tensor,
        t: torch.Tensor,
        past_spec: Optional[torch.Tensor],
        past_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        if self.cond_mode == "concat":
            if past_spec is None:
                raise ValueError("cond_mode='concat' requires past_spec in forward()")
            if past_spec.dim() == 3:
                past_spec = past_spec.unsqueeze(1)
            x = self.init_conv(torch.cat([x_target, past_spec.to(x_target.dtype)], dim=1))
            past_tokens = None
        else:
            if past_tokens is None and past_spec is not None:
                past_tokens = self.encode_past(past_spec)
            x = self.init_conv(x_target)

        skips = []
        for down in self.downs:
            x = down(x, t_emb, past_tokens)
            skips.append(x)
            x = F.avg_pool2d(x, 2)

        B, C, H, W = x.shape
        x_flat = x.view(B, C, H * W).transpose(1, 2)
        x_att, _ = self.mid_self_attn(x_flat, x_flat, x_flat)
        x = x + x_att.transpose(1, 2).view(B, C, H, W)
        x = self.mid(x, t_emb, past_tokens)

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skips.pop()
            h, w = skip.shape[2:]
            dh, dw = h - x.shape[2], w - x.shape[3]
            if dh or dw:
                x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
            x = torch.cat([x, skip], dim=1)
            x = self.ups[i + 1](x, t_emb, past_tokens)

        return self.final(x)


# =============================================================================
# Diffusion wrapper
# =============================================================================


class XAttnTargetDiffusion:
    """DDPM training + DDIM target-only sampling with cross-attention past."""

    def __init__(
        self,
        model: XAttnUNet2D,
        num_timesteps: int = 1000,
        ema_decay: float = 0.995,
        device: torch.device = None,
        pred_mode: str = "eps",
    ):
        if pred_mode not in ("eps", "v", "x0"):
            raise ValueError(f"Unknown pred_mode {pred_mode!r}")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.num_timesteps = num_timesteps
        self.pred_mode = pred_mode

        self.betas = cosine_beta_schedule(num_timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.ema_decay = ema_decay
        self.ema_step = 0
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update_ema(self, warmup: bool = False):
        self.ema_step += 1
        decay = (
            min(self.ema_decay, (1.0 + self.ema_step) / (10.0 + self.ema_step))
            if warmup else self.ema_decay
        )
        with torch.no_grad():
            for ep, p in zip(self.ema_model.parameters(), self.model.parameters()):
                ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
            for eb, b in zip(self.ema_model.buffers(), self.model.buffers()):
                eb.copy_(b)

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        a = self.alphas_cumprod[t][:, None, None, None]
        x_noisy = torch.sqrt(a) * x_start + torch.sqrt(1.0 - a) * noise
        return x_noisy, noise

    @staticmethod
    def apply_condition_dropout(
        past_spec: torch.Tensor,
        cond_drop_prob: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly null the past condition for CFG. Returns past_used, keep_mask."""
        B = past_spec.shape[0]
        keep = torch.ones(B, device=past_spec.device, dtype=torch.bool)
        if cond_drop_prob <= 0.0:
            return past_spec, keep
        drop = torch.rand(B, device=past_spec.device) < cond_drop_prob
        if not drop.any():
            return past_spec, keep
        keep = ~drop
        past_used = past_spec.clone()
        past_used[drop] = 0.0
        return past_used, keep

    def _freq_weights(self, F_dim: int, mode: str, device: torch.device) -> torch.Tensor:
        if mode == "low_heavy":
            return torch.linspace(2.0, 0.5, F_dim, device=device).view(1, 1, -1, 1)
        if mode == "uniform":
            return torch.ones((1, 1, F_dim, 1), device=device)
        if mode == "swd_harmonic":
            w = torch.ones(F_dim, device=device)
            hi = min(F_dim, 19)  # bins 3..18 (~6..36 Hz: SWD fundamental + spike harmonics)
            if hi > 3:
                w[3:hi] = 1.5
            w = w / w.mean()
            return w.view(1, 1, -1, 1)
        raise ValueError(f"Unknown freq_weight_mode {mode!r}")

    def _decode_prediction(
        self, x_noisy: torch.Tensor, raw_out: torch.Tensor, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw U-Net output into (x0_raw, eps_raw) according to self.pred_mode."""
        sqrt_a = torch.sqrt(a)
        sqrt_one_minus_a = torch.sqrt((1.0 - a).clamp(min=1e-8))
        if self.pred_mode == "eps":
            pred_eps = raw_out
            x0_hat = (x_noisy - sqrt_one_minus_a * pred_eps) / sqrt_a.clamp(min=1e-6)
        elif self.pred_mode == "v":
            pred_v = raw_out
            x0_hat = sqrt_a * x_noisy - sqrt_one_minus_a * pred_v
            pred_eps = sqrt_one_minus_a * x_noisy + sqrt_a * pred_v
        else:  # "x0"
            x0_hat = raw_out
            pred_eps = (x_noisy - sqrt_a * x0_hat) / sqrt_one_minus_a
        return x0_hat, pred_eps

    def p_losses(
        self,
        past_spec: torch.Tensor,
        target_spec: torch.Tensor,
        t: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mouse_idx: Optional[torch.Tensor] = None,
        classifier: Optional[nn.Module] = None,
        aux_ce_weight: float = 0.0,
        aux_fm_weight: float = 0.0,
        past_ce_weight: float = 0.0,
        mouse_adv_weight: float = 0.0,
        mouse_adv_lambda_grl: float = 1.0,
        eps_weight: float = 1.0,
        cond_drop_prob: float = 0.0,
        t_aux_min: int = 50,
        t_aux_max: int = 950,
        aux_max_samples: Optional[int] = None,
        spec_mean: Optional[float] = None,
        spec_std: Optional[float] = None,
        freq_weighted: bool = True,
        freq_weight_mode: str = "low_heavy",
        min_snr_gamma: float = 0.0,
        spec_loss_weight: float = 0.0,
        aux_noise_decay: bool = False,
    ) -> dict:
        """Return dict of loss components; 'total' is the weighted sum."""
        if past_spec.dim() == 3:
            past_spec = past_spec.unsqueeze(1)
        x_start = target_spec.unsqueeze(1)
        x_noisy, noise = self.q_sample(x_start, t)

        if self.model.training:
            past_used, cond_keep = self.apply_condition_dropout(past_spec, cond_drop_prob)
        else:
            past_used = past_spec
            cond_keep = torch.ones(past_spec.shape[0], device=past_spec.device, dtype=torch.bool)

        past_tokens = self.model.encode_past(past_used)
        raw_out = self.model(x_noisy, t, past_spec=past_used, past_tokens=past_tokens)
        a = self.alphas_cumprod[t][:, None, None, None]
        x0_raw, pred_noise = self._decode_prediction(x_noisy, raw_out, a)

        if self.pred_mode == "eps":
            target_reg = noise
            pred_reg = raw_out
        elif self.pred_mode == "v":
            target_reg = torch.sqrt(a) * noise - torch.sqrt(1.0 - a) * x_start
            pred_reg = raw_out
        else:  # "x0"
            target_reg = x_start
            pred_reg = raw_out

        mse = F.mse_loss(pred_reg, target_reg, reduction="none")
        if freq_weighted:
            w = self._freq_weights(target_spec.shape[1], freq_weight_mode, target_spec.device)
            mse = mse * w
        per_sample_mse = mse.mean(dim=(1, 2, 3))
        if min_snr_gamma > 0.0:
            snr = (a.view(-1) / (1.0 - a.view(-1)).clamp(min=1e-6))
            if self.pred_mode == "eps":
                snr_w = torch.clamp(snr, max=min_snr_gamma) / snr.clamp(min=1e-6)
            elif self.pred_mode == "v":
                snr_w = torch.clamp(snr, max=min_snr_gamma) / (snr + 1.0)
            else:  # "x0"
                snr_w = torch.clamp(snr, max=min_snr_gamma) / float(min_snr_gamma)
            per_sample_mse = per_sample_mse * snr_w
        eps_mse = per_sample_mse.mean()

        zero = torch.tensor(0.0, device=target_spec.device)
        out = {
            "eps_mse": eps_mse,
            "spec_loss": zero.clone(),
            "aux_ce": zero.clone(),
            "aux_fm": zero.clone(),
            "past_ce": zero.clone(),
            "mouse_adv": zero.clone(),
        }

        if spec_loss_weight > 0.0:
            # Manifold-preserving spectral + envelope anchor on x0_hat for BOTH cond and uncond paths
            x0_c = torch.clamp(x0_raw, -3.5, 3.5)
            l_pix = F.smooth_l1_loss(x0_c, x_start, beta=0.25)
            l_freq = F.smooth_l1_loss(x0_c.mean(dim=-1), x_start.mean(dim=-1), beta=0.15)
            l_env = F.smooth_l1_loss(x0_c.mean(dim=-2), x_start.mean(dim=-2), beta=0.15)
            out["spec_loss"] = l_pix + 1.5 * l_freq + 0.5 * l_env

        use_past_ce = past_ce_weight > 0.0 and labels is not None
        if use_past_ce:
            past_logits = self.model.past_logits(past_tokens[cond_keep]) if cond_keep.any() else None
            if past_logits is not None and past_logits.shape[0] > 0:
                out["past_ce"] = F.cross_entropy(past_logits, labels[cond_keep])

        use_mouse_adv = mouse_adv_weight > 0.0 and mouse_idx is not None
        if use_mouse_adv and cond_keep.any():
            mouse_logits = self.model.mouse_logits(past_tokens[cond_keep], mouse_adv_lambda_grl)
            out["mouse_adv"] = F.cross_entropy(mouse_logits, mouse_idx[cond_keep])

        use_ce = (classifier is not None) and (aux_ce_weight > 0.0) and (labels is not None)
        use_fm = (classifier is not None) and (aux_fm_weight > 0.0)
        if use_ce or use_fm:
            x0_hat = torch.clamp(x0_raw, -3.0, 3.0)

            sel = (t >= t_aux_min) & (t <= t_aux_max) & cond_keep
            if sel.any():
                sel_idx = sel.nonzero(as_tuple=False).squeeze(1)
                if aux_max_samples is not None and aux_max_samples > 0 and sel_idx.numel() > aux_max_samples:
                    perm = torch.randperm(sel_idx.numel(), device=sel_idx.device)[:aux_max_samples]
                    sel_idx = sel_idx[perm]

                x0_gen = x0_hat[sel_idx].squeeze(1)
                x0_real = x_start[sel_idx].squeeze(1)

                if spec_mean is not None and spec_std is not None:
                    x0_gen = x0_gen * spec_std + spec_mean
                    x0_real = x0_real * spec_std + spec_mean

                from .spectrogram import spec_to_classifier_input_torch
                clf_gen = spec_to_classifier_input_torch(x0_gen)
                clf_real = spec_to_classifier_input_torch(x0_real)

                t_weight = (1.0 - a[sel_idx].view(-1)).clamp(min=0.05) if aux_noise_decay else None

                if use_ce:
                    logits = classifier(clf_gen)
                    if t_weight is not None:
                        ce_vec = F.cross_entropy(logits, labels[sel_idx], reduction="none")
                        out["aux_ce"] = (ce_vec * t_weight).mean()
                    else:
                        out["aux_ce"] = F.cross_entropy(logits, labels[sel_idx])

                if use_fm:
                    f_gen = classifier.encode(clf_gen)
                    with torch.no_grad():
                        f_real = classifier.encode(clf_real)
                    if t_weight is not None:
                        fm_vec = F.mse_loss(f_gen, f_real, reduction="none").mean(dim=1)
                        out["aux_fm"] = (fm_vec * t_weight).mean()
                    else:
                        out["aux_fm"] = F.mse_loss(f_gen, f_real)

        out["total"] = (
            eps_weight * eps_mse
            + spec_loss_weight * out["spec_loss"]
            + aux_ce_weight * out["aux_ce"]
            + aux_fm_weight * out["aux_fm"]
            + past_ce_weight * out["past_ce"]
            + mouse_adv_weight * out["mouse_adv"]
        )
        return out

    @torch.no_grad()
    def sample_target_ddim(
        self,
        past_spec: torch.Tensor,
        target_shape: tuple[int, int],
        steps: int = 100,
        guidance_scale: float = 1.0,
        progress: bool = True,
        ddim_eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate target spectrogram from past condition only."""
        self.ema_model.eval()
        if past_spec.dim() == 3:
            past_spec = past_spec.unsqueeze(1)
        B = past_spec.shape[0]
        F_dim, T_target = target_shape
        x = torch.randn((B, 1, F_dim, T_target), device=past_spec.device, generator=generator)
        past_spec = past_spec.to(self.device)
        null_past = torch.zeros_like(past_spec)

        cond_tokens = self.ema_model.encode_past(past_spec)
        uncond_tokens = self.ema_model.encode_past(null_past) if guidance_scale != 1.0 else None

        step = max(1, self.num_timesteps // steps)
        seq = list(range(0, self.num_timesteps, step))
        seq_next = [-1] + list(seq[:-1])

        iterator = zip(reversed(seq), reversed(seq_next))
        if progress:
            iterator = tqdm(iterator, total=len(seq), desc="DDIM xattn")

        for i, j in iterator:
            t = torch.full((B,), i, dtype=torch.long, device=x.device)
            at = self.alphas_cumprod[i]
            at_next = self.alphas_cumprod[j] if j >= 0 else torch.tensor(1.0, device=x.device)
            a_t = at.view(1, 1, 1, 1)

            if guidance_scale == 1.0:
                raw_cond = self.ema_model(x, t, past_spec=past_spec, past_tokens=cond_tokens)
                x0_pred, pred_noise = self._decode_prediction(x, raw_cond, a_t)
            else:
                raw_cond = self.ema_model(x, t, past_spec=past_spec, past_tokens=cond_tokens)
                raw_uncond = self.ema_model(x, t, past_spec=null_past, past_tokens=uncond_tokens)
                x0_c, eps_c = self._decode_prediction(x, raw_cond, a_t)
                x0_u, eps_u = self._decode_prediction(x, raw_uncond, a_t)
                pred_noise = eps_u + guidance_scale * (eps_c - eps_u)
                x0_pred = x0_u + guidance_scale * (x0_c - x0_u)

            x0_pred = torch.clamp(x0_pred, -3.0, 3.0)

            if j < 0:
                x = x0_pred
            else:
                if self.pred_mode != "eps":
                    # Recompute consistent effective noise after x0 clamping so trajectory stays on manifold
                    pred_noise = (x - torch.sqrt(at) * x0_pred) / torch.sqrt((1.0 - at).clamp(min=1e-8))
                if ddim_eta > 0.0:
                    sigma = ddim_eta * torch.sqrt(
                        ((1.0 - at_next) / (1.0 - at).clamp(min=1e-8))
                        * (1.0 - at / at_next.clamp(min=1e-8)).clamp(min=0.0)
                    )
                    c2 = torch.sqrt((1.0 - at_next - sigma ** 2).clamp(min=0.0))
                    z = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
                    x = torch.sqrt(at_next) * x0_pred + c2 * pred_noise + sigma * z
                else:
                    x = torch.sqrt(at_next) * x0_pred + torch.sqrt(1.0 - at_next) * pred_noise

        return x.squeeze(1)
