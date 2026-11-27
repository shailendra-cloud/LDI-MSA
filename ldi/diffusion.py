"""
Mask-conditioned latent diffusion denoiser of LDI-MSA.

A DiT-style (Peebles & Xie 2023) joint Transformer that operates on the
3-modality latent space produced by the frozen autoencoder. Predicts
the noise added to a clean latent at a sampled timestep; reverses the noise
at inference time via DDIM.

Pipeline role
-------------
    Stage 1 (frozen):    raw → AE.encode → z_clean [B, L, 3, latent_dim]
    Stage 2 (this file): z_clean ──noise(t)──> z_t ──denoiser──> eps_hat
                                                                     │
                                              inference: DDIM steps  │
                                                                     ▼
                                                              z_recovered
    Stage 1 (decode):    z_recovered → AE.decode → x_hat → frozen classifier (C1 or C2)

Design:
    1. Joint DiT-style Transformer over [B, L, 3, latent_dim]
    2. Tokens: flattened to [B, L*3, latent_dim]; modality + position embeddings added
    3. Size: 4 layers, 8 heads, model_dim=256 (~5M params)
    4. Cosine noise schedule (Nichol & Dhariwal 2021)
    5. T = 1000 train timesteps
    6. DDIM, 50 steps at inference (eta=0)
    7. eps-prediction loss
    8. AdaLN-Zero conditioning (timestep + tau)
    9. Sinusoidal timestep embed + 2-layer MLP
   10. CFG: drop tau with p=0.1 during training (replaced by `null_token` index)
   11. Per-modality padding mask → flat token mask → attention key_padding_mask
   12. Masked MSE loss on valid tokens only

Training contract
-----------------
For each step:
    z_clean = AE.encode(clean_batch)                # [B, L, 3, latent_dim]
    t       = torch.randint(0, T, (B,))             # uniform timesteps
    eps     = torch.randn_like(z_clean)             # [B, L, 3, latent_dim]
    z_t     = schedule.q_sample(z_clean, t, eps)    # [B, L, 3, latent_dim]
    tau     = batch['tau']                          # [B, 3] in {0,1} (1 = stream missing)
    masks   = stack([batch[f'{m}_mask']             # [B, L, 3]
                     for m in MODALITIES], dim=-1)
    # CFG dropout (random null)
    tau_in  = cfg_dropout(tau, p=0.1)
    # Forward
    eps_hat = model(z_t, t, tau_in, masks)          # [B, L, 3, latent_dim]
    loss    = masked_eps_loss(eps_hat, eps, masks)  # scalar
    loss.backward()

API surface
-----------
    NoiseSchedule          - cosine schedule + q_sample / predict_x0_from_eps
    TimestepEmbedding      - sinusoidal -> MLP
    TauEmbedding           - learned embedding of the stream flags tau plus null
    AdaLNZero              - DiT modulation primitive
    DiTBlock               - one transformer layer with AdaLN-Zero
    JointDenoiser          - full eps-prediction network
    DDIMSampler            - inference
    masked_eps_loss        - masked MSE
    cfg_dropout            - replace tau with null with probability p
    build_diffusion_model  - factory
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================ constants
MODALITIES: Tuple[str, str, str] = ("text", "audio", "vision")
NUM_MODALITIES: int = 3
NUM_TAU_CLASSES: int = 3           # embedding rows for the flag values. The paper uses
                                   # 0 (observed) and 1 (missing). Row 2 is never used; it is
                                   # kept so that the trained checkpoints load unchanged.
NULL_TAU: int = 3                  # extra index used for CFG dropout


# ============================================================ noise schedule
class NoiseSchedule:
    """
    Cosine noise schedule (Nichol & Dhariwal 2021).

    Precomputes:
        betas               [T]    beta_t in (0, 1)
        alphas              [T]    1 - beta_t
        alphas_cumprod      [T]    prod_{s=1..t} alpha_s   (a.k.a. alpha_bar_t)
        sqrt_alphas_cumprod [T]    sqrt(alpha_bar_t)
        sqrt_one_minus_..   [T]    sqrt(1 - alpha_bar_t)
    """

    def __init__(self, num_timesteps: int = 1000, s: float = 0.008):
        if num_timesteps <= 0:
            raise ValueError(f"num_timesteps must be > 0, got {num_timesteps}")
        if not (0 < s < 1):
            raise ValueError(f"s must be in (0, 1), got {s}")
        self.T = int(num_timesteps)
        self.s = float(s)
        # Cosine alpha_bar(t) = cos((t/T + s) / (1 + s) * pi/2)^2 / cos((s) / (1 + s) * pi/2)^2
        steps = torch.arange(self.T + 1, dtype=torch.float64) / self.T
        f_t = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = f_t / f_t[0]
        # Clamp to avoid numerical issues
        alphas_cumprod = alphas_cumprod.clamp(min=1e-8, max=1.0)
        # betas from alpha_bar
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = betas.clamp(0.0001, 0.9999)
        alphas = 1.0 - betas
        # alphas_cumprod aligned to t=0..T-1
        self.alphas_cumprod = alphas_cumprod[1:].to(torch.float32)
        self.betas = betas.to(torch.float32)
        self.alphas = alphas.to(torch.float32)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    @staticmethod
    def _gather(buf: torch.Tensor, t: torch.Tensor, ndim_target: int) -> torch.Tensor:
        """Gather buf[t] and reshape to broadcast against an ndim_target-D tensor."""
        out = buf.to(t.device).gather(0, t)
        return out.view(t.shape[0], *([1] * (ndim_target - 1)))

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        """
        Forward noising: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise.

        Args:
            x_0   : [B, ...]     clean data
            t     : [B] long     timestep per sample, in {0, ..., T-1}
            noise : [B, ...]     noise tensor (same shape as x_0)
        Returns:
            x_t   : [B, ...]     noisy data at timestep t
        """
        self._check_t(t)
        if x_0.shape != noise.shape:
            raise ValueError(f"x_0.shape={tuple(x_0.shape)} != noise.shape={tuple(noise.shape)}")
        a = self._gather(self.sqrt_alphas_cumprod, t, x_0.ndim)
        b = self._gather(self.sqrt_one_minus_alphas_cumprod, t, x_0.ndim)
        return a * x_0 + b * noise

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor,
                            eps: torch.Tensor) -> torch.Tensor:
        """Inverse of q_sample: recover x_0 estimate from x_t and predicted noise eps."""
        self._check_t(t)
        a = self._gather(self.sqrt_alphas_cumprod, t, x_t.ndim)
        b = self._gather(self.sqrt_one_minus_alphas_cumprod, t, x_t.ndim)
        return (x_t - b * eps) / a.clamp(min=1e-8)

    def _check_t(self, t: torch.Tensor):
        if t.dtype not in (torch.long, torch.int64):
            raise TypeError(f"t must be long, got {t.dtype}")
        if t.ndim != 1:
            raise ValueError(f"t must be 1-D [B], got shape {tuple(t.shape)}")
        if (t < 0).any() or (t >= self.T).any():
            raise ValueError(f"t out of range [0, {self.T}): min={t.min().item()}, max={t.max().item()}")

    def to(self, device: Any) -> "NoiseSchedule":
        """Move all buffers to device (in-place; returns self)."""
        for name in ("alphas_cumprod", "betas", "alphas",
                     "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod"):
            setattr(self, name, getattr(self, name).to(device))
        return self


# ============================================================ timestep embedding
class TimestepEmbedding(nn.Module):
    """
    Sinusoidal positional encoding of timestep + 2-layer MLP.

    Input:  [B] long timesteps
    Output: [B, embed_dim] float32
    """

    def __init__(self, embed_dim: int = 256, max_period: float = 10000.0):
        super().__init__()
        if embed_dim <= 0 or embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be positive even int, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.max_period = float(max_period)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.SiLU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"t must be [B], got shape {tuple(t.shape)}")
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


# ============================================================ tau embedding
class TauEmbedding(nn.Module):
    """
    Embed the per-stream flags tau ∈ {0, 1}^3 (0 observed, 1 missing) plus null (CFG dropout).

    Input:  [B, NUM_MODALITIES] long, values in {0, 1, NULL_TAU}
    Output: [B, embed_dim] float32
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        # NUM_TAU_CLASSES + 1 (for null) per modality
        self.per_modality = nn.Embedding(NUM_TAU_CLASSES + 1, embed_dim)
        self.mod_emb = nn.Embedding(NUM_MODALITIES, embed_dim)
        # Aggregate the 3 modality contributions
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        if tau.ndim != 2 or tau.shape[1] != NUM_MODALITIES:
            raise ValueError(f"tau must be [B, {NUM_MODALITIES}], got {tuple(tau.shape)}")
        # valid indices: {0, 1, 2 (unused), NULL_TAU=3}
        if (tau < 0).any() or (tau > NULL_TAU).any():
            raise ValueError(f"tau out of range; got min={tau.min()} max={tau.max()}")
        B = tau.shape[0]
        # Per-modality embeddings, weighted by modality identity
        mod_ids = torch.arange(NUM_MODALITIES, device=tau.device)
        mod_e = self.mod_emb(mod_ids)                         # [3, D]
        tau_e = self.per_modality(tau)                        # [B, 3, D]
        # Add modality identity and pool
        pooled = (tau_e + mod_e.unsqueeze(0)).mean(dim=1)     # [B, D]
        return self.mlp(pooled)


# ============================================================ cfg dropout
def cfg_dropout(tau: torch.Tensor, p: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Classifier-free-guidance dropout: replace whole-sample tau with NULL_TAU
    with probability p, INDEPENDENTLY per sample.

    Args:
        tau:        [B, NUM_MODALITIES] long
        p:          dropout probability in [0, 1]
        generator:  optional torch.Generator for reproducibility
    Returns:
        new_tau:    [B, NUM_MODALITIES] long, with full-row replacement
    """
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if p == 0.0:
        return tau
    if tau.ndim != 2:
        raise ValueError(f"tau must be 2-D, got {tau.ndim}-D")
    B = tau.shape[0]
    if generator is not None:
        mask = (torch.rand(B, generator=generator, device=tau.device) < p)
    else:
        mask = (torch.rand(B, device=tau.device) < p)
    null = torch.full_like(tau, NULL_TAU)
    return torch.where(mask.unsqueeze(-1), null, tau)


# ============================================================ AdaLN-Zero
class AdaLNZero(nn.Module):
    """
    AdaLN-Zero modulation: produces (shift, scale, gate) triples from
    conditioning. Used twice per DiT block (once for attention, once for FFN).

    Input:  cond [B, embed_dim]
    Output: shift, scale, gate each [B, embed_dim]   (scale and shift broadcast to tokens)
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = int(embed_dim)
        # 6 outputs: shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 6 * embed_dim),
        )
        # AdaLN-Zero: init final linear to zero so initial behavior is identity
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        six = self.mlp(cond)
        return six.chunk(6, dim=-1)  # 6 tensors of shape [B, embed_dim]


# ============================================================ DiT block
def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply (1 + scale) * x + shift, broadcasting [B, D] cond to [B, N, D] tokens."""
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """
    One Transformer block with AdaLN-Zero conditioning (DiT pattern).

    Forward:
        x' = x + gate_attn * Attn(modulate(LN(x), shift_attn, scale_attn))
        x'' = x' + gate_ffn * FFN(modulate(LN(x'), shift_ffn, scale_ffn))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout,
                                           batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        hidden = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(ffn_dropout),
            nn.Linear(hidden, embed_dim),
        )
        self.adaln = AdaLNZero(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:                [B, N, D]
            cond:             [B, D]
            key_padding_mask: [B, N] bool, True at PADDED positions (PyTorch convention)
        """
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = self.adaln(cond)
        # Attention block
        x_mod = _modulate(self.norm1(x), shift_attn, scale_attn)
        attn_out, _ = self.attn(x_mod, x_mod, x_mod,
                                key_padding_mask=key_padding_mask,
                                need_weights=False)
        x = x + gate_attn.unsqueeze(1) * attn_out
        # FFN block
        x_mod = _modulate(self.norm2(x), shift_ffn, scale_ffn)
        ffn_out = self.ffn(x_mod)
        x = x + gate_ffn.unsqueeze(1) * ffn_out
        return x


# ============================================================ Joint denoiser
class JointDenoiser(nn.Module):
    """
    Full eps-prediction network for LDI-MSA Stage 2.

    Architecture:
        z_t [B, L, M, latent_dim]
          → reshape to [B, L*M, latent_dim]
          → linear project to model_dim
          → add modality + position embeddings
          → N DiTBlocks (AdaLN-Zero conditioned on timestep + tau)
          → final modulation (AdaLN-Zero) + LayerNorm
          → linear project back to latent_dim
          → reshape to [B, L, M, latent_dim]
    """

    def __init__(
        self,
        latent_dim: int = 128,
        model_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        seq_len: int = 50,
        num_modalities: int = NUM_MODALITIES,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
    ):
        super().__init__()
        if num_modalities != NUM_MODALITIES:
            raise ValueError(
                f"only num_modalities={NUM_MODALITIES} supported, got {num_modalities}"
            )
        for name, val in [("latent_dim", latent_dim), ("model_dim", model_dim),
                          ("num_layers", num_layers), ("num_heads", num_heads),
                          ("seq_len", seq_len)]:
            if val <= 0:
                raise ValueError(f"{name} must be > 0, got {val}")
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim {model_dim} not divisible by num_heads {num_heads}")

        self.latent_dim = latent_dim
        self.model_dim = model_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.num_modalities = num_modalities

        # Conditioning
        self.t_embed = TimestepEmbedding(model_dim)
        self.tau_embed = TauEmbedding(model_dim)

        # Input projection
        self.input_proj = nn.Linear(latent_dim, model_dim)

        # Positional + modality embeddings (learned)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, 1, model_dim))
        self.mod_emb = nn.Parameter(torch.zeros(1, 1, num_modalities, model_dim))
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.mod_emb, std=0.02)

        # Transformer stack
        self.blocks = nn.ModuleList([
            DiTBlock(model_dim, num_heads, mlp_ratio=mlp_ratio,
                     attn_dropout=attn_dropout, ffn_dropout=ffn_dropout)
            for _ in range(num_layers)
        ])

        # Final AdaLN modulation + output projection
        self.final_norm = nn.LayerNorm(model_dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_dim, 2 * model_dim),
        )
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        self.output_proj = nn.Linear(model_dim, latent_dim)
        # AdaLN-Zero output: init output_proj to zero for identity initial mapping
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        tau: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            z_t:    [B, L, M, latent_dim]   noisy latent
            t:      [B] long                timestep per sample
            tau:    [B, M] long             stream flag per modality (0, 1 or NULL_TAU)
            masks:  [B, L, M] bool or None  True for valid tokens
        Returns:
            eps_hat: [B, L, M, latent_dim]
        """
        if z_t.ndim != 4:
            raise ValueError(f"z_t must be [B,L,M,D], got shape {tuple(z_t.shape)}")
        B, L, M, D = z_t.shape
        if D != self.latent_dim:
            raise ValueError(f"latent_dim mismatch: {D} vs {self.latent_dim}")
        if L > self.seq_len:
            raise ValueError(f"seq len {L} > pos_emb capacity {self.seq_len}")
        if M != self.num_modalities:
            raise ValueError(f"num_modalities {M} != {self.num_modalities}")
        if t.shape != (B,):
            raise ValueError(f"t shape {tuple(t.shape)} != ({B},)")
        if tau.shape != (B, M):
            raise ValueError(f"tau shape {tuple(tau.shape)} != ({B}, {M})")
        if masks is not None and masks.shape != (B, L, M):
            raise ValueError(f"masks shape {tuple(masks.shape)} != ({B}, {L}, {M})")

        # Conditioning
        cond = self.t_embed(t) + self.tau_embed(tau)        # [B, model_dim]

        # Project + add positional/modality embeddings
        # z_t: [B, L, M, latent_dim] -> [B, L, M, model_dim]
        h = self.input_proj(z_t)
        h = h + self.pos_emb[:, :L] + self.mod_emb
        # Flatten to sequence: [B, L*M, model_dim]
        h = h.reshape(B, L * M, self.model_dim)

        # Build attention key_padding_mask
        # PyTorch convention: True = should be MASKED (ignored)
        # Our masks: True = valid; invert.
        if masks is not None:
            kpm = ~masks.reshape(B, L * M)
        else:
            kpm = None

        # Transformer blocks
        for block in self.blocks:
            h = block(h, cond, key_padding_mask=kpm)

        # Final modulation + output
        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        h = self.output_proj(h)                               # [B, L*M, latent_dim]
        eps_hat = h.reshape(B, L, M, self.latent_dim)

        # Zero out padded positions (downstream loss already masks; this is extra safety)
        if masks is not None:
            eps_hat = eps_hat * masks.unsqueeze(-1).to(eps_hat.dtype)
        return eps_hat

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================ DDIM sampler
class DDIMSampler:
    """
    Deterministic DDIM sampler (eta=0). Default 50 steps.

    Generates from p(x_0) by iteratively denoising from x_T ~ N(0, I).
    """

    def __init__(
        self,
        schedule: NoiseSchedule,
        num_steps: int = 50,
        eta: float = 0.0,
        clip_x0: Optional[float] = None,
    ):
        """
        Args:
            schedule:   NoiseSchedule used to train the model
            num_steps:  DDIM steps (default 50, must be <= schedule.T)
            eta:        DDIM stochasticity (0 = deterministic; 1 = DDPM-like)
            clip_x0:    Optional value to clip predicted x_0 to [-clip_x0, +clip_x0]
                        at each step. Recommended for stability at inference
                        (untrained / partially trained models amplify eps error
                        through 1/sqrt(alpha_bar) division at high t).
                        Pass None to disable clipping. Typical value: 3.0 for
                        latents that are LayerNorm'd (the autoencoder ends with a LayerNorm).
        """
        if num_steps <= 0 or num_steps > schedule.T:
            raise ValueError(f"num_steps must be in (0, {schedule.T}], got {num_steps}")
        if eta < 0.0:
            raise ValueError(f"eta must be >= 0, got {eta}")
        if clip_x0 is not None and clip_x0 <= 0:
            raise ValueError(f"clip_x0 must be > 0 or None, got {clip_x0}")
        self.schedule = schedule
        self.num_steps = int(num_steps)
        self.eta = float(eta)
        self.clip_x0 = float(clip_x0) if clip_x0 is not None else None
        # Build evenly-spaced timestep subset
        idx = torch.linspace(0, schedule.T - 1, self.num_steps + 1).long()
        # Reverse: from T-1 down to 0
        self.timesteps = list(reversed(idx.tolist()))

    @torch.no_grad()
    def sample(
        self,
        model: JointDenoiser,
        shape: Tuple[int, int, int, int],
        tau: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        device: Any = None,
        generator: Optional[torch.Generator] = None,
        guidance_scale: float = 1.0,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples by iterative DDIM denoising.

        Args:
            model:          trained JointDenoiser
            shape:          (B, L, M, latent_dim)
            tau:            [B, M] long  conditioning
            masks:          [B, L, M] bool or None
            device:         target device
            generator:      reproducibility
            guidance_scale: classifier-free guidance strength (1.0 = no CFG)
        Returns:
            x_0_est:        [B, L, M, latent_dim]  denoised sample
        """
        B = shape[0]
        if device is None:
            device = next(model.parameters()).device
        self.schedule.to(device)
        # Start from pure noise
        if generator is not None:
            x = torch.randn(*shape, generator=generator, device=device)
        else:
            x = torch.randn(*shape, device=device)
        if masks is not None:
            x = x * masks.unsqueeze(-1).to(x.dtype)
        traj = [x.clone()] if return_trajectory else None

        use_cfg = guidance_scale != 1.0
        null_tau = torch.full_like(tau, NULL_TAU)

        for i in range(self.num_steps):
            t_curr = self.timesteps[i]
            t_prev = self.timesteps[i + 1] if i + 1 < len(self.timesteps) else -1
            t_b = torch.full((B,), int(t_curr), device=device, dtype=torch.long)

            # Conditional eps
            eps_cond = model(x, t_b, tau, masks)
            if use_cfg:
                eps_uncond = model(x, t_b, null_tau, masks)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = eps_cond

            # Estimate x_0
            x_0_est = self.schedule.predict_x0_from_eps(x, t_b, eps_pred)
            if self.clip_x0 is not None:
                x_0_est = x_0_est.clamp(-self.clip_x0, self.clip_x0)

            # DDIM step: x_{t_prev} = sqrt(a_prev) * x_0_est + sqrt(1 - a_prev) * eps
            a_curr = self.schedule.alphas_cumprod[t_curr]
            if t_prev >= 0:
                a_prev = self.schedule.alphas_cumprod[t_prev]
            else:
                a_prev = torch.tensor(1.0, device=device, dtype=a_curr.dtype)

            sigma = self.eta * torch.sqrt(
                (1 - a_prev) / (1 - a_curr) * (1 - a_curr / a_prev)
            )
            sqrt_dir = torch.sqrt(torch.clamp(1 - a_prev - sigma ** 2, min=0.0))
            x = torch.sqrt(a_prev) * x_0_est + sqrt_dir * eps_pred
            if self.eta > 0:
                noise = (torch.randn(*shape, generator=generator, device=device)
                         if generator is not None
                         else torch.randn(*shape, device=device))
                x = x + sigma * noise
            if masks is not None:
                x = x * masks.unsqueeze(-1).to(x.dtype)
            if return_trajectory:
                traj.append(x.clone())

        if return_trajectory:
            return x, traj
        return x


# ============================================================ loss
def masked_eps_loss(
    eps_pred: torch.Tensor,
    eps_true: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
    reduction: str = "mean_token",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Masked MSE loss over noise predictions.

    Args:
        eps_pred:  [B, L, M, D]
        eps_true:  [B, L, M, D]
        masks:     [B, L, M] bool (True = valid token); None means all valid
        reduction: 'mean_token' (default) or 'mean_elem' or 'sum'
    Returns:
        total_loss: scalar
        per_modality: dict {'text','audio','vision': scalar}
    """
    if reduction not in ("mean_token", "mean_elem", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    if eps_pred.shape != eps_true.shape:
        raise ValueError(f"shape mismatch: {tuple(eps_pred.shape)} vs {tuple(eps_true.shape)}")
    if eps_pred.ndim != 4:
        raise ValueError(f"expected 4-D [B,L,M,D], got ndim {eps_pred.ndim}")
    B, L, M, D = eps_pred.shape
    if M != NUM_MODALITIES:
        raise ValueError(f"M={M} != {NUM_MODALITIES}")
    if masks is not None and masks.shape != (B, L, M):
        raise ValueError(f"masks shape {tuple(masks.shape)} != ({B},{L},{M})")

    sq = (eps_pred - eps_true) ** 2                          # [B, L, M, D]
    per_modality: Dict[str, torch.Tensor] = {}
    for k, m_name in enumerate(MODALITIES):
        sq_m = sq[:, :, k, :]                                 # [B, L, D]
        if masks is not None:
            mk_m = masks[:, :, k].to(sq.dtype).unsqueeze(-1)  # [B, L, 1]
            sum_sq = (sq_m * mk_m).sum()
            if reduction == "sum":
                per_modality[m_name] = sum_sq
            elif reduction == "mean_token":
                n_valid = masks[:, :, k].sum().clamp(min=1)
                per_modality[m_name] = sum_sq / (n_valid * D)
            else:                                              # mean_elem
                n_elem = (masks[:, :, k].sum() * D).clamp(min=1)
                per_modality[m_name] = sum_sq / n_elem
        else:
            if reduction == "sum":
                per_modality[m_name] = sq_m.sum()
            elif reduction == "mean_token":
                per_modality[m_name] = sq_m.mean(dim=(1, 2)).mean()
            else:
                per_modality[m_name] = sq_m.mean()
    total = sum(per_modality.values())
    return total, per_modality


# ============================================================ factory
def build_diffusion_model(
    latent_dim: int = 128,
    model_dim: int = 256,
    num_layers: int = 4,
    num_heads: int = 8,
    seq_len: int = 50,
    num_timesteps: int = 1000,
    cosine_s: float = 0.008,
    dropout: float = 0.0,
) -> Tuple[JointDenoiser, NoiseSchedule]:
    """Convenience factory: build (denoiser, schedule) pair from common args."""
    denoiser = JointDenoiser(
        latent_dim=latent_dim, model_dim=model_dim,
        num_layers=num_layers, num_heads=num_heads,
        seq_len=seq_len, mlp_ratio=4.0,
        attn_dropout=dropout, ffn_dropout=dropout,
    )
    schedule = NoiseSchedule(num_timesteps=num_timesteps, s=cosine_s)
    return denoiser, schedule


# ============================================================ self-test
if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, M, D = 4, 50, 3, 128
    denoiser, sched = build_diffusion_model(latent_dim=D, model_dim=256,
                                              num_layers=4, num_heads=8,
                                              seq_len=L, num_timesteps=1000)
    print(f"Denoiser params: {denoiser.count_parameters():,}")

    z = torch.randn(B, L, M, D)
    t = torch.randint(0, 1000, (B,))
    tau = torch.randint(0, 3, (B, M))
    masks = torch.ones(B, L, M, dtype=torch.bool)
    masks[:, 40:, :] = False  # last 10 positions are padding

    eps = torch.randn_like(z)
    z_t = sched.q_sample(z, t, eps)
    print(f"q_sample OK: z_t shape {tuple(z_t.shape)}")

    eps_hat = denoiser(z_t, t, tau, masks)
    print(f"forward OK: eps_hat shape {tuple(eps_hat.shape)}")

    loss, per_m = masked_eps_loss(eps_hat, eps, masks)
    print(f"loss: {loss.item():.4f}")
    print(f"  per modality: {{ {', '.join(f'{m}: {v.item():.4f}' for m, v in per_m.items())} }}")

    # Quick sampler smoke
    sampler = DDIMSampler(sched, num_steps=10)
    x_0 = sampler.sample(denoiser, shape=(2, L, M, D),
                          tau=torch.zeros(2, M, dtype=torch.long),
                          masks=torch.ones(2, L, M, dtype=torch.bool))
    print(f"sampler OK: x_0 shape {tuple(x_0.shape)}")
    print("OK")
