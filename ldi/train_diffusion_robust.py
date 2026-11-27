"""
LDI-MSA Stage 2: mask-conditioned training of the latent diffusion denoiser.

Starts from the Stage 1 denoiser (`init_from`, trained on complete latents by
ldi.train_diffusion) and fine-tunes it as an imputer:

  1. Stream flags. Each stream of each sample is masked and flagged as missing
     (tau_m = 1) independently with probability `p_missing` (0.3 in the paper);
     otherwise it is observed (tau_m = 0).

  2. Masked input. A missing stream is zeroed in the latent before forward noising:
        z_t = sqrt(a_t) * z_input + sqrt(1 - a_t) * eps

  3. Compensated target. The denoiser regresses
        eps_target = (z_t - sqrt(a_t) * z_clean) / sqrt(1 - a_t)
     so that its x0 estimate equals the complete latent z_clean, not the masked
     one. For a complete sample (z_input = z_clean) this is the usual eps target.
     Because eps_target grows without bound as t -> 0, samples with a missing
     stream draw t >= t_min_corrupted (200 in the paper).

The single padding mask is used everywhere; a missing stream keeps its mask
True and is identified by its flag.

Public API
----------
    TrainConfig
    sample_stream_flags
    sample_timesteps_per_flags
    mask_latents
    load_frozen_mvcf
    train_one_epoch_robust
    validate_robust
    train_diffusion_robust
    parse_args
    main

Usage
-----
    python -m ldi.train_diffusion_robust --dataset mosei --pkl-path data/mosei_aligned_50.pkl \\
        --ae-path checkpoints/ae_mosei_best.pt --norm-path checkpoints/norm_mosei.pt \\
        --init-from checkpoints/diff_mosei_best.pt --p-missing 0.3 --t-min-corrupted 200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import (Any, Callable, Dict, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ============================================================ project imports
from ldi.autoencoder import MultimodalAE, load_checkpoint as load_ae_ckpt
from ldi.normalize import FeatureNormalizer
from ldi.diffusion import (
    MODALITIES, NUM_MODALITIES, NULL_TAU,
    NoiseSchedule, JointDenoiser, build_diffusion_model,
    cfg_dropout, masked_eps_loss,
)
from ldi.dataset_robust import (
    RobustDataset, StreamFlagConfig,
    TAU_CLEAN, TAU_MISSING,
    build_dataloader, move_to_device,
)
from ldi.train_ae import (
    MVCFBaseDataset, EarlyStopper, TrainHistory,
    set_seed, build_lr_lambda,
)
from ldi.train_diffusion import (
    encode_batch_to_latents, load_frozen_ae, sample_smoke_test,
)
# ============================================================ constants
DEFAULT_AE_PATH = "checkpoints/ae_mosi_best.pt"
DEFAULT_NORM_PATH = "checkpoints/norm_mosi.pt"
DEFAULT_SAVE_DIR = "checkpoints"
DEFAULT_LOG_DIR = "logs"


# ============================================================ config
@dataclass
class TrainConfig:
    """Configuration of Stage 2 (mask-conditioned) denoiser training."""
    # ----- dataset / IO -----
    dataset: str = "mosi"
    pkl_path: Optional[str] = None
    ae_path: str = DEFAULT_AE_PATH
    norm_path: str = DEFAULT_NORM_PATH
    save_dir: str = DEFAULT_SAVE_DIR
    log_dir: str = DEFAULT_LOG_DIR
    save_tag: str = "robust"          # appended to filenames

    # ----- model arch (must match the Stage 1 checkpoint) -----
    latent_dim: int = 128
    model_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    seq_len: int = 50
    num_timesteps: int = 1000
    cosine_s: float = 0.008

    # ----- training -----
    epochs: int = 50
    batch_size: int = 32
    lr: float = 5e-4
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.01
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    seed: int = 42
    cfg_dropout_p: float = 0.1
    patience: int = 10

    # ----- sampling / smoke -----
    sample_every: int = 10
    num_inference_steps: int = 50
    clip_x0: float = 3.0

    # ----- stream flags -----
    p_missing: float = 0.3                # P(tau_m = 1) per stream and sample

    # ----- noise-level scheduling -----
    # For a sample with a missing stream the compensated target diverges as
    # t -> 0, so such samples draw t in [t_min_corrupted, T). Complete samples
    # use the full range [0, T).
    t_min_corrupted: int = 200

    # ----- resume -----
    init_from: Optional[str] = None       # Stage 1 checkpoint diff_*_best.pt

    # ----- dataloader -----
    num_workers: int = 0
    pin_memory: bool = False

    # ----- precision -----
    use_amp: bool = True
    amp_dtype: str = "bfloat16"           # 'bfloat16' or 'float16'

    def __post_init__(self):
        if not (0.0 <= self.p_missing <= 1.0):
            raise ValueError(f"p_missing must be in [0,1], got {self.p_missing}")
        if self.amp_dtype not in ("bfloat16", "float16"):
            raise ValueError(f"amp_dtype must be 'bfloat16' or 'float16'")
        if self.cfg_dropout_p < 0 or self.cfg_dropout_p > 1:
            raise ValueError(f"cfg_dropout_p must be in [0,1]")
        if self.epochs < 1: raise ValueError("epochs must be >= 1")
        if self.batch_size < 1: raise ValueError("batch_size must be >= 1")
        if self.lr <= 0: raise ValueError("lr must be > 0")
        if self.t_min_corrupted < 0 or self.t_min_corrupted >= self.num_timesteps:
            raise ValueError(
                f"t_min_corrupted must be in [0, {self.num_timesteps}), "
                f"got {self.t_min_corrupted}"
            )


# ============================================================ flag sampling
def sample_stream_flags(
    B: int,
    p_missing: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """
    Per-stream, per-sample independent flags.

    Returns:
        tau: [B, NUM_MODALITIES] long, TAU_MISSING (1) with probability
             p_missing, else TAU_CLEAN (0).
    """
    u = torch.rand(B, NUM_MODALITIES, generator=generator, device=device)
    tau = torch.full((B, NUM_MODALITIES), TAU_CLEAN, dtype=torch.long, device=device)
    tau = torch.where(u >= 1.0 - p_missing, torch.tensor(TAU_MISSING, device=device), tau)
    return tau


def sample_timesteps_per_flags(
    tau: torch.Tensor,
    num_timesteps: int,
    t_min_corrupted: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """
    Sample per-sample timesteps that depend on the stream flags.

    Why this matters:
        When z_input != z_clean (any τ_m = 1), the compensated ε_target
        diverges as t → 0:
            ε_target = (z_t − √α_t · z_clean) / √(1−α_t)
            with     z_t = √α_t · z_input + √(1−α_t) · ε
        At low t, √(1−α_t) → 0 and ε_target → −z_clean/√(1−α_t) → ∞.
        The squared loss explodes, training diverges.

    Fix:
        For samples with a missing stream (τ_m = 1), restrict
        t ∈ [t_min_corrupted, T). Complete samples (τ all zero) use the
        full range [0, T).

    Args:
        tau:             [B, M] long
        num_timesteps:   T
        t_min_corrupted: lower bound for samples with a missing stream
        generator:       torch.Generator
        device:          target device
    Returns:
        t: [B] long in [0, T)
    """
    B = tau.shape[0]
    is_corrupted = (tau != TAU_CLEAN).any(dim=1)   # [B] bool

    # Sample uniform in [0, num_timesteps)
    t_clean = torch.randint(0, num_timesteps, (B,),
                             generator=generator, device=device, dtype=torch.long)
    # For corrupted samples, sample in [t_min_corrupted, num_timesteps)
    if num_timesteps > t_min_corrupted:
        t_corrupted = torch.randint(
            t_min_corrupted, num_timesteps, (B,),
            generator=generator, device=device, dtype=torch.long,
        )
    else:
        t_corrupted = t_clean   # degenerate fallback

    return torch.where(is_corrupted, t_corrupted, t_clean)


# ============================================================ masking
def mask_latents(
    z_clean: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """
    Zero the missing streams (τ_m = 1) of the latent; observed streams are kept.
    The padding mask is not changed; the denoiser reads the flags instead.

    Args:
        z_clean:  [B, L, M, D]  complete AE latents
        tau:      [B, M] long   stream flags
    Returns:
        z_input:  [B, L, M, D]  masked latents
    """
    if tau.shape != (z_clean.shape[0], NUM_MODALITIES):
        raise ValueError(
            f"tau shape {tuple(tau.shape)} != ({z_clean.shape[0]}, {NUM_MODALITIES})"
        )
    z_input = z_clean.clone()
    for m_idx in range(NUM_MODALITIES):
        missing = (tau[:, m_idx] == TAU_MISSING)             # [B] bool
        if missing.any():
            z_input[missing, :, m_idx, :] = 0.0
    return z_input


# ============================================================ frozen classifier C1
def load_frozen_mvcf(mvcf_path: str, device: torch.device,
                     project_root: Optional[Path] = None) -> nn.Module:
    """
    Load the frozen classifier C1 (class MVCF in models.py) from its checkpoint.

    Args:
        mvcf_path:    path to mvcf_*_best.pt
        device:       target device
        project_root: optional folder to add to sys.path for `from models import MVCF`
    Returns:
        C1 in eval mode with all parameters frozen (requires_grad=False).
    """
    if project_root is not None and str(project_root) not in os.sys.path:
        os.sys.path.insert(0, str(project_root))
    try:
        from models import MVCF                      # type: ignore
    except ImportError as e:
        raise ImportError(
            "Cannot import MVCF from models.py. "
            "Pass project_root=<folder that contains models.py> or put it on sys.path."
        ) from e

    blob = torch.load(mvcf_path, map_location=device, weights_only=False)
    init_keys = {
        "text_dim", "audio_dim", "vision_dim",
        "audio_hidden", "vision_hidden", "hidden_dim",
        "num_bins", "num_heads", "num_layers", "dropout",
        "k_rdc", "s_rdc", "use_audio_rnn", "use_vision_rnn",
    }
    saved_cfg = {k: v for k, v in blob.get("config", {}).items() if k in init_keys}
    mvcf = MVCF(**saved_cfg).to(device)
    miss, unex = mvcf.load_state_dict(blob["model_state"], strict=True)
    if miss or unex:
        raise RuntimeError(f"MVCF state_dict mismatch: missing={miss}, unexpected={unex}")
    mvcf.eval()
    for p in mvcf.parameters():
        p.requires_grad_(False)
    return mvcf


# ============================================================ training step
def _compute_eps_target(
    z_t: torch.Tensor,
    z_clean: torch.Tensor,
    sqrt_a: torch.Tensor,
    sqrt_one_minus_a: torch.Tensor,
) -> torch.Tensor:
    """
    Given (z_t, z_clean) and the forward-diffusion coefficients, compute the
    ε_target such that DDIM reconstruction would land at z_clean.

        z_t = sqrt(a) * z_input + sqrt(1-a) * ε_noise           [forward]
        z_clean = (z_t - sqrt(1-a) * ε_target) / sqrt(a)         [recovery]
        ⇒ ε_target = (z_t - sqrt(a) * z_clean) / sqrt(1-a)

    When z_input == z_clean, ε_target collapses to ε_noise (standard case).
    """
    return (z_t - sqrt_a * z_clean) / sqrt_one_minus_a.clamp(min=1e-8)


def train_one_epoch_robust(
    denoiser: JointDenoiser,
    ae: MultimodalAE,
    schedule: NoiseSchedule,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    config: TrainConfig,
    epoch: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    """One epoch of mask-conditioned training."""
    denoiser.train()
    ae.eval()

    total = 0.0
    per_mod = {m: 0.0 for m in MODALITIES}
    n_steps = 0
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
    use_amp = config.use_amp and device.type == "cuda"
    autocast_ctx = (torch.autocast(device_type="cuda", dtype=amp_dtype)
                    if use_amp else nullcontext())

    # Pre-compute schedule constants on device
    alphas_cumprod = schedule.alphas_cumprod.to(device)        # [T]

    for batch_idx, batch in enumerate(loader):
        # 1. Encode clean latents (frozen AE, no grad)
        with torch.no_grad():
            z_clean, masks_clean, batch_dev = encode_batch_to_latents(ae, batch, device)
        B = z_clean.shape[0]

        # 2. Sample per-sample stream flags
        tau = sample_stream_flags(B, p_missing=config.p_missing,
                                  generator=generator, device=device)

        # 3. Masked input
        z_input = mask_latents(z_clean, tau)

        # 4. Sample timestep + noise (under no_grad)
        with torch.no_grad():
            # Samples with a missing stream draw t in [t_min, T)
            t = sample_timesteps_per_flags(
                tau=tau,
                num_timesteps=config.num_timesteps,
                t_min_corrupted=config.t_min_corrupted,
                generator=generator, device=device,
            )
            eps_noise = torch.randn(z_clean.shape, generator=generator,
                                    device=device, dtype=z_clean.dtype)
            mask_f = masks_clean.unsqueeze(-1).to(eps_noise.dtype)
            eps_noise = eps_noise * mask_f

            # 5. Forward diffuse (noise from z_input)
            a_t = alphas_cumprod[t].view(B, 1, 1, 1)
            sqrt_a = torch.sqrt(a_t).to(z_input.dtype)
            sqrt_one_minus_a = torch.sqrt((1 - a_t).clamp(min=0.0)).to(z_input.dtype)
            z_t = sqrt_a * z_input + sqrt_one_minus_a * eps_noise
            z_t = z_t * mask_f

            # 6. Compensated eps target (x0 estimate → complete latent z_clean)
            eps_target = _compute_eps_target(z_t, z_clean, sqrt_a, sqrt_one_minus_a)
            eps_target = eps_target * mask_f

        # 7. CFG dropout on tau
        tau_in = cfg_dropout(tau, p=config.cfg_dropout_p, generator=generator)

        # 8. Predict eps (denoiser uses masks_clean for both attention & output)
        with autocast_ctx:
            eps_hat = denoiser(z_t, t, tau_in, masks_clean)
            loss, per = masked_eps_loss(eps_hat, eps_target, masks_clean)

        # 9. Backward + step
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and amp_dtype == torch.float16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), config.grad_clip)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), config.grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # 10. Accumulate
        total += float(loss.item())
        for m, v in per.items():
            per_mod[m] += float(v)
        n_steps += 1

    if n_steps == 0:
        return {"total": float("nan"),
                **{f"per_mod_{m}": float("nan") for m in MODALITIES}}
    return {"total": total / n_steps,
            **{f"per_mod_{m}": per_mod[m] / n_steps for m in MODALITIES}}


# ============================================================ validation step
@torch.no_grad()
def validate_robust(
    denoiser: JointDenoiser,
    ae: MultimodalAE,
    schedule: NoiseSchedule,
    loader: DataLoader,
    device: torch.device,
    config: TrainConfig,
    val_seed: int = 1234,
) -> Dict[str, float]:
    """Validation with a fixed seed for the flags, timesteps and noise."""
    denoiser.eval()
    ae.eval()
    total = 0.0
    per_mod = {m: 0.0 for m in MODALITIES}
    n_steps = 0
    alphas_cumprod = schedule.alphas_cumprod.to(device)

    val_gen = torch.Generator(device=device).manual_seed(val_seed)

    for batch in loader:
        z_clean, masks_clean, batch_dev = encode_batch_to_latents(ae, batch, device)
        B = z_clean.shape[0]

        tau = sample_stream_flags(B, p_missing=config.p_missing,
                                  generator=val_gen, device=device)
        z_input = mask_latents(z_clean, tau)

        t = sample_timesteps_per_flags(
            tau=tau,
            num_timesteps=config.num_timesteps,
            t_min_corrupted=config.t_min_corrupted,
            generator=val_gen, device=device,
        )
        eps_noise = torch.randn(z_clean.shape, generator=val_gen,
                                device=device, dtype=z_clean.dtype)
        mask_f = masks_clean.unsqueeze(-1).to(eps_noise.dtype)
        eps_noise = eps_noise * mask_f

        a_t = alphas_cumprod[t].view(B, 1, 1, 1)
        sqrt_a = torch.sqrt(a_t).to(z_input.dtype)
        sqrt_one_minus_a = torch.sqrt((1 - a_t).clamp(min=0.0)).to(z_input.dtype)
        z_t = sqrt_a * z_input + sqrt_one_minus_a * eps_noise
        z_t = z_t * mask_f
        eps_target = _compute_eps_target(z_t, z_clean, sqrt_a, sqrt_one_minus_a)
        eps_target = eps_target * mask_f

        # NOTE: at val time we use the actual tau (no CFG dropout)
        eps_hat = denoiser(z_t, t, tau, masks_clean)
        loss, per = masked_eps_loss(eps_hat, eps_target, masks_clean)

        total += float(loss.item())
        for m, v in per.items():
            per_mod[m] += float(v)
        n_steps += 1

    if n_steps == 0:
        return {"total": float("nan"),
                **{f"per_mod_{m}": float("nan") for m in MODALITIES}}
    return {"total": total / n_steps,
            **{f"per_mod_{m}": per_mod[m] / n_steps for m in MODALITIES}}


# ============================================================ main training loop
def train_diffusion_robust(config: TrainConfig) -> Dict[str, Any]:
    """
    Full training entry point. Mirrors Stage 1 (`ldi.train_diffusion`) but uses
    `train_one_epoch_robust` / `validate_robust`.

    Returns a result dict with keys:
        best_ckpt, final_ckpt, history_json, best_val, best_epoch, history.
    """
    # ---- setup ----
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(config.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config.log_dir); log_dir.mkdir(parents=True, exist_ok=True)

    if config.pkl_path is None:
        raise ValueError("pass --pkl-path (MMSA aligned feature file)")
    pkl_path = Path(config.pkl_path)
    if not pkl_path.exists():
        raise FileNotFoundError(f"pkl_path not found: {pkl_path}")

    # ---- data ----
    import pickle
    with open(pkl_path, "rb") as f:
        pkl_data = pickle.load(f)

    base_train = MVCFBaseDataset(pkl_data, split="train")
    val_key = "valid" if "valid" in pkl_data else "val" if "val" in pkl_data else "test"
    base_val = MVCFBaseDataset(pkl_data, split=val_key)

    # Normalizer
    norm = FeatureNormalizer(); norm.load(config.norm_path)
    # Features are always complete here; masking is applied to the LATENTS
    observed_cfg = StreamFlagConfig(stochastic=False, fixed_flags=(TAU_CLEAN,) * 3)
    ds_train = RobustDataset(base_train, normalizer=norm, flag_config=observed_cfg)
    ds_val = RobustDataset(base_val, normalizer=norm, flag_config=observed_cfg)
    loader_train = build_dataloader(
        ds_train, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=config.pin_memory,
        persistent_workers=(config.num_workers > 0),
    )
    loader_val = build_dataloader(
        ds_val, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=config.pin_memory,
        persistent_workers=(config.num_workers > 0),
    )

    # ---- AE (frozen) ----
    ae = load_frozen_ae(config.ae_path, device=device)
    ae.to(device).eval()

    # ---- denoiser ----
    denoiser, schedule = build_diffusion_model(
        latent_dim=config.latent_dim,
        model_dim=config.model_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        seq_len=config.seq_len,
        num_timesteps=config.num_timesteps,
        cosine_s=config.cosine_s,
    )
    denoiser.to(device); schedule.to(device)

    # ---- start from the Stage 1 checkpoint ----
    if config.init_from is not None:
        init_path = Path(config.init_from)
        if not init_path.exists():
            raise FileNotFoundError(f"init_from not found: {init_path}")
        blob = torch.load(init_path, map_location=device, weights_only=False)
        miss, unex = denoiser.load_state_dict(blob["model_state"], strict=True)
        if miss or unex:
            raise RuntimeError(f"resume state_dict mismatch: missing={miss}, unexpected={unex}")
        print(f"  resumed denoiser from: {init_path} (epoch {blob.get('epoch')})")

    # ---- optimizer / scheduler ----
    optimizer = torch.optim.AdamW(
        denoiser.parameters(),
        lr=config.lr, weight_decay=config.weight_decay,
    )
    total_steps = max(1, len(loader_train) * config.epochs)
    warmup_steps = max(0, len(loader_train) * config.warmup_epochs)
    lr_lambda = build_lr_lambda(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=config.min_lr_ratio,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = (torch.amp.GradScaler() if config.use_amp and
              config.amp_dtype == "float16" and device.type == "cuda" else None)
    train_gen = torch.Generator(device=device).manual_seed(config.seed)

    # ---- bookkeeping ----
    stopper = EarlyStopper(patience=config.patience, min_delta=0.0)
    history = TrainHistory()
    best_val = float("inf")
    best_epoch = -1
    best_ckpt = save_dir / f"diff_{config.dataset}_{config.save_tag}_best.pt"
    final_ckpt = save_dir / f"diff_{config.dataset}_{config.save_tag}_final.pt"
    history_json = log_dir / f"diff_{config.dataset}_{config.save_tag}_history.json"

    # ---- header ----
    print("=" * 110)
    print(f"  STAGE 2 DENOISER TRAINING ({config.dataset})")
    print(f"  device: {device}  AMP: {config.use_amp} ({config.amp_dtype})  "
          f"grad_clip: {config.grad_clip}  total_steps: {total_steps}")
    print(f"  P(stream missing) = {config.p_missing:.2f}  t_min for masked samples = {config.t_min_corrupted}")
    print("=" * 110)
    print(f"  {'Epoch':>7} {'LR':>10} | {'Train':>10} ({'text':>7} {'audio':>7} {'vision':>7}) "
          f"| {'Val':>9} ({'text':>7} {'audio':>7} {'vision':>7}) | {'Best':>5} {'Time(s)':>8}")
    print("-" * 110)

    # ---- epoch loop ----
    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch_robust(
            denoiser=denoiser, ae=ae,
            schedule=schedule, loader=loader_train, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, device=device, config=config,
            epoch=epoch, generator=train_gen,
        )
        val_metrics = validate_robust(
            denoiser=denoiser, ae=ae,
            schedule=schedule, loader=loader_val, device=device, config=config,
            val_seed=config.seed + epoch,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        is_best = val_metrics["total"] < best_val
        if is_best:
            best_val = val_metrics["total"]
            best_epoch = epoch
            torch.save({
                "model_state": denoiser.state_dict(),
                "config": asdict(config),
                "epoch": epoch,
                "val_total": float(best_val),
            }, best_ckpt)
        # Sampling smoke
        smoke_tag = ""
        if epoch % config.sample_every == 0:
            stats = sample_smoke_test(denoiser, schedule, config, device)
            smoke_tag = f"  [sample max_abs={stats['max_abs']:.2f}]"
        dt = time.time() - t0
        history.add(
            epoch=epoch,
            train_total=train_metrics["total"],
            train_per_mod={m: train_metrics[f"per_mod_{m}"] for m in MODALITIES},
            val_total=val_metrics["total"],
            val_per_mod={m: val_metrics[f"per_mod_{m}"] for m in MODALITIES},
            lr=cur_lr,
            epoch_time_sec=dt,
        )
        # Print row
        print(f"  {epoch:>3}/{config.epochs:<3} {cur_lr:.2e} "
              f"| {train_metrics['total']:>9.4f} "
              f"({train_metrics['per_mod_text']:.4f} "
              f"{train_metrics['per_mod_audio']:.4f} "
              f"{train_metrics['per_mod_vision']:.4f}) "
              f"| {val_metrics['total']:>8.4f} "
              f"({val_metrics['per_mod_text']:.4f} "
              f"{val_metrics['per_mod_audio']:.4f} "
              f"{val_metrics['per_mod_vision']:.4f}) "
              f"| {'✓' if is_best else ' ':>5} {dt:>7.1f}{smoke_tag}")
        # Save history every epoch (cheap, idempotent)
        save_blob = {"config": asdict(config),
                     "best_epoch": best_epoch, "best_val": best_val,
                     **history.to_dict()}
        with open(history_json, "w") as f:
            json.dump(save_blob, f, indent=2)
        if stopper.step(val_metrics["total"], epoch):
            print(f"  early stop at epoch {epoch} (patience {config.patience})")
            break

    # ---- save final ----
    torch.save({
        "model_state": denoiser.state_dict(),
        "config": asdict(config),
        "epoch": epoch,
        "val_total": float(val_metrics["total"]),
    }, final_ckpt)
    print("=" * 110)
    print(f"Stage 2 training complete.")
    print(f"  best epoch: {best_epoch}  best val: {best_val:.4f}")
    print(f"  best ckpt:    {best_ckpt}")
    print(f"  final ckpt:   {final_ckpt}")
    print(f"  history json: {history_json}")
    return {
        "best_ckpt": str(best_ckpt), "final_ckpt": str(final_ckpt),
        "history_json": str(history_json),
        "best_val": best_val, "best_epoch": best_epoch,
        "history": history.to_dict(),
    }


# ============================================================ CLI
def parse_args(argv: Optional[Sequence[str]] = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="LDI-MSA Stage 2: mask-conditioned denoiser training")
    p.add_argument("--dataset", choices=["mosi", "mosei"], default="mosi")
    p.add_argument("--pkl-path", type=str, default=None)
    p.add_argument("--ae-path", type=str, default=DEFAULT_AE_PATH)
    p.add_argument("--norm-path", type=str, default=DEFAULT_NORM_PATH)
    p.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR)
    p.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR)
    p.add_argument("--save-tag", type=str, default="robust")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cfg-dropout-p", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--clip-x0", type=float, default=3.0)
    p.add_argument("--p-missing", type=float, default=0.3,
                    help="probability that a stream is masked and flagged as missing")
    p.add_argument("--t-min-corrupted", type=int, default=200,
                    help="lower bound on the timestep of samples with a missing stream "
                         "(prevents eps target blow-up at low noise)")
    p.add_argument("--init-from", type=str, default=None,
                    help="Stage 1 checkpoint diff_*_best.pt")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    args = p.parse_args(argv)

    return TrainConfig(
        dataset=args.dataset, pkl_path=args.pkl_path,
        ae_path=args.ae_path, norm_path=args.norm_path,
        save_dir=args.save_dir, log_dir=args.log_dir, save_tag=args.save_tag,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        warmup_epochs=args.warmup_epochs, min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip, seed=args.seed,
        cfg_dropout_p=args.cfg_dropout_p, patience=args.patience,
        sample_every=args.sample_every, num_inference_steps=args.num_inference_steps,
        clip_x0=args.clip_x0,
        p_missing=args.p_missing,
        t_min_corrupted=args.t_min_corrupted,
        init_from=args.init_from,
        num_workers=args.num_workers, pin_memory=args.pin_memory,
        use_amp=not args.no_amp, amp_dtype=args.amp_dtype,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    config = parse_args(argv)
    train_diffusion_robust(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
