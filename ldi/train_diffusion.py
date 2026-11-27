"""
Stage 1 training of the LDI-MSA latent denoiser on complete latents.

Trains the `JointDenoiser` on AE-encoded latents from CMU-MOSI / MOSEI.
The autoencoder is **frozen** during this stage (standard latent
diffusion paradigm; the AE is a fixed perceptual compressor).

Pipeline per training step
--------------------------
    batch          ←  RobustDataset(flag_config=observed)        # tau = (0,0,0)
    z_dict         ←  frozen_ae.encode_all(batch)                # {m: [B, L, D]}
    z              ←  stack(z_dict, dim=2)                       # [B, L, M, D]
    masks          ←  stack(batch[mask_keys], dim=2)             # [B, L, M]
    t              ←  Uniform({0..T-1}, B)
    eps            ←  Normal(0, I), zeroed at padding
    z_t            ←  schedule.q_sample(z, t, eps)
    tau            ←  cfg_dropout(batch['tau'], p=0.1)           # null with p=0.1
    eps_hat        ←  denoiser(z_t, t, tau, masks)
    loss           ←  masked_eps_loss(eps_hat, eps, masks)
    loss.backward(); optimizer.step(); scheduler.step()

Design:
    Epochs                 100
    Batch size             32
    LR / Optimizer         AdamW(lr=5e-4, wd=1e-5)
    Schedule               Linear warmup 10 epochs → cosine to min_lr_ratio=0.01
    Grad clip              1.0
    AMP                    bf16 autocast on CUDA
    CFG dropout            p=0.1 during training
    Patience               15
    Sample smoke           Every 10 epochs (DDIM 50 steps + clip_x0=3)
    Reproducibility        seed=42
    Best ckpt              <ckpt_dir>/diff_<dataset>_best.pt

Usage
-----
    python -m ldi.train_diffusion --dataset mosi --epochs 100
    python -m ldi.train_diffusion --dataset mosi --epochs 50 --batch-size 64 --lr 3e-4

    from ldi.train_diffusion import TrainConfig, train_diffusion
    cfg = TrainConfig(dataset="mosi", epochs=30)
    history = train_diffusion(cfg)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ldi.normalize import FeatureNormalizer
from ldi.dataset_robust import (
    RobustDataset, StreamFlagConfig, TAU_CLEAN, MODALITIES,
    build_dataloader, move_to_device,
)
from ldi.autoencoder import MultimodalAE, load_checkpoint as load_ae_ckpt
from ldi.diffusion import (
    NoiseSchedule, JointDenoiser, DDIMSampler, NULL_TAU,
    masked_eps_loss, cfg_dropout, build_diffusion_model,
)
from ldi.train_ae import (
    MVCFBaseDataset, EarlyStopper, TrainHistory,
    set_seed, build_lr_lambda,
)


# ============================================================ defaults
DEFAULT_CHECKPOINT_DIR = "checkpoints"
DEFAULT_LOG_DIR = "logs"

_DEFAULT_PATHS: Dict[str, Dict[str, str]] = {
    "mosi": {
        "pkl": "data/CMU-MOSI/aligned_50.pkl",
        "norm": "checkpoints/norm_mosi.pt",
        "ae": "checkpoints/ae_mosi_best.pt",
    },
    "mosei": {
        "pkl": "data/CMU-MOSEI/aligned_50.pkl",
        "norm": "checkpoints/norm_mosei.pt",
        "ae": "checkpoints/ae_mosei_best.pt",
    },
}


# ============================================================ config
@dataclass
class TrainConfig:
    """Stage 2 (diffusion) training configuration."""
    dataset: str = "mosi"
    # Diffusion hyperparams
    num_timesteps: int = 1000
    cosine_s: float = 0.008
    cfg_dropout_p: float = 0.1
    # Model size
    latent_dim: int = 128
    model_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    seq_len: int = 50
    diff_dropout: float = 0.0
    # Training hyperparams
    epochs: int = 100
    batch_size: int = 32
    lr: float = 5e-4
    weight_decay: float = 1e-5
    warmup_epochs: int = 10
    min_lr_ratio: float = 0.01
    grad_clip: float = 1.0
    # AMP
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    # Schedule / early stopping
    patience: int = 15
    min_delta: float = 1e-5
    # Sampling smoke during training
    sample_every: int = 10                  # epochs; 0 to disable
    num_inference_steps: int = 50
    clip_x0: float = 3.0
    # Reproducibility
    seed: int = 42
    # Dataloader
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    # Paths (auto-derived from dataset if None)
    pkl_path: Optional[str] = None
    norm_path: Optional[str] = None
    ae_path: Optional[str] = None
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    log_dir: str = DEFAULT_LOG_DIR
    # Splits
    train_split: str = "train"
    val_split: str = "valid"
    # Device
    device: Optional[str] = None
    # Behavior
    log_every: int = 0                      # log per-step every N (0 = epoch only)
    save_history: bool = True
    save_plot: bool = True
    plot_format: str = "png"

    def __post_init__(self):
        if self.dataset not in ("mosi", "mosei"):
            raise ValueError(f"dataset must be 'mosi' or 'mosei', got {self.dataset!r}")
        for name, val in [("epochs", self.epochs), ("batch_size", self.batch_size),
                          ("num_timesteps", self.num_timesteps),
                          ("latent_dim", self.latent_dim), ("model_dim", self.model_dim),
                          ("num_layers", self.num_layers), ("num_heads", self.num_heads),
                          ("seq_len", self.seq_len)]:
            if val <= 0:
                raise ValueError(f"{name} must be > 0, got {val}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ValueError(
                f"warmup_epochs must be in [0, epochs); got "
                f"{self.warmup_epochs} with epochs={self.epochs}"
            )
        if not (0.0 <= self.min_lr_ratio < 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1), got {self.min_lr_ratio}")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.amp_dtype not in ("bfloat16", "float16"):
            raise ValueError(f"amp_dtype must be 'bfloat16' or 'float16'")
        if not (0.0 <= self.cfg_dropout_p <= 1.0):
            raise ValueError(f"cfg_dropout_p must be in [0, 1], got {self.cfg_dropout_p}")
        if self.patience <= 0:
            raise ValueError(f"patience must be > 0, got {self.patience}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}")
        if self.sample_every < 0:
            raise ValueError(f"sample_every must be >= 0 (0 = disabled), got {self.sample_every}")
        if self.num_inference_steps <= 0 or self.num_inference_steps > self.num_timesteps:
            raise ValueError(
                f"num_inference_steps in (0, num_timesteps], got {self.num_inference_steps}"
            )
        if self.clip_x0 is not None and self.clip_x0 <= 0:
            raise ValueError(f"clip_x0 must be > 0 (or None), got {self.clip_x0}")
        # Auto-coerce persistent_workers when num_workers=0
        if self.num_workers == 0 and self.persistent_workers:
            self.persistent_workers = False
        # Auto-derive paths
        if self.pkl_path is None:
            self.pkl_path = _DEFAULT_PATHS[self.dataset]["pkl"]
        if self.norm_path is None:
            self.norm_path = _DEFAULT_PATHS[self.dataset]["norm"]
        if self.ae_path is None:
            self.ae_path = _DEFAULT_PATHS[self.dataset]["ae"]


# ============================================================ helpers
def _try_load_split(pkl: Any, *candidates: str) -> Tuple[Any, str]:
    """Try several split keys in order; return (split_dict, key_used)."""
    if isinstance(pkl, dict):
        for k in candidates:
            if k in pkl:
                return pkl[k], k
    return pkl, "(root)"


def load_frozen_ae(ae_path: Any, device: torch.device) -> MultimodalAE:
    """
    Load an AE checkpoint, FREEZE all parameters (requires_grad=False),
    set to eval mode, move to device.
    """
    ae, _ = load_ae_ckpt(ae_path, map_location="cpu")
    ae = ae.to(device).eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


@torch.no_grad()
def encode_batch_to_latents(
    ae: MultimodalAE,
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encode a `RobustDataset`-style batch into the stacked latent format
    used by the diffusion denoiser.

    Returns:
        z:      [B, L, M, latent_dim]   AE.encode output, padding-zeroed
        masks:  [B, L, M] bool           per-modality validity mask
    """
    batch = move_to_device(batch, device, non_blocking=True)
    z_dict = ae.encode_all(batch)                           # {m: [B, L, D]}
    z = torch.stack([z_dict[m] for m in MODALITIES], dim=2)  # [B, L, M, D]
    masks = torch.stack([batch[f"{m}_mask"] for m in MODALITIES], dim=2)
    return z, masks, batch


# ============================================================ context manager
class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False


# ============================================================ epoch loops
def train_one_epoch_diffusion(
    denoiser: JointDenoiser,
    ae: MultimodalAE,
    schedule: NoiseSchedule,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    device: torch.device,
    grad_clip: float,
    cfg_dropout_p: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler],
    log_every: int = 0,
) -> Tuple[float, Dict[str, float]]:
    """
    Run one diffusion training epoch. Returns (avg_total_loss, avg_per_mod_loss).
    """
    denoiser.train()
    ae.eval()  # always frozen
    n_steps = 0
    sum_total = 0.0
    sum_per_mod: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    for step, batch in enumerate(loader):
        optimizer.zero_grad()

        # Encode latents (no grad through AE)
        with torch.no_grad():
            z, masks, batch_dev = encode_batch_to_latents(ae, batch, device)

        # Sample diffusion noise + timestep
        B = z.shape[0]
        t = torch.randint(0, schedule.T, (B,), device=device)
        eps = torch.randn_like(z) * masks.unsqueeze(-1).to(z.dtype)
        # Forward noise
        z_t = schedule.q_sample(z, t, eps)

        # CFG dropout on tau
        tau = batch_dev["tau"].to(device)
        tau = cfg_dropout(tau, p=cfg_dropout_p)

        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp else _nullcontext()
        )
        with amp_ctx:
            eps_hat = denoiser(z_t, t, tau, masks)
            loss, per = masked_eps_loss(eps_hat, eps, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), max_norm=grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        sum_total += float(loss.item())
        for m in MODALITIES:
            sum_per_mod[m] += float(per[m].item())
        n_steps += 1
        if log_every > 0 and (step + 1) % log_every == 0:
            print(f"    [step {step + 1}] loss={loss.item():.4f}")

    avg_total = sum_total / max(1, n_steps)
    avg_per_mod = {m: sum_per_mod[m] / max(1, n_steps) for m in MODALITIES}
    return avg_total, avg_per_mod


@torch.no_grad()
def validate_diffusion(
    denoiser: JointDenoiser,
    ae: MultimodalAE,
    schedule: NoiseSchedule,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    val_seed: int = 0,
) -> Tuple[float, Dict[str, float]]:
    """
    Validation pass. Uses a fixed seed for noise+timestep sampling so val loss is
    comparable across epochs (diffusion val loss is otherwise very noisy).
    """
    denoiser.eval()
    ae.eval()
    n_steps = 0
    sum_total = 0.0
    sum_per_mod: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    gen = torch.Generator(device=device)
    gen.manual_seed(val_seed)

    for step, batch in enumerate(loader):
        z, masks, batch_dev = encode_batch_to_latents(ae, batch, device)
        B = z.shape[0]
        t = torch.randint(0, schedule.T, (B,), generator=gen, device=device)
        eps = torch.randn(z.shape, generator=gen, device=device, dtype=z.dtype)
        eps = eps * masks.unsqueeze(-1).to(z.dtype)
        z_t = schedule.q_sample(z, t, eps)
        # No CFG dropout in val (use real tau)
        tau = batch_dev["tau"].to(device)
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp else _nullcontext()
        )
        with amp_ctx:
            eps_hat = denoiser(z_t, t, tau, masks)
            loss, per = masked_eps_loss(eps_hat, eps, masks)
        sum_total += float(loss.item())
        for m in MODALITIES:
            sum_per_mod[m] += float(per[m].item())
        n_steps += 1

    avg_total = sum_total / max(1, n_steps)
    avg_per_mod = {m: sum_per_mod[m] / max(1, n_steps) for m in MODALITIES}
    return avg_total, avg_per_mod


@torch.no_grad()
def sample_smoke_test(
    denoiser: JointDenoiser,
    schedule: NoiseSchedule,
    config: TrainConfig,
    device: torch.device,
    sample_seed: int = 0,
) -> Dict[str, float]:
    """
    Quick DDIM sample to monitor training. Returns magnitude statistics.

    A healthy diffusion model produces samples in a reasonable range
    (e.g., max abs < 10 for LayerNorm'd latents). Diverged training produces
    NaN/Inf or values that explode.
    """
    denoiser.eval()
    sampler = DDIMSampler(schedule, num_steps=config.num_inference_steps,
                          eta=0.0, clip_x0=config.clip_x0)
    B = 2
    shape = (B, config.seq_len, len(MODALITIES), config.latent_dim)
    tau = torch.zeros(B, len(MODALITIES), dtype=torch.long, device=device)
    masks = torch.ones(B, config.seq_len, len(MODALITIES), dtype=torch.bool, device=device)
    gen = torch.Generator(device=device); gen.manual_seed(sample_seed)
    x = sampler.sample(denoiser, shape=shape, tau=tau, masks=masks,
                       device=device, generator=gen, guidance_scale=1.0)
    return {
        "max_abs": float(x.abs().max().item()),
        "mean_abs": float(x.abs().mean().item()),
        "std": float(x.std().item()),
        "has_nan": bool(torch.isnan(x).any().item()),
        "has_inf": bool(torch.isinf(x).any().item()),
    }


# ============================================================ main entrypoint
def train_diffusion(config: TrainConfig) -> Dict[str, Any]:
    """Run full Stage 2 training. Returns dict with history + checkpoints."""
    set_seed(config.seed)

    if config.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    use_amp = config.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
    scaler = (torch.amp.GradScaler() if (use_amp and amp_dtype == torch.float16) else None)

    # ----- Verify paths exist
    for label, path in [("pkl_path", config.pkl_path),
                         ("norm_path", config.norm_path),
                         ("ae_path", config.ae_path)]:
        if not Path(path).exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    # ----- Load data
    with open(config.pkl_path, "rb") as f:
        pkl = pickle.load(f)
    norm = FeatureNormalizer(); norm.load(config.norm_path)
    train_raw, train_key = _try_load_split(pkl, config.train_split, "train")
    val_raw, val_key = _try_load_split(
        pkl, config.val_split, "valid", "val", "dev", "test",
    )
    print(f"Splits used: train={train_key!r}  val={val_key!r}")
    train_base = MVCFBaseDataset(train_raw)
    val_base = MVCFBaseDataset(val_raw)
    print(f"  train N={train_base.N}  L={train_base.L}")
    print(f"  val   N={val_base.N}")

    # ----- Stage 2 trains on CLEAN latents
    clean_cfg = StreamFlagConfig(stochastic=False,
                                 fixed_flags=(TAU_CLEAN, TAU_CLEAN, TAU_CLEAN))
    train_ds = RobustDataset(train_base, normalizer=norm,
                              flag_config=clean_cfg, base_seed=config.seed)
    val_ds = RobustDataset(val_base, normalizer=norm,
                            flag_config=clean_cfg, base_seed=config.seed)
    train_loader = build_dataloader(
        train_ds, batch_size=config.batch_size, num_workers=config.num_workers,
        pin_memory=config.pin_memory, persistent_workers=config.persistent_workers,
        shuffle=True, drop_last=False,
    )
    val_loader = build_dataloader(
        val_ds, batch_size=config.batch_size, num_workers=config.num_workers,
        pin_memory=config.pin_memory, persistent_workers=config.persistent_workers,
        shuffle=False, drop_last=False,
    )

    # ----- Load frozen AE
    ae = load_frozen_ae(config.ae_path, device)
    n_frozen = sum(p.numel() for p in ae.parameters())
    print(f"\nFrozen AE loaded: {n_frozen:,} params (all requires_grad=False)")

    # ----- Verify latent dim from AE matches config
    expected_d = ae.latent_dims[MODALITIES[0]]
    if any(ae.latent_dims[m] != expected_d for m in MODALITIES):
        raise ValueError(
            f"non-uniform AE latent dims {ae.latent_dims}; current diffusion "
            f"design requires uniform latent_dim across modalities"
        )
    if expected_d != config.latent_dim:
        raise ValueError(
            f"AE latent_dim {expected_d} != config.latent_dim {config.latent_dim}; "
            f"either retrain AE or fix config"
        )

    # ----- Build diffusion model + schedule
    denoiser, schedule = build_diffusion_model(
        latent_dim=config.latent_dim,
        model_dim=config.model_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        seq_len=config.seq_len,
        num_timesteps=config.num_timesteps,
        cosine_s=config.cosine_s,
        dropout=config.diff_dropout,
    )
    denoiser = denoiser.to(device)
    schedule.to(device)
    n_trainable = sum(p.numel() for p in denoiser.parameters() if p.requires_grad)
    print(f"Denoiser trainable params: {n_trainable:,}")

    # ----- Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        denoiser.parameters(), lr=config.lr, weight_decay=config.weight_decay,
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = steps_per_epoch * config.warmup_epochs
    lr_lambda = build_lr_lambda(total_steps, warmup_steps,
                                 min_lr_ratio=config.min_lr_ratio)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----- Paths
    ckpt_dir = Path(config.checkpoint_dir)
    log_dir = Path(config.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"diff_{config.dataset}_best.pt"
    final_ckpt = ckpt_dir / f"diff_{config.dataset}_final.pt"
    history_json = log_dir / f"diff_{config.dataset}_history.json"
    history_plot = log_dir / f"diff_{config.dataset}_curves.{config.plot_format}"

    # ----- Training loop
    history = TrainHistory()
    stopper = EarlyStopper(patience=config.patience, min_delta=config.min_delta)
    sample_log: List[Dict[str, float]] = []

    print(f"\nDevice: {device}  AMP: {use_amp} ({config.amp_dtype})  "
          f"grad_clip: {config.grad_clip}  total_steps: {total_steps}")
    print("=" * 110)
    header = (
        f"{'Epoch':>7s} {'LR':>10s} | "
        f"{'Train':>9s} ({'text':>7s} {'audio':>7s} {'vision':>7s}) | "
        f"{'Val':>9s} ({'text':>7s} {'audio':>7s} {'vision':>7s}) | "
        f"{'Best':>5s} {'Time(s)':>8s}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        train_total, train_per = train_one_epoch_diffusion(
            denoiser=denoiser, ae=ae, schedule=schedule,
            loader=train_loader, optimizer=optimizer, scheduler=lr_scheduler,
            device=device, grad_clip=config.grad_clip,
            cfg_dropout_p=config.cfg_dropout_p,
            use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
            log_every=config.log_every,
        )
        val_total, val_per = validate_diffusion(
            denoiser=denoiser, ae=ae, schedule=schedule,
            loader=val_loader, device=device,
            use_amp=use_amp, amp_dtype=amp_dtype,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0

        # NaN guard
        if not math.isfinite(train_total) or not math.isfinite(val_total):
            raise RuntimeError(
                f"Loss diverged to non-finite at epoch {epoch}: "
                f"train={train_total} val={val_total}"
            )

        history.add(epoch, train_total, train_per, val_total, val_per, cur_lr, dt)

        is_best = val_total < stopper.best - stopper.min_delta
        if is_best:
            torch.save({
                "model_state": denoiser.state_dict(),
                "epoch": epoch,
                "val_total": val_total,
                "val_per_mod": val_per,
                "config": asdict(config),
            }, best_ckpt)

        should_stop = stopper.step(val_total, epoch)

        # Periodic sampling smoke
        smoke_marker = ""
        if config.sample_every > 0 and (epoch % config.sample_every == 0):
            stats = sample_smoke_test(denoiser, schedule, config, device)
            sample_log.append({"epoch": epoch, **stats})
            smoke_marker = f"  [sample max_abs={stats['max_abs']:.2f}]"
            if stats["has_nan"] or stats["has_inf"]:
                raise RuntimeError(
                    f"Sampling produced NaN/Inf at epoch {epoch}: {stats}"
                )

        row = (
            f"{epoch:>4d}/{config.epochs:>2d} {cur_lr:>10.2e} | "
            f"{train_total:>9.4f} "
            f"({train_per['text']:>7.4f} {train_per['audio']:>7.4f} {train_per['vision']:>7.4f}) | "
            f"{val_total:>9.4f} "
            f"({val_per['text']:>7.4f} {val_per['audio']:>7.4f} {val_per['vision']:>7.4f}) | "
            f"{'✓' if is_best else '':>5s} {dt:>8.1f}"
        )
        print(row + smoke_marker)

        if should_stop:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(best epoch {stopper.best_epoch}, val {stopper.best:.4f})")
            break

    # ----- Save final + history + plot
    torch.save({
        "model_state": denoiser.state_dict(),
        "epoch": history.epoch[-1] if history.epoch else 0,
        "val_total": history.val_total[-1] if history.val_total else float("nan"),
        "config": asdict(config),
    }, final_ckpt)
    if config.save_history:
        blob = history.to_dict()
        blob["sample_log"] = sample_log
        history_json.parent.mkdir(parents=True, exist_ok=True)
        with open(history_json, "w") as f:
            json.dump(blob, f, indent=2)
    if config.save_plot:
        history.plot(history_plot)

    print("\n" + "=" * 110)
    print(f"Training complete.")
    print(f"  best epoch: {stopper.best_epoch}  best val: {stopper.best:.4f}")
    print(f"  best ckpt:    {best_ckpt}")
    print(f"  final ckpt:   {final_ckpt}")
    if config.save_history:
        print(f"  history json: {history_json}")
    if config.save_plot:
        print(f"  loss plot:    {history_plot}")

    return {
        "best_epoch": stopper.best_epoch,
        "best_val": stopper.best,
        "best_ckpt": str(best_ckpt),
        "final_ckpt": str(final_ckpt),
        "history_json": str(history_json) if config.save_history else None,
        "history_plot": str(history_plot) if config.save_plot else None,
        "history": history.to_dict(),
        "sample_log": sample_log,
    }


# ============================================================ CLI
def parse_args(argv: Optional[List[str]] = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Stage 2 training for LDI-MSA diffusion.")
    p.add_argument("--dataset", choices=["mosi", "mosei"], default="mosi")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-timesteps", type=int, default=1000)
    p.add_argument("--cosine-s", type=float, default=0.008)
    p.add_argument("--cfg-dropout-p", type=float, default=0.1)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--model-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=50)
    p.add_argument("--diff-dropout", type=float, default=0.0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--clip-x0", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pkl-path", type=str, default=None)
    p.add_argument("--norm-path", type=str, default=None)
    p.add_argument("--ae-path", type=str, default=None)
    p.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--log-every", type=int, default=0)
    args = p.parse_args(argv)
    return TrainConfig(
        dataset=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
        grad_clip=args.grad_clip,
        num_timesteps=args.num_timesteps,
        cosine_s=args.cosine_s,
        cfg_dropout_p=args.cfg_dropout_p,
        latent_dim=args.latent_dim,
        model_dim=args.model_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        seq_len=args.seq_len,
        diff_dropout=args.diff_dropout,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        patience=args.patience,
        sample_every=args.sample_every,
        num_inference_steps=args.num_inference_steps,
        clip_x0=args.clip_x0,
        seed=args.seed,
        num_workers=args.num_workers,
        pkl_path=args.pkl_path,
        norm_path=args.norm_path,
        ae_path=args.ae_path,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        device=args.device,
        log_every=args.log_every,
    )


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    cfg = parse_args(argv)
    return train_diffusion(cfg)


if __name__ == "__main__":
    main()
