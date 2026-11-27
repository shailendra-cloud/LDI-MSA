"""
Training script of the LDI-MSA autoencoder (frozen encoder E and decoder D).

Trains a `MultimodalAE` on clean MOSI or MOSEI features for the latent
diffusion's perceptual compressor. Standard latent-diffusion paradigm:
    - This AE is trained on CLEAN data only (tau = (0, 0, 0)).
    - The trained AE is FROZEN for Stage 2 diffusion training.
    - Stage 2 diffusion learns to denoise / impute in the latent space
      produced by this AE.

Design:
    - 50 epochs, early stopping patience=10 on val loss
    - batch_size=64, AdamW (wd=1e-5), lr=1e-3 with 5-epoch warmup + cosine decay
    - bf16 autocast on CUDA (fp32 on CPU)
    - grad_clip=1.0
    - Equal loss weighting across modalities (no rescaling)
    - Best-val checkpoint + final-epoch checkpoint to `checkpoint_dir`
    - JSON history + matplotlib loss curve plot to `log_dir`
    - Seed 42 baked into torch / numpy / random

Usage
-----
As a CLI script:
    python -m ldi.train_ae --dataset mosi --epochs 50
    python -m ldi.train_ae --dataset mosei --epochs 50 --batch-size 128

As an importable function:
    from ldi.train_ae import TrainConfig, train_ae
    cfg = TrainConfig(dataset="mosi", epochs=30)
    history = train_ae(cfg)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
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
from ldi.autoencoder import (
    MultimodalAE, masked_mse_loss, save_checkpoint, load_checkpoint,
)


# ------------------------------------------------------------------ defaults
DEFAULT_CHECKPOINT_DIR = "checkpoints"
DEFAULT_LOG_DIR = "logs"

# Default data paths per dataset (override via TrainConfig if needed)
_DEFAULT_PATHS: Dict[str, Dict[str, str]] = {
    "mosi": {
        "pkl": "data/CMU-MOSI/aligned_50.pkl",
        "norm": "checkpoints/norm_mosi.pt",
    },
    "mosei": {
        "pkl": "data/CMU-MOSEI/aligned_50.pkl",
        "norm": "checkpoints/norm_mosei.pt",
    },
}


# ------------------------------------------------------------------ config
@dataclass
class TrainConfig:
    """Training configuration. All locked-design hyperparameters live here."""
    dataset: str = "mosi"                       # 'mosi' or 'mosei'
    # Hyperparams
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.0                   # cosine decay floor; set > 0 to avoid lr=0 at end
    grad_clip: float = 1.0
    # Model
    latent_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.0
    # AMP
    use_amp: bool = True
    amp_dtype: str = "bfloat16"                 # 'bfloat16' or 'float16'
    # Schedule / early stopping
    patience: int = 10                          # epochs without val improvement before stop
    min_delta: float = 1e-5                     # minimum val-loss decrease to count as improvement
    # Reproducibility
    seed: int = 42
    # Dataloader
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    # Paths (auto-derived from dataset if None)
    pkl_path: Optional[str] = None
    norm_path: Optional[str] = None
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    log_dir: str = DEFAULT_LOG_DIR
    # Split keys
    train_split: str = "train"
    val_split: str = "valid"                    # MVCF MOSI uses 'valid', MOSEI sometimes 'val'
    # Device
    device: Optional[str] = None                # 'cuda' / 'cpu' / None = auto
    # Behavior
    log_every: int = 0                          # log per-step every N steps (0 = epoch only)
    save_history: bool = True
    save_plot: bool = True
    plot_format: str = "png"

    def __post_init__(self):
        if self.dataset not in ("mosi", "mosei"):
            raise ValueError(f"dataset must be 'mosi' or 'mosei', got {self.dataset!r}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ValueError(
                f"warmup_epochs must be in [0, epochs); got "
                f"{self.warmup_epochs} with epochs={self.epochs}"
            )
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if not (0.0 <= self.min_lr_ratio < 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1), got {self.min_lr_ratio}")
        if self.amp_dtype not in ("bfloat16", "float16"):
            raise ValueError(f"amp_dtype must be 'bfloat16' or 'float16'")
        if self.patience <= 0:
            raise ValueError(f"patience must be > 0, got {self.patience}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}")
        # Auto-disable persistent_workers when num_workers=0 (DataLoader requirement)
        if self.num_workers == 0 and self.persistent_workers:
            self.persistent_workers = False
        # Auto-derive paths if not given
        if self.pkl_path is None:
            self.pkl_path = _DEFAULT_PATHS[self.dataset]["pkl"]
        if self.norm_path is None:
            self.norm_path = _DEFAULT_PATHS[self.dataset]["norm"]


# ------------------------------------------------------------------ data
class MVCFBaseDataset(Dataset):
    """
    Adaptive wrapper around an MMSA-style pkl split. Auto-detects:
        modality keys ('text'/'t', 'audio'/'a', 'vision'/'v')
        label keys ('labels' / 'regression_labels' / ...)
        padding info ('lengths' / 'mask' / none)
    Returns per-sample dicts compatible with `RobustDataset`.

    """
    _T = ['text', 't', 'text_bert', 'language']
    _A = ['audio', 'a', 'acoustic']
    _V = ['vision', 'v', 'visual']
    _LBL = ['regression_labels', 'labels', 'label', 'regression_label', 'y']
    _LEN = ['lengths', 'audio_lengths', 'vision_lengths', 'text_lengths']
    _MASK = ['mask', 'masks', 'padding_mask']

    def __init__(self, pkl_data_or_dict, split: Optional[str] = None):
        if isinstance(pkl_data_or_dict, dict) and split is not None and split in pkl_data_or_dict:
            d = pkl_data_or_dict[split]
        else:
            d = pkl_data_or_dict
        if not isinstance(d, dict):
            raise TypeError(f"split content must be a dict, got {type(d).__name__}")

        self.k_t = next((k for k in self._T if k in d), None)
        self.k_a = next((k for k in self._A if k in d), None)
        self.k_v = next((k for k in self._V if k in d), None)
        for name, k in [('text', self.k_t), ('audio', self.k_a), ('vision', self.k_v)]:
            if k is None:
                raise KeyError(
                    f"could not locate {name} key in split (have {list(d.keys())})"
                )
        self.k_lbl = next((k for k in self._LBL if k in d), None)
        if self.k_lbl is None:
            raise KeyError(f"could not locate label key (have {list(d.keys())})")
        self.k_len = next((k for k in self._LEN if k in d), None)
        self.k_mask = next((k for k in self._MASK if k in d), None)

        def to_t(x):
            return torch.as_tensor(np.asarray(x))
        self.text = to_t(d[self.k_t]).float()
        self.audio = to_t(d[self.k_a]).float()
        self.vision = to_t(d[self.k_v]).float()
        # `.reshape(-1)` is safer than `.squeeze()`: stays 1-d even when N=1
        # (squeeze would collapse [1] -> 0-d scalar, breaking __getitem__ indexing).
        self.label = to_t(d[self.k_lbl]).float().reshape(-1)

        for name, x in [('text', self.text), ('audio', self.audio), ('vision', self.vision)]:
            if x.ndim != 3:
                raise ValueError(f"{name} expected [N, L, D], got {tuple(x.shape)}")
        L_set = {self.text.shape[1], self.audio.shape[1], self.vision.shape[1]}
        if len(L_set) != 1:
            raise ValueError(f"modality seq lens differ: {L_set}")
        self.L = self.text.shape[1]
        self.N = self.text.shape[0]
        if self.k_len is not None:
            self.lengths = to_t(d[self.k_len]).long()
            self.masks = None
        elif self.k_mask is not None:
            self.masks = to_t(d[self.k_mask]).bool()
            self.lengths = None
        else:
            self.masks = None
            self.lengths = None

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, i):
        if self.masks is not None:
            mask = self.masks[i]
        elif self.lengths is not None:
            L_eff = int(self.lengths[i].item())
            mask = torch.zeros(self.L, dtype=torch.bool)
            mask[:min(L_eff, self.L)] = True
        else:
            mask = torch.ones(self.L, dtype=torch.bool)
        return {
            't': self.text[i],
            'a': self.audio[i],
            'v': self.vision[i],
            'mask': mask,
            'label': self.label[i].squeeze(),
        }


def _try_load_split(pkl: Any, *candidates: str) -> Tuple[Any, str]:
    """Try several split keys in order; return (split_dict, key_used)."""
    if isinstance(pkl, dict):
        for k in candidates:
            if k in pkl:
                return pkl[k], k
    return pkl, "(root)"


# ------------------------------------------------------------------ schedule
def build_lr_lambda(
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.0,
) -> "callable":
    """
    Returns a callable lambda(step) -> lr_multiplier in [0, 1].
    Linear warmup over warmup_steps, then cosine decay to min_lr_ratio.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if total_steps == warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


# ------------------------------------------------------------------ early stopping
class EarlyStopper:
    """Patience-based early stopping on a monitored metric (lower is better)."""

    def __init__(self, patience: int, min_delta: float = 0.0):
        if patience <= 0:
            raise ValueError(f"patience must be > 0, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best: float = float("inf")
        self.best_epoch: int = -1
        self.bad_epochs: int = 0

    def step(self, value: float, epoch: int) -> bool:
        """
        Update with a new value. Returns True if training should stop.
        Improvement is `value < best - min_delta`.
        """
        improved = value < self.best - self.min_delta
        if improved:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


# ------------------------------------------------------------------ history
class TrainHistory:
    """Collects per-epoch metrics; saves JSON; optionally plots."""

    def __init__(self):
        self.epoch: List[int] = []
        self.train_total: List[float] = []
        self.train_per_mod: Dict[str, List[float]] = {m: [] for m in MODALITIES}
        self.val_total: List[float] = []
        self.val_per_mod: Dict[str, List[float]] = {m: [] for m in MODALITIES}
        self.lr: List[float] = []
        self.epoch_time_sec: List[float] = []

    def add(
        self,
        epoch: int,
        train_total: float,
        train_per_mod: Mapping[str, float],
        val_total: float,
        val_per_mod: Mapping[str, float],
        lr: float,
        epoch_time_sec: float,
    ) -> None:
        self.epoch.append(int(epoch))
        self.train_total.append(float(train_total))
        self.val_total.append(float(val_total))
        for m in MODALITIES:
            self.train_per_mod[m].append(float(train_per_mod[m]))
            self.val_per_mod[m].append(float(val_per_mod[m]))
        self.lr.append(float(lr))
        self.epoch_time_sec.append(float(epoch_time_sec))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": list(self.epoch),
            "train_total": list(self.train_total),
            "train_per_mod": {m: list(v) for m, v in self.train_per_mod.items()},
            "val_total": list(self.val_total),
            "val_per_mod": {m: list(v) for m, v in self.val_per_mod.items()},
            "lr": list(self.lr),
            "epoch_time_sec": list(self.epoch_time_sec),
        }

    def save_json(self, path: Any) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def plot(self, path: Any) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available; skipping plot")
            return
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(self.epoch, self.train_total, label="train", lw=1.5)
        axes[0].plot(self.epoch, self.val_total, label="val", lw=1.5)
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("total masked MSE")
        axes[0].set_title("Total loss"); axes[0].set_yscale("log")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)
        for m in MODALITIES:
            axes[1].plot(self.epoch, self.train_per_mod[m], label=f"train/{m}", lw=1.2)
            axes[1].plot(self.epoch, self.val_per_mod[m], label=f"val/{m}",
                         lw=1.2, linestyle="--")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("per-modality loss")
        axes[1].set_title("Per-modality"); axes[1].set_yscale("log")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
        axes[2].plot(self.epoch, self.lr, lw=1.5)
        axes[2].set_xlabel("epoch"); axes[2].set_ylabel("learning rate")
        axes[2].set_title("LR schedule"); axes[2].grid(True, alpha=0.3)
        plt.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------ reproducibility
def set_seed(seed: int) -> None:
    """Seed python, numpy, torch (CPU + CUDA), and the torch deterministic algorithms flag."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Make cudnn deterministic if available (slightly slower; OK for AE training scale)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ------------------------------------------------------------------ epoch loops
def _move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return move_to_device(batch, device, non_blocking=True)


def train_one_epoch(
    model: MultimodalAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    device: torch.device,
    grad_clip: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler],
    log_every: int = 0,
) -> Tuple[float, Dict[str, float]]:
    """
    Run one training epoch. Returns (avg_total_loss, avg_per_mod_loss).

    Losses are token-weighted averages over the epoch (so batches with more
    valid tokens contribute more — consistent with masked_mse_loss('mean_token')).
    """
    model.train()
    n_steps = 0
    sum_total = 0.0
    sum_per_mod: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    for step, batch in enumerate(loader):
        batch = _move_batch(batch, device)
        optimizer.zero_grad()

        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp else _nullcontext()
        )
        with amp_ctx:
            x_hat, _ = model(batch)
            loss, per = masked_mse_loss(x_hat, batch)

        # bf16 doesn't need GradScaler; fp16 does.
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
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
def validate(
    model: MultimodalAE,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[float, Dict[str, float]]:
    """Run validation pass. Returns (avg_total_loss, avg_per_mod_loss)."""
    model.eval()
    n_steps = 0
    sum_total = 0.0
    sum_per_mod: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    for batch in loader:
        batch = _move_batch(batch, device)
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp else _nullcontext()
        )
        with amp_ctx:
            x_hat, _ = model(batch)
            loss, per = masked_mse_loss(x_hat, batch)
        sum_total += float(loss.item())
        for m in MODALITIES:
            sum_per_mod[m] += float(per[m].item())
        n_steps += 1
    avg_total = sum_total / max(1, n_steps)
    avg_per_mod = {m: sum_per_mod[m] / max(1, n_steps) for m in MODALITIES}
    return avg_total, avg_per_mod


# ------------------------------------------------------------------ null context
class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False


# ------------------------------------------------------------------ main entrypoint
def train_ae(config: TrainConfig) -> Dict[str, Any]:
    """
    Run full training. Returns a result dict with history, best metrics, and paths.
    """
    set_seed(config.seed)

    # Device
    if config.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    # AMP only enables on CUDA — on CPU bfloat16 autocast still works but we
    # treat use_amp=False on CPU as default safe behavior.
    use_amp = config.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
    scaler = (torch.amp.GradScaler() if (use_amp and amp_dtype == torch.float16) else None)

    # ----- Load data
    pkl_path = Path(config.pkl_path)
    norm_path = Path(config.norm_path)
    if not pkl_path.exists():
        raise FileNotFoundError(f"pkl not found: {pkl_path}")
    if not norm_path.exists():
        raise FileNotFoundError(f"normalizer not found: {norm_path}")
    with open(pkl_path, "rb") as f:
        pkl = pickle.load(f)
    norm = FeatureNormalizer(); norm.load(norm_path)

    train_raw, train_key = _try_load_split(pkl, config.train_split, "train")
    val_raw, val_key = _try_load_split(
        pkl, config.val_split, "valid", "val", "dev", "test",
    )
    print(f"Splits used: train={train_key!r}  val={val_key!r}")
    train_base = MVCFBaseDataset(train_raw)
    val_base = MVCFBaseDataset(val_raw)
    print(f"  train N={train_base.N}  L={train_base.L}")
    print(f"  val   N={val_base.N}")

    # ----- Build RobustDataset (clean only)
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

    # ----- Build model
    dims = {"text": train_base.text.shape[-1],
            "audio": train_base.audio.shape[-1],
            "vision": train_base.vision.shape[-1]}
    print(f"  modality dims: {dims}")
    model = MultimodalAE(
        dims=dims,
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(device)
    print(f"  trainable params: {model.trainable_parameters():,}")

    # ----- Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = steps_per_epoch * config.warmup_epochs
    lr_lambda = build_lr_lambda(total_steps, warmup_steps, min_lr_ratio=config.min_lr_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----- Paths
    ckpt_dir = Path(config.checkpoint_dir)
    log_dir = Path(config.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"ae_{config.dataset}_best.pt"
    final_ckpt = ckpt_dir / f"ae_{config.dataset}_final.pt"
    history_json = log_dir / f"ae_{config.dataset}_history.json"
    history_plot = log_dir / f"ae_{config.dataset}_curves.{config.plot_format}"

    # ----- Training loop
    history = TrainHistory()
    stopper = EarlyStopper(patience=config.patience, min_delta=config.min_delta)
    print(f"\nDevice: {device}  AMP: {use_amp} ({config.amp_dtype})  "
          f"grad_clip: {config.grad_clip}  total_steps: {total_steps}")
    print("=" * 100)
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
        train_total, train_per = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            grad_clip=config.grad_clip, use_amp=use_amp,
            amp_dtype=amp_dtype, scaler=scaler, log_every=config.log_every,
        )
        val_total, val_per = validate(
            model, val_loader, device, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0
        history.add(epoch, train_total, train_per, val_total, val_per, cur_lr, dt)

        is_best = val_total < stopper.best - stopper.min_delta
        if is_best:
            save_checkpoint(model, best_ckpt, extra={
                "epoch": epoch, "val_total": val_total,
                "val_per_mod": val_per, "config": asdict(config),
            })

        should_stop = stopper.step(val_total, epoch)

        row = (
            f"{epoch:>4d}/{config.epochs:>2d} {cur_lr:>10.2e} | "
            f"{train_total:>9.4f} "
            f"({train_per['text']:>7.4f} {train_per['audio']:>7.4f} {train_per['vision']:>7.4f}) | "
            f"{val_total:>9.4f} "
            f"({val_per['text']:>7.4f} {val_per['audio']:>7.4f} {val_per['vision']:>7.4f}) | "
            f"{'✓' if is_best else '':>5s} {dt:>8.1f}"
        )
        print(row)

        if should_stop:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(best epoch {stopper.best_epoch}, val {stopper.best:.4f})")
            break

    # ----- Save final + history + plot
    save_checkpoint(model, final_ckpt, extra={
        "epoch": history.epoch[-1] if history.epoch else 0,
        "val_total": history.val_total[-1] if history.val_total else float("nan"),
        "config": asdict(config),
    })
    if config.save_history:
        history.save_json(history_json)
    if config.save_plot:
        history.plot(history_plot)

    print("\n" + "=" * 100)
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
    }


# ------------------------------------------------------------------ CLI
def parse_args(argv: Optional[List[str]] = None) -> TrainConfig:
    p = argparse.ArgumentParser(
        description="Stage 1 training for LDI-MSA autoencoder."
    )
    p.add_argument("--dataset", choices=["mosi", "mosei"], default="mosi")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--min-lr-ratio", type=float, default=0.0,
                   help="cosine decay floor (default 0.0; set >0 to keep lr above zero)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast")
    p.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pkl-path", type=str, default=None)
    p.add_argument("--norm-path", type=str, default=None)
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
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        pkl_path=args.pkl_path,
        norm_path=args.norm_path,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        device=args.device,
        log_every=args.log_every,
    )


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    cfg = parse_args(argv)
    return train_ae(cfg)


if __name__ == "__main__":
    main()
