"""
Dataset wrapper of LDI-MSA.

Wraps an MMSA-style multimodal dataset (CMU-MOSI / CMU-MOSEI), normalizes the
features of each stream and attaches the stream flags tau in {0, 1}:

    tau = 0  (TAU_CLEAN)    : the stream is observed (z-score normalized features)
    tau = 1  (TAU_MISSING)  : the stream is missing (features zeroed, mask all False)

All training and evaluation in the paper use observed inputs here
(StreamFlagConfig(stochastic=False, fixed_flags=(0, 0, 0))). Missingness is
applied later, in latent space, by the loss mask M.

Design constraints:
    1. One key convention across the project: 'text', 'audio', 'vision'.
       The short keys 't', 'a', 'v' are mapped via `key_aliases`.
    2. Padding is preserved: positions where the base mask is False are forced
       to zero after normalization, so downstream attention masks stay valid.
    3. Shape-agnostic: supports the feature sizes of CMU-MOSI and CMU-MOSEI.
    4. Worker-safe: deterministic per (epoch, idx, base_seed); picklable for
       `num_workers > 0`.

Usage
-----
>>> from ldi.dataset_robust import RobustDataset, StreamFlagConfig, build_dataloader
>>> norm = FeatureNormalizer(); norm.load("norm_mosi.pt")
>>> ds = RobustDataset(base, normalizer=norm,
...                    flag_config=StreamFlagConfig(stochastic=False, fixed_flags=(0, 0, 0)))
>>> loader = build_dataloader(ds, batch_size=64, num_workers=4)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


# ------------------------------------------------------------------ constants
MODALITIES: Tuple[str, str, str] = ("text", "audio", "vision")

# Canonical key aliases: accept the short keys t, a, v and map them to canonical names.
_DEFAULT_KEY_ALIASES: Dict[str, str] = {
    "t": "text", "text": "text",
    "a": "audio", "audio": "audio",
    "v": "vision", "vision": "vision",
}

# Common label keys we will probe for (in priority order)
_LABEL_KEYS: Tuple[str, ...] = ("label", "regression_label", "labels", "y")

# Common mask keys
_MASK_KEYS: Tuple[str, ...] = ("mask", "padding_mask", "valid_mask")

# Stream flag values
TAU_CLEAN: int = 0
TAU_MISSING: int = 1
ALL_TAUS: Tuple[int, int] = (TAU_CLEAN, TAU_MISSING)


# ------------------------------------------------------------------ config
@dataclass
class StreamFlagConfig:
    """
    Per-stream flag configuration.

    Stochastic mode:
        For each stream m independently, tau_m = TAU_MISSING with probability
        p_missing[m], else TAU_CLEAN.

    Deterministic mode:
        If `fixed_flags` is set, every sample gets the same (tau_t, tau_a, tau_v).
        With stochastic=False and no fixed flags, every stream is observed.
    """
    p_missing: Dict[str, float] = field(default_factory=lambda: {
        "text": 0.0, "audio": 0.5, "vision": 0.5,
    })
    stochastic: bool = True
    fixed_flags: Optional[Tuple[int, int, int]] = None

    def __post_init__(self):
        for m in MODALITIES:
            if m not in self.p_missing:
                raise KeyError(f"p_missing missing modality {m!r}")
            pm = self.p_missing[m]
            if not (0.0 <= pm <= 1.0):
                raise ValueError(f"p_missing[{m!r}]={pm} not in [0,1]")
        if self.fixed_flags is not None:
            if len(self.fixed_flags) != 3:
                raise ValueError("fixed_flags must be a 3-tuple (text, audio, vision)")
            for t in self.fixed_flags:
                if t not in ALL_TAUS:
                    raise ValueError(f"fixed_flags has invalid tau={t}")


# ------------------------------------------------------------------ rng utility
def _make_sample_rng(base_seed: int, epoch: int, idx: int) -> torch.Generator:
    """Deterministic per-sample CPU generator, picklable-safe (created fresh each call)."""
    # Mix three integers into a 64-bit seed (avoid collisions).
    # Use a simple linear combination; PyTorch will accept any int64 seed.
    seed = (
        (base_seed & 0xFFFFFFFF)
        ^ ((epoch & 0xFFFF) << 24)
        ^ ((idx & 0xFFFFFF) << 4)
    ) & 0x7FFFFFFFFFFFFFFF
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


# ------------------------------------------------------------------ main class
class RobustDataset(Dataset):
    """
    Wrapper around an MMSA-style base dataset that normalizes features and adds stream flags.

    The base dataset's `__getitem__(i)` must return a dict containing:
        - one feature tensor per modality, keyed by any of:
            text:   'text' or 't'
            audio:  'audio' or 'a'
            vision: 'vision' or 'v'
          each shaped [L, D_modality], dtype any floating type.
        - a boolean (or 0/1) padding mask, shape [L], keyed by one of
          'mask' / 'padding_mask' / 'valid_mask'. True/1 = valid token.
          If absent, an all-True mask is assumed.
        - a scalar label, keyed by one of 'label' / 'regression_label' /
          'labels' / 'y'.

    Returns from __getitem__(i):
        {
          'text':        FloatTensor [L, 768]    z-scored, padded->0, zeroed if missing
          'audio':       FloatTensor [L, D_a]    z-scored, padded->0, zeroed if missing
          'vision':      FloatTensor [L, D_v]    z-scored, padded->0, zeroed if missing
          'text_mask':   BoolTensor  [L]         (False where missing OR padded)
          'audio_mask':  BoolTensor  [L]
          'vision_mask': BoolTensor  [L]
          'tau':         LongTensor  [3]         stream flags (text, audio, vision)
          'label':       FloatTensor scalar      regression label
          'idx':         LongTensor  scalar      original index (debug)
        }
    """

    def __init__(
        self,
        base_dataset: Dataset,
        normalizer: Optional[Any] = None,
        flag_config: Optional[StreamFlagConfig] = None,
        key_aliases: Optional[Mapping[str, str]] = None,
        base_seed: int = 42,
    ):
        super().__init__()
        if not hasattr(base_dataset, "__len__"):
            raise TypeError("base_dataset must implement __len__")
        if not hasattr(base_dataset, "__getitem__"):
            raise TypeError("base_dataset must implement __getitem__")

        self.base = base_dataset
        self.normalizer = normalizer
        self.flag_config = flag_config or StreamFlagConfig()
        self.key_aliases: Dict[str, str] = dict(_DEFAULT_KEY_ALIASES)
        if key_aliases:
            self.key_aliases.update(key_aliases)
        self.base_seed = int(base_seed)
        self._epoch: int = 0

    # --------------------------------------------------------------- public API
    def set_epoch(self, epoch: int) -> None:
        """Call between epochs to vary stochastic flag assignments deterministically."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raw = self.base[int(idx)]
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"base_dataset[{idx}] must return a dict-like, got {type(raw).__name__}"
            )

        # 1. Extract modalities + padding mask + label using alias map.
        feats = self._extract_modalities(raw)        # canonical-keyed dict
        base_mask = self._extract_mask(raw, ref_len=feats["text"].shape[0])
        label = self._extract_label(raw)

        # 2. Per-sample deterministic RNG.
        rng = _make_sample_rng(self.base_seed, self._epoch, int(idx))

        # 3. Stream flags (one per modality).
        tau = self._sample_flags(rng)                # LongTensor [3]

        # 4. Normalize each modality (z-score / clip), keep dtype float32.
        for m in MODALITIES:
            x = feats[m]
            if not torch.is_floating_point(x):
                x = x.float()
            x = x.contiguous()
            if self.normalizer is not None:
                try:
                    x = self.normalizer.normalize(x, m, warn_on_constant_variation=False)
                except TypeError:
                    x = self.normalizer.normalize(x, m)
            else:
                x = x.to(torch.float32)
            feats[m] = x

        # 5. Zero missing streams and update masks.
        out_masks: Dict[str, torch.Tensor] = {}
        for i, m in enumerate(MODALITIES):
            x = feats[m]                              # [L, D]
            mask_m = base_mask.clone()                # [L] bool
            tau_m = int(tau[i].item())

            if tau_m == TAU_MISSING:
                x = torch.zeros_like(x)
                mask_m = torch.zeros_like(mask_m)

            # SAFETY: enforce padding-zero regardless of code path.
            x = x * mask_m.to(x.dtype).unsqueeze(-1)
            feats[m] = x.contiguous()
            out_masks[f"{m}_mask"] = mask_m

        # 6. Build the final canonical sample dict.
        out: Dict[str, torch.Tensor] = {
            "text":   feats["text"],
            "audio":  feats["audio"],
            "vision": feats["vision"],
            **out_masks,
            "tau":    tau,
            "label":  label,
            "idx":    torch.tensor(int(idx), dtype=torch.long),
        }
        return out

    # --------------------------------------------------------------- helpers
    def _extract_modalities(self, raw: Mapping) -> Dict[str, torch.Tensor]:
        """Pull the three modalities using alias map. Validates shapes."""
        out: Dict[str, torch.Tensor] = {}
        # Build reverse alias: canonical -> first-matching source key in raw
        for src_key, canon in self.key_aliases.items():
            if canon in MODALITIES and canon not in out and src_key in raw:
                v = raw[src_key]
                if not isinstance(v, torch.Tensor):
                    v = torch.as_tensor(v)
                if v.ndim != 2:
                    raise ValueError(
                        f"modality {canon!r} (from key {src_key!r}) must be 2D [L,D], "
                        f"got shape {tuple(v.shape)}"
                    )
                out[canon] = v
        missing_mods = [m for m in MODALITIES if m not in out]
        if missing_mods:
            raise KeyError(
                f"base dataset sample missing modality keys: {missing_mods}; "
                f"available raw keys: {list(raw.keys())}"
            )
        # Shape sanity: all modalities must share L (the sequence length).
        L_set = {out[m].shape[0] for m in MODALITIES}
        if len(L_set) != 1:
            raise ValueError(
                f"modalities have inconsistent seq lens: "
                + ", ".join(f"{m}.L={out[m].shape[0]}" for m in MODALITIES)
            )
        return out

    @staticmethod
    def _extract_mask(raw: Mapping, ref_len: int) -> torch.Tensor:
        for k in _MASK_KEYS:
            if k in raw:
                m = raw[k]
                if not isinstance(m, torch.Tensor):
                    m = torch.as_tensor(m)
                if m.ndim != 1 or m.shape[0] != ref_len:
                    raise ValueError(
                        f"mask {k!r} expected shape [{ref_len}], got {tuple(m.shape)}"
                    )
                return m.to(torch.bool)
        # Default: all valid
        return torch.ones(ref_len, dtype=torch.bool)

    @staticmethod
    def _extract_label(raw: Mapping) -> torch.Tensor:
        for k in _LABEL_KEYS:
            if k in raw:
                v = raw[k]
                if not isinstance(v, torch.Tensor):
                    v = torch.as_tensor(v)
                return v.to(torch.float32).squeeze()
        raise KeyError(
            f"base dataset sample missing a label; tried {_LABEL_KEYS}, "
            f"available keys: {list(raw.keys())}"
        )

    def _sample_flags(self, rng: torch.Generator) -> torch.Tensor:
        fc = self.flag_config
        if fc.fixed_flags is not None:
            return torch.tensor(fc.fixed_flags, dtype=torch.long)
        if not fc.stochastic:
            return torch.zeros(3, dtype=torch.long)
        u_miss = torch.rand(3, generator=rng)
        tau = torch.full((3,), TAU_CLEAN, dtype=torch.long)
        for i, m in enumerate(MODALITIES):
            if u_miss[i].item() < fc.p_missing[m]:
                tau[i] = TAU_MISSING
        return tau


# ------------------------------------------------------------------ dataloader helpers
def build_dataloader(
    dataset: RobustDataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: Optional[bool] = None,
    drop_last: bool = False,
) -> DataLoader:
    """
    Build a DataLoader with settings recommended for LDI-MSA training.

    Notes on GPU efficiency:
        - pin_memory=True enables zero-copy host->device transfers when paired
          with `non_blocking=True` in `.to(device, non_blocking=True)`.
        - persistent_workers avoids re-forking workers each epoch (huge speedup
          on small datasets like MOSI where epochs are short).
        - num_workers > 0 parallelizes normalization and flag sampling across
          CPU cores while the GPU is busy with the previous batch.
    """
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )


def move_to_device(
    batch: Mapping[str, torch.Tensor],
    device: Any,
    non_blocking: bool = True,
) -> Dict[str, torch.Tensor]:
    """Move all tensors in a batch dict to `device` with non-blocking transfer."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=non_blocking)
        else:
            out[k] = v
    return out
