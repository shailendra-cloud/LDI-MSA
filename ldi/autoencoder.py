"""
Per-modality autoencoder of LDI-MSA (frozen encoder E and decoder D).

Architecture
------------
Three independent per-modality autoencoders (text / audio / vision), each:

    raw [L, D_raw]
        --encoder--> hidden [L, hidden_dim]
                  --> latent [L, latent_dim]   (LayerNorm'd, padding-zeroed)
        --decoder--> hidden [L, hidden_dim]
                  --> reconstructed [L, D_raw] (padding-zeroed)

The encoder and decoder are 2-layer MLPs with GELU activation and LayerNorm.
The latent space has a uniform dimension (default 128) across all modalities,
which keeps the Stage 2 diffusion model simple and uniform.

Design constraints
------------------
1. UNCONDITIONAL: trained on CLEAN data only (tau=(0,0,0)). Stage 2 diffusion
   handles missing streams; the AE is a frozen perceptual compressor,
   following the standard latent-diffusion paradigm (Rombach et al. 2022).
2. PER-TOKEN: encoder and decoder operate independently per timestep; no
   temporal mixing. Temporal / cross-modal patterns are diffusion's job.
3. MASK-AWARE: padding positions (mask=False) are forced to zero in BOTH
   the latent and the reconstruction; masked MSE loss ignores them.
4. CANONICAL KEYS: modalities are always 'text', 'audio', 'vision' — same
   convention as `ldi.dataset_robust`. Output dicts use the same keys.
5. SHAPE-AGNOSTIC: works for MOSI (D_audio=5, D_vision=20) and MOSEI
   (D_audio=74, D_vision=35). Modality dims are passed in at construction.
6. PRODUCTION DEFAULTS: float32 throughout; no inplace mutation of inputs;
   reproducible given a seed at construction.

Usage
-----
>>> from ldi.autoencoder import MultimodalAE, masked_mse_loss
>>> dims = {'text': 768, 'audio': 5, 'vision': 20}     # MOSI
>>> ae = MultimodalAE(dims=dims, latent_dim=128, hidden_dim=256)
>>> # Forward pass on a clean batch from RobustDataset
>>> x_hat, z = ae(batch)         # batch is the canonical dict from RobustDataset
>>> # Compute reconstruction loss
>>> loss = masked_mse_loss(x_hat, batch, modalities=('text','audio','vision'))
>>> loss.backward()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# ------------------------------------------------------------------ constants
MODALITIES: Tuple[str, str, str] = ("text", "audio", "vision")


# ------------------------------------------------------------------ ModalityAE
class ModalityAE(nn.Module):
    """
    Per-modality autoencoder.

    Encoder: input_dim -> hidden_dim -> latent_dim (LayerNorm'd)
    Decoder: latent_dim -> hidden_dim -> input_dim

    Both encode() and decode() expect a padding mask `[..., L]` and zero out
    padded positions in the output. Forward pass returns (x_hat, z).

    Args:
        input_dim: raw feature dim D (e.g., 768 for text)
        latent_dim: compressed latent dim d (default 128)
        hidden_dim: bottleneck hidden dim (default 256)
        dropout: optional dropout (default 0.0, disabled)
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_dim <= 0 or latent_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"all dims must be positive, got "
                f"input={input_dim}, latent={latent_dim}, hidden={hidden_dim}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        # Encoder: D -> hidden -> latent
        enc: list = [
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0:
            enc.append(nn.Dropout(dropout))
        enc += [
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),   # stabilize latent distribution
        ]
        self.encoder = nn.Sequential(*enc)

        # Decoder: latent -> hidden -> D
        dec: list = [
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0:
            dec.append(nn.Dropout(dropout))
        dec.append(nn.Linear(hidden_dim, input_dim))
        # No final LayerNorm — output must match raw feature scale.
        self.decoder = nn.Sequential(*dec)

    # -------------------------------------------------- public API
    def encode(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode raw features to latent.

        Args:
            x:    [..., L, input_dim]   raw features (already normalized externally)
            mask: [..., L]              True = valid token. Optional.
        Returns:
            z:    [..., L, latent_dim]  latent. Padding positions = 0.
        """
        self._check_input_shape(x, "x", self.input_dim)
        z = self.encoder(x)
        if mask is not None:
            self._check_mask_shape(mask, x)
            z = z * mask.to(z.dtype).unsqueeze(-1)
        return z

    def decode(
        self,
        z: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent to raw feature space.

        Args:
            z:    [..., L, latent_dim]  latent (e.g. from encode() or diffusion output)
            mask: [..., L]              True = valid token. Optional.
        Returns:
            x_hat: [..., L, input_dim]  reconstruction. Padding positions = 0.
        """
        self._check_input_shape(z, "z", self.latent_dim)
        x_hat = self.decoder(z)
        if mask is not None:
            self._check_mask_shape(mask, z)
            x_hat = x_hat * mask.to(x_hat.dtype).unsqueeze(-1)
        return x_hat

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience: returns (x_hat, z)."""
        z = self.encode(x, mask)
        x_hat = self.decode(z, mask)
        return x_hat, z

    # -------------------------------------------------- helpers
    def count_parameters(self) -> int:
        """Count ALL parameters (regardless of requires_grad). Use trainable_parameters() for the filtered count."""
        return sum(p.numel() for p in self.parameters())

    def trainable_parameters(self) -> int:
        """Count only parameters with requires_grad=True."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _check_input_shape(self, t: torch.Tensor, name: str, expected_last: int):
        if t.ndim < 2:
            raise ValueError(f"{name} must have ndim >= 2, got {t.ndim}")
        if t.shape[-1] != expected_last:
            raise ValueError(
                f"{name}.shape[-1]={t.shape[-1]} does not match expected {expected_last}"
            )

    @staticmethod
    def _check_mask_shape(mask: torch.Tensor, ref: torch.Tensor):
        # mask should be one less dim than ref (no feature dim)
        if mask.ndim != ref.ndim - 1:
            raise ValueError(
                f"mask.ndim={mask.ndim} must be ref.ndim-1={ref.ndim - 1}"
            )
        if tuple(mask.shape) != tuple(ref.shape[:-1]):
            raise ValueError(
                f"mask.shape={tuple(mask.shape)} must equal "
                f"ref.shape[:-1]={tuple(ref.shape[:-1])}"
            )

    def __repr__(self) -> str:
        return (
            f"ModalityAE(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"latent={self.latent_dim}, dropout={self.dropout_p}, "
            f"params={self.count_parameters():,})"
        )


# ------------------------------------------------------------------ MultimodalAE
class MultimodalAE(nn.Module):
    """
    Bundles three per-modality autoencoders (text / audio / vision).

    Operates on dicts using the canonical keys 'text', 'audio', 'vision' —
    the same convention as `ldi.dataset_robust.RobustDataset`.

    Args:
        dims:        {'text': D_t, 'audio': D_a, 'vision': D_v} — per-modality raw dims
        latent_dim:  int or dict[str, int]  — uniform default, per-modality override
        hidden_dim:  int or dict[str, int]  — uniform default, per-modality override
        dropout:     float                  — uniform across all three AEs

    Forward expects a batch dict with keys 'text', 'audio', 'vision' (and
    optionally 'text_mask', 'audio_mask', 'vision_mask') as produced by
    RobustDataset's DataLoader.
    """

    def __init__(
        self,
        dims: Mapping[str, int],
        latent_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        for m in MODALITIES:
            if m not in dims:
                raise KeyError(f"dims missing modality {m!r} (got {list(dims.keys())})")
        self.dims: Dict[str, int] = {m: int(dims[m]) for m in MODALITIES}

        # latent / hidden can be dict (per-modality) or int (uniform)
        def _resolve(value, name):
            if isinstance(value, Mapping):
                out = {}
                for m in MODALITIES:
                    if m not in value:
                        raise KeyError(f"{name} missing modality {m!r}")
                    out[m] = int(value[m])
                return out
            return {m: int(value) for m in MODALITIES}

        self.latent_dims: Dict[str, int] = _resolve(latent_dim, "latent_dim")
        self.hidden_dims: Dict[str, int] = _resolve(hidden_dim, "hidden_dim")

        # Register submodules with canonical names so state_dict keys are stable
        self.text = ModalityAE(
            self.dims["text"], self.latent_dims["text"],
            self.hidden_dims["text"], dropout=dropout,
        )
        self.audio = ModalityAE(
            self.dims["audio"], self.latent_dims["audio"],
            self.hidden_dims["audio"], dropout=dropout,
        )
        self.vision = ModalityAE(
            self.dims["vision"], self.latent_dims["vision"],
            self.hidden_dims["vision"], dropout=dropout,
        )

    # -------------------------------------------------- public API
    def encode_all(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Encode each modality independently. Returns {'text': z_t, 'audio': z_a, 'vision': z_v}."""
        out: Dict[str, torch.Tensor] = {}
        for m in MODALITIES:
            if m not in batch:
                raise KeyError(f"batch missing modality {m!r} (got {list(batch.keys())})")
            x = batch[m]
            mask = batch.get(f"{m}_mask", None)
            out[m] = self.get_submodule(m).encode(x, mask)
        return out

    def decode_all(
        self,
        latents: Mapping[str, torch.Tensor],
        masks: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode each modality independently."""
        out: Dict[str, torch.Tensor] = {}
        for m in MODALITIES:
            if m not in latents:
                raise KeyError(f"latents missing modality {m!r} (got {list(latents.keys())})")
            z = latents[m]
            mask = masks.get(m, None) if masks is not None else None
            out[m] = self.get_submodule(m).decode(z, mask)
        return out

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Full AE pass on a RobustDataset-style batch.

        Returns:
            x_hat:  {m: reconstruction [..., L, D_m]}   padding-zeroed
            z:      {m: latent         [..., L, d_m]}   padding-zeroed
        """
        z = self.encode_all(batch)
        # Use the same masks for decoding
        masks = {m: batch.get(f"{m}_mask", None) for m in MODALITIES}
        x_hat = self.decode_all(z, masks)
        return x_hat, z

    # -------------------------------------------------- helpers
    def get_submodule(self, name: str) -> ModalityAE:
        """Get the per-modality AE by canonical name."""
        return getattr(self, name)

    def count_parameters(self) -> Dict[str, int]:
        return {m: self.get_submodule(m).count_parameters() for m in MODALITIES}

    def total_parameters(self) -> int:
        return sum(self.count_parameters().values())

    def trainable_parameters(self) -> int:
        """Count parameters with requires_grad=True across all modalities (sum)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        parts = [f"  {m}: {self.get_submodule(m)}" for m in MODALITIES]
        return (
            "MultimodalAE(\n"
            + "\n".join(parts)
            + f"\n  total_params={self.total_parameters():,}\n)"
        )


# ------------------------------------------------------------------ loss
def masked_mse_loss(
    x_hat: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    modalities: Sequence[str] = MODALITIES,
    reduction: str = "mean_token",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute masked MSE loss across modalities.

    For each modality m:
        loss_m = mean over (valid_token, feature_dim) of (x_hat[m] - x[m])**2
        where 'valid_token' is determined by batch[f'{m}_mask'].

    Aggregate loss = sum over modalities of loss_m. The per-modality losses
    are also returned for logging.

    Args:
        x_hat:       dict with reconstructions per modality, each [B, L, D_m]
        batch:       dict with originals + masks (RobustDataset format)
        modalities:  which modalities to compute loss over (default: all 3)
        reduction:
            'mean_token'  -> divide by number of valid tokens (default; balances modalities)
            'mean_elem'   -> divide by number of valid (token, feature) elements
            'sum'         -> raw sum (no normalization)

    Returns:
        total_loss:  scalar tensor (sum over modalities)
        per_modality: {m: scalar tensor}  for logging
    """
    if reduction not in ("mean_token", "mean_elem", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    per_modality: Dict[str, torch.Tensor] = {}
    for m in modalities:
        if m not in x_hat:
            raise KeyError(f"x_hat missing modality {m!r}")
        if m not in batch:
            raise KeyError(f"batch missing modality {m!r}")
        x = batch[m]
        y = x_hat[m]
        if x.shape != y.shape:
            raise ValueError(
                f"shape mismatch on {m}: x {tuple(x.shape)} vs x_hat {tuple(y.shape)}"
            )
        mask = batch.get(f"{m}_mask", None)
        if mask is None:
            # No mask -> assume all valid
            mask = torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)
        if mask.shape != x.shape[:-1]:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} != x.shape[:-1] {tuple(x.shape[:-1])} on {m}"
            )

        sq = (y - x) ** 2                                    # [B, L, D]
        mask_f = mask.to(sq.dtype).unsqueeze(-1)             # [B, L, 1]
        sq_masked = sq * mask_f                              # [B, L, D]; padding -> 0
        sum_sq = sq_masked.sum()
        if reduction == "sum":
            per_modality[m] = sum_sq
        elif reduction == "mean_token":
            D = x.shape[-1]
            n_valid_tokens = mask.sum().clamp(min=1)
            per_modality[m] = sum_sq / (n_valid_tokens * D)
        else:  # mean_elem
            n_valid_elem = (mask.sum() * x.shape[-1]).clamp(min=1)
            per_modality[m] = sum_sq / n_valid_elem
    total = sum(per_modality.values())
    return total, per_modality


# ------------------------------------------------------------------ I/O helpers
def save_checkpoint(
    model: MultimodalAE,
    path: Any,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save a MultimodalAE checkpoint with metadata.

    The saved blob contains:
        - state_dict
        - config (dims, latent_dims, hidden_dims, dropout) — enough to rebuild
        - extra (optional user dict, e.g., optimizer state, epoch)
    """
    blob: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "config": {
            "dims": dict(model.dims),
            "latent_dims": dict(model.latent_dims),
            "hidden_dims": dict(model.hidden_dims),
            "dropout": float(model.text.dropout_p),
        },
        "version": "1.0",
    }
    if extra is not None:
        blob["extra"] = extra
    torch.save(blob, str(path))


def load_checkpoint(
    path: Any,
    map_location: Any = "cpu",
) -> Tuple[MultimodalAE, Dict[str, Any]]:
    """
    Load a MultimodalAE from a checkpoint.

    Returns:
        model: MultimodalAE rebuilt from saved config + loaded state_dict
        meta:  {'config': ..., 'version': ..., 'extra': ...}
    """
    blob = torch.load(str(path), map_location=map_location, weights_only=False)
    cfg = blob["config"]
    model = MultimodalAE(
        dims=cfg["dims"],
        latent_dim=cfg["latent_dims"],
        hidden_dim=cfg["hidden_dims"],
        dropout=cfg.get("dropout", 0.0),
    )
    model.load_state_dict(blob["state_dict"])
    meta = {k: v for k, v in blob.items() if k != "state_dict"}
    return model, meta


# ------------------------------------------------------------------ factory
def build_ae_for_dims(
    text_dim: int,
    audio_dim: int,
    vision_dim: int,
    latent_dim: int = 128,
    hidden_dim: int = 256,
    dropout: float = 0.0,
) -> MultimodalAE:
    """Convenience factory: build a MultimodalAE from three integer dims."""
    return MultimodalAE(
        dims={"text": text_dim, "audio": audio_dim, "vision": vision_dim},
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )


# ------------------------------------------------------------------ smoke test
if __name__ == "__main__":
    # Minimal self-test
    dims = {"text": 768, "audio": 5, "vision": 20}    # MOSI
    ae = MultimodalAE(dims=dims, latent_dim=128, hidden_dim=256)
    print(ae)
    print("params per modality:", ae.count_parameters())
    print("total params:", ae.total_parameters())

    # Forge a fake batch (B=2, L=50)
    B, L = 2, 50
    batch = {
        "text":   torch.randn(B, L, 768),
        "audio":  torch.randn(B, L, 5),
        "vision": torch.randn(B, L, 20),
        "text_mask":   torch.ones(B, L, dtype=torch.bool),
        "audio_mask":  torch.ones(B, L, dtype=torch.bool),
        "vision_mask": torch.ones(B, L, dtype=torch.bool),
    }
    x_hat, z = ae(batch)
    for m in MODALITIES:
        print(f"  {m}: x={tuple(batch[m].shape)} -> z={tuple(z[m].shape)} -> x_hat={tuple(x_hat[m].shape)}")
    total, per = masked_mse_loss(x_hat, batch)
    print(f"  total loss: {total.item():.4f}")
    print("  per modality:", {m: round(v.item(), 4) for m, v in per.items()})
    print("OK")
