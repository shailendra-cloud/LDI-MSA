"""
Per-modality feature normalization for LDI-MSA (v1.2).

CRITICAL: MOSEI audio has raw range [-57, 500] with extreme outliers in
specific dims (7, 36-43). Without clipping, z-score normalization produces
values up to 100+ sigma, destabilizing diffusion training.

v1.2 adds optional percentile-based clipping (default: clip at 1st/99th
percentile per feature dim) before z-score normalization.

Key design:
- Z-score normalization with optional outlier clipping
- Welford streaming statistics (float64 accumulation)
- Per-feature-dim statistics (per-modality)
- Backward-compatible: loads v1.1 files (just no clipping bounds available)
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch


NORMALIZER_VERSION = "1.2"
MIN_STD = 1e-6
SUPPORTED_MODALITIES = ("text", "audio", "vision")
DEFAULT_OUTLIER_THRESHOLD = 5.0
# Cap on values collected for percentile computation per modality (memory safety)
MAX_VALUES_FOR_PERCENTILE = 10_000_000


class FeatureNormalizer:
    """Per-modality z-score normalizer with optional outlier clipping."""

    def __init__(self, eps: float = MIN_STD):
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = eps
        self.stats: Dict[str, Dict] = {}
        self.fitted: bool = False

    def fit(
        self,
        train_loader,
        modalities=SUPPORTED_MODALITIES,
        verbose=True,
        clip_percentile: Optional[Tuple[float, float]] = (1.0, 99.0),
    ) -> None:
        """Compute mean/std (and optional clip bounds) over training data.

        Args:
            train_loader: Iterable of batches with modality keys.
            modalities: Which modalities to fit.
            verbose: Print progress.
            clip_percentile: (low, high) percentile bounds for outlier
                clipping per feature dim. Default (1.0, 99.0) — clip
                extreme 1% on each side. Pass None to disable clipping.
        """
        if not modalities:
            raise ValueError(
                f"modalities must be non-empty. Pass a tuple, "
                f"e.g. {SUPPORTED_MODALITIES!r}"
            )
        for m in modalities:
            if not isinstance(m, str) or not m:
                raise ValueError(f"Each modality must be non-empty string, got {m!r}")

        if clip_percentile is not None:
            if not (isinstance(clip_percentile, (tuple, list)) and len(clip_percentile) == 2):
                raise ValueError(
                    f"clip_percentile must be a (low, high) tuple or None, "
                    f"got {clip_percentile!r}"
                )
            lo, hi = float(clip_percentile[0]), float(clip_percentile[1])
            if not (0 <= lo < hi <= 100):
                raise ValueError(
                    f"clip_percentile must satisfy 0 <= low < high <= 100, "
                    f"got ({lo}, {hi})"
                )
            clip_percentile = (lo, hi)

        # Streaming Welford accumulator
        running: Dict[str, Dict] = {}
        # Optional value collection for percentile (capped at MAX_VALUES_FOR_PERCENTILE)
        if clip_percentile is not None:
            collected: Dict[str, List[torch.Tensor]] = {m: [] for m in modalities}
            collected_count: Dict[str, int] = {m: 0 for m in modalities}
        else:
            collected = None
            collected_count = None

        n_batches = 0
        for batch_idx, batch in enumerate(train_loader):
            for m in modalities:
                if m not in batch:
                    raise KeyError(
                        f"Modality '{m}' not found in batch {batch_idx}. "
                        f"Available: {list(batch.keys())}"
                    )
                x = batch[m]
                if not torch.is_tensor(x):
                    x = torch.as_tensor(x, dtype=torch.float32)
                else:
                    x = x.float()

                if x.dim() == 2:
                    x_flat = x
                elif x.dim() == 3:
                    B, T, D = x.shape
                    x_flat = x.reshape(B * T, D)
                else:
                    raise ValueError(
                        f"Unexpected shape for '{m}': {tuple(x.shape)}."
                    )

                N_batch, D = x_flat.shape
                if N_batch == 0:
                    continue

                if m not in running:
                    running[m] = {
                        "n": 0,
                        "mean": torch.zeros(D, dtype=torch.float64),
                        "M2": torch.zeros(D, dtype=torch.float64),
                        "min": torch.full((D,), float("inf"), dtype=torch.float64),
                        "max": torch.full((D,), float("-inf"), dtype=torch.float64),
                    }
                elif running[m]["mean"].shape[0] != D:
                    raise ValueError(
                        f"Inconsistent feature dim for '{m}': "
                        f"saw {running[m]['mean'].shape[0]}, now {D}"
                    )

                x_cpu64 = x_flat.detach().cpu().to(torch.float64)

                # Welford parallel algorithm
                batch_mean = x_cpu64.mean(dim=0)
                batch_var = x_cpu64.var(dim=0, unbiased=False)
                batch_n = N_batch
                old_n = running[m]["n"]
                new_n = old_n + batch_n
                delta = batch_mean - running[m]["mean"]
                new_mean = running[m]["mean"] + delta * (batch_n / new_n)
                new_M2 = (
                    running[m]["M2"]
                    + batch_var * batch_n
                    + (delta ** 2) * (old_n * batch_n / new_n)
                )
                running[m]["n"] = new_n
                running[m]["mean"] = new_mean
                running[m]["M2"] = new_M2

                running[m]["min"] = torch.minimum(running[m]["min"], x_cpu64.min(dim=0).values)
                running[m]["max"] = torch.maximum(running[m]["max"], x_cpu64.max(dim=0).values)

                # Collect samples for percentile if clipping enabled (sub-sample
                # if we already have enough to cap memory)
                if collected is not None and collected_count[m] < MAX_VALUES_FOR_PERCENTILE:
                    remaining = MAX_VALUES_FOR_PERCENTILE - collected_count[m]
                    if N_batch <= remaining:
                        collected[m].append(x_flat.detach().cpu().float())
                        collected_count[m] += N_batch
                    else:
                        # Random subsample to fill remaining capacity
                        indices = torch.randperm(N_batch)[:remaining]
                        collected[m].append(x_flat[indices].detach().cpu().float())
                        collected_count[m] += remaining

            n_batches += 1
            if verbose and (batch_idx + 1) % 50 == 0:
                print(f"  Processed {batch_idx + 1} batches...")

        if n_batches == 0:
            raise ValueError("train_loader yielded zero batches; cannot fit.")

        # Finalize stats
        for m in modalities:
            if m not in running or running[m]["n"] == 0:
                raise RuntimeError(f"No data seen for modality '{m}'.")

            n = running[m]["n"]
            mean = running[m]["mean"]
            var = (running[m]["M2"] / max(n, 1)).clamp(min=0.0)
            std_unclamped = torch.sqrt(var)
            is_constant = std_unclamped < self.eps
            std = std_unclamped.clamp(min=self.eps)

            if not torch.isfinite(mean).all():
                raise ValueError(f"NaN/Inf in mean for '{m}'.")
            if not torch.isfinite(std).all():
                raise ValueError(f"NaN/Inf in std for '{m}'.")

            n_const = int(is_constant.sum().item())
            if n_const > 0:
                warnings.warn(
                    f"Modality '{m}': {n_const}/{mean.shape[0]} feature dims "
                    f"have near-zero std (< {self.eps:.1e}); will be clamped.",
                    stacklevel=2,
                )

            self.stats[m] = {
                "mean": mean.float(),
                "std": std.float(),
                "n_observations": int(n),
                "feature_dim": int(mean.shape[0]),
                "raw_min": running[m]["min"].float(),
                "raw_max": running[m]["max"].float(),
                "is_constant": is_constant,
                "clip_min": None,
                "clip_max": None,
                "clip_percentile": None,
            }

        # Compute clip bounds if requested
        if clip_percentile is not None:
            lo_p, hi_p = clip_percentile
            if verbose:
                print(f"\nComputing clip bounds at percentiles ({lo_p}, {hi_p})...")
            for m in modalities:
                all_vals = torch.cat(collected[m], dim=0)  # (N, D)
                # torch.quantile expects probabilities in [0, 1]
                clip_min = torch.quantile(all_vals, lo_p / 100.0, dim=0)
                clip_max = torch.quantile(all_vals, hi_p / 100.0, dim=0)
                # Recompute mean/std on CLIPPED data so z-score is consistent
                clipped = torch.maximum(all_vals, clip_min)
                clipped = torch.minimum(clipped, clip_max)
                new_mean = clipped.mean(dim=0)
                new_std = clipped.std(dim=0, unbiased=False).clamp(min=self.eps)
                # Update stored stats to use clipped versions
                self.stats[m]["mean"] = new_mean.float()
                self.stats[m]["std"] = new_std.float()
                self.stats[m]["clip_min"] = clip_min.float()
                self.stats[m]["clip_max"] = clip_max.float()
                self.stats[m]["clip_percentile"] = clip_percentile
            # Free memory
            del collected

        self.fitted = True

        if verbose:
            print("\nNormalization stats:")
            for m in modalities:
                s = self.stats[m]
                clip_note = (
                    f", clip=[{s['clip_min'].min():.2f}, {s['clip_max'].max():.2f}]"
                    if s["clip_min"] is not None else ", no clipping"
                )
                const_note = (
                    f", {int(s['is_constant'].sum())} const dims"
                    if s["is_constant"].any() else ""
                )
                print(
                    f"  {m:8s}: dim={s['feature_dim']:3d}, "
                    f"n_obs={s['n_observations']:>8d}, "
                    f"mean=[{s['mean'].min():+.3f}, {s['mean'].max():+.3f}], "
                    f"std=[{s['std'].min():.3f}, {s['std'].max():.3f}]"
                    f"{clip_note}{const_note}"
                )

    def normalize(self, x, modality, warn_on_constant_variation=True):
        """Apply clipping (if fitted) then z-score normalization."""
        self._ensure_fitted(modality)
        D_expected = self.stats[modality]["feature_dim"]
        if x.shape[-1] != D_expected:
            raise ValueError(
                f"Modality '{modality}' expects feature_dim={D_expected}, "
                f"got {x.shape[-1]}."
            )

        if warn_on_constant_variation:
            is_const = self.stats[modality]["is_constant"]
            if is_const.any():
                x_flat = x.reshape(-1, D_expected)
                if x_flat.shape[0] >= 2:
                    input_std = x_flat.std(dim=0, unbiased=False).detach().cpu()
                    problem_dims = is_const & (input_std > self.eps)
                    n_problem = int(problem_dims.sum().item())
                    if n_problem > 0:
                        warnings.warn(
                            f"normalize('{modality}'): input varies in {n_problem} "
                            f"dim(s) that were constant in training.",
                            stacklevel=2,
                        )

        # Apply clipping if available
        clip_min = self.stats[modality].get("clip_min")
        clip_max = self.stats[modality].get("clip_max")
        if clip_min is not None and clip_max is not None:
            clip_min_dev = clip_min.to(x.device)
            clip_max_dev = clip_max.to(x.device)
            x = torch.maximum(x, clip_min_dev)
            x = torch.minimum(x, clip_max_dev)

        mean = self.stats[modality]["mean"].to(x.device)
        std = self.stats[modality]["std"].to(x.device)
        return (x - mean) / std

    def denormalize(self, x, modality):
        """Inverse z-score. Note: clipping is lossy and not inverted.

        For features that were clipped during fit, denormalize gives back
        the clipped value (not the original outlier).
        """
        self._ensure_fitted(modality)
        D_expected = self.stats[modality]["feature_dim"]
        if x.shape[-1] != D_expected:
            raise ValueError(
                f"Modality '{modality}' expects feature_dim={D_expected}, got {x.shape[-1]}."
            )
        mean = self.stats[modality]["mean"].to(x.device)
        std = self.stats[modality]["std"].to(x.device)
        return x * std + mean

    def save(self, path):
        if not self.fitted:
            raise RuntimeError("Cannot save: normalizer not yet fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"version": NORMALIZER_VERSION, "eps": self.eps, "stats": self.stats},
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ver = ckpt.get("version")
        if ver != NORMALIZER_VERSION:
            warnings.warn(
                f"Loading from version {ver!r}, current is {NORMALIZER_VERSION!r}. "
                f"Backward-compat applied.",
                stacklevel=2,
            )
        self.eps = ckpt.get("eps", MIN_STD)
        self.stats = ckpt["stats"]
        # Backward compat
        for m, s in self.stats.items():
            if "n_observations" not in s and "n_samples" in s:
                s["n_observations"] = s.pop("n_samples")
            if "is_constant" not in s:
                s["is_constant"] = s["std"] < (self.eps * 1.5)
            # v1.2 additions — earlier versions have no clipping
            if "clip_min" not in s:
                s["clip_min"] = None
            if "clip_max" not in s:
                s["clip_max"] = None
            if "clip_percentile" not in s:
                s["clip_percentile"] = None
        self.fitted = True

    def validate_normalized(self, x, modality, max_abs_tol=DEFAULT_OUTLIER_THRESHOLD,
                              mean_shift_tol=1.0):
        if x.numel() == 0:
            return False, f"Modality '{modality}': empty tensor"
        max_abs = x.abs().max().item()
        mean_shift = x.mean().abs().item()
        passes_max = max_abs <= max_abs_tol
        passes_mean = mean_shift <= mean_shift_tol
        is_valid = passes_max and passes_mean
        issues = []
        if not passes_max:
            issues.append(f"max|val|={max_abs:.2f} > {max_abs_tol}")
        if not passes_mean:
            issues.append(f"mean shift={mean_shift:.2f} > {mean_shift_tol}")
        msg = (
            f"Modality '{modality}': max|val|={max_abs:.2f}, "
            f"mean shift={mean_shift:.2f} "
            f"({'OK' if is_valid else 'FAIL: ' + ', '.join(issues)})"
        )
        return is_valid, msg

    def get_raw_range(self, modality):
        self._ensure_fitted(modality)
        return self.stats[modality]["raw_min"], self.stats[modality]["raw_max"]

    def get_constant_dims(self, modality):
        self._ensure_fitted(modality)
        return self.stats[modality]["is_constant"]

    def get_clip_bounds(self, modality):
        """Return (clip_min, clip_max) per-dim or (None, None) if no clipping."""
        self._ensure_fitted(modality)
        return self.stats[modality].get("clip_min"), self.stats[modality].get("clip_max")

    def summary(self):
        if not self.fitted:
            return "FeatureNormalizer: not fitted"
        lines = [f"FeatureNormalizer (v{NORMALIZER_VERSION}) summary:"]
        for m, s in self.stats.items():
            clip_note = (
                f", clip_pct={s['clip_percentile']}"
                if s.get("clip_min") is not None else ""
            )
            const_note = (
                f", const_dims={int(s['is_constant'].sum())}"
                if s["is_constant"].any() else ""
            )
            lines.append(
                f"  {m}: dim={s['feature_dim']}, n_obs={s['n_observations']}, "
                f"mean=[{s['mean'].min():+.3f}, {s['mean'].max():+.3f}], "
                f"std=[{s['std'].min():.3f}, {s['std'].max():.3f}]{clip_note}{const_note}"
            )
        return "\n".join(lines)

    def __repr__(self):
        if not self.fitted:
            return "FeatureNormalizer(not fitted)"
        return (
            f"FeatureNormalizer(v{NORMALIZER_VERSION}, fitted=True, "
            f"modalities={list(self.stats.keys())}, eps={self.eps})"
        )

    def _ensure_fitted(self, modality):
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted. Call .fit() or .load() first.")
        if modality not in self.stats:
            raise KeyError(
                f"No stats for modality '{modality}'. Available: {list(self.stats.keys())}"
            )
