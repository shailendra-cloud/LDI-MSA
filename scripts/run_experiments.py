#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiments.py -- every experiment of the LDI-MSA paper in one unattended run.

    python run_experiments.py                 # trains the missing denoiser seeds, then evaluates
    python run_experiments.py --skip-train    # evaluation only
    python run_experiments.py --preflight-only

Hardware: one GPU with 16 GB of memory (the paper used one RTX A4000). Set the paths in
the "paths" block below before running.

Stages
  PREFLIGHT  every code path on 32 CMU-MOSI test items, PASS / FAIL per check, including
             the leakage test (the imputed stream is identical whether the write-back
             reference is the masked latent or the true latent).
  S1   background Stage 2 training of the denoiser seeds 43 and 44 with exactly the
       settings of seed 42 (ldi.train_diffusion_robust).
  Per dataset (CMU-MOSEI, then CMU-MOSI):
  PREPARE  latents of all splits, C1 on raw features, the constant majority predictor,
           and training of the second frozen classifier C2.
  S0   autoencoder round trip; the six whole-stream masks (and the complete input)
       x {zero, mean, kNN, MLP, diffusion imputer x 3 denoisers}, 50 DDIM steps.
  S3   the diffusion imputer with 10 DDIM steps for each single missing stream.
  S2   frame loss: i.i.d. and Gilbert-Elliott bursty loss on the text stream or on all
       streams, 3 loss masks per rate x {zero, mean, interpolation, obs-mean, kNN, MLP,
       diffusion imputer with tau = 1 and tau = 0}.
  S4   K = 8 samples per item: first sample, prediction average, latent average.
  S5   latent R2 of the lost entries (latent_mse.csv).
  S6   one-step read-out of the denoiser at t* in {200, 400, 600, 800} and the chain
       started at t = 200.
  LATENCY  batch-size-one latency on an idle GPU.
  STATS    paired bootstrap against the strongest baseline, Holm correction per family.

Outputs in <drive>/ldi_workspace/journal_runs/:
  run.log, results.csv (one row per run), latent_mse.csv, stats.csv + stats.md,
  summary.csv + summary.md, preds/*.npy (per-item predictions), manifest.json
  (checkpoint hashes, feature-file SHA-256 against the MMSA release).
"""

import argparse
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict, defaultdict
from pathlib import Path
from types import SimpleNamespace


# ============================================================================ paths
# PROJECT_ROOT is this repository (it holds ldi/ and models.py). DRIVE holds the data,
# the checkpoints and the outputs, in the layout of the DATASETS block below; set it with
# the environment variable LDI_DRIVE.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path(os.environ.get("LDI_DRIVE", str(PROJECT_ROOT / "workspace"))).expanduser()
PYTHON_BIN = sys.executable                # interpreter for the background training jobs
WS = DRIVE / "ldi_workspace"
RUN2 = DRIVE / "Desktop_data/mvcf_project/mvcf/checkpoints_run2"
OUT_DIR = WS / "journal_runs"
PREDS_DIR = OUT_DIR / "preds"
MLP_DIR = OUT_DIR / "mlp"

SEEDS = [42, 43, 44]                       # run index 0, 1, 2


def seed_tag(seed):
    return "mask_v1" if seed == 42 else f"mask_v1_s{seed}"


DATASETS = OrderedDict()
DATASETS["mosei"] = dict(
    pkl=str(DRIVE / "mvcf_project/mosei_aligned_50.pkl"),
    ae=str(WS / "checkpoints/ae_mosei_best.pt"),
    norm=str(WS / "checkpoints/norm_mosei.pt"),
    ckpt_dir=str(WS / "checkpoints"),
    log_dir=str(WS / "logs"),
    clean_init=str(WS / "checkpoints/diff_mosei_best.pt"),
    mvcf=[str(RUN2 / "mvcf_mosei_best.pt")],
    train=dict(epochs=30, lr="1e-4", warmup=3, patience=15, workers=4, pin=True),
    expect_mvcf=82.53,
    mmsa_sha256="45eccfb748a87c80ecab9bfac29582e7b1466bf6605ff29d3b338a75120bf791",
    clf2_epochs=25,
    mlp_epochs=30,
)
DATASETS["mosi"] = dict(
    pkl=str(DRIVE / "Desktop_data/mvcf_project/CMU-MOSI/Processed/aligned_50.pkl"),
    ae=str(RUN2 / "ae_mosi_best.pt"),
    norm=str(RUN2 / "norm_mosi.pt"),
    ckpt_dir=str(RUN2),
    log_dir=str(RUN2 / "logs"),
    clean_init=str(RUN2 / "diff_mosi_best.pt"),
    mvcf=[str(RUN2 / "mvcf_mosi_best.pt"),
          str(DRIVE / "mvcf_project/mvcf/checkpoints_run2/mvcf_mosi_best.pt")],
    train=dict(epochs=50, lr="5e-4", warmup=5, patience=10, workers=0, pin=False),
    expect_mvcf=78.28,
    mmsa_sha256="d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9",
    clf2_epochs=60,
    mlp_epochs=100,
)
EXPECTED_MVCF_MOSEI_MD5 = "f075374feca788c8d8a291a179961bb6"

# ============================================================================ design
PATTERNS = OrderedDict([
    ("clean", ()),
    ("miss_t", ("text",)), ("miss_a", ("audio",)), ("miss_v", ("vision",)),
    ("miss_ta", ("text", "audio")), ("miss_tv", ("text", "vision")),
    ("miss_av", ("audio", "vision")),
])
RATES = OrderedDict([("iid", [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]),
                     ("ge", [0.1, 0.2, 0.3, 0.5, 0.7])])
GE_MEAN_BURST = 5.0                      # mean burst length (frames), Gilbert-Elliott
STEPS_SWEEP = [10]                       # 50 = S0 default, not repeated
STEPS_CONDS = ("miss_t", "miss_a", "miss_v")
LATENCY_STEPS = [10, 50]
# S4: K-sample estimators
S4_K = 8                                 # posterior samples per test item
S4_STEPS = 10                            # DDIM steps per sample (must be in STEPS_SWEEP, see s4_consistency)
S4_CHECK_STEPS = 50                      # step-invariance check, seed 42 only
S4_CHECK_CONDS = ("miss_t", "miss_v")
S4_WHOLE = ("miss_t", "miss_a", "miss_v", "miss_ta", "miss_tv", "miss_av")
S4_PARTIAL = (("text", "iid", 0.5), ("text", "iid", 0.9), ("text", "ge", 0.7), ("all", "iid", 0.9))
K_SEED_STRIDE = 1_000_003                # generator offset per extra sample; far above 7919 * run + bi
STATS_BOOT = 5000                        # paired bootstrap resamples
STATS_CHUNK = 250                        # resamples drawn at a time (memory)
# S5: latent reconstruction error of the missing slot (own CSV; results.csv keeps its layout)
S5_WHOLE = ("miss_t", "miss_a", "miss_v", "miss_av")
S5_BASE_WHOLE = ("zero", "mean", "knn", "mlp")                  # mlp only for one missing stream
S5_BASE_PARTIAL = ("zero", "mean", "interp", "obs_mean", "knn", "mlp")  # mlp only for the text target
MSE_FIELDS = ["stage", "dataset", "method", "run", "condition", "loss_model", "target", "rate", "steps",
              "modality", "entries", "sse", "sst", "mse", "r2", "timestamp"]
MSE_KEYS = ["stage", "dataset", "method", "run", "condition", "loss_model", "target", "rate", "steps", "modality"]
MLOG = None                              # CsvLog for latent_mse.csv, set in main()
# S6: one-step read-out against the sampling chain
S6_TSTARS = (200, 400, 600, 800)         # 200 = lowest noise level the corrupted slots were trained at
S6_CHAIN_T = 200                         # production chain started at the same level (S4_STEPS steps)
S6_WHOLE = ("miss_t", "miss_a", "miss_v", "miss_av")
ONESTEP_OK = False                       # PREFLIGHT check "onestep_readout" passed

EVAL_BS = 512                            # evaluation batch; halves itself on OOM
PREP_BS = 256                            # raw-data pass batch
MIN_BS = 16
KNN_K = 10
GEN_BASE = 20261101

MAX_PARALLEL_TRAIN = 2                   # concurrent background trainings
TRAIN_GPU_GB = 3.0                       # free GPU memory needed to launch one
RAM_HEADROOM_GB = 6.0                    # RAM kept free while the evaluation runs
LAUNCH_GAP_S = 150                       # let a launched job load its data first
TRAIN_TIMEOUT_H = 4.0
EVAL_GPU_FRACTION_WHILE_TRAINING = 0.55  # cap for this process while trainings run

FIELDS = ["stage", "dataset", "classifier", "method", "run", "denoiser_seed",
          "condition", "loss_model", "target", "rate", "steps", "t_start", "n",
          "acc2_has0", "acc2_non0", "f1_w", "mae", "corr", "acc7", "latency_ms",
          "eff_loss_rate", "eval_bs", "note", "timestamp"]
KEY_FIELDS = ["stage", "dataset", "classifier", "method", "run", "condition",
              "loss_model", "target", "rate", "steps", "t_start"]

# ============================================================================ setup
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np                       # noqa: E402
import torch                             # noqa: E402
import torch.nn as nn                    # noqa: E402
import torch.nn.functional as F          # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

try:
    from torch.utils.data import default_collate  # noqa: E402
except ImportError:  # older torch
    from torch.utils.data.dataloader import default_collate  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_FH = None
PRJ = None                               # project namespace, set in main()
_LOG_LOCK = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _LOG_LOCK:
        print(line, flush=True)
        if LOG_FH is not None:
            LOG_FH.write(line + "\n")
            LOG_FH.flush()


def stage(name, fn, *a, **k):
    t0 = time.time()
    log(f"=== STAGE {name} START")
    try:
        out = fn(*a, **k)
        log(f"=== STAGE {name} DONE in {(time.time() - t0) / 60:.1f} min | {gpu_report()}")
        return out
    except Exception:
        log(f"=== STAGE {name} FAILED after {(time.time() - t0) / 60:.1f} min\n"
            f"{traceback.format_exc()}")
        free_gpu()
        return None


def last_frame():
    """Innermost frame of the exception being handled: 'File ..., line N, in f / code'."""
    lines = traceback.format_exc().strip().splitlines()
    idx = [i for i, s in enumerate(lines) if s.strip().startswith('File "')]
    if not idx:
        return ""
    i = idx[-1]
    code = lines[i + 1].strip() if i + 1 < len(lines) else ""
    return f"{lines[i].strip()} / {code}"


def set_all_seeds(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def file_hash(path, algo="md5", chunk=1 << 22):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def ram_info_gb(field):
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return float("nan")


def gpu_free_gb():
    if not torch.cuda.is_available():
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


def gpu_report():
    if not torch.cuda.is_available():
        return "no GPU"
    free, total = torch.cuda.mem_get_info()
    return (f"GPU this process: peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB, "
            f"reserved {torch.cuda.memory_reserved() / 2 ** 30:.1f} GiB; "
            f"device free {free / 2 ** 30:.1f}/{total / 2 ** 30:.1f} GiB")


def fix_name(s):
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", s)


# ============================================================================ results
class Results:
    def __init__(self, path):
        self.path = Path(path)
        self.done = set()
        if self.path.exists():
            with open(self.path, newline="") as f:
                rd = csv.DictReader(f)
                header = rd.fieldnames
                rows = list(rd) if header == FIELDS else None
            if rows is None:
                bak = self.path.with_name(f"{self.path.stem}_old_{time.strftime('%Y%m%d_%H%M%S')}.csv")
                self.path.rename(bak)
                log(f"{self.path.name} had a different column layout; moved to {bak.name}")
            else:
                for r in rows:
                    self.done.add(tuple(r.get(k, "") for k in KEY_FIELDS))
        log(f"{self.path}: {len(self.done)} rows already present (they will be skipped)")

    def key(self, row):
        return tuple(fmt(row.get(k)) for k in KEY_FIELDS)

    def has(self, row):
        return self.key(row) in self.done

    def add(self, row):
        row = dict(row)
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: fmt(row.get(k)) for k in FIELDS})
        self.done.add(self.key(row))


class CsvLog:
    """Append-only CSV with resume by key for tables outside results.csv (results.csv keeps
    its column layout, otherwise Results would move the existing rows aside)."""

    def __init__(self, path, fields, keys):
        self.path, self.fields, self.keys = Path(path), list(fields), list(keys)
        self.done = set()
        if self.path.exists():
            with open(self.path, newline="") as f:
                rd = csv.DictReader(f)
                rows = list(rd) if rd.fieldnames == self.fields else None
            if rows is None:
                bak = self.path.with_name(f"{self.path.stem}_old_{time.strftime('%Y%m%d_%H%M%S')}.csv")
                self.path.rename(bak)
                log(f"{self.path.name} had a different column layout; moved to {bak.name}")
            else:
                for r in rows:
                    self.done.add(tuple(r.get(k, "") for k in self.keys))

    def key(self, row):
        return tuple(fmt(row.get(k)) for k in self.keys)

    def has(self, row):
        return self.key(row) in self.done

    def add(self, row):
        if self.has(row):
            return
        row = dict(row, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: fmt(row.get(k)) for k in self.fields})
        self.done.add(self.key(row))


def save_preds(preds_dir, row, pred):
    name = fix_name("__".join(fmt(row.get(k)) or "-" for k in KEY_FIELDS))
    np.save(Path(preds_dir) / f"{name}.npy", np.asarray(pred, dtype=np.float32))


# ============================================================================ metrics
def metrics(pred, y):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    note = ""
    bad = ~np.isfinite(pred)
    if bad.any():
        note = f"{int(bad.sum())} non-finite preds set to 0"
        pred = np.where(bad, 0.0, pred)
    pb, yb = pred >= 0, y >= 0
    acc2 = float((pb == yb).mean()) * 100
    nz = y != 0
    acc2n = float(((pred[nz] > 0) == (y[nz] > 0)).mean()) * 100 if nz.any() else float("nan")
    f1w = 0.0
    for c in (False, True):
        tp = float(((pb == c) & (yb == c)).sum())
        fp = float(((pb == c) & (yb != c)).sum())
        fn = float(((pb != c) & (yb == c)).sum())
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        f1w += f1 * float((yb == c).mean())
    mae = float(np.abs(pred - y).mean())
    corr = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-12 and y.std() > 1e-12 else float("nan")
    acc7 = float((np.round(np.clip(pred, -3, 3)) == np.round(np.clip(y, -3, 3))).mean()) * 100
    return dict(acc2_has0=round(acc2, 4), acc2_non0=round(acc2n, 4), f1_w=round(f1w * 100, 4),
                mae=round(mae, 6), corr=round(corr, 6), acc7=round(acc7, 4), note=note)


# ============================================================================ project imports
def import_project():
    import ldi.diffusion as D
    import ldi.inference as INF
    from ldi.train_diffusion import load_frozen_ae
    from ldi.normalize import FeatureNormalizer
    from ldi.train_ae import MVCFBaseDataset
    from ldi.dataset_robust import TAU_CLEAN, TAU_MISSING, RobustDataset, StreamFlagConfig
    from ldi.train_diffusion_robust import load_frozen_mvcf
    R = SimpleNamespace(
        MODS=tuple(D.MODALITIES), M=int(D.NUM_MODALITIES),
        build_diffusion_model=D.build_diffusion_model,
        InferenceConfig=INF.InferenceConfig,
        unified=INF.unified_diffusion_sample,
        encode_raw=INF.encode_raw_to_clean_latents,
        decode_and_predict=INF.decode_and_predict,
        inference_pipeline=INF.inference_pipeline,
        apply_stream_flags=INF.apply_stream_flags,
        ddim_timesteps=getattr(INF, "_ddim_timesteps", None),
        load_frozen_ae=load_frozen_ae, FeatureNormalizer=FeatureNormalizer,
        MVCFBaseDataset=MVCFBaseDataset, TAU_CLEAN=int(TAU_CLEAN),
        TAU_MISSING=int(TAU_MISSING), load_frozen_mvcf=load_frozen_mvcf,
        extract_label=getattr(RobustDataset, "_extract_label", None),
        RobustDataset=RobustDataset, StreamFlagConfig=StreamFlagConfig,
        batch_t_start=getattr(INF, "_batch_required_t_start", None),
    )
    R.midx = {m: i for i, m in enumerate(R.MODS)}
    return R


# ============================================================================ data helpers
LABEL_KEYS = ("label", "labels", "regression_labels", "y", "target", "score")
FEAT_ALIASES = {"text": ("text", "language", "txt", "t"),
                "audio": ("audio", "acoustic", "a"),
                "vision": ("vision", "visual", "video", "v")}
# MVCFBaseDataset items use t / a / v / mask / label; the project's inference code reads
# text / audio / vision. Raw batches are therefore built by RawView (below).
BASE_KEYS = OrderedDict([("text", "t"), ("audio", "a"), ("vision", "v")])
BASE_PREFIX = "_base_"                   # copies of the base features, for MVCF on raw inputs
RAW_MODES = ("robust_clean", "renamed")
RAW_MODE = None                          # chosen by PREFLIGHT (check "encode")
FRAMEWISE_OK = False                     # PREFLIGHT check "framewise_vs_unified" passed


def get_label(batch):
    for k in LABEL_KEYS:
        if k in batch:
            v = batch[k]
            if isinstance(v, dict):               # MMSA style: {"M": ..., "T": ..., ...}
                sel = None
                for kk in ("M", "regression", "label"):
                    if kk in v:
                        sel = v[kk]
                        break
                v = sel if sel is not None else next(iter(v.values()))
            return torch.as_tensor(v).float().reshape(-1)
    if PRJ is not None and PRJ.extract_label is not None:
        return torch.as_tensor(PRJ.extract_label(batch)).float().reshape(-1)
    raise KeyError(f"no label key in batch; keys = {list(batch.keys())}")


def get_feat(batch, mod):
    for k in FEAT_ALIASES.get(mod, (mod,)):
        if k in batch:
            return batch[k]
    raise KeyError(f"no feature key for {mod!r}; keys = {list(batch.keys())}")


def load_pickle(path):
    t0 = time.time()
    with open(path, "rb") as f:
        d = pickle.load(f)
    log(f"loaded {Path(path).name} in {time.time() - t0:.0f}s (RAM free now {ram_info_gb('MemAvailable'):.1f} GiB)")
    return d


def make_base(R, pkl, split):
    cands = {"valid": ("valid", "val", "dev"), "train": ("train",), "test": ("test",)}[split]
    last = None
    for s in cands:
        try:
            return R.MVCFBaseDataset(pkl, s)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def first_batch(base, n):
    return default_collate([base[i] for i in range(min(n, len(base)))])


class RawView(torch.utils.data.Dataset):
    """Un-normalised items in the layout the project's inference code expects
    (text / audio / vision, {m}_mask, tau, label), plus copies of the base features
    under _base_t / _base_a / _base_v.
      robust_clean : the project's RobustDataset exactly as its training scripts build it
                     (StreamFlagConfig(stochastic=False, fixed_flags=(0, 0, 0))), with
                     normalizer=None because encode_raw_to_clean_latents normalises itself.
                     flag_config=None would not be complete: RobustDataset then falls back
                     to StreamFlagConfig(), which drops audio and vision with p = 0.5 each.
      renamed      : fallback; the base item in the same layout (padding zeroed, every
                     {m}_mask = the dataset frame mask, tau all clean)"""

    def __init__(self, R, base, mode):
        self.base, self.mode, self.robust, self.R = base, mode, None, R
        if mode == "robust_clean":
            clean = R.StreamFlagConfig(stochastic=False, fixed_flags=(R.TAU_CLEAN,) * 3)
            self.robust = R.RobustDataset(base, normalizer=None, flag_config=clean)
        elif mode != "renamed":
            raise ValueError(f"unknown raw mode {mode!r}")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        b = self.base[i]
        if self.robust is not None:
            r = dict(self.robust[i])
        else:
            L = int(torch.as_tensor(b["t"]).shape[0])
            mk = torch.as_tensor(b["mask"]).bool() if "mask" in b else torch.ones(L, dtype=torch.bool)
            r = {k: v for k, v in b.items() if k not in BASE_KEYS.values() and k != "mask"}
            for mod, k in BASE_KEYS.items():
                x = torch.as_tensor(b[k]).float()
                r[mod] = x * mk.to(x.dtype).unsqueeze(-1)
                r[f"{mod}_mask"] = mk.clone()
            r["tau"] = torch.full((len(BASE_KEYS),), self.R.TAU_CLEAN, dtype=torch.long)
        for k in BASE_KEYS.values():
            if k in b:
                r[BASE_PREFIX + k] = b[k]
        return r


def make_raw_dataset(R, pkl, split, mode=None):
    mode = mode or RAW_MODE
    if mode is None:
        raise RuntimeError("raw-batch layout not chosen (the PREFLIGHT check 'encode' did not pass)")
    return RawView(R, make_base(R, pkl, split), mode)


def project_view(batch):
    """The batch as the project's own functions see it (without the _base_ copies)."""
    return {k: v for k, v in batch.items() if not k.startswith(BASE_PREFIX)}


def base_feat(batch, mod):
    """Features exactly as the base (MVCF) dataset returns them."""
    k = BASE_KEYS[mod]
    for key in (BASE_PREFIX + k, k):
        if key in batch:
            return batch[key]
    return get_feat(batch, mod)


def frame_valid(R, mask, mod, B, L):
    """The base dataset's frame mask for one modality as a [B, L] bool tensor, or None
    if the batch has no mask of a recognisable shape."""
    if mask is None or not torch.is_tensor(mask):
        return None
    mk = mask
    if mk.dim() == 3 and mk.shape[-1] == 1:
        mk = mk[..., 0]
    if mk.dim() == 3 and mk.shape[-1] == R.M:
        mk = mk[:, :, R.midx[mod]]
    if mk.dim() != 2 or tuple(mk.shape) != (B, L):
        return None
    return mk.bool()


def check_raw_equivalence(R, raw_b, base_b):
    """A raw view must carry exactly the base features and labels: no normalisation,
    no masking, no sampled flags."""
    notes = []
    for mod, bk in BASE_KEYS.items():
        if mod not in raw_b:
            raise KeyError(f"no {mod!r} key in this layout")
        xr0 = torch.as_tensor(raw_b[mod]).float()
        xb0 = torch.as_tensor(base_b[bk]).float()
        if xr0.shape != xb0.shape:
            raise RuntimeError(f"{mod}: shape {tuple(xr0.shape)}, base dataset {tuple(xb0.shape)}")
        # compare where the base value is finite; how NaN / inf (MOSEI audio) are
        # sanitised is the layout's own business
        fin = torch.isfinite(xb0)
        xr = torch.nan_to_num(xr0, nan=0.0, posinf=0.0, neginf=0.0)
        xb = torch.where(fin, xb0, torch.zeros_like(xb0))
        diff = torch.where(fin, (xr - xb).abs(), torch.zeros_like(xb))
        tol = 1e-4 * (1.0 + float(xb.abs().max()))
        n_bad = int((~fin).sum())
        if n_bad:
            notes.append(f"{mod}: {n_bad} non-finite base values")
        valid = frame_valid(R, base_b.get("mask"), mod, xr.shape[0], xr.shape[1]) if xr.dim() == 3 else None
        d_valid = float(diff[valid].max()) if valid is not None and bool(valid.any()) else float(diff.max())
        if d_valid > tol:
            raise RuntimeError(f"{mod}: features differ from the base dataset on valid frames "
                               f"(max |diff| {d_valid:.3g}); this layout normalises or corrupts them")
        if float(diff.max()) > tol:
            notes.append(f"{mod} differs on padded frames only")
    yr, yb = get_label(raw_b), get_label(base_b)
    if yr.shape != yb.shape or float((yr - yb).abs().max()) > 1e-5:
        raise RuntimeError("labels differ from the base dataset")
    for k, v in raw_b.items():
        if "tau" in k.lower() and torch.is_tensor(v) and bool((v != R.TAU_CLEAN).any()):
            raise RuntimeError(f"{k!r} is not all observed: this layout samples stream flags")
    return "; ".join(notes) if notes else "features and labels identical to the base dataset"


def mask_agreement(R, m, base_b):
    """Fraction of (frame, modality) entries on which the encoder's masks agree with the
    base dataset's frame mask; None if the base batch has no usable mask."""
    B, L, _ = m.shape
    agree = []
    for mod in R.MODS:
        v = frame_valid(R, base_b.get("mask"), mod, B, L)
        if v is None:
            return None
        agree.append((m[:, :, R.midx[mod]].bool().cpu() == v.cpu()).float().mean())
    return float(torch.stack(agree).mean())


def dump_project_sources():
    """Write the source of the project code this script relies on to
    <out>/project_api_sources.txt."""
    import inspect
    import ldi.dataset_robust as DR
    import ldi.inference as INF
    import ldi.train_ae as TA
    import ldi.train_diffusion as TD
    objs = [("ldi.inference.InferenceConfig", INF.InferenceConfig),
            ("ldi.inference.encode_raw_to_clean_latents", INF.encode_raw_to_clean_latents),
            ("ldi.inference.apply_stream_flags", INF.apply_stream_flags),
            ("ldi.inference.unified_diffusion_sample", INF.unified_diffusion_sample),
            ("ldi.inference.decode_and_predict", INF.decode_and_predict),
            ("ldi.inference.inference_pipeline", INF.inference_pipeline),
            ("ldi.dataset_robust.StreamFlagConfig", getattr(DR, "StreamFlagConfig", None)),
            ("ldi.dataset_robust.RobustDataset", DR.RobustDataset),
            ("ldi.train_ae.MVCFBaseDataset", TA.MVCFBaseDataset),
            ("ldi.train_diffusion.encode_batch_to_latents", getattr(TD, "encode_batch_to_latents", None))]
    parts = []
    for name, obj in objs:
        try:
            src = inspect.getsource(obj) if obj is not None else "<not present>"
        except Exception as e:  # noqa: BLE001
            src = f"<source not available: {e!r}>"
        parts.append(f"# {'=' * 86}\n# {name}\n{src}")
    path = OUT_DIR / "project_api_sources.txt"
    text = "\n\n".join(parts)
    path.write_text(text)
    return f"{path} ({text.count(chr(10)) + 1} lines)"


def chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def tau_for(R, cond, B):
    tau = torch.full((B, R.M), R.TAU_CLEAN, dtype=torch.long, device=DEVICE)
    for mod in PATTERNS[cond]:
        tau[:, R.midx[mod]] = R.TAU_MISSING
    return tau


# ============================================================================ models / checkpoints
def load_core_models(ctx, cfg):
    R = ctx.R
    ctx.ae = R.load_frozen_ae(cfg["ae"], DEVICE)
    ctx.ae.eval()
    ctx.normalizer = R.FeatureNormalizer()
    ctx.normalizer.load(cfg["norm"])
    path = next((p for p in cfg["mvcf"] if Path(p).exists()), None)
    if path is None:
        raise FileNotFoundError(f"no MVCF checkpoint among {cfg['mvcf']}")
    ctx.mvcf = R.load_frozen_mvcf(path, DEVICE, project_root=PROJECT_ROOT)
    ctx.mvcf.eval()
    ctx.mvcf_path = path
    ctx.mvcf_md5 = file_hash(path)
    note = ""
    if ctx.ds == "mosei":
        note = "MATCH" if ctx.mvcf_md5 == EXPECTED_MVCF_MOSEI_MD5 else "DIFFERENT from canonical f0753..."
    log(f"  [{ctx.ds}] MVCF {path}  md5 {ctx.mvcf_md5} {note}")


def load_denoiser(R, path):
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    c = blob.get("config", {}) or {}
    den, sch = R.build_diffusion_model(
        latent_dim=c.get("latent_dim", 128), model_dim=c.get("model_dim", 256),
        num_layers=c.get("num_layers", 4), num_heads=c.get("num_heads", 8),
        seq_len=c.get("seq_len", 50), num_timesteps=c.get("num_timesteps", 1000),
        cosine_s=c.get("cosine_s", 0.008))
    den.load_state_dict(blob["model_state"], strict=True)
    den.to(DEVICE).eval()
    sch = sch.to(DEVICE)
    for p in den.parameters():
        p.requires_grad_(False)
    return den, sch


def make_icfg(R, steps=50, t_start=-1):
    base = R.InferenceConfig()
    try:
        return dataclasses.replace(base, num_inference_steps=int(steps), repaint_t_start=int(t_start))
    except TypeError:                     # not a dataclass: set the two fields directly
        base.num_inference_steps = int(steps)
        base.repaint_t_start = int(t_start)
        return base


def cuda_gen(seed):
    return torch.Generator(device=DEVICE).manual_seed(int(seed))


def run_paths(ds, seed):
    cfg = DATASETS[ds]
    tag = seed_tag(seed)
    d = Path(cfg["ckpt_dir"])
    return (d / f"diff_{ds}_{tag}_best.pt", d / f"diff_{ds}_{tag}_final.pt",
            OUT_DIR / f"done_{ds}_{tag}.ok")


def run_complete(ds, seed):
    """Seed 42 (mask_v1) is the reference run and was checked separately. Any other run
    counts only if it exited normally under this script (marker), wrote _final, or its
    training log says it completed."""
    best, final, marker = run_paths(ds, seed)
    if not best.exists():
        return False
    if seed == 42 or marker.exists() or final.exists():
        return True
    logf = OUT_DIR / "logs" / f"train_{ds}_{seed_tag(seed)}.out"
    try:
        return logf.exists() and "robust training complete" in logf.read_text(errors="ignore")[-50000:].lower()
    except OSError:
        return False


# ----------------------------------------------------------------- MVCF on raw inputs
@torch.no_grad()
def mvcf_raw(ctx, batch, zero_mod=None):
    f = {}
    for mod in ("text", "audio", "vision"):
        x = torch.nan_to_num(torch.as_tensor(base_feat(batch, mod)).float(),
                             nan=0.0, posinf=0.0, neginf=0.0).to(DEVICE)
        if mod == zero_mod:
            x = torch.zeros_like(x)
        f[mod] = x
    t = f["text"]
    tp = t.mean(dim=1) if t.dim() == 3 else t
    out = ctx.mvcf(tp, f["audio"], f["vision"])
    out = out["pred"] if isinstance(out, dict) else out
    return out.reshape(-1).float()


# ----------------------------------------------------------------- second classifier
class EarlyFusionTransformer(nn.Module):
    """Second frozen classifier: per-modality projection, modality and position
    embeddings, joint transformer over all L x 3 tokens, masked mean pooling."""

    def __init__(self, mods, dims, L, d=128, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.mods = list(mods)
        self.proj = nn.ModuleDict({m: nn.Linear(dims[m], d) for m in self.mods})
        self.mod_emb = nn.Parameter(torch.zeros(len(self.mods), d))
        self.pos = nn.Parameter(torch.zeros(L, d))
        nn.init.normal_(self.mod_emb, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, feats, masks):
        toks, pads = [], []
        for k, m in enumerate(self.mods):
            x = feats[m]
            toks.append(self.proj[m](x) + self.mod_emb[k] + self.pos[: x.shape[1]])
            pads.append(~masks[:, : x.shape[1], k])
        x = torch.cat(toks, 1)
        pad = torch.cat(pads, 1)
        allpad = pad.all(1)
        if allpad.any():
            pad = pad.clone()
            pad[allpad, 0] = False
        h = self.enc(x, src_key_padding_mask=pad)
        v = (~pad).unsqueeze(-1).float()
        pooled = (h * v).sum(1) / v.sum(1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


_NORM_PATH_LOGGED = {"done": False}


def norm_feats(ctx, batch):
    out = {}
    used = "normalizer.normalize"
    for mod in ctx.R.MODS:
        x = torch.nan_to_num(torch.as_tensor(get_feat(batch, mod)).float(),
                             nan=0.0, posinf=0.0, neginf=0.0)
        try:
            xn = torch.as_tensor(ctx.normalizer.normalize(x, mod, warn_on_constant_variation=False)).float()
        except Exception:  # noqa: BLE001
            st = ctx.normalizer.stats[mod]
            xn = (x - st["mean"].float().cpu()) / st["std"].float().cpu()
            used = "manual (x-mean)/std"
        out[mod] = xn.to(DEVICE)
    if not _NORM_PATH_LOGGED["done"]:
        log(f"  clf2 feature normalization path: {used}")
        _NORM_PATH_LOGGED["done"] = True
    return out


def mask_feats(ctx, feats, m):
    return {mod: feats[mod] * m[:, :, ctx.R.midx[mod]].unsqueeze(-1).to(feats[mod].dtype) for mod in feats}


def clf2_from_latent(ctx, z, m):
    lat = {mod: z[:, :, k] for k, mod in enumerate(ctx.R.MODS)}
    mm = {mod: m[:, :, k] for k, mod in enumerate(ctx.R.MODS)}
    x = ctx.ae.decode_all(lat, mm)
    feats = {mod: x[mod].float() * mm[mod].unsqueeze(-1).float() for mod in ctx.R.MODS}
    return ctx.clf2(feats, m)


def train_clf2_gpu(ds, Ftr, Mtr, Ytr, Fva, Mva, Yva):
    """Ftr/Fva: dict modality -> fp16 GPU tensor [N, L, D] (normalised, padding zeroed)."""
    cfg = DATASETS[ds]
    dims = {m: int(Ftr[m].shape[-1]) for m in Ftr}
    L = int(next(iter(Ftr.values())).shape[1])
    set_all_seeds(0)
    model = EarlyFusionTransformer(PRJ.MODS, dims, L).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    N = Ytr.shape[0]
    g = torch.Generator().manual_seed(0)
    best, best_state, best_ep, bad = float("inf"), None, -1, 0
    for ep in range(1, cfg["clf2_epochs"] + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        perm = torch.randperm(N, generator=g).to(DEVICE)
        for i in range(0, N, 64):
            idx = perm[i:i + 64]
            feats = {m: Ftr[m][idx].float() for m in Ftr}
            loss = F.l1_loss(model(feats, Mtr[idx]), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        model.eval()
        errs = []
        with torch.no_grad():
            for sl in chunks(Yva.shape[0], 512):
                feats = {m: Fva[m][sl].float() for m in Fva}
                errs.append((model(feats, Mva[sl]) - Yva[sl]).abs())
        vmae = float(torch.cat(errs).mean())
        log(f"  [{ds}] clf2 epoch {ep:3d} train L1 {tot / max(nb, 1):.4f} val MAE {vmae:.4f} "
            f"({time.time() - t0:.0f}s)")
        if vmae < best - 1e-5:
            best, best_ep, bad = vmae, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                log(f"  [{ds}] clf2 early stop at epoch {ep}")
                break
    if best_state is None:
        raise RuntimeError("clf2: validation MAE never finite")
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "dims": dims, "L": L, "best_val_mae": best,
                "best_epoch": best_ep}, str(OUT_DIR / f"clf2_{ds}.pt"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"  [{ds}] clf2 best val MAE {best:.4f} at epoch {best_ep} -> clf2_{ds}.pt")
    return model


def load_clf2(ds):
    path = OUT_DIR / f"clf2_{ds}.pt"
    if not path.exists():
        return None
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    model = EarlyFusionTransformer(PRJ.MODS, blob["dims"], blob["L"]).to(DEVICE)
    model.load_state_dict(blob["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"  [{ds}] clf2 loaded (val MAE {blob.get('best_val_mae')}, epoch {blob.get('best_epoch')})")
    return model


# ----------------------------------------------------------------- latent baselines
@torch.no_grad()
def mean_latent(Z16, MK):
    N, L, M, D = Z16.shape
    s = torch.zeros(L, M, D, device=DEVICE)
    c = torch.zeros(L, M, 1, device=DEVICE)
    for sl in chunks(N, 2048):
        z = Z16[sl].to(DEVICE).float()
        w = MK[sl].to(DEVICE).float().unsqueeze(-1)
        s += (z * w).sum(0)
        c += w.sum(0)
    return s / c.clamp(min=1.0)


def masked_pool(z, obs):
    w = obs.float().unsqueeze(-1)
    return (z * w).sum(1) / w.sum(1).clamp(min=1.0)          # [B, M, D]


class KNNImputer:
    """Fill lost frames with the frame-wise average of the K nearest training
    utterances, matched on the pooled latents of whatever is still observed.
    The bank (fp16 training latents) stays on the GPU."""

    def __init__(self, Z16, MK, K=KNN_K):
        self.Z, self.MK, self.K = Z16, MK, K
        pooled = []
        with torch.no_grad():
            for sl in chunks(Z16.shape[0], 2048):
                pooled.append(masked_pool(Z16[sl].float(), MK[sl]))
        pooled = torch.cat(pooled)                             # [N, M, D]
        self.mu = pooled.mean(0, keepdim=True)
        self.sd = pooled.std(0, keepdim=True).clamp(min=1e-6)
        self.bank = (pooled - self.mu) / self.sd

    @torch.no_grad()
    def impute(self, z, masks, lost):
        obs = masks & ~lost
        q = (masked_pool(z, obs) - self.mu) / self.sd           # [B, M, D]
        usable = obs.any(1).float()                             # [B, M]
        d = torch.zeros(z.shape[0], self.bank.shape[0], device=z.device)
        for k in range(z.shape[2]):
            d += torch.cdist(q[:, k], self.bank[:, k]).pow(2) * usable[:, k:k + 1]
        idx = d.topk(self.K, dim=1, largest=False).indices      # [B, K] on GPU
        fill = torch.empty_like(z)
        for sl in chunks(z.shape[0], 128):                      # bound the gather size
            nb = self.Z[idx[sl]].float()                        # [b, K, L, M, D]
            nm = self.MK[idx[sl]].float().unsqueeze(-1)         # [b, K, L, M, 1]
            fill[sl] = (nb * nm).sum(1) / nm.sum(1).clamp(min=1e-6)
        return torch.where(lost.unsqueeze(-1), fill, z)


@torch.no_grad()
def obs_mean_fill(z, masks, lost, mean_lat):
    """Lost frames take the mean latent of the observed valid frames of the same item and
    stream (the training mean latent where nothing of the stream is observed)."""
    obs = masks & ~lost
    mu = masked_pool(z, obs).unsqueeze(1).expand_as(z)                  # [B, L, M, D]
    seen = obs.any(1).view(z.shape[0], 1, z.shape[2], 1)                # [B, 1, M, 1]
    fill = torch.where(seen, mu, mean_lat.unsqueeze(0).expand_as(z))
    return torch.where(lost.unsqueeze(-1), fill, z)


@torch.no_grad()
def slot_sse(zh, z, lost, m, mean_lat):
    """{stream index: (SSE, SST, entries)} over the lost valid frames. SSE: imputation
    against the true latent; SST: true latent around the training mean latent, so
    R2 = 1 - SSE / SST and mean-fill scores about 0."""
    sel = lost & m
    mfull = mean_lat.unsqueeze(0).expand_as(z)
    out = {}
    for k in range(z.shape[2]):
        s = sel[:, :, k]
        if not bool(s.any()):
            continue
        dz = (zh[:, :, k] - z[:, :, k])[s].double()
        dm = (z[:, :, k] - mfull[:, :, k])[s].double()
        out[k] = (float((dz ** 2).sum()), float((dm ** 2).sum()), int(dz.numel()))
    return out


def add_sse(acc, part):
    for k, (a, b, n) in part.items():
        cur = acc.get(k, (0.0, 0.0, 0))
        acc[k] = (cur[0] + a, cur[1] + b, cur[2] + n)


def mse_rows(ctx, keybase, acc):
    rows = []
    for k, (sse, sst, n) in sorted(acc.items()):
        rows.append(dict(keybase, modality=ctx.R.MODS[k], entries=n, sse=round(sse, 6), sst=round(sst, 6),
                         mse=round(sse / max(n, 1), 8), r2=round(1.0 - sse / sst, 6) if sst > 0 else None))
    return rows


@torch.no_grad()
def interp_fill(z, masks, lost, mean_lat):
    """Packet-loss concealment in latent space: linear interpolation between the
    nearest observed frames; hold at the edges; mean latent if nothing observed."""
    B, L, M, D = z.shape
    obs = masks & ~lost
    pos = torch.arange(L, device=z.device, dtype=torch.float32).view(1, L, 1).expand(B, L, M)
    left = torch.where(obs, pos, torch.full_like(pos, -1.0)).cummax(dim=1).values
    right = torch.where(obs, pos, torch.full_like(pos, float(L))).flip(1).cummin(dim=1).values.flip(1)
    has_l, has_r = left >= 0, right < L
    li = left.clamp(0, L - 1).long().unsqueeze(-1).expand(B, L, M, D)
    ri = right.clamp(0, L - 1).long().unsqueeze(-1).expand(B, L, M, D)
    zl, zr = torch.gather(z, 1, li), torch.gather(z, 1, ri)
    wr = (pos - left) / (right - left).clamp(min=1.0)
    wr = torch.where(has_l & has_r, wr, torch.where(has_r, torch.ones_like(wr), torch.zeros_like(wr)))
    fill = (1 - wr).unsqueeze(-1) * zl + wr.unsqueeze(-1) * zr
    none = ~(has_l | has_r)
    fill = torch.where(none.unsqueeze(-1), mean_lat.unsqueeze(0).expand(B, -1, -1, -1), fill)
    return torch.where(lost.unsqueeze(-1), fill, z)


class CrossModalMLP(nn.Module):
    """Predict one modality's latent frame by frame from the other two
    (their frame latents plus their utterance-level pooled latents)."""

    def __init__(self, D=128, H=512, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * D, H), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(H, H), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(H, D))

    def forward(self, z_o, m_o):                                # [B,L,2,D], [B,L,2]
        B, L, _, D = z_o.shape
        pooled = masked_pool(z_o, m_o).reshape(B, 1, 2 * D).expand(B, L, 2 * D)
        return self.net(torch.cat([z_o.reshape(B, L, 2 * D), pooled], -1))


def train_mlp(ctx, k, run):
    cfg = DATASETS[ctx.ds]
    others = [j for j in range(ctx.R.M) if j != k]
    set_all_seeds(100 + run)
    D = int(ctx.Ztr16.shape[-1])
    net = CrossModalMLP(D).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    N = ctx.Ztr16.shape[0]

    def loss_on(z, m):
        pred = net(z[:, :, others], m[:, :, others])
        w = m[:, :, k].float().unsqueeze(-1)
        return ((pred - z[:, :, k]) ** 2 * w).sum() / (w.sum() * D).clamp(min=1.0)

    best, best_state, bad, ep = float("inf"), None, 0, -1
    with torch.enable_grad():
        for ep in range(cfg["mlp_epochs"]):
            net.train()
            perm = torch.randperm(N, generator=torch.Generator().manual_seed(1000 * run + ep)).to(ctx.Ztr16.device)
            for i in range(0, N, 256):
                idx = perm[i:i + 256]
                loss = loss_on(ctx.Ztr16[idx].float(), ctx.Mtr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl, vn = 0.0, 0
                for sl in chunks(ctx.Zva.shape[0], 512):
                    vl += float(loss_on(ctx.Zva[sl].float(), ctx.Mva[sl])) * (sl.stop - sl.start)
                    vn += sl.stop - sl.start
                vl /= max(vn, 1)
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {a: b.detach().clone() for a, b in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
    if best_state is None:
        raise RuntimeError(f"MLP for modality {k} run {run}: validation loss never finite")
    net.load_state_dict(best_state)
    log(f"  [{ctx.ds}] MLP for {ctx.R.MODS[k]} run {run}: best val MSE {best:.4f} (epochs run {ep + 1})")
    return net


def get_mlp(ctx, k, run):
    key = (k, run)
    if key in ctx.mlp:
        return ctx.mlp[key]
    path = Path(ctx.mlp_dir) / f"mlp_{ctx.ds}_{ctx.R.MODS[k]}_r{run}.pt"
    D = int(ctx.Ztr16.shape[-1])
    if path.exists():
        net = CrossModalMLP(D).to(DEVICE)
        net.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=False)["state"])
    else:
        net = train_mlp(ctx, k, run)
        torch.save({"state": {a: b.detach().cpu() for a, b in net.state_dict().items()}, "D": D}, str(path))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    ctx.mlp[key] = net
    return net


# ----------------------------------------------------------------- diffusion imputer
@torch.no_grad()
def repaint_framewise(R, z_in, known, masks, tau, den, sch, steps, gen, force_full=False):
    """Frame-level RePaint with exactly the update rule of the production sampler
    (ldi.inference.unified_diffusion_sample, eta = 0): same start step, same DDIM
    timesteps (including a -1 'go to x0' sentinel if _ddim_timesteps returns one), same
    x0 clipping, same order of random draws, padding kept at zero. The only change: after
    every step the KNOWN FRAMES of every modality are re-injected, where the production
    sampler re-injects whole clean modalities only (it would throw away the observed
    frames of a partially lost stream). On whole-modality loss the two samplers are
    therefore identical on the missing slot (checked in PREFLIGHT). Observed frames are
    returned exactly.
    force_full: start from the full-reverse step even when tau is all clean (used by
    imputer_tau0, i.e. classic RePaint with the clean-conditioned denoiser; the production
    rule would skip diffusion entirely for an all-clean tau)."""
    icfg = make_icfg(R, steps, -1)
    T = int(getattr(sch, "T", sch.alphas_cumprod.shape[0]))
    tau_start = torch.full_like(tau, R.TAU_MISSING) if force_full else tau
    if R.batch_t_start is not None:
        t_start = int(R.batch_t_start(tau=tau_start, repaint_t_start=icfg.repaint_t_start, T=T))
    else:
        t_start = T - 1
    if t_start == 0:
        return z_in.clone()
    if R.ddim_timesteps is not None:
        ts = [int(t) for t in R.ddim_timesteps(int(icfg.num_inference_steps), t_start)]
    else:
        ts = [int(round(t)) for t in np.linspace(t_start, 0, int(icfg.num_inference_steps))] + [-1]
    B = z_in.shape[0]
    acp = sch.alphas_cumprod.to(DEVICE)
    mask_f = masks.unsqueeze(-1).to(z_in.dtype)
    known_f = (known & masks).unsqueeze(-1).to(z_in.dtype)

    def tb(t):
        return torch.full((B,), int(t), device=DEVICE, dtype=torch.long)

    eps0 = torch.randn(z_in.shape, generator=gen, device=DEVICE, dtype=z_in.dtype) * mask_f
    z_t = sch.q_sample(z_in, tb(t_start), eps0) * mask_f
    for i in range(len(ts) - 1):
        t_curr, t_prev = ts[i], ts[i + 1]
        eps_hat = den(z_t, tb(t_curr), tau, masks)
        x0 = sch.predict_x0_from_eps(z_t, tb(t_curr), eps_hat)
        if icfg.clip_x0 is not None:
            x0 = x0.clamp(-icfg.clip_x0, icfg.clip_x0)
        a_prev = acp[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=DEVICE, dtype=acp.dtype)
        z_prev = (torch.sqrt(a_prev) * x0 + torch.sqrt(torch.clamp(1 - a_prev, min=0.0)) * eps_hat) * mask_f
        if t_prev > 0:
            ek = torch.randn(z_in.shape, generator=gen, device=DEVICE, dtype=z_in.dtype) * mask_f
            z_known = sch.q_sample(z_in, tb(t_prev), ek)
            z_prev = (known_f * z_known + (1 - known_f) * z_prev) * mask_f
        z_t = z_prev
    return torch.where(known.unsqueeze(-1), z_in, z_t)


# ============================================================================ evaluation core
DIFF_METHODS = ("imputer", "imputer_framewise", "imputer_tau0", "onestep")


@torch.no_grad()
def onestep_x0(R, z_in, masks, tau, den, sch, t_star, gen):
    """x0 estimate of every slot from ONE denoiser call at t_star. The input is built as in
    training and as in the first step of the production sampler started at t_star:
    q_sample of z_in (lost slots are zero) with masked noise; x0 comes from the schedule's
    own predict_x0_from_eps with the production clipping."""
    icfg = make_icfg(R)
    t_star = int(t_star)
    T = int(getattr(sch, "T", sch.alphas_cumprod.shape[0]))
    if not 0 <= t_star < T:
        raise ValueError(f"one-step read-out needs 0 <= t < {T}, got {t_star}")
    B = z_in.shape[0]
    mask_f = masks.unsqueeze(-1).to(z_in.dtype)
    t_b = torch.full((B,), t_star, device=DEVICE, dtype=torch.long)
    eps = torch.randn(z_in.shape, generator=gen, device=DEVICE, dtype=z_in.dtype) * mask_f
    z_t = sch.q_sample(z_in, t_b, eps) * mask_f
    x0 = sch.predict_x0_from_eps(z_t, t_b, den(z_t, t_b, tau, masks))
    if icfg.clip_x0 is not None:
        x0 = x0.clamp(-icfg.clip_x0, icfg.clip_x0)
    return x0 * mask_f, z_t


@torch.no_grad()
def onestep_readout(R, z_in, lost, masks, tau, den, sch, t_star, gen):
    """Imputation by the one-step read-out: lost entries take the x0 estimate, observed
    entries are returned exactly."""
    x0, _ = onestep_x0(R, z_in, masks, tau, den, sch, t_star, gen)
    return torch.where(lost.unsqueeze(-1), x0, z_in)


@torch.no_grad()
def impute(ctx, method, run, z, m, lost, tau, bi, steps, t_start, framewise, gen_offset=0):
    """gen_offset = 0 everywhere except S4, where sample k of K uses k * K_SEED_STRIDE."""
    lost4 = lost.unsqueeze(-1)
    if method in ("none", "ae_roundtrip"):
        return z
    if method == "zero":
        return torch.where(lost4, torch.zeros_like(z), z)
    if method == "mean":
        return torch.where(lost4, ctx.mean_lat.unsqueeze(0).expand_as(z), z)
    if method == "interp":
        return interp_fill(z, m, lost, ctx.mean_lat)
    if method == "obs_mean":
        return obs_mean_fill(z, m, lost, ctx.mean_lat)
    if method == "knn":
        return ctx.knn.impute(z, m, lost)
    if method == "mlp":
        out = z.clone()
        for k in range(ctx.R.M):
            lk = lost[:, :, k]
            if bool(lk.any()):
                others = [j for j in range(ctx.R.M) if j != k]
                pred = get_mlp(ctx, k, run)(z[:, :, others], m[:, :, others])
                out[:, :, k] = torch.where(lk.unsqueeze(-1), pred, z[:, :, k])
        return out
    if method in DIFF_METHODS:
        den, sch = ctx.den[run]
        gen = cuda_gen(GEN_BASE + 7919 * run + bi + gen_offset)
        z_in = torch.where(lost4, torch.zeros_like(z), z)
        if method == "onestep":
            # one denoiser call at t = t_start, input exactly as in training
            return onestep_readout(ctx.R, z_in, lost, m, tau, den, sch, t_start, gen)
        if method == "imputer_tau0":
            # partially observed streams flagged clean (tau = 0): classic RePaint, the
            # denoiser sees the observed frames of the same stream as signal
            tau0 = torch.full_like(tau, ctx.R.TAU_CLEAN)
            return repaint_framewise(ctx.R, z_in, ~lost, m, tau0, den, sch, steps, gen, force_full=True)
        if framewise or method == "imputer_framewise":
            # partially lost streams flagged missing (tau = 1), as in training
            return repaint_framewise(ctx.R, z_in, ~lost, m, tau, den, sch, steps, gen)
        # leakage-safe call: the "clean" reference handed to the sampler has the missing
        # slots zeroed, so the true missing latent can never be used
        return ctx.R.unified(z_in, z_in, m, tau, den, sch, make_icfg(ctx.R, steps, t_start), DEVICE, gen)
    raise ValueError(method)


def runs_for(ctx, method, partial):
    if method in ("imputer", "imputer_framewise", "imputer_tau0", "onestep"):
        return sorted(ctx.den.keys())
    if method == "mlp":
        return [0, 1, 2]
    return [0, 1, 2] if partial else [0]


@torch.no_grad()
def eval_condition(ctx, results, stage_name, cond, lost_fn, methods, partial=False,
                   steps=50, t_start=-1, extra=None, classifiers=None):
    clfs = classifiers if classifiers is not None else ctx.classifiers
    N = ctx.Zte.shape[0]
    Y = ctx.Yte.numpy()
    extra = extra or {}
    for method in methods:
        for run in runs_for(ctx, method, partial):
            diff = method in DIFF_METHODS
            base = dict(stage=stage_name, dataset=ctx.ds, method=method, run=run, condition=cond,
                        steps=steps if diff else None, t_start=t_start if diff else None,
                        denoiser_seed=SEEDS[run] if diff else None,
                        **extra)
            todo = [c for c in clfs if not results.has(dict(base, classifier=c))]
            if not todo:
                continue
            t0 = time.time()
            preds, failed = None, False
            try:
                lost_all, tau_all, eff = lost_fn(run)
            except Exception:  # noqa: BLE001
                log(f"  [{ctx.ds}] {stage_name} {cond} {method} run{run}: loss mask FAILED\n{traceback.format_exc()}")
                continue
            while preds is None and not failed:
                bs = ctx.bs
                try:
                    preds = {c: [] for c in todo}
                    for bi, sl in enumerate(chunks(N, bs)):
                        z = ctx.Zte[sl].float()
                        m = ctx.Mte[sl]
                        z_hat = impute(ctx, method, run, z, m, lost_all[sl], tau_all[sl],
                                       bi, steps, t_start, partial)
                        for c in todo:
                            preds[c].append(clfs[c](z_hat, m).reshape(-1).float().cpu())
                except Exception as e:  # noqa: BLE001
                    preds = None
                    free_gpu()
                    if is_oom(e) and ctx.bs > MIN_BS:
                        ctx.bs = max(MIN_BS, ctx.bs // 2)
                        log(f"  [{ctx.ds}] out of GPU memory at batch {bs}; retrying with batch {ctx.bs}")
                        continue
                    log(f"  [{ctx.ds}] {stage_name} {cond} {method} run{run} FAILED, continuing\n"
                        f"{traceback.format_exc()}")
                    failed = True
            if failed:
                continue
            msg = []
            for c in todo:
                pv = torch.cat(preds[c]).numpy()
                met = metrics(pv, Y)
                row = dict(base, classifier=c, n=N, eff_loss_rate=eff, eval_bs=bs, **met)
                results.add(row)
                save_preds(ctx.preds_dir, row, pv)
                msg.append(f"{c} Acc2 {met['acc2_has0']:.2f} F1 {met['f1_w']:.2f} "
                           f"MAE {met['mae']:.4f} r {met['corr']:.4f}")
            log(f"  [{ctx.ds}] {stage_name} {cond} {extra or ''} {method} run{run}"
                f"{' steps ' + str(steps) if diff and steps != 50 else ''}"
                f"{' t_start ' + str(t_start) if diff and t_start != -1 else ''}: "
                f"{' | '.join(msg)}  ({time.time() - t0:.0f}s, batch {bs})")
            del preds
            free_gpu()                    # hand cached GPU memory back to the trainings


def pred_file(preds_dir, row):
    """Path of the prediction file save_preds() writes for this row (CSV rows work too:
    their key fields already hold fmt() strings)."""
    return Path(preds_dir) / (fix_name("__".join(fmt(row.get(k)) or "-" for k in KEY_FIELDS)) + ".npy")


def lost_streams(ctx, cond, extra):
    """Streams with lost frames under a condition (whole pattern, or the partial target)."""
    if extra and extra.get("target"):
        return ["text"] if extra["target"] == "text" else list(ctx.R.MODS)
    return list(PATTERNS[cond])


@torch.no_grad()
def eval_posterior_avg(ctx, results, cond, lost_fn, base, partial, steps, K=None, extra=None, runs=None,
                       stage_name="S4_posterior", mlog=None, t_start=-1, name=None):
    """K posterior samples per test item from one denoiser; three estimates from them:
      {name}_k1           the first sample only (gen_offset 0, i.e. the generator of the
                          single-sample rows of S0 / S2 / S3 at the same steps and batch size)
      {name}_avg{K}_pred  mean of the K per-sample predictions
      {name}_avg{K}_lat   prediction from the mean of the K latents
    With mlog, the latent error of the lost slot goes to latent_mse.csv (stage
    S5_latent_mse) for {name}_k1, {name}_k{K}_single (single-sample error averaged over the
    K samples) and {name}_avg{K}_lat.
    base is the sampler handed to impute(); name (default: base) labels the rows, so that
    S6 can carry the start step in the method name; t_start is the sampler's start step
    (-1 = full reverse), or the read-out step of the one-step estimate."""
    K = int(K or S4_K)
    name = name or base
    clfs = ctx.classifiers
    N = ctx.Zte.shape[0]
    Y = ctx.Yte.numpy()
    extra = extra or {}
    names = [f"{name}_k1", f"{name}_avg{K}_pred", f"{name}_avg{K}_lat"]
    mnames = [f"{name}_k1", f"{name}_k{K}_single", f"{name}_avg{K}_lat"]
    streams = lost_streams(ctx, cond, extra)
    for run in (runs if runs is not None else sorted(ctx.den.keys())):
        if run not in ctx.den:
            continue
        rowbase = dict(stage=stage_name, dataset=ctx.ds, run=run, condition=cond, steps=steps, t_start=t_start,
                       denoiser_seed=SEEDS[run], **extra)
        mbase = dict(stage="S5_latent_mse", dataset=ctx.ds, run=run, condition=cond, steps=steps, **extra)
        todo = [(v, c) for v in names for c in clfs if not results.has(dict(rowbase, method=v, classifier=c))]
        mtodo = [] if mlog is None else [v for v in mnames
                                         if not all(mlog.has(dict(mbase, method=v, modality=s)) for s in streams)]
        if not todo and not mtodo:
            continue
        try:
            lost_all, tau_all, eff = lost_fn(run)
        except Exception:  # noqa: BLE001
            log(f"  [{ctx.ds}] {stage_name} {cond} {name} run{run}: loss mask FAILED\n{traceback.format_exc()}")
            continue
        t0 = time.time()
        out, failed = None, False
        while out is None and not failed:
            bs = ctx.bs
            try:
                out = {(v, c): [] for v in names for c in clfs}
                acc = {v: {} for v in mnames}
                for bi, sl in enumerate(chunks(N, bs)):
                    z = ctx.Zte[sl].float()
                    m = ctx.Mte[sl]
                    ls = lost_all[sl]
                    zsum, psum, single = None, {}, {}
                    for k in range(K):
                        zh = impute(ctx, base, run, z, m, ls, tau_all[sl], bi, steps, t_start, partial,
                                    gen_offset=k * K_SEED_STRIDE)
                        zsum = zh.clone() if zsum is None else zsum.add_(zh)
                        if mlog is not None:
                            part = slot_sse(zh, z, ls, m, ctx.mean_lat)
                            if k == 0:
                                add_sse(acc[mnames[0]], part)
                            add_sse(single, part)
                        for c in clfs:
                            p = clfs[c](zh, m).reshape(-1).float()
                            if k == 0:
                                out[(names[0], c)].append(p.cpu())
                            psum[c] = p.clone() if c not in psum else psum[c].add_(p)
                        del zh
                    zavg = zsum / K
                    for c in clfs:
                        out[(names[1], c)].append((psum[c] / K).cpu())
                        out[(names[2], c)].append(clfs[c](zavg, m).reshape(-1).float().cpu())
                    if mlog is not None:
                        add_sse(acc[mnames[1]], {s: (a / K, b / K, n // K) for s, (a, b, n) in single.items()})
                        add_sse(acc[mnames[2]], slot_sse(zavg, z, ls, m, ctx.mean_lat))
                    del zsum, zavg, psum, single
            except Exception as e:  # noqa: BLE001
                out = None
                free_gpu()
                if is_oom(e) and ctx.bs > MIN_BS:
                    ctx.bs = max(MIN_BS, ctx.bs // 2)
                    log(f"  [{ctx.ds}] out of GPU memory at batch {bs}; retrying with batch {ctx.bs}")
                    continue
                log(f"  [{ctx.ds}] {stage_name} {cond} {name} run{run} FAILED, continuing\n{traceback.format_exc()}")
                failed = True
        if failed:
            continue
        msg = []
        for v, c in todo:
            pv = torch.cat(out[(v, c)]).numpy()
            met = metrics(pv, Y)
            row = dict(rowbase, method=v, classifier=c, n=N, eff_loss_rate=eff, eval_bs=bs, **met)
            results.add(row)
            save_preds(ctx.preds_dir, row, pv)
            msg.append(f"{v[len(name) + 1:]}/{c} Acc2 {met['acc2_has0']:.2f} MAE {met['mae']:.4f}")
        for v in mtodo:
            for r in mse_rows(ctx, dict(mbase, method=v), acc[v]):
                mlog.add(r)
            r2 = [f"{s}:{(1 - a / b) if b > 0 else float('nan'):.3f}" for s, (a, b, n) in
                  ((ctx.R.MODS[k], t) for k, t in sorted(acc[v].items()))]
            msg.append(f"{v[len(name) + 1:]} latent R2 {' '.join(r2)}")
        log(f"  [{ctx.ds}] {stage_name} {cond} {extra or ''} {name} run{run} steps {steps} K {K}: "
            f"{' | '.join(msg)}  ({time.time() - t0:.0f}s, batch {bs})")
        del out
        free_gpu()


@torch.no_grad()
def latent_mse_job(ctx, mlog, cond, lost_fn, methods, partial, extra):
    """Latent error of the lost slot for deterministic / regression baselines."""
    N = ctx.Zte.shape[0]
    streams = lost_streams(ctx, cond, extra)
    for method in methods:
        for run in runs_for(ctx, method, partial):
            keybase = dict(stage="S5_latent_mse", dataset=ctx.ds, method=method, run=run, condition=cond, **extra)
            if all(mlog.has(dict(keybase, modality=s)) for s in streams):
                continue
            try:
                lost_all, tau_all, _ = lost_fn(run)
                acc = {}
                for bi, sl in enumerate(chunks(N, ctx.bs)):
                    z = ctx.Zte[sl].float()
                    m = ctx.Mte[sl]
                    zh = impute(ctx, method, run, z, m, lost_all[sl], tau_all[sl], bi, 50, -1, partial)
                    add_sse(acc, slot_sse(zh, z, lost_all[sl], m, ctx.mean_lat))
                for r in mse_rows(ctx, keybase, acc):
                    mlog.add(r)
                r2 = " ".join(f"{ctx.R.MODS[k]}:{(1 - a / b) if b > 0 else float('nan'):.3f}"
                              for k, (a, b, n) in sorted(acc.items()))
                log(f"  [{ctx.ds}] S5_latent_mse {cond} {extra or ''} {method} run{run}: latent R2 {r2}")
            except Exception:  # noqa: BLE001
                log(f"  [{ctx.ds}] S5_latent_mse {cond} {method} run{run} FAILED, continuing\n"
                    f"{traceback.format_exc()}")
            free_gpu()


def latent_mse_baselines(ctx, mlog):
    for cond in S5_WHOLE:
        meths = [x for x in S5_BASE_WHOLE if x != "mlp" or len(PATTERNS[cond]) == 1]
        latent_mse_job(ctx, mlog, cond, whole_lost_fn(ctx, cond), meths, False, {})
    for target, model, rate in S4_PARTIAL:
        meths = [x for x in S5_BASE_PARTIAL if x != "mlp" or target == "text"]
        latent_mse_job(ctx, mlog, f"{target}_{model}", partial_lost_fn(ctx, target, model, rate), meths, True,
                       dict(loss_model=model, target=target, rate=rate))


def whole_lost_fn(ctx, cond):
    N, L, M = ctx.Mte.shape
    dev = ctx.Mte.device
    lost = torch.zeros(N, L, M, dtype=torch.bool, device=dev)
    tau = torch.full((N, M), ctx.R.TAU_CLEAN, dtype=torch.long, device=dev)
    for mod in PATTERNS[cond]:
        k = ctx.R.midx[mod]
        lost[:, :, k] = True
        tau[:, k] = ctx.R.TAU_MISSING
    return lambda run: (lost, tau, None)


def make_loss_mask(valid, ks, model, rate, seed):
    rng = np.random.default_rng(seed)
    N, L, M = valid.shape
    lost = np.zeros_like(valid, dtype=bool)
    for k in ks:
        if model == "iid":
            lk = rng.random((N, L)) < rate
        else:  # Gilbert-Elliott: Good never loses, Bad always loses
            p_bg = 1.0 / GE_MEAN_BURST
            p_gb = rate * p_bg / (1.0 - rate)
            if p_gb > 1.0:
                p_gb, p_bg = 1.0, (1.0 - rate) / rate
            state = rng.random(N) < rate                 # stationary start
            lk = np.zeros((N, L), dtype=bool)
            for t in range(L):
                lk[:, t] = state
                u = rng.random(N)
                state = np.where(state, u >= p_bg, u < p_gb)
        lost[:, :, k] = lk & valid[:, :, k]
    return lost


def partial_lost_fn(ctx, target, model, rate):
    ks = [ctx.R.midx["text"]] if target == "text" else list(range(ctx.R.M))
    valid = ctx.Mte.cpu().numpy()
    dev = ctx.Mte.device
    cache = {}
    ds_off = 0 if ctx.ds == "mosei" else 50000

    def fn(run):
        if run not in cache:
            seed = (ds_off + 100000 * run + int(round(rate * 1000))
                    + (0 if model == "iid" else 5000) + (0 if target == "text" else 777))
            lost_np = make_loss_mask(valid, ks, model, rate, seed)
            v = valid[:, :, ks]
            eff = float(lost_np[:, :, ks].sum()) / max(float(v.sum()), 1.0)
            lost = torch.from_numpy(lost_np).to(dev)
            tau = torch.full((lost.shape[0], ctx.R.M), ctx.R.TAU_CLEAN, dtype=torch.long, device=dev)
            tau[lost.any(1)] = ctx.R.TAU_MISSING
            cache[run] = (lost, tau, round(eff, 4))
        return cache[run]
    return fn


# ============================================================================ PREPARE (raw data, once)
def cache_paths(ds):
    return OUT_DIR / f"cache_{ds}.pt", OUT_DIR / f"cache_{ds}.json"


def cache_valid(ds):
    cpt, cjs = cache_paths(ds)
    if not (cpt.exists() and cjs.exists()):
        return False
    try:
        meta = json.loads(cjs.read_text())
        cfg = DATASETS[ds]
        return meta.get("ae_md5") == file_hash(cfg["ae"]) and meta.get("norm_md5") == file_hash(cfg["norm"])
    except Exception:  # noqa: BLE001
        return False


@torch.no_grad()
def encode_and_features(ctx, pkl, split):
    """One pass over a split: latents, masks, labels, normalised features for clf2
    (fp16, kept on the GPU); for the test split also C1 (MVCF) on raw inputs."""
    R = ctx.R
    raw = make_raw_dataset(R, pkl, split)
    loader = DataLoader(raw, batch_size=PREP_BS, shuffle=False, num_workers=0)
    Z, MK, Y = [], [], []
    FT = {m: [] for m in R.MODS}
    P = defaultdict(list)
    t0 = time.time()
    for bi, batch in enumerate(loader):
        pb = project_view(batch)
        z, m = R.encode_raw(pb, ctx.ae, ctx.normalizer, DEVICE)
        m = m.to(DEVICE).bool()
        y = get_label(batch)
        if bi == 0:
            # PREFLIGHT checked the layout on MOSI only: check it again on every split
            b0 = first_batch(raw.base, int(y.shape[0]))
            note = check_raw_equivalence(R, batch, b0)
            ag = mask_agreement(R, m, b0)
            del b0
            log(f"  [{ctx.ds}/{split}] raw layout {RAW_MODE!r}, keys {sorted(pb)} | {note} | encoder masks vs "
                f"dataset mask: {'n/a' if ag is None else f'{ag * 100:.1f}% agree'} | "
                f"z {tuple(z.shape)} masks {tuple(m.shape)}")
        Z.append(z.detach().to(torch.float16 if split == "train" else torch.float32).cpu())
        MK.append(m.cpu())
        Y.append(y.cpu())
        nf = mask_feats(ctx, norm_feats(ctx, batch), m)
        for mod in R.MODS:
            FT[mod].append(nf[mod].to(torch.float16))
        if split == "test":
            P[("mvcf", "raw_input", "clean")].append(mvcf_raw(ctx, batch).cpu())
    out = SimpleNamespace(Z=torch.cat(Z), M=torch.cat(MK), Y=torch.cat(Y),
                          F={mod: torch.cat(FT[mod]) for mod in R.MODS},
                          P={k: torch.cat(v).numpy() for k, v in P.items()})
    del FT
    log(f"  [{ctx.ds}/{split}] N={out.Z.shape[0]} valid-frame fraction {out.M.float().mean():.3f} "
        f"({time.time() - t0:.0f}s)")
    return out


def add_reference_row(results, ds, stage_name, clf, method, cond, pred, Y, tag=""):
    row = dict(stage=stage_name, dataset=ds, classifier=clf, method=method, run=0, condition=cond)
    met = metrics(pred, Y)
    if not results.has(row):
        row = dict(row, n=len(Y), **met)
        results.add(row)
        save_preds(PREDS_DIR, row, pred)
    log(f"  [{ds}] {stage_name} {clf} {method} {cond}: Acc2 {met['acc2_has0']:.2f} F1 {met['f1_w']:.2f} "
        f"MAE {met['mae']:.4f} r {met['corr']:.4f}{tag}")


def prepare_dataset(R, ds, results, on_pkl_freed=None):
    cfg = DATASETS[ds]
    sentinel = dict(stage="S0_reference", dataset=ds, classifier="mvcf", method="raw_input", run=0,
                    condition="clean")
    if cache_valid(ds) and (OUT_DIR / f"clf2_{ds}.pt").exists() and results.has(sentinel):
        log(f"  [{ds}] cache, clf2 and reference rows exist; PREPARE skipped")
        if on_pkl_freed:
            on_pkl_freed()
        return True
    ctx = SimpleNamespace(ds=ds, R=R)
    load_core_models(ctx, cfg)
    pkl = None
    try:
        pkl = load_pickle(cfg["pkl"])
        tr = encode_and_features(ctx, pkl, "train")
        va = encode_and_features(ctx, pkl, "valid")
        te = encode_and_features(ctx, pkl, "test")
    finally:
        pkl = None
        gc.collect()
        free_gpu()
        if on_pkl_freed:
            on_pkl_freed()
        log(f"  [{ds}] raw data released (RAM free {ram_info_gb('MemAvailable'):.1f} GiB)")

    cpt, cjs = cache_paths(ds)
    torch.save(dict(Ztr16=tr.Z, Mtr=tr.M, Zva=va.Z, Mva=va.M, Yva=va.Y, Zte=te.Z, Mte=te.M, Yte=te.Y),
               str(cpt))
    cjs.write_text(json.dumps(dict(ae_md5=file_hash(cfg["ae"]), norm_md5=file_hash(cfg["norm"]),
                                   n_train=int(tr.Z.shape[0]), n_valid=int(va.Z.shape[0]),
                                   n_test=int(te.Z.shape[0]), written=time.strftime("%Y-%m-%d %H:%M:%S"))))
    np.save(PREDS_DIR / f"y_test_{ds}.npy", te.Y.numpy().astype(np.float32))
    log(f"  [{ds}] latent cache written: {cpt.name}")

    Y = te.Y.numpy()
    for (clf, method, cond), pred in te.P.items():
        tag = f"  (expected {cfg['expect_mvcf']})" if (clf, method, cond) == ("mvcf", "raw_input", "clean") else ""
        add_reference_row(results, ds, "S0_reference", clf, method, cond, pred, Y, tag)
    add_reference_row(results, ds, "S0_reference", "none", "majority", "any", np.zeros_like(Y), Y,
                      "  (constant non-negative)")

    # second frozen classifier: trained once on GPU-resident normalised features
    clf2 = load_clf2(ds)
    if clf2 is None:
        try:
            Mtr, Mva, Mte = tr.M.to(DEVICE), va.M.to(DEVICE), te.M.to(DEVICE)
            clf2 = train_clf2_gpu(ds, tr.F, Mtr, tr.Y.to(DEVICE), va.F, Mva, va.Y.to(DEVICE))
        except Exception:  # noqa: BLE001
            log(f"  [{ds}] clf2 training FAILED (clf2 rows will be missing)\n{traceback.format_exc()}")
            clf2 = None
    if clf2 is not None:
        Mte = te.M.to(DEVICE)
        with torch.no_grad():
            def run_clf2():
                out = []
                for sl in chunks(te.Y.shape[0], 512):
                    feats = {m: te.F[m][sl].float() for m in te.F}
                    out.append(clf2(feats, Mte[sl]).float().cpu())
                return torch.cat(out).numpy()
            add_reference_row(results, ds, "S0_reference", "clf2", "raw_input", "clean", run_clf2(), Y)
    del tr, va, te
    free_gpu()
    return True


# ============================================================================ EVALUATION (latents only)
def build_eval_ctx(R, ds):
    cfg = DATASETS[ds]
    ctx = SimpleNamespace(ds=ds, R=R, den={}, clf2=None, mlp={}, bs=EVAL_BS,
                          mlp_dir=MLP_DIR, preds_dir=PREDS_DIR)
    load_core_models(ctx, cfg)
    cache = torch.load(str(cache_paths(ds)[0]), map_location="cpu", weights_only=False)
    ctx.Ztr16, ctx.Mtr = cache["Ztr16"].to(DEVICE), cache["Mtr"].to(DEVICE)
    ctx.Zva, ctx.Mva = cache["Zva"].to(DEVICE), cache["Mva"].to(DEVICE)
    ctx.Zte, ctx.Mte, ctx.Yte = cache["Zte"].to(DEVICE), cache["Mte"].to(DEVICE), cache["Yte"].cpu()
    del cache
    for run, seed in enumerate(SEEDS):
        if run_complete(ds, seed):
            ctx.den[run] = load_denoiser(R, run_paths(ds, seed)[0])
    log(f"  [{ds}] denoiser runs available: {[SEEDS[r] for r in sorted(ctx.den)]}")
    ctx.clf2 = load_clf2(ds)
    ctx.classifiers = OrderedDict()
    ctx.classifiers["mvcf"] = lambda z, m: ctx.R.decode_and_predict(z, m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE)
    if ctx.clf2 is not None:
        ctx.classifiers["clf2"] = lambda z, m: clf2_from_latent(ctx, z, m)
    ctx.mean_lat = mean_latent(ctx.Ztr16, ctx.Mtr)
    ctx.knn = KNNImputer(ctx.Ztr16, ctx.Mtr)
    log(f"  [{ds}] evaluation context ready | {gpu_report()}")
    return ctx


def latent_reference(ctx, results):
    eval_condition(ctx, results, "S0_reference", "clean", whole_lost_fn(ctx, "clean"), ["ae_roundtrip"])


def mask_patterns(ctx, results):
    for cond, mods in PATTERNS.items():
        if len(mods) == 0:
            methods = ["imputer"]
        elif len(mods) == 1:
            methods = ["zero", "mean", "knn", "mlp", "imputer"]
        else:
            methods = ["zero", "mean", "knn", "imputer"]
        eval_condition(ctx, results, "S0_masks", cond, whole_lost_fn(ctx, cond), methods)


def steps_sweep(ctx, results):
    mv = {"mvcf": ctx.classifiers["mvcf"]}
    for cond in STEPS_CONDS:
        for steps in STEPS_SWEEP:
            eval_condition(ctx, results, "S3_steps", cond, whole_lost_fn(ctx, cond), ["imputer"],
                           steps=steps, classifiers=mv)


def partial_loss(ctx, results):
    if FRAMEWISE_OK:
        eval_condition(ctx, results, "S2_check", "miss_t", whole_lost_fn(ctx, "miss_t"),
                       ["imputer_framewise"], classifiers={"mvcf": ctx.classifiers["mvcf"]})
    else:
        log(f"  [{ctx.ds}] the frame-level sampler failed its PREFLIGHT check: S2 runs without the imputer")
    for target in ("text", "all"):
        methods = (["zero", "mean", "interp", "obs_mean", "knn"] + (["mlp"] if target == "text" else [])
                   + (["imputer", "imputer_tau0"] if FRAMEWISE_OK else []))
        for model, rates in RATES.items():
            for rate in rates:
                fn = partial_lost_fn(ctx, target, model, rate)
                eval_condition(ctx, results, "S2_partial", f"{target}_{model}", fn, methods, partial=True,
                               extra=dict(loss_model=model, target=target, rate=rate))


def posterior_avg(ctx, results):
    for cond in S4_WHOLE:
        eval_posterior_avg(ctx, results, cond, whole_lost_fn(ctx, cond), "imputer", False, S4_STEPS, mlog=MLOG)
    if FRAMEWISE_OK:
        for target, model, rate in S4_PARTIAL:
            eval_posterior_avg(ctx, results, f"{target}_{model}", partial_lost_fn(ctx, target, model, rate),
                               "imputer_tau0", True, S4_STEPS,
                               extra=dict(loss_model=model, target=target, rate=rate), mlog=MLOG)
    else:
        log(f"  [{ctx.ds}] the frame-level sampler failed its PREFLIGHT check: S4 partial-loss rows skipped")
    for cond in S4_CHECK_CONDS:
        eval_posterior_avg(ctx, results, cond, whole_lost_fn(ctx, cond), "imputer", False, S4_CHECK_STEPS,
                           runs=[0], mlog=MLOG)
    s4_consistency(ctx)


def latent_mse_stage(ctx, results):
    if MLOG is not None:
        latent_mse_baselines(ctx, MLOG)


def onestep_stage(ctx, results):
    """One-step read-out at several noise levels, and the production chain started at
    S6_CHAIN_T with the same generator (its first step is the one-step read-out)."""
    if not ONESTEP_OK:
        log(f"  [{ctx.ds}] the one-step read-out failed its PREFLIGHT check: S6 skipped")
        return
    for cond in S6_WHOLE:
        lf = whole_lost_fn(ctx, cond)
        for ts in S6_TSTARS:
            eval_posterior_avg(ctx, results, cond, lf, "onestep", False, 1, stage_name="S6_onestep", mlog=MLOG,
                               t_start=ts, name=f"onestep_t{ts}")
        eval_posterior_avg(ctx, results, cond, lf, "imputer", False, S4_STEPS, stage_name="S6_onestep", mlog=MLOG,
                           t_start=S6_CHAIN_T, name=f"chain_t{S6_CHAIN_T}")


def s4_consistency(ctx):
    """The first S4 sample uses the generator of the single-sample rows, so it must
    reproduce them exactly: S3_steps (10 steps, MVCF, all seeds) and S0_masks (50 steps,
    seed 42, both classifiers)."""
    pairs = []
    if S4_STEPS in STEPS_SWEEP:
        for cond in STEPS_CONDS:
            for run in sorted(ctx.den):
                pairs.append((dict(stage="S4_posterior", dataset=ctx.ds, classifier="mvcf", method="imputer_k1",
                                   run=run, condition=cond, steps=S4_STEPS, t_start=-1),
                              dict(stage="S3_steps", dataset=ctx.ds, classifier="mvcf", method="imputer",
                                   run=run, condition=cond, steps=S4_STEPS, t_start=-1)))
    for cond in S4_CHECK_CONDS:
        for c in ctx.classifiers:
            pairs.append((dict(stage="S4_posterior", dataset=ctx.ds, classifier=c, method="imputer_k1", run=0,
                               condition=cond, steps=S4_CHECK_STEPS, t_start=-1),
                          dict(stage="S0_masks", dataset=ctx.ds, classifier=c, method="imputer", run=0,
                               condition=cond, steps=50, t_start=-1)))
    worst, n, missing = 0.0, 0, 0
    for a, b in pairs:
        fa, fb = pred_file(ctx.preds_dir, a), pred_file(ctx.preds_dir, b)
        if not (fa.exists() and fb.exists()):
            missing += 1
            continue
        pa, pb = np.load(fa), np.load(fb)
        if pa.shape != pb.shape:
            missing += 1
            continue
        worst = max(worst, float(np.abs(pa - pb).max()))
        n += 1
    # Other noise draws would move single predictions by about 1 on the [-3, 3] scale. Differences
    # of about 1e-3 to 1e-2 with equal metrics are rounding differences between two processes,
    # amplified by the sampling chain.
    verdict = ("no pairs to compare" if n == 0 else "IDENTICAL" if worst < 1e-3 else
               "SAME SAMPLES (floating-point differences between processes)" if worst < 0.1 else "DIFFERENT")
    log(f"  [{ctx.ds}] S4 consistency: first posterior sample vs the existing single-sample rows: "
        f"{n} pairs compared, {missing} missing, max|dpred| {worst:.2e} -> {verdict}")


def evaluate_dataset(R, ds, results, pass_idx):
    if not cache_valid(ds):
        log(f"  [{ds}] no valid latent cache (PREPARE failed?); evaluation skipped")
        return
    ctx = build_eval_ctx(R, ds)

    def train_all_mlps():
        for k in range(R.M):
            for run in (0, 1, 2):
                try:
                    get_mlp(ctx, k, run)
                except Exception:  # noqa: BLE001
                    log(f"  [{ds}] MLP {R.MODS[k]} run {run} FAILED (its rows will be skipped)\n"
                        f"{traceback.format_exc()}")
    if pass_idx == 1:
        stage(f"{ds}:P{pass_idx}:mlp_baselines", train_all_mlps)
    stage(f"{ds}:P{pass_idx}:S0_latent_reference", latent_reference, ctx, results)
    stage(f"{ds}:P{pass_idx}:S0_mask_patterns", mask_patterns, ctx, results)
    stage(f"{ds}:P{pass_idx}:S2_partial_loss", partial_loss, ctx, results)
    stage(f"{ds}:P{pass_idx}:S3_steps", steps_sweep, ctx, results)
    stage(f"{ds}:P{pass_idx}:S4_posterior", posterior_avg, ctx, results)
    stage(f"{ds}:P{pass_idx}:S5_latent_mse", latent_mse_stage, ctx, results)
    stage(f"{ds}:P{pass_idx}:S6_onestep", onestep_stage, ctx, results)
    del ctx
    free_gpu()


@torch.no_grad()
def measure_latency(R, ds, results):
    if not (run_complete(ds, 42) and cache_valid(ds)):
        log(f"  [{ds}] latency skipped (no seed-42 denoiser or no cache)")
        return
    ctx = SimpleNamespace(ds=ds, R=R)
    load_core_models(ctx, DATASETS[ds])
    cache = torch.load(str(cache_paths(ds)[0]), map_location="cpu", weights_only=False)
    z = cache["Zte"][:1].to(DEVICE).float()
    m = cache["Mte"][:1].to(DEVICE)
    del cache
    den, sch = load_denoiser(R, run_paths(ds, 42)[0])
    k = R.midx["text"]
    lost = torch.zeros_like(m)
    lost[:, :, k] = True
    tau = tau_for(R, "miss_t", 1)
    z_in = torch.where(lost.unsqueeze(-1), torch.zeros_like(z), z)

    def timed(fn, warm=10, rep=50):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(rep):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / rep * 1000.0

    row = dict(stage="S3_latency", dataset=ds, classifier="mvcf", method="clean_path", run=0, condition="clean")
    if not results.has(row):
        ms = timed(lambda: R.decode_and_predict(z, m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE))
        results.add(dict(row, n=1, latency_ms=round(ms, 3), eval_bs=1))
        log(f"  [{ds}] latency clean path (decode + MVCF), batch 1: {ms:.2f} ms")
    for steps in LATENCY_STEPS:
        row = dict(stage="S3_latency", dataset=ds, classifier="mvcf", method="imputer", run=0,
                   condition="miss_t", steps=steps, t_start=-1, denoiser_seed=SEEDS[0])
        if results.has(row):
            continue
        icfg = make_icfg(R, steps, -1)

        def one():
            zh = R.unified(z_in, z_in, m, tau, den, sch, icfg, DEVICE, cuda_gen(GEN_BASE))
            return R.decode_and_predict(zh, m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE)
        ms = timed(one)
        results.add(dict(row, n=1, latency_ms=round(ms, 3), eval_bs=1))
        log(f"  [{ds}] latency imputation, {steps} DDIM steps, batch 1: {ms:.2f} ms")
    # K-sample estimate for one item: the K samples run as one batch of K (one sampler call)
    row = dict(stage="S3_latency", dataset=ds, classifier="mvcf", method=f"imputer_avg{S4_K}_pred", run=0,
               condition="miss_t", steps=S4_STEPS, t_start=-1, denoiser_seed=SEEDS[0])
    if not results.has(row):
        zK = z_in.expand(S4_K, -1, -1, -1).contiguous()
        mK = m.expand(S4_K, -1, -1).contiguous()
        tK = tau_for(R, "miss_t", S4_K)
        icfgK = make_icfg(R, S4_STEPS, -1)

        def one_k():
            zh = R.unified(zK, zK, mK, tK, den, sch, icfgK, DEVICE, cuda_gen(GEN_BASE))
            return R.decode_and_predict(zh, mK, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1).mean()
        ms = timed(one_k)
        results.add(dict(row, n=1, latency_ms=round(ms, 3), eval_bs=S4_K))
        log(f"  [{ds}] latency K = {S4_K} samples batched, {S4_STEPS} DDIM steps, one item: {ms:.2f} ms")
    # one-step read-out for one item: a single noise draw, and K draws as one batch
    for tag, kk in (("k1", 1), (f"avg{S4_K}_pred", S4_K)):
        row = dict(stage="S3_latency", dataset=ds, classifier="mvcf", method=f"onestep_t{S6_TSTARS[0]}_{tag}",
                   run=0, condition="miss_t", steps=1, t_start=S6_TSTARS[0], denoiser_seed=SEEDS[0])
        if results.has(row):
            continue
        zb = z_in.expand(kk, -1, -1, -1).contiguous()
        mb = m.expand(kk, -1, -1).contiguous()
        lb = lost.expand(kk, -1, -1).contiguous()
        tb = tau_for(R, "miss_t", kk)

        def one_s():
            zh = onestep_readout(R, zb, lb, mb, tb, den, sch, S6_TSTARS[0], cuda_gen(GEN_BASE))
            return R.decode_and_predict(zh, mb, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1).mean()
        ms = timed(one_s)
        results.add(dict(row, n=1, latency_ms=round(ms, 3), eval_bs=kk))
        log(f"  [{ds}] latency one-step read-out at t = {S6_TSTARS[0]}, {kk} noise draw(s), one item: {ms:.2f} ms")
    del ctx, den, sch
    free_gpu()


# ============================================================================ S1 background training
def train_cmd(ds, seed):
    cfg = DATASETS[ds]
    tr = cfg["train"]
    cmd = [PYTHON_BIN, "-m", "ldi.train_diffusion_robust", "--dataset", ds,
           "--pkl-path", cfg["pkl"], "--ae-path", cfg["ae"], "--norm-path", cfg["norm"],
           "--save-dir", cfg["ckpt_dir"], "--log-dir", cfg["log_dir"], "--save-tag", seed_tag(seed),
           "--init-from", cfg["clean_init"], "--p-missing", "0.3",
           "--epochs", str(tr["epochs"]), "--batch-size", "32", "--lr", tr["lr"],
           "--warmup-epochs", str(tr["warmup"]), "--min-lr-ratio", "0.01",
           "--weight-decay", "1e-5", "--grad-clip", "1.0", "--seed", str(seed),
           "--cfg-dropout-p", "0.1", "--patience", str(tr["patience"]),
           "--sample-every", "10", "--num-inference-steps", "50", "--clip-x0", "3.0",
           "--t-min-corrupted", "200", "--num-workers", str(tr["workers"])]
    if tr["pin"]:
        cmd.append("--pin-memory")
    return cmd + ["--amp-dtype", "bfloat16"]


def build_train_jobs():
    jobs = []
    for ds, cfg in DATASETS.items():
        pkl_gb = os.path.getsize(cfg["pkl"]) / 2 ** 30 if Path(cfg["pkl"]).exists() else 1.0
        for seed in SEEDS:
            if run_complete(ds, seed):
                continue
            jobs.append(dict(ds=ds, seed=seed, tag=seed_tag(seed), cmd=train_cmd(ds, seed),
                             ram_gb=2.0 * pkl_gb + 1.5, retries=0,
                             logf=OUT_DIR / "logs" / f"train_{ds}_{seed_tag(seed)}.out"))
    jobs.sort(key=lambda j: (0 if j["ds"] == "mosi" else 1, j["seed"]))   # small jobs first
    return jobs


class TrainScheduler(threading.Thread):
    """Runs the training subprocesses in the background, at most MAX_PARALLEL_TRAIN at
    a time, launching one only when enough GPU memory and RAM are free. MOSEI jobs wait
    until the evaluation process has released the MOSEI pickle (mosei_gate). When the
    main process is idle (main_idle) and nothing is running, one job is always allowed,
    so the queue can never stall."""

    def __init__(self, jobs, mosei_gate, main_idle):
        super().__init__(name="train-scheduler", daemon=True)
        self.jobs, self.mosei_gate, self.main_idle = jobs, mosei_gate, main_idle
        self.running = []
        self.finished = threading.Event()
        self.summary = []
        n = os.cpu_count() or 8
        self.env = dict(os.environ, OMP_NUM_THREADS=str(max(2, n // 4)),
                        MKL_NUM_THREADS=str(max(2, n // 4)), PYTHONUNBUFFERED="1")
        self._last_reason_log = 0.0

    def _can_launch(self, j):
        if len(self.running) >= MAX_PARALLEL_TRAIN:
            return False, "maximum parallel trainings running"
        if self.main_idle.is_set() and not self.running:
            return True, ""
        g = gpu_free_gb()
        if g < TRAIN_GPU_GB:
            return False, f"GPU free {g:.1f} GiB < {TRAIN_GPU_GB}"
        r = ram_info_gb("MemAvailable")
        if math.isnan(r):
            return (not self.running), "RAM unknown: one training at a time"
        need = j["ram_gb"] + (2.0 if self.main_idle.is_set() else RAM_HEADROOM_GB)
        if r < need:
            return False, f"RAM free {r:.1f} GiB < {need:.1f} GiB needed"
        return True, ""

    def _start(self, j):
        Path(DATASETS[j["ds"]]["log_dir"]).mkdir(parents=True, exist_ok=True)
        marker = run_paths(j["ds"], j["seed"])[2]
        if marker.exists():
            marker.unlink()
        j["fh"] = open(j["logf"], "w")
        j["proc"] = subprocess.Popen(j["cmd"], cwd=str(PROJECT_ROOT), stdout=j["fh"],
                                     stderr=subprocess.STDOUT, env=self.env)
        j["t0"] = time.time()
        self.running.append(j)
        log(f"  [train] started {j['ds']} seed {j['seed']} (pid {j['proc'].pid}); running {len(self.running)}; "
            f"GPU free {gpu_free_gb():.1f} GiB, RAM free {ram_info_gb('MemAvailable'):.1f} GiB; log {j['logf']}")

    def _finish(self, j, rc, pending):
        j["fh"].close()
        best, final, marker = run_paths(j["ds"], j["seed"])
        mins = (time.time() - j["t0"]) / 60
        if rc == 0 and best.exists():
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"  [train] {j['ds']} seed {j['seed']} finished OK in {mins:.0f} min")
            self.summary.append(f"{j['ds']} seed {j['seed']}: OK ({mins:.0f} min)")
        elif j["retries"] < 1:
            j["retries"] += 1
            pending.append(j)
            log(f"  [train] {j['ds']} seed {j['seed']} FAILED (exit {rc}, {mins:.0f} min); queued once more. "
                f"See {j['logf']}")
        else:
            log(f"  [train] {j['ds']} seed {j['seed']} FAILED again (exit {rc}); giving up. See {j['logf']}")
            self.summary.append(f"{j['ds']} seed {j['seed']}: FAILED (exit {rc})")

    def run(self):
        pending = list(self.jobs)
        last_launch = 0.0
        try:
            while pending or self.running:
                for j in list(self.running):
                    rc = j["proc"].poll()
                    if rc is None and time.time() - j["t0"] > TRAIN_TIMEOUT_H * 3600:
                        j["proc"].kill()
                        rc = j["proc"].wait()
                        log(f"  [train] {j['ds']} seed {j['seed']} killed after {TRAIN_TIMEOUT_H} h")
                    if rc is not None:
                        self.running.remove(j)
                        self._finish(j, rc, pending)
                if pending and time.time() - last_launch >= LAUNCH_GAP_S:
                    reason = ""
                    for j in list(pending):
                        if j["ds"] == "mosei" and not self.mosei_gate.is_set():
                            reason = "MOSEI jobs wait until the evaluation has released the MOSEI data"
                            continue
                        ok, reason = self._can_launch(j)
                        if ok:
                            pending.remove(j)
                            self._start(j)
                            last_launch = time.time()
                            break
                    else:
                        if reason and time.time() - self._last_reason_log > 600:
                            log(f"  [train] {len(pending)} job(s) waiting: {reason}")
                            self._last_reason_log = time.time()
                time.sleep(15)
        except Exception:  # noqa: BLE001
            log(f"  [train] scheduler error\n{traceback.format_exc()}")
        finally:
            self.finished.set()


# ============================================================================ preflight
def preflight(R):
    cfg = DATASETS["mosi"]
    ctx = SimpleNamespace(ds="mosi", R=R, clf2=None, den={}, mlp={}, bs=16)
    checks = OrderedDict()
    tmp = OUT_DIR / "preflight_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    ctx.mlp_dir, ctx.preds_dir = tmp, tmp

    def chk(name, fn):
        try:
            info = fn()
            checks[name] = True
            log(f"PREFLIGHT {name}: PASS" + (f" | {info}" if info else ""))
        except Exception as e:  # noqa: BLE001
            checks[name] = False
            log(f"PREFLIGHT {name}: FAIL | {e!r}\n{traceback.format_exc()}")

    def c_mods():
        if not {"text", "audio", "vision"} <= set(R.MODS):
            raise RuntimeError(f"unexpected MODALITIES {R.MODS}")
        return f"MODALITIES={R.MODS} TAU_CLEAN={R.TAU_CLEAN} TAU_MISSING={R.TAU_MISSING}"
    chk("modalities", c_mods)

    def c_files():
        missing = []
        for ds, c in DATASETS.items():
            for key in ("pkl", "ae", "norm", "clean_init"):
                if not Path(c[key]).exists():
                    missing.append(c[key])
        if missing:
            raise FileNotFoundError(f"missing: {missing}")
        st = {f"{ds}/s{s}": ("complete" if run_complete(ds, s) else "to train") for ds in DATASETS for s in SEEDS}
        return f"all inputs found; denoisers: {st}"
    chk("input_files", c_files)

    def c_models():
        load_core_models(ctx, cfg)
        return f"MVCF={ctx.mvcf_path}"
    chk("load_models", c_models)

    def c_den():
        p = run_paths("mosi", 42)[0]
        if not p.exists():
            raise FileNotFoundError(f"seed-42 denoiser not found: {p}")
        ctx.den[0] = load_denoiser(R, p)
        return f"denoiser={p.name}"
    chk("load_denoiser", c_den)

    def c_data():
        ctx.pkl = load_pickle(cfg["pkl"])
        base = make_base(R, ctx.pkl, "test")
        ctx.base_batch = first_batch(base, 32)
        y = get_label(ctx.base_batch)
        shapes = {k: tuple(v.shape) for k, v in ctx.base_batch.items() if torch.is_tensor(v)}
        return f"test N={len(base)} label shape {tuple(y.shape)} base dataset tensors {shapes}"
    chk("load_data", c_data)

    chk("project_sources", dump_project_sources)

    def c_encode():
        """Choose the raw-batch layout: features and labels identical to the base
        dataset, accepted by the encoder, encoder masks agreeing with the dataset mask."""
        global RAW_MODE
        best = None
        for mode in RAW_MODES:
            keys = None
            try:
                rb = first_batch(make_raw_dataset(R, ctx.pkl, "test", mode), 32)
                keys = sorted(project_view(rb))
                note = check_raw_equivalence(R, rb, ctx.base_batch)
                with torch.no_grad():
                    z, m = R.encode_raw(project_view(rb), ctx.ae, ctx.normalizer, DEVICE)
                if z.dim() != 4 or tuple(m.shape) != tuple(z.shape[:3]):
                    raise RuntimeError(f"unexpected shapes z {tuple(z.shape)} masks {tuple(m.shape)}")
                m = m.to(DEVICE).bool()
                ag = mask_agreement(R, m, ctx.base_batch)
                log(f"PREFLIGHT   raw layout {mode!r}: usable | keys {keys} | {note} | encoder masks vs "
                    f"dataset mask: {'no dataset mask' if ag is None else f'{ag * 100:.1f}% agree'}")
                score = 1.0 if ag is None else ag
                if best is None or score > best[0] + 1e-9:
                    best = (score, mode, rb, z, m)
                if score >= 1.0 - 1e-9:
                    break
            except Exception as e:  # noqa: BLE001
                log(f"PREFLIGHT   raw layout {mode!r}: not usable | {e!r} | keys {keys} | at {last_frame()}")
        if best is None:
            raise RuntimeError(f"no raw-batch layout is accepted; base dataset keys {sorted(ctx.base_batch)}; "
                               f"project code: {OUT_DIR / 'project_api_sources.txt'}")
        score, RAW_MODE, rb, z, m = best
        if score < 0.999:
            log(f"PREFLIGHT   WARNING: encoder masks agree with the dataset frame mask on only "
                f"{score * 100:.1f}% of entries (layout {RAW_MODE!r}); check the S0 reference rows")
        ctx.pf_batch = rb
        ctx.z, ctx.m, ctx.y = z.to(DEVICE).float(), m, get_label(rb)
        return f"raw layout {RAW_MODE!r} | z {tuple(z.shape)} masks {tuple(m.shape)} valid {m.float().mean():.3f}"
    chk("encode", c_encode)

    def c_raw():
        p = mvcf_raw(ctx, ctx.pf_batch).cpu()
        if not torch.isfinite(p).all():
            raise RuntimeError("non-finite MVCF raw predictions")
        return f"MVCF raw Acc2 on 32 samples {metrics(p.numpy(), ctx.y.numpy())['acc2_has0']:.1f}"
    chk("mvcf_raw_path", c_raw)

    def c_dec():
        with torch.no_grad():
            p = R.decode_and_predict(ctx.z, ctx.m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1).cpu()
        if not torch.isfinite(p).all():
            raise RuntimeError("non-finite predictions")
        return f"AE roundtrip Acc2 on 32 samples {metrics(p.numpy(), ctx.y.numpy())['acc2_has0']:.1f}"
    chk("decode_and_predict", c_dec)

    k = R.midx["text"]

    def text_missing():
        lost = torch.zeros_like(ctx.m)
        lost[:, :, k] = True
        return lost, tau_for(R, "miss_t", int(ctx.z.shape[0]))

    def c_pipe():
        _, tau = text_missing()
        den, sch = ctx.den[0]
        with torch.no_grad():
            p = R.inference_pipeline(project_view(ctx.pf_batch), tau, ctx.ae, ctx.normalizer, ctx.mvcf,
                                     den, sch, make_icfg(R, 10, -1), DEVICE).reshape(-1).cpu()
        if not torch.isfinite(p).all():
            raise RuntimeError("non-finite predictions")
        return f"inference_pipeline, text missing, 10 steps: Acc2 {metrics(p.numpy(), ctx.y.numpy())['acc2_has0']:.1f}"
    chk("inference_pipeline", c_pipe)

    def c_leak():
        lost, tau = text_missing()
        den, sch = ctx.den[0]
        z_in = torch.where(lost.unsqueeze(-1), torch.zeros_like(ctx.z), ctx.z)
        with torch.no_grad():
            zs = R.unified(z_in, z_in, ctx.m, tau, den, sch, make_icfg(R, 10, -1), DEVICE, cuda_gen(7))
            zt = R.unified(R.apply_stream_flags(ctx.z, tau), ctx.z, ctx.m, tau, den, sch,
                           make_icfg(R, 10, -1), DEVICE, cuda_gen(7))
            ps = R.decode_and_predict(zs, ctx.m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1)
            pt = R.decode_and_predict(zt, ctx.m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1)
        dz = float((zs - zt)[:, :, k].abs().max())
        dp = float((ps - pt).abs().mean())
        flag = "OK (true latent of the missing slot is not used)" if dz < 1e-4 else \
            "WARNING: output depends on the true missing latent"
        return f"max|dz| missing slot {dz:.2e}, mean|dpred| {dp:.2e}: {flag}"
    chk("leakage_test", c_leak)

    def c_frame():
        lost, tau = text_missing()
        den, sch = ctx.den[0]
        z_in = torch.where(lost.unsqueeze(-1), torch.zeros_like(ctx.z), ctx.z)
        with torch.no_grad():
            zu = R.unified(z_in, z_in, ctx.m, tau, den, sch, make_icfg(R, 10, -1), DEVICE, cuda_gen(11))
            zf = repaint_framewise(R, z_in, ~lost, ctx.m, tau, den, sch, 10, cuda_gen(11))
            pu = R.decode_and_predict(zu, ctx.m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1)
            pf = R.decode_and_predict(zf, ctx.m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE).reshape(-1)
        # same seed, same draws: on the missing slot the two samplers must coincide
        dz = float((zu - zf)[:, :, k].abs().max())
        if dz > 1e-3:
            raise RuntimeError(f"frame-level sampler differs from the production sampler on the missing "
                               f"slot (max|dz| {dz:.3g}); the S2 imputer rows would not be trustworthy")
        agree = float(((pu >= 0) == (pf >= 0)).float().mean()) * 100
        return (f"missing slot identical to the production sampler (max|dz| {dz:.1e}); predictions "
                f"(observed slots pasted back exactly) mean|dpred| {float((pu - pf).abs().mean()):.4f}, "
                f"sign agreement {agree:.0f}%")
    chk("framewise_vs_unified", c_frame)

    def c_base():
        raw_tr = make_raw_dataset(R, ctx.pkl, "train")
        with torch.no_grad():
            zt, mt = R.encode_raw(project_view(first_batch(raw_tr, 64)), ctx.ae, ctx.normalizer, DEVICE)
        zt, mt = zt.to(DEVICE), mt.to(DEVICE).bool()
        ctx.Ztr16, ctx.Mtr = zt.half(), mt
        ctx.Zva, ctx.Mva = zt.float(), mt
        ctx.mean_lat = mean_latent(ctx.Ztr16, ctx.Mtr)
        ctx.knn = KNNImputer(ctx.Ztr16, ctx.Mtr, K=5)
        lost, _ = text_missing()
        part = torch.from_numpy(make_loss_mask(ctx.m.cpu().numpy(), [k], "ge", 0.3, 0)).to(DEVICE)
        outs = [ctx.knn.impute(ctx.z, ctx.m, lost), ctx.knn.impute(ctx.z, ctx.m, part),
                interp_fill(ctx.z, ctx.m, part, ctx.mean_lat)]
        if not all(torch.isfinite(o).all() for o in outs):
            raise RuntimeError("non-finite baseline output")
        return "mean / kNN / interpolation OK"
    chk("baselines", c_base)

    def c_onestep():
        """Plumbing of the one-step read-out, on slots where the truth is known: with every
        stream clean, the x0 estimate at t = 200 must not be worse than the input rescaled
        without the denoiser (z_t / sqrt(alpha_bar)). A wrong step, sign or tensor would make
        it clearly worse; the 5% margin only absorbs the x0 clipping."""
        den, sch = ctx.den[0]
        t0 = S6_TSTARS[0]
        tau_clean = torch.full((int(ctx.z.shape[0]), R.M), R.TAU_CLEAN, device=DEVICE, dtype=torch.long)
        x0, z_t = onestep_x0(R, ctx.z, ctx.m, tau_clean, den, sch, t0, cuda_gen(5))
        a = sch.alphas_cumprod.to(DEVICE)[t0].float()
        mf = ctx.m.unsqueeze(-1).float()
        sst = float((((ctx.z - ctx.mean_lat.unsqueeze(0)) * mf).double() ** 2).sum())
        sse_den = float((((x0 - ctx.z) * mf).double() ** 2).sum())
        sse_raw = float((((z_t / a.sqrt() - ctx.z) * mf).double() ** 2).sum())
        r2_den, r2_raw = 1.0 - sse_den / sst, 1.0 - sse_raw / sst
        if not (math.isfinite(sse_den) and sse_raw > 0 and sse_den <= 1.05 * sse_raw):
            raise RuntimeError(f"one-step x0 of clean slots: R2 {r2_den:.3f}, without the denoiser {r2_raw:.3f} "
                               f"(error ratio {sse_den / max(sse_raw, 1e-30):.2f}); the read-out does not use "
                               f"the denoiser correctly")
        # the missing-slot read-out itself, and (informative) the production sampler with one step
        lost, tau = text_missing()
        z_in = torch.where(lost.unsqueeze(-1), torch.zeros_like(ctx.z), ctx.z)
        zo = onestep_readout(R, z_in, lost, ctx.m, tau, den, sch, t0, cuda_gen(11))
        if not bool(torch.isfinite(zo).all()) or float((zo - z_in)[:, :, k].abs().max()) == 0.0:
            raise RuntimeError("one-step read-out of the missing slot is not finite or did not change the slot")
        if float(((zo - ctx.z) * (~lost).unsqueeze(-1)).abs().max()) != 0.0:
            raise RuntimeError("one-step read-out changed observed entries")
        note = ""
        try:
            zu = R.unified(z_in, z_in, ctx.m, tau, den, sch, make_icfg(R, 1, t0), DEVICE, cuda_gen(11))
            d = float((zu - zo)[:, :, k].abs().max())
            note = (f"; production sampler with 1 step from t = {t0}: missing slot "
                    f"{'identical' if d < 1e-4 else f'differs (max|dz| {d:.2e}: its 1-step schedule is not a pure x0 read-out)'}")
        except Exception as e:  # noqa: BLE001
            note = f"; production sampler with 1 step not available ({e!r})"
        return (f"clean-slot x0 at t = {t0}: R2 {r2_den:.3f} with the denoiser, {r2_raw:.3f} without "
                f"(error ratio {sse_den / sse_raw:.2f}){note}")
    chk("onestep_readout", c_onestep)

    def c_clf2():
        dims = {mm: int(torch.as_tensor(get_feat(ctx.pf_batch, mm)).shape[-1]) for mm in R.MODS}
        L = int(torch.as_tensor(get_feat(ctx.pf_batch, "audio")).shape[1])
        model = EarlyFusionTransformer(R.MODS, dims, L).to(DEVICE)
        feats = mask_feats(ctx, norm_feats(ctx, ctx.pf_batch), ctx.m)
        loss = F.l1_loss(model(feats, ctx.m), ctx.y.to(DEVICE))
        loss.backward()
        ctx.clf2 = model.eval()
        with torch.no_grad():
            p = clf2_from_latent(ctx, ctx.z, ctx.m)
        return f"clf2 train step loss {float(loss):.3f}; latent path output {tuple(p.shape)}"
    chk("clf2", c_clf2)

    def c_loss():
        v = np.ones((4000, 50, 1), dtype=bool)
        out = []
        for model, rate in (("iid", 0.3), ("ge", 0.3), ("ge", 0.7)):
            eff = make_loss_mask(v, [0], model, rate, 1).mean()
            if abs(eff - rate) > 0.03:
                raise RuntimeError(f"{model} rate {rate}: effective {eff:.3f}")
            out.append(f"{model}@{rate}->{eff:.3f}")
        return " ".join(out)
    chk("loss_models", c_loss)

    def c_dispatch():
        """The complete evaluation path on 32 samples in two batches of 16."""
        ctx.Zte, ctx.Mte, ctx.Yte = ctx.z, ctx.m, ctx.y.cpu()
        ctx.classifiers = OrderedDict()
        ctx.classifiers["mvcf"] = lambda z, m: R.decode_and_predict(z, m, ctx.ae, ctx.normalizer, ctx.mvcf, DEVICE)
        ctx.classifiers["clf2"] = lambda z, m: clf2_from_latent(ctx, z, m)
        pres = Results(tmp / "results.csv")
        saved = cfg["mlp_epochs"]
        cfg["mlp_epochs"] = 2
        try:
            eval_condition(ctx, pres, "PF", "miss_t", whole_lost_fn(ctx, "miss_t"),
                           ["zero", "mean", "knn", "mlp", "imputer"], steps=5)
            eval_condition(ctx, pres, "PF", "text_iid", partial_lost_fn(ctx, "text", "iid", 0.3),
                           ["zero", "mean", "interp", "obs_mean", "knn", "mlp", "imputer", "imputer_tau0"],
                           partial=True, steps=5, extra=dict(loss_model="iid", target="text", rate=0.3))
            eval_condition(ctx, pres, "PF", "all_ge", partial_lost_fn(ctx, "all", "ge", 0.3),
                           ["zero", "imputer"], partial=True, steps=5,
                           extra=dict(loss_model="ge", target="all", rate=0.3))
            # S4 path, K = 2: whole-modality (production sampler) and partial (frame-level, tau = 0),
            # with the latent-error log; S5 baseline path on one whole and one partial condition
            pml = CsvLog(tmp / "latent_mse.csv", MSE_FIELDS, MSE_KEYS)
            eval_posterior_avg(ctx, pres, "miss_t", whole_lost_fn(ctx, "miss_t"), "imputer", False, 5, K=2,
                               mlog=pml)
            eval_posterior_avg(ctx, pres, "text_iid", partial_lost_fn(ctx, "text", "iid", 0.3), "imputer_tau0",
                               True, 5, K=2, extra=dict(loss_model="iid", target="text", rate=0.3), mlog=pml)
            latent_mse_job(ctx, pml, "miss_t", whole_lost_fn(ctx, "miss_t"), ["zero", "mean", "knn", "mlp"],
                           False, {})
            latent_mse_job(ctx, pml, "text_iid", partial_lost_fn(ctx, "text", "iid", 0.3),
                           ["interp", "obs_mean"], True, dict(loss_model="iid", target="text", rate=0.3))
            # S6 paths, K = 2: one-step read-out at t = 200, the chain started at t = 200 (5 steps),
            # and the same chain through eval_condition (must equal the first chain sample)
            lf = whole_lost_fn(ctx, "miss_t")
            eval_posterior_avg(ctx, pres, "miss_t", lf, "onestep", False, 1, K=2, stage_name="S6_onestep",
                               mlog=pml, t_start=S6_TSTARS[0], name=f"onestep_t{S6_TSTARS[0]}")
            eval_posterior_avg(ctx, pres, "miss_t", lf, "imputer", False, 5, K=2, stage_name="S6_onestep",
                               mlog=pml, t_start=S6_CHAIN_T, name=f"chain_t{S6_CHAIN_T}")
            eval_condition(ctx, pres, "PF", "miss_t", lf, ["imputer"], steps=5, t_start=S6_CHAIN_T)
        finally:
            cfg["mlp_epochs"] = saved
        nden = len(ctx.den)
        expected = (2 * ((1 + 1 + 1 + 3 + nden) + (3 * 5 + 3 + 2 * nden) + (3 + nden)) + 2 * 3 * 2 * nden
                    + 2 * 3 * 2 * nden + 2 * nden)
        got = len(pres.done)
        npy = len(list(tmp.glob("*.npy")))
        if got != expected or npy != expected:
            raise RuntimeError(f"dispatch wrote {got} rows and {npy} prediction files, expected {expected}; "
                               f"see the FAILED lines above")
        # latent-error rows: S4 2 calls x 3 estimates x nden; S5 miss_t zero/mean/knn x1 + mlp x3,
        # text_iid interp/obs_mean x3 each; one stream (text) everywhere
        m_expected = 2 * 3 * nden + (1 + 1 + 1 + 3) + (3 + 3) + 2 * 3 * nden      # + S6: 2 calls x 3 estimates
        if len(pml.done) != m_expected:
            raise RuntimeError(f"latent-error log has {len(pml.done)} rows, expected {m_expected}; "
                               f"see the FAILED lines above")
        with open(tmp / "latent_mse.csv", newline="") as f:
            pm = {(r["stage"], r["method"], r["run"], r["condition"]): (float(r["r2"]) if r["r2"] else float("nan"))
                  for r in csv.DictReader(f)}
        r2_mean = pm.get(("S5_latent_mse", "mean", "0", "miss_t"))
        # SST is taken around the same training mean latent that mean-fill writes, so R2 = 0 exactly
        if r2_mean is None or not abs(r2_mean) < 1e-4:
            raise RuntimeError(f"mean-fill latent R2 on miss_t is {r2_mean}; it must be 0 by construction")
        # the first S4 sample must reproduce the single-sample rows (same generator)
        ex = dict(loss_model="iid", target="text", rate=0.3)
        worst = 0.0
        for c in ("mvcf", "clf2"):
            for (sa, ma, sb, mb, cond, e) in (("PF", "imputer", "S4_posterior", "imputer_k1", "miss_t", {}),
                                              ("PF", "imputer_tau0", "S4_posterior", "imputer_tau0_k1",
                                               "text_iid", ex)):
                ra = dict(stage=sa, dataset=ctx.ds, classifier=c, method=ma, run=0, condition=cond, steps=5,
                          t_start=-1, **e)
                rb = dict(ra, stage=sb, method=mb)
                worst = max(worst, float(np.abs(np.load(pred_file(tmp, ra)) - np.load(pred_file(tmp, rb))).max()))
        if worst > 1e-3:
            raise RuntimeError(f"the first S4 sample does not reproduce the single-sample rows "
                               f"(max|dpred| {worst:.3g}); S4 would not be comparable to S0 / S2 / S3")
        # S6: the first chain sample from t = 200 must equal eval_condition's sampler at t_start = 200
        worst6 = 0.0
        for c in ("mvcf", "clf2"):
            ra = dict(stage="PF", dataset=ctx.ds, classifier=c, method="imputer", run=0, condition="miss_t",
                      steps=5, t_start=S6_CHAIN_T)
            rb = dict(ra, stage="S6_onestep", method=f"chain_t{S6_CHAIN_T}_k1")
            worst6 = max(worst6, float(np.abs(np.load(pred_file(tmp, ra)) - np.load(pred_file(tmp, rb))).max()))
        if worst6 > 1e-3:
            raise RuntimeError(f"the S6 chain from t = {S6_CHAIN_T} does not reproduce the sampler started "
                               f"there (max|dpred| {worst6:.3g})")
        return (f"{got} rows and prediction files written, as expected; S4 first sample identical "
                f"(max|dpred| {worst:.1e}); S6 chain identical (max|dpred| {worst6:.1e}); "
                f"{len(pml.done)} latent-error rows, mean-fill R2 {r2_mean:+.3f}")
    chk("evaluation_dispatch", c_dispatch)

    core = ["modalities", "input_files", "load_models", "load_denoiser", "load_data", "encode",
            "decode_and_predict", "leakage_test"]
    ok = all(checks.get(c, False) for c in core)
    global FRAMEWISE_OK, ONESTEP_OK
    FRAMEWISE_OK = bool(checks.get("framewise_vs_unified", False))
    ONESTEP_OK = bool(checks.get("onestep_readout", False))
    failed = [n for n, v in checks.items() if not v]
    log(f"PREFLIGHT SUMMARY: {'PASS' if ok else 'FAIL'} | failed checks: {failed if failed else 'none'}"
        f"{'' if ok else ' | core check failed: evaluation is skipped, seed training still runs'}")
    ctx.__dict__.clear()
    shutil.rmtree(tmp, ignore_errors=True)
    free_gpu()
    return ok


# ============================================================================ summary / manifest
def write_summary():
    path = OUT_DIR / "results.csv"
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    gk = ["stage", "dataset", "classifier", "method", "condition", "loss_model", "target", "rate",
          "steps", "t_start"]
    mets = ["acc2_has0", "f1_w", "mae", "corr", "acc2_non0", "acc7", "latency_ms", "eff_loss_rate"]
    groups = OrderedDict()
    for r in rows:
        groups.setdefault(tuple(r.get(k, "") for k in gk), []).append(r)
    out = []
    for key, rs in groups.items():
        d = OrderedDict(zip(gk, key))
        d["runs"] = len(rs)
        for mn in mets:
            vals = []
            for r in rs:
                try:
                    v = float(r.get(mn, ""))
                    if math.isfinite(v):
                        vals.append(v)
                except ValueError:
                    pass
            if vals:
                d[mn + "_mean"] = round(statistics.mean(vals), 4)
                d[mn + "_sd"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        out.append(d)
    cols = gk + ["runs"] + [f"{m}_{s}" for m in mets for s in ("mean", "sd")]
    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in out:
            w.writerow(d)

    def cell(d, m, nd=2):
        if m + "_mean" not in d:
            return ""
        s = f"{d[m + '_mean']:.{nd}f}"
        return s + (f"±{d[m + '_sd']:.{nd}f}" if d["runs"] > 1 else "")

    def num(s, default=0.0):
        try:
            return float(s)
        except (TypeError, ValueError):
            return default

    lines = ["# LDI-MSA runs: summary (mean ± sd over runs)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from results.csv ({len(rows)} rows).", ""]
    for st in sorted({d["stage"] for d in out}):
        lines += [f"## {st}", "",
                  "| dataset | clf | method | condition | loss | target | rate | steps | t_start | runs | Acc-2 | F1 | MAE | r | latency ms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for d in sorted((d for d in out if d["stage"] == st),
                        key=lambda d: (d["dataset"], d["classifier"], d["condition"], d["loss_model"],
                                       d["target"], num(d["rate"]), d["method"],
                                       num(d["steps"]), num(d["t_start"]))):
            lines.append(f"| {d['dataset']} | {d['classifier']} | {d['method']} | {d['condition']} | "
                         f"{d['loss_model']} | {d['target']} | {d['rate']} | {d['steps']} | {d['t_start']} | "
                         f"{d['runs']} | {cell(d, 'acc2_has0')} | {cell(d, 'f1_w')} | {cell(d, 'mae', 4)} | "
                         f"{cell(d, 'corr', 4)} | {cell(d, 'latency_ms')} |")
        lines.append("")
    (OUT_DIR / "summary.md").write_text("\n".join(lines))
    log(f"summary written: {OUT_DIR / 'summary.md'} ({len(out)} grouped rows)")


def _holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max, m = [1.0] * len(ps), 0.0, len(ps)
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * ps[i]))
        adj[i] = run_max
    return adj


def _boot(d, ii):
    """Percentile bootstrap of mean(d) over test items with resample indices ii [B, N]:
    (point, lo, hi, two-sided p)."""
    bs = np.concatenate([d[ii[s:s + STATS_CHUNK]].mean(1) for s in range(0, ii.shape[0], STATS_CHUNK)])
    lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    p = 2.0 * min(float((bs <= 0).mean()), float((bs >= 0).mean()))
    return float(d.mean()), lo, hi, float(min(1.0, max(p, 1.0 / ii.shape[0])))


def write_stats():
    """stats.md / stats.csv: each imputer estimate against the strongest baseline of its
    condition (and the K-sample average against its own first sample), on the saved
    per-sample predictions. Delta = A - B on seed-averaged per-item correctness (Acc-2,
    points) and absolute error (MAE); paired bootstrap over test items; Holm within each
    section."""
    path = OUT_DIR / "results.csv"
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(dict)
    for r in rows:
        key = (r["dataset"], r["classifier"], r["stage"], r["method"], r["condition"], r["loss_model"],
               r["target"], r["rate"], r["steps"], r["t_start"])
        groups[key][r["run"]] = r

    def mean_acc(rr):
        vals = []
        for r in rr.values():
            try:
                vals.append(float(r["acc2_has0"]))
            except (TypeError, ValueError):
                pass
        return statistics.mean(vals) if vals else float("-inf")

    def strongest(ds, clf, stage_, cond, loss, target, rate, methods):
        cands = [(ds, clf, stage_, mth, cond, loss, target, rate, "", "") for mth in methods]
        cands = [k for k in cands if k in groups]
        return max(cands, key=lambda k: mean_acc(groups[k])) if cands else None

    def load_runs(rr):
        out = []
        for run in sorted(rr, key=lambda s: int(s)):
            f = pred_file(PREDS_DIR, rr[run])
            if not f.exists():
                return None
            p = np.load(f).astype(np.float64).reshape(-1)
            out.append(np.where(np.isfinite(p), p, 0.0))
        return np.stack(out) if out else None

    K, st = S4_K, str(S4_STEPS)
    plan = []
    for ds in DATASETS:
        for clf in ("mvcf", "clf2"):
            for cond in S4_WHOLE:
                b = strongest(ds, clf, "S0_masks", cond, "", "", "", ("zero", "mean", "knn", "mlp"))
                a1 = (ds, clf, "S0_masks", "imputer", cond, "", "", "", "50", "-1")
                ap = (ds, clf, "S4_posterior", f"imputer_avg{K}_pred", cond, "", "", "", st, "-1")
                al = (ds, clf, "S4_posterior", f"imputer_avg{K}_lat", cond, "", "", "", st, "-1")
                ak = (ds, clf, "S4_posterior", "imputer_k1", cond, "", "", "", st, "-1")
                plan += [("whole", a1, b), ("whole", ap, b), ("whole", al, b), ("whole", ap, ak)]
            for target, model, rate in S4_PARTIAL:
                cond, rs = f"{target}_{model}", fmt(float(rate))
                bm = ("zero", "mean", "interp", "obs_mean", "knn") + (("mlp",) if target == "text" else ())
                b = strongest(ds, clf, "S2_partial", cond, model, target, rs, bm)
                a1 = (ds, clf, "S2_partial", "imputer_tau0", cond, model, target, rs, "50", "-1")
                ap = (ds, clf, "S4_posterior", f"imputer_tau0_avg{K}_pred", cond, model, target, rs, st, "-1")
                al = (ds, clf, "S4_posterior", f"imputer_tau0_avg{K}_lat", cond, model, target, rs, st, "-1")
                ak = (ds, clf, "S4_posterior", "imputer_tau0_k1", cond, model, target, rs, st, "-1")
                plan += [("partial", a1, b), ("partial", ap, b), ("partial", al, b), ("partial", ap, ak)]
            # S6: one-step read-out against the regression baseline (fixed in advance: MLP for one
            # missing stream, kNN for two), against the full-chain average, and the chain from the
            # same start level against the one-step estimate
            t6, c6 = str(S6_TSTARS[0]), str(S6_CHAIN_T)
            for cond in S6_WHOLE:
                b = (ds, clf, "S0_masks", "mlp" if len(PATTERNS[cond]) == 1 else "knn", cond, "", "", "", "", "")
                o1 = (ds, clf, "S6_onestep", f"onestep_t{t6}_k1", cond, "", "", "", "1", t6)
                op = (ds, clf, "S6_onestep", f"onestep_t{t6}_avg{K}_pred", cond, "", "", "", "1", t6)
                ol = (ds, clf, "S6_onestep", f"onestep_t{t6}_avg{K}_lat", cond, "", "", "", "1", t6)
                cp = (ds, clf, "S6_onestep", f"chain_t{c6}_avg{K}_pred", cond, "", "", "", st, c6)
                fp = (ds, clf, "S4_posterior", f"imputer_avg{K}_pred", cond, "", "", "", st, "-1")
                plan += [("onestep", o1, b), ("onestep", op, b), ("onestep", ol, b), ("onestep", op, fp),
                         ("onestep", cp, op)]

    ycache, icache, recs, skipped = {}, {}, [], 0

    def labels(ds):
        if ds not in ycache:
            try:
                cache = torch.load(str(cache_paths(ds)[0]), map_location="cpu", weights_only=False)
                ycache[ds] = cache["Yte"].numpy().astype(np.float64).reshape(-1)
                del cache
            except Exception:  # noqa: BLE001
                ycache[ds] = None
                log(f"  [stats] test labels for {ds} not available (cache missing); its comparisons are skipped")
        return ycache[ds]

    def bacc_weights(yb):
        # per-item weights with mean(w * correct) = balanced accuracy (class sizes of the test set)
        npos, nneg = max(int(yb.sum()), 1), max(int((~yb).sum()), 1)
        return np.where(yb, yb.shape[0] / (2.0 * npos), yb.shape[0] / (2.0 * nneg))

    for sec, a, b in plan:
        ds = a[0]
        if b is None or a not in groups or b not in groups:
            skipped += 1
            continue
        Y = labels(ds)
        PA, PB = load_runs(groups[a]), load_runs(groups[b])
        if Y is None or PA is None or PB is None or PA.shape[1] != Y.shape[0] or PB.shape[1] != Y.shape[0]:
            skipped += 1
            continue
        if ds not in icache:
            rng = np.random.default_rng(20261121 + len(icache))
            icache[ds] = rng.integers(0, Y.shape[0], size=(STATS_BOOT, Y.shape[0]), dtype=np.int32)
        ii = icache[ds]
        yb = Y >= 0
        wts = bacc_weights(yb)
        cA = ((PA >= 0) == yb).astype(np.float64)
        cB = ((PB >= 0) == yb).astype(np.float64)
        acc = _boot((cA.mean(0) - cB.mean(0)) * 100.0, ii)
        bac = _boot(wts * (cA.mean(0) - cB.mean(0)) * 100.0, ii)
        mae = _boot(np.abs(PA - Y).mean(0) - np.abs(PB - Y).mean(0), ii)
        recs.append(OrderedDict(
            section=sec, dataset=ds, classifier=a[1], condition=a[4], loss_model=a[5], target=a[6], rate=a[7],
            A=f"{a[2]}/{a[3]} ({a[8]} steps)", A_runs=int(PA.shape[0]),
            B=f"{b[2]}/{b[3]}" + (f" ({b[8]} steps)" if b[8] else ""), B_runs=int(PB.shape[0]),
            d_acc2=round(acc[0], 3), d_acc2_lo=round(acc[1], 3), d_acc2_hi=round(acc[2], 3), p_acc2=acc[3],
            d_bacc=round(bac[0], 3), d_bacc_lo=round(bac[1], 3), d_bacc_hi=round(bac[2], 3), p_bacc=bac[3],
            d_mae=round(mae[0], 5), d_mae_lo=round(mae[1], 5), d_mae_hi=round(mae[2], 5), p_mae=mae[3],
            pos_A=round(float((PA >= 0).mean()) * 100, 2), pos_B=round(float((PB >= 0).mean()) * 100, 2),
            pos_label=round(float(yb.mean()) * 100, 2)))
    for sec in ("whole", "partial", "onestep"):
        idx = [i for i, r in enumerate(recs) if r["section"] == sec]
        for i, ph in zip(idx, _holm([recs[i]["p_acc2"] for i in idx])):
            recs[i]["p_acc2_holm"] = ph
    cols = ["section", "dataset", "classifier", "condition", "loss_model", "target", "rate", "A", "A_runs", "B",
            "B_runs", "d_acc2", "d_acc2_lo", "d_acc2_hi", "p_acc2", "p_acc2_holm", "d_bacc", "d_bacc_lo",
            "d_bacc_hi", "p_bacc", "d_mae", "d_mae_lo", "d_mae_hi", "p_mae", "pos_A", "pos_B", "pos_label"]
    with open(OUT_DIR / "stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)

    def pv(p):
        return f"<{1.0 / STATS_BOOT:.4f}" if p <= 1.0 / STATS_BOOT + 1e-12 else f"{p:.4f}"

    lines = ["# LDI-MSA paired statistics", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from results.csv, latent_mse.csv and preds/. "
             f"Delta = A - B. Acc-2 (has-0) and balanced accuracy (BAcc, mean of the two class recalls; a "
             f"constant predictor scores 50) in points, positive = A better; MAE, negative = A better. "
             f"Per-item correctness and absolute error are averaged over the runs of each side; paired "
             f"bootstrap over test items ({STATS_BOOT} resamples, 95% percentile CI, two-sided p; BAcc uses "
             f"the class weights of the full test set); Holm adjustment of the Acc-2 p-values within each "
             f"section. pos = share of non-negative predictions (A / B / "
             f"labels). B = strongest baseline of the condition (highest mean Acc-2), or the first posterior "
             f"sample when A is its K-sample average.", ""]
    for sec, title in (("whole", "Whole-modality missing"), ("partial", "Partial frame loss"),
                       ("onestep", "One-step read-out (S6): B = MLP (one missing stream) or kNN (two), the "
                                   "full-chain average, or the one-step estimate when A is the chain from the "
                                   "same start level")):
        lines += [f"## {title}", "",
                  "| dataset | clf | condition | rate | A | B | dAcc-2 [95% CI] | p | p Holm | dBAcc [95% CI] | p | "
                  "dMAE [95% CI] | p | pos A / B / labels |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in recs if r["section"] == sec):
            lines.append(
                f"| {r['dataset']} | {r['classifier']} | {r['condition']} | {r['rate']} | {r['A']} x{r['A_runs']} | "
                f"{r['B']} x{r['B_runs']} | {r['d_acc2']:+.2f} [{r['d_acc2_lo']:+.2f}, {r['d_acc2_hi']:+.2f}] | "
                f"{pv(r['p_acc2'])} | {pv(r['p_acc2_holm'])} | {r['d_bacc']:+.2f} [{r['d_bacc_lo']:+.2f}, "
                f"{r['d_bacc_hi']:+.2f}] | {pv(r['p_bacc'])} | {r['d_mae']:+.4f} [{r['d_mae_lo']:+.4f}, "
                f"{r['d_mae_hi']:+.4f}] | {pv(r['p_mae'])} | {r['pos_A']:.1f} / {r['pos_B']:.1f} / "
                f"{r['pos_label']:.1f} |")
        lines.append("")

    # ---- majority drift: Acc-2 vs balanced accuracy and positive rate, per method
    drift_specs = []
    for ds in DATASETS:
        for clf in ("mvcf", "clf2"):
            for wc in ("miss_t", "miss_a", "miss_v"):
                drift_specs.append((ds, clf, wc, "", "", "", [
                    ("S0_masks", x, "", "") for x in ("zero", "mean", "knn", "mlp")] + [
                    ("S0_masks", "imputer", "50", "-1")] + [
                    ("S4_posterior", x, st, "-1") for x in ("imputer_k1", f"imputer_avg{K}_pred",
                                                            f"imputer_avg{K}_lat")] + [
                    ("S6_onestep", f"chain_t{S6_CHAIN_T}_{x}", st, str(S6_CHAIN_T)) for x in
                    ("k1", f"avg{K}_pred")] + [
                    ("S6_onestep", f"onestep_t{S6_TSTARS[0]}_{x}", "1", str(S6_TSTARS[0])) for x in
                    ("k1", f"avg{K}_pred", f"avg{K}_lat")]))
            drift_specs.append((ds, clf, "text_iid", "iid", "text", "0.9", [
                ("S2_partial", x, "", "") for x in ("zero", "mean", "interp", "obs_mean", "knn", "mlp")] + [
                ("S2_partial", x, "50", "-1") for x in ("imputer", "imputer_tau0")] + [
                ("S4_posterior", x, st, "-1") for x in ("imputer_tau0_k1", f"imputer_tau0_avg{K}_pred",
                                                        f"imputer_tau0_avg{K}_lat")]))
    lines += ["## Majority drift (Acc-2 against balanced accuracy)", "",
              "Mean over runs. A method that only moves its predictions towards the majority class gains "
              "Acc-2 but not BAcc.", "",
              "| dataset | clf | condition | rate | method | Acc-2 | BAcc | pos pred % | pos labels % |",
              "|---|---|---|---|---|---|---|---|---|"]
    for ds, clf, cond, loss, target, rate, meths in drift_specs:
        Y = labels(ds)
        if Y is None:
            continue
        yb = Y >= 0
        wts = bacc_weights(yb)
        for stage_, mth, steps_, ts_ in meths:
            k = (ds, clf, stage_, mth, cond, loss, target, rate, steps_, ts_)
            P = load_runs(groups[k]) if k in groups else None
            if P is None or P.shape[1] != Y.shape[0]:
                continue
            c = ((P >= 0) == yb).astype(np.float64)
            lines.append(f"| {ds} | {clf} | {cond} | {rate} | {stage_}/{mth} x{P.shape[0]} | "
                         f"{c.mean() * 100:.2f} | {(wts * c).mean() * 100:.2f} | "
                         f"{float((P >= 0).mean()) * 100:.1f} | {float(yb.mean()) * 100:.1f} |")
    lines.append("")

    # ---- latent error of the lost slot (latent_mse.csv), posterior decomposition
    mpath = OUT_DIR / "latent_mse.csv"
    if mpath.exists():
        with open(mpath, newline="") as f:
            mrows = list(csv.DictReader(f))
        agg = defaultdict(list)          # (ds, cond, loss, target, rate, stream, method, steps) -> [(sse, sst, n)]
        for r in mrows:
            try:
                agg[(r["dataset"], r["condition"], r["loss_model"], r["target"], r["rate"], r["modality"],
                     r["method"], r["steps"])].append((float(r["sse"]), float(r["sst"]), int(float(r["entries"]))))
            except (TypeError, ValueError):
                pass

        def r2(key):
            v = agg.get(key)
            if not v:
                return None
            vals = [1.0 - a / b for a, b, n in v if b > 0]
            return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0) if vals else None

        def mse_mean(key):
            v = agg.get(key)
            return statistics.mean([a / b for a, b, n in v if b > 0]) if v else None   # SSE / SST = 1 - R2

        def cell(x):
            return "" if x is None else (f"{x[0]:+.3f}" + (f"±{x[1]:.3f}" if x[1] > 0 else ""))

        lines += ["## Latent reconstruction of the lost slot (R2 against the training mean latent)", "",
                  "R2 = 1 - SSE / SST on the lost valid frames; mean-fill is about 0 by construction. "
                  f"Diffusion at {S4_STEPS} steps: 1 = first sample, single = single-sample error averaged over "
                  f"the {K} samples, avg = the {K}-sample mean latent. With E|s - z|^2 = E|mu - z|^2 + V and the "
                  f"K-average keeping V / K, the posterior-mean error is mu = single - V and V = (single - avg) "
                  f"* K / (K - 1), both in units of SST; calib = V / mu is 1 for a calibrated sampler.", "",
                  "| dataset | condition | rate | stream | zero | mean | kNN | MLP | interp | obs_mean | diff 1 | "
                  "diff single | diff avg | implied R2 of mu | V / SST | calib |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        seen = sorted({(k[0], k[1], k[2], k[3], k[4], k[5]) for k in agg})
        for ds, cond, loss, target, rate, stream in seen:
            base = "imputer_tau0" if loss else "imputer"

            def kk(mth, steps_=""):
                return (ds, cond, loss, target, rate, stream, mth, steps_)
            single = mse_mean(kk(f"{base}_k{K}_single", st))
            avg = mse_mean(kk(f"{base}_avg{K}_lat", st))
            implied, vfrac, calib = None, None, None
            if single is not None and avg is not None and K > 1:
                vfrac = (single - avg) * K / (K - 1)
                mu = single - vfrac
                implied, calib = 1.0 - mu, (vfrac / mu if mu > 1e-12 else None)
            lines.append(
                f"| {ds} | {cond} | {rate} | {stream} | {cell(r2(kk('zero')))} | {cell(r2(kk('mean')))} | "
                f"{cell(r2(kk('knn')))} | {cell(r2(kk('mlp')))} | {cell(r2(kk('interp')))} | "
                f"{cell(r2(kk('obs_mean')))} | {cell(r2(kk(base + '_k1', st)))} | "
                f"{cell(r2(kk(f'{base}_k{K}_single', st)))} | {cell(r2(kk(f'{base}_avg{K}_lat', st)))} | "
                f"{'' if implied is None else f'{implied:+.3f}'} | {'' if vfrac is None else f'{vfrac:.3f}'} | "
                f"{'' if calib is None else f'{calib:.2f}'} |")
        lines.append("")

        # ---- S6: one-step read-out against the sampling chain, same decomposition
        def trio(ds, cond, stream, prefix, steps_):
            s_ = mse_mean((ds, cond, "", "", "", stream, f"{prefix}_k{K}_single", steps_))
            a_ = mse_mean((ds, cond, "", "", "", stream, f"{prefix}_avg{K}_lat", steps_))
            if s_ is None or a_ is None or K < 2:
                return ""
            v_ = (s_ - a_) * K / (K - 1)
            return f"{1 - s_:+.3f} / {1 - a_:+.3f} / {1 - (s_ - v_):+.3f}"

        def one(ds, cond, stream, mth, steps_=""):
            v = mse_mean((ds, cond, "", "", "", stream, mth, steps_))
            return "" if v is None else f"{1 - v:+.3f}"

        tA, cA = S6_TSTARS[0], S6_CHAIN_T
        lines += ["## One-step read-out against the sampling chain (latent R2 of the lost slot)", "",
                  f"Each triple is single sample / {K}-sample average / implied mean of the estimator "
                  f"(same decomposition as above). Full chain: production sampler from T - 1, {S4_STEPS} steps. "
                  f"Chain from t = {cA}: production sampler started at {cA}, {S4_STEPS} steps; its first step is "
                  f"the one-step read-out at t = {cA} with the same noise. One-step: a single denoiser call "
                  f"with the input built as in training.", "",
                  f"| dataset | condition | stream | kNN | MLP | full chain | chain from t = {cA} | "
                  f"one-step t = {tA} | " + " | ".join(f"one-step avg t = {t}" for t in S6_TSTARS[1:]) + " |",
                  "|---|---|---|---|---|---|---|---|" + "---|" * len(S6_TSTARS[1:])]
        for ds, cond, stream in sorted({(k[0], k[1], k[5]) for k in agg if k[1] in S6_WHOLE and not k[2]}):
            lines.append(
                f"| {ds} | {cond} | {stream} | {one(ds, cond, stream, 'knn')} | {one(ds, cond, stream, 'mlp')} | "
                f"{trio(ds, cond, stream, 'imputer', st)} | {trio(ds, cond, stream, f'chain_t{cA}', st)} | "
                f"{trio(ds, cond, stream, f'onestep_t{tA}', '1')} | "
                + " | ".join(one(ds, cond, stream, f"onestep_t{t}_avg{K}_lat", "1") for t in S6_TSTARS[1:]) + " |")
        lines.append("")
    (OUT_DIR / "stats.md").write_text("\n".join(lines))
    log(f"stats written: {OUT_DIR / 'stats.md'} ({len(recs)} comparisons, {skipped} skipped for missing rows)")


def write_manifest(args, sched_summary):
    man = OrderedDict()
    man["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    man["script"] = Path(__file__).name
    man["args"] = vars(args)
    man["torch"] = torch.__version__
    man["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    man["drive"] = str(DRIVE)
    man["seeds"] = SEEDS
    man["training"] = sched_summary
    files = OrderedDict()
    for ds, cfg in DATASETS.items():
        for key in ("ae", "norm", "clean_init"):
            p = Path(cfg[key])
            files[f"{ds}:{key}"] = {"path": str(p), "md5": file_hash(p) if p.exists() else "MISSING"}
        for p in cfg["mvcf"]:
            files[f"{ds}:mvcf:{p}"] = {"path": p, "md5": file_hash(p) if Path(p).exists() else "MISSING"}
        for seed in SEEDS:
            best = run_paths(ds, seed)[0]
            files[f"{ds}:denoiser_seed{seed}"] = {"path": str(best), "complete": run_complete(ds, seed),
                                                 "md5": file_hash(best) if best.exists() else "MISSING"}
        p = OUT_DIR / f"clf2_{ds}.pt"
        files[f"{ds}:clf2"] = {"path": str(p), "md5": file_hash(p) if p.exists() else "MISSING"}
        log(f"hashing {cfg['pkl']} (SHA-256, may take a minute) ...")
        sha = file_hash(cfg["pkl"], "sha256") if Path(cfg["pkl"]).exists() else "MISSING"
        files[f"{ds}:features_pkl"] = {"path": cfg["pkl"], "sha256": sha,
                                       "mmsa_published_sha256": cfg["mmsa_sha256"],
                                       "matches_mmsa_release": sha == cfg["mmsa_sha256"]}
        log(f"  [{ds}] feature file SHA-256 {'MATCHES' if sha == cfg['mmsa_sha256'] else 'does NOT match'} "
            f"the MMSA release")
    man["files"] = files
    (OUT_DIR / "manifest.json").write_text(json.dumps(man, indent=2))
    log(f"manifest written: {OUT_DIR / 'manifest.json'}")


# ============================================================================ main
def other_runs_active():
    try:
        out = subprocess.run(["pgrep", "-af", r"python.*(run_experiments|ldi\.train_diffusion_robust)"],
                             capture_output=True, text=True).stdout
    except Exception:  # noqa: BLE001
        return []
    me = {os.getpid(), os.getppid()}
    found = []
    for line in out.splitlines():
        parts = line.split(None, 1)
        if not parts or not parts[0].isdigit() or int(parts[0]) in me:
            continue
        found.append(line)
    return found


def main():
    global LOG_FH, PRJ, MLOG
    ap = argparse.ArgumentParser(description="LDI-MSA experiments (single unattended run)")
    ap.add_argument("--datasets", default="mosei,mosi", help="comma list, default mosei,mosi")
    ap.add_argument("--skip-train", action="store_true", help="do not retrain seeds 43/44")
    ap.add_argument("--preflight-only", action="store_true", help="run PREFLIGHT and stop")
    ap.add_argument("--force", action="store_true", help="start even if another run seems active")
    args = ap.parse_args()

    for d in (OUT_DIR, OUT_DIR / "logs", PREDS_DIR, MLP_DIR):
        d.mkdir(parents=True, exist_ok=True)
    LOG_FH = open(OUT_DIR / "run.log", "a", buffering=1)
    t_all = time.time()
    log("=" * 100)
    log(f"LDI-MSA runs | data drive {DRIVE} | torch {torch.__version__} | device {DEVICE}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    active = other_runs_active()
    if active and not args.force:
        log("PREFLIGHT NOT STARTED: another run or training process is active; stop it first "
            "(or pass --force):\n  " + "\n  ".join(active))
        return
    log(f"RAM total {ram_info_gb('MemTotal'):.1f} GiB, free {ram_info_gb('MemAvailable'):.1f} GiB | "
        f"CPUs {os.cpu_count()} | {gpu_report()}")
    if torch.cuda.is_available() and gpu_free_gb() < 12:
        log("NOTE: less than 12 GiB of GPU memory is free; another program is using the GPU")
    torch.set_num_threads(max(2, (os.cpu_count() or 8) // 2))
    set_all_seeds(0)

    PRJ = stage("IMPORT_PROJECT", import_project)
    if PRJ is None:
        log("cannot import the ldi package; nothing else can run. Stopping.")
        return
    R = PRJ
    results = Results(OUT_DIR / "results.csv")
    MLOG = CsvLog(OUT_DIR / "latent_mse.csv", MSE_FIELDS, MSE_KEYS)

    ok = stage("PREFLIGHT", preflight, R)
    if args.preflight_only:
        log("--preflight-only given; stopping.")
        return
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip() in DATASETS]

    mosei_gate, main_idle = threading.Event(), threading.Event()
    if "mosei" not in datasets:
        mosei_gate.set()
    sched = None
    if not args.skip_train:
        jobs = build_train_jobs()
        log(f"S1 trainings to run in the background: {[(j['ds'], j['seed']) for j in jobs] or 'none'}")
        if jobs:
            sched = TrainScheduler(jobs, mosei_gate, main_idle)
            sched.start()
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(EVAL_GPU_FRACTION_WHILE_TRAINING)
                log(f"evaluation capped at {EVAL_GPU_FRACTION_WHILE_TRAINING:.0%} of the GPU while trainings run")

    if ok:
        for ds in datasets:
            gate = mosei_gate.set if ds == "mosei" else None
            prepared = stage(f"{ds}:PREPARE", prepare_dataset, R, ds, results, gate)
            if ds == "mosei":
                mosei_gate.set()
            if prepared:
                stage(f"{ds}:EVAL_PASS1", evaluate_dataset, R, ds, results, 1)
                stage("SUMMARY", write_summary)
    else:
        log("evaluation skipped because a core PREFLIGHT check failed (see above)")
    mosei_gate.set()

    if sched is not None:
        main_idle.set()
        log("waiting for the background trainings to finish ...")
        while not sched.finished.wait(timeout=600):
            log(f"  [train] still running: {[(j['ds'], j['seed']) for j in sched.running]} | {gpu_report()}")
        log(f"background trainings done: {sched.summary}")
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.95)

    if ok:
        if sched is not None:
            for ds in datasets:
                stage(f"{ds}:EVAL_PASS2", evaluate_dataset, R, ds, results, 2)
        for ds in datasets:
            stage(f"{ds}:LATENCY", measure_latency, R, ds, results)
    stage("SUMMARY", write_summary)
    stage("STATS", write_stats)
    stage("MANIFEST", write_manifest, args, sched.summary if sched is not None else [])
    log(f"ALL DONE in {(time.time() - t_all) / 3600:.2f} h. Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
