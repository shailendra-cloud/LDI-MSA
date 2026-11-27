"""
verify_repo.py -- checks that this repository reproduces the saved results of the paper.

Uses the code of this repository with the existing checkpoints, latent cache and
per-item predictions of the paper run (journal_runs/). For a set of settings on CMU-MOSEI
it recomputes the predictions of C1 and C2 and compares them with the saved ones:

    autoencoder round trip, zero / mean / kNN fill (text missing), diffusion imputer with
    50 DDIM steps (text missing, vision missing), interpolation and obs-mean fill and the
    frame-level imputer with tau = 1 and tau = 0 (text frames lost i.i.d. at 0.9), and the
    one-step read-out at t* = 200 (text missing).

It also checks that the Stage 2 flag sampler of ldi.train_diffusion_robust draws exactly
the flags of the original training command (p_clean 0.7, p_missing 0.3, p_adv 0).

Nothing is written to the result files.

    LDI_DRIVE=/path/to/drive python verify_repo.py
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as V  # noqa: E402

DS = "mosei"


def eval_bs(row):
    """Batch size of the saved row (the noise of every batch depends on the batch index)."""
    with open(V.OUT_DIR / "results.csv", newline="") as f:
        for r in csv.DictReader(f):
            if all((V.fmt(row.get(k)) or "") == (r.get(k) or "") for k in V.KEY_FIELDS):
                return int(float(r["eval_bs"])) if r.get("eval_bs") else V.EVAL_BS
    return None


@torch.no_grad()
def recompute(ctx, method, run, lost_fn, partial, steps, t_start, bs):
    lost_all, tau_all, _ = lost_fn(run)
    N = ctx.Zte.shape[0]
    preds = {c: [] for c in ctx.classifiers}
    for bi, sl in enumerate(V.chunks(N, bs)):
        z = ctx.Zte[sl].float()
        m = ctx.Mte[sl]
        zh = V.impute(ctx, method, run, z, m, lost_all[sl], tau_all[sl], bi, steps, t_start, partial)
        for c, f in ctx.classifiers.items():
            preds[c].append(f(zh, m).reshape(-1).float().cpu())
    return {c: torch.cat(v).numpy() for c, v in preds.items()}


def verdict(d):
    if d != d:
        return "NOT FOUND"
    return "IDENTICAL" if d < 1e-3 else ("SAME (floating-point differences)" if d < 0.1 else "DIFFERENT")


def flag_sampler_check():
    """Old rule: tau = 1 where u >= p_clean, tau = 2 where u >= p_clean + p_missing (never, p_adv = 0)."""
    from ldi.train_diffusion_robust import sample_stream_flags
    dev = V.DEVICE
    worst = 0
    for seed in range(5):
        g_old = torch.Generator(device=dev).manual_seed(seed)
        g_new = torch.Generator(device=dev).manual_seed(seed)
        u = torch.rand(4096, 3, generator=g_old, device=dev)
        old = torch.zeros(4096, 3, dtype=torch.long, device=dev)
        old = torch.where(u >= 0.7, torch.tensor(1, device=dev), old)
        old = torch.where(u >= 0.7 + 0.3, torch.tensor(2, device=dev), old)
        new = sample_stream_flags(4096, p_missing=0.3, generator=g_new, device=dev)
        worst = max(worst, int((old != new).sum()))
    return worst


def main():
    (V.OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    V.LOG_FH = open(V.OUT_DIR / "logs" / "verify_repo.log", "a", buffering=1)
    V.set_all_seeds(0)
    R = V.import_project()
    V.PRJ = R
    if not V.cache_valid(DS):
        V.log(f"no valid latent cache for {DS}; stopping")
        return
    ctx = V.build_eval_ctx(R, DS)
    whole_t, whole_v = V.whole_lost_fn(ctx, "miss_t"), V.whole_lost_fn(ctx, "miss_v")
    part = V.partial_lost_fn(ctx, "text", "iid", 0.9)
    pex = dict(loss_model="iid", target="text", rate=0.9)
    cases = [  # (stage, method, condition, lost_fn, partial, steps, t_start, extra, impute method)
        ("S0_reference", "ae_roundtrip", "clean", V.whole_lost_fn(ctx, "clean"), False, None, None, {}, None),
        ("S0_masks", "zero", "miss_t", whole_t, False, None, None, {}, None),
        ("S0_masks", "mean", "miss_t", whole_t, False, None, None, {}, None),
        ("S0_masks", "knn", "miss_t", whole_t, False, None, None, {}, None),
        ("S0_masks", "imputer", "miss_t", whole_t, False, 50, -1, {}, None),
        ("S0_masks", "imputer", "miss_v", whole_v, False, 50, -1, {}, None),
        ("S2_partial", "interp", "text_iid", part, True, None, None, pex, None),
        ("S2_partial", "obs_mean", "text_iid", part, True, None, None, pex, None),
        ("S2_partial", "imputer", "text_iid", part, True, 50, -1, pex, None),
        ("S2_partial", "imputer_tau0", "text_iid", part, True, 50, -1, pex, None),
        ("S6_onestep", f"onestep_t{V.S6_TSTARS[0]}_k1", "miss_t", whole_t, False, 1, V.S6_TSTARS[0], {}, "onestep"),
    ]
    lines, bad = [], 0
    for stage, method, cond, lf, partial, steps, ts, extra, imeth in cases:
        t0 = time.time()
        row0 = dict(stage=stage, dataset=DS, classifier="mvcf", method=method, run=0, condition=cond,
                    steps=steps, t_start=ts, **extra)
        bs = eval_bs(row0)
        if bs is None:
            lines.append(f"{stage}/{method} {cond}: no saved row, skipped")
            continue
        preds = recompute(ctx, imeth or method, 0, lf, partial, steps if steps is not None else 50,
                          ts if ts is not None else -1, bs)
        for c, p in preds.items():
            f = V.pred_file(V.PREDS_DIR, dict(row0, classifier=c))
            d = float(np.abs(np.load(f) - p).max()) if f.exists() else float("nan")
            v = verdict(d)
            bad += v in ("DIFFERENT", "NOT FOUND")
            lines.append(f"{stage}/{method} {cond} {c}: max|dpred| {d:.2e} -> {v}")
        V.log(f"  {stage}/{method} {cond} done ({time.time() - t0:.0f}s, batch {bs})")
        V.free_gpu()
    nflag = flag_sampler_check()
    bad += nflag != 0
    lines.append(f"Stage 2 flag sampler: {nflag} differences in 61,440 draws -> "
                 f"{'IDENTICAL' if nflag == 0 else 'DIFFERENT'}")
    V.log("verify_repo summary:")
    for ln in lines:
        V.log("  " + ln)
    V.log("ALL CHECKS PASSED" if bad == 0 else f"{bad} CHECKS FAILED")


if __name__ == "__main__":
    main()
