"""
frameloss_r2.py -- latent R2 of the 50-step diffusion samples under frame loss (Table IV).

Setting of Table IV: CMU-MOSEI, text frames lost i.i.d. at rate 0.9. For the two
single-sample rows (tau = 1: method "imputer", tau = 0: method "imputer_tau0") the script
redraws the same 50-step samples as the S2_partial stage of run_experiments.py (same
denoisers, loss masks, generator seeds and batch size) and adds the latent error of the
lost text frames to latent_mse.csv (rows with steps = 50).

Check: the C1 predictions from these samples are compared with the saved S2_partial
predictions (preds/*.npy). "IDENTICAL" or "SAME SAMPLES" confirms that the R2 belongs to
the Acc-2 and BAcc values of Table IV.

    LDI_DRIVE=/path/to/drive python frameloss_r2.py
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
TARGET, MODEL, RATE = "text", "iid", 0.9
COND = f"{TARGET}_{MODEL}"
STEPS, T_START = 50, -1
METHODS = (("imputer", "tau=1"), ("imputer_tau0", "tau=0"))


def s2_row(method, run):
    return dict(stage="S2_partial", dataset=DS, classifier="mvcf", method=method, run=run, condition=COND,
                steps=STEPS, t_start=T_START, denoiser_seed=V.SEEDS[run], loss_model=MODEL, target=TARGET,
                rate=RATE)


def s2_batch_size(method, run):
    """eval_bs of the S2_partial row, so that batch index -> generator seed matches."""
    with open(V.OUT_DIR / "results.csv", newline="") as f:
        for r in csv.DictReader(f):
            if (r["stage"], r["dataset"], r["classifier"], r["method"], r["run"], r["condition"],
                    r["steps"], r["loss_model"], r["target"]) == ("S2_partial", DS, "mvcf", method, str(run),
                                                                   COND, str(STEPS), MODEL, TARGET) \
                    and abs(float(r["rate"]) - RATE) < 1e-9:
                return int(float(r["eval_bs"])) if r.get("eval_bs") else V.EVAL_BS
    return None


@torch.no_grad()
def main():
    out = V.OUT_DIR
    (out / "logs").mkdir(parents=True, exist_ok=True)
    V.LOG_FH = open(out / "logs" / "frameloss_r2.log", "a", buffering=1)
    active = V.other_runs_active()
    if active:
        V.log("another run or training is active; stop it first:\n  " + "\n  ".join(active))
        return
    V.set_all_seeds(0)
    R = V.import_project()
    V.PRJ = R
    if not V.cache_valid(DS):
        V.log(f"no valid latent cache for {DS}; stopping")
        return
    mlog = V.CsvLog(out / "latent_mse.csv", V.MSE_FIELDS, V.MSE_KEYS)
    ctx = V.build_eval_ctx(R, DS)
    lost_fn = V.partial_lost_fn(ctx, TARGET, MODEL, RATE)
    N = ctx.Zte.shape[0]
    clf = ctx.classifiers["mvcf"]
    extra = dict(loss_model=MODEL, target=TARGET, rate=RATE)
    summary = {}
    for method, label in METHODS:
        for run in sorted(ctx.den.keys()):
            keybase = dict(stage="S5_latent_mse", dataset=DS, method=method, run=run, condition=COND,
                           steps=STEPS, **extra)
            bs = s2_batch_size(method, run)
            if bs is None:
                V.log(f"  {method} run{run}: no S2_partial row in results.csv; skipped")
                continue
            lost_all, tau_all, _ = lost_fn(run)
            acc, preds = {}, []
            t0 = time.time()
            for bi, sl in enumerate(V.chunks(N, bs)):
                z = ctx.Zte[sl].float()
                m = ctx.Mte[sl]
                zh = V.impute(ctx, method, run, z, m, lost_all[sl], tau_all[sl], bi, STEPS, T_START, True)
                V.add_sse(acc, V.slot_sse(zh, z, lost_all[sl], m, ctx.mean_lat))
                preds.append(clf(zh, m).reshape(-1).float().cpu())
                del zh
            pv = torch.cat(preds).numpy()
            f = V.pred_file(ctx.preds_dir, s2_row(method, run))
            if f.exists():
                d = float(np.abs(np.load(f) - pv).max())
                same = ("IDENTICAL" if d < 1e-3 else
                        "SAME SAMPLES (floating-point differences)" if d < 0.1 else "DIFFERENT SAMPLES")
            else:
                d, same = float("nan"), "saved S2 predictions not found"
            k = ctx.R.midx["text"]
            sse, sst, n = acc[k]
            r2 = 1.0 - sse / sst
            if not mlog.has(dict(keybase, modality="text")):
                for r in V.mse_rows(ctx, keybase, acc):
                    mlog.add(r)
            summary.setdefault(label, []).append(r2)
            V.log(f"  {label} ({method}) run{run}: latent R2 text {r2:+.4f} | C1 preds vs S2: "
                  f"max|dpred| {d:.2e} -> {same}  ({time.time() - t0:.0f}s, batch {bs})")
            V.free_gpu()
    V.log("Table IV, latent R2 of the lost text frames, 1 sample, 50 steps (mean over three denoisers):")
    for label, vals in summary.items():
        V.log(f"  {label}: {np.mean(vals):+.4f}  (runs: {', '.join(f'{v:+.4f}' for v in vals)})")


if __name__ == "__main__":
    main()
