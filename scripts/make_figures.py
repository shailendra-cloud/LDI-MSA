#!/usr/bin/env python3
"""
make_figures.py -- figures, generated LaTeX and number checks of the LDI-MSA paper.

Reads the outputs of run_experiments.py; nothing is trained or sampled and no GPU is used.
It takes about one minute.

Inputs  (default: $LDI_DRIVE/ldi_workspace/journal_runs, or the folder given by --runs)
  results.csv, latent_mse.csv, stats.csv, preds/*.npy, cache_mosei.pt, cache_mosi.pt

Outputs (default: ./paper_generated next to this script, or the folder given by --paper)
  figures/fig_frameloss_mosei.pdf   Fig. 2 (BAcc against the frame-loss rate, CMU-MOSEI)
  generated/tab_onestep_mosei.tex   Table III (one-step read-out against the sampling chain)
  generated/numbers.tex             macros used in the text (\\gen{...} in main.tex)
  generated/report.md               every number behind the outputs, the check of every number
                                    typed into the paper, and the check of every claim (PASS / FAIL)
  generated/*.csv                   table view of each figure

Usage
  python make_figures.py --runs /path/to/journal_runs --paper /path/to/output

matplotlib is needed for the figure (pip install matplotlib); the tables, macros and checks
are written without it.
"""

import argparse
import csv
import math
import re
import statistics
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------- shared with run_experiments.py
# Same names as save_preds / pred_file in run_experiments.py, so that the prediction files
# are found. Do not change.
KEY_FIELDS = ["stage", "dataset", "classifier", "method", "run", "condition",
              "loss_model", "target", "rate", "steps", "t_start"]
GKEY = ("dataset", "classifier", "stage", "method", "condition", "loss_model", "target", "rate",
        "steps", "t_start")
DATASETS = ("mosei", "mosi")
CLFS = ("mvcf", "clf2")                         # C1 and C2 in the paper
CLF_TAG = {"mvcf": "One", "clf2": "Two"}
DS_TAG = {"mosei": "Mosei", "mosi": "Mosi"}
DS_NAME = {"mosei": "CMU-MOSEI", "mosi": "CMU-MOSI"}
K = 8                                           # S4_K
S4_STEPS = "10"
RATES = OrderedDict([("iid", [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]), ("ge", [0.1, 0.2, 0.3, 0.5, 0.7])])
S6_TSTARS = (200, 400, 600, 800)
S6_CHAIN_T = 200
BOOT = 5000
CHUNK = 250
BOOT_SEED = 20261122


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def fix_name(s):
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", s)


def pred_file(preds_dir, row):
    return Path(preds_dir) / (fix_name("__".join(fmt(row.get(k)) or "-" for k in KEY_FIELDS)) + ".npy")


def fmt_rate(rate):
    if rate is None or rate == "":
        return ""
    return fmt(float(rate))


def detect_runs():
    import os
    d = os.environ.get("LDI_DRIVE")
    if d:
        p = Path(d).expanduser() / "ldi_workspace" / "journal_runs"
        if (p / "results.csv").exists():
            return p
    return None


# ---------------------------------------------------------------------------- data access
class Runs:
    """results.csv rows grouped by setting (run -> row), latent_mse.csv, stats.csv, labels."""

    def __init__(self, root):
        self.root = Path(root)
        self.preds_dir = self.root / "preds"
        self.groups = defaultdict(dict)
        with open(self.root / "results.csv", newline="") as f:
            for r in csv.DictReader(f):
                self.groups[tuple((r.get(k) or "") for k in GKEY)][r.get("run") or ""] = r
        self.mse = defaultdict(dict)
        mp = self.root / "latent_mse.csv"
        if mp.exists():
            with open(mp, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        sse, sst = float(r["sse"]), float(r["sst"])
                    except (TypeError, ValueError, KeyError):
                        continue
                    key = (r["dataset"], r["condition"], r["loss_model"], r["target"], r["rate"],
                           r["modality"], r["method"], r["steps"])
                    self.mse[key][r["run"]] = (sse, sst)
        self.stats = []
        sp = self.root / "stats.csv"
        if sp.exists():
            with open(sp, newline="") as f:
                self.stats = list(csv.DictReader(f))
        self._labels = {}
        self._pcache = {}

    # -- labels of the test split, as used by run_experiments.py (cache["Yte"])
    def labels(self, ds):
        if ds not in self._labels:
            p = self.root / f"cache_{ds}.pt"
            try:
                import torch
                try:
                    cache = torch.load(str(p), map_location="cpu", weights_only=False)
                except TypeError:                       # older torch without weights_only
                    cache = torch.load(str(p), map_location="cpu")
                y = cache["Yte"]
                y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
                self._labels[ds] = np.asarray(y, dtype=np.float64).reshape(-1)
                del cache
            except Exception as e:  # noqa: BLE001
                print(f"  test labels for {ds} not readable from {p}: {e}")
                self._labels[ds] = None
        return self._labels[ds]

    def group(self, ds, clf, stage, method, cond, loss="", target="", rate="", steps="", t_start=""):
        return self.groups.get((ds, clf, stage, method, cond, loss, target, fmt_rate(rate), str(steps),
                                str(t_start)))

    def preds(self, ds, clf, stage, method, cond, runs=None, **kw):
        g = self.group(ds, clf, stage, method, cond, **kw)
        if not g:
            return None
        keys = sorted(g, key=lambda s: int(s) if s.lstrip("-").isdigit() else 0)
        if runs is not None:
            keys = [str(r) for r in runs]
            if not all(k in g for k in keys):
                return None
        out = []
        for run in keys:
            f = pred_file(self.preds_dir, g[run])
            if f not in self._pcache:
                if not f.exists():
                    return None
                p = np.load(f).astype(np.float64).reshape(-1)
                self._pcache[f] = np.where(np.isfinite(p), p, 0.0)
            out.append(self._pcache[f])
        return np.stack(out) if out else None

    def score(self, ds, clf, stage, method, cond, runs=None, **kw):
        P = self.preds(ds, clf, stage, method, cond, runs=runs, **kw)
        y = self.labels(ds)
        if P is None or y is None or P.shape[1] != y.shape[0]:
            return None
        return scores(P, y)

    def row_mean(self, field, ds, clf, stage, method, cond, **kw):
        g = self.group(ds, clf, stage, method, cond, **kw)
        if not g:
            return None
        vals = []
        for r in g.values():
            try:
                v = float(r[field])
            except (TypeError, ValueError, KeyError):
                continue
            if math.isfinite(v):
                vals.append(v)
        return statistics.mean(vals) if vals else None

    def mse_ratio(self, ds, cond, stream, method, steps="", loss="", target="", rate="", runs=None):
        """Mean over runs of SSE / SST on the lost entries (= 1 - R2)."""
        g = self.mse.get((ds, cond, loss, target, fmt_rate(rate), stream, method, str(steps)))
        if not g:
            return None
        want = None if runs is None else {str(r) for r in runs}
        if want is not None and not want.issubset(g.keys()):
            return None
        vals = [a / b for run, (a, b) in g.items() if b > 0 and (want is None or run in want)]
        return statistics.mean(vals) if vals else None

    def r2(self, *a, **kw):
        v = self.mse_ratio(*a, **kw)
        return None if v is None else 1.0 - v

    def stat(self, section, ds, clf, cond, rate, a_prefix, b_prefix):
        for r in self.stats:
            if (r.get("section"), r.get("dataset"), r.get("classifier"), r.get("condition"),
                    r.get("rate") or "") == (section, ds, clf, cond, rate) \
                    and r.get("A", "").startswith(a_prefix) and r.get("B", "").startswith(b_prefix):
                return r
        return None


# ---------------------------------------------------------------------------- statistics
def bacc_weights(y):
    """Per-item weights with mean(w * correct) = balanced accuracy (class sizes of the test set)."""
    yb = y >= 0
    npos, nneg = max(int(yb.sum()), 1), max(int((~yb).sum()), 1)
    return np.where(yb, y.shape[0] / (2.0 * npos), y.shape[0] / (2.0 * nneg))


def scores(P, y):
    """Acc-2 (has-0), balanced accuracy and positive-prediction rate in %, mean over runs."""
    yb = y >= 0
    c = ((P >= 0) == yb).astype(np.float64)
    w = bacc_weights(y)
    return dict(acc=float(c.mean() * 100.0), bacc=float((w * c).mean() * 100.0),
                pos=float((P >= 0).mean() * 100.0), runs=int(P.shape[0]))


def decompose(single, avg, k=K):
    """single, avg: mean SSE / SST of one sample and of the k-sample mean latent."""
    if single is None or avg is None:
        return None
    v = (single - avg) * k / (k - 1)
    mu = single - v
    return dict(single=1.0 - single, avg=1.0 - avg, mu=1.0 - mu, V=v,
                calib=(v / mu) if mu > 1e-12 else float("nan"))


class Boot:
    def __init__(self, n_boot):
        self.n_boot, self.ii = int(n_boot), {}

    def idx(self, ds, n):
        if ds not in self.ii:
            rng = np.random.default_rng(BOOT_SEED + DATASETS.index(ds))
            self.ii[ds] = rng.integers(0, n, size=(self.n_boot, n), dtype=np.int32)
        return self.ii[ds]


def boot(d, ii):
    """Percentile bootstrap of mean(d) over test items (as _boot in run_experiments.py)."""
    bs = np.concatenate([d[ii[s:s + CHUNK]].mean(1) for s in range(0, ii.shape[0], CHUNK)])
    lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    p = 2.0 * min(float((bs <= 0).mean()), float((bs >= 0).mean()))
    return dict(d=float(d.mean()), lo=lo, hi=hi, p=float(min(1.0, max(p, 1.0 / ii.shape[0]))))


def paired(PA, PB, y, ii):
    """A - B on seed-averaged per-item correctness (Acc-2, BAcc, points) and absolute error."""
    yb = y >= 0
    w = bacc_weights(y)
    cA = ((PA >= 0) == yb).astype(np.float64).mean(0)
    cB = ((PB >= 0) == yb).astype(np.float64).mean(0)
    return dict(acc=boot((cA - cB) * 100.0, ii), bacc=boot(w * (cA - cB) * 100.0, ii),
                mae=boot(np.abs(PA - y).mean(0) - np.abs(PB - y).mean(0), ii))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max, m = [1.0] * len(ps), 0.0, len(ps)
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * ps[i]))
        adj[i] = run_max
    return adj


# ---------------------------------------------------------------------------- report and macros
class Report:
    def __init__(self):
        self.lines = []
        self.checks = []                    # (section, item, status, detail)
        self.macros = OrderedDict()
        self.failures = []

    def h(self, title):
        self.lines += ["", f"## {title}", ""]

    def p(self, text=""):
        self.lines.append(text)

    def table(self, header, rows):
        self.lines.append("| " + " | ".join(header) + " |")
        self.lines.append("|" + "---|" * len(header))
        for r in rows:
            self.lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
        self.lines.append("")

    def check(self, section, item, ok, detail=""):
        status = "PASS" if ok is True else ("FAIL" if ok is False else "MISSING")
        self.checks.append((section, item, status, detail))

    def macro(self, name, value):
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"bad macro name {name!r}")
        self.macros[name] = value


def f2(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def tex_num(x, nd=2, sign=False):
    """Number for a LaTeX table cell in text mode: minus sign as $-$."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]                              # no "-0.00"
    return s.replace("-", "$-$")


def math_num(x, nd=2, sign=True):
    return r"\ensuremath{" + (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}") + "}"


def math_ci(lo, hi, nd=2):
    return r"\ensuremath{[" + f"{lo:.{nd}f},\\,{hi:.{nd}f}" + "]}"


def math_p(p, floor=None):
    if floor is not None and p <= floor + 1e-12:
        return r"\ensuremath{p\le " + f"{floor:.4f}".rstrip("0") + "}"
    if p < 0.001:
        return r"\ensuremath{p<0.001}"
    return r"\ensuremath{p=" + (f"{p:.3f}" if p < 0.1 else f"{p:.2f}") + "}"


# ---------------------------------------------------------------------------- figures (matplotlib)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# Highlight hues: the first three slots of the validated reference palette (all pairs pass the
# CVD and normal-vision floors on white). Context series are gray. Line style and marker give a
# second channel for print and colour-vision deficiency.
STYLE = OrderedDict([
    ("imputer",      dict(label=r"Diffusion, $\tau=1$", color="#2a78d6", ls="-",  marker="o", lw=1.4, fill=True,  z=6)),
    ("imputer_tau0", dict(label=r"Diffusion, $\tau=0$", color="#2a78d6", ls="--", marker="o", lw=1.4, fill=False, z=6)),
    ("interp",       dict(label="Interpolation",        color="#eb6834", ls="-",  marker="^", lw=1.4, fill=True,  z=5)),
    ("obs_mean",     dict(label="Obs-mean",             color="#1baf7a", ls="-",  marker="s", lw=1.4, fill=True,  z=5)),
    ("knn",          dict(label="kNN",                  color=INK2,      ls="-",  marker="v", lw=0.9, fill=True,  z=3)),
    ("mlp",          dict(label="MLP",                  color=INK2,      ls="--", marker="P", lw=0.9, fill=True,  z=3)),
    ("mean",         dict(label="Mean",                 color=MUTED,     ls="-",  marker="D", lw=0.9, fill=False, z=2)),
    ("zero",         dict(label="Zero",                 color=MUTED,     ls="--", marker="x", lw=0.9, fill=False, z=2)),
])
PANELS = [("mvcf", "text", "iid", "(a) C1, text frames, i.i.d."),
          ("mvcf", "text", "ge", "(b) C1, text frames, bursty"),
          ("clf2", "all", "iid", "(c) C2, all streams, i.i.d."),
          ("clf2", "all", "ge", "(d) C2, all streams, bursty")]


def setup_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"  matplotlib not available ({e}); figures are skipped. pip install matplotlib")
        return None
    params = {
        "pdf.fonttype": 42, "ps.fonttype": 42,           # TrueType, no Type 3 fonts (IEEE PDF check)
        "font.family": "serif",                          # Times-like, to match the IEEE text font
        "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "savefig.dpi": 300, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "round"}
    for k, v in params.items():                          # one by one: older matplotlib lacks some keys
        try:
            plt.rcParams[k] = v
        except (KeyError, ValueError):
            pass
    return plt


def line_kw(st):
    unfilled = st["marker"] in ("x", "+", ".")
    return dict(color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=4.0,
                mfc=(st["color"] if st["fill"] else "white") if not unfilled else st["color"],
                mec="white" if (st["fill"] and not unfilled) else st["color"],
                mew=0.6 if not unfilled else 0.9, zorder=st["z"])


def frameloss_data(R, ds):
    data, refs = OrderedDict(), {}
    for clf in CLFS:
        refs[clf] = R.score(ds, clf, "S0_reference", "ae_roundtrip", "clean")
    for pi, (clf, target, model, _) in enumerate(PANELS):
        cond = f"{target}_{model}"
        for m in STYLE:
            steps, ts = ("50", "-1") if m in ("imputer", "imputer_tau0") else ("", "")
            pts = []
            for rate in RATES[model]:
                s = R.score(ds, clf, "S2_partial", m, cond, loss=model, target=target, rate=rate,
                            steps=steps, t_start=ts)
                if s is not None:
                    pts.append((rate, s))
            if pts:
                data[(pi, m)] = pts
    return data, refs


def frameloss_figure(R, rep, plt, figs, gen, ds):
    data, refs = frameloss_data(R, ds)
    rep.h(f"Frame loss, {DS_NAME[ds]}: BAcc / Acc-2 / pos by rate (table view of the figure)")
    rows = []
    for (pi, m), pts in data.items():
        clf, target, model, title = PANELS[pi]
        for rate, s in pts:
            rows.append((title, m, rate, f2(s["acc"]), f2(s["bacc"]), f2(s["pos"], 1), s["runs"]))
    rep.table(["panel", "method", "rate", "Acc-2", "BAcc", "pos %", "runs"], rows)
    rep.p("Complete input (AE round trip): " + ", ".join(
        f"{c} Acc-2 {f2(refs[c]['acc'])} BAcc {f2(refs[c]['bacc'])}" for c in CLFS if refs.get(c)))
    with open(gen / f"fig_frameloss_{ds}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "classifier", "target", "loss_model", "method", "rate", "acc2", "bacc", "pos", "runs"])
        for (pi, m), pts in data.items():
            clf, target, model, _ = PANELS[pi]
            for rate, s in pts:
                w.writerow([pi, clf, target, model, m, rate, f"{s['acc']:.4f}", f"{s['bacc']:.4f}",
                            f"{s['pos']:.3f}", s["runs"]])
        for c in CLFS:
            if refs.get(c):
                w.writerow(["ref", c, "", "", "ae_roundtrip", "", f"{refs[c]['acc']:.4f}",
                            f"{refs[c]['bacc']:.4f}", f"{refs[c]['pos']:.3f}", 1])
    if not data:
        rep.check("figures", f"frame-loss figure {ds}", None, "no S2_partial rows with predictions")
        return
    if plt is None:
        return
    out = figs / f"fig_frameloss_{ds}.pdf"
    plot_frameloss(plt, data, refs, out)
    rep.p(f"Figure written: {out}")


def plot_frameloss(plt, data, refs, out):
    """Fig. 2: BAcc against the loss rate, four panels, one shared legend."""
    from matplotlib.lines import Line2D
    vals = [s["bacc"] for pts in data.values() for _, s in pts]
    vals += [refs[c]["bacc"] for c in CLFS if refs.get(c)]
    lo = 5.0 * math.floor((min(vals) - 1.0) / 5.0)
    hi = 5.0 * math.ceil((max(vals) + 1.0) / 5.0)
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=True)
    used = []
    for pi, ax in enumerate(axes):
        clf = PANELS[pi][0]
        for m, st in STYLE.items():
            pts = data.get((pi, m))
            if not pts:
                continue
            ax.plot([r for r, _ in pts], [s["bacc"] for _, s in pts], **line_kw(st))
            if m not in used:
                used.append(m)
        if refs.get(clf):
            ax.axhline(refs[clf]["bacc"], color=INK, lw=0.7, ls=":", zorder=1)
        ax.set_title(PANELS[pi][3], loc="left", pad=3)
        ax.set_xlim(0.05, 0.95)
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax.set_xlabel("Loss rate")
        ax.set_ylim(lo, hi)
        ax.tick_params(length=2.5)
    axes[0].set_ylabel("BAcc (%)")
    handles = [Line2D([], [], **line_kw(STYLE[m])) for m in used]
    labels = [STYLE[m]["label"] for m in used]
    handles.append(Line2D([], [], color=INK, lw=0.7, ls=":"))
    labels.append("Complete input")

    def add_legend(ncol):
        return fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False,
                          bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0, handletextpad=0.4)
    leg = add_legend(len(labels))           # one row when it fits, otherwise two rows
    top = 0.80
    try:
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        bb = leg.get_window_extent(rend).transformed(fig.transFigure.inverted())
        if bb.width > 0.98:
            leg.remove()
            leg = add_legend(5)
            fig.canvas.draw()
            bb = leg.get_window_extent(rend).transformed(fig.transFigure.inverted())
        top = min(0.95, max(0.60, bb.y0 - 0.015))
    except Exception:  # noqa: BLE001
        pass
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top), w_pad=0.6)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


# ---------------------------------------------------------------------------- S6: one-step table
def s6_rows():
    rows = [("kNN", "", ("S0_masks", "knn", "", ""), ("knn", "")),
            ("MLP", "", ("S0_masks", "mlp", "", ""), ("mlp", "")),
            ("Full chain", str(K), ("S4_posterior", f"imputer_avg{K}_pred", S4_STEPS, "-1"),
             (f"imputer_avg{K}_lat", S4_STEPS)),
            (rf"Chain, $t{{=}}{S6_CHAIN_T}$", str(K),
             ("S6_onestep", f"chain_t{S6_CHAIN_T}_avg{K}_pred", S4_STEPS, str(S6_CHAIN_T)),
             (f"chain_t{S6_CHAIN_T}_avg{K}_lat", S4_STEPS))]
    t0 = S6_TSTARS[0]
    rows.append((rf"One-step, $t^\star{{=}}{t0}$", "1", ("S6_onestep", f"onestep_t{t0}_k1", "1", str(t0)),
                 (f"onestep_t{t0}_k1", "1")))
    for ts in S6_TSTARS:
        rows.append((rf"One-step, $t^\star{{=}}{ts}$", str(K),
                     ("S6_onestep", f"onestep_t{ts}_avg{K}_pred", "1", str(ts)),
                     (f"onestep_t{ts}_avg{K}_lat", "1")))
    return rows


S6_GROUPS = [0, 2, 4]          # a \midrule before row 2 (diffusion chains) and row 4 (one-step rows)
S6_COLS = [("miss_t", "mvcf", "bacc"), ("miss_t", "clf2", "bacc"), ("miss_t", None, "text"),
           ("miss_v", "clf2", "bacc"), ("miss_v", None, "vision")]


def onestep_table(R, rep, gen, ds):
    rows = s6_rows()
    grid = []
    for label, kk, (stage, meth, steps, ts), (lmeth, lsteps) in rows:
        cells = []
        for cond, clf, what in S6_COLS:
            if clf is not None:
                s = R.score(ds, clf, stage, meth, cond, steps=steps, t_start=ts)
                cells.append(None if s is None else s[what])
            else:
                cells.append(R.r2(ds, cond, what, lmeth, steps=lsteps))
        grid.append(cells)
    rep.h(f"S6 one-step read-out, {DS_NAME[ds]} (Table III of the paper for CMU-MOSEI)")
    rep.table(["estimator", "K", "text: C1 BAcc", "text: C2 BAcc", "text R2", "vision: C2 BAcc", "vision R2"],
              [[r[0], r[1]] + [f2(v) for v in g] for r, g in zip(rows, grid)])
    s6_present = any(v is not None for g in grid[3:] for v in g)
    if not s6_present:
        rep.check("tables", f"tab_onestep_{ds}.tex", None, "no S6_onestep rows yet; table not written")
        return
    best = [max((g[j] for g in grid if g[j] is not None), default=None) for j in range(len(S6_COLS))]
    lines = [r"\begin{tabular}{@{}l c ccc cc@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Text missing} & \multicolumn{2}{c}{Vision missing} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
             r"Estimator & $K$ & C1 \bacc{} & C2 \bacc{} & $R^2$ & C2 \bacc{} & $R^2$ \\", r"\midrule"]
    for i, ((label, kk, _, _), g) in enumerate(zip(rows, grid)):
        if i in S6_GROUPS[1:]:
            lines.append(r"\midrule")
        cells = []
        for j, v in enumerate(g):
            c = tex_num(v)
            if v is not None and best[j] is not None and c == tex_num(best[j]):
                c = r"\textbf{" + c + "}"
            cells.append(c)
        lines.append(f"{label} & {kk} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = gen / f"tab_onestep_{ds}.tex"
    out.write_text("% generated by make_figures.py on " + time.strftime("%Y-%m-%d %H:%M") + "\n"
                   + "\n".join(lines) + "\n")
    rep.p(f"Table written: {out}")
    rep.check("tables", f"tab_onestep_{ds}.tex", True, "written")


def direct_tests(R, rep, B):
    """Diffusion against the MLP with text missing, one Holm family of eight tests."""
    est = OrderedDict([("Full", ("S0_masks", "imputer", "50", "-1")),
                       ("Avg", ("S4_posterior", f"imputer_avg{K}_pred", S4_STEPS, "-1"))])
    recs = []
    for ds in DATASETS:
        y = R.labels(ds)
        for clf in CLFS:
            for tag, (stage, meth, steps, ts) in est.items():
                PA = R.preds(ds, clf, stage, meth, "miss_t", steps=steps, t_start=ts)
                PB = R.preds(ds, clf, "S0_masks", "mlp", "miss_t")
                if y is None or PA is None or PB is None:
                    recs.append(dict(ds=ds, clf=clf, tag=tag, res=None))
                    continue
                recs.append(dict(ds=ds, clf=clf, tag=tag, runsA=PA.shape[0], runsB=PB.shape[0],
                                 res=paired(PA, PB, y, B.idx(ds, y.shape[0]))))
    done = [r for r in recs if r["res"] is not None]
    for key in ("acc", "bacc"):
        for r, ph in zip(done, holm([r["res"][key]["p"] for r in done])):
            r["res"][key]["holm"] = ph
    floor = len(done) / B.n_boot if done else None
    rep.h("Direct tests: diffusion against the MLP, text missing (Holm over the family below)")
    rep.p("A = diffusion (Full = one 50-step sample, Avg = K=8 prediction average at 10 steps), "
          "B = MLP. Delta = A - B in points, paired bootstrap over test items, seed-averaged correctness.")
    rows = []
    for r in recs:
        name = f"Dir{DS_TAG[r['ds']]}{CLF_TAG[r['clf']]}{r['tag']}"
        if r["res"] is None:
            rows.append((r["ds"], r["clf"], r["tag"], "missing", "", "", "", "", ""))
            rep.check("direct tests", name, None, "predictions missing")
            continue
        a, b, e = r["res"]["acc"], r["res"]["bacc"], r["res"]["mae"]
        rows.append((r["ds"], r["clf"], r["tag"],
                     f"{a['d']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}]", f"{a['holm']:.4f}",
                     f"{b['d']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]", f"{b['p']:.4f}", f"{b['holm']:.4f}",
                     f"{e['d']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]"))
        rep.macro(name + "D", math_num(b["d"]))
        rep.macro(name + "CI", math_ci(b["lo"], b["hi"]))
        rep.macro(name + "P", math_p(b["holm"], floor))
    rep.table(["dataset", "clf", "A", "dAcc-2 [95% CI]", "Holm p", "dBAcc [95% CI]", "p", "Holm p", "dMAE [95% CI]"], rows)
    for ds in ("mosei",):
        for clf in CLFS:
            r = next((x for x in recs if x["ds"] == ds and x["clf"] == clf and x["tag"] == "Full"), None)
            ok = None if (r is None or r["res"] is None) else (r["res"]["bacc"]["hi"] < 0)
            rep.check("claims", f"{ds} {clf}: 50-step diffusion BAcc below the MLP (CI below 0)", ok,
                      "" if ok is None else f"{r['res']['bacc']['d']:+.2f} [{r['res']['bacc']['lo']:+.2f}, "
                                            f"{r['res']['bacc']['hi']:+.2f}]")


# ---------------------------------------------------------------------------- step-count check
def steps_check(R, rep, B):
    """Seed 42 (run 0): K = 8 estimators at 10 and 50 DDIM steps (S4 step-invariance rows)."""
    rep.h("Step count: K = 8 estimators at 10 and 50 steps, denoiser seed 42 (run 0)")
    rows = []
    for ds in DATASETS:
        y = R.labels(ds)
        for cond in ("miss_t", "miss_v"):
            for clf in CLFS:
                for est in ("k1", f"avg{K}_pred", f"avg{K}_lat"):
                    s10 = R.score(ds, clf, "S4_posterior", f"imputer_{est}", cond, runs=[0], steps="10", t_start="-1")
                    s50 = R.score(ds, clf, "S4_posterior", f"imputer_{est}", cond, runs=[0], steps="50", t_start="-1")
                    rows.append((ds, cond, clf, est,
                                 "" if s10 is None else f"{s10['acc']:.2f} / {s10['bacc']:.2f} / {s10['pos']:.1f}",
                                 "" if s50 is None else f"{s50['acc']:.2f} / {s50['bacc']:.2f} / {s50['pos']:.1f}"))
                    if cond == "miss_t" and est == f"avg{K}_pred":
                        tag = f"Steps{DS_TAG[ds]}{CLF_TAG[clf]}Bacc"
                        if s10 is not None:
                            rep.macro(tag + "Ten", f"{s10['bacc']:.2f}")
                        if s50 is not None:
                            rep.macro(tag + "Fifty", f"{s50['bacc']:.2f}")
                        PA = R.preds(ds, clf, "S4_posterior", f"imputer_{est}", cond, runs=[0], steps="50", t_start="-1")
                        PB = R.preds(ds, clf, "S4_posterior", f"imputer_{est}", cond, runs=[0], steps="10", t_start="-1")
                        if y is not None and PA is not None and PB is not None:
                            res = paired(PA, PB, y, B.idx(ds, y.shape[0]))["bacc"]
                            rep.macro(tag + "D", math_num(res["d"]))
                            rep.macro(tag + "CI", math_ci(res["lo"], res["hi"]))
                            rep.macro(tag + "P", math_p(res["p"], 1.0 / B.n_boot))
                            rep.p(f"{ds} {clf} miss_t avg8_pred, 50 vs 10 steps (run 0): dBAcc {res['d']:+.2f} "
                                  f"[{res['lo']:+.2f}, {res['hi']:+.2f}], p {res['p']:.4f}")
    rep.table(["dataset", "condition", "clf", "estimator", "10 steps Acc-2 / BAcc / pos", "50 steps Acc-2 / BAcc / pos"], rows)
    lrows = []
    for ds in DATASETS:
        for cond, st in (("miss_t", "text"), ("miss_v", "vision")):
            for steps in ("10", "50"):
                dd = decompose(R.mse_ratio(ds, cond, st, f"imputer_k{K}_single", steps=steps, runs=[0]),
                               R.mse_ratio(ds, cond, st, f"imputer_avg{K}_lat", steps=steps, runs=[0]))
                lrows.append((ds, st, steps) + (("", "", "", "", "") if dd is None else
                             (f"{dd['single']:+.3f}", f"{dd['avg']:+.3f}", f"{dd['mu']:+.3f}",
                              f"{dd['V']:.3f}", f"{dd['calib']:.2f}")))
    rep.table(["dataset", "stream", "steps", "R2 1 sample", "R2 K=8 avg", "R2 implied mean", "V / SST",
               "V / err(mu)"], lrows)


def latency_macros(R, rep):
    rep.h("Latency (batch 1, ms; includes decoding and C1)")
    rows = []
    for ds in DATASETS:
        for meth, steps, ts in (("clean_path", "", ""), ("imputer", "10", "-1"), ("imputer", "50", "-1"),
                                (f"imputer_avg{K}_pred", S4_STEPS, "-1"),
                                (f"onestep_t{S6_TSTARS[0]}_k1", "1", str(S6_TSTARS[0])),
                                (f"onestep_t{S6_TSTARS[0]}_avg{K}_pred", "1", str(S6_TSTARS[0]))):
            cond = "clean" if meth == "clean_path" else "miss_t"
            v = R.row_mean("latency_ms", ds, "mvcf", "S3_latency", meth, cond, steps=steps, t_start=ts)
            rows.append((ds, meth, steps, "" if v is None else f"{v:.2f}"))
            if v is not None and meth.startswith("onestep"):
                rep.macro(f"LatOneStep{'Avg' if 'avg' in meth else ''}{DS_TAG[ds]}", f"{v:.1f}")
    rep.table(["dataset", "method", "steps", "latency ms"], rows)


# ---------------------------------------------------------------------------- paper-number check
# Every number typed into main.tex (tables and text), with the place it comes from.
T1 = {
    ("mosei", "mvcf"): {"zero": (28.98, 50.00, 0.0), "mean": (71.02, 50.00, 100.0), "knn": (70.51, 56.04, 86.9),
                        "mlp": (70.74, 56.29, 87.0), "d50": (64.35, 50.15, 83.8), "k1": (66.29, 50.26, 88.2),
                        "avgp": (69.06, 50.38, 94.6), "avgl": (69.65, 50.03, 96.7)},
    ("mosei", "clf2"): {"zero": (65.44, 55.19, 76.6), "mean": (69.65, 53.46, 90.0), "knn": (65.59, 58.39, 70.7),
                        "mlp": (66.74, 60.29, 69.7), "d50": (60.93, 51.69, 72.7), "k1": (62.31, 51.61, 76.1),
                        "avgp": (65.44, 53.19, 80.5), "avgl": (64.06, 52.86, 77.8)},
    ("mosi", "mvcf"): {"zero": (44.75, 50.00, 100.0), "mean": (44.75, 50.00, 100.0), "knn": (52.33, 53.30, 58.9),
                       "mlp": (54.81, 56.73, 67.6), "d50": (52.77, 52.89, 50.9), "k1": (53.79, 52.02, 32.9),
                       "avgp": (53.79, 51.06, 23.9), "avgl": (53.40, 50.41, 21.5)},
    ("mosi", "clf2"): {"zero": (45.19, 50.40, 99.6), "mean": (45.92, 50.84, 96.8), "knn": (51.17, 51.63, 54.2),
                       "mlp": (55.05, 54.74, 46.6), "d50": (51.90, 52.25, 53.1), "k1": (53.84, 51.99, 32.2),
                       "avgp": (55.34, 52.81, 25.6), "avgl": (54.23, 50.72, 16.5)},
}
T1_SRC = {"zero": ("S0_masks", "zero", "", ""), "mean": ("S0_masks", "mean", "", ""),
          "knn": ("S0_masks", "knn", "", ""), "mlp": ("S0_masks", "mlp", "", ""),
          "d50": ("S0_masks", "imputer", "50", "-1"),
          "k1": ("S4_posterior", "imputer_k1", S4_STEPS, "-1"),
          "avgp": ("S4_posterior", f"imputer_avg{K}_pred", S4_STEPS, "-1"),
          "avgl": ("S4_posterior", f"imputer_avg{K}_lat", S4_STEPS, "-1")}
# Table II: kNN, MLP, 1 sample, K=8 average, implied mean, V / SST, V / err(mu); diffusion at 10 steps
T2 = {("mosei", "text"): (0.06, 0.10, -0.59, -0.15, -0.09, 0.50, 0.46),
      ("mosei", "audio"): (0.37, 0.55, -0.17, 0.12, 0.16, 0.33, 0.39),
      ("mosei", "vision"): (0.26, 0.36, -0.33, -0.04, 0.00, 0.34, 0.34),
      ("mosi", "text"): (0.05, 0.05, -0.64, -0.14, -0.07, 0.57, 0.54),
      ("mosi", "audio"): (0.22, 0.44, -0.49, 0.04, 0.11, 0.60, 0.68),
      ("mosi", "vision"): (0.20, 0.39, -0.40, -0.01, 0.05, 0.46, 0.48)}
T2_COND = {"text": "miss_t", "audio": "miss_a", "vision": "miss_v"}
# Table IV: CMU-MOSEI, C1, text frames lost i.i.d. at rate 0.9: Acc-2, BAcc, latent R2 (None = empty).
# The 50-step R2 rows come from ldi_frameloss_r2_v1.py (latent_mse.csv, steps=50).
T3 = OrderedDict([
    ("zero", (("S2_partial", "zero", "", ""), 29.48, 50.34, ("zero", ""), -0.50)),
    ("mean", (("S2_partial", "mean", "", ""), 71.16, 50.26, ("mean", ""), 0.00)),
    ("knn", (("S2_partial", "knn", "", ""), 77.67, 70.88, ("knn", ""), 0.19)),
    ("mlp", (("S2_partial", "mlp", "", ""), 72.71, 58.84, ("mlp", ""), 0.10)),
    ("interp", (("S2_partial", "interp", "", ""), 79.14, 74.77, ("interp", ""), -0.18)),
    ("obs_mean", (("S2_partial", "obs_mean", "", ""), 79.04, 76.25, ("obs_mean", ""), -0.07)),
    ("tau1 50", (("S2_partial", "imputer", "50", "-1"), 70.30, 56.79, ("imputer", "50"), -0.45)),
    ("tau0 50", (("S2_partial", "imputer_tau0", "50", "-1"), 69.73, 57.49, ("imputer_tau0", "50"), -0.49)),
    ("tau0 avg pred", (("S4_posterior", f"imputer_tau0_avg{K}_pred", S4_STEPS, "-1"), 73.40, 57.10, None, None)),
    ("tau0 avg lat", (("S4_posterior", f"imputer_tau0_avg{K}_lat", S4_STEPS, "-1"), 73.50, 58.05,
                      (f"imputer_tau0_avg{K}_lat", S4_STEPS), -0.11)),
    ("tau0 one sample (footnote)", (None, None, None, ("imputer_tau0_k1", S4_STEPS), -0.59)),
])
# Text: (label, field, (dataset, classifier, stage, method, condition, kw), expected, decimals in the paper)
TEXT_ROWS = [
    ("C1 raw input, MOSEI", "acc2_has0", ("mosei", "mvcf", "S0_reference", "raw_input", "clean", {}), 82.55, 2),
    ("C1 raw input, MOSI", "acc2_has0", ("mosi", "mvcf", "S0_reference", "raw_input", "clean", {}), 78.43, 2),
    ("C1 round trip, MOSEI", "acc2_has0", ("mosei", "mvcf", "S0_reference", "ae_roundtrip", "clean", {}), 82.21, 2),
    ("C1 round trip, MOSI", "acc2_has0", ("mosi", "mvcf", "S0_reference", "ae_roundtrip", "clean", {}), 77.26, 2),
    ("C2 raw input, MOSEI", "acc2_has0", ("mosei", "clf2", "S0_reference", "raw_input", "clean", {}), 80.00, 2),
    ("C2 raw input, MOSI", "acc2_has0", ("mosi", "clf2", "S0_reference", "raw_input", "clean", {}), 75.36, 2),
    ("C2 round trip, MOSEI", "acc2_has0", ("mosei", "clf2", "S0_reference", "ae_roundtrip", "clean", {}), 79.46, 2),
    ("C2 round trip, MOSI", "acc2_has0", ("mosi", "clf2", "S0_reference", "ae_roundtrip", "clean", {}), 76.97, 2),
    ("C1 zero fill audio, MOSEI", "acc2_has0", ("mosei", "mvcf", "S0_masks", "zero", "miss_a", {}), 82.27, 2),
    ("C1 zero fill vision, MOSEI", "acc2_has0", ("mosei", "mvcf", "S0_masks", "zero", "miss_v", {}), 82.25, 2),
    ("C2 MOSEI all iid 0.7, tau=0", "acc2_has0", ("mosei", "clf2", "S2_partial", "imputer_tau0", "all_iid",
     dict(loss="iid", target="all", rate=0.7, steps="50", t_start="-1")), 76.73, 2),
    ("C2 MOSEI all iid 0.7, tau=1", "acc2_has0", ("mosei", "clf2", "S2_partial", "imputer", "all_iid",
     dict(loss="iid", target="all", rate=0.7, steps="50", t_start="-1")), 73.73, 2),
    ("C2 MOSEI all iid 0.9, tau=0", "acc2_has0", ("mosei", "clf2", "S2_partial", "imputer_tau0", "all_iid",
     dict(loss="iid", target="all", rate=0.9, steps="50", t_start="-1")), 67.28, 2),
    ("C2 MOSEI all iid 0.9, tau=1", "acc2_has0", ("mosei", "clf2", "S2_partial", "imputer", "all_iid",
     dict(loss="iid", target="all", rate=0.9, steps="50", t_start="-1")), 60.43, 2),
    ("latency clean path, MOSEI", "latency_ms", ("mosei", "mvcf", "S3_latency", "clean_path", "clean", {}), 7.3, 1),
    ("latency 50 steps, MOSEI", "latency_ms", ("mosei", "mvcf", "S3_latency", "imputer", "miss_t",
     dict(steps="50", t_start="-1")), 256, 0),
    ("latency 50 steps, MOSI", "latency_ms", ("mosi", "mvcf", "S3_latency", "imputer", "miss_t",
     dict(steps="50", t_start="-1")), 207, 0),
    ("latency 10 steps, MOSEI", "latency_ms", ("mosei", "mvcf", "S3_latency", "imputer", "miss_t",
     dict(steps="10", t_start="-1")), 48, 0),
    ("latency 10 steps, MOSI", "latency_ms", ("mosi", "mvcf", "S3_latency", "imputer", "miss_t",
     dict(steps="10", t_start="-1")), 47, 0),
    ("latency K=8 batched, MOSEI", "latency_ms", ("mosei", "mvcf", "S3_latency", f"imputer_avg{K}_pred", "miss_t",
     dict(steps=S4_STEPS, t_start="-1")), 60, 0),
    ("latency K=8 batched, MOSI", "latency_ms", ("mosi", "mvcf", "S3_latency", f"imputer_avg{K}_pred", "miss_t",
     dict(steps=S4_STEPS, t_start="-1")), 61, 0),
]
# Paired statistics quoted in the text (stats.csv):
# (section, ds, clf, cond, rate, A prefix, B prefix, field, expected, decimals in the paper)
STAT_ROWS = [
    ("whole", "mosei", "mvcf", "miss_t", "", "S0_masks/imputer", "S0_masks/mean", "d_acc2", -6.67, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", "S0_masks/imputer", "S0_masks/mean", "d_acc2_lo", -7.46, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", "S0_masks/imputer", "S0_masks/mean", "d_acc2_hi", -5.95, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", "S0_masks/imputer", "S0_masks/mean", "p_acc2_holm", 0.0192, 4),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_acc2", 2.76, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_acc2_lo", 2.15, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_acc2_hi", 3.37, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc", 0.12, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc_lo", -0.57, 2),
    ("whole", "mosei", "mvcf", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc_hi", 0.80, 2),
    ("whole", "mosei", "clf2", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc", 1.58, 2),
    ("whole", "mosei", "clf2", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc_lo", 0.77, 2),
    ("whole", "mosei", "clf2", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "d_bacc_hi", 2.43, 2),
    ("whole", "mosei", "clf2", "miss_t", "", f"S4_posterior/imputer_avg{K}_pred", "S4_posterior/imputer_k1", "p_bacc", 0.0008, 4),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_acc2", 1.35, 2),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_acc2_lo", 0.83, 2),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_acc2_hi", 1.88, 2),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "p_acc2_holm", 0.0192, 4),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_bacc", 0.60, 2),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "p_bacc", 0.0308, 4),
    ("whole", "mosei", "clf2", "miss_v", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_mae", -0.0088, 4),
    ("whole", "mosei", "clf2", "miss_av", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_acc2", 0.94, 2),
    ("whole", "mosei", "clf2", "miss_av", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "p_acc2_holm", 0.0276, 4),
    ("whole", "mosei", "clf2", "miss_av", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/knn", "d_mae", -0.0175, 4),
    ("whole", "mosei", "clf2", "miss_a", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/mean", "d_acc2", -1.66, 2),
    ("whole", "mosei", "clf2", "miss_a", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/mean", "d_bacc", -0.26, 2),
    ("whole", "mosei", "clf2", "miss_a", "", f"S4_posterior/imputer_avg{K}_pred", "S0_masks/mean", "p_bacc", 0.3896, 4),
    ("partial", "mosei", "mvcf", "text_iid", "0.9", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_acc2", -5.74, 2),
    ("partial", "mosei", "mvcf", "text_iid", "0.9", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "p_acc2_holm", 0.0128, 4),
    ("partial", "mosei", "mvcf", "text_iid", "0.9", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_bacc", -17.68, 2),
    ("partial", "mosei", "mvcf", "all_iid", "0.9", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_acc2", -6.36, 2),
    ("partial", "mosei", "mvcf", "all_iid", "0.9", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_bacc", -16.94, 2),
    ("partial", "mosei", "mvcf", "text_ge", "0.7", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_acc2", -0.89, 2),
    ("partial", "mosei", "mvcf", "text_ge", "0.7", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "p_acc2_holm", 0.2048, 4),
    ("partial", "mosei", "mvcf", "text_ge", "0.7", f"S4_posterior/imputer_tau0_avg{K}_pred", "S2_partial/interp", "d_bacc", -6.76, 2),
]
# Latent decomposition of seed 42 at 10 and 50 steps (Section V-C):
# (ds, stream, steps, field, expected), two decimals
STEP_ROWS = [("mosei", "text", "10", "mu", -0.19), ("mosei", "text", "50", "mu", 0.10),
             ("mosei", "vision", "10", "mu", -0.14), ("mosei", "vision", "50", "mu", 0.16),
             ("mosi", "text", "10", "mu", -0.11), ("mosi", "text", "50", "mu", 0.01),
             ("mosi", "vision", "10", "mu", -0.10), ("mosi", "vision", "50", "mu", 0.02)]


def same(v, exp, nd):
    """True when v, printed with nd decimals, reads exactly as the number typed into the paper."""
    if v is None or exp is None:
        return None

    def p(x):
        t = f"{x:.{nd}f}"
        return t[1:] if t.startswith("-") and float(t) == 0.0 else t
    return p(v) == p(exp)


def paper_number_check(R, rep):
    rep.h("Check of the numbers typed into main.tex")
    rows = []
    for (ds, clf), cells in T1.items():
        for key, exp in cells.items():
            stage, meth, steps, ts = T1_SRC[key]
            s = R.score(ds, clf, stage, meth, "miss_t", steps=steps, t_start=ts)
            got = None if s is None else (s["acc"], s["bacc"], s["pos"])
            ok = None if got is None else all(same(g, e, nd) for g, e, nd in zip(got, exp, (2, 2, 1)))
            rep.check("Table I", f"{ds} {clf} {key}", ok,
                      "" if got is None else f"got {got[0]:.2f} / {got[1]:.2f} / {got[2]:.1f}, paper {exp}")
    for (ds, st), exp in T2.items():
        cond = T2_COND[st]
        kn, ml = R.r2(ds, cond, st, "knn"), R.r2(ds, cond, st, "mlp")
        dd = decompose(R.mse_ratio(ds, cond, st, f"imputer_k{K}_single", steps=S4_STEPS),
                       R.mse_ratio(ds, cond, st, f"imputer_avg{K}_lat", steps=S4_STEPS))
        got = None if (dd is None or kn is None or ml is None) else \
            (kn, ml, dd["single"], dd["avg"], dd["mu"], dd["V"], dd["calib"])
        ok = None if got is None else all(same(g, e, 2) for g, e in zip(got, exp))
        rep.check("Table II", f"{ds} {st}", ok, "" if got is None else
                  "got " + " ".join(f"{g:+.3f}" for g in got) + f", paper {exp}")
    for key, (src, acc, bac, lsrc, lr2) in T3.items():
        if src is not None:
            stage, meth, steps, ts = src
            s = R.score("mosei", "mvcf", stage, meth, "text_iid", loss="iid", target="text", rate=0.9,
                        steps=steps, t_start=ts)
            ok = None if s is None else (same(s["acc"], acc, 2) and same(s["bacc"], bac, 2))
            rep.check("Table IV", f"{key}: Acc-2 / BAcc", ok,
                      "" if s is None else f"got {s['acc']:.2f} / {s['bacc']:.2f}, paper {acc} / {bac}")
        if lsrc is not None:
            v = R.r2("mosei", "text_iid", "text", lsrc[0], steps=lsrc[1], loss="iid", target="text", rate=0.9)
            rep.check("Table IV", f"{key}: latent R2", None if v is None else same(v, lr2, 2),
                      "" if v is None else f"got {v:+.3f}, paper {lr2}")
    for label, field, (ds, clf, stage, meth, cond, kw), exp, nd in TEXT_ROWS:
        v = R.row_mean(field, ds, clf, stage, meth, cond, **kw)
        rep.check("text", label, None if v is None else same(v, exp, nd),
                  "" if v is None else f"got {v:.4f}, paper {exp}")
    for sec, ds, clf, cond, rate, ap, bp, field, exp, nd in STAT_ROWS:
        r = R.stat(sec, ds, clf, cond, rate, ap, bp)
        v = None
        if r is not None:
            try:
                v = float(r[field])
            except (TypeError, ValueError, KeyError):
                v = None
        rep.check("text (stats.csv)", f"{ds} {clf} {cond} {rate} {ap} vs {bp}: {field}",
                  None if v is None else same(v, exp, nd), "" if v is None else f"got {v:.4f}, paper {exp}")
    for ds, st, steps, field, exp in STEP_ROWS:
        cond = T2_COND[st]
        dd = decompose(R.mse_ratio(ds, cond, st, f"imputer_k{K}_single", steps=steps, runs=[0]),
                       R.mse_ratio(ds, cond, st, f"imputer_avg{K}_lat", steps=steps, runs=[0]))
        rep.check("text (step count)", f"{ds} {st} {steps} steps, run 0: implied R2", None if dd is None
                  else same(dd[field], exp, 2), "" if dd is None else f"got {dd[field]:+.4f}, paper {exp}")
    rep.p("See the check list at the end of this report.")
    return rows


# ---------------------------------------------------------------------------- claims check
S2_METHODS = ("zero", "mean", "knn", "mlp", "interp", "obs_mean", "imputer", "imputer_tau0")


def s2_score(R, ds, clf, m, target, model, rate):
    steps, ts = ("50", "-1") if m in ("imputer", "imputer_tau0") else ("", "")
    return R.score(ds, clf, "S2_partial", m, f"{target}_{model}", loss=model, target=target, rate=rate,
                   steps=steps, t_start=ts)


def claims_check(R, rep):
    # 1. At 90% i.i.d. text loss the two content-preserving fills have the two highest BAcc.
    for ds in DATASETS:
        for clf in CLFS:
            sc = {m: s2_score(R, ds, clf, m, "text", "iid", 0.9) for m in S2_METHODS}
            sc = {m: s for m, s in sc.items() if s is not None}
            if len(sc) < 3:
                rep.check("claims", f"{ds} {clf}: interp and obs-mean top BAcc at text iid 0.9", None, "rows missing")
                continue
            top = sorted(sc, key=lambda m: -sc[m]["bacc"])[:2]
            rep.check("claims", f"{ds} {clf}: interp and obs-mean top BAcc at text iid 0.9",
                      set(top) == {"interp", "obs_mean"}, "top two: " + ", ".join(
                          f"{m} {sc[m]['bacc']:.2f}" for m in top))
    # 2. CMU-MOSEI, loss rate <= 0.3: interpolation and both diffusion variants within one Acc-2
    #    point of the complete input, both classifiers, all four loss settings.
    worst = None
    missing = False
    for clf in CLFS:
        ref = R.row_mean("acc2_has0", "mosei", clf, "S0_reference", "ae_roundtrip", "clean")
        for target in ("text", "all"):
            for model in ("iid", "ge"):
                for rate in (0.1, 0.2, 0.3):
                    for m in ("interp", "imputer", "imputer_tau0"):
                        steps, ts = ("50", "-1") if m != "interp" else ("", "")
                        v = R.row_mean("acc2_has0", "mosei", clf, "S2_partial", m, f"{target}_{model}", loss=model,
                                       target=target, rate=rate, steps=steps, t_start=ts)
                        if v is None or ref is None:
                            missing = True
                            continue
                        d = v - ref
                        if worst is None or abs(d) > abs(worst[0]):
                            worst = (d, clf, target, model, rate, m)
    rep.check("claims", "MOSEI, rate <= 0.3: interp and both diffusion variants within 1 Acc-2 point of the "
                        "complete input", None if worst is None else (abs(worst[0]) <= 1.0 and not missing),
              "" if worst is None else f"largest gap {worst[0]:+.2f} at {worst[1:]}" + (" (some rows missing)" if missing else ""))
    # 3. Section V-E: with C2 and all streams lost i.i.d., tau = 0 raises Acc-2 but lowers
    #    BAcc and moves the predictions toward the majority class (majority drift), at 0.7 and 0.9.
    for rate in (0.7, 0.9):
        a = s2_score(R, "mosei", "clf2", "imputer_tau0", "all", "iid", rate)
        b = s2_score(R, "mosei", "clf2", "imputer", "all", "iid", rate)
        rep.check("claims", f"MOSEI C2 all iid {rate}: tau=0 raises Acc-2, lowers BAcc, raises pos",
                  None if (a is None or b is None) else (a["acc"] > b["acc"] and a["bacc"] < b["bacc"]
                                                         and a["pos"] > b["pos"]),
                  "" if (a is None or b is None) else
                  f"tau0 {a['acc']:.2f} / {a['bacc']:.2f} / {a['pos']:.1f}, tau1 {b['acc']:.2f} / {b['bacc']:.2f} / {b['pos']:.1f}")
    # 4. Section V-C: V is 33 to 60% of SST and a quarter to two fifths of the single-sample error,
    #    V / err(mu) is 34 to 68%, and V exceeds the R2 of the implied mean on every stream (10 steps).
    vs, shares, cals, above = [], [], [], []
    for (ds, st) in T2:
        cond = T2_COND[st]
        single = R.mse_ratio(ds, cond, st, f"imputer_k{K}_single", steps=S4_STEPS)
        dd = decompose(single, R.mse_ratio(ds, cond, st, f"imputer_avg{K}_lat", steps=S4_STEPS))
        if dd is None:
            continue
        vs.append(dd["V"])
        shares.append(dd["V"] / single)
        cals.append(dd["calib"])
        above.append(dd["V"] > dd["mu"])
    if vs:
        rep.check("claims", "V / SST between 0.33 and 0.60", f"{min(vs):.2f}" == "0.33" and f"{max(vs):.2f}" == "0.60",
                  f"{min(vs):.3f} to {max(vs):.3f}")
        rep.check("claims", "V / e1 between a quarter and two fifths", min(shares) >= 0.245 and max(shares) <= 0.405,
                  f"{min(shares):.3f} to {max(shares):.3f}")
        rep.check("claims", "V / err(mu) between 0.34 and 0.68", f"{min(cals):.2f}" == "0.34" and f"{max(cals):.2f}" == "0.68",
                  f"{min(cals):.3f} to {max(cals):.3f}")
        rep.check("claims", "V larger than R2 of the implied mean on every stream", all(above), f"{sum(above)} of {len(above)}")
    else:
        rep.check("claims", "Section V-C ranges", None, "latent_mse rows missing")
    # 5. Fig. 2: the highest BAcc at the largest rate of each panel (information for the caption).
    for pi, (clf, target, model, title) in enumerate(PANELS):
        rate = RATES[model][-1]
        sc = {m: s2_score(R, "mosei", clf, m, target, model, rate) for m in S2_METHODS}
        sc = {m: s for m, s in sc.items() if s is not None}
        if sc:
            top = sorted(sc, key=lambda m: -sc[m]["bacc"])
            rep.p(f"Fig. 2 {title}, rate {rate}: BAcc ranking " + ", ".join(f"{m} {sc[m]['bacc']:.2f}" for m in top))
    # 6. S6 reading fixed before the run (stats.csv section "onestep").
    rows = [r for r in R.stats if r.get("section") == "onestep"]
    if rows:
        rep.h("S6 paired statistics from stats.csv, Holm within the onestep section")
        rep.table(["dataset", "clf", "condition", "A", "B", "dAcc-2 [CI]", "Holm p", "dBAcc [CI]", "p", "dMAE"],
                  [(r["dataset"], r["classifier"], r["condition"], r["A"], r["B"],
                    f"{float(r['d_acc2']):+.2f} [{float(r['d_acc2_lo']):+.2f}, {float(r['d_acc2_hi']):+.2f}]",
                    r.get("p_acc2_holm", ""),
                    f"{float(r['d_bacc']):+.2f} [{float(r['d_bacc_lo']):+.2f}, {float(r['d_bacc_hi']):+.2f}]",
                    r["p_bacc"], r["d_mae"]) for r in rows])
    else:
        rep.p("stats.csv has no onestep section yet (STATS not finished).")


def paper_claim_checks(R, rep):
    """Numbers and claims of Sections V-D and V-E (one-step verdict, stream flag, cost)."""
    sec = "paper claims"
    # tau paragraph and the mean-fill example (Section V-E), C2, all streams, i.i.d.
    for rate, exp in ((0.7, dict(tau0=(76.73, 73.10, 68.4), tau1=(73.73, 74.50, 58.5))),
                      (0.9, dict(tau0=(67.28, 59.04, 73.4), tau1=(60.43, 61.74, 51.8)))):
        for name, m in (("tau0", "imputer_tau0"), ("tau1", "imputer")):
            sc = s2_score(R, "mosei", "clf2", m, "all", "iid", rate)
            e = exp[name]
            ok = None if sc is None else (same(sc["acc"], e[0], 2) and same(sc["bacc"], e[1], 2)
                                          and same(sc["pos"], e[2], 1))
            rep.check(sec, f"C2 all iid {rate} {name}: Acc-2 / BAcc / pos", ok, "" if sc is None else
                      f"got {sc['acc']:.2f} / {sc['bacc']:.2f} / {sc['pos']:.1f}, paper {e}")
    sc = s2_score(R, "mosei", "clf2", "mean", "all", "iid", 0.7)
    rep.check(sec, "C2 all iid 0.7 mean fill: Acc-2 80.61, BAcc 77.27", None if sc is None else
              (same(sc["acc"], 80.61, 2) and same(sc["bacc"], 77.27, 2)),
              "" if sc is None else f"got {sc['acc']:.2f} / {sc['bacc']:.2f}")
    ref = R.row_mean("acc2_has0", "mosei", "clf2", "S0_reference", "ae_roundtrip", "clean")
    rep.check(sec, "C2 all iid 0.7 mean fill Acc-2 above the complete input", None if (sc is None or ref is None)
              else sc["acc"] > ref, "" if (sc is None or ref is None) else f"{sc['acc']:.2f} against {ref:.2f}")
    # Fig. 2: content-preserving fills on top at the highest rate of every CMU-MOSEI panel
    for clf, target, model, title in PANELS:
        rate = RATES[model][-1]
        sc2 = {m: s2_score(R, "mosei", clf, m, target, model, rate) for m in S2_METHODS}
        sc2 = {m: v for m, v in sc2.items() if v is not None}
        top = sorted(sc2, key=lambda m: -sc2[m]["bacc"])[:2] if len(sc2) >= 2 else []
        rep.check(sec, f"Fig. 2 {title}: interp and obs-mean top BAcc at rate {rate}",
                  None if not top else set(top) == {"interp", "obs_mean"}, ", ".join(top))
    # S6 verdict (Section V-D), CMU-MOSEI: latent R2 of the K = 8 latent average unless noted
    t0, ct = S6_TSTARS[0], S6_CHAIN_T
    r2rows = [("one-step K=8 text", "miss_t", "text", f"onestep_t{t0}_avg{K}_lat", "1", 0.17),
              ("one-step K=8 vision", "miss_v", "vision", f"onestep_t{t0}_avg{K}_lat", "1", 0.32),
              ("one-step K=1 text", "miss_t", "text", f"onestep_t{t0}_k1", "1", 0.17),
              ("one-step K=1 vision", "miss_v", "vision", f"onestep_t{t0}_k1", "1", 0.32),
              ("MLP text", "miss_t", "text", "mlp", "", 0.10),
              ("MLP vision", "miss_v", "vision", "mlp", "", 0.36),
              ("chain t=200 text", "miss_t", "text", f"chain_t{ct}_avg{K}_lat", S4_STEPS, 0.04),
              ("chain t=200 vision", "miss_v", "vision", f"chain_t{ct}_avg{K}_lat", S4_STEPS, 0.25),
              ("full chain text", "miss_t", "text", f"imputer_avg{K}_lat", S4_STEPS, -0.15),
              ("full chain vision", "miss_v", "vision", f"imputer_avg{K}_lat", S4_STEPS, -0.04)]
    for label, cond, st, meth, steps, exp in r2rows:
        v = R.r2("mosei", cond, st, meth, steps=steps)
        rep.check(sec, f"S6 MOSEI {label}: latent R2", None if v is None else same(v, exp, 2),
                  "" if v is None else f"got {v:+.3f}, paper {exp}")
    for label, cond, st, meth, steps, exp in (("one-step K=8 text", "miss_t", "text", f"onestep_t{t0}_avg{K}_lat", "1", 0.12),
                                              ("MLP text", "miss_t", "text", "mlp", "", 0.05),
                                              ("chain t=200 text", "miss_t", "text", f"chain_t{ct}_avg{K}_lat", S4_STEPS, 0.04)):
        v = R.r2("mosi", cond, st, meth, steps=steps)
        rep.check(sec, f"S6 MOSI {label}: latent R2", None if v is None else same(v, exp, 2),
                  "" if v is None else f"got {v:+.3f}, paper {exp}")
    for label, clf, cond, stage, meth, steps, ts, field, exp, nd in (
            ("one-step K=8, C1, text: BAcc", "mvcf", "miss_t", "S6_onestep", f"onestep_t{t0}_avg{K}_pred", "1", str(t0), "bacc", 50.0, 1),
            ("one-step K=8, C2, text: BAcc", "clf2", "miss_t", "S6_onestep", f"onestep_t{t0}_avg{K}_pred", "1", str(t0), "bacc", 53.0, 1),
            ("full chain K=8, C2, vision: BAcc", "clf2", "miss_v", "S4_posterior", f"imputer_avg{K}_pred", S4_STEPS, "-1", "bacc", 79.65, 2),
            ("one-step K=8, C2, vision: BAcc", "clf2", "miss_v", "S6_onestep", f"onestep_t{t0}_avg{K}_pred", "1", str(t0), "bacc", 78.79, 2)):
        sc = R.score("mosei", clf, stage, meth, cond, steps=steps, t_start=ts)
        rep.check(sec, f"S6 MOSEI {label}", None if sc is None else same(sc[field], exp, nd),
                  "" if sc is None else f"got {sc[field]:.2f}, paper {exp}")
    # full chain keeps the best C2 BAcc among all Table III rows with vision missing
    rows = s6_rows()
    vb = [R.score("mosei", "clf2", stg, mth, "miss_v", steps=sp, t_start=tt) for _, _, (stg, mth, sp, tt), _ in rows]
    vb = [(lab, v["bacc"]) for (lab, _, _, _), v in zip(rows, vb) if v is not None]
    if vb:
        best = max(vb, key=lambda x: x[1])
        rep.check(sec, "S6 MOSEI vision: full chain has the best C2 BAcc in Table III", best[0] == "Full chain",
                  f"best {best[0]} {best[1]:.2f}")
    for label, clf, cond, bpre, field, exp, nd in (
            ("C1 text one-step vs MLP: dBAcc", "mvcf", "miss_t", "S0_masks/mlp", "d_bacc", -6.30, 2),
            ("C2 text one-step vs MLP: dBAcc", "clf2", "miss_t", "S0_masks/mlp", "d_bacc", -7.28, 2),
            ("C2 vision one-step vs full chain: dBAcc", "clf2", "miss_v", f"S4_posterior/imputer_avg{K}_pred", "d_bacc", -0.86, 2),
            ("C2 vision one-step vs full chain: p", "clf2", "miss_v", f"S4_posterior/imputer_avg{K}_pred", "p_bacc", 0.004, 3)):
        r = R.stat("onestep", "mosei", clf, cond, "", f"S6_onestep/onestep_t{t0}_avg{K}_pred", bpre)
        v = None
        if r is not None:
            try:
                v = float(r[field])
            except (TypeError, ValueError, KeyError):
                v = None
        rep.check(sec, f"S6 MOSEI {label}", None if v is None else same(v, exp, nd),
                  "" if v is None else f"got {v:.4f}, paper {exp}")
    for clf in CLFS:
        r = R.stat("onestep", "mosei", clf, "miss_t", "", f"S6_onestep/onestep_t{t0}_avg{K}_pred", "S0_masks/mlp")
        ok = None
        if r is not None:
            try:
                ok = float(r["p_bacc"]) < 0.001
            except (TypeError, ValueError, KeyError):
                ok = None
        rep.check(sec, f"S6 MOSEI {clf} text one-step vs MLP: BAcc p below 0.001", ok, "" if r is None else r.get("p_bacc", ""))
    # cost: read-out adds about 4 ms to the complete-input path and costs about a fifth of the K = 8 chain
    for ds in DATASETS:
        one = R.row_mean("latency_ms", ds, "mvcf", "S3_latency", f"onestep_t{t0}_k1", "miss_t", steps="1", t_start=str(t0))
        onek = R.row_mean("latency_ms", ds, "mvcf", "S3_latency", f"onestep_t{t0}_avg{K}_pred", "miss_t", steps="1", t_start=str(t0))
        clean = R.row_mean("latency_ms", ds, "mvcf", "S3_latency", "clean_path", "clean")
        chain = R.row_mean("latency_ms", ds, "mvcf", "S3_latency", f"imputer_avg{K}_pred", "miss_t", steps=S4_STEPS, t_start="-1")
        if None in (one, onek, clean, chain):
            rep.check(sec, f"latency {ds}: read-out adds about 4 ms, about a fifth of the K=8 chain", None, "rows missing")
            continue
        rep.check(sec, f"latency {ds}: read-out adds about 4 ms", same(one - clean, 4, 0), f"{one - clean:.2f} ms")
        rep.check(sec, f"latency {ds}: K=8 read-out about a fifth of the K=8 chain", 0.17 <= onek / chain <= 0.23,
                  f"{onek:.2f} / {chain:.2f} = {onek / chain:.3f}")
    # Section V-C: on CMU-MOSI the implied mean of seed 42 rises by 0.12 for text and vision
    for st, cond in (("text", "miss_t"), ("vision", "miss_v")):
        d10 = decompose(R.mse_ratio("mosi", cond, st, f"imputer_k{K}_single", steps="10", runs=[0]),
                        R.mse_ratio("mosi", cond, st, f"imputer_avg{K}_lat", steps="10", runs=[0]))
        d50 = decompose(R.mse_ratio("mosi", cond, st, f"imputer_k{K}_single", steps="50", runs=[0]),
                        R.mse_ratio("mosi", cond, st, f"imputer_avg{K}_lat", steps="50", runs=[0]))
        rep.check(sec, f"MOSI {st}: implied mean rises by 0.12 from 10 to 50 steps (run 0)",
                  None if (d10 is None or d50 is None) else same(d50["mu"] - d10["mu"], 0.12, 2),
                  "" if (d10 is None or d50 is None) else f"{d50['mu'] - d10['mu']:+.3f}")
    # limitations: the best text reconstruction reaches R2 = 0.17 (CMU-MOSEI)
    cands = [R.r2("mosei", "miss_t", "text", m, steps=sp) for m, sp in
             (("knn", ""), ("mlp", ""), (f"imputer_avg{K}_lat", S4_STEPS), (f"chain_t{ct}_avg{K}_lat", S4_STEPS))
             + tuple((f"onestep_t{t}_avg{K}_lat", "1") for t in S6_TSTARS) + ((f"onestep_t{t0}_k1", "1"),)]
    cands = [c for c in cands if c is not None]
    rep.check(sec, "best text R2 on CMU-MOSEI is 0.17", None if not cands else same(max(cands), 0.17, 2),
              "" if not cands else f"{max(cands):+.3f}")


def write_numbers(rep, gen):
    lines = ["% generated by make_figures.py on " + time.strftime("%Y-%m-%d %H:%M"),
             "% Used in main.tex through \\gen{<name>}. Re-run the script to refresh."]
    for k, v in rep.macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (gen / "numbers.tex").write_text("\n".join(lines) + "\n")


def write_report(rep, gen, runs):
    head = ["# LDI-MSA paper: generated numbers and checks", "",
            f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from {runs}.", ""]
    n = {s: sum(1 for c in rep.checks if c[2] == s) for s in ("PASS", "FAIL", "MISSING")}
    tail = ["", "## Check list", "",
            f"PASS {n['PASS']}, FAIL {n['FAIL']}, MISSING {n['MISSING']} "
            "(MISSING = the rows are not in the run folder yet).", "",
            "| section | item | status | detail |", "|---|---|---|---|"]
    for sec, item, status, detail in rep.checks:
        tail.append(f"| {sec} | {item} | {status} | {detail} |")
    if rep.failures:
        tail += ["", "## Steps that failed", ""]
        for name, tb in rep.failures:
            tail += [f"### {name}", "", "```", tb, "```", ""]
    (gen / "report.md").write_text("\n".join(head + rep.lines + tail) + "\n")
    return n


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=None, help="journal_runs folder (default: $LDI_DRIVE/ldi_workspace/journal_runs)")
    ap.add_argument("--paper", default=None, help="Overleaf folder; figures/ and generated/ are written there")
    ap.add_argument("--boot", type=int, default=BOOT, help="bootstrap resamples (default 5000, as in run_experiments.py)")
    args = ap.parse_args()

    runs = Path(args.runs).expanduser() if args.runs else detect_runs()
    if runs is None or not (runs / "results.csv").exists():
        sys.exit("results.csv not found; pass --runs /path/to/ldi_workspace/journal_runs")
    paper = Path(args.paper).expanduser() if args.paper else Path(__file__).resolve().parent / "paper_generated"
    figs, gen = paper / "figures", paper / "generated"
    figs.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)
    print(f"run folder : {runs}\npaper folder: {paper}")

    R = Runs(runs)
    rep = Report()
    B = Boot(args.boot)
    plt = setup_mpl()
    print(f"results.csv: {sum(len(g) for g in R.groups.values())} rows, latent_mse.csv: "
          f"{sum(len(g) for g in R.mse.values())} rows, stats.csv: {len(R.stats)} rows")

    jobs = [("frame-loss figure CMU-MOSEI", lambda: frameloss_figure(R, rep, plt, figs, gen, "mosei")),
            ("one-step table CMU-MOSEI", lambda: onestep_table(R, rep, gen, "mosei")),
            ("direct tests", lambda: direct_tests(R, rep, B)),
            ("step-count check", lambda: steps_check(R, rep, B)),
            ("latency", lambda: latency_macros(R, rep)),
            ("paper-number check", lambda: paper_number_check(R, rep)),
            ("claims check", lambda: claims_check(R, rep)),
            ("paper claim checks", lambda: paper_claim_checks(R, rep))]
    for name, fn in jobs:
        t0 = time.time()
        try:
            fn()
            print(f"  [ok] {name} ({time.time() - t0:.1f} s)")
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            rep.failures.append((name, tb))
            print(f"  [FAILED] {name}\n{tb}")
    write_numbers(rep, gen)
    n = write_report(rep, gen, runs)
    print(f"\nmacros: {len(rep.macros)} -> {gen / 'numbers.tex'}")
    print(f"checks: PASS {n['PASS']}, FAIL {n['FAIL']}, MISSING {n['MISSING']} -> {gen / 'report.md'}")
    for sec, item, status, detail in rep.checks:
        if status == "FAIL":
            print(f"  FAIL  [{sec}] {item}: {detail}")
    if rep.failures:
        print(f"{len(rep.failures)} step(s) failed; see the end of report.md")


if __name__ == "__main__":
    main()
