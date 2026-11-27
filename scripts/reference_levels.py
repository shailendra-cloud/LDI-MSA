"""
reference_levels.py -- Acc-2, BAcc and pos (in %) of the complete-input rows of Table I.

Uses the result files of run_experiments.py and the scoring code of make_figures.py, so
the numbers match the rest of Table I.

    python reference_levels.py --runs /path/to/journal_runs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as F  # noqa: E402

ROWS = [("Complete, raw", "raw_input"), ("Complete, round trip", "ae_roundtrip")]
COLS = [("mosei", "mvcf"), ("mosei", "clf2"), ("mosi", "mvcf"), ("mosi", "clf2")]
EXPECT_ACC = {("raw_input", "mosei", "mvcf"): 82.55, ("raw_input", "mosei", "clf2"): 80.00,
              ("raw_input", "mosi", "mvcf"): 78.43, ("raw_input", "mosi", "clf2"): 75.36,
              ("ae_roundtrip", "mosei", "mvcf"): 82.21, ("ae_roundtrip", "mosei", "clf2"): 79.46,
              ("ae_roundtrip", "mosi", "mvcf"): 77.26, ("ae_roundtrip", "mosi", "clf2"): 76.97}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="journal_runs folder (default: auto-detect)")
    args = ap.parse_args()
    runs = Path(args.runs).expanduser() if args.runs else F.detect_runs()
    if runs is None or not (runs / "results.csv").exists():
        sys.exit("results.csv not found; pass --runs /path/to/ldi_workspace/journal_runs")
    R = F.Runs(runs)
    print(f"run folder: {runs}\n")
    ok = True
    for label, method in ROWS:
        cells = []
        for ds, clf in COLS:
            s = R.score(ds, clf, "S0_reference", method, "clean")
            if s is None:
                print(f"  missing predictions for {label} / {ds} / {clf}")
                cells += ["--", "--", "--"]
                ok = False
                continue
            exp = EXPECT_ACC[(method, ds, clf)]
            if abs(round(s["acc"], 2) - exp) > 0.005:
                print(f"  CHECK: {label} {ds} {clf} Acc-2 {s['acc']:.2f} differs from paper {exp:.2f}")
                ok = False
            cells += [f"{s['acc']:.2f}", f"{s['bacc']:.2f}", f"{s['pos']:.1f}"]
        print(label + " & " + " & ".join(cells) + r" \\")
    print("\nAcc-2 values match the paper." if ok else "\nSee the CHECK lines above.")


if __name__ == "__main__":
    main()
