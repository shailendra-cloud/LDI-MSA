Result tables of the run behind the paper (written by `scripts/run_experiments.py` and `scripts/frameloss_r2.py`):

* `results.csv`: one row per dataset, classifier, stage, method, condition and run (Acc-2, MAE, latency)
* `latent_mse.csv`: latent error and R2 of the lost entries
* `stats.csv`: paired bootstrap intervals and Holm-adjusted p values

Balanced accuracy and the share of non-negative predictions are computed from the per-item predictions (`journal_runs/preds/`), which are too large for this repository.
