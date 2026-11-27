"""
Evaluation metrics for multimodal sentiment analysis.

Standard MOSI/MOSEI metrics following MISA [12] / MMSA convention:
    MAE   -- mean absolute error on continuous scores
    Corr  -- Pearson correlation between predicted and true
    Acc-7 -- 7-class accuracy by rounding to nearest integer in [-3, 3]
    Acc-3 -- 3-class accuracy {neg, neu, pos}
    Acc-2 -- binary accuracy. Two conventions exist:
             "non-negative/negative" excludes 0;
             "negative/positive" treats >= 0 as positive.
             Paper uses negative/positive (Acc-2-N0). We provide both.
    F1    -- macro F1 for Acc-2.
"""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compute_metrics(preds, truths, dataset: str = "mosi") -> dict:
    """
    Args:
        preds, truths: 1-D arrays of shape (N,) with continuous sentiment scores.
        dataset: 'mosi' | 'mosei'.

    Returns:
        dict of metric name -> float.
    """
    preds = _to_numpy(preds).reshape(-1)
    truths = _to_numpy(truths).reshape(-1)

    mae = float(np.mean(np.abs(preds - truths)))
    # Pearson correlation (guard against zero variance)
    if np.std(preds) > 1e-8 and np.std(truths) > 1e-8:
        corr = float(np.corrcoef(preds, truths)[0, 1])
    else:
        corr = 0.0

    out = {"MAE": mae, "Corr": corr}

    if dataset in ("mosi", "mosei"):
        # Clip to valid range
        preds_a7 = np.clip(np.round(preds), -3, 3).astype(int)
        truths_a7 = np.clip(np.round(truths), -3, 3).astype(int)
        out["Acc7"] = float(accuracy_score(truths_a7, preds_a7))

        # Acc-2: negative/positive (>= 0 is positive)
        preds_a2_pos = (preds >= 0).astype(int)
        truths_a2_pos = (truths >= 0).astype(int)
        out["Acc2"] = float(accuracy_score(truths_a2_pos, preds_a2_pos))
        out["F1"] = float(f1_score(truths_a2_pos, preds_a2_pos, average="weighted"))

        # Acc-2: non-negative/negative (exclude zeros)
        nz = truths != 0
        if nz.sum() > 0:
            preds_a2_nz = (preds[nz] > 0).astype(int)
            truths_a2_nz = (truths[nz] > 0).astype(int)
            out["Acc2_NZ"] = float(accuracy_score(truths_a2_nz, preds_a2_nz))
            out["F1_NZ"] = float(
                f1_score(truths_a2_nz, preds_a2_nz, average="weighted")
            )

    return out
