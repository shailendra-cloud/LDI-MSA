"""
Loss functions for MVCF.

Implements (paper Eq. 17-21):
    - HSIC: Hilbert-Schmidt Independence Criterion (Eq. 17)
    - L_diff: difference loss using HSIC (Eq. 18)
    - L_bin: per-modality classification loss (Eq. 5-6, used as L_bin)
    - L_recon: reconstruction loss (Eq. 19)
    - L_task: regression MSE for sentiment intensity (Eq. 21)
    - Total: L = L_task + alpha * L_diff + beta * L_bin + gamma * L_recon
            (Eq. 20)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def hsic(x: torch.Tensor, y: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    Hilbert-Schmidt Independence Criterion with linear kernels (Eq. 17).

    Args:
        x, y: tensors of shape (n, d).
        normalize: if True, L2-normalize features before computing kernels.
            This keeps HSIC at a sane scale (otherwise it explodes with
            high-dim unnormalized features and dominates the total loss).
            MISA and most reproducible implementations normalize.

    Returns:
        Scalar HSIC value. Higher => stronger dependence.
    """
    if normalize:
        x = F.normalize(x, p=2, dim=1)
        y = F.normalize(y, p=2, dim=1)

    n = x.size(0)
    device = x.device

    # Centering matrix H = I - (1/n) e e^T
    H = torch.eye(n, device=device) - (1.0 / n) * torch.ones(n, n, device=device)

    # Linear kernels (inner-product kernel as in paper refs [22], [49])
    Kx = x @ x.T
    Ky = y @ y.T

    return torch.trace(H @ Kx @ H @ Ky) / max((n - 1) ** 2, 1)


def difference_loss(Hp: dict, Hs: dict, Z: dict,
                    mode: str = "misa") -> torch.Tensor:
    """
    L_diff (Eq. 18 in the paper).

    The paper's Eq. 18 is internally inconsistent with its text:
        Formula:  L_diff = (1/3) sum [1/HSIC(Hp_m1, Hp_m2) + 1/HSIC(Z_m1, Z_m2)]
        Text:     "specific semantics independently ... strengthening the
                   commonality of the common"
    The text wants private features to be INDEPENDENT (minimize HSIC) and
    invariant features to be SIMILAR (maximize HSIC). The formula's 1/HSIC
    on the private term actually MAXIMIZES private-pair dependence, which
    contradicts the text.

    Two interpretations:
      'misa'  -- MISA-style: minimize HSIC between private and shared
                 features of the SAME modality. Well-established,
                 reproducible, semantically sound. Recommended default.
      'paper' -- Literal paper formula: minimize 1/HSIC for both terms.
                 May be unstable; provided for fidelity to Eq. 18.
    """
    if mode == "misa":
        # Per modality: push private and shared apart
        total = 0.0
        for m in ("t", "a", "v"):
            total = total + hsic(Hp[m], Hs[m])
        return total / 3.0

    elif mode == "paper":
        eps = 1e-6
        pairs = [("a", "v"), ("a", "t"), ("v", "t")]
        total = 0.0
        for m1, m2 in pairs:
            total = total + 1.0 / (hsic(Hp[m1], Hp[m2]) + eps)
            total = total + 1.0 / (hsic(Z[m1], Z[m2]) + eps)
        return total / (2 * len(pairs))

    else:
        raise ValueError(f"Unknown difference_loss mode: {mode}")


def binary_loss(yp_logits: dict, y_true: torch.Tensor, num_bins: int = 3) -> torch.Tensor:
    """
    L_bin (Eq. 5-6).

    Per-modality auxiliary classification using MSE between softmax probs and
    one-hot ground truth. For continuous sentiment scores, we bin into
    {negative, neutral, positive} = {0, 1, 2}.

    Args:
        yp_logits: dict of (B, num_bins) logits per modality.
        y_true: (B,) continuous sentiment scores in [-3, 3].
        num_bins: 3 for {neg, neu, pos}.
    """
    # Bin continuous scores -> categorical
    # Threshold at -0.5 and +0.5 (loose neutral band). Adjust per dataset.
    bins = torch.zeros_like(y_true, dtype=torch.long)
    bins[y_true > 0.5] = 2
    bins[(y_true >= -0.5) & (y_true <= 0.5)] = 1
    bins[y_true < -0.5] = 0

    one_hot = F.one_hot(bins, num_classes=num_bins).float()

    total = 0.0
    for m in ("t", "a", "v"):
        probs = F.softmax(yp_logits[m], dim=-1)
        total = total + F.mse_loss(probs, one_hot)
    return total / 3.0


def reconstruction_loss(u_target: dict, zeta_pre: dict) -> torch.Tensor:
    """
    L_recon (Eq. 19).

    Reconstructs the projected input features u_m from the per-modality fused
    features zeta_m (pre-transformer in CMF). Both live in hidden_dim space.
    """
    total = 0.0
    for m in ("t", "a", "v"):
        d_k = u_target[m].size(-1)
        diff = u_target[m] - zeta_pre[m]
        # (1/d_k) * ||u_m - zeta_m||^2 averaged over batch
        total = total + (diff.pow(2).sum(dim=-1) / d_k).mean()
    return total / 3.0


def task_loss(pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """L_task: MSE regression for sentiment intensity (Eq. 21)."""
    return F.mse_loss(pred, y_true)


class MVCFLoss(nn.Module):
    """
    Total loss assembler.

    L = L_task + alpha * L_diff + beta * L_bin + gamma * L_recon  (Eq. 20)

    Default alpha/beta/gamma from paper Section IV-C:
        MOSI:  (1.0, 0.4, 0.8)
        MOSEI: (0.3, 0.5, 0.2)
    """

    def __init__(self, alpha: float = 1.0, beta: float = 0.4, gamma: float = 0.8,
                 num_bins: int = 3, diff_mode: str = "misa"):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.num_bins = num_bins
        self.diff_mode = diff_mode

    def forward(self, outputs: dict, y_true: torch.Tensor) -> dict:
        L_task = task_loss(outputs["pred"], y_true)
        L_diff = difference_loss(
            outputs["Hp"], outputs["Hs"], outputs["Z"], mode=self.diff_mode
        )
        L_bin = binary_loss(outputs["yp_logits"], y_true, self.num_bins)
        L_recon = reconstruction_loss(outputs["u_target"], outputs["zeta_pre"])

        total = L_task + self.alpha * L_diff + self.beta * L_bin + self.gamma * L_recon
        return {
            "total": total,
            "task": L_task.detach(),
            "diff": L_diff.detach(),
            "bin": L_bin.detach(),
            "recon": L_recon.detach(),
        }
