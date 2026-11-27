"""
Randomized Dependence Coefficient (RDC).

Reference: López-Paz, Hennig, Schölkopf. "The Randomized Dependence Coefficient."
NeurIPS 2013. (Reference [46] in MVCF paper.)

RDC is a non-parametric measure of nonlinear dependence between two random
variables, computed in four steps:
    1. Copula transform (empirical CDF, makes each feature uniform on [0,1])
    2. Augment with bias term
    3. Random nonlinear projections (sin of random linear combinations)
    4. Canonical Correlation Analysis -- largest canonical correlation

Used in MVCF's Global Union Module (Eq. 8-11) as a parameter-free measure
of cross-modal correlation. Treated as a *scalar weight* in the forward pass
with no gradient flow through it.
"""
import torch


def empirical_cdf(x: torch.Tensor) -> torch.Tensor:
    """
    Copula transform: rank-based empirical CDF along the batch dimension.

    Args:
        x: tensor of shape (n, d). n samples, d features.

    Returns:
        Tensor of same shape with each column rank-transformed to (0, 1).
    """
    n = x.size(0)
    # argsort().argsort() gives ranks 0..n-1
    ranks = x.argsort(dim=0).argsort(dim=0).float()
    # Scale to (0, 1), shifted to avoid 0 and 1 exactly
    return (ranks + 1.0) / (n + 1.0)


def rdc(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int = 20,
    s: float = 1.0 / 6.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Randomized Dependence Coefficient between x and y.

    Args:
        x: tensor of shape (n, dx).
        y: tensor of shape (n, dy).
        k: number of random projections.
        s: scale of random projection weights (paper uses 1/6).
        eps: ridge for numerical stability in covariance matrices.

    Returns:
        Scalar tensor in [0, 1] representing dependence strength.
        0 iff x and y are independent.

    Notes:
        - Output is detached from autograd (this function is meant to be
          used inside torch.no_grad()).
        - For batches with very few samples (< k), RDC becomes unstable.
          We clip to [0, 1] to ensure safe downstream multiplication.
    """
    n = x.size(0)
    device = x.device
    dtype = x.dtype

    # Step 1: Copula transform
    x_cop = empirical_cdf(x)
    y_cop = empirical_cdf(y)

    # Step 2: Augment with bias column of ones
    ones = torch.ones(n, 1, device=device, dtype=dtype)
    x_aug = torch.cat([x_cop, ones], dim=1)  # (n, dx + 1)
    y_aug = torch.cat([y_cop, ones], dim=1)  # (n, dy + 1)

    # Step 3: Random Gaussian projections + sin nonlinearity
    Wx = torch.randn(x_aug.size(1), k, device=device, dtype=dtype) * s
    Wy = torch.randn(y_aug.size(1), k, device=device, dtype=dtype) * s
    phi_x = torch.sin(x_aug @ Wx)  # (n, k)
    phi_y = torch.sin(y_aug @ Wy)  # (n, k)

    # Step 4: CCA -- largest canonical correlation
    # Center the projections
    phi_x = phi_x - phi_x.mean(dim=0, keepdim=True)
    phi_y = phi_y - phi_y.mean(dim=0, keepdim=True)

    # Sample covariance matrices (with ridge for stability)
    eye_k = torch.eye(k, device=device, dtype=dtype)
    Cxx = (phi_x.T @ phi_x) / max(n - 1, 1) + eps * eye_k
    Cyy = (phi_y.T @ phi_y) / max(n - 1, 1) + eps * eye_k
    Cxy = (phi_x.T @ phi_y) / max(n - 1, 1)

    try:
        # Whitening via Cholesky:
        # Largest canonical correlation = largest singular value of
        # Lx^{-1} Cxy Ly^{-T}, where Cxx = Lx Lx^T, Cyy = Ly Ly^T.
        Lx = torch.linalg.cholesky(Cxx)
        Ly = torch.linalg.cholesky(Cyy)
        Lx_inv = torch.linalg.solve_triangular(Lx, eye_k, upper=False)
        Ly_inv = torch.linalg.solve_triangular(Ly, eye_k, upper=False)
        T = Lx_inv @ Cxy @ Ly_inv.T
        # Top singular value of T
        rdc_value = torch.linalg.svdvals(T)[0]
    except Exception:
        # Fallback for singular matrices (e.g., tiny batches)
        rdc_value = torch.tensor(0.0, device=device, dtype=dtype)

    # Clamp to valid range
    return rdc_value.clamp(0.0, 1.0)
