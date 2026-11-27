"""
MVCF model architecture.

Reimplementation of:
    Zhi, Li, Wang, Chen. "A Multimodal Sentiment Analysis Approach Based on
    Multiview Cross-Modal Fusion." IEEE TCSS, Feb 2026.

Module map (paper equations in parentheses):
    StackedRNN  -- audio/visual feature extraction (Eq. 1-3)
    Encoder     -- two-layer MLP block used by LCM (private) and GUNM (shared)
                   (Fig. 3)
    LCM         -- Local Context Module: one-to-one per-modality features
                   (Eq. 4-5)
    GUNM        -- Global Union Module: one-to-all shared + invariant features
                   via RDC weighting (Eq. 7-11)
    LGA         -- Local-Global Alignment via cross-attention (Eq. 12-13)
    CMF         -- Cross-Modal Fusion via shared encoder + transformer
                   (Eq. 14-16)
    MVCF        -- top-level model wiring everything together
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdc import rdc


# ---------------------------------------------------------------------------
# Low-level feature extractor for audio/visual (Eq. 1-3, Fig. 2)
# ---------------------------------------------------------------------------
class StackedRNN(nn.Module):
    """
    Two stacked LSTMs whose final hidden states are concatenated.
    Output dimension is 2 * hidden_dim.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.rnn1 = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.rnn2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_dim)
        out1, (h1, _) = self.rnn1(x)
        out1 = self.dropout(out1)
        _, (h2, _) = self.rnn2(out1)
        # h1, h2: (1, B, hidden_dim) -> squeeze layer dim
        return torch.cat([h1.squeeze(0), h2.squeeze(0)], dim=-1)


# ---------------------------------------------------------------------------
# Encoder block: MLP -> Dropout -> Tanh -> LayerNorm -> MLP -> Dropout -> Tanh
# Used for both private (LCM) and shared (GUNM) encoders. (Fig. 3)
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.drop1 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.drop1(self.fc1(x)))
        h = self.norm(h)
        h = torch.tanh(self.drop2(self.fc2(h)))
        return h


# ---------------------------------------------------------------------------
# Local Context Module (LCM) -- Eq. 4-5
# Three independent private encoders + classification heads for L_bin.
# ---------------------------------------------------------------------------
class LCM(nn.Module):
    def __init__(
        self,
        input_dims: dict,
        hidden_dim: int,
        num_bins: int = 3,
        dropout: float = 0.2,
    ):
        """
        Args:
            input_dims: dict with keys 't', 'a', 'v' giving each modality's
                utterance-level feature dim entering the LCM.
            hidden_dim: shared latent dim d_k.
            num_bins: number of bins for the auxiliary classification head
                used in L_bin (Eq. 5-6). For MOSI/MOSEI we use {-1, 0, +1}.
        """
        super().__init__()
        self.encoders = nn.ModuleDict(
            {m: Encoder(input_dims[m], hidden_dim, dropout) for m in ("t", "a", "v")}
        )
        self.classifiers = nn.ModuleDict(
            {m: nn.Linear(hidden_dim, num_bins) for m in ("t", "a", "v")}
        )

    def forward(self, u: dict) -> tuple:
        """
        Args:
            u: dict with utterance-level features {'t': (B, d_t), 'a': ..., 'v': ...}.
        Returns:
            Hp: dict of private features, each (B, hidden_dim).
            yp_logits: dict of per-modality classification logits.
        """
        Hp, yp_logits = {}, {}
        for m in ("t", "a", "v"):
            Hp[m] = self.encoders[m](u[m])
            yp_logits[m] = self.classifiers[m](Hp[m])
        return Hp, yp_logits


# ---------------------------------------------------------------------------
# Global Union Module (GUNM) -- Eq. 7-11
# Shared encoder generates H^s_m; RDC computes pairwise correlation weights;
# correlation vector L_R re-scales H^s_m into invariant Z_m.
# ---------------------------------------------------------------------------
class GUNM(nn.Module):
    def __init__(
        self,
        input_dims: dict,
        hidden_dim: int,
        dropout: float = 0.2,
        k_rdc: int = 20,
        s_rdc: float = 1.0 / 6.0,
    ):
        super().__init__()
        # The paper's E_C shares parameters across modalities. Since modalities
        # have different input dims, we first project each to hidden_dim, then
        # apply a single shared two-layer encoder.
        self.input_proj = nn.ModuleDict(
            {m: nn.Linear(input_dims[m], hidden_dim) for m in ("t", "a", "v")}
        )
        self.shared_encoder = Encoder(hidden_dim, hidden_dim, dropout)
        self.k_rdc = k_rdc
        self.s_rdc = s_rdc

    def forward(self, u: dict) -> tuple:
        # Project to common dim, then shared encode (Eq. 7)
        Hs = {}
        for m in ("t", "a", "v"):
            Hs[m] = self.shared_encoder(self.input_proj[m](u[m]))

        # Pairwise RDC weights (Eq. 8-9). RDC is parameter-free; no gradient.
        with torch.no_grad():
            R = {}
            for m1, m2 in [("a", "v"), ("a", "t"), ("t", "v")]:
                r_val = rdc(Hs[m1].detach(), Hs[m2].detach(),
                            k=self.k_rdc, s=self.s_rdc)
                R[(m1, m2)] = torch.exp(r_val)
            # Eq. 10: per-modality correlation scores
            # Row order matches Eq. 11 multiplication [a, v, t]
            L_R = torch.stack(
                [
                    R[("a", "v")] + R[("a", "t")],  # for 'a'
                    R[("a", "v")] + R[("t", "v")],  # for 'v'
                    R[("t", "v")] + R[("a", "t")],  # for 't'
                ]
            )  # shape (3,)

        # Eq. 11: invariant features Z_m = L_R[m] * H^s_m
        Z = {
            "a": L_R[0] * Hs["a"],
            "v": L_R[1] * Hs["v"],
            "t": L_R[2] * Hs["t"],
        }
        return Hs, Z, L_R


# ---------------------------------------------------------------------------
# Local-Global Alignment (LGA) -- Eq. 12-13
# Cross-attention with Q from private (H^p), K/V from invariant (Z).
# Residual is on V (not Q), preserving invariant signal.
# ---------------------------------------------------------------------------
class LGA(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.WQ = nn.Linear(dim, dim, bias=False)
        self.WK = nn.Linear(dim, dim, bias=False)
        self.WV = nn.Linear(dim, dim, bias=False)
        self.scale = dim ** 0.5

    def forward(self, Hp: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        # Hp, Z: (B, dim). We treat each utterance as a sequence of length 1.
        Q = self.WQ(Hp).unsqueeze(1)  # (B, 1, dim)
        K = self.WK(Z).unsqueeze(1)
        V = self.WV(Z).unsqueeze(1)
        scores = (Q @ K.transpose(-2, -1)) / self.scale
        attn = F.softmax(scores, dim=-1)
        C = attn @ V + V
        return C.squeeze(1)  # (B, dim)


# ---------------------------------------------------------------------------
# Cross-Modal Fusion (CMF) -- Eq. 14-16
# Shared encoder per modality (theta_SF shared), then a small transformer over
# the three modality tokens.
# ---------------------------------------------------------------------------
class CMF(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Single shared encoder applied to each C_m (Eq. 14: zeta_m = E_SF(C_m))
        self.shared_fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, C: dict) -> tuple:
        # C: dict of (B, dim) per modality
        zeta = {m: self.shared_fc(C[m]) for m in ("a", "v", "t")}
        # Stack to (B, 3, dim) in fixed order [a, v, t] (Eq. 15)
        seq = torch.stack([zeta["a"], zeta["v"], zeta["t"]], dim=1)
        out = self.transformer(seq)  # (B, 3, dim)
        zeta_bar = {"a": out[:, 0], "v": out[:, 1], "t": out[:, 2]}
        zeta_concat = out.reshape(out.size(0), -1)  # (B, 3 * dim)
        return zeta_bar, zeta_concat, zeta  # zeta returned for L_recon target


# ---------------------------------------------------------------------------
# Top-level MVCF model
# ---------------------------------------------------------------------------
class MVCF(nn.Module):
    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 5,
        vision_dim: int = 20,
        audio_hidden: int = 16,
        vision_hidden: int = 16,
        hidden_dim: int = 128,
        num_bins: int = 3,
        num_heads: int = 1,
        num_layers: int = 1,
        dropout: float = 0.2,
        k_rdc: int = 20,
        s_rdc: float = 1.0 / 6.0,
        use_audio_rnn: bool = True,
        use_vision_rnn: bool = True,
    ):
        """
        Inputs assumed by forward():
            text:   (B, text_dim)               -- pre-pooled BERT [CLS] feature
            audio:  (B, T_a, audio_dim)         -- raw COVAREP frames
            vision: (B, T_v, vision_dim)        -- raw FACET / OpenFace frames

        If use_audio_rnn / use_vision_rnn is False, audio/vision are expected
        to already be utterance-level (B, audio_dim).
        """
        super().__init__()

        # Low-level extractors for audio / visual (Eq. 1-3)
        self.use_audio_rnn = use_audio_rnn
        self.use_vision_rnn = use_vision_rnn
        if use_audio_rnn:
            self.audio_rnn = StackedRNN(audio_dim, audio_hidden, dropout=dropout)
            a_out = 2 * audio_hidden
        else:
            a_out = audio_dim
        if use_vision_rnn:
            self.vision_rnn = StackedRNN(vision_dim, vision_hidden, dropout=dropout)
            v_out = 2 * vision_hidden
        else:
            v_out = vision_dim

        # After RNN/pooling, utterance-level dims:
        input_dims = {"t": text_dim, "a": a_out, "v": v_out}
        # We project u_m to hidden_dim once for L_recon target consistency.
        # LCM and GUNM internally project too; this proj is used as the recon
        # ground truth (Eq. 19 requires u_m and zeta_m in same space).
        self.recon_target_proj = nn.ModuleDict(
            {m: nn.Linear(input_dims[m], hidden_dim) for m in ("t", "a", "v")}
        )

        # Core modules
        self.lcm = LCM(input_dims, hidden_dim, num_bins=num_bins, dropout=dropout)
        self.gunm = GUNM(
            input_dims, hidden_dim, dropout=dropout, k_rdc=k_rdc, s_rdc=s_rdc
        )
        self.lga = nn.ModuleDict({m: LGA(hidden_dim) for m in ("t", "a", "v")})
        self.cmf = CMF(hidden_dim, num_heads=num_heads, num_layers=num_layers,
                       dropout=dropout)

        # Final regressor on concatenated fused features
        self.regressor = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
    ) -> dict:
        # Low-level extraction
        u_t = text  # already utterance-level
        u_a = self.audio_rnn(audio) if self.use_audio_rnn else audio
        u_v = self.vision_rnn(vision) if self.use_vision_rnn else vision
        u = {"t": u_t, "a": u_a, "v": u_v}

        # Reconstruction targets (project u_m to hidden_dim space)
        u_target = {m: self.recon_target_proj[m](u[m]) for m in ("t", "a", "v")}

        # LCM (private features + per-modality logits)
        Hp, yp_logits = self.lcm(u)
        # GUNM (shared + invariant features)
        Hs, Z, L_R = self.gunm(u)
        # LGA (cross-subspace attention per modality)
        C = {m: self.lga[m](Hp[m], Z[m]) for m in ("t", "a", "v")}
        # CMF (joint fusion)
        zeta_bar, zeta_concat, zeta_pre = self.cmf(C)
        # Final prediction
        pred = self.regressor(zeta_concat).squeeze(-1)  # (B,)

        return {
            "pred": pred,
            "Hp": Hp,
            "Hs": Hs,
            "Z": Z,
            "L_R": L_R,
            "C": C,
            "zeta_bar": zeta_bar,   # post-transformer per-modality fused
            "zeta_pre": zeta_pre,   # pre-transformer per-modality fused (recon)
            "yp_logits": yp_logits,
            "u_target": u_target,   # reconstruction targets
        }
