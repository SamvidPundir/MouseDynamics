"""
model.py

Lightweight encoder-only Transformer for human-vs-bot mouse trajectory
classification (Track A: feature-engineered input, not raw deltas).

  input features (B, T, F)         input aux (B, A)
         |                                |
   Linear projection                aux MLP
         |                                |
   + Time2Vec(cumulative dt)              |
         |                                |
  prepend learnable [CLS] token           |
         |                                |
  TransformerEncoder (pre-norm)           |
         |                                |
  take CLS output  ---------------- concat
                       |
                    MLP head
                       |
                    logit (sigmoid -> P(bot))

Kept small on purpose: ~11 input channels describing motion, not language,
so a 4-layer / 64-128 dim model is already generous for realistic labeled
dataset sizes. Going much bigger risks overfitting without a clear upside.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Time2Vec(nn.Module):
    """
    Time-aware positional encoding: takes the actual elapsed time since the
    start of the window (not just the integer position index), so irregular
    sampling (variable dt between mouse events) is represented directly
    rather than assumed uniform, as plain sinusoidal-by-index PE would.
    One linear channel + (d_model - 1) learned periodic (sin) channels.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.w0 = nn.Parameter(torch.randn(1) * 0.1)
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(d_model - 1) * 0.1)
        self.b = nn.Parameter(torch.zeros(d_model - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B, T) elapsed seconds since window start -> (B, T, d_model)
        t = t.unsqueeze(-1)
        linear = self.w0 * t + self.b0
        periodic = torch.sin(t * self.w + self.b)
        return torch.cat([linear, periodic], dim=-1)


class TrajectoryTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        aux_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        aux_hidden: int = 32,
    ):
        super().__init__()
        self.d_model = d_model

        self.input_proj = nn.Linear(n_features, d_model)
        self.time2vec = Time2Vec(d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.encoder_norm = nn.LayerNorm(d_model)

        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, aux_hidden), nn.GELU(), nn.Dropout(dropout),
        )

        self.head = nn.Sequential(
            nn.Linear(d_model + aux_hidden, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        features: torch.Tensor,      # (B, T, F)
        dt_cum: torch.Tensor,        # (B, T)
        padding_mask: torch.Tensor,  # (B, T) bool, True = pad
        aux: torch.Tensor,           # (B, A)
    ) -> torch.Tensor:
        B = features.size(0)

        x = self.input_proj(features) + self.time2vec(dt_cum)  # (B, T, d_model)

        cls = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, T+1, d_model)
        cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=features.device)
        full_mask = torch.cat([cls_pad, padding_mask], dim=1)  # (B, T+1)

        encoded = self.encoder(x, src_key_padding_mask=full_mask)
        pooled = self.encoder_norm(encoded[:, 0, :])  # CLS token output, (B, d_model)

        aux_emb = self.aux_mlp(aux)  # (B, aux_hidden)
        combined = torch.cat([pooled, aux_emb], dim=-1)
        logit = self.head(combined).squeeze(-1)  # (B,)
        return logit
