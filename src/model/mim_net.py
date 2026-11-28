from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Time2Vec(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_w = nn.Parameter(torch.randn(1) * 0.1)
        self.linear_b = nn.Parameter(torch.zeros(1))
        self.periodic_w = nn.Parameter(torch.randn(dim - 1) * 0.1)
        self.periodic_b = nn.Parameter(torch.zeros(dim - 1))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        time = time.unsqueeze(-1)
        linear = self.linear_w * time + self.linear_b
        periodic = torch.sin(time * self.periodic_w + self.periodic_b)
        return torch.cat([linear, periodic], dim=-1)


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, sequence: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(sequence).squeeze(-1)
        scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(sequence * weights.unsqueeze(-1), dim=1)


FUSIONS = ("gated", "concat", "raw", "engineered")
TIME_ENCODINGS = ("time2vec", "index", "none")


def index_positional_encoding(length: int, dim: int, device, dtype) -> torch.Tensor:
    """Fixed sinusoidal encoding of the event index (order only, no timestamps)."""
    position = torch.arange(length, device=device, dtype=dtype)[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-torch.log(torch.tensor(10000.0)) / dim))
    encoding = torch.zeros(length, dim, device=device, dtype=dtype)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency[: dim // 2])
    return encoding


class SequenceViewEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        use_cls: bool = True,
        time_encoding: str = "time2vec",
    ):
        super().__init__()
        if time_encoding not in TIME_ENCODINGS:
            raise ValueError(f"time_encoding must be one of {TIME_ENCODINGS}")
        self.use_cls = use_cls
        self.time_encoding = time_encoding
        self.input_proj = nn.Linear(input_dim, d_model)
        if time_encoding == "time2vec":
            self.time2vec = Time2Vec(d_model)
        if use_cls:
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.attention_pool = AttentionPool(d_model)
        self.output_proj = nn.Sequential(
            nn.Linear((3 if use_cls else 2) * d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, values: torch.Tensor, time: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        encoded_input = self.input_proj(values)
        if self.time_encoding == "time2vec":
            encoded_input = encoded_input + self.time2vec(time)
        elif self.time_encoding == "index":
            encoded_input = encoded_input + index_positional_encoding(
                values.shape[1], encoded_input.shape[-1], values.device, encoded_input.dtype)
        batch_size = values.shape[0]
        if self.use_cls:
            cls = self.cls_token.expand(batch_size, 1, -1)
            sequence = torch.cat([cls, encoded_input], dim=1)
            cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=values.device)
            full_mask = torch.cat([cls_mask, padding_mask], dim=1)
        else:
            sequence, full_mask = encoded_input, padding_mask
        encoded = self.norm(self.encoder(sequence, src_key_padding_mask=full_mask))

        valid_sequence = encoded[:, 1:] if self.use_cls else encoded
        valid_count = (~padding_mask).sum(dim=1, keepdim=True).clamp_min(1)
        mean_vector = (valid_sequence.masked_fill(padding_mask.unsqueeze(-1), 0.0).sum(dim=1)
                       / valid_count)
        attention_vector = self.attention_pool(valid_sequence, padding_mask)
        pooled = [mean_vector, attention_vector]
        if self.use_cls:
            pooled.insert(0, encoded[:, 0])
        return self.output_proj(torch.cat(pooled, dim=-1))


class MIMNet(nn.Module):
    """Multi-view raw-motion and engineered-feature trajectory classifier."""

    def __init__(
        self,
        engineered_dim: int,
        aux_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        embedding_dim: int = 64,
        use_aux: bool = True,
        fusion: str = "gated",
        use_cls: bool = True,
        view_dropout: float = 0.0,
        time_encoding: str = "time2vec",
        use_position: bool = True,
        engineered_position_indices: tuple[int, ...] = (),
    ):
        """fusion: "gated" (default), "concat", "raw" (raw encoder only) or
        "engineered" (engineered encoder only). use_cls toggles the CLS token
        in both encoders. view_dropout (training only, two-view fusions): per
        sample, with probability view_dropout/2 each, the raw or the engineered
        view is dropped so each encoder must also work alone (modality
        dropout). time_encoding: "time2vec" (default), "index" (sinusoidal
        event-index encoding: order but no timestamps) or "none". use_position
        False drops absolute x/y from the raw view and the engineered columns
        listed in engineered_position_indices. Defaults reproduce the original
        architecture."""
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}")
        if not 0.0 <= view_dropout < 1.0:
            raise ValueError("view_dropout must be in [0, 1)")
        if not use_position and not engineered_position_indices and fusion != "raw":
            raise ValueError("use_position=False needs engineered_position_indices")
        self.aux_dim = aux_dim
        self.d_model = d_model
        self.use_aux = use_aux
        self.fusion = fusion
        self.view_dropout = view_dropout
        self.use_position = use_position
        kept = [i for i in range(engineered_dim) if use_position or i not in set(engineered_position_indices)]
        self.register_buffer("engineered_keep", torch.tensor(kept, dtype=torch.long), persistent=False)
        encoder_args = dict(d_model=d_model, nhead=nhead, num_layers=num_layers,
                            dim_feedforward=dim_feedforward, dropout=dropout, use_cls=use_cls,
                            time_encoding=time_encoding)
        if fusion != "engineered":
            self.raw_encoder = SequenceViewEncoder(input_dim=7 if use_position else 5, **encoder_args)
        if fusion != "raw":
            self.engineered_encoder = SequenceViewEncoder(input_dim=len(kept), **encoder_args)
        if fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        elif fusion == "concat":
            self.concat_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU())
        self.aux_encoder = nn.Sequential(
            nn.Linear(aux_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.embedding_head = nn.Sequential(
            nn.Linear(d_model + d_model // 2, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _raw_motion_features(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xy = raw[..., :2]
        time = raw[..., 2].clamp_min(0.0)
        delta_xy = torch.zeros_like(xy)
        delta_xy[:, 1:] = xy[:, 1:] - xy[:, :-1]
        delta_time = torch.zeros_like(time)
        delta_time[:, 1:] = (time[:, 1:] - time[:, :-1]).clamp_min(1e-4)
        if raw.shape[1] > 1:
            delta_time[:, 0] = delta_time[:, 1]
        else:
            delta_time[:, 0] = 1e-3

        speed = torch.linalg.vector_norm(delta_xy, dim=-1) / delta_time
        acceleration = torch.zeros_like(speed)
        if raw.shape[1] > 1:
            acceleration[:, 1:] = (speed[:, 1:] - speed[:, :-1]) / delta_time[:, 1:]
        motion = torch.cat(
            [
                xy,
                delta_xy,
                torch.log1p(delta_time).unsqueeze(-1),
                torch.log1p(speed).unsqueeze(-1),
                torch.log1p(acceleration.abs()).unsqueeze(-1),
            ],
            dim=-1,
        )
        return torch.nan_to_num(motion, nan=0.0, posinf=0.0, neginf=0.0), time

    def forward(
        self,
        raw: torch.Tensor,
        engineered: torch.Tensor,
        dt_cum: torch.Tensor,
        padding_mask: torch.Tensor,
        aux: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raw_view = engineered_view = gate = None
        if self.fusion != "engineered":
            raw_motion, raw_time = self._raw_motion_features(raw)
            if not self.use_position:
                raw_motion = raw_motion[..., 2:]  # drop absolute x, y; keep dx, dy, dt, speed, accel
            raw_view = self.raw_encoder(raw_motion, raw_time, padding_mask)
        if self.fusion != "raw":
            if not self.use_position:
                engineered = engineered.index_select(-1, self.engineered_keep)
            engineered_view = self.engineered_encoder(engineered, dt_cum, padding_mask)

        drop_raw = drop_engineered = None
        if self.training and self.view_dropout > 0 and self.fusion in ("gated", "concat"):
            draw = torch.rand(raw_view.shape[0], 1, device=raw_view.device)
            drop_raw = draw < self.view_dropout / 2
            drop_engineered = (draw >= self.view_dropout / 2) & (draw < self.view_dropout)

        if self.fusion == "gated":
            gate = self.gate(torch.cat([raw_view, engineered_view], dim=-1))
            fused = gate * raw_view + (1.0 - gate) * engineered_view
            if drop_raw is not None:
                fused = torch.where(drop_raw, engineered_view, torch.where(drop_engineered, raw_view, fused))
        elif self.fusion == "concat":
            if drop_raw is not None:
                raw_view = raw_view.masked_fill(drop_raw, 0.0)
                engineered_view = engineered_view.masked_fill(drop_engineered, 0.0)
            fused = self.concat_proj(torch.cat([raw_view, engineered_view], dim=-1))
        else:
            fused = raw_view if self.fusion == "raw" else engineered_view
        raw_view = fused  # dtype/device reference below

        if self.use_aux:
            if aux.shape[-1] < self.aux_dim:
                raise ValueError(f"Expected at least {self.aux_dim} auxiliary inputs")
            aux_view = self.aux_encoder(aux[:, :self.aux_dim])
        else:
            aux_view = torch.zeros(
                aux.shape[0],
                self.d_model // 2,
                dtype=raw_view.dtype,
                device=raw_view.device,
            )

        embedding = F.normalize(
            self.embedding_head(torch.cat([fused, aux_view], dim=-1)), dim=-1,
        )
        logits = self.classifier(embedding).squeeze(-1)
        return {"logits": logits, "embedding": embedding, "gate": gate}


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    session_ids: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Contrast same-class examples from distinct sessions, excluding self-pairs."""
    embeddings = F.normalize(embeddings, dim=-1)
    logits = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)
    different_sessions = session_ids[:, None] != session_ids[None, :]
    valid = different_sessions & ~diagonal
    positive = (labels[:, None] == labels[None, :]) & valid

    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(logits.masked_fill(~valid, torch.finfo(logits.dtype).min), dim=1, keepdim=True)
    positive_count = positive.sum(dim=1)
    anchors = positive_count > 0
    if not torch.any(anchors):
        return embeddings.sum() * 0.0
    mean_positive_log_prob = (log_prob.masked_fill(~positive, 0.0).sum(dim=1) / positive_count.clamp_min(1))
    return -mean_positive_log_prob[anchors].mean()


def mimnet_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    session_ids: torch.Tensor,
    positive_weight: torch.Tensor | None = None,
    contrastive_weight: float = 0.1,
    temperature: float = 0.1,
) -> dict[str, torch.Tensor]:
    classification = F.binary_cross_entropy_with_logits(
        outputs["logits"], labels.float(), pos_weight=positive_weight,
    )
    contrastive = supervised_contrastive_loss(
        outputs["embedding"], labels, session_ids, temperature=temperature,
    )
    return {
        "loss": classification + contrastive_weight * contrastive,
        "classification": classification,
        "contrastive": contrastive,
    }
