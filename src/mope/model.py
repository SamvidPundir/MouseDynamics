from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .features import EVENT_FEATURE_DIM, TARGET_DIM


def _normal_log_prob(target: torch.Tensor, mean: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    log_scale = log_scale.clamp(-5.0, 3.0)
    standardized = (target - mean) * torch.exp(-log_scale)
    return -0.5 * standardized.square() - log_scale - 0.5 * math.log(2.0 * math.pi)


def _mixture_log_prob(
    target_xy: torch.Tensor,
    logits: torch.Tensor,
    means: torch.Tensor,
    log_scales: torch.Tensor,
    correlations: torch.Tensor,
) -> torch.Tensor:
    scales = torch.exp(log_scales.clamp(-5.0, 3.0))
    rho = correlations.clamp(-0.95, 0.95)
    dx = (target_xy[:, None, 0] - means[..., 0]) / scales[..., 0]
    dy = (target_xy[:, None, 1] - means[..., 1]) / scales[..., 1]
    one_minus_rho_sq = (1.0 - rho.square()).clamp_min(1e-5)
    quadratic = (dx.square() + dy.square() - 2.0 * rho * dx * dy) / one_minus_rho_sq
    component_log_prob = (
        -math.log(2.0 * math.pi)
        - log_scales.clamp(-5.0, 3.0).sum(dim=-1)
        - 0.5 * torch.log(one_minus_rho_sq)
        - 0.5 * quadratic
    )
    return torch.logsumexp(F.log_softmax(logits, dim=-1) + component_log_prob, dim=-1)


def _mixture_moment_entropy(
    logits: torch.Tensor,
    means: torch.Tensor,
    log_scales: torch.Tensor,
    correlations: torch.Tensor,
) -> torch.Tensor:
    weights = F.softmax(logits, dim=-1)
    scales = torch.exp(log_scales.clamp(-5.0, 3.0))
    rho = correlations.clamp(-0.95, 0.95)
    mean = torch.sum(weights.unsqueeze(-1) * means, dim=1)
    centered = means - mean.unsqueeze(1)
    cov_xx = scales[..., 0].square() + centered[..., 0].square()
    cov_yy = scales[..., 1].square() + centered[..., 1].square()
    cov_xy = (
        rho * scales[..., 0] * scales[..., 1]
        + centered[..., 0] * centered[..., 1]
    )
    covariance_xx = torch.sum(weights * cov_xx, dim=1).clamp_min(1e-8)
    covariance_yy = torch.sum(weights * cov_yy, dim=1).clamp_min(1e-8)
    covariance_xy = torch.sum(weights * cov_xy, dim=1)
    determinant = (covariance_xx * covariance_yy - covariance_xy.square()).clamp_min(1e-10)
    return math.log(2.0 * math.pi * math.e) + 0.5 * torch.log(determinant)


def _distribution_statistics(
    logits: torch.Tensor,
    means: torch.Tensor,
    log_scales: torch.Tensor,
    correlations: torch.Tensor,
    dt_mean: torch.Tensor,
    dt_log_scale: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    xy_nll = -_mixture_log_prob(
        targets[:, :2], logits, means, log_scales, correlations
    )
    dt_log_scale = dt_log_scale.clamp(-5.0, 3.0)
    dt_nll = -_normal_log_prob(targets[:, 2], dt_mean, dt_log_scale)
    nll = xy_nll + dt_nll
    entropy = _mixture_moment_entropy(logits, means, log_scales, correlations)
    entropy = entropy + dt_log_scale + 0.5 * math.log(2.0 * math.pi * math.e)
    return nll, entropy


def _affine_prefix_scan(
    retention: torch.Tensor,
    increments: torch.Tensor,
) -> torch.Tensor:
    decay = retention
    evidence = increments
    offset = 1
    sequence_length = retention.shape[1]
    while offset < sequence_length:
        prior_decay = F.pad(decay[:, :-offset], (offset, 0), value=1.0)
        prior_evidence = F.pad(evidence[:, :-offset], (offset, 0), value=0.0)
        evidence = evidence + decay * prior_evidence
        decay = decay * prior_decay
        offset *= 2
    return evidence


class CausalDepthwiseBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel_size: int = 3):
        super().__init__()
        self.dilation = dilation
        self.history_size = dilation * (kernel_size - 1)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.LayerNorm(channels)

    def step(
        self,
        value: torch.Tensor,
        history: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        window = torch.cat([history, value.unsqueeze(-1)], dim=-1)
        samples = window[..., :: self.dilation]
        depthwise = (
            samples * self.depthwise.weight[:, 0, :].unsqueeze(0)
        ).sum(dim=-1) + self.depthwise.bias
        update = F.linear(
            F.gelu(depthwise),
            self.pointwise.weight[:, :, 0],
            self.pointwise.bias,
        )
        output = self.norm(value + update)
        next_history = window[..., -self.history_size :] if self.history_size else window[..., :0]
        mask = valid[:, None, None]
        next_history = torch.where(mask, next_history, history)
        output = torch.where(valid[:, None], output, value)
        return output, next_history

    def forward_sequence(self, values: torch.Tensor) -> torch.Tensor:
        channels_first = values.transpose(1, 2)
        padded = F.pad(channels_first, (self.history_size, 0))
        update = self.pointwise(F.gelu(self.depthwise(padded)))
        return self.norm((channels_first + update).transpose(1, 2))


@dataclass
class MoPEState:
    hidden_1: torch.Tensor
    hidden_2: torch.Tensor
    previous_logits: torch.Tensor
    previous_means: torch.Tensor
    previous_log_scales: torch.Tensor
    previous_correlations: torch.Tensor
    previous_dt_mean: torch.Tensor
    previous_dt_log_scale: torch.Tensor
    previous_entropy: torch.Tensor
    has_previous: torch.Tensor
    texture_histories: list[torch.Tensor]
    typicality_history: torch.Tensor
    typicality_valid: torch.Tensor
    evidence: torch.Tensor
    reliability_sum: torch.Tensor
    event_count: torch.Tensor


class MoPETracedStep(nn.Module):
    def __init__(self, model: "MoPENet"):
        super().__init__()
        self.model = model

    def forward(
        self,
        event_features: torch.Tensor,
        elapsed_seconds: torch.Tensor,
        incoming_target: torch.Tensor,
        target_valid: torch.Tensor,
        valid: torch.Tensor,
        state_values: tuple[torch.Tensor, ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        state = self.model.state_from_tensors(state_values)
        outputs, next_state = self.model.step(
            event_features,
            elapsed_seconds,
            state,
            incoming_target,
            target_valid,
            valid,
            _validate=False,
        )
        output_values = (
            outputs["logits"],
            outputs["evidence"],
            outputs["nll"],
            outputs["entropy"],
            outputs["typicality"],
            outputs["raw_typicality"],
        )
        return output_values, self.model.state_to_tensors(next_state)


class MoPENet(nn.Module):
    """Compact causal motor-prior and texture model with streaming evidence."""

    def __init__(
        self,
        feature_dim: int = EVENT_FEATURE_DIM,
        hidden_size: int = 64,
        mixture_components: int = 5,
        texture_channels: int = 32,
        use_texture: bool = True,
        coordinate_scale_px: float = 20.0,
        task_count: int = 0,
        two_sided_typicality: bool = False,
        use_typicality: bool = True,
        use_gru: bool = True,
    ):
        """task_count > 0 (MoPE-Net v2): a learned task embedding is added to the
        GRU input and a one-hot task vector to the fusion input, so one model can
        hold task-specific notions of "human". two_sided_typicality (v2): |z| and
        its rolling means are added to the typicality features and |z| becomes an
        extra texture channel, so "too predictable" and "too strange" are
        equally visible. Ablations: use_typicality False removes the typicality
        score from the fusion and texture inputs (the GRU stays as a plain
        supervised encoder); use_gru False (requires use_typicality False)
        removes the GRU motor prior entirely, leaving texture CNN + accumulator.
        Defaults reproduce the original MoPE-Net exactly."""
        super().__init__()
        if feature_dim != EVENT_FEATURE_DIM:
            raise ValueError(f"MoPE-Net expects {EVENT_FEATURE_DIM} causal features")
        if hidden_size < 8 or mixture_components < 1:
            raise ValueError("hidden_size and mixture_components must be positive")
        if coordinate_scale_px <= 0:
            raise ValueError("coordinate_scale_px must be positive")
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.mixture_components = mixture_components
        self.texture_channels = texture_channels
        self.use_texture = use_texture
        self.coordinate_scale_px = float(coordinate_scale_px)
        if task_count < 0:
            raise ValueError("task_count must be non-negative")
        self.task_count = int(task_count)
        if not use_gru and use_typicality:
            raise ValueError("typicality needs the GRU motor prior (use_gru=True)")
        self.use_typicality = bool(use_typicality)
        self.use_gru = bool(use_gru)
        self.two_sided_typicality = bool(two_sided_typicality) and self.use_typicality
        self.typicality_feature_dim = (5 + (3 if self.two_sided_typicality else 0)) if self.use_typicality else 0

        if self.use_gru:
            self.event_embedding = nn.Sequential(
                nn.Linear(feature_dim, 48),
                nn.GELU(),
            )
            if self.task_count:
                self.task_embedding = nn.Embedding(self.task_count, 48)
                nn.init.normal_(self.task_embedding.weight, std=0.02)
            self.gru = nn.GRU(48, hidden_size, num_layers=2, batch_first=True)
            self.mixture_head = nn.Linear(hidden_size, mixture_components * 6)
            self.time_head = nn.Linear(hidden_size, 2)

        texture_inputs = 4 + (1 if self.use_typicality else 0) + (1 if self.two_sided_typicality else 0)
        self.texture_projection = nn.Linear(texture_inputs, texture_channels) if use_texture else None
        self.texture_blocks = (
            nn.ModuleList(
                CausalDepthwiseBlock(texture_channels, dilation)
                for dilation in (1, 2, 4, 8)
            )
            if use_texture else nn.ModuleList()
        )

        texture_dim = texture_channels if use_texture else 0
        gru_dim = hidden_size if self.use_gru else 0
        fusion_input_dim = gru_dim + self.typicality_feature_dim + texture_dim + 2 + self.task_count
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_input_dim),
            nn.Linear(fusion_input_dim, 64),
            nn.GELU(),
        )
        self.evidence_head = nn.Linear(64, 1)
        self.reliability_head = nn.Linear(64, 1)
        self.retention_head = nn.Linear(64, 1)
        self.correction_head = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.register_buffer("typicality_mean", torch.zeros(()))
        self.register_buffer("typicality_std", torch.ones(()))

        nn.init.zeros_(self.retention_head.weight)
        nn.init.constant_(self.retention_head.bias, 3.8918203)
        nn.init.zeros_(self.evidence_head.bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> MoPEState:
        device = device or self.typicality_mean.device
        dtype = dtype or self.typicality_mean.dtype
        zeros = lambda *shape: torch.zeros(*shape, device=device, dtype=dtype)
        histories = [
            zeros(batch_size, self.texture_channels, block.history_size)
            for block in self.texture_blocks
        ]
        return MoPEState(
            hidden_1=zeros(batch_size, self.hidden_size),
            hidden_2=zeros(batch_size, self.hidden_size),
            previous_logits=zeros(batch_size, self.mixture_components),
            previous_means=zeros(batch_size, self.mixture_components, 2),
            previous_log_scales=zeros(batch_size, self.mixture_components, 2),
            previous_correlations=zeros(batch_size, self.mixture_components),
            previous_dt_mean=zeros(batch_size),
            previous_dt_log_scale=zeros(batch_size),
            previous_entropy=zeros(batch_size),
            has_previous=torch.zeros(batch_size, device=device, dtype=torch.bool),
            texture_histories=histories,
            typicality_history=zeros(batch_size, 32),
            typicality_valid=torch.zeros(batch_size, 32, device=device, dtype=torch.bool),
            evidence=zeros(batch_size),
            reliability_sum=zeros(batch_size),
            event_count=torch.zeros(batch_size, device=device, dtype=torch.long),
        )

    def set_typicality_calibration(self, residuals: torch.Tensor) -> None:
        values = residuals.detach().float().reshape(-1)
        values = values[torch.isfinite(values)]
        if values.numel() < 2:
            raise ValueError("At least two finite human residuals are required for calibration")
        mean = values.mean()
        std = values.std(unbiased=False).clamp_min(1e-4)
        self.typicality_mean.copy_(mean.to(self.typicality_mean))
        self.typicality_std.copy_(std.to(self.typicality_std))

    def state_to_tensors(self, state: MoPEState) -> tuple[torch.Tensor, ...]:
        return (
            state.hidden_1,
            state.hidden_2,
            state.previous_logits,
            state.previous_means,
            state.previous_log_scales,
            state.previous_correlations,
            state.previous_dt_mean,
            state.previous_dt_log_scale,
            state.previous_entropy,
            state.has_previous,
            *state.texture_histories,
            state.typicality_history,
            state.typicality_valid,
            state.evidence,
            state.reliability_sum,
            state.event_count,
        )

    def state_from_tensors(self, values: tuple[torch.Tensor, ...]) -> MoPEState:
        expected = 15 + len(self.texture_blocks)
        if len(values) != expected:
            raise ValueError(f"Expected {expected} tensors in MoPE streaming state")
        offset = 10
        texture_histories = list(values[offset : offset + len(self.texture_blocks)])
        offset += len(self.texture_blocks)
        return MoPEState(
            hidden_1=values[0],
            hidden_2=values[1],
            previous_logits=values[2],
            previous_means=values[3],
            previous_log_scales=values[4],
            previous_correlations=values[5],
            previous_dt_mean=values[6],
            previous_dt_log_scale=values[7],
            previous_entropy=values[8],
            has_previous=values[9],
            texture_histories=texture_histories,
            typicality_history=values[offset],
            typicality_valid=values[offset + 1],
            evidence=values[offset + 2],
            reliability_sum=values[offset + 3],
            event_count=values[offset + 4],
        )

    def trace_stream_step(self) -> torch.jit.ScriptModule:
        device = self.typicality_mean.device
        dtype = self.typicality_mean.dtype
        state_values = self.state_to_tensors(self.init_state(1, device, dtype))
        example_inputs = (
            torch.zeros(1, self.feature_dim, device=device, dtype=dtype),
            torch.zeros(1, device=device, dtype=dtype),
            torch.zeros(1, TARGET_DIM, device=device, dtype=dtype),
            torch.zeros(1, device=device, dtype=torch.bool),
            torch.ones(1, device=device, dtype=torch.bool),
            state_values,
        )
        return torch.jit.trace(
            MoPETracedStep(self.eval()),
            example_inputs,
            check_trace=False,
        )

    def _predict_distribution(
        self, hidden: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        raw = self.mixture_head(hidden).view(-1, self.mixture_components, 6)
        logits = raw[..., 0]
        means = raw[..., 1:3]
        log_scales = raw[..., 3:5].clamp(-5.0, 3.0)
        correlations = 0.95 * torch.tanh(raw[..., 5])
        time = self.time_head(hidden)
        dt_mean = time[:, 0]
        dt_log_scale = time[:, 1].clamp(-5.0, 3.0)
        entropy = _mixture_moment_entropy(logits, means, log_scales, correlations)
        entropy = entropy + dt_log_scale + 0.5 * math.log(2.0 * math.pi * math.e)
        return logits, means, log_scales, correlations, dt_mean, dt_log_scale, entropy

    def _task_ids(self, task_ids: torch.Tensor | None, batch_size: int, device) -> torch.Tensor | None:
        if not self.task_count:
            return None
        if task_ids is None:
            return torch.zeros(batch_size, dtype=torch.long, device=device)
        task_ids = task_ids.to(device=device, dtype=torch.long)
        if task_ids.shape != (batch_size,):
            raise ValueError("task_ids must have shape (batch,)")
        return task_ids

    def step(
        self,
        event_features: torch.Tensor,
        elapsed_seconds: torch.Tensor,
        state: MoPEState,
        incoming_target: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        _validate: bool = True,
        task_ids: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], MoPEState]:
        if _validate and (
            event_features.ndim != 2 or event_features.shape[-1] != self.feature_dim
        ):
            raise ValueError(f"event_features must have shape (batch, {self.feature_dim})")
        batch_size = event_features.shape[0]
        if _validate and elapsed_seconds.shape != (batch_size,):
            raise ValueError("elapsed_seconds must have shape (batch,)")
        valid = (
            torch.ones(batch_size, device=event_features.device, dtype=torch.bool)
            if valid is None else valid.to(device=event_features.device, dtype=torch.bool)
        )
        target_valid = (
            torch.zeros(batch_size, device=event_features.device, dtype=torch.bool)
            if target_valid is None else target_valid.to(device=event_features.device, dtype=torch.bool)
        )
        if incoming_target is None:
            if _validate and torch.any(state.has_previous & valid):
                raise ValueError("incoming_target is required after the first observed event")
            incoming_target = torch.zeros(
                batch_size, TARGET_DIM, device=event_features.device, dtype=event_features.dtype
            )
        elif _validate and incoming_target.shape != (batch_size, TARGET_DIM):
            raise ValueError(f"incoming_target must have shape (batch, {TARGET_DIM})")
        if _validate and torch.any(target_valid & ~state.has_previous):
            raise ValueError("A target cannot be scored before a prior event exists")
        if _validate and torch.any(valid & state.has_previous & ~target_valid):
            raise ValueError("Every non-initial observed event must provide its incoming target")

        nll, entropy = _distribution_statistics(
            state.previous_logits,
            state.previous_means,
            state.previous_log_scales,
            state.previous_correlations,
            state.previous_dt_mean,
            state.previous_dt_log_scale,
            incoming_target,
        )
        scored = target_valid & valid
        residual = nll - state.previous_entropy
        typicality = ((residual - self.typicality_mean) / self.typicality_std).clamp(-10.0, 10.0)
        typicality = torch.where(scored, typicality, torch.zeros_like(typicality))
        nll = torch.where(scored, nll, torch.zeros_like(nll))
        entropy = torch.where(scored, state.previous_entropy, torch.zeros_like(entropy))

        history = torch.cat([state.typicality_history[:, 1:], typicality[:, None]], dim=1)
        history_valid = torch.cat([state.typicality_valid[:, 1:], scored[:, None]], dim=1)
        history = torch.where(valid[:, None], history, state.typicality_history)
        history_valid = torch.where(valid[:, None], history_valid, state.typicality_valid)

        recent_features = []
        for width in (8, 32):
            window_values = history[:, -width:]
            window_mask = history_valid[:, -width:]
            count = window_mask.sum(dim=1).clamp_min(1)
            mean = (window_values * window_mask).sum(dim=1) / count
            variance = (
                (window_values - mean[:, None]).square() * window_mask
            ).sum(dim=1) / count
            recent_features.extend([mean, variance])
        if self.two_sided_typicality:
            recent_features.append(typicality.abs())
            for width in (8, 32):
                window_mask = history_valid[:, -width:]
                count = window_mask.sum(dim=1).clamp_min(1)
                recent_features.append((history[:, -width:].abs() * window_mask).sum(dim=1) / count)
        typicality_features = torch.stack(
            [typicality, *recent_features], dim=-1
        )
        if not self.use_typicality:
            typicality_features = typicality_features[:, :0]

        tasks = self._task_ids(task_ids, batch_size, event_features.device)
        if self.use_gru:
            embedded = self.event_embedding(event_features)
            if tasks is not None:
                embedded = embedded + self.task_embedding(tasks)
            embedded = embedded.unsqueeze(1)
            initial_hidden = torch.stack([state.hidden_1, state.hidden_2], dim=0)
            _, predicted_hidden = self.gru(embedded, initial_hidden)
            hidden_1 = torch.where(valid[:, None], predicted_hidden[0], state.hidden_1)
            hidden_2 = torch.where(valid[:, None], predicted_hidden[1], state.hidden_2)
        else:
            hidden_1, hidden_2 = state.hidden_1, state.hidden_2

        texture = event_features.new_zeros(batch_size, 0)
        texture_histories = state.texture_histories
        if self.use_texture:
            texture_channels = [
                event_features[:, 0],
                event_features[:, 3],
                event_features[:, 4],
                event_features[:, 5],
            ]
            if self.use_typicality:
                texture_channels.append(typicality)
            if self.two_sided_typicality:
                texture_channels.append(typicality.abs())
            texture_input = torch.stack(texture_channels, dim=-1)
            if self.texture_projection is None:
                raise RuntimeError("Texture branch is enabled without its input projection")
            texture = self.texture_projection(texture_input)
            updated_histories = []
            for block, layer_history in zip(self.texture_blocks, state.texture_histories):
                texture, next_history = block.step(texture, layer_history, valid)
                updated_histories.append(next_history)
            texture_histories = updated_histories

        time_features = torch.stack(
            [torch.log1p(elapsed_seconds.clamp_min(0.0)), torch.log1p(state.event_count.float())],
            dim=-1,
        )
        fusion_parts = [hidden_2 if self.use_gru else hidden_2[:, :0], typicality_features, texture, time_features]
        if tasks is not None:
            fusion_parts.append(F.one_hot(tasks, self.task_count).to(hidden_2.dtype))
        fused = self.fusion(torch.cat(fusion_parts, dim=-1))
        increment = self.evidence_head(fused).squeeze(-1)
        reliability = torch.sigmoid(self.reliability_head(fused).squeeze(-1))
        retention = torch.sigmoid(self.retention_head(fused).squeeze(-1))
        candidate_evidence = retention * state.evidence + reliability * increment
        evidence = torch.where(valid, candidate_evidence, state.evidence)
        reliability_sum = state.reliability_sum + torch.where(valid, reliability, 0.0)
        event_count = state.event_count + valid.to(torch.long)
        average_reliability = reliability_sum / event_count.clamp_min(1)
        correction_input = torch.stack(
            [
                evidence,
                torch.log1p(elapsed_seconds.clamp_min(0.0)),
                average_reliability,
            ],
            dim=-1,
        )
        correction = self.correction_head(correction_input).squeeze(-1)
        logits = evidence + correction
        logits = torch.where(valid, logits, torch.zeros_like(logits))

        if self.use_gru:
            predicted = self._predict_distribution(hidden_2)
        else:  # no prior: keep the (zero) previous distribution
            predicted = (state.previous_logits, state.previous_means, state.previous_log_scales,
                         state.previous_correlations, state.previous_dt_mean, state.previous_dt_log_scale,
                         state.previous_entropy)
        predicted_logits, means, log_scales, correlations, dt_mean, dt_log_scale, predicted_entropy = predicted
        next_state = MoPEState(
            hidden_1=hidden_1,
            hidden_2=hidden_2,
            previous_logits=torch.where(valid[:, None], predicted_logits, state.previous_logits),
            previous_means=torch.where(valid[:, None, None], means, state.previous_means),
            previous_log_scales=torch.where(valid[:, None, None], log_scales, state.previous_log_scales),
            previous_correlations=torch.where(valid[:, None], correlations, state.previous_correlations),
            previous_dt_mean=torch.where(valid, dt_mean, state.previous_dt_mean),
            previous_dt_log_scale=torch.where(valid, dt_log_scale, state.previous_dt_log_scale),
            previous_entropy=torch.where(valid, predicted_entropy, state.previous_entropy),
            has_previous=state.has_previous | valid,
            texture_histories=texture_histories,
            typicality_history=history,
            typicality_valid=history_valid,
            evidence=evidence,
            reliability_sum=reliability_sum,
            event_count=event_count,
        )
        return {
            "logits": logits,
            "evidence": evidence,
            "increment": increment,
            "reliability": reliability,
            "retention": retention,
            "nll": nll,
            "entropy": entropy,
            "typicality": typicality,
            "raw_typicality": torch.where(scored, residual, torch.zeros_like(residual)),
        }, next_state

    def forward(
        self,
        event_features: torch.Tensor,
        incoming_targets: torch.Tensor,
        elapsed_seconds: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if event_features.ndim != 3:
            raise ValueError("event_features must have shape (batch, time, feature)")
        batch_size, sequence_length, _ = event_features.shape
        if sequence_length == 0:
            raise ValueError("event_features must contain at least one event")
        if incoming_targets.shape != (batch_size, sequence_length, TARGET_DIM):
            raise ValueError("incoming_targets must align with event_features")
        if elapsed_seconds.shape != (batch_size, sequence_length):
            raise ValueError("elapsed_seconds must align with event_features")
        padding_mask = (
            torch.zeros(batch_size, sequence_length, device=event_features.device, dtype=torch.bool)
            if padding_mask is None else padding_mask.to(device=event_features.device, dtype=torch.bool)
        )
        if target_mask is None:
            target_mask = torch.ones(
                batch_size, sequence_length, device=event_features.device, dtype=torch.bool
            )
            target_mask[:, 0] = False
        else:
            target_mask = target_mask.to(device=event_features.device, dtype=torch.bool)
        valid = ~padding_mask
        expected_targets = valid.clone()
        expected_targets[:, 0] = False
        if not torch.equal(target_mask, expected_targets):
            raise ValueError(
                "target_mask must be false for the first event and padding, "
                "and true for every later valid event"
            )
        target_mask = target_mask & valid

        tasks = self._task_ids(task_ids, batch_size, event_features.device)
        scored = target_mask & valid
        if not self.use_gru:
            hidden_sequence = event_features.new_zeros(batch_size, sequence_length, 0)
            typicality = event_features.new_zeros(batch_size, sequence_length)
            nll = raw_typicality = previous_entropy = typicality
        else:
            embedded = self.event_embedding(event_features)
            if tasks is not None:
                embedded = embedded + self.task_embedding(tasks)[:, None, :]
            initial_hidden = event_features.new_zeros(2, batch_size, self.hidden_size)
            hidden_sequence, _ = self.gru(embedded, initial_hidden)

            distribution = self.mixture_head(hidden_sequence).view(
                batch_size, sequence_length, self.mixture_components, 6
            )
            logits = distribution[..., 0]
            means = distribution[..., 1:3]
            log_scales = distribution[..., 3:5].clamp(-5.0, 3.0)
            correlations = 0.95 * torch.tanh(distribution[..., 5])
            time_distribution = self.time_head(hidden_sequence)
            dt_means = time_distribution[..., 0]
            dt_log_scales = time_distribution[..., 1].clamp(-5.0, 3.0)
            predicted_entropy = _mixture_moment_entropy(
                logits.reshape(-1, self.mixture_components),
                means.reshape(-1, self.mixture_components, 2),
                log_scales.reshape(-1, self.mixture_components, 2),
                correlations.reshape(-1, self.mixture_components),
            ).reshape(batch_size, sequence_length)
            predicted_entropy = predicted_entropy + dt_log_scales + 0.5 * math.log(
                2.0 * math.pi * math.e
            )

            previous_logits = F.pad(logits[:, :-1], (0, 0, 1, 0))
            previous_means = F.pad(means[:, :-1], (0, 0, 0, 0, 1, 0))
            previous_log_scales = F.pad(log_scales[:, :-1], (0, 0, 0, 0, 1, 0))
            previous_correlations = F.pad(correlations[:, :-1], (0, 0, 1, 0))
            previous_dt_means = F.pad(dt_means[:, :-1], (1, 0))
            previous_dt_log_scales = F.pad(dt_log_scales[:, :-1], (1, 0))
            previous_entropy = F.pad(predicted_entropy[:, :-1], (1, 0))
            nll, _ = _distribution_statistics(
                previous_logits.reshape(-1, self.mixture_components),
                previous_means.reshape(-1, self.mixture_components, 2),
                previous_log_scales.reshape(-1, self.mixture_components, 2),
                previous_correlations.reshape(-1, self.mixture_components),
                previous_dt_means.reshape(-1),
                previous_dt_log_scales.reshape(-1),
                incoming_targets.reshape(-1, TARGET_DIM),
            )
            nll = nll.reshape(batch_size, sequence_length)
            raw_typicality = nll - previous_entropy
            scored = target_mask & valid
            typicality = (
                (raw_typicality - self.typicality_mean) / self.typicality_std
            ).clamp(-10.0, 10.0)
            typicality = torch.where(scored, typicality, 0.0)
            nll = torch.where(scored, nll, 0.0)
            raw_typicality = torch.where(scored, raw_typicality, 0.0)

        rolling_features = []
        valid_float = scored.to(event_features.dtype)
        masked_typicality = typicality * valid_float
        for width in (8, 32):
            cumulative = torch.cumsum(masked_typicality, dim=1)
            cumulative_squares = torch.cumsum(masked_typicality.square(), dim=1)
            cumulative_count = torch.cumsum(valid_float, dim=1)
            if sequence_length > width:
                sum_before = F.pad(cumulative[:, :-width], (width, 0))
                square_before = F.pad(cumulative_squares[:, :-width], (width, 0))
                count_before = F.pad(cumulative_count[:, :-width], (width, 0))
            else:
                sum_before = torch.zeros_like(cumulative)
                square_before = torch.zeros_like(cumulative_squares)
                count_before = torch.zeros_like(cumulative_count)
            window_sum = cumulative - sum_before
            window_square_sum = cumulative_squares - square_before
            window_count = (cumulative_count - count_before).clamp_min(1.0)
            mean = window_sum / window_count
            variance = (window_square_sum / window_count - mean.square()).clamp_min(0.0)
            rolling_features.extend([mean, variance])
        if self.two_sided_typicality:
            absolute = typicality.abs() * valid_float
            rolling_features.append(absolute)
            cumulative_abs = torch.cumsum(absolute, dim=1)
            cumulative_count = torch.cumsum(valid_float, dim=1)
            for width in (8, 32):
                if sequence_length > width:
                    abs_before = F.pad(cumulative_abs[:, :-width], (width, 0))
                    count_before = F.pad(cumulative_count[:, :-width], (width, 0))
                else:
                    abs_before = torch.zeros_like(cumulative_abs)
                    count_before = torch.zeros_like(cumulative_count)
                rolling_features.append(
                    (cumulative_abs - abs_before) / (cumulative_count - count_before).clamp_min(1.0))
        typicality_features = torch.stack(
            [typicality, *rolling_features], dim=-1
        )
        if not self.use_typicality:
            typicality_features = typicality_features[..., :0]

        texture = event_features.new_zeros(
            batch_size, sequence_length, 0
        )
        if self.use_texture:
            texture_channels = [
                event_features[..., 0],
                event_features[..., 3],
                event_features[..., 4],
                event_features[..., 5],
            ]
            if self.use_typicality:
                texture_channels.append(typicality)
            if self.two_sided_typicality:
                texture_channels.append(typicality.abs())
            texture_input = torch.stack(texture_channels, dim=-1)
            if self.texture_projection is None:
                raise RuntimeError("Texture branch is enabled without its input projection")
            texture = self.texture_projection(texture_input)
            for block in self.texture_blocks:
                texture = block.forward_sequence(texture)

        event_counts = torch.cumsum(valid.to(torch.long), dim=1)
        time_features = torch.stack(
            [
                torch.log1p(elapsed_seconds.clamp_min(0.0)),
                torch.log1p((event_counts - 1).clamp_min(0).to(event_features.dtype)),
            ],
            dim=-1,
        )
        fusion_parts = [hidden_sequence, typicality_features, texture, time_features]
        if tasks is not None:
            fusion_parts.append(
                F.one_hot(tasks, self.task_count).to(hidden_sequence.dtype)[:, None, :].expand(-1, sequence_length, -1))
        fused = self.fusion(torch.cat(fusion_parts, dim=-1))
        increments = self.evidence_head(fused).squeeze(-1)
        reliability = torch.sigmoid(self.reliability_head(fused).squeeze(-1))
        retention = torch.sigmoid(self.retention_head(fused).squeeze(-1))
        retention = torch.where(valid, retention, 1.0)
        evidence_input = torch.where(valid, reliability * increments, 0.0)
        evidence = _affine_prefix_scan(retention, evidence_input)
        reliability_sum = torch.cumsum(torch.where(valid, reliability, 0.0), dim=1)
        average_reliability = reliability_sum / event_counts.clamp_min(1)
        correction_input = torch.stack(
            [
                evidence,
                torch.log1p(elapsed_seconds.clamp_min(0.0)),
                average_reliability,
            ],
            dim=-1,
        )
        output_logits = evidence + self.correction_head(correction_input).squeeze(-1)

        return {
            "logits": torch.where(valid, output_logits, 0.0),
            "evidence": evidence,
            "increment": torch.where(valid, increments, 0.0),
            "reliability": torch.where(valid, reliability, 0.0),
            "retention": torch.where(valid, retention, 0.0),
            "nll": nll,
            "entropy": torch.where(scored, previous_entropy, 0.0),
            "typicality": typicality,
            "raw_typicality": raw_typicality,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
