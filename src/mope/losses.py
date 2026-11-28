from __future__ import annotations

import torch
from torch.nn import functional as F


def human_prior_loss(
    outputs: dict[str, torch.Tensor],
    target_mask: torch.Tensor,
) -> torch.Tensor:
    valid = target_mask.bool()
    if not torch.any(valid):
        raise ValueError("Human prior batch contains no valid next-event targets")
    return outputs["nll"][valid].mean()


def prefix_classification_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    padding_mask: torch.Tensor,
    prefix_seconds: torch.Tensor,
    positive_weight: torch.Tensor | None = None,
    early_prefix_weight: float = 0.5,
) -> torch.Tensor:
    valid = ~padding_mask
    final_indices = valid.sum(dim=1).clamp_min(1) - 1
    rows = torch.arange(len(labels), device=labels.device)
    final_logits = outputs["logits"][rows, final_indices]
    losses = F.binary_cross_entropy_with_logits(
        final_logits,
        labels.float(),
        pos_weight=positive_weight,
        reduction="none",
    )
    early_weights = (prefix_seconds.clamp_min(0.5).rsqrt()).pow(early_prefix_weight)
    early_weights = early_weights / early_weights.mean().clamp_min(1e-8)
    return torch.sum(losses * early_weights) / early_weights.sum().clamp_min(1e-8)


def prefix_monotonicity_loss(
    logits: torch.Tensor,
    elapsed_seconds: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    if logits.ndim != 2 or elapsed_seconds.shape != logits.shape:
        raise ValueError("logits and elapsed_seconds must have shape (batch, time)")
    if labels.shape != (logits.shape[0],):
        raise ValueError("labels must have one value per sequence")
    penalties = []
    for row in range(logits.shape[0]):
        valid = torch.isfinite(elapsed_seconds[row])
        times = elapsed_seconds[row, valid]
        scores = logits[row, valid]
        if labels[row] > 0.5 and len(scores) > 1:
            order = torch.argsort(times)
            differences = scores[order][:-1] - scores[order][1:] + margin
            penalties.append(F.relu(differences).mean())
    return torch.stack(penalties).mean() if penalties else logits.sum() * 0.0
