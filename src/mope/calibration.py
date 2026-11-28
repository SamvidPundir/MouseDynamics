from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_tensor = torch.as_tensor(logits, dtype=torch.float64)
    labels_tensor = torch.as_tensor(labels, dtype=torch.float64)
    if logits_tensor.numel() < 4 or labels_tensor.unique().numel() < 2:
        return 1.0
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(
            logits_tensor / temperature, labels_tensor
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0))


def select_two_thresholds(
    human_scores: np.ndarray,
    bot_scores: np.ndarray,
    target_false_positive_rate: float = 0.01,
    target_bot_miss_rate: float = 0.05,
) -> dict:
    human_scores = np.asarray(human_scores, dtype=np.float64)
    bot_scores = np.asarray(bot_scores, dtype=np.float64)
    if human_scores.ndim != 1 or bot_scores.ndim != 1:
        raise ValueError("Calibration scores must be one-dimensional")
    if not len(human_scores) or not len(bot_scores):
        raise ValueError("Both human and bot calibration scores are required")
    if not 0.0 < target_false_positive_rate < 1.0:
        raise ValueError("target_false_positive_rate must be between zero and one")
    if not 0.0 < target_bot_miss_rate < 1.0:
        raise ValueError("target_bot_miss_rate must be between zero and one")

    minimum_humans = math.ceil(1.0 / target_false_positive_rate)
    if len(human_scores) < minimum_humans:
        bot_threshold = None
        bot_status = (
            f"insufficient_human_calibration_sessions:"
            f"{len(human_scores)}<{minimum_humans}"
        )
    else:
        bot_threshold = float(np.quantile(
            human_scores, 1.0 - target_false_positive_rate, method="higher"
        ))
        bot_status = "estimated"

    human_threshold = float(np.quantile(
        bot_scores, target_bot_miss_rate, method="lower"
    ))
    if bot_threshold is None:
        human_status = "estimated_bot_quantile_but_bot_threshold_unavailable"
    elif human_threshold < bot_threshold:
        human_status = "two_threshold_abstention_interval_available"
    else:
        human_status = "calibration_scores_overlap_no_abstention_interval"
    return {
        "target_false_positive_rate": target_false_positive_rate,
        "target_bot_miss_rate": target_bot_miss_rate,
        "human_calibration_sessions": int(len(human_scores)),
        "bot_calibration_sessions": int(len(bot_scores)),
        "minimum_humans_for_target_fpr": minimum_humans,
        "tau_bot": bot_threshold,
        "tau_human": human_threshold,
        "bot_threshold_status": bot_status,
        "decision_status": human_status,
        "empirical_human_flag_rate_at_tau_bot": (
            None if bot_threshold is None
            else float(np.mean(human_scores >= bot_threshold))
        ),
    }


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.shape != labels.shape:
        raise ValueError("labels and probabilities must be aligned vectors")
    if not len(labels):
        raise ValueError("Metrics require at least one sample")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    predictions = probabilities >= 0.5
    positives = labels == 1
    negatives = ~positives
    bin_indices = np.minimum((probabilities * 10).astype(np.int64), 9)
    ece = 0.0
    for bin_index in range(10):
        in_bin = bin_indices == bin_index
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(probabilities[in_bin].mean()) - float(labels[in_bin].mean())
            )
    result = {
        "sessions": int(len(labels)),
        "humans": int(negatives.sum()),
        "bots": int(positives.sum()),
        "expected_calibration_error_10_bins": ece,
        "accuracy_at_0_5": float(np.mean(predictions == labels)),
        "balanced_accuracy_at_0_5": float(
            0.5 * (
                np.mean(predictions[negatives] == 0) if negatives.any() else 0.0
            ) + 0.5 * (
                np.mean(predictions[positives] == 1) if positives.any() else 0.0
            )
        ),
        "tpr_at_0_5": (
            float(np.mean(predictions[positives] == 1)) if positives.any() else None
        ),
        "fpr_at_0_5": (
            float(np.mean(predictions[negatives] == 1)) if negatives.any() else None
        ),
    }
    if len(np.unique(labels)) == 2:
        result["roc_auc"] = float(roc_auc_score(labels, probabilities))
        result["pr_auc"] = float(average_precision_score(labels, probabilities))
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None
    return result
