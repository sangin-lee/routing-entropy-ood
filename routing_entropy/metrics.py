"""Routing Entropy metric for image-level OOD detection."""

from __future__ import annotations

import torch
import numpy as np


def compute_routing_entropy(gating_logits: torch.Tensor) -> float:
    """
    Compute image-level Routing Entropy from MoE gating logits.

    For each query token, entropy is computed over the expert routing
    distribution. The image-level score is the mean over all queries.

    Args:
        gating_logits: Tensor of shape [num_queries, num_experts].

    Returns:
        Scalar Routing Entropy (higher -> more likely OOD).
    """
    if gating_logits.ndim != 2:
        raise ValueError(f"Expected 2D gating logits, got shape {gating_logits.shape}")

    if gating_logits.numel() == 0:
        raise ValueError("Gating logits tensor is empty.")

    probs = torch.softmax(gating_logits, dim=-1)
    log_probs = torch.log(probs + 1e-9)
    per_query_entropy = -torch.sum(probs * log_probs, dim=-1)
    return per_query_entropy.mean().item()


def compute_routing_entropy_batch(records: list[dict], gating_key: str | None = None) -> list[float]:
    """
    Compute Routing Entropy for a list of extracted metric records.

    Args:
        records: List of dicts saved by extract_routing_entropy.py.
        gating_key: Explicit gating score key (e.g. 'gating_scores_5').
            If None, the first key containing 'gating_scores' is used.

    Returns:
        List of image-level Routing Entropy values.
    """
    if not records:
        return []

    if gating_key is None:
        for key in records[0]:
            if "gating_scores" in key:
                gating_key = key
                break
        if gating_key is None:
            raise KeyError("No gating_scores key found in metric records.")

    scores = []
    for record in records:
        if gating_key not in record:
            continue
        gating_logits = record[gating_key].squeeze(0)
        scores.append(compute_routing_entropy(gating_logits))

    return scores


def compute_auroc(id_scores: list[float], ood_scores: list[float]) -> float:
    """Compute AUROC for ID (label 0) vs OOD (label 1). Higher score = OOD."""
    from sklearn.metrics import roc_auc_score

    labels = np.array([0] * len(id_scores) + [1] * len(ood_scores))
    scores = np.array(id_scores + ood_scores)
    return roc_auc_score(labels, scores)


def compute_fpr95(id_scores: list[float], ood_scores: list[float]) -> float:
    """Compute FPR at TPR=95%. Lower is better."""
    from sklearn.metrics import roc_curve

    labels = np.array([0] * len(id_scores) + [1] * len(ood_scores))
    scores = np.array(id_scores + ood_scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.argmin(np.abs(tpr - 0.95))
    return float(fpr[idx])
