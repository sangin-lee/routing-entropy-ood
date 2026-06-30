#!/usr/bin/env python3
"""
Evaluate ID/OOD separability using Routing Entropy.

Usage:
    python evaluate_ood.py \\
        --id-metrics outputs/metrics/routing_entropy_test_id.pt \\
        --ood-metrics outputs/metrics/routing_entropy_fog_ood.pt \\
        --output-dir outputs/eval/fog
"""

import bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from routing_entropy.metrics import (
    compute_auroc,
    compute_fpr95,
    compute_routing_entropy_batch,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate OOD detection with Routing Entropy."
    )
    parser.add_argument(
        "--id-metrics",
        type=str,
        required=True,
        help="Path to .pt file extracted from ID images.",
    )
    parser.add_argument(
        "--ood-metrics",
        type=str,
        required=True,
        help="Path to .pt file extracted from OOD images.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/eval",
        help="Directory to save evaluation plots.",
    )
    parser.add_argument(
        "--fig-dpi",
        type=int,
        default=300,
        help="DPI for saved figures.",
    )
    parser.add_argument(
        "--show-legend",
        action="store_true",
        help="Show legend in the score distribution plot.",
    )
    return parser.parse_args()


def plot_roc_curve(id_scores, ood_scores, output_path: Path, dpi: int):
    from sklearn.metrics import roc_curve

    labels = np.array([0] * len(id_scores) + [1] * len(ood_scores))
    scores = np.array(id_scores + ood_scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    auroc = compute_auroc(id_scores, ood_scores)

    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    ax.set_facecolor("white")
    plt.gcf().patch.set_facecolor("white")

    plt.plot(fpr, tpr, linewidth=2, label=f"Routing Entropy (AUROC={auroc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("OOD Detection — Routing Entropy", fontsize=14)
    plt.legend()
    plt.grid(False)
    plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
    plt.close()


def plot_score_distribution(id_scores, ood_scores, output_path: Path, dpi: int, show_legend: bool):
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    ax.set_facecolor("white")
    plt.gcf().patch.set_facecolor("white")

    sns.kdeplot(id_scores, color="blue", label="ID", fill=True, alpha=0.6, warn_singular=False)
    sns.kdeplot(ood_scores, color="red", label="OOD", fill=True, alpha=0.6, warn_singular=False)

    plt.xlabel("Routing Entropy", fontsize=14, weight="bold")
    plt.ylabel("Density", fontsize=12)
    if show_legend:
        plt.legend()
    plt.grid(False)
    plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
    plt.close()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_records = torch.load(args.id_metrics, map_location="cpu")
    ood_records = torch.load(args.ood_metrics, map_location="cpu")

    id_scores = compute_routing_entropy_batch(id_records)
    ood_scores = compute_routing_entropy_batch(ood_records)

    if not id_scores or not ood_scores:
        print("Error: Could not compute Routing Entropy from the provided files.")
        sys.exit(1)

    auroc = compute_auroc(id_scores, ood_scores)
    fpr95 = compute_fpr95(id_scores, ood_scores)

    print("=" * 50)
    print("Routing Entropy — OOD Detection Results")
    print("=" * 50)
    print(f"  ID samples  : {len(id_scores)}")
    print(f"  OOD samples : {len(ood_scores)}")
    print(f"  AUROC       : {auroc:.4f}")
    print(f"  FPR@TPR95   : {fpr95:.4f}")
    print("=" * 50)

    plot_roc_curve(id_scores, ood_scores, output_dir / "roc_curve.png", args.fig_dpi)
    plot_score_distribution(
        id_scores,
        ood_scores,
        output_dir / "routing_entropy_distribution.png",
        args.fig_dpi,
        args.show_legend,
    )

    results_path = output_dir / "results.txt"
    results_path.write_text(
        f"Routing Entropy OOD Detection\n"
        f"ID metrics : {args.id_metrics}\n"
        f"OOD metrics: {args.ood_metrics}\n"
        f"ID samples : {len(id_scores)}\n"
        f"OOD samples: {len(ood_scores)}\n"
        f"AUROC      : {auroc:.4f}\n"
        f"FPR@TPR95  : {fpr95:.4f}\n"
    )
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
