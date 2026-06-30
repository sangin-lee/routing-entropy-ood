#!/usr/bin/env python3
"""
Extract MoE gating scores from images for Routing Entropy computation.

The output .pt file contains per-image gating logits from the MoE decoder layer.
Use evaluate_ood.py to compute Routing Entropy and ID/OOD metrics.

Usage:
    python extract_routing_entropy.py \\
        --input-dir data/test_id/rgb \\
        --output-dir outputs/metrics \\
        --weights outputs/train/model_final.pth
"""

import bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

import cv2
import torch
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
from tqdm import tqdm

from routing_entropy.config import setup_cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract MoE gating scores for Routing Entropy."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing .jpg or .png images.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the metrics .pt file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained MoE-Mask2Former checkpoint (.pth).",
    )
    return parser.parse_args()


def extract_gating_scores(predictor, input_dir: Path) -> list[dict]:
    image_paths = sorted(input_dir.glob("*.jpg")) + sorted(input_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {input_dir}")

    records = []
    with torch.no_grad():
        for path in tqdm(image_paths, desc=f"Extracting from {input_dir.name}"):
            image = cv2.imread(str(path))
            if image is None:
                continue

            outputs = predictor(image)[0]
            record = {"file_name": str(path), "dataset_name": input_dir.name}

            for key, value in outputs.items():
                if "gating_scores" in key:
                    record[key] = value.cpu()

            if any("gating_scores" in key for key in record):
                records.append(record)

    return records


def main():
    args = parse_args()
    setup_logger()
    logger = setup_logger(name=__name__)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = setup_cfg(weights=args.weights)
    predictor = DefaultPredictor(cfg)

    records = extract_gating_scores(predictor, input_dir)
    if not records:
        logger.error(
            "No gating scores extracted. "
            "Ensure you are using the MoE-enabled Mask2Former included in this repository."
        )
        sys.exit(1)

    output_path = output_dir / f"routing_entropy_{input_dir.name}.pt"
    torch.save(records, output_path)
    logger.info(f"Saved {len(records)} records to {output_path}")


if __name__ == "__main__":
    main()
