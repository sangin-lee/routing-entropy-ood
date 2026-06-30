#!/usr/bin/env python3
"""
Train MoE-Mask2Former on CARLA in-distribution data.

Usage:
    python train.py --num-gpus 1 --output-dir outputs/train

    # Resume from checkpoint
    python train.py --num-gpus 1 --output-dir outputs/train --resume
"""

import bootstrap  # noqa: F401

from detectron2.engine import default_argument_parser, default_setup, launch

from Mask2Former.train_net import Trainer as Mask2FormerTrainer
from routing_entropy.config import setup_cfg
from routing_entropy.dataset import register_carla_datasets


def main(args):
    register_carla_datasets(data_root=args.data_root)
    cfg = setup_cfg()
    cfg.defrost()
    cfg.OUTPUT_DIR = args.output_dir
    if args.seed is not None:
        cfg.SEED = args.seed
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)

    trainer = Mask2FormerTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/train",
        help="Directory to save checkpoints and logs.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Root directory containing train_id/ and val_id/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()
    print("Command Line Args:", args)

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
