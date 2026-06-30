"""Shared MoE-Mask2Former configuration for training and inference."""

from detectron2.config import get_cfg
from detectron2.projects.deeplab import add_deeplab_config

from Mask2Former.mask2former import add_maskformer2_config

BASE_CONFIG = (
    "Mask2Former/configs/cityscapes/semantic-segmentation/swin/"
    "maskformer2_swin_tiny_bs16_90k.yaml"
)

# MoE settings used in the paper
MOE_DEC_LAYERS = 7
MOE_LAYERS_AT = [5]
MOE_N_EXPERTS = 8
MOE_TOP_K = 2
MOE_AUX_LOSS_WEIGHT = 0.1
NUM_CLASSES = 29


def setup_cfg(
    weights: str = "",
    device: str | None = None,
) -> object:
    """
    Build Detectron2 config for MoE-Mask2Former.

    Args:
        weights: Checkpoint path for inference. Empty string for training from scratch.
        device: 'cuda' or 'cpu'. Auto-detected if None.
    """
    import torch

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(BASE_CONFIG)

    cfg.defrost()
    cfg.DATASETS.TRAIN = ("carla_train_id",)
    cfg.DATASETS.TEST = ("carla_val_id",)

    cfg.MODEL.META_ARCHITECTURE = "MaskFormer"
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = NUM_CLASSES

    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = cfg.MODEL.SWIN.OUT_FEATURES
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES = [
        "res3", "res4", "res5"
    ]

    cfg.MODEL.MASK_FORMER.DEC_LAYERS = MOE_DEC_LAYERS
    cfg.MODEL.MASK_FORMER.MOE_LAYERS_AT = MOE_LAYERS_AT
    cfg.MODEL.MASK_FORMER.N_EXPERTS = MOE_N_EXPERTS
    cfg.MODEL.MASK_FORMER.TOP_K = MOE_TOP_K
    cfg.MODEL.MASK_FORMER.MOE_AUX_LOSS_WEIGHT = MOE_AUX_LOSS_WEIGHT

    cfg.INPUT.MIN_SIZE_TRAIN = (576,)
    cfg.INPUT.MAX_SIZE_TRAIN = 1024
    cfg.INPUT.MIN_SIZE_TEST = 576
    cfg.INPUT.MAX_SIZE_TEST = 1024
    cfg.INPUT.COLOR_AUG_SSD = False
    cfg.INPUT.FORMAT = "RGB"

    cfg.SOLVER.IMS_PER_BATCH = 8
    cfg.SOLVER.BASE_LR = 0.0001
    cfg.SOLVER.MAX_ITER = 30000
    cfg.SOLVER.CHECKPOINT_PERIOD = 10000
    cfg.SOLVER.WEIGHT_DECAY = 0.05
    cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupPolyLR"
    cfg.SOLVER.WARMUP_ITERS = 1000
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0
    cfg.TEST.EVAL_PERIOD = 5000

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.MODEL.DEVICE = device

    cfg.freeze()
    return cfg
