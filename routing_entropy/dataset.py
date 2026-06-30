"""CARLA semantic segmentation dataset registration for Detectron2."""

import os
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog

CARLA_CLASSES = [
    "Unlabeled", "Road", "Sidewalk", "Building", "Wall", "Fence", "Pole",
    "TrafficLight", "TrafficSign", "Vegetation", "Terrain", "Sky",
    "Pedestrian", "Rider", "Car", "Truck", "Bus", "Train", "Motorcycle",
    "Bicycle", "Static", "Dynamic", "Other", "Water", "RoadLine", "Ground",
    "Bridge", "RailTrack", "GuardRail",
]


def get_carla_dicts(data_dir: str) -> list[dict]:
    """Load CARLA images and semantic labels in Detectron2 format."""
    dataset_dicts = []
    rgb_dir = os.path.join(data_dir, "rgb")
    sem_seg_dir = os.path.join(data_dir, "semantic_segmentation")

    for img_file in sorted(f for f in os.listdir(rgb_dir) if f.endswith(".jpg")):
        base_name = os.path.splitext(img_file)[0]
        image_path = os.path.join(rgb_dir, img_file)

        with Image.open(image_path) as img:
            width, height = img.size

        dataset_dicts.append(
            {
                "file_name": image_path,
                "sem_seg_file_name": os.path.join(sem_seg_dir, f"{base_name}.png"),
                "image_id": base_name,
                "width": width,
                "height": height,
            }
        )

    return dataset_dicts


def register_carla_datasets(data_root: str = "data") -> None:
    """Register CARLA train/val splits used in the paper."""
    for split in ["train_id", "val_id"]:
        dataset_name = f"carla_{split}"
        DatasetCatalog.register(
            dataset_name,
            lambda split=split: get_carla_dicts(os.path.join(data_root, split)),
        )
        MetadataCatalog.get(dataset_name).set(
            stuff_classes=CARLA_CLASSES,
            evaluator_type="sem_seg",
            ignore_label=0,
        )
