"""Arguments shared by `label` and `preview`: each one replaces a value of labeling.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.domain.constants import EXPORT_FORMATS, SPLITS

# Argument names that are also field names of the labeling config.
DETECTION_OVERRIDES = ("images", "model_id", "device", "confidence", "mask_threshold", "grid",
                       "overlap", "duplicate_iou")
EXPORT_OVERRIDES = ("data", "output_format", "project", "upload_as", "batch", "needs_review",
                    "project_type", "group", "split", "limit", "simplify", "copy_images")
PATH_OVERRIDES = ("images", "data", "previews")


def addDetectionArguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--config", type=Path, help="YAML to use instead of labeling.yaml")
    command.add_argument("--images", type=Path, help="folder with the images")
    command.add_argument("--model-id", help="Hugging Face id or local folder of the weights")
    command.add_argument("--device", choices=("auto", "cuda", "cpu"))
    command.add_argument("--confidence", type=float, help="minimum score of a detection")
    command.add_argument("--mask-threshold", type=float, help="pixel probability cut-off")
    command.add_argument("--grid", type=int, nargs=2, metavar=("COLUMNS", "ROWS"),
                         help="zoomed tiles besides the full image; 1 1 turns them off")
    command.add_argument("--overlap", type=float, help="between tiles, fraction of the side")
    command.add_argument("--duplicate-iou", type=float,
                         help="masks above this IoU are the same piece")


def addExportArguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--data", type=Path, help="folder where data/<project>/ is written")
    command.add_argument("--format", dest="output_format", choices=EXPORT_FORMATS,
                         help="export type")
    command.add_argument("--project", help="folder under data/")
    command.add_argument("--upload-as", help="existing Roboflow project to upload to")
    command.add_argument("--batch", help="name of the upload batch in Roboflow")
    command.add_argument("--needs-review", action=argparse.BooleanOptionalAction,
                         help="upload as pre-annotations to approve in Roboflow")
    command.add_argument("--project-type", help="project type in Roboflow")
    command.add_argument("--group", help="annotation group of the project")
    command.add_argument("--split", choices=SPLITS)
    command.add_argument("--limit", type=int, help="label only the first N images")
    command.add_argument("--simplify", type=float, help="higher = polygons with fewer points")
    command.add_argument("--copy-images", action=argparse.BooleanOptionalAction,
                         help="copy the images into the dataset")
    command.add_argument("--redo", action="store_true",
                         help="replace an existing data/<project>/ folder")


def collectOverrides(args: argparse.Namespace, names: tuple[str, ...]) -> dict:
    """The arguments that were actually given, ready for `LabelingConfig.withOverrides`."""
    overrides = {name: getattr(args, name) for name in names
                 if getattr(args, name, None) is not None}
    for name in PATH_OVERRIDES:
        if name in overrides:
            overrides[name] = overrides[name].resolve()
    if "grid" in overrides:
        overrides["grid"] = tuple(overrides["grid"])
    return overrides
