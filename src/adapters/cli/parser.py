"""Command-line arguments."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.adapters.cli.label_arguments import addDetectionArguments, addExportArguments
from src.domain.constants import SIDES

DESCRIPTION = "Pre-annotation of images with SAM3, plus upload/migration to Roboflow."


def createParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description=DESCRIPTION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    label = subparsers.add_parser("label", help="every image -> data/<project>/ for `upload`")
    addDetectionArguments(label)
    addExportArguments(label)

    preview = subparsers.add_parser("preview", help="one image: saves original | segmentation")
    preview.add_argument("image", nargs="?", type=Path, help="default: the first of the folder")
    preview.add_argument("--background", choices=("image", "black"), default="image")
    preview.add_argument("--previews", type=Path, help="folder where the preview is saved")
    addDetectionArguments(preview)

    _addMigrationCommands(subparsers)
    return parser


def _addMigrationCommands(subparsers) -> None:
    listing = subparsers.add_parser("list", help="which Roboflow projects exist")
    listing.add_argument("--side", choices=SIDES, default="source")

    download = subparsers.add_parser("download", help="source -> data/<project>/")
    download.add_argument("project", help="slug at the source, e.g. my-project-ab1cd")
    download.add_argument("--redo", action="store_true", help="delete the download and redo it")

    unannotated = subparsers.add_parser("unannotated", help="download the unannotated images")
    unannotated.add_argument("project")
    unannotated.add_argument("--redo", action="store_true")

    upload = subparsers.add_parser("upload", help="data/<project>/ -> destination")
    upload.add_argument("project")
    upload.add_argument("--as", dest="as_name", help="slug/name at the destination")
    upload.add_argument("--type", dest="project_type",
                        help="project type at the destination (default: the source's)")
    upload.add_argument("--workers", type=int, help="default: the one in migration.yaml")
    upload.add_argument("--dry-run", action="store_true", help="show what would be uploaded")

    verify = subparsers.add_parser("verify", help="count annotated images on both sides")
    verify.add_argument("project")
    verify.add_argument("--as", dest="as_name")
