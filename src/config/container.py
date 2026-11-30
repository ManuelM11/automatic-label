"""Composition root: the one place that decides which adapter fulfils each contract."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from src.adapters.coco.coco_exporter import CocoExporter
from src.adapters.filesystem.folder_image_source import FolderImageSource
from src.adapters.roboflow.roboflow_connector import RoboflowConnector
from src.adapters.sam3.sam3_segmenter import Sam3Segmenter
from src.adapters.yolo_seg.yolo_seg_exporter import YoloSegExporter
from src.application.annotated_downloader import AnnotatedDownloader
from src.application.auto_labeler import AutoLabeler
from src.application.lister import Lister
from src.application.piece_detector import PieceDetector
from src.application.previewer import Previewer
from src.application.unannotated_downloader import UnannotatedDownloader
from src.application.uploader import Uploader
from src.application.verifier import Verifier
from src.config.labeling import LabelingConfig
from src.config.migration import MigrationConfig
from src.domain.labeling_job import LabelingJob
from src.ports.dataset_exporter import DatasetExporter


class Container:
    def autoLabeler(self, overrides: dict | None = None,
                    config_file: Path | None = None) -> AutoLabeler:
        """`overrides` replace what the YAML says, field by field."""
        config = LabelingConfig.load(config_file).withOverrides(overrides or {})
        export = config.export
        settings = {name: asdict(getattr(config, name))
                    for name in ("sam3", "tiling", "merging", "export")}
        # Only the COCO layout is what `upload` sends to Roboflow.
        next_step = (f"uv run main.py upload {export.project} --dry-run"
                     if export.output_format == "coco" else "")
        job = LabelingJob(export.project, config.data / export.project, export.project_type,
                          export.group, export.split, export.limit,
                          f"sam3-preannotated ({config.sam3.model_id})", settings,
                          export.upload_as, export.batch, export.needs_review, next_step)
        return AutoLabeler(FolderImageSource(config.images), self._detector(config),
                           self._exporter(config, job), job)

    def previewer(self, overrides: dict | None = None,
                  config_file: Path | None = None) -> Previewer:
        config = LabelingConfig.load(config_file).withOverrides(overrides or {})
        return Previewer(FolderImageSource(config.images), self._detector(config),
                         config.previews)

    @staticmethod
    def _detector(config: LabelingConfig) -> PieceDetector:
        sam3 = config.sam3
        segmenter = Sam3Segmenter(sam3.model_id, sam3.device, sam3.confidence,
                                  sam3.mask_threshold, sam3.prompts)
        return PieceDetector(segmenter, config.tiling, config.merging)

    @staticmethod
    def _exporter(config: LabelingConfig, job: LabelingJob) -> DatasetExporter:
        export = config.export
        split_folder = job.project_folder / export.split
        if export.output_format == "yolo_seg":
            return YoloSegExporter(split_folder, export.simplify, export.copy_images)
        return CocoExporter(split_folder, export.simplify, export.copy_images,
                            description=f"Pre-annotated with {config.sam3.model_id}")

    def lister(self) -> Lister:
        return self._migration(Lister)

    def annotatedDownloader(self) -> AnnotatedDownloader:
        return self._migration(AnnotatedDownloader)

    def unannotatedDownloader(self) -> UnannotatedDownloader:
        return self._migration(UnannotatedDownloader)

    def uploader(self) -> Uploader:
        return self._migration(Uploader)

    def verifier(self) -> Verifier:
        return self._migration(Verifier)

    @staticmethod
    def _migration(use_case_class):
        config = MigrationConfig.load()
        upload = config.upload
        connector = RoboflowConnector(upload.license, upload.workers, upload.retries)
        return use_case_class(connector, config.data)
