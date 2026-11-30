"""`label`: pre-annotates every image and leaves the dataset in data/<project>/, in the
layout the `upload` command expects."""

from __future__ import annotations

from src.application.piece_detector import PieceDetector
from src.domain.errors import AppError
from src.domain.labeling_job import LabelingJob
from src.domain.manifest import Manifest
from src.ports.dataset_exporter import DatasetExporter
from src.ports.image_source import ImageSource
from src.utils.files import prepareFolder


class AutoLabeler:
    """Only knows the contracts: which model, source and format are used is decided outside."""

    def __init__(self, image_source: ImageSource, detector: PieceDetector,
                 exporter: DatasetExporter, job: LabelingJob) -> None:
        self._image_source = image_source
        self._detector = detector
        self._exporter = exporter
        self._job = job

    def run(self, redo: bool = False) -> Manifest:
        job = self._job
        images_folder = self._image_source.location
        if job.project_folder in (images_folder, *images_folder.parents):
            raise AppError(f"the images are inside {job.project_folder}, which gets replaced; "
                           "keep them in another folder")
        image_paths = self._image_source.listImages()[:job.limit]
        prepareFolder(job.project_folder, redo)
        self._exporter.open(self._detector.classes)

        empty_names = []
        for index, image_path in enumerate(image_paths, start=1):
            image = self._image_source.loadImage(image_path)
            result = self._detector.detect(image)
            written_count = self._exporter.addImage(image_path, image.width, image.height,
                                                    result.detections)
            print(f"[{index}/{len(image_paths)}] {image_path.name}: {written_count} pieces")
            if not written_count:
                empty_names.append(image_path.name)

        self._exporter.close()
        manifest = Manifest(job.source_label, job.project_type, job.group,
                            self._detector.classes, {job.split: self._exporter.summary()},
                            config=job.settings, upload_as=job.upload_as, batch=job.batch,
                            needs_review=job.needs_review)
        manifest.save(job.project_folder)
        print(f"\nDone in {job.project_folder}")
        print(manifest.describe())
        if empty_names:
            print("No pieces detected (not exported):", ", ".join(empty_names))
        if job.next_step:
            print(f"Next: {job.next_step}")
        return manifest
