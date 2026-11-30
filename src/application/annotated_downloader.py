"""`download`: source -> data/<project>/, one folder per split.

Downloads EVERYTHING annotated today, whether or not it is in a version. The split is not
in the export: it is read separately, image by image, and the folders are rebuilt.
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

from src.application.migration_use_case import MigrationUseCase
from src.domain.constants import NO_SPLIT, SPLITS
from src.domain.manifest import Manifest, SplitSummary
from src.domain.project import ImageMeta
from src.ports.dataset_workspace import DatasetWorkspace
from src.ports.exported_dataset import ExportedDataset
from src.utils.files import UniqueNames, prepareFolder


class AnnotatedDownloader(MigrationUseCase):
    def run(self, slug: str, redo: bool = False) -> Manifest:
        workspace = self._connector.connect("source")
        project = workspace.project(slug)
        target = self._data_folder / slug
        prepareFolder(target, redo)

        print(f"Downloading annotated images of {project.id}...")
        raw_export = target / "_export"
        dataset = workspace.exportAnnotated(project, raw_export)

        print("Reading the split of each image...")
        metadata = workspace.metadata(slug)
        per_split, foreign_count = self._group(workspace, dataset, metadata)

        manifest = Manifest(project.id, project.project_type, project.group, dataset.classes)
        for split, images in per_split.items():
            manifest.splits[split] = self._writeSplit(dataset, images, target / split)
        shutil.rmtree(raw_export)
        manifest.save(target)

        unannotated_count = sum(1 for image_meta in metadata.values() if not image_meta.annotated)
        print(f"\nDone in {target}")
        print(manifest.describe())
        print(f"  left out: {unannotated_count} unannotated images"
              + (f", {foreign_count} from another project" if foreign_count else ""))
        return manifest

    @staticmethod
    def _group(workspace: DatasetWorkspace, dataset: ExportedDataset,
               metadata: dict[str, ImageMeta]) -> tuple[dict, int]:
        """split -> {export id: image}, and how many images are not from this project."""
        per_split: dict[str, dict] = {}
        foreign_count = 0
        for image in dataset.images:
            image_id = workspace.imageIdOf(image["file_name"])
            if image_id not in metadata:
                # The export may bring images of another project that shares annotations.
                foreign_count += 1
                continue
            split = metadata[image_id].split
            folder_name = split if split in SPLITS else NO_SPLIT
            per_split.setdefault(folder_name, {})[image["id"]] = image
        return per_split, foreign_count

    @staticmethod
    def _writeSplit(dataset: ExportedDataset, images: dict, folder: Path) -> SplitSummary:
        folder.mkdir(parents=True)
        names = UniqueNames()
        new_images, annotations = [], []
        for image in images.values():
            # Saved with the ORIGINAL name, not the one the platform gave it on export.
            name = names.pick(dataset.originalName(image), image["file_name"])
            shutil.copy2(dataset.folder / image["file_name"], folder / name)
            new_images.append({**image, "file_name": name})
            annotations.extend(dataset.annotationsOf(image["id"]))
        dataset.saveSubset(folder, new_images, annotations)
        per_class = dict(Counter(dataset.className(annotation) for annotation in annotations))
        return SplitSummary(len(new_images), len(annotations), per_class)
