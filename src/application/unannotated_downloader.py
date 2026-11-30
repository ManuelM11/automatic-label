"""`unannotated`: adds the images with no annotation to data/<project>/unannotated/.

Separate from `download` because that export only brings annotated images. The full
export brings every image in the project; the unannotated ones are kept from there.
"""

from __future__ import annotations

import shutil
from collections import Counter

from src.application.migration_use_case import MigrationUseCase
from src.domain.constants import UNANNOTATED
from src.domain.manifest import Manifest
from src.utils.files import UniqueNames, prepareFolder


class UnannotatedDownloader(MigrationUseCase):
    def run(self, slug: str, redo: bool = False) -> None:
        workspace = self._connector.connect("source")
        target = self._data_folder / slug
        manifest = Manifest.load(target)
        folder = target / UNANNOTATED
        prepareFolder(folder, redo)

        metadata = workspace.metadata(slug)
        missing_ids = {image_id for image_id, image_meta in metadata.items()
                       if not image_meta.annotated}
        if not missing_ids:
            print(f"{slug}: no unannotated images")
            return

        raw_export = target / "_export_all"
        shutil.rmtree(raw_export, ignore_errors=True)
        print(f"Downloading the {len(missing_ids)} unannotated images of {slug}...")
        workspace.exportAll(slug, raw_export)
        folder.mkdir()
        names = UniqueNames()
        per_split: Counter = Counter()
        for exported_file in raw_export.rglob("*"):
            image_id = workspace.imageIdOf(exported_file.name)
            if not exported_file.is_file() or image_id not in missing_ids:
                continue
            image_meta = metadata[image_id]
            shutil.copy2(exported_file, folder / names.pick(image_meta.name, exported_file.name))
            per_split[image_meta.split] += 1
        shutil.rmtree(raw_export)

        manifest.unannotated = {"images": len(names), "split_at_source": dict(per_split)}
        manifest.save(target)
        is_complete = len(names) == len(missing_ids)
        print(f"  {len(names)} of {len(missing_ids)} in {folder}"
              + ("" if is_complete else "   <- MISSING, check the export"))
