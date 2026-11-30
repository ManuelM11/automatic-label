"""`upload`: data/<project>/ -> destination, one batch per split.

Annotated images with no split at the source go to train in their own batch,
`migration-no-split`, so they can be relocated by hand over there.
"""

from __future__ import annotations

from src.application.migration_use_case import MigrationUseCase
from src.domain.constants import NO_SPLIT, SPLITS
from src.domain.manifest import Manifest, splitAtDest


class Uploader(MigrationUseCase):
    def run(self, project: str, as_name: str | None = None, project_type: str | None = None,
            workers: int | None = None, dry_run: bool = False) -> None:
        manifest = Manifest.load(self._data_folder / project)
        name = as_name or manifest.upload_as or project
        project_type = project_type or manifest.project_type
        workspace_id = self._connector.workspaceId("dest") or "(no destination)"
        print(f"{manifest.source}  ->  {workspace_id}/{name}  [{project_type}]")
        print(manifest.describe())
        if dry_run:
            print("\n--dry-run: nothing was uploaded.")
            return

        workspace = self._connector.connect("dest")
        slug = workspace.ensureProject(name, project_type, manifest.group)
        for split in (*SPLITS, NO_SPLIT):
            if split not in manifest.splits:
                continue
            print(f"\n== {split} ==")
            batch = manifest.batch or f"migration-{split.replace('_', '-')}"
            workspace.uploadFolder(self._data_folder / project / split, slug, project_type,
                                   split=splitAtDest(split), batch=batch, workers=workers,
                                   needs_review=manifest.needs_review)
        if manifest.needs_review:
            print(f"\nUploaded to {slug} as pre-annotations: assign the batch to an annotation "
                  "job at the platform, fix them and approve them into the dataset.")
            return
        if manifest.upload_as:
            # `verify` compares against the whole project, which already had other images.
            print(f"\nUploaded to the existing project {slug}.")
            return
        print("\nUploaded. Check with: uv run main.py verify", project,
              *(["--as", as_name] if as_name else []))
