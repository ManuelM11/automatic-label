"""DatasetWorkspace adapter: the only place that talks to the Roboflow SDK."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from src.adapters.coco.coco_exported_dataset import CocoExportedDataset
from src.domain.errors import AppError
from src.domain.project import ImageMeta, Project
from src.ports.dataset_workspace import DatasetWorkspace

# Roboflow renames files on export: `<name>_jpg.rf.<image id>.jpg`.
EXPORT_NAME = re.compile(r"\.rf\.([A-Za-z0-9]+)\.[^.]+$")


class RoboflowWorkspace(DatasetWorkspace):
    def __init__(self, sdk_workspace, license: str, workers: int, retries: int) -> None:
        self._sdk_workspace = sdk_workspace
        self._license = license
        self._workers = workers
        self._retries = retries

    @property
    def url(self) -> str:
        return self._sdk_workspace.url

    def projects(self) -> list[Project]:
        return [Project(id=payload["id"], name=payload["name"], project_type=payload["type"],
                        group=payload["annotation"], images=payload["images"],
                        unannotated=payload.get("unannotated", 0),
                        versions=payload.get("versions", 0))
                for payload in self._sdk_workspace.project_list]

    def project(self, slug: str) -> Project:
        for project in self.projects():
            if project.slug == slug:
                return project
        raise AppError(f"project '{slug}' does not exist in {self.url} (see `list`)")

    def find(self, name: str) -> Project | None:
        # By slug or by name: Roboflow may append a suffix to the slug.
        return next((project for project in self.projects() if project.matches(name)), None)

    def _images(self, slug: str, fields: list[str]) -> Iterator[dict]:
        for page in self._sdk_workspace.project(slug).search_all(fields=fields):
            yield from page

    def metadata(self, slug: str) -> dict[str, ImageMeta]:
        fields = ["id", "name", "split", "annotations"]
        return {image["id"]: ImageMeta(name=image["name"], split=image.get("split") or "none",
                                       annotated=bool(image.get("annotations")))
                for image in self._images(slug, fields)}

    def countAnnotated(self, slug: str) -> Counter:
        per_split: Counter = Counter()
        for image in self._images(slug, ["id", "split", "annotations"]):
            if image.get("annotations"):
                per_split[image.get("split") or "none"] += 1
        return per_split

    def exportAnnotated(self, project: Project, folder: Path) -> CocoExportedDataset:
        # Search export, not version export: with the annotation group only annotated come.
        self._sdk_workspace.search_export(f"project:{project.slug}", format="coco",
                                          location=str(folder), annotation_group=project.group)
        return CocoExportedDataset.singleIn(folder)

    def exportAll(self, slug: str, folder: Path) -> None:
        self._sdk_workspace.search_export(f"project:{slug}", format="coco", location=str(folder))

    def imageIdOf(self, exported_file_name: str) -> str | None:
        match = EXPORT_NAME.search(exported_file_name)
        return match.group(1) if match else None

    def ensureProject(self, name: str, project_type: str, group: str) -> str:
        """Not left to `upload_dataset`: its "get or create" assumes a missing project exists
        (`ws.project()` does not fail) and every image ends in "does not exist" without
        creating anything (happened 2026-11-20)."""
        existing = self.find(name)
        if existing:
            print(f"Existing project: {existing.id}")
            return existing.slug
        created = self._sdk_workspace.create_project(
            project_name=name, project_type=project_type, project_license=self._license,
            annotation=group)
        print(f"Project created: {created.id}")
        return created.id.split("/")[-1]

    def uploadFolder(self, folder: Path, slug: str, project_type: str, split: str, batch: str,
                     workers: int | None = None, needs_review: bool = False) -> None:
        self._sdk_workspace.upload_dataset(
            str(folder), slug, project_type=project_type, project_license=self._license,
            num_workers=workers or self._workers, num_retries=self._retries, batch_name=batch,
            split=split, is_prediction=needs_review)
