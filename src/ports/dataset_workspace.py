"""Contract: an annotation platform workspace (Roboflow today; CVAT could be another)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

from src.domain.project import ImageMeta, Project
from src.ports.exported_dataset import ExportedDataset


class DatasetWorkspace(ABC):
    @property
    @abstractmethod
    def url(self) -> str:
        """Identifier of the workspace, shown to the user."""

    @abstractmethod
    def projects(self) -> list[Project]: ...

    @abstractmethod
    def project(self, slug: str) -> Project:
        """The project with that slug; fails if it does not exist."""

    @abstractmethod
    def find(self, name: str) -> Project | None:
        """A project by slug or by name, or None."""

    @abstractmethod
    def metadata(self, slug: str) -> dict[str, ImageMeta]:
        """image id -> original name, split and whether it is annotated."""

    @abstractmethod
    def countAnnotated(self, slug: str) -> Counter:
        """Annotated images per split."""

    @abstractmethod
    def exportAnnotated(self, project: Project, folder: Path) -> ExportedDataset:
        """Downloads every annotated image with its annotations into `folder`."""

    @abstractmethod
    def exportAll(self, slug: str, folder: Path) -> None:
        """Downloads every image of the project, annotated or not, into `folder`."""

    @abstractmethod
    def imageIdOf(self, exported_file_name: str) -> str | None:
        """Id of the image an exported file belongs to."""

    @abstractmethod
    def ensureProject(self, name: str, project_type: str, group: str) -> str:
        """Creates the project if missing and returns its real slug."""

    @abstractmethod
    def uploadFolder(self, folder: Path, slug: str, project_type: str, split: str, batch: str,
                     workers: int | None = None, needs_review: bool = False) -> None:
        """Uploads a folder of images plus annotations to the project. With `needs_review`
        the annotations are pre-annotations: the images wait in the batch until a person
        approves them; otherwise they go straight to `split` of the dataset."""


class WorkspaceConnector(ABC):
    @abstractmethod
    def workspaceId(self, side: str) -> str:
        """Configured workspace id for `source` or `dest`; empty if not set."""

    @abstractmethod
    def connect(self, side: str) -> DatasetWorkspace: ...
