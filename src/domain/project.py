"""A project in an annotation platform and the metadata of its images."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Project:
    id: str  # `<workspace>/<slug>`
    name: str
    project_type: str
    group: str  # annotation group; platforms without groups leave it empty
    images: int
    unannotated: int = 0
    versions: int = 0

    @property
    def slug(self) -> str:
        return self.id.split("/")[-1]

    def matches(self, name: str) -> bool:
        return name in (self.slug, self.name)

    def row(self) -> str:
        return (f"  {self.slug:32} {self.project_type:22} {self.images:>6} images  "
                f"{self.unannotated:>5} unannotated  {self.versions:>2} versions")


@dataclass(frozen=True)
class ImageMeta:
    """What an export does not carry about an image: its split and whether it is annotated."""

    name: str
    split: str
    annotated: bool
