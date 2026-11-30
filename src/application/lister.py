"""`list`: which projects a workspace has."""

from __future__ import annotations

from src.application.migration_use_case import MigrationUseCase


class Lister(MigrationUseCase):
    def run(self, side: str) -> None:
        workspace = self._connector.connect(side)
        print(f"Workspace {workspace.url} ({side}):")
        for project in workspace.projects():
            print(project.row())
