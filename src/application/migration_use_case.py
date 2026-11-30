"""Base for the migration use cases: each CLI command is one of them, with its own `run`."""

from __future__ import annotations

from pathlib import Path

from src.ports.dataset_workspace import WorkspaceConnector


class MigrationUseCase:
    def __init__(self, connector: WorkspaceConnector, data_folder: Path) -> None:
        self._connector = connector
        self._data_folder = data_folder
