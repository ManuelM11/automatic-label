"""Folder and file-name helpers shared by use cases and adapters."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.domain.errors import AppError


def prepareFolder(folder: Path, redo: bool) -> None:
    """Frees `folder`: if it exists, it is only deleted with `redo`."""
    if not folder.exists():
        return
    if not redo:
        raise AppError(f"{folder} already exists; use --redo to replace it")
    shutil.rmtree(folder)


class UniqueNames:
    """Hands out names without repeats: if the preferred one is taken, uses the fallback."""

    def __init__(self) -> None:
        self._used_names: set[str] = set()

    def pick(self, preferred: str | None, fallback: str) -> str:
        name = preferred or fallback
        if name in self._used_names:
            name = fallback
        self._used_names.add(name)
        return name

    def __len__(self) -> int:
        return len(self._used_names)
