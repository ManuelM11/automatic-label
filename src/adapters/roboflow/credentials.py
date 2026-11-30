"""Roboflow keys. They come from the ENVIRONMENT (.env), never as arguments: those end up
in the shell history."""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.domain.errors import AppError


@dataclass(frozen=True)
class Credentials:
    """Workspace and API key for one side of the migration (`source` or `dest`)."""

    side: str
    workspace: str
    api_key: str

    @staticmethod
    def workspaceOf(side: str) -> str:
        return os.environ.get(f"ROBOFLOW_WORKSPACE_{side.upper()}", "")

    @classmethod
    def fromEnv(cls, side: str) -> Credentials:
        suffix = side.upper()
        workspace = cls.workspaceOf(side)
        api_key = os.environ.get(f"ROBOFLOW_API_KEY_{suffix}", "")
        if not workspace or not api_key:
            raise AppError(
                f"missing ROBOFLOW_WORKSPACE_{suffix} or ROBOFLOW_API_KEY_{suffix} in .env")
        return cls(side, workspace, api_key)
