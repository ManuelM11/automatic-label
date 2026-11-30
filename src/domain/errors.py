"""Project errors: the CLI prints them as `ERROR: ...` and exits with their code."""

from __future__ import annotations


class AppError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code
