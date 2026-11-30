"""Driving adapter: turns command-line arguments into use case calls and exit codes."""

from __future__ import annotations

import sys
from argparse import Namespace

from src.adapters.cli.label_arguments import (DETECTION_OVERRIDES, EXPORT_OVERRIDES,
                                              collectOverrides)
from src.adapters.cli.parser import createParser
from src.config.container import Container
from src.config.environment import Environment
from src.domain.errors import AppError

DIFFERENCES_CODE = 2


class CommandLineApp:
    def __init__(self, container: Container | None = None) -> None:
        self._container = container or Container()
        self._commands = {
            "label": self._label,
            "preview": self._preview,
            "list": self._list,
            "download": self._download,
            "unannotated": self._unannotated,
            "upload": self._upload,
            "verify": self._verify,
        }

    def run(self, arguments: list[str] | None = None) -> int:
        args = createParser().parse_args(arguments)
        Environment.load()
        try:
            return self._commands[args.command](args) or 0
        except AppError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return error.code

    def _label(self, args: Namespace) -> None:
        overrides = collectOverrides(args, DETECTION_OVERRIDES + EXPORT_OVERRIDES)
        config_file = args.config.resolve() if args.config else None
        self._container.autoLabeler(overrides, config_file).run(args.redo)

    def _preview(self, args: Namespace) -> None:
        overrides = collectOverrides(args, DETECTION_OVERRIDES + ("previews",))
        config_file = args.config.resolve() if args.config else None
        image_path = args.image.resolve() if args.image else None
        self._container.previewer(overrides, config_file).run(image_path, args.background)

    def _list(self, args: Namespace) -> None:
        self._container.lister().run(args.side)

    def _download(self, args: Namespace) -> None:
        self._container.annotatedDownloader().run(args.project, args.redo)

    def _unannotated(self, args: Namespace) -> None:
        self._container.unannotatedDownloader().run(args.project, args.redo)

    def _upload(self, args: Namespace) -> None:
        self._container.uploader().run(args.project, args.as_name, args.project_type,
                                       args.workers, args.dry_run)

    def _verify(self, args: Namespace) -> int:
        all_match = self._container.verifier().run(args.project, args.as_name)
        return 0 if all_match else DIFFERENCES_CODE
