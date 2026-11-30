"""Entry point.

    uv run main.py label [--limit N]            labels a folder of images with SAM3

Roboflow migration (secondary tool):

    uv run main.py list [--side dest]           which projects exist
    uv run main.py download <project>           source -> data/<project>/
    uv run main.py unannotated <project>        adds data/<project>/unannotated/
    uv run main.py upload <project> [--as S]    data/<project>/ -> destination (--dry-run first)
    uv run main.py verify <project> [--as S]    counts annotated images on both sides
"""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    # UTF-8 mode can only be enabled at startup: on Windows it keeps the console and the
    # Roboflow SDK from reading/writing with the local encoding.
    if not sys.flags.utf8_mode:
        return subprocess.call([sys.executable, "-X", "utf8", *sys.argv])
    from src.adapters.cli.command_line_app import CommandLineApp

    return CommandLineApp().run()


if __name__ == "__main__":
    sys.exit(main())
