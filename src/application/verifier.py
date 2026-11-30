"""`verify`: compares the annotated images downloaded with those at the destination."""

from __future__ import annotations

from src.application.migration_use_case import MigrationUseCase
from src.domain.errors import AppError
from src.domain.manifest import Manifest


class Verifier(MigrationUseCase):
    def run(self, project: str, as_name: str | None = None) -> bool:
        """Returns True if every split matches."""
        manifest = Manifest.load(self._data_folder / project)
        expected = manifest.expectedAtDest()
        workspace = self._connector.connect("dest")
        name = as_name or manifest.upload_as or project
        found = workspace.find(name)
        if found is None:
            raise AppError(f"no project '{name}' in {workspace.url}")
        actual = workspace.countAnnotated(found.slug)

        print(f"{'split':8} {'downloaded':>10} {'at dest':>8}")
        all_match = True
        for split in sorted(set(expected) | set(actual)):
            mark = "" if expected[split] == actual[split] else "   <- DIFFERENT"
            all_match &= not mark
            print(f"{split:8} {expected[split]:>10} {actual[split]:>8}{mark}")
        print("\nEverything matches." if all_match else "\nThere are differences: see above.")
        return all_match
