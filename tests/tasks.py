"""Small tasks and their programs, each laid in a folder of its own."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

from verifier.confine import can_confine

LINUX = sys.platform == "linux"
CONFINED = pytest.mark.skipif(not can_confine(), reason="this computer cannot confine a process")
ON_LINUX = pytest.mark.skipif(not LINUX, reason="a Mac's processes are not forked")

SCORE = "\ndef score(rows):\n    return sum(row['x'] for row in rows) / len(rows)\n"
COMPARE = '\n[score]\ntitle = "Score"\ncompare = "x"\n'
CALL = '[program]\ncall = "answer"\n'


class Scalar:
    """A number of a library's own, as NumPy's are: of no dimensions, with an `item`."""

    ndim = 0

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def lay(folder: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(textwrap.dedent(text))
    return folder


def task(folder: Path, grading: str, toml: str = "", program: str = "", **files: str):
    """A task whose grading scores the mean of `x`, and one program of it: their two folders. A
    file is named by its path, with `__` for `/` and its suffix after the last `_`."""
    held = {"task.toml": toml + COMPARE, "grading.py": textwrap.dedent(grading) + SCORE}
    for name, text in files.items():
        stem, _, suffix = name.replace("__", "/").rpartition("_")
        held[f"{stem}.{suffix}"] = text
    return lay(folder / "task", held), lay(folder / "program", {"program.py": program})
