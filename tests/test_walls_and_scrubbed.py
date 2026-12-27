"""The package imports the standard library alone, so that any Python runs it from where it lies.
And this repository is public from its first commit, so no file of it names what is Rosadelmar's
alone: a study, a plan or a pull request of a private repository, a host, a bucket or a login of
ours, or a person's address."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
SOURCES = sorted((TREE / "src" / "verifier").rglob("*.py"))

# A study, by its folder (`LOGIN/NAME-YYYYMMDD`); a plan, by its file, its folder, its date or one
# of its steps or decisions; a pull request of a private repository (its numbers have four digits);
# a run, by its label; a host or a bucket, by the prefix every one of ours has but this package's
# own name, an account's name or a box's; a login, by the folders that name one (a runner's,
# Homebrew's or a test's `person`, is no one's); and a person's address (a test's, at a domain kept
# for examples, is no one's). A word is broken by `(?:)` where this file would otherwise name it.
SCRUBBED = re.compile(
    r"\b[a-z]+/[a-z0-9-]+-20\d{6}\b|evidence/(?:)studies"
    r"|\b20\d\d-\d\d-\d\d_[a-z]|exec-(?:)plans|\bplan (?:of )?\d|\bDecision (?:)log\b"
    r"|\bstep[\s#]+\d[a-z]\b"
    r"|\b(?:vliw|amm-run)-\d+\b"
    r"|#\d{4}\b"
    r"|\brmd-(?!verifier\b)[a-z0-9]|\baws-\d\b|\brosadelmar-(?:euw1|research|tasks)\b|s3:(?:)//"
    r"|\b(?:request|research) (?:)box\b|\bsite (?:)host\b"
    r"|/data/(?:)rosadelmar|/home/(?!runner/|linuxbrew/|person\b)\w|/Users/(?!runner/|Shared/|person\b)\w"
    r"|[\w.+-]+@(?!example\.(?:org|com)\b)[\w-]+\.[a-z][\w.-]*"
)


def _files() -> list[str]:
    """Every file of the tree that Git tracks or would: what a commit of it can hold."""
    listed = ["git", "-C", TREE, "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    names = subprocess.run(listed, check=True, capture_output=True).stdout.decode().split("\0")
    return [name for name in names if name and (TREE / name).is_file()]


def test_no_file_names_what_is_ours_alone():
    files = _files()
    named = {
        name: found.group()
        for name in files
        if (found := SCRUBBED.search((TREE / name).read_text(errors="replace")))
    }
    assert files and named == {}


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.name)
def test_the_package_imports_the_standard_library_alone(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, "an import is by its absolute name"
            found.add(node.module.partition(".")[0])
    assert found <= sys.stdlib_module_names | {"verifier"}
