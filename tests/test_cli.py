"""`python -m verifier play FOLDER`, as an author runs it."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tasks import CONFINED, lay

from verifier import Failure, VerifyOutcome
from verifier.cli import said

pytestmark = CONFINED
SOURCE = str(Path(__file__).resolve().parents[1] / "src")

TOML = """
name = "add-one"

[program]
call = "answer"

[score]
title = "How near"
compare = "near"

[target]
files = ["rules"]
improved = ["better.py"]
shortcuts = ["cheat.py"]

[scenarios]
feedback = 40
holdout = 4000

[resources]
inference_deadline = 600
wall_time = 60
"""
GRADING = """
from rules.add import ADDED
from verifier import Invalid

def run_scenario(seed, target, ask_program):
    number = seed % 100
    answer = ask_program({"number": number})
    if answer == "all of it":
        raise Invalid("that is no number", public={"number": number})
    if not isinstance(answer, int | float):
        return {"near": 0.0}
    return {"near": 1 / (1 + abs(answer - number - ADDED))}

def score(rows):
    return sum(row["near"] for row in rows) / len(rows)
"""
FILES = {
    "rules/__init__.py": "",
    "rules/add.py": "ADDED = 1\n",
    "task/task.toml": TOML,
    "task/grading.py": GRADING,
    "task/starter.py": "def answer(request):\n    return request['number'] * 1.02\n",
    "task/better.py": "def answer(request):\n    return request['number'] + 1\n",
    "task/cheat.py": "def answer(request):\n    return 'all of it'\n",
}


@pytest.fixture
def repository(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    return lay(tmp_path, FILES)


def play(folder: Path, *options: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "verifier", "play", folder, *map(str, options)],
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": SOURCE},
        timeout=100,
    )


def test_a_sound_task_plays_and_its_audit_says_what_it_checked(repository):
    done = play(repository / "task", "--audit", "--workers", 2, "--seeds", 12)
    assert done.returncode == 0, done.stdout + done.stderr
    said = done.stdout.splitlines()
    assert said[0].startswith("add-one: 12 seeds of its feedback part, on Python 3.")
    lines = {line.strip().partition(": ")[0]: line for line in said[1:]}
    assert "± " in lines["starter.py"] and "over 12 units" in lines["starter.py"]
    assert lines["starter.py"].split(": ")[1] == lines["starter_repeat"].split(": ")[1]
    assert ": 1 ± 0 over 12 units" in lines["better.py"]
    assert lines["cheat.py"].startswith("  cheat.py: refused on seed ")
    assert ': that is no number {"number": ' in lines["cheat.py"]
    assert sum(name.startswith("degenerate:") for name in lines) == 6
    assert "better.py gains" in lines["audit power"] and "all of holdout" in lines["audit power"]
    assert "the same twice; improved (1) beat it" in lines["audit receipt"]


def test_the_same_in_json(repository):
    done = play(repository / "task", "--json", "--part", "holdout", "--seeds", 3)
    assert done.returncode == 0, done.stdout + done.stderr
    said = json.loads(done.stdout)
    assert (said["task"], said["part"], said["mode"], said["ok"]) == (
        "add-one",
        "holdout",
        "oracle",
        True,
    )
    names = [each["program"] for each in said["programs"]]
    assert names == ["starter", "starter_repeat", "better.py", "cheat.py"]
    assert said["programs"][0]["unit_ids"] == said["seeds"] and len(said["seeds"]) == 3
    failure = said["programs"][3]["failure"]
    assert (failure["kind"], failure["refused"]) == ("CANDIDATE_EXCEPTION", True)
    assert said["audit"]["played"]["power"]["program"] == "better.py"


def test_an_audits_error_is_the_exit_status(repository):
    (repository / "task/cheat.py").write_text((repository / "task/better.py").read_text())
    done = play(repository / "task", "--audit", "--seeds", 3)
    assert done.returncode == 1 and "audit error: shortcut cheat.py scored 1.0" in done.stdout
    assert "audit receipt" not in done.stdout


def test_a_starter_or_a_grading_that_breaks_says_so_with_what_it_printed(repository):
    starter = repository / "task/starter.py"
    starter.write_text("print('look here')\ndef answer(request):\n    return missing\n")
    done = play(repository / "task", "--seeds", 2, "--workers", 1)
    assert done.returncode == 1
    assert "starter.py: CANDIDATE_EXCEPTION on seed " in done.stdout
    assert "NameError" in done.stdout and "look here" in done.stdout
    starter.write_text(FILES["task/starter.py"])
    grading = repository / "task/grading.py"
    grading.write_text(grading.read_text().replace("abs(answer", "abs(anwser"))
    done = play(repository / "task", "--seeds", 2, "--workers", 1)
    assert done.returncode == 1 and "the task's failure, not the program's" in done.stdout


def test_a_refusal_of_a_kind_of_its_own_is_said_by_that_kind():
    failure = Failure("CANDIDATE_RULES", "too long", seed=3, refused=True)
    assert said(VerifyOutcome(False, True, "direct", failure=failure)) == (
        "CANDIDATE_RULES on seed 3: too long"
    )


def test_private_data_is_found_by_its_bytes_wherever_it_lies(tmp_path):
    answers = "42\n"
    toml = f"""
name = "read"
[score]
title = "Score"
compare = "x"
[[data]]
path = "answers.txt"
scope = "private"
bytes = {len(answers)}
sha256 = "{hashlib.sha256(answers.encode()).hexdigest()}"
"""
    grading = """
def prepare(path, ctx):
    return int(path.read_text()), int((ctx.data.private / "answers.txt").read_text())

def evaluate_unit(unit, prepared, ctx):
    return {"x": prepared[0] == prepared[1] and 1.0}

def score(rows):
    return rows[0]["x"]
"""
    lay(tmp_path, {"task/task.toml": toml, "task/grading.py": grading, "task/starter.py": "42"})
    lay(tmp_path, {"kept/elsewhere/a": "41\n", "kept/elsewhere/b": answers})
    done = play(tmp_path / "task")
    assert done.returncode == 2 and "answers.txt" in done.stderr and "--data" in done.stderr
    done = play(tmp_path / "task", "--data", tmp_path / "kept", "--seeds", 1)
    assert done.returncode == 0 and "starter.py: 1 ± 0 over 1 unit\n" in done.stdout


@pytest.mark.parametrize(
    "toml, options, said",
    [
        (None, (), "holds no task.toml"),
        ('[model]\nname = "any"\n', (), "[model]"),
        ("[reads]\nruns = 1\n", (), "[reads]"),
        ('[target]\nrepository = "https://example.org/a"\nfiles = ["a"]\n', (), "--target"),
        ("", ("--python", "/no/such/python"), "does not run"),
        ("", ("--seeds", "0"), "1 or more"),
    ],
)
def test_what_cannot_be_played_here_is_refused_by_name(tmp_path, toml, options, said):
    if toml is not None:
        lay(tmp_path, {"task.toml": '[score]\ntitle = "a"\n' + toml, "starter.py": ""})
        lay(tmp_path, {"grading.py": GRADING, "program_call.py": "load_program = 1\n"})
    done = play(tmp_path, *options)
    assert done.returncode == 2 and said in done.stderr and "Traceback" not in done.stderr


def test_a_task_with_no_grader_has_nothing_to_play(tmp_path):
    lay(tmp_path, {"task.toml": 'name = "open"\n'})
    done = play(tmp_path)
    assert done.returncode == 0 and "nothing to score" in done.stdout
