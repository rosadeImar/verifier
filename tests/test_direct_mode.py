"""A grading that reads the program as an artifact: it is prepared once, on one core, and its
units are then played on all of them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tasks import CONFINED, LINUX, ON_LINUX, lay, task

import verifier
from verifier import Invalid, Unit, build_candidate, engine, verify_candidate

pytestmark = CONFINED


@pytest.fixture(params=["forked", "fresh"])
def workers_are(request, monkeypatch):
    """A verification whose workers are forked, and one whose are fresh processes, as a Mac's."""
    if request.param == "forked" and not LINUX:
        pytest.skip("a Mac's processes are not forked")
    monkeypatch.setattr(engine, "FORK", request.param == "forked")
    return request.param


REFUSES = """
from verifier import Invalid
print("imported")

def prepare(path, ctx):
    if "bad" in path.read_text():
        raise Invalid("a bad program", kind="CANDIDATE_RULES", public={"line": 3})
    return path

def evaluate_unit(unit, prepared, ctx):
    print("played")
    return {"x": 1.0}
"""


def test_a_program_that_prepare_refuses_starts_no_worker(tmp_path, workers_are):
    folder, program = task(tmp_path, REFUSES, program="bad")
    done = verify_candidate(folder, program, range(64), workers=4)
    assert not done.ok and done.graded and done.score is None and done.rows == []
    failure = done.failure
    assert (failure.kind, failure.message) == ("CANDIDATE_RULES", "a bad program")
    assert failure.public == {"line": 3.0} and type(failure.public["line"]) is float
    assert failure.refused
    # One process imported the grading, and none played.
    assert failure.stdout_tail == "imported\n"
    (program / "program.py").write_text("good")
    assert verify_candidate(folder, program, range(8), workers=4).score == 1.0


@ON_LINUX
def test_four_workers_share_what_prepare_made_without_a_copy(tmp_path):
    grading = """
    import os, time
    def prepare(path, ctx):
        assert ctx.workers == 1
        return {"pid": os.getpid(), "table": list(range(200_000))}
    def evaluate_unit(unit, prepared, ctx):
        time.sleep(0.05)
        return {"x": unit.seed, "worker": os.getpid(), "parent": os.getppid(),
                "prepared": prepared["pid"], "at": id(prepared["table"])}
    """
    folder, program = task(tmp_path, grading)
    done = verify_candidate(folder, program, range(16), workers=4)
    assert done.ok and done.workers == 4 and done.score == 7.5
    assert [row["x"] for row in done.rows] == list(range(16))
    assert len({row["worker"] for row in done.rows}) == 4
    # Each is a child of the process that prepared, and has the table where that one made it.
    assert {row["parent"] for row in done.rows} == {row["prepared"] for row in done.rows}
    assert len({(row["prepared"], row["at"]) for row in done.rows}) == 1
    assert done.marginal["mean"] == 7.5 and done.evaluate_seconds >= 0.2


def test_a_batch_has_every_core_and_answers_in_the_units_order(tmp_path, workers_are):
    grading = """
    from concurrent.futures import ThreadPoolExecutor
    def prepare(path, ctx):
        return int(path.read_text())
    def evaluate_batch(units, prepared, ctx):
        with ThreadPoolExecutor(ctx.workers) as pool:
            return list(pool.map(lambda u: {"x": u.seed * prepared, "cores": ctx.workers}, units))
    def evaluate_unit(unit, prepared, ctx):
        raise AssertionError("the batch comes first")
    """
    folder, program = task(tmp_path, grading, program="3")
    done = verify_candidate(folder, program, [5, 1, 2], workers=3)
    assert done.failure is None and done.mode == "direct"
    assert done.rows == [
        {"x": 15.0, "cores": 3.0},
        {"x": 3.0, "cores": 3.0},
        {"x": 6.0, "cores": 3.0},
    ]


def test_a_grading_chooses_its_units(tmp_path, workers_are):
    grading = """
    from verifier import Unit
    def units(part, data, seeds):
        cases = ["a", "b"] if part == "holdout" else ["c"]
        chosen = [Unit(id=f"{case}{seed}", seed=seed, group=case, payload={"case": case})
                  for case in cases for seed in seeds]
        return [*chosen, 9]
    def evaluate_unit(unit, prepared, ctx):
        return {"x": unit.seed, "a": float((unit.payload or {}).get("case") == "a")}
    """
    folder, program = task(tmp_path, grading)
    done = verify_candidate(folder, program, [1, 2], part="holdout", workers=3)
    assert done.unit_ids == ["a1", "a2", "b1", "b2", 9]
    assert done.groups == ["a", "a", "b", "b", None]
    assert [row["a"] for row in done.rows] == [1, 1, 0, 0, 0]
    assert verify_candidate(folder, program, [1, 2]).unit_ids == ["c1", "c2", 9]


BUILDS = """
from pathlib import Path
from verifier import Invalid

def build_program(program, built):
    text = program.read_text()
    if "broken" in text:
        raise Invalid("does not compile", public={"line": 2})
    (built / "bin").mkdir()
    (built / "bin/tool").write_text("#!/bin/sh\\necho 7\\n")
    (built / "bin/tool").chmod(0o755)
    (built / "table").write_text(text)

def tried(call, *given):
    try:
        call(*given)
    except PermissionError:
        return "refused"
    return "done"

def check_program(program, built):
    changes = [tried((built / "table").write_text, "x"), tried((built / "new").write_text, "x"),
               tried((built / "table").unlink)]
    if changes != ["refused"] * 3:
        raise Invalid(f"a check changed the build: {changes}")
    if "odd" in (built / "table").read_text():
        raise Invalid("the check refused it")
"""
READS_ITS_BUILD = """
def evaluate_unit(unit, prepared, ctx):
    return {"x": float((ctx.built / "table").read_text())}
"""


@pytest.mark.parametrize("where", ["program_call.py", "grading.py"])
def test_a_build_is_checked_and_graded_as_it_was_left(tmp_path, where):
    apart = where == "program_call.py"
    folder, program = task(
        tmp_path,
        READS_ITS_BUILD if apart else BUILDS + READS_ITS_BUILD,
        program="42",
        **({"program_call_py": BUILDS} if apart else {}),
    )
    built = tmp_path / "built"
    made = build_candidate(folder, program, built, cores=2)
    assert made.ok and made.failure is None and made.built_dir == built.resolve()
    modes = {path.name: path.stat().st_mode & 0o777 for path in (built, *built.rglob("*"))}
    assert modes == {"built": 0o555, "bin": 0o555, "tool": 0o555, "table": 0o444}
    assert verify_candidate(folder, program, [1], built_dir=built).score == 42
    # A verification with no build at hand makes its own.
    assert verify_candidate(folder, program, [1]).score == 42
    engine._remove(built)
    for text, message in (("broken", "does not compile"), ("odd", "the check refused it")):
        (program / "program.py").write_text(text)
        made = build_candidate(folder, program, tmp_path / text)
        assert not made.ok and made.built_dir is None
        assert (made.failure.kind, made.failure.message) == ("CANDIDATE_EXCEPTION", message)
        assert verify_candidate(folder, program, [1]).failure.message == message
        engine._remove(tmp_path / text)


def test_a_build_leaves_no_process_and_reads_nothing_the_task_hides(tmp_path):
    building = """
    import subprocess, sys
    from pathlib import Path
    def build_program(program, built):
        exec(program.read_text(), {"built": built})
    """
    hides = """
import subprocess, sys
later = "import os, sys, time; os.setsid(); time.sleep(1); open(sys.argv[1], 'w').close()"
subprocess.Popen([sys.executable, "-c", later, str(built / "late")])
(built / "x").write_text("1")
"""
    grading = "def evaluate_unit(unit, prepared, ctx):\n    return {'x': 1.0}\n"
    folder, program = task(
        tmp_path,
        grading,
        '[[data]]\npath = "answers"\nscope = "private"\n',
        hides,
        program_call_py=building,
        private__answers_txt="42",
    )
    made = build_candidate(folder, program, tmp_path / "built")
    assert made.ok, made.failure
    time.sleep(1.5)
    assert os.listdir(made.built_dir) == ["x"]
    for hidden in (folder / "grading.py", folder / "private/answers.txt"):
        (program / "program.py").write_text(f"open({str(hidden)!r}).read()")
        made = build_candidate(folder, program, tmp_path / hidden.name)
        assert made.failure.kind == "CANDIDATE_EXCEPTION"
        assert "PermissionError" in made.failure.message


def test_a_build_that_runs_past_its_time_is_the_programs_failure(tmp_path):
    builder = "import time\ndef build_program(program, built):\n    time.sleep(60)\n"
    folder, program = task(tmp_path, READS_ITS_BUILD, program_call_py=builder)
    started = time.monotonic()
    made = build_candidate(folder, program, tmp_path / "built", timeout=1)
    assert made.failure.kind == "CANDIDATE_TIMEOUT" and time.monotonic() - started < 20


@pytest.mark.parametrize(
    "grading, message",
    [
        ("def prepare(path, ctx):\n    return 1 / 0\n", "ZeroDivisionError"),
        ("def units(part, data, seeds):\n    return []\n", "no units"),
        ("import no_such_module\n", "no_such_module"),
    ],
)
def test_a_gradings_own_fault_is_the_tasks_failure(tmp_path, grading, message, workers_are):
    folder, program = task(tmp_path, grading + "def evaluate_unit(u, p, c):\n    return {'x': 1}\n")
    failure = verify_candidate(folder, program, [1, 2], workers=2).failure
    assert failure.kind == "TASK_FAILURE" and message in failure.message
    assert not failure.refused


# How a process may end, and what is said of it. A Python ignores SIGPIPE until it is told not to.
ENDS = {
    "os._exit(3)": "exited with status 3",
    "os.kill(os.getpid(), 9)": "was killed by signal 9",
    "signal.signal(13, signal.SIG_DFL), os.kill(os.getpid(), 13)": "was killed by signal 13",
}


@pytest.mark.parametrize("how", ENDS)
@pytest.mark.parametrize("where", ["prepare", "evaluate_unit", "evaluate_batch", "score"])
def test_a_grading_whose_process_dies_is_the_tasks_failure(tmp_path, where, how, workers_are):
    grading = """
    import os
    def prepare(path, ctx):
        return path
    def evaluate_unit(unit, prepared, ctx):
        return {"x": 1}
    """
    folder, program = task(tmp_path, grading)
    with (folder / "grading.py").open("a") as written:
        written.write(f"\nimport signal\ndef {where}(*given):\n    {how}\n")
    failure = verify_candidate(folder, program, [8, 8], workers=2).failure
    assert failure.kind == "TASK_FAILURE"
    assert failure.message == f"the grading's process {ENDS[how]}"
    assert failure.seed == (8 if where == "evaluate_unit" else None)


@pytest.mark.parametrize("how", ENDS)
@pytest.mark.parametrize("role", ["build", "check"])
def test_a_build_whose_process_dies_says_how(tmp_path, role, how):
    steps = "import os, signal\ndef build_program(*given):\n    pass\n"
    steps += f"def check_program(*given):\n    pass\ndef {role}_program(*given):\n    {how}\n"
    folder, program = task(tmp_path, READS_ITS_BUILD, program_call_py=steps)
    failure = build_candidate(folder, program, tmp_path / "built").failure
    assert (failure.kind, failure.message) == ("CANDIDATE_EXCEPTION", f"its {role} {ENDS[how]}")


# A process that ends well before it said how it went, and one that says what no frame of ours does
# and lives on.
BREAKS_OFF = """
import contextlib, os, time
def leaves(*given):
    os._exit(0)
def babbles(*given):
    for number in range(3, 64):
        with contextlib.suppress(OSError):
            os.write(number, b"\\xff" * 8)
    time.sleep(60)
def evaluate_unit(unit, prepared, ctx):
    return {"x": 1}
"""


@pytest.mark.parametrize("how", ["leaves", "babbles"])
def test_a_process_that_breaks_off_fails_and_is_not_waited_for(tmp_path, how):
    grading, program = task(tmp_path / "grades", f"{BREAKS_OFF}prepare = {how}\n")
    unit = "def evaluate_unit(unit, prepared, ctx):\n    return {'x': 1}\n"
    builder = f"{BREAKS_OFF}def build_program(*given):\n    {how}()\n"
    building, _ = task(tmp_path / "builds", unit, program_call_py=builder)
    started = time.monotonic()
    graded = verify_candidate(grading, program, [1]).failure
    built = build_candidate(building, program, tmp_path / "built").failure
    assert time.monotonic() - started < engine.GRACE_SECONDS
    assert (graded.kind, built.kind) == ("TASK_FAILURE", "CANDIDATE_EXCEPTION")
    if how == "leaves":
        assert graded.message == "the grading's process ended, saying nothing"
        assert built.message == "its build ended before it was done"


def test_what_is_excluded_is_taken_out_of_every_folder_that_holds_it_or_lies_in_it(tmp_path):
    lay(tmp_path, {"task/private/sub/answer": "", "task/rules": "", "beside/file": "", "one": ""})
    root, private = tmp_path.resolve(), tmp_path.resolve() / "task/private"
    (root / "to-private").symlink_to(private)
    (root / "to-beside").symlink_to(root / "beside")

    def granted(path, *excluded):
        return sorted(engine._exclude_paths(path, excluded))

    # What lies in it, by its own name or by a link to it.
    for path in (private, private / "sub", private / "sub/answer", root / "to-private/sub"):
        assert granted(path, private) == []
    # What holds none of it is granted as it is named.
    assert granted(root / "beside", private) == [root / "beside"]
    assert granted(root / "to-beside", private) == [root / "to-beside"]
    assert granted(root, root.parent / "elsewhere") == [root]
    # What holds some of it is granted by its entries, and no link is followed.
    beside = [root / "beside", root / "one"]
    assert granted(root, private) == [*beside, root / "task/rules"]
    assert granted(root, private, root / "one", private / "sub") == [beside[0], root / "task/rules"]
    assert granted(root, root / "task/private/none") == [
        *beside,
        private / "sub",
        private.with_name("rules"),
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists any folder")
def test_a_folder_that_holds_what_is_excluded_and_cannot_be_listed_grants_nothing(tmp_path):
    lay(tmp_path, {"shut/private/answer": "", "shut/file": "", "beside": ""})
    root = tmp_path.resolve()
    (root / "shut").chmod(0o311)
    try:
        assert list(engine._exclude_paths(root, [root / "shut/private"])) == [root / "beside"]
    finally:
        (root / "shut").chmod(0o755)


# What a library's own number is, for a grading that has no such library.
SCALAR = """
class Scalar:
    ndim = 0
    def __init__(self, value):
        self.value = value
    def item(self):
        return self.value
"""


@pytest.mark.parametrize(
    "row, message",
    [
        ("{'y': 1.0}", "x among them"),
        ("{'x': float('nan')}", "finite"),
        ("{'x': True}", "finite"),
        ("{'x': Scalar(True)}", "finite"),
        ("{'x': '1'}", "finite"),
        ("{'x': 1.0, str(unit.seed): 1.0}", "the same numbers"),
        ("[1.0]", "a dict of its numbers"),
    ],
)
def test_a_row_is_finite_numbers_by_the_same_names(tmp_path, row, message):
    grading = f"def evaluate_unit(unit, prepared, ctx):\n    return {row}\n"
    folder, program = task(tmp_path, SCALAR + grading)
    failure = verify_candidate(folder, program, [1, 2], workers=2).failure
    assert failure.kind == "TASK_FAILURE" and message in failure.message


def test_a_row_and_a_score_may_be_a_librarys_own_numbers(tmp_path):
    grading = """
    from fractions import Fraction
    def evaluate_unit(unit, prepared, ctx):
        return {"x": Scalar(unit.seed), "third": Fraction(1, 4)}
    """
    folder, program = task(tmp_path, grading)
    with (folder / "grading.py").open("a") as written:
        written.write(SCALAR + "def score(rows):\n    return Scalar(sum(r['x'] for r in rows))\n")
    done = verify_candidate(folder, program, [1, 2])
    assert done.failure is None and done.score == 3
    assert done.rows == [{"x": 1.0, "third": 0.25}, {"x": 2.0, "third": 0.25}]


@pytest.mark.parametrize("score", ["float('inf')", "True", "None", "Scalar(True)"])
def test_a_score_is_a_finite_number(tmp_path, score):
    grading = "def evaluate_unit(unit, prepared, ctx):\n    return {'x': 1}\n"
    folder, program = task(tmp_path, grading)
    with (folder / "grading.py").open("a") as written:
        written.write(f"\n{SCALAR}def score(rows):\n    return {score}\n")
    failure = verify_candidate(folder, program, [1]).failure
    assert failure.kind == "TASK_FAILURE" and "a finite number" in failure.message


@pytest.mark.parametrize("missing", ["score", "evaluator"])
def test_a_grading_that_defines_too_little_starts_no_process(tmp_path, missing):
    folder, program = task(tmp_path, "def evaluate_unit(u, p, c):\n    return {'x': 1}\n")
    text = (folder / "grading.py").read_text()
    kept = text.split("def score")[0] if missing == "score" else "def score(rows):\n    return 1\n"
    (folder / "grading.py").write_text(kept)
    failure = verify_candidate(folder, program, [1], python="/no/such/python").failure
    assert failure.kind == "TASK_FAILURE" and "defines no" in failure.message


def test_a_task_with_nothing_to_grade_does_no_work(tmp_path):
    (tmp_path / "task.toml").write_text('name = "open"\n')
    stub = "def run_scenario(seed, target, ask):\n    return {'no_grader': 0}\n"
    for grading in (None, stub):
        if grading is not None:
            (tmp_path / "grading.py").write_text(grading)
        done = verify_candidate(tmp_path, tmp_path / "none", [1], python="/no/such/python")
        assert done == verifier.VerifyOutcome(ok=True, graded=False, mode="ungraded")


def test_the_first_unit_to_fail_ends_the_rest(tmp_path, workers_are):
    grading = """
    import time
    from verifier import Invalid
    def evaluate_unit(unit, prepared, ctx):
        if unit.seed == 1:
            raise Invalid("wrong", public={"case": unit.seed})
        time.sleep(60)
    """
    folder, program = task(tmp_path, grading)
    started = time.monotonic()
    failure = verify_candidate(folder, program, range(4), workers=4).failure
    assert (failure.message, failure.seed, failure.public) == ("wrong", 1, {"case": 1.0})
    assert time.monotonic() - started < 20


def test_a_program_that_runs_past_its_time_is_told_from_a_task_that_does(tmp_path, workers_are):
    unit = "def evaluate_unit(unit, prepared, ctx):\n    time.sleep(60)\n"
    slow, program = task(tmp_path / "slow", "import time\n" + unit)
    assert verify_candidate(slow, program, [1], timeout=2).failure.kind == "CANDIDATE_TIMEOUT"
    stuck, program = task(tmp_path / "stuck", "import time\ntime.sleep(60)\n" + unit)
    assert verify_candidate(stuck, program, [1], timeout=2).failure.kind == "TASK_FAILURE"


def test_a_unit_that_runs_tools_has_an_empty_scratch_folder_and_leaves_nothing(
    tmp_path, workers_are
):
    grading = """
    import os, subprocess
    def evaluate_unit(unit, prepared, ctx):
        found = os.listdir(ctx.scratch)
        subprocess.run(["/bin/sh", "-c", 'echo 7 > "$TMPDIR/tool"; sleep 60 &'], check=True)
        here = os.getcwd() == str(ctx.scratch) == os.environ["TMPDIR"]
        made = float((ctx.scratch / "tool").read_text())
        return {"x": made, "found": len(found), "here": int(here)}
    """
    folder, program = task(tmp_path, grading, "[program]\ntools = true\n")
    done = verify_candidate(folder, program, range(4), workers=2)
    assert done.failure is None
    assert done.rows == [{"x": 7.0, "found": 0.0, "here": 1.0}] * 4


def test_a_task_without_tools_writes_and_starts_nothing(tmp_path, workers_are):
    grading = """
    import os
    from pathlib import Path
    def tried(call, *given):
        try:
            call(*given)
        except OSError:
            return 0
        return 1
    def evaluate_unit(unit, prepared, ctx):
        return {"x": tried((prepared.parent / "new").write_text, "x"), "starts": tried(os.fork)}
    """
    folder, program = task(tmp_path, grading)
    done = verify_candidate(folder, program, [1, 2], workers=2)
    assert done.failure is None
    assert done.rows == [{"x": 0.0, "starts": 0.0}] * 2 or os.geteuid() == 0


def test_a_programs_link_to_what_the_task_hides_is_refused(tmp_path):
    grading = "def evaluate_unit(unit, prepared, ctx):\n    return {'x': 1}\n"
    toml = '[[data]]\npath = "answers.txt"\nscope = "private"\n'
    folder, program = task(tmp_path, grading, toml, private__answers_txt="42")
    (program / "notes").symlink_to(folder / "private/answers.txt")
    failure = verify_candidate(folder, program, [1]).failure
    assert failure.kind == "CANDIDATE_EXCEPTION" and "notes is a link" in failure.message


def test_a_grading_may_stop_early(tmp_path):
    grading = """
    def rungs(total):
        return [2, 4, total]
    def early_stop(rows, rung):
        return rung == 1 and len(rows) == 4
    def evaluate_unit(unit, prepared, ctx):
        return {"x": unit.seed}
    """
    folder, program = task(tmp_path, grading)
    done = verify_candidate(folder, program, range(100), workers=3)
    assert done.unit_ids == [0, 1, 2, 3] and len(done.rows) == 4 and done.score == 1.5


def test_a_python_that_has_no_verifier_runs_a_grading_that_imports_it(tmp_path):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", tmp_path / "venv"], check=True)
    python = tmp_path / "venv/bin/python"
    held = subprocess.run([python, "-I", "-c", "import verifier"], capture_output=True)
    assert held.returncode != 0
    grading = """
    import sys
    from verifier import Unit
    def evaluate_unit(unit, prepared, ctx):
        return {"x": float(sys.prefix != sys.base_prefix)}
    """
    folder, program = task(tmp_path, grading)
    done = verify_candidate(folder, program, [1], python=str(python))
    assert done.failure is None and done.score == 1.0


@ON_LINUX
def test_a_callers_sandbox_wraps_each_process_and_is_told_its_paths(tmp_path):
    grading = (
        "import os\ndef evaluate_unit(unit, prepared, ctx):\n    return {'x': os.environ['IN']}\n"
    )
    folder, program = task(tmp_path, grading.replace("os.environ['IN']", "int(os.environ['IN'])"))
    wrapped = []

    def wrap(argv, *, readable, writable):
        wrapped.append((set(readable), list(writable)))
        return ["/usr/bin/env", "IN=5", *argv]

    done = verify_candidate(folder, program, [1], wrap_command=wrap, confine_fs=False)
    assert done.failure is None and done.score == 5
    ((readable, writable),) = wrapped
    assert {folder.resolve(), program.resolve()} <= readable and writable == []


@ON_LINUX
def test_a_callers_sandbox_that_asks_is_told_each_processs_role_and_cores(tmp_path):
    building = "def build_program(program, built):\n    pass\ndef load_program(program, built):\n"
    building += "    return 1\ndef answer_request(program, request):\n    return program\n"
    grading = "def run_scenario(seed, target, ask):\n    return {'x': ask(None)}\n"
    folder, program = task(tmp_path, grading, program_call_py=building)
    told = []

    def named(argv, *, readable, writable, role, cores=1):
        told.append((role, cores))
        return argv

    def whatever(argv, **more):
        told.append((more["role"], more["cores"]))
        return argv

    for wrap in (named, whatever):
        done = verify_candidate(folder, program, [1, 2, 3], workers=2, wrap_command=wrap)
        assert done.failure is None, done.failure
        assert told[:2] == [("build", 2), ("verifier", 2)]
        assert told[2:] == [("program", 1)] * 2
        told.clear()


def test_the_libraries_and_the_python_that_a_caller_names_are_the_processes(tmp_path, workers_are):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", tmp_path / "venv"], check=True)
    lay(tmp_path, {"libraries/held.py": "NUMBER = 7\n", "native/libheld.so": "bytes"})
    grading = """
    import sys
    from pathlib import Path
    import held
    def evaluate_unit(unit, prepared, ctx):
        native = Path(Path(ctx.built, "native").read_text())
        return {"x": held.NUMBER, "native": len((native / "libheld.so").read_text()),
                "venv": float(sys.prefix == str(native.with_name("venv")))}
    """
    building = """
    import os
    import held
    def build_program(program, built):
        (built / "native").write_text(os.environ["LD_LIBRARY_PATH"])
    """
    folder, program = task(tmp_path, grading, program_call_py=building)
    env = {"PATH": str(tmp_path / "venv/bin"), "LD_LIBRARY_PATH": str(tmp_path / "native")}
    libraries = (each for each in [tmp_path / "libraries"])
    done = verify_candidate(
        folder, program, [1, 2], workers=2, python="python", env=env, site_dirs=libraries
    )
    assert done.failure is None, done.failure
    assert done.rows == [{"x": 7.0, "native": 5.0, "venv": 1.0}] * 2


@ON_LINUX
def test_a_grading_that_fails_has_ended_its_workers_before_it_says_so(tmp_path):
    grading = """
    import time
    from verifier import Invalid
    def evaluate_unit(unit, prepared, ctx):
        if unit.seed == 1:
            raise Invalid("wrong")
        time.sleep(60)
    """
    folder, _ = task(tmp_path, grading)
    order = {"folder": str(folder), "entry": "", "built": None, "tools": False, "part": "feedback"}
    order |= {"seeds": [0, 1, 2], "data": None, "compare": "x", "evaluator": "evaluate_unit"}
    order |= {"isolation": "per_unit", "workers": 3, "scratch": None, "models": [], "programs": []}
    code = """
import json, os, sys
from verifier import room
try:
    room._grade(json.loads(sys.argv[1]) | {"fork": sys.argv[2] == "True", "fence": False}, dict)
except room.Failed as failed:
    print(failed.message)
try:
    print(os.waitpid(-1, os.WNOHANG))
except ChildProcessError:
    print("no child")
"""
    source = str(Path(verifier.__file__).parents[1])
    for fork in (True, False):
        done = subprocess.run(
            [sys.executable, "-c", code, json.dumps(order), str(fork)],
            capture_output=True,
            text=True,
            env=os.environ | {"PYTHONPATH": source},
            timeout=50,
        )
        assert done.stdout.splitlines() == ["wrong", "no child"], done.stderr


def test_a_failure_holds_what_was_printed_last(tmp_path):
    grading = """
    import sys
    def prepare(path, ctx):
        print("a" * 100_000 + "the end")
        print("a warning", file=sys.stderr)
        raise ValueError("no")
    def evaluate_unit(unit, prepared, ctx):
        return {"x": 1}
    """
    folder, program = task(tmp_path, grading)
    failure = verify_candidate(folder, program, [1]).failure
    assert len(failure.stdout_tail) == engine.TAIL_BYTES
    assert failure.stdout_tail.endswith("the end\n") and failure.stderr_tail == "a warning\n"


def test_what_a_grading_hands_out_is_as_documented():
    failure = Invalid("no", public={"n": 1})
    assert (failure.kind, failure.public) == ("CANDIDATE_EXCEPTION", {"n": 1.0})
    assert verifier.CandidateInvalid is Invalid
    assert Unit("a", 1) == Unit(id="a", seed=1, group=None, payload=None)
    assert verifier.Data(Path("a"), None).part == "feedback"
