"""A grading that asks the program for its answers. The program runs in processes that hold nothing
of the grading, of its private data or of the seeds."""

from __future__ import annotations

import os
import threading
import time
import zipfile

import pytest
from tasks import CALL, CONFINED, LINUX, task

from verifier import engine, verify_candidate

pytestmark = CONFINED


@pytest.fixture(params=["forked", "fresh"])
def workers_are(request, monkeypatch):
    """A verification whose workers are forked, and one whose are fresh processes, as a Mac's."""
    if request.param == "forked" and not LINUX:
        pytest.skip("a Mac's processes are not forked")
    monkeypatch.setattr(engine, "FORK", request.param == "forked")
    return request.param


# A seed no other process has in its own words: `LOOKS` and the stack's walker make it again.
SEED = 987_654_321 * 1000 + 987

# The number a program answers, whatever it is asked.
ASKS = """
def run_scenario(seed, target, ask_program):
    return {"x": ask_program({"turn": 1}), "again": ask_program({"turn": 2})}
"""
FRESH = """
seen = []
def answer(request):
    seen.append(request)
    return len(seen)
"""


def test_a_programs_own_state_starts_afresh_for_each_unit(tmp_path, workers_are):
    folder, program = task(tmp_path, ASKS, CALL, FRESH)
    done = verify_candidate(folder, program, range(9), workers=3)
    assert done.failure is None and done.mode == "oracle" and done.workers == 3
    assert done.rows == [{"x": 1.0, "again": 2.0}] * 9


def test_a_task_may_keep_one_process_of_the_program_a_worker(tmp_path, workers_are):
    folder, program = task(tmp_path, ASKS, CALL + 'isolation = "worker"\n', FRESH)
    done = verify_candidate(folder, program, range(4), workers=1)
    assert [row["x"] for row in done.rows] == [1, 3, 5, 7]


def test_a_program_that_walks_the_stack_finds_no_seed(tmp_path, workers_are):
    walker = """
    import sys
    def answer(request):
        frame, found = sys._getframe(), 0
        while frame is not None:
            for held in (frame.f_locals, frame.f_globals):
                found += str(987_654_321 * 1000 + 987) in repr(list(held.items()))
            frame = frame.f_back
        return found
    """
    folder, program = task(tmp_path, ASKS, CALL, walker)
    done = verify_candidate(folder, program, [SEED], workers=1)
    assert done.failure is None and done.score == 0


LOOKS = """
import glob
def answer(request):
    found = 0
    for path in request["paths"]:
        try:
            open(path).close()
            found += 1
        except OSError:
            pass
    for number in glob.glob("/proc/[0-9]*"):
        for name in ("environ", "cmdline", "mem"):
            try:
                with open(f"{number}/{name}", "rb") as opened:
                    found += str(987_654_321 * 1000 + 987).encode() in opened.read(1_000_000)
            except OSError:
                pass
    return found
"""


def test_a_program_reads_neither_the_grading_nor_its_private_data_nor_the_seeds(
    tmp_path, workers_are
):
    grading = """
    def run_scenario(seed, target, ask_program, data):
        hidden = [__file__, str(data.private / "answers.txt")]
        found = ask_program({"paths": hidden})
        shown = ask_program({"paths": [str(data.public / "cases.txt")]})
        return {"x": found, "shown": shown, "ours": float((data.private / "answers.txt").exists())}
    """
    toml = '[[data]]\npath = "cases.txt"\nscope = "public"\n'
    toml += '[[data]]\npath = "answers.txt"\nscope = "private"\n'
    files = {"data__cases_txt": "1", "private__answers_txt": "42"}
    folder, program = task(tmp_path, grading, toml + CALL, LOOKS, **files)
    done = verify_candidate(folder, program, [SEED] * 2, workers=2)
    assert done.failure is None
    assert done.rows == [{"x": 0.0, "shown": 1.0, "ours": 1.0}] * 2


def test_what_loads_the_program_reads_the_target_and_the_grading_is_not_beside_it(
    tmp_path, workers_are
):
    calls = """
    import importlib.util
    from pathlib import Path
    import rules
    from research.harness.candidate import CandidateInvalid
    from verifier import Invalid
    assert CandidateInvalid is Invalid
    assert importlib.util.find_spec("grading") is None

    def load_program(path):
        scope = {"rules": rules}
        exec(path.read_text(), scope)
        if "answer" not in scope:
            raise CandidateInvalid("it answers nothing", public={"size": path.stat().st_size})
        return scope["answer"]

    def answer_request(program, request):
        return program(request)
    """
    grading = """
    from research.harness.candidate import CandidateInvalid
    import rules
    def run_scenario(seed, target, ask_program):
        if ask_program(b"\\x00bytes") != b"\\x00bytes" * rules.TIMES:
            raise CandidateInvalid("wrong bytes", public={"seed": seed})
        return {"x": 1}
    """
    program = "def answer(request):\n    return request * rules.TIMES\n"
    folder, candidate = task(tmp_path, grading, "", program, program_call_py=calls)
    with zipfile.ZipFile(folder / "target.zip", "w") as archive:
        archive.writestr("rules.py", "TIMES = 2\n")
    assert verify_candidate(folder, candidate, [1, 2], workers=2).score == 1
    (candidate / "program.py").write_text("def answer(request):\n    return b''\n")
    failure = verify_candidate(folder, candidate, [7]).failure
    assert (failure.message, failure.seed, failure.public) == ("wrong bytes", 7, {"seed": 7.0})
    assert failure.stderr_tail == ""  # the program's side ends quietly
    (candidate / "program.py").write_text("other = 1\n")
    failure = verify_candidate(folder, candidate, [7]).failure
    assert (failure.message, failure.public) == ("it answers nothing", {"size": 10.0})


def test_a_program_of_several_files_imports_them_relatively(tmp_path, workers_are):
    folder, program = task(tmp_path, ASKS, CALL, "from .parts.more import answer\n")
    (program / "parts").mkdir()
    (program / "parts/more.py").write_text("def answer(request):\n    return 4\n")
    assert verify_candidate(folder, program, [1]).score == 4


@pytest.mark.parametrize(
    "program, message",
    [
        ("import no_such_module\n", "no_such_module"),
        ("def other(request):\n    return 1\n", "defines no function answer"),
        ("import os\nos._exit(3)\n", "exited with status 3"),
    ],
)
def test_a_program_that_does_not_load_ends_before_a_second_worker_starts(
    tmp_path, program, message, monkeypatch, workers_are
):
    started = []
    start = engine._Crew.start
    monkeypatch.setattr(
        engine._Crew,
        "start",
        lambda self, role, *given, **more: (
            started.append(role) or start(self, role, *given, **more)
        ),
    )
    folder, candidate = task(tmp_path, ASKS, CALL, program)
    done = verify_candidate(folder, candidate, range(100), workers=8)
    assert done.failure.kind == "CANDIDATE_EXCEPTION" and message in done.failure.message
    assert started == ["verifier", "program"]


FAILS = {
    "writes a file": (
        "import _io\ndef answer(request):\n    _io.open('/tmp/written-by-a-program', 'x')\n",
        "PermissionError",
    ),
    "raises": (
        "def answer(request):\n    raise KeyError('mine')\n",
        "KeyError: 'mine' (program.py",
    ),
    "is killed": ("import os\ndef answer(request):\n    os.kill(os.getpid(), 9)\n", "signal 9"),
    "leaves": ("import os\ndef answer(request):\n    os._exit(0)\n", "process ended"),
    "answers what no frame says": ("def answer(request):\n    return {1, 2}\n", "cannot be sent"),
    "answers too much": ("def answer(request):\n    return 'x' * 2**25\n", "cannot be sent"),
}


@pytest.mark.parametrize("how", FAILS)
def test_a_programs_failure_ends_its_verification_whatever_the_grading_catches(
    tmp_path, how, workers_are
):
    grading = """
    def run_scenario(seed, target, ask_program):
        try:
            ask_program(None)
        except Exception:
            pass
        return {"x": 1}
    """
    program, message = FAILS[how]
    folder, candidate = task(tmp_path, grading, CALL, program)
    failure = verify_candidate(folder, candidate, [5, 5], workers=2).failure
    assert failure.kind == "CANDIDATE_EXCEPTION" and message in failure.message
    assert failure.seed == 5


def test_what_a_program_writes_on_its_descriptors_is_not_read_as_another_units(tmp_path):
    program = """
    import json, os, struct
    def answer(request):
        said = json.dumps({"answer": 99}).encode()
        for number in range(3, 64):
            try:
                os.write(number, struct.pack(">I", len(said)) + said)
            except OSError:
                pass
        return 1
    """
    grading = """
    def run_scenario(seed, target, ask_program):
        return {"x": 1 if seed else ask_program(None)}
    """
    folder, candidate = task(tmp_path, grading, CALL, program)
    done = verify_candidate(folder, candidate, [0, 1, 1, 1], workers=1)
    # It may answer its own request as it likes, and no other unit's.
    assert done.failure is None and [row["x"] for row in done.rows] == [99, 1, 1, 1]


def test_a_program_with_tools_has_a_scratch_folder_of_its_own_unit(tmp_path, workers_are):
    program = """
    import os, subprocess
    def answer(request):
        found = len(os.listdir(os.environ["TMPDIR"]))
        subprocess.run(["/bin/sh", "-c", 'echo 1 > "$TMPDIR/kept"; sleep 60 &'], check=True)
        return found
    """
    folder, candidate = task(tmp_path, ASKS, CALL + "tools = true\n", program)
    done = verify_candidate(folder, candidate, range(4), workers=2)
    assert done.failure is None and done.rows == [{"x": 0.0, "again": 1.0}] * 4


def test_a_program_that_never_answers_runs_past_its_time(tmp_path):
    program = (
        "import time\ndef answer(request):\n    print('here', flush=True)\n    time.sleep(60)\n"
    )
    folder, candidate = task(tmp_path, ASKS, CALL, program)
    started = time.monotonic()
    failure = verify_candidate(folder, candidate, range(4), workers=2, timeout=2).failure
    assert failure.kind == "CANDIDATE_TIMEOUT" and time.monotonic() - started < 20
    assert "here" in failure.stdout_tail


JUDGED = """
def run_scenario(seed, target, ask_program, ask_model):
    return {"x": ask_model({"judge": ask_program(None), "seed": seed})}
"""
MODEL = '[model]\nname = "any"\n'


def test_a_gradings_model_is_the_callers(tmp_path, workers_are):
    folder, program = task(tmp_path, JUDGED, CALL + MODEL, "def answer(request):\n    return 2\n")
    asked, lock = [], threading.Lock()

    def ask_model(request):
        with lock:
            asked.append(request)
        return request["judge"] * request["seed"]

    done = verify_candidate(folder, program, range(6), workers=3, ask_model=ask_model)
    assert done.failure is None and [row["x"] for row in done.rows] == [0, 2, 4, 6, 8, 10]
    assert sorted(each["seed"] for each in asked) == list(range(6))
    with pytest.raises(ValueError, match="give ask_model"):
        verify_candidate(folder, program, [1])

    def broken(request):
        raise ConnectionError("no model today")

    with pytest.raises(ConnectionError, match="no model today"):
        verify_candidate(folder, program, range(6), workers=3, ask_model=broken)


def test_a_batchs_model_calls_travel_together(tmp_path):
    grading = """
    from concurrent.futures import ThreadPoolExecutor
    def evaluate_batch(units, prepared, ctx):
        with ThreadPoolExecutor(len(units)) as pool:
            return [{"x": answer} for answer in pool.map(ctx.ask_model, [u.seed for u in units])]
    """
    folder, program = task(tmp_path, grading, MODEL)
    sizes = []

    def ask_models(requests):
        sizes.append(len(requests))
        return [10 * each for each in requests]

    done = verify_candidate(folder, program, range(16), ask_models=ask_models)
    assert done.failure is None and [row["x"] for row in done.rows] == [10 * n for n in range(16)]
    assert sum(sizes) == 16 and max(sizes) > 1


def test_nothing_of_a_verification_outlives_it(tmp_path, workers_are, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    folder, program = task(tmp_path, ASKS, CALL + "tools = true\n", FRESH)
    before = set(os.listdir("/dev/fd")), threading.active_count()
    assert verify_candidate(folder, program, range(4), workers=2).ok
    assert (set(os.listdir("/dev/fd")), threading.active_count()) == before
    assert sorted(os.listdir(tmp_path)) == ["program", "task"]
