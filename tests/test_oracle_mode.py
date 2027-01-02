"""A grading that asks the program for its answers. The program runs in processes that hold nothing
of the grading, of its private data or of the seeds."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import zipfile

import pytest
from tasks import CALL, CONFINED, LINUX, lay, task

from verifier import engine, verify_candidate
from verifier.confine import landlock
from verifier.protocol import send_frame
from verifier.room import Failed, Session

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


def test_a_program_reads_what_lies_beside_the_private_data_and_no_part_of_it(tmp_path, workers_are):
    grading = """
    def run_scenario(seed, target, ask_program, data):
        shared = __file__.replace("task/grading.py", "shared/file")
        names = [data.private / "sub/answers.txt", data.public / "leak/answers.txt"]
        hidden = [__file__, *map(str, names)]
        return {"x": ask_program({"paths": hidden}), "shared": ask_program({"paths": [shared]})}
    """
    files = {"data__cases_txt": "1", "private__sub__answers_txt": "42"}
    toml = '[[data]]\npath = "cases.txt"\nscope = "public"\n'
    folder, program = task(tmp_path, grading, toml + CALL, LOOKS, **files)
    # A link of the public data leads into the private, and a root the caller names holds both.
    (folder / "data/leak").symlink_to(folder / "private/sub")
    lay(tmp_path, {"shared/file": ""})
    done = verify_candidate(folder, program, [1, 2], workers=2, readable_roots=[tmp_path])
    assert done.failure is None, done.failure
    assert done.rows == [{"x": 0.0, "shared": 1.0}] * 2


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
    "answers too much": ("def answer(request):\n    return 'x' * 2**26\n", "cannot be sent"),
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
    assert failure.seed == 5 and not failure.refused


@pytest.mark.parametrize("confine_fs", [True, False])
def test_a_program_that_kills_what_loads_it_fails_itself(tmp_path, confine_fs, workers_are):
    # It is asked once: where the kill works, its parent by a second turn is another process, which
    # may refuse the signal, and that is not the loader's refusal.
    grading = "def run_scenario(seed, target, ask):\n    return {'x': ask(None)}\n"
    program = "import os\ndef answer(request):\n    os.kill(os.getppid(), 9)\n    return 1\n"
    folder, candidate = task(tmp_path, grading, CALL, program)
    failure = verify_candidate(folder, candidate, [5, 5], workers=2, confine_fs=confine_fs).failure
    assert (failure.kind, failure.seed) == ("CANDIDATE_EXCEPTION", 5)
    ends = ["PermissionError"] if landlock() >= 6 else ["PermissionError", "process ended"]
    assert any(each in failure.message for each in ends)


@pytest.mark.parametrize(
    "said, kind, message",
    [
        ([], "TASK_FAILURE", "the process that loads the program ended"),
        ([{"started": True}], "CANDIDATE_EXCEPTION", "the program's process ended"),
    ],
)
def test_a_loader_that_ends_is_the_programs_failure_once_it_has_started_it(said, kind, message):
    ours, theirs = socket.socketpair()
    with ours:
        with theirs:
            for frame in said:
                send_frame(theirs, frame)
        with pytest.raises(Failed) as failed:
            Session(ours.fileno())
    assert (failed.value.kind, failed.value.message) == (kind, message)


REFUSING = "from verifier import Invalid\ndef {}:\n    raise Invalid('no', public={{'n': 1}})\n"
ANSWERS = "def answer(request):\n    return 1\n"
LOADS = "def load_program(path):\n    return path\n"


@pytest.mark.parametrize("where", ["grading", "load", "answer", "program"])
def test_a_refusal_is_told_from_a_failure_wherever_it_was_raised(tmp_path, where, workers_are):
    files = {
        "load": REFUSING.format("load_program(path)") + "answer_request = print\n",
        "answer": REFUSING.format("answer_request(program, request)") + LOADS,
    }
    grading = REFUSING.format("run_scenario(seed, target, ask)") if where == "grading" else ASKS
    program = REFUSING.format("answer(request)") if where == "program" else ANSWERS
    calls = {"program_call_py": files[where]} if where in files else {}
    folder, candidate = task(tmp_path, grading, CALL, program, **calls)
    failure = verify_candidate(folder, candidate, [1]).failure
    assert (failure.kind, failure.message) == ("CANDIDATE_EXCEPTION", "no")
    assert failure.refused and failure.public == {"n": 1.0}


def test_an_answer_may_be_large_and_what_a_grading_makes_of_it_to_ask_may_not(tmp_path):
    grading = """
    def run_scenario(seed, target, ask_program):
        if seed == 3:
            ask_program("x" * 2**22)
        answer = ask_program(None)
        if seed == 2:
            ask_program(answer)
        return {"x": len(answer)}
    """
    program = "def answer(request):\n    return 'x' * 20_000_000\n"
    folder, candidate = task(tmp_path, grading, CALL, program)
    assert verify_candidate(folder, candidate, [1]).score == 20_000_000
    failure = verify_candidate(folder, candidate, [2]).failure
    assert failure.kind == "CANDIDATE_EXCEPTION" and not failure.refused
    assert "the grading's next request, made from your answers, is too large" in failure.message
    failure = verify_candidate(folder, candidate, [3]).failure
    assert failure.kind == "TASK_FAILURE" and "OversizeFrame" in failure.message


# What a process of the task finds of the task's image, whose folder `KEPT_AT` says.
FINDS = """
import os
from pathlib import Path

def refused(call, *given):
    try:
        call(*given)
    except PermissionError:
        return True
    return False

def finds():
    import held
    image = Path(os.environ["KEPT_AT"])
    lab, link = image / "python/lab", image / "outside"
    return {
        "library": held.NUMBER,
        "tool": Path(os.environ["PATH"].split(os.pathsep)[0], "tool").read_text(),
        "world": os.environ["PATH"].split(os.pathsep)[1],
        "variables": [os.environ[name] for name in ("OURS", "THEIRS", "ITS_OWN")],
        "kept apart": refused(os.listdir, lab) and refused((lab / "secret.py").read_text),
        "beyond": refused((link / "secret").read_text),
    }
"""


def test_every_process_takes_on_the_tasks_image_and_reads_none_of_its_authors_libraries(
    tmp_path, workers_are
):
    image = tmp_path / "image"
    told = {
        "path": [str(image / "bin")],
        "variables": {"OURS": "the image's"},
        "world": {
            "path": ["/world/bin"],
            "variables": {"THEIRS": "gone", "ITS_OWN": "the world's"},
        },
    }
    lay(
        tmp_path,
        {
            "image/environment.json": json.dumps(told),
            "image/bin/tool": "a tool",
            "image/python/program/held.py": "NUMBER = 7\n",
            "image/python/lab/secret.py": "",
            "outside/secret": "",
        },
    )
    (image / "outside").symlink_to(tmp_path / "outside")
    calls = f"""{FINDS}
import json
def build_program(program, built):
    (built / "found").write_text(json.dumps(finds()))
def load_program(program, built):
    return json.loads((built / "found").read_text())
def answer_request(program, request):
    return [program, finds()]
"""
    grading = f"""{FINDS}
from verifier import Invalid
def run_scenario(seed, target, ask_program):
    found = [finds(), *ask_program(None)]
    if found != [found[0]] * 3:
        raise Invalid(f"they differ: {{found}}")
    raise Invalid(repr(found[0]))
"""
    folder, program = task(tmp_path, grading, program_call_py=calls)
    env = {"PATH": "/usr/bin", "COMPUTE_TASK": str(image), "KEPT_AT": str(image)}
    env |= {"OURS": "gone", "THEIRS": "the caller's"}
    failure = verify_candidate(folder, program, [1], env=env).failure
    assert failure.message == repr(
        {
            "library": 7,
            "tool": "a tool",
            "world": "/world/bin",
            "variables": ["the image's", "the caller's", "the world's"],
            "kept apart": True,
            "beyond": True,
        }
    )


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
    prefix = f"verifier-tool-daemon-{os.getpid()}"
    program = f"""
    import os, subprocess, sys
    def _daemons(tag):
        if sys.platform != "linux":
            return 0
        found = 0
        for name in filter(str.isdigit, os.listdir("/proc")):
            try:
                found += tag.encode() in open(f"/proc/{{name}}/cmdline", "rb").read()
            except OSError:
                pass
        return found
    def answer(request):
        tag = f"{prefix}-{{os.environ['TMPDIR']}}"
        found = len(os.listdir(os.environ["TMPDIR"])) + 10 * _daemons(tag)
        with open(os.path.join(os.environ["TMPDIR"], "kept"), "w") as left:
            left.write("1")
        subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", tag],
            start_new_session=(sys.platform == "linux"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return found
    """
    folder, candidate = task(tmp_path, ASKS, CALL + "tools = true\n", program)
    done = verify_candidate(folder, candidate, range(4), workers=2)
    again = 11.0 if LINUX else 1.0
    assert done.failure is None and done.rows == [{"x": 0.0, "again": again}] * 4


def test_a_program_that_never_answers_runs_past_its_time(tmp_path):
    program = (
        "import time\ndef answer(request):\n    print('here', flush=True)\n    time.sleep(60)\n"
    )
    folder, candidate = task(tmp_path, ASKS, CALL, program)
    started = time.monotonic()
    failure = verify_candidate(folder, candidate, range(4), workers=2, timeout=2).failure
    assert failure.kind == "CANDIDATE_TIMEOUT" and time.monotonic() - started < 20
    assert "here" in failure.stdout_tail and not failure.refused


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


class Handler:
    """What answers one unit's calls, and counts them."""

    def __init__(self, unit):
        self.unit, self.sizes = unit, []

    def answer(self, request):
        self.sizes.append(1)
        return [self.unit, request]

    def answer_all(self, requests):
        self.sizes.append(len(requests))
        return [[self.unit, each] for each in requests]

    @property
    def numbers(self):
        return {"calls": sum(self.sizes)}


@pytest.fixture
def handlers():
    """The handlers made, in order, by a `unit_model` that is itself slow and not thread-safe."""
    made = []

    def unit_model(unit):
        assert not unit_model.making
        unit_model.making = True
        time.sleep(0.05)
        made.append(Handler(unit))
        unit_model.making = False
        return made[-1]

    unit_model.making, unit_model.made = False, made
    return unit_model


def test_each_units_calls_are_answered_by_its_own_and_counted_in_its_row(
    tmp_path, workers_are, handlers
):
    grading = """
    from verifier import Unit
    def units(part, data, seeds):
        return [Unit(f"case-{seed}", seed) for seed in seeds]
    def run_scenario(seed, target, ask_program, ask_model):
        for turn in range(seed):
            assert ask_model({"turn": turn}) == [f"case-{seed}", {"turn": turn}]
        return {"x": seed}
    """
    folder, program = task(tmp_path, grading, CALL + MODEL, ANSWERS)
    done = verify_candidate(folder, program, [3, 1, 0, 2], workers=3, unit_model=handlers)
    assert done.failure is None and done.score == 1.5
    assert done.rows == [{"x": 3.0, "calls": 3.0}, {"x": 1.0, "calls": 1.0}, {"x": 0.0}] + [
        {"x": 2.0, "calls": 2.0}
    ]
    # One handler a unit, however many calls it makes, and none for a unit that makes none.
    assert sorted(each.unit for each in handlers.made) == ["case-1", "case-2", "case-3"]


def test_the_calls_of_no_unit_alone_are_answered_as_no_units(tmp_path, workers_are, handlers):
    grading = """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    def prepare(path, ctx):
        return ctx.ask_model("ready")
    def rungs(total):
        return [2, total]
    def early_stop(rows, rung):
        return False
    def evaluate_batch(units, prepared, ctx):
        assert prepared == [None, "ready"]
        together = Barrier(4)
        def ask(number):
            together.wait()
            return ctx.ask_model(number)
        with ThreadPoolExecutor(4) as pool:
            found = list(pool.map(ask, range(4)))
        alone = units[0].id if len(units) == 1 else None
        assert found == [[alone, number] for number in range(4)]
        return [{"x": unit.seed} for unit in units]
    """
    folder, program = task(tmp_path, grading, MODEL)
    done = verify_candidate(folder, program, [5, 6, 7], unit_model=handlers)
    assert done.failure is None
    assert done.rows == [{"x": 5.0}, {"x": 6.0}, {"x": 7.0, "calls": 4.0}]
    of_none, of_seven = handlers.made
    assert (of_none.unit, of_seven.unit) == (None, 7)
    # Calls that came together were answered together.
    assert sum(of_none.sizes) == 5 and max(of_none.sizes) > 1


def test_a_units_model_may_be_a_function_and_what_it_raises_is_the_callers(tmp_path):
    folder, program = task(tmp_path, JUDGED, CALL + MODEL, "def answer(request):\n    return 2\n")
    done = verify_candidate(
        folder, program, [3, 4], unit_model=lambda unit: lambda asked: unit * asked["judge"]
    )
    assert done.failure is None and done.rows == [{"x": 6.0}, {"x": 8.0}]

    def broken(request):
        raise ConnectionError("no model today")

    def none(unit):
        raise PermissionError("no key today")

    with pytest.raises(ConnectionError, match="no model today"):
        verify_candidate(folder, program, range(4), workers=2, unit_model=lambda unit: broken)
    with pytest.raises(PermissionError, match="no key today"):
        verify_candidate(folder, program, range(4), workers=2, unit_model=none)


def test_nothing_of_a_verification_outlives_it(tmp_path, workers_are, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    folder, program = task(tmp_path, ASKS, CALL + "tools = true\n", FRESH)
    before = set(os.listdir("/dev/fd")), threading.active_count()
    assert verify_candidate(folder, program, range(4), workers=2).ok
    assert (set(os.listdir("/dev/fd")), threading.active_count()) == before
    assert sorted(os.listdir(tmp_path)) == ["program", "task"]
