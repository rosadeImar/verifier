"""What a confined process cannot do, each tried in a process of its own."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from tasks import CONFINED, LINUX, ON_LINUX, lay

from verifier.confine import (
    ONE_THREAD,
    describe,
    exit_reason,
    has_model,
    landlock,
    seatbelt_command,
    task_data,
    tools_enabled,
    wipe,
)

SOURCE = str(Path(__file__).resolve().parents[1] / "src")
TRIED = """
import os, subprocess, sys, threading
from pathlib import Path
from verifier.confine import *

def tried(call, *given):
    try:
        call(*given)
    except BaseException as exc:
        return type(exc).__name__
    return "done"
"""


def ran(code: str, *given: object, writable: tuple[Path, ...] = ()) -> str:
    """What `code` prints, run as a room's process is: on a Mac, within its Seatbelt."""
    argv = [sys.executable, "-P", "-c", TRIED + code, *map(str, given)]
    if not LINUX:
        roots = {
            sys.prefix,
            sys.base_prefix,
            SOURCE,
            str(Path(sys.executable).resolve().parents[1]),
        }
        argv = seatbelt_command(argv, readable=map(Path, roots), writable=writable)
    environment = os.environ | ONE_THREAD | {"PYTHONPATH": SOURCE, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        argv, capture_output=True, text=True, cwd=SOURCE, env=environment, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@CONFINED
@pytest.mark.skipif(os.geteuid() == 0, reason="root starts processes past its limit")
def test_a_confined_process_writes_nothing_and_starts_nothing(tmp_path):
    kept = lay(tmp_path, {"kept": "as it was"}) / "kept"
    code = """
kept = Path(sys.argv[1])
confine()
print(tried(Path("/dev/null").write_text, "gone"), kept.read_text())
print(tried(kept.write_text, "changed"), tried(kept.unlink), tried(os.truncate, kept, 0))
print(tried(kept.with_name("new").write_text, "x"), tried(kept.with_name("folder").mkdir))
print(tried(os.fork), tried(threading.Thread(target=print).start))
"""
    if LINUX:
        null, changes, makes, starts = ran(code, kept).splitlines()
        assert null == "done as it was"
        assert changes == " ".join(["PermissionError"] * 3)
        assert makes == " ".join(["PermissionError"] * 2)
        assert starts == "BlockingIOError RuntimeError"
    else:
        assert "done" not in ran(code.replace(", kept.read_text()", ""), kept).splitlines()[1:]
    assert kept.read_text() == "as it was" and os.listdir(tmp_path) == ["kept"]


@CONFINED
def test_a_scratch_folder_is_the_one_place_a_task_with_tools_writes(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    code = """
import tempfile
scratch = Path(sys.argv[1])
confine(scratch)
with tempfile.NamedTemporaryFile() as made:
    print(Path(made.name).parent == scratch, os.environ["TMPDIR"] == str(scratch))
print(tried((scratch / "ours").write_text, "x"), tried((scratch.parent / "out").write_text, "x"))
subprocess.run(["/bin/sh", "-c", 'echo hi > "$TMPDIR/tool"; echo hi > "$TMPDIR/../out"'])
"""
    said = ran(code, scratch, writable=(scratch,)).splitlines()
    assert said == ["True True", "done PermissionError"]
    assert sorted(os.listdir(scratch)) == ["ours", "tool"] and not (tmp_path / "out").exists()


@ON_LINUX
@CONFINED
def test_a_room_reads_what_it_is_granted_and_reaches_no_network_or_process(tmp_path):
    lay(tmp_path, {"shown/file": "shown", "hidden/file": "hidden"})
    code = """
import signal, socket
granted = [Path(each) for each in ("/usr", "/lib", "/lib64", "/proc", sys.prefix, sys.base_prefix)]
restrict([*granted, Path(sys.argv[1]) / "shown"])
print((Path(sys.argv[1]) / "shown/file").read_text())
print(tried((Path(sys.argv[1]) / "hidden/file").read_text))
print(tried(socket.create_connection, ("127.0.0.1", int(sys.argv[2])), 5))
print(tried(os.kill, int(sys.argv[3]), 0))
"""
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        said = ran(code, tmp_path, port, os.getpid()).splitlines()
    assert said[:2] == ["shown", "PermissionError"]
    assert said[2] == ("PermissionError" if landlock() >= 4 else "done")
    assert said[3] == ("PermissionError" if landlock() >= 6 else "done")


@ON_LINUX
@pytest.mark.skipif(landlock() < 6, reason="this kernel keeps no signal within a fence")
@pytest.mark.parametrize("files", [True, False])
@pytest.mark.parametrize("tools", [True, False])
def test_a_confined_process_signals_no_other_and_its_parent_still_ends_it(tmp_path, files, tools):
    code = """
import signal, time
scratch = Path(sys.argv[1]) if sys.argv[2] == "True" else None
read, write = os.pipe()
child = os.fork()
if child == 0:
    confine(scratch, files=sys.argv[3] == "True")
    said = [tried(os.kill, pid, 0) for pid in (os.getppid(), int(sys.argv[4]), os.getpid())]
    said.append(tried(Path(sys.argv[1], "..", "out").write_text, "x"))
    if scratch is not None:
        tool = subprocess.Popen(["/bin/sleep", "60"])
        sweep_local()
        said.append(tried(os.kill, tool.pid, 0))
    os.write(write, " ".join(said).encode())
    time.sleep(60)
os.close(write)
print(os.read(read, 1000).decode())
os.kill(child, signal.SIGKILL)
print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    said, ended = ran(code, scratch, tools, files, os.getpid()).splitlines()
    writes = "PermissionError" if files else "done"
    swept = ["ProcessLookupError"] if tools else []
    assert said.split() == ["PermissionError", "PermissionError", "done", writes, *swept]
    assert ended == "-9"


@ON_LINUX
def test_a_sweep_ends_what_hid_from_its_parent():
    code = '''
subreaper()
hides = """import os, time
os.setsid()
os.fork() and os._exit(0)
print(os.getpid(), flush=True)
time.sleep(60)"""
child = subprocess.Popen([sys.executable, "-c", hides], stdout=subprocess.PIPE, text=True)
print(hidden := int(child.stdout.readline()))
sweep_local()
print(tried(os.kill, hidden, 0), tried(os.waitpid, -1, os.WNOHANG))
'''
    assert ran(code).splitlines()[1] == "ProcessLookupError ChildProcessError"


def test_a_macs_fence_names_what_it_grants_and_no_network(tmp_path):
    odd = tmp_path / 'a "quoted" folder'
    odd.mkdir()
    tool, flag, profile, *argv = seatbelt_command(["python"], readable=[odd], writable=[tmp_path])
    assert (tool, flag, argv) == ("/usr/bin/sandbox-exec", "-p", ["python"])
    name = str(odd.resolve()).replace('"', '\\"')
    assert f'(allow file-read* file-map-executable (subpath "{name}"))' in profile
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in profile
    assert f'(allow file-write* (subpath "{name}"))' not in profile
    assert "(deny default)" in profile and "network" not in profile
    opened = seatbelt_command(["python"], readable=[], writable=[], deny_network=False)
    assert "(allow network*)" in opened[2]
    told = seatbelt_command(["python"], readable=[odd], writable=[tmp_path], role="build", cores=2)
    assert told == [tool, flag, profile, "python"]


def test_a_wiped_folder_is_empty_and_what_its_links_name_is_not(tmp_path):
    lay(tmp_path, {"outside/file": "kept", "scratch/deep/er/file": "gone"})
    (tmp_path / "scratch/link").symlink_to(tmp_path / "outside")
    (tmp_path / "scratch/deep/link").symlink_to(tmp_path / "outside")
    (tmp_path / "scratch/deep/er").chmod(0o500)
    wipe(tmp_path / "scratch")
    assert os.listdir(tmp_path / "scratch") == []
    assert (tmp_path / "outside/file").read_text() == "kept"


def test_a_tasks_settings_say_its_data_its_tools_and_its_model(tmp_path):
    assert task_data(tmp_path) is None
    assert not tools_enabled(tmp_path) and not has_model(tmp_path)
    toml = '[program]\ntools = true\n[model]\nname = "any"\n[[data]]\npath = "a"\n'
    lay(tmp_path, {"task.toml": toml, "data/a": "", "elsewhere/b": ""})
    assert tools_enabled(tmp_path) and has_model(tmp_path)
    assert task_data(tmp_path) == (tmp_path / "data", None, "feedback")
    held = task_data(tmp_path, private_dir=tmp_path / "elsewhere", part="holdout")
    assert held == (tmp_path / "data", tmp_path / "elsewhere", "holdout")


def test_an_end_is_told_by_its_status_or_its_signal():
    assert exit_reason(0) is None
    assert exit_reason(3) == "exited with status 3"
    assert exit_reason(-9) == "was killed by signal 9"


def test_an_exception_is_described_by_where_it_left_the_file():
    try:
        int("no number")
    except ValueError as exc:
        said = describe(exc, Path(__file__))
    assert said.startswith("ValueError: invalid literal") and "(test_confine.py line " in said
