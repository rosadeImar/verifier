# verifier

Grade a program you do not trust, with a grading you wrote in a page of Python.

You write a folder: `grading.py` says how a program is scored, and `task.toml` says what the score
means. `verifier` runs both sides in processes of their own, plays the scenarios on every core you
give it, and answers with a score, its error and one row of numbers per scenario, or with whose
failure it was. It is the standard library alone, for Python 3.11 or newer, on Linux and macOS.

```sh
pip install git+https://github.com/rosadeImar/verifier
rmd-verifier play my-task --audit
```

## A task in two files

`task.toml`:

```toml
name = "sorting"

[score]
title = "Pairs in order"   # a title makes the task a graded one
compare = "ordered"        # the number of a row that programs are compared by
higher_is_better = true

[program]
call = "arrange"           # the function of program.py that the grading asks

[scenarios]
feedback = 200             # how many scenarios each part of the grading has
holdout = 1000
```

`grading.py`:

```python
import random
from verifier import Invalid

def run_scenario(seed, target, ask_program):
    numbers = random.Random(seed).sample(range(1000), 20)
    answer = ask_program({"numbers": numbers})
    if not isinstance(answer, list) or sorted(map(str, answer)) != sorted(map(str, numbers)):
        raise Invalid("arrange returns the same numbers", public={"given": len(numbers)})
    pairs = list(zip(answer, answer[1:]))
    return {"ordered": sum(a <= b for a, b in pairs) / len(pairs)}

def score(rows):
    return sum(row["ordered"] for row in rows) / len(rows)
```

Add a `starter.py` that anyone could write (`def arrange(request): return request["numbers"]`),
and `rmd-verifier play` grades it.

A row is a flat dict of finite numbers, the same names in every row. `score(rows)` makes one finite
number of them. Raise `Invalid` for a program that breaks the rules; its author may see the
`public` numbers you give it. Any other exception in `grading.py` is the task's own failure
(`TASK_FAILURE`) and never counts against the program.

## Two ways to grade

The functions `grading.py` defines choose the mode. There is nothing to configure.

| | Direct | Oracle |
|---|---|---|
| The program is | an artifact the grading reads | a black box the grading asks |
| You define | `evaluate_unit` or `evaluate_batch` | `run_scenario` |
| Choose it when | the file is data: a proof, weights, a layout, a schedule | the program's code must run and must not see the seed or the grading |
| A unit costs | a function call | a fresh process of the program: a few milliseconds |

### Direct

```python
def prepare(program, ctx):                 # optional: once, on one core
    table = parse(program.read_text())     # raise Invalid here and no worker ever starts
    return table

def evaluate_unit(unit, prepared, ctx):    # once a unit, on every core
    return {"gain": simulate(prepared, unit.seed)}
```

Put what every unit needs in `prepare`. On Linux the workers are forked after it, so each has what
it returned without a copy, however large. On macOS, where a fork is unsafe, each worker is a fresh
process that prepares again.

If your evaluator is already parallel or vectorised, define
`evaluate_batch(units, prepared, ctx) -> rows` in place of `evaluate_unit`. It is called once with
all the units, and `ctx.workers` cores are its own.

`ctx` holds `part`, `target` (the path of `target.zip`), `built`, `data`, `scratch`, `workers` and
`ask_model`.

Direct mode never runs the program. If your `prepare` imports or executes it, the program is inside
your grading, with your private data: use Oracle mode for that.

### Oracle

`run_scenario(seed, target, ask_program)` asks the program as often as it likes. Requests and
answers are JSON values, and `bytes` anywhere in them. The program runs in another process, which
cannot read `grading.py`, the private data or the seeds. Whatever it does wrong ends the
verification, even if the grading catches the exception.

Say how the program is called in one of two ways:

- `[program] call = "arrange"` in `task.toml`: the function of that name in `program.py`. The
  program's folder is a package, so its files import each other relatively.
- `program_call.py`, for anything else:

  ```python
  def load_program(path):            # once a process of the program
      ...
  def answer_request(program, request):
      ...
  ```

Each unit meets a fresh process, so a program cannot carry anything from one scenario to the next.
`program_call.py`, and the libraries `task.toml` lists that the program imports, are loaded before
the fork, so a unit does not pay for them. For a program that is slow to load and that you trust to
hold no state, `[program] isolation = "worker"` loads it once a worker instead.

## Code and data

- `[target] files = ["rules", "engine.py"]` names the files of your repository that both sides
  import. `play` zips them as `target.zip` beside `grading.py`. The program can read them, so keep
  no secret there. A package in them needs an `__init__.py` before Python 3.14.
- `[[data]]` rows name data files, each by its `path` and a `scope`: `public` rows are under
  `data/`, for everyone, and `private` rows under `private/`, for the grading alone. The grading
  finds them as `ctx.data.public` and `ctx.data.private`, and `run_scenario` takes the same `data`
  as a fourth argument.
- `[program] tools = true` lets each side start processes and write to a `$TMPDIR` of its own.

## Units

A unit is one paired evaluation: every program meets the same ones. By default there is one a seed.
Define `units` to choose them:

```python
from verifier import Unit

def units(part, data, seeds):
    cases = load(data.private if part == "holdout" else data.public)
    return [Unit(id=f"{case.name}-{seed}", seed=seed, group=case.name, payload=case.path)
            for case in cases for seed in seeds]
```

`part` is `feedback` or `holdout`. Units that share a `group` are not independent, and the
statistics below resample a group whole. Direct mode passes the whole unit to your code, and Oracle
mode its seed.

To stop early on a hopeless program, define `rungs(total)`, the counts of units to pause at, and
`early_stop(rows, rung) -> bool`.

## Builds

If a program must be compiled, define `build_program(program, built)` in `program_call.py` (or
`grading.py`) and write what it makes into the folder `built`. An optional
`check_program(program, built)` then runs in a new process once every process of the build has
ended and `built` is read-only. The grading finds the folder as `ctx.built`, and a `load_program` in
the same file as `build_program` is handed it as a second argument.

## How sure is a score?

A score is a sample. Two programs that met the same units are compared unit by unit, which cancels
the luck they shared:

```python
from verifier import mde_80, paired_comparison

found = paired_comparison(ours.rows, theirs.rows, compare="ordered", groups=ours.groups)
found["delta"], found["paired_se"], found["ci95"], found["p_greater"]
mde_80(found["paired_se"])   # the least true difference this many units find 4 times in 5
```

- `paired_se` is exact, and clustered when units share a group. `ci95` and `p_greater` come from a
  seeded bootstrap, so the same rows always give the same numbers.
- If `score(rows)` is not a mean, pass it as `score_fn`: each draw then scores both programs on the
  same resampled units.
- `MDE_80%` tells you how many scenarios a task needs. If it is larger than the improvements you
  hope to see, the leaderboard is noise. It shrinks with the square root of the units.

## Check a task before you rely on it

```sh
rmd-verifier play FOLDER [--seeds N] [--workers W] [--part feedback|holdout]
                         [--data FOLDER] [--target FOLDER] [--python PYTHON] [--audit] [--json]
```

`play` grades the starter and the programs `[target]` names on one draw of seeds. `--audit` also
asks what a search would find out the expensive way:

- Is it deterministic? The starter plays twice, and every row must agree, not only the score.
- Does it reward what it should? Programs in `[target] improved` must beat the starter.
- Can it be gamed? Programs in `[target] shortcuts` must be refused or score lower, and six trivial
  answers (`None`, `0`, `""`, `[]`, `{}`, the request itself) should.
- Does the holdout hold anything back? No private row's file or records may be public.
- Can it tell programs apart? The power line gives the paired error, how far pairing cut the
  variance, `MDE_80%` for each part, and about how long each part takes on your cores.

It exits 0 when all is well, 1 when the starter or the audit fails, and 2 when the folder cannot be
played here.

## From Python

```python
from verifier import build_candidate, verify_candidate

done = verify_candidate("my-task", "a-program", seeds=range(200), workers=8, timeout=600)
if done.ok:
    done.score, done.rows, done.marginal["standard_error"]
else:
    done.failure.kind, done.failure.message, done.failure.public
    done.failure.refused   # an Invalid was raised, and it was no crash, exit or timeout
```

`python=` names another interpreter, one with the task's libraries, and `site_dirs=` folders of
libraries to add to it. It does not need `verifier` installed. `data=` names the public and private
folders when they are not `data/` and `private/` beside the grading.

A task with a `[model]` takes `ask_model=`, your function that answers the grading's model calls, so
no key enters the sandbox. To bound or count the calls of each unit, pass `unit_model=` instead:
`unit_model(unit_id)` returns what answers that unit's calls, a function or an object with
`answer(request)`. If the object has `numbers`, they join the unit's row.

A task's tools and libraries may come as an image: a folder at `/task`, or where `COMPUTE_TASK` in
the processes' environment (`env=`) says. Each process imports from its `python/program` and takes on
the `path` and `variables` of its `environment.json`. No process is granted its `python/lab`, which
holds the libraries that only the authors of programs have.

## What holds a program

On Linux, Landlock (kernel 6.2 or newer) lets each process read the system's files, its Python's,
the task's and the program's, and no others, and, unless the task sets `[program] tools = true`,
write none. The process may start no other process or thread (`evaluate_batch` may), trace nothing,
and leave nothing running. Newer kernels also refuse it TCP (6.7) and signals to other processes
(6.12), the one that started it among them. On macOS, Seatbelt grants files the same way and no
network. With `tools`, a unit gets an empty `$TMPDIR` of its own, and whatever it started is killed
when it ends.

That is a fence and not a machine. Landlock does not cover UDP, file metadata such as modes and
names, or memory use, and a kernel bug is beyond it. To run code from strangers, put each process in
a container of yours with `wrap_command=`, which is given the command and the paths it may read and
write, and its `role` and `cores` if it takes them, and pass `confine_fs=False` if the container
holds the files itself. What plays a unit, and the program, are then still held to their own
signals.

## Develop

```sh
pip install -e . pytest ruff
ruff check . && ruff format --check . && pytest
```

Apache-2.0.
