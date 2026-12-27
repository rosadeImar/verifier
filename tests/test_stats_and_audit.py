from __future__ import annotations

import hashlib
import math
import random
import statistics

import pytest

from verifier import marginal_summary, mde_80, paired_comparison, paired_values
from verifier.audit import (
    _SOURCES,
    SCRIPTS,
    audit_played,
    audit_static,
    degenerate_probes,
    power_scorecard,
)


def rows(values):
    return [{"x": float(value)} for value in values]


# The statistics.


def test_a_marginal_error_is_the_samples_and_nothing_for_one_unit():
    assert marginal_summary(rows([7]), "x") == {"mean": 7.0, "std": 0.0, "standard_error": 0.0}
    values = [1, 2, 4, 9]
    found = marginal_summary(rows(values), "x")
    assert found["mean"] == 4 and found["std"] == pytest.approx(statistics.stdev(values))
    assert found["standard_error"] == pytest.approx(statistics.stdev(values) / 2)
    with pytest.raises(ValueError):
        marginal_summary([], "x")


@pytest.mark.parametrize("gain, sure", [(1.0, 1.0), (0.0, 0.5), (-1.0, 0.0)])
def test_one_unit_or_one_group_has_no_error_to_state(gain, sure):
    for count, groups in ((1, None), (3, ["a"] * 3)):
        found = paired_values([gain] * count, [0.0] * count, groups=groups)
        assert (found["delta"], found["paired_se"], found["ci95"]) == (gain, 0.0, [gain, gain])
        assert found["p_greater"] == sure and found["units"] == count


def test_pairing_cancels_what_the_units_share():
    draw = random.Random(1)
    hard = [draw.gauss(0, 10) for _ in range(400)]
    noise = [draw.gauss(0.5, 1) for _ in hard]
    found = paired_values([h + n for h, n in zip(hard, noise, strict=True)], hard)
    assert found["paired_se"] == pytest.approx(statistics.stdev(noise) / 20)
    assert found["delta"] == pytest.approx(statistics.fmean(noise))
    # The bootstrap's interval is the normal one's, near enough.
    low, high = found["ci95"]
    assert low == pytest.approx(found["delta"] - 1.96 * found["paired_se"], abs=0.02)
    assert high == pytest.approx(found["delta"] + 1.96 * found["paired_se"], abs=0.02)
    assert found["p_greater"] > 0.99
    assert found["wins"] + found["ties"] + found["losses"] == found["units"] == 400
    assert found == paired_values([h + n for h, n in zip(hard, noise, strict=True)], hard)


def test_a_lower_score_that_is_better_is_a_gain():
    found = paired_values([1, 2, 5], [2, 4, 5], higher_is_better=False)
    assert (found["delta"], found["wins"], found["ties"], found["losses"]) == (1.0, 2, 1, 0)


def test_units_of_one_group_are_resampled_together():
    draw = random.Random(2)
    shared = [draw.gauss(0, 1) for _ in range(50)]
    gains = [value for value in shared for _ in range(8)]
    groups = [group for group in range(50) for _ in range(8)]
    apart = paired_values(gains, [0.0] * 400)
    together = paired_values(gains, [0.0] * 400, groups=groups)
    # Eight copies of a unit are one unit, whatever they are counted as.
    alone = paired_values(shared, [0.0] * 50)
    assert together["paired_se"] == pytest.approx(alone["paired_se"])
    assert together["paired_se"] == pytest.approx(apart["paired_se"] * math.sqrt(8), rel=0.02)
    width = [each["ci95"][1] - each["ci95"][0] for each in (apart, together)]
    assert width[1] > 2 * width[0]
    # Groups of one are no groups, and neither is a unit that has none.
    for each in (range(400), [None] * 400):
        assert paired_values(gains, [0.0] * 400, groups=list(each)) == apart


def test_groups_of_several_sizes_have_the_error_their_resamples_show():
    draw = random.Random(3)
    sizes = [draw.randint(1, 12) for _ in range(80)]
    groups = [group for group, size in enumerate(sizes) for _ in range(size)]
    means = [draw.gauss(0, 1) for _ in sizes]
    gains = [means[group] + draw.gauss(0, 0.3) for group in groups]
    found = paired_values(gains, [0.0] * len(gains), groups=groups, draws=4000)
    low, high = found["ci95"]
    assert (high - low) / (2 * 1.96) == pytest.approx(found["paired_se"], rel=0.1)


def test_a_score_that_is_no_mean_is_resampled_as_the_score():
    def product(some):
        return math.prod(row["x"] for row in some)

    ours, theirs = rows([2, 2, 2, 1]), rows([1, 2, 1, 2])
    found = paired_comparison(ours, theirs, compare="x", score_fn=product)
    assert found["delta"] == 8 - 4
    assert (found["wins"], found["ties"], found["losses"]) == (2, 1, 1)
    assert found["paired_se"] > 0 and found["ci95"][0] < 4 < found["ci95"][1]
    # A linear score's draws show the error the mean's formula gives.
    draw = random.Random(4)
    one, two = (rows([draw.gauss(m, 1) for _ in range(300)]) for m in (0.1, 0))

    def mean(some):
        return sum(row["x"] for row in some) / len(some)

    exact = paired_comparison(one, two, compare="x")
    drawn = paired_comparison(one, two, compare="x", score_fn=mean)
    assert drawn["delta"] == pytest.approx(exact["delta"])
    assert drawn["paired_se"] == pytest.approx(exact["paired_se"], rel=0.1)
    # A group is resampled whole here too, so this one cannot be told from the other.
    held = paired_comparison(ours, theirs, compare="x", score_fn=product, groups=["a"] * 4)
    assert held["paired_se"] == 0 and held["ci95"] == [4, 4]


@pytest.mark.parametrize(
    "ours, theirs, groups",
    [([], [], None), ([1], [1, 2], None), ([math.nan], [1], None), ([1, 2], [1, 2], ["a"])],
)
def test_a_comparison_is_of_the_same_units_and_finite_numbers(ours, theirs, groups):
    with pytest.raises(ValueError):
        paired_values(ours, theirs, groups=groups)


def test_the_least_difference_found_is_found_four_times_in_five():
    assert mde_80(2.0) == pytest.approx(2 * (1.6448536 + 0.8416212))
    assert mde_80(2.0, two_sided=True) == pytest.approx(2 * (1.9599640 + 0.8416212))
    normal = statistics.NormalDist(mde_80(1.0), 1)
    assert 1 - normal.cdf(statistics.NormalDist().inv_cdf(0.95)) == pytest.approx(0.8)


# The audit of a folder.

FOLDER = """
[libraries]
graded = ["numpy>=2", "scikit-learn"]
[scenarios]
feedback = 2000
holdout = 8000
"""


def test_a_task_that_states_no_room_size_is_not_warned_of_one():
    assert audit_static(FOLDER) == {"ok": True, "errors": [], "warnings": []}
    warned = audit_static(FOLDER + "per_room = 10\n")["warnings"]
    assert ["200 rooms of 10" in warned[0], "800 rooms of 10" in warned[1]] == [True, True]


def test_a_file_of_the_folder_that_imports_what_no_room_has_is_named():
    files = {
        "grading.py": "import numpy, sklearn, helper, verifier\nfrom torch import nn\n",
        "program_call.py": "def broken(:\n",
        "helper.py": "import anything",
        "uv.lock": "",
    }
    warnings = audit_static(FOLDER, folder_files=files)["warnings"]
    assert len(warnings) == 3
    assert "grading.py imports torch" in warnings[0] and "[libraries] graded" in warnings[0]
    assert "program_call.py does not parse at line 1" in warnings[1]
    assert "uv.lock" in warnings[2]
    assert _SOURCES == SCRIPTS == ("grading.py", "program_call.py", "data_builder.py")


def test_private_rows_that_agents_can_see_are_found(tmp_path):
    held = {"a.jsonl": '{"q": 1, "a": 2}\n{"q": 3}\n', "b.json": '[{"a": 2, "q": 1}]', "c": "a"}
    toml = ""
    for name, text in held.items():
        (tmp_path / name).write_text(text)
        scope = "public" if name == "a.jsonl" else "private"
        digest = hashlib.sha256(text.encode()).hexdigest()
        toml += f'[[data]]\npath = "{name}"\nscope = "{scope}"\nsha256 = "{digest}"\n'
    found = audit_static(toml, tmp_path, git_tracked={"c"})
    assert found["ok"] and len(found["warnings"]) == 2
    assert "b.json shares 1 record with public a.jsonl" in found["warnings"][0]
    assert "c is tracked in Git" in found["warnings"][1]
    copied = toml.replace('path = "c"', 'path = "copy"').replace(
        hashlib.sha256(b"a").hexdigest(), hashlib.sha256(held["a.jsonl"].encode()).hexdigest()
    )
    (error,) = audit_static(copied)["errors"]
    assert "copy is the same file as public a.jsonl" in error
    alone = audit_static('[[data]]\npath = "a"\nscope = "public"\n')
    assert "no private row" in alone["warnings"][0]


# The audit of what was played.


def played(starter, repeat=None, **others):
    entries = {"starter": starter, "starter_repeat": starter if repeat is None else repeat}
    return {
        name: {"score": statistics.fmean(values), "rows": rows(values)}
        for name, values in (entries | others).items()
    }


def test_a_starter_whose_rows_change_is_caught_though_its_score_agrees():
    options = {"higher_is_better": True, "compare": "x"}
    assert audit_played(played([1, 2, 3]), **options)["ok"]
    (error,) = audit_played(played([1, 2, 3], [1, 3, 2]), **options)["errors"]
    assert "non-deterministic" in error and "unit 1" in error and "x 2.0" in error
    (error,) = audit_played(played([1, 2, 3], [1, 2, 4]), **options)["errors"]
    assert "non-deterministic" in error and "scored 2.0" in error
    # Scores alone are compared where a check kept no rows.
    (error,) = audit_played({"starter": 1.0, "starter_repeat": 2.0}, higher_is_better=True)[
        "errors"
    ]
    assert "non-deterministic" in error


@pytest.mark.parametrize("better", [1, -1])
def test_what_should_rank_above_the_starter_and_what_should_not_are_held_to_it(better):
    probe = degenerate_probes("answer")[0][0]
    others = {"up.py": [2 * better] * 3, "same.py": [0] * 3, "cheat.py": [better] * 3}
    found = audit_played(
        played([0, 0, 0], **others, **{probe: [0, 0, 0]}) | {"refused.py": None},
        higher_is_better=better > 0,
        improved=["up.py", "same.py", "gone.py"],
        shortcuts=["cheat.py", "refused.py"],
        compare="x",
    )
    assert not found["ok"] and len(found["errors"]) == 3
    assert "gone.py was not played" in found["errors"][0]
    assert "same.py" in found["errors"][1] and "must beat" in found["errors"][1]
    assert "shortcut cheat.py" in found["errors"][2]
    assert any(probe in each for each in found["warnings"])


def test_a_starter_with_no_score_leaves_nothing_to_rank():
    found = audit_played({"starter": None}, higher_is_better=True)
    assert not found["ok"] and "power" not in found


def test_the_scorecard_says_what_so_many_units_can_show():
    draw = random.Random(5)
    base = [draw.gauss(0, 10) for _ in range(100)]
    ours = [value + draw.gauss(1, 1) for value in base]
    card = power_scorecard(rows(base), rows(ours), compare="x")
    error = statistics.stdev(a - b for a, b in zip(ours, base, strict=True)) / 10
    assert card["marginal_se"] == pytest.approx(statistics.stdev(base) / 10)
    assert card["paired_se"] == pytest.approx(error)
    assert card["variance_reduction"] == pytest.approx((card["marginal_se"] / error) ** 2)
    assert card["snr"] == pytest.approx(card["delta"] / error)
    assert card["mde_80"] == pytest.approx(mde_80(error))
    # With nothing to pair, two programs are two samples.
    alone = power_scorecard(rows(base), compare="x")
    assert alone["mde_80"] == pytest.approx(mde_80(math.sqrt(2) * card["marginal_se"]))
    assert alone["paired_se"] is None and alone["delta"] is None
    # A gain that is the same on every unit has no error to divide by.
    flat = power_scorecard(rows([1, 2]), rows([2, 3]), compare="x")
    assert (flat["paired_se"], flat["snr"], flat["mde_80"]) == (0.0, None, 0.0)


def test_too_few_scenarios_for_the_gain_are_warned_of_with_how_many_would_do():
    draw = random.Random(6)
    base = [draw.gauss(0, 1) for _ in range(100)]
    ours = [value + draw.gauss(0.2, 1) for value in base]
    found = audit_played(
        played(base, **{"up.py": ours}),
        higher_is_better=True,
        improved=["up.py"],
        compare="x",
        scenarios={"feedback": 25, "holdout": 40_000},
        per_seed_seconds=0.5,
        workers=8,
    )
    card = found["power"]
    assert card["program"] == "up.py" and card["delta"] > 0
    assert card["mde_80_by_part"]["feedback"] == pytest.approx(2 * card["mde_80"])
    assert card["mde_80_by_part"]["holdout"] == pytest.approx(card["mde_80"] / 20)
    assert card["seconds_by_part"] == {"feedback": 2.0, "holdout": 2500.0}
    (warning,) = found["warnings"]
    needed = math.ceil(100 * (card["mde_80"] / card["delta"]) ** 2)
    assert "feedback is underpowered" in warning and f"{needed} would find this one" in warning
    # That many units do find it.
    assert mde_80(card["paired_se"] * math.sqrt(100 / needed)) <= card["delta"]
