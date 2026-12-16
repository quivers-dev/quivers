"""Resampling nulls of experiments against SciPy, MNE, and direct enumeration.

Each test writes a project with a data file and an experiment whose
``null`` clause ranges a statistic over a group from ``std.resampling``,
runs it, and compares the record's p-values with an independent reference:
``scipy.stats.permutation_test`` for sign flips and two-sample
permutations, ``mne.stats.permutation_t_test`` for max-statistic
family-wise p-values, and enumeration with ``itertools`` for permutations
within blocks. Exact enumeration is compared exactly, and Monte Carlo
draws against the same uniform variates mapped through NumPy.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import cast

import mne
import numpy as np
import pytest
import torch
from scipy import stats

from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from quivers.incremental.store import ArtifactStore
from quivers.inference.pathfinder import stream
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import REAL
from quivers.testing.runner import run_module

HEADER = """import std.resampling
open std.resampling

export define abs_t[n : Nat, d : Nat](x : Real[Fin n, Fin d], s : Real[Fin n]) : Real[Fin d] !{} =
    let z <- flip_rows[n, d](x, s)
    let m = mean(z, axis=0)
    let v = sum(square(z - outer(0.0 * s + 1.0, m)), axis=0) / (real(length(s)) - 1.0)
    return abs(m / sqrt(v / real(length(s))))

export define mean_difference[n : Nat](y : Real[Fin n], group : Real[Fin n], p : Int[Fin n]) : Real !{} =
    let z <- permute[n](y, p)
    return sum(z * group) / sum(group) - sum(z * (1.0 - group)) / sum(1.0 - group)
"""


def _project(
    root: Path, body: str, data: dict[str, object], program: dict[str, str]
) -> Path:
    """Write a project whose ``center`` program takes every data value.

    Parameters
    ----------
    root : Path
        The project directory.
    body : str
        The experiment.
    data : dict[str, object]
        Each data file's value, by name.
    program : dict[str, str]
        The type of each data value, by name; the program reads them all,
        which is where an experiment's values get their types.

    Returns
    -------
    Path
        The module.
    """
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    for name, value in data.items():
        (root / f"{name}.json").write_text(json.dumps(value))
    parameters = ", ".join(f"{name} : {type_}" for name, type_ in program.items())
    first = next(iter(program))
    center = (
        f"export define center({parameters}) : Real !{{}} =\n"
        f"    return sum({first}) * 0.0\n"
    )
    module = root / "model.qvr"
    module.write_text(HEADER + "\n" + center + body)
    return module


def _floats(value: JsonValue) -> list[float]:
    """A record's list of numbers.

    Parameters
    ----------
    value : JsonValue
        A list of numbers in a record.

    Returns
    -------
    list[float]
        The numbers.
    """
    assert isinstance(value, list)
    return [float(cast(float, item)) for item in value]


def _nulls(module: Path) -> dict[str, dict[str, JsonValue]]:
    """Run the module's experiment and return its record's nulls.

    Parameters
    ----------
    module : Path
        The module.

    Returns
    -------
    dict[str, dict[str, JsonValue]]
        Each null's record, by name.
    """
    (run,) = run_experiment(
        plan_experiment(module), store=ArtifactStore.for_project(module)
    )
    record = json.loads(json.dumps(run.record))
    return cast(dict[str, dict[str, JsonValue]], record["outputs"]["nulls"])


def _flip_experiment(n: int, null: str, extra: str = "") -> str:
    return f"""
experiment flipped
    program center
    data y <- "y.json"
    infer sample
    seed 3
    let flips <- sign_flips[{n}]()
{extra}    {null}
"""


def test_three_subjects_give_one_eighth(tmp_path: Path) -> None:
    module = _project(
        tmp_path,
        _flip_experiment(3, "null t over g in flips = mean(g * y)"),
        {"y": [1.0, 2.0, 3.0]},
        {"y": "Real[Fin 3]"},
    )
    result = _nulls(module)["t"]
    assert result["p"] == 0.125
    assert result["exact"] is True and result["elements"] == 8 and result["size"] == 8.0
    assert result["observed"] == 2.0


@pytest.mark.parametrize("tail", ["greater", "less"])
def test_sign_flips_match_scipy(tmp_path: Path, tail: str) -> None:
    y = np.random.default_rng(4).normal(0.3, 1.0, 9).round(6)
    module = _project(
        tmp_path,
        _flip_experiment(9, f'null t(tail = "{tail}") over g in flips = mean(g * y)'),
        {"y": y.tolist()},
        {"y": "Real[Fin 9]"},
    )
    result = _nulls(module)["t"]
    reference = stats.permutation_test(
        (y,),
        np.mean,
        permutation_type="samples",
        alternative=tail,
        n_resamples=cast(int, np.inf),
    )
    assert result["exact"] is True and result["elements"] == 2**9
    assert result["p"] == pytest.approx(reference.pvalue, abs=0.0)
    assert result["observed"] == pytest.approx(reference.statistic, rel=1e-12)


def test_two_sample_permutations_match_scipy(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    first, second = rng.normal(0.8, 1.0, 4).round(6), rng.normal(0.0, 1.0, 4).round(6)
    module = _project(
        tmp_path,
        """
experiment shuffled
    program center
    data y <- "y.json"
    data group <- "group.json"
    infer sample
    seed 5
    let perms <- permutations[8]()
    null d(draws = 50000, chunk = 8192) over p in perms <- mean_difference[8](y, group, p)
""",
        {"y": [*first.tolist(), *second.tolist()], "group": [1.0] * 4 + [0.0] * 4},
        {"y": "Real[Fin 8]", "group": "Real[Fin 8]"},
    )
    result = _nulls(module)["d"]
    reference = stats.permutation_test(
        (first, second),
        lambda a, b: np.mean(a) - np.mean(b),
        permutation_type="independent",
        alternative="greater",
        n_resamples=cast(int, np.inf),
    )
    assert result["exact"] is True and result["elements"] == math.factorial(8)
    # every split of the eight values is reached by 4! 4! permutations
    assert result["p"] == pytest.approx(reference.pvalue, rel=1e-12)


def test_block_permutations_match_enumeration(tmp_path: Path) -> None:
    x = [0.5, 1.5, -0.25, 2.0, 0.75, -1.0]
    y = [1.0, 2.0, 0.5, 3.0, 1.0, -0.5]
    blocks = [0, 1, 0, 1, 0, 1]
    module = _project(
        tmp_path,
        """
experiment blocked
    program center
    data y <- "y.json"
    data x <- "x.json"
    data blocks <- "blocks.json"
    infer sample
    seed 2
    let shuffles <- block_permutations[6](blocks)
    null r over p in shuffles <- permute_dot(x, y, p)
""".replace("permute_dot(x, y, p)", "covary[6](x, y, p)"),
        {"y": y, "x": x, "blocks": blocks},
        {"y": "Real[Fin 6]", "x": "Real[Fin 6]", "blocks": "Int[Fin 6]"},
    )
    module.write_text(
        module.read_text()
        + """
export define covary[n : Nat](x : Real[Fin n], y : Real[Fin n], p : Int[Fin n]) : Real !{} =
    let z <- permute[n](y, p)
    return sum(x * z)
"""
    )
    result = _nulls(module)["r"]
    xs, ys = np.array(x), np.array(y)
    members = [[i for i in range(6) if blocks[i] == b] for b in (0, 1)]
    null = []
    for first in itertools.permutations(members[0]):
        for second in itertools.permutations(members[1]):
            p = np.arange(6)
            p[members[0]] = first
            p[members[1]] = second
            null.append(float(xs @ ys[p]))
    observed = float(xs @ ys)
    expected = np.mean(np.array(null) >= observed - 1e-12)
    assert result["elements"] == 36 and result["exact"] is True
    assert result["p"] == pytest.approx(float(expected), abs=0.0)
    assert sorted(_floats(result["null_max"])) == pytest.approx(sorted(null), rel=1e-12)


def test_monte_carlo_draws_match_their_variates(tmp_path: Path) -> None:
    y = np.random.default_rng(9).normal(0.2, 1.0, 12).round(6)
    body = _flip_experiment(
        12,
        "null t(draws = 200, seed = 17, chunk = CHUNK) over g in flips = mean(g * y)",
    )
    module = _project(
        tmp_path, body.replace("CHUNK", "64"), {"y": y.tolist()}, {"y": "Real[Fin 12]"}
    )
    result = _nulls(module)["t"]
    uniforms = torch.rand(200, 12, generator=stream(17, 0), dtype=torch.float64)
    signs = np.where(uniforms.numpy() < 0.5, -1.0, 1.0)
    null = (signs * y).mean(axis=1)
    observed = y.mean()
    assert result["exact"] is False and result["elements"] == 200
    assert result["null_max"] == pytest.approx(null.tolist(), rel=1e-12)
    assert result["p"] == pytest.approx(
        (1 + np.sum(null >= observed - 1e-13)) / 201, abs=0.0
    )
    first_hash = plan_experiment(module).points[0].hash
    module.write_text(module.read_text().replace("chunk = 64", "chunk = 7"))
    assert plan_experiment(module).points[0].hash == first_hash
    assert _nulls(module)["t"] == result
    module.write_text(module.read_text().replace("seed = 17", "seed = 18"))
    assert plan_experiment(module).points[0].hash != first_hash
    assert _nulls(module)["t"]["null_max"] != result["null_max"]


def test_max_statistic_matches_mne(tmp_path: Path) -> None:
    x = np.random.default_rng(2).normal(0.4, 1.0, (7, 5)).round(6)
    x[:, 2] += 1.0
    module = _project(
        tmp_path,
        """
experiment channels
    program center
    data y <- "y.json"
    data x <- "x.json"
    infer sample
    seed 1
    let flips <- sign_flips[7]()
    null t(keep = "all") over g in flips <- abs_t[7, 5](x, g)
""",
        {"y": [0.0] * 7, "x": x.tolist()},
        {"y": "Real[Fin 7]", "x": "Real[Fin 7, Fin 5]"},
    )
    result = _nulls(module)["t"]
    # |t| is invariant under flipping every sign, so MNE's exact two-tailed
    # test enumerates the 64 flips that keep the first subject's sign, each
    # standing for itself and its negation; it is exact once n_permutations
    # exceeds 2^6 - 1 ("all" requests one element fewer)
    t_values, p_values, _ = mne.stats.permutation_t_test(
        x, n_permutations=2**7, tail=0, verbose=False
    )
    assert result["observed"] == pytest.approx(np.abs(t_values).tolist(), rel=1e-10)
    assert result["p_fwe"] == pytest.approx(p_values.tolist(), abs=1e-12)
    null = np.array([_floats(row) for row in cast(list[JsonValue], result["null"])])
    assert null.shape == (128, 5)
    assert result["null_max"] == pytest.approx(null.max(axis=1).tolist(), rel=1e-12)


def test_null_only_data_and_hash(tmp_path: Path) -> None:
    module = _project(
        tmp_path,
        """
experiment flipped
    program center
    data y <- "y.json"
    data z <- "z.json"
    infer sample
    seed 3
    let flips <- sign_flips[3]()
    null t over g in flips = mean(g * z)
""",
        {"y": [1.0, 2.0, 3.0], "z": [3.0, 2.0, 1.0]},
        {"y": "Real[Fin 3]", "z": "Real[Fin 3]"},
    )
    plan = plan_experiment(module)
    first = plan.points[0].hash
    (null,) = plan.nulls
    assert null.statistic == REAL
    assert null.digest
    equivalent = null.with_()
    assert equivalent is not null and equivalent == null
    same_plan = plan.with_(nulls=(equivalent,))
    assert same_plan == plan and hash(same_plan) == hash(plan)
    changed = null.with_(digest=null.digest + "updated")
    assert changed.statistic == REAL and changed != null
    assert plan.with_(nulls=(changed,)).nulls == (changed,)
    assert plan.nulls == (null,)
    assert _nulls(module)["t"]["p"] == 0.125
    module.write_text(
        module.read_text().replace("null t over", "null t(draws = 7) over")
    )
    # seven draws are fewer than the group's eight elements: Monte Carlo
    assert plan_experiment(module).points[0].hash != first
    assert _nulls(module)["t"]["exact"] is False


@pytest.mark.parametrize(
    ("null", "code", "message"),
    [
        ("null t over g in y = mean(g * y)", "experiment-null", "a group is a record"),
        ("null t over y in flips = mean(y)", "experiment-null", "shadows"),
        ("null t over g in flips = sum(g) > 0.0", "experiment-null", "real or integer"),
        (
            "null t(bogus = 1) over g in flips = mean(g * y)",
            "experiment-option",
            "no option",
        ),
        (
            'null t(tail = "both") over g in flips = mean(g * y)',
            "experiment-option",
            "is one of",
        ),
        (
            "null t(draws = 0) over g in flips = mean(g * y)",
            "experiment-option",
            "at least 1",
        ),
    ],
)
def test_invalid_nulls_are_refused(
    tmp_path: Path, null: str, code: str, message: str
) -> None:
    module = _project(
        tmp_path,
        _flip_experiment(3, null),
        {"y": [1.0, 2.0, 3.0]},
        {"y": "Real[Fin 3]"},
    )
    with pytest.raises(ExperimentError, match=message) as caught:
        plan_experiment(module)
    assert caught.value.code == code
    assert caught.value.line is not None and caught.value.line > 0


def test_two_nulls_of_one_name_are_refused(tmp_path: Path) -> None:
    module = _project(
        tmp_path,
        _flip_experiment(
            3,
            "null t over g in flips = mean(g * y)",
            extra="    null t over h in flips = sum(h * y)\n",
        ),
        {"y": [1.0, 2.0, 3.0]},
        {"y": "Real[Fin 3]"},
    )
    with pytest.raises(ExperimentError, match="already declared") as caught:
        plan_experiment(module)
    assert caught.value.code == "experiment-null"


GROUPS = """import std.resampling
open std.resampling

define flips_size() : Real !{} =
    let g <- sign_flips[3]()
    return g.size

define flip_five() : Real[Fin 3] !{} =
    let g <- sign_flips[3]()
    let e <- g.element(5)
    return e

define flip_draw() : Real[Fin 3] !{} =
    let g <- sign_flips[3]()
    let e <- g.random([0.2, 0.7, 0.4])
    return e

define perm_five() : Int[Fin 3] !{} =
    let g <- permutations[3]()
    let e <- g.element(5)
    return e

define block_three() : Int[Fin 4] !{} =
    let g <- block_permutations[4]([1, 0, 1, 0])
    let e <- g.element(3)
    return e

define block_size() : Real !{} =
    let g <- block_permutations[4]([1, 0, 1, 0])
    return g.size

define block_draw() : Int[Fin 4] !{} =
    let g <- block_permutations[4]([1, 0, 1, 0])
    let e <- g.random([0.9, 0.1, 0.2, 0.8])
    return e

define shift_three() : Int[Fin 4] !{} =
    let g <- cyclic_shifts[4]()
    let e <- g.element(3)
    return e

test "groups" [numbers=float64] =
    expect flips_size() == 8.0 within 0.0
    expect flip_five() == [-1.0, 1.0, -1.0] within 0.0
    expect flip_draw() == [-1.0, 1.0, -1.0] within 0.0
    expect perm_five() == [2, 0, 1]
    expect block_three() == [2, 3, 0, 1]
    expect block_size() == 4.0 within 0.0
    expect block_draw() == [2, 1, 0, 3]
    expect shift_three() == [3, 0, 1, 2]
"""


def test_groups_enumerate_and_draw_their_elements(tmp_path: Path) -> None:
    path = tmp_path / "groups.qvr"
    path.write_text(GROUPS)
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed"]


@pytest.mark.parametrize(("n", "blocks"), [(4, [0, 0, 0, 0]), (5, [0, 1, 0, 1, 0])])
def test_block_permutation_elements_are_the_whole_group(
    tmp_path: Path, n: int, blocks: list[int]
) -> None:
    code = [float(n**i) for i in range(n)]
    module = _project(
        tmp_path,
        f"""
experiment every
    program center
    data code <- "code.json"
    data blocks <- "blocks.json"
    infer sample
    seed 1
    let shuffles <- block_permutations[{n}](blocks)
    null c(keep = "all") over p in shuffles <- encode[{n}](code, p)
""",
        {"code": code, "blocks": blocks},
        {"code": f"Real[Fin {n}]", "blocks": f"Int[Fin {n}]"},
    )
    module.write_text(
        module.read_text()
        + """
export define encode[n : Nat](code : Real[Fin n], p : Int[Fin n]) : Real !{} =
    return sum(code * real(p))
"""
    )
    result = _nulls(module)["c"]
    expected = {
        sum(code[i] * p[i] for i in range(n))
        for p in itertools.permutations(range(n))
        if all(blocks[p[i]] == blocks[i] for i in range(n))
    }
    seen = _floats(result["null"])
    assert result["exact"] is True
    assert len(seen) == len(expected) == result["size"]
    assert set(seen) == expected
