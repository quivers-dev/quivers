"""A program reads a computation call inside a let or score expression.

A call of a computation with an empty effect row, written inside the
expression of a ``score`` or ``let`` step, elaborates as the step
``let fresh <- f(...)`` before it would, so the program checks to the same
core term as binding the call first; a call of a computation that performs
effects is refused at the call with the binding to write.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.loading import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.content_hash import alpha_hash
from quivers.testing import run_module

_DENSITY = """\
define density(location : Real, y : Int) : Real !{} =
    return log(select(y == 0, 0.25, 0.75)) + 0.0 * location
"""

_MODULE = """\
import std.weights as Weights
{imports}
object Trial : FinSet 1

{density}
program rated(location : Real, y : Int) : Trial -> Int
{steps}
    return y

define weighed(location : Real, y : Int) : Int * LogWeight !{{}} =
    handle score with Weights.weigh[Int] in
        rated(location, y)

define mass(y : Int) : Real !{{}} =
    let run <- weighed(1.0, y)
    return exp(weight_value(run[1]))

test "the score of a computation call" [numbers=float64] =
    expect mass(1) == 0.75 within 1e-12
"""

_STEPS = {
    "inline": "    score rating = density(location, y)",
    "pure-let": "    let d = density(location, y)\n    score rating = d",
    "in-arithmetic": (
        "    score rating = 0.5 * density(location, y) + 0.5 * density(location, y)"
    ),
    "bound": "    let d <- density(location, y)\n    score rating = d",
}


def _source(
    steps: str, density: str = _DENSITY, callee: str = "density", imports: str = ""
) -> str:
    return _MODULE.format(
        imports=imports, density=density, steps=steps.replace("density", callee)
    )


def _passes_everywhere(path: Path, source: str, roots: tuple[Path, ...]) -> None:
    report = run_module(path, None, roots=roots)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [
        diagnostic
        for diagnostic in check_file(path, roots=roots)
        if diagnostic.severity == "error"
    ] == []
    load(path, roots=roots)
    loads(source, roots=roots, file_path=path)


@pytest.mark.parametrize("form", sorted(_STEPS))
def test_every_entry_point_scores_the_call(form: str, tmp_path: Path) -> None:
    source = _source(_STEPS[form])
    path = tmp_path / "scored.qvr"
    path.write_text(source, encoding="utf-8")
    _passes_everywhere(path, source, (tmp_path,))


@pytest.mark.parametrize("form", ["inline", "bound"])
def test_an_imported_computation_is_scored(form: str, tmp_path: Path) -> None:
    (tmp_path / "density.qvr").write_text(
        _DENSITY + "\nexport density\n", encoding="utf-8"
    )
    source = _source(
        _STEPS[form], density="", callee="D.density", imports="import density as D\n"
    )
    path = tmp_path / "scored.qvr"
    path.write_text(source, encoding="utf-8")
    _passes_everywhere(path, source, (tmp_path,))


def _rated(source: str) -> str:
    module = lower_flat_to_qiec(interpret_source(source))
    return alpha_hash(
        next(item for item in module.computations if item.name == "rated")
    )


def test_an_inline_call_checks_as_the_bound_call() -> None:
    assert _rated(_source(_STEPS["inline"])) == _rated(_source(_STEPS["bound"]))
    assert _rated(_source(_STEPS["inline"])) != _rated(
        _source("    score rating = 0.0 * location")
    )


def test_an_effectful_call_in_an_expression_is_refused_at_the_call() -> None:
    noisy = (
        "define density(location : Real, y : Int) : Real !{random} =\n"
        '    let u <- perform random.sample[Real](site("u"), '
        "Uniform(low=0.0, high=1.0))\n"
        "    return u + 0.0 * location\n"
    )
    with pytest.raises(
        QiecDiagnosticError,
        match=(
            r"^<source>:10:19: \[qiec-program\] `density` performs effects "
            r"\(!\{random : Random\}\); "
            r"bind its result with `<-` in a statement of its own$"
        ),
    ):
        loads(_source(_STEPS["inline"], density=noisy))
