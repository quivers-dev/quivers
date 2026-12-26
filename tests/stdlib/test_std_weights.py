"""``std.weights`` against hand-computed log weights.

Each model is loaded from source that imports ``std.weights`` and run on
the reference machine. The handler's answer is held at ``rel=1e-12`` to a
float64 literal computed by hand from the Normal log density
``-log(2 pi) / 2 - log(s) - ((y - m) / s)^2 / 2``. The same models run
under the core runtime's accumulating ``Score`` handler, which the
authored handler must agree with, and installing the handler on an
instance of another interface is refused by the checker.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads, lower_flat_to_qiec
from quivers.dsl.modules import interpret, load_file_graph
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, RuntimeConfiguration, RuntimeSelection, run_named
from quivers.qiec.program_runtime import computation_runtime

_REL = 1e-12

_SOURCE = """\
import std.weights as weights

object Trial : FinSet 1

object Values : Real 1

program observed : Trial -> Values
    observe y <- Normal(loc=0.0, scale=1.0)
    observe z <- Normal(loc=y, scale=2.0)
    return y

program mixture : Trial -> Values
    let probs = [0.25, 0.75]
    marginalize k <- Categorical(probs=probs)
        let center = 2.0 * real(int(k))
        observe y <- Normal(loc=center, scale=1.0)
    return y

define weigh_observed(y : Real, z : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        observed(y, z)

define weigh_mixture(y : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        mixture(y)

define unscored(x : Real) : Real !{score} =
    if x > 10.0 then
        perform score.add(weight(1.0))
        return x
    else
        return x

define weigh_nothing(x : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        unscored(x)

define inner(y : Real, z : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        observed(y, z)

define rescored(y : Real, z : Real) : Real !{score} =
    let (value, w) <- inner(y, z)
    perform score.add(w)
    perform score.add(w)
    return value

define weigh_twice(y : Real, z : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        rescored(y, z)

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define accumulate_observed(y : Real, z : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        observed(y, z)
"""

_OBSERVED = -2.7810242469692907
"""``log N(0.5; 0, 1) + log N(1.5; 0.5, 2)``: ``-log(2 pi) - log 2 - 1/8 - 1/8``."""

_MIXTURE = -1.796467965432146
"""``log(0.25 N(0.3; 0, 1) + 0.75 N(0.3; 2, 1))``, by log-sum-exp of the
two weighted component log densities."""


def _normal(mean: float, scale: float, value: float) -> float:
    """The log density of a Normal law, written out.

    Parameters
    ----------
    mean : float
        The law's mean.
    scale : float
        Its standard deviation.
    value : float
        The point at which the density is read.

    Returns
    -------
    float
        ``-log(2 pi) / 2 - log(scale) - ((value - mean) / scale)^2 / 2``.
    """
    return (
        -0.5 * math.log(2.0 * math.pi)
        - math.log(scale)
        - 0.5 * ((value - mean) / scale) ** 2
    )


def _pair(answer: HeldValue) -> tuple[float, float]:
    """Read a run's answer as a value and a log weight.

    Parameters
    ----------
    answer : HeldValue
        The answer of a computation of type ``Real * LogWeight``.

    Returns
    -------
    tuple[float, float]
        The value and the log weight, as floats.
    """
    assert isinstance(answer, tuple) and len(answer) == 2
    value, weight = answer
    assert isinstance(value, torch.Tensor) and isinstance(weight, torch.Tensor)
    return float(value), float(weight)


def _answer(module: QiecModule, name: str, *arguments: float) -> tuple[float, float]:
    """Run a computation under its default runtime and read its answer.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation answering a value paired with a ``LogWeight``.
    *arguments : float
        Its value arguments.

    Returns
    -------
    tuple[float, float]
        The value and the log weight, as floats.
    """
    return _pair(
        run_named(
            module, name, arguments, runtime=computation_runtime(module, name)
        ).value
    )


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """The checked module of the source.

    Returns
    -------
    QiecModule
        The module lowered from ``_SOURCE``.
    """
    lowered = loads(_SOURCE).qiec
    assert lowered is not None
    return lowered


def test_the_literals_are_the_formulas() -> None:
    assert _normal(0.0, 1.0, 0.5) + _normal(0.5, 2.0, 1.5) == pytest.approx(
        _OBSERVED, rel=_REL
    )
    components = (
        math.log(0.25) + _normal(0.0, 1.0, 0.3),
        math.log(0.75) + _normal(2.0, 1.0, 0.3),
    )
    top = max(components)
    marginal = top + math.log(sum(math.exp(c - top) for c in components))
    assert marginal == pytest.approx(_MIXTURE, rel=_REL)


def test_weigh_sums_the_log_densities_of_the_observations(module: QiecModule) -> None:
    value, weight = _answer(module, "weigh_observed", 0.5, 1.5)
    assert value == 0.5
    assert weight == pytest.approx(_OBSERVED, rel=_REL)
    assert weight != pytest.approx(_normal(0.0, 1.0, 0.5), rel=_REL)


def test_weigh_reads_the_log_marginal_of_a_marginalize_block(
    module: QiecModule,
) -> None:
    value, weight = _answer(module, "weigh_mixture", 0.3)
    assert value == pytest.approx(0.3, rel=_REL)
    assert weight == pytest.approx(_MIXTURE, rel=_REL)
    for component in (
        math.log(0.25) + _normal(0.0, 1.0, 0.3),
        math.log(0.75) + _normal(2.0, 1.0, 0.3),
    ):
        assert weight != pytest.approx(component, rel=_REL)


def test_weigh_answers_zero_for_a_run_that_adds_nothing(
    module: QiecModule,
) -> None:
    assert _answer(module, "weigh_nothing", 4.0) == (4.0, 0.0)
    assert _answer(module, "weigh_nothing", 20.0) == (20.0, 1.0)


def test_the_answered_weight_can_be_added_to_an_enclosing_score(
    module: QiecModule,
) -> None:
    value, weight = _answer(module, "weigh_twice", 0.5, 1.5)
    assert value == 0.5
    assert weight == pytest.approx(2.0 * _OBSERVED, rel=_REL)


def test_weigh_agrees_with_the_core_accumulating_handler(module: QiecModule) -> None:
    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core",
                options={"handlers": {"accumulate": {"kind": "score"}}},
            ),
        ),
    )
    accumulated = _pair(
        run_named(module, "accumulate_observed", (0.5, 1.5), runtime=runtime).value
    )
    assert accumulated == pytest.approx(
        _answer(module, "weigh_observed", 0.5, 1.5), rel=_REL
    )


def test_weigh_is_refused_on_an_instance_of_another_interface() -> None:
    source = """\
import std.weights as weights

instance random : Random

define draw() : Real !{random} =
    perform random.sample[Real](site("x"), Normal(loc=0.0, scale=1.0))

define misplaced() : Real * LogWeight !{} =
    handle random with weights.weigh in
        draw()
"""
    with pytest.raises(QiecDiagnosticError, match="handler 'weights.weigh'") as caught:
        loads(source)
    assert caught.value.code == "qiec-row"


_WEIGHED = """\
import std.weights as weights

object Trial : FinSet 1

object Values : Real 1

program observed(y : Real) : Trial -> Values
    observe y <- Normal(loc=0.0, scale=1.0)
    return y

export define weighed(y : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        observed(y)

export define score(y : Real) : Real !{} =
    return y + 1.0
"""
"""A module that reads its program's weight under its implicit ``score``
instance and also exports a computation named ``score``."""

_CLIENT = """\
import weighed as W

define gap(y : Real) : Real !{} =
    let run <- W.weighed(y)
    let shifted <- W.score(y)
    return weight_value(run[1]) - shifted

define pair(y : Real) : Real * LogWeight !{} =
    W.weighed(y)
"""
"""A module that runs the exported ``weighed`` and calls ``score``."""


def _expected_gap(y: float) -> float:
    """The answer of the client's ``gap`` at ``y``.

    Parameters
    ----------
    y : float
        The observation.

    Returns
    -------
    float
        The standard Normal log density at ``y`` less ``y + 1``.
    """
    return _normal(0.0, 1.0, y) - (y + 1.0)


def _gap(module: QiecModule, y: float) -> float:
    """Run the client's ``gap`` at ``y``.

    Parameters
    ----------
    module : QiecModule
        The client's checked module.
    y : float
        The observation.

    Returns
    -------
    float
        The answer of ``gap``.
    """
    run = run_named(module, "gap", (y,), runtime=computation_runtime(module, "gap"))
    return float(torch.as_tensor(run.value))


def test_weigh_in_an_imported_module_reads_its_weight(tmp_path: Path) -> None:
    """A handle on the implicit instance survives import, beside a ``score``."""
    (tmp_path / "weighed.qvr").write_text(_WEIGHED)
    client = tmp_path / "client.qvr"
    client.write_text(_CLIENT)
    module = lower_flat_to_qiec(
        interpret(load_file_graph(client, roots=(tmp_path,))),
        module_name="client",
        file_path=str(client),
    )
    assert _gap(module, 0.5) == pytest.approx(_expected_gap(0.5), rel=_REL)
    value, weight = _answer(module, "pair", 1.25)
    assert value == 1.25
    assert weight == pytest.approx(_normal(0.0, 1.0, 1.25), rel=_REL)


def test_weigh_in_a_module_imported_by_loads_reads_its_weight(
    tmp_path: Path,
) -> None:
    """``loads`` resolves the imported module's instance as a file graph does."""
    (tmp_path / "weighed.qvr").write_text(_WEIGHED)
    module = loads(_CLIENT, roots=(tmp_path,)).qiec
    assert module is not None
    assert _gap(module, -0.75) == pytest.approx(_expected_gap(-0.75), rel=_REL)


def test_a_handle_on_a_name_no_instance_carries_is_refused() -> None:
    """A computation does not stand in for the instance a handle names."""
    source = """\
import std.weights as weights

define score(y : Real) : Real !{} =
    return y + 1.0

define misplaced() : Real * LogWeight !{} =
    handle score with weights.weigh in
        score(0.0)
"""
    with pytest.raises(QiecDiagnosticError, match="score") as caught:
        loads(source)
    assert caught.value.code == "qiec-handler"
