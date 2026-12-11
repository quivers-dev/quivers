"""The iterative-solve fields of a limits record: ``tolerance`` and ``iterations``.

A limits record may carry, beside ``states``, ``work`` and ``closure``, the
tolerance and the iteration bound of the iterative closure of a cyclic
component. A three-field record answers exactly as before. A looser
tolerance may move the answer, but never beyond what the tolerance allows
for the component's spectral radius, and too few iterations are refused
naming the limits. Checked on both evaluators (PyTorch, and ArcWeight when
installed), single and batched.

The machine is a two-state insertion cycle with arcs of weight ``r`` and stop
weights of one, so the output mass of the empty input is the geometric
series ``1 / (1 - r)`` and the cyclic component has order two;
``exact_order=1`` and ``wavefront=False`` force the iterative solve.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from quivers.core.relations.switches import ClosureOptions
from quivers.core.relations.engine.options import arcweight_closure
from quivers.core.relations.switches import (
    current_options,
    engine_options,
)
from quivers.dsl import Compiler, parse
from quivers.qiec._text_relation import _query_for
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.types import STRING

_RADIUS = 0.99

_SOURCE = f"""\
object Sigma : {{a, b}}

relation grow [algebra=markov, states=2]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(eps, 0), weight=ins]
    arc 1 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]
    final 1 [weight=stop]

relation grown = trim(grow)

export define mass(x : String) : Real !{{}} =
    grow.weight(grow.tape0(x), grow.any1, {{one = 1.0, ins = {_RADIUS}, stop = 1.0}}, {{states = 1000, work = 100000, closure = 64}})

export define grown_mass(x : String) : Real !{{}} =
    grown.weight(grown.tape0(x), grown.any1, {{one = 1.0, ins = {_RADIUS}, stop = 1.0}}, {{states = 1000, work = 100000, closure = 64}})
"""

_SETTINGS = [
    pytest.param({"backend": "numpy", "kernel": "torch"}, id="torch"),
    pytest.param(
        {"backend": "arcweight"},
        id="arcweight",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("arcweight") is None,
            reason="the optional arcweight package is not installed",
        ),
    ),
]


@pytest.fixture(scope="module", params=["grow", "grown"])
def query(request):
    """The primitive (wavefront or plan) and a derived relation (recipe plans,
    ArcWeight's evaluator under the ArcWeight setting)."""
    name = request.param
    module = Compiler(parse(_SOURCE), module_name="solve").qiec_module
    assert module is not None
    handler = next(
        h
        for h in module.handlers
        if isinstance(h.foreign, TextRelationQuery)
        and h.foreign.operation == "weight"
        and h.name.startswith(f"{name}.")
    )
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    return adapter, handler.output_type, _query_for(adapter, name)


def _limits(**extra: float | int) -> RuntimeRecord:
    fields: dict[str, torch.Tensor] = {
        "closure": torch.tensor(64),
        "states": torch.tensor(1000),
        "work": torch.tensor(100000),
    }
    for label, value in extra.items():
        fields[label] = torch.tensor(
            value, dtype=torch.float64 if isinstance(value, float) else torch.int64
        )
    labels = tuple(sorted(fields))
    return RuntimeRecord(labels=labels, values=tuple(fields[k] for k in labels))


def _record() -> RuntimeRecord:
    fields = {
        "ins": torch.tensor(_RADIUS, dtype=torch.float64),
        "one": torch.tensor(1.0, dtype=torch.float64),
        "stop": torch.tensor(1.0, dtype=torch.float64),
    }
    labels = tuple(sorted(fields))
    return RuntimeRecord(labels=labels, values=tuple(fields[k] for k in labels))


def _mass(query, limits: RuntimeRecord, batched: bool = False) -> float:
    adapter, output_type, runtime = query
    words = tuple(
        RuntimeConstructor(
            constructor=adapter.words[tape][0],
            static_arguments=(),
            result_type=STRING,
            fields=("",),
        )
        if tape == 0
        else RuntimeConstructor(
            constructor=adapter.words[tape][2],
            static_arguments=(),
            result_type=STRING,
            fields=(),
        )
        for tape in range(2)
    )
    if batched:
        values = runtime.evaluate_batch(((words, words), _record(), limits), STRING)
        assert isinstance(values, torch.Tensor)
        assert float(values[0]) == float(values[1])
        return float(values[0])
    value = runtime.evaluate((*words, _record(), limits), output_type)
    assert isinstance(value, torch.Tensor)
    return float(value)


_EXACT = 1 / (1 - _RADIUS)


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("batched", [False, True])
def test_a_three_field_record_answers_as_before(query, settings, batched):
    with engine_options(**settings):
        plain = _mass(query, _limits(), batched)
        defaults = ClosureOptions()
        named = _mass(
            query,
            _limits(tolerance=defaults.tolerance, iterations=defaults.iterations),
            batched,
        )
    assert plain == pytest.approx(_EXACT, rel=1e-12)
    # the defaults spelled out are the defaults
    assert named == plain


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("batched", [False, True])
def test_a_looser_tolerance_moves_the_answer_only_within_its_bound(
    query, settings, batched
):
    with engine_options(
        closure=ClosureOptions(exact_order=1), wavefront=False, **settings
    ):
        tight = _mass(query, _limits(tolerance=1e-14), batched)
        loose = _mass(query, _limits(tolerance=1e-4), batched)
    assert tight == pytest.approx(_EXACT, rel=1e-11)
    assert loose != tight
    # a stopped Jacobi iteration errs by at most r / (1 - r) times its last
    # relative change
    bound = _RADIUS / (1 - _RADIUS) * 1e-4
    assert abs(loose - _EXACT) / _EXACT <= bound


@pytest.mark.parametrize("settings", _SETTINGS)
def test_too_few_iterations_are_refused_naming_the_limits(query, settings):
    with engine_options(
        closure=ClosureOptions(exact_order=1), wavefront=False, **settings
    ):
        with pytest.raises((ValueError, ArithmeticError)) as caught:
            _mass(query, _limits(tolerance=1e-14, iterations=5))
    message = str(caught.value)
    assert "iterations" in message
    # both evaluators report how far the last sweep was from the tolerance
    assert "last relative change" in message


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"tolerance": 0.0}, "tolerance"),
        ({"tolerance": float("inf")}, "tolerance"),
        ({"iterations": 0}, "iterations"),
    ],
)
def test_bad_settings_are_refused_naming_the_field(query, extra, field):
    with pytest.raises(ValueError, match=field):
        _mass(query, _limits(**extra))


def test_settings_leave_the_engine_options_unchanged_after_the_call(query):
    before = current_options()
    _mass(query, _limits(tolerance=1e-6, iterations=1000))
    assert current_options() == before


def test_arcweight_receives_the_pytorch_closure_settings():
    # with no settings ArcWeight solves to the PyTorch evaluator's bound
    assert dict(arcweight_closure(current_options())) == {
        "exact_threshold": ClosureOptions().exact_order,
        "max_iterations": ClosureOptions().iterations,
        "tolerance": ClosureOptions().tolerance,
    }
    assert ClosureOptions().tolerance == 1e-13
    assert ClosureOptions().iterations == 100_000
    with engine_options(closure=ClosureOptions(tolerance=1e-6)):
        settings = dict(arcweight_closure(current_options()))
    assert settings == {
        "exact_threshold": ClosureOptions().exact_order,
        "max_iterations": ClosureOptions().iterations,
        "tolerance": 1e-6,
    }
