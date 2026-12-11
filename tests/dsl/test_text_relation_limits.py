"""The limits record a generated relation query takes, at the QVR surface.

A query takes any record with at least `states`, `work`, and `closure`. A
record may also carry `tolerance` and `iterations`, which settle the
iterative solve of a cyclic component; each it omits is the engine's
default. `std.strings.Limits` gives both fields defaults, so a record value
written at that type may omit them.

The machine is a two-state insertion cycle with arcs of weight ``r`` and
stop weights of one, so the output mass of the empty input is the geometric
series ``1 / (1 - r)``; ``exact_order=1`` and ``wavefront=False`` force the
iterative solve.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

from quivers.core.relations.switches import ClosureOptions
from quivers.core.relations.switches import engine_options
from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, QiecModule
from quivers.qiec.entries import invoke_entry

_RADIUS = 0.99
_EXACT = 1 / (1 - _RADIUS)
_DEFAULTS = ClosureOptions()

_RELATION = f"""import std.strings as S

object Sigma : {{a, b}}

relation grow [algebra=markov, states=2]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(eps, 0), weight=ins]
    arc 1 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]
    final 1 [weight=stop]

define w() : grow.Weights !{{}} =
    return {{one = 1.0, ins = {_RADIUS}, stop = 1.0}}
"""

_QUERIES = f"""
define annotated() : S.Limits !{{}} =
    return {{states = 1000, work = 100000, closure = 64}}

export define bounds(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64}})

export define spelled(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64, tolerance = {_DEFAULTS.tolerance!r}, iterations = {_DEFAULTS.iterations}}})

export define standard(x : String) : Real !{{}} =
    let weights <- w()
    let limits <- S.limits()
    grow.weight(grow.tape0(x), grow.any1, weights, limits)

export define declared(x : String) : Real !{{}} =
    let weights <- w()
    let limits <- annotated()
    grow.weight(grow.tape0(x), grow.any1, weights, limits)

export define tight(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64, tolerance = 1e-14}})

export define loose(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64, tolerance = 1e-4}})

export define few(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64, tolerance = 1e-14, iterations = 5}})

export define noted(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {{states = 1000, work = 100000, closure = 64, note = 2.0}})
"""

_ITERATIVE = {"closure": ClosureOptions(exact_order=1), "wavefront": False}


@cache
def _module() -> QiecModule:
    module = loads(_RELATION + _QUERIES).qiec
    assert module is not None
    return module


def _mass(entry: str) -> float:
    value = invoke_entry(_module(), entry, ("",)).value
    assert isinstance(value, torch.Tensor)
    return float(value)


def _refusal(body: str) -> str:
    with pytest.raises(Exception) as error:
        _ = loads(_RELATION + body).qiec
    return str(error.value)


def test_a_record_without_solve_settings_solves_with_the_defaults():
    with engine_options(**_ITERATIVE):
        bounds = _mass("bounds")
        spelled = _mass("spelled")
        standard = _mass("standard")
        declared = _mass("declared")
    assert bounds == pytest.approx(_EXACT, rel=1e-11)
    assert spelled == bounds
    assert standard == bounds
    assert declared == bounds


def test_the_defaults_override_ambient_settings_at_the_surface():
    # the request always carries both settings, so a looser ambient
    # tolerance does not reach a query whose record omits it
    with engine_options(
        closure=ClosureOptions(exact_order=1, tolerance=1e-4), wavefront=False
    ):
        bounds = _mass("bounds")
    assert bounds == pytest.approx(_EXACT, rel=1e-11)


def test_a_looser_tolerance_moves_the_answer_only_within_its_bound():
    with engine_options(**_ITERATIVE):
        tight = _mass("tight")
        loose = _mass("loose")
    assert tight == pytest.approx(_EXACT, rel=1e-11)
    assert loose != tight
    # a stopped Jacobi iteration errs by at most r / (1 - r) times its last
    # relative change
    assert abs(loose - _EXACT) / _EXACT <= _RADIUS / (1 - _RADIUS) * 1e-4


def test_too_few_iterations_are_refused_naming_the_limit():
    with engine_options(**_ITERATIVE):
        with pytest.raises(ExecutionFailure, match="iterations"):
            _mass("few")


def test_a_record_with_other_fields_is_accepted():
    with engine_options(**_ITERATIVE):
        assert _mass("noted") == _mass("bounds")


@pytest.mark.parametrize(
    ("limits", "named"),
    [
        ('{states = 10, work = 10, closure = 1, tolerance = "tight"}', "tolerance"),
        ('{states = 10, work = 10, closure = 1, iterations = "many"}', "iterations"),
        ("{states = 10, work = 10, tolerance = 1e-6}", "closure"),
    ],
)
def test_a_mistyped_or_missing_field_is_refused(limits, named):
    message = _refusal(
        f"""
export define bad(x : String) : Real !{{}} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {limits})
"""
    )
    assert named in message


def test_an_integer_literal_for_a_real_field_is_read_as_real():
    # the record literal is checked against the fields the query requires,
    # so ``1`` is the tolerance ``1.0``, as an integer literal argument is
    # wherever a Real is expected
    _ = (
        loads(
            _RELATION
            + """
export define good(x : String) : Real !{} =
    let weights <- w()
    grow.weight(grow.tape0(x), grow.any1, weights, {states = 10, work = 10, closure = 1, tolerance = 1})
"""
        )
    ).qiec


def test_a_declared_limits_value_omitting_a_bound_is_refused():
    message = _refusal(
        """
define partial() : S.Limits !{} =
    return {states = 10, work = 10}
"""
    )
    assert "closure" in message
