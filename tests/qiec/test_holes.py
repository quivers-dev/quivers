"""The typed hole of the checked core.

`HoleValue` is well typed at its type and at no other; the reference
machine holds it as a closure and stops a step that must inspect it; the
stable wire form refuses it in both directions; content identity treats its
name as a name. A differential test pins that running around a hole in an
unused branch agrees with the hand-written module on the reference machine
and on a compiled target.
"""

from __future__ import annotations

import json

import pytest
import torch

from quivers._values import HeldValue

from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.checking import (
    HOLE_OBSERVER,
    CheckContext,
    KernelError,
    KernelRegistry,
    infer_computation,
    infer_value,
)
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.evaluator import (
    EvaluationError,
    Evaluator,
    HoleClosure,
    Indeterminate,
)
from quivers.qiec.execution import run_named
from quivers.qiec.holes import has_holes, hole_sites, holes_in
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.serialization import SerializationError, dumps, loads, to_data
from quivers.qiec.terms import (
    Bind,
    HoleValue,
    If,
    LiteralValue,
    Local,
    Return,
    TupleValue,
    Var,
)
from quivers.qiec.types import BOOL, INT, TypeApplication, product_type
from quivers.transpile import UnsupportedConstruct, transpile

_ORIGIN = SourceOrigin(
    module="m", structural_path=("body",), role="hole", source_protocol="qvr"
)


def _as_int(value: HeldValue) -> int:
    assert isinstance(value, torch.Tensor)
    return int(value)


def _float(value: HeldValue) -> float:
    assert isinstance(value, torch.Tensor | float | int)
    return float(value)


def _hole(name: str = "x", type_: TypeApplication = INT) -> HoleValue:
    return HoleValue(name=name, type=type_, origin=_ORIGIN)


def _int(value: int) -> LiteralValue:
    return LiteralValue(value=value, type=INT)


def _bool(value: bool) -> LiteralValue:
    return LiteralValue(value=value, type=BOOL)


# -- checking -----------------------------------------------------------------


def test_a_hole_infers_exactly_its_type() -> None:
    assert infer_value(_hole(), KernelRegistry()) == INT
    assert infer_value(_hole(type_=BOOL), KernelRegistry()) == BOOL


def test_a_hole_at_an_ill_formed_type_is_refused() -> None:
    malformed = TypeApplication(constructor=INT.constructor, arguments=(INT,))
    with pytest.raises(KernelError, match="expects 0 static arguments"):
        infer_value(_hole(type_=malformed), KernelRegistry())


def test_a_hole_used_at_another_type_is_refused() -> None:
    body = If(
        condition=_hole(type_=INT),
        then=Return(value=_int(1)),
        otherwise=Return(value=_int(2)),
    )
    with pytest.raises(KernelError):
        infer_computation(body, KernelRegistry(), CheckContext())


def test_the_observer_sees_each_hole_with_its_context() -> None:
    seen: list[tuple[str, tuple[str, ...]]] = []
    local = Local(name="y", type=BOOL)
    token = HOLE_OBSERVER.set(
        lambda hole, context: seen.append(
            (hole.name, tuple(item.name for item in context.locals))
        )
    )
    try:
        infer_value(_hole(), KernelRegistry(), CheckContext().extend(local))
    finally:
        HOLE_OBSERVER.reset(token)
    assert seen == [("x", ("y",))]


# -- the reference machine ------------------------------------------------------


def test_a_branch_not_taken_never_needs_its_hole() -> None:
    term = If(
        condition=_bool(True),
        then=Return(value=_int(1)),
        otherwise=Return(value=_hole()),
    )
    assert _as_int(Evaluator().evaluate(term)) == 1


def test_a_bound_hole_that_is_never_inspected_does_not_stop_the_run() -> None:
    bound = Local(name="unused", type=INT)
    term = Bind(first=Return(value=_hole()), binder=bound, then=Return(value=_int(2)))
    assert _as_int(Evaluator().evaluate(term)) == 2


def test_a_hole_in_a_result_is_an_indeterminate_partial_value() -> None:
    pair = TupleValue(items=(_int(1), _hole()), result_type=product_type(INT, INT))
    result = Evaluator().evaluate(Return(value=pair))
    assert isinstance(result, Indeterminate)
    assert result.suspension is None and result.needed is None
    assert isinstance(result.value, tuple)
    assert _as_int(result.value[0]) == 1
    assert isinstance(result.value[1], HoleClosure)
    assert result.holes() == ("x",)


def test_an_inspected_hole_suspends_and_a_fill_resumes_from_the_step() -> None:
    condition = Local(name="c", type=BOOL)
    term = Bind(
        first=Return(value=_hole("b", BOOL)),
        binder=condition,
        then=If(
            condition=Var(local=condition),
            then=Return(value=_int(2)),
            otherwise=Return(value=_int(3)),
        ),
    )
    evaluator = Evaluator()
    result = evaluator.evaluate(term)
    assert isinstance(result, Indeterminate)
    assert result.needed is not None and result.needed.hole.name == "b"
    assert result.suspension is not None
    assert _as_int(evaluator.resume(result, {"b": _bool(False)})) == 3


def test_a_fill_is_evaluated_under_the_bindings_the_hole_saw() -> None:
    seen = Local(name="seen", type=INT)
    term = Bind(first=Return(value=_int(41)), binder=seen, then=Return(value=_hole()))
    evaluator = Evaluator()
    result = evaluator.evaluate(term)
    assert isinstance(result, Indeterminate)
    assert _as_int(evaluator.resume(result, {"x": Var(local=seen)})) == 41


def test_a_suspension_belongs_to_its_evaluator() -> None:
    condition = Local(name="c", type=BOOL)
    term = Bind(
        first=Return(value=_hole("b", BOOL)),
        binder=condition,
        then=If(
            condition=Var(local=condition),
            then=Return(value=_int(2)),
            otherwise=Return(value=_int(3)),
        ),
    )
    result = Evaluator().evaluate(term)
    assert isinstance(result, Indeterminate)
    with pytest.raises(EvaluationError, match="resumes once"):
        Evaluator().resume(result, {"b": _bool(True)})


def test_evaluating_a_bare_hole_value_is_indeterminate() -> None:
    result = Evaluator().evaluate_value(_hole())
    assert isinstance(result, Indeterminate)
    assert result.holes() == ("x",)


# -- the wire form and content identity ------------------------------------------

HOLED = """\
define pick(b : Bool, x : Int) : Int !{} =
    if b then
        return x
    else
        return ?fallback
"""

RENAMED = HOLED.replace("?fallback", "?other")
FILLED = HOLED.replace("?fallback", "0")


def _module(source: str):
    return lower_qvr_to_qiec(parse(source), module_name="m", file_path="m.qvr")


def test_a_hole_never_crosses_the_wire() -> None:
    module = _module(HOLED)
    with pytest.raises(SerializationError, match=r"\?fallback : Int at m\.qvr:5:15"):
        dumps(module)
    with pytest.raises(SerializationError, match="typed hole"):
        to_data(_hole())
    encoded = json.loads(dumps(_module(FILLED)))
    forged = json.dumps(
        {
            **encoded,
            "root": {
                "$type": "terms.HoleValue",
                "fields": [
                    {"name": "name", "value": "x"},
                    {"name": "type", "value": None},
                    {"name": "origin", "value": None},
                    {"name": "tag", "value": "hole"},
                ],
            },
        }
    )
    with pytest.raises(SerializationError, match="cannot enter stable QIEC"):
        loads(forged)


def test_a_holed_declaration_has_a_content_hash_of_its_own() -> None:
    holed = module_hashes(_module(HOLED)).declaration("computation", "pick").hash
    renamed = module_hashes(_module(RENAMED)).declaration("computation", "pick").hash
    filled = module_hashes(_module(FILLED)).declaration("computation", "pick").hash
    assert holed == renamed
    assert holed != filled


def test_hole_sites_and_presence() -> None:
    module = _module(HOLED)
    assert has_holes(module)
    assert not has_holes(_module(FILLED))
    assert [hole.name for hole in holes_in(module)] == ["fallback"]
    assert [site.render() for site in hole_sites(module)] == [
        "?fallback : Int at m.qvr:5:15"
    ]


# -- differential: around a hole, as written, and compiled --------------------------

PROGRAM = """\
object Single : FinSet 1
object Scalar : Real 1

define choose(p : Real) : Real !{} =
    if p > 0.0 then
        return p * 2.0
    else
        return BRANCH

program predict(p : Real) : Single -> Scalar
    let a <- choose(p)
    return a
export predict
"""


@pytest.mark.parametrize("p", [2.0, 0.5, 3.25])
def test_running_around_an_unused_hole_agrees_with_the_written_module(p: float) -> None:
    holed = PROGRAM.replace("BRANCH", "?negative")
    written = PROGRAM.replace("BRANCH", "0.0")
    around = run_named(_module(holed), "choose", (p,))
    reference = run_named(_module(written), "choose", (p,))
    namespace: dict[str, object] = {}
    exec(transpile(parse(written), target="pyro"), namespace)
    compiled = namespace["model"]
    assert callable(compiled)
    assert not around.indeterminate
    assert _float(around.value) == _float(reference.value) == 2.0 * p
    assert _float(compiled(p)) == pytest.approx(2.0 * p, abs=0.0)
    with pytest.raises(UnsupportedConstruct):
        transpile(parse(holed), target="pyro")
