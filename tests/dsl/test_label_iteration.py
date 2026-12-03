"""Operations over the labels of a closed row, and computations generic in them.

A generic ``eq`` and ``map`` written once with ``fold_fields``,
``map_fields``, ``case_alternatives``, and ``if_alternative`` must agree
with hand-written versions at records and variants of several shapes; an
iteration over a row that ends in a row variable is refused where the row
is not known.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import run_named
from quivers.qiec.elimination import eliminate, is_first_order
from quivers.qiec.module import QiecModule, validate_module

GENERIC = """
define eq[r : Row](x : {| r}, y : {| r}) : Bool !{} =
    return fold_fields(x, true, acc -> l -> v -> acc && v == get_field(y, l))

define doubled[r : Row](x : {| r}) : {| r} !{} =
    return map_fields(x, l -> v -> v + v)

define same[r : Row](v : <| r>, w : <| r>) : Bool !{} =
    return case_alternatives(v, l -> p -> if_alternative(w, l, q -> p == q, false))

define count_fields[r : Row](x : {| r}) : Int !{} =
    return fold_fields(x, 0, acc -> l -> v -> acc + 1)
"""


def _module(source: str) -> QiecModule:
    """The checked module of a source."""
    compiler = Compiler(parse(source), module_name="labels", file_path="labels.qvr")
    module = compiler.qiec_module
    assert module is not None
    return module


def _value(module: QiecModule, entry: str) -> HeldValue:
    """The value an entry returns on the reference machine."""
    return run_named(module, entry).value


def _bool(value: HeldValue) -> bool:
    """A returned Boolean."""
    assert isinstance(value, torch.Tensor | bool)
    return bool(value)


def _real(value: HeldValue) -> float:
    """A returned scalar."""
    assert isinstance(value, torch.Tensor | int | float)
    return float(value)


def _refused(source: str) -> QiecDiagnosticError:
    """The diagnostic a source is refused with."""
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    return raised.value


_SHAPES = {
    "one_real": ("{p : Real}", ("p",), (1.5,), (2.5,)),
    "two_mixed": ("{p : Real, q : Int}", ("p", "q"), (1.0, 2), (1.0, 3)),
    "three_ints": (
        "{x : Int, y : Int, z : Int}",
        ("x", "y", "z"),
        (1, 2, 3),
        (1, 0, 3),
    ),
    "bools": (
        "{flag : Bool, mark : Bool}",
        ("flag", "mark"),
        (True, False),
        (True, True),
    ),
}


def _literal(value: float | int | bool) -> str:
    """A QVR literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value)


def _record(labels: tuple[str, ...], values: tuple[float | int | bool, ...]) -> str:
    """A record expression."""
    return "{" + ", ".join(f"{l} = {_literal(v)}" for l, v in zip(labels, values)) + "}"


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_a_generic_eq_agrees_with_a_hand_written_one(shape: str) -> None:
    type_, labels, first, second = _SHAPES[shape]
    by_hand = " && ".join(f"x.{label} == y.{label}" for label in labels)
    source = (
        GENERIC
        + f"""
define eq_by_hand(x : {type_}, y : {type_}) : Bool !{{}} =
    return {by_hand}
"""
    )
    pairs = list(itertools.product((first, second), repeat=2))
    for index, (left, right) in enumerate(pairs):
        source += f"""
define generic_{index}() : Bool !{{}} =
    let e <- eq({_record(labels, left)}, {_record(labels, right)})
    return e

define by_hand_{index}() : Bool !{{}} =
    let e <- eq_by_hand({_record(labels, left)}, {_record(labels, right)})
    return e
"""
    module = _module(source)
    for index, (left, right) in enumerate(pairs):
        generic = _bool(_value(module, f"generic_{index}"))
        assert generic == _bool(_value(module, f"by_hand_{index}"))
        assert generic == (left == right)


def test_one_instance_is_elaborated_per_row() -> None:
    module = _module(
        GENERIC
        + """
define main() : Bool !{} =
    let a <- eq({p = 1.0}, {p = 1.0})
    let b <- eq({p = 2.0}, {p = 1.0})
    let c <- eq({q = 1}, {q = 1})
    return a && not b && c
"""
    )
    assert _bool(_value(module, "main"))
    names = sorted(computation.name for computation in module.computations)
    assert names == ["eq__fields_1", "eq__fields_2", "main"]
    for computation in module.computations:
        assert computation.telescope == ()


def test_a_generic_map_agrees_with_a_hand_written_one() -> None:
    module = _module(
        GENERIC
        + """
define doubled_by_hand(x : {p : Real, q : Real}) : {p : Real, q : Real} !{} =
    return {p = x.p + x.p, q = x.q + x.q}

define generic() : Real * Real * Real !{} =
    let a <- doubled({p = 1.5, q = -2.0})
    let b <- doubled({w = 4.0})
    return (a.p, a.q, b.w)

define by_hand() : Real * Real !{} =
    let a <- doubled_by_hand({p = 1.5, q = -2.0})
    return (a.p, a.q)
"""
    )
    generic = _value(module, "generic")
    by_hand = _value(module, "by_hand")
    assert isinstance(generic, tuple) and isinstance(by_hand, tuple)
    assert [_real(item) for item in generic[:2]] == [_real(item) for item in by_hand]
    assert _real(generic[2]) == 8.0


def test_a_fold_reads_each_field_once_in_label_order() -> None:
    module = _module(
        GENERIC
        + """
define main() : Int !{} =
    let n <- count_fields({p = 1.0, q = true, s = 3})
    let m <- count_fields({only = unit})
    return n * 10 + m
"""
    )
    assert _real(_value(module, "main")) == 31.0


_VARIANT = "<event, slider : Real, scale : Int>"
_INJECTIONS = (
    "<event>",
    "<slider = 0.5>",
    "<slider = 0.25>",
    "<scale = 2>",
    "<scale = 3>",
)


def test_a_generic_variant_eq_agrees_with_a_hand_written_one() -> None:
    source = (
        GENERIC
        + f"""
define same_by_hand(v : {_VARIANT}, w : {_VARIANT}) : Bool !{{}} =
    case v
        event =>
            case w
                event =>
                    return true
                slider(b) =>
                    return false
                scale(b) =>
                    return false
        slider(a) =>
            case w
                event =>
                    return false
                slider(b) =>
                    return a == b
                scale(b) =>
                    return false
        scale(a) =>
            case w
                event =>
                    return false
                slider(b) =>
                    return false
                scale(b) =>
                    return a == b

define generic_at(v : {_VARIANT}, w : {_VARIANT}) : Bool !{{}} =
    let e <- same(v, w)
    return e
"""
    )
    pairs = list(itertools.product(_INJECTIONS, repeat=2))
    for index, (left, right) in enumerate(pairs):
        source += f"""
define generic_{index}() : Bool !{{}} =
    let e <- generic_at({left}, {right})
    return e

define by_hand_{index}() : Bool !{{}} =
    let e <- same_by_hand({left}, {right})
    return e
"""
    module = _module(source)
    for index, (left, right) in enumerate(pairs):
        generic = _bool(_value(module, f"generic_{index}"))
        assert generic == _bool(_value(module, f"by_hand_{index}"))
        assert generic == (left == right)


def test_a_variant_injection_widens_to_the_row_another_argument_fixes() -> None:
    module = _module(
        GENERIC
        + f"""
define main(v : {_VARIANT}) : Bool !{{}} =
    let e <- same(v, <slider = 0.5>)
    return e
"""
    )
    assert [c.name for c in module.computations if c.name.startswith("same")] == [
        "same__fields_1"
    ]


def test_iteration_over_an_open_row_is_refused_where_the_row_is_open() -> None:
    error = _refused(
        GENERIC
        + """
define partial[s : Row](x : {a : Real | s}) : Bool !{} =
    let e <- eq(x, x)
    return e
"""
    )
    assert error.code == "qiec-row-open"
    assert (error.line, error.column) == (15, 13)
    assert "needs a closed row" in str(error)
    assert "row variable 's'" in str(error)
    assert "{a : Real | s}" in str(error)


def test_iteration_over_a_field_type_known_only_later_is_refused() -> None:
    error = _refused(
        GENERIC
        + """
define holder[A : Type](a : A) : Bool !{} =
    let e <- eq({value = a}, {value = a})
    return e
"""
    )
    assert error.code == "qiec-row-open"
    assert "static variable 'A'" in str(error)


def test_a_label_the_row_lacks_is_refused() -> None:
    error = _refused(
        """
define main() : Real !{} =
    return get_field({p = 1.0}, "q")
"""
    )
    assert error.code == "qiec-row"
    assert "has no label 'q'" in str(error)


def test_iteration_needs_a_record() -> None:
    error = _refused(
        """
define main() : Int !{} =
    return fold_fields(3, 0, acc -> l -> v -> acc)
"""
    )
    assert "iterates over the fields of a record" in str(error)


def test_a_computation_of_the_same_name_shadows_the_operation() -> None:
    module = _module(
        """
define get_field(x : Real, y : Real) : Real !{} =
    return x - y

define main() : Real !{} =
    let d <- get_field(3.0, 1.0)
    return d
"""
    )
    assert _real(_value(module, "main")) == 2.0


def test_generic_instances_are_first_order_after_elimination() -> None:
    module = _module(
        GENERIC
        + f"""
define main(v : {_VARIANT}) : Bool !{{}} =
    let a <- eq({{p = 1.0, q = 2}}, {{p = 1.0, q = 2}})
    let d <- doubled({{w = 4.0}})
    let b <- same(v, <slider = 0.5>)
    return a && b && d.w == 8.0
"""
    )
    translated = eliminate(module).module
    assert is_first_order(translated)
    validate_module(translated)
    assert not any(f.name.startswith("__Closure") for f in translated.families)
