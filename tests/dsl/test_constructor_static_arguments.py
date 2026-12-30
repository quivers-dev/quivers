"""A constructor's static arguments, written in every position a value can stand."""

from __future__ import annotations

import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, run_named

FAMILY = """\
family Opt[A : Type] : Type
    constructor Nothing : Opt[A]
    constructor Just : A -> Opt[A]

"""

HEADS = {
    "own": (FAMILY, "Opt", "Nothing", "Just"),
    "family": (FAMILY, "Opt", "Opt.Nothing", "Opt.Just"),
    "module": ("import std.data as D\n\n", "D.Option", "D.None", "D.Some"),
    "opened": (
        "import std.data as D (Option, None, Some)\n\n",
        "Option",
        "None",
        "Some",
    ),
}
"""How the constructors are named: declarations, the type, and the two names."""

FORMS = {
    "brackets": ("{none}[Int]", True),
    "parentheses": ("{none}[Int]()", True),
    "annotation": ("({none} : {type}[Int])", True),
    "annotated brackets": ("({none}[Int] : {type}[Int])", True),
    "field": ("{some}[Int](7)", False),
    "annotated field": ("({some}(7) : {type}[Int])", False),
}
"""A value at stated arguments, and whether it is the empty option."""

POSITIONS = {
    "right of ==": "    return x == VALUE\n",
    "left of ==": "    return VALUE == x\n",
    "right of !=": "    return not (x != VALUE)\n",
    "left of !=": "    return not (VALUE != x)\n",
    "let": "    let y = VALUE\n    return x == y\n",
    "argument": "    let answer <- same(x, VALUE)\n    return answer\n",
    "return": "    let y <- written()\n    return x == y\n",
    "field": (
        "    let held = SOME(VALUE)\n"
        "    let given = SOME(x)\n"
        "    return given == held\n"
    ),
    "tuple": "    let (_, y) = (1, VALUE)\n    return x == y\n",
    "case": (
        "    case VALUE motive => Bool\n"
        "        NONE =>\n"
        "            return x == VALUE\n"
        "        SOME(n) =>\n"
        "            return x == SOME(n)\n"
    ),
}
"""Bodies that hold the value in one place and compare it with ``x``."""


def _module(head: str, form: str, position: str) -> QiecModule:
    """A module comparing each option with a value written in one position.

    Parameters
    ----------
    head : str
        A key of `HEADS`.
    form : str
        A key of `FORMS`.
    position : str
        A key of `POSITIONS`.

    Returns
    -------
    QiecModule
        The module, whose ``empty`` and ``full`` give the comparison with the
        empty option and with the option holding 7.
    """
    declarations, type_, none, some = HEADS[head]
    value = FORMS[form][0].format(none=none, some=some, type=type_)
    body = (
        POSITIONS[position]
        .replace("VALUE", value)
        .replace("NONE", none)
        .replace("SOME", some)
    )
    checked = lower_flat_to_qiec(
        interpret_source(
            f"""\
{declarations}define same(x : {type_}[Int], y : {type_}[Int]) : Bool !{{}} =
    return x == y

define written() : {type_}[Int] !{{}} =
    return {value}

define compared(x : {type_}[Int]) : Bool !{{}} =
{body}
export define empty() : Bool !{{}} =
    let answer <- compared({none})
    return answer

export define full() : Bool !{{}} =
    let answer <- compared({some}(7))
    return answer
"""
        )
    )
    assert isinstance(checked, QiecModule)
    return checked


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("head", HEADS)
def test_the_arguments_written_are_read(head: str, form: str, position: str) -> None:
    """The value written equals the option it spells and not the other."""
    module = _module(head, form, position)
    empty = FORMS[form][1]
    assert bool(run_named(module, "empty", ()).value) is empty
    assert bool(run_named(module, "full", ()).value) is not empty


@pytest.mark.parametrize(
    "argument", ["Int", "Opt[Int]", "Int * Bool", "Opt[Int * Bool]", "Opt[Opt[A]]", "A"]
)
def test_brackets_and_parentheses_state_one_type(argument: str) -> None:
    """The two spellings of an argument give the same module."""
    source = (
        FAMILY
        + f"""\
export define written[A : Type]() : Opt[{argument}] !{{}} =
    let value = Nothing[{argument}]EMPTY
    return value
"""
    )
    with_brackets, with_parentheses = (
        lower_flat_to_qiec(interpret_source(source.replace("EMPTY", empty)))
        for empty in ("", "()")
    )
    assert with_brackets == with_parentheses


def test_a_constructor_is_applied_to_each_item_at_its_arguments() -> None:
    """A constructor at written arguments stands where a function does."""
    source = (
        FAMILY
        + """\
export define wrapped(xs : Int[Fin 2]) : Int !{} =
    let options = map(xs, Just)
    return 0
"""
    )
    plain = lower_flat_to_qiec(interpret_source(source))
    written = lower_flat_to_qiec(
        interpret_source(source.replace("Just)", "Just[Int])"))
    )
    assert plain == written


def test_a_local_of_a_constructors_name_is_selected_from() -> None:
    """A local hides the constructor, so its brackets hold a position."""
    source = (
        FAMILY
        + """\
export define first(Nothing : Int[Fin 3]) : Int !{} =
    return Nothing[0]
"""
    )
    checked = lower_flat_to_qiec(interpret_source(source))
    assert isinstance(checked, QiecModule)


@pytest.mark.parametrize(
    ("value", "reason", "code"),
    [
        ("Nothing[Real]", r"types Opt\[Int\] and Opt\[Real\]", "qiec-primitive"),
        ("Nothing[2]", "index literal 2 fills the 'A' binder", "qiec-kind"),
        ("Nothing[Int, Int]", "expects 1 static arguments", "qiec-call-arity"),
        ("Nothing[1.5]", "neither a type nor a size", "qiec-index"),
        ("Nothing[Int * Int * Int]", "more than two types", "qiec-index"),
    ],
)
def test_arguments_that_do_not_fit_are_refused(
    value: str, reason: str, code: str
) -> None:
    source = (
        FAMILY
        + f"""\
export define compared(x : Opt[Int]) : Bool !{{}} =
    return x == {value}
"""
    )
    with pytest.raises(QiecDiagnosticError, match=reason) as error:
        lower_flat_to_qiec(interpret_source(source))
    assert error.value.code == code


def _returning(value: str, type_: str) -> str:
    """The source of a computation that returns a value of an option type."""
    return (
        FAMILY
        + f"""\
export define written() : Opt[{type_}] !{{}} =
    let value = {value}
    return value
"""
    )


def test_a_missing_argument_is_reported_with_the_forms_that_state_it() -> None:
    with pytest.raises(QiecDiagnosticError) as error:
        lower_flat_to_qiec(interpret_source(_returning("Nothing", "Int")))
    assert error.value.code == "qiec-index"
    assert str(error.value).endswith(
        "cannot infer static argument 'A' of constructor 'Nothing'; annotate the "
        "value as (e : T) or write Nothing[...]() with its static arguments between "
        "the brackets; the parentheses can be left out when each argument also "
        "reads as a value, as a type's name does"
    )


@pytest.mark.parametrize(
    ("value", "type_"),
    [
        ("Nothing[Int]", "Int"),
        ("Nothing[Int]()", "Int"),
        ("(Nothing : Opt[Int])", "Int"),
        ("Nothing[Real[Fin 3]]()", "Real[Fin 3]"),
        ("(Nothing : Opt[Real[Fin 3]])", "Real[Fin 3]"),
    ],
)
def test_each_form_the_report_names_is_accepted(value: str, type_: str) -> None:
    checked = lower_flat_to_qiec(interpret_source(_returning(value, type_)))
    assert isinstance(checked, QiecModule)


def test_an_argument_that_is_no_value_needs_the_parentheses() -> None:
    """``Real[Fin 3]`` is only a type, so the bracketed form does not parse."""
    with pytest.raises(ParseError, match="syntax error"):
        interpret_source(_returning("Nothing[Real[Fin 3]]", "Real[Fin 3]"))
