"""A name in scope as a constructor is that constructor wherever a pattern is read.

A name of a pattern is read as a variable its rule or operation declares, a
symbol of the deduction, a constructor the writing module declares or opens,
and only then as a pattern variable. The slot it fills has no part in it:
one that holds no value of the constructor's type refuses the name where it
is written, and never reads it as a variable. A label written through a type
or an import, as ``Cat.N`` is, names a constructor or is refused.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import _emit_object_expr
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

SOURCE = """\
import std.semiring

object Token : FinSet 2

family Cat : Type
    constructor N : Cat
    constructor Over : Cat, Cat -> Cat
family Mode : Type
    constructor Plain : Mode

deduction G[W = std.semiring.Boolean] : Token -> Token
    atoms a
    constructor has : Int, Cat -> Item
    constructor mode : Mode -> Item
    rule step : has(I, X), mode(M) |- has(I, Over(X, N))
"""


def _rule(source: str) -> str:
    """The one rule of the one deduction of a source, as text."""
    (deduction,) = [
        statement
        for statement in compose_deductions(parse(source)).statements
        if isinstance(statement, DeductionDecl)
    ]
    (rule,) = deduction.rules
    return ", ".join(map(_emit_object_expr, (*rule.premises, rule.conclusion)))


@pytest.mark.parametrize("written", ["has(I, X)", "Over(X, N)"])
@pytest.mark.parametrize(
    "label, message",
    [
        ("Cat.Z", "'Cat.Z' is written where a Cat is expected, and Cat has no"),
        (
            "Mode.Plain",
            "'Mode.Plain' is a constructor of Mode, written where a value of Cat",
        ),
        ("Cat.Over", "'Cat.Over' takes 2 arguments and is written with none"),
        ("Plain", "'Plain' is a constructor of Mode, written where a value of Cat"),
        ("Over", "'Over' takes 2 arguments and is written with none"),
    ],
)
def test_a_label_of_no_constructor_of_the_slot_is_refused(
    written: str, label: str, message: str
) -> None:
    pattern = written.replace("X)", f"{label})").replace("X,", f"{label},")
    source = SOURCE.replace(written, pattern)
    assert source != SOURCE
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(source))
    assert message in str(refusal.value)
    assert refusal.value.line == 15
    assert (
        SOURCE.splitlines()[14].index(written) + written.index("X") == refusal.value.col
    )


@pytest.mark.parametrize(
    "label, message",
    [
        ("Cat.N", "'Cat.N' is a constructor of Cat, written where"),
        ("N", "'N' is a constructor of Cat, written where a symbol of the deduct"),
        ("Cat.Z", "'Cat.Z' is no symbol of the deduction and no constructor"),
    ],
)
def test_a_label_in_a_slot_of_items_is_refused(label: str, message: str) -> None:
    source = SOURCE.replace(
        "    constructor mode",
        "    constructor pair : Item, Item -> Item\n    constructor mode",
    ).replace("|- has(I, Over(X, N))", f"|- pair({label}, a)")
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(source))
    assert message in str(refusal.value)


def test_a_label_through_its_type_names_the_constructor() -> None:
    assert _rule(SOURCE.replace("X, N", "Cat.N, N")) == _rule(
        SOURCE.replace("X, N", "N, N")
    )


def test_a_bare_name_of_no_symbol_is_a_variable() -> None:
    assert "has(I, Zed)" in _rule(SOURCE.replace("X", "Zed"))


def _refusal(source: str, files: dict[str, str] | None = None) -> str:
    """The message a source's composition is refused with."""
    module = interpret_source(source, loader=MappingLoader(files or {})).module
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(module)
    assert refusal.value.line
    return str(refusal.value)


@pytest.mark.parametrize("kind", ["Int", "Nat", "String"])
def test_a_slot_of_numbers_or_strings_does_not_make_a_constructor_a_variable(
    kind: str,
) -> None:
    source = SOURCE.replace("has : Int", f"has : {kind}").replace("(I, ", "(Plain, ")
    message = _refusal(source)
    assert "'Plain' is a constructor of Mode, written where" in message
    assert "rename the variable if one is meant" in message


def test_a_constructor_of_no_type_the_items_hold_is_no_variable() -> None:
    source = SOURCE.replace(
        "deduction G", "family Other : Type\n    constructor O : Other\n\ndeduction G"
    ).replace("X", "O")
    assert "'O' is a constructor of Other, written where a value of Cat" in _refusal(
        source
    )


def test_a_position_past_a_constructor_is_refused() -> None:
    source = SOURCE.replace("has : Int", "has : Nat").replace(
        "|- has(I,", "|- has(N + 1,"
    )
    assert "`N + 1` reads 'N' as a variable" in _refusal(source)


def test_a_constructor_two_types_share_is_the_one_its_slot_holds() -> None:
    shared = SOURCE.replace("constructor Plain", "constructor N")
    rule = _rule(shared.replace("mode(M)", "mode(N)"))
    assert rule == "has(I, X), mode(Mode::N), has(I, Cat::Over(X, Cat::N))"
    assert "'N' is a constructor of Cat and of Mode, written where" in _refusal(
        shared.replace("(I, ", "(N, ")
    )


def test_a_symbol_of_the_deduction_comes_before_a_constructor() -> None:
    source = (
        SOURCE.replace("atoms a", "atoms a, Plain")
        .replace("    constructor mode : Mode -> Item\n", "")
        .replace("mode(M)", "a(Plain)")
    )
    assert _rule(source) == "has(I, X), a(Plain), has(I, Cat::Over(X, Cat::N))"


DATA = """\
export family Cat : Type
    constructor N : Cat
    constructor Over : Cat, Cat -> Cat
export family Mode : Type
    constructor Plain : Mode
"""

LIBRARY = """
import cats as C

export deduction signature Core
    constructor has : Int, C.Cat -> Item
    rule step : has(Plain, N) |- has(Plain, C.Over(N, N))
"""

MAIN = """
import std.semiring
import core as K
import cats as C
{opens}
object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token
    extends K.Core
    rule more : has(I, {name}) |- has(I, C.N)
"""


def test_an_opened_constructor_is_no_variable() -> None:
    files = {"cats": DATA, "core": LIBRARY}
    opened = MAIN.format(opens="open C (Plain)", name="Plain")
    assert (
        "is a constructor of cats:Mode, written where a value of cats:Cat"
        in _refusal(opened, files)
    )
    closed = MAIN.format(opens="", name="Plain")
    module = interpret_source(closed, loader=MappingLoader(files)).module
    assert compose_deductions(module).statements


def test_a_librarys_variables_are_read_in_the_library() -> None:
    source = MAIN.format(opens="open C (N, Plain)", name="N")
    module = interpret_source(
        source, loader=MappingLoader({"cats": DATA, "core": LIBRARY})
    ).module
    (deduction,) = [
        statement
        for statement in compose_deductions(module).statements
        if isinstance(statement, DeductionDecl)
    ]
    step = next(rule for rule in deduction.rules if rule.name == "step")
    assert _emit_object_expr(step.premises[0]) == "has(Plain, N)"


SYNTAX = """\
import std.semiring

syntax Logic
    sorts
        Term : object
        Formula : object
    constructors
        c : Term
        P : Term -> Formula
        All : (x : Term).Formula -> Formula

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token
    constructor hyp : Logic.Formula -> Item
    rule step : {premise} |- hyp(P(c))
"""


def test_a_name_a_scope_binds_comes_before_a_constructor() -> None:
    assert _rule(SYNTAX.format(premise="hyp(All(c. P(c)))"))
    assert "'c' is a constructor of Logic.Term, written where" in _refusal(
        SYNTAX.format(premise="hyp(c)")
    )


def test_a_constructor_is_not_instantiated_as_a_variable() -> None:
    assert "reads 'P' as a variable, and it is a constructor of" in _refusal(
        SYNTAX.format(premise="hyp(All(x. P[x]))")
    )


def test_a_condition_reads_a_constructor_as_the_rule_does() -> None:
    source = SOURCE.replace(
        "|- has(I, Over(X, N))", "|- has(I, Over(X, N)) when Plain < 3"
    )
    module = interpret_source(source, loader=MappingLoader({})).module
    with pytest.raises(QiecDiagnosticError) as refusal:
        Compiler(module).compile()
    assert "operands of `<` have types Mode and Int" in str(refusal.value)


def _scoped(telescope: str) -> str:
    """A rule over formulas whose variable is spelled like a term's constructor."""
    return SYNTAX.replace("hyp : Logic", "hyp : Nat, Logic").replace(
        "    rule step : {premise} |- hyp(P(c))",
        f"    rule step{telescope} : hyp(N, c), hyp(N, All(x. M[x])) |- hyp(N, c)",
    )


def test_a_variable_a_rule_declares_comes_before_a_constructor() -> None:
    assert _rule(_scoped("[c : Logic.Formula[N]]")).endswith("hyp(N, c)")
    assert "'c' is a constructor of Logic.Term, written where" in _refusal(_scoped(""))


def test_a_symbol_with_features_is_the_deductions_own() -> None:
    source = (
        SOURCE.replace("atoms a", "atoms a, N")
        .replace("constructor mode : Mode -> Item", "constructor at : Item -> Item")
        .replace("mode(M)", "at(N[dcl])")
        .replace("Over(X, N)", "Over(X, X)")
    )
    assert _rule(source) == "has(I, X), at(N[dcl]), has(I, Cat::Over(X, X))"


def test_a_constructor_of_two_types_in_a_slot_of_no_kind_is_refused() -> None:
    source = SOURCE.replace("constructor Plain", "constructor N").replace(
        "mode(M)", "a(N)"
    )
    assert "'N' is a constructor of Cat, Mode, and the slot it fills does not" in (
        _refusal(source)
    )


def test_a_librarys_own_constructor_is_read_in_the_library() -> None:
    library = LIBRARY.replace(
        "export deduction",
        "export family Local : Type\n    constructor Plain : Local\n\nexport deduction",
    )
    assert "'Plain' is a constructor of core:Local, written where an integer" in (
        _refusal(MAIN.format(opens="", name="X"), {"cats": DATA, "core": library})
    )


def test_a_parameter_of_a_schema_comes_before_a_constructor() -> None:
    source = SOURCE.replace("has : Int", "has : Nat").replace(
        "    rule step : has(I, X), mode(M) |- has(I, Over(X, N))\n",
        "    rule step[N : Nat] : has(N, X), mode(M) |- has(I, Over(X, X))\n"
        "    rules step[N <= 0]\n",
    )
    assert _rule(source) == "has(0, X), mode(M), has(I, Cat::Over(X, X))"
