"""A core's items instantiated at each sort its open slots take.

``CCGCore``'s rules leave ``span``'s positions open: a lexicalized
extension makes them Int, one taking its axioms as input makes them items.
Both extend the core in one module, so the core's item family is
instantiated twice, ``CCGCore.at_int.Item`` and ``CCGCore.at_item.Item``,
each with the core's derived fold; each extension includes its own
instantiation, and each naturality law holds, and fails for an unnatural
override in that extension.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import QiecFamilyDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.testing.runner import check_module, run_test

SOURCE = """\
object Word : FinSet 4

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category * Category -> Category
    constructor Label : String * Category -> Category

meta define atom(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Atom", SeqCons(ValueString(label), SeqNil)))

meta define core_quote : Morph !{} =
    let s <- atom("CCGCore.S", "S")
    let np <- atom("CCGCore.NP", "NP")
    let n <- atom("CCGCore.N", "N")
    let fwd = MorphClause("CCGCore.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("CCGCore.span", ValueCall("Label", SeqCons(ValueString("span"), SeqCons(ValueVar("arg2"), SeqNil))))
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(span, SeqNil))))))

meta define words_quote : Morph !{} =
    let the <- atom("Words.the", "the")
    let dog <- atom("Words.dog", "dog")
    return Morph(SeqCons(the, SeqCons(dog, SeqNil)))

meta define axiom_quote : Morph !{} =
    return Morph(SeqNil)

deduction signature CCGCore deriving (Quote[Category via core_quote])
    atoms S, NP, N, Fwd, span
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)

lexicon Words for CCGCore
    atoms the, dog
    "the" : Fwd(NP, N) = the
    "dog" : N = dog

deduction Lexical : Word -> Word [start=S, depth=3] deriving (Quote[Category via words_quote])
    extends CCGCore
    lexicon Words

deduction Axiomatic : Word -> Word [start=S, depth=3, tolerance=0.001] deriving (Quote[Category via axiom_quote])
    extends CCGCore
"""

INT_LAW = (
    "quote of CCGCore.at_int.Item is natural along its inclusion into Lexical.Item"
)
ITEM_LAW = (
    "quote of CCGCore.at_item.Item is natural along its inclusion into Axiomatic.Item"
)


def _laws(source: str) -> dict[str, str]:
    """Each generated law's outcome, by title."""
    expansion = expand_meta(parse(source), module_name="law", file_path="law.qvr")
    laws = [test for test in expansion.module.tests if test.kind == "property"]
    checked = check_module(expansion.module, "law.qvr")
    return {law.name: run_test(checked, law).status for law in laws}


def test_each_sort_assignment_has_its_own_instantiation() -> None:
    module = compose_deductions(parse(SOURCE))
    families = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
    }
    assert {"CCGCore.at_int.Item", "CCGCore.at_item.Item"} <= set(families)
    positions = {
        name: [
            argument.name
            for constructor in family.constructors
            if constructor.name.endswith(".span")
            for argument in constructor.arguments
            if hasattr(argument, "name")
        ]
        for name, family in families.items()
        if name.startswith("CCGCore.")
    }
    assert positions["CCGCore.at_int.Item"] == ["Int", "Int", "CCGCore.at_int.Item"]
    assert positions["CCGCore.at_item.Item"] == [
        "CCGCore.at_item.Item",
        "CCGCore.at_item.Item",
        "CCGCore.at_item.Item",
    ]


def test_extensions_with_one_assignment_share_one_instantiation() -> None:
    twin = SOURCE + (
        "\ndeduction Twin : Word -> Word [start=S, depth=3]"
        " deriving (Quote[Category via words_quote])\n"
        "    extends CCGCore\n    lexicon Words\n"
    )
    module = compose_deductions(parse(twin))
    names = [
        statement.name
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
        and statement.name.startswith("CCGCore.")
    ]
    assert sorted(names) == ["CCGCore.at_int.Item", "CCGCore.at_item.Item"]


def test_both_laws_hold() -> None:
    assert _laws(SOURCE) == {INT_LAW: "passed", ITEM_LAW: "passed"}


@pytest.mark.parametrize(
    ("edit", "failing"),
    [
        (
            (
                "    return Morph(SeqCons(the, SeqCons(dog, SeqNil)))",
                '    let np <- atom("Lexical.NP", "N")\n'
                "    return Morph(SeqCons(np, SeqCons(the, SeqCons(dog, SeqNil))))",
            ),
            INT_LAW,
        ),
        (
            (
                "meta define axiom_quote : Morph !{} =\n    return Morph(SeqNil)",
                "meta define axiom_quote : Morph !{} =\n"
                '    let np <- atom("Axiomatic.NP", "N")\n'
                "    return Morph(SeqCons(np, SeqNil))",
            ),
            ITEM_LAW,
        ),
    ],
)
def test_an_unnatural_override_fails_its_own_law(
    edit: tuple[str, str], failing: str
) -> None:
    old, new = edit
    assert old in SOURCE
    outcomes = _laws(SOURCE.replace(old, new))
    assert outcomes[failing] == "failed"
    other = ITEM_LAW if failing == INT_LAW else INT_LAW
    assert outcomes[other] == "passed"
