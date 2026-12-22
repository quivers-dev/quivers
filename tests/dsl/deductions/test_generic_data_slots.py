"""Generic code over a deduction signature whose items hold data.

``module K : Deduction extends Core`` is checked at a skolem of ``Core``'s
items, and a slot of an item constructor that holds a family, ``constructor
hyp : Formula -> Item``, holds that family in the skolem as in every
extension. Generic code reads and builds such items over two extensions,
in the signature's module and through an import, and the checker refuses
generic code that puts an item or an arithmetic sum where the family is.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module, run_test

CORE = """import std.semiring

object Domain : FinSet 1

family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Times : Mode * Formula * Formula -> Formula

deduction signature Core
    atoms need, done
    constructor hyp : Formula -> Item
    constructor node : Mode * Item * Item -> Item
    rule axiom : need(hyp(A), A) |- done(hyp(A), A)
    rule split : need(node(M, X, Y), Times(M, A, B)), done(X, A), done(Y, B) |- done(node(M, X, Y), Times(M, A, B))

deduction signature Extra
    extends Core
    rule left : need(node(M, X, Y), Times(M, A, B)) |- need(X, A)
    rule right : need(node(M, X, Y), Times(M, A, B)) |- need(Y, B)

deduction One[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction Two[W = std.semiring.Boolean] : Domain -> Domain
    extends Extra

"""

GENERIC = """define formula_of(module K : Deduction extends Core, item : K.Item) : Formula !{} =
    case item
        K.hyp(f) =>
            return f
        K.node(m, x, y) =>
            return Atom("node")
        _ =>
            return Atom("other")

define mode_of(module K : Deduction extends Core, item : K.Item) : Mode !{} =
    case item
        K.node(m, x, y) =>
            return m
        _ =>
            return Named("none")

define rebuilt(module K : Deduction extends Core, f : Formula) : K.Item !{} =
    return K.node(Named("j"), K.hyp(f), K.hyp(Atom("b")))

"""

TEST = """test "generic code over data slots" =
    let a = Atom("a")
    expect formula_of(One, One.hyp(a)) == a
    expect formula_of(Two, Two.hyp(a)) == a
    expect mode_of(Two, Two.node(Plain, Two.hyp(a), Two.hyp(a))) == Plain
    expect mode_of(One, rebuilt(One, a)) == Named("j")
    expect formula_of(Two, Two.node(Plain, Two.hyp(a), Two.hyp(a))) == Atom("node")
"""


def _outcomes(root: str, modules: dict[str, str]) -> dict[str, str]:
    """Each test's outcome in a root module importing others, by title.

    Parameters
    ----------
    root : str
        The root module.
    modules : dict[str, str]
        The modules it may import, by dotted path.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(root, loader=MappingLoader(modules))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


def test_generic_code_reads_and_builds_items_holding_data():
    """Mutation caught: a data slot of the skolem typed as an item, or the
    signature composed without the families its slots hold."""
    assert _outcomes(CORE + GENERIC + TEST, {}) == {
        "generic code over data slots": "passed"
    }


def test_generic_code_over_an_imported_signature_holding_data():
    library = "\n".join(
        f"export {line}"
        if line.startswith(("family ", "deduction ", "define "))
        else line
        for line in (CORE + GENERIC).splitlines()
    )
    root = (
        "import pkg.calc as L\n\n"
        "define formula_again(module K : Deduction extends L.Core, item : K.Item) "
        ": L.Formula !{} =\n"
        "    L.formula_of(K, item)\n\n"
        'test "imported" =\n'
        '    let a = L.Atom("a")\n'
        "    expect formula_again(L.Two, L.Two.hyp(a)) == a\n"
        '    expect L.mode_of(L.One, L.rebuilt(L.One, a)) == L.Named("j")\n'
    )
    assert _outcomes(root, {"pkg.calc": library}) == {"imported": "passed"}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "    return K.hyp(item)\n",
            "field 1 of 'One.hyp' has type One.Item, expected Formula",
        ),
        (
            "    case item\n        K.hyp(f) =>\n            return K.hyp(f + 1)\n"
            "        _ =>\n            return item\n",
            "operands of `+` have types Formula and Int; both sides must agree",
        ),
    ],
    ids=["item-for-data", "number-for-data"],
)
def test_generic_code_misusing_a_data_slot_is_refused(body: str, message: str):
    source = (
        CORE
        + "define bad(module K : Deduction extends Core, item : K.Item) : K.Item !{} =\n"
        + body
        + '\ntest "x" =\n    expect bad(One, One.hyp(Atom("a"))) == One.hyp(Atom("a"))\n'
    )
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        _outcomes(source, {})
    assert message in str(raised.value)


def test_a_concrete_extension_still_loads():
    assert loads(CORE) is not None
