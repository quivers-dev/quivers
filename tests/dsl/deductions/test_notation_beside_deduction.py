"""A notation and a deduction over the same syntax, in one module or two.

A notation generates its parser and printer over the syntax's families, and
a deduction generates its own members; neither reads the other's, so a
notation declared beside a deduction, or in the module the deduction's
module imports, leaves the deduction's search and the notation's
quotations as they are alone.
"""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

SYNTAX = """syntax FO
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        Implies : Formula, Formula -> Formula

{export}notation FONotation for FO
    imp : A " → " B [assoc=right] => Implies(A, B)
"""

DEDUCTION = """
object Domain : FinSet 1

deduction ND[W = std.semiring.Boolean] : Domain -> Domain
    constructor holds : {p}FO.Formula -> Item
    rule mp : holds({p}Implies(A, B)), holds(A) |- holds(B)

define proves(a : {p}FO.Formula, b : {p}FO.Formula, goal : {p}FO.Formula) : Bool !{{}} =
    let facts = ND.weighted_cons(ND.holds({p}Implies(a, b)), true, ND.weighted_cons(ND.holds(a), true, ND.weighted_nil))
    let r <- ND.Certificate.search(facts, ND.holds(goal), 100, 10000, ND.SearchOrder.Earliest)
    case r
        ND.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "modus ponens" =
    expect proves({p}Pred("p", {p}Con("c")), {p}Pred("q", {p}Con("c")), {p}Pred("q", {p}Con("c")))
    expect not proves({p}Pred("p", {p}Con("c")), {p}Pred("q", {p}Con("c")), {p}Pred("r", {p}Con("c")))
"""


def _outcomes(modules: dict[str, str]) -> dict[str, str]:
    """Run the root module's tests against its imports."""
    loader = MappingLoader({name: text for name, text in modules.items() if name})
    flat = interpret_source(modules[""], loader=loader)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("opened", [False, True], ids=["unopened", "opened"])
def test_a_notation_and_a_deduction_share_a_module(opened: bool):
    """The notation declared in the deduction's module, opened or not."""
    root = (
        "import std.semiring\n\n"
        + SYNTAX.format(export="")
        + ("open notation FONotation\n" if opened else "")
        + DEDUCTION.format(p="")
    )
    assert _outcomes({"": root}) == {"modus ponens": "passed"}


def test_a_notation_in_the_origin_beside_a_deduction_in_the_importer():
    """The syntax and its notation in one module, the deduction in its
    importer, which opens the notation."""
    library = SYNTAX.format(export="export ").replace("syntax FO", "export syntax FO")
    root = (
        "import std.semiring\nimport pkg.syn as S\nopen notation S.FONotation\n"
        + DEDUCTION.format(p="S.")
    )
    assert _outcomes({"pkg.syn": library, "": root}) == {"modus ponens": "passed"}
