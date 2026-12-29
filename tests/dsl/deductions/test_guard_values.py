"""Rule guards over every value a deduction's items hold.

A rule guard decides a side condition on the ground values its rule
matched. Every value a deduction holds has decidable equality (a `Real`
field is refused where the item is declared), so a guard may read and
compare any of them: positions, strings, items whose constructors hold
strings or declared data, and values of the declared data types. These
tests check each kind of value on certificate search, a guard a signature
declares and a deduction inherits, the type at which an inline guard
reads each variable, and the refusals of a value whose equality a guard
cannot decide.
"""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

family Label : Type deriving (Eq)
    constructor Named : String -> Label
"""

QUERY = """
define proved(a : {argument}, b : {argument}) : Bool !{{}} =
    let fs = Names.weighted_cons(Names.word(0, 1, Names.Cat({wrap}(a))), true, Names.weighted_cons(Names.word(1, 2, Names.Cat({wrap}(b))), true, Names.weighted_nil))
    let found <- Names.Certificate.search(fs, Names.differ(0, 2), 10000, 1000000, Names.SearchOrder.Earliest)
    case found
        Names.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the guard admits distinct values" =
    expect proved(a={first}, b={second})

test "the guard refuses equal values" =
    expect not proved(a={first}, b={first})
"""


def _deduction(slot: str, apart: str) -> str:
    """A deduction whose rule ``apart`` compares two categories.

    Parameters
    ----------
    slot : str
        The field type of the constructor ``nm``.
    apart : str
        The premises of the rule ``apart``.

    Returns
    -------
    str
        The deduction's source.
    """
    return f"""
deduction Names[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, Cat, span, differ
    constructor nm : {slot} -> Item
    constructor word : Int, Int, Item -> Item
    rule entry : word(I, J, F) |- span(I, J, F)
    rule apart : {apart} |- differ(I, J) when A != B
"""


ITEMS = "span(I, K, Cat(A)), span(K, J, Cat(B))"
STRINGS = "span(I, K, Cat(nm(A))), span(K, J, Cat(nm(B)))"
LABELS = "span(I, K, Cat(nm(A))), span(K, J, Cat(nm(B)))"

CASES = {
    "items holding strings": (
        _deduction("String", ITEMS),
        QUERY.format(argument="String", wrap="Names.nm", first='"d"', second='"wh"'),
    ),
    "strings": (
        _deduction("String", STRINGS),
        QUERY.format(argument="String", wrap="Names.nm", first='"d"', second='"wh"'),
    ),
    "items holding declared data": (
        _deduction("Label", ITEMS),
        QUERY.format(
            argument="Label", wrap="Names.nm", first='Named("d")', second='Named("wh")'
        ),
    ),
    "values of a declared data type": (
        _deduction("Label", LABELS),
        QUERY.format(
            argument="Label", wrap="Names.nm", first='Named("d")', second='Named("wh")'
        ),
    ),
    "items holding positions": (
        _deduction("Int", ITEMS),
        QUERY.format(argument="Int", wrap="Names.nm", first="1", second="2"),
    ),
}

INHERITED = """
deduction signature Distinct
    atoms Cat, span, differ
    rule apart : span(I, K, Cat(A)), span(K, J, Cat(B)) |- differ(I, J) when A != B

deduction Names[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    extends Distinct
    atoms ok
    constructor nm : String -> Item
    constructor word : Int, Int, Item -> Item
    rule entry : word(I, J, F) |- span(I, J, F)
"""


def _outcomes(source: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict of str to str
        The status of each test.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(("deduction", "query"), CASES.values(), ids=list(CASES))
def test_a_guard_compares_each_kind_of_value(deduction: str, query: str):
    outcomes = _outcomes(HEADER + deduction + query)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2


def test_a_guard_a_signature_declares_reads_the_extension_s_strings():
    query = QUERY.format(argument="String", wrap="Names.nm", first='"d"', second='"wh"')
    outcomes = _outcomes(HEADER + INHERITED + query)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2


def test_a_named_guard_may_not_read_a_real():
    source = (
        HEADER
        + """
deduction Ranked[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, span
    rule close : span(I, K), span(K, J) |- span(I, J) #[guard=near]

define near(i : Int, k : Real, j : Int) : Bool !{} =
    return k < 1.0
"""
    )
    with pytest.raises(
        QiecDiagnosticError, match="whose equality a guard cannot decide"
    ):
        _outcomes(source)


ATOMS = """
deduction Uses[W = std.semiring.Boolean] : Domain -> Domain [start=c]
    atoms a, c, p, q
    rule fact : |- a(p)
    rule apart : a(X) |- c when X != q
"""

SCOPED = """
deduction signature Distinct
    atoms a, b, c, p, q
    rule apart : a(X), b(Y) |- c when X != Y

deduction Uses[W = std.semiring.Boolean] : Domain -> Domain [start=c]
    extends Distinct
    atoms X
    rule fact_a : |- a(p)
    rule fact_b : |- b(q)
"""

PROVES_C = """
define proved() : Bool !{} =
    let found <- Uses.Certificate.search(Uses.weighted_nil, Uses.c, 1000, 100000, Uses.SearchOrder.Earliest)
    case found
        Uses.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the guard admits the instance" =
    expect proved()
"""


@pytest.mark.parametrize(
    ("deduction", "derives"),
    (
        (ATOMS, True),
        (ATOMS.replace("X != q", "X != p"), False),
        (SCOPED, True),
        (SCOPED.replace("|- b(q)", "|- b(p)"), False),
    ),
    ids=("atom", "atom-control", "inherited-scope", "inherited-scope-control"),
)
def test_a_guard_reads_atoms_and_its_own_variables(deduction: str, derives: bool):
    outcomes = _outcomes(HEADER + deduction + PROVES_C)
    assert outcomes == {
        "the guard admits the instance": "passed" if derives else "failed"
    }


LICENSED = """
object Token : FinSet 2

deduction Licensed[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, NP, VP, S, Bwd
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[guard=subject_only]
    lexicon
        "kim" : NP = NP
        "it" : VP = VP
        "sleeps" : Bwd(S, NP) = S
        "goes" : Bwd(S, VP) = S

define subject_only(i : Int, k : Int, y : Licensed.Item, j : Int, x : Licensed.Item) : Bool !{} =
{body}

define proved(t : String[Fin 2]) : Bool !{} =
    let r <- Licensed.Certificate.search(t, Licensed.weighted_nil, Licensed.span(0, 2, Licensed.S), 100, 10000, Licensed.SearchOrder.Earliest)
    case r
        Licensed.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the guard admits a subject" =
    expect proved(["kim", "sleeps"])

test "the guard refuses another category" =
    expect not proved(["it", "goes"])
"""

EQUALS = "    return y == Licensed.NP"

CASE = """    case y
        Licensed.NP =>
            return true
        _ =>
            return false"""


@pytest.mark.parametrize("body", (EQUALS, CASE), ids=("equality", "case"))
def test_a_named_guard_compares_or_analyses_a_matched_item(body: str):
    outcomes = _outcomes(HEADER + LICENSED.replace("{body}", body))
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2


CONCATENATED = """
deduction Yield[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, d, v
    constructor said : String, Item -> Item
    rule seed_d : |- said("him", d)
    rule seed_v : |- said("helps", v)
    rule seed_u : |- said("helpshim", d)
    rule seed_w : |- said("himhelps", d)
    rule merge : said(S, v), said(T, d), said(U, d) |- said(U, ok) when U == S + T

define proved(s : String) : Bool !{} =
    let found <- Yield.Certificate.search(Yield.weighted_nil, Yield.said(s, Yield.ok), 1000, 100000, Yield.SearchOrder.Earliest)
    case found
        Yield.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the guard admits the concatenation" =
    expect proved("helpshim")

test "the guard refuses another string" =
    expect not proved("himhelps")
"""


def test_a_guard_concatenates_the_strings_it_reads():
    outcomes = _outcomes(HEADER + CONCATENATED)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2
