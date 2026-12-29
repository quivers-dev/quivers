"""Constructors written where a rule computes a value.

An expression of a rule's conclusion reads the names its patterns read: a
name a premise binds is a variable, and one that names a constructor in
scope is that constructor, written bare, through its type, through an
import or through an ``open``, applied or not. These tests pin the search
and the forward closure for each spelling in each place an expression can
stand, the agenda engine, and that a name with neither reading is refused
where it is written.
"""

from __future__ import annotations

import re

import pytest

from quivers.dsl import CompileError, loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.stochastic.agenda import DeductionSystem
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1
"""

SHAPE = """
family Shape : Type deriving (Eq, Show)
    constructor Leaf : Shape
    constructor Dot : Int -> Shape
    constructor Node : Shape, Shape -> Shape
"""

COMPUTE = """
define beside(x : Shape, y : Shape) : Shape !{} =
    return Node(x, y)

define leaves(x : Shape) : Int !{} =
    case x
        Node(l, r) =>
            let a <- leaves(l)
            let b <- leaves(r)
            return a + b
        _ =>
            return 1
"""

SYNTAX = """
syntax Shapes
    sorts
        Shape : object
    constructors
        Leaf : Shape
        Dot : Int -> Shape
        Node : Shape, Shape -> Shape
"""

DEDUCTION = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor have : Shape -> Item
    constructor got : Shape -> Item
    constructor size : Int -> Item
"""

#: Whether a deduction ``D`` derives a goal from one fact, with the found
#: certificate checked, and whether its closure holds the goal.
QUERIES = """
define proves(fact : D.Item, goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(fact, true, D.weighted_nil)
    let found <- D.Certificate.search(facts, goal, 20, 2000, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(facts, goal, proof)
            case checked
                D.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define holds(rows : D.WeightedItems, goal : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            if item == goal then
                return weight
            else
                holds(tail, goal)

define closes(fact : D.Item, goal : D.Item) : Bool !{} =
    let rows <- D.closure(D.weighted_cons(fact, true, D.weighted_nil))
    holds(rows, goal)
"""

BOTH = {"search": "passed", "closure": "passed"}


def _outcomes(text: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader(modules or {}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _asks(derived: tuple[str, str], refused: tuple[str, str]) -> str:
    """Two tests, of the search and of the closure, with one set of answers."""
    text = ""
    for title, ask in (("search", "proves"), ("closure", "closes")):
        text += (
            f'\ntest "{title}" =\n'
            f"    expect {ask}(D.{derived[0]}, D.{derived[1]})\n"
            f"    expect not {ask}(D.{refused[0]}, D.{refused[1]})\n"
        )
    return text


POSITIONS = {
    "nullary": ("have(X) |- got(beside(X, Leaf))", "got(Node(Dot(2), Leaf))"),
    "nullary-first": ("have(X) |- got(beside(Leaf, X))", "got(Node(Leaf, Dot(2)))"),
    "through-its-type": (
        "have(X) |- got(beside(X, Shape.Leaf))",
        "got(Node(Dot(2), Leaf))",
    ),
    "applied": (
        "have(Dot(N)) |- got(beside(Dot(N), Dot(N)))",
        "got(Node(Dot(2), Dot(2)))",
    ),
    "applied-through-its-type": (
        "have(Dot(N)) |- got(beside(Shape.Dot(N), Leaf))",
        "got(Node(Dot(2), Leaf))",
    ),
    "inside-a-constructor": (
        "have(X) |- got(beside(Node(X, Leaf), Leaf))",
        "got(Node(Node(Dot(2), Leaf), Leaf))",
    ),
    "inside-a-call": (
        "have(X) |- got(beside(beside(Leaf, X), Leaf))",
        "got(Node(Node(Leaf, Dot(2)), Leaf))",
    ),
    "around-a-call": (
        "have(X) |- got(Node(beside(X, Leaf), Leaf))",
        "got(Node(Node(Dot(2), Leaf), Leaf))",
    ),
    "in-a-sum": ("have(X) |- size(leaves(X) + leaves(Leaf))", "size(2)"),
    "of-another-result": ("have(X) |- size(leaves(Node(X, Leaf)))", "size(2)"),
    "without-premises": ("|- got(beside(Leaf, Leaf))", "got(Node(Leaf, Leaf))"),
    "beside-a-guard": (
        "have(X) |- got(beside(X, Leaf)) when leaves(Node(X, Leaf)) == 2 && X != Leaf",
        "got(Node(Dot(2), Leaf))",
    ),
}


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("declared", ["family", "syntax"])
def test_a_constructor_in_scope_is_read_where_a_rule_computes(
    declared: str, position: str
) -> None:
    """The computed item is derived, and one with other contents is not."""
    rule, goal = POSITIONS[position]
    source = HEADER + (SHAPE + COMPUTE + DEDUCTION)
    if declared == "syntax":
        source = HEADER + SYNTAX + "\nfamily Shape : Type = Shapes.Shape\n"
        source += COMPUTE + DEDUCTION
        rule = rule.replace("Shape.", "Shapes.Shape.")
    source += f"    rule grow : {rule}\n" + QUERIES
    source += _asks(("have(Dot(2))", goal), ("have(Dot(2))", "got(Leaf)"))
    assert _outcomes(source) == BOTH


#: A module that exports the family and its computations.
LIBRARY = (
    SHAPE.replace("family", "export family")
    + COMPUTE.replace("define", "export define")
).lstrip("\n")

SPELLINGS = {
    "opened": ("import shapes as S\nopen S\n", ""),
    "opened-by-name": (
        "import shapes as S\nopen S (Shape, Leaf, Dot, Node, beside)\n",
        "",
    ),
    "through-an-alias": ("import shapes as S\n", "S."),
    "through-the-module": ("import shapes\n", "shapes."),
}


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("signed", [False, True], ids=["deduction", "signature"])
def test_an_imported_constructor_is_read_as_a_pattern_reads_it(
    spelling: str, signed: bool
) -> None:
    """An ``open`` names it bare, applied or not, in a premise and in a call."""
    before, prefix = SPELLINGS[spelling]
    rules = (
        "    rule grow : have({p}Dot(N)) |- got({p}beside({p}Dot(N), {p}Leaf))\n"
        "    rule turn : have({p}Leaf) |- got({p}beside({p}Leaf, {p}Node({p}Leaf, {p}Leaf)))\n"
    ).format(p=prefix)
    slots = (
        f"    constructor have : {prefix}Shape -> Item\n"
        f"    constructor got : {prefix}Shape -> Item\n"
    )
    if signed:
        body = f"\ndeduction signature Core\n{slots}{rules}"
        body += (
            "\ndeduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
            "    extends Core\n"
        )
    else:
        body = (
            "\ndeduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
            f"{slots}{rules}"
        )
    p = prefix
    source = "import std.semiring\n" + before + "\nobject Domain : FinSet 1\n" + body
    source += QUERIES + _asks(
        (f"have({p}Dot(2))", f"got({p}Node({p}Dot(2), {p}Leaf))"),
        (f"have({p}Dot(2))", f"got({p}Node({p}Leaf, {p}Leaf))"),
    )
    source += (
        '\ntest "turned" =\n'
        f"    expect proves(D.have({p}Leaf), D.got({p}Node({p}Leaf, {p}Node({p}Leaf, {p}Leaf))))\n"
    )
    assert _outcomes(source, {"shapes": LIBRARY}) == {**BOTH, "turned": "passed"}


def _counting(rule: str, prefix: str, extended: bool, export: str = "") -> str:
    """A signature whose slots hold integers alone, and a deduction extending it."""
    text = f"""
{export}deduction signature Core
    constructor have : Int -> Item
    constructor got : Int -> Item
    rule grow : {rule.format(p=prefix)}
"""
    if extended:
        text += (
            f"\n{export}deduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
            "    extends Core\n"
        )
    return text


COUNTED = "have(N) |- got({p}leaves({p}Node({p}Dot(N), {p}Leaf)))"


@pytest.mark.parametrize("spelling", ["declared-here", *SPELLINGS])
def test_a_signature_applies_constructors_no_slot_of_it_holds(spelling: str) -> None:
    """A call reads its argument, so the argument's type fills no slot."""
    before, prefix = SPELLINGS.get(spelling, ("", ""))
    local = spelling == "declared-here"
    source = (
        "import std.semiring\n"
        + before.replace("beside", "leaves")
        + "\nobject Domain : FinSet 1\n"
        + (SHAPE + COMPUTE if local else "")
        + _counting(COUNTED, prefix, True)
        + QUERIES
        + _asks(("have(5)", "got(2)"), ("have(5)", "got(1)"))
    )
    assert _outcomes(source, {"shapes": LIBRARY}) == BOTH


def test_a_signature_of_a_module_applies_the_modules_constructors() -> None:
    """Its module's own names are written bare there."""
    body = LIBRARY + _counting(COUNTED, "", True, "export ")
    source = (
        HEADER
        + "\nmodule Own\n"
        + "".join(
            f"    {line}\n" if line else "\n" for line in body.strip("\n").split("\n")
        )
        + QUERIES.replace("D.", "Own.D.")
        + _asks(("have(5)", "got(2)"), ("have(5)", "got(1)"))
        .replace("(D.", "(Own.D.")
        .replace(" D.", " Own.D.")
    )
    assert _outcomes(source) == BOTH


@pytest.mark.parametrize(
    "rule",
    ["have(N) |- got(Dot(N))", "have(Dot(N)) |- got(leaves(Dot(N)))"],
    ids=["conclusion", "premise"],
)
def test_a_signature_refuses_a_constructor_no_call_reads(rule: str) -> None:
    """In an item it fills a slot, and no slot of the signature holds one."""
    source = HEADER + SHAPE + COMPUTE + _counting(rule, "", False)
    with pytest.raises((QiecDiagnosticError, CompileError)) as raised:
        loads(source)
    assert "rule 'grow' applies 'Dot', which is no atom of Core" in str(raised.value)


@pytest.mark.parametrize(
    ("rule", "derived"),
    [
        (COUNTED.format(p=""), "2"),
        ("have(N) |- got(N) when Shape.eq(Dot(N), Dot(5))", "5"),
        ("have(N) |- got(Shape.ord(Dot(N), Dot(5)) + 7)", "7"),
    ],
    ids=["a-computation", "a-member-in-a-condition", "a-member-in-a-conclusion"],
)
def test_a_functor_runs_a_calculus_whose_calls_alone_hold_data(
    rule: str, derived: str
) -> None:
    """The family is reached through what the rule calls, and through no slot."""
    ordered = LIBRARY.replace("(Eq,", "(Eq, Ord,")
    library = HEADER + ordered + _counting(rule, "", True, "export ")
    source = f"""import std.semiring
import calculus as Own

module Prover(K : Deduction[W = std.semiring.Boolean] extends Own.Core)
    export define proves(fact : K.Item, goal : K.Item) : Bool !{{}} =
        let found <- K.Certificate.search(K.weighted_cons(fact, true, K.weighted_nil), goal, 20, 2000, K.SearchOrder.Earliest)
        case found
            K.WitnessResult.Proved(proof) =>
                return true
            _ =>
                return false

module P = Prover(Own.D)

test "applied" =
    expect P.proves(Own.D.have(5), Own.D.got({derived}))
    expect not P.proves(Own.D.have(5), Own.D.got(1))
"""
    assert _outcomes(source, {"calculus": library}) == {"applied": "passed"}


def test_a_functor_runs_a_calculus_with_its_own_constructors() -> None:
    """An imported module's rules name its constructors, and a functor over its
    deduction signature runs the calculus it is given."""
    library = (
        HEADER
        + SHAPE.replace("family", "export family")
        + COMPUTE
        + """
export deduction signature Core
    constructor have : Shape -> Item
    constructor got : Shape -> Item
    constructor size : Int -> Item
    rule grow : have(X) |- got(beside(X, Leaf))
    rule count : have(X) |- size(leaves(Node(X, Shape.Leaf)))

export deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
"""
    )
    source = """import std.semiring
import calculus as Own

module Prover(K : Deduction[W = std.semiring.Boolean] extends Own.Core)
    export define proves(fact : K.Item, goal : K.Item) : Bool !{} =
        let found <- K.Certificate.search(K.weighted_cons(fact, true, K.weighted_nil), goal, 20, 2000, K.SearchOrder.Earliest)
        case found
            K.WitnessResult.Proved(proof) =>
                return true
            _ =>
                return false

module P = Prover(Own.D)

test "applied" =
    expect P.proves(Own.D.have(Own.Dot(2)), Own.D.got(Own.Node(Own.Dot(2), Own.Leaf)))
    expect not P.proves(Own.D.have(Own.Dot(2)), Own.D.got(Own.Node(Own.Leaf, Own.Leaf)))
    expect P.proves(Own.D.have(Own.Dot(2)), Own.D.size(2))
    expect not P.proves(Own.D.have(Own.Dot(2)), Own.D.size(1))
"""
    assert _outcomes(source, {"calculus": library}) == {"applied": "passed"}


def test_a_module_of_the_file_reads_its_own_constructors() -> None:
    """Its rules name them bare, and the file outside through the module."""
    body = (
        SHAPE.replace("family", "export family")
        + COMPUTE
        + DEDUCTION.replace("deduction", "export deduction")
        + "    rule grow : have(X) |- got(beside(X, Leaf))\n"
    )
    module = "".join(
        f"    {line}\n" if line else "\n" for line in body.strip("\n").split("\n")
    )
    source = HEADER + "\nmodule Own\n" + module
    source += QUERIES.replace("D.", "Own.D.") + _asks(
        ("have(Own.Dot(2))", "got(Own.Node(Own.Dot(2), Own.Leaf))"),
        ("have(Own.Dot(2))", "got(Own.Node(Own.Leaf, Own.Dot(2)))"),
    ).replace("(D.", "(Own.D.").replace(" D.", " Own.D.")
    assert _outcomes(source) == BOTH


def test_an_atom_hides_a_constructor() -> None:
    """The deduction's vocabulary takes a name first, in a call as in a pattern."""
    source = (
        HEADER
        + SHAPE
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms Leaf, seed
    constructor box : Item -> Item
    rule wrap : seed |- box(same(Leaf))

define same(x : D.Item) : D.Item !{} =
    return x
"""
        + QUERIES
        + _asks(("seed", "box(D.Leaf)"), ("seed", "box(D.seed)"))
    )
    assert _outcomes(source) == BOTH


def test_a_name_of_the_deduction_hides_what_an_import_opens() -> None:
    """An atom hides the opened constructor, and a constructor the computation."""
    source = (
        "import std.semiring\nimport shapes as S\nopen S\n\nobject Domain : FinSet 1\n"
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms Leaf, seed
    constructor box : Item -> Item
    constructor beside : Item, Item -> Item
    rule wrap : seed |- box(same(beside(Leaf, seed)))

define same(x : D.Item) : D.Item !{} =
    return x
"""
        + QUERIES
        + _asks(
            ("seed", "box(D.beside(D.Leaf, D.seed))"),
            ("seed", "box(D.beside(D.seed, D.Leaf))"),
        )
    )
    assert _outcomes(source, {"shapes": LIBRARY}) == BOTH


def test_the_agenda_engine_reads_the_constructor() -> None:
    """The expected value is a constant another rule of the chart states."""
    rules = """    constructor wanted : Shape -> Item
    constructor other : Shape -> Item
    rule seed : |- have(Dot(2))
    rule grow : have(X) |- got(beside(X, Leaf))
    rule expected : |- wanted(Node(Dot(2), Leaf))
    rule given : |- other(Node(Leaf, Dot(2)))
"""
    source = HEADER + SHAPE + COMPUTE + DEDUCTION + rules
    (system,) = loads(source).deductions.values()
    assert isinstance(system, DeductionSystem)
    items = [item for item, _ in system.run([], extra_axioms=[]).chart.items()]
    held = {
        head: [item[1:] for item in items if item[0] == head]
        for head in ("got", "wanted", "other")
    }
    assert len(held["got"]) == 1
    assert held["got"] == held["wanted"]
    assert held["got"] != held["other"]


@pytest.mark.parametrize("signed", [False, True], ids=["deduction", "signature"])
@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            "have(X) |- got(beside(X, Leef))",
            "computes `beside(X, Leef)` from 'Leef', which no premise binds",
        ),
        (
            "have(X) |- got(beside(X, Y))",
            "computes `beside(X, Y)` from 'Y', which no premise binds",
        ),
        ("have(X) |- got(beside(X, Shape.Leef))", "Leef"),
        ("have(X) |- got(beside(X, Leef(X)))", "'Leef'"),
        ("have(X) |- got(beside(X, Shape.Leef(X)))", "Leef"),
    ],
    ids=["name", "variable", "member", "applied", "applied-member"],
)
def test_a_name_with_no_reading_is_refused_where_it_is_written(
    rule: str, message: str, signed: bool
) -> None:
    """The refusal names it and gives the rule's line."""
    body = DEDUCTION + f"    rule bad : {rule}\n"
    if signed:
        body = body.replace(
            "deduction D[W = std.semiring.Boolean] : Domain -> Domain",
            "deduction signature Core",
        )
        body += (
            "\ndeduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
            "    extends Core\n"
        )
    source = HEADER + SHAPE + COMPUTE + body
    with pytest.raises((QiecDiagnosticError, CompileError)) as raised:
        loads(source)
    line = next(i for i, text in enumerate(source.split("\n"), 1) if "rule bad" in text)
    assert message in str(raised.value)
    assert re.search(rf":{line}:|line {line}, ", str(raised.value))
