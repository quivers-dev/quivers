"""Members Quivers generates, called by what a rule computes.

A declaration generates computations: a deriving clause gives a family its
class instances, a `syntax` its term operations and its normalizer, a splice
whatever its generator returns, and an applied module its exported members.
A rule calls each of them as any computation does. Every kind below is called
from a rule's conclusion, from its condition, through a `where` definition
from both, and by its own name in the rule when the call needs no function or
type argument. Each expected value is worked out by hand from the reference's
definition of the member, and each position is also asked for another value.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes


class Kind(NamedTuple):
    """One kind of generated member and a use of it.

    Parameters
    ----------
    declarations : str
        What generates the member.
    type : str
        The type of the value a premise matches.
    body : str
        The steps of a computation of ``x`` that calls the member.
    result : str
        The type the computation returns.
    given : str
        The value of ``x``.
    value : str
        What the computation returns at it.
    other : str
        Another value of the type.
    direct : str
        The call by the member's own name in a rule that matches ``X``, or
        nothing when the member takes a function or a type.
    """

    declarations: str
    type: str
    body: str
    result: str
    given: str
    value: str
    other: str
    direct: str = ""


FAMILY = """
family Shape : Type deriving ({classes})
    constructor Leaf : Shape
    constructor Dot : Int -> Shape
    constructor Node : Shape, Shape -> Shape
"""

BOX = """
family Box[A : Type] : Type deriving (Eq, Map, Traverse, Show)
    constructor One : A -> Box[A]
    constructor Two : A, A -> Box[A]
"""

PLAIN = """
family Shape : Type deriving (Eq, Show)
    constructor Leaf : Shape
    constructor Twig : Shape
    constructor Node : Shape, Shape -> Shape
"""

SIGNS = """
syntax Signs
    sorts
        Sign : object
    constructors
        Dot : Sign
        Dash : Sign
        Beside : Sign, Sign -> Sign
"""

LAMBDA = """
syntax Lambda
    sorts
        Term : object
    constructors
        Con : Int -> Term
        App : Term, Term -> Term
        Abs : (x : Term).Term -> Term
"""

TREES = """
syntax Trees
    sorts
        Tree : object
    constructors
        Empty : Tree
        Leaf : Int -> Tree
        Node : Tree, Tree -> Tree
    equations [strategy={strategy}]
        left_identity : Node(Empty, X) ~> X
        right_identity : Node(X, Empty) ~> X
"""

CHAINS = """
syntax Chains
    sorts
        Chain : object
    constructors
        Link : Int -> Chain
        Join : Chain, Chain -> Chain
    equations [strategy=nodewise]
        associate : Join(Join(X, Y), Z) ~> Join(X, Join(Y, Z))
"""

EXTENDED = """
syntax Base
    sorts
        Term : object
    constructors
        Con : Int -> Term

syntax Wide extends Base
    sorts
        More : object extends Term
    constructors
        Pair : More, More -> More
"""

QUOTED = (
    FAMILY.format(classes="Eq, Quote[Text via as_text], Include[Text via as_text]")
    + """
family Text : Type deriving (Eq)
    constructor Empty : Text
    constructor Digit : Int -> Text
    constructor Join : Text, Text -> Text

meta define as_text() : Morph !{} =
    return Morph(SeqCons(MorphClause("Leaf", ValueConstruct("Empty", SeqNil, SeqNil, TypeName("Text"))), SeqCons(MorphClause("Dot", ValueConstruct("Digit", SeqNil, SeqCons(ValueVar("arg0"), SeqNil), TypeName("Text"))), SeqCons(MorphClause("Node", ValueConstruct("Join", SeqNil, SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg0"), SeqNil)), TypeName("Text"))), SeqNil))))
"""
)


CONSTANTS = (
    PLAIN
    + """
syntax Marks
    sorts
        Mark : object
    constructors
        Of : Shape -> Mark
"""
)

OTHER = (
    PLAIN.replace("Eq, Show", "Eq, Ord")
    + """
deduction E[W = std.semiring.Boolean] : Domain -> Domain deriving (Eq, Ord, Fold)
    constructor held : Shape -> Item
    constructor made : Shape -> Item
    rule step : held(X) |- made(X)
"""
)

TYPED = """
syntax Typed
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Const : Name -> Term
        App : Term, Term -> Term
        Lam : (x : Term).Term -> Term

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o"))

encoder Code : Typed
    dim Term = 4
    dim Type = 4
"""


CODED = """
syntax Typed
    sorts
        Term : object [dim=4]
        Name : data [dim=4, vocab=["c", "d"]]
    constructors
        Const : Name -> Term
        App : Term, Term -> Term

encoder Code : Typed

decoder Dec : Typed [depth=3]
    body |-> recursive

loss rebuilt [weight=1.0, on=decoder(Dec)]
    -Dec.log_prob(term, Code(term))
"""

PARSED = """
object Atoms : {N, NP, S}
object Cat : FreeResiduated(Atoms)
object Token : {the, dog}
schema fwd[X Y : Cat] : (X / Y) * Y -> X
bundle rules : [fwd]
define lp = parser(rules=[rules], terminal=Token, start=S, depth=1)
"""

RELATION = """
object Canonical : {a, b}
object Observed : {a, b}

relation spelling [algebra=markov, states=2]
    input Canonical
    output Observed
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=copy]
    arc 0 -> 1 [labels=(1, 1), weight=copy]
    final 1 [weight=one]
"""


def _indented(text: str, by: int) -> str:
    """Some lines, each moved right by a number of spaces."""
    return "\n".join(" " * by + line for line in text.split("\n"))


def _truth(call: str) -> str:
    """The steps that return 1 when a call returns true, and 0 otherwise."""
    return f"let found <- {call}\nif found then\n    return 1\nelse\n    return 0"


def _family(classes: str, body: str, *rest: str) -> Kind:
    """A use of a class instance derived for ``Shape``."""
    return Kind(FAMILY.format(classes=classes), "Shape", body, *rest)


def _term(body: str, *rest: str) -> Kind:
    """A use of a term operation of ``Lambda``."""
    return Kind(LAMBDA, "Lambda.Term", body, *rest)


def _tree(strategy: str, body: str, *rest: str) -> Kind:
    """A use of the normalizer of ``Trees``."""
    return Kind(TREES.format(strategy=strategy), "Trees.Tree", body, *rest)


def _item(body: str, *rest: str) -> Kind:
    """A use of what another deduction and its deriving clause generate."""
    return Kind(OTHER, "Shape", body, *rest)


def _typed(call: str) -> Kind:
    """A use of what a judgment or an encoder computes of a typed term."""
    return Kind(
        TYPED, "Typed.Term", f"let r <- {call}\nreturn 1", "Int", 'Const("c")', "1", "0"
    )


def _coded(call: str) -> Kind:
    """A use of a decoder, or of the loss of one."""
    return Kind(
        CODED, "Typed.Term", f"let r <- {call}\nreturn 1", "Int", 'Const("c")', "1", "0"
    )


SUMMED = """case made
    One(a) =>
        return a
    Two(a, b) =>
        return a + b"""


def _normal(call: str, term: str) -> str:
    """The steps that return whether a call gives a term, as 1 or 0."""
    return f"let s <- {call}\n" + _truth(f"Trees.Tree.eq(s, {term})")


def _stepped(call: str) -> str:
    """The steps that return whether a contraction gives ``x``, and 2 for none."""
    return (
        f"let s <- {call}\ncase s\n    Trees.Tree.Step.some(t) =>\n"
        + _indented(_truth("Trees.Tree.eq(t, x)"), 8)
        + "\n    Trees.Tree.Step.none =>\n        return 2"
    )


KINDS = {
    # class instances
    "eq": _family("Eq", _truth("Shape.eq(x, Dot(2))"), "Int", "Dot(2)", "1", "0"),
    "ord": _family(
        "Eq, Ord", "Shape.ord(x, Leaf)", "Int", "Dot(2)", "1", "0", "Shape.ord(X, Leaf)"
    ),
    "constructor-index": _family(
        "Eq, Ord",
        "Shape.constructor_index(x)",
        "Int",
        "Node(Leaf, Leaf)",
        "2",
        "0",
        "Shape.constructor_index(X)",
    ),
    "show": Kind(
        PLAIN,
        "Shape",
        "Shape.show(x)",
        "String",
        "Node(Leaf, Twig)",
        '"Node(Leaf, Twig)"',
        '"Node"',
        "Shape.show(X)",
    ),
    "fold": _family(
        "Eq, Fold",
        "Shape.fold[Int](u -> 0, n -> n, p -> p[0] + p[1], x)",
        "Int",
        "Node(Dot(3), Node(Dot(4), Leaf))",
        "7",
        "3",
    ),
    "map": Kind(
        BOX,
        "Int",
        "let made <- Box.map[Int, Int](a -> a * 2, Two(x, 5))\n" + SUMMED,
        "Int",
        "1",
        "12",
        "6",
    ),
    "traverse": Kind(
        BOX + "\ndefine raised(a : Int) : Int !{} =\n    return a + 1\n",
        "Int",
        "let made <- Box.traverse[Int, Int](raised, Two(x, 5))\n" + SUMMED,
        "Int",
        "1",
        "8",
        "6",
    ),
    "quote": Kind(
        QUOTED,
        "Shape",
        "let t <- Shape.quote(x)\n" + _truth("Text.eq(t, Join(Digit(2), Empty))"),
        "Int",
        "Node(Leaf, Dot(2))",
        "1",
        "0",
    ),
    "include": Kind(
        QUOTED,
        "Shape",
        "let t <- Shape.include(x)\n" + _truth("Text.eq(t, Join(Digit(2), Empty))"),
        "Int",
        "Node(Leaf, Dot(2))",
        "1",
        "0",
    ),
    # term operations
    "term-eq": _term(_truth("Lambda.Term.eq(x, Con(2))"), "Int", "Con(2)", "1", "0"),
    "term-ord": _term(
        "Lambda.Term.ord(x, x)",
        "Int",
        "Con(2)",
        "0",
        "1",
        "Lambda.Term.ord(X, X)",
    ),
    "term-show": Kind(
        SIGNS,
        "Signs.Sign",
        "Signs.Sign.show(x)",
        "String",
        "Beside(Dot, Dash)",
        '"Beside(Dot, Dash)"',
        '"Beside(Dash, Dot)"',
        "Signs.Sign.show(X)",
    ),
    "term-show-over-a-constant": Kind(
        CONSTANTS,
        "Marks.Mark",
        "Marks.Mark.show(x)",
        "String",
        "Of(Node(Leaf, Twig))",
        '"Of(Node(Leaf, Twig))"',
        '"Of(Node(Twig, Leaf))"',
        "Marks.Mark.show(X)",
    ),
    "shift": _term(
        "let s <- Lambda.Term.shift.Term(App(Lambda.Term.var(0), x), 0, 1)\n"
        + _truth("Lambda.Term.eq(s, App(Lambda.Term.var(1), x))"),
        "Int",
        "Con(2)",
        "1",
        "0",
    ),
    "subst": _term(
        "let s <- Lambda.Term.subst.Term("
        "App(Lambda.Term.var(0), Lambda.Term.var(1)), 0, x)\n"
        + _truth("Lambda.Term.eq(s, App(x, Lambda.Term.var(0)))"),
        "Int",
        "Con(2)",
        "1",
        "0",
    ),
    "instantiate": _term(
        "let s <- Lambda.Term.instantiate.Term("
        "App(Lambda.Term.var(0), Lambda.Term.var(0)), x)\n"
        + _truth("Lambda.Term.eq(s, App(x, x))"),
        "Int",
        "Con(2)",
        "1",
        "0",
    ),
    "occurs": _term(
        _truth("Lambda.Term.occurs.Term(App(x, Lambda.Term.var(0)), 0)"),
        "Int",
        "Con(2)",
        "1",
        "0",
    ),
    "embed": Kind(
        EXTENDED,
        "Int",
        "let w <- Wide.More.embed(Base.Term.Con(x))\n"
        + _truth("Wide.More.eq(w, Con(2))"),
        "Int",
        "2",
        "1",
        "0",
    ),
    # normalizers
    "build": _tree(
        "nodewise",
        _normal("Trees.Tree.build.Node(Empty, x)", "x"),
        "Int",
        "Leaf(1)",
        "1",
        "0",
    ),
    "build-in-an-equation": Kind(
        CHAINS,
        "Chains.Chain",
        "let left <- Chains.Chain.build.Join(x, Link(2))\n"
        "let whole <- Chains.Chain.build.Join(left, Link(3))\n"
        + _truth("Chains.Chain.eq(whole, Join(x, Join(Link(2), Link(3))))"),
        "Int",
        "Link(1)",
        "1",
        "0",
    ),
    "rewrite": _tree(
        "nodewise",
        _stepped("Trees.Tree.rewrite(Node(Empty, x))"),
        "Int",
        "Leaf(1)",
        "1",
        "2",
    ),
    "rewrite-by-one-rule": _tree(
        "nodewise",
        _stepped("Trees.Tree.rewrite.left_identity(Node(x, Empty))"),
        "Int",
        "Leaf(1)",
        "2",
        "1",
    ),
    "normalize": _tree(
        "nodewise",
        _normal("Trees.Tree.normalize(Node(Empty, Node(x, Empty)))", "x"),
        "Int",
        "Leaf(1)",
        "1",
        "0",
    ),
    "step": _tree(
        "outermost",
        _stepped("Trees.Tree.step(Node(Empty, x))"),
        "Int",
        "Leaf(1)",
        "1",
        "2",
    ),
    "equal-modulo": _tree(
        "nodewise",
        _truth("Trees.Tree.equal_modulo(Node(Empty, x), x)"),
        "Int",
        "Leaf(1)",
        "1",
        "0",
    ),
    # what a splice and an application of a module declare
    "spliced": Kind(
        FAMILY.format(classes="Eq")
        + """
meta define twice(name : String) : Seq[SynDecl] !{} =
    return SeqCons(DeclComputation(name, SeqNil, SeqCons(Param("n", TypeName("Int")), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueBinary("+", ValueVar("n"), ValueVar("n")))), SeqNil)

$twice("doubled")
""",
        "Shape",
        "case x\n    Dot(n) =>\n        doubled(n)\n    _ =>\n        return 0",
        "Int",
        "Dot(3)",
        "6",
        "3",
    ),
    "functor-member": Kind(
        PLAIN
        + """
signature Printing
    family T : Type
    define render(x : T) : String !{}

module Printed
    export family T : Type = Shape
    export define render(x : T) : String !{} =
        Shape.show(x)

module Quoting(P : Printing)
    export define render(x : P.T) : String !{} =
        let inner <- P.render(x)
        return "<" + inner + ">"

module Applied = Quoting(Printed)
""",
        "Shape",
        "Applied.render(x)",
        "String",
        "Twig",
        '"<Twig>"',
        '"Twig"',
        "Applied.render(X)",
    ),
    # what a deriving clause of another deduction generates
    "item-eq": _item(
        _truth("E.Item.eq(E.held(x), E.held(Leaf))"), "Int", "Leaf", "1", "0"
    ),
    "item-ord": _item(
        "E.Item.ord(E.made(x), E.held(x))",
        "Int",
        "Leaf",
        "1",
        "0",
    ),
    "item-fold": _item(
        "E.Item.fold[Int](s -> 1, s -> 2, E.made(x))", "Int", "Leaf", "2", "1"
    ),
}

REFUSED = {
    "hash": (
        _family("Eq, Hash", "Shape.hash(x)", "Int", "Dot(2)", "33", "1"),
        "'Shape.hash', which applies `mod_int`, which is not total",
    ),
    "term-hash": (
        _term("Lambda.Term.hash(x)", "Int", "Con(2)", "1", "0"),
        "'Lambda.Term.hash', which applies `mod_int`, which is not total",
    ),
    "show-of-an-integer": (
        _family("Eq, Show", "Shape.show(x)", "String", "Dot(2)", '"Dot(2)"', '"2"'),
        "'Int.show', which applies `int_to_string`, which is not total",
    ),
    "show-of-a-bound-variable": (
        _typed("Typed.Term.show(x)"),
        "'Typed.Names.lookup', which applies `int_to_string`, which is not total",
    ),
    "arbitrary": (
        Kind(
            PLAIN.replace("Show", "Arbitrary"),
            "Int",
            "let drawn <- Shape.arbitrary(2, x)\nreturn drawn[1]",
            "Int",
            "1",
            "1",
            "0",
        ),
        "calls 'Shape.arbitrary' in a cycle with no decrease",
    ),
    "normalize-innermost": (
        _tree(
            "innermost",
            _normal("Trees.Tree.normalize(Node(Empty, x))", "x"),
            "Int",
            "Leaf(1)",
            "1",
            "0",
        ),
        "calls 'Trees.Tree.normalize' in a cycle with no decrease",
    ),
    "normalize-outermost": (
        _tree(
            "outermost",
            _normal("Trees.Tree.normalize(Node(Empty, x))", "x"),
            "Int",
            "Leaf(1)",
            "1",
            "0",
        ),
        "calls 'Trees.Tree.normalize' in a cycle with no decrease",
    ),
    "check": (
        _typed('Ty.check(x, Base("o"))'),
        "'Ty.check' where a rule evaluates it: judgment 'Ty' runs under a handler",
    ),
    "infer": (
        _typed("Ty.infer(x)"),
        "'Ty.infer' where a rule evaluates it: judgment 'Ty' runs under a handler",
    ),
    "explain": (
        _typed('Ty.explain(x, Base("o"))'),
        "'Ty.explain' where a rule evaluates it: judgment 'Ty' runs under a handler",
    ),
    "decoder": (
        _coded("Dec(x)"),
        "'Dec' where a rule evaluates it: decoder 'Dec' runs under a handler",
    ),
    "loss": (
        _coded("rebuilt(x)"),
        "'rebuilt' where a rule evaluates it: loss 'rebuilt' runs under a handler",
    ),
    "parser": (
        Kind(PARSED, "Int", "let r <- lp([0])\nreturn 1", "Int", "1", "1", "0"),
        "'lp' where a rule evaluates it: parser 'lp' runs under a handler",
    ),
    "relation-query": (
        Kind(
            RELATION,
            "String",
            "let r <- spelling.tape0(x)\nreturn 1",
            "Int",
            '"a"',
            "1",
            "0",
        ),
        "'spelling.tape0' where a rule evaluates it: relation 'spelling' runs under",
    ),
    "encoder": (
        _typed("Code(x)"),
        "'Code' where a rule evaluates it: encoder 'Code' runs under a handler",
    ),
    "closure-of-a-deduction": (
        _item(
            "let rows <- E.closure(E.weighted_nil)\nreturn 1", "Int", "Leaf", "1", "0"
        ),
        "'E.closure' where a rule evaluates it: deduction 'E' runs under a handler",
    ),
    "search-of-a-deduction": (
        _item(
            "let found <- E.Certificate.search(E.weighted_nil, E.held(x), 5, 100, E.SearchOrder.Earliest)\n"
            "return 1",
            "Int",
            "Leaf",
            "1",
            "0",
        ),
        "'E.Certificate.search' where a rule evaluates it: deduction 'E' runs under",
    ),
    "run-of-a-program": (
        Kind(
            PLAIN + "\nprogram draw : Domain -> Domain\n"
            "    let z <- sample Normal(0.0, 1.0)\n    return z\n",
            "Shape",
            "let z <- draw.run()\nreturn 1",
            "Int",
            "Leaf",
            "1",
            "0",
        ),
        "'draw.run' where a rule evaluates it: program 'draw' runs under a handler",
    ),
    "a-member-no-clause-derives": (
        Kind(
            PLAIN.replace(", Show", ""),
            "Shape",
            "Shape.ord(x, x)",
            "Int",
            "Leaf",
            "0",
            "1",
        ),
        "deriving (Ord)",
    ),
}
"""The members a rule may not call, each with the words that say why."""

PROGRAM = """import std.semiring

object Domain : FinSet 1
{declarations}
define used(x : {type}) : {result} !{{}} =
{body}

define nested(outer : {type}) : {result} !{{}} =
    inner(outer)
where
    define inner(x : {type}) : {result} !{{}} =
{inner}

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor have : {type} -> Item{terms}
    constructor concluded : {result} -> Item
    constructor local : {result} -> Item
    constructor named : {result} -> Item
    constructor passed : Int, {type} -> Item{terms}
    rule conclusion : have(X) |- concluded(used(X))
    rule condition : have(X) |- passed(1, X) when used(X) == {value}
    rule barred : have(X) |- passed(2, X) when used(X) == {other}
    rule where_conclusion : have(X) |- local(nested(X))
    rule where_condition : have(X) |- passed(3, X) when nested(X) == {value}
    rule where_barred : have(X) |- passed(4, X) when nested(X) == {other}
{direct}
define proves(goal : D.Item) : Bool !{{}} =
    let facts = D.weighted_cons(D.have({given}), true, D.weighted_nil)
    let found <- D.Certificate.search(facts, goal, 20, 4000, D.SearchOrder.Earliest)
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

define holds(rows : D.WeightedItems, goal : D.Item) : Bool !{{}} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            if item == goal then
                return weight
            else
                holds(tail, goal)

define closes(goal : D.Item) : Bool !{{}} =
    let rows <- D.closure(D.weighted_cons(D.have({given}), true, D.weighted_nil))
    holds(rows, goal)
"""

DIRECT = """    rule direct_conclusion : have(X) |- named({call})
    rule direct_condition : have(X) |- passed(5, X) when {call} == {value}
    rule direct_barred : have(X) |- passed(6, X) when {call} == {other}
"""


def _terms(kind: Kind) -> str:
    """How a slot tells apart the terms of a syntax with equations."""
    return " [terms=built]" if "equations" in kind.declarations else ""


def _program(kind: Kind) -> str:
    """The program that calls a member in every position, with its tests."""
    source = PROGRAM.format(
        declarations=kind.declarations,
        type=kind.type,
        terms=_terms(kind),
        result=kind.result,
        body=_indented(kind.body, 4),
        inner=_indented(kind.body, 8),
        given=kind.given,
        value=kind.value,
        other=kind.other,
        direct=DIRECT.format(call=kind.direct, value=kind.value, other=kind.other)
        if kind.direct
        else "",
    )
    heads = {"conclusion": "concluded", "where conclusion": "local"}
    if kind.direct:
        heads["direct conclusion"] = "named"
    for title, head in heads.items():
        source += f'\ntest "{title}" =\n'
        for ask in ("proves", "closes"):
            source += (
                f"    expect {ask}(D.{head}({kind.value}))\n"
                f"    expect not {ask}(D.{head}({kind.other}))\n"
            )
    conditions = {"condition": (1, 2), "where condition": (3, 4)}
    if kind.direct:
        conditions["direct condition"] = (5, 6)
    for title, (holding, barred) in conditions.items():
        source += f'\ntest "{title}" =\n'
        for ask in ("proves", "closes"):
            source += (
                f"    expect {ask}(D.passed({holding}, {kind.given}))\n"
                f"    expect not {ask}(D.passed({barred}, {kind.given}))\n"
            )
    return source


def _outcomes(text: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader(modules or {}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("name", KINDS)
def test_a_rule_calls_a_generated_member(name: str) -> None:
    """The search and the closure give the value the member computes."""
    kind = KINDS[name]
    outcomes = _outcomes(_program(kind))
    expected = ["conclusion", "condition", "where conclusion", "where condition"]
    if kind.direct:
        expected += ["direct condition", "direct conclusion"]
    assert outcomes == dict.fromkeys(expected, "passed")


def _computing(kind: Kind, rule: str) -> str:
    """A program whose one computed value or condition calls a member."""
    return f"""import std.semiring

object Domain : FinSet 1
{kind.declarations}
define used(x : {kind.type}) : {kind.result} !{{}} =
{_indented(kind.body, 4)}

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor have : {kind.type} -> Item{_terms(kind)}
    constructor concluded : {kind.result} -> Item
    constructor passed : {kind.type} -> Item{_terms(kind)}
    rule computing : have(X) |- {rule}
"""


@pytest.mark.parametrize("name", REFUSED)
@pytest.mark.parametrize("position", ["conclusion", "condition"])
def test_a_member_a_rule_may_not_call_is_refused_with_the_reason(
    name: str, position: str
) -> None:
    """Neither position evaluates it, and the refusal names the member and why."""
    kind, reason = REFUSED[name]
    rule = (
        "concluded(used(X))"
        if position == "conclusion"
        else f"passed(X) when used(X) == {kind.value}"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(_computing(kind, rule))
    assert reason in str(caught.value)


PASSED = """import std.semiring

object Domain : FinSet 1

define twice(f : Int -> Int !{}, x : Int) : Int !{} =
    let once <- f(x)
    f(once)

define raised(x : Int) : Int !{} =
    return x + 3

define used(x : Int) : Int !{} =
    twice(raised, x)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor have : Int -> Item
    constructor concluded : Int -> Item
    rule computing : have(X) |- concluded(used(X))

define proves(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.have(1), true, D.weighted_nil)
    let found <- D.Certificate.search(facts, goal, 5, 100, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "twice" =
    expect proves(D.concluded(7))
    expect not proves(D.concluded(4))
"""


def test_a_rule_reads_a_computation_passed_as_a_function() -> None:
    """A name written as a value is a computation the rule's value reaches."""
    assert _outcomes(PASSED) == {"twice": "passed"}


def test_a_local_with_the_name_of_an_effectful_computation_is_a_local() -> None:
    """The rule evaluates nothing of that computation, so its effect is no bar."""
    source = PASSED.replace(
        "define twice(",
        """effect Cell
    read_cell : Int -> Int

instance cell : Cell

define noted(x : Int) : Int !{cell} =
    let read <- perform cell.read_cell(x)
    return read

define twice(""",
        1,
    ).replace(
        "    twice(raised, x)\n",
        "    let noted <- twice(raised, x)\n    return noted\n",
        1,
    )
    assert source.count("noted") == 3
    assert _outcomes(source) == {"twice": "passed"}
