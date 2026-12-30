"""What the builders of ``[strategy=nodewise]`` compute, against the host normalizer.

A builder has a contract of two clauses. For all arguments, ``build.C(args)``
equals ``C(args)`` modulo the equations. For arguments in normal form it is in
normal form too, that is, ``normalize(C(args))``. The host theory
(`SignatureTheory`) rewrites terms by the equations and shares no code with the
generated computations, so both clauses are asked of it: at every node of the
small terms of each syntax, and at the same node with its arguments normalized.
"""

from __future__ import annotations

import itertools
import random
from typing import NamedTuple

import pytest

from quivers.dsl import loads
from quivers.dsl.notation.table import written_member
from quivers.program import Program
from quivers.structural.signature import Signature, Term, bound_var
from quivers.structural.theories.theory import SignatureTheory
from tests.dsl import test_extended_builders as extended
from tests.structural import stlc
from tests.structural import test_object_language_surface as surface


class Rules(NamedTuple):
    """A syntax with one kind of oriented equation.

    Parameters
    ----------
    constructors : tuple of str
        The constructors, over the object sort ``T``.
    equations : tuple of str
        The equations, after what they assume.
    size : int
        The number of nodes of the largest terms compared.
    """

    constructors: tuple[str, ...]
    equations: tuple[str, ...]
    size: int


KINDS = {
    "units": Rules(
        ("E : T", "A : T", "J : T, T -> T"),
        ("left : J(E, X) ~> X", "right : J(X, E) ~> X"),
        7,
    ),
    "associativity": Rules(
        ("A : T", "B : T", "J : T, T -> T"),
        ("associate : J(J(X, Y), Z) ~> J(X, J(Y, Z))",),
        7,
    ),
    "units-and-associativity": Rules(
        ("E : T", "A : T", "J : T, T -> T"),
        (
            "left : J(E, X) ~> X",
            "right : J(X, E) ~> X",
            "associate : J(J(X, Y), Z) ~> J(X, J(Y, Z))",
        ),
        7,
    ),
    "a-repeated-metavariable": Rules(
        ("A : T", "B : T", "C : T", "J : T, T -> T"),
        ("idempotent : J(X, X) ~> X",),
        7,
    ),
    "a-duplicating-rule": Rules(
        ("A : T", "Add : T, T -> T", "Mul : T, T -> T"),
        ("distribute : Mul(X, Add(Y, Z)) ~> Add(Mul(X, Y), Mul(X, Z))",),
        9,
    ),
    "a-redex-made-by-substitution": Rules(
        ("A : T", "J : T, T -> T", "Let : (x : T).T -> T"),
        ("assume terminating", "open : Let(x. M[x]) ~> M[A]", "unit : J(A, X) ~> X"),
        6,
    ),
    "a-redex-made-by-identifying-variables": Rules(
        ("A : T", "J : T, T -> T", "All : (x : T).T -> T"),
        (
            "contract : All(x. All(y. M[x, y])) ~> All(x. M[x, x])",
            "idempotent : J(X, X) ~> X",
        ),
        6,
    ),
    "binders": Rules(
        ("A : T", "N : T -> T", "All : (x : T).T -> T"),
        (
            "vacuous : All(x. All(y. M)) ~> All(x. M)",
            "double : N(N(M)) ~> M",
            "through : N(All(x. M[x])) ~> All(x. N(M[x]))",
        ),
        5,
    ),
}


def _source(rules: Rules) -> str:
    """The syntax ``S`` with its equations."""
    lines = ["syntax S", "    sorts", "        T : object", "    constructors"]
    lines += [f"        {item}" for item in rules.constructors]
    lines += ["    equations [strategy=nodewise]"]
    lines += [f"        {item}" for item in rules.equations]
    return "\n".join(lines) + "\n"


STRUCTURES = """
syntax Structures
    sorts
        Mode : object
        Structure : object
    constructors
        Plain : Mode
        Wrap : Mode
        Empty : Structure
        Hyp : Int -> Structure
        Combine : Mode, Structure, Structure -> Structure
        Bracket : Mode, Structure -> Structure
    equations [strategy=nodewise]
        left : Combine(Plain, Empty, X) ~> X
        right : Combine(Plain, X, Empty) ~> X
"""


class Compared(NamedTuple):
    """A syntax and the terms its generated computations are compared on.

    Parameters
    ----------
    program : Program
        The compiled module.
    syntax : str
        The syntax's name.
    terms : tuple of Term
        The terms.
    """

    program: Program
    syntax: str
    terms: tuple[Term, ...]

    @property
    def signature(self) -> Signature:
        """The syntax's signature."""
        return self.program.syntaxes[self.syntax]

    @property
    def theory(self) -> SignatureTheory:
        """The host's theory of the syntax, which shares no generated code."""
        theory = vars(self.program)["theories"][self.syntax]
        assert isinstance(theory, SignatureTheory)
        return theory

    def built(self, node: Term) -> Term:
        """What the builder of a node's constructor gives for its arguments."""
        constructor = self.signature.constructor(node.op)
        value = self.program.run(
            f"{self.syntax}.{constructor.codomain}.build.{written_member(constructor)}",
            *node.args,
        ).value
        assert isinstance(value, Term)
        return value

    def normalized(self, node: Term) -> Term:
        """A node with each argument in the host's normal form."""
        return Term(
            op=node.op,
            args=tuple(
                self.theory.normalize(item) if isinstance(item, Term) else item
                for item in node.args
            ),
        )


def _terms(signature: Signature, size: int) -> tuple[Term, ...]:
    """Every term of at most a number of nodes, open in two variables of each sort."""
    held: dict[tuple[str, int], list[Term]] = {}
    objects = [name for name, sort in signature.sorts.items() if sort.kind == "object"]
    for total in range(1, size + 1):
        for sort in objects:
            held[sort, total] = (
                [bound_var(sort, 0), bound_var(sort, 1)]
                if total == 1 and sort in signature.variable_sorts
                else []
            )
        for item in signature.constructors_t:
            inner = [sort for sort in item.domain if sort in objects]
            for split in itertools.product(range(1, total), repeat=len(inner)):
                if sum(split) != total - 1:
                    continue
                sizes = iter(split)
                fields = [
                    held[sort, next(sizes)] if sort in objects else [1, 2]
                    for sort in item.domain
                ]
                held[item.codomain, total] += [
                    Term(op=item.name, args=args) for args in itertools.product(*fields)
                ]
    return tuple(term for terms in held.values() for term in terms)


def _typed_terms() -> tuple[Term, ...]:
    """Every node of some closed simply typed terms."""
    draw = random.Random(91)
    pending = [
        stlc.random_term(draw, (), stlc.random_type(draw, 2), 3) for _ in range(120)
    ]
    found: dict[Term, None] = {}
    while pending:
        term = pending.pop()
        found[term] = None
        pending += [item for item in term.args if isinstance(item, Term)]
    return tuple(found)


def _case(name: str) -> Compared:
    """Compile a syntax and take its terms."""
    if name in KINDS:
        rules = KINDS[name]
        source, syntax, size = _source(rules), "S", rules.size
    elif name == "typed-lambda-terms":
        source = surface.SIGNATURE + surface.EQUATIONS.format(strategy="nodewise")
        return Compared(loads(source), "Lambda", _typed_terms())
    else:
        source, syntax, size = SOURCES[name]
    program = loads(source)
    return Compared(program, syntax, _terms(program.syntaxes[syntax], size))


SOURCES = {
    "modes-and-brackets": (STRUCTURES, "Structures", 7),
    "a-syntax-over-two-others": (
        "\n".join((extended.MODES, extended.TREES, extended.NOTES)).replace(
            "export ", ""
        ),
        "Notes",
        7,
    ),
    "a-constant-of-another-syntax": (
        (extended.FORMULAS + "\n" + extended.BOXED)
        .replace("export ", "")
        .replace("import formulas as A\n", "")
        .replace("A.Formulas", "Formulas"),
        "Boxed",
        6,
    ),
}


@pytest.fixture(scope="module", params=[*KINDS, *SOURCES, "typed-lambda-terms"])
def compared(request: pytest.FixtureRequest) -> Compared:
    """A syntax and its small terms."""
    return _case(request.param)


def _nodes(compared: Compared) -> list[Term]:
    """The terms that a constructor heads."""
    names = {item.name for item in compared.signature.constructors_t}
    return [term for term in compared.terms if term.op in names]


def test_normalize_agrees_with_the_host(compared: Compared) -> None:
    """Building every node by its builder reaches the host's normal form."""
    changed = 0
    for term in _nodes(compared):
        sort = compared.signature.constructor(term.op).codomain
        expected = compared.theory.normalize(term)
        name = f"{compared.syntax}.{sort}.normalize"
        assert compared.program.run(name, term).value == expected
        changed += expected != term
    assert changed > 10


def test_a_builder_gives_the_node_modulo_the_equations(compared: Compared) -> None:
    """Whatever the arguments, those that are no normal forms among them."""
    others = 0
    for node in _nodes(compared):
        assert compared.theory.equal_modulo(compared.built(node), node)
        others += compared.normalized(node) != node
    assert others > 10


def test_a_builder_of_normal_arguments_gives_the_normal_form(
    compared: Compared,
) -> None:
    """It is the normal form of the node, structurally."""
    contracted = 0
    for node in dict.fromkeys(map(compared.normalized, _nodes(compared))):
        expected = compared.theory.normalize(node)
        assert compared.built(node) == expected
        contracted += expected != node
    assert contracted > 5


def test_a_builder_keeps_an_argument_as_it_is_given() -> None:
    """The unit law returns the other argument, normal or not."""
    program = loads(_source(KINDS["units"]))
    unit, atom = Term(op="E", args=()), Term(op="A", args=())
    redex = Term(op="J", args=(unit, atom))
    assert program.run("S.T.build.J", unit, redex).value == redex
    assert program.run("S.T.normalize", Term(op="J", args=(unit, redex))).value == atom
