"""Measure where to normalize meanings along CCG derivations.

Run `python -m tests.benchmarks.rewriting_strategies` from the repository
root. A sentence ``every big^k dog sees every big^m cat`` is derived by a
fixed CCG derivation: adjectives apply to nouns, determiners to the noun
phrases, the transitive verb to its object, and the subject to the verb
phrase. Each lexical meaning is a lambda term, and each forward or
backward application builds ``App(f, a)``. The meaning is normalized by
the beta rule of a signature's equations under three strategies:

- **node-wise**: every derivation node is normalized as it is built from
  its normal daughters (`RewriteSystem.build`);
- **innermost at the root**: the unreduced application tree is built and
  normalized once, arguments first;
- **outermost at the root**: the same tree, leftmost-outermost redex first.

All three reach one normal form, the rule set being confluent, and on
these derivations all three make the same number of contractions
(``4k + 4`` for ``k >= 1`` adjectives on each noun, 6 for none): the only
variable a meaning uses twice is an adjective's individual ``x``, which
every contraction replaces by a variable, so no strategy duplicates a
redex. What differs is the work around the
contractions. Node-wise normalization reduces each
node once, as it is built, from normal daughters; innermost at the root
does the same after building the whole tree; outermost searches the
whole term for the leftmost-outermost redex before every contraction, so
its work grows with the term's size times the number of contractions.
The contraction counts are pinned by
`tests/structural/test_rewriting_benchmark.py`; timings are descriptive.
"""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter

from quivers.structural.patterns import pattern
from quivers.structural.rewriting import RewriteSystem, Strategy, make_equation
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
)

SEMANTICS = Signature(
    name="Semantics",
    sorts_t=(Sort(name="Term", kind="object"), Sort(name="Name", kind="data")),
    constructors_t=(
        Constructor(name="Const", domain=("Name",), codomain="Term"),
        Constructor(name="App", domain=("Term", "Term"), codomain="Term"),
        Constructor(
            name="Lam",
            domain=("Term",),
            codomain="Term",
            scopes=((BoundVariable(name="x", sort="Term"),),),
        ),
        Constructor(name="And", domain=("Term", "Term"), codomain="Term"),
        Constructor(name="Every", domain=("Term", "Term"), codomain="Term"),
    ),
)
"""Lambda terms with conjunction and a generalized quantifier."""

BETA = make_equation(
    "beta",
    pattern("App(Lam(x. M[x]), N)", SEMANTICS),
    pattern("M[N]", SEMANTICS),
    SEMANTICS,
    oriented=True,
)


def _const(name: str) -> Term:
    """A constant.

    Parameters
    ----------
    name : str
        Its name.

    Returns
    -------
    Term
        ``Const(name)``.
    """
    return Term(op="Const", args=(name,))


def _app(function: Term, argument: Term) -> Term:
    """An application.

    Parameters
    ----------
    function, argument : Term
        The parts.

    Returns
    -------
    Term
        ``App(function, argument)``.
    """
    return Term(op="App", args=(function, argument))


def _lam(body: Term) -> Term:
    """An abstraction.

    Parameters
    ----------
    body : Term
        The body.

    Returns
    -------
    Term
        ``Lam(x. body)``.
    """
    return Term(op="Lam", args=(body,))


def every() -> Term:
    """The determiner's meaning.

    Returns
    -------
    Term
        ``\\P. \\Q. Every(P, Q)``.
    """
    return _lam(
        _lam(Term(op="Every", args=(bound_var("Term", 1), bound_var("Term", 0))))
    )


def adjective(name: str) -> Term:
    """An intersective adjective's meaning.

    Parameters
    ----------
    name : str
        The adjective.

    Returns
    -------
    Term
        ``\\P. \\x. And(name x, P x)``.
    """
    body = Term(
        op="And",
        args=(
            _app(_const(name), bound_var("Term", 0)),
            _app(bound_var("Term", 1), bound_var("Term", 0)),
        ),
    )
    return _lam(_lam(body))


def transitive(name: str) -> Term:
    """A transitive verb's meaning, taking quantified arguments.

    Parameters
    ----------
    name : str
        The verb.

    Returns
    -------
    Term
        ``\\O. \\S. S(\\x. O(\\y. name x y))``: object, then subject.
    """
    inner = _app(_app(_const(name), bound_var("Term", 1)), bound_var("Term", 0))
    object_scope = _lam(_app(bound_var("Term", 2), _lam(inner)))
    return _lam(_lam(_app(bound_var("Term", 0), object_scope)))


def meanings(subject: int, object_: int) -> tuple[list[Term], list[tuple[int, int]]]:
    """The lexical meanings and the derivation's applications.

    Parameters
    ----------
    subject, object_ : int
        The adjectives on each noun.

    Returns
    -------
    tuple
        The leaf meanings, and ``(functor, argument)`` node pairs; node
        ``i`` beyond the leaves is the ``i``-th application.
    """
    leaves: list[Term] = []
    steps: list[tuple[int, int]] = []

    def leaf(term: Term) -> int:
        """Add a word.

        Parameters
        ----------
        term : Term
            Its meaning.

        Returns
        -------
        int
            Its node.
        """
        leaves.append(term)
        return len(leaves) - 1

    def noun_phrase(count: int, noun: str) -> int:
        """Derive ``every big^count noun``.

        Parameters
        ----------
        count : int
            The adjectives.
        noun : str
            The noun.

        Returns
        -------
        int
            The phrase's node.
        """
        determiner = leaf(every())
        adjectives = [leaf(adjective(f"big{i}")) for i in range(count)]
        current = leaf(_const(noun))
        for node in reversed(adjectives):
            steps.append((node, current))
            current = -len(steps)
        steps.append((determiner, current))
        return -len(steps)

    subject_node = noun_phrase(subject, "dog")
    verb = leaf(transitive("sees"))
    object_node = noun_phrase(object_, "cat")
    steps.append((verb, object_node))
    verb_phrase = -len(steps)
    steps.append((verb_phrase, subject_node))
    return leaves, steps


def _node(index: int, leaves: list[Term], built: list[Term]) -> Term:
    """A derivation node's meaning.

    Parameters
    ----------
    index : int
        A leaf index, or minus one minus an application's position.
    leaves : list of Term
        The words' meanings.
    built : list of Term
        The applications' meanings so far.

    Returns
    -------
    Term
        The node's meaning.
    """
    return leaves[index] if index >= 0 else built[-index - 1]


def nodewise(subject: int, object_: int) -> tuple[Term, int]:
    """Normalize every node as it is built.

    Parameters
    ----------
    subject, object_ : int
        The adjectives on each noun.

    Returns
    -------
    tuple of Term and int
        The meaning and the contractions made.
    """
    system = RewriteSystem(SEMANTICS, [BETA])
    leaves, steps = meanings(subject, object_)
    built: list[Term] = []
    total = 0
    for functor, argument in steps:
        node = system.build(
            "App", (_node(functor, leaves, built), _node(argument, leaves, built))
        )
        total += system.steps
        built.append(node)
    return built[-1], total


def at_root(subject: int, object_: int, strategy: Strategy) -> tuple[Term, int]:
    """Build the unreduced tree and normalize it once.

    Parameters
    ----------
    subject, object_ : int
        The adjectives on each noun.
    strategy : Strategy
        Where to contract first.

    Returns
    -------
    tuple of Term and int
        The meaning and the contractions made.
    """
    system = RewriteSystem(SEMANTICS, [BETA])
    leaves, steps = meanings(subject, object_)
    built: list[Term] = []
    for functor, argument in steps:
        built.append(
            _app(_node(functor, leaves, built), _node(argument, leaves, built))
        )
    meaning = system.normalize(built[-1], strategy)
    return meaning, system.steps


def measure(sizes: list[int], repeats: int) -> list[dict[str, object]]:
    """Contractions and median times per strategy and size.

    Parameters
    ----------
    sizes : list of int
        The adjectives on each noun.
    repeats : int
        Timing repetitions.

    Returns
    -------
    list of dict
        One record per size and strategy.
    """
    records: list[dict[str, object]] = []
    for size in sizes:
        runs = {
            "nodewise": lambda: nodewise(size, size),
            "innermost": lambda: at_root(size, size, Strategy.INNERMOST),
            "outermost": lambda: at_root(size, size, Strategy.OUTERMOST),
        }
        meanings_found = set()
        for name, run in runs.items():
            times: list[float] = []
            results: list[tuple[Term, int]] = []
            for _ in range(repeats):
                start = perf_counter()
                results.append(run())
                times.append(perf_counter() - start)
            meaning, contractions = results[-1]
            meanings_found.add(meaning)
            records.append(
                {
                    "adjectives": size,
                    "strategy": name,
                    "contractions": contractions,
                    "median_seconds": median(times),
                }
            )
        assert len(meanings_found) == 1
    return records


def main() -> None:
    """Print the measurements as JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[0, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=5)
    arguments = parser.parse_args()
    for record in measure(arguments.sizes, arguments.repeats):
        print(json.dumps(record))


if __name__ == "__main__":
    main()
