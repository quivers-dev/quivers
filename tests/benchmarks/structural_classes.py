"""Measure matching modulo structural laws as the context grows.

Run `python -m tests.benchmarks.structural_classes` from the repository
root. Each row picks every hypothesis out of a left-nested context of
``n`` hypotheses, ``fork(X, hyp(Y))`` against ``fork(h0, fork(h1, ...))``,
and converts the context to each match, as a premise that consumes one
hypothesis does. It reports the work units the quotient charges to a run's
fuel (`StructuralQuotient.metered`) and the wall time, for each law set:
associativity and exchange (LP), associativity alone (L), exchange alone
(NLP), and the LP laws read as arbitrary equations, whose classes are
enumerated. Recognized operations get canonical forms by flattening and
sorting, so their work is polynomial in ``n``; the enumerated classes grow
as the Catalan numbers times ``n!``. Timings are descriptive; the work
units are deterministic.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

from quivers.qiec.structural_laws import PatternHole, StructuralQuotient, Term

X, Y = PatternHole(name="X"), PatternHole(name="Y")
x, y, z = PatternHole(name="x"), PatternHole(name="y"), PatternHole(name="z")

FORK = ("fork", "plain", x, y)
OPERATIONS = [("fork", FORK, ("x", "y"))]
EXCHANGE = ("NLP.exchange", FORK, ("fork", "plain", y, x))
ASSOCIATE = (
    "L.associate",
    ("fork", "plain", FORK, z),
    ("fork", "plain", x, ("fork", "plain", y, z)),
)
CALCULI = {"LP": [ASSOCIATE, EXCHANGE], "L": [ASSOCIATE], "NLP": [EXCHANGE]}


def context(leaves: int) -> Term:
    """A left-nested context of distinct hypotheses.

    Parameters
    ----------
    leaves : int
        The number of hypotheses.

    Returns
    -------
    Term
        ``fork(...fork(hyp(0), hyp(1))..., hyp(n - 1))``.
    """
    term: Term = ("hyp", "0")
    for index in range(1, leaves):
        term = ("fork", "plain", term, ("hyp", str(index)))
    return term


def quotient(calculus: str, *, enumerate_classes: bool) -> StructuralQuotient:
    """The quotient of a law set.

    Parameters
    ----------
    calculus : str
        ``LP``, ``L`` or ``NLP``.
    enumerate_classes : bool
        Whether to read the laws as arbitrary equations, whose classes are
        enumerated, rather than recognize the operation's structure.

    Returns
    -------
    StructuralQuotient
        The quotient.
    """
    built = StructuralQuotient(OPERATIONS, CALCULI[calculus], class_limit=10**9)
    if enumerate_classes:
        built._structures = {}  # noqa: SLF001
    return built


def measure(laws: StructuralQuotient, leaves: int) -> dict[str, float | int]:
    """Pick every hypothesis out of a context and convert to each match.

    Parameters
    ----------
    laws : StructuralQuotient
        The quotient.
    leaves : int
        The context size.

    Returns
    -------
    dict of str to float or int
        The matches, the work units charged, and the seconds taken.
    """
    spent = [0]

    def spend() -> None:
        """Charge one unit."""
        spent[0] += 1

    term = context(leaves)
    pick = ("fork", "plain", X, ("hyp", Y))
    start = perf_counter()
    with laws.metered(spend):
        matches = laws.members(pick, term)
        for match in matches:
            laws.conversion(term, pick, match)
    return {
        "matches": len(matches),
        "work": spent[0],
        "seconds": round(perf_counter() - start, 4),
    }


def main() -> None:
    """Print one JSON row per law set and context size."""
    parser = argparse.ArgumentParser(
        description="Measure matching modulo structural laws as the context grows."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--enumerated-sizes", type=int, nargs="+", default=[4, 5, 6])
    options = parser.parse_args()
    for calculus in CALCULI:
        for leaves in options.sizes:
            row = measure(quotient(calculus, enumerate_classes=False), leaves)
            print(json.dumps({"laws": calculus, "leaves": leaves, **row}))
    for leaves in options.enumerated_sizes:
        row = measure(quotient("LP", enumerate_classes=True), leaves)
        print(json.dumps({"laws": "LP enumerated", "leaves": leaves, **row}))


if __name__ == "__main__":
    main()
