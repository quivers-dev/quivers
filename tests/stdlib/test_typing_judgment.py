"""``std.syntax.types``'s judgment infers the types algorithm W does.

The fixture calculus of ``tests.structural.stlc`` has a hand-written
inferencer, algorithm W. Its random well-typed terms are rewritten into
``std.syntax.lambda`` in two ways: each monomorphic constant becomes a
library constant ``Const(name, A)`` carrying its type, or a variable of an
outer context holding its type. An application of the polymorphic ``id``
becomes its argument, which has the same type, and the type constructors
take their library names. ``Ty`` must infer, for every term in either
encoding, the type algorithm W infers, up to the names of unknowns, and
must refuse an ill-typed term.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from quivers.dsl import load
from quivers.program import Program
from quivers.structural.patterns import from_term
from quivers.structural.signature import Term, bound_var, variable_of
from quivers.structural.theories.judgments import (
    ContextValue,
    JudgmentFailure,
    JudgmentSystem,
)
from quivers.structural.theories.nbe import _ground
from tests.structural import stlc
from tests.structural.stlc import CONSTANT_TYPES, HandInference, canonical_type

TYPES = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "quivers"
    / "stdlib"
    / "std"
    / "syntax"
    / "types.qvr"
)

SEED = 4803

CONSTANTS = tuple(CONSTANT_TYPES)
"""The constants, outermost first, as the outer context's entries."""

LAMBDA = "std.syntax.lambda:"
"""The prefix of the library constructors' names in a flat program."""

TO_LIBRARY = {
    "Arr": LAMBDA + "Arrow",
    "Prod": LAMBDA + "Product",
    "T": LAMBDA + "Monadic",
    "Base": LAMBDA + "Base",
}
FROM_LIBRARY = {library: fixture for fixture, library in TO_LIBRARY.items()}


def _type(type_: Term, names: dict[str, str]) -> Term:
    """A type with its constructors renamed by ``names``, unknowns kept."""
    return Term(
        op=names.get(type_.op, type_.op),
        args=tuple(
            _type(argument, names) if isinstance(argument, Term) else argument
            for argument in type_.args
        ),
    )


def _term(term: Term, depth: int, constants: bool) -> Term:
    """A fixture term in the library's calculus, under ``depth`` binders.

    Parameters
    ----------
    term : Term
        The fixture term.
    depth : int
        The binders above it.
    constants : bool
        Whether a constant becomes a library constant carrying its type,
        rather than a variable of the outer context.

    Returns
    -------
    Term
        The library term.

    Raises
    ------
    ValueError
        If the term has a constructor the fixture does not generate.
    """
    if term.op == "Const":
        (name,) = term.args
        if constants:
            return Term(
                op=LAMBDA + "Const",
                args=(str(name), _type(CONSTANT_TYPES[str(name)], TO_LIBRARY)),
            )
        index = depth + len(CONSTANTS) - 1 - CONSTANTS.index(str(name))
        return bound_var(LAMBDA + "Term", index)
    if term.op == "App" and term.args[0] == Term(op="Const", args=("id",)):
        argument = term.args[1]
        assert isinstance(argument, Term)
        return _term(argument, depth, constants)
    if term.op == "BoundVar":
        return bound_var(LAMBDA + "Term", variable_of(term)[1])
    if term.op in ("Lam",):
        (body,) = term.args
        assert isinstance(body, Term)
        return Term(op=LAMBDA + "Lam", args=(_term(body, depth + 1, constants),))
    if term.op == "Bind":
        computation, rest = term.args
        assert isinstance(computation, Term) and isinstance(rest, Term)
        return Term(
            op=LAMBDA + "Bind",
            args=(
                _term(computation, depth, constants),
                _term(rest, depth + 1, constants),
            ),
        )
    renamed = {"Ret": "Return"}.get(term.op, term.op)
    if renamed not in ("App", "Pair", "Fst", "Snd", "Return"):
        raise ValueError(f"the fixture generates no {term.op!r}")
    return Term(
        op=LAMBDA + renamed,
        args=tuple(
            _term(argument, depth, constants)
            for argument in term.args
            if isinstance(argument, Term)
        ),
    )


def _context() -> ContextValue:
    """The outer context: each constant's type, outermost first."""
    return ContextValue(
        entries=tuple(
            from_term(_type(CONSTANT_TYPES[name], TO_LIBRARY)) for name in CONSTANTS
        )
    )


@pytest.fixture(scope="module")
def system() -> JudgmentSystem:
    program: Program = load(TYPES)
    judgments = getattr(program, "judgments")
    assert isinstance(judgments, dict)
    found = judgments["Ty"]
    assert isinstance(found, JudgmentSystem)
    return found


@pytest.mark.parametrize("constants", [True, False], ids=["constants", "context"])
def test_the_judgment_infers_algorithm_w_types(
    system: JudgmentSystem, constants: bool
) -> None:
    rng = random.Random(SEED)
    context = ContextValue(entries=()) if constants else _context()
    for _ in range(120):
        term = stlc.random_term(rng, (), stlc.random_type(rng, 2), 3)
        expected = HandInference().infer(term)
        assert expected is not None
        (outputs,) = system.infer("Ty", context, _term(term, 0, constants), None)
        inferred = _type(_ground(outputs[0]), FROM_LIBRARY)
        assert canonical_type(inferred) == canonical_type(expected), term


def test_the_judgment_refuses_an_ill_typed_term(system: JudgmentSystem) -> None:
    succ = CONSTANTS.index("succ")
    c = CONSTANTS.index("c")
    top = len(CONSTANTS) - 1
    ill_typed = Term(
        op=LAMBDA + "App",
        args=(
            bound_var(LAMBDA + "Term", top - succ),
            bound_var(LAMBDA + "Term", top - c),
        ),
    )
    with pytest.raises(JudgmentFailure, match="cannot unify"):
        system.infer("Ty", _context(), ill_typed, None)
    well_typed = Term(
        op=LAMBDA + "App",
        args=(
            bound_var(LAMBDA + "Term", top - succ),
            bound_var(LAMBDA + "Term", top - CONSTANTS.index("zero")),
        ),
    )
    (outputs,) = system.infer("Ty", _context(), well_typed, None)
    assert _ground(outputs[0]) == Term(op=LAMBDA + "Base", args=("nat",))


def test_a_constant_has_the_type_it_carries_in_any_context(
    system: JudgmentSystem,
) -> None:
    nat = Term(op=LAMBDA + "Base", args=("nat",))
    succ = Term(
        op=LAMBDA + "Const",
        args=("succ", Term(op=LAMBDA + "Arrow", args=(nat, nat))),
    )
    zero = Term(op=LAMBDA + "Const", args=("zero", nat))
    applied = Term(op=LAMBDA + "App", args=(succ, zero))
    for context in (ContextValue(entries=()), _context()):
        (outputs,) = system.infer("Ty", context, applied, None)
        assert _ground(outputs[0]) == nat
    with pytest.raises(JudgmentFailure, match="cannot unify"):
        system.infer(
            "Ty",
            ContextValue(entries=()),
            Term(op=LAMBDA + "App", args=(succ, succ)),
            None,
        )
