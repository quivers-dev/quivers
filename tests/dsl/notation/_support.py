"""Shared fixtures for the notation tests: the lambda notation and term builders."""

from __future__ import annotations

import random
from pathlib import Path

from quivers.dsl import parse
from quivers.dsl.notation import NotationTable, print_term
from quivers.dsl.notation.elaborate import NotationProgram, notation_program, quote
from quivers.structural.signature import Term, bound_var

LAMBDA_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "notation" / "lambda.qvr"
)
"""The lambda calculus and its notation, as a module."""

LAMBDA_SOURCE = LAMBDA_PATH.read_text(encoding="utf-8")

ACTIVE = ("LambdaNotation",)


def lambda_program(extra: str = "") -> NotationProgram:
    """The notations and signature of the lambda module, plus extra source.

    Parameters
    ----------
    extra : str
        Declarations appended to the module.

    Returns
    -------
    NotationProgram
        Its notations and signatures.
    """
    return notation_program(
        parse(LAMBDA_SOURCE + "\n" + extra).statements, file="lambda.qvr"
    )


def table(program: NotationProgram, active: tuple[str, ...] = ACTIVE) -> NotationTable:
    """The table of the given active notations.

    Parameters
    ----------
    program : NotationProgram
        The program.
    active : tuple[str, ...]
        The active notations.

    Returns
    -------
    NotationTable
        The table.
    """
    return program.table(active, file="lambda.qvr", line=0, col=0)


def read(program: NotationProgram, text: str, active: tuple[str, ...] = ACTIVE) -> Term:
    """The de Bruijn term a closed quotation means.

    Parameters
    ----------
    program : NotationProgram
        The program.
    text : str
        The quotation's contents.
    active : tuple[str, ...]
        The active notations.

    Returns
    -------
    Term
        The term.
    """
    return quote(program, active, text).term()


def show(program: NotationProgram, term: Term, active: tuple[str, ...] = ACTIVE) -> str:
    """A closed term of sort ``Term`` printed in the active notations.

    Parameters
    ----------
    program : NotationProgram
        The program.
    term : Term
        The term.
    active : tuple[str, ...]
        The active notations.

    Returns
    -------
    str
        The text.
    """
    return print_term(term, table(program, active), "Lambda", "Term")


def T(op: str, *args: Term | str) -> Term:  # noqa: N802
    """A term of the lambda signature.

    Parameters
    ----------
    op : str
        The constructor.
    *args : Term | str
        Its arguments.

    Returns
    -------
    Term
        The term.
    """
    return Term(op=op, args=tuple(args))


def V(index: int) -> Term:
    """A variable of the object language's terms.

    Parameters
    ----------
    index : int
        Its de Bruijn index.

    Returns
    -------
    Term
        The variable.
    """
    return bound_var("Term", index)


"""A de Bruijn variable."""


def random_term(rng: random.Random, depth: int, scope: int) -> Term:
    """A seeded random term of the lambda signature in a scope.

    Parameters
    ----------
    rng : random.Random
        The generator.
    depth : int
        The remaining depth.
    scope : int
        How many variables are bound around it.

    Returns
    -------
    Term
        A term whose free variables are below ``scope``.
    """
    leaves = ["const"] + (["var"] * 3 if scope else [])
    if depth == 0:
        choice = rng.choice(leaves)
    else:
        choice = rng.choice(
            leaves + ["lam", "app", "app", "let", "pair", "fst", "snd", "ret", "bind"]
        )
    if choice == "var":
        return V(rng.randrange(scope))
    if choice == "const":
        return T("Const", rng.choice(["c", "d", "zero"]))
    below = depth - 1
    if choice == "lam":
        return T("Lam", random_term(rng, below, scope + 1))
    if choice == "app":
        return T("App", random_term(rng, below, scope), random_term(rng, below, scope))
    if choice == "let":
        return T(
            "Let", random_term(rng, below, scope), random_term(rng, below, scope + 1)
        )
    if choice == "pair":
        return T("Pair", random_term(rng, below, scope), random_term(rng, below, scope))
    if choice == "fst":
        return T("Fst", random_term(rng, below, scope))
    if choice == "snd":
        return T("Snd", random_term(rng, below, scope))
    if choice == "ret":
        return T("Ret", random_term(rng, below, scope))
    return T("Bind", random_term(rng, below, scope), random_term(rng, below, scope + 1))
