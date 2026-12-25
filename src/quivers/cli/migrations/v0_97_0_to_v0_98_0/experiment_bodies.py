"""An experiment is declared at the top level of a file.

v0.97.0 accepted an experiment in the body of a module or a signature and
discarded it: no command listed it or ran it. It is now refused where it
is written. No rewrite is chosen for the author, since an experiment moved
to the top level would run for the first time, and the names it reads there
are not the names of the body, so the hop refuses the file at the
experiment. An experiment at the top level migrates unchanged.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)

__all__: list[str] = []

_PROGRAM = b"""object Obs : FinSet 4

object Values : Real 1

export program level() : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

"""


def _refuse_experiments(view: SchemaView, vid: str) -> list[Edit]:
    """Refuse a module or signature whose body declares an experiment.

    Parameters
    ----------
    view : SchemaView
        The v0.97.0 parse of the file.
    vid : str
        A module or signature declaration.

    Returns
    -------
    list[Edit]
        Nothing: a body without an experiment is unchanged.

    Raises
    ------
    MigrationError
        If the body declares an experiment, located at it.
    """
    for child in (*view.fields(vid, "body"), *view.fields(vid, "items")):
        if view.kind(child) != "experiment_decl":
            continue
        line, column = line_column(view.source, view.span(child)[0])
        name = view.field(child, "name")
        written = "" if name is None else f" {view.text(name)!r}"
        owner = "module" if view.kind(vid) == "module_decl" else "signature"
        raise MigrationError(
            f"line {line}, column {column}: experiment{written} is declared in the "
            f"body of a {owner}, where it was read and never run, and is now "
            "refused; declare it at the top level of the file, naming what it "
            "reads from there, or remove it"
        )
    return []


FEATURE = Feature(
    name="experiment_bodies",
    vertex_collectors={
        "module_decl": _refuse_experiments,
        "signature_decl": _refuse_experiments,
    },
    probes=(
        IdentityProbe(
            name="experiment-at-the-top-level",
            source=_PROGRAM
            + b"""experiment prior
    program level
    infer sample
    seed 1
""",
        ),
    ),
    cuts=(
        Cut(
            name="experiment-in-a-module",
            source=_PROGRAM
            + b"""module Runs
    object A : FinSet 2
    experiment prior
        program level
        infer sample
        seed 1
""",
            line=12,
            column=5,
            replacement="declare it at the top level of the file",
        ),
        Cut(
            name="experiment-in-a-signature",
            source=_PROGRAM
            + b"""signature Runs
    family T : Type
    experiment prior
        program level
        infer sample
        seed 1
""",
            line=12,
            column=5,
            replacement="declare it at the top level of the file",
        ),
    ),
)
