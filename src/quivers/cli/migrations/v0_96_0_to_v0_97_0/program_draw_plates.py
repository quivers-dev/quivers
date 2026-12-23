"""A draw from a program takes no plate or axis annotation.

The grammar is unchanged. ``let xs : A <- program sub(...)`` parses at both
revisions. A draw from a program runs the program once, inlined, so a plate
over ``A``, which would mean ``A`` independent runs, is not what it
computes. At v0.96.0 the annotation was accepted and ignored, and ``xs`` was
one run; the working compiler refuses it at the step, naming the
``traverse`` that draws independent runs.

Deleting the annotation would keep the released reading, one run, but an
author who wrote a plate meant independent runs, and the file computed
something else; the two readings differ, and the hop cannot tell which the
file needs. It refuses the annotation at its position, naming the
unannotated draw that keeps the released result and the ``traverse`` that
draws the runs the annotation describes. A draw from a distribution, which a
plate does repeat, keeps its annotation. A search of the repository corpus,
its fenced documentation blocks and test sources, and the package
workspaces found no annotated draw from a program.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal

__all__: list[str] = []


def _replacement(binder: str, program: str) -> str:
    """The two draws the author chooses between.

    Parameters
    ----------
    binder : str
        The draw's binder as written.
    program : str
        The program drawn from.

    Returns
    -------
    str
        The replacement text of the refusal.
    """
    return (
        f"`let {binder} <- program {program}(...)` for the one run the released "
        f"file computed, or `let {binder} <- traverse(for i : Fin n. i, i -> "
        f"{program}(...))` for independent runs"
    )


def _refuse_plated_program_draw(view: SchemaView, vid: str) -> list[Edit]:
    """Refuse an annotation on a draw from a program.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``sample_step``.

    Returns
    -------
    list[Edit]
        Nothing, when the step draws from a distribution or carries no
        annotation.

    Raises
    ------
    MigrationError
        At the annotation of a draw from a program.
    """
    operation = view.field(vid, "operation")
    index = view.field(vid, "index")
    if operation is None or index is None or view.text(operation) != "program":
        return []
    binder = view.field(vid, "vars")
    program = view.field(vid, "morphism")
    binder_text = view.text(binder) if binder is not None else "xs"
    program_text = view.text(program) if program is not None else "sub"
    raise refusal(
        view,
        view.span(index)[0],
        f"a draw from the program {program_text!r} runs it once and was read "
        "as one run whatever its annotation",
        _replacement(binder_text, program_text),
    )


_PROGRAMS = b"""object Item : FinSet 3
object R : Real 1

program sub : R -> R
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

"""

FEATURE = Feature(
    name="program_draw_plates",
    vertex_collectors={"sample_step": _refuse_plated_program_draw},
    probes=(
        IdentityProbe(
            name="plain-program-draw-and-plated-distribution",
            source=_PROGRAMS
            + b"""program top : R -> R
    let ys <- program sub(x)
    let w : Item <- sample Normal(loc=0.0, scale=1.0)
    return ys
""",
        ),
    ),
    cuts=(
        Cut(
            name="plated-program-draw",
            source=_PROGRAMS
            + b"""program top : R -> R
    let xs : Item <- program sub(x)
    return xs
""",
            line=9,
            column=14,
            replacement=_replacement("xs", "sub"),
        ),
    ),
)
