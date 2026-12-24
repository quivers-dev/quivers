"""A declared handler interchange is decided when its module compiles.

``effect_law name [interchange=[l, r]]`` claims that the computations
``l`` and ``r`` agree under every handler. At v0.97.0 the claim was taken
as written; it is now decided at compile time by the finite method at its
default bounds, like every other stated effect law. A claim the method
checks compiles as before. A claim the method refutes is refused with the
separating assignment, and one it cannot decide (an unsupported carrier,
an exhausted limit, sides that change a handler installation) is refused
unless its options end in ``assumed``, which states it as an axiom.

The hop never adds ``assumed`` for the author, since that would turn a
claim no one has checked into one the program silently asserts. Whether a
claim is decided is the compiler's verdict, so the hop reads it from the
target compiler's check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`): a file whose
claim the compiler refutes or cannot decide is refused at the claim, with
the compiler's finding and the two remedies, before anything is written.
A file holding an interchange claim must check once migrated, since its
claims are read from the checked program. The value ``assumed`` is new on
an interchange and collides with no name a released file could write.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)
from quivers.cli.migrations._unit import CheckedFile, FileContext, MigrationUnit

__all__: list[str] = []

_CODE = "qiec-effect-interchange"


def interchange_claims(view: SchemaView) -> list[str]:
    """The ``effect_law`` declarations of a file that claim an interchange.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    list[str]
        The declarations' vertices, in document order.
    """
    found: list[str] = []
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "effect_law_decl":
            continue
        options = view.field(vertex.id, "options")
        if options is None:
            continue
        for entry in view.positional(options):
            if view.kind(entry) != "option_entry":
                continue
            key = view.field(entry, "key")
            if key is not None and view.text(key) == "interchange":
                found.append(vertex.id)
                break
    return sorted(found, key=view.span)


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file: none, since it refuses.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Zero.
    """
    del view
    return 0


def decided_claims(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file whose interchange claim the compiler does not accept.

    A claim the compiler refuses is told apart as undecided or not by
    asking the compiler again with ``assumed`` added to it: an undecided
    claim then compiles as an axiom, while a refuted or malformed one is
    still refused.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.

    Returns
    -------
    list[Edit]
        Nothing: a claim is never rewritten.

    Raises
    ------
    MigrationError
        If the compiler cannot decide an interchange claim of the file that
        is not marked ``assumed``, or refutes one, located at the claim with
        the compiler's finding and what to write; or if a file holding a
        claim does not check for another reason, so that its claims cannot
        be read.
    """
    claims = interchange_claims(view)
    if not claims:
        return []
    checked = context.unit.checked(context.path)
    if checked.failure is None:
        return []
    claim = _refused_claim(view, claims, checked, context.path)
    if claim is None:
        line, column = line_column(view.source, view.span(claims[0])[0])
        raise MigrationError(
            f"line {line}, column {column}: the hop reads whether each interchange "
            "claim of the file holds from the checked program, and the program "
            f"does not check: {checked.failure}"
        )
    line, column = line_column(view.source, view.span(claim)[0])
    assumed = _assumed(view, claim)
    trial = MigrationUnit.of(
        (item.path, assumed if item.path == context.path else item.source)
        for item in context.unit.files
    )
    retried = trial.checked(context.path)
    if retried.failure is not None and (
        _refused_claim(view, claims, retried, context.path) == claim
    ):
        raise MigrationError(
            f"line {line}, column {column}: an interchange claim is now decided "
            "when its module compiles, and the compiler refuses this one even "
            f"when it is assumed: {checked.failure}; `assumed` admits only a "
            "claim the method cannot decide: correct the claim or remove it"
        )
    start = view.span(claim)[0]
    declaration = assumed[start:].split(b"\n", 1)[0].decode("utf-8")
    raise MigrationError(
        f"line {line}, column {column}: an interchange claim is now decided when "
        "its module compiles, and the finite method cannot decide this one: "
        f"{checked.failure}; make it a claim the method decides, or state it as "
        f"an axiom by writing `{declaration}`"
    )


def _refused_claim(
    view: SchemaView, claims: list[str], checked: CheckedFile, path: str
) -> str | None:
    """The claim of a file a check's interchange diagnostic is located at.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    claims : list[str]
        The file's interchange claims.
    checked : CheckedFile
        The check of the file.
    path : str
        The file's path in the unit.

    Returns
    -------
    str or None
        The claim's vertex, or None when the check did not refuse one of
        this file's claims.
    """
    if checked.failure_code != _CODE or checked.failure_file is None:
        return None
    here = Path(path).resolve(strict=False)
    if Path(checked.failure_file).resolve(strict=False) != here:
        return None
    for vid in claims:
        if line_column(view.source, view.span(vid)[0])[0] == checked.failure_line:
            return vid
    return None


def _assumed(view: SchemaView, claim: str) -> bytes:
    """The file's bytes with ``assumed`` ending one claim's options.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    claim : str
        The claim's vertex.

    Returns
    -------
    bytes
        The bytes, the option block of the claim closed by ``, assumed]``.

    Raises
    ------
    MigrationError
        If the claim has no option block.
    """
    options = view.field(claim, "options")
    if options is None:
        raise MigrationError("an interchange claim has no option block")
    end = view.span(options)[1]
    return view.source[: end - 1] + b", assumed" + view.source[end - 1 :]


_EXAMPLE = b"""effect Cell
    get : Bool
    put : Bool -> Unit

instance left_cell : Cell
instance right_cell : Cell

effect Choice
    pick : Bool

instance choice : Choice

handler state for Cell : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return v =>
        return v
    get resumes 1 =>
        resume(current)
    put(v : Bool) resumes 1 =>
        resume(unit) with (v)

handler some for Choice : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return v =>
        return v
    pick resumes omega =>
        let a <- resume(true)
        let b <- resume(false)
        if a then
            return true
        else
            return b

define two_cells(new : Bool) : Bool !{left_cell, right_cell} =
    let old <- perform right_cell.get()
    perform left_cell.put(new)
    let current <- perform left_cell.get()
    perform right_cell.put(current)
    let check <- perform right_cell.get()
    if old then
        return check
    else
        if check then
            return false
        else
            return true

define cells_lr(a : Bool, b : Bool, new : Bool) : Bool !{} =
    handle left_cell with state(a) in
        handle right_cell with state(b) in
            two_cells(new)

define cells_rl(a : Bool, b : Bool, new : Bool) : Bool !{} =
    handle right_cell with state(b) in
        handle left_cell with state(a) in
            two_cells(new)

define cell_choice() : Bool !{left_cell, choice} =
    let positive <- perform choice.pick()
    if positive then
        perform left_cell.put(true)
        return false
    else
        perform left_cell.get()

define state_first(initial : Bool) : Bool !{} =
    handle left_cell with state(initial) in
        handle choice with some in
            cell_choice()

define choice_first(initial : Bool) : Bool !{} =
    handle choice with some in
        handle left_cell with state(initial) in
            cell_choice()
"""
_INSTALLED_AT_B = _EXAMPLE.replace(
    b"    handle right_cell with state(b) in\n        handle left_cell with state(a)",
    b"    handle right_cell with state(b) in\n        handle left_cell with state(b)",
)

FEATURE = Feature(
    name="interchange_claims",
    unit_collectors=(decided_claims,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="decided-interchange",
            source=_EXAMPLE
            + b"\neffect_law independent_cells [interchange=[cells_lr, cells_rl]]\n",
        ),
    ),
    cuts=(
        Cut(
            name="undecided-interchange",
            source=_INSTALLED_AT_B
            + b"\neffect_law independent_cells [interchange=[cells_lr, cells_rl]]\n",
            line=74,
            column=1,
            replacement=(
                "effect_law independent_cells [interchange=[cells_lr, cells_rl], "
                "assumed]"
            ),
        ),
        Cut(
            name="refuted-interchange",
            source=_EXAMPLE
            + b"\neffect_law state_choice [interchange=[state_first, choice_first]]\n",
            line=74,
            column=1,
            replacement="correct the claim or remove it",
        ),
    ),
)
