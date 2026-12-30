"""Every stated effect law is decided when its module compiles.

``effect_law name [instance=i, operations=[...], left=l, right=r]`` claims
that ``l`` and ``r`` agree under a handler of ``i``, and
``effect_law name [interchange=[l, r]]`` that two handler installations
commute. At v0.97.0 a law that listed its handlers, and every interchange,
was taken as written when the module compiled. Each is now decided at
compile time for the handlers it is held to: a law its method checks
compiles as before, one a handler refutes is refused with the separating
assignment, and one the method cannot decide (an unsupported carrier, an
exhausted limit, sides whose rows or parameters differ) is refused unless
its options end in ``assumed``, which states it as an axiom.

The hop never adds ``assumed`` for the author, since that would turn a
claim no one has checked into one the program silently asserts. Whether a
law is decided is the compiler's verdict, so the hop reads it from the
target compiler's check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`): a file whose law
the compiler refutes or cannot decide is refused at the law, with the
compiler's finding and the remedies, before anything is written. A file
holding a law must check once migrated, since its laws are read from the
checked program. v0.97.0 refused the option ``assumed`` on a law, so no
released file writes it.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    declaration_line,
    written_start,
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)
from quivers.cli.migrations._unit import CheckedFile, FileContext

__all__: list[str] = []

_CODES = frozenset({"qiec-effect-law", "qiec-effect-interchange"})


def _keys(view: SchemaView, law: str) -> tuple[str, ...]:
    """The option keys of a law, bare options included, in written order.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    law : str
        An ``effect_law_decl``.

    Returns
    -------
    tuple[str, ...]
        Each option's key, or the bare option's text.
    """
    options = view.field(law, "options")
    if options is None:
        return ()
    keys: list[str] = []
    for entry in view.positional(options):
        key = view.field(entry, "key")
        keys.append(view.text(key if key is not None else entry))
    return tuple(keys)


def effect_laws(view: SchemaView) -> list[str]:
    """The ``effect_law`` declarations of a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    list[str]
        The declarations' vertices, in document order.
    """
    found = [
        vertex.id
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "effect_law_decl"
    ]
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


def decided_laws(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file whose effect law the compiler does not accept.

    A law the compiler refuses is told apart as undecided or not by asking
    the compiler again with ``assumed`` added to it: an undecided law then
    compiles as an axiom, while a refuted or malformed one is still refused.
    No released law is marked ``assumed``: v0.97.0 refused the option.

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
        Nothing: a law is never rewritten.

    Raises
    ------
    MigrationError
        If the compiler cannot decide an effect law of the file that is not
        marked ``assumed``, or refutes one, located at the law with the
        compiler's finding and what to write; or if a file holding a law
        does not check for another reason, so that its laws cannot be read.
    """
    laws = effect_laws(view)
    # An imported law may first be tested by a handler installed here.
    # Checking the law's own module cannot see that installation.
    installs = [
        vertex.id
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "qiec_handle_computation"
    ]
    if not laws and not (
        installs and any(view.kind(v.id) == "import_decl" for v in view.schema.vertices)
    ):
        return []
    checked = context.unit.checked(context.path)
    if checked.failure is None:
        return []
    if (
        checked.failure_code in _CODES
        and checked.failure_file is not None
        and Path(checked.failure_file).resolve() != Path(context.path).resolve()
        and installs
    ):
        line, column = line_column(view.source, min(view.span(v)[0] for v in installs))
        raise MigrationError(
            f"line {line}, column {column}: a handler in this module requires "
            f"an imported effect law to hold: {checked.failure}; correct the "
            "law or the handler. For an undecided law, review the declaration "
            "in its own module before marking it `assumed`"
        )
    if not laws:
        return []
    law = _refused_law(view, laws, checked, context.path)
    if law is None:
        line, column = line_column(view.source, view.span(laws[0])[0])
        raise MigrationError(
            f"line {line}, column {column}: the hop reads whether each effect law "
            "of the file holds from the checked program, and the program does not "
            f"check: {checked.failure}"
        )
    line, column = line_column(view.source, view.span(law)[0])
    kind = (
        "a handler interchange"
        if "interchange" in _keys(view, law)
        else "an effect law"
    )
    assumed = _assumed(view, law)
    trial = context.unit.with_sources(
        (item.path, assumed if item.path == context.path else item.source)
        for item in context.unit.files
    )
    retried = trial.checked(context.path)
    if retried.failure is None or (
        _refused_law(view, laws, retried, context.path) != law
    ):
        start = written_start(view, law)
        declaration = assumed[start:].split(b"\n", 1)[0].decode("utf-8")
        raise MigrationError(
            f"line {line}, column {column}: {kind} is now decided when its "
            "module compiles, and its method cannot decide this one: "
            f"{checked.failure}; make it a law the method decides, or state it "
            f"as an axiom by writing `{declaration}`"
        )
    raise MigrationError(
        f"line {line}, column {column}: {kind} is now decided when its module "
        "compiles, and the compiler refuses this one even when it is assumed: "
        f"{checked.failure}; `assumed` admits only a law the method cannot "
        "decide: correct the law or remove it"
    )


def _refused_law(
    view: SchemaView, laws: list[str], checked: CheckedFile, path: str
) -> str | None:
    """The law of a file a check's effect-law diagnostic is located at.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    laws : list[str]
        The file's effect laws.
    checked : CheckedFile
        The check of the file.
    path : str
        The file's path in the unit.

    Returns
    -------
    str or None
        The law's vertex, or None when the check did not refuse one of this
        file's laws.
    """
    if checked.failure_code not in _CODES or checked.failure_file is None:
        return None
    here = Path(path).resolve(strict=False)
    if Path(checked.failure_file).resolve(strict=False) != here:
        return None
    for vid in laws:
        if declaration_line(view, vid) == checked.failure_line:
            return vid
    return None


def _assumed(view: SchemaView, law: str) -> bytes:
    """The file's bytes with ``assumed`` ending one law's options.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    law : str
        The law's vertex.

    Returns
    -------
    bytes
        The bytes, the option block of the law closed by ``, assumed]``.

    Raises
    ------
    MigrationError
        If the law has no option block.
    """
    options = view.field(law, "options")
    if options is None:
        raise MigrationError("an effect law has no option block")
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

_CELL = b"""effect Cell
    read_cell : Bool
    write_cell : Bool -> Unit

instance cell : Cell

handler state for Cell : Bool -> (Bool * Bool) with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return (answer, current)
    read_cell resumes 1 =>
        resume(current)
    write_cell(v : Bool) resumes 1 =>
        resume() with (v)

handler constant for Cell : Bool -> (Bool * Bool) with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return (answer, current)
    read_cell resumes 1 =>
        resume(current)
    write_cell(v : Bool) resumes 1 =>
        resume()

define write_read(v : Bool, answers : Bool * Bool) : Bool !{cell} =
    perform cell.write_cell(v)
    let observed <- perform cell.read_cell()
    if observed then
        return answers[1]
    else
        return answers[0]

define write_immediate(v : Bool, answers : Bool * Bool) : Bool !{cell} =
    perform cell.write_cell(v)
    if v then
        return answers[1]
    else
        return answers[0]

define handled_right(v : Bool, answers : Bool * Bool, initial : Bool) : Bool * Bool !{} =
    handle cell with state(initial) in
        write_immediate(v, answers)

"""


def _law(right: str, handler: str) -> bytes:
    """``read_after_write`` of ``_CELL``, with a right side, held to one handler."""
    return (
        "effect_law read_after_write [instance=cell, operations=[write_cell, "
        f"read_cell], left=write_read, right={right}, handlers=[{handler}]]\n"
    ).encode()


FEATURE = Feature(
    name="effect_law_decisions",
    handles=(
        "qiec-effect-law",
        "qiec-effect-interchange",
    ),
    unit_collectors=(decided_laws,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="decided-law",
            source=_CELL + _law("write_immediate", "state"),
        ),
        IdentityProbe(
            name="decided-interchange",
            source=_EXAMPLE
            + b"\neffect_law independent_cells [interchange=[cells_lr, cells_rl]]\n",
        ),
    ),
    cuts=(
        Cut(
            name="undecided-law",
            source=_CELL + _law("handled_right", "state"),
            line=42,
            column=1,
            replacement=(
                "effect_law read_after_write [instance=cell, operations=[write_cell, "
                "read_cell], left=write_read, right=handled_right, handlers=[state], "
                "assumed]"
            ),
        ),
        Cut(
            name="refuted-law",
            source=_CELL + _law("write_immediate", "constant"),
            line=42,
            column=1,
            replacement="correct the law or remove it",
        ),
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
            replacement="correct the law or remove it",
        ),
    ),
)
