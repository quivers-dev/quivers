"""A static binder read as the value it denotes.

The grammar is unchanged. In ``define position[d : Dir]() : Int = int(d)``
the static binder ``d`` of the finite index sort ``Dir``, read as a value,
is the element of ``Dir`` that the static argument names, and a binder
``n`` of sort ``Nat`` is the ``Int`` it counts, in a computation's body and
in a program's. v0.97.0 bound no value to either: a body that read one was
refused as an unbound local, so no released body changes, with one
exception. Where a family has a constructor, or an object a symbol, of the binder's name,
v0.97.0 read the constructor, and the working compiler reads the binder,
the innermost declaration of the name. The checker accepts both readings
in a position any finite type serves, such as ``int(d)``, so the change
would be silent there.

The hop refuses the file at such a use. A tensor kernel's option, ``inner``
in ``unflatten(y, inner=m)``, is a static term and was read as one, so a
binder written there is no such use. In a released file that checks,
every other use of the binder's name as a value that no local binding captures
is one, since the name had no other value, so the hop needs only the
file's scopes: a value parameter, a ``let``, a tabulation or reduction
binder, a lambda parameter and a case pattern of the same name capture the
uses in their bodies, and a program's step captures them in the steps
after it. Renaming the static binder keeps the released
reading.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal
from quivers.qiec.kernels import TENSOR_KERNELS

__all__: list[str] = []

_BINDING_FIELDS = ("binder", "binders", "parameters", "param", "pattern")
"""The fields in which a construct names what its body binds."""

_BODY_FIELDS = frozenset({"body", "then"})
"""The fields a construct's bindings scope over."""

_NAMED_BINDERS = frozenset(
    {
        "qiec_value_parameter",
        "qiec_local_binding",
        "qiec_name_pattern",
        "let_axis_binder",
    }
)
"""The vertices that bind the local their ``name`` field writes."""


_VALUED_SORTS = {
    "computation_decl": frozenset({"qiec_user_index_sort", "qiec_nat_sort"}),
    "program_decl": frozenset({"qiec_nat_sort"}),
}
"""The sorts whose static binders have a value in each declaration's body."""

_STEP_NAMES = ("name", "vars", "var")
"""The fields in which a program's step writes the names it binds."""


def _static_names(view: SchemaView, declaration: str) -> frozenset[str]:
    """The names a declaration's telescope binds to a term with a value.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    declaration : str
        A ``computation_decl`` or a ``program_decl``.

    Returns
    -------
    frozenset[str]
        The names.
    """
    names: set[str] = set()
    sorts = _VALUED_SORTS[view.kind(declaration)]
    for entry in view.fields(declaration, "binders"):
        for binder in view.fields(entry, "binders") or (entry,):
            sort = view.field(binder, "sort")
            if view.kind(binder) != "qiec_index_binder" or sort is None:
                continue
            name = view.field(binder, "name")
            if name is not None and any(
                view.kind(child) in sorts for child in view.outgoing_vids(sort)
            ):
                names.add(view.text(name))
    return frozenset(names)


def _bound_by(view: SchemaView, vid: str) -> frozenset[str]:
    """The locals a binding vertex binds.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        A vertex in a binding field.

    Returns
    -------
    frozenset[str]
        The names: the vertex itself, for a bare identifier, or the name of
        every binder under it.
    """
    if view.kind(vid) == "identifier":
        return frozenset({view.text(vid)})
    names: set[str] = set()
    pending = [vid]
    while pending:
        item = pending.pop()
        if view.kind(item) in _NAMED_BINDERS:
            name = view.field(item, "name")
            if name is not None:
                names.add(view.text(name))
        pending.extend(view.outgoing_vids(item))
    return frozenset(names)


def _kernel_settings(view: SchemaView, call: str) -> frozenset[str]:
    """The arguments of a call that set a tensor kernel's static options.

    Parameters
    ----------
    view : SchemaView
        The parse.
    call : str
        A ``let_call``.

    Returns
    -------
    frozenset[str]
        The arguments. An option such as ``inner`` in ``unflatten(y, inner=m)``
        is a static term, so a binder in it is read as the size it is.
    """
    function = view.field(call, "func")
    kernel = None if function is None else TENSOR_KERNELS.get(view.text(function))
    if kernel is None:
        return frozenset()
    options = {option.name for option in kernel.options}
    return frozenset(
        argument
        for argument in view.fields(call, "args")
        for name in view.fields(argument, "name")
        if view.kind(argument) == "let_named_argument" and view.text(name) in options
    )


def _first_use(view: SchemaView, vid: str, names: frozenset[str]) -> str | None:
    """The first value use of a name that no local binding captures.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The vertex to search.
    names : frozenset[str]
        The static names still visible at it.

    Returns
    -------
    str or None
        The use, or None when there is none.
    """
    if not names:
        return None
    if view.kind(vid) == "let_var":
        return vid if view.text(vid) in names else None
    if view.kind(vid) == "let_call":
        settings = _kernel_settings(view, vid)
    else:
        settings = frozenset()
    bound = frozenset(
        name
        for field in _BINDING_FIELDS
        for binding in view.fields(vid, field)
        for name in _bound_by(view, binding)
    )
    body = {item for field in _BODY_FIELDS for item in view.fields(vid, field)}
    for child in view.outgoing_vids(vid):
        if child in settings:
            continue
        found = _first_use(view, child, names - bound if child in body else names)
        if found is not None:
            return found
    return None


def _first_step_use(
    view: SchemaView, steps: tuple[str, ...], names: frozenset[str]
) -> str | None:
    """The first value use of a name among a program's steps.

    Parameters
    ----------
    view : SchemaView
        The parse.
    steps : tuple[str, ...]
        The steps, in order.
    names : frozenset[str]
        The static names visible at the first.

    Returns
    -------
    str or None
        The use, or None when there is none. A step's own names capture the
        uses in the steps after it, and a block's in its body.
    """
    for step in steps:
        bound = frozenset(
            view.text(item)
            for field in _STEP_NAMES
            for named in view.fields(step, field)
            for item in _identifiers(view, named)
        )
        scope = tuple(view.fields(step, "scope"))
        for child in view.outgoing_vids(step):
            if child in scope:
                continue
            found = _first_use(view, child, names)
            if found is not None:
                return found
        found = _first_step_use(view, scope, names - bound)
        if found is not None:
            return found
        names -= bound
    return None


def _identifiers(view: SchemaView, vid: str) -> tuple[str, ...]:
    """Every identifier at or under a vertex.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The vertex.

    Returns
    -------
    tuple[str, ...]
        The identifier vertices.
    """
    if view.kind(vid) == "identifier":
        return (vid,)
    return tuple(
        item for child in view.outgoing_vids(vid) for item in _identifiers(view, child)
    )


def refuse_captured_constructors(view: SchemaView) -> list[Edit]:
    """Refuse a value use of a static binder's name.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    list[Edit]
        Nothing: the use is never rewritten.

    Raises
    ------
    MigrationError
        At the first such use, which v0.97.0 read as a constructor.
    """
    for declaration in view.top_level_decls():
        if view.kind(declaration) not in _VALUED_SORTS:
            continue
        names = _static_names(view, declaration)
        if view.kind(declaration) == "computation_decl":
            use = _first_use(view, declaration, names)
        else:
            parameters = frozenset(
                name
                for binding in view.fields(declaration, "parameters")
                for name in _bound_by(view, binding)
            )
            steps = tuple(view.fields(declaration, "steps"))
            use = _first_step_use(view, steps, names - parameters)
        if use is not None:
            name = view.text(use)
            raise refusal(
                view,
                view.span(use)[0],
                f"{name!r} is a constructor here at v0.97.0, and now the value "
                f"the static binder {name!r} of this declaration denotes",
                "the static binder under another name",
            )
    return []


_CAPTURED = b"""index Dir = Fwd | Bwd

family Mode : Type
    constructor Rev : Mode
    constructor e : Mode

define pick[e : Dir]() : Int !{} =
    return int(e)
"""

_COUNTED = b"""family Mode : Type
    constructor Rev : Mode
    constructor e : Mode

object Row : FinSet 1
object Out : Real 1

program part[e : Nat] : Row -> Out
    let k = real(int(e))
    observe y : Row <- Normal(loc=k, scale=1.0)
    return y
"""

_LOCALS = b"""index Dir = Fwd | Bwd

family Box(d : Dir) : Type
    constructor Shut : Box(Fwd)

define tag[d : Dir](b : Box(d), x : Real[Dir]) : Real !{} =
    let total = sum over d : Dir. x[d]
    return total

define keep[d : Dir](d : Real) : Real !{} =
    let e = d + 1.0
    return e

define again[d : Dir](b : Box(d), x : Real[Dir]) : Real !{} =
    let r <- tag[d](b, x)
    let d = r + 1.0
    return d

define split[n : Nat, m : Nat](y : Real[Fin nat_mul(n, m)]) : Real[Fin n, Fin m] !{} =
    return unflatten(y, inner=m)
"""


FEATURE = Feature(
    name="static_index_elements",
    file_collectors=(refuse_captured_constructors,),
    probes=(IdentityProbe(name="static-positions-and-locals", source=_LOCALS),),
    cuts=(
        Cut(
            name="constructor-under-a-static-binder",
            source=_CAPTURED,
            line=8,
            column=16,
            replacement="the static binder under another name",
        ),
        Cut(
            name="constructor-under-a-static-count",
            source=_COUNTED,
            line=9,
            column=22,
            replacement="the static binder under another name",
        ),
    ),
)
