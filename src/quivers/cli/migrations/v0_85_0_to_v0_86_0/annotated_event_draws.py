"""State the released event of an annotated draw whose arguments fix it.

Released, an annotation on a draw of an event family (``Dirichlet``,
``MultivariateNormal``, ``Wishart``, ...) whose arguments fix the event
named the variate's own axes when the event had the annotated object's
extent, and the plate its draws repeat over otherwise: with ``Dim`` of
extent 2, ``let s : Dim <- sample Wishart(df=4.0, covariance_matrix=[[1.0,
0.5], [0.5, 1.25]])`` drew one ``2 x 2`` matrix over ``Dim``. The working
reading makes the annotation the plate whenever the arguments written as
tensors fix the event, whatever its extent: the same draw is one matrix per
element of ``Dim``. The hop keeps the released reading by stating the event
as the draw's ``over`` axes, which the annotation then restates:
``[over=[Dim, Dim]]`` for a matrix family, ``[over=K]`` for a vector family.

A draw is rewritten when it annotates one declared object, draws a family
whose arguments fix its event, writes no ``over`` or ``iid_over`` option,
and the event its arguments fix has the annotated object's extent along
every event axis. An argument's extent is read as the elaborator reads it:
a list's from its nesting, a parameter's from its declared type, and a
``let`` bound to a list from that list. A single literal is spread over
the annotated axis and a name the program does not bind is a data input
the draw types, so neither fixes the event. A draw whose event depends on
a binding the hop cannot read, or whose annotation names an object without
a declared extent, is refused with the ``over`` to write.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers._family_schemas import PARAMETER_ALIASES
from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    refusal,
)
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.family_shapes import match_family_shapes
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral, IndexTerm

_STEPS = frozenset({"sample_step", "observe_step"})
"""The draws an annotation and a family's arguments meet in."""

_BINDING_STEPS = frozenset({"sample_step", "observe_step", "call_step"})
"""The steps that bind their ``vars`` to a value the hop does not type."""


class _Unread(Exception):
    """An argument whose extent depends on a binding the hop cannot read."""


def _children(view: SchemaView, vid: str, kind: str) -> list[str]:
    """The children of a vertex with one rule kind.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The parent.
    kind : str
        The rule.

    Returns
    -------
    list[str]
        The matching children, in document order.
    """
    return [child for child in view.outgoing_vids(vid) if view.kind(child) == kind]


def _declaration(view: SchemaView, statement: str) -> str:
    """Unwrap a declaration's export or implicit-module wrapper."""
    while view.kind(statement) in {"exported_decl", "implicit_decl"}:
        declaration = view.field(statement, "declaration")
        if declaration is None:
            return statement
        statement = declaration

    return statement


def _extents(
    view: SchemaView, declarations: tuple[str, ...], enclosing: dict[str, int]
) -> dict[str, int]:
    """The literal finite extents visible inside a lexical module region.

    Parameters
    ----------
    view : SchemaView
        The parse.
    declarations : tuple[str, ...]
        The declarations in the region, with visibility wrappers removed.
    enclosing : dict[str, int]
        Literal finite extents inherited from the enclosing region.

    Returns
    -------
    dict[str, int]
        Extents of visible finite objects with a known cardinality, by
        name. A declaration in this region hides an outer one of the same
        name, even when it does not state an extent.
    """
    extents = dict(enclosing)
    for vid in declarations:
        if view.kind(vid) != "object_decl":
            continue

        body = view.field(vid, "value")
        size = None
        if body is not None:
            if view.kind(body) == "enum_set_literal":
                size = len(view.fields(body, "elements"))
            elif view.kind(body) == "discrete_constructor":
                cardinality = view.field(body, "cardinality")
                if cardinality is not None and view.kind(cardinality) == "integer":
                    size = int(view.text(cardinality))

        for named in view.fields(vid, "names"):
            name = view.text(named)
            if size is None:
                extents.pop(name, None)
            else:
                extents[name] = size

    return extents


def _list_shape(view: SchemaView, vid: str) -> tuple[int, ...]:
    """The shape of a list literal, from its nesting.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        A ``list_arg`` or ``let_list``.

    Returns
    -------
    tuple[int, ...]
        Its length, then its first entry's shape when that is a list.
    """
    items = view.outgoing_vids(vid)
    if items and view.kind(items[0]) in ("list_arg", "let_list"):
        return (len(items), *_list_shape(view, items[0]))
    return (len(items),)


def _type_shape(
    view: SchemaView, vid: str, extents: dict[str, int]
) -> tuple[int, ...] | None:
    """The shape a declared tensor type gives a parameter.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The parameter's type.
    extents : dict[str, int]
        The file's object extents.

    Returns
    -------
    tuple[int, ...] or None
        One extent per static argument, or None when an axis has no
        extent the file states.
    """
    if view.kind(vid) != "qiec_type_application":
        return ()
    shape: list[int] = []
    for argument in _children(view, vid, "qiec_static_argument"):
        (axis,) = view.outgoing_vids(argument)
        if view.kind(axis) == "qiec_fin_type":
            (size,) = view.outgoing_vids(axis)
            if view.kind(size) == "qiec_index_literal":
                shape.append(int(view.text(size)))
            elif view.kind(size) == "qiec_index_name" and view.text(size) in extents:
                shape.append(extents[view.text(size)])
            else:
                return None
        elif view.kind(axis) == "qiec_type_name" and view.text(axis) in extents:
            shape.append(extents[view.text(axis)])
        else:
            return None
    return tuple(shape)


def _descendants(view: SchemaView, vid: str) -> Iterator[str]:
    """Every vertex below a vertex, in document order.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The root.

    Yields
    ------
    str
        Each vertex below the root.
    """
    stack = list(reversed(view.outgoing_vids(vid)))
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(view.outgoing_vids(current)))


def _bound_names(view: SchemaView, step: str) -> set[str]:
    """The names a draw, a call, or a marginalization binds.

    Parameters
    ----------
    view : SchemaView
        The parse.
    step : str
        The step.

    Returns
    -------
    set[str]
        Its bound variables.
    """
    names: set[str] = set()
    for var in view.fields(step, "vars") + view.fields(step, "var"):
        if view.kind(var) == "var_tuple":
            names.update(view.text(item) for item in _children(view, var, "identifier"))
        else:
            names.add(view.text(var))
    return names


def _binding_shape(
    view: SchemaView,
    program: str,
    step: str,
    name: str,
    extents: dict[str, int],
) -> tuple[int, ...] | None:
    """The shape of a name an argument reads, as the program binds it.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        The enclosing program declaration.
    step : str
        The draw reading the name.
    name : str
        The name.
    extents : dict[str, int]
        The file's object extents.

    Returns
    -------
    tuple[int, ...] or None
        The shape, or None when the program does not bind the name, which
        makes it a data input the draw itself types, or binds it as a
        parameter whose type has a symbolic extent, which fixes no
        literal event.

    Raises
    ------
    _Unread
        If the program binds the name to a value whose shape the hop
        cannot read.
    """
    found: tuple[int, ...] | None = None
    bound = symbolic = False
    for parameter in _children(view, program, "qiec_value_parameter"):
        label, *rest = view.outgoing_vids(parameter)
        if view.text(label) == name:
            bound = True
            found = _type_shape(view, rest[0], extents) if rest else None
            symbolic = bool(rest) and found is None
    start = view.span(step)[0]
    for child in _descendants(view, program):
        if view.span(child)[0] >= start:
            continue
        kind = view.kind(child)
        if kind == "let_step":
            label, value = view.outgoing_vids(child)[:2]
            if view.text(label) == name:
                bound, symbolic = True, False
                found = (
                    _list_shape(view, value) if view.kind(value) == "let_list" else None
                )
        elif kind in _BINDING_STEPS or kind == "marginalize_step":
            if name in _bound_names(view, child):
                bound, symbolic, found = True, False, None
    if bound and found is None and not symbolic:
        raise _Unread(name)
    return found


def _argument_shape(
    view: SchemaView,
    program: str,
    step: str,
    value: str,
    extents: dict[str, int],
) -> tuple[int, ...] | None:
    """The shape an argument carries on its own, if it carries one.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        The enclosing program declaration.
    step : str
        The draw.
    value : str
        The argument's value.
    extents : dict[str, int]
        The file's object extents.

    Returns
    -------
    tuple[int, ...] or None
        The shape of a list or a bound name; None for a literal, which
        the draw spreads, and for a data input, which the draw types.

    Raises
    ------
    _Unread
        If the argument reads a binding or an index whose shape the hop
        cannot read.
    """
    kind = view.kind(value)
    if kind == "list_arg":
        return _list_shape(view, value)
    if kind == "identifier":
        return _binding_shape(view, program, step, view.text(value), extents)
    if kind == "signed_number":
        return None
    raise _Unread(view.text(value))


def _event(
    record: DistributionFamily, shapes: dict[str, tuple[int, ...]]
) -> tuple[int, ...] | None:
    """The event the arguments' own shapes fix, as the elaborator solves it.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    shapes : dict[str, tuple[int, ...]]
        Each argument's shape, by parameter.

    Returns
    -------
    tuple[int, ...] or None
        The event's extents, or None when the arguments leave it open.
    """
    ranks = {parameter.name: parameter.rank for parameter in record.parameters}
    actual: dict[str, tuple[IndexTerm, ...]] = {
        name: tuple(
            IndexLiteral(value=size, sort=NAT) for size in shape[len(shape) - rank :]
        )
        for name, shape in shapes.items()
        if (rank := ranks.get(name, 0)) and len(shape) >= rank
    }
    try:
        natural = match_family_shapes(record.effective_shape_signature, actual)
    except ValueError:
        return None
    sizes: list[int] = []
    for term in natural:
        if not isinstance(term, IndexLiteral):
            return None
        sizes.append(int(term.value))
    return tuple(sizes)


def _option_keys(view: SchemaView, block: str | None) -> set[str]:
    """The keys an option block writes.

    Parameters
    ----------
    view : SchemaView
        The parse.
    block : str or None
        The block.

    Returns
    -------
    set[str]
        The keys.
    """
    if block is None:
        return set()
    return {
        view.text(view.outgoing_vids(entry)[0])
        for entry in _children(view, block, "option_entry")
    }


def _over(name: str, rank: int) -> str:
    """The ``over`` value stating an event of one axis repeated.

    Parameters
    ----------
    name : str
        The annotated object.
    rank : int
        The family's event rank.

    Returns
    -------
    str
        ``K`` for a vector family, ``[K, K]`` for a matrix family.
    """
    return name if rank == 1 else "[" + ", ".join([name] * rank) + "]"


def _draw(
    view: SchemaView, program: str, step: str, extents: dict[str, int]
) -> Edit | None:
    """The edit keeping one draw's released event, if it needs one.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        The enclosing program declaration.
    step : str
        The draw.
    extents : dict[str, int]
        The file's object extents.

    Returns
    -------
    Edit or None
        The ``over`` option to add, or None when the working reading is
        the released one.

    Raises
    ------
    MigrationError
        If the draw's event depends on a binding the hop cannot read, or
        its annotation names an object without a declared extent.
    """
    index = view.field(step, "index")
    morphism = view.field(step, "morphism")
    if index is None or morphism is None:
        return None
    record = FAMILIES.get(view.text(morphism))
    if record is None or record.event_rank == 0 or not record.event_sources:
        return None
    block = view.field(step, "options")
    if _option_keys(view, block) & {"over", "iid_over"}:
        return None
    aliases = PARAMETER_ALIASES.get(record.name, {})
    shapes: dict[str, tuple[int, ...]] = {}
    unread: list[tuple[str, _Unread]] = []
    for argument in view.fields(step, "args"):
        if view.kind(argument) != "named_draw_arg":
            return None
        label, value = view.outgoing_vids(argument)[:2]
        parameter = aliases.get(view.text(label), view.text(label))
        try:
            shape = _argument_shape(view, program, step, value, extents)
        except _Unread as error:
            if record.parameter(parameter).rank:
                unread.append((value, error))
            continue
        if shape is not None:
            shapes[parameter] = shape
    event = _event(record, shapes)
    if event is None and unread:
        value, error = unread[0]
        annotation = view.text(index)
        raise refusal(
            view,
            view.span(value)[0],
            f"the {record.name} draw's annotation {annotation!r} names its "
            f"event only when {str(error)!r} has {annotation}'s extent, "
            "which the migration cannot read",
            f"[over={_over(annotation, record.event_rank)}] for one draw "
            f"over {annotation}, or keep the annotation alone for one draw "
            f"per element of {annotation}",
        ) from error
    if event is None:
        return None
    annotation = view.text(index)
    if view.kind(index) != "object_atom" or annotation not in extents:
        raise refusal(
            view,
            view.span(index)[0],
            f"the {record.name} draw's arguments fix its event, and whether the "
            f"annotation {annotation!r} names that event depends on an extent the "
            "file does not declare",
            f"[over={_over(annotation, record.event_rank)}] for one draw over "
            f"{annotation}, or keep the annotation alone for one draw per element",
        )
    if event != (extents[annotation],) * record.event_rank:
        return None
    over = f"over={_over(annotation, record.event_rank)}"
    if block is not None:
        return insert_at(view.span(block)[1] - 1, f", {over}")
    last = view.outgoing_vids(step)[-1]
    return insert_at(view.span(last)[1] + _closing(view, last, step), f" [{over}]")


def _closing(view: SchemaView, last: str, step: str) -> int:
    """The bytes of a draw's closing parenthesis after its last argument.

    Parameters
    ----------
    view : SchemaView
        The parse.
    last : str
        The draw's last child.
    step : str
        The draw.

    Returns
    -------
    int
        One when a ``)`` follows the last child, else zero.
    """
    end = view.span(last)[1]
    tail = view.source[end : view.span(step)[1]]
    close = tail.find(b")")
    if close < 0 or tail[:close].strip(b" \t,\r\n"):
        return 0
    return close + 1


def _rewrite(view: SchemaView) -> Iterator[Edit]:
    """Keep the released event of every annotated draw the working reading moves.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Yields
    ------
    Edit
        One ``over`` option per such draw.
    """
    yield from _rewrite_region(view, view.top_level_decls(), {})


def _rewrite_region(
    view: SchemaView, statements: list[str], enclosing: dict[str, int]
) -> Iterator[Edit]:
    """Rewrite programs in one lexical region and its nested modules."""
    declarations = tuple(_declaration(view, statement) for statement in statements)
    extents = _extents(view, declarations, enclosing)
    for declaration in declarations:
        kind = view.kind(declaration)
        if kind == "module_decl":
            yield from _rewrite_region(view, view.fields(declaration, "body"), extents)
        elif kind == "program_decl":
            for step in _descendants(view, declaration):
                if view.kind(step) in _STEPS:
                    edit = _draw(view, declaration, step, extents)
                    if edit is not None:
                        yield edit


_OBJECTS = b"""object Dim : FinSet 2
object K : {a, b, c}
object Row : FinSet 5
object One : FinSet 1
"""

FEATURE = Feature(
    name="annotated_event_draws",
    file_collectors=(_rewrite,),
    rewrites=(
        RewriteExample(
            name="matrix-and-vector-literals-of-the-annotated-extent",
            source=_OBJECTS
            + b"""program p : One -> One
    let sigma : Dim <- sample Wishart(df=4.0, covariance_matrix=[[1.0, 0.5], [0.5, 1.25]])
    let w : K <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])
    return sigma
export p
""",
            expected=_OBJECTS
            + b"""program p : One -> One
    let sigma : Dim <- sample Wishart(df=4.0, covariance_matrix=[[1.0, 0.5], [0.5, 1.25]]) [over=[Dim, Dim]]
    let w : K <- sample Dirichlet(concentration=[1.0, 2.0, 3.0]) [over=K]
    return sigma
export p
""",
        ),
        RewriteExample(
            name="typed-parameter-and-let-bound-list",
            source=_OBJECTS
            + b"""program p(c : Real[Fin 3], m : Real[Fin Dim, Fin Dim]) : One -> One
    let alpha = [2.0, 2.0, 2.0]
    let w : K <- sample Dirichlet(concentration=c)
    let v : K <- sample Dirichlet(concentration=alpha)
    observe y : Dim <- MultivariateNormal(loc=[0.0, 0.0], scale_tril=m)
    return w
export p
""",
            expected=_OBJECTS
            + b"""program p(c : Real[Fin 3], m : Real[Fin Dim, Fin Dim]) : One -> One
    let alpha = [2.0, 2.0, 2.0]
    let w : K <- sample Dirichlet(concentration=c) [over=K]
    let v : K <- sample Dirichlet(concentration=alpha) [over=K]
    observe y : Dim <- MultivariateNormal(loc=[0.0, 0.0], scale_tril=m) [over=Dim]
    return w
export p
""",
        ),
    ),
    probes=(
        IdentityProbe(
            name="spread-literal-data-input-other-extent-and-stated-over",
            source=_OBJECTS
            + b"""program p : One -> One
    let a : K <- sample Dirichlet(concentration=1.0)
    let b : K <- sample Dirichlet(concentration=alpha)
    let c : Row <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])
    let d : Dim <- sample Wishart(df=4.0, covariance_matrix=[[1.0, 0.5], [0.5, 1.25]]) [over=[Dim, Dim]]
    let e : Dim <- sample LKJCholesky(concentration=2.0)
    return a
export p
""",
        ),
    ),
    cuts=(
        Cut(
            name="event-from-a-drawn-binding",
            source=_OBJECTS
            + b"""program p : One -> One
    let base <- sample Dirichlet(concentration=[1.0, 1.0, 1.0])
    let w : K <- sample Dirichlet(concentration=base)
    return w
export p
""",
            line=7,
            column=49,
            replacement=(
                "[over=K] for one draw over K, or keep the annotation alone for "
                "one draw per element of K"
            ),
        ),
    ),
    semantic=(
        "the working reading makes a draw's annotation its plate when the "
        "arguments written as tensors fix the event; the rewrite states the "
        "released event with over, so the migrated draw keeps the released "
        "meaning, which the unmigrated source no longer has"
    ),
)

__all__: list[str] = []
