"""Dependent shape signatures shared by distribution checking and elaboration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import validate_shape
from quivers.qiec.index_arithmetic import infer_index_extents, solve_extent
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.substitution import StaticSubstitution, substitute_index
from quivers.qiec.types import (
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    add_indices,
    index_variables,
    render_static,
    shift_index,
)


ENTRYWISE_CONSTRAINTS: frozenset[str] = frozenset(
    {
        "boolean",
        "complex",
        "extended_real",
        "nonnegative",
        "nonnegative_integer",
        "numeric",
        "positive",
        "real",
        "unit_interval",
        "unit_interval_half_open",
        "unit_interval_open",
        "unit_interval_open_left",
    }
)
"""Parameter constraints a tensor meets exactly when each entry meets them.

One number meeting such a constraint, written for a parameter of positive
rank, denotes the tensor with that number at every entry. A simplex or a
matrix constraint is a property of the tensor as a whole, which a constant
tensor does not meet in general, so a single number never fills it."""


SCALAR_FILLABLE_CONSTRAINTS = ENTRYWISE_CONSTRAINTS | {"category_logits"}
"""Constraints under which a number can fill a tensor of known extents.

Every finite log weight fills a row of identical category logits. Its
membership test still checks the whole row since only some of the entries
may be negative infinity.
"""


def _variables(term: IndexTerm) -> tuple[IndexVariable, ...]:
    """Collect nominal variables from a dimension.

    Parameters
    ----------
    term : IndexTerm
        A dimension: a Nat expression, or an extent outside Nat
        arithmetic, such as an abstract alphabet's hidden cardinality.

    Returns
    -------
    tuple[IndexVariable, ...]
        Its variables, each once, rigid identities kept; none for an
        extent outside Nat arithmetic.
    """
    return index_variables(term)


class FamilyShapeSignature(ValueModel):
    """A Nat telescope relating parameter dimensions and one sample event.

    Parameters
    ----------
    telescope : tuple[IndexBinder, ...]
        Local Nat variables, freshened for every distribution application.
    parameter_shapes : tuple[tuple[str, tuple[IndexTerm, ...]], ...]
        Each parameter's own dimensions, excluding leading plate batch axes.
    event_shape : tuple[IndexTerm, ...]
        One sample's event dimensions. An empty tuple denotes a scalar event.

    Notes
    -----
    All dimension dependencies use the ordinary checked Nat language. Scheme
    variables are local to this signature; they cannot bind a caller's rigid
    indices or identify unrelated caller axes by coincident cardinality.
    """

    telescope: tuple[IndexBinder, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameter_shapes: tuple[tuple[str, tuple[IndexTerm, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    event_shape: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_signature(self) -> None:
        """Check local Nat scope and unique parameter declarations.

        Raises
        ------
        TypeError
            If a field has the wrong structural type or an index is not Nat.
        ValueError
            If names repeat, binders are not Nat, or a dimension escapes scope.
        """
        validate_shape(self.telescope, tuple[IndexBinder, ...], path="telescope")
        validate_shape(
            self.parameter_shapes,
            tuple[tuple[str, tuple[IndexTerm, ...]], ...],
            path="parameter_shapes",
        )
        validate_shape(self.event_shape, tuple[IndexTerm, ...], path="event_shape")
        if any(not isinstance(binder, IndexBinder) for binder in self.telescope):
            raise TypeError("family shape telescope contains a non-index binder")
        names = [binder.name for binder in self.telescope]
        if len(names) != len(set(names)) or any(b.sort != NAT for b in self.telescope):
            raise ValueError("family shape telescope requires distinct Nat binders")
        parameters = [name for name, _ in self.parameter_shapes]
        if len(parameters) != len(set(parameters)):
            raise ValueError("family shape signature repeats a parameter name")
        for shape in (*[shape for _, shape in self.parameter_shapes], self.event_shape):
            for term in shape:
                for variable in _variables(term):
                    if variable.identity is not None or variable.name not in names:
                        raise ValueError(
                            "family shape signature refers to an unbound or rigid index"
                        )

    @property
    def binders_without_an_axis(self) -> tuple[str, ...]:
        """The binders no parameter or event dimension names on its own.

        A shape gives such a binder no size directly: the dimensions it
        occurs in may fix it jointly (`undetermined_binders`), and the
        static arguments written at a use give it one otherwise.

        Returns
        -------
        tuple[str, ...]
            Their names, in telescope order.
        """
        bare = {
            term.name
            for shape in (*(s for _, s in self.parameter_shapes), self.event_shape)
            for term in shape
            if isinstance(term, IndexVariable)
        }
        return tuple(b.name for b in self.telescope if b.name not in bare)

    def written_indices(
        self, static_arguments: Sequence[IndexTerm]
    ) -> dict[str, IndexTerm]:
        """Match the static arguments written at a use to the telescope.

        Parameters
        ----------
        static_arguments : Sequence[IndexTerm]
            One size per binder, or none when the shapes are to fix them.

        Returns
        -------
        dict[str, IndexTerm]
            Each binder's written size; empty when none is written.

        Raises
        ------
        ValueError
            If the number of sizes is neither zero nor the number of
            binders.
        """
        names = [binder.name for binder in self.telescope]
        if not static_arguments:
            return {}
        if len(static_arguments) != len(names):
            raise ValueError(
                f"{len(static_arguments)} static argument(s) written for the "
                f"{len(names)} static binder(s) [{', '.join(names)}]"
            )
        return dict(zip(names, static_arguments, strict=True))

    def parameter_shape(self, name: str) -> tuple[IndexTerm, ...]:
        """Return one parameter's intrinsic dimension pattern.

        Parameters
        ----------
        name : str
            Parameter name.

        Returns
        -------
        tuple[IndexTerm, ...]
            Its dimensions under this signature's telescope.

        Raises
        ------
        KeyError
            If the signature contains no parameter of this name.
        """
        for parameter, shape in self.parameter_shapes:
            if parameter == name:
                return shape
        raise KeyError(name)


def legacy_family_shape_signature(
    parameters: Sequence[tuple[str, int, tuple[int | None, ...]]],
    event_rank: int,
    event_sources: Sequence[str],
    event_offsets: tuple[int, ...] = (),
) -> FamilyShapeSignature:
    """Translate existing event-dimension shorthand into one dependent contract.

    Parameters
    ----------
    parameters : Sequence[tuple[str, int, tuple[int | None, ...]]]
        Parameter name, rank, and legacy event-dimension correspondence.
    event_rank : int
        Native sample event rank.
    event_sources : Sequence[str]
        Alternative parameters fixing the sample's trailing native dimensions.
    event_offsets : tuple[int, ...]
        Existing nonnegative parameter-to-sample offsets.

    Returns
    -------
    FamilyShapeSignature
        A canonical contract consumed by the same checking path as explicitly
        authored shape signatures.

    Raises
    ------
    ValueError
        If legacy ranks, sources, or event-dimension correspondences conflict.
    """
    if type(event_rank) is not int or event_rank < 0:
        raise ValueError("native event rank must be a nonnegative integer")
    if event_offsets and (
        len(event_offsets) != event_rank
        or any(type(v) is not int or v < 0 for v in event_offsets)
    ):
        raise ValueError(
            "event offsets require one nonnegative integer per event dimension"
        )
    ranks = {name: rank for name, rank, _ in parameters}
    for source in event_sources:
        if source not in ranks:
            raise ValueError(f"event source {source!r} is not a parameter")
        if ranks[source] < event_rank:
            raise ValueError(
                f"event source {source!r} has rank below the family's event rank"
            )
    for name, rank, correspondence in parameters:
        if type(rank) is not int or rank < 0:
            raise ValueError(f"parameter {name!r} rank must be a nonnegative integer")
        if correspondence and (
            len(correspondence) != rank
            or any(
                v is not None and (type(v) is not int or not 0 <= v < event_rank)
                for v in correspondence
            )
        ):
            raise ValueError(f"parameter {name!r} has incompatible event dimensions")
    binders = []

    def variable(name):
        """Declare one fresh local Nat axis for translated metadata.

        Parameters
        ----------
        name : str
            Local scheme name.

        Returns
        -------
        IndexVariable
            The variable declared by the appended telescope binder.
        """
        binders.append(IndexBinder(name=name, sort=NAT))
        return IndexVariable(name=name, sort=NAT)

    event = tuple(variable(f"event_{i}") for i in range(event_rank))
    patterns = []
    for name, rank, correspondence in parameters:
        dimensions = []
        for i in range(rank):
            dimension = correspondence[i] if correspondence else None
            dimensions.append(
                event[dimension]
                if dimension is not None
                else variable(f"parameter_{name}_{i}")
            )
        shape = tuple(dimensions)
        patterns.append((name, shape))
    if event_sources and event_rank:
        source = dict(patterns)[event_sources[0]]
        event = tuple(
            shift_index(size, offset)
            for size, offset in zip(
                source[-event_rank:], event_offsets or (0,) * event_rank, strict=True
            )
        )
    return FamilyShapeSignature(
        telescope=tuple(binders), parameter_shapes=tuple(patterns), event_shape=event
    )


def instantiate_family_shapes(
    signature: FamilyShapeSignature, indices: Mapping[str, IndexTerm]
) -> tuple[dict[str, tuple[IndexTerm, ...]], tuple[IndexTerm, ...]]:
    """Instantiate shape patterns using the ordinary capture-safe substitution.

    Parameters
    ----------
    signature : FamilyShapeSignature
        The local dependent shape contract.
    indices : Mapping[str, IndexTerm]
        One replacement for every local Nat binder.

    Returns
    -------
    tuple[dict[str, tuple[IndexTerm, ...]], tuple[IndexTerm, ...]]
        Parameter patterns and sample event pattern after substitution.

    Raises
    ------
    ValueError
        If substitutions do not supply exactly the local telescope.
    """
    if set(indices) != {b.name for b in signature.telescope}:
        raise ValueError(
            "family shape substitution must instantiate its exact telescope"
        )
    for term in indices.values():
        add_indices(term)
    replacement = StaticSubstitution(
        types=(), indices=tuple(indices.items()), effects=()
    )
    return (
        {
            name: tuple(substitute_index(t, replacement) for t in shape)
            for name, shape in signature.parameter_shapes
        },
        tuple(substitute_index(t, replacement) for t in signature.event_shape),
    )


def family_shape_equations(
    parameter_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event_shape: tuple[IndexTerm, ...],
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
) -> tuple[tuple[IndexTerm, IndexTerm], ...]:
    """Collect the same exact dimension equations for every checking frontend.

    Parameters
    ----------
    parameter_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Instantiated intrinsic shape patterns.
    event_shape : tuple[IndexTerm, ...]
        Instantiated sample event pattern.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Supplied intrinsic parameter dimensions; scalar broadcasts omit shape
        evidence rather than inventing dimensions.
    event : tuple[IndexTerm, ...] or None
        Declared native event dimensions, when available.

    Returns
    -------
    tuple[tuple[IndexTerm, IndexTerm], ...]
        Pattern/actual equations, without mutating either scope.

    Raises
    ------
    ValueError
        If a supplied intrinsic parameter or event has the wrong rank.
    """
    pairs = []
    for name, actual in actual_shapes.items():
        expected = parameter_shapes[name]
        if len(actual) != len(expected):
            raise ValueError(
                f"parameter {name!r} has rank {len(actual)}, expected {len(expected)}"
            )
        pairs.extend(zip(expected, actual, strict=True))
    if event is not None:
        if len(event) != len(event_shape):
            raise ValueError("distribution event has the wrong rank")
        pairs.extend(zip(event_shape, event, strict=True))
    return tuple(pairs)


def static_argument_conflict(
    signature: FamilyShapeSignature,
    static_arguments: Sequence[IndexTerm],
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
) -> str | None:
    """Describe the first written size that a supplied shape contradicts.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    static_arguments : Sequence[IndexTerm]
        The sizes written for its telescope, one per binder or none.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Intrinsic supplied parameter shapes.
    event : tuple[IndexTerm, ...] or None
        Native event dimensions, when known.

    Returns
    -------
    str | None
        The binder, its written size, and the size the parameter or value
        gives it; ``None`` when no dimension that is a binder disagrees.
    """
    written = signature.written_indices(static_arguments)
    shapes = [
        (f"parameter {name!r}", signature.parameter_shape(name), actual)
        for name, actual in actual_shapes.items()
    ]
    if event is not None:
        shapes.append(("the value", signature.event_shape, event))
    for owner, expected, actual in shapes:
        for term, found in zip(expected, actual, strict=False):
            if (
                isinstance(term, IndexVariable)
                and term.name in written
                and written[term.name] != found
            ):
                return (
                    f"the static argument {term.name!r} is written as "
                    f"{render_static(written[term.name])}, but {owner} gives it "
                    f"the size {render_static(found)}"
                )
    return None


class _Solution(ValueModel):
    """The dimension equations of one use, solved as far as they go.

    Parameters
    ----------
    equations : tuple[tuple[IndexTerm, IndexTerm], ...]
        Each pattern and the dimension it must equal.
    replacement : StaticSubstitution
        The size found for each fresh variable that has one.
    fresh : dict[str, IndexVariable]
        The variable standing for each binder with no written size.
    unknowns : tuple[IndexVariable, ...]
        The fresh variables the equations leave open.
    event : tuple[IndexTerm, ...]
        The sample event's pattern, over the fresh variables.
    """

    equations: tuple[tuple[IndexTerm, IndexTerm], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    replacement: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fresh: dict[str, IndexVariable] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    unknowns: tuple[IndexVariable, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    event: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def undetermined_binders(
    signature: FamilyShapeSignature,
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
) -> tuple[str, ...]:
    """The binders a use must write, since its shapes leave them open.

    The dimensions of all the arguments and of the event are solved
    together, so ``Real[Fin (n + m)]`` beside ``Real[Fin (n + m + m)]``
    fixes both binders though neither is a dimension of its own.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Intrinsic supplied parameter shapes.
    event : tuple[IndexTerm, ...] or None
        Native event dimensions, when known. A binder of an event that is
        not known yet is not reported.

    Returns
    -------
    tuple[str, ...]
        Their names, in telescope order.

    Raises
    ------
    ValueError
        If the shapes disagree.
    """
    candidates = signature.binders_without_an_axis
    if not candidates:
        return ()
    solution = _solve_family_shapes(signature, actual_shapes, event)
    later = (
        {v.name for term in signature.event_shape for v in _variables(term)}
        if event is None
        else set[str]()
    )
    return tuple(
        name
        for name in candidates
        if name not in later and solution.fresh[name] in solution.unknowns
    )


def unsolved_extent(
    signature: FamilyShapeSignature,
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
) -> str | None:
    """Why the dimensions of a use do not give a family's binders one size each.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Intrinsic supplied parameter shapes.
    event : tuple[IndexTerm, ...] or None
        Native event dimensions, when known.

    Returns
    -------
    str | None
        The solver's finding, by the binders' own names: a size that would
        be negative or fractional, or the binders left open. ``None`` when
        the literal dimensions have one solution.

    Raises
    ------
    ValueError
        If a shape has another rank than its pattern.
    """
    equations = family_shape_equations(
        dict(signature.parameter_shapes), signature.event_shape, actual_shapes, event
    )
    try:
        infer_index_extents(
            [
                (pattern, int(size.value))
                for pattern, size in equations
                if isinstance(size, IndexLiteral) and size.sort == NAT
            ]
        )
    except ValueError as error:
        return str(error)
    return open_binders_text(
        signature, undetermined_binders(signature, actual_shapes, event)
    )


def open_binders_text(
    signature: FamilyShapeSignature, open_binders: Sequence[str]
) -> str | None:
    """Say which binders a use must write.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    open_binders : Sequence[str]
        The binders the shapes leave open.

    Returns
    -------
    str | None
        The binders and the static arguments to write; ``None`` when there
        is no open binder.
    """
    if not open_binders:
        return None
    return (
        f"no shape fixes {', '.join(map(repr, open_binders))}; write the static "
        f"arguments [{', '.join(binder.name for binder in signature.telescope)}]"
    )


def match_family_shapes(
    signature: FamilyShapeSignature,
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
    static_arguments: Sequence[IndexTerm] = (),
) -> tuple[IndexTerm, ...]:
    """Check symbolic shapes by solving only freshly scoped scheme variables.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Intrinsic supplied parameter shapes.
    event : tuple[IndexTerm, ...] or None
        Native event dimensions supplied by a plate or result type.
    static_arguments : Sequence[IndexTerm]
        The sizes written for the telescope, which the shapes must agree
        with; empty when the shapes fix them.

    Returns
    -------
    tuple[IndexTerm, ...]
        The uniquely instantiated native event shape.

    Raises
    ------
    ValueError
        If exact shape equations disagree or cannot determine the event, or
        the written sizes are not one per binder.
    """
    solution = _solve_family_shapes(signature, actual_shapes, event, static_arguments)
    replacement = solution.replacement
    if any(
        substitute_index(a, replacement) != substitute_index(b, replacement)
        for a, b in solution.equations
    ):
        conflict = static_argument_conflict(
            signature, static_arguments, actual_shapes, event
        )
        raise ValueError(
            conflict or "incompatible dependent family parameter/event extents"
        )
    result = tuple(substitute_index(t, replacement) for t in solution.event)
    if any(v in solution.unknowns for t in result for v in _variables(t)):
        raise ValueError("family event shape requires further extent evidence")
    return result


def _solve_family_shapes(
    signature: FamilyShapeSignature,
    actual_shapes: Mapping[str, tuple[IndexTerm, ...]],
    event: tuple[IndexTerm, ...] | None = None,
    static_arguments: Sequence[IndexTerm] = (),
) -> _Solution:
    """Solve the dimension equations of one use for its fresh variables.

    Parameters
    ----------
    signature : FamilyShapeSignature
        Dependent family contract.
    actual_shapes : Mapping[str, tuple[IndexTerm, ...]]
        Intrinsic supplied parameter shapes.
    event : tuple[IndexTerm, ...] or None
        Native event dimensions, when known.
    static_arguments : Sequence[IndexTerm]
        The sizes written for the telescope, or none.

    Returns
    -------
    _Solution
        The equations and what they fix.

    Raises
    ------
    ValueError
        If the literal dimensions disagree, a shape has another rank than
        its pattern, or the written sizes are not one per binder.
    """
    used = {
        v.name
        for shape in (*actual_shapes.values(), event or ())
        for t in shape
        for v in _variables(t)
    }
    written = signature.written_indices(static_arguments)
    fresh = {}
    for position, binder in enumerate(signature.telescope):
        if binder.name in written:
            continue
        name = f"__qvr_family_shape_{position}"
        while name in used:
            name += "_"
        used.add(name)
        fresh[binder.name] = IndexVariable(name=name, sort=NAT)
    parameters, expected_event = instantiate_family_shapes(
        signature, {**written, **fresh}
    )
    equations = list(
        family_shape_equations(parameters, expected_event, actual_shapes, event)
    )
    unknowns = set(fresh.values())
    # A binder that meets an axis over a type is that axis: the joint solve
    # fixes its size with the rest, and the type stays.
    axes = {
        left.name: right
        for left, right in equations
        if isinstance(left, IndexVariable) and isinstance(right, AxisExtent)
    }
    ground = [
        (left, int(right.value))
        for left, right in equations
        if isinstance(right, IndexLiteral) and right.sort == NAT
    ]
    try:
        inferred = infer_index_extents(ground)
    except ValueError as error:
        named = None if written else unsolved_extent(signature, actual_shapes, event)
        raise ValueError(named or str(error)) from error
    replacement = StaticSubstitution(
        types=(),
        indices=tuple(
            (name, axes.get(name, IndexLiteral(value=value, sort=NAT)))
            for name, value in inferred.items()
        ),
        effects=(),
    )
    unknowns = {v for v in unknowns if v.name not in inferred}
    while True:
        changed = False
        for left, right in equations:
            left, right = (
                substitute_index(left, replacement),
                substitute_index(right, replacement),
            )
            if left == right:
                continue
            for unknown in sorted(unknowns, key=lambda variable: variable.name):
                solution = solve_extent(left, right, unknown)
                if solution is None:
                    continue
                fixed = StaticSubstitution(
                    types=(), indices=((unknown.name, solution),), effects=()
                )
                prior = tuple(
                    (name, substitute_index(term, fixed))
                    for name, term in replacement.indices
                )
                replacement = StaticSubstitution(
                    types=(), indices=(*prior, (unknown.name, solution)), effects=()
                )
                unknowns.remove(unknown)
                changed = True
                break
        if not changed:
            break
    return _Solution(
        equations=tuple(equations),
        replacement=replacement,
        fresh=fresh,
        unknowns=tuple(unknowns),
        event=expected_event,
    )


def validate_family_shape_dimensions(
    signature: FamilyShapeSignature, shapes: Mapping[str, Sequence[int]]
) -> dict[str, int]:
    """Validate concrete host dimensions with the shared exact Nat solver.

    Parameters
    ----------
    signature : FamilyShapeSignature
        The same contract used by source and kernel checking.
    shapes : Mapping[str, Sequence[int]]
        Supplied intrinsic tensor dimensions.

    Returns
    -------
    dict[str, int]
        Uniquely inferred scheme extents.

    Raises
    ------
    ValueError
        If a parameter has the wrong rank or exact shape evidence conflicts.
    """
    actual = {}
    for name, dimensions in shapes.items():
        if any(
            isinstance(size, bool) or not isinstance(size, int) for size in dimensions
        ):
            raise TypeError("observed shape extents must be integers")
        actual[name] = tuple(IndexLiteral(value=size, sort=NAT) for size in dimensions)
    equations = family_shape_equations(
        dict(signature.parameter_shapes), signature.event_shape, actual
    )
    inferred = infer_index_extents(
        [
            (pattern, int(cast(IndexLiteral, value).value))
            for pattern, value in equations
        ]
    )
    replacement = StaticSubstitution(
        types=(),
        indices=tuple(
            (name, IndexLiteral(value=value, sort=NAT))
            for name, value in inferred.items()
        ),
        effects=(),
    )
    if any(
        substitute_index(pattern, replacement) != value for pattern, value in equations
    ):
        raise ValueError("family shape contract requires further extent evidence")
    return inferred


__all__ = [
    "FamilyShapeSignature",
    "family_shape_equations",
    "instantiate_family_shapes",
    "legacy_family_shape_signature",
    "match_family_shapes",
    "validate_family_shape_dimensions",
]


def literal_extent_sources(
    signature: FamilyShapeSignature, parameter: str, sources: Sequence[str]
) -> tuple[tuple[str, int], ...]:
    """Where each axis of a number spread over a tensor parameter takes its extent.

    A single number written for a parameter of positive rank fills a
    tensor whose extents the family's shape signature ties to the other
    parameters: each axis of the parameter's pattern is a telescope index
    some other parameter's pattern also carries.

    Parameters
    ----------
    signature : FamilyShapeSignature
        The family's dependent shape signature.
    parameter : str
        The parameter the number fills.
    sources : Sequence[str]
        The parameters whose values carry their intrinsic axes, in the
        order to search.

    Returns
    -------
    tuple[tuple[str, int], ...]
        For each axis of the parameter, the source parameter and the
        negative position of the source's intrinsic axis of the same
        extent.

    Raises
    ------
    ValueError
        If an axis is not a telescope index, or no source carries it.
    """
    found: list[tuple[str, int]] = []
    for term in signature.parameter_shape(parameter):
        if not isinstance(term, IndexVariable):
            raise ValueError(
                f"parameter {parameter!r} has an axis of extent {term!r}, "
                "which no other parameter's axis fixes alone"
            )
        source = next(
            (
                (name, position - len(pattern))
                for name in sources
                if name != parameter
                for pattern in (signature.parameter_shape(name),)
                for position, other in enumerate(pattern)
                if other == term
            ),
            None,
        )
        if source is None:
            raise ValueError(
                f"parameter {parameter!r} has an axis of extent {term.name!r}, "
                "which no other argument's axes fix; write the parameter as a "
                "tensor"
            )
        found.append(source)
    return tuple(found)
