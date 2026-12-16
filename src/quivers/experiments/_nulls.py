"""Checked computations of an experiment's resampling null clauses.

A clause ``null NAME over ELEMENT in GROUP = STATISTIC`` (or ``<- CALL``)
names a statistic of the experiment's values and of one element of a
group, and a group: a record

.. math::

    \\{\\,\\mathit{size} : \\mathrm{Real},\\ \\mathit{identity} : E,\\
    \\mathit{element} : \\mathrm{Int} \\to E,\\
    \\mathit{random} : \\mathrm{Real}[\\mathrm{Fin}\\ m] \\to E\\,\\}

whose ``element(k)`` enumerates its ``size`` elements for
``k = 0, ..., size - 1`` and whose ``random(u)`` maps ``m`` independent
uniform variates to a uniformly distributed element. The clause lowers to
four computations of the experiment's values, checked as the module's own:

* *size*: the group's size;
* *observed*: the statistic at the identity;
* *exact*: the statistic at ``element(k)``, of the values and ``k``;
* *random*: the statistic at ``random(u)``, of the values and ``u``.

The statistic and the group are evaluated inside each computation, so an
element of any type, a record or a tensor, never leaves the reference
machine, and each computation is a function of host tensors that one
vectorized pass evaluates at many ``k`` or ``u``.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Protocol, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.dsl.ast_nodes import (
    LetExprProjection,
    LetExprVar,
    QiecBindComputation,
    QiecCallComputation,
    QiecLocalBinding,
    QiecPureBinding,
    QiecReturnComputation,
)
from quivers.dsl.ast_nodes.experiments import (
    ExperimentBinding,
    ExperimentNull,
    ExperimentValue,
)
from quivers.dsl.ast_nodes.qiec import QiecComputation
from quivers.experiments.errors import ExperimentError
from quivers.experiments.methods import MethodOption, OptionValue
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.module import NamedComputation
from quivers.qiec.types import (
    INT,
    REAL,
    FunctionType,
    RecordType,
    TypeExpr,
    render_static,
)


class PlannedNull(ValueModel):
    """One checked ``null`` clause.

    Parameters
    ----------
    source : ExperimentNull
        The clause.
    size : str
        The computation of the group's size.
    observed : str
        The computation of the statistic at the identity.
    exact : str
        The computation of the statistic at ``element(k)``.
    random : str
        The computation of the statistic at ``random(u)``.
    dimension : int
        The number ``m`` of uniform variates ``random`` reads.
    statistic : TypeExpr
        The statistic's type: a real, an integer, or a tensor of them.
    arguments : tuple[str, ...]
        The experiment values the computations read, sorted.
    digest : str
        The digest of the four computations' content hashes.
    options : tuple[ExperimentValue, ...]
        The checked options after defaults, sorted by name, each value as
        canonical JSON.
    """

    source: ExperimentNull
    size: str
    observed: str
    exact: str
    random: str
    dimension: int
    statistic: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[str, ...]
    digest: str = ""
    options: tuple[ExperimentValue, ...] = ()

    def option_values(self) -> dict[str, OptionValue]:
        """The null's options as values.

        Returns
        -------
        dict[str, OptionValue]
            Each option's value, by name.
        """
        return {
            item.name: cast(OptionValue, json.loads(item.value))
            for item in self.options
        }


NULL_OPTIONS: tuple[MethodOption, ...] = (
    MethodOption(
        name="draws",
        type="int",
        default=1000,
        minimum=1,
        description="the Monte Carlo draws; a group of at most this many elements "
        "is enumerated exactly",
    ),
    MethodOption(
        name="seed",
        type="int",
        default=None,
        minimum=0,
        description="the seed of the uniform variates; the experiment's seed when "
        "omitted",
    ),
    MethodOption(
        name="tail",
        type="string",
        default="greater",
        choices=("greater", "less"),
        description="whether large or small values of the statistic are extreme",
    ),
    MethodOption(
        name="keep",
        type="string",
        default="max",
        choices=("max", "all"),
        description="keep the null of the statistic's maximum, or of every entry",
    ),
    MethodOption(
        name="chunk",
        type="int",
        default=256,
        minimum=1,
        description="the elements one vectorized pass evaluates; it does not "
        "change the result",
    ),
)
"""The options of a ``null`` clause."""

GROUP_LOCAL = "null_group__"
"""The local the group is bound to inside a null's computations."""

INDEX_LOCAL = "null_index__"
"""The parameter of the exact computation: the element's index."""

UNIFORM_LOCAL = "null_uniforms__"
"""The parameter of the random computation: the uniform variates."""


def _error(file: str, clause: ExperimentNull, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-null", message, file=file, line=clause.line, column=clause.col
    )


def _numeric(type_: TypeExpr) -> bool:
    """Whether a type is a real or integer scalar or tensor.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        True for ``Real``, ``Int``, and tensors of either.
    """
    if type_ in (REAL, INT):
        return True
    shape = tensor_shape(type_)
    return shape is not None and shape[0] in (REAL, INT)


class GroupShape(ValueModel):
    """What a group's type says about its elements.

    Parameters
    ----------
    element : TypeExpr
        The element type ``E``.
    uniforms : TypeExpr
        The parameter type of ``random``, ``Real[Fin m]``.
    dimension : int
        ``m``.
    """

    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    uniforms: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    dimension: int


def group_shape(type_: TypeExpr) -> GroupShape | str:
    """Read a group's element type and uniform dimension off its type.

    Parameters
    ----------
    type_ : TypeExpr
        The checked type of the group value.

    Returns
    -------
    GroupShape | str
        The shape, or why the type is not a group's.
    """
    expected = (
        "a group is a record {size : Real, identity : E, element : Int -> E, "
        "random : Real[Fin m] -> E} of pure functions"
    )
    if not isinstance(type_, RecordType):
        return f"{expected}, not {render_static(type_)}"
    fields = {field.label: field.type for field in type_.row.fields}
    missing = [
        label
        for label in ("size", "identity", "element", "random")
        if label not in fields
    ]
    if missing:
        return f"{expected}; {render_static(type_)} has no {', '.join(missing)}"
    if fields["size"] != REAL:
        return f"{expected}; its size is {render_static(fields['size'])}"
    element = fields["identity"]
    at, draw = fields["element"], fields["random"]
    if not (
        isinstance(at, FunctionType)
        and at.parameter == INT
        and at.result == element
        and at.effects == EMPTY_ROW
    ):
        return f"{expected}; its element is {render_static(at)}"
    if not (
        isinstance(draw, FunctionType)
        and draw.result == element
        and draw.effects == EMPTY_ROW
    ):
        return f"{expected}; its random is {render_static(draw)}"
    shape = tensor_shape(draw.parameter)
    if shape is None or shape[0] != REAL or len(shape[1]) != 1:
        return f"{expected}; random reads {render_static(draw.parameter)}"
    extent = shape[1][0]
    size = getattr(extent, "value", None)
    if not isinstance(size, int) or isinstance(size, bool):
        return (
            f"{expected} with a literal m; random reads {render_static(draw.parameter)}"
        )
    return GroupShape(element=element, uniforms=draw.parameter, dimension=size)


def _applied(clause: ExperimentNull, field: str, argument: str) -> QiecComputation:
    """The statistic at the group's ``field`` applied to ``argument``.

    Parameters
    ----------
    clause : ExperimentNull
        The clause.
    field : str
        ``element`` or ``random``.
    argument : str
        The local the field is applied to.

    Returns
    -------
    QiecComputation
        ``let group = GROUP; let ELEMENT <- group.field(argument); STATISTIC``.
    """
    return QiecPureBinding(
        binder=QiecLocalBinding(name=GROUP_LOCAL, line=clause.line, col=clause.col),
        value=clause.group,
        then=QiecBindComputation(
            binder=QiecLocalBinding(
                name=clause.element, line=clause.line, col=clause.col
            ),
            first=QiecCallComputation(
                callee=f"{GROUP_LOCAL}.{field}",
                arguments=(
                    LetExprVar(name=argument, line=clause.line, col=clause.col),
                ),
                line=clause.line,
                col=clause.col,
            ),
            then=clause.statistic,
            line=clause.line,
            col=clause.col,
        ),
        line=clause.line,
        col=clause.col,
    )


def _observed(clause: ExperimentNull) -> QiecComputation:
    """The statistic at the group's identity.

    Parameters
    ----------
    clause : ExperimentNull
        The clause.

    Returns
    -------
    QiecComputation
        ``let group = GROUP; let ELEMENT = group.identity; STATISTIC``.
    """
    return QiecPureBinding(
        binder=QiecLocalBinding(name=GROUP_LOCAL, line=clause.line, col=clause.col),
        value=clause.group,
        then=QiecPureBinding(
            binder=QiecLocalBinding(
                name=clause.element, line=clause.line, col=clause.col
            ),
            value=LetExprProjection(
                record=LetExprVar(name=GROUP_LOCAL, line=clause.line, col=clause.col),
                label="identity",
                line=clause.line,
                col=clause.col,
            ),
            then=clause.statistic,
            line=clause.line,
            col=clause.col,
        ),
        line=clause.line,
        col=clause.col,
    )


class NullLowering(ValueModel):
    """The computations of the null clauses and their plans.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        Every computation the clauses lower to, to be added to the module.
    nulls : tuple[PlannedNull, ...]
        One plan per clause, in source order.
    """

    computations: tuple[NamedComputation, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    nulls: tuple[PlannedNull, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class BindingLowerer(Protocol):
    """Lowers one experiment binding to a checked computation."""

    def __call__(
        self,
        step: ExperimentBinding,
        types: Mapping[str, TypeExpr],
        expected: TypeExpr | None,
        entry: str,
    ) -> NamedComputation:
        """Lower a binding.

        Parameters
        ----------
        step : ExperimentBinding
            The binding, whose right side is lowered.
        types : Mapping[str, TypeExpr]
            The types of the locals in scope.
        expected : TypeExpr | None
            The result type the right side must have, or None.
        entry : str
            The computation's name.

        Returns
        -------
        NamedComputation
            The checked computation, whose parameters are the locals its
            body reads.
        """
        ...


def lower_nulls(
    lower: BindingLowerer,
    clauses: tuple[ExperimentNull, ...],
    types: Mapping[str, TypeExpr],
    occupied: set[str],
    file: str,
) -> NullLowering:
    """Check each null clause's computations against the experiment's values.

    Parameters
    ----------
    lower : BindingLowerer
        Lowers one binding to a checked computation, given the types of
        the locals in scope, the expected result, and the entry name.
    clauses : tuple[ExperimentNull, ...]
        The clauses, in source order.
    types : Mapping[str, TypeExpr]
        The type of each experiment value in scope: data, fixed and swept
        values, and let bindings.
    occupied : set[str]
        The computation names the module uses; extended with each new one.
    file : str
        The experiment's file.

    Returns
    -------
    NullLowering
        The computations and the clauses' plans.

    Raises
    ------
    ExperimentError
        With code ``experiment-null`` if two clauses share a name, a
        clause's element shadows an experiment value, the group's type is
        not a group's, or the statistic is not a real or integer scalar
        or tensor.
    """
    computations: list[NamedComputation] = []
    planned: list[PlannedNull] = []
    names: set[str] = set()

    def fresh(stem: str) -> str:
        entry = stem
        while entry in occupied:
            entry += "_"
        occupied.add(entry)
        return entry

    for index, clause in enumerate(clauses):
        if clause.name in names:
            raise _error(
                file, clause, f"a null named {clause.name!r} is already declared"
            )
        names.add(clause.name)
        reserved = {GROUP_LOCAL, INDEX_LOCAL, UNIFORM_LOCAL}
        if clause.element in types or clause.element in reserved:
            raise _error(
                file,
                clause,
                f"the element {clause.element!r} shadows an experiment value; "
                "name it apart from the experiment's data, values, and lets",
            )

        def binding(rhs: QiecComputation, label: str) -> ExperimentBinding:
            return ExperimentBinding(
                binder=QiecLocalBinding(name=f"{clause.name} ({label})"),
                rhs=rhs,
                line=clause.line,
                col=clause.col,
            )

        probe = lower(
            binding(
                QiecReturnComputation(
                    value=clause.group, line=clause.line, col=clause.col
                ),
                "group",
            ),
            types,
            None,
            f"__experiment_null_{index}_group",
        )
        shape = group_shape(probe.type.result)
        if isinstance(shape, str):
            raise _error(file, clause, shape)
        size = lower(
            binding(
                QiecReturnComputation(
                    value=LetExprProjection(
                        record=clause.group,
                        label="size",
                        line=clause.line,
                        col=clause.col,
                    ),
                    line=clause.line,
                    col=clause.col,
                ),
                "size",
            ),
            types,
            REAL,
            fresh(f"__experiment_null_{index}_size"),
        )
        observed = lower(
            binding(_observed(clause), "observed"),
            types,
            None,
            fresh(f"__experiment_null_{index}_observed"),
        )
        statistic = observed.type.result
        if not _numeric(statistic):
            raise _error(
                file,
                clause,
                f"the statistic of null {clause.name} is {render_static(statistic)}; "
                "a statistic is a real or integer value or tensor",
            )
        exact = lower(
            binding(_applied(clause, "element", INDEX_LOCAL), "exact"),
            {**types, INDEX_LOCAL: INT},
            statistic,
            fresh(f"__experiment_null_{index}_exact"),
        )
        random = lower(
            binding(_applied(clause, "random", UNIFORM_LOCAL), "random"),
            {**types, UNIFORM_LOCAL: shape.uniforms},
            statistic,
            fresh(f"__experiment_null_{index}_random"),
        )
        local = {INDEX_LOCAL, UNIFORM_LOCAL}
        arguments = sorted(
            {
                parameter.name
                for computation in (size, observed, exact, random)
                for parameter in computation.parameters
                if parameter.name not in local
            }
        )
        computations.extend((size, observed, exact, random))
        planned.append(
            PlannedNull(
                source=clause,
                size=size.name,
                observed=observed.name,
                exact=exact.name,
                random=random.name,
                dimension=shape.dimension,
                statistic=statistic,
                arguments=tuple(arguments),
            )
        )
    return NullLowering(computations=tuple(computations), nulls=tuple(planned))
