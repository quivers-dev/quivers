"""Hefty elaboration of higher-order operations into algebraic ones.

A *higher-order operation* takes computations as arguments: ``catch`` takes
the computation to try and the one to recover with, and ``local`` takes a
function that changes the environment and the computation to run under the
changed environment. In QVR such an operation is an ordinary operation whose
arguments are function values. Handled algebraically, its clause would run
those functions where the handler is installed, outside every handler
between the request and the handler, which is the wrong scope for them.
Following Bach Poulsen and van der Rest [@poulsen2023hefty], a higher-order
operation is instead *elaborated* before anything is handled: each request is
replaced by its elaboration, code written with algebraic operations and
handlers, which runs the function arguments at the request, under the
handlers in scope there.

An elaboration is an authored handler declared as the elaborator of an
instance (``scoped_operation name [instance=i, elaborator=e]``, without
``body_effects``). Each of its clauses is the elaboration of one operation:
it computes the operation's result from the arguments, may perform the
effects it introduces and apply the function arguments, and ends by
resuming once with the result. Elaborations are modular: each instance is
elaborated by its own elaborator, independently of the others, and an
elaboration may itself request another elaborated instance. The elaborated
module requests no elaborated instance; in every row, an elaborated
instance is replaced by the effects its elaborator introduces.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.checking import KernelError
from quivers.qiec.effects import (
    EffectRow,
    HandlerDef,
    ResumptionGrade,
    elaborated_row,
)
from quivers.qiec.evidence_passing import (
    _bound,
    _moved,
    _moved_computation,
    _reply_typed,
    _tail_reply,
)
from quivers.qiec.identifiers import EffectInstanceId, HandlerId, StaticScopeId
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _infer_named_body,
    _strict_closed_subrow,
    _WeakenedComputation,
    declaration_registry,
)
from quivers.qiec.state_specialization import _LocalNames
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_computation,
    substitute_type,
)
from quivers.qiec.terms import (
    Bind,
    Case,
    Computation,
    Handle,
    If,
    Local,
    Perform,
    Return,
    Value,
    Var,
)


type _Field = QiecModel | tuple["_Field", ...] | str | int | float | bool | None
"""A field of a kernel node."""


class HigherOrderElaboration(QiecModel):
    """The elaborator of one instance's higher-order operations.

    Parameters
    ----------
    instance
        The instance whose requests are elaborated.
    handler
        The authored handler whose clauses are the elaborations.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def elaborator_obstacle(handler: HandlerDef) -> str | None:
    """Why a handler cannot elaborate an instance's operations.

    Parameters
    ----------
    handler : HandlerDef
        A checked handler declaration.

    Returns
    -------
    str or None
        ``None`` when the handler is authored, total, takes no parameters,
        answers its computation unchanged, and every clause has grade 1 and
        ends every path in one tail resumption; otherwise the first
        property that fails, naming the handler. An elaboration is a
        computation from the arguments to the result, so it resumes exactly
        once, with the result, after whatever it does.
    """
    if handler.implementation != "authored":
        return f"elaborator `{handler.name}` is foreign"
    if not handler.total:
        return f"elaborator `{handler.name}` does not cover every operation"
    if handler.parameters:
        return (
            f"elaborator `{handler.name}` takes parameters, which no installation gives"
        )
    clause = handler.return_clause
    if handler.input_type != handler.output_type or (
        clause is not None and clause.body != Return(value=Var(local=clause.binder))
    ):
        return f"elaborator `{handler.name}` changes the answer of the computation"
    for operation in handler.clauses:
        if operation.grade is not ResumptionGrade.LINEAR or (
            operation.body is None or _tail_reply(operation.body, ()) is None
        ):
            return (
                f"a clause of elaborator `{handler.name}` does not end every path "
                f"in one tail resumption"
            )
    return None


class _Elaborator:
    """Elaborate every request to the elaborated instances of one module.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    elaborations : Mapping[EffectInstanceId, HandlerDef]
        The elaborator of each elaborated instance.
    """

    def __init__(
        self, module: QiecModule, elaborations: Mapping[EffectInstanceId, HandlerDef]
    ) -> None:
        self.module = module
        self.elaborations = elaborations
        self.effects = {item.ref.id: item for item in module.effects}
        self.inlined = 0

    def row(self, row: EffectRow) -> EffectRow:
        """Replace every elaborated instance of a row by what it introduces.

        Parameters
        ----------
        row : EffectRow
            The row.

        Returns
        -------
        EffectRow
            The row as `elaborated_row` gives it.
        """
        return elaborated_row(
            row,
            {
                instance: handler.introduced
                for instance, handler in self.elaborations.items()
            },
        )

    def node[N: QiecModel](self, node: N, fresh: _LocalNames, depth: int) -> N:
        """Elaborate one node and everything in it.

        Parameters
        ----------
        node : QiecModel
            The node.
        fresh : _LocalNames
            The enclosing declaration's fresh-name supply.
        depth : int
            How many elaborations enclose this code, bounding an
            elaboration that requests its own instance.

        Returns
        -------
        QiecModel
            The node with every elaborated request replaced and every row
            rewritten.

        Raises
        ------
        KernelError
            If an elaborated instance is handled, or elaborations request
            each other without end.
        """
        if isinstance(node, EffectRow):
            return cast(N, self.row(node))
        if isinstance(node, Handle) and node.instance in self.elaborations:
            raise KernelError(
                f"instance {node.instance} is elaborated by "
                f"`{self.elaborations[node.instance].name}`, so it is not handled",
                "qiec-elaboration",
            )
        if isinstance(node, Perform) and node.request.instance in self.elaborations:
            if depth > 64:
                raise KernelError(
                    "elaborations request each other without end",
                    "qiec-elaboration",
                )
            return cast(N, self.node(self._inline(node, fresh), fresh, depth + 1))
        changes: dict[str, _Field] = {}
        for name in type(node).__field_specs__:
            current = getattr(node, name)
            moved = self._field(current, fresh, depth)
            if moved is not current:
                changes[name] = moved
        return node.with_(**changes) if changes else node

    def _field(self, field: _Field, fresh: _LocalNames, depth: int) -> _Field:
        """Elaborate one field, through nested tuples.

        Parameters
        ----------
        field : _Field
            The field.
        fresh : _LocalNames
            The enclosing declaration's fresh-name supply.
        depth : int
            The enclosing elaboration depth.

        Returns
        -------
        _Field
            The field, rebuilt only where it changed.
        """
        if isinstance(field, QiecModel):
            return self.node(field, fresh, depth)
        if isinstance(field, tuple):
            items = tuple(self._field(item, fresh, depth) for item in field)
            if all(a is b for a, b in zip(items, field, strict=True)):
                return field
            return items
        return field

    def _inline(self, request: Perform, fresh: _LocalNames) -> Computation:
        """The elaboration of one request, at the request.

        Parameters
        ----------
        request : Perform
            The request to an elaborated instance.
        fresh : _LocalNames
            The enclosing declaration's fresh-name supply.

        Returns
        -------
        Computation
            The arguments bound to the clause's parameters, then the clause
            with its tail resumption replaced by a return of the result.
        """
        handler = self.elaborations[request.request.instance]
        clause = handler.clause(request.request.operation)
        assert clause is not None and clause.body is not None
        reply = _tail_reply(clause.body, ())
        assert reply is not None
        operation = self.effects[handler.effect.id].operation(request.request.operation)
        substitution = instantiate_telescope(
            operation.telescope, request.request.static_arguments
        )
        reply = substitute_computation(reply, substitution)
        renamed: dict[str, str] = {}
        parameters = _moved(
            tuple(
                parameter.with_(type=substitute_type(parameter.type, substitution))
                for parameter in clause.parameters
            ),
            fresh,
            renamed,
        )
        reply = _reply_typed(
            self._rescoped(_moved_computation(reply, fresh, renamed)),
            request.request.result_type,
        )
        bindings: tuple[tuple[Local, Value], ...] = tuple(
            zip(parameters, request.request.arguments, strict=True)
        )
        return _bound(bindings, reply)

    def _rescoped(self, term: Computation) -> Computation:
        """Give the case analyses of inlined code fresh static scopes.

        Parameters
        ----------
        term : Computation
            Inlined clause code.

        Returns
        -------
        Computation
            The code with every case branch under a scope of its own.

        Raises
        ------
        KernelError
            If a branch binds static arguments, whose variables are tied to
            the scope that binds them.
        """
        if isinstance(term, Case):
            branches = []
            for branch in term.branches:
                if branch.static_arguments:
                    raise KernelError(
                        "an elaboration's case analysis binds static arguments",
                        "qiec-elaboration",
                    )
                self.inlined += 1
                branches.append(
                    branch.with_(
                        scope=StaticScopeId.derive(
                            "hefty-inline", str(branch.scope), self.inlined
                        ),
                        body=self._rescoped(branch.body),
                    )
                )
            return term.with_(
                branches=tuple(branches),
                otherwise=None
                if term.otherwise is None
                else self._rescoped(term.otherwise),
            )
        if isinstance(term, Bind):
            return term.with_(
                first=self._rescoped(term.first), then=self._rescoped(term.then)
            )
        if isinstance(term, If):
            return term.with_(
                then=self._rescoped(term.then), otherwise=self._rescoped(term.otherwise)
            )
        return term


def elaborate_higher_order(
    module: QiecModule, elaborations: tuple[HigherOrderElaboration, ...]
) -> QiecModule:
    """Elaborate every request to the given instances throughout a module.

    Parameters
    ----------
    module : QiecModule
        The checked module, in which the elaborated instances' operations
        may take function values.
    elaborations : tuple[HigherOrderElaboration, ...]
        The elaborator of each elaborated instance.

    Returns
    -------
    QiecModule
        The module with every such request replaced by its elaboration at
        the request, and every row rewritten. The module itself when there
        is nothing to elaborate.

    Raises
    ------
    KernelError
        If an elaborator does not qualify (`elaborator_obstacle`), an
        instance has two elaborators, an elaborated instance is handled, or
        elaborations request each other without end.
    """
    if not elaborations:
        return module
    handlers = {item.id: item for item in module.handlers}
    selected: dict[EffectInstanceId, HandlerDef] = {}
    for elaboration in elaborations:
        handler = handlers[elaboration.handler]
        reason = elaborator_obstacle(handler)
        if reason is not None:
            raise KernelError(reason, "qiec-elaboration")
        if elaboration.instance in selected:
            raise KernelError(
                f"instance {elaboration.instance} has two elaborators",
                "qiec-elaboration",
            )
        selected[elaboration.instance] = handler
    elaborator = _Elaborator(module, selected)
    computations: list[NamedComputation] = []
    for computation in module.computations:
        fresh = _LocalNames(computation, prefix="__hefty")
        computations.append(elaborator.node(computation, fresh, 0))
    # Other handlers' clauses may request an elaborated instance too; the
    # elaborators themselves are elaborated where they are inlined.
    rewritten: list[HandlerDef] = []
    for handler in module.handlers:
        if handler.id in {item.id for item in selected.values()}:
            rewritten.append(handler)
            continue
        fresh = _LocalNames(handler, prefix="__hefty")
        rewritten.append(elaborator.node(handler, fresh, 0))
    elaborated = module.with_(
        computations=tuple(computations), handlers=tuple(rewritten)
    )
    # The declared row of a computation that requested an elaborated
    # instance becomes what the elaborator introduces; a handler the body
    # installs may answer some of that, so the body keeps the exact row it
    # has, beneath the declared calling type, as discharge does.
    registry = declaration_registry(elaborated)
    weakened: list[NamedComputation] = []
    for computation in elaborated.computations:
        declared = computation.type.effects
        if declared.tail is None and declared.entries:
            actual = _infer_named_body(computation, registry)
            if actual.result == computation.type.result and _strict_closed_subrow(
                actual.effects, declared
            ):
                computation = _WeakenedComputation(
                    id=computation.id,
                    name=computation.name,
                    telescope=computation.telescope,
                    parameters=computation.parameters,
                    body=computation.body,
                    type=computation.type,
                    origin=computation.origin,
                    predicates=computation.predicates,
                    body_effects=actual.effects,
                )
        weakened.append(computation)
    return elaborated.with_(computations=tuple(weakened))


__all__ = [
    "HigherOrderElaboration",
    "elaborate_higher_order",
    "elaborator_obstacle",
]
