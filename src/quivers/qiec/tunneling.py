"""Lexically scoped instances: requests from an open row tunnel past handlers.

A computation that is polymorphic in an effect row, such as one taking a
function ``f : A -> B !{| rho}``, is not given the instances ``rho`` stands
for. If it installs a handler for an instance ``i`` around an application of
``f``, a caller that instantiates ``rho`` with ``i`` must still see its own
requests answered by its own handler: the generic code cannot intercept an
instance it was not given [@biernacki2020binders]. QIEC enforces this by
*tunneling* [@zhang2019abstraction]. Elaboration wraps every call or
application whose row reaches ``i`` only through an open tail in a `Mask` of
``i``, once per handler of ``i`` the enclosing body installs around it, so
the request skips exactly those handlers. The kernel guard
(`check_tunneling`) rejects a body in which such a call or application is
left unmasked, and a call that is given ``i`` explicitly while it may also
reach ``i`` through a tail that does not lack ``i``: there the two requests
cannot be told apart, and the signature has to state ``rho lacks i``.

A tail is checked against the ``lacks`` constraints the declaration states
for its row variables, in its own row and in its parameters' function types,
never against constraints a body's row operations add, since those are not
promises the caller keeps.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

from quivers.qiec._models import QiecModel
from quivers.qiec.checking import KernelError
from quivers.qiec.effects import ComputationType, EffectRow
from quivers.qiec.identifiers import EffectInstanceId, RowVariableId
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    Case,
    Computation,
    Handle,
    If,
    Lambda,
    LetRec,
    Traverse,
    Loop,
    Local,
    Mask,
    NewInstance,
    SumCase,
    VariantCase,
    VariantSplit,
    WithTraceAddresses,
)
from quivers.qiec.types import FunctionType, TypeExpr

type _Declared = Mapping[RowVariableId, frozenset[EffectInstanceId]]
"""The instances each declared row variable is stated to lack."""


def _rows(type_: TypeExpr) -> Iterator[EffectRow]:
    """Every effect row a type mentions, through function types.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Yields
    ------
    EffectRow
        Each row of a function type in it, outermost first.
    """
    pending: list[QiecModel] = [type_]
    while pending:
        node = pending.pop()
        if isinstance(node, FunctionType):
            yield node.effects
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            if isinstance(value, QiecModel):
                pending.append(value)
            elif isinstance(value, tuple):
                pending.extend(
                    item
                    for item in cast(tuple[QiecModel, ...], value)
                    if isinstance(item, QiecModel)
                )


def declared_lacks(type_: ComputationType, parameters: tuple[Local, ...]) -> _Declared:
    """The ``lacks`` constraints a declaration states for its row variables.

    Parameters
    ----------
    type_ : ComputationType
        The declared calling type.
    parameters : tuple[Local, ...]
        The declared value parameters.

    Returns
    -------
    Mapping[RowVariableId, frozenset[EffectInstanceId]]
        For each row variable the declaration mentions, the instances it
        is stated to lack.
    """
    found: dict[RowVariableId, frozenset[EffectInstanceId]] = {}
    rows = [type_.effects, *_rows(type_.result)]
    for parameter in parameters:
        rows.extend(_rows(parameter.type))
    for row in rows:
        if row.tail is not None:
            found[row.tail.identity] = found.get(
                row.tail.identity, frozenset()
            ) | frozenset(row.tail.lacks)
    return found


def _abstract(row: EffectRow, instance: EffectInstanceId, declared: _Declared) -> bool:
    """Whether a row may reach an instance through its open tail.

    Parameters
    ----------
    row : EffectRow
        The row of a call or an application.
    instance : EffectInstanceId
        The instance a handler in scope handles.
    declared : Mapping[RowVariableId, frozenset[EffectInstanceId]]
        The declaration's stated constraints.

    Returns
    -------
    bool
        True when the row has a tail whose stated constraints do not
        exclude ``instance``.
    """
    if row.tail is None:
        return False
    stated = declared.get(row.tail.identity, frozenset(row.tail.lacks))
    return instance not in stated


def _ambiguous(subject: str, instance: EffectInstanceId) -> KernelError:
    """The refusal of a call given an instance it may also reach abstractly.

    Parameters
    ----------
    subject : str
        The call or application.
    instance : EffectInstanceId
        The instance.

    Returns
    -------
    KernelError
        The diagnostic.
    """
    return KernelError(
        f"{subject} requests instance {instance} explicitly and may also reach "
        f"it through an open row whose variable is not declared to lack it, "
        f"so a handler here could intercept a request it was not given; "
        f"declare the row variable `lacks` the instance",
        "qiec-tunnel",
    )


class _Tunnel:
    """Insert the masks one declaration body needs.

    Parameters
    ----------
    declared : Mapping[RowVariableId, frozenset[EffectInstanceId]]
        The declaration's stated row constraints.
    """

    def __init__(self, declared: _Declared) -> None:
        self.declared = declared

    def term(
        self, term: Computation, handled: tuple[EffectInstanceId, ...]
    ) -> Computation:
        """Mask the calls and applications of one term.

        Parameters
        ----------
        term : Computation
            The term.
        handled : tuple[EffectInstanceId, ...]
            The instances of the handlers this body installs around the
            term, outermost first, one entry per handler.

        Returns
        -------
        Computation
            The term with its masks.

        Raises
        ------
        KernelError
            If a call is given an instance it may also reach abstractly.
        """
        term = self._values(term)
        if isinstance(term, Call | Apply):
            masked: Computation = term
            subject = (
                f"the call of `{term.name}`"
                if isinstance(term, Call)
                else "a function application"
            )
            for instance in reversed(handled):
                if not _abstract(term.effects, instance, self.declared):
                    continue
                if term.effects.contains(instance):
                    raise _ambiguous(subject, instance)
                masked = Mask(instance=instance, body=masked)
            return masked
        if isinstance(term, Handle):
            return term.with_(
                computation=self.term(term.computation, (*handled, term.instance))
            )
        if isinstance(term, Bind):
            return term.with_(
                first=self.term(term.first, handled), then=self.term(term.then, handled)
            )
        if isinstance(term, If):
            return term.with_(
                then=self.term(term.then, handled),
                otherwise=self.term(term.otherwise, handled),
            )
        if isinstance(term, Case):
            return term.with_(
                branches=tuple(
                    branch.with_(body=self.term(branch.body, handled))
                    for branch in term.branches
                )
            )
        if isinstance(term, VariantCase | SumCase):
            return term.with_(
                branches=tuple(
                    branch.with_(body=self.term(branch.body, handled))
                    for branch in term.branches
                )
            )
        if isinstance(term, VariantSplit):
            return term.with_(
                left=term.left.with_(body=self.term(term.left.body, handled)),
                right=term.right.with_(body=self.term(term.right.body, handled)),
            )
        if isinstance(term, LetRec):
            return term.with_(
                bindings=tuple(
                    binding.with_(function=self._function(binding.function))
                    for binding in term.bindings
                ),
                body=self.term(term.body, handled),
            )
        if isinstance(term, NewInstance | WithTraceAddresses | Mask | Traverse | Loop):
            return term.with_(body=self.term(term.body, handled))
        return term

    def _function(self, function: Lambda) -> Lambda:
        """Mask the body of a function value, which starts with no handler.

        Parameters
        ----------
        function : Lambda
            The function value.

        Returns
        -------
        Lambda
            The function with its body masked.
        """
        return function.with_(body=self.term(function.body, ()))

    def _values(self, term: Computation) -> Computation:
        """Mask the bodies of the function values a term's values build.

        Parameters
        ----------
        term : Computation
            The term.

        Returns
        -------
        Computation
            The term with its function values' bodies masked.
        """
        changes: dict[str, QiecModel | tuple[QiecModel, ...] | str | int | None] = {}
        for name in type(term).__field_specs__:
            value = getattr(term, name)
            if isinstance(value, Computation.__value__):
                continue
            moved = self._value(value)
            if moved is not value:
                changes[name] = moved
        return term.with_(**changes) if changes else term

    def _value(
        self, node: QiecModel | tuple[QiecModel, ...] | str | int | None
    ) -> QiecModel | tuple[QiecModel, ...] | str | int | None:
        """Rebuild a value with its function bodies masked.

        Parameters
        ----------
        node : QiecModel | tuple[QiecModel, ...] | str | int | None
            A field of a term.

        Returns
        -------
        QiecModel | tuple[QiecModel, ...] | str | int | None
            The field, rebuilt only where a function value changed.
        """
        if isinstance(node, Lambda):
            return self._function(node)
        if isinstance(node, tuple):
            items = tuple(self._value(item) for item in node)
            if all(a is b for a, b in zip(node, items, strict=True)):
                return node
            return cast(tuple[QiecModel, ...], items)
        if isinstance(node, QiecModel) and not isinstance(
            node, Computation.__value__ | EffectRow
        ):
            changes: dict[
                str, QiecModel | tuple[QiecModel, ...] | str | int | None
            ] = {}
            for name in type(node).__field_specs__:
                value = getattr(node, name)
                moved = self._value(value)
                if moved is not value:
                    changes[name] = moved
            return node.with_(**changes) if changes else node
        return node


def tunnel_body(
    type_: ComputationType, parameters: tuple[Local, ...], body: Computation
) -> Computation:
    """Insert the masks a declaration's body needs.

    Parameters
    ----------
    type_ : ComputationType
        The declared calling type.
    parameters : tuple[Local, ...]
        The declared value parameters.
    body : Computation
        The body, without masks.

    Returns
    -------
    Computation
        The body with one mask per handler of an instance around each call
        or application that reaches that instance only through an open
        tail not stated to lack it.

    Raises
    ------
    KernelError
        If a call or application is given an instance explicitly and may
        also reach it through such a tail.
    """
    return _Tunnel(declared_lacks(type_, parameters)).term(body, ())


def _scopes(
    term: Computation, scopes: tuple[tuple[str, EffectInstanceId], ...]
) -> Iterator[tuple[Call | Apply, tuple[tuple[str, EffectInstanceId], ...]]]:
    """Every call and application of a body with the scopes around it.

    Parameters
    ----------
    term : Computation
        The body.
    scopes : tuple[tuple[str, EffectInstanceId], ...]
        The handlers (``"handle"``) and masks (``"mask"``) around the
        term within its declaration, outermost first.

    Yields
    ------
    tuple[Call | Apply, tuple[tuple[str, EffectInstanceId], ...]]
        Each call or application and the scopes around it. A function
        value's body is yielded with no scope: it runs where it is
        applied.
    """
    pending: list[tuple[QiecModel, tuple[tuple[str, EffectInstanceId], ...]]] = [
        (term, scopes)
    ]
    while pending:
        node, around = pending.pop()
        if isinstance(node, Call | Apply):
            yield node, around
        inner = around
        if isinstance(node, Handle):
            inner = (*around, ("handle", node.instance))
        elif isinstance(node, Mask):
            inner = (*around, ("mask", node.instance))
        elif isinstance(node, Lambda):
            inner = ()
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            items = value if isinstance(value, tuple) else (value,)
            for item in items:
                if isinstance(item, QiecModel) and not isinstance(
                    item, EffectRow | TypeExpr.__value__
                ):
                    pending.append((item, inner))


def check_tunneling(
    type_: ComputationType,
    parameters: tuple[Local, ...],
    body: Computation,
    *,
    subject: str,
) -> None:
    """Reject a body in which generic code could intercept a request.

    Parameters
    ----------
    type_ : ComputationType
        The declared calling type.
    parameters : tuple[Local, ...]
        The declared value parameters.
    body : Computation
        The body.
    subject : str
        The declaration, named in a diagnostic.

    Raises
    ------
    KernelError
        If a handler the body installs could answer a request that a call
        or application reaches through an open tail not stated to lack its
        instance, without a mask routing the request past it; or if such
        a call is also given the instance explicitly.
    """
    declared = declared_lacks(type_, parameters)
    for node, around in _scopes(body, ()):
        instances = {instance for _, instance in around}
        for instance in instances:
            if not _abstract(node.effects, instance, declared):
                continue
            skipped = 0
            exposed = False
            for kind, scoped in reversed(around):
                if scoped != instance:
                    continue
                if kind == "mask":
                    skipped += 1
                elif skipped:
                    skipped -= 1
                else:
                    exposed = True
                    break
            if not exposed:
                continue
            what = (
                f"the call of `{node.name}`"
                if isinstance(node, Call)
                else "a function application"
            )
            if node.effects.contains(instance):
                raise _ambiguous(f"{subject}: {what}", instance)
            raise KernelError(
                f"{subject}: a handler of instance {instance} installed around "
                f"{what} could answer requests that reach it through an open row "
                f"it was not given; mask the instance there",
                "qiec-tunnel",
            )


__all__ = ["check_tunneling", "declared_lacks", "tunnel_body"]
