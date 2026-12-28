"""Checked rule guards: decidable, pure and total predicates over matched values.

A rule guard decides a side condition on the ground values a rule
instance matched. The chart stays the least fixed point of its rules only
when that decision is a function of the ground instance, so a guard is a
closed computation that is pure (its effect row is empty), total (it
terminates on every argument, without failing) and decidable (it compares
only values whose equality is decidable). `_check_guard_body` states that
check once; every route that admits a guard calls it.

The values a guard may read and build are the guard's carriers: ``Int``,
``Bool``, ``String`` and ``Unit``, products of carriers, and every closed
unindexed family whose constructors' fields are carriers again, such as the deduction's own
``Item`` family and the declared data types its slots hold.

A guard may call a recursive computation that the size-change check
(`quivers.qiec.totality.prove_total`) proves total. Such a call is not
inlined: the presentation carries the recursive computation and every
computation it reaches, scoped to the presentation's module, and every
reader of the presentation evaluates the guard with them. Each carried
body is checked in the guard's fragment, and the check is run again on
the carried bodies wherever the presentation is checked, so no reader
trusts the compiler that carried them.

A guard that reads a matched term (`_TermGuard`) carries the declarations
it reads with it: the deduction's item family and the data families its
slots hold, the labels by which the presentation's ground terms name their
constructors, and every further family its body reaches. A matched ground
value is read at the parameter's type by `DeductionTerms`, the one reading
of a deduction's ground terms as runtime values.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from functools import cached_property
from types import MappingProxyType
from typing import cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._ground_values import MalformedTerm
from quivers.qiec._held_types import HeldTypes, OpenedFamily
from quivers.qiec.axes import constructor_field_types, product_components
from quivers.qiec.checking import KernelError, _computation_static_scopes
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import EMPTY_ROW, ComputationType
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.kinds import IndexBinder, Telescope
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import is_member_of, member_name, member_path
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_computation,
    substitute_local,
    substitute_type,
    substitute_row,
)
from quivers.qiec.rules import (
    PRESENTATION_PROTOCOL,
    Ground,
    Rule,
    RuleError,
    RulePresentation,
)
from quivers.qiec.totality import (
    TotalityError,
    prove_total,
    recursive_computations,
)
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    Computation,
    ConstructorValue,
    If,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    UNIT,
    StaticArgument,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    render_static,
    scalar_sort_type,
)

_SCALARS = (INT, BOOL, STRING, UNIT)
"""The builtin carriers, whose equality is decidable."""

_ALLOWED = (
    "a computation a rule evaluates is a pure, total function of the values the "
    "rule matched, and a guard returns Bool: it may compare and compute Int, Bool and String values and the "
    "deduction's terms with total primitives, literals, constructors, `if`, "
    "`case`, and calls of pure computations, a recursive one when Quivers "
    "proves it total by the size-change check"
)
"""What every refusal of a guard or a view's computation says is allowed."""


class GuardCarriers:
    """The values a guard may read and build, by the families declaring them.

    A type is a carrier when it is a builtin scalar with decidable
    equality, a product of carriers, whose equality is componentwise, or a
    closed unindexed family, declared here, all of whose constructors'
    fields are carriers at the type's arguments.

    Parameters
    ----------
    families : Mapping[TypeConstructorRef, FamilyDecl]
        The families a guard may name, by the type constructor each
        introduces.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        Their constructors.
    """

    def __init__(
        self,
        families: Mapping[TypeConstructorRef, FamilyDecl],
        constructors: Mapping[ConstructorId, ConstructorDecl],
    ) -> None:
        self.families = families
        self.constructors = constructors
        self._decided: dict[TypeExpr, str | None] = {}
        self._assumed: dict[TypeExpr, None] = {}
        self._held = HeldTypes(self._opened)

    def _opened(self, type_: TypeApplication) -> OpenedFamily | None:
        """The family a type applies, with the constructors declared here.

        Parameters
        ----------
        type_ : TypeApplication
            The application.

        Returns
        -------
        OpenedFamily or None
            The family, or ``None`` for a type none of the families declares.
        """
        family = self.families.get(type_.constructor)
        if family is None:
            return None
        return OpenedFamily(
            family=family,
            constructors=tuple(
                self.constructors[identity]
                for identity in family.constructors
                if identity in self.constructors
            ),
        )

    @classmethod
    def of(
        cls, families: Iterable[FamilyDecl], constructors: Iterable[ConstructorDecl]
    ) -> GuardCarriers:
        """The carriers of a set of declarations.

        Parameters
        ----------
        families : Iterable[FamilyDecl]
            The families.
        constructors : Iterable[ConstructorDecl]
            Their constructors.

        Returns
        -------
        GuardCarriers
            The carriers those declarations admit.
        """
        return cls(
            {family.type_constructor: family for family in families},
            {constructor.id: constructor for constructor in constructors},
        )

    def refusal(self, type_: TypeExpr) -> str | None:
        """Why a type is no carrier, or ``None`` when it is one.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        str or None
            A clause naming the type and the property it lacks.
        """
        if type_ in _SCALARS:
            return None
        if type_ in self._decided:
            return self._decided[type_]
        if type_ in self._assumed:
            return None
        # A recursive family is a carrier when its other fields are, so a type
        # is assumed to be one inside its own fields. A refusal found under
        # assumptions stands without them; an acceptance stands once the
        # outermost type, whose fields hold all those assumed, is accepted.
        outermost = not self._assumed
        self._assumed[type_] = None
        reason = self._family_refusal(type_)
        if reason is not None:
            self._decided[type_] = reason
        elif outermost:
            self._decided.update(self._assumed)
        if outermost:
            self._assumed.clear()
        return reason

    def _family_refusal(self, type_: TypeExpr) -> str | None:
        """Why a non-scalar type is no carrier.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        str or None
            The reason, or ``None`` for a carrier.
        """
        components = product_components(type_)
        if components is not None:
            for component in components:
                inner = self.refusal(component)
                if inner is not None:
                    return f"{render_static(type_)}, whose component is {inner}"
            return None
        family = (
            self.families.get(type_.constructor)
            if isinstance(type_, TypeApplication)
            else None
        )
        if not isinstance(type_, TypeApplication) or family is None:
            return f"{render_static(type_)}, whose equality a guard cannot decide"
        if not family.closed or family.indices:
            return (
                f"{family.name}, which is not a closed family without indices, "
                "so its equality is not decided structurally"
            )
        if self._held.holds_ever_larger(type_) and any(
            isinstance(outer, TypeApplication)
            and outer.constructor == type_.constructor
            and outer != type_
            for outer in self._assumed
        ):
            # The fields are being read at other arguments. What is new at
            # these are the arguments themselves, at the places they are held.
            for argument in self._held.held_arguments(type_):
                inner = self.refusal(argument)
                if inner is not None:
                    return f"{family.name}, which holds {inner}"
            return None
        for identity in family.constructors:
            constructor = self.constructors.get(identity)
            if constructor is None:
                return f"{family.name}, one of whose constructors is not declared"
            for field in constructor_field_types(family, constructor, type_):
                inner = self.refusal(field)
                if inner is not None:
                    return (
                        f"{family.name}, whose constructor {constructor.name!r} "
                        f"holds {inner}"
                    )
        return None


def _refuse(computation: NamedComputation, culprit: str) -> RuleError:
    """The one refusal of a computation a rule evaluates, and what one may do.

    Parameters
    ----------
    computation : NamedComputation
        The guard, or the computation of a view.
    culprit : str
        What it does that is not allowed.

    Returns
    -------
    RuleError
        The refusal, naming the guard.
    """
    role = "guard" if computation.type.result == BOOL else "computation"
    return RuleError(f"{role} {computation.name!r} {culprit}; {_ALLOWED}")


def _value_type(value: Value) -> TypeExpr | None:
    """The type of a fragment value, read off the value itself.

    Parameters
    ----------
    value : Value
        A variable, literal, constructor application, primitive
        application, tuple or projection.

    Returns
    -------
    TypeExpr or None
        Its type, or ``None`` for a value outside the fragment.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    if isinstance(value, ConstructorValue | PrimitiveApplication):
        return value.result_type
    if isinstance(value, TupleValue | Projection):
        return value.result_type
    return None


def _check_guard_body(
    computation: NamedComputation,
    carriers: GuardCarriers | None = None,
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    total: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    result: TypeExpr | None = BOOL,
) -> None:
    """Check that a guard is a decidable, pure and total Bool computation.

    This is the one statement of what a guard may be. The computation is
    closed (no static parameters, and its calls inlined by
    `inline_guard_calls`), pure (its effect row is empty), returns
    ``Bool``, and its parameters, locals and intermediate values are
    carriers. Its terms are returns, binds, ``if`` and ``case`` on a
    carrier, carrier literals and constructor applications, and
    applications of primitives that are total (every well-typed argument
    is in their domain) on carriers. With only total primitives and
    covering cases, it does not fail.

    A guard terminates: a call the inlining kept is a call of a recursive
    computation the guard carries (``total``), checked in the same
    fragment and proved total by `check_total_callees`.

    In a checking program a guard may also call an abstract computation
    (`QiecModule.abstract`), a member of a module parameter that the
    program states and does not define, at its specified type: a pure
    computation from carriers to a carrier. The guard is then a guard
    relative to the member, total when the member is, and each instance
    of the module discharges that on the member it supplies, whose body
    its own check inlines.

    Parameters
    ----------
    computation : NamedComputation
        The guard.
    carriers : GuardCarriers or None
        The families it may read and build; ``None`` for a guard that
        reads matched coordinates only, whose carriers are the scalars.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program the guard is
        checked in, by identity; empty for every program that is run.
    total : Mapping[ComputationId, NamedComputation]
        The recursive computations the guard carries, by identity.
    result : TypeExpr or None
        The type the computation must return: ``Bool`` for a guard, or
        ``None`` for a pure, total computation of the same fragment that
        returns any carrier.

    Raises
    ------
    RuleError
        Naming what the guard does that is not allowed, and stating what
        is.
    """
    admitted = carriers if carriers is not None else GuardCarriers({}, {})
    if computation.telescope:
        raise _refuse(computation, "has static parameters")
    if computation.type.effects != EMPTY_ROW:
        raise _refuse(computation, "performs effects")
    if result is not None and computation.type.result != result:
        raise _refuse(
            computation,
            f"returns {render_static(computation.type.result)}, not "
            f"{render_static(result)}",
        )
    if result is None:
        reason = admitted.refusal(computation.type.result)
        if reason is not None:
            raise _refuse(computation, f"returns a value of type {reason}")
    _check_fragment(computation, computation, admitted, abstract, total)


def _calls(body: Computation) -> Iterator[Call]:
    """Visit calls in one body without following its dependencies.

    Parameters
    ----------
    body : Computation
        The computation to inspect.

    Yields
    ------
    Call
        Each call made directly by the body.
    """
    pending: list[HeldValue] = [body]
    while pending:
        node = pending.pop()
        if isinstance(node, Call):
            yield node
        elif isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)


def _closed_callees(
    guard: NamedComputation, total: Mapping[ComputationId, NamedComputation]
) -> Iterator[NamedComputation]:
    """Check each closed use of a helper, retaining the original for execution.

    A call may choose a different instance on another path. On a cycle,
    require a return to the same static arguments, so that checking the
    instances terminates even before the size-change proof is checked.

    Parameters
    ----------
    guard : NamedComputation
        The guard whose calls to check.
    total : Mapping[ComputationId, NamedComputation]
        The computations reached from the guard, by identity.

    Yields
    ------
    NamedComputation
        Each computation instantiated at the static arguments of a call.

    Raises
    ------
    RuleError
        If a call fails to instantiate its telescope or changes static
        arguments on a recursive cycle.
    """
    if not any(c.telescope for c in total.values()):
        yield from total.values()
        return
    type Arguments = tuple[StaticArgument, ...]
    checked: set[tuple[ComputationId, Arguments]] = set()
    pending: list[tuple[NamedComputation, dict[ComputationId, Arguments]]] = [
        (guard, {})
    ]
    while pending:
        owner, path = pending.pop()
        for call in _calls(owner.body):
            callee = total.get(call.callee)
            if callee is None:
                continue
            arguments = call.static_arguments
            if call.callee in path and path[call.callee] != arguments:
                raise _refuse(
                    guard,
                    f"calls {callee.name!r} with changing static arguments on a recursive cycle",
                )
            key = (call.callee, arguments)
            if key in checked:
                continue
            checked.add(key)
            if callee.telescope or arguments:
                try:
                    substitution = instantiate_telescope(callee.telescope, arguments)
                except (KernelError, TypeError, ValueError) as error:
                    raise _refuse(
                        guard,
                        f"calls {callee.name!r} with invalid static arguments: {error}",
                    ) from error
                callee = callee.with_(
                    telescope=(),
                    parameters=tuple(
                        substitute_local(param, substitution)
                        for param in callee.parameters
                    ),
                    type=ComputationType(
                        result=substitute_type(callee.type.result, substitution),
                        effects=substitute_row(callee.type.effects, substitution),
                    ),
                    body=substitute_computation(callee.body, substitution),
                )
            yield callee
            pending.append((callee, {**path, call.callee: arguments}))


def check_total_callees(
    guard: NamedComputation,
    total: Mapping[ComputationId, NamedComputation],
    carriers: GuardCarriers | None = None,
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
) -> None:
    """Check the recursive computations a guard carries, and prove them total.

    Each carried computation is a closed, pure computation from carriers
    to a carrier whose body lies in the guard's fragment and calls only
    carried or abstract computations, and together they are proved total
    by the size-change check, which takes an abstract computation as total
    and never counts its result as smaller.

    Parameters
    ----------
    guard : NamedComputation
        The guard, named in every refusal.
    total : Mapping[ComputationId, NamedComputation]
        The carried computations, by identity.
    carriers : GuardCarriers or None
        The families the guard may read and build; ``None`` for scalars
        only.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity.

    Raises
    ------
    RuleError
        Naming the guard, the carried computation and what it does that is
        not allowed, or the cycle of calls the check does not prove
        decreasing.
    """
    if not total:
        return
    admitted = carriers if carriers is not None else GuardCarriers({}, {})
    for callee in _closed_callees(guard, total):
        if callee.type.effects != EMPTY_ROW:
            raise _refuse(guard, f"calls {callee.name!r}, which performs effects")
        reason = admitted.refusal(callee.type.result)
        if reason is not None:
            raise _refuse(
                guard, f"calls {callee.name!r}, which returns a value of type {reason}"
            )
        _check_fragment(guard, callee, admitted, abstract, total)
    try:
        prove_total(tuple(total.values()), total, frozenset(abstract))
    except TotalityError as refusal:
        raise _refuse(
            guard,
            "calls a recursive computation that Quivers does not prove total "
            f"by the size-change check: {refusal}",
        ) from refusal


def _check_fragment(
    guard: NamedComputation,
    owner: NamedComputation,
    admitted: GuardCarriers,
    abstract: Mapping[ComputationId, NamedComputation],
    total: Mapping[ComputationId, NamedComputation],
) -> None:
    """Check that one body, the guard's or a carried one, is in the fragment.

    Parameters
    ----------
    guard : NamedComputation
        The guard, named in every refusal.
    owner : NamedComputation
        The computation whose body is checked: the guard, or a recursive
        computation it carries.
    admitted : GuardCarriers
        The families the body may read and build.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity.
    total : Mapping[ComputationId, NamedComputation]
        The recursive computations the guard carries, by identity.

    Raises
    ------
    RuleError
        Naming the guard, the carried computation when the body is one,
        and what the body does that is not allowed.
    """

    def refuse(culprit: str) -> RuleError:
        """The refusal of what the body does.

        Parameters
        ----------
        culprit : str
            What the body does that is not allowed.

        Returns
        -------
        RuleError
            The refusal, naming the guard and the carried computation.
        """
        if owner.id == guard.id:
            return _refuse(guard, culprit)
        return _refuse(guard, f"calls {owner.name!r}, which {culprit}")

    def carrier(type_: TypeExpr | None, what: str) -> None:
        """Refuse a value whose type is no carrier.

        Parameters
        ----------
        type_ : TypeExpr or None
            The value's type, ``None`` when it has none in the fragment.
        what : str
            The value, for the refusal.

        Raises
        ------
        RuleError
            If the type is no carrier.
        """
        if type_ is None:
            raise refuse(f"computes {what} outside the fragment")
        reason = admitted.refusal(type_)
        if reason is not None:
            raise refuse(f"reads {what} of type {reason}")

    for parameter in owner.parameters:
        carrier(parameter.type, f"the parameter {parameter.name!r}")
    pending: list[Computation | Value] = [owner.body]
    while pending:
        term = pending.pop()
        match term:
            case Return(value=value):
                pending.append(value)
            case Bind(binder=binder, first=first, then=then):
                carrier(binder.type, f"the local {binder.name!r}")
                pending.extend((first, then))
            case If(condition=condition, then=then, otherwise=otherwise):
                pending.extend((condition, then, otherwise))
            case Case(
                scrutinee=scrutinee,
                motive=motive,
                branches=branches,
                otherwise=otherwise,
            ):
                carrier(_value_type(scrutinee), "a case scrutinee")
                if motive.indices or any(
                    branch.static_arguments for branch in branches
                ):
                    raise refuse("analyses an indexed family")
                carrier(motive.result_type, "a case result")
                for branch in branches:
                    if branch.constructor not in admitted.constructors:
                        raise refuse("matches a constructor it does not declare")
                    for field in branch.fields:
                        carrier(field.type, f"the field {field.name!r}")
                    pending.append(branch.body)
                if otherwise is not None:
                    pending.append(otherwise)
                pending.append(scrutinee)
            case PrimitiveApplication(name=name, arguments=arguments):
                signature = PRIMITIVES.get(name)
                if signature is None or not signature.total:
                    raise refuse(
                        f"applies `{name}`, which is not total: some well-typed "
                        "arguments are outside its domain",
                    )
                carrier(term.result_type, f"the result of `{name}`")
                for argument in arguments:
                    carrier(_value_type(argument), f"an argument of `{name}`")
                pending.extend(arguments)
            case ConstructorValue(constructor=constructor, fields=fields):
                if constructor not in admitted.constructors:
                    raise refuse("builds a value of a family it does not declare")
                carrier(term.result_type, "a constructed value")
                pending.extend(fields)
            case TupleValue(items=items):
                carrier(term.result_type, "a tuple")
                pending.extend(items)
            case Projection(value=whole):
                carrier(term.result_type, "a projection")
                pending.append(whole)
            case Var(local=local):
                carrier(local.type, f"the variable {local.name!r}")
            case LiteralValue(type=type_):
                carrier(type_, "a literal")
            case Call(callee=callee, arguments=arguments) if callee in abstract:
                stated = abstract[callee]
                if stated.telescope or term.static_arguments:
                    raise refuse(
                        f"calls {stated.name!r}, a member of a module parameter with "
                        "static parameters, whose instances a guard cannot type",
                    )
                if stated.type.effects != EMPTY_ROW:
                    raise refuse(
                        f"calls {stated.name!r}, a member of a module parameter "
                        "that performs effects",
                    )
                carrier(stated.type.result, f"the result of {stated.name!r}")
                for parameter in stated.parameters:
                    carrier(parameter.type, f"an argument of {stated.name!r}")
                pending.extend(arguments)
            case Call(callee=callee, arguments=arguments) if callee in total:
                carried = total[callee]
                carrier(term.result_type, f"the result of {carried.name!r}")
                pending.extend(arguments)
            case Call(name=name):
                raise refuse(f"calls {name!r}, which is not inlined")
            case _:
                raise refuse(
                    f"uses a {type(term).__name__} term, which handles, performs or "
                    "allocates",
                )


def inline_guard_calls(
    computation: NamedComputation,
    computations: Mapping[ComputationId, NamedComputation],
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
) -> NamedComputation:
    """Replace each call in a guard by the callee's body, but recursive ones.

    A guard is closed: the presentation carries it with the recursive
    computations it calls, and the chart, the certificate check and every
    target decide it without the module's other computations. A call of a
    computation that reaches no cycle of calls is therefore inlined. The
    callee's static arguments are substituted into its telescope, its
    parameters are renamed to fresh locals bound to the call's arguments,
    so neither the arguments nor the surrounding body are captured, and
    its own calls are inlined in turn.

    A call of a computation on a cycle of calls stays. A guard must
    terminate, so the guard is first proved total by the size-change
    check (`quivers.qiec.totality.prove_total`), with every computation
    it reaches; the computations a kept call reaches are then the
    guard's carried computations (`total_callees`). A call of an abstract
    computation of a checking program has no body to inline: it stays,
    and `_check_guard_body` checks it at the member's specified type.

    Parameters
    ----------
    computation : NamedComputation
        The guard.
    computations : Mapping[ComputationId, NamedComputation]
        The checked computations the guard may reach, by identity.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program the guard is
        lowered in, by identity; empty for every program that is run.

    Returns
    -------
    NamedComputation
        The guard with no call left but calls of recursive and abstract
        computations, or the guard itself when it calls nothing else.

    Raises
    ------
    RuleError
        If a callee is not a checked computation, takes static arguments
        that do not instantiate its telescope, or the guard reaches a
        cycle of calls that the size-change check does not prove
        decreasing, naming the call along it without a decrease.
    """
    visible = {
        identity: item
        for identity, item in computations.items()
        if identity not in abstract
    }
    recursive = recursive_computations((computation,), visible)
    if recursive:
        try:
            prove_total((computation,), visible, frozenset(abstract))
        except TotalityError as refusal:
            raise _refuse(
                computation,
                "reaches a recursive computation that Quivers does not prove "
                f"total by the size-change check: {refusal}",
            ) from refusal
    from quivers.qiec.state_specialization import _LocalNames, _relocate

    names = _LocalNames(computation, prefix="__guard")
    counter = [0]
    opened = set(_computation_static_scopes(computation.body))

    def renewed(body: Computation) -> Computation:
        """A callee's body whose case branches open scopes of their own.

        Parameters
        ----------
        body : Computation
            The body, its calls not yet inlined.

        Returns
        -------
        Computation
            The body, each static scope it shares with what is already
            inlined replaced throughout by one derived for this call.
        """
        scopes = _computation_static_scopes(body)
        renewal = {
            scope: StaticScopeId.derive("inlined-call", scope, counter[0])
            for scope in scopes
            if scope in opened
        }
        opened.update(renewal.get(scope, scope) for scope in scopes)
        if not renewal:
            return body
        # A scope's replacement leaves every node of the class it had.
        return cast(Computation, _with_scopes(body, renewal))

    def expand(call: Call) -> Computation:
        """The body a call stands for, its own calls inlined.

        Parameters
        ----------
        call : Call
            The call of a computation on no cycle.

        Returns
        -------
        Computation
            The callee's body under fresh bindings of its parameters.

        Raises
        ------
        RuleError
            If the callee cannot be inlined.
        """
        callee = computations.get(call.callee)
        if callee is None:
            raise _refuse(
                computation, f"calls {call.name!r}, which is not a checked computation"
            )
        parameters = callee.parameters
        body = callee.body
        if callee.telescope or call.static_arguments:
            try:
                substitution = instantiate_telescope(
                    callee.telescope, call.static_arguments
                )
            except (KernelError, TypeError, ValueError) as error:
                raise _refuse(
                    computation,
                    f"calls {callee.name!r} with static arguments that do not "
                    f"instantiate its telescope: {error}",
                ) from error
            parameters = tuple(
                substitute_local(parameter, substitution) for parameter in parameters
            )
            body = substitute_computation(body, substitution)
        counter[0] += 1
        # Calls splice a closed body into the caller. Its parameters and
        # its internal binders (including pattern fields) share one renaming.
        renamed: dict[str, str] = {}
        fresh = cast(tuple[Local, ...], _relocate(parameters, names, renamed))
        moved = cast(Computation, _relocate(renewed(body), names, renamed))
        inlined = inline(moved)
        for local, argument in reversed(tuple(zip(fresh, call.arguments, strict=True))):
            inlined = Bind(binder=local, first=Return(value=argument), then=inlined)
        return inlined

    def inline(term: Computation) -> Computation:
        """Inline the calls in the computation positions of one body.

        A chain of binds is walked in a loop, so its length costs no host
        stack; other terms are left for `_check_guard_body` to judge.

        Parameters
        ----------
        term : Computation
            The body.

        Returns
        -------
        Computation
            The body without calls of non-recursive computations in its
            computation positions.
        """
        chain: list[Bind] = []
        while isinstance(term, Bind):
            chain.append(term.with_(first=inline(term.first)))
            term = term.then
        if (
            isinstance(term, Call)
            and term.callee not in abstract
            and term.callee not in recursive
        ):
            term = expand(term)
        elif isinstance(term, If):
            term = term.with_(then=inline(term.then), otherwise=inline(term.otherwise))
        elif isinstance(term, Case):
            term = term.with_bodies(inline)
        for bind in reversed(chain):
            term = bind.with_(then=term)
        return term

    body = inline(computation.body)
    if body == computation.body:
        return computation
    return computation.with_(body=body)


def _with_scopes(
    term: HeldValue, renewal: Mapping[StaticScopeId, StaticScopeId]
) -> HeldValue:
    """A term with some of its static scopes replaced wherever it names them.

    Parameters
    ----------
    term : HeldValue
        The term, or a part of one.
    renewal : Mapping[StaticScopeId, StaticScopeId]
        The new scope of each replaced one.

    Returns
    -------
    HeldValue
        The term; the same object when it names none of them.
    """
    if isinstance(term, StaticScopeId):
        return renewal.get(term, term)
    if isinstance(term, tuple):
        parts = tuple(_with_scopes(item, renewal) for item in term)
        return parts if any(a is not b for a, b in zip(parts, term)) else term
    if isinstance(term, dx.Model):
        changes = {}
        for name in type(term).__field_specs__:
            held = getattr(term, name)
            part = _with_scopes(held, renewal)
            if part is not held:
                changes[name] = part
        return term.with_(**changes) if changes else term
    return term


def reached_callees(
    computation: NamedComputation,
    computations: Mapping[ComputationId, NamedComputation],
    abstract: Mapping[ComputationId, NamedComputation],
) -> tuple[NamedComputation, ...]:
    """The computations a guard's kept calls reach, as the module declares them.

    Parameters
    ----------
    computation : NamedComputation
        The guard, its non-recursive calls inlined (`inline_guard_calls`).
    computations : Mapping[ComputationId, NamedComputation]
        The checked computations of the owning module, by identity.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity;
        a call of one ends a path.

    Returns
    -------
    tuple of NamedComputation
        Every computation reached from a call in the guard's body, once,
        in identity order; empty for a guard that calls nothing but
        abstract computations.

    Raises
    ------
    RuleError
        If a reached call names no checked computation of the module.
    """
    reached: dict[ComputationId, NamedComputation] = {}
    pending = [computation.body]
    while pending:
        for node in _calls(pending.pop()):
            if node.callee in abstract or node.callee in reached:
                continue
            callee = computations.get(node.callee)
            if callee is None:
                raise _refuse(
                    computation,
                    f"calls {node.name!r}, which is not a checked computation",
                )
            reached[node.callee] = callee
            pending.append(callee.body)
    return tuple(reached[identity] for identity in sorted(reached, key=str))


def total_callees(
    computation: NamedComputation,
    computations: Mapping[ComputationId, NamedComputation],
    abstract: Mapping[ComputationId, NamedComputation],
    presentation: str,
) -> tuple[NamedComputation, ...]:
    """The computations a guard carries, in its presentation's module.

    Parameters
    ----------
    computation : NamedComputation
        The guard, its non-recursive calls inlined (`inline_guard_calls`).
    computations : Mapping[ComputationId, NamedComputation]
        The checked computations of the owning module, by identity.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity.
    presentation : str
        The name of the private rule module checking the guard.

    Returns
    -------
    tuple of NamedComputation
        Each computation `reached_callees` gives, declared in the rule
        module as the guard is (`_guard_in_scope`).

    Raises
    ------
    RuleError
        If a reached call names no checked computation of the module.
    """
    return tuple(
        _guard_in_scope(item, presentation)
        for item in reached_callees(computation, computations, abstract)
    )


def reached_declarations(
    computation: NamedComputation,
    families: Mapping[TypeConstructorRef, FamilyDecl],
    constructors: Mapping[ConstructorId, ConstructorDecl],
    roots: tuple[FamilyDecl, ...] = (),
    bodies: tuple[NamedComputation, ...] = (),
) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
    """The families a guard names, closed under their constructors' fields.

    Parameters
    ----------
    computation : NamedComputation
        The guard.
    families : Mapping[TypeConstructorRef, FamilyDecl]
        The module's families, by type constructor.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The module's constructors.
    roots : tuple of FamilyDecl
        Families included whether or not the body names them.
    bodies : tuple of NamedComputation
        The recursive computations the guard carries, whose bodies and
        parameter types it reads as well.

    Returns
    -------
    tuple of tuple of FamilyDecl and tuple of ConstructorDecl
        The families in name order, and their constructors in family
        order.
    """
    by_id = {family.id: family for family in families.values()}
    reached: dict[str, FamilyDecl] = {}
    pending: list[HeldValue] = [
        *roots,
        *(
            part
            for item in (computation, *bodies)
            for part in (
                item.body,
                item.type.result,
                *(parameter.type for parameter in item.parameters),
            )
        ),
    ]
    while pending:
        node = pending.pop()
        found: FamilyDecl | None = None
        if isinstance(node, FamilyDecl):
            found = node
        elif isinstance(node, TypeApplication):
            found = families.get(node.constructor)
            pending.extend(node.arguments)
        elif isinstance(node, ConstructorId):
            constructor = constructors.get(node)
            found = None if constructor is None else by_id.get(constructor.family)
        elif isinstance(node, tuple):
            pending.extend(node)
            continue
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
            continue
        if found is None or str(found.id) in reached:
            continue
        reached[str(found.id)] = found
        for identity in found.constructors:
            constructor = constructors.get(identity)
            if constructor is not None:
                pending.extend(field.type for field in constructor.fields)
    ordered = tuple(sorted(reached.values(), key=lambda family: family.name))
    return ordered, tuple(
        constructors[identity]
        for family in ordered
        for identity in family.constructors
        if identity in constructors
    )


class _TermGuard(NamedComputation):
    """A guard that reads matched terms, with the declarations it reads.

    The named computation keeps its identity, matched parameters and
    body. The capture holds the deduction's item family
    and its constructors, the labels by which the presentation's ground
    terms name item and data constructors, the applied type of each data
    label, and every further family the guard or the deduction's terms
    reach. The guard's origin module is the rule presentation, named by
    its deduction, so the captured item family is that deduction's
    generated ``Item`` member. In a checking program it also captures the
    abstract computations it calls (`QiecModule.abstract`), and it carries
    the recursive computations its kept calls reach (`total_callees`).
    """

    id: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    type: ComputationType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    term_labels: tuple[tuple[str, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    data_label_types: tuple[tuple[str, TypeApplication], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    families: tuple[FamilyDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    abstract: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    total: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @cached_property
    def item_type(self) -> TypeApplication:
        """Get the exact nominal type of a matched item.

        Returns
        -------
        TypeApplication
            The declaration's closed item type.
        """
        return TypeApplication(
            constructor=self.item_family.type_constructor, arguments=()
        )

    @cached_property
    def declarations(
        self,
    ) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
        """Every captured family and constructor, the item family first.

        Returns
        -------
        tuple of tuple of FamilyDecl and tuple of ConstructorDecl
            The families and their constructors.
        """
        return (
            (self.item_family, *self.families),
            (*self.item_constructors, *self.constructors),
        )

    @cached_property
    def terms(self) -> DeductionTerms:
        """The reading of the deduction's ground terms at their types.

        Returns
        -------
        DeductionTerms
            Built from the captured labels and declarations.
        """
        families, constructors = self.declarations
        return DeductionTerms(
            self.item_type,
            self.term_labels,
            self.data_label_types,
            MappingProxyType({item.id: item for item in constructors}),
            MappingProxyType({item.id: item for item in families}),
        )

    @dx.model_validator()
    def _closed_capture(self) -> None:
        """Require the capture to be the deduction's closed declarations.

        Raises
        ------
        RuleError
            If the item family is not the deduction's generated one, a
            captured family is repeated, open or indexed, its constructors
            are not exactly its declared ones, the labels disagree with
            the declarations, or the body is not a guard.
        """
        family = self.item_family
        families, constructors = self.declarations
        if (
            family.name != member_name(self.origin.module, "Item")
            or not family.closed
            or family.parameters
            or family.indices
            or tuple(item.id for item in self.item_constructors) != family.constructors
            or any(
                item.family != family.id
                or item.id != ConstructorId.declared(family.id, item.name)
                or not is_member_of(item.name, self.origin.module)
                or len(member_path(item.name, self.origin.module)) != 1
                for item in self.item_constructors
            )
        ):
            raise RuleError(
                "a term guard captures its deduction's closed generated item family"
            )
        if len({item.id for item in families}) != len(families) or tuple(
            item.id for item in self.constructors
        ) != tuple(
            identity for item in self.families for identity in item.constructors
        ):
            raise RuleError(
                "a term guard captures each family once, with exactly its constructors"
            )
        if any(
            item.family not in {owner.id for owner in families}
            or item.telescope
            or item.result_indices
            for item in constructors
        ):
            raise RuleError(
                "a term guard captures constructors without static parameters"
            )
        try:
            self.terms.validate(self.origin.module, family)
        except KernelError as error:
            raise RuleError(str(error), error.code) from error
        carriers = GuardCarriers.of(families, constructors)
        abstract = MappingProxyType({item.id: item for item in self.abstract})
        total = MappingProxyType({item.id: item for item in self.total})
        # A condition returns Bool, which the rule reading it requires
        # (`quivers.qiec.rules.RulePresentation`); a view returns any carrier.
        _check_guard_body(self, carriers, abstract, total, result=None)
        check_total_callees(self, total, carriers, abstract)

    def read(self, value: Ground, type_: TypeExpr) -> Ground | RuntimeConstructor | str:
        """Read a matched ground value as the guard's argument of a type.

        Parameters
        ----------
        value : Ground
            The grounding's value.
        type_ : TypeExpr
            The guard parameter's type.

        Returns
        -------
        Ground, RuntimeConstructor or str
            The integer as matched, the string, or the term's value.

        Raises
        ------
        RuleError
            If the value is not one of that type.
        """
        if type_ == INT:
            if type(value) is not int:
                raise RuleError("a matched position or integer must be a number")
            return value
        try:
            held = self.terms.write_value(value, type_, NumberDomain())
        except (MalformedTerm, KeyError, ValueError) as error:
            raise RuleError(
                f"a matched value {value!r} is no value of {render_static(type_)}"
            ) from error
        if isinstance(held, RuntimeConstructor | str):
            return held
        raise RuleError(
            f"a matched value {value!r} is no value of {render_static(type_)}"
        )


def reads_terms(guard: NamedComputation) -> bool:
    """Whether a guard takes the whole matched telescope.

    A guard all of whose parameters are ``Int`` reads the rule's matched
    coordinates; any other guard reads every matched variable, in
    telescope order.

    Parameters
    ----------
    guard : NamedComputation
        The guard.

    Returns
    -------
    bool
        True when some parameter is not ``Int``.
    """
    return any(parameter.type != INT for parameter in guard.parameters)


def _coordinate_arguments(rule: Rule) -> tuple[str, ...]:
    """Read the matched ``Int`` fields in the rule telescope's order.

    Parameters
    ----------
    rule
        The typed rule whose fields are matched.

    Returns
    -------
    tuple of str
        The matched coordinate names in order.
    """
    return tuple(
        binder.name
        for binder in rule.written
        if isinstance(binder, IndexBinder) and scalar_sort_type(binder.sort) == INT
    )


def _matched_arguments(rule: Rule, guard: NamedComputation) -> tuple[str, ...]:
    """Select the declared argument fragment in the existing telescope order.

    Parameters
    ----------
    rule
        The range-restricted rule.
    guard
        Its checked condition.

    Returns
    -------
    tuple of str
        The coordinate-only projection, or every variable the rule writes
        (`quivers.qiec.rules.Rule.written`).
    """
    if reads_terms(guard):
        return tuple(binder.name for binder in rule.written)
    return _coordinate_arguments(rule)


def matched_type(
    guard: NamedComputation, presentation: RulePresentation, rule: Rule, name: str
) -> TypeExpr | None:
    """The type at which a guard reads one matched variable of a rule.

    Parameters
    ----------
    guard : NamedComputation
        The guard.
    presentation : RulePresentation
        The presentation the rule belongs to.
    rule : Rule
        The rule.
    name : str
        One of its telescope's variables.

    Returns
    -------
    TypeExpr or None
        ``Int`` for a position or an integer, ``String`` for a string, the term's type
        for a term the guard captures, ``None`` for a term of a guard that
        reads no terms.

    Raises
    ------
    RuleError
        If the guard's captured terms have no types under the rule.
    """
    binder = next(
        (
            item
            for item in rule.telescope
            if item.name == name and isinstance(item, IndexBinder)
        ),
        None,
    )
    if binder is None:
        return None
    scalar = scalar_sort_type(binder.sort)
    if scalar is not None:
        return scalar
    if not isinstance(guard, _TermGuard):
        return None
    try:
        return guard.terms.variable_types(presentation, rule).get(name)
    except KernelError as error:
        raise RuleError(str(error), error.code) from error


def _matched_value(
    guard: NamedComputation, rule: Rule, name: str, parameter: Local, value: Ground
) -> Ground | RuntimeConstructor | str:
    """Pass the existing binding across the guard's checked value boundary.

    Parameters
    ----------
    guard
        The owning condition and its optional captured declarations.
    rule
        The rule whose binding supplied the argument.
    name
        The schematic variable's name.
    parameter
        The condition's corresponding value parameter.
    value
        The ground matching value.

    Returns
    -------
    Ground, RuntimeConstructor or str
        The existing ground value, or its value at the parameter's type.

    Raises
    ------
    RuleError
        If a term guard's argument is no value of its parameter's type.
    """
    if not isinstance(guard, _TermGuard):
        return value
    if not any(binder.name == name for binder in rule.telescope):
        raise RuleError(f"term guard argument {name!r} is not matched by the rule")
    return guard.read(value, parameter.type)


def view_image(
    presentation: RulePresentation, view: NamedComputation, values: tuple[Ground, ...]
) -> Ground:
    """Evaluate a view at ground values and read its image as a ground term.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation whose rule matches through the view.
    view : NamedComputation
        The view, a condition of the presentation that captures the
        declarations it reads and builds.
    values : tuple of Ground
        The values the rule matched, one per parameter of the view.

    Returns
    -------
    Ground
        The image, as the presentation's patterns match it.

    Raises
    ------
    RuleError
        If the view captures no declarations, as an abstract computation
        of a checking program does not, or a value or the image is no
        value of its type.
    """
    if not isinstance(view, _TermGuard):
        raise RuleError(
            f"the view {view.name!r} has no body to evaluate; only a checking "
            "program leaves one abstract, and it is not run"
        )
    image = presentation.guard_evaluator().evaluate(
        view.body,
        {
            parameter: view.read(value, parameter.type)
            for parameter, value in zip(view.parameters, values, strict=True)
        },
    )
    try:
        return view.terms.read(image, view.type.result)
    except MalformedTerm as error:
        raise RuleError(f"the view {view.name!r} built no matched term") from error


def _guard_in_scope(
    computation: NamedComputation, presentation: str
) -> NamedComputation:
    """Retain the guard in a rule presentation's private module envelope.

    Parameters
    ----------
    computation : NamedComputation
        The authored guard, with its stable computation identity.
    presentation : str
        The lexical rule presentation's module name.

    Returns
    -------
    NamedComputation
        The same signature, parameters, identity, and body, with a
        declaration origin in the nested module.
    """
    return computation.with_(
        origin=computation.origin.with_(
            module=presentation, source_protocol=PRESENTATION_PROTOCOL
        )
    )


class GuardScope(ValueModel):
    """What a deduction's guards may read: its terms and the module's families.

    Parameters
    ----------
    item_family : FamilyDecl
        The deduction's closed generated ``Item`` family.
    item_constructors : tuple[ConstructorDecl, ...]
        Its constructors, in family order.
    term_labels : tuple[tuple[str, ConstructorId], ...]
        Every label by which the presentation's ground terms name an item
        or data constructor, with the constructor.
    data_label_types : tuple[tuple[str, TypeApplication], ...]
        The applied family each data label builds.
    families : tuple[FamilyDecl, ...]
        The containing module's families.
    constructors : tuple[ConstructorDecl, ...]
        The containing module's constructors.
    """

    item_family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    term_labels: tuple[tuple[str, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    data_label_types: tuple[tuple[str, TypeApplication], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    families: tuple[FamilyDecl, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @cached_property
    def families_by_type(self) -> Mapping[TypeConstructorRef, FamilyDecl]:
        """The module's families by the type constructor each introduces.

        Returns
        -------
        Mapping[TypeConstructorRef, FamilyDecl]
            The index.
        """
        return MappingProxyType(
            {family.type_constructor: family for family in self.families}
        )

    @cached_property
    def constructors_by_id(self) -> Mapping[ConstructorId, ConstructorDecl]:
        """The module's constructors by identity.

        Returns
        -------
        Mapping[ConstructorId, ConstructorDecl]
            The index.
        """
        return MappingProxyType({item.id: item for item in self.constructors})


def _term_guard_in_scope(
    computation: NamedComputation,
    presentation: str,
    scope: GuardScope,
    abstract: Mapping[ComputationId, NamedComputation],
    callees: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
) -> _TermGuard:
    """Capture the declarations a term guard reads alongside its body.

    Parameters
    ----------
    computation : NamedComputation
        The checked computation from the owning QIEC module.
    presentation : str
        The name of the private rule module checking the guard.
    scope : GuardScope
        The deduction's terms and the module's declarations.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity.
    callees : Mapping[ComputationId, NamedComputation]
        The checked computations of the owning module, by identity, from
        which the recursive computations the guard calls are carried.

    Returns
    -------
    _TermGuard
        The same computation, scoped to the rule module and carrying its
        exact type dependencies, the abstract computations it calls and
        the recursive computations it carries.
    """
    total = total_callees(computation, callees, abstract, presentation)
    families = scope.families_by_type
    constructors = scope.constructors_by_id
    label_families = {
        constructors[identity].family
        for _, identity in scope.term_labels
        if identity in constructors
    }
    roots = tuple(
        family
        for family in scope.families
        if family.id in label_families and family.id != scope.item_family.id
    )
    reached, reached_constructors = reached_declarations(
        computation, families, constructors, roots, total
    )
    return _TermGuard(
        id=computation.id,
        name=computation.name,
        telescope=computation.telescope,
        parameters=computation.parameters,
        body=computation.body,
        type=computation.type,
        origin=computation.origin.with_(
            module=presentation, source_protocol=PRESENTATION_PROTOCOL
        ),
        item_family=scope.item_family,
        item_constructors=scope.item_constructors,
        term_labels=scope.term_labels,
        data_label_types=scope.data_label_types,
        families=tuple(
            family for family in reached if family.id != scope.item_family.id
        ),
        constructors=tuple(
            constructor
            for constructor in reached_constructors
            if constructor.family != scope.item_family.id
        ),
        abstract=abstract_callees(computation, abstract, presentation, total),
        total=total,
    )


def scoped_guard(
    computation: NamedComputation,
    presentation: str,
    scope: GuardScope | None,
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    callees: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    result: TypeExpr | None = BOOL,
) -> NamedComputation:
    """Check a guard and place it in its rule presentation's module.

    A guard all of whose parameters are ``Int`` and that names no family
    reads matched coordinates only and needs no declarations; any other
    guard, and the computation of a view, whose image is read as a matched
    term, captures the declarations it reads (`_TermGuard`). Either way
    the recursive computations it calls are checked with it
    (`check_total_callees`); the presentation carries them
    (`total_callees`).

    Parameters
    ----------
    computation : NamedComputation
        The checked computation from the owning QIEC module.
    presentation : str
        The name of the private rule module checking the guard.
    scope : GuardScope or None
        The deduction's terms and the module's declarations; ``None``
        when the module declares no item family for the deduction.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program the guard is
        checked in, by identity; empty for every program that is run.
    callees : Mapping[ComputationId, NamedComputation]
        The checked computations of the owning module, by identity, from
        which the recursive computations the guard calls are carried.
    result : TypeExpr or None
        The type the computation must return: ``Bool`` for a guard, or
        ``None`` for the computation of a view, which returns any carrier.

    Returns
    -------
    NamedComputation
        The guard in the presentation's module, with its capture when it
        reads terms.

    Raises
    ------
    RuleError
        If the guard is not a decidable, pure and total Bool computation
        of values it may read.
    """
    total = total_callees(computation, callees, abstract, presentation)
    carried = MappingProxyType({item.id: item for item in total})
    if scope is None:
        if reads_terms(computation):
            raise _refuse(
                computation,
                "reads a term, and the module declares no item family for its "
                "deduction",
            )
        _check_guard_body(computation, abstract=abstract, total=carried, result=result)
        check_total_callees(computation, carried, abstract=abstract)
        return _guard_in_scope(computation, presentation)
    if result is not None and not needs_capture(
        computation, scope.families_by_type, scope.constructors_by_id, total
    ):
        _check_guard_body(computation, abstract=abstract, total=carried, result=result)
        check_total_callees(computation, carried, abstract=abstract)
        return _guard_in_scope(computation, presentation)
    return _term_guard_in_scope(computation, presentation, scope, abstract, callees)


def abstract_callees(
    computation: NamedComputation,
    abstract: Mapping[ComputationId, NamedComputation],
    presentation: str,
    total: tuple[NamedComputation, ...] = (),
) -> tuple[NamedComputation, ...]:
    """The abstract computations a guard calls, in its presentation's module.

    Parameters
    ----------
    computation : NamedComputation
        The guard, its other calls inlined.
    abstract : Mapping[ComputationId, NamedComputation]
        The abstract computations of the checking program, by identity.
    presentation : str
        The name of the private rule module checking the guard.
    total : tuple of NamedComputation
        The recursive computations the guard carries, whose calls of
        abstract computations count as the guard's.

    Returns
    -------
    tuple of NamedComputation
        Each abstract computation the body calls, once, in identity order,
        declared in the rule module as the guard is (`_guard_in_scope`).
    """
    called: set[ComputationId] = set()
    pending: list[HeldValue] = [computation.body, *(item.body for item in total)]
    while pending:
        node = pending.pop()
        if isinstance(node, Call) and node.callee in abstract:
            called.add(node.callee)
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    return tuple(
        _guard_in_scope(abstract[identity], presentation)
        for identity in sorted(called, key=str)
    )


def needs_capture(
    computation: NamedComputation,
    families: Mapping[TypeConstructorRef, FamilyDecl],
    constructors: Mapping[ConstructorId, ConstructorDecl],
    total: tuple[NamedComputation, ...] = (),
) -> bool:
    """Whether a guard reads a term or names a family.

    Parameters
    ----------
    computation : NamedComputation
        The guard.
    families, constructors
        The module's declarations.
    total : tuple of NamedComputation
        The recursive computations the guard carries, whose families
        count as the guard's.

    Returns
    -------
    bool
        True when the guard must carry declarations with it.
    """
    return reads_terms(computation) or bool(
        reached_declarations(computation, families, constructors, (), total)[0]
    )


__all__: list[str] = []
