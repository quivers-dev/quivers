"""Specialize closed recursive state handlers with tail resume or abort."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from quivers.qiec._models import QiecModel
from quivers.qiec._pure_application import _address_inert, _pure_type, _record_layouts
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    EMPTY_ROW,
    ComputationType,
    EffectDef,
    EffectRow,
    HandlerDef,
    ResumptionGrade,
)
from quivers.qiec.handler_carriers import _branches, _CarrierAnalysis, _handler_obstacle
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    OperationId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _children,
    _return_observes_address,
    validate_module,
)
from quivers.qiec.terms import (
    ApplyPure,
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    ConstructorValue,
    Handle,
    HandlerReturnAddress,
    If,
    Local,
    Perform,
    Projection,
    Resume,
    Return,
    TupleValue,
    Value,
    Var,
    _RETURN_ADDRESS,
)
from quivers.qiec.types import TypeApplication, TypeExpr, product_type


class StateSpecializationUnsupported(ValueError):
    """The selected installation is outside the proved state fragment."""


class StateSpecializationLimit(StateSpecializationUnsupported):
    """State specialization exceeds the requested construction bound."""


class _LocalNames:
    """Allocate locals fresh even under source binders inside value terms.

    Parameters
    ----------
    owner : NamedComputation or HandlerDef
        The declaration whose lexical names to reserve.
    collect_reads
        Whether to also record the local variables read by the body.
    prefix
        The start of every allocated name, which says what allocated it.
    """

    def __init__(
        self,
        owner: NamedComputation | HandlerDef,
        *,
        collect_reads: bool = False,
        prefix: str = "__state",
    ) -> None:
        self.prefix = prefix
        self.occupied: set[str] = set()
        self.reads: dict[Local, None] = {}
        pending: list[object] = (
            [owner.parameters, owner.body]
            if isinstance(owner, NamedComputation)
            else [owner]
        )
        visited: set[int] = set()
        while pending:
            item = pending.pop()
            if collect_reads and isinstance(item, Var):
                self.reads[item.local] = None
            if isinstance(item, Local):
                self.occupied.add(item.name)
            elif id(item) not in visited:
                visited.add(id(item))
                pending.extend(_children(item))
        self.ordinal = 0

    def fresh(self, type_: TypeExpr) -> Local:
        """Make a binder disjoint from all authored locals.

        Parameters
        ----------
        type_ : TypeExpr
            The new local's checked type.

        Returns
        -------
        Local
            A fresh local.
        """
        while True:
            self.ordinal += 1
            name = f"{self.prefix}_{self.ordinal}"
            if name not in self.occupied:
                return Local(name=name, type=type_)


def _relocate(node: object, names: _LocalNames, renamed: dict[str, str]) -> object:
    """Rename locally bound values in code transplanted from a closed clause.

    Parameters
    ----------
    node : object
        The code or parameter record being copied.
    names : _LocalNames
        Fresh names disjoint from the destination's existing bindings.
    renamed : dict[str, str]
        The shared correspondence between old and new lexical names.

    Returns
    -------
    object
        The input with its local names replaced.
    """
    if isinstance(node, Local):
        name = renamed.get(node.name)
        if name is None:
            name = names.fresh(node.type).name
            renamed[node.name] = name
        return node.with_(name=name)
    if isinstance(node, tuple):
        items = tuple(_relocate(item, names, renamed) for item in node)
        return node if all(a is b for a, b in zip(node, items, strict=True)) else items
    if isinstance(node, QiecModel):
        changes: dict[str, object] = {}
        for field in type(node).__field_specs__:
            current = getattr(node, field)
            moved = _relocate(current, names, renamed)
            if moved is not current:
                changes[field] = moved
        return node.with_(**changes) if changes else node
    return node


@dataclass(frozen=True, slots=True)
class _Transition:
    """The checked source of one state transition.

    Parameters
    ----------
    parameters : tuple[Local, ...]
        The original request binders, in declaration order.
    body : Computation
        The operation clause, checked for one tail resumption or an abort.
    result : TypeExpr
        The operation's reply type.
    aborts : bool
        Whether the clause returns the installation's answer directly.
    """

    parameters: tuple[Local, ...]
    body: Computation
    result: TypeExpr
    aborts: bool


@dataclass(frozen=True, slots=True)
class _Outcome:
    """The checked sum type for a normal local result or an installation exit.

    Parameters
    ----------
    type : TypeApplication
        The generated closed monomorphic family.
    continued : ConstructorId
        The constructor carrying the local result and all state coordinates.
    aborted : ConstructorId
        The constructor carrying the completed answer of the installation.
    """

    type: TypeApplication
    continued: ConstructorId
    aborted: ConstructorId


@dataclass(frozen=True, slots=True)
class _StateRecord:
    """One nominal product for all state coordinates in an installation.

    Parameters
    ----------
    family
        The closed family declaring the record.
    constructor
        Its sole constructor, with fields in the original state order.
    type
        The applied type of the carried state value.
    """

    family: FamilyDecl
    constructor: ConstructorDecl
    type: TypeApplication


@dataclass(frozen=True, slots=True)
class _Companion:
    """The signature shared by calls and the generated definition.

    Parameters
    ----------
    id : ComputationId
        The companion's nominal identity.
    name : str
        Its unique display name.
    result : TypeExpr
        The result of its pure body.
    """

    id: ComputationId
    name: str
    result: TypeExpr

    def call(self, arguments: tuple[Value, ...], origin: SourceOrigin) -> Call:
        """Apply a pure companion at a known source origin.

        Parameters
        ----------
        arguments : tuple[Value, ...]
            The arguments in evaluation order.
        origin : SourceOrigin
            The original or generated call site.

        Returns
        -------
        Call
            The checked-signature call.
        """
        return Call(
            callee=self.id,
            name=self.name,
            static_arguments=(),
            arguments=arguments,
            result_type=self.result,
            effects=EMPTY_ROW,
            origin=origin,
        )

    def declaration(
        self, parameters: tuple[Local, ...], body: Computation, origin: SourceOrigin
    ) -> NamedComputation:
        """Declare the companion with the previously allocated signature.

        Parameters
        ----------
        parameters : tuple[Local, ...]
            The companion's ordered binders.
        body : Computation
            Its pure body.
        origin : SourceOrigin
            The source location of its declaration.

        Returns
        -------
        NamedComputation
            The definition referred to by companion calls.
        """
        return NamedComputation(
            id=self.id,
            name=self.name,
            telescope=(),
            parameters=parameters,
            body=body,
            type=ComputationType(effects=EMPTY_ROW, result=self.result),
            origin=origin,
        )


class _Specialization:
    """Build a finite companion graph for one authored installation.

    Parameters
    ----------
    module : QiecModule
        The checked source and its call graph.
    owner : NamedComputation
        The declaration to specialize.
    installation : Handle
        The selected installation.
    handler : HandlerDef
        The actual linked handler declaration.
    effect : EffectDef
        The interface of its handled instance.
    row : EffectRow
        The singleton row of that exact instance.
    max_terms : int
        The bound on constructed computation terms.
    shared_operations : frozenset of OperationId
        Directly repeated tail or abort clauses selected to share a definition.
    """

    def __init__(
        self,
        module: QiecModule,
        owner: NamedComputation,
        installation: Handle,
        handler: HandlerDef,
        effect: EffectDef,
        row: EffectRow,
        max_terms: int,
        shared_operations: frozenset[OperationId],
    ) -> None:
        self.module = module
        self.owner = owner
        self.installation = installation
        self.handler = handler
        self.effect = effect
        self.row = row
        self.max_terms = max_terms
        self.terms = 0
        self.ordinary = _CarrierAnalysis(module)
        self.state_types = tuple(parameter.type for parameter in handler.parameters)
        self.case_constructors = frozenset(
            constructor
            for family in module.families
            if family.closed and not family.parameters and not family.indices
            for constructor in family.constructors
        )
        self.computations = self.ordinary.computations
        self.names = {item.name for item in module.computations}
        self.identities = set(self.computations)
        self.operations: dict[OperationId, _Transition] = {}
        self.shared_operations = shared_operations
        self.transitions: dict[OperationId, _Companion] = {}
        self.has_abort = any(
            clause.grade is ResumptionGrade.ZERO for clause in handler.clauses
        )
        self.outcomes: dict[TypeExpr, _Outcome] = {}
        self.family_names = {family.name for family in module.families}
        self.family_ids = {family.id for family in module.families}
        self.constructor_ids = {item.id for item in module.constructors}
        self.generated_families: list[FamilyDecl] = []
        self.generated_constructors: list[ConstructorDecl] = []
        self.companions: dict[ComputationId, _Companion] = {}
        self.pending: deque[NamedComputation] = deque()
        self.generated: list[NamedComputation] = []
        self.state_record = (
            self.declare_state_record()
            if shared_operations
            and len(self.state_types) > 1
            and all(_pure_type(item) for item in self.state_types)
            else None
        )
        self.carried_types = (
            (self.state_record.type,)
            if self.state_record is not None
            else self.state_types
        )
        self.original_state = (
            tuple(Var(local=item) for item in handler.parameters)
            if self.state_record is not None
            else ()
        )

    def declare_state_record(self) -> _StateRecord:
        """Allocate one closed index-free record owned by this installation.

        Returns
        -------
        _StateRecord
            The exact registered product shape and its sole constructor.
        """
        self.spend(2)
        ordinal = 0
        while True:
            identity = FamilyId.derive(
                "recursive-state-record-v1", self.owner.id, self.handler.id, ordinal
            )
            name = f"__state_record_{identity.digest}"
            constructor_id = ConstructorId.derive(identity, "state")
            if (
                identity not in self.family_ids
                and name not in self.family_names
                and constructor_id not in self.constructor_ids
            ):
                break
            ordinal += 1
        family = FamilyDecl(
            id=identity,
            name=name,
            parameters=(),
            indices=(),
            constructors=(constructor_id,),
        )
        constructor = ConstructorDecl(
            id=constructor_id,
            family=identity,
            name=f"{name}_state",
            telescope=(),
            fields=tuple(
                FieldDef(name=f"state_{index}", type=type_)
                for index, type_ in enumerate(self.state_types)
            ),
            result_indices=(),
        )
        self.family_ids.add(identity)
        self.family_names.add(name)
        self.constructor_ids.add(constructor_id)
        self.generated_families.append(family)
        self.generated_constructors.append(constructor)
        return _StateRecord(
            family, constructor, TypeApplication(constructor=family.type_constructor)
        )

    def pack_state(self, fields: tuple[Value, ...]) -> tuple[Value, ...]:
        """Carry all original fields in one checked value when sharing is active.

        Parameters
        ----------
        fields
            The original state operands in source order.

        Returns
        -------
        tuple of Value
            The legacy state fields or the single packed operand.
        """
        record = self.state_record
        if record is None:
            return fields
        return (
            ConstructorValue(
                constructor=record.constructor.id,
                static_arguments=(),
                fields=fields,
                result_type=record.type,
            ),
        )

    def open_state_record(
        self,
        package: Value,
        fields: tuple[Local, ...],
        output: TypeExpr,
        body: Computation,
    ) -> Case:
        """Bind the original fields of one already evaluated state product.

        Parameters
        ----------
        package
            The current single transported state value.
        fields
            The local coordinate binders of the body, in declaration order.
        output
            The result type of the enclosed body.
        body
            The ordinary clause or return action using those binders.

        Returns
        -------
        Case
            A nominal, call-frame-free unpacking of the state record.
        """
        record = self.state_record
        assert record is not None
        self.spend(1)
        return Case(
            scrutinee=package,
            motive=CaseMotive(indices=(), result_type=output),
            branches=(
                CaseBranch(
                    constructor=record.constructor.id,
                    static_arguments=(),
                    fields=fields,
                    body=body,
                    scope=StaticScopeId.derive(
                        self.owner.id, "state-record-field-scope", self.terms
                    ),
                ),
            ),
        )

    def use_state_fields(
        self,
        state: tuple[Value, ...],
        names: _LocalNames,
        output: TypeExpr,
        body: Callable[[tuple[Value, ...]], Computation],
    ) -> Computation:
        """Give an inlined action the ordinary view of the carried state.

        Parameters
        ----------
        state
            The current transported value or legacy coordinate values.
        names
            The enclosing computation's fresh lexical names.
        output
            The result type of the action.
        body
            A builder taking the original fields in declaration order.

        Returns
        -------
        Computation
            The original action under an unpacking only when needed.
        """
        if self.state_record is None:
            return body(state)
        (package,) = state
        fields = tuple(names.fresh(type_) for type_ in self.state_types)
        return self.open_state_record(
            package, fields, output, body(tuple(Var(local=item) for item in fields))
        )

    def spend(self, terms: int) -> None:
        """Bound the number of constructed computation terms.

        Parameters
        ----------
        terms : int
            The number of new nodes to charge.

        Raises
        ------
        StateSpecializationLimit
            If the resulting tree would exceed the bound.
        """
        self.terms += terms
        if self.terms > self.max_terms:
            raise StateSpecializationLimit(
                f"state specialization exceeds its bound of {self.max_terms} constructed terms"
            )

    def result_type(self, result: TypeExpr) -> TypeExpr:
        """Pair a local answer with state and admit a tagged exit when needed.

        Parameters
        ----------
        result : TypeExpr
            The ordinary local result type.

        Returns
        -------
        TypeExpr
            The result with state, or a closed sum of that result and an abort answer.
        """
        if self.has_abort:
            return self.outcome(result).type
        return product_type(result, *self.carried_types)

    def outcome(self, result: TypeExpr) -> _Outcome:
        """Reuse the two checked constructors for one local result type.

        Parameters
        ----------
        result : TypeExpr
            The monomorphic type carried by a normal return.

        Returns
        -------
        _Outcome
            The registered family for this shape of local result.
        """
        if result in self.outcomes:
            return self.outcomes[result]
        self.spend(3)
        ordinal = 0
        while True:
            identity = FamilyId.derive(
                "recursive-state-outcome-v1",
                self.owner.id,
                self.handler.id,
                len(self.outcomes),
                ordinal,
            )
            name = f"__state_outcome_{identity.digest}"
            continued = ConstructorId.derive(identity, "continued")
            aborted = ConstructorId.derive(identity, "aborted")
            if (
                identity not in self.family_ids
                and name not in self.family_names
                and continued not in self.constructor_ids
                and aborted not in self.constructor_ids
            ):
                break
            ordinal += 1
        family = FamilyDecl(
            id=identity,
            name=name,
            parameters=(),
            indices=(),
            constructors=(continued, aborted),
        )
        state_fields = tuple(
            FieldDef(name=f"state_{index}", type=type_)
            for index, type_ in enumerate(self.carried_types)
        )
        self.generated_families.append(family)
        self.generated_constructors.extend(
            (
                ConstructorDecl(
                    id=continued,
                    family=identity,
                    name=f"{name}_continued",
                    telescope=(),
                    fields=(FieldDef(name="value", type=result), *state_fields),
                    result_indices=(),
                ),
                ConstructorDecl(
                    id=aborted,
                    family=identity,
                    name=f"{name}_aborted",
                    telescope=(),
                    fields=(FieldDef(name="answer", type=self.handler.output_type),),
                    result_indices=(),
                ),
            )
        )
        self.family_ids.add(identity)
        self.family_names.add(name)
        self.constructor_ids.update((continued, aborted))
        outcome = _Outcome(
            TypeApplication(constructor=family.type_constructor), continued, aborted
        )
        self.outcomes[result] = outcome
        return outcome

    def completed(
        self, result: TypeExpr, value: Value, state: tuple[Value, ...]
    ) -> Return:
        """Return the local value paired with every outgoing state coordinate.

        Parameters
        ----------
        result : TypeExpr
            The original local result type.
        value : Value
            The original result expression.
        state : tuple[Value, ...]
            The new state expressions in declaration order.

        Returns
        -------
        Return
            A product return, or a tagged continued return for an abortable handler.
        """
        if self.has_abort:
            outcome = self.outcome(result)
            return Return(
                value=ConstructorValue(
                    constructor=outcome.continued,
                    static_arguments=(),
                    fields=(value, *state),
                    result_type=outcome.type,
                )
            )
        return self._state_product(result, value, state)

    def _state_product(
        self, result: TypeExpr, value: Value, state: tuple[Value, ...]
    ) -> Return:
        """Return the raw reply and state without a tagged outcome.

        Parameters
        ----------
        result : TypeExpr
            The reply type.
        value, state
            The reply and the simultaneous new state, in evaluation order.

        Returns
        -------
        Return
            The ordinary product accepted by a pure transition definition.
        """
        return Return(
            value=TupleValue(
                items=(value, *state),
                result_type=product_type(result, *self.carried_types),
            )
        )

    def aborted(self, result: TypeExpr, answer: Value) -> Return:
        """Propagate the handler's final answer through the local result type.

        Parameters
        ----------
        result : TypeExpr
            The result type of the interrupted local computation.
        answer : Value
            The answer evaluated by the abort clause.

        Returns
        -------
        Return
            The abort constructor with that answer and no outgoing state.
        """
        outcome = self.outcome(result)
        return Return(
            value=ConstructorValue(
                constructor=outcome.aborted,
                static_arguments=(),
                fields=(answer,),
                result_type=outcome.type,
            )
        )

    def case_outcome(
        self,
        outcome: Local,
        result: TypeExpr,
        output: TypeExpr,
        names: _LocalNames,
        success: Callable[[Value, tuple[Value, ...]], Computation],
        abort: Callable[[Value], Computation],
    ) -> Case:
        """Consume a tagged result without evaluating the other continuation.

        Parameters
        ----------
        outcome : Local
            The already evaluated local outcome.
        result : TypeExpr
            The original local result type.
        output : TypeExpr
            The result of either continuation.
        names : _LocalNames
            The destination's fresh lexical names.
        success, abort : Callable
            The translations for normal completion and handler exit.

        Returns
        -------
        Case
            A checked exhaustive choice with one arm for each outcome.
        """
        self.spend(1)
        ordinal = self.terms
        shape = self.outcome(result)
        value = names.fresh(result)
        state = tuple(names.fresh(type_) for type_ in self.carried_types)
        answer = names.fresh(self.handler.output_type)
        continued = CaseBranch(
            constructor=shape.continued,
            static_arguments=(),
            fields=(value, *state),
            body=success(Var(local=value), tuple(Var(local=item) for item in state)),
            scope=StaticScopeId.derive(
                self.owner.id, "state-outcome", ordinal, "continued"
            ),
        )
        aborted = CaseBranch(
            constructor=shape.aborted,
            static_arguments=(),
            fields=(answer,),
            body=abort(Var(local=answer)),
            scope=StaticScopeId.derive(
                self.owner.id, "state-outcome", ordinal, "aborted"
            ),
        )
        return Case(
            scrutinee=Var(local=outcome),
            motive=CaseMotive(indices=(), result_type=output),
            branches=(continued, aborted),
        )

    def split(self, local: Local, result: TypeExpr) -> tuple[Value, tuple[Value, ...]]:
        """Project the result and new state from one evaluated computation.

        Parameters
        ----------
        local : Local
            The binder for the whole evaluated product.
        result : TypeExpr
            The type of its ordinary result.

        Returns
        -------
        tuple[Value, tuple[Value, ...]]
            Projections for its result and state.
        """
        value = Var(local=local)
        return (
            Projection(value=value, position=0, result_type=result),
            tuple(
                Projection(value=value, position=position, result_type=type_)
                for position, type_ in enumerate(self.carried_types, start=1)
            ),
        )

    def allocate(
        self, role: str, source: ComputationId | OperationId, result: TypeExpr
    ) -> _Companion:
        """Allocate a deterministic computation disjoint from existing declarations.

        Parameters
        ----------
        role : str
            Whether this companion is for an operation, call or return.
        source : ComputationId or OperationId
            The originating nominal declaration.
        result : TypeExpr
            The result type of its companion.

        Returns
        -------
        _Companion
            A reserved identity and signature.
        """
        ordinal = 0
        while True:
            identity = ComputationId.derive(
                "linear-state-v1", self.owner.id, self.handler.id, role, source, ordinal
            )
            name = f"__state_{identity.digest}"
            if identity not in self.identities and name not in self.names:
                self.identities.add(identity)
                self.names.add(name)
                return _Companion(identity, name, result)
            ordinal += 1

    def origin(self, role: str, key: str) -> SourceOrigin:
        """Attribute a generated definition to its original installation.

        Parameters
        ----------
        role : str
            The role of the generated source position.
        key : str
            The structural discriminator within this installation.

        Returns
        -------
        SourceOrigin
            A stable generated source location.
        """
        origin = self.owner.origin
        return origin.with_(
            structural_path=(
                *origin.structural_path,
                "state-specialization",
                role,
                key,
            ),
            role=role,
        )

    def pure(self, term: Computation) -> Computation:
        """Copy an ordinary prefix while dropping statically dead arms.

        Parameters
        ----------
        term : Computation
            The already recognized ordinary computation.

        Returns
        -------
        Computation
            The remaining ordinary code.
        """
        if isinstance(term, If):
            branches = _branches(term)
            if len(branches) == 1:
                return self.pure(branches[0])
            self.spend(1)
            return term.with_(
                then=self.pure(term.then), otherwise=self.pure(term.otherwise)
            )
        self.spend(1)
        if isinstance(term, Bind):
            return term.with_(first=self.pure(term.first), then=self.pure(term.then))
        return term

    def transition(
        self,
        term: Computation,
        result: TypeExpr,
        *,
        raw_product: bool = False,
        current_state: Var | None = None,
    ) -> Computation:
        """Replace a clause's terminal resume by its reply and simultaneous update.

        Parameters
        ----------
        term : Computation
            A recognized tail-position clause term.
        result : TypeExpr
            The original reply type of the operation.
        raw_product : bool
            Whether to leave outcome tagging to the site of a pure application.
        current_state
            The existing aggregate, which an unchanged resume can forward.

        Returns
        -------
        Computation
            The ordinary operation transition.

        Raises
        ------
        StateSpecializationUnsupported
            If a terminal action is not a resumption.
        """
        if isinstance(term, If):
            branches = _branches(term)
            if len(branches) == 1:
                return self.transition(
                    branches[0],
                    result,
                    raw_product=raw_product,
                    current_state=current_state,
                )
            self.spend(1)
            return term.with_(
                then=self.transition(
                    term.then,
                    result,
                    raw_product=raw_product,
                    current_state=current_state,
                ),
                otherwise=self.transition(
                    term.otherwise,
                    result,
                    raw_product=raw_product,
                    current_state=current_state,
                ),
            )
        self.spend(1)
        if isinstance(term, Bind):
            return term.with_(
                first=self.pure(term.first),
                then=self.transition(
                    term.then,
                    result,
                    raw_product=raw_product,
                    current_state=current_state,
                ),
            )
        if isinstance(term, Resume):
            state = (
                (current_state,)
                if current_state is not None and term.arguments == self.original_state
                else self.pack_state(term.arguments)
            )
            if raw_product:
                return self._state_product(result, term.value, state)
            return self.completed(result, term.value, state)
        raise StateSpecializationUnsupported(
            "an operation clause does not resume in tail position"
        )

    def declare_transitions(self) -> None:
        """Check and prepare one ordinary transition per covered operation.

        Raises
        ------
        StateSpecializationUnsupported
            If a return or operation clause leaves the tail state and abort fragment.
        """
        if self.handler.return_clause is not None:
            obstacle = self.ordinary.ordinary(self.handler.return_clause.body)
            if obstacle is not None:
                raise StateSpecializationUnsupported(f"return action: {obstacle}")
        record = self.state_record
        records = (
            _record_layouts(
                (record.family,), {record.constructor.id: record.constructor}
            )
            if record is not None
            else None
        )
        state_positions = (
            {
                parameter: index
                for index, parameter in enumerate(self.handler.parameters)
            }
            if record is not None
            else {}
        )
        for clause in self.handler.clauses:
            operation = self.effect.operation(clause.operation)
            if operation.telescope or clause.body is None:
                raise StateSpecializationUnsupported(
                    f"operation {operation.name!r} requires an authored monomorphic clause"
                )
            if clause.grade not in (ResumptionGrade.LINEAR, ResumptionGrade.ZERO):
                raise StateSpecializationUnsupported(
                    f"operation {operation.name!r} must have linear grade or zero grade"
                )
            aborts = clause.grade is ResumptionGrade.ZERO
            actions = self.ordinary.completions(clause.body)
            if aborts and actions != frozenset(("abort",)):
                raise StateSpecializationUnsupported(
                    f"operation {operation.name!r} needs an ordinary abort clause"
                )
            if not aborts and actions != frozenset(("resume",)):
                raise StateSpecializationUnsupported(
                    f"operation {operation.name!r} needs a tail resumption on every path"
                )
            self.operations[operation.id] = _Transition(
                clause.parameters,
                clause.body,
                operation.result_type,
                aborts,
            )
            if operation.id in self.shared_operations:
                transition = self.operations[operation.id]
                result = (
                    self.handler.output_type
                    if aborts
                    else product_type(transition.result, *self.carried_types)
                )
                self.spend(1)
                companion = self.allocate("pure-transition", operation.id, result)
                origin = self.origin("pure-transition", str(operation.id))
                packed = None
                if record is not None:
                    draft = companion.declaration(
                        clause.parameters, clause.body, origin
                    )
                    names = _LocalNames(draft)
                    packed = names.fresh(record.type)
                    parameters = (*transition.parameters, packed)
                else:
                    parameters = (*transition.parameters, *self.handler.parameters)
                body = (
                    self.pure(transition.body)
                    if aborts
                    else self.transition(
                        transition.body,
                        transition.result,
                        raw_product=True,
                        current_state=Var(local=packed) if packed is not None else None,
                    )
                )
                declaration = companion.declaration(parameters, body, origin)
                if packed is not None:
                    names = _LocalNames(declaration, collect_reads=True)
                    read_fields = tuple(
                        local for local in names.reads if local in state_positions
                    )
                    body = self.bind_arguments(
                        read_fields,
                        tuple(
                            Projection(
                                value=Var(local=packed),
                                position=state_positions[local],
                                result_type=local.type,
                            )
                            for local in read_fields
                        ),
                        body,
                    )
                    declaration = declaration.with_(body=body)
                if (
                    not _pure_type(result, records)
                    or any(
                        not _pure_type(parameter.type, records)
                        for parameter in declaration.parameters
                    )
                    or not _address_inert(body, records)
                ):
                    raise StateSpecializationUnsupported(
                        f"operation {operation.name!r} has no address-inert transition"
                    )
                self.transitions[operation.id] = companion
                self.generated.append(declaration)

    def bind_arguments(
        self,
        parameters: tuple[Local, ...],
        arguments: tuple[Value, ...],
        body: Computation,
    ) -> Computation:
        """Evaluate all arguments once in order, then execute the body.

        Parameters
        ----------
        parameters : tuple[Local, ...]
            Fresh binders already used to name the body's arguments.
        arguments : tuple[Value, ...]
            The caller's value expressions.
        body : Computation
            The computation in scope of every parameter.

        Returns
        -------
        Computation
            Strict argument bindings enclosing the body.
        """
        self.spend(2 * len(parameters))
        for parameter, argument in reversed(
            tuple(zip(parameters, arguments, strict=True))
        ):
            body = Bind(binder=parameter, first=Return(value=argument), then=body)
        return body

    def inline(
        self,
        body: Computation,
        parameters: tuple[Local, ...],
        arguments: tuple[Value, ...],
        names: _LocalNames,
    ) -> Computation:
        """Move a closed clause into scope without allocating a runtime call.

        Parameters
        ----------
        body : Computation
            Code whose free locals are among its parameters.
        parameters : tuple[Local, ...]
            The source lexical binders for inputs and handler state.
        arguments : tuple[Value, ...]
            The actual arguments in source evaluation order.
        names : _LocalNames
            The destination's fresh-name supply.

        Returns
        -------
        Computation
            Code with local names transported to the destination scope.
        """
        renamed: dict[str, str] = {}
        binders = cast(tuple[Local, ...], _relocate(parameters, names, renamed))
        copied = cast(Computation, _relocate(body, names, renamed))
        return self.bind_arguments(binders, arguments, copied)

    def thread(
        self,
        term: Computation,
        state: tuple[Value, ...],
        result: TypeExpr,
        names: _LocalNames,
    ) -> Computation:
        """Evaluate the source once, carrying every new state into its continuation.

        Parameters
        ----------
        term : Computation
            The source computation to transform.
        state : tuple[Value, ...]
            Pure reads of the current state coordinates.
        result : TypeExpr
            The result type of the source computation.
        names : _LocalNames
            The fresh-name supply for its lexical declaration.

        Returns
        -------
        Computation
            Code that returns the result and the outgoing state.

        Raises
        ------
        StateSpecializationUnsupported
            If the term uses unsupported control or a different instance.
        """
        if isinstance(term, Return):
            self.spend(1)
            return self.completed(result, term.value, state)
        if isinstance(term, Bind):
            if self.has_abort:
                self.spend(4)
                pair = names.fresh(self.result_type(term.binder.type))
                return Bind(
                    binder=pair,
                    first=self.thread(term.first, state, term.binder.type, names),
                    then=self.case_outcome(
                        pair,
                        term.binder.type,
                        self.result_type(result),
                        names,
                        lambda value, updated: Bind(
                            binder=term.binder,
                            first=Return(value=value),
                            then=self.thread(term.then, updated, result, names),
                        ),
                        lambda answer: self.aborted(result, answer),
                    ),
                )
            self.spend(3)
            pair = names.fresh(self.result_type(term.binder.type))
            value, updated = self.split(pair, term.binder.type)
            return Bind(
                binder=pair,
                first=self.thread(term.first, state, term.binder.type, names),
                then=Bind(
                    binder=term.binder,
                    first=Return(value=value),
                    then=self.thread(term.then, updated, result, names),
                ),
            )
        if isinstance(term, If):
            self.spend(1)
            return term.with_(
                then=self.thread(term.then, state, result, names),
                otherwise=self.thread(term.otherwise, state, result, names),
            )
        if isinstance(term, Case):
            if term.motive.indices or any(
                branch.static_arguments
                or branch.constructor not in self.case_constructors
                for branch in term.branches
            ):
                raise StateSpecializationUnsupported(
                    "a state case needs a monomorphic family without indices "
                    "or static pattern arguments"
                )
            self.spend(1)
            return term.with_(
                motive=term.motive.with_(result_type=self.result_type(result)),
                branches=tuple(
                    branch.with_(body=self.thread(branch.body, state, result, names))
                    for branch in term.branches
                ),
            )
        if isinstance(term, Perform):
            request = term.request
            if (
                request.instance != self.installation.instance
                or request.static_arguments
            ):
                raise StateSpecializationUnsupported(
                    "a request reaches a different instance or requires static specialization"
                )
            clause = self.operations[request.operation]
            shared = self.transitions.get(request.operation)
            if shared is not None:
                self.spend(1)
                application = ApplyPure(
                    callee=shared.id,
                    arguments=(*request.arguments, *state),
                    result_type=shared.result,
                    origin=request.origin.origin,
                )
                if not self.has_abort:
                    return application
                self.spend(2)
                bound = names.fresh(shared.result)
                if clause.aborts:
                    return Bind(
                        binder=bound,
                        first=application,
                        then=self.aborted(clause.result, Var(local=bound)),
                    )
                value, next_state = self.split(bound, clause.result)
                return Bind(
                    binder=bound,
                    first=application,
                    then=self.completed(clause.result, value, next_state),
                )
            if clause.aborts:
                self.spend(2)
                answer = names.fresh(self.handler.output_type)
                return Bind(
                    binder=answer,
                    first=self.use_state_fields(
                        state,
                        names,
                        self.handler.output_type,
                        lambda fields: self.inline(
                            self.pure(clause.body),
                            (*clause.parameters, *self.handler.parameters),
                            (*request.arguments, *fields),
                            names,
                        ),
                    ),
                    then=self.aborted(clause.result, Var(local=answer)),
                )

            def inline_transition(fields: tuple[Value, ...]) -> Computation:
                """Translate the ordinary clause under its flat field bindings.

                Parameters
                ----------
                fields
                    The current state fields in declaration order.

                Returns
                -------
                Computation
                    The original transition with its request and state operands.
                """
                return self.inline(
                    self.transition(clause.body, clause.result),
                    (*clause.parameters, *self.handler.parameters),
                    (*request.arguments, *fields),
                    names,
                )

            if self.state_record is None:
                return inline_transition(state)
            return self.use_state_fields(
                state, names, self.result_type(clause.result), inline_transition
            )
        if isinstance(term, Call):
            return self.thread_call(term, state, names)
        raise StateSpecializationUnsupported(
            f"{type(term).__name__} is outside the closed state computation"
        )

    def thread_call(
        self, term: Call, state: tuple[Value, ...], names: _LocalNames
    ) -> Computation:
        """Retain an ordinary call or use the unique companion for a stateful call.

        Parameters
        ----------
        term : Call
            The source call to transform.
        state : tuple[Value, ...]
            The current state coordinates.
        names : _LocalNames
            The lexical name supply for its result binder.

        Returns
        -------
        Computation
            Code that returns the call's result and outgoing state.

        Raises
        ------
        StateSpecializationUnsupported
            If the target needs static specialization, residual effects or general control.
        """
        target = self.computations[term.callee]
        if target.telescope:
            raise StateSpecializationUnsupported(
                f"call {target.name!r} needs static specialization"
            )
        if term.effects == EMPTY_ROW:
            obstacle = self.ordinary.call(target)
            if obstacle is not None:
                raise StateSpecializationUnsupported(obstacle)
            self.spend(3)
            value = names.fresh(term.result_type)
            return Bind(
                binder=value,
                first=term,
                then=self.completed(term.result_type, Var(local=value), state),
            )
        if term.effects != self.row:
            raise StateSpecializationUnsupported(
                f"call {target.name!r} has a residual effect row"
            )
        self.spend(1)
        companion = self.companions.get(target.id)
        if companion is None:
            companion = self.allocate(
                "computation", target.id, self.result_type(target.type.result)
            )
            self.companions[target.id] = companion
            self.pending.append(target)
        return companion.call((*term.arguments, *state), term.origin)

    def finish(
        self, value: Value, state: tuple[Value, ...], names: _LocalNames
    ) -> Computation:
        """Apply the handler's return action at a normal installation exit.

        Parameters
        ----------
        value : Value
            The last value of the protected computation.
        state : tuple[Value, ...]
            The final state in declaration order.
        names : _LocalNames
            Fresh binders for the copied return clause.

        Returns
        -------
        Computation
            A single evaluation of the authored return, or the value itself.
        """
        final = self.handler.return_clause
        if final is None:
            self.spend(1)
            return Return(value=value)
        return self.use_state_fields(
            state,
            names,
            self.handler.output_type,
            lambda fields: self.inline(
                self.pure(final.body),
                (final.binder, *self.handler.parameters),
                (value, *fields),
                names,
            ),
        )

    def body(self) -> Computation:
        """Initialize state once, run the installation and apply its return once.

        Returns
        -------
        Computation
            The replacement body of the named installation.
        """
        names = _LocalNames(self.owner)
        parameters = tuple(names.fresh(type_) for type_ in self.carried_types)
        result = self.handler.input_type
        root = self.thread(
            self.installation.computation,
            tuple(Var(local=parameter) for parameter in parameters),
            result,
            names,
        )
        self.spend(1)
        pair = names.fresh(self.result_type(result))
        if self.has_abort:
            self.spend(1)
            finish: Computation = self.case_outcome(
                pair,
                result,
                self.handler.output_type,
                names,
                lambda value, state: self.finish(value, state, names),
                lambda answer: Return(value=answer),
            )
        else:
            value, state = self.split(pair, result)
            finish = self.finish(value, state, names)
        root = Bind(binder=pair, first=root, then=finish)
        if _return_observes_address(self.handler):
            self.spend(2)
            root = Bind(
                binder=names.fresh(_RETURN_ADDRESS),
                first=HandlerReturnAddress(handler=self.handler.id),
                then=root,
            )
        return self.bind_arguments(
            parameters, self.pack_state(self.installation.arguments), root
        )

    def build(self) -> QiecModule:
        """Finish each reachable recursive companion once and recheck the result.

        Returns
        -------
        QiecModule
            The original declarations, with the selected body transformed, followed by the companions.
        """
        self.declare_transitions()
        rewritten = self.owner.with_(body=self.body())
        while self.pending:
            source = self.pending.popleft()
            names = _LocalNames(source)
            parameters = tuple(names.fresh(type_) for type_ in self.carried_types)
            body = self.thread(
                source.body,
                tuple(Var(local=parameter) for parameter in parameters),
                source.type.result,
                names,
            )
            self.generated.append(
                self.companions[source.id].declaration(
                    (*source.parameters, *parameters),
                    body,
                    self.origin("computation", str(source.id)),
                )
            )
        computations = tuple(
            rewritten if item.id == self.owner.id else item
            for item in self.module.computations
        )
        output = self.module.with_(
            computations=(*computations, *self.generated),
            families=(*self.module.families, *self.generated_families),
            constructors=(*self.module.constructors, *self.generated_constructors),
        )
        validate_module(output)
        return output


def specialize_recursive_state(
    module: QiecModule, computation: ComputationId, *, max_terms: int = 2048
) -> QiecModule:
    """Eliminate one closed state installation from a named recursive body.

    The selected computation must install a total authored handler on one
    module-scoped nominal instance. Grade-one clauses need one tail resume
    after ordinary prefixes. Grade-zero clauses evaluate an ordinary abort
    answer. The handler introduces no effects. Recursive companions return
    their result and updated state on completion, and propagate an abort
    answer through the captured call chain. The selected boundary applies
    the authored return action on normal completion. A case in a stateful
    body can select an arm of a closed
    monomorphic family without indices or static pattern arguments.
    Inlining the pure clauses preserves the number and order
    of calls that allocate runtime addresses. Evaluation agrees on returned
    values under the checked contracts. Handler and request diagnostic
    events and evaluator fuel counts can differ.

    Parameters
    ----------
    module : QiecModule
        The checked source module.
    computation : ComputationId
        The named installation to replace. Its signature and identity stay
        the same, and other declarations are available for their original callers.
    max_terms : int
        Positive bound on constructed sequencings, cases, calls, returns
        and generated outcome declarations. Source validation and runtime
        recursion have their own costs.

    Returns
    -------
    QiecModule
        The checked module with this installation replaced and its companions added.

    Raises
    ------
    StateSpecializationUnsupported
        If the installation is outside the closed state fragment.
    StateSpecializationLimit
        If construction exceeds the bound or the source is too deeply nested.
    ValueError
        If the computation is absent or the requested bound is invalid.
    """
    return _specialize_state(module, computation, max_terms, frozenset())


def _specialize_state(
    module: QiecModule,
    computation: ComputationId,
    max_terms: int,
    shared_operations: frozenset[OperationId],
) -> QiecModule:
    """Build the checked state companion graph with optional pure transitions.

    Parameters
    ----------
    module : QiecModule
        The original checked graph.
    computation : ComputationId
        The selected state installation.
    max_terms : int
        The bound on constructed terms.
    shared_operations : frozenset of OperationId
        Tail or abort clauses selected for shared pure applications.

    Returns
    -------
    QiecModule
        The rewritten installation and its generated definitions.

    Raises
    ------
    StateSpecializationUnsupported
        If the source or any selected transition falls outside the fragment.
    StateSpecializationLimit
        If the transformation exceeds a construction bound.
    ValueError
        If the bound or source computation identity is invalid.
    """
    if type(max_terms) is not int or max_terms < 1:
        raise ValueError("max_terms must be a positive integer")
    registry = validate_module(module)
    owner = next((item for item in module.computations if item.id == computation), None)
    if owner is None:
        raise ValueError(
            f"unknown computation for state specialization `{computation}`"
        )
    term = owner.body
    if (
        not isinstance(term, Handle)
        or owner.telescope
        or owner.type.effects != EMPTY_ROW
    ):
        raise StateSpecializationUnsupported(
            "the named body must be a closed monomorphic handler installation"
        )
    handler = registry.handlers[term.handler]
    if (obstacle := _handler_obstacle(handler)) is not None:
        raise StateSpecializationUnsupported(obstacle)
    effect = registry.effects[handler.effect.id]
    if effect.telescope or term.static_arguments or not handler.parameters:
        raise StateSpecializationUnsupported(
            "the installation needs nonempty monomorphic state"
        )
    instance = next(
        (item for item in module.instances if item.entry.instance == term.instance),
        None,
    )
    if instance is None:
        raise StateSpecializationUnsupported(
            "the handled instance must be module-scoped"
        )
    row = EffectRow(entries=(instance.entry,))
    try:
        return _Specialization(
            module, owner, term, handler, effect, row, max_terms, shared_operations
        ).build()
    except RecursionError as error:
        raise StateSpecializationLimit(
            "state specialization exceeds its structural nesting limit"
        ) from error


__all__ = [
    "StateSpecializationLimit",
    "StateSpecializationUnsupported",
    "specialize_recursive_state",
]
