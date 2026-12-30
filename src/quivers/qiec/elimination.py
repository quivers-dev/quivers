"""The first-order boundary: rows and functions eliminated before export.

Every backend is first order. A checked module may carry row-polymorphic
computations, records and variants, function values, and local recursive
definitions; the reference machine runs it as written. Before a module is
compiled or exported it passes through :func:`eliminate`, which removes all
of these by a translation into the core every backend reads. Every pass
ranges over the module's *bodies* (`_Bodies`): that of each computation, of
each return clause, and of each operation clause, a clause being read as a
computation in the scope its handler gives it. The passes are:

1. *Specialization of templates.* A static binder is *fixed* when it is a
   row binder or occurs in a function type, a row predicate, or a fixed
   argument of a template the computation calls; a computation with a
   fixed binder, a row predicate, or a function-typed parameter with an
   open effect row is a template. Each call of a template is redirected
   to a copy of it at the call's arguments for its fixed binders, which
   must be closed, and its effect rows; the copy keeps the template's
   other binders, and the call passes its other static arguments, which
   may be the caller's binders or skolems a pattern binds. After this
   step every row is closed and every function type is closed. A handler
   is a template by the same rule, and an installation of one is
   redirected as a call is.
2. *Closure conversion.* Each function value becomes the constructor of a
   generated family, one family per function type, whose fields are the
   locals the function captures; its body becomes a generated computation
   taking those locals and the argument. The static variables the function
   mentions and does not bind (binders of the enclosing computation,
   skolems of enclosing case branches) become binders of that computation
   and existential binders of the constructor, after the function is read
   under the most general unifier of its branches' givens. A group of
   local recursive definitions shares one capture list and one telescope.
3. *Defunctionalization.* Each application becomes a ``case`` on the
   function value, whose branch for a constructor calls that constructor's
   computation: the ``apply`` function of Reynolds' defunctionalization,
   written at each application so an application keeps the one call frame
   the reference machine gives it.
4. *Erasure.* A record becomes the tuple of its fields in canonical label
   order, and a variant the constructor of a generated family with one
   constructor per label. The evidence of each row operation, computed on
   the closed rows, gives the field offsets of a projection, restriction,
   or concatenation and the alternatives of an injection, embedding, or
   split.
5. *Specialization of static functions* (strategy ``"specialize"``). A
   call whose function argument is a statically known constructor is
   redirected to a copy of the callee specialized to it, and a ``case`` on
   a known constructor is reduced, so a program whose functions are known
   statically keeps no closure at all.

The result names the source computation each generated computation came
from, so a dynamic address in its trace can be read back as the address
the reference machine gives the same request.
"""

from __future__ import annotations

import copy
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from typing import Literal, cast, get_args

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.axes import Declarations
from quivers.qiec.checking import (
    CheckContext,
    KernelRegistry,
    infer_computation,
)
from quivers.qiec.coverage import (
    IndexEquation,
    Reachability,
    constructor_skolems,
    given_equations,
    refine_branch,
    solve_equations,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.declared_families import DeclaredFamily
from quivers.qiec.families import FamilyParameter
from quivers.qiec.effects import (
    ComputationType,
    HandlerDef,
    RowSubstitution,
    render_named_static,
)
from quivers.qiec.erasure import (
    ErasedForm,
    FiniteLayout,
    ModuleFamilies,
    erase_axes,
    open_applications,
)
from quivers.qiec.handler_instances import substitute_handler
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectInstanceId,
    FamilyId,
    HandlerId,
    OperationId,
    SourceOrigin,
    StaticScopeId,
    StaticVariableId,
)
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.kinds import (
    NAT,
    DATA_ROW,
    TYPE,
    EffectBinder,
    IndexBinder,
    Telescope,
    TelescopeBinder,
    TypeBinder,
)
from quivers.qiec.module import (
    called_computations,
    NamedComputation,
    QiecModule,
    _WeakenedComputation,
    declaration_registry,
    instance_names,
    validate_module,
)
from quivers.qiec.rows import (
    RowPredicate,
    combination_evidence,
    containment_evidence,
    entails_optional,
    render_type_row,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    match_function_rows,
    substitute_computation,
    substitute_lambda,
    substitute_local,
    substitute_row,
    substitute_type,
)
from quivers.qiec.terms import (
    FromOrdinal,
    Ordinal,
    TensorKernel,
    Apply,
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Comprehension,
    IndexFold,
    IndexScan,
    Loop,
    Traverse,
    Computation,
    ConstructorValue,
    FieldProjection,
    Handle,
    Lambda,
    LetBinding,
    LetRec,
    LetValue,
    LiteralValue,
    Local,
    Perform,
    Projection,
    RecordConcat,
    RecordDefaults,
    RecordFieldValue,
    RecordRestriction,
    RecordValue,
    RecursiveBinding,
    Return,
    TupleValue,
    Value,
    Var,
    SumBranch,
    VariantBranch,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantRest,
    VariantSplit,
)
from quivers.qiec.types import (
    UNIT,
    IndexLiteral,
    EffectVariable,
    FunctionType,
    IndexTerm,
    IndexVariable,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    StaticArgument,
    fin_extent,
    product_type,
    render_static,
)


type Strategy = Literal["specialize", "defunctionalize"]
"""How function values whose constructor is known statically are compiled."""

_ROW_TERMS = (
    RecordValue,
    FieldProjection,
    RecordRestriction,
    RecordConcat,
    RecordDefaults,
    VariantInjection,
    VariantEmbed,
    Lambda,
    Apply,
    VariantCase,
    VariantSplit,
    LetRec,
)
"""The core terms no backend reads."""

_ROW_TYPES = (RecordType, VariantType, FunctionType, TypeRow)
"""The core types no backend reads."""

_COMPUTATIONS: tuple[type[QiecModel], ...] = get_args(Computation.__value__)
"""Every computation class."""

_TYPES: tuple[type[QiecModel], ...] = (*get_args(TypeExpr.__value__), TypeRow)
"""Every type class, which erasure rewrites as a whole."""


class EliminationError(ValueError):
    """A program has no first-order form.

    Parameters
    ----------
    message : str
        What prevents the translation.
    computation : str
        The computation it concerns.
    origin : SourceOrigin or None
        Where in the source the refused term is written: the call, the
        function, or the computation; ``None`` when the refusal concerns
        no one term.
    code : str
        The stable diagnostic code of the condition.
    """

    def __init__(
        self,
        message: str,
        computation: str,
        origin: SourceOrigin | None = None,
        *,
        code: str = "qiec-first-order",
    ) -> None:
        location = _render_origin(origin)
        super().__init__(
            f"computation {computation!r}: {message}"
            + (f" (at {location})" if location else "")
        )
        self.reason = message
        self.computation = computation
        self.origin = origin
        self.code = code


def _render_origin(origin: SourceOrigin | None) -> str:
    """The file, line, and column of a source origin, as far as they are known.

    Parameters
    ----------
    origin : SourceOrigin or None
        The origin.

    Returns
    -------
    str
        ``file:line:column``, ``file:line``, or ``file``; the empty string
        when the origin records no file and no line.
    """
    if origin is None:
        return ""
    parts = [origin.file or origin.module]
    if origin.line is not None:
        parts.append(str(origin.line))
        if origin.column is not None:
            parts.append(str(origin.column))
    return ":".join(parts)


class Elimination(QiecModel):
    """A module translated to the first-order core.

    Parameters
    ----------
    module : QiecModule
        The first-order module.
    strategy : Strategy
        Whether statically known functions were specialized away.
    sources : tuple[tuple[str, str], ...]
        For each computation or handler the translation made, its name and
        the name of the source code it came from: the template it specializes, or
        the function it lifts. A dynamic address names the computation it
        is in; renaming by this table gives the reference machine's.
    templates : tuple[str, ...]
        The templates among the computations and handlers, which have no first-order form of their own: each
        is present only through its specializations.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    strategy: Strategy = "specialize"
    sources: tuple[tuple[str, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    templates: tuple[str, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def source_name(self, name: str) -> str:
        """The source name of a computation of the first-order module.

        Parameters
        ----------
        name : str
            A computation's name.

        Returns
        -------
        str
            The name of the source code it came from, or ``name`` itself
            for a computation the translation kept.
        """
        return dict(self.sources).get(name, name)


# ---------------------------------------------------------------------------
# generic traversal
# ---------------------------------------------------------------------------


def _children(node: object) -> tuple[object, ...]:
    """The parts of a kernel node a structural rewrite descends into.

    Parameters
    ----------
    node : object
        A kernel record, a tuple, or a leaf.

    Returns
    -------
    tuple[object, ...]
        A tuple's items, a record's field values, or nothing.
    """
    if isinstance(node, tuple):
        return node
    if isinstance(node, QiecModel):
        return tuple(getattr(node, name) for name in type(node).__field_specs__)
    return ()


def _rebuild(node: object, rebuilt: Mapping[int, object]) -> object:
    """A node over its rewritten children.

    Parameters
    ----------
    node : object
        The node.
    rebuilt : Mapping[int, object]
        The rewrite of each child, by the child's identity.

    Returns
    -------
    object
        The node itself when no child changed, else a copy.
    """
    if isinstance(node, tuple):
        items = tuple(rebuilt.get(id(item), item) for item in node)
        if all(new is old for new, old in zip(items, node, strict=True)):
            return node
        return items
    if isinstance(node, QiecModel):
        changes: dict[str, object] = {}
        for name in type(node).__field_specs__:
            old = getattr(node, name)
            new = rebuilt.get(id(old), old)
            if new is not old:
                changes[name] = new
        if not changes:
            return node
        return node.with_(**changes)
    return node


type Rule = Callable[[object, object], object]
"""A rewrite of one node: given the original node and the node rebuilt over
its rewritten children, the replacement."""


def rewrite[T](
    root: T,
    rule: Rule,
    *,
    opaque: tuple[type[object], ...] = (),
) -> T:
    """Rewrite a kernel graph bottom-up.

    Each node is first rebuilt over its rewritten children and then passed
    to ``rule`` together with the original. The walk keeps its own stack,
    so a long chain of binds is rewritten in bounded host stack.

    Parameters
    ----------
    root : T
        The node to rewrite.
    rule : Rule
        The rewrite of each node; it returns the rebuilt node to leave it
        alone.
    opaque : tuple[type[object], ...]
        Classes whose instances the walk does not enter; ``rule`` still
        sees each of them, as a leaf.

    Returns
    -------
    T
        The rewritten graph.
    """
    rebuilt: dict[int, object] = {}
    keep: list[object] = []
    stack: list[tuple[object, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in rebuilt:
            continue
        children = (
            []
            if isinstance(node, opaque)
            else [
                child
                for child in _children(node)
                if isinstance(child, QiecModel | tuple) and id(child) not in rebuilt
            ]
        )
        if not expanded and children:
            stack.append((node, True))
            stack.extend((child, False) for child in children)
            continue
        result = rule(
            node, node if isinstance(node, opaque) else _rebuild(node, rebuilt)
        )
        keep.append(node)
        rebuilt[id(node)] = result
    return cast(T, rebuilt[id(root)])


def nodes(root: object) -> Iterator[object]:
    """Every kernel node reachable from a root, each once.

    Parameters
    ----------
    root : object
        The root.

    Yields
    ------
    object
        Each record reachable through fields and tuples.
    """
    seen: set[int] = set()
    stack: list[object] = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, QiecModel):
            yield node
        stack.extend(
            child for child in _children(node) if isinstance(child, QiecModel | tuple)
        )


def kernel_bodies(root: object) -> tuple[Lambda, ...]:
    """The lambdas a graph writes in the function slots of tensor kernels.

    A kernel's function operand is the body the kernel runs, under the
    binder of its argument, as a fold's step is: it is never a value that
    flows. Elimination keeps it in place, translating only its body, and
    the first-order core admits it there and nowhere else.

    Parameters
    ----------
    root : object
        The graph.

    Returns
    -------
    tuple[Lambda, ...]
        The lambdas, each the operand of a kernel at a function slot.
    """
    found: list[Lambda] = []
    for node in nodes(root):
        if not isinstance(node, TensorKernel):
            continue
        # Only a function slot holds a lambda: a kernel's other operands
        # are tensors and first-order structures, by its typing rule.
        found.extend(
            argument for argument in node.arguments if isinstance(argument, Lambda)
        )
    return tuple(found)


def _higher(root: object) -> bool:
    """Whether a graph holds a row, a record, a variant, or a function.

    The lambda in a kernel's function slot, and its function type, are
    the kernel's body and do not count; what its body holds does.

    Parameters
    ----------
    root : object
        The graph.

    Returns
    -------
    bool
        True when it holds a term or type no backend reads.
    """
    exempt = {
        identity
        for body in kernel_bodies(root)
        for identity in (id(body), id(body.result_type))
    }
    return any(
        isinstance(node, (*_ROW_TERMS, *_ROW_TYPES)) and id(node) not in exempt
        for node in nodes(root)
    )


def _static_variables(root: object) -> bool:
    """Whether a graph mentions a declaration's static variable.

    Parameters
    ----------
    root : object
        The graph.

    Returns
    -------
    bool
        True when a type, row, index, or effect variable occurs in it.
    """
    return any(
        isinstance(node, TypeVariable | IndexVariable | EffectVariable)
        for node in nodes(root)
    )


def is_first_order(module: QiecModule) -> bool:
    """Whether a module holds nothing the elimination would translate.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    bool
        True when no computation, family, or effect mentions a row, a
        record, a variant, or a function type or value, and no computation
        states a row predicate.
    """
    for computation in module.computations:
        if computation.predicates or _higher(computation):
            return False
    return not any(
        _higher(item)
        for item in (*module.constructors, *module.effects, *module.handlers)
    )


def higher_order_computations(
    computations: tuple[NamedComputation, ...],
) -> frozenset[ComputationId]:
    """The computations whose first-order form is another computation.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        Computations of one module.

    Returns
    -------
    frozenset[ComputationId]
        Each that holds a row, a record, a variant, or a function, or states
        a row predicate, and each that calls such a one among them, directly
        or through others.
    """
    callers: dict[ComputationId, set[ComputationId]] = {}
    for computation in computations:
        for callee in called_computations(computation.body):
            callers.setdefault(callee, set()).add(computation.id)
    pending = [
        computation.id
        for computation in computations
        if computation.predicates or _higher(computation)
    ]
    found: set[ComputationId] = set()
    while pending:
        identity = pending.pop()
        if identity not in found:
            found.add(identity)
            pending.extend(callers.get(identity, ()))
    return frozenset(found)


# ---------------------------------------------------------------------------
# free locals
# ---------------------------------------------------------------------------


def free_locals(term: object) -> tuple[Local, ...]:
    """The locals a term reads that it does not bind, sorted by name.

    QIEC rejects rebinding a name in scope, so a name read in a term and
    bound in it is bound by the binding the read is under.

    Parameters
    ----------
    term : object
        A value or computation.

    Returns
    -------
    tuple[Local, ...]
        Its free locals.
    """
    read: set[Local] = set()
    bound: set[Local] = set()
    for node in nodes(term):
        if isinstance(node, Var):
            read.add(node.local)
        elif isinstance(node, Bind):
            bound.add(node.binder)
        elif isinstance(node, CaseBranch):
            bound.update(node.fields)
        elif isinstance(node, LetBinding):
            bound.add(node.binder)
        elif isinstance(node, Comprehension | Traverse):
            bound.add(node.binder)
        elif isinstance(node, IndexFold | IndexScan | Loop):
            bound.update(node.binders)
        elif isinstance(node, Lambda):
            bound.add(node.parameter)
        elif isinstance(node, RecursiveBinding):
            bound.add(node.binder)
        elif isinstance(node, VariantBranch | VariantRest | SumBranch):
            bound.add(node.binder)
    return tuple(sorted(read - bound, key=lambda local: local.name))


# ---------------------------------------------------------------------------
# the bodies of a module
# ---------------------------------------------------------------------------


class _Bodies:
    """The bodies a translation ranges over, each as a computation.

    A clause is checked with its handler's parameters and its own in scope,
    answers the handler's output type, and performs at most what the
    handler introduces, which is a computation's signature. A function
    written in a clause cannot resume, so lifting one out of this
    computation leaves every resumption of the clause in it.

    Parameters
    ----------
    module : QiecModule
        The module, whose interfaces name the operations clauses answer.
    """

    def __init__(self, module: QiecModule) -> None:
        self.module = module
        self.operations = {
            operation.id: operation.name
            for effect in module.effects
            for operation in effect.operations
        }

    def of(
        self,
        computations: tuple[NamedComputation, ...],
        handlers: tuple[HandlerDef, ...],
    ) -> tuple[NamedComputation, ...]:
        """Enumerate the bodies of a group of declarations.

        Parameters
        ----------
        computations : tuple[NamedComputation, ...]
            The computations, each its own body.
        handlers : tuple[HandlerDef, ...]
            The handlers.

        Returns
        -------
        tuple[NamedComputation, ...]
            The computations, then each handler's return clause and
            operation clauses that state a body.
        """
        clauses: list[NamedComputation] = []
        for handler in handlers:
            returned = handler.return_clause
            if returned is not None:
                clauses.append(
                    self._clause(handler, None, (returned.binder,), returned.body)
                )
            clauses.extend(
                self._clause(handler, clause.operation, clause.parameters, clause.body)
                for clause in handler.clauses
                if clause.body is not None
            )
        return (*computations, *clauses)

    def restore(
        self, bodies: tuple[NamedComputation, ...], handlers: tuple[HandlerDef, ...]
    ) -> tuple[tuple[NamedComputation, ...], tuple[HandlerDef, ...]]:
        """Put rewritten bodies back in their declarations.

        Parameters
        ----------
        bodies : tuple[NamedComputation, ...]
            The rewritten bodies, with any computation a pass has added.
        handlers : tuple[HandlerDef, ...]
            The handlers the clauses among them were read from.

        Returns
        -------
        tuple[tuple[NamedComputation, ...], tuple[HandlerDef, ...]]
            The computations, and the handlers over their rewritten clauses.
        """
        by_id = {body.id: body.body for body in bodies}
        clauses: set[ComputationId] = set()
        restored: list[HandlerDef] = []
        for handler in handlers:
            returned = handler.return_clause
            if returned is not None:
                identity = _clause_id(handler, None)
                clauses.add(identity)
                returned = returned.with_(body=by_id[identity])
            operations = []
            for clause in handler.clauses:
                if clause.body is not None:
                    identity = _clause_id(handler, clause.operation)
                    clauses.add(identity)
                    clause = clause.with_(body=by_id[identity])
                operations.append(clause)
            restored.append(
                handler.with_(return_clause=returned, clauses=tuple(operations))
            )
        return (
            tuple(body for body in bodies if body.id not in clauses),
            tuple(restored),
        )

    def _clause(
        self,
        handler: HandlerDef,
        operation: OperationId | None,
        parameters: tuple[Local, ...],
        body: Computation,
    ) -> NamedComputation:
        """Read one clause as a computation.

        Parameters
        ----------
        handler : HandlerDef
            The handler.
        operation : OperationId or None
            The operation the clause answers, or ``None`` for the return
            clause.
        parameters : tuple[Local, ...]
            What the clause binds.
        body : Computation
            Its body.

        Returns
        -------
        NamedComputation
            The computation, over the handler's binders and those of the
            operation that the clause mentions.
        """
        name = "return" if operation is None else self.operations[operation]
        origins = [node for node in nodes(body) if isinstance(node, SourceOrigin)]
        origin = min(
            origins,
            key=lambda item: (item.line or 0, item.column or 0),
            default=SourceOrigin(
                module=self.module.module,
                structural_path=(handler.name, name),
                role="clause",
                source_protocol=self.module.source_protocol,
            ),
        )
        return NamedComputation(
            id=_clause_id(handler, operation),
            name=f"{handler.name}.{name}",
            telescope=(
                *handler.telescope,
                *_other_binders(
                    (parameters, body), {binder.name for binder in handler.telescope}
                ),
            ),
            parameters=(*handler.parameters, *parameters),
            body=body,
            type=ComputationType(
                result=handler.output_type, effects=handler.introduced
            ),
            origin=origin,
        )


def _clause_id(handler: HandlerDef, operation: OperationId | None) -> ComputationId:
    """The identity of the computation a clause is read as.

    Parameters
    ----------
    handler : HandlerDef
        The handler.
    operation : OperationId or None
        The operation, or ``None`` for the return clause.

    Returns
    -------
    ComputationId
        An identity derived from both.
    """
    return ComputationId.derive(
        "clause", handler.id, "return" if operation is None else operation
    )


def _other_binders(root: object, declared: set[str]) -> Telescope:
    """The binders of a polymorphic operation that its clause mentions.

    Parameters
    ----------
    root : object
        The clause's parameters and body.
    declared : set[str]
        The names of the handler's own binders.

    Returns
    -------
    Telescope
        One binder for each other variable matched by name, in order of
        first occurrence.
    """
    found: dict[str, TelescopeBinder] = {}
    for node in nodes(root):
        if (
            isinstance(node, TypeVariable | IndexVariable | EffectVariable)
            and node.identity is None
            and node.name not in declared
        ):
            if isinstance(node, TypeVariable):
                binder: TelescopeBinder = TypeBinder(name=node.name, kind=node.kind)
            elif isinstance(node, IndexVariable):
                binder = IndexBinder(name=node.name, sort=node.sort)
            else:
                binder = EffectBinder(name=node.name)
            found.setdefault(node.name, binder)
    return tuple(found.values())


def _require_closed_operations(
    module: QiecModule, bodies: tuple[NamedComputation, ...]
) -> None:
    """Refuse a use of an operation that states an open function type.

    An operation keeps one signature at every request, since its identity
    is what a request, a clause, and a runtime attachment agree on. A
    function type in it that mentions a binder of the operation or of its
    interface has no closure family, which exists for closed types only.

    Parameters
    ----------
    module : QiecModule
        The module, whose interfaces are read.
    bodies : tuple[NamedComputation, ...]
        The bodies that may request or answer an operation.

    Raises
    ------
    EliminationError
        With code ``qiec-open-operation``, at the first request of such an
        operation.
    """
    opened = {
        operation.id: (effect.ref.name, operation.name, function)
        for effect in module.effects
        for operation in effect.operations
        for function in nodes(
            (*(item.type for item in operation.arguments), operation.result_type)
        )
        if isinstance(function, FunctionType) and _static_variables(function)
    }
    if not opened:
        return
    for body in bodies:
        for node in nodes(body.body):
            if isinstance(node, Perform) and node.request.operation in opened:
                effect, name, function = opened[node.request.operation]
                raise EliminationError(
                    f"requests operation `{name}` of effect `{effect}`, whose "
                    f"signature states the function type {render_named_static(function, instance_names(module))}; "
                    "that type mentions a binder of the declaration, and a "
                    "function has a first-order form at a closed type only. "
                    "Declare the operation at the types it is used at",
                    body.name,
                    node.request.origin.origin,
                    code="qiec-open-operation",
                )


# ---------------------------------------------------------------------------
# 1. specialization of templates
# ---------------------------------------------------------------------------


type _TemplateId = ComputationId | HandlerId
"""What a call or an installation names."""


class _Owner(QiecModel):
    """A declaration with binders and bodies, as specialization reads it.

    Parameters
    ----------
    id : ComputationId or HandlerId
        The declaration's identity.
    telescope : Telescope
        Its static binders.
    types : tuple[StaticArgument, ...]
        The types and interfaces its signature and its bodies' state.
    bodies : tuple[Computation, ...]
        Its bodies.
    predicates : tuple[RowPredicate, ...]
        The row predicates it assumes.
    """

    id: _TemplateId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    types: tuple[StaticArgument, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bodies: tuple[Computation, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    predicates: tuple[RowPredicate, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


def _owner(declaration: NamedComputation | HandlerDef, bodies: _Bodies) -> _Owner:
    """Read a computation or a handler as an owner of bodies.

    Parameters
    ----------
    declaration : NamedComputation or HandlerDef
        The declaration.
    bodies : _Bodies
        The enumeration of a module's bodies.

    Returns
    -------
    _Owner
        Its binders, the types it states, and its bodies.
    """
    if isinstance(declaration, NamedComputation):
        own = (declaration,)
        types: tuple[StaticArgument, ...] = ()
        predicates = declaration.predicates
    else:
        own = bodies.of((), (declaration,))
        types = (
            *(parameter.type for parameter in declaration.parameters),
            declaration.effect,
            declaration.input_type,
            declaration.output_type,
        )
        predicates = ()
    return _Owner(
        id=declaration.id,
        telescope=declaration.telescope,
        types=(
            *types,
            *(
                type_
                for body in own
                for type_ in (
                    *(parameter.type for parameter in body.parameters),
                    body.type.result,
                )
            ),
        ),
        bodies=tuple(body.body for body in own),
        predicates=predicates,
    )


def _open_effect_rows(type_: object) -> bool:
    """Whether a type has a function type with an open effect row.

    Parameters
    ----------
    type_ : object
        The type.

    Returns
    -------
    bool
        True when a function type in it performs a row variable.
    """
    return any(
        isinstance(node, FunctionType) and node.effects.tail is not None
        for node in nodes(type_)
    )


def _declared_names(root: object) -> frozenset[str]:
    """The names of the declaration binders a graph mentions.

    Parameters
    ----------
    root : object
        The graph.

    Returns
    -------
    frozenset[str]
        The name of each type, index, or effect variable in it that is
        matched by name, as a declaration's binder is, rather than by a
        case branch's rigid identity.
    """
    return frozenset(
        node.name
        for node in nodes(root)
        if isinstance(node, TypeVariable | IndexVariable | EffectVariable)
        and node.identity is None
    )


def _templates(
    owners: tuple[_Owner, ...],
    declarations: Declarations,
    *,
    elements: bool,
) -> dict[_TemplateId, frozenset[str]]:
    """The declarations that have no first-order form of their own.

    A closure family is keyed by a closed function type and a record or
    variant is erased at closed rows, so a static binder must be fixed
    before export exactly when it can reach one of them. A binder is
    *fixed* when it is a row binder, when it occurs in a function type of
    the computation's signature or body or in a row predicate it states,
    when elements are to be held as ordinals and it decides whether a type
    is (`_decides_layout`),
    or when it occurs in a static argument the computation passes at a
    fixed binder of a template it calls. Every other binder stays a
    binder of the first-order form: a value whose type mentions it is
    passed as it is, and a function capturing such a value carries the
    binder as an existential argument of its closure constructor.

    A computation is a template when it has a fixed binder, states a row
    predicate, or has a parameter or result of a function type with an
    open effect row. A handler is one by the same rule, read over its
    interface, its input and output types, and its clauses; it is used
    where it is installed, as a computation is where it is called.

    Parameters
    ----------
    owners : tuple[_Owner, ...]
        The module's computations and handlers.
    declarations : Declarations
        The module's families, which say what types may be finite.
    elements : bool
        Whether elements of finite families and sums are to be held as
        ordinals.

    Returns
    -------
    dict[ComputationId | HandlerId, frozenset[str]]
        Each template's fixed binders, by name.
    """
    layout = FiniteLayout(declarations)
    fixed: dict[_TemplateId, set[str]] = {}
    by_rows: set[_TemplateId] = set()
    uses: dict[_TemplateId, tuple[Call | Handle, ...]] = {}
    for owner in owners:
        names = {binder.name for binder in owner.telescope}
        stated = (*owner.types, *owner.bodies)
        found = {
            binder.name
            for binder in owner.telescope
            if isinstance(binder, TypeBinder) and binder.kind == DATA_ROW
        }
        found |= names & _declared_names(owner.predicates)
        found |= names & {
            name
            for root in stated
            for node in nodes(root)
            if isinstance(node, FunctionType)
            for name in _declared_names(node)
        }
        if names and elements:
            found |= names & _decides_layout(stated, layout)
        fixed[owner.id] = found
        if owner.predicates or any(_open_effect_rows(type_) for type_ in owner.types):
            by_rows.add(owner.id)
        uses[owner.id] = tuple(
            node for node in nodes(owner.bodies) if isinstance(node, Call | Handle)
        )
    by_id = {owner.id: owner for owner in owners}
    changed = True
    while changed:
        changed = False
        for owner in owners:
            names = {binder.name for binder in owner.telescope}
            for use in uses[owner.id]:
                used = by_id.get(use.callee if isinstance(use, Call) else use.handler)
                if used is None:
                    continue
                reached = names & _declared_names(
                    _fixed_arguments(
                        used.telescope, fixed[used.id], use.static_arguments
                    )
                )
                if not reached <= fixed[owner.id]:
                    fixed[owner.id] |= reached
                    changed = True
    return {
        identity: frozenset(names)
        for identity, names in fixed.items()
        if names or identity in by_rows
    }


def _decides_layout(root: object, layout: FiniteLayout) -> frozenset[str]:
    """The static names whose instances decide how a type is held.

    ``Option[A]`` is held as an ordinal where ``A`` is finite and as itself
    elsewhere, and the position of an element of ``A`` is computed by what
    ``A`` is, so a computation stating either has one first-order form per
    instance.

    Parameters
    ----------
    root : object
        A computation's signature and body.
    layout : FiniteLayout
        The layout of the module's finite types.

    Returns
    -------
    frozenset[str]
        The names occurring in a family or sum that some instance makes
        finite, or in the element type of a position.
    """
    names: set[str] = set()
    for application in open_applications(root):
        variables = _declared_names(application)
        # Distinct occurrences can name the same extent (Fin n + Fin n).
        # Only declaration variables admit a substitution by name.
        extents = dict.fromkeys(
            node.name
            for node in nodes(application)
            if isinstance(node, IndexVariable)
            and node.sort == NAT
            and node.identity is None
            and node.size_of is None
        )
        smallest = StaticSubstitution(
            types=tuple((name, UNIT) for name in variables),
            indices=tuple((name, IndexLiteral(value=1, sort=NAT)) for name in extents),
        )
        if layout.size(substitute_type(application, smallest)) is not None:
            names |= variables
    for node in nodes(root):
        if isinstance(node, Ordinal):
            # A Fin element already is its position at every extent. Forcing
            # specialization at zero would check unreachable argmin calls
            # as if their operands had been declared with empty axes.
            if fin_extent(node.axis) is None:
                names |= _declared_names(node.axis)
        elif isinstance(node, FromOrdinal):
            shape = tensor_shape(node.result_type)
            names |= _declared_names(node.result_type if shape is None else shape[0])
    return frozenset(names)


def _fixed_arguments(
    telescope: Telescope,
    fixed: frozenset[str] | set[str],
    arguments: tuple[StaticArgument, ...],
) -> tuple[StaticArgument, ...]:
    """The static arguments of a use at its declaration's fixed binders.

    Parameters
    ----------
    telescope : Telescope
        The binders of the computation called or the handler installed.
    fixed : frozenset[str] or set[str]
        The names of its fixed binders.
    arguments : tuple[StaticArgument, ...]
        The use's static arguments, one per binder.

    Returns
    -------
    tuple[StaticArgument, ...]
        The arguments at the fixed binders, in telescope order.
    """
    return tuple(
        argument
        for binder, argument in zip(telescope, arguments, strict=True)
        if binder.name in fixed
    )


def annotated_type(value: Value) -> TypeExpr | None:
    """The type a value term states for itself.

    Parameters
    ----------
    value : Value
        A value.

    Returns
    -------
    TypeExpr or None
        The local's type of a variable, a literal's type, or the stated
        result type of any other term that records one.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    stated = getattr(value, "result_type", None)
    return cast(TypeExpr, stated) if stated is not None else None


class _Instantiation(QiecModel):
    """A template at the arguments one use of it gives.

    Parameters
    ----------
    key : tuple[object, ...]
        The template, its fixed arguments, and its effect rows, which
        identify the copy.
    substitution : StaticSubstitution
        The instantiation of its fixed binders and effect rows.
    telescope : Telescope
        Its other binders, which the copy keeps.
    arguments : tuple[StaticArgument, ...]
        The use's static arguments at those.
    """

    key: tuple[object, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    substitution: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Specializer:
    """Copy each template once per closed instantiation a program reaches.

    A copy fixes the template's fixed binders (see `_templates`) and keeps
    the others as its own binders, so a call whose other static arguments
    are bound by a pattern, or are the caller's own binders, reaches the
    copy at those arguments.

    Parameters
    ----------
    module : QiecModule
        The module.
    bodies : _Bodies
        The enumeration of its bodies.
    elements : bool
        Whether elements of finite families and sums are to be held as
        ordinals, which fixes the binders deciding it.
    """

    def __init__(
        self,
        module: QiecModule,
        bodies: _Bodies,
        *,
        elements: bool,
    ) -> None:
        self.bodies = bodies
        self.by_id = {item.id: item for item in module.computations}
        self.handlers = {item.id: item for item in module.handlers}
        self.fixed = _templates(
            tuple(
                _owner(item, bodies)
                for item in (*module.computations, *module.handlers)
            ),
            ModuleFamilies(module),
            elements=elements,
        )
        self.templates = frozenset(self.fixed)
        self.names = {item.name for item in module.computations}
        self.handler_names = {item.name for item in module.handlers}
        self.made: dict[tuple[object, ...], NamedComputation] = {}
        self.made_handlers: dict[tuple[object, ...], HandlerDef] = {}
        self.pending: deque[
            tuple[NamedComputation | HandlerDef, tuple[tuple[object, ...], ...]]
        ] = deque()
        self.sources: list[tuple[str, str]] = []
        self.copies: dict[ComputationId, ComputationId] = {}

    def run(self) -> tuple[tuple[NamedComputation, ...], tuple[HandlerDef, ...]]:
        """Specialize every template a non-template reaches.

        Returns
        -------
        tuple[tuple[NamedComputation, ...], tuple[HandlerDef, ...]]
            The computations and the handlers: of each, the non-templates,
            then the specializations in the order they were first reached.
        """
        computations: list[NamedComputation] = []
        handlers: list[HandlerDef] = []
        self.pending.extend(
            (item, ())
            for item in (*self.by_id.values(), *self.handlers.values())
            if item.id not in self.templates
        )
        while self.pending:
            item, chain = self.pending.popleft()
            own = ((item,), ()) if isinstance(item, NamedComputation) else ((), (item,))
            redirected = tuple(
                body.with_(body=self._redirect(body, chain))
                for body in self.bodies.of(*own)
            )
            made, installed = self.bodies.restore(redirected, own[1])
            computations.extend(made)
            handlers.extend(installed)
        return tuple(computations), tuple(handlers)

    def _redirect(
        self, computation: NamedComputation, chain: tuple[tuple[object, ...], ...]
    ) -> Computation:
        """Redirect the uses of templates in a body to specializations.

        Parameters
        ----------
        computation : NamedComputation
            The computation whose body is rewritten.
        chain : tuple[tuple[object, ...], ...]
            The specializations the computation was reached through.

        Returns
        -------
        Computation
            The body.
        """

        def rule(original: object, node: object) -> object:
            """Specialize a call or an installation of a template.

            Parameters
            ----------
            original : object
                The node before its children were rewritten.
            node : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The use of the specialization or the incoming node.
            """
            if isinstance(node, Call) and node.callee in self.templates:
                return self._call(node, computation.name, chain)
            if isinstance(node, Handle) and node.handler in self.templates:
                return self._install(node, computation, chain)
            return node

        return rewrite(computation.body, rule)

    def _call(
        self, call: Call, caller: str, chain: tuple[tuple[object, ...], ...]
    ) -> Call:
        """Redirect one call of a template.

        Parameters
        ----------
        call : Call
            The call, at closed static arguments for the template's fixed
            binders.
        caller : str
            The calling computation, for a refusal.
        chain : tuple[tuple[object, ...], ...]
            The specializations the caller was reached through.

        Returns
        -------
        Call
            The call of the specialization, at the static arguments of the
            template's other binders.
        """
        callee = self.by_id[call.callee]
        at = self._instantiation(callee, call, caller, call.origin, chain)
        specialized = self.made.get(at.key)
        if specialized is None:
            specialized = self._specialize(callee, at)
            self.made[at.key] = specialized
            self.pending.append((specialized, (*chain, at.key)))
        return Call(
            callee=specialized.id,
            name=specialized.name,
            static_arguments=at.arguments,
            arguments=call.arguments,
            result_type=call.result_type,
            effects=call.effects,
            origin=call.origin,
        )

    def _install(
        self,
        handle: Handle,
        owner: NamedComputation,
        chain: tuple[tuple[object, ...], ...],
    ) -> Handle:
        """Redirect one installation of a template.

        Parameters
        ----------
        handle : Handle
            The installation, at closed static arguments for the
            template's fixed binders.
        owner : NamedComputation
            The body it is written in, for a refusal.
        chain : tuple[tuple[object, ...], ...]
            The specializations that body was reached through.

        Returns
        -------
        Handle
            The installation of the specialization, at the static
            arguments of the template's other binders.
        """
        handler = self.handlers[handle.handler]
        at = self._instantiation(handler, handle, owner.name, owner.origin, chain)
        specialized = self.made_handlers.get(at.key)
        if specialized is None:
            name = _fresh_name(f"{handler.name}__at", self.handler_names)
            self.sources.append((name, handler.name))
            specialized = substitute_handler(
                handler, at.substitution, at.telescope
            ).with_(id=HandlerId.derive("specialized", *at.key), name=name)
            self.made_handlers[at.key] = specialized
            self.pending.append((specialized, (*chain, at.key)))
        return handle.with_(handler=specialized.id, static_arguments=at.arguments)

    def _instantiation(
        self,
        template: NamedComputation | HandlerDef,
        use: Call | Handle,
        caller: str,
        origin: SourceOrigin,
        chain: tuple[tuple[object, ...], ...],
    ) -> _Instantiation:
        """Read a template at the arguments of one use.

        Parameters
        ----------
        template : NamedComputation or HandlerDef
            The computation called or the handler installed.
        use : Call or Handle
            The call or the installation.
        caller : str
            The body the use is written in, for a refusal.
        origin : SourceOrigin
            Where it is written, for a refusal.
        chain : tuple[tuple[object, ...], ...]
            The specializations that body was reached through.

        Returns
        -------
        _Instantiation
            The copy the use needs, and the arguments it is used at.

        Raises
        ------
        EliminationError
            If a static argument at a fixed binder is not closed, or the
            template is reached again at other fixed arguments while it is
            being specialized, which no finite set of copies can follow.
        """
        verb = "calls" if isinstance(use, Call) else "installs"
        fixed = self.fixed[template.id]
        closing = _fixed_arguments(template.telescope, fixed, use.static_arguments)
        if _static_variables(closing):
            fixed_names = ", ".join(
                binder.name for binder in template.telescope if binder.name in fixed
            )
            raise EliminationError(
                f"{verb} template {template.name!r} at "
                f"[{', '.join(render_static(argument) for argument in closing)}] "
                f"for its binders [{fixed_names}], which are not closed; a "
                "function type or row mentions those binders, and its closure "
                "family or erased form exists only at closed arguments",
                caller,
                origin,
            )
        substitution = instantiate_telescope(
            tuple(binder for binder in template.telescope if binder.name in fixed),
            closing,
        )
        rest = tuple(
            (binder, argument)
            for binder, argument in zip(
                template.telescope, use.static_arguments, strict=True
            )
            if binder.name not in fixed
        )
        actual = tuple(annotated_type(argument) for argument in use.arguments)
        rows = RowSubstitution()
        if all(type_ is not None for type_ in actual):
            instantiation = instantiate_telescope(
                template.telescope, use.static_arguments
            )
            rows = match_function_rows(
                tuple(
                    substitute_type(parameter.type, instantiation)
                    for parameter in template.parameters
                ),
                cast(tuple[TypeExpr, ...], actual),
            )
        key: tuple[object, ...] = (template.id, closing, rows)
        for earlier in chain:
            if earlier[0] == template.id and earlier != key:
                raise EliminationError(
                    f"{verb} template {template.name!r} at another row or type while "
                    "it is being specialized; polymorphic recursion has no finite "
                    "specialization",
                    caller,
                    origin,
                )
        return _Instantiation(
            key=key,
            substitution=substitution.with_(effect_rows=rows),
            telescope=tuple(binder for binder, _ in rest),
            arguments=tuple(argument for _, argument in rest),
        )

    def _specialize(
        self, callee: NamedComputation, at: _Instantiation
    ) -> NamedComputation:
        """Copy a template at one instantiation.

        Parameters
        ----------
        callee : NamedComputation
            The template.
        at : _Instantiation
            Its fixed binders' arguments, and the binders the copy keeps.

        Returns
        -------
        NamedComputation
            The copy, over the binders it keeps and with no predicate.
        """
        name = _fresh_name(f"{callee.name}__at", self.names)
        self.sources.append((name, callee.name))
        identity = ComputationId.derive("specialized", *at.key)
        substitution = at.substitution
        self.copies[identity] = callee.id
        return NamedComputation(
            id=identity,
            name=name,
            telescope=at.telescope,
            parameters=tuple(
                Local(
                    name=parameter.name,
                    type=substitute_type(parameter.type, substitution),
                )
                for parameter in callee.parameters
            ),
            body=substitute_computation(callee.body, substitution),
            type=ComputationType(
                result=substitute_type(callee.type.result, substitution),
                effects=substitute_row(callee.type.effects, substitution),
            ),
            origin=callee.origin,
        )


def _fresh_name(stem: str, taken: set[str]) -> str:
    """A computation name not yet taken, recorded as taken.

    Parameters
    ----------
    stem : str
        The name's stem.
    taken : set[str]
        Names in use, extended in place.

    Returns
    -------
    str
        ``<stem>_<n>`` for the least free ``n``.
    """
    serial = 1
    while f"{stem}_{serial}" in taken:
        serial += 1
    name = f"{stem}_{serial}"
    taken.add(name)
    return name


# ---------------------------------------------------------------------------
# 2-3. closure conversion and defunctionalization
# ---------------------------------------------------------------------------


class _ClosureFamily(QiecModel):
    """The generated family of the function values of one function type.

    Parameters
    ----------
    family : FamilyDecl
        The family, before its constructors are all known.
    function_type : FunctionType
        The function type it represents.
    constructors : tuple[tuple[ConstructorDecl, ComputationId, str], ...]
        Each constructor, the computation its application calls, and that
        computation's name.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    function_type: FunctionType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[tuple[ConstructorDecl, ComputationId, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class _LiftScope(QiecModel):
    """The static variables a lifted function abstracts.

    Parameters
    ----------
    telescope : Telescope
        The binders of the lifted computation and of its closure
        constructor: one per static variable the function mentions and
        does not bind, which is a binder of the computation it is written
        in or a skolem of a case branch it is written under.
    arguments : tuple[StaticArgument, ...]
        Those variables as they stand where the closure is built, in
        binder order: the static arguments of the closure constructor.
    renaming : StaticSubstitution
        The substitution of each of those variables by its binder.
    """

    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    renaming: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _StaticVariable = TypeVariable | IndexVariable | EffectVariable
"""A static variable, named as a declaration's binder or rigid as a skolem."""


def _binder_variable(binder: TelescopeBinder) -> _StaticVariable:
    """The variable a telescope binder binds.

    Parameters
    ----------
    binder : TelescopeBinder
        The binder.

    Returns
    -------
    _StaticVariable
        The type, index, or effect variable of its name, matched by name.
    """
    if isinstance(binder, TypeBinder):
        return TypeVariable(name=binder.name, kind=binder.kind)
    if isinstance(binder, IndexBinder):
        return IndexVariable(name=binder.name, sort=binder.sort)
    return EffectVariable(name=binder.name)


def _skolem_identity(argument: StaticArgument) -> StaticVariableId:
    """The rigid identity of a case branch's skolem.

    Parameters
    ----------
    argument : StaticArgument
        A static argument a branch binds.

    Returns
    -------
    StaticVariableId
        Its identity.

    Raises
    ------
    TypeError
        If the argument is not a rigid variable, which a branch's
        canonical skolems always are.
    """
    if (
        isinstance(argument, TypeVariable | IndexVariable | EffectVariable)
        and argument.identity is not None
    ):
        return argument.identity
    raise TypeError(f"a branch binds {render_static(argument)}, not a skolem")


def _lift_scope(owner: NamedComputation, functions: tuple[Lambda, ...]) -> _LiftScope:
    """The static variables a group of functions mentions and does not bind.

    Parameters
    ----------
    owner : NamedComputation
        The computation the functions are written in, whose binders a
        variable matched by name refers to.
    functions : tuple[Lambda, ...]
        The functions, with the most general unifier of the givens of
        the case branches they are written under already applied.

    Returns
    -------
    _LiftScope
        A binder for each such variable, in order of first occurrence,
        named after it and distinct from the others.
    """
    declared = {binder.name: binder for binder in owner.telescope}
    bound = {
        argument.identity
        for function in functions
        for node in nodes(function)
        if isinstance(node, CaseBranch)
        for argument in node.static_arguments
        if isinstance(argument, TypeVariable | IndexVariable | EffectVariable)
    }
    found: dict[object, _StaticVariable] = {}
    for function in functions:
        for node in nodes(function):
            if not isinstance(node, TypeVariable | IndexVariable | EffectVariable):
                continue
            if node.identity is None:
                if node.name in declared:
                    found.setdefault((node.tag, node.name), node)
            elif node.identity not in bound:
                found.setdefault(node.identity, node)
    taken: set[str] = set()
    telescope: list[TelescopeBinder] = []
    types: list[tuple[str, TypeExpr]] = []
    indices: list[tuple[str, IndexTerm]] = []
    effects: list[tuple[str, EffectVariable]] = []
    rigid: list[tuple[StaticVariableId, StaticArgument]] = []
    for variable in found.values():
        name = variable.name
        serial = 1
        while name in taken:
            name = f"{variable.name}_{serial}"
            serial += 1
        taken.add(name)
        binder: TelescopeBinder
        if isinstance(variable, TypeVariable):
            binder = TypeBinder(name=name, kind=variable.kind)
        elif isinstance(variable, IndexVariable):
            binder = IndexBinder(name=name, sort=variable.sort)
        else:
            binder = EffectBinder(name=name)
        telescope.append(binder)
        replacement = _binder_variable(binder)
        if variable.identity is not None:
            rigid.append((variable.identity, replacement))
        elif isinstance(variable, TypeVariable):
            types.append((variable.name, cast(TypeVariable, replacement)))
        elif isinstance(variable, IndexVariable):
            indices.append((variable.name, cast(IndexVariable, replacement)))
        else:
            effects.append((variable.name, cast(EffectVariable, replacement)))
    return _LiftScope(
        telescope=tuple(telescope),
        arguments=tuple(found.values()),
        renaming=StaticSubstitution(
            types=tuple(types),
            indices=tuple(indices),
            effects=tuple(effects),
            rigid=tuple(rigid),
        ),
    )


class _BranchScopes(QiecModel):
    """The case branches each function of a body is written under.

    Parameters
    ----------
    equations : tuple[tuple[int, tuple[IndexEquation, ...]], ...]
        For each function value and each group of local recursive
        definitions, by the identity of its node, the equations the case
        branches enclosing it establish.
    impossible : frozenset[int]
        The identities of the branches whose equations have no solution,
        which the checker does not check and no run can select.
    """

    equations: tuple[tuple[int, tuple[IndexEquation, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    impossible: frozenset[int] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _branch_scopes(body: Computation, registry: KernelRegistry) -> _BranchScopes:
    """Read the equations every function of a body is checked under.

    Each case branch adds the equations its constructor's result indices
    state about the scrutinee's indices, as the checker's refinement
    does, to the equations of the branches enclosing it.

    Parameters
    ----------
    body : Computation
        A computation's body.
    registry : KernelRegistry
        The module's declarations, which give each constructor's result
        indices.

    Returns
    -------
    _BranchScopes
        The equations at each function and recursive group, and the
        branches no run can select.

    Raises
    ------
    EliminationError
        If a case's scrutinee states no family type, which the checker
        has already refused, so the translation is at fault.
    """
    equations: dict[int, tuple[IndexEquation, ...]] = {}
    impossible: set[int] = set()
    stack: list[tuple[object, tuple[IndexEquation, ...]]] = [(body, ())]
    while stack:
        node, given = stack.pop()
        if isinstance(node, _TYPES):
            continue
        if isinstance(node, Lambda | LetRec):
            equations[id(node)] = given
        if isinstance(node, Case):
            scrutinee = annotated_type(node.scrutinee)
            if not isinstance(scrutinee, TypeApplication):
                raise TypeError("a case scrutinee states no family type")
            family = registry.family_for_type(scrutinee)
            stack.append((node.scrutinee, given))
            for branch in node.branches:
                refinement = refine_branch(
                    family,
                    registry.constructor(branch.constructor),
                    scrutinee,
                    branch.static_arguments,
                    given,
                )
                if refinement.reachability is Reachability.IMPOSSIBLE:
                    impossible.add(id(branch))
                    continue
                stack.append(
                    (branch.body, (*given, *given_equations(refinement.givens)))
                )
            if node.otherwise is not None:
                stack.append((node.otherwise, given))
            continue
        stack.extend(
            (child, given)
            for child in _children(node)
            if isinstance(child, QiecModel | tuple)
        )
    return _BranchScopes(
        equations=tuple(equations.items()), impossible=frozenset(impossible)
    )


def _reachable_branches(body: Computation, impossible: frozenset[int]) -> Computation:
    """A body without the case branches no run can select.

    Parameters
    ----------
    body : Computation
        The body.
    impossible : frozenset[int]
        The identities of the branches to drop.

    Returns
    -------
    Computation
        The body with each such branch removed from its case.
    """

    def rule(original: object, node: object) -> object:
        """Drop the impossible branches of a case.

        Parameters
        ----------
        original : object
            The node before its children were rewritten.
        node : object
            The node after its children were rewritten.

        Returns
        -------
        object
            The case without its impossible branches, or the incoming node.
        """
        if not isinstance(node, Case) or not isinstance(original, Case):
            return node
        kept = tuple(
            branch
            for branch, source in zip(node.branches, original.branches, strict=True)
            if id(source) not in impossible
        )
        return node if len(kept) == len(node.branches) else node.with_(branches=kept)

    return rewrite(body, rule)


def _captures(
    functions: tuple[Lambda, ...], names: frozenset[str]
) -> tuple[Local, ...]:
    """The locals a group of functions reads and does not bind, by name.

    Parameters
    ----------
    functions : tuple[Lambda, ...]
        The functions.
    names : frozenset[str]
        Names the group binds itself, which are not captured.

    Returns
    -------
    tuple[Local, ...]
        The captured locals, sorted by name.
    """
    return tuple(
        sorted(
            {
                local
                for function in functions
                for local in free_locals(function)
                if local.name not in names
            },
            key=lambda local: local.name,
        )
    )


class _ClosureConverter:
    """Lift every function value and write every application as a case.

    A lifted function is stated in the static variables it mentions and
    does not bind: the binders of the computation it is written in and
    the skolems of the case branches it is written under. Each becomes a
    binder of the lifted computation and an existential binder of the
    closure constructor, whose static arguments at the closure are the
    variables themselves, so a closure family stays one family per closed
    function type. The function is first read under the most general
    unifier of its branches' givens, since its body was checked under
    them, and a field of the closure then converts to the captured
    local's type under the same givens where the closure is built.

    Parameters
    ----------
    module : str
        The module's name, which generated identities derive from.
    names : set[str]
        Computation names in use, extended in place.
    sources : list[tuple[str, str]]
        The generated-name table, extended in place.
    registry : KernelRegistry
        The module's declarations, which give each case branch's givens, and
        whose families a closure family's name may not repeat.
    """

    def __init__(
        self,
        module: str,
        names: set[str],
        sources: list[tuple[str, str]],
        registry: KernelRegistry,
    ) -> None:
        self.module = module
        self.names = names
        self.sources = sources
        self.registry = registry
        self.families: dict[FunctionType, _ClosureFamily] = {}
        self.taken = {family.name for family in registry.families.values()}
        self.lifted: list[NamedComputation] = []
        self.serial = 0

    def family(self, function_type: FunctionType) -> _ClosureFamily:
        """The closure family of a function type, made on first use.

        Parameters
        ----------
        function_type : FunctionType
            The function type.

        Returns
        -------
        _ClosureFamily
            Its family.
        """
        existing = self.families.get(function_type)
        if existing is not None:
            return existing
        name = _fresh_name("__Closure", self.taken)
        created = _ClosureFamily(
            family=FamilyDecl(
                id=FamilyId.derive(self.module, "closure", name, function_type),
                name=name,
                parameters=(),
                indices=(),
                constructors=(),
            ),
            function_type=function_type,
        )
        self.families[function_type] = created
        return created

    def _constructor_id(
        self, owner: NamedComputation, function: Lambda
    ) -> ConstructorId:
        """The identity of a function's closure constructor.

        Parameters
        ----------
        owner : NamedComputation
            The computation the function is written in.
        function : Lambda
            The function.

        Returns
        -------
        ConstructorId
            An identity derived from the module, the owner, and the
            function's code.
        """
        return ConstructorId.derive(self.module, "closure", owner.id, function.code)

    def lift(
        self,
        owner: NamedComputation,
        function: Lambda,
        captures: tuple[Local, ...],
        telescope: Telescope,
    ) -> tuple[ConstructorDecl, ComputationId]:
        """Lift one function to a computation and a closure constructor.

        Parameters
        ----------
        owner : NamedComputation
            The computation the function is written in.
        function : Lambda
            The function, whose body is already converted and stated in
            the binders of ``telescope``.
        captures : tuple[Local, ...]
            The locals it captures, in field order, at their types in
            those binders.
        telescope : Telescope
            The binders of the static variables it mentions and does not
            bind.

        Returns
        -------
        tuple[ConstructorDecl, ComputationId]
            The constructor whose existential binders are ``telescope``
            and whose fields are the captures, and the computation an
            application of it calls.
        """
        function_type = cast(FunctionType, function.result_type)
        identity = ComputationId.derive("lifted", owner.id, function.code)
        name = _fresh_name(f"__fn_{function.name.lstrip('_')}", self.names)
        self.sources.append((name, function.name))
        self.lifted.append(
            NamedComputation(
                id=identity,
                name=name,
                telescope=telescope,
                parameters=(*captures, function.parameter),
                body=function.body,
                type=ComputationType(
                    result=function_type.result, effects=function_type.effects
                ),
                origin=function.origin,
            )
        )
        family = self.family(function_type)
        constructor = ConstructorDecl(
            id=self._constructor_id(owner, function),
            family=family.family.id,
            name=f"{family.family.name}_{name.lstrip('_')}",
            telescope=telescope,
            fields=tuple(
                FieldDef(name=local.name, type=local.type) for local in captures
            ),
            result_indices=(),
        )
        self.families[function_type] = family.with_(
            family=family.family.with_(
                constructors=(*family.family.constructors, constructor.id)
            ),
            constructors=(*family.constructors, (constructor, identity, name)),
        )
        return constructor, identity

    def convert(self, owner: NamedComputation) -> NamedComputation:
        """Lift the functions a computation builds.

        Parameters
        ----------
        owner : NamedComputation
            The computation.

        Returns
        -------
        NamedComputation
            The computation with each function value a closure constructor,
            each local recursive group gone, and each case branch that no
            run can select dropped.
        """
        body = owner.body
        scopes = _branch_scopes(body, self.registry)
        if scopes.impossible:
            body = _reachable_branches(body, scopes.impossible)
            scopes = _branch_scopes(body, self.registry)
        equations = dict(scopes.equations)

        grouped = {
            id(binding.function)
            for node in nodes(body)
            if isinstance(node, LetRec)
            for binding in node.bindings
        }
        # A kernel's function slot keeps its lambda; only its body converts.
        grouped |= {id(body) for body in kernel_bodies(body)}

        def rule(original: object, node: object) -> object:
            """Lift a function value or a group of recursive functions.

            Parameters
            ----------
            original : object
                The node before its children were rewritten.
            node : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The closure, the converted group, or the incoming node.
            """
            if isinstance(node, Lambda) and id(original) not in grouped:
                return self._function(owner, node, equations[id(original)])
            if isinstance(node, LetRec):
                return self._group(owner, node, equations[id(original)])
            return node

        return owner.with_(body=rewrite(body, rule))

    def _refined(
        self,
        owner: NamedComputation,
        functions: tuple[Lambda, ...],
        equations: tuple[IndexEquation, ...],
    ) -> tuple[_LiftScope, tuple[Lambda, ...]]:
        """State functions in their own binders, under their branches' givens.

        Parameters
        ----------
        owner : NamedComputation
            The computation the functions are written in.
        functions : tuple[Lambda, ...]
            The functions, whose bodies are already converted.
        equations : tuple[IndexEquation, ...]
            The equations of the case branches they are written under.

        Returns
        -------
        tuple[_LiftScope, tuple[Lambda, ...]]
            The static variables the functions abstract, and the functions
            with the most general unifier of the equations applied and
            each such variable renamed to its binder.

        Raises
        ------
        EliminationError
            If a function's type mentions a static variable, which no
            closure family is keyed by.
        """
        for function in functions:
            _closed_function_type(
                cast(FunctionType, function.result_type),
                f"builds the function {function.name!r}",
                owner.name,
                function.origin,
                self.registry.instance_names,
            )
        unifier = solve_equations(equations)
        if unifier is None:
            raise TypeError("a function is written under contradictory branches")
        refined = tuple(substitute_lambda(function, unifier) for function in functions)
        scope = _lift_scope(owner, refined)
        return scope, tuple(
            substitute_lambda(function, scope.renaming) for function in refined
        )

    def _function(
        self,
        owner: NamedComputation,
        function: Lambda,
        equations: tuple[IndexEquation, ...],
    ) -> ConstructorValue:
        """Lift a function value and build its closure in its place.

        Parameters
        ----------
        owner : NamedComputation
            The computation the function is written in.
        function : Lambda
            The function, whose body is already converted.
        equations : tuple[IndexEquation, ...]
            The equations of the case branches it is written under.

        Returns
        -------
        ConstructorValue
            The closure over the static variables and locals it captures.
        """
        scope, (lifted,) = self._refined(owner, (function,), equations)
        constructor, _ = self.lift(
            owner, lifted, _captures((lifted,), frozenset()), scope.telescope
        )
        return ConstructorValue(
            constructor=constructor.id,
            static_arguments=scope.arguments,
            fields=tuple(
                Var(local=local) for local in _captures((function,), frozenset())
            ),
            result_type=function.result_type,
        )

    def _group(
        self,
        owner: NamedComputation,
        group: LetRec,
        equations: tuple[IndexEquation, ...],
    ) -> Computation:
        """Lift a group of local recursive definitions.

        The functions share one capture list, every local their bodies
        read except the group's own names, and one telescope of static
        variables. Each name of the group is then the closure of its
        function over them: inside the lifted bodies at the lifted
        computations' own binders, and in the group's body at the
        variables themselves.

        Parameters
        ----------
        owner : NamedComputation
            The computation the group is written in.
        group : LetRec
            The group, whose function bodies are already converted.
        equations : tuple[IndexEquation, ...]
            The equations of the case branches it is written under.

        Returns
        -------
        Computation
            The body the group scopes, with each name replaced by its
            closure.
        """
        names = frozenset(binding.binder.name for binding in group.bindings)
        sources = tuple(binding.function for binding in group.bindings)
        scope, lifted = self._refined(owner, sources, equations)
        inner = _captures(lifted, names)
        outer = _captures(sources, names)
        own = tuple(_binder_variable(binder) for binder in scope.telescope)
        inside: dict[Local, Value] = {}
        outside: dict[Local, Value] = {}
        for binding in group.bindings:
            constructor = self._constructor_id(owner, binding.function)
            inside[binding.binder] = ConstructorValue(
                constructor=constructor,
                static_arguments=own,
                fields=tuple(Var(local=local) for local in inner),
                result_type=binding.function.result_type,
            )
            outside[binding.binder] = ConstructorValue(
                constructor=constructor,
                static_arguments=scope.arguments,
                fields=tuple(Var(local=local) for local in outer),
                result_type=binding.function.result_type,
            )
        for function in lifted:
            self.lift(
                owner,
                function.with_(body=substitute_locals(function.body, inside)),
                inner,
                scope.telescope,
            )
        return substitute_locals(group.body, outside)

    def dispatch(self, computation: NamedComputation) -> NamedComputation:
        """Write each application of a computation as a case on its function.

        Parameters
        ----------
        computation : NamedComputation
            A computation whose functions are lifted.

        Returns
        -------
        NamedComputation
            The computation with each application a ``case`` whose branch
            for a constructor calls that constructor's computation.
        """
        serial = 0

        def rule(original: object, node: object) -> object:
            """Replace an application with dispatch on its closure.

            Parameters
            ----------
            original : object
                The node before its children were rewritten.
            node : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The dispatch computation or the incoming node.
            """
            nonlocal serial
            if not isinstance(node, Apply):
                return node
            serial += 1
            return self._dispatch(node, computation, serial)

        return computation.with_(body=rewrite(computation.body, rule))

    def _dispatch(
        self, apply: Apply, owner: NamedComputation, serial: int
    ) -> Computation:
        """The ``case`` applying one function value.

        Each branch binds its constructor's existential binders as the
        branch's skolems and calls the lifted computation at them.

        Parameters
        ----------
        apply : Apply
            The application.
        owner : NamedComputation
            The computation it is in, which derives the branch scopes.
        serial : int
            The application's position in the computation.

        Returns
        -------
        Computation
            The case, binding the argument first when it is not atomic.

        Raises
        ------
        EliminationError
            If the applied function's type mentions a static variable,
            which no closure family is keyed by.
        """
        function_type = cast(FunctionType, annotated_type(apply.function))
        _closed_function_type(
            function_type,
            "applies a function",
            owner.name,
            apply.origin,
            self.registry.instance_names,
        )
        family = self.family(function_type)
        argument = apply.argument
        prefix: list[tuple[Local, Value]] = []
        if not isinstance(argument, Var | LiteralValue):
            shared = Local(name=f"__argument_{serial}", type=function_type.parameter)
            prefix.append((shared, argument))
            argument = Var(local=shared)
        branches = []
        for constructor, callee, name in family.constructors:
            scope = StaticScopeId.derive("apply", owner.id, serial, constructor.id)
            skolems = constructor_skolems(constructor, scope)
            at_skolems = instantiate_telescope(constructor.telescope, skolems)
            fields = tuple(
                Local(
                    name=f"__capture_{serial}_{position}",
                    type=substitute_type(field.type, at_skolems),
                )
                for position, field in enumerate(constructor.fields)
            )
            branches.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=skolems,
                    fields=fields,
                    body=Call(
                        callee=callee,
                        name=name,
                        static_arguments=skolems,
                        arguments=(*(Var(local=local) for local in fields), argument),
                        result_type=function_type.result,
                        effects=function_type.effects,
                        origin=apply.origin,
                    ),
                    scope=scope,
                )
            )
        body: Computation = Case(
            scrutinee=apply.function,
            motive=CaseMotive(indices=(), result_type=function_type.result),
            branches=tuple(branches),
        )
        for local, value in reversed(prefix):
            body = Bind(binder=local, first=Return(value=value), then=body)
        return body


def _closed_function_type(
    function_type: FunctionType,
    what: str,
    computation: str,
    origin: SourceOrigin,
    names: Mapping[EffectInstanceId, str],
) -> None:
    """Refuse a function type that mentions a static variable.

    Parameters
    ----------
    function_type : FunctionType
        The type of a function built or applied.
    what : str
        What the computation does with the function, for the refusal.
    computation : str
        The computation, for the refusal.
    origin : SourceOrigin
        Where the function or the application is written.
    names : Mapping[EffectInstanceId, str]
        The source name of each lexical instance, for the refusal.

    Raises
    ------
    EliminationError
        If the type mentions a type, index, or effect variable. After
        specialization only a variable that a case branch binds, or that
        a case motive binds, can remain in it.
    """
    if _static_variables(function_type):
        raise EliminationError(
            f"{what} of type {render_named_static(function_type, names)}, which mentions a "
            "static variable bound by a pattern; a closure family exists only "
            "for a closed function type",
            computation,
            origin,
        )


def substitute_locals(
    term: Computation, replacements: Mapping[Local, Value]
) -> Computation:
    """Replace reads of locals by values.

    Parameters
    ----------
    term : Computation
        The computation.
    replacements : Mapping[Local, Value]
        The value each local is replaced by.

    Returns
    -------
    Computation
        The computation with every read of a replaced local rewritten.
    """
    if not replacements:
        return term

    def rule(original: object, node: object) -> object:
        """Replace a read of a local that has a replacement.

        Parameters
        ----------
        original : object
            The node before its children were rewritten.
        node : object
            The node after its children were rewritten.

        Returns
        -------
        object
            The replacement value or the incoming node.
        """
        if isinstance(node, Var) and node.local in replacements:
            return replacements[node.local]
        return node

    return rewrite(term, rule)


def instantiate_locals(
    term: Computation, replacements: Mapping[Local, Value], prefix: str
) -> Computation:
    """Place a computation in a scope that names other locals.

    Parameters
    ----------
    term : Computation
        The computation, which binds none of the replaced locals again.
    replacements : Mapping[Local, Value]
        The value of each local the computation reads without binding.
    prefix : str
        What starts the new name of each local the computation binds. No
        local of the scope may start with it.

    Returns
    -------
    Computation
        The computation with every read of a replaced local rewritten and
        every local it binds renamed, so none it binds is bound in the scope.
    """

    def rule(original: object, node: object) -> object:
        """Replace a read of a free local, or rename a bound one.

        Parameters
        ----------
        original : object
            The node before its children were rewritten.
        node : object
            The node after its children were rewritten.

        Returns
        -------
        object
            The replacement value, the renamed local, or the incoming node.
        """
        if isinstance(original, Var) and original.local in replacements:
            return replacements[original.local]
        if isinstance(node, Local) and original not in replacements:
            return node.with_(name=f"{prefix}{node.name}")
        return node

    return rewrite(term, rule)


# ---------------------------------------------------------------------------
# row operations on closed rows, by their evidence
# ---------------------------------------------------------------------------


class _RowDesugarer:
    """Write restriction, concatenation, embedding, and splits by evidence.

    On closed rows these four operations are determined by the evidence of
    the predicate each needs, so each is written with the primitive ones:
    records built from projections, and variant cases whose branches
    inject. What remains for erasure is records, projections, injections,
    and cases.

    Parameters
    ----------
    computation : NamedComputation
        The computation being rewritten, which names its generated locals.
    """

    def __init__(self, computation: NamedComputation) -> None:
        self.computation = computation
        self.serial = 0

    def fresh(self, stem: str, type_: TypeExpr) -> Local:
        """A generated local, unique in the computation.

        Parameters
        ----------
        stem : str
            What it holds.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Local
            The local.
        """
        self.serial += 1
        return Local(name=f"__{stem}_{self.serial}", type=type_)

    def run(self) -> NamedComputation:
        """Rewrite the computation's body.

        Returns
        -------
        NamedComputation
            The computation over the primitive row operations.

        Raises
        ------
        EliminationError
            If a variant is widened inside the body of a comprehension or
            a pure let, where no computation can run the case widening
            needs.
        """
        body = rewrite(self.computation.body, self._rule)
        return self.computation.with_(body=body)

    def _rule(self, original: object, node: object) -> object:
        """Rewrite one node.

        Parameters
        ----------
        original : object
            The node before its children were rewritten.
        node : object
            The node over its rewritten children.

        Returns
        -------
        object
            The rewritten node.

        Raises
        ------
        ValueError
            If a restriction's or a completion's source row does not contain
            the fields it is read at.
        EliminationError
            If a completion's source has a defaulted field at another type.
        """
        if isinstance(node, RecordRestriction):
            source = cast(RecordType, annotated_type(node.record))
            target = cast(RecordType, node.result_type)
            containment_evidence(target.row, source.row)
            return self._rebuilt_record(
                ((node.record, source),),
                tuple((field.label, 0) for field in target.row.fields),
                target,
            )
        if isinstance(node, RecordDefaults):
            source = cast(RecordType, annotated_type(node.record))
            defaults = cast(RecordType, annotated_type(node.defaults))
            result = cast(RecordType, node.result_type)
            # the source row is closed once its template is specialized, so
            # whether each defaulted field is present is known here
            required = TypeRow(
                fields=tuple(
                    field
                    for field in result.row.fields
                    if field.label not in defaults.row.labels
                )
            )
            containment_evidence(required, source.row)
            if not entails_optional(defaults.row, source.row):
                raise EliminationError(
                    f"{render_type_row(source.row)} has a defaulted field of "
                    f"{render_type_row(defaults.row)} at another type",
                    self.computation.name,
                    self.computation.origin,
                )
            return self._rebuilt_record(
                ((node.record, source), (node.defaults, defaults)),
                tuple(
                    (field.label, 0 if field.label in source.row.labels else 1)
                    for field in result.row.fields
                ),
                result,
            )
        if isinstance(node, RecordConcat):
            left = cast(RecordType, annotated_type(node.left))
            right = cast(RecordType, annotated_type(node.right))
            result = cast(RecordType, node.result_type)
            evidence = combination_evidence(left.row, right.row, result.row)
            sides = dict.fromkeys(evidence.left, 0) | dict.fromkeys(evidence.right, 1)
            return self._rebuilt_record(
                ((node.left, left), (node.right, right)),
                tuple(
                    (field.label, sides[position])
                    for position, field in enumerate(result.row.fields)
                ),
                result,
            )
        if isinstance(node, VariantSplit):
            return self._split(node)
        if isinstance(node, _COMPUTATIONS):
            return self._widen(node)
        return node

    def _rebuilt_record(
        self,
        sources: tuple[tuple[Value, RecordType], ...],
        fields: tuple[tuple[str, int], ...],
        result: RecordType,
    ) -> Value:
        """A record of fields read from source records, each source read once.

        Parameters
        ----------
        sources : tuple[tuple[Value, RecordType], ...]
            The source records and their types.
        fields : tuple[tuple[str, int], ...]
            Each label of the result and the source it is read from.
        result : RecordType
            The result type.

        Returns
        -------
        Value
            The record, under a let binding each source that is not a
            variable.
        """
        bindings: list[LetBinding] = []
        shared: list[Value] = []
        for value, type_ in sources:
            if isinstance(value, Var):
                shared.append(value)
                continue
            local = self.fresh("record", type_)
            bindings.append(LetBinding(binder=local, value=value))
            shared.append(Var(local=local))
        record = RecordValue(
            fields=tuple(
                RecordFieldValue(
                    label=label,
                    value=FieldProjection(
                        record=shared[side],
                        label=label,
                        result_type=cast(TypeExpr, result.row.lookup(label)),
                    ),
                )
                for label, side in fields
            ),
            result_type=result,
        )
        if not bindings:
            return record
        return LetValue(bindings=tuple(bindings), body=record, result_type=result)

    def _split(self, split: VariantSplit) -> Computation:
        """A variant split as a case whose branches inject into a part.

        Parameters
        ----------
        split : VariantSplit
            The split, over closed rows.

        Returns
        -------
        Computation
            One branch per alternative, binding the part's variant and
            running that part's branch.
        """
        row = cast(VariantType, annotated_type(split.scrutinee)).row
        left = cast(VariantType, split.left.binder.type)
        right = cast(VariantType, split.right.binder.type)
        combination_evidence(left.row, right.row, row)
        branches = []
        for field in row.fields:
            side = split.left if field.label in left.row.labels else split.right
            payload = self.fresh(field.label, field.type)
            branches.append(
                VariantBranch(
                    label=field.label,
                    binder=payload,
                    body=Bind(
                        binder=side.binder,
                        first=Return(
                            value=VariantInjection(
                                label=field.label,
                                payload=Var(local=payload),
                                result_type=side.binder.type,
                            )
                        ),
                        # Each alternative runs its own copy of the part's
                        # branch, so the cases a later pass writes into it
                        # open scopes of their own.
                        then=copy.deepcopy(side.body),
                    ),
                )
            )
        return VariantCase(
            scrutinee=split.scrutinee,
            branches=tuple(branches),
            result_type=split.result_type,
        )

    def _widen(self, node: object) -> object:
        """Run each widening of a variant a computation's values hold first.

        Parameters
        ----------
        node : object
            A computation.

        Returns
        -------
        object
            The computation, after one bind per widening whose case
            injects the variant's alternative into the wider type.

        Raises
        ------
        EliminationError
            If a widening reads a local bound inside the value.
        """
        embeds: list[VariantEmbed] = []
        for value in _children(node):
            self._collect(value, embeds)
        if not embeds:
            return node
        prefix: list[tuple[Local, Computation]] = []

        def rule(_original: object, inner: object) -> object:
            """Bind an embedding after any embeddings in its input.

            Parameters
            ----------
            _original : object
                The node before descent.
            inner : object
                The node over its rewritten children.

            Returns
            -------
            object
                The fresh local for an embedding, or the given node.
            """
            if not isinstance(inner, VariantEmbed):
                return inner
            embed = inner
            source = cast(VariantType, annotated_type(embed.variant))
            target = cast(VariantType, embed.result_type)
            containment_evidence(source.row, target.row)
            local = self.fresh("widened", target)
            branches = []
            for field in source.row.fields:
                payload = self.fresh(field.label, field.type)
                branches.append(
                    VariantBranch(
                        label=field.label,
                        binder=payload,
                        body=Return(
                            value=VariantInjection(
                                label=field.label,
                                payload=Var(local=payload),
                                result_type=target,
                            )
                        ),
                    )
                )
            prefix.append(
                (
                    local,
                    VariantCase(
                        scrutinee=embed.variant,
                        branches=tuple(branches),
                        result_type=target,
                    ),
                )
            )
            return Var(local=local)

        # A nested computation owns its own widenings. Rewrite this
        # computation's fields, since the root is itself opaque.
        children = _children(node)
        values = rewrite(children, rule, opaque=_COMPUTATIONS)
        result = cast(
            Computation,
            _rebuild(
                node, {id(old): new for old, new in zip(children, values, strict=True)}
            ),
        )
        for local, first in reversed(prefix):
            result = Bind(binder=local, first=first, then=result)
        return result

    def _collect(self, value: object, embeds: list[VariantEmbed]) -> None:
        """Collect the widenings in a computation's own values.

        Parameters
        ----------
        value : object
            A field of the computation.
        embeds : list[VariantEmbed]
            The widenings found, extended in place in evaluation order.

        Raises
        ------
        EliminationError
            If a widening is under a binder of the value.
        """
        stack: list[tuple[object, bool]] = [(value, False)]
        while stack:
            item, bound = stack.pop()
            if isinstance(item, _COMPUTATIONS):
                continue
            if isinstance(item, VariantEmbed):
                if bound:
                    raise EliminationError(
                        "a variant is widened inside the body of a comprehension or "
                        "a pure let; bind the widened variant first",
                        self.computation.name,
                        self.computation.origin,
                    )
                embeds.append(item)
            under = bound or isinstance(item, Comprehension | LetValue)
            stack.extend(
                (child, under)
                for child in reversed(_children(item))
                if isinstance(child, QiecModel | tuple)
            )


# ---------------------------------------------------------------------------
# 4. erasure of records, variants, and function types
# ---------------------------------------------------------------------------


def _tuple_type(components: tuple[TypeExpr, ...]) -> TypeExpr:
    """The first-order type of a record's fields.

    Parameters
    ----------
    components : tuple[TypeExpr, ...]
        The field types, in canonical label order.

    Returns
    -------
    TypeExpr
        ``Unit`` for no field, the field's type for one, else their product.
    """
    if not components:
        return UNIT
    if len(components) == 1:
        return components[0]
    return product_type(*components)


class _VariantFamily(QiecModel):
    """The generated family of the variants over one set of labels.

    Parameters
    ----------
    family : FamilyDecl
        The family, with one type parameter per label.
    constructors : tuple[ConstructorDecl, ...]
        One constructor per label, in canonical label order, each carrying
        one payload of its label's parameter type.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Eraser:
    """Erase records to tuples, variants and functions to families.

    Parameters
    ----------
    module : str
        The module's name, which generated identities derive from.
    closures : Mapping[FunctionType, _ClosureFamily]
        The closure family of each function type.
    """

    def __init__(
        self, module: str, closures: Mapping[FunctionType, _ClosureFamily]
    ) -> None:
        self.module = module
        self.closures = closures
        self.variants: dict[tuple[str, ...], _VariantFamily] = {}
        self.names: set[str] = set()

    def variant_family(self, labels: tuple[str, ...]) -> _VariantFamily:
        """The generated family of a closed variant row's labels.

        Parameters
        ----------
        labels : tuple[str, ...]
            The labels, in canonical order.

        Returns
        -------
        _VariantFamily
            Its family, made on first use.
        """
        existing = self.variants.get(labels)
        if existing is not None:
            return existing
        base = "__Variant__" + ("__".join(labels) if labels else "empty")
        name = base
        if name in self.names:
            name = f"{base}__{str(FamilyId.derive('variant', labels))[-8:]}"
        self.names.add(name)
        identity = FamilyId.derive(self.module, "variant", labels)
        constructors = tuple(
            ConstructorDecl(
                id=ConstructorId.derive(self.module, "variant", labels, label),
                family=identity,
                name=f"{name}_{label}",
                telescope=(),
                fields=(
                    FieldDef(
                        name="payload",
                        type=TypeVariable(name=f"P{position}", kind=TYPE),
                    ),
                ),
                result_indices=(),
            )
            for position, label in enumerate(labels)
        )
        created = _VariantFamily(
            family=FamilyDecl(
                id=identity,
                name=name,
                parameters=tuple(
                    TypeBinder(name=f"P{position}", kind=TYPE)
                    for position in range(len(labels))
                ),
                indices=(),
                constructors=tuple(constructor.id for constructor in constructors),
            ),
            constructors=constructors,
        )
        self.variants[labels] = created
        return created

    def type(self, type_: TypeExpr) -> TypeExpr:
        """The first-order type of a type with closed rows.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        TypeExpr
            A record's tuple of field types, a variant's family at its
            payload types, a function type's closure family; any other
            type rebuilt over the erasure of its parts.

        Raises
        ------
        EliminationError
            If a row is still open, or a function type has no closure
            family.
        """
        if isinstance(type_, RecordType | VariantType):
            if not type_.row.closed:
                raise EliminationError(
                    f"type {render_static(type_)} keeps an open row after "
                    "specialization",
                    "<module>",
                )
            fields = tuple(self.type(field.type) for field in type_.row.fields)
            if isinstance(type_, RecordType):
                return _tuple_type(fields)
            family = self.variant_family(type_.row.labels)
            return TypeApplication(
                constructor=family.family.type_constructor, arguments=fields
            )
        if isinstance(type_, FunctionType):
            closures = self.closures.get(type_)
            if closures is None:
                # Only the function type of a kernel's body has no closure
                # family; any other is refused by the check for leftovers.
                return type_.with_(
                    parameter=self.type(type_.parameter),
                    result=self.type(type_.result),
                )
            return TypeApplication(constructor=closures.family.type_constructor)
        if isinstance(type_, TypeApplication):
            # An abstract extent in a shape may itself contain a row type.
            arguments = self.term(type_.arguments)
            if arguments == type_.arguments:
                return type_
            return type_.with_(arguments=arguments)
        return type_

    def law(self, family: DeclaredFamily) -> DeclaredFamily:
        """Erase a declaration and its contract with the member bodies.

        Parameters
        ----------
        family
            The declaration before record erasure.

        Returns
        -------
        DeclaredFamily
            A structured parameter retains the type of the erased value,
            even when one field collapses to a scalar.
        """
        if not any(p.structured_type is not None for p in family.contract.parameters):
            return family
        types = self.term(family.parameter_types)
        parameters = tuple(
            FamilyParameter(
                name=p.name, constraint=p.constraint, rank=p.rank, structured_type=t
            )
            if p.structured_type is not None
            else p
            for p, t in zip(family.contract.parameters, types, strict=True)
        )
        return family.with_(
            parameter_types=types, contract=family.contract.with_(parameters=parameters)
        )

    def term[T](self, term: T) -> T:
        """Erase every type and row operation in a term or declaration.

        Parameters
        ----------
        term : T
            A computation, value, or declaration over closed rows.

        Returns
        -------
        T
            The term with records as tuples, variants and functions as
            families, projections as tuple projections, injections as
            constructors, and variant cases as cases.
        """
        return rewrite(term, self._rule, opaque=_TYPES)

    def _rule(self, original: object, node: object) -> object:
        """Erase one node whose parts are already erased.

        Parameters
        ----------
        original : object
            The node before its parts were erased, whose types give the
            offsets of a row operation.
        node : object
            The node over its erased parts.

        Returns
        -------
        object
            Its erasure.
        """
        if isinstance(node, _TYPES):
            return self.type(cast(TypeExpr, node))
        if isinstance(node, Lambda) and isinstance(original, Lambda):
            # A kernel's body: its type is a function type over erased
            # types, not a closure family.
            source = cast(FunctionType, original.result_type)
            return node.with_(
                result_type=source.with_(
                    parameter=self.type(source.parameter),
                    result=self.type(source.result),
                )
            )
        if isinstance(node, RecordValue):
            values = tuple(field.value for field in node.fields)
            if not values:
                return LiteralValue(value=None, type=UNIT)
            if len(values) == 1:
                return values[0]
            return TupleValue(items=values, result_type=node.result_type)
        if isinstance(node, FieldProjection):
            source = cast(
                RecordType, annotated_type(cast(FieldProjection, original).record)
            )
            if len(source.row.fields) == 1:
                return node.record
            return Projection(
                value=node.record,
                position=source.row.position(node.label),
                result_type=node.result_type,
            )
        if isinstance(node, VariantInjection):
            target = cast(VariantType, cast(VariantInjection, original).result_type)
            family = self.variant_family(target.row.labels)
            constructor = family.constructors[target.row.position(node.label)]
            erased = cast(TypeApplication, node.result_type)
            return ConstructorValue(
                constructor=constructor.id,
                static_arguments=erased.arguments,
                fields=(node.payload,),
                result_type=erased,
            )
        if isinstance(node, VariantCase):
            source = cast(
                VariantType, annotated_type(cast(VariantCase, original).scrutinee)
            )
            family = self.variant_family(source.row.labels)
            by_label = {branch.label: branch for branch in node.branches}
            return Case(
                scrutinee=node.scrutinee,
                motive=CaseMotive(indices=(), result_type=node.result_type),
                branches=tuple(
                    CaseBranch(
                        constructor=constructor.id,
                        static_arguments=(),
                        fields=(by_label[label].binder,),
                        body=by_label[label].body,
                        scope=StaticScopeId.derive(
                            "variant-case", constructor.id, by_label[label].binder
                        ),
                    )
                    for label, constructor in zip(
                        source.row.labels, family.constructors, strict=True
                    )
                ),
            )
        return node


# ---------------------------------------------------------------------------
# 5. specialization of statically known functions
# ---------------------------------------------------------------------------


class _FunctionSpecializer:
    """Specialize calls whose function arguments are known constructors.

    A function value is known when it is a closure constructor written in
    place, or a local a pure bind gives one. A ``case`` on a known
    constructor reduces to its branch, and a call of a source computation
    (one the module declares, or a lifted function) whose argument at a
    closure-typed parameter is known is redirected to a copy of the
    callee specialized to that constructor, its captured values passed in
    place of the closure. An argument passed to a generic parameter keeps
    its closure representation at that instantiation. Copies are keyed
    by the callee, the parameter, and the constructor, all of which a
    module has finitely many of, so the specialization terminates.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        The erased computations.
    closure_constructors : Mapping[ConstructorId, ConstructorDecl]
        The constructors of every closure family.
    names : set[str]
        Computation names in use, extended in place.
    sources : list[tuple[str, str]]
        The generated-name table, extended in place.
    """

    def __init__(
        self,
        computations: tuple[NamedComputation, ...],
        closure_constructors: Mapping[ConstructorId, ConstructorDecl],
        names: set[str],
        sources: list[tuple[str, str]],
    ) -> None:
        self.by_id = {computation.id: computation for computation in computations}
        self.source_ids = frozenset(self.by_id)
        self.constructors = closure_constructors
        self.names = names
        self.sources = sources
        self.copies: dict[ComputationId, ComputationId] = {}
        self.made: dict[tuple[object, ...], NamedComputation] = {}
        self.pending: deque[NamedComputation] = deque()

    def run(self) -> tuple[NamedComputation, ...]:
        """Simplify every computation and specialize the calls it reaches.

        Returns
        -------
        tuple[NamedComputation, ...]
            The computations, then their specializations.
        """
        result = [
            computation.with_(body=self._simplify(computation.body))
            for computation in self.by_id.values()
        ]
        while self.pending:
            specialized = self.pending.popleft()
            result.append(specialized.with_(body=self._simplify(specialized.body)))
        return tuple(result)

    def _known(self, value: Value) -> bool:
        """Whether a value is a closure constructor written in place.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        bool
            True for a closure family's constructor application.
        """
        return (
            isinstance(value, ConstructorValue)
            and value.constructor in self.constructors
        )

    def _simplify(self, body: Computation) -> Computation:
        """Propagate known closures and reduce to a fixed point.

        Parameters
        ----------
        body : Computation
            The body.

        Returns
        -------
        Computation
            The body with each pure bind of a known closure inlined, each
            case on a known constructor reduced, and each call with a
            known closure argument specialized.
        """
        while True:
            simplified = rewrite(body, self._rule)
            if simplified == body:
                return simplified
            body = simplified

    def _rule(self, original: object, node: object) -> object:
        """Simplify one node whose parts are simplified.

        Parameters
        ----------
        original : object
            The node before its parts were simplified.
        node : object
            The node over its simplified parts.

        Returns
        -------
        object
            The simplified node.
        """
        if (
            isinstance(node, Bind)
            and isinstance(node.first, Return)
            and self._known(node.first.value)
        ):
            return substitute_locals(node.then, {node.binder: node.first.value})
        if isinstance(node, Case) and self._known(node.scrutinee):
            closure = cast(ConstructorValue, node.scrutinee)
            branch = next(
                item
                for item in node.branches
                if item.constructor == closure.constructor
            )
            # The branch's skolems stand for the closure's static arguments.
            revealed = StaticSubstitution(
                rigid=tuple(
                    (_skolem_identity(skolem), argument)
                    for skolem, argument in zip(
                        branch.static_arguments, closure.static_arguments, strict=True
                    )
                )
            )
            return substitute_locals(
                substitute_computation(branch.body, revealed),
                dict(
                    zip(
                        (substitute_local(field, revealed) for field in branch.fields),
                        closure.fields,
                        strict=True,
                    )
                ),
            )
        if isinstance(node, Call) and node.callee in self.source_ids:
            callee = self.by_id[node.callee]
            # A generic parameter can accept a closure at one call, but its
            # unspecialized body still expects the abstract parameter type.
            known = tuple(
                (position, cast(ConstructorValue, argument))
                for position, (parameter, argument) in enumerate(
                    zip(callee.parameters, node.arguments, strict=True)
                )
                if self._known(argument) and parameter.type == annotated_type(argument)
            )
            if known:
                return self._redirect(node, known)
        return node

    def _redirect(
        self, call: Call, known: tuple[tuple[int, ConstructorValue], ...]
    ) -> Call:
        """Redirect a call with known closure arguments to a specialization.

        Parameters
        ----------
        call : Call
            The call of a source computation.
        known : tuple[tuple[int, ConstructorValue], ...]
            Each argument position holding a known closure, and the closure.

        Returns
        -------
        Call
            The call of the specialization, passing each known closure's
            captured values in its place and its static arguments after
            the call's own.
        """
        callee = self.by_id[call.callee]
        key = (
            callee.id,
            tuple((position, closure.constructor) for position, closure in known),
        )
        specialized = self.made.get(key)
        if specialized is None:
            specialized = self._specialize(callee, known, key)
            self.made[key] = specialized
            self.pending.append(specialized)
        positions = dict(known)
        arguments: list[Value] = []
        for position, argument in enumerate(call.arguments):
            closure = positions.get(position)
            if closure is None:
                arguments.append(argument)
            else:
                arguments.extend(closure.fields)
        return call.with_(
            callee=specialized.id,
            name=specialized.name,
            static_arguments=(
                *call.static_arguments,
                *(
                    argument
                    for _, closure in known
                    for argument in closure.static_arguments
                ),
            ),
            arguments=tuple(arguments),
        )

    def _specialize(
        self,
        callee: NamedComputation,
        known: tuple[tuple[int, ConstructorValue], ...],
        key: tuple[object, ...],
    ) -> NamedComputation:
        """Copy a computation with closure parameters fixed to constructors.

        Parameters
        ----------
        callee : NamedComputation
            The computation.
        known : tuple[tuple[int, ConstructorValue], ...]
            Each fixed parameter position and a closure of its constructor.
        key : tuple[object, ...]
            What identifies the specialization.

        Returns
        -------
        NamedComputation
            The copy: each fixed parameter replaced by one parameter per
            captured value, each existential binder of its constructor
            added to the copy's binders, and the closure rebuilt from them
            in the body.
        """
        name = _fresh_name(f"{callee.name}__with", self.names)
        self.sources.append((name, callee.name))
        positions = dict(known)
        taken = {binder.name for binder in callee.telescope}
        telescope: list[TelescopeBinder] = list(callee.telescope)
        parameters: list[Local] = []
        replacements: dict[Local, Value] = {}
        for position, parameter in enumerate(callee.parameters):
            closure = positions.get(position)
            if closure is None:
                parameters.append(parameter)
                continue
            constructor = self.constructors[closure.constructor]
            binders: list[TelescopeBinder] = []
            for binder in constructor.telescope:
                fresh = f"{parameter.name}__{binder.name}"
                serial = 1
                while fresh in taken:
                    fresh = f"{parameter.name}__{binder.name}_{serial}"
                    serial += 1
                taken.add(fresh)
                binders.append(binder.with_(name=fresh))
            telescope.extend(binders)
            own = tuple(_binder_variable(binder) for binder in binders)
            at_binders = instantiate_telescope(constructor.telescope, own)
            captured = tuple(
                Local(
                    name=f"{parameter.name}__{field.name}",
                    type=substitute_type(field.type, at_binders),
                )
                for field in constructor.fields
            )
            parameters.extend(captured)
            replacements[parameter] = closure.with_(
                static_arguments=own,
                fields=tuple(Var(local=local) for local in captured),
            )
        identity = ComputationId.derive("with-functions", *key)
        self.copies[identity] = callee.id
        return callee.with_(
            id=identity,
            name=name,
            telescope=tuple(telescope),
            parameters=tuple(parameters),
            body=substitute_locals(callee.body, replacements),
        )


# ---------------------------------------------------------------------------
# the translation
# ---------------------------------------------------------------------------


_CACHE: dict[
    int, tuple[weakref.ref[QiecModule], dict[tuple[Strategy, bool], Elimination]]
] = {}
"""Each live module's translations, keyed by the module's identity.

A translation is kept by its strategy and by whether elements become ordinals.

Two equal modules are distinct objects whose callers may compare or mutate
what they are given by identity, so a translation is never shared between
them: the key is ``id(module)``, guarded by a weak reference that must
still be the module, and dropped when the module is collected.
"""


def erased_variant(
    module: str, variant: VariantType
) -> tuple[TypeApplication, tuple[ConstructorDecl, ...]]:
    """Return the type and ordered constructors for a closed first-order variant.

    Foreign handlers returning variants use the same representation as
    injections and cases in the surrounding program.

    Parameters
    ----------
    module
        The module in which the nominal family is declared.
    variant
        The structural alternatives in row order.

    Returns
    -------
    tuple[TypeApplication, tuple[ConstructorDecl, ...]]
        The applied family and its constructors in the same order.
    """
    eraser = _Eraser(module, {})
    erased = eraser.type(variant)
    assert isinstance(erased, TypeApplication)
    return erased, eraser.variant_family(variant.row.labels).constructors


def _translations(module: QiecModule) -> dict[tuple[Strategy, bool], Elimination]:
    """The cached translations of this very module object.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[tuple[Strategy, bool], Elimination]
        Its translations by strategy and `elements`, empty for a module not seen before.
    """
    key = id(module)
    entry = _CACHE.get(key)
    if entry is not None and entry[0]() is module:
        return entry[1]

    def forget(
        reference: weakref.ref[QiecModule],
        key: int = key,
        cache: dict[
            int,
            tuple[weakref.ref[QiecModule], dict[tuple[Strategy, bool], Elimination]],
        ] = _CACHE,
    ) -> None:
        """Drop the entry of a collected module, unless already replaced.

        Parameters
        ----------
        reference : weakref.ref[QiecModule]
            The dead reference.
        key : int
            The identity it was stored under.
        cache : dict
            The cache, bound when the entry is made, since module globals
            may already be gone when the interpreter shuts down.
        """
        current = cache.get(key)
        if current is not None and current[0] is reference:
            del cache[key]

    translations: dict[tuple[Strategy, bool], Elimination] = {}
    _CACHE[key] = (weakref.ref(module, forget), translations)
    return translations


def eliminate(
    module: QiecModule, *, strategy: Strategy = "specialize", elements: bool = True
) -> Elimination:
    """Translate a checked module to the first-order core.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    strategy : Strategy
        ``"specialize"`` reduces every statically known function away;
        ``"defunctionalize"`` keeps every function value a constructor and
        every application a ``case``, which is the translation a dynamic
        function always gets.
    elements : bool
        Whether the translation's elements of finite families and sums are
        to become ordinals (`quivers.qiec.erasure.erase_axes`). A generic
        computation then has one form per instance when an instance decides
        whether a type is finite; otherwise it keeps its generic form.

    Returns
    -------
    Elimination
        The first-order module, checked, with the name of the source of
        each computation the translation made and the templates it left
        out.

    Raises
    ------
    EliminationError
        If a template is reached at static arguments that are not closed,
        polymorphic recursion would need infinitely many copies, or a
        variant is widened where no computation can run the widening.
    KernelError
        If the translation does not check, which is a defect of the
        translation.
    """
    translations = _translations(module)
    cached = translations.get((strategy, elements))
    if cached is not None:
        return cached
    enumeration = _Bodies(module)
    specializer = _Specializer(module, enumeration, elements=elements)
    if is_first_order(module) and not specializer.templates:
        # A first-order module is its own translation; the cache keeps no
        # entry for it, since one would hold its own key alive.
        return Elimination(module=module, strategy=strategy)
    computations, handlers = specializer.run()
    bodies = enumeration.of(computations, handlers)
    _require_closed_operations(module, bodies)
    sources = list(specializer.sources)
    copies = dict(specializer.copies)
    templates = tuple(
        item.name
        for item in (*module.computations, *module.handlers)
        if item.id in specializer.templates
    )
    bodies = tuple(_RowDesugarer(body).run() for body in bodies)
    names = {body.name for body in bodies}
    converter = _ClosureConverter(
        module.module, names, sources, declaration_registry(module)
    )
    bodies = tuple(converter.convert(body) for body in bodies)
    bodies = tuple(converter.dispatch(body) for body in (*bodies, *converter.lifted))
    # Erasure rewrites whole declarations, since a signature states types too.
    computations, handlers = enumeration.restore(bodies, handlers)
    eraser = _Eraser(module.module, converter.families)
    computations = tuple(eraser.term(computation) for computation in computations)
    handlers = tuple(eraser.term(handler) for handler in handlers)
    closure_constructors = {
        constructor.id: eraser.term(constructor)
        for family in converter.families.values()
        for constructor, _, _ in family.constructors
    }
    if strategy == "specialize":
        function_specializer = _FunctionSpecializer(
            enumeration.of(computations, handlers), closure_constructors, names, sources
        )
        computations, handlers = enumeration.restore(
            function_specializer.run(), handlers
        )
        copies.update(function_specializer.copies)
    original = {computation.id for computation in module.computations}
    computations = _reachable(computations, original, enumeration.of((), handlers))
    # Erasing a declaration can generate a family of its own, so every
    # declaration is erased before the generated families are listed.
    declared = module.with_(
        families=tuple(eraser.term(item) for item in module.families),
        constructors=tuple(eraser.term(item) for item in module.constructors),
        effects=tuple(eraser.term(item) for item in module.effects),
        instances=tuple(eraser.term(item) for item in module.instances),
        entries=tuple(eraser.term(item) for item in module.entries),
        declared_families=tuple(eraser.law(item) for item in module.declared_families),
    )
    present = {family.id for family in declared.families}
    families, constructors = _used_families(
        (
            *computations,
            *handlers,
            *declared.families,
            *declared.constructors,
            *declared.effects,
            *declared.instances,
            *declared.entries,
            *declared.declared_families,
        ),
        (
            *(
                (family.family, tuple(item for item, _, _ in family.constructors))
                for family in converter.families.values()
            ),
            *(
                (family.family, family.constructors)
                for family in eraser.variants.values()
                # one a translated part of the module already declares
                if family.family.id not in present
            ),
        ),
        closure_constructors,
    )
    draft = declared.with_(
        families=(*declared.families, *families),
        constructors=(*declared.constructors, *constructors),
        handlers=handlers,
        computations=computations,
        abstract=module.abstract_among(computations, copies),
        # The closures' families are not erased, so a module that held
        # elements as ordinals has only its axes erased.
        erasure=None if module.erasure is None else ErasedForm(elements=False),
    )
    first_order = _weakened(draft, original)
    validate_module(first_order)
    leftover = next(
        (
            body
            for body in enumeration.of(first_order.computations, first_order.handlers)
            if _higher(body)
        ),
        None,
    )
    if leftover is not None:
        raise EliminationError(
            "keeps a row, record, variant, or function after the translation",
            leftover.name,
            leftover.origin,
        )
    result = Elimination(
        module=first_order,
        strategy=strategy,
        sources=tuple(sources),
        templates=templates,
    )
    translations[strategy, elements] = result
    return result


def first_order_module(module: QiecModule, *, elements: bool = True) -> QiecModule:
    """The first-order module every compiled or exported reader takes.

    Parameters
    ----------
    module : QiecModule
        A checked module.
    elements : bool
        Whether an element of a finite family or sum becomes its position,
        as `erase_axes` states.

    Returns
    -------
    QiecModule
        The module itself when it is already first order and names no
        tensor axis, else its specialized translation with every axis name
        erased (`erase_axes`), so compiled and exported readers see
        positional arrays in canonical order.
    """
    return erase_axes(eliminate(module, elements=elements).module, elements=elements)


def _reachable(
    computations: tuple[NamedComputation, ...],
    roots: set[ComputationId],
    clauses: tuple[NamedComputation, ...],
) -> tuple[NamedComputation, ...]:
    """The computations a module's own computations and handlers reach.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        Every computation of the translation.
    roots : set[ComputationId]
        The module's own computations that survive.
    clauses : tuple[NamedComputation, ...]
        The clauses of the translation's handlers.

    Returns
    -------
    tuple[NamedComputation, ...]
        The roots and every computation they or a clause call,
        transitively, in order.
    """
    by_id = {computation.id: computation for computation in computations}
    found: set[ComputationId] = set()
    pending = [identity for identity in by_id if identity in roots]
    pending.extend(
        node.callee
        for node in nodes(tuple(clause.body for clause in clauses))
        if isinstance(node, Call) and node.callee in by_id
    )
    while pending:
        identity = pending.pop()
        if identity in found:
            continue
        found.add(identity)
        for node in nodes(by_id[identity].body):
            if isinstance(node, Call) and node.callee in by_id:
                pending.append(node.callee)
    return tuple(computation for computation in computations if computation.id in found)


def _used_families(
    declarations: tuple[QiecModel, ...],
    generated: tuple[tuple[FamilyDecl, tuple[ConstructorDecl, ...]], ...],
    closure_constructors: Mapping[ConstructorId, ConstructorDecl],
) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
    """The generated families the translation still mentions.

    Parameters
    ----------
    declarations : tuple[QiecModel, ...]
        Everything the translation declares, erased.
    generated : tuple[tuple[FamilyDecl, tuple[ConstructorDecl, ...]], ...]
        Each generated family and its constructors.
    closure_constructors : Mapping[ConstructorId, ConstructorDecl]
        The erased closure constructors.

    Returns
    -------
    tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]
        The families mentioned, transitively through constructor fields,
        and their constructors.
    """
    by_type = {
        family.type_constructor.id: tuple(
            closure_constructors.get(item.id, item) for item in items
        )
        for family, items in generated
    }
    used: set[object] = set()
    pending: list[object] = list(declarations)
    while pending:
        root = pending.pop()
        for node in nodes(root):
            if isinstance(node, TypeApplication) and node.constructor.id in by_type:
                if node.constructor.id not in used:
                    used.add(node.constructor.id)
                    pending.extend(by_type[node.constructor.id])
    families: list[FamilyDecl] = []
    constructors: list[ConstructorDecl] = []
    for family, _ in generated:
        if family.type_constructor.id not in used:
            continue
        families.append(family)
        constructors.extend(by_type[family.type_constructor.id])
    return tuple(families), tuple(constructors)


def _weakened(module: QiecModule, original: set[ComputationId]) -> QiecModule:
    """Declare the smaller rows of generated computations' bodies.

    A lifted function keeps its function type's row, which may name an
    instance its body never performs; such a computation becomes a
    weakened one recording its body's own row.

    Parameters
    ----------
    module : QiecModule
        The draft module.
    original : set[ComputationId]
        The source module's computations, which keep their declarations.

    Returns
    -------
    QiecModule
        The module with each generated computation's body row recorded
        where it is smaller than its declared closed row.
    """
    registry = declaration_registry(module)
    computations: list[NamedComputation] = []
    for computation in module.computations:
        if computation.id in original or computation.type.effects.tail is not None:
            computations.append(computation)
            continue
        context = CheckContext()
        for parameter in computation.parameters:
            context = context.extend(parameter)
        actual = infer_computation(computation.body, registry, context).effects
        if actual == computation.type.effects:
            computations.append(computation)
            continue
        computations.append(
            _WeakenedComputation(
                id=computation.id,
                name=computation.name,
                telescope=computation.telescope,
                parameters=computation.parameters,
                body=computation.body,
                type=computation.type,
                origin=computation.origin,
                body_effects=actual,
            )
        )
    return module.with_(computations=tuple(computations))


__all__ = [
    "Elimination",
    "EliminationError",
    "Strategy",
    "eliminate",
    "first_order_module",
    "free_locals",
    "is_first_order",
    "nodes",
    "rewrite",
    "substitute_locals",
]
