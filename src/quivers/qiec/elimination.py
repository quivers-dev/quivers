"""The first-order boundary: rows and functions eliminated before export.

Every backend is first order. A checked module may carry row-polymorphic
computations, records and variants, function values, and local recursive
definitions; the reference machine runs it as written. Before a module is
compiled or exported it passes through :func:`eliminate`, which removes all
of these by a total translation into the core every backend reads:

1. *Specialization of templates.* A computation with a row binder, or a
   polymorphic computation that builds or takes function values, is a
   template. Each call of a template at closed static arguments and closed
   effect rows is redirected to a copy of it specialized there, so after
   this step every row is closed and every function type is closed.
2. *Closure conversion.* Each function value becomes the constructor of a
   generated family, one family per function type, whose fields are the
   locals the function captures; its body becomes a generated computation
   taking those locals and the argument. A group of local recursive
   definitions shares one capture list.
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
from collections.abc import Callable, Iterator, Mapping
from typing import Literal, cast, get_args

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.axes import erase_axes
from quivers.qiec.checking import (
    CheckContext,
    infer_computation,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    ComputationType,
    RowSubstitution,
)
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    StaticScopeId,
)
from quivers.qiec.kinds import DATA_ROW, TYPE, TypeBinder
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _WeakenedComputation,
    declaration_registry,
    validate_module,
)
from quivers.qiec.rows import (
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
    substitute_row,
    substitute_type,
)
from quivers.qiec.terms import (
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
    Lambda,
    LetBinding,
    LetRec,
    LetValue,
    LiteralValue,
    Local,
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
    VariantBranch,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantRest,
    VariantSplit,
)
from quivers.qiec.types import (
    UNIT,
    EffectVariable,
    FunctionType,
    IndexVariable,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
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
    """

    def __init__(self, message: str, computation: str) -> None:
        super().__init__(f"computation {computation!r}: {message}")
        self.computation = computation


class Elimination(QiecModel):
    """A module translated to the first-order core.

    Parameters
    ----------
    module : QiecModule
        The first-order module.
    strategy : Strategy
        Whether statically known functions were specialized away.
    sources : tuple[tuple[str, str], ...]
        For each computation the translation made, its name and the name
        of the source code it came from: the template it specializes, or
        the function it lifts. A dynamic address names the computation it
        is in; renaming by this table gives the reference machine's.
    templates : tuple[str, ...]
        The templates, which have no first-order form of their own: each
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
        elif isinstance(node, VariantBranch | VariantRest):
            bound.add(node.binder)
    return tuple(sorted(read - bound, key=lambda local: local.name))


# ---------------------------------------------------------------------------
# 1. specialization of templates
# ---------------------------------------------------------------------------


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


def _templates(computations: tuple[NamedComputation, ...]) -> frozenset[ComputationId]:
    """The computations that have no first-order form of their own.

    A computation is a template when it has a row binder or states a row
    predicate; when a parameter or result is a function type with an open
    effect row; when it has static binders and its signature holds a
    function type or its body builds, binds, or applies a function; or
    when it has static binders and calls a template at arguments that
    mention them.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        The module's computations.

    Returns
    -------
    frozenset[ComputationId]
        The templates.
    """
    found: set[ComputationId] = set()
    for computation in computations:
        signature = (
            *(parameter.type for parameter in computation.parameters),
            computation.type.result,
        )
        if (
            computation.predicates
            or any(
                isinstance(binder, TypeBinder) and binder.kind == DATA_ROW
                for binder in computation.telescope
            )
            or any(_open_effect_rows(type_) for type_ in signature)
        ):
            found.add(computation.id)
        elif computation.telescope and (
            any(
                isinstance(node, FunctionType)
                for type_ in signature
                for node in nodes(type_)
            )
            or any(
                isinstance(node, Lambda | LetRec | Apply)
                for node in nodes(computation.body)
            )
        ):
            found.add(computation.id)
    changed = True
    while changed:
        changed = False
        for computation in computations:
            if computation.id in found or not computation.telescope:
                continue
            if any(
                isinstance(node, Call)
                and node.callee in found
                and _static_variables(node.static_arguments)
                for node in nodes(computation.body)
            ):
                found.add(computation.id)
                changed = True
    return frozenset(found)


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


class _Specializer:
    """Copy each template once per closed instantiation a program reaches.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        The module's computations.
    """

    def __init__(self, computations: tuple[NamedComputation, ...]) -> None:
        self.by_id = {computation.id: computation for computation in computations}
        self.templates = _templates(computations)
        self.names = {computation.name for computation in computations}
        self.made: dict[tuple[object, ...], NamedComputation] = {}
        self.pending: list[tuple[NamedComputation, tuple[tuple[object, ...], ...]]] = []
        self.sources: list[tuple[str, str]] = []

    def run(self) -> tuple[NamedComputation, ...]:
        """Specialize every template a non-template reaches.

        Returns
        -------
        tuple[NamedComputation, ...]
            The non-templates, then the specializations in the order they
            were first reached.
        """
        result: list[NamedComputation] = []
        for computation in self.by_id.values():
            if computation.id not in self.templates:
                result.append(computation.with_(body=self._redirect(computation, ())))
        while self.pending:
            specialized, chain = self.pending.pop(0)
            result.append(specialized.with_(body=self._redirect(specialized, chain)))
        return tuple(result)

    def _redirect(
        self, computation: NamedComputation, chain: tuple[tuple[object, ...], ...]
    ) -> Computation:
        """Redirect the template calls of a body to specializations.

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
            """Specialize a call whose callee is a template.

            Parameters
            ----------
            original : object
                The node before its children were rewritten.
            node : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The call of the specialization or the incoming node.
            """
            if isinstance(node, Call) and node.callee in self.templates:
                return self._call(node, computation.name, chain)
            return node

        return rewrite(computation.body, rule)

    def _call(
        self, call: Call, caller: str, chain: tuple[tuple[object, ...], ...]
    ) -> Call:
        """Redirect one call of a template.

        Parameters
        ----------
        call : Call
            The call, at closed static arguments.
        caller : str
            The calling computation, for a refusal.
        chain : tuple[tuple[object, ...], ...]
            The specializations the caller was reached through.

        Returns
        -------
        Call
            The call of the specialization, with no static argument.

        Raises
        ------
        EliminationError
            If the static arguments are not closed, or the template is
            reached again at other arguments while it is being
            specialized, which no finite set of copies can follow.
        """
        callee = self.by_id[call.callee]
        if _static_variables(call.static_arguments):
            raise EliminationError(
                f"calls template {callee.name!r} at static arguments that are not "
                "closed",
                caller,
            )
        substitution = instantiate_telescope(callee.telescope, call.static_arguments)
        actual = tuple(annotated_type(argument) for argument in call.arguments)
        rows = RowSubstitution()
        if all(type_ is not None for type_ in actual):
            rows = match_function_rows(
                tuple(
                    substitute_type(parameter.type, substitution)
                    for parameter in callee.parameters
                ),
                cast(tuple[TypeExpr, ...], actual),
            )
        key: tuple[object, ...] = (callee.id, call.static_arguments, rows)
        for earlier in chain:
            if earlier[0] == callee.id and earlier != key:
                raise EliminationError(
                    f"calls template {callee.name!r} at another row or type while "
                    "it is being specialized; polymorphic recursion has no finite "
                    "specialization",
                    caller,
                )
        specialized = self.made.get(key)
        if specialized is None:
            specialized = self._specialize(
                callee, substitution.with_(effect_rows=rows), key
            )
            self.made[key] = specialized
            self.pending.append((specialized, (*chain, key)))
        return Call(
            callee=specialized.id,
            name=specialized.name,
            static_arguments=(),
            arguments=call.arguments,
            result_type=call.result_type,
            effects=call.effects,
            origin=call.origin,
        )

    def _specialize(
        self,
        callee: NamedComputation,
        substitution: StaticSubstitution,
        key: tuple[object, ...],
    ) -> NamedComputation:
        """Copy a template at one instantiation.

        Parameters
        ----------
        callee : NamedComputation
            The template.
        substitution : StaticSubstitution
            The instantiation of its telescope and effect rows.
        key : tuple[object, ...]
            What identifies the instantiation.

        Returns
        -------
        NamedComputation
            The copy, with no telescope and no predicate.
        """
        name = _fresh_name(f"{callee.name}__at", self.names)
        self.sources.append((name, callee.name))
        return NamedComputation(
            id=ComputationId.derive("specialized", *key),
            name=name,
            telescope=(),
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


class _ClosureConverter:
    """Lift every function value and write every application as a case.

    Parameters
    ----------
    module : str
        The module's name, which generated identities derive from.
    names : set[str]
        Computation names in use, extended in place.
    sources : list[tuple[str, str]]
        The generated-name table, extended in place.
    """

    def __init__(
        self, module: str, names: set[str], sources: list[tuple[str, str]]
    ) -> None:
        self.module = module
        self.names = names
        self.sources = sources
        self.families: dict[FunctionType, _ClosureFamily] = {}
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
        name = f"__Closure_{len(self.families) + 1}"
        created = _ClosureFamily(
            family=FamilyDecl(
                id=FamilyId.derive(self.module, "closure", function_type),
                name=name,
                parameters=(),
                indices=(),
                constructors=(),
            ),
            function_type=function_type,
        )
        self.families[function_type] = created
        return created

    def lift(
        self,
        owner: NamedComputation,
        function: Lambda,
        captures: tuple[Local, ...],
    ) -> tuple[ConstructorDecl, ComputationId]:
        """Lift one function to a computation and a closure constructor.

        Parameters
        ----------
        owner : NamedComputation
            The computation the function is written in.
        function : Lambda
            The function, whose body is already converted.
        captures : tuple[Local, ...]
            The locals it captures, in field order.

        Returns
        -------
        tuple[ConstructorDecl, ComputationId]
            The constructor whose fields are the captures, and the
            computation an application of it calls.
        """
        function_type = cast(FunctionType, function.result_type)
        identity = ComputationId.derive("lifted", owner.id, function.code)
        name = _fresh_name(f"__fn_{function.name.lstrip('_')}", self.names)
        self.sources.append((name, function.name))
        self.lifted.append(
            NamedComputation(
                id=identity,
                name=name,
                telescope=(),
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
            id=ConstructorId.derive(self.module, "closure", owner.id, function.code),
            family=family.family.id,
            name=f"{family.family.name}_{name.lstrip('_')}",
            telescope=(),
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
            The computation with each function value a closure constructor
            and each local recursive group gone.
        """

        grouped = {
            id(binding.function)
            for node in nodes(owner.body)
            if isinstance(node, LetRec)
            for binding in node.bindings
        }
        # A kernel's function slot keeps its lambda; only its body converts.
        grouped |= {id(body) for body in kernel_bodies(owner.body)}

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
                captures = free_locals(node)
                constructor, _ = self.lift(owner, node, captures)
                return _closure(constructor, captures, node.result_type)
            if isinstance(node, LetRec):
                return self._group(owner, node)
            return node

        return owner.with_(body=rewrite(owner.body, rule))

    def _group(self, owner: NamedComputation, group: LetRec) -> Computation:
        """Lift a group of local recursive definitions.

        The functions share one capture list: every local their bodies
        read except the group's own names. Each name of the group is then
        the closure of its function over that list.

        Parameters
        ----------
        owner : NamedComputation
            The computation the group is written in.
        group : LetRec
            The group, whose function bodies are already converted.

        Returns
        -------
        Computation
            The body the group scopes, with each name replaced by its
            closure.
        """
        names = {binding.binder for binding in group.bindings}
        captures = tuple(
            sorted(
                {
                    local
                    for binding in group.bindings
                    for local in free_locals(binding.function)
                    if local not in names
                },
                key=lambda local: local.name,
            )
        )
        closures: dict[Local, ConstructorValue] = {}
        for binding in group.bindings:
            function = binding.function
            constructor = ConstructorDecl(
                id=ConstructorId.derive(
                    self.module, "closure", owner.id, function.code
                ),
                family=self.family(cast(FunctionType, function.result_type)).family.id,
                name="",
                telescope=(),
                fields=(),
                result_indices=(),
            )
            closures[binding.binder] = _closure(
                constructor, captures, function.result_type
            )

        def substitute(term: Computation) -> Computation:
            """Replace references to the recursive group with their closures.

            Parameters
            ----------
            term : Computation
                The body of a function or of the group.

            Returns
            -------
            Computation
                The body with reads of the recursive names replaced.
            """
            return substitute_locals(term, closures)

        for binding in group.bindings:
            function = binding.function
            self.lift(
                owner,
                function.with_(body=substitute(function.body)),
                captures,
            )
        return substitute(group.body)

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
        """
        function_type = cast(FunctionType, annotated_type(apply.function))
        family = self.family(function_type)
        argument = apply.argument
        prefix: list[tuple[Local, Value]] = []
        if not isinstance(argument, Var | LiteralValue):
            shared = Local(name=f"__argument_{serial}", type=function_type.parameter)
            prefix.append((shared, argument))
            argument = Var(local=shared)
        branches = []
        for constructor, callee, name in family.constructors:
            fields = tuple(
                Local(name=f"__capture_{serial}_{position}", type=field.type)
                for position, field in enumerate(constructor.fields)
            )
            branches.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=(),
                    fields=fields,
                    body=Call(
                        callee=callee,
                        name=name,
                        static_arguments=(),
                        arguments=(*(Var(local=local) for local in fields), argument),
                        result_type=function_type.result,
                        effects=function_type.effects,
                        origin=apply.origin,
                    ),
                    scope=StaticScopeId.derive(
                        "apply", owner.id, serial, constructor.id
                    ),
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


def _closure(
    constructor: ConstructorDecl, captures: tuple[Local, ...], function_type: TypeExpr
) -> ConstructorValue:
    """The closure of a lifted function over its captured locals.

    Parameters
    ----------
    constructor : ConstructorDecl
        The function's constructor.
    captures : tuple[Local, ...]
        The captured locals, in field order.
    function_type : TypeExpr
        The function's type, which erasure maps to its family.

    Returns
    -------
    ConstructorValue
        The constructor applied to the captured values.
    """
    return ConstructorValue(
        constructor=constructor.id,
        static_arguments=(),
        fields=tuple(Var(local=local) for local in captures),
        result_type=function_type,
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
                    f"{render_type_row(defaults.row)} at another type"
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
        replacements: dict[int, Var] = {}
        prefix: list[tuple[Local, Computation]] = []
        for embed in embeds:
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
            replacements[id(embed)] = Var(local=local)

        def rule(original: object, inner: object) -> object:
            """Replace each collected widening with its assigned local.

            Parameters
            ----------
            original : object
                The node whose identity indexes the replacements.
            inner : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The local read for a collected widening or the incoming node.
            """
            return replacements.get(id(original), inner)

        result = cast(Computation, rewrite(node, rule, opaque=_COMPUTATIONS))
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
                    )
                embeds.append(item)
                continue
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
            arguments = tuple(
                self.type(cast(TypeExpr, argument))
                if isinstance(argument, _TYPES)
                else argument
                for argument in type_.arguments
            )
            if arguments == type_.arguments:
                return type_
            return type_.with_(arguments=arguments)
        return type_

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
        self.made: dict[tuple[object, ...], NamedComputation] = {}
        self.pending: list[NamedComputation] = []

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
            specialized = self.pending.pop(0)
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
            return substitute_locals(
                branch.body, dict(zip(branch.fields, closure.fields, strict=True))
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
            captured values in its place.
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
            callee=specialized.id, name=specialized.name, arguments=tuple(arguments)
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
            captured value, and the closure rebuilt from them in the body.
        """
        name = _fresh_name(f"{callee.name}__with", self.names)
        self.sources.append((name, callee.name))
        positions = dict(known)
        parameters: list[Local] = []
        replacements: dict[Local, Value] = {}
        for position, parameter in enumerate(callee.parameters):
            closure = positions.get(position)
            if closure is None:
                parameters.append(parameter)
                continue
            constructor = self.constructors[closure.constructor]
            captured = tuple(
                Local(name=f"{parameter.name}__{field.name}", type=field.type)
                for field in constructor.fields
            )
            parameters.extend(captured)
            replacements[parameter] = closure.with_(
                fields=tuple(Var(local=local) for local in captured)
            )
        return callee.with_(
            id=ComputationId.derive("with-functions", *key),
            name=name,
            parameters=tuple(parameters),
            body=substitute_locals(callee.body, replacements),
        )


# ---------------------------------------------------------------------------
# the translation
# ---------------------------------------------------------------------------


_CACHE: dict[int, tuple[weakref.ref[QiecModule], dict[str, Elimination]]] = {}
"""Each live module's translations, by strategy, keyed by the module's identity.

Two equal modules are distinct objects whose callers may compare or mutate
what they are given by identity, so a translation is never shared between
them: the key is ``id(module)``, guarded by a weak reference that must
still be the module, and dropped when the module is collected.
"""


def _translations(module: QiecModule) -> dict[str, Elimination]:
    """The cached translations of this very module object.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[str, Elimination]
        Its translations by strategy, empty for a module not seen before.
    """
    key = id(module)
    entry = _CACHE.get(key)
    if entry is not None and entry[0]() is module:
        return entry[1]

    def forget(
        reference: weakref.ref[QiecModule],
        key: int = key,
        cache: dict[
            int, tuple[weakref.ref[QiecModule], dict[str, Elimination]]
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

    translations: dict[str, Elimination] = {}
    _CACHE[key] = (weakref.ref(module, forget), translations)
    return translations


def eliminate(module: QiecModule, *, strategy: Strategy = "specialize") -> Elimination:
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
    cached = translations.get(strategy)
    if cached is not None:
        return cached
    if is_first_order(module):
        result = Elimination(module=module, strategy=strategy)
        translations[strategy] = result
        return result
    specializer = _Specializer(module.computations)
    computations = specializer.run()
    sources = list(specializer.sources)
    templates = tuple(
        computation.name
        for computation in module.computations
        if computation.id in specializer.templates
    )
    computations = tuple(
        _RowDesugarer(computation).run() for computation in computations
    )
    names = {computation.name for computation in computations}
    converter = _ClosureConverter(module.module, names, sources)
    computations = tuple(converter.convert(computation) for computation in computations)
    computations = (*computations, *converter.lifted)
    computations = tuple(
        converter.dispatch(computation) for computation in computations
    )
    eraser = _Eraser(module.module, converter.families)
    computations = tuple(eraser.term(computation) for computation in computations)
    closure_constructors = {
        constructor.id: eraser.term(constructor)
        for family in converter.families.values()
        for constructor, _, _ in family.constructors
    }
    if strategy == "specialize":
        computations = _FunctionSpecializer(
            computations, closure_constructors, names, sources
        ).run()
    original = {computation.id for computation in module.computations}
    computations = _reachable(computations, original)
    families, constructors = _used_families(
        computations,
        (
            *(
                (family.family, tuple(item for item, _, _ in family.constructors))
                for family in converter.families.values()
            ),
            *(
                (family.family, family.constructors)
                for family in eraser.variants.values()
            ),
        ),
        closure_constructors,
        module,
        eraser,
    )
    draft = module.with_(
        families=(*(eraser.term(item) for item in module.families), *families),
        constructors=(
            *(eraser.term(item) for item in module.constructors),
            *constructors,
        ),
        effects=tuple(eraser.term(item) for item in module.effects),
        instances=tuple(eraser.term(item) for item in module.instances),
        handlers=tuple(eraser.term(item) for item in module.handlers),
        computations=computations,
        entries=tuple(eraser.term(item) for item in module.entries),
    )
    first_order = _weakened(draft, original)
    validate_module(first_order)
    leftover = next(
        (
            computation.name
            for computation in first_order.computations
            if _higher(computation)
        ),
        None,
    )
    if leftover is not None:
        raise EliminationError(
            "keeps a row, record, variant, or function after the translation",
            leftover,
        )
    result = Elimination(
        module=first_order,
        strategy=strategy,
        sources=tuple(sources),
        templates=templates,
    )
    translations[strategy] = result
    return result


def first_order_module(module: QiecModule) -> QiecModule:
    """The first-order module every compiled or exported reader takes.

    Parameters
    ----------
    module : QiecModule
        A checked module.

    Returns
    -------
    QiecModule
        The module itself when it is already first order and names no
        tensor axis, else its specialized translation with every axis name
        erased (`erase_axes`), so compiled and exported readers see
        positional arrays in canonical order.
    """
    return eliminate(erase_axes(module)).module


def _reachable(
    computations: tuple[NamedComputation, ...], roots: set[ComputationId]
) -> tuple[NamedComputation, ...]:
    """The computations a module's own computations reach.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        Every computation of the translation.
    roots : set[ComputationId]
        The module's own computations that survive.

    Returns
    -------
    tuple[NamedComputation, ...]
        The roots and every computation they call, transitively, in order.
    """
    by_id = {computation.id: computation for computation in computations}
    found: set[ComputationId] = set()
    pending = [identity for identity in by_id if identity in roots]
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
    computations: tuple[NamedComputation, ...],
    generated: tuple[tuple[FamilyDecl, tuple[ConstructorDecl, ...]], ...],
    closure_constructors: Mapping[ConstructorId, ConstructorDecl],
    module: QiecModule,
    eraser: _Eraser,
) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
    """The generated families the translation still mentions.

    Parameters
    ----------
    computations : tuple[NamedComputation, ...]
        The surviving computations.
    generated : tuple[tuple[FamilyDecl, tuple[ConstructorDecl, ...]], ...]
        Each generated family and its constructors.
    closure_constructors : Mapping[ConstructorId, ConstructorDecl]
        The erased closure constructors.
    module : QiecModule
        The source module, whose declarations may mention a family.
    eraser : _Eraser
        The erasure, for the source declarations.

    Returns
    -------
    tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]
        The families mentioned, transitively through constructor fields,
        and their constructors.
    """
    by_type = {
        family.type_constructor.id: (family, items) for family, items in generated
    }
    used: set[object] = set()
    pending: list[object] = [
        *computations,
        *(eraser.term(item) for item in (*module.constructors, *module.effects)),
    ]
    while pending:
        root = pending.pop()
        for node in nodes(root):
            if isinstance(node, TypeApplication) and node.constructor.id in by_type:
                if node.constructor.id not in used:
                    used.add(node.constructor.id)
                    pending.extend(by_type[node.constructor.id][1])
    families: list[FamilyDecl] = []
    constructors: list[ConstructorDecl] = []
    for family, items in generated:
        if family.type_constructor.id not in used:
            continue
        families.append(family)
        constructors.extend(
            closure_constructors.get(item.id, eraser.term(item)) for item in items
        )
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
    "annotated_type",
    "eliminate",
    "first_order_module",
    "free_locals",
    "is_first_order",
    "nodes",
    "rewrite",
    "substitute_locals",
]
