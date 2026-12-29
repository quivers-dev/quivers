"""Lowering a program's calls of computations to compiled runtime steps.

A program step ``let y <- f(args)`` names a computation of the checked
module. The compiled runtime runs a fixed chain of steps, so a call is
fit only when the callee's body can be stated as such a chain at the
call. Three forms are:

* a pure callee, whose body (with every pure computation it calls, and
  every ``if`` between pure branches as ``select``) is one value. A
  checked call can instantiate static binders and analyze a known
  constructor before lowering. The transpile planner's `inline_call`
  analysis rewrites the body as this value, whose bindings become
  let steps.
* a callee whose only requests are the program's own ``Random`` and
  ``Score``: it runs in place, as a draw from a program does, with each
  site it draws named by the call's binder, ``y$label``, and each score
  it adds a score step;
* ``traverse(xs, x -> f(x, ...))``: a pure ``f`` maps over ``xs`` as a
  comprehension, and an ``f`` that draws becomes one plated draw per
  site, over the axis ``xs`` runs along, named ``y$label``.

Any other call is refused with a located diagnostic that says why: the
program still runs on the reference machine, but it cannot be fit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from math import prod
from typing import Literal

from quivers.qiec.elimination import (
    EliminationError,
    annotated_type,
    eliminate,
    first_order_module,
    nodes,
)
from quivers.dsl.ast_nodes import (
    CallStep,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprReduction,
    LetExprTabulation,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprProjection,
    LetExprRecord,
    LetExprVar,
    LetFactorBinder,
    LetFactorCase,
    LetStep,
    MarginalizeStep,
    ObserveStep,
    ProgramStep,
    QiecConstructorValue,
    SampleStep,
    ScoreStep,
    TypeName,
)
from quivers._family_schemas import PARAMETER_ALIASES, family_parameterizations
from quivers.continuous.inline import OPERATOR_FAMILIES
from quivers.dsl.compiler._prelude import CompileError, _get_family_registry
from quivers.dsl.let_expr_traversal import (
    free_let_names,
    map_let_expr,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.dsl.program_elaboration import marginal_helper_name
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY, OPTION_BUILTINS
from quivers.dsl.step_resolution import located
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.discharge import discharge_first_order
from quivers.dsl.program_templates import draw_argument_expression
from quivers.qiec.axes import product_components
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.erasure import FiniteLayout, module_layout
from quivers.qiec.kinds import NAT
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec._program_scope import program_scope
from quivers.qiec.terms import (
    Bind,
    Call,
    CallAddress,
    Case,
    Comprehension,
    Computation,
    ConditionalValue,
    ConstructorValue,
    DistributionValue,
    FromOrdinal,
    Gather,
    Projection,
    TupleValue,
    Handle,
    HandlerReturnAddress,
    If,
    InstanceAddress,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    NewInstance,
    Ordinal,
    Perform,
    PlateAxis,
    PlateShape,
    Resume,
    Return,
    SiteValue,
    StaticElement,
    SumCase,
    SumInjection,
    TensorValue,
    Traverse,
    Value,
    Var,
    VariantInjection,
    WeightSum,
    WithTraceAddresses,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    substitute_computation,
    substitute_local,
)
from quivers.qiec.types import (
    INT,
    REAL,
    EffectVariable,
    IndexLiteral,
    IndexVariable,
    RecordType,
    TypeExpr,
    TypeVariable,
    BOOL,
    UNIT,
    AbstractAxisExtent,
    AxisExtent,
    TypeApplication,
    fin_extent,
)
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._pure_calls import (
    CallNotLowered,
    Callees,
    _expression,
    _kernel_bodies,
    _LetFloater,
    _held,
    compiles_tables,
    computation_value,
    expanded,
    free_local_names,
    handled_reason,
    inline_call,
    origin_line,
    recursion_reason,
    replace_locals,
)
from quivers.transpile._builtin_spellings import RUNTIME_TARGET


def _fresh(base: str, occupied: set[str]) -> str:
    """A name no step of the program uses, which joins the occupied set.

    Parameters
    ----------
    base : str
        The preferred name.
    occupied : set[str]
        The names in use.

    Returns
    -------
    str
        ``base``, or ``base`` suffixed until it is unused.
    """
    stem = base.lstrip("_") or "arg"
    candidate = stem
    suffix = 0
    while candidate in occupied:
        suffix += 1
        candidate = f"{stem}_{suffix}"
    occupied.add(candidate)
    return candidate


class _Plate:
    """The axis a traverse's iterations run along.

    Parameters
    ----------
    axis : str
        The object the plated draws are indexed by.
    extent : int
        Its cardinality, the number of iterations.
    index : Local
        The comprehension binder standing for the iteration.
    """

    def __init__(self, axis: str, extent: int, index: Local) -> None:
        self.axis = axis
        self.extent = extent
        self.index = index

    @property
    def size(self) -> IndexLiteral:
        """The extent as an index literal.

        Returns
        -------
        IndexLiteral
            The plate's checked finite extent.
        """
        return IndexLiteral(value=self.extent, sort=NAT)

    def lifted_type(self, element: TypeExpr) -> TypeExpr:
        """The type of one value per iteration.

        Parameters
        ----------
        element : TypeExpr
            The type of one iteration's value.

        Returns
        -------
        TypeExpr
            A tensor whose leading axis runs over the iterations.
        """
        split = tensor_shape(element)
        if split is None:
            return tensor_type(element, (self.size,))
        return tensor_type(split[0], (self.size, *split[1]))


class _Lowering:
    """The steps one call contributes to the program, in order.

    Parameters
    ----------
    computations : Callees
        The module's computations, their handlers discharged.
    cards : dict[str, int]
        The cardinality of every finite object, which names an axis.
    occupied : set[str]
        Every name the program uses; each name the lowering binds joins it.
    program : str
        The calling program, for diagnostics.
    step : CallStep | SampleStep | ObserveStep | MarginalizeStep
        The call, or the draw from a law, whose location every emitted
        step carries.
    plate : _Plate | None
        The traverse's axis, when the call runs once per item.
    site_plates : dict[str, PlateShape]
        The plate of each site the program's lowered calls draw, by the
        site's name in the program; each site this call draws joins it.
    extents : dict[str, tuple[int, ...]]
        The extents of each tensor the program's lowered calls bind by
        a let, by name; each tensor this call binds joins it.
    families : Mapping[str, DistributionFamily]
        The distribution families by name.
    declared : frozenset[str]
        The families the module declares with `distribution`, which the
        compiled runtime constructs through the compilation's family
        catalog but a let expression cannot build.
    """

    def __init__(
        self,
        computations: Callees,
        cards: dict[str, int],
        occupied: set[str],
        program: str,
        step: CallStep | SampleStep | ObserveStep | MarginalizeStep,
        plate: _Plate | None,
        site_plates: dict[str, PlateShape],
        extents: dict[str, tuple[int, ...]],
        families: Mapping[str, DistributionFamily] = FAMILIES,
        declared: frozenset[str] = frozenset(),
    ) -> None:
        self.extents = extents
        self.computations = computations
        self.families = families
        self.declared = declared
        self.cards = cards
        self.occupied = occupied
        self.program = program
        self.step = step
        self.plate = plate
        self.floater = _LetFloater(occupied, unroll_loops=False)
        self.steps: list[ProgramStep] = []
        self.sites: set[str] = set()
        self.site_plates = site_plates

    def expression(self, value: Value) -> LetExprNode:
        """A value as the let expression the compiled runtime evaluates.

        Parameters
        ----------
        value : Value
            A value reading program names only.

        Returns
        -------
        LetExprNode
            The expression.

        Raises
        ------
        CallNotLowered
            If the value has no expression form.
        """
        try:
            return _expression(
                value, self.cards, RUNTIME_TARGET, self.program, families=self.families
            )
        except UnsupportedConstruct as error:
            raise CallNotLowered(
                "binds a value the compiled runtime's let expressions have no "
                f"form for ({', '.join(error.kinds)})"
            ) from error

    def let(self, name: str, value: Value, type_: TypeExpr) -> Value:
        """Bind a value's hoisted bindings and the value itself as let steps.

        Parameters
        ----------
        name : str
            The name the value binds, already reserved.
        value : Value
            The value, reading program names only.
        type_ : TypeExpr
            The value's type. A product is bound as the tuple of its
            components.

        Returns
        -------
        Value
            The value bound, reading program names only.
        """
        hoisted, floated = self.floater.value(value, {})
        result = expanded(floated, type_)
        for binding in hoisted:
            self._record_extents(binding.binder.name, binding.binder.type)
            self.steps.append(self._let_step(binding.binder.name, binding.value))
        self._record_extents(name, type_)
        self.steps.append(self._let_step(name, result))
        return result

    def _record_extents(self, name: str, type_: TypeExpr) -> None:
        """Record the extents of a tensor a let binds.

        Parameters
        ----------
        name : str
            The name bound.
        type_ : TypeExpr
            Its type; a tensor whose extents are all literal is recorded.
        """
        shape = tensor_shape(type_)
        if shape is not None and all(
            isinstance(size, IndexLiteral) and isinstance(size.value, int)
            for size in shape[1]
        ):
            self.extents[name] = tuple(
                int(size.value) for size in shape[1] if isinstance(size, IndexLiteral)
            )

    def _let_step(self, name: str, value: Value) -> LetStep:
        """One let step at the call's location.

        Parameters
        ----------
        name : str
            The name bound.
        value : Value
            The value, with no binding form left in it.

        Returns
        -------
        LetStep
            The step.
        """
        return LetStep(
            name=name,
            value=self.expression(value),
            line=self.step.line,
            col=self.step.col,
        )

    def per_item(self, value: Value) -> bool:
        """Whether a value varies with the traverse's iteration.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        bool
            True on a plated lowering when the value reads the
            iteration's index.
        """
        return self.plate is not None and self.plate.index.name in free_local_names(
            value
        )

    def bound(self, hint: str, value: Value, type_: TypeExpr) -> Value:
        """Bind a value to a fresh program name and read it back.

        A variable or literal is read in place. On a plated lowering a
        value that varies with the iteration binds one entry per
        iteration, and the read is that tensor at the index.

        Parameters
        ----------
        hint : str
            The preferred name.
        value : Value
            The value, reading program names and the iteration index.
        type_ : TypeExpr
            The type of one iteration's value.

        Returns
        -------
        Value
            The read of the bound value.
        """
        if not _held(type_):
            return value
        if isinstance(value, Var | LiteralValue) and not self.per_item(value):
            return value
        if self.plate is None or not self.per_item(value):
            name = self.floater.fresh(hint)
            self.let(name, value, type_)
            return Var(local=Local(name=name, type=type_))
        plate = self.plate
        lifted = plate.lifted_type(type_)
        name = self.floater.fresh(hint)
        self.let(
            name,
            Comprehension(
                binder=plate.index, extent=plate.size, body=value, result_type=lifted
            ),
            lifted,
        )
        return Gather(
            value=Var(local=Local(name=name, type=lifted)),
            index=Var(local=plate.index),
            result_type=type_,
        )

    def call(
        self,
        callee: NamedComputation,
        arguments: tuple[Value, ...],
        result_type: TypeExpr,
        prefix: str,
        active: tuple[str, ...],
    ) -> Value:
        """Lower a call of a computation, its sites named under a prefix.

        Parameters
        ----------
        callee : NamedComputation
            The computation called.
        arguments : tuple[Value, ...]
            The call's arguments, reading program names (and, on a
            plated lowering, the iteration index).
        result_type : TypeExpr
            The type of the call's result.
        prefix : str
            The name the callee's sites are named under, ``prefix$label``.
        active : tuple[str, ...]
            The computations whose bodies are being lowered, outermost
            first, which a call may not reenter.

        Returns
        -------
        Value
            The call's result, reading program names.

        Raises
        ------
        CallNotLowered
            If the callee cannot run as steps of the program.
        """
        try:
            return inline_call(
                callee, arguments, result_type, self.computations, active
            )
        except CallNotLowered as error:
            if not error.effects:
                raise
        if callee.telescope:
            raise CallNotLowered(
                f"passes static arguments to `{callee.name}`, which the "
                f"compiled runtime does not instantiate in a call"
            )
        if len(arguments) != len(callee.parameters):
            raise CallNotLowered(
                f"passes {len(arguments)} argument(s) to `{callee.name}`, "
                f"which takes {len(callee.parameters)}"
            )
        env: dict[Local, Value] = dict(zip(callee.parameters, arguments, strict=True))
        inner = (*active, callee.name)
        node: Computation = callee.body
        while isinstance(node, Bind):
            first = node.first
            if isinstance(first, CallAddress | InstanceAddress | HandlerReturnAddress):
                node = node.then
                continue
            if isinstance(first, Bind):
                # A nested sequence associates into the enclosing one; its
                # binder is fresh to the continuation.
                node = Bind(
                    binder=first.binder,
                    first=first.first,
                    then=Bind(binder=node.binder, first=first.then, then=node.then),
                )
                continue
            env[node.binder] = self.statement(
                first, node.binder, callee, env, prefix, inner
            )
            node = node.then
        return self.statement(
            node, Local(name=prefix, type=result_type), callee, env, prefix, inner
        )

    def statement(
        self,
        term: Computation,
        binder: Local,
        owner: NamedComputation,
        env: Mapping[Local, Value],
        prefix: str,
        active: tuple[str, ...],
    ) -> Value:
        """Lower one computation a callee's body sequences.

        Parameters
        ----------
        term : Computation
            The computation.
        binder : Local
            The callee's local its result binds, which names it.
        owner : NamedComputation
            The callee whose body holds the computation.
        env : Mapping[Local, Value]
            The read of each of the callee's locals bound so far.
        prefix : str
            The name the callee's sites are named under.
        active : tuple[str, ...]
            The computations being lowered, the owner last.

        Returns
        -------
        Value
            The read of the computation's result.

        Raises
        ------
        CallNotLowered
            If the computation cannot run as steps of the program.
        """
        while isinstance(term, WithTraceAddresses):
            term = term.body
        if isinstance(term, Return):
            value = replace_locals(term.value, env)
            return self.bound(binder.name, value, binder.type)
        if isinstance(term, Perform):
            return self.request(term, binder, owner, env, prefix)
        if isinstance(term, Call):
            callee = self.computations.get(term.name)
            if callee is None:
                raise CallNotLowered(
                    f"calls `{term.name}` from `{owner.name}`, which is not a "
                    f"computation of the module"
                )
            if term.name in active:
                raise CallNotLowered(recursion_reason((*active, term.name)))
            arguments = tuple(replace_locals(item, env) for item in term.arguments)
            result = self.call(
                callee,
                arguments,
                binder.type,
                f"{prefix}${binder.name}",
                active,
            )
            return self.bound(binder.name, result, binder.type)
        if isinstance(term, If):
            try:
                value = computation_value(
                    term, env, binder.type, owner, self.computations, active
                )
            except CallNotLowered as error:
                if not error.effects:
                    raise
                raise CallNotLowered(
                    f"runs an `if` in `{owner.name}`{origin_line(term)} whose "
                    f"branches draw or score, so the set of sites the program "
                    f"has would depend on the branch taken, while the compiled "
                    f"runtime fits a fixed set of sites; draw outside the "
                    f"conditional and choose between values with `select`"
                ) from error
            return self.bound(binder.name, value, binder.type)
        if isinstance(term, Case | SumCase):
            try:
                value = computation_value(
                    term, env, binder.type, owner, self.computations, active
                )
            except CallNotLowered as error:
                if not error.effects:
                    raise
                raise CallNotLowered(
                    f"runs a `case` in `{owner.name}`{origin_line(term)} whose "
                    f"branches draw or score; the compiled runtime takes a "
                    f"branch of a `case` on a value known where it is analyzed "
                    f"only when the branch is pure"
                ) from error
            return self.bound(binder.name, value, binder.type)
        if isinstance(term, Handle | NewInstance | Resume):
            raise CallNotLowered(handled_reason(owner, self.computations))
        raise CallNotLowered(
            f"runs a {type(term).__name__} in `{owner.name}`, which the "
            f"compiled runtime has no step for"
        )

    def request(
        self,
        term: Perform,
        binder: Local,
        owner: NamedComputation,
        env: Mapping[Local, Value],
        prefix: str,
    ) -> Value:
        """Lower a ``Random.sample`` or ``Score.add`` request to a step.

        Parameters
        ----------
        term : Perform
            The request.
        binder : Local
            The local its answer binds.
        owner : NamedComputation
            The callee making it.
        env : Mapping[Local, Value]
            The read of each of the callee's locals bound so far.
        prefix : str
            The name the callee's sites are named under.

        Returns
        -------
        Value
            The read of the drawn value; a unit for a score.

        Raises
        ------
        CallNotLowered
            If the request is on another effect, or its site or
            distribution has no step form.
        """
        request = term.request
        effect = request.effect.name
        if effect == "Random":
            return self.draw(term, binder, owner, env, prefix)
        if effect == "Score":
            (weight,) = request.arguments
            self.score(replace_locals(weight, env), prefix)
            return LiteralValue(value=None, type=binder.type)
        raise CallNotLowered(
            f"performs `{effect}` in "
            f"{self.computations.performer(request, owner)}{origin_line(term)}, "
            f"which the compiled runtime runs only through the program's own "
            f"`Random` and `Score`"
        )

    def draw(
        self,
        term: Perform,
        binder: Local,
        owner: NamedComputation,
        env: Mapping[Local, Value],
        prefix: str,
    ) -> Value:
        """Lower a draw to a sample step named ``prefix$label``.

        Parameters
        ----------
        term : Perform
            The ``Random.sample`` request.
        binder : Local
            The local the drawn value binds.
        owner : NamedComputation
            The callee drawing.
        env : Mapping[Local, Value]
            The read of each of the callee's locals bound so far.
        prefix : str
            The name the callee's sites are named under.

        Returns
        -------
        Value
            The read of the drawn value.

        Raises
        ------
        CallNotLowered
            If the site is not a literal label, the label is drawn
            twice in one call, or the distribution has no step form.
        """
        arguments = term.request.arguments
        site = arguments[0] if len(arguments) == 2 else None
        distribution = arguments[1] if len(arguments) == 2 else None
        if not (
            isinstance(site, SiteValue) and isinstance(distribution, DistributionValue)
        ):
            raise CallNotLowered(
                f"draws in `{owner.name}`{origin_line(term)} from a value that "
                f"is not a family construction at a named site"
            )
        name = f"{prefix}${site.label}"
        if name in self.sites or (name in self.occupied and name not in self.sites):
            raise CallNotLowered(
                f"draws the site {site.label!r} in `{owner.name}` more than once "
                f"in one call, so its draws would share the name {name!r}"
            )
        self.sites.add(name)
        self.occupied.add(name)
        index: TypeName | None = None
        batch: tuple[PlateAxis, ...] = ()
        if distribution.plate.batch:
            if self.plate is not None or len(distribution.plate.batch) != 1:
                raise CallNotLowered(
                    f"draws {site.label!r} in `{owner.name}` over several plate "
                    f"axes, which a call lowers only one of"
                )
            axis = distribution.plate.batch[0]
            index = TypeName(name=self._axis(axis.size, owner))
            batch = (PlateAxis(name=index.name, size=axis.size),)
        elif self.plate is not None:
            index = TypeName(name=self.plate.axis)
            batch = (PlateAxis(name=index.name, size=self.plate.size),)
        # the site's plate as the program draws it: the annotation the
        # draw is emitted with, then the checked event axes
        self.site_plates[name] = PlateShape(batch=batch, event=distribution.plate.event)
        named: list[DrawArg] = []
        for parameter, value in distribution.arguments:
            read = replace_locals(value, env)
            named.append(
                DrawArgNamed(
                    parameter=parameter,
                    value=self.draw_argument(f"{name}_{parameter}", read),
                )
            )
        self.steps.append(
            SampleStep(
                vars=(name,),
                morphism=distribution.name,
                args=tuple(named),
                index=index,
                line=self.step.line,
                col=self.step.col,
            )
        )
        if self.plate is None:
            return Var(local=Local(name=name, type=binder.type))
        lifted = self.plate.lifted_type(binder.type)
        return Gather(
            value=Var(local=Local(name=name, type=lifted)),
            index=Var(local=self.plate.index),
            result_type=binder.type,
        )

    def _axis(self, size: object, owner: NamedComputation) -> str:
        """The object a plate axis of a draw runs over.

        Parameters
        ----------
        size : object
            The axis's extent, an index term.
        owner : NamedComputation
            The callee drawing, for the diagnostic.

        Returns
        -------
        str
            The first finite object of that cardinality.

        Raises
        ------
        CallNotLowered
            If the extent is not a literal, or no object has it.
        """
        if isinstance(size, IndexLiteral) and isinstance(size.value, int):
            for name, cardinality in self.cards.items():
                if cardinality == size.value:
                    return name
        raise CallNotLowered(
            f"draws in `{owner.name}` over an axis of extent {size!r}, which no "
            f"object of the module has, so the draw has no axis to run over"
        )

    def draw_argument(self, hint: str, value: Value) -> DrawArg:
        """A family argument as a draw argument, bound first unless atomic.

        Parameters
        ----------
        hint : str
            The preferred name of the binding.
        value : Value
            The argument, reading program names.

        Returns
        -------
        DrawArg
            A literal number, or the name holding the argument; on a
            plated lowering a per-item argument binds one entry per
            iteration.
        """
        if isinstance(value, LiteralValue) and isinstance(value.value, int | float):
            if not isinstance(value.value, bool):
                return DrawArgScalar(value=value.value)
        if isinstance(value, Var) and not self.per_item(value):
            return DrawArgName(text=value.local.name)
        if self.plate is not None and self.per_item(value):
            plate = self.plate
            element = _value_type(value)
            lifted = plate.lifted_type(element)
            name = self.floater.fresh(hint)
            self.let(
                name,
                Comprehension(
                    binder=plate.index,
                    extent=plate.size,
                    body=value,
                    result_type=lifted,
                ),
                lifted,
            )
            return DrawArgName(text=name)
        name = self.floater.fresh(hint)
        self.let(name, value, _value_type(value))
        return DrawArgName(text=name)

    def score(self, weight: Value, prefix: str) -> None:
        """Lower a ``Score.add`` to a score step.

        A log density of a family at a value is the internal let call
        ``$log_prob(family, value, parameter, argument, ...)``; any other
        weight is its value. On a plated lowering the step adds the sum
        of every iteration's weight.

        Parameters
        ----------
        weight : Value
            The weight added, reading program names.
        prefix : str
            The name the callee's sites are named under.

        Raises
        ------
        CallNotLowered
            If the weight has no expression form.
        """
        name = self.floater.fresh(f"{prefix}$score")
        density = weight.value if isinstance(weight, WeightSum) else weight
        if isinstance(density, LogDensity):
            expression = self.log_density(density, name)
        elif isinstance(weight, WeightSum):
            expression = LetExprCall(
                func="sum", args=(self.expression(self.lifted(weight.value, name)),)
            )
        else:
            expression = self.expression(self.lifted(weight, name))
        if self.plate is not None:
            expression = LetExprCall(func="sum", args=(expression,))
        self.steps.append(
            ScoreStep(
                name=name, value=expression, line=self.step.line, col=self.step.col
            )
        )

    def lifted(self, value: Value, hint: str) -> Value:
        """A value read once per iteration on a plated lowering.

        Parameters
        ----------
        value : Value
            The value.
        hint : str
            The preferred name of a binding the value needs.

        Returns
        -------
        Value
            The value itself, or on a plated lowering the bound tensor
            of its values over the iterations.
        """
        if self.plate is None:
            return value
        element = _value_type(value)
        lifted = self.plate.lifted_type(element)
        name = self.floater.fresh(hint)
        self.let(
            name,
            Comprehension(
                binder=self.plate.index,
                extent=self.plate.size,
                body=value,
                result_type=lifted,
            ),
            lifted,
        )
        return Var(local=Local(name=name, type=lifted))

    def law(self, value: Value, hint: str) -> DrawArgDist:
        """A law value as the family construction a draw makes.

        The law's bindings become let steps first; on a plated lowering
        a binding that reads the iteration binds one entry per
        iteration, and so does each argument of the construction that
        varies with it, so the draw's family is plated over the axis.

        Parameters
        ----------
        value : Value
            The law, reading program names (and, on a plated lowering,
            the iteration index).
        hint : str
            The preferred stem of the names its bindings take.

        Returns
        -------
        DrawArgDist
            The family construction, its arguments read from let steps.

        Raises
        ------
        CallNotLowered
            If the law is not a family construction or a choice between
            constructions.
        """
        if self.plate is None:
            hoisted, body = self.floater.value(value, {})
        else:
            plate = self.plate
            wrapped = Comprehension(
                binder=plate.index,
                extent=plate.size,
                body=value,
                result_type=plate.lifted_type(_value_type(value)),
            )
            hoisted, floated = self.floater.value(wrapped, {})
            assert isinstance(floated, Comprehension)
            body = floated.body
        for binding in hoisted:
            self._record_extents(binding.binder.name, binding.binder.type)
            self.steps.append(self._let_step(binding.binder.name, binding.value))
        if self.plate is None and isinstance(body, Comprehension):
            # A law returning a tensor of constructions and a traverse
            # constructing one law per item have the same checked plate.
            # Its family arguments are lifted together for a single draw.
            if not (
                isinstance(self.step, SampleStep | ObserveStep | MarginalizeStep)
                and isinstance(self.step.index, TypeName)
                and isinstance(body.extent, IndexLiteral)
                and self.cards.get(self.step.index.name) == body.extent.value
            ):
                raise CallNotLowered("the tensor of laws needs a named batch axis")
            self.plate = _Plate(
                self.step.index.name, int(body.extent.value), body.binder
            )
            body = body.body
        return self.construction(body, hint)

    def construction(self, value: Value, hint: str) -> DrawArgDist:
        """A family construction with no binding form left in it as a draw argument.

        A choice between laws is the family whose arguments are chosen
        when both laws are constructions of one family; otherwise it is
        the mixture whose weights are one on the chosen law and zero on
        the other, which has the chosen law's density and draws.

        Parameters
        ----------
        value : Value
            The law.
        hint : str
            The preferred stem of the names its arguments take.

        Returns
        -------
        DrawArgDist
            The construction.

        Raises
        ------
        CallNotLowered
            If the law is neither a construction nor a choice between laws,
            or it constructs a family the compiled runtime does not build.
        """
        if isinstance(value, ConditionalValue):
            value = self.choice(value)
        if not isinstance(value, DistributionValue):
            raise CallNotLowered(
                f"draws from a law the compiled runtime holds as a "
                f"{type(value).__name__}, which is not a family construction"
            )
        # The compiled runtime constructs a built-in family it has a wrapper
        # for, an operator family, and every family the module declares,
        # which the compilation's family catalog builds.
        if (
            value.name not in _get_family_registry()
            and value.name not in OPERATOR_FAMILIES
            and value.name not in self.declared
        ):
            raise CallNotLowered(
                f"draws from a {value.name} law, a family the compiled "
                "runtime has no construction for"
            )
        if value.static_arguments:
            raise CallNotLowered(
                f"draws from a {value.name} law at written static arguments, "
                "which a compiled construction does not carry"
            )
        arguments: list[DrawArg] = []
        for parameter, argument in value.arguments:
            arguments.append(
                DrawArgNamed(
                    parameter=_surface_keyword(value.name, parameter),
                    value=self.law_argument(f"{hint}_{parameter}", argument),
                    line=self.step.line,
                    col=self.step.col,
                )
            )
        return DrawArgDist(
            family=value.name,
            args=tuple(arguments),
            line=self.step.line,
            col=self.step.col,
        )

    def choice(self, value: ConditionalValue) -> DistributionValue:
        """A choice between two laws as one construction.

        Parameters
        ----------
        value : ConditionalValue
            The choice, each branch a law.

        Returns
        -------
        DistributionValue
            The family construction with each argument chosen, when both
            branches construct the same family with the same parameters;
            otherwise the two-component mixture with indicator weights.

        Raises
        ------
        CallNotLowered
            If a branch is not a law construction.
        """
        branches = []
        for branch in (value.then, value.otherwise):
            if isinstance(branch, ConditionalValue):
                branch = self.choice(branch)
            if not isinstance(branch, DistributionValue):
                raise CallNotLowered(
                    f"chooses between laws one of which the compiled runtime "
                    f"holds as a {type(branch).__name__}, which is not a family "
                    f"construction"
                )
            branches.append(branch)
        then, otherwise = branches
        if (
            then.name == otherwise.name
            and tuple(name for name, _ in then.arguments)
            == tuple(name for name, _ in otherwise.arguments)
            and then.plate == otherwise.plate
            and then.static_arguments == otherwise.static_arguments
        ):
            return then.with_(
                arguments=tuple(
                    (
                        name,
                        left
                        if left == right
                        else ConditionalValue(
                            condition=value.condition,
                            then=left,
                            otherwise=right,
                            result_type=_value_type(left),
                        ),
                    )
                    for (name, left), (_, right) in zip(
                        then.arguments, otherwise.arguments, strict=True
                    )
                )
            )
        mixture = self.families["Mixture"]
        weight = ConditionalValue(
            condition=value.condition,
            then=LiteralValue(value=1.0, type=REAL),
            otherwise=LiteralValue(value=0.0, type=REAL),
            result_type=REAL,
        )
        complement = ConditionalValue(
            condition=value.condition,
            then=LiteralValue(value=0.0, type=REAL),
            otherwise=LiteralValue(value=1.0, type=REAL),
            result_type=REAL,
        )
        return DistributionValue(
            family=mixture.id,
            name=mixture.name,
            arguments=(
                (
                    "weights",
                    TensorValue(
                        items=(weight, complement),
                        result_type=tensor_type(
                            REAL, (IndexLiteral(value=2, sort=NAT),)
                        ),
                    ),
                ),
                (
                    "component",
                    TensorValue(
                        items=(then, otherwise),
                        result_type=tensor_type(
                            then.result_type, (IndexLiteral(value=2, sort=NAT),)
                        ),
                    ),
                ),
            ),
            result_type=then.result_type,
            origin=then.origin,
        )

    def law_argument(self, hint: str, value: Value) -> DrawArg:
        """A family argument as a draw argument, a nested law as a construction.

        Parameters
        ----------
        hint : str
            The preferred name of a binding the argument needs.
        value : Value
            The argument.

        Returns
        -------
        DrawArg
            A nested construction, a list of arguments for a tensor
            literal of laws, or the argument as `draw_argument` binds it.
        """
        if isinstance(value, DistributionValue | ConditionalValue) and (
            sampled_element(_value_type(value)) is not None
        ):
            return self.construction(value, hint)
        if isinstance(value, TensorValue) and any(
            sampled_element(_value_type(item)) is not None for item in value.items
        ):
            return DrawArgList(
                items=tuple(
                    self.law_argument(f"{hint}_{position}", item)
                    for position, item in enumerate(value.items)
                ),
                line=self.step.line,
                col=self.step.col,
            )
        return self.draw_argument(hint, value)

    def log_density(self, density: LogDensity, hint: str) -> LetExprNode:
        """A log density of a family at a value, as an internal let call.

        Parameters
        ----------
        density : LogDensity
            The log density.
        hint : str
            The preferred name of the bindings its arguments need.

        Returns
        -------
        LetExprNode
            A query on the raw distribution value, entrywise over the
            iterations on a plated lowering.
        """
        return self.expression(self.lifted(density, hint))


def _surface_keyword(family: str, parameter: str) -> str:
    """The keyword a draw step spells a family's registry parameter with.

    Parameters
    ----------
    family : str
        The family.
    parameter : str
        The registry parameter.

    Returns
    -------
    str
        The parameter itself when the family is a compilation's own, whose
        contract names its parameters as the source spells them, or when a
        schema of a registered family spells it so; else the surface
        keyword the family's aliases map to it.

    Raises
    ------
    ValueError
        If a registered family neither spells the parameter in a schema
        nor maps an alias to it.
    """
    record = FAMILIES.get(family)
    if record is None:
        return parameter
    canonical = tuple(item.name for item in record.parameters)
    if any(
        parameter in schema for schema in family_parameterizations(family, canonical)
    ):
        return parameter
    aliases = [
        keyword
        for keyword, target in PARAMETER_ALIASES.get(family, {}).items()
        if target == parameter
    ]
    if not aliases:
        raise ValueError(
            f"family {family!r} has no surface keyword for its parameter "
            f"{parameter!r}: no schema spells it and no alias maps to it"
        )
    return aliases[0]


def _site(step: SampleStep | ObserveStep | MarginalizeStep) -> str:
    """The site a draw names.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The draw.

    Returns
    -------
    str
        The name the draw binds, its first for a sample or observe.
    """
    if isinstance(step, MarginalizeStep):
        return step.var
    return step.vars[0]


def _value_type(value: Value) -> TypeExpr:
    """The type a value has, as far as a plated lowering needs it.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    TypeExpr
        The value's recorded type; ``Real`` for a value that records
        none, which the lifting then treats as one entry per item.
    """
    if isinstance(value, LogDensity | LogMass):
        return LOG_WEIGHT
    for field in ("result_type", "type"):
        recorded = getattr(value, field, None)
        if recorded is not None and not isinstance(recorded, str):
            return recorded
    if isinstance(value, Var):
        return value.local.type
    return REAL


def _program_computation(module: QiecModule, program: str) -> NamedComputation | None:
    """The checked computation of a program's body.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    program : str
        The program's name.

    Returns
    -------
    NamedComputation | None
        The computation the program's entry runs, or None for a program
        without one.
    """
    entry = next((item for item in module.entries if item.name == program), None)
    if entry is None:
        return None
    return next(
        (item for item in module.computations if item.id == entry.computation), None
    )


class FirstOrderForms:
    """The first-order forms of one checked module's programs.

    A program is compiled from the first-order form of what it reaches: a
    computation it does not reach, such as another program or a fixture of an
    imported module's tests, may have no first-order form, which says nothing
    of this one. The programs that have a form are translated together, so a
    computation that several of them reach is translated and its handlers are
    discharged once. A compiler makes one of these per checked module and
    hands each program its forms (`of`).

    Parameters
    ----------
    module : QiecModule
        The checked module.
    programs : tuple[str, ...]
        The names of the programs compiled from it.
    """

    def __init__(self, module: QiecModule, programs: tuple[str, ...]) -> None:
        self.module = module
        self.programs = programs
        self._programs: dict[str, ProgramForms] = {}
        self._together: dict[bool, tuple[frozenset[str], QiecModule]] = {}
        self._forms: dict[bool, tuple[QiecModule, Callees]] = {}

    def of(self, program: str) -> ProgramForms:
        """One program's first-order forms.

        Parameters
        ----------
        program : str
            The program's name in the module.

        Returns
        -------
        ProgramForms
            Its forms, the same object for the same program.

        Raises
        ------
        ValueError
            If the program is not one of `programs`.
        """
        if program not in self.programs:
            raise ValueError(f"{program!r} is not compiled from these forms")
        found = self._programs.get(program)
        if found is None:
            found = ProgramForms(self, program)
            self._programs[program] = found
        return found

    def together(self, elements: bool) -> tuple[frozenset[str], QiecModule]:
        """The programs that have a first-order form, and all they reach.

        Every program is tried at once. When what they reach has no form,
        each is tried by itself, which finds the ones that have none.

        Parameters
        ----------
        elements : bool
            Whether an element of a finite family or sum is its position.

        Returns
        -------
        tuple[frozenset[str], QiecModule]
            The programs' names, and the module they are translated from.
        """
        found = self._together.get(elements)
        if found is None:
            programs = self.programs
            scope = program_scope(self.module, *programs)
            if not _has_form(scope, elements):
                programs = tuple(
                    program
                    for program in programs
                    if _has_form(self.of(program).reached, elements)
                )
                scope = program_scope(self.module, *programs)
            found = (frozenset(programs), scope)
            self._together[elements] = found
        return found

    def at(self, elements: bool) -> tuple[QiecModule, Callees]:
        """What the programs that have a form are compiled from.

        Parameters
        ----------
        elements : bool
            Whether an element of a finite family or sum is its position.

        Returns
        -------
        tuple[QiecModule, Callees]
            The first-order module, and the computations the programs call,
            their handlers discharged.
        """
        found = self._forms.get(elements)
        if found is None:
            form = first_order_module(self.together(elements)[1], elements=elements)
            found = (form, Callees(discharge_first_order(form), form))
            self._forms[elements] = found
        return found


def _has_form(module: QiecModule, elements: bool) -> bool:
    """Whether a module has a first-order form.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    elements : bool
        Whether an element of a finite family or sum is its position.

    Returns
    -------
    bool
        Whether the translation is not refused.
    """
    try:
        eliminate(module, elements=elements)
    except EliminationError:
        return False
    return True


class ProgramForms:
    """The first-order forms one program is compiled from.

    Parameters
    ----------
    forms : FirstOrderForms
        The forms of the module's programs.
    program : str
        The program's name in the module.
    """

    def __init__(self, forms: FirstOrderForms, program: str) -> None:
        self.forms = forms
        self.module = forms.module
        self.program = program

    @cached_property
    def reached(self) -> QiecModule:
        """What the program reaches (`quivers.qiec._program_scope.program_scope`).

        Returns
        -------
        QiecModule
            The module without every other computation, handler and law.
        """
        return program_scope(self.module, self.program)

    def scope(self, elements: bool) -> QiecModule:
        """What the program is translated from, at one choice of elements.

        Parameters
        ----------
        elements : bool
            Whether an element of a finite family or sum is its position.

        Returns
        -------
        QiecModule
            What every program that has a form reaches, when this one has,
            and else what it reaches, whose translation is refused.
        """
        programs, scope = self.forms.together(elements)
        return scope if self.program in programs else self.reached

    def translated(self, elements: bool) -> QiecModule:
        """The program's scope, translated to first order.

        Parameters
        ----------
        elements : bool
            Whether an element of a finite family or sum is its position.

        Returns
        -------
        QiecModule
            The first-order module.

        Raises
        ------
        EliminationError
            If a computation the program reaches has no first-order form.
        """
        return first_order_module(self.scope(elements), elements=elements)

    def at(self, elements: bool) -> tuple[QiecModule, Callees]:
        """What the program is compiled from, at one choice of elements.

        Parameters
        ----------
        elements : bool
            Whether an element of a finite family or sum is its position.

        Returns
        -------
        tuple[QiecModule, Callees]
            The first-order module, and the computations its programs call,
            their handlers discharged.

        Raises
        ------
        EliminationError
            If a computation the program reaches has no first-order form.
        """
        self.translated(elements)
        return self.forms.at(elements)

    def holds_positions(self, compiled: str) -> bool:
        """Whether a program's compiled steps hold finite elements as positions.

        They do, except in a program whose own static parameters decide
        which types are finite: ``x : Opt[T]`` is a position at ``Bool`` and
        a value of its own at ``Real``. Each application of such a program
        has a form with positions; the program itself, which no application
        has fixed, holds every element as the value it is.

        Parameters
        ----------
        compiled : str
            The name of what is compiled: the program, or an application of
            it, which is no program of the module.

        Returns
        -------
        bool
            Whether it is an application, or the translated module keeps the program's computation.

        Raises
        ------
        EliminationError
            If a computation the program reaches has no first-order form.
        """
        return (
            _program_computation(self.module, compiled) is None
            or _program_computation(self.translated(True), compiled) is not None
        )


def _block_computation(
    module: QiecModule, program: str, latent: str
) -> NamedComputation | None:
    """The checked computation of a ``marginalize`` block's body.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    program : str
        The program holding the block.
    latent : str
        The latent the block marginalizes.

    Returns
    -------
    NamedComputation | None
        The computation the block's steps are the body of, or None for a
        block without one.
    """
    name = marginal_helper_name(program, latent)
    return next((item for item in module.computations if item.name == name), None)


def _at_statics(
    computation: NamedComputation | None, statics: StaticSubstitution
) -> NamedComputation | None:
    """A computation at the static arguments that fix some of its binders.

    Parameters
    ----------
    computation : NamedComputation | None
        The computation.
    statics : StaticSubstitution
        The static argument of each fixed binder.

    Returns
    -------
    NamedComputation | None
        The computation with its parameters and body at those arguments
        and its telescope holding the binders left open, or ``None``
        without a computation.
    """
    fixed = {name for name, _ in (*statics.types, *statics.indices, *statics.effects)}
    if computation is None or not fixed:
        return computation
    return computation.with_(
        telescope=tuple(
            binder for binder in computation.telescope if binder.name not in fixed
        ),
        parameters=tuple(
            substitute_local(parameter, statics) for parameter in computation.parameters
        ),
        body=substitute_computation(computation.body, statics),
    )


def _mentions_binder(call: Call) -> bool:
    """Whether a call mentions a static binder of the computation making it.

    Parameters
    ----------
    call : Call
        The call.

    Returns
    -------
    bool
        ``True`` when a type, index, or effect variable occurs in it.
    """
    return any(
        isinstance(node, TypeVariable | IndexVariable | EffectVariable)
        for node in nodes(call)
    )


def _local_types(computation: NamedComputation | None) -> dict[str, TypeExpr]:
    """The checked type of each parameter and binder of a computation.

    Parameters
    ----------
    computation : NamedComputation | None
        The computation, before records become products.

    Returns
    -------
    dict[str, TypeExpr]
        The type of each parameter and binder, with records still records;
        the first binding of a name wins. Empty without a computation.
    """
    if computation is None:
        return {}
    locals_ = [
        *computation.parameters,
        *(local for local, _ in _checked_bindings(computation.body).values()),
    ]
    found: dict[str, TypeExpr] = {}
    for local in locals_:
        found.setdefault(local.name, local.type)
    return found


def _element_steps(computation: NamedComputation | None) -> dict[str, Computation]:
    """The checked steps that name elements of finite types.

    Parameters
    ----------
    computation : NamedComputation | None
        A program's or a block's checked computation, before its elements
        are erased.

    Returns
    -------
    dict[str, Computation]
        By the name it binds, each step's defining computation that names an
        element (`_names_elements`). Empty without a computation.
    """
    if computation is None:
        return {}
    return {
        name: defining
        for name, (_, defining) in _checked_bindings(computation.body).items()
        if _names_elements(defining)
    }


def _record_heads(types: Mapping[str, TypeExpr]) -> frozenset[str]:
    """The names a path of fields reads.

    Parameters
    ----------
    types : Mapping[str, TypeExpr]
        The checked type of each name in scope.

    Returns
    -------
    frozenset[str]
        The names whose checked type is a record. A path through any other
        name (an arrow's ``f.dagger``) is that value's own operation.
    """
    return frozenset(
        name for name, type_ in types.items() if isinstance(type_, RecordType)
    )


def _checked_bindings(body: Computation | None) -> dict[str, tuple[Local, Computation]]:
    """Index checked bindings once for type and structural-value lookup.

    Parameters
    ----------
    body : Computation | None
        The body of the program's checked computation.

    Returns
    -------
    dict[str, tuple[Local, Computation]]
        Each first matching local and its defining computation.
    """
    if body is None:
        return {}
    bindings: dict[str, tuple[Local, Computation]] = {}
    pending: list[Computation] = [body]
    while pending:
        node = pending.pop()
        if isinstance(node, Bind):
            bindings.setdefault(node.binder.name, (node.binder, node.first))
            pending.append(node.first)
            pending.append(node.then)
        elif isinstance(node, If):
            pending.append(node.then)
            pending.append(node.otherwise)
        elif isinstance(node, Handle | NewInstance | WithTraceAddresses):
            pending.append(node.computation if isinstance(node, Handle) else node.body)
    return bindings


BuiltData = ConstructorValue | VariantInjection | SumInjection
"""A checked value that is a data value (`DataValue`) once erased: a
constructor, a variant injection, which erasure makes the constructor of
the variant's generated family, or an element of a positional sum. A
program's checked computation is read before erasure
(`names_elements`) and its lets after it (`CallLowering`), so the set
holds both forms of a variant."""


def _builds_data_value(binding: tuple[Local, Computation] | None) -> bool:
    """Whether a let's checked value builds a data value.

    A let builds a data value (`DataValue`) when its checked value, before
    or after erasure, holds a `BuiltData` node. The compiled
    runtime holds one as its tag over its operands, which only the checked
    value states, so the let is lowered from its checked form wherever the
    surface writes it: a constructor, a constructor applied to fields, a
    variant, an annotated sum injection, or a tuple holding any of these.

    Parameters
    ----------
    binding : tuple[Local, Computation] | None
        The let's checked binder and defining computation, if any.

    Returns
    -------
    bool
        Whether the defining computation returns a value with a data
        value in it.
    """
    return (
        binding is not None
        and isinstance(binding[1], Return)
        and _holds_data(binding[1].value)
    )


def _holds_data(value: Value) -> bool:
    """Whether a value has a data value in it.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        Whether a node of it is a `BuiltData` node.
    """
    return any(isinstance(node, BuiltData) for node in nodes(value))


def _names_elements(computation: Computation) -> bool:
    """Whether a checked value names an element of a finite type by its type.

    The compiled runtime holds such an element as its position, which only
    the erased checked value computes, so a step whose checked value names
    one is lowered from its erased form.

    Parameters
    ----------
    computation : Computation
        A step's checked computation, before its elements are erased.

    Returns
    -------
    bool
        Whether a node of it is a data value, the element a static argument
        denotes, a read of a tensor over a named axis, whose index may be an
        element the checker has already read as its position, or the passage
        between an element of a type other than ``Fin n`` and its position.
    """
    return any(
        isinstance(node, BuiltData | StaticElement)
        or (isinstance(node, Ordinal) and fin_extent(node.axis) is None)
        or (
            isinstance(node, FromOrdinal)
            and fin_extent(
                node.result_type
                if (shape := tensor_shape(node.result_type)) is None
                else shape[0]
            )
            is None
        )
        or (isinstance(node, Gather) and _has_named_axis(node.value))
        for node in nodes(computation)
    )


def _has_named_axis(value: Value) -> bool:
    """Whether a value is a tensor over the elements of a named type.

    Parameters
    ----------
    value : Value
        The value, before its axes are erased.

    Returns
    -------
    bool
        Whether an axis of its type is named.
    """
    type_ = annotated_type(value)
    split = None if type_ is None else tensor_shape(type_)
    return split is not None and any(
        isinstance(axis, AxisExtent | AbstractAxisExtent) for axis in split[1]
    )


def names_elements(
    module: QiecModule, program: str, steps: Sequence[ProgramStep]
) -> bool:
    """Whether a step of a program names an element of a finite type.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    program : str
        The program's name.
    steps : Sequence[ProgramStep]
        The program's steps, whose ``marginalize`` blocks are searched too.

    Returns
    -------
    bool
        Whether a step of the program's checked computation, or of a
        block's, names an element (`_names_elements`), whose erased form the
        step is lowered from.
    """

    def blocks(body: Sequence[ProgramStep]) -> Iterator[NamedComputation | None]:
        for step in body:
            if isinstance(step, MarginalizeStep) and step.scope:
                yield _block_computation(module, program, step.var)
                yield from blocks(step.scope)

    return any(
        _names_elements(binding[1])
        for computation in (_program_computation(module, program), *blocks(steps))
        if computation is not None
        for binding in _checked_bindings(computation.body).values()
    )


def _reads_path(node: LetExprNode) -> bool:
    """Whether a node is a projection, read with its whole path at once.

    Parameters
    ----------
    node : LetExprNode
        The node.

    Returns
    -------
    bool
        Whether ``node`` projects a field.
    """
    return isinstance(node, LetExprProjection)


def _reads_records(expr: LetExprNode, heads: frozenset[str]) -> bool:
    """Whether an expression builds a record or reads a field of one.

    The compiled runtime holds a record as the product of its fields in
    declared order, which only the checked program knows, so such an
    expression is lowered from its checked form.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    heads : frozenset[str]
        The names bound in the program, any of which may hold a record.

    Returns
    -------
    bool
        Whether a record literal, a path ``x.l`` of fields of a bound name
        ``x``, or a field ``e.l`` of any other expression, such as
        ``eigh(a).values``, occurs in the expression.
    """
    return any(
        isinstance(node, LetExprRecord | LetExprProjection)
        or (
            isinstance(node, LetExprVar)
            and "." in node.name
            and node.name.partition(".")[0] in heads
        )
        for node in walk_let_expr(expr)
    )


def _draw_names(argument: DrawArg) -> tuple[str, ...]:
    """The names a draw argument reads, through its nested arguments.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    tuple[str, ...]
        Each name read, an indexed name's base and the names its indices
        read included.
    """
    if isinstance(argument, DrawArgNamed):
        return _draw_names(argument.value)
    if isinstance(argument, DrawArgName):
        return (argument.text,)
    if isinstance(argument, DrawArgIndex):
        return (
            argument.name,
            *(name for index in argument.indices for name in free_let_names(index)),
        )
    if isinstance(argument, DrawArgValue):
        return tuple(free_let_names(argument.value))
    if isinstance(argument, DrawArgDist):
        return tuple(name for item in argument.args for name in _draw_names(item))
    if isinstance(argument, DrawArgList):
        return tuple(name for item in argument.items for name in _draw_names(item))
    return ()


def _draw_reads_records(step: ProgramStep, heads: frozenset[str]) -> bool:
    """Whether a draw's arguments read a field of a bound name.

    Parameters
    ----------
    step : ProgramStep
        The step.
    heads : frozenset[str]
        The names bound in the program.

    Returns
    -------
    bool
        Whether the step draws or observes with an argument ``x.l`` for a
        bound name ``x``.
    """
    if not isinstance(step, SampleStep | ObserveStep):
        return False
    return any(
        "." in name and name.partition(".")[0] in heads
        for argument in step.args or ()
        for name in _draw_names(argument)
    )


def _structural_query(expr: LetExprNode) -> bool:
    """Whether an expression makes an authored structural query.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    bool
        Whether a builtin of the ``measure-query`` form is called in it.
    """
    return any(
        isinstance(node, LetExprCall)
        and not node.arg_names
        and (spec := BUILTIN_REGISTRY.get(node.func)) is not None
        and spec.qiec_form == "measure-query"
        for node in walk_let_expr(expr)
    )


def _folds(expr: LetExprNode) -> bool:
    """Whether an expression folds or scans over an axis.

    A ``fold`` or ``scan`` is lowered from its checked form, a loop term
    the compiled runtime runs as one compiled loop rather than as the
    surface call it interprets step by step.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    bool
        Whether ``fold`` or ``scan`` is called in it.
    """
    return any(
        isinstance(node, LetExprCall) and node.func in _LOOP_CALLS
        for node in walk_let_expr(expr)
    )


#: The surface calls that elaborate to a loop term.
_LOOP_CALLS: frozenset[str] = frozenset({"fold", "scan"})


def _tabulates(expr: LetExprNode) -> bool:
    """Whether an expression evaluates a body at each element of an axis.

    A ``for`` tabulation, a ``sum over`` reduction and a ``map`` elaborate
    to a comprehension, which the compiled runtime batches over its axis
    from the checked form.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    bool
        Whether it holds a tabulation, a reduction or a call of ``map``.
    """
    return any(
        isinstance(node, LetExprTabulation | LetExprReduction)
        or (isinstance(node, LetExprCall) and node.func == "map")
        for node in walk_let_expr(expr)
    )


def _comprehends(expr: LetExprNode) -> bool:
    """Whether an expression ranges a binder over an axis or names an element.

    The let compiler evaluates neither from the surface: a binder is
    batched over its axis, and an element of a finite type is the position
    the checked form gives.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    bool
        Whether a ``for``, a reduction over a binder, or a constructor such
        as ``from_int[T](k)`` occurs in it.
    """
    return any(
        isinstance(node, LetExprTabulation | LetExprReduction | QiecConstructorValue)
        for node in walk_let_expr(expr)
    )


_CHECKED_KERNELS = frozenset(
    name
    for name, spec in TENSOR_KERNELS.items()
    if any(operand.kind == "function" for operand in spec.operands)
    or (
        spec.surface
        and any(
            option.kind == "index" and option.default is None for option in spec.options
        )
    )
)
"""Kernels that need their checked form even without named arguments.

A function operand becomes a lambda. A required extent may come from
the operand type alone, as both factors of a named product do for
``unflatten(x)``. In either case the checked call already carries it.
"""


def _applies_kernel_options(expr: LetExprNode) -> bool:
    """Whether an expression calls a builtin with static options.

    A call such as ``sum(x, axis=0)``, ``topk(x, k=2)`` or a ``slice`` at
    a computed start applies a tensor kernel whose options the checker
    states canonically, an axis counted from the innermost, which the
    compiled runtime's leading run axes leave valid. Such an expression is
    lowered from its checked form.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    A kernel taking a function operand is lowered from its checked form
    too, where the operand is the lambda the kernel runs, and so is a
    kernel given static arguments in brackets, as ``reindex_axis[U](x)``,
    whose options the checker reads from those arguments.

    Returns
    -------
    bool
        Whether a builtin that takes options is called with a named
        argument, ``slice`` with a start that is not a literal, a kernel
        that takes a function operand or requires an extent, or a kernel
        with static arguments.
    """
    return any(
        (
            isinstance(node, QiecConstructorValue)
            and bool(node.static_arguments)
            and (spec := TENSOR_KERNELS.get(node.constructor)) is not None
            and spec.surface
        )
        or isinstance(node, LetExprCall)
        and (node.func in OPTION_BUILTINS or node.func in _CHECKED_KERNELS)
        and (
            node.func in _CHECKED_KERNELS
            or any(node.arg_names)
            or (
                node.func == "slice"
                and len(node.args) == 3
                and not isinstance(node.args[1], LetExprLiteral)
            )
        )
        for node in walk_let_expr(expr)
    )


def _step_names(steps: tuple[ProgramStep, ...]) -> frozenset[str]:
    """The names a body's steps bind, through marginalization scopes.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The body.

    Returns
    -------
    frozenset[str]
        Every name bound by a let, call, draw, or marginalization.
    """
    names: set[str] = set()
    for step in steps:
        if isinstance(step, LetStep | CallStep | ScoreStep):
            names.add(step.name)
        elif isinstance(step, SampleStep):
            names.update(step.vars)
        elif isinstance(step, MarginalizeStep):
            names.update(_step_names(step.scope))
    return frozenset(names)


def draws_a_law(steps: tuple[ProgramStep, ...], computations: frozenset[str]) -> bool:
    """Whether a program draws from a law value anywhere.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        Program body and nested marginalization scopes.
    computations : frozenset[str]
        The names of the checked module's computations.

    Returns
    -------
    bool
        Whether a draw names a computation or a let binding of the
        program as its distribution.
    """
    bound: set[str] = set()

    def visit(body: tuple[ProgramStep, ...]) -> bool:
        """Whether a body, or a block it scopes, draws from a law.

        Parameters
        ----------
        body : tuple[ProgramStep, ...]
            The steps.

        Returns
        -------
        bool
            Whether one of its draws names a law.
        """
        for step in body:
            if isinstance(step, LetStep):
                bound.add(step.name)
            if isinstance(step, SampleStep) and step.operation != "sample":
                continue
            if isinstance(step, SampleStep | ObserveStep | MarginalizeStep) and (
                step.morphism in bound or step.morphism in computations
            ):
                return True
            if isinstance(step, MarginalizeStep) and visit(step.scope):
                return True
        return False

    return visit(steps)


def parameter_law_refusal(
    program: str, steps: tuple[ProgramStep, ...], parameters: frozenset[str]
) -> CompileError | None:
    """The refusal of a draw from a law one of a program's parameters holds.

    A value parameter is a value and never a family, so a draw naming it,
    or naming a let that rebinds it, draws from the law the caller passes.
    Such a draw has no family to lower to, and the program runs as its
    checked computation.

    Parameters
    ----------
    program : str
        The program's name.
    steps : tuple[ProgramStep, ...]
        Program body and nested marginalization scopes.
    parameters : frozenset[str]
        The program's value parameters.

    Returns
    -------
    CompileError | None
        The refusal, located at the first such draw and naming the
        parameter, or ``None`` when every draw names a family.
    """
    holders = {name: name for name in parameters}

    def visit(body: tuple[ProgramStep, ...]) -> CompileError | None:
        """The refusal of the first draw from a parameter in a body.

        Parameters
        ----------
        body : tuple[ProgramStep, ...]
            The steps.

        Returns
        -------
        CompileError | None
            The refusal, or ``None``.
        """
        for step in body:
            if (
                isinstance(step, LetStep)
                and isinstance(step.value, LetExprVar)
                and step.value.name in holders
            ):
                holders[step.name] = holders[step.value.name]
            if isinstance(step, SampleStep) and step.operation != "sample":
                continue
            if (
                isinstance(step, SampleStep | ObserveStep | MarginalizeStep)
                and step.morphism in holders
            ):
                return CompileError(
                    f"program {program!r} cannot be fit on the compiled "
                    "runtime: this draw is from the law its parameter "
                    f"{holders[step.morphism]!r} holds, which is known only "
                    "when the program runs",
                    step.line,
                    step.col,
                )
            if isinstance(step, MarginalizeStep):
                found = visit(step.scope)
                if found is not None:
                    return found
        return None

    return visit(steps)


def has_structural_lets(
    steps: tuple[ProgramStep, ...], parameters: frozenset[str] = frozenset()
) -> bool:
    """Whether a program has lets that need their checked lowering.

    These are lets making an authored structural query, lets and scores
    that build a record or read a field of a bound record, and draws whose
    arguments read such a field.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        Program body and nested marginalization scopes.
    parameters : frozenset[str]
        The program's parameter names, which may hold records.

    Returns
    -------
    bool
        Whether such a let occurs in the body.
    """
    heads = parameters | _step_names(steps)

    def needs(body: tuple[ProgramStep, ...]) -> bool:
        """Whether a body, or a block it scopes, holds such a step.

        Parameters
        ----------
        body : tuple[ProgramStep, ...]
            The steps.

        Returns
        -------
        bool
            Whether any step needs its checked form.
        """
        return any(
            (isinstance(step, MarginalizeStep) and needs(step.scope))
            or (
                isinstance(step, LetStep | ScoreStep)
                and (
                    _structural_query(step.value)
                    or _reads_records(step.value, heads)
                    or _applies_kernel_options(step.value)
                    or _folds(step.value)
                    or _tabulates(step.value)
                )
            )
            or _draw_reads_records(step, heads)
            for step in body
        )

    return needs(steps)


def _is_product(type_: TypeExpr) -> bool:
    """Whether a type's elements are held as their parts.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        True for a product and for a record.
    """
    return isinstance(type_, RecordType) or product_components(type_) is not None


def _product_parts(type_: TypeExpr) -> tuple[TypeExpr, ...]:
    """The types of the parts a product or a record is held as.

    Parameters
    ----------
    type_ : TypeExpr
        The product or record.

    Returns
    -------
    tuple[TypeExpr, ...]
        Its components, or its fields' types in label order.
    """
    if isinstance(type_, RecordType):
        return tuple(field.type for field in type_.row.fields)
    return product_components(type_) or ()


def _integer(value: int, node: LetExprNode) -> LetExprLiteral:
    """An integer literal at an expression's place.

    Parameters
    ----------
    value : int
        The integer.
    node : LetExprNode
        The expression.

    Returns
    -------
    LetExprLiteral
        The literal.
    """
    return LetExprLiteral(value=value, integral=True, line=node.line, col=node.col)


def _integer_arithmetic(
    op: Literal["+", "*"], left: LetExprNode, right: LetExprNode
) -> LetExprNode:
    """A sum or product of positions, computed as far as they are known.

    Parameters
    ----------
    op : str
        The operator.
    left : LetExprNode
        Its left operand.
    right : LetExprNode
        Its right operand.

    Returns
    -------
    LetExprNode
        The result, without a term that adds zero.
    """
    known = [
        int(side.value) if isinstance(side, LetExprLiteral) else None
        for side in (left, right)
    ]
    first, second = known
    if first is not None and second is not None:
        return _integer(first + second if op == "+" else first * second, left)
    if op == "+" and first == 0:
        return right
    if op == "+" and second == 0:
        return left
    return LetExprBinOp(op=op, left=left, right=right, line=left.line, col=left.col)


class CallLowering:
    """Lower the calls of one program body.

    Parameters
    ----------
    program : str
        The program's name.
    forms : ProgramForms
        The forms of the program, or of the one this is an application of.
    cards : dict[str, int]
        The cardinality of every finite object.
    occupied : set[str]
        Every name the body uses.
    statics : StaticSubstitution
        The static arguments the body is compiled at, by binder.
    comprehensions : bool
        Whether a let or score written with ``for`` or a reduction over a
        binder is lowered from its checked form. A body whose caller runs
        such a program as its checked computation leaves them as written.
    """

    def __init__(
        self,
        program: str,
        forms: ProgramForms,
        cards: dict[str, int],
        occupied: set[str],
        statics: StaticSubstitution = StaticSubstitution(),
        comprehensions: bool = False,
    ) -> None:
        self.program = program
        module = forms.module
        self.typed_module = module
        self.statics = statics
        self.comprehensions = comprehensions
        self.local_types = _local_types(
            _at_statics(_program_computation(module, program), statics)
        )
        self.forms = forms
        self.positions = forms.holds_positions(program)
        module, self.computations = forms.at(self.positions)
        self.module = module
        self.families = {
            **FAMILIES,
            **{item.name: item for item in module.distribution_families},
        }
        self.declared = frozenset(
            item.contract.name for item in module.declared_families
        )
        self.cards = cards
        self.occupied = occupied
        self.entries = {item.name: item for item in module.entries}
        self.owner = _at_statics(_program_computation(module, program), statics)
        self.elements = (
            _element_steps(
                _at_statics(_program_computation(self.typed_module, program), statics)
            )
            if self.positions
            else {}
        )
        self.checked_body: Computation | None = (
            self.owner.body if self.owner is not None else None
        )
        self.refusal: CompileError | None = None
        self.site_plates: dict[str, PlateShape] = {}
        self.extents: dict[str, tuple[int, ...]] = {}
        self.lambdas: dict[str, LetExprLambda] = {}
        self.bindings = _checked_bindings(self.checked_body)
        self.heads = _record_heads(self.local_types)
        self.sampleables: dict[Local, Value] = {}
        # a data value a let builds or a call returns is held as its
        # construction, so a call passed it analyzes a case on it as on a
        # value built in place
        self.data_values: dict[Local, Value] = {}
        self.laws: dict[str, Value] = {}
        # a traverse of a computation returning a law binds one law per
        # iteration: the plate it runs along and the law of one iteration
        self.plated_laws: dict[str, tuple[_Plate, Value]] = {}

    def block(self, block: MarginalizeStep) -> tuple[ProgramStep, ...]:
        """Lower the calls and lets of a ``marginalize`` block's body.

        The block's body is checked as a computation of its own, whose
        parameters are the names the block reads. Its lets are read there,
        so a name a block binds is that block's, whatever the program or
        another block binds under it; a name it does not bind keeps its
        reading outside.

        Parameters
        ----------
        block : MarginalizeStep
            The block.

        Returns
        -------
        tuple[ProgramStep, ...]
            The lowered body.
        """
        steps = tuple(block.scope or ())
        checked = _at_statics(
            _block_computation(self.module, self.program, block.var), self.statics
        )
        if checked is None:
            return self.body(steps)
        outer = (
            self.owner,
            self.bindings,
            self.local_types,
            self.heads,
            self.elements,
        )
        typed = _at_statics(
            _block_computation(self.typed_module, self.program, block.var), self.statics
        )
        self.owner = checked
        self.bindings = {**self.bindings, **_checked_bindings(checked.body)}
        self.local_types = {
            **self.local_types,
            **_local_types(typed),
        }
        self.elements = {
            **{
                name: step
                for name, step in self.elements.items()
                if name not in _checked_bindings(checked.body)
            },
            **(_element_steps(typed) if self.positions else {}),
        }
        self.heads = _record_heads(self.local_types)
        try:
            return self.body(steps)
        finally:
            (
                self.owner,
                self.bindings,
                self.local_types,
                self.heads,
                self.elements,
            ) = outer

    def body(self, steps: tuple[ProgramStep, ...]) -> tuple[ProgramStep, ...]:
        """Lower every call a body makes, searching marginalization scopes.

        A call that cannot be lowered is kept, and the first such
        call's refusal is recorded.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The body.

        Returns
        -------
        tuple[ProgramStep, ...]
            The body with every lowerable call replaced by its steps.

        Raises
        ------
        CompileError
            If checked structural-query metadata is unavailable.
        """
        outer_sampleables = dict(self.sampleables)
        outer_data_values = dict(self.data_values)
        outer_laws = dict(self.laws)
        outer_plated_laws = dict(self.plated_laws)
        out: list[ProgramStep] = []
        for step in steps:
            if isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
                lets, step = self.spelled_positions(step)
                out.extend(lets)
            if isinstance(
                step, SampleStep | ObserveStep | MarginalizeStep
            ) and self.draws_law(step):
                try:
                    out.extend(self.law_draw(step))
                except CallNotLowered as error:
                    if self.refusal is None:
                        self.refusal = CompileError(
                            f"program {self.program!r} cannot be fit on the "
                            f"compiled runtime: the draw from `{step.morphism}` "
                            f"{error.reason}. The program still runs on the "
                            f"reference machine",
                            step.line,
                            step.col,
                        )
                    out.append(step)
                if isinstance(step, MarginalizeStep) and step.scope:
                    lowered = out[-1]
                    assert isinstance(lowered, MarginalizeStep)
                    out[-1] = lowered.with_(scope=self.block(step))
                continue
            if isinstance(step, MarginalizeStep) and step.scope:
                out.append(step.with_(scope=self.block(step)))
                continue
            if isinstance(step, LetStep) and isinstance(step.value, LetExprLambda):
                self.lambdas[step.name] = step.value
            binding = (
                self.bindings.get(step.name)
                if isinstance(step, LetStep | ScoreStep)
                else None
            )
            if (
                isinstance(step, LetStep)
                and binding is not None
                and sampled_element(binding[0].type) is not None
                and isinstance(binding[1], Return)
            ):
                self.sampleables[binding[0]] = replace_locals(
                    binding[1].value, self.sampleables
                )
                self.laws[step.name] = self.sampleables[binding[0]]
                continue
            if isinstance(step, SampleStep | ObserveStep) and _draw_reads_records(
                step, self.heads
            ):
                out.extend(self.draw_fields(step))
                continue
            if isinstance(step, LetStep | ScoreStep) and (
                _structural_query(step.value)
                or _reads_records(step.value, self.heads)
                or _applies_kernel_options(step.value)
                or (isinstance(step, LetStep) and _builds_data_value(binding))
                or (
                    step.name in self.elements
                    and binding is not None
                    and isinstance(binding[1], Return)
                )
                or (
                    _folds(step.value)
                    and binding is not None
                    and isinstance(binding[1], Return)
                )
                or (
                    (
                        _tabulates(step.value)
                        or (self.comprehensions and _comprehends(step.value))
                    )
                    and binding is not None
                    and isinstance(binding[1], Return)
                    and (
                        compiles_tables(binding[1].value)
                        or (
                            self.comprehensions
                            and not any(
                                isinstance(term, Comprehension)
                                for term in nodes(binding[1].value)
                            )
                        )
                    )
                )
            ):
                if binding is None or not isinstance(binding[1], Return):
                    raise CompileError(
                        f"checked binding {step.name!r} of a structural query or "
                        "record is unavailable",
                        step.line,
                        step.col,
                    )
                value = replace_locals(binding[1].value, self.sampleables)
                if self.owner is not None:
                    try:
                        value = _kernel_bodies(
                            value,
                            {},
                            self.owner,
                            self.computations,
                            (self.owner.name,),
                        )
                    except CallNotLowered as error:
                        if self.refusal is None:
                            self.refusal = CompileError(
                                f"program {self.program!r} cannot be fit on the "
                                f"compiled runtime: `let {step.name}` "
                                f"{error.reason}. The program still runs on the "
                                f"reference machine",
                                step.line,
                                step.col,
                            )
                        out.append(step)
                        continue
                if isinstance(step, LetStep) and _builds_data_value(binding):
                    self.data_values[binding[0]] = value
                out.append(
                    step.with_(
                        value=_expression(
                            value,
                            self.cards,
                            RUNTIME_TARGET,
                            self.program,
                            families=self.families,
                        )
                    )
                )
                continue
            if not isinstance(step, CallStep):
                out.append(step)
                continue
            try:
                out.extend(self.call(step))
            except CallNotLowered as error:
                if self.refusal is None:
                    self.refusal = CompileError(
                        f"program {self.program!r} cannot be fit on the compiled "
                        f"runtime: `let {step.name} <- {step.call.callee}(...)` "
                        f"{error.reason}. The program still runs on the "
                        f"reference machine",
                        step.line,
                        step.col,
                    )
                out.append(step)
        self.sampleables = outer_sampleables
        self.data_values = outer_data_values
        self.laws = outer_laws
        self.plated_laws = outer_plated_laws
        return tuple(out)

    def held(self, value: Value) -> Value:
        """A call's argument with each law and data value the body holds read in.

        Parameters
        ----------
        value : Value
            The argument, reading the program's locals.

        Returns
        -------
        Value
            The argument with every local bound to a law or a data value
            replaced by its construction.
        """
        return replace_locals(value, self.sampleables | self.data_values)

    def draws_law(self, step: SampleStep | ObserveStep | MarginalizeStep) -> bool:
        """Whether a draw's distribution is a law value.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The draw.

        Returns
        -------
        bool
            Whether it names a law, or a traverse's tensor of laws, bound
            earlier in the program, or a computation whose checked call
            bound the law ``site$law``.
        """
        if isinstance(step, SampleStep) and step.operation != "sample":
            return False
        return (
            step.morphism in self.laws
            or step.morphism in self.plated_laws
            or (
                f"{_site(step)}$law" in self.bindings
                and step.morphism in self.computations
            )
        )

    def law_draw(
        self, step: SampleStep | ObserveStep | MarginalizeStep
    ) -> tuple[ProgramStep, ...]:
        """The steps a draw from a law value lowers to.

        The draw becomes a draw from the law's family construction, its
        arguments bound by let steps. A law a computation returns is
        that computation's call inlined at the draw, its sites named
        ``site$law$label``; a call the checked program runs once per
        coordinate of the draw's batch axis is inlined once per
        iteration, so each argument of the construction is one entry
        per row of the draw's plate. A tensor of laws a traverse bound
        is drawn from the same way, one law per row, along an axis with
        as many elements as the traverse ran iterations.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The draw.

        Returns
        -------
        tuple[ProgramStep, ...]
            The let steps and draws the law needs, then the draw itself.

        Raises
        ------
        CallNotLowered
            If the law has no construction the compiled runtime draws
            from, or the call runs over several batch axes.
        """
        site = _site(step)
        law = self.laws.get(step.morphism)
        plate: _Plate | None = None
        plated = self.plated_laws.get(step.morphism)
        if plated is not None:
            traversed, law = plated
            if not (
                isinstance(step.index, TypeName)
                and self.cards.get(step.index.name) == traversed.extent
            ):
                raise CallNotLowered(
                    f"draws from {traversed.extent} traversed laws along an axis "
                    f"that does not run over their {traversed.extent} iterations"
                )
            lowering = _Lowering(
                self.computations,
                self.cards,
                self.occupied,
                self.program,
                step,
                _Plate(step.index.name, traversed.extent, traversed.index),
                self.site_plates,
                self.extents,
                families=self.families,
                declared=self.declared,
            )
        elif law is None:
            _, computation = self.bindings[f"{site}$law"]
            if isinstance(computation, Traverse):
                if isinstance(computation.body, Traverse):
                    raise CallNotLowered(
                        "runs its computation once per coordinate of several "
                        "batch axes, which the compiled runtime lowers along "
                        "one axis only"
                    )
                extent = computation.extent
                axis = (
                    step.index.name
                    if isinstance(step.index, TypeName)
                    and isinstance(extent, IndexLiteral)
                    and self.cards.get(step.index.name) == extent.value
                    else None
                )
                if axis is None or not isinstance(extent, IndexLiteral):
                    raise CallNotLowered(
                        "runs its computation once per coordinate of an axis no "
                        "object of the module names"
                    )
                plate = _Plate(axis, int(extent.value), computation.binder)
                computation = computation.body
            if not isinstance(computation, Call):
                raise CallNotLowered(
                    "passes an argument the checked program computes before "
                    "the call; bind it with `let` first"
                )
            callee = self.computations.get(computation.name)
            if callee is None:
                raise CallNotLowered(
                    f"names `{computation.name}`, which is not a computation "
                    f"of the module"
                )
            lowering = _Lowering(
                self.computations,
                self.cards,
                self.occupied,
                self.program,
                step,
                plate,
                self.site_plates,
                self.extents,
                families=self.families,
                declared=self.declared,
            )
            arguments = tuple(self.held(argument) for argument in computation.arguments)
            if computation.static_arguments:
                law = inline_call(
                    callee,
                    arguments,
                    computation.result_type,
                    self.computations,
                    static_arguments=computation.static_arguments,
                )
            else:
                law = lowering.call(
                    callee, arguments, computation.result_type, f"{site}$law", ()
                )
        else:
            lowering = _Lowering(
                self.computations,
                self.cards,
                self.occupied,
                self.program,
                step,
                None,
                self.site_plates,
                self.extents,
                families=self.families,
                declared=self.declared,
            )
        construction = lowering.law(law, f"{site}_law")
        return (
            *lowering.steps,
            step.with_(
                morphism=construction.family,
                args=construction.args,
                static_args=(),
            ),
        )

    def field_read(self, name: str, line: int, col: int) -> LetExprNode:
        """A path of fields of a record name, as the product it is held as.

        Parameters
        ----------
        name : str
            The path ``x.l.m``.
        line : int
            The line of the argument reading it.
        col : int
            Its column.

        Returns
        -------
        LetExprNode
            The subscripts of ``x`` that read the field.

        Raises
        ------
        CompileError
            If the head is not a record or a label is not one of its
            fields; the checked program refuses both first.
        """
        head, *labels = name.split(".")
        expression, _ = self.read_fields(
            LetExprVar(name=head, line=line, col=col),
            self.local_types.get(head),
            labels,
            name,
            line,
            col,
        )
        return expression

    def read_fields(
        self,
        record: LetExprNode,
        type_: TypeExpr | None,
        labels: Sequence[str],
        name: str,
        line: int,
        col: int,
    ) -> tuple[LetExprNode, TypeExpr | None]:
        """Read a path of fields of a record value by its checked type.

        The compiled runtime holds a record as the product of its fields
        in canonical (label) order, and a record of one field as that
        field, so a field is a subscript by its label's position, and a
        field of a one-field record is the record itself.

        Parameters
        ----------
        record : LetExprNode
            The expression holding the record.
        type_ : TypeExpr or None
            Its checked type; ``None`` when no checked type is known.
        labels : Sequence[str]
            The labels read, outermost first.
        name : str
            The path as written, for a refusal.
        line : int
            The line of the expression reading it.
        col : int
            Its column.

        Returns
        -------
        tuple[LetExprNode, TypeExpr | None]
            The subscripts reading the field, and the field's type.

        Raises
        ------
        CompileError
            If a value read is not a record or a label is not one of its
            fields; the checked program refuses both first.
        """
        expression = record
        current = type_
        for label in labels:
            if not isinstance(current, RecordType) or current.row.lookup(label) is None:
                raise CompileError(
                    f"`{name}` reads no field {label!r} of a record", line, col
                )
            if len(current.row.fields) > 1:
                expression = LetExprIndex(
                    array=expression,
                    indices=(
                        LetExprLiteral(
                            value=current.row.position(label), integral=True
                        ),
                    ),
                    line=line,
                    col=col,
                )
            current = current.row.lookup(label)
        return expression, current

    def item_fields(
        self,
        expr: LetExprNode,
        item: LetExprNode,
        item_type: TypeExpr | None,
        line: int,
        col: int,
    ) -> LetExprNode:
        """Read the fields a traversed function's argument names.

        After the item has been substituted for the function's parameter,
        a field of the parameter is a projection of the item, read here by
        the item's checked type; a path of fields of a record bound in the
        program is read by that record's type, as in the program's body.

        Parameters
        ----------
        expr : LetExprNode
            The argument, with the item substituted.
        item : LetExprNode
            The item expression, ``xs[i]``.
        item_type : TypeExpr or None
            The item's checked type; ``None`` when the source is not a
            name of the program, so its type is not known here.
        line : int
            The traverse's line.
        col : int
            Its column.

        Returns
        -------
        LetExprNode
            The argument reading every field positionally.

        Raises
        ------
        CallNotLowered
            If the argument reads a field of an item whose type is not
            known.
        """

        def rewrite(node: LetExprNode) -> LetExprNode:
            """Read one field path, or rebuild a node over its children.

            Parameters
            ----------
            node : LetExprNode
                A node of the argument.

            Returns
            -------
            LetExprNode
                The node, its field reads positional.

            Raises
            ------
            CallNotLowered
                If the node reads a field of an item whose type is not
                known.
            """
            if isinstance(node, LetExprProjection):
                labels: list[str] = []
                root: LetExprNode = node
                while isinstance(root, LetExprProjection):
                    labels.insert(0, root.label)
                    root = root.record
                path = ".".join(labels)
                if root == item:
                    if item_type is None:
                        raise CallNotLowered(
                            f"reads the field `{path}` of the items of a source "
                            f"that is not a name of the program, whose item "
                            f"type the compiled runtime does not know; bind the "
                            f"source with `let` first"
                        )
                    return self.read_fields(item, item_type, labels, path, line, col)[0]
                rebuilt = map_let_expr(
                    root, rewrite, descend=lambda child: not _reads_path(child)
                )
                for label in labels:
                    rebuilt = LetExprProjection(
                        record=rebuilt, label=label, line=node.line, col=node.col
                    )
                return rebuilt
            if (
                isinstance(node, LetExprVar)
                and "." in node.name
                and node.name.partition(".")[0] in self.heads
            ):
                return self.field_read(node.name, line, col)
            return node

        return map_let_expr(expr, rewrite, descend=lambda child: not _reads_path(child))

    def spelled_positions[Step: SampleStep | ObserveStep | MarginalizeStep](
        self, step: Step
    ) -> tuple[tuple[LetStep, ...], Step]:
        """A draw whose arguments spell elements of finite types by position.

        Parameters
        ----------
        step : SampleStep, ObserveStep or MarginalizeStep
            The draw.

        Returns
        -------
        tuple[tuple[LetStep, ...], Step]
            A let for each position computed before the draw, then the draw.
            Each constructor its arguments write, applied to its fields or
            alone, is the position of the element it builds, and ``int`` of
            a product is arithmetic on its parts' positions.
        """
        lets: list[LetStep] = []

        def spelled(node: LetExprNode) -> LetExprNode:
            """A node of an argument's expression, an element by position."""
            if isinstance(node, LetExprVar):
                return self.position(node.name, (), node)
            if isinstance(node, LetExprCall):
                if node.func == "int" and len(node.args) == 1:
                    return self.position_of(node.args[0]) or node
                return self.position(node.func, node.args, node)
            return node

        def bound(argument: DrawArg, expression: LetExprNode) -> DrawArg:
            """An argument reading an expression a let computes before it."""
            line, col = argument.line, argument.col
            if isinstance(expression, LetExprLiteral):
                return DrawArgScalar(value=expression.value, line=line, col=col)
            name = _fresh(f"{_site(step)}_position", self.occupied)
            lets.append(
                LetStep(name=name, value=expression, line=step.line, col=step.col)
            )
            return DrawArgName(text=name, line=line, col=col)

        def rewrite(argument: DrawArg) -> DrawArg:
            """An argument with each element in it by position."""
            if isinstance(argument, DrawArgNamed):
                return argument.with_(value=rewrite(argument.value))
            if isinstance(argument, DrawArgIndex):
                return argument.with_(
                    indices=tuple(
                        map_let_expr(index, spelled) for index in argument.indices
                    )
                )
            if isinstance(argument, DrawArgList):
                return argument.with_(items=tuple(map(rewrite, argument.items)))
            if isinstance(argument, DrawArgName) or (
                isinstance(argument, DrawArgDist)
                and (argument.family == "int" or argument.family in self.constructors)
            ):
                written = draw_argument_expression(argument)
                expression = map_let_expr(written, spelled)
                return (
                    argument if expression == written else bound(argument, expression)
                )
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=tuple(map(rewrite, argument.args)))
            return argument

        if step.args is None:
            return (), step
        drawn = step.with_(args=tuple(map(rewrite, step.args)))
        return tuple(lets), drawn

    def position(
        self, name: str, fields: tuple[LetExprNode, ...], node: LetExprNode
    ) -> LetExprNode:
        """The position of the element a constructor builds from its fields.

        Parameters
        ----------
        name : str
            A name an expression reads or calls.
        fields : tuple[LetExprNode, ...]
            Its arguments, each element among them already a position.
        node : LetExprNode
            The expression, whose line and column the position keeps.

        Returns
        -------
        LetExprNode
            The position, by mixed radix over the fields' types; the
            expression itself when the name is no constructor of a type held
            by position.
        """
        built = self.constructors.get(name)
        if built is None or name in self.local_types:
            return node
        constructor, type_built = built
        alternative = next(
            (
                item
                for item in self.layout.alternatives(type_built) or ()
                if item.key == constructor.id
            ),
            None,
        )
        if alternative is None or len(alternative.fields) != len(fields):
            return node
        within = self.radix(alternative.fields, fields, node)
        return _integer_arithmetic("+", within, _integer(alternative.offset, node))

    def position_of(self, element: LetExprNode) -> LetExprNode | None:
        """The position of an element of a product, from its parts.

        Parameters
        ----------
        element : LetExprNode
            The expression ``int`` is applied to.

        Returns
        -------
        LetExprNode or None
            The mixed-radix position of a name, a field or an entry of a
            tensor that holds a product or a record of finite types;
            ``None`` for any other expression, whose value ``int`` reads.
        """
        read, type_ = self.typed_read(element)
        if type_ is None or not _is_product(type_) or self.size(type_) is None:
            return None
        return self.digits(type_, read)

    def typed_read(self, element: LetExprNode) -> tuple[LetExprNode, TypeExpr | None]:
        """A name, a field or an entry of a tensor, with its checked type.

        Parameters
        ----------
        element : LetExprNode
            The expression.

        Returns
        -------
        tuple[LetExprNode, TypeExpr | None]
            The expression reading the value as the runtime holds it, and
            its type; ``None`` for a type for any other expression.
        """
        if isinstance(element, LetExprVar):
            head, *labels = element.name.split(".")
            type_ = self.local_types.get(head)
            if not labels or type_ is None:
                return element, type_
            line, col = element.line, element.col
            held = LetExprVar(name=head, line=line, col=col)
            return self.read_fields(held, type_, labels, element.name, line, col)
        if isinstance(element, LetExprIndex):
            array, type_ = self.typed_read(element.array)
            split = None if type_ is None else tensor_shape(type_)
            if split is None or len(element.indices) != len(split[1]):
                return element, None
            return element.with_(array=array), split[0]
        return element, None

    def size(self, type_: TypeExpr) -> int | None:
        """How many elements a type has.

        Parameters
        ----------
        type_ : TypeExpr
            A type of the program.

        Returns
        -------
        int or None
            The count, a product's and a record's the product of their
            parts'; ``None`` for a type that is not finite.
        """
        if not _is_product(type_):
            return self.layout.size(type_)
        sizes = [self.size(part) for part in _product_parts(type_)]
        known = [size for size in sizes if size is not None]
        return prod(known) if len(known) == len(sizes) else None

    def digits(self, type_: TypeExpr, element: LetExprNode) -> LetExprNode:
        """The position of an element the runtime holds, by its type.

        Parameters
        ----------
        type_ : TypeExpr
            The element's finite type.
        element : LetExprNode
            The expression reading it.

        Returns
        -------
        LetExprNode
            The expression itself for an element held as its position, and
            arithmetic on the parts of a product or a record.
        """
        if type_ == UNIT:
            return _integer(0, element)
        if not _is_product(type_):
            return element
        parts = _product_parts(type_)
        if isinstance(type_, RecordType) and len(parts) == 1:
            # a record of one field is held as that field
            return self.radix(parts, (self.digits(parts[0], element),), element)
        return self.radix(
            parts,
            tuple(
                self.digits(
                    part,
                    LetExprIndex(
                        array=element,
                        indices=(_integer(index, element),),
                        line=element.line,
                        col=element.col,
                    ),
                )
                for index, part in enumerate(parts)
            ),
            element,
        )

    def radix(
        self,
        types: tuple[TypeExpr, ...],
        parts: tuple[LetExprNode, ...],
        node: LetExprNode,
    ) -> LetExprNode:
        """The position of a tuple of elements among all such tuples.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            The elements' finite types.
        parts : tuple[LetExprNode, ...]
            Their positions, a ``Bool`` as itself.
        node : LetExprNode
            The expression whose line and column the position keeps.

        Returns
        -------
        LetExprNode
            The position, the last element varying fastest.
        """
        total: LetExprNode = _integer(0, node)
        for type_, part in zip(types, parts, strict=True):
            size = self.size(type_)
            assert size is not None, "a part of a type with positions is finite"
            digit = part
            if isinstance(part, LetExprBool):
                digit = _integer(int(part.value), node)
            elif type_ == BOOL:
                digit = LetExprCall(
                    func="int", args=(part,), line=node.line, col=node.col
                )
            scaled = _integer_arithmetic("*", total, _integer(size, node))
            total = _integer_arithmetic("+", scaled, digit)
        return total

    @cached_property
    def layout(self) -> FiniteLayout:
        """The positions the program's finite types are held by.

        Returns
        -------
        FiniteLayout
            The layout the module's elements are erased by.
        """
        return module_layout(
            eliminate(self.forms.scope(self.positions), elements=self.positions).module
        )

    @cached_property
    def constructors(self) -> dict[str, tuple[ConstructorDecl, TypeExpr]]:
        """The module's constructors by each name a program writes them with.

        Returns
        -------
        dict[str, tuple[ConstructorDecl, TypeExpr]]
            Each constructor of a family without parameters or indices, with
            the type it builds, under its family's name and, when no other
            family has a constructor so named, under its own. An element of
            any other family has a type its name alone does not fix.
        """
        families = {
            family.id: family
            for family in self.typed_module.families
            if not family.parameters and not family.indices
        }
        named = Counter(item.name for item in self.typed_module.constructors)
        found: dict[str, tuple[ConstructorDecl, TypeExpr]] = {}
        for item in self.typed_module.constructors:
            family = families.get(item.family)
            if family is None:
                continue
            built = (item, TypeApplication(constructor=family.type_constructor))
            found[f"{family.name}.{item.name.rpartition(':')[2]}"] = built
            if named[item.name] == 1:
                found[item.name] = built
        return found

    def draw_fields(self, step: SampleStep | ObserveStep) -> tuple[ProgramStep, ...]:
        """A draw reading fields of records, with each field bound first.

        Parameters
        ----------
        step : SampleStep or ObserveStep
            The draw.

        Returns
        -------
        tuple[ProgramStep, ...]
            One let per field read, then the draw reading the lets.
        """
        lets: list[ProgramStep] = []
        bound: dict[str, str] = {}

        def bind(name: str, line: int, col: int) -> str:
            """The name a draw argument reads once its field is bound.

            Parameters
            ----------
            name : str
                The argument's name, a path of fields or not.
            line : int
                The argument's line.
            col : int
                Its column.

            Returns
            -------
            str
                The name itself, or the let binding the field it reads.
            """
            if "." not in name or name.partition(".")[0] not in self.heads:
                return name
            if name not in bound:
                fresh = _fresh(name.replace(".", "_"), self.occupied)
                lets.append(
                    LetStep(
                        name=fresh,
                        value=self.field_read(name, line, col),
                        line=step.line,
                        col=step.col,
                    )
                )
                bound[name] = fresh
            return bound[name]

        def rewrite_index(node: LetExprNode) -> LetExprNode:
            """A node of an index reading a field through its let.

            Parameters
            ----------
            node : LetExprNode
                The node.

            Returns
            -------
            LetExprNode
                The let's name for a path of fields, else the node.
            """
            if isinstance(node, LetExprVar):
                return node.with_(name=bind(node.name, node.line, node.col))
            return node

        def rewrite(argument: DrawArg) -> DrawArg:
            """An argument reading each field through its let.

            Parameters
            ----------
            argument : DrawArg
                The argument, with any nested arguments.

            Returns
            -------
            DrawArg
                The argument with every field path replaced by its let.
            """
            if isinstance(argument, DrawArgNamed):
                return argument.with_(value=rewrite(argument.value))
            if isinstance(argument, DrawArgName):
                return argument.with_(
                    text=bind(argument.text, argument.line, argument.col)
                )
            if isinstance(argument, DrawArgIndex):
                return argument.with_(
                    name=bind(argument.name, argument.line, argument.col),
                    indices=tuple(
                        map_let_expr(index, rewrite_index) for index in argument.indices
                    ),
                )
            if isinstance(argument, DrawArgValue):
                return argument.with_(value=map_let_expr(argument.value, rewrite_index))
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=tuple(map(rewrite, argument.args)))
            if isinstance(argument, DrawArgList):
                return argument.with_(items=tuple(map(rewrite, argument.items)))
            return argument

        drawn = step.with_(
            args=None if step.args is None else tuple(map(rewrite, step.args))
        )
        return (*lets, drawn)

    def call(self, step: CallStep) -> tuple[ProgramStep, ...]:
        """The steps one call lowers to.

        Parameters
        ----------
        step : CallStep
            The call.

        Returns
        -------
        tuple[ProgramStep, ...]
            The steps, the last binding the call's name.

        Raises
        ------
        CallNotLowered
            If the call cannot be lowered.
        """
        if step.call.callee == "traverse" and "traverse" not in self.computations:
            return self.traverse(step)
        if step.call.callee in self.entries:
            raise CallNotLowered(
                f"calls the program `{step.call.callee}` as a computation; draw "
                f"from it with `let {step.name} <- program {step.call.callee}(...)`, "
                f"which runs it in place"
            )
        binding = self.bindings.get(step.name)
        checked = binding[1] if binding is not None else None
        # Specializing a finite axis may replace the written callee by
        # several closed instances. The checked call names the one here.
        callee = self.computations.get(
            checked.name if isinstance(checked, Call) else step.call.callee
        )
        if callee is None:
            raise CallNotLowered(
                f"names `{step.call.callee}`, which is not a computation of the module"
            )
        if len(step.call.arguments) != len(callee.parameters):
            raise CallNotLowered(
                f"passes {len(step.call.arguments)} argument(s) to "
                f"`{callee.name}`, which takes {len(callee.parameters)}"
            )
        has_statics = bool(step.call.static_arguments or callee.telescope)
        # A call mentioning no static binder of the owner leaves no outer
        # static argument to substitute.
        specialized_call = (
            checked
            if isinstance(checked, Call)
            and checked.callee == callee.id
            and checked.effects == EMPTY_ROW
            and not _mentions_binder(checked)
            and (
                has_statics
                or any(
                    isinstance(argument, ConstructorValue) and not argument.fields
                    for argument in checked.arguments
                )
            )
            else None
        )
        if has_statics and specialized_call is None:
            raise CallNotLowered(
                f"passes static arguments to `{callee.name}` outside a closed, "
                "checked pure call"
            )
        lowering = _Lowering(
            self.computations,
            self.cards,
            self.occupied,
            self.program,
            step,
            None,
            self.site_plates,
            self.extents,
            families=self.families,
            declared=self.declared,
        )
        if specialized_call is not None:
            # Passing checked arguments keeps a known constructor visible to
            # the inliner's case analysis and preserves instantiated types.
            result_type = specialized_call.result_type
            result = inline_call(
                callee,
                tuple(self.held(argument) for argument in specialized_call.arguments),
                result_type,
                self.computations,
                static_arguments=specialized_call.static_arguments,
            )
        else:
            arguments: list[Value] = []
            for position, (parameter, argument) in enumerate(
                zip(callee.parameters, step.call.arguments, strict=True)
            ):
                named = self.elements.get(step.name)
                if _reads_records(argument, self.heads) or (
                    isinstance(named, Call)
                    and _names_elements(Return(value=named.arguments[position]))
                ):
                    # a record argument, a field of one, or an argument naming
                    # an element of a finite type is the checked call's
                    # argument, which reads the product or the position
                    if not isinstance(checked, Call) or checked.name != callee.name:
                        raise CallNotLowered(
                            f"passes a record, a field of one, or an element of "
                            f"a finite type to `{callee.name}`, "
                            "and the checked call is unavailable"
                        )
                    arguments.append(self.held(checked.arguments[position]))
                    continue
                if isinstance(argument, LetExprVar):
                    name = argument.name
                else:
                    name = _fresh(f"{step.name}_{parameter.name}", self.occupied)
                    lowering.steps.append(
                        LetStep(name=name, value=argument, line=step.line, col=step.col)
                    )
                actual = Var(local=Local(name=name, type=parameter.type))
                arguments.append(self.held(actual))
            result_type = callee.type.result
            result = lowering.call(callee, tuple(arguments), result_type, step.name, ())
        shape = tensor_shape(result_type)
        if sampled_element(result_type) is not None or (
            shape is not None and sampled_element(shape[0]) is not None
        ):
            # a law is held as its construction, which each draw from it
            # and each density of it reads in place
            local = binding[0] if binding is not None else None
            if local is None:
                local = Local(name=step.name, type=result_type)
            self.sampleables[local] = result
            self.laws[step.name] = result
            return tuple(lowering.steps)
        bound = lowering.let(step.name, result, result_type)
        if _holds_data(bound):
            local = (
                binding[0]
                if binding is not None
                else Local(name=step.name, type=result_type)
            )
            self.data_values[local] = bound
        return tuple(lowering.steps)

    def traverse(self, step: CallStep) -> tuple[ProgramStep, ...]:
        """The steps ``let ys <- traverse(xs, x -> f(x, ...))`` lowers to.

        The callee runs once per item of ``xs``, each run reading only its
        item and names bound before the traverse, so the runs are
        independent: a pure ``f`` maps over the items as a comprehension,
        and each site ``f`` draws is one plated draw over the axis ``xs``
        runs along, named ``ys$label``. When ``f`` returns a law, ``ys``
        is one law per item, and a draw from ``ys`` is one plated draw
        from them.

        Parameters
        ----------
        step : CallStep
            The traverse.

        Returns
        -------
        tuple[ProgramStep, ...]
            The steps, the last binding ``ys`` to the tensor of results.

        Raises
        ------
        CallNotLowered
            If the lambda does not call a computation, the traverse's
            extent is not an object of the module, or the callee cannot
            be lowered.
        """
        source, function = step.call.arguments
        if isinstance(function, LetExprVar):
            resolved = self.lambdas.get(function.name)
            if resolved is None:
                raise CallNotLowered(
                    f"traverses with `{function.name}`, which is not a lambda "
                    f"bound earlier in the program"
                )
            function = resolved
        if not isinstance(function, LetExprLambda) or not isinstance(
            function.body, LetExprCall
        ):
            raise CallNotLowered(
                "traverses with a function that does not call a computation"
            )
        callee = self.computations.get(function.body.func)
        if callee is None:
            raise CallNotLowered(
                f"traverses with `{function.body.func}`, which is not a "
                f"computation of the module"
            )
        if callee.telescope:
            raise CallNotLowered(
                f"passes static arguments to `{callee.name}`, which the "
                f"compiled runtime does not instantiate in a call"
            )
        binding = self.bindings.get(step.name)
        result_type = binding[0].type if binding is not None else None
        shape = tensor_shape(result_type) if result_type is not None else None
        if shape is None or not shape[1] or not isinstance(shape[1][0], IndexLiteral):
            raise CallNotLowered(
                "traverses a tensor whose leading extent the checked program "
                "does not fix"
            )
        extent = int(shape[1][0].value)
        axis = next((name for name, size in self.cards.items() if size == extent), None)
        if axis is None:
            raise CallNotLowered(
                f"traverses {extent} items, and no object of the module has "
                f"{extent} elements for the iterations to run along"
            )
        index = Local(name=_fresh(f"{step.name}_item", self.occupied), type=INT)
        plate = _Plate(axis, extent, index)
        lowering = _Lowering(
            self.computations,
            self.cards,
            self.occupied,
            self.program,
            step,
            plate,
            self.site_plates,
            self.extents,
            families=self.families,
            declared=self.declared,
        )
        item_type: TypeExpr | None = None
        iterated = binding[1] if binding is not None else None
        shared: dict[Local, Value] = {}
        written: tuple[Local, Value] | None = None
        if isinstance(iterated, Bind) and isinstance(iterated.first, Return):
            # a source that is not a name is bound ahead of the calls
            written = iterated.binder, iterated.first.value
            iterated = iterated.then
        if isinstance(source, LetExprVar) and "." not in source.name:
            source_name = source.name
            source_type = self.local_types.get(source.name)
        else:
            source_type = None
            if isinstance(source, LetExprVar):
                head, *labels = source.name.split(".")
                source, source_type = self.read_fields(
                    LetExprVar(name=head, line=source.line, col=source.col),
                    self.local_types.get(head),
                    labels,
                    source.name,
                    step.line,
                    step.col,
                )
            elif written is not None:
                source_type = written[0].type
                if _reads_records(source, frozenset()):
                    source = lowering.expression(self.held(written[1]))
            source_name = _fresh(f"{step.name}_source", self.occupied)
            if written is not None:
                shared[written[0]] = Var(
                    local=Local(name=source_name, type=written[0].type)
                )
            lowering.steps.append(
                LetStep(name=source_name, value=source, line=step.line, col=step.col)
            )
        source_shape = tensor_shape(source_type) if source_type is not None else None
        if source_shape is not None and source_shape[1]:
            element, dimensions = source_shape
            item_type = (
                element
                if len(dimensions) == 1
                else tensor_type(element, dimensions[1:])
            )
        item = LetExprIndex(
            array=LetExprVar(name=source_name),
            indices=(LetExprVar(name=index.name),),
        )
        if len(function.body.args) != len(callee.parameters):
            raise CallNotLowered(
                f"passes {len(function.body.args)} argument(s) to "
                f"`{callee.name}`, which takes {len(callee.parameters)}"
            )
        binders = (LetFactorBinder(var=index.name, index=TypeName(name=axis)),)

        def tabulated(hint: str, type_: TypeExpr, entries: LetExprFactor) -> Value:
            """Bind one entry per item and read the entry of the current one.

            Parameters
            ----------
            hint : str
                The preferred name.
            type_ : TypeExpr
                The type of one entry.
            entries : LetExprFactor
                The entries over the items.

            Returns
            -------
            Value
                The bound tensor at the item's index.
            """
            name = _fresh(hint, self.occupied)
            lowering.steps.append(
                LetStep(name=name, value=entries, line=step.line, col=step.col)
            )
            return Gather(
                value=Var(local=Local(name=name, type=plate.lifted_type(type_))),
                index=Var(local=index),
                result_type=type_,
            )

        def stated(hint: str, type_: TypeExpr, values: tuple[Value, ...]) -> Value:
            """The argument whose checked values the calls state.

            Parameters
            ----------
            hint : str
                The preferred name.
            type_ : TypeExpr
                The type of one item's argument.
            values : tuple[Value, ...]
                Each item's value, in order.

            Returns
            -------
            Value
                The value at the item's index; a product is the product of
                its components, each tabulated by itself.
            """
            components = product_components(type_)
            if components is not None:
                return TupleValue(
                    items=tuple(
                        stated(
                            f"{hint}_{position}",
                            component,
                            tuple(
                                value.items[position]
                                if isinstance(value, TupleValue)
                                else Projection(
                                    value=value,
                                    position=position,
                                    result_type=component,
                                )
                                for value in values
                            ),
                        )
                        for position, component in enumerate(components)
                    ),
                    result_type=type_,
                )
            return tabulated(
                hint,
                type_,
                LetExprFactor(
                    binders=binders,
                    cases=tuple(
                        LetFactorCase(label=label, value=lowering.expression(value))
                        for label, value in enumerate(values)
                    ),
                ),
            )

        arguments: list[Value] = []
        for position, (parameter, argument) in enumerate(
            zip(callee.parameters, function.body.args, strict=True)
        ):
            hint = f"{step.name}_{parameter.name}"
            applied = self.item_fields(
                substitute_let_expr(argument, {function.param: item}),
                item,
                item_type,
                step.line,
                step.col,
            )
            if not _reads_records(applied, frozenset()):
                arguments.append(
                    tabulated(
                        hint,
                        parameter.type,
                        LetExprFactor(binders=binders, body=applied),
                    )
                )
                continue
            # a record built in place, or a field of one, is held in the
            # declared order the checked call's argument states
            values = _stated_arguments(iterated, callee, position, extent)
            if values is None:
                raise CallNotLowered(
                    f"passes a record or a field of one to `{callee.name}`, "
                    "and the checked call is unavailable"
                )
            arguments.append(
                stated(
                    hint,
                    parameter.type,
                    tuple(self.held(replace_locals(value, shared)) for value in values),
                )
            )
        result = lowering.call(
            callee, tuple(arguments), callee.type.result, step.name, ()
        )
        assert result_type is not None
        laws = Comprehension(
            binder=index, extent=plate.size, body=result, result_type=result_type
        )
        if sampled_element(callee.type.result) is not None:
            # laws are held as their constructions, one per iteration,
            # which each draw from them and each reading of them takes in
            # place, as a single law a call returns is held
            assert binding is not None
            self.sampleables[binding[0]] = laws
            self.plated_laws[step.name] = (plate, result)
            return tuple(lowering.steps)
        lowering.let(step.name, laws, result_type)
        return tuple(lowering.steps)


def _stated_arguments(
    iterated: Computation | None,
    callee: NamedComputation,
    position: int,
    extent: int,
) -> tuple[Value, ...] | None:
    """The checked argument a traverse's calls pass at one position.

    Parameters
    ----------
    iterated : Computation or None
        The checked traverse, its source's binding removed: one call per
        item in sequence.
    callee : NamedComputation
        The computation called.
    position : int
        The argument's position.
    extent : int
        The number of items.

    Returns
    -------
    tuple[Value, ...] or None
        The argument of each item's call in order; ``None`` when the
        checked traverse is not one call per item.
    """
    calls: list[Call] = []
    pending: list[Computation] = [] if iterated is None else [iterated]
    while pending:
        node = pending.pop()
        if isinstance(node, Bind):
            pending.extend((node.then, node.first))
        elif isinstance(node, WithTraceAddresses):
            pending.append(node.body)
        elif isinstance(node, Call):
            calls.append(node)
        elif not isinstance(node, Return):
            return None
    if len(calls) != extent or any(call.callee != callee.id for call in calls):
        return None
    return tuple(call.arguments[position] for call in calls)


def lower_calls(
    program: str,
    steps: tuple[ProgramStep, ...],
    forms: ProgramForms,
    cards: dict[str, int],
    occupied: set[str],
    statics: StaticSubstitution = StaticSubstitution(),
    comprehensions: bool = False,
) -> tuple[
    tuple[ProgramStep, ...],
    CompileError | None,
    dict[str, PlateShape],
    dict[str, tuple[int, ...]],
]:
    """Lower every call a program body makes to compiled runtime steps.

    Parameters
    ----------
    program : str
        The program's name.
    steps : tuple[ProgramStep, ...]
        Its body.
    forms : ProgramForms
        The forms of the program, or of the one this is an application of.
    cards : dict[str, int]
        The cardinality of every finite object.
    occupied : set[str]
        Every name the body uses; each name the lowering binds joins it.
    statics : StaticSubstitution
        The static arguments the body is compiled at, by binder.
    comprehensions : bool
        Whether a let or score written with ``for`` or a reduction over a
        binder is lowered from its checked form.

    Returns
    -------
    tuple
        The body with every lowerable call replaced by its steps; the
        located refusal of the first call that cannot be lowered, which
        is kept in the body, or ``None`` when every call lowers; the
        checked plate of each site the lowered calls draw, by its name
        in the program; and the extents of each tensor the lowering
        binds by a let, by name. When a computation the program
        reaches has no first-order form no call lowers: the body is returned as it is, with the
        elimination's refusal located at its first step.
    """
    try:
        lowering = CallLowering(
            program, forms, cards, occupied, statics, comprehensions
        )
    except EliminationError as error:
        # An empty body has no step to locate the refusal at.
        line, col = (0, 0)
        if steps:
            first = located(steps[0])
            line, col = first.line, first.col
        return (
            steps,
            CompileError(
                f"program {program!r} cannot be fit on the compiled runtime: "
                "it reaches a computation with no first-order form, since "
                f"{error}. The program still runs on the reference machine",
                line,
                col,
            ),
            {},
            {},
        )
    lowered = lowering.body(steps)
    return lowered, lowering.refusal, lowering.site_plates, lowering.extents


__all__: list[str] = []
