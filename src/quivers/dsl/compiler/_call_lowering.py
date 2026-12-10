"""Lowering a program's calls of computations to compiled runtime steps.

A program step ``let y <- f(args)`` names a computation of the checked
module. The compiled runtime runs a fixed chain of steps, so a call is
fit only when the callee's body can be stated as such a chain at the
call. Three forms are:

* a pure callee, whose body (with every pure computation it calls, and
  every ``if`` between pure branches as ``select``) is one value: its
  bindings become let steps, by the analysis the transpile planner
  shares (`inline_call`);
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

from collections.abc import Mapping, Sequence

from quivers.qiec.elimination import first_order_module
from quivers.dsl.ast_nodes import (
    CallStep,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprProjection,
    LetExprRecord,
    LetExprVar,
    LetFactorBinder,
    LetStep,
    MarginalizeStep,
    ObserveStep,
    ProgramStep,
    SampleStep,
    ScoreStep,
    TypeName,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.let_expr_traversal import (
    map_let_expr,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.discharge import discharge_module
from quivers.qiec.kinds import NAT
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.terms import (
    Bind,
    Call,
    CallAddress,
    Case,
    Comprehension,
    Computation,
    DistributionValue,
    Gather,
    Handle,
    HandlerReturnAddress,
    If,
    InstanceAddress,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    NewInstance,
    Perform,
    PlateAxis,
    PlateShape,
    Resume,
    Return,
    SiteValue,
    Value,
    Var,
    WeightSum,
    WithTraceAddresses,
)
from quivers.qiec.types import INT, REAL, IndexLiteral, RecordType, TypeExpr
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._pure_calls import (
    CallNotLowered,
    Callees,
    _expression,
    _LetFloater,
    _held,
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
    step : CallStep
        The call, whose location every emitted step carries.
    plate : _Plate | None
        The traverse's axis, when the call runs once per item.
    site_plates : dict[str, PlateShape]
        The plate of each site the program's lowered calls draw, by the
        site's name in the program; each site this call draws joins it.
    families : Mapping[str, DistributionFamily]
        The distribution families by name.
    """

    def __init__(
        self,
        computations: Callees,
        cards: dict[str, int],
        occupied: set[str],
        program: str,
        step: CallStep,
        plate: _Plate | None,
        site_plates: dict[str, PlateShape],
        families: Mapping[str, DistributionFamily] = FAMILIES,
    ) -> None:
        self.computations = computations
        self.families = families
        self.cards = cards
        self.occupied = occupied
        self.program = program
        self.step = step
        self.plate = plate
        self.floater = _LetFloater(occupied)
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

    def let(self, name: str, value: Value, type_: TypeExpr) -> None:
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
        """
        hoisted, floated = self.floater.value(value, {})
        result = expanded(floated, type_)
        for binding in hoisted:
            self.steps.append(self._let_step(binding.binder.name, binding.value))
        self.steps.append(self._let_step(name, result))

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
        if isinstance(term, Case):
            raise CallNotLowered(
                f"branches on a family value with `case` in `{owner.name}`"
                f"{origin_line(term)}; the compiled runtime lowers only an "
                f"`if` whose branches are pure, as `select`"
            )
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


def _local_types(module: QiecModule, program: str) -> dict[str, TypeExpr]:
    """The checked type of each parameter and binder of a program.

    Parameters
    ----------
    module : QiecModule
        The checked module, before records become products.
    program : str
        The program's name.

    Returns
    -------
    dict[str, TypeExpr]
        The type of each of the program's parameters and binders, with
        records still records; the first binding of a name wins.
    """
    entry = next((item for item in module.entries if item.name == program), None)
    computation = next(
        (
            item
            for item in module.computations
            if entry is not None and item.id == entry.computation
        ),
        None,
    )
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
    """Whether an expression builds a record or reads a field of a local.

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
        Whether a record literal, or a path ``x.l`` of fields of a bound
        name ``x``, occurs in the expression.
    """
    return any(
        isinstance(node, LetExprRecord)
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
        Each name read, an indexed name's base included.
    """
    if isinstance(argument, DrawArgNamed):
        return _draw_names(argument.value)
    if isinstance(argument, DrawArgName):
        return (argument.text,)
    if isinstance(argument, DrawArgIndex):
        return (argument.name,)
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
        for argument in (*(step.args or ()), *step.static_args)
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
                and (_structural_query(step.value) or _reads_records(step.value, heads))
            )
            or _draw_reads_records(step, heads)
            for step in body
        )

    return needs(steps)


class CallLowering:
    """Lower the calls of one program body.

    Parameters
    ----------
    program : str
        The program's name.
    module : QiecModule
        The checked module.
    cards : dict[str, int]
        The cardinality of every finite object.
    occupied : set[str]
        Every name the body uses.
    """

    def __init__(
        self,
        program: str,
        module: QiecModule,
        cards: dict[str, int],
        occupied: set[str],
    ) -> None:
        self.program = program
        self.local_types = _local_types(module, program)
        module = first_order_module(module)
        self.module = module
        self.families = {
            **FAMILIES,
            **{item.name: item for item in module.distribution_families},
        }
        self.cards = cards
        self.occupied = occupied
        self.computations = Callees(discharge_module(module), module)
        self.entries = {item.name: item for item in module.entries}
        entry = self.entries.get(program)
        self.checked_body: Computation | None = next(
            (
                item.body
                for item in module.computations
                if entry is not None and item.id == entry.computation
            ),
            None,
        )
        self.refusal: CompileError | None = None
        self.site_plates: dict[str, PlateShape] = {}
        self.lambdas: dict[str, LetExprLambda] = {}
        self.bindings = _checked_bindings(self.checked_body)
        # the names a path of fields reads: the program's parameters and
        # binders whose checked type is a record; a path through any other
        # name (an arrow's `f.dagger`) is that value's own operation
        self.heads = frozenset(
            name
            for name, type_ in self.local_types.items()
            if isinstance(type_, RecordType)
        )
        self.sampleables: dict[Local, Value] = {}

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
        out: list[ProgramStep] = []
        for step in steps:
            if isinstance(step, MarginalizeStep) and step.scope:
                out.append(step.with_(scope=self.body(step.scope)))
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
                continue
            if isinstance(step, SampleStep | ObserveStep) and _draw_reads_records(
                step, self.heads
            ):
                out.extend(self.draw_fields(step))
                continue
            if isinstance(step, LetStep | ScoreStep) and (
                _structural_query(step.value) or _reads_records(step.value, self.heads)
            ):
                if binding is None or not isinstance(binding[1], Return):
                    raise CompileError(
                        f"checked binding {step.name!r} of a structural query or "
                        "record is unavailable",
                        step.line,
                        step.col,
                    )
                out.append(
                    step.with_(
                        value=_expression(
                            replace_locals(binding[1].value, self.sampleables),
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
        return tuple(out)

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
                    name=bind(argument.name, argument.line, argument.col)
                )
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=tuple(map(rewrite, argument.args)))
            if isinstance(argument, DrawArgList):
                return argument.with_(items=tuple(map(rewrite, argument.items)))
            return argument

        drawn = step.with_(
            args=None if step.args is None else tuple(map(rewrite, step.args)),
            static_args=tuple(map(rewrite, step.static_args)),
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
        callee = self.computations.get(step.call.callee)
        if callee is None:
            raise CallNotLowered(
                f"names `{step.call.callee}`, which is not a computation of the module"
            )
        if step.call.static_arguments or callee.telescope:
            raise CallNotLowered(
                f"passes static arguments to `{callee.name}`, which the "
                f"compiled runtime does not instantiate in a call"
            )
        if len(step.call.arguments) != len(callee.parameters):
            raise CallNotLowered(
                f"passes {len(step.call.arguments)} argument(s) to "
                f"`{callee.name}`, which takes {len(callee.parameters)}"
            )
        lowering = _Lowering(
            self.computations,
            self.cards,
            self.occupied,
            self.program,
            step,
            None,
            self.site_plates,
            families=self.families,
        )
        arguments: list[Value] = []
        checked = self.bindings.get(step.name)
        for position, (parameter, argument) in enumerate(
            zip(callee.parameters, step.call.arguments, strict=True)
        ):
            if _reads_records(argument, self.heads):
                # a record argument, or a field of one, is the checked
                # call's argument, which reads the record's product
                if (
                    checked is None
                    or not isinstance(checked[1], Call)
                    or checked[1].name != callee.name
                ):
                    raise CallNotLowered(
                        f"passes a record or a field of one to `{callee.name}`, "
                        "and the checked call is unavailable"
                    )
                arguments.append(
                    replace_locals(checked[1].arguments[position], self.sampleables)
                )
                continue
            if isinstance(argument, LetExprVar):
                name = argument.name
            else:
                name = _fresh(f"{step.name}_{parameter.name}", self.occupied)
                lowering.steps.append(
                    LetStep(name=name, value=argument, line=step.line, col=step.col)
                )
            actual = Var(local=Local(name=name, type=parameter.type))
            arguments.append(replace_locals(actual, self.sampleables))
        result = lowering.call(
            callee, tuple(arguments), callee.type.result, step.name, ()
        )
        lowering.let(step.name, result, callee.type.result)
        return tuple(lowering.steps)

    def traverse(self, step: CallStep) -> tuple[ProgramStep, ...]:
        """The steps ``let ys <- traverse(xs, x -> f(x, ...))`` lowers to.

        The callee runs once per item of ``xs``, each run reading only its
        item and names bound before the traverse, so the runs are
        independent: a pure ``f`` maps over the items as a comprehension,
        and each site ``f`` draws is one plated draw over the axis ``xs``
        runs along, named ``ys$label``.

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
            families=self.families,
        )
        item_type: TypeExpr | None = None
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
            source_name = _fresh(f"{step.name}_source", self.occupied)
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
        arguments: list[Value] = []
        for parameter, argument in zip(
            callee.parameters, function.body.args, strict=True
        ):
            applied = self.item_fields(
                substitute_let_expr(argument, {function.param: item}),
                item,
                item_type,
                step.line,
                step.col,
            )
            lifted = plate.lifted_type(parameter.type)
            name = _fresh(f"{step.name}_{parameter.name}", self.occupied)
            lowering.steps.append(
                LetStep(
                    name=name,
                    value=LetExprFactor(
                        binders=(
                            LetFactorBinder(var=index.name, index=TypeName(name=axis)),
                        ),
                        body=applied,
                    ),
                    line=step.line,
                    col=step.col,
                )
            )
            arguments.append(
                Gather(
                    value=Var(local=Local(name=name, type=lifted)),
                    index=Var(local=index),
                    result_type=parameter.type,
                )
            )
        result = lowering.call(
            callee, tuple(arguments), callee.type.result, step.name, ()
        )
        assert result_type is not None
        lowering.let(
            step.name,
            Comprehension(
                binder=index, extent=plate.size, body=result, result_type=result_type
            ),
            result_type,
        )
        return tuple(lowering.steps)


def lower_calls(
    program: str,
    steps: tuple[ProgramStep, ...],
    module: QiecModule,
    cards: dict[str, int],
    occupied: set[str],
) -> tuple[tuple[ProgramStep, ...], CompileError | None, dict[str, PlateShape]]:
    """Lower every call a program body makes to compiled runtime steps.

    Parameters
    ----------
    program : str
        The program's name.
    steps : tuple[ProgramStep, ...]
        Its body.
    module : QiecModule
        The checked module holding its callees.
    cards : dict[str, int]
        The cardinality of every finite object.
    occupied : set[str]
        Every name the body uses; each name the lowering binds joins it.

    Returns
    -------
    tuple[tuple[ProgramStep, ...], CompileError | None, dict[str, PlateShape]]
        The body with every lowerable call replaced by its steps; the
        located refusal of the first call that cannot be lowered, which
        is kept in the body, or ``None`` when every call lowers; and the
        checked plate of each site the lowered calls draw, by its name
        in the program.
    """
    lowering = CallLowering(program, module, cards, occupied)
    lowered = lowering.body(steps)
    return lowered, lowering.refusal, lowering.site_plates


__all__: list[str] = []
