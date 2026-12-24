"""Resolve the laws a program draws from to family constructions.

A program may draw from a law value: a local bound to a family
construction, the result of a pure computation that returns one, or a
traversal of such a computation over a batch axis. The checked program
draws from the normalization of that law, which every target refuses,
since a target draw takes a family and its arguments. Normalizing a
family's own law is that law, so a pure law resolves to its family
construction: the pure call is inlined (the analysis the compiled
runtime shares), the law local is read in place, and a law that varies
along a batch axis becomes the family whose arguments are the
comprehensions of their per-coordinate values, each bound by a local
of its own before the draw.

The rewrite keeps the module's meaning: a law it cannot resolve to a
family construction (an effectful call, a measure operator, a law of
unknown type) is left as the checked program states it, for the
target's own refusal.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.qiec.canonical import sampled_element, tensor_shape, tensor_type
from quivers.qiec.discharge import discharge_module
from quivers.qiec.elimination import first_order_module
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.module import QiecModule, program_computations
from quivers.qiec.terms import (
    Bind,
    Call,
    Comprehension,
    Computation,
    DistributionValue,
    Gather,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Reduction,
    Return,
    Traverse,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.primitives import primitive
from quivers.qiec.types import REAL, IndexTerm, TypeExpr
from quivers.transpile._pushforwards import pushforward_parts
from quivers.transpile._pure_calls import (
    CallNotLowered,
    Callees,
    free_local_names,
    inline_call,
    replace_locals,
)


def _is_law(type_: TypeExpr) -> bool:
    """Whether a type is a law or a tensor of laws.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        Whether it is ``Sampleable[A]`` or a tensor of them.
    """
    if sampled_element(type_) is not None:
        return True
    shape = tensor_shape(type_)
    return shape is not None and sampled_element(shape[0]) is not None


def _type_of(value: Value) -> TypeExpr | None:
    """The type a value records.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    TypeExpr | None
        Its recorded result type, its local's type, or ``None`` for a
        value that records none.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    recorded = getattr(value, "result_type", None)
    return recorded if isinstance(recorded, QiecModel) else None


class _Resolver:
    """Resolve the laws of one module's programs.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    """

    def __init__(self, module: QiecModule) -> None:
        source = first_order_module(module)
        self.callees = Callees(discharge_module(source), source)
        self.families: Mapping[str, DistributionFamily] = {
            **FAMILIES,
            **{item.name: item for item in module.distribution_families},
        }
        self.occupied: set[str] = set()
        self.serial = 0

    def fresh(self, stem: str, type_: TypeExpr) -> Local:
        """A local no binder of the program uses.

        Parameters
        ----------
        stem : str
            The preferred name.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Local
            The local.
        """
        name = stem
        while name in self.occupied:
            self.serial += 1
            name = f"{stem}_{self.serial}"
        self.occupied.add(name)
        return Local(name=name, type=type_)

    def program(self, body: Computation) -> Computation:
        """A program body with every pure law it draws from resolved.

        Parameters
        ----------
        body : Computation
            The checked body.

        Returns
        -------
        Computation
            The body.
        """
        self.occupied = _binder_names(body)
        return self.computation(body, {})

    def computation(
        self, term: Computation, laws: Mapping[Local, Value]
    ) -> Computation:
        """Rewrite one computation under the laws resolved so far.

        Parameters
        ----------
        term : Computation
            The computation.
        laws : Mapping[Local, Value]
            The construction each resolved law local reads as.

        Returns
        -------
        Computation
            The computation, every law local read in place and every
            normalization of a family's law replaced by the law.
        """
        if isinstance(term, Bind):
            law = (
                self.law(term.first, term.binder.type, laws)
                if _is_law(term.binder.type)
                else None
            )
            if law is not None:
                return self.computation(term.then, {**laws, term.binder: law})
            bindings: list[tuple[Local, Value]] = []
            first = self.values(term.first, laws, bindings)
            result: Computation = Bind(
                binder=term.binder, first=first, then=self.computation(term.then, laws)
            )
            for binder, value in reversed(bindings):
                result = Bind(binder=binder, first=Return(value=value), then=result)
            return result
        bindings = []
        rewritten = self.values(term, laws, bindings)
        assert isinstance(rewritten, QiecModel)
        result_term: Computation = rewritten  # type: ignore[assignment]
        for binder, value in reversed(bindings):
            result_term = Bind(
                binder=binder, first=Return(value=value), then=result_term
            )
        return result_term

    def law(
        self, first: Computation, type_: TypeExpr, laws: Mapping[Local, Value]
    ) -> Value | None:
        """The construction a binding of a law resolves to.

        Parameters
        ----------
        first : Computation
            The computation the law local binds.
        type_ : TypeExpr
            The law's type.
        laws : Mapping[Local, Value]
            The laws resolved so far.

        Returns
        -------
        Value | None
            The returned value, the inlined value of a pure call, or the
            comprehension of the inlined values of a traversal of one;
            ``None`` when the binding is none of these.
        """
        if isinstance(first, Return):
            return replace_locals(first.value, laws)
        if isinstance(first, Call):
            return self.inlined(first, laws)
        if isinstance(first, Traverse) and isinstance(first.body, Call):
            item = self.inlined(first.body, laws)
            if item is None:
                return None
            return Comprehension(
                binder=first.binder,
                extent=first.extent,
                body=item,
                result_type=type_,
            )
        return None

    def inlined(self, call: Call, laws: Mapping[Local, Value]) -> Value | None:
        """A pure call's value, or ``None`` when it does not inline.

        Parameters
        ----------
        call : Call
            The call.
        laws : Mapping[Local, Value]
            The laws resolved so far, which its arguments may read.

        Returns
        -------
        Value | None
            The value.
        """
        callee = self.callees.get(call.name)
        if callee is None or call.static_arguments:
            return None
        arguments = tuple(replace_locals(item, laws) for item in call.arguments)
        try:
            return inline_call(callee, arguments, call.result_type, self.callees)
        except CallNotLowered:
            return None

    def values(
        self,
        term: QiecModel,
        laws: Mapping[Local, Value],
        bindings: list[tuple[Local, Value]],
    ) -> QiecModel:
        """Rewrite the values a term holds, its subcomputations in turn.

        Parameters
        ----------
        term : QiecModel
            A computation or value.
        laws : Mapping[Local, Value]
            The laws resolved so far.
        bindings : list[tuple[Local, Value]]
            The bindings the resolved draws need before the term, which
            this extends.

        Returns
        -------
        QiecModel
            The term.
        """
        if isinstance(term, Bind):
            return self.computation(term, laws)
        if isinstance(term, DistributionValue):
            resolved = self.normalized(replace_locals(term, laws), bindings)
            if resolved is not None:
                return resolved
        if isinstance(term, Var):
            return laws.get(term.local, term)
        changes: dict[str, object] = {}
        for name in type(term).__field_specs__:
            current = getattr(term, name)
            rewritten = self.field(current, laws, bindings)
            if rewritten is not current:
                changes[name] = rewritten
        return term.with_(**changes) if changes else term

    def field(
        self,
        current: object,
        laws: Mapping[Local, Value],
        bindings: list[tuple[Local, Value]],
    ) -> object:
        """Rewrite one field of a term.

        Parameters
        ----------
        current : object
            The field's content.
        laws : Mapping[Local, Value]
            The laws resolved so far.
        bindings : list[tuple[Local, Value]]
            The bindings the resolved draws need.

        Returns
        -------
        object
            The content, rewritten where it holds terms.
        """
        if isinstance(current, tuple):
            items = tuple(self.field(item, laws, bindings) for item in current)
            if any(new is not old for new, old in zip(items, current, strict=True)):
                return items
            return current
        if isinstance(current, Local | LetBinding) or not isinstance(
            current, QiecModel
        ):
            if isinstance(current, LetBinding):
                value = self.values(current.value, laws, bindings)
                return current if value is current.value else current.with_(value=value)
            return current
        if _is_term(current):
            return self.values(current, laws, bindings)
        return current

    def normalized(
        self, value: DistributionValue, bindings: list[tuple[Local, Value]]
    ) -> DistributionValue | None:
        """The family construction a normalization of a family's law is.

        Parameters
        ----------
        value : DistributionValue
            A construction, its law locals read in place.
        bindings : list[tuple[Local, Value]]
            The bindings the construction's lifted arguments need, which
            this extends.

        Returns
        -------
        DistributionValue | None
            The family construction plated as the normalization is, its
            arguments varying along the normalization's batch axes bound
            by fresh locals; ``None`` when the value is not a
            normalization of a non-compositional family's law.
        """
        record = self.families.get(value.name)
        if record is None or value.name != "Normalize":
            return None
        (base,) = (argument for name, argument in value.arguments if name == "base")
        axes: list[tuple[Local, IndexTerm]] = []
        body = _reduced(base)
        while isinstance(body, Comprehension):
            axes.append((body.binder, body.extent))
            body = _reduced(body.body)
        while isinstance(body, LetValue):
            replacements: dict[Local, Value] = {}
            for binding in body.bindings:
                value_read = replace_locals(binding.value, replacements)
                if _atomic(value_read, axes):
                    replacements[binding.binder] = value_read
                    continue
                shared = self.lifted(
                    replace_locals(binding.value, replacements), binding.binder, axes
                )
                if shared is None:
                    return None
                bound, read = shared
                bindings.append(bound)
                replacements[binding.binder] = read
            body = _reduced(replace_locals(body.body, replacements))
        if not isinstance(body, DistributionValue):
            return None
        law = self.unit_law(body, axes, bindings, value.result_type)
        if law is None:
            return None
        return law.with_(
            plate=value.plate,
            result_type=value.result_type,
            origin=value.origin,
        )

    def unit_law(
        self,
        body: DistributionValue,
        axes: list[tuple[Local, IndexTerm]],
        bindings: list[tuple[Local, Value]],
        result_type: TypeExpr,
    ) -> DistributionValue | None:
        """A law of total mass one, its arguments lifted out of the axes.

        A family that is neither compositional nor a measure has a law of
        unit mass, and so does the pushforward of a law of unit mass
        through bijections. A measure family whose mass is linear in one of
        its parameters (its record's ``mass_parameter``) divided by its
        mass is the family with that parameter divided by its sum.

        Parameters
        ----------
        body : DistributionValue
            The law at one position of the axes.
        axes : list[tuple[Local, IndexTerm]]
            The normalization's batch axes, by binder.
        bindings : list[tuple[Local, Value]]
            The bindings the lifted arguments need, which this extends.
        result_type : TypeExpr
            The normalization's type, for an argument whose own type is
            not recorded.

        Returns
        -------
        DistributionValue | None
            The law, each argument read whole along the axes; ``None``
            when the law's mass is not known to be one or an argument
            does not lift.
        """
        if body.plate.batch or body.plate.event:
            return None
        parts = pushforward_parts(body, self.families)
        if parts is not None:
            base, links = parts
            lifted_base = self.unit_law(base, axes, bindings, result_type)
            if lifted_base is None:
                return None
            lifted_links: list[Value] = []
            for link in links:
                arguments = self.lifted_arguments(
                    link.arguments, axes, bindings, result_type
                )
                if arguments is None:
                    return None
                lifted_links.append(link.with_(arguments=arguments))
            base_name, chain_name = (name for name, _ in body.arguments)
            chain = dict(body.arguments)[chain_name]
            return body.with_(
                arguments=(
                    (base_name, lifted_base),
                    (
                        chain_name,
                        chain.with_(items=tuple(lifted_links))
                        if isinstance(chain, TupleValue)
                        else lifted_links[0],
                    ),
                )
            )
        family = self.families.get(body.name)
        if family is None or family.compositional:
            return None
        if family.measure:
            parameter = family.mass_parameter
            if parameter is None:
                return None
            body = _unit_mass(body, parameter)
            # The divided weights are bound once, as any lifted argument is,
            # so a target reads them as a name.
            weights = dict(body.arguments)[parameter]
            shared = self.lifted(
                weights,
                Local(name=f"{parameter}_mass", type=_type_of(weights) or result_type),
                axes,
            )
            if shared is None:
                return None
            bound, read = shared
            bindings.append(bound)
            body = body.with_(
                arguments=tuple(
                    (name, read if name == parameter else value)
                    for name, value in body.arguments
                )
            )
        arguments = self.lifted_arguments(body.arguments, axes, bindings, result_type)
        if arguments is None:
            return None
        return body.with_(arguments=arguments)

    def lifted_arguments(
        self,
        arguments: tuple[tuple[str, Value], ...],
        axes: list[tuple[Local, IndexTerm]],
        bindings: list[tuple[Local, Value]],
        result_type: TypeExpr,
    ) -> tuple[tuple[str, Value], ...] | None:
        """Arguments read whole along a normalization's axes.

        Parameters
        ----------
        arguments : tuple[tuple[str, Value], ...]
            The arguments at one position, by name.
        axes : list[tuple[Local, IndexTerm]]
            The batch axes, by binder.
        bindings : list[tuple[Local, Value]]
            The bindings the lifted arguments need, which this extends.
        result_type : TypeExpr
            The type for an argument whose own type is not recorded.

        Returns
        -------
        tuple[tuple[str, Value], ...] | None
            Each argument constant along the axes, a whole variable, or a
            fresh binding of its lift; ``None`` if one does not lift.
        """
        lifted: list[tuple[str, Value]] = []
        for name, argument in arguments:
            if not any(binder.name in free_local_names(argument) for binder, _ in axes):
                lifted.append((name, argument))
                continue
            whole = _whole(argument, axes)
            if whole is not None:
                lifted.append((name, whole))
                continue
            shared = self.lifted(
                argument,
                Local(name=f"{name}_law", type=_type_of(argument) or result_type),
                axes,
            )
            if shared is None:
                return None
            bound, _ = shared
            bindings.append(bound)
            lifted.append((name, Var(local=bound[0])))
        return tuple(lifted)

    def lifted(
        self, value: Value, binder: Local, axes: list[tuple[Local, IndexTerm]]
    ) -> tuple[tuple[Local, Value], Value] | None:
        """Bind a value once, over every batch axis when it reads one.

        Parameters
        ----------
        value : Value
            The value, which may read the axes' binders.
        binder : Local
            The local naming it, whose name stems the fresh local.
        axes : list[tuple[Local, IndexTerm]]
            The normalization's batch axes, outermost first.

        Returns
        -------
        tuple[tuple[Local, Value], Value] | None
            The fresh local and the value it binds, the comprehension of
            the value over every axis when it reads one; and the read of
            it at the axes' binders. ``None`` when the value records no
            type to lift.
        """
        element = _type_of(value) or binder.type
        if not any(item.name in free_local_names(value) for item, _ in axes):
            local = self.fresh(binder.name.lstrip("_") or "shared", element)
            return (local, value), Var(local=local)
        shape = tensor_shape(element)
        extents = tuple(extent for _, extent in axes)
        lifted_type = (
            tensor_type(element, extents)
            if shape is None
            else tensor_type(shape[0], (*extents, *shape[1]))
        )
        bound = value
        for position in reversed(range(len(axes))):
            item, extent = axes[position]
            inner_extents = extents[position:]
            bound = Comprehension(
                binder=item,
                extent=extent,
                body=bound,
                result_type=tensor_type(element, inner_extents)
                if shape is None
                else tensor_type(shape[0], (*inner_extents, *shape[1])),
            )
        local = self.fresh(binder.name.lstrip("_") or "shared", lifted_type)
        return (local, bound), _gathered(Var(local=local), axes, element)


def _unit_mass(body: DistributionValue, parameter: str) -> DistributionValue:
    """A measure divided by its mass, its mass linear in one parameter.

    The measure's total mass is homogeneous of degree one in
    ``parameter``, and it is the sum of that parameter's entries, so
    dividing the parameter by its sum gives the measure of unit mass.

    Parameters
    ----------
    body : DistributionValue
        The measure, at one position of the normalization's axes.
    parameter : str
        The parameter its mass is linear in.

    Returns
    -------
    DistributionValue
        The same family with ``parameter`` read as ``w / sum(w)``.

    Raises
    ------
    ValueError
        If the measure does not supply the parameter, or its argument
        records no type.
    """
    arguments = dict(body.arguments)
    if parameter not in arguments:
        raise ValueError(
            f"{body.name} states its mass in {parameter!r}, which the "
            "construction does not supply"
        )
    weights = arguments[parameter]
    weights_type = _type_of(weights)
    if weights_type is None:
        raise ValueError(f"{body.name}'s {parameter!r} records no type")
    divide = primitive("div_real")
    normalized = PrimitiveApplication(
        primitive=divide.id,
        name=divide.name,
        arguments=(
            weights,
            Reduction(operator="sum", value=weights, result_type=REAL),
        ),
        result_type=weights_type,
        origin=body.origin,
    )
    return body.with_(
        arguments=tuple(
            (name, normalized if name == parameter else value)
            for name, value in body.arguments
        )
    )


def _gathered(
    read: Value, axes: list[tuple[Local, IndexTerm]], element: TypeExpr
) -> Value:
    """A tensor over some axes read at each axis's binder.

    Parameters
    ----------
    read : Value
        The tensor, its leading axes the given ones in order.
    axes : list[tuple[Local, IndexTerm]]
        The axes, outermost first.
    element : TypeExpr
        The type of one entry.

    Returns
    -------
    Value
        The entry at the binders.
    """
    extents = [extent for _, extent in axes]
    shape = tensor_shape(element)
    for position, (binder, _) in enumerate(axes):
        remaining = tuple(extents[position + 1 :])
        if shape is not None:
            result_type = tensor_type(shape[0], (*remaining, *shape[1]))
        elif remaining:
            result_type = tensor_type(element, remaining)
        else:
            result_type = element
        read = Gather(value=read, index=Var(local=binder), result_type=result_type)
    return read


def _whole(value: Value, axes: list[tuple[Local, IndexTerm]]) -> Var | None:
    """The tensor a value reads at exactly the axes' binders, in order.

    Parameters
    ----------
    value : Value
        The value.
    axes : list[tuple[Local, IndexTerm]]
        The batch axes, outermost first.

    Returns
    -------
    Var | None
        The tensor ``t`` of a value ``t[i1]...[ik]`` whose indices are
        the axes' binders, else ``None``.
    """
    indices: list[Value] = []
    current: Value = value
    while isinstance(current, Gather):
        gather: Gather = current
        indices.insert(0, gather.index)
        current = gather.value
    if not isinstance(current, Var) or len(indices) != len(axes):
        return None
    if all(
        isinstance(index, Var) and index.local == binder
        for index, (binder, _) in zip(indices, axes, strict=True)
    ):
        return current
    return None


def _atomic(value: Value, axes: list[tuple[Local, IndexTerm]]) -> bool:
    """Whether a value is read in place rather than bound.

    Parameters
    ----------
    value : Value
        The value.
    axes : list[tuple[Local, IndexTerm]]
        The batch axes, outermost first.

    Returns
    -------
    bool
        Whether it is a variable, a literal, or a variable read at
        variables.
    """
    current: Value = value
    while isinstance(current, Gather):
        gather: Gather = current
        if not isinstance(gather.index, Var | LiteralValue):
            return False
        current = gather.value
    return isinstance(current, Var | LiteralValue)


def _reduced(value: Value) -> Value:
    """A value with a read of a comprehension at an index read in place.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    Value
        ``body[i := j]`` for ``Gather(Comprehension(i, n, body), j)``,
        else the value.
    """
    while isinstance(value, Gather) and isinstance(value.value, Comprehension):
        inner = value.value
        value = replace_locals(inner.body, {inner.binder: value.index})
    return value


def _is_term(item: QiecModel) -> bool:
    """Whether a model is a computation or value term the rewrite descends into.

    Parameters
    ----------
    item : QiecModel
        The model.

    Returns
    -------
    bool
        Whether it carries a term tag, as computations and values do.
    """
    return "tag" in type(item).__field_specs__


def _binder_names(term: QiecModel) -> set[str]:
    """Every local name a term binds or reads.

    Parameters
    ----------
    term : QiecModel
        The term.

    Returns
    -------
    set[str]
        The names.
    """
    found: set[str] = set()
    pending: list[object] = [term]
    while pending:
        item = pending.pop()
        if isinstance(item, Local):
            found.add(item.name)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return found


def resolve_laws(module: QiecModule) -> QiecModule:
    """Resolve the pure laws every program of a module draws from.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    QiecModule
        The module with each program body's draws from pure laws stated
        as draws from their family constructions; the module itself when
        no program draws from a law.
    """
    programs = program_computations(module)
    resolver = _Resolver(module)
    changed = False
    computations = []
    for computation in module.computations:
        if computation.id in programs:
            body = resolver.program(computation.body)
            if body != computation.body:
                changed = True
                computation = computation.with_(body=body)
        computations.append(computation)
    if not changed:
        return module
    return module.with_(computations=tuple(computations))


__all__ = ["resolve_laws"]
