"""Inlining pure computation calls, shared by the planner and the runtime.

A call of a pure computation (one that performs no effect, takes no
static arguments, and is a chain of pure bindings ending in a return)
can be replaced by the callee's body at the call's arguments. The
transpile planner states such a call as deterministic statements, and
the runtime compiler compiles it to let steps, so a program that calls
one is a `MonadicProgram` with gradients. Both read the call the same
way, through `pure_call_bindings`; `inline_pure_call` further spells
the result as let expressions in the compiled runtime's vocabulary.

This module holds the analysis and the value-to-expression reading it
needs, apart from the planner, so that the runtime compiler can use it
without importing the planner's elaboration machinery.
"""

from __future__ import annotations

import re

import torch
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping
from math import prod
from functools import cached_property
from typing import Literal, cast

from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec._models import QiecModel

from quivers.dsl.ast_nodes import TypeName
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprList,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprVar,
    LetFactorBinder,
)
from quivers.dsl.pure_builtins import PRIMITIVE_BUILTINS, PRIMITIVE_OPERATORS
from quivers.qiec.canonical import (
    TENSOR_CONSTRUCTOR,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.elimination import annotated_type, nodes
from quivers.qiec.discharge import (
    DischargeObstacle,
    DischargedModule,
    _discharged,
    _has_shared_state_calls,
    _shared_transition_operations,
    _Tables,
)
from quivers.qiec.identifiers import ComputationId, SourceOrigin
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import IMPLEMENTATIONS, primitive
from quivers.qiec.effects import EffectRequest
from quivers.qiec.loops import LoopRefused, compiled_type, loop_free_names
from quivers.qiec.serialization import dumps as serialized
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_computation,
    substitute_local,
)
from quivers.qiec.tabulation import reads
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    CallAddress,
    Case,
    Comprehension,
    Computation,
    ConstructorValue,
    DistributionValue,
    DirectedTreeLogPartition,
    DppLogProb,
    Gather,
    Handle,
    HandlerReturnAddress,
    If,
    IndexFold,
    IndexScan,
    InstanceAddress,
    KernelOptionValue,
    Lambda,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    Loop,
    ConditionalValue,
    NewInstance,
    Perform,
    PrimitiveApplication,
    Projection,
    Reduction,
    Resume,
    Return,
    Rowwise,
    StaticArgument,
    SumCase,
    SumInjection,
    TensorKernel,
    TensorValue,
    TupleValue,
    Value,
    Var,
    WeightSum,
    WithTraceAddresses,
)
from quivers.qiec.types import (
    COMPLEX,
    BOOL,
    INT,
    REAL,
    UNIT,
    FunctionType,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    product_type,
    render_static,
)
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._builtin_spellings import (
    NEUTRAL_TARGET,
    RUNTIME_TARGET,
    builtin_spelling,
    spell_builtin,
    spell_kernel,
)
from quivers.transpile._stan_measures import normal_interval_query
from quivers.transpile.ir import IRQiecValueExpr
from quivers.transpile.qiec_ir import IRQiecValue, _convert


#: The records of a value term a local's reads can sit in: every value
#: variant and the bindings of a ``LetValue``.
_VALUE_RECORDS: tuple[type, ...] = (
    *(item for item in Value.__value__.__args__ if isinstance(item, type)),
    LetBinding,
)

#: Fields of a term that hold types, effect rows, provenance, or static
#: scopes, which read no value local; a rewrite of locals skips them.
_STATIC_FIELDS: frozenset[str] = frozenset(
    {"result_type", "type", "motive", "origin", "effects", "telescope", "scope"}
)

#: Term records that hold no value at all, which a rewrite does not enter.
_STATIC_RECORDS: tuple[type, ...] = (Local,)

type _ValueTerm = (
    Value
    | LetBinding
    | str
    | int
    | float
    | bool
    | bytes
    | None
    | tuple[_ValueTerm, ...]
)
"""A value term or one of the parts a rewrite of its locals descends into."""


def replace_locals(value: Value, replacements: Mapping[Local, Value]) -> Value:
    """Replace the reads of some locals in a lowered value.

    Every part of the value is rewritten, record fields and the bodies of
    function values included. The replaced locals are fresh binders the
    lowering introduced, so no binder inside ``value`` can capture a
    replacement's free locals.

    Parameters
    ----------
    value : Value
        The lowered value.
    replacements : Mapping[Local, Value]
        The value each local's reads become.

    Returns
    -------
    Value
        ``value`` with every ``Var`` of a replaced local substituted.
    """

    def rewrite(term: _ValueTerm) -> _ValueTerm:
        """Replace each variable the replacements name, sharing unchanged terms.

        Parameters
        ----------
        term : _ValueTerm
            The term.

        Returns
        -------
        _ValueTerm
            The rewritten term, the input itself where nothing changed.
        """
        if isinstance(term, Var):
            return replacements.get(term.local, term)
        if isinstance(term, tuple):
            items = tuple(rewrite(item) for item in term)
            if any(new is not old for new, old in zip(items, term, strict=True)):
                return items
            return term
        if isinstance(term, QiecModel) and not isinstance(term, _STATIC_RECORDS):
            record = cast("Value | LetBinding", term)
            changes: dict[str, _ValueTerm] = {}
            for name in type(record).__field_specs__:
                if name in _STATIC_FIELDS:
                    continue
                current = getattr(record, name)
                if isinstance(current, tuple | QiecModel):
                    rewritten = rewrite(current)
                    if rewritten is not current:
                        changes[name] = rewritten
            return record.with_(**changes) if changes else record
        return term

    return cast(Value, rewrite(value))


#: The internal let function the compiled runtime evaluates a family's
#: log density with: ``$log_prob("Family", value, "parameter", argument,
#: ...)``. The ``$`` keeps it apart from every function a source can
#: call.
LOG_PROB_CALL = "$log_prob"
LOG_MASS_CALL = "$log_mass"
DISTRIBUTION_CALL = "$distribution"
CONDITIONAL_CALL = "$conditional"
APPLY_CALL = "$apply"
#: The internal let function the compiled runtime runs a pure loop with:
#: ``$index_fold(extent, initial, state -> index -> next, collect)``,
#: where ``collect`` is 1 to stack the states after every step and 0 to
#: keep the last.
INDEX_FOLD_CALL = "$index_fold"
#: The internal let function the compiled runtime runs a compiled loop
#: with: ``$loop(term, extent, a0, a1, ...)``, where ``term`` is the
#: serialized loop, compiled once to torch code by
#: `quivers.qiec.loops`, and ``a0, a1, ...`` are the locals it reads.
LOOP_CALL = "$loop"
#: The internal let function the compiled runtime computes a compiled
#: value with: ``$value(term, a0, a1, ...)``, where ``term`` is the
#: serialized value, compiled once to torch code by
#: `quivers.qiec.loops.compile_value`, and ``a0, a1, ...`` are the locals
#: it reads.
VALUE_CALL = "$value"
#: The internal let function the compiled runtime builds a compiled
#: function value with: ``$function(term, a0, a1, ...)``, where ``term`` is
#: the serialized lambda and ``a0, a1, ...`` are the locals it captures.
FUNCTION_CALL = "$function"
#: The internal let function the compiled runtime builds a data value
#: with: ``$data(term, o0, o1, ...)``, where ``term`` is the serialized
#: checked data value, which names its constructor or summand and its
#: type, and ``o0, o1, ...`` are its operands (`data_operands`).
DATA_CALL = "$data"

DataValue = ConstructorValue | SumInjection
"""A data value of the erased core: a constructor applied to its fields, or
an element of a positional sum, which erasure keeps (a record and a variant
are erased to these). Each is a fixed tag over operands computed in the
model body."""


def data_operands(value: DataValue) -> tuple[Value, ...]:
    """The operands of a data value, in the order ``$data`` takes them.

    Parameters
    ----------
    value : DataValue
        The checked data value.

    Returns
    -------
    tuple[Value, ...]
        A constructor's fields, or a summand's element.
    """
    if isinstance(value, ConstructorValue):
        return value.fields
    return (value.payload,)


#: Primitives that are conversions the target's arithmetic performs on
#: its own, so they read back as their operand.
_TRANSPARENT: frozenset[str] = frozenset({"int_to_real", "as_weight", "weight_value"})

#: The conversions of a Boolean to a number, as the values ``select``
#: takes where the Boolean holds and where it does not.
_BOOL_CONVERSIONS: dict[str, tuple[LetExprLiteral, LetExprLiteral]] = {
    "bool_to_real": (LetExprLiteral(value=1.0), LetExprLiteral(value=0.0)),
    "bool_to_int": (
        LetExprLiteral(value=1.0, integral=True),
        LetExprLiteral(value=0.0, integral=True),
    ),
}

#: The conversions up the numeric tower whose builtin reads every part:
#: a real as a complex number is ``complex`` of it and a zero imaginary
#: part, which each target spells at the builtin's full arity.
_TOWER_CONVERSIONS: dict[str, tuple[str, tuple[LetExprLiteral, ...]]] = {
    "real_to_complex": ("complex", (LetExprLiteral(value=0.0),)),
}

#: Targets whose arithmetic keeps two integers integral: Stan's `/`
#: truncates `int / int`, and a torch integer tensor stays one under `+`
#: and `*`, which a Pyro distribution refuses as a parameter. On them a
#: conversion to real is not transparent, so `int_to_real(x)` reads back
#: as `1.0 * x`, which is the same number and a real.
_INTEGRAL_ARITHMETIC_TARGETS: frozenset[str] = frozenset(
    {"stan", "pyro", RUNTIME_TARGET}
)

#: Targets whose arithmetic does not promote an integer operand to a
#: real one: TensorFlow refuses a product of a float and an int tensor.
#: On them a conversion to real reads back as an explicit `real(x)`.
_STRICT_DTYPE_TARGETS: frozenset[str] = frozenset({"edward2"})

#: Integer division and remainder truncate toward zero. Stan and the
#: compiled runtime know the operand types when evaluating their operators.
#: Other renderers receive explicit calls to preserve the selected semantics.
_TRUNCATING_OPERATORS: frozenset[str] = frozenset({"stan", RUNTIME_TARGET})
_TRUNCATING_CALLS: dict[str, str] = {"div_int": "quot", "mod_int": "rem"}

#: Unary primitives the expression language writes as operators.
_UNARY_OPERATORS: dict[str, Literal["-", "not"]] = {
    "neg_int": "-",
    "neg_real": "-",
    "not": "not",
}


#: The value terms a plan walks into when reading a pair's components
#: back: every variant of `Value`, as one runtime tuple.
_VALUE_TYPES: tuple[type, ...] = tuple(
    item for item in Value.__value__.__args__ if isinstance(item, type)
)


def unrolled_loop(value: IndexFold | IndexScan) -> Value:
    """A pure loop at a literal extent as one binding per step.

    A plan states a program as straight-line target statements, which
    have no loop form, so a loop a program reads becomes a statement per
    intermediate state. Each step reads the state before it by name, so
    the statements grow linearly in the extent.

    Parameters
    ----------
    value : IndexFold | IndexScan
        The loop; its extent is an index literal.

    Returns
    -------
    Value
        A ``LetValue`` binding the initial state (unless it is a local or
        a literal) and the state after every step but a fold's last, whose
        body is that last step for a fold and the stacked states for a
        scan.

    Raises
    ------
    TypeError
        If the extent is not a literal natural number.
    """
    if not (
        isinstance(value.extent, IndexLiteral) and isinstance(value.extent.value, int)
    ):
        raise TypeError("only a loop at a literal extent unrolls")
    state, index = value.binders
    bindings: list[LetBinding] = []
    current: Value = value.initial
    if not isinstance(current, Var | LiteralValue):
        start = Local(name=f"{state.name}_0", type=state.type)
        bindings.append(LetBinding(binder=start, value=current))
        current = Var(local=start)
    scan = isinstance(value, IndexScan)
    states: list[Value] = []
    for position in range(value.extent.value):
        step = replace_locals(
            value.body,
            {state: current, index: LiteralValue(value=position, type=INT)},
        )
        if not scan and position == value.extent.value - 1:
            # The last state of a fold is the value itself.
            current = step
            break
        following = Local(name=f"{state.name}_{position + 1}", type=state.type)
        bindings.append(LetBinding(binder=following, value=step))
        current = Var(local=following)
        states.append(current)
    body = (
        TensorValue(items=tuple(states), result_type=value.result_type)
        if scan
        else current
    )
    if not bindings:
        return body
    return LetValue(bindings=tuple(bindings), body=body, result_type=value.result_type)


class _LetFloater:
    """Hoist the bindings of every :class:`LetValue` in a value to the front.

    A plan states a program as a sequence of target statements, and the
    target expression vocabulary has no binding form, so a value's
    shared intermediates become statements of their own ahead of the
    statement that reads them. Each binding is hoisted once, under a
    fresh name the targets accept, so a term that reads a binding many
    times keeps its size on every target. A binding inside a
    comprehension reads the comprehension's index, so it is hoisted as
    the comprehension of its value over the same axis and each read
    becomes that tensor at the index.

    A plan's statements have no loop form, so a plan floater unrolls each
    loop at a literal extent into a binding per step; the compiled runtime
    runs a loop as one call and keeps it.

    Parameters
    ----------
    occupied : set[str]
        Every name the program already uses, which no hoisted binding
        may take.
    unroll_loops : bool
        Whether a loop at a literal extent becomes a binding per step.
    """

    def __init__(self, occupied: set[str], *, unroll_loops: bool = True) -> None:
        self.occupied = occupied
        self.unroll_loops = unroll_loops

    def fresh(self, name: str) -> str:
        """A name no statement of the program uses yet.

        Parameters
        ----------
        name : str
            The binder's name in the checked term.

        Returns
        -------
        str
            The name without its leading underscores, which several
            targets reject, suffixed until it is unused.
        """
        base = name.lstrip("_") or "shared"
        candidate = base
        suffix = 0
        while candidate in self.occupied:
            suffix += 1
            candidate = f"{base}_{suffix}"
        self.occupied.add(candidate)
        return candidate

    def computation(
        self, first: Computation
    ) -> tuple[tuple[LetBinding, ...], Computation]:
        """Hoist the bindings out of the values a statement reads.

        Parameters
        ----------
        first : Computation
            The computation one program statement performs.

        Returns
        -------
        tuple[tuple[LetBinding, ...], Computation]
            The hoisted bindings in evaluation order, and the
            computation reading them by name. A computation other than
            a return, a request, or a call is returned unchanged.
        """
        if isinstance(first, Return):
            bindings, value = self.value(first.value, {})
            return bindings, Return(value=value)
        if isinstance(first, Perform):
            bindings, arguments = self.values(first.request.arguments, {})
            return bindings, Perform(request=first.request.with_(arguments=arguments))
        if isinstance(first, Call):
            bindings, arguments = self.values(first.arguments, {})
            return bindings, first.with_(arguments=arguments)
        return (), first

    def values(
        self, items: tuple[Value, ...], renamed: dict[Local, Value]
    ) -> tuple[tuple[LetBinding, ...], tuple[Value, ...]]:
        """Hoist the bindings out of several values in order.

        Parameters
        ----------
        items : tuple[Value, ...]
            The values.
        renamed : dict[Local, Value]
            The term each local bound by an enclosing hoisted binding is
            read through once hoisted.

        Returns
        -------
        tuple[tuple[LetBinding, ...], tuple[Value, ...]]
            The hoisted bindings, and the values reading them.
        """
        hoisted: list[LetBinding] = []
        results: list[Value] = []
        for item in items:
            bindings, result = self.value(item, renamed)
            hoisted.extend(bindings)
            results.append(result)
        return tuple(hoisted), tuple(results)

    def value(
        self, value: Value, renamed: dict[Local, Value]
    ) -> tuple[tuple[LetBinding, ...], Value]:
        """Hoist the bindings out of one value.

        Parameters
        ----------
        value : Value
            The value.
        renamed : dict[Local, Value]
            The term each local bound by an enclosing hoisted binding is
            read through once hoisted.

        Returns
        -------
        tuple[tuple[LetBinding, ...], Value]
            The hoisted bindings in evaluation order, each reading only
            program names and earlier hoisted bindings, and the value
            with no ``LetValue`` left in it.
        """
        if isinstance(value, Var):
            return (), renamed.get(value.local, value)
        if isinstance(value, LetValue):
            hoisted: list[LetBinding] = []
            scope = dict(renamed)
            for binding in value.bindings:
                inner, bound = self.value(binding.value, scope)
                hoisted.extend(inner)
                if not _held(binding.binder.type):
                    # A distribution, a product, and a unit are not values a
                    # deterministic program site holds, so they are kept at
                    # their consumers, which read a product's components.
                    scope[binding.binder] = bound
                    continue
                local = Local(
                    name=self.fresh(binding.binder.name), type=binding.binder.type
                )
                hoisted.append(LetBinding(binder=local, value=bound))
                scope[binding.binder] = Var(local=local)
            inner, body = self.value(value.body, scope)
            return (*hoisted, *inner), body
        if (
            self.unroll_loops
            and isinstance(value, IndexFold | IndexScan)
            and isinstance(value.extent, IndexLiteral)
        ):
            return self.value(unrolled_loop(value), renamed)
        if isinstance(value, IndexFold | IndexScan):
            # A kept loop's step reads its own binders, so its bindings
            # stay inside it; only the initial state's are hoisted.
            inner, initial = self.value(value.initial, renamed)
            return inner, value.with_(
                initial=initial, body=replace_locals(value.body, renamed)
            )
        if isinstance(value, Lambda) and isinstance(value.body, Return):
            # A kernel's function operand reads its own binder, so its
            # bindings stay inside it, as a kept loop's step's do.
            return (), value.with_(
                body=value.body.with_(value=replace_locals(value.body.value, renamed))
            )
        if isinstance(value, Projection):
            inner, source = self.value(value.value, renamed)
            return inner, _component(source, value.position, value.result_type)
        if isinstance(value, ConditionalValue):
            condition_bindings, condition = self.value(value.condition, renamed)
            branches = {}
            for field in ("then", "otherwise"):
                inner, branch = self.value(getattr(value, field), renamed)
                branches[field] = (
                    LetValue(bindings=inner, body=branch, result_type=value.result_type)
                    if inner
                    else branch
                )
            return condition_bindings, value.with_(condition=condition, **branches)
        if isinstance(value, Comprehension):
            inner, body = self.value(value.body, renamed)
            if not inner:
                return (), value.with_(body=body)
            return self._stacked(value, inner, body)
        changes: dict[
            str, Value | tuple[Value, ...] | tuple[tuple[str, Value], ...]
        ] = {}
        hoisted = []
        for field_name in type(value).__field_specs__:
            current = getattr(value, field_name)
            if isinstance(current, _VALUE_TYPES):
                inner, result = self.value(cast(Value, current), renamed)
                hoisted.extend(inner)
                changes[field_name] = result
            elif isinstance(current, tuple) and current:
                if all(isinstance(item, _VALUE_TYPES) for item in current):
                    inner, results = self.values(
                        cast(tuple[Value, ...], current), renamed
                    )
                    hoisted.extend(inner)
                    changes[field_name] = results
                elif all(
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[1], _VALUE_TYPES)
                    for item in current
                ):
                    pairs: list[tuple[str, Value]] = []
                    for name, item in cast(tuple[tuple[str, Value], ...], current):
                        inner, result = self.value(item, renamed)
                        hoisted.extend(inner)
                        pairs.append((name, result))
                    changes[field_name] = tuple(pairs)
        return tuple(hoisted), value.with_(**changes) if changes else value

    def _stacked(
        self,
        value: Comprehension,
        hoisted: tuple[LetBinding, ...],
        body: Value,
    ) -> tuple[tuple[LetBinding, ...], Value]:
        """Hoist a comprehension body's bindings over the comprehension's axis.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        hoisted : tuple[LetBinding, ...]
            The bindings hoisted out of its body, which may read its
            index.
        body : Value
            The body reading them.

        Returns
        -------
        tuple[tuple[LetBinding, ...], Value]
            One binding per hoisted binding, holding the comprehension of
            its value over the axis where the value reads the index and
            the value itself where it does not, and the comprehension
            whose body reads each stacked one at the index.
        """
        index = Var(local=value.binder)
        stacked: dict[Local, Value] = {}
        lifted: list[LetBinding] = []
        for binding in hoisted:
            _, bound = self.value(binding.value, stacked)
            if value.binder.name not in free_local_names(bound):
                # A binding that reads neither the index nor a binding
                # stacked over it is the same at every index, so it is
                # hoisted as it stands.
                lifted.append(LetBinding(binder=binding.binder, value=bound))
                continue
            element = binding.binder.type
            split = tensor_shape(element)
            tensor = (
                tensor_type(element, (value.extent,))
                if split is None
                else tensor_type(split[0], (value.extent, *split[1]))
            )
            local = Local(name=binding.binder.name, type=tensor)
            lifted.append(
                LetBinding(
                    binder=local,
                    value=Comprehension(
                        binder=value.binder,
                        extent=value.extent,
                        body=bound,
                        result_type=tensor,
                    ),
                )
            )
            stacked[binding.binder] = Gather(
                value=Var(local=local), index=index, result_type=element
            )
        _, body = self.value(body, stacked)
        return tuple(lifted), value.with_(body=body)


def _held(type_: TypeExpr) -> bool:
    """Whether a deterministic program site holds a value of a type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        False for a sampleable, a product, and a unit, which no let step or
        target statement names.
    """
    if sampled_element(type_) is not None or type_ == UNIT:
        return False
    if not isinstance(type_, TypeApplication):
        return True
    return _components_of(type_) is None


def _components_of(type_: TypeExpr) -> tuple[TypeExpr, ...] | None:
    """The components of a product type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[TypeExpr, ...] | None
        The components, or ``None`` when the type is no product.
    """
    if not isinstance(type_, TypeApplication) or not type_.arguments:
        return None
    components = tuple(
        item
        for item in type_.arguments
        if isinstance(item, TypeApplication | TypeVariable | FunctionType)
    )
    if (
        len(components) != len(type_.arguments)
        or type_.constructor.id != product_type(*components).constructor.id
    ):
        return None
    return components


def expanded(value: Value, type_: TypeExpr) -> Value:
    """A value with the components of a product stated one by one.

    Parameters
    ----------
    value : Value
        The value.
    type_ : TypeExpr
        Its type.

    Returns
    -------
    Value
        A tuple of the components, each expanded in turn, when the type is a
        product, and otherwise the value itself.
    """
    components = _components_of(type_)
    if components is None:
        return value
    return TupleValue(
        items=tuple(
            expanded(_component(value, position, component), component)
            for position, component in enumerate(components)
        ),
        result_type=type_,
    )


def _component(value: Value, position: int, type_: TypeExpr) -> Value:
    """A component of a product value.

    Parameters
    ----------
    value : Value
        The product.
    position : int
        The component's position.
    type_ : TypeExpr
        The component's type.

    Returns
    -------
    Value
        The component itself where the product is built in place, under the
        conditionals and bindings around it, and otherwise the projection.
    """
    if isinstance(value, TupleValue):
        return value.items[position]
    if isinstance(value, ConditionalValue):
        return _select(
            value.condition,
            _component(value.then, position, type_),
            _component(value.otherwise, position, type_),
            type_,
            _COMPONENT_ORIGIN,
        )
    if isinstance(value, LetValue):
        return value.with_(
            body=_component(value.body, position, type_), result_type=type_
        )
    return Projection(value=value, position=position, result_type=type_)


#: The origin of a choice between the components of two products.
_COMPONENT_ORIGIN = SourceOrigin(
    module="component",
    structural_path=("component",),
    role="primitive",
    source_protocol="qiec-lowering",
)


def _local_names(term: Computation) -> set[str]:
    """Every local name a checked term binds or reads.

    Parameters
    ----------
    term : Computation
        The computation, whose values and records are walked in turn.

    Returns
    -------
    set[str]
        The names.
    """
    found: set[str] = set()
    pending: list[Hashable] = [term]
    while pending:
        item = pending.pop()
        if isinstance(item, Local):
            found.add(item.name)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return found


def _axis_name_of(extent: IndexTerm, cards: dict[str, int]) -> str:
    """The object an extent names.

    Parameters
    ----------
    extent : IndexTerm
        The extent.
    cards : dict[str, int]
        The object cardinalities.

    Returns
    -------
    str
        The first object with that cardinality, or the extent rendered.
    """
    if isinstance(extent, IndexLiteral):
        for name, size in cards.items():
            if size == extent.value:
                return name
    if isinstance(extent, IndexVariable):
        return extent.name
    return render_static(extent)


def _row_reduction(value: Value) -> tuple[str, Value] | None:
    """A reduction along a tensor's last axis, as the operator and tensor.

    The elaboration writes ``sum(x)`` over a tensor of rank two or
    more as a comprehension over the leading axes of the reduction of
    each row; the wire form is the call itself.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    tuple[str, Value] | None
        The operator and the tensor reduced, or ``None`` when the
        value is not such a comprehension.
    """
    if not isinstance(value, Comprehension):
        return None
    body = value.body
    inner = _row_reduction(body)
    if inner is not None:
        operator, reduced = inner
    elif isinstance(body, Reduction):
        operator, reduced = body.operator, body.value
    else:
        return None
    if (
        isinstance(reduced, Gather)
        and isinstance(reduced.index, Var)
        and reduced.index.local == value.binder
    ):
        return operator, reduced.value
    return None


def _log_prob_call(
    density: LogDensity,
    cards: dict[str, int],
    program: str,
    *,
    families: Mapping[str, DistributionFamily] = FAMILIES,
) -> LetExprNode:
    """A family's log density at a value, as the compiled runtime reads it.

    Parameters
    ----------
    density : LogDensity
        The log density.
    cards : dict[str, int]
        The object cardinalities.
    program : str
        The program the value belongs to, for diagnostics.

    Returns
    -------
    LetExprNode
        Raw checked distribution construction, response, and retained batch
        rank, shared with measure-mass queries.

    Raises
    ------
    UnsupportedConstruct
        If the density is not of a family construction.
    """
    return LetExprCall(
        func=LOG_PROB_CALL,
        args=(
            _expression(
                density.sampleable, cards, RUNTIME_TARGET, program, families=families
            ),
            _expression(
                density.value, cards, RUNTIME_TARGET, program, families=families
            ),
            LetExprLiteral(value=len(density.batch), integral=True),
        ),
    )


def _kernel_option(
    value: KernelOptionValue, cards: dict[str, int], target: str, program: str
) -> LetExprNode:
    """A tensor kernel's static option as a literal argument.

    Parameters
    ----------
    value : KernelOptionValue
        The option's value.
    cards : dict[str, int]
        The extents of the program's named index variables.
    target : str
        The transpile target, for a refusal.
    program : str
        The program's name, for a refusal.

    Returns
    -------
    LetExprNode
        A Boolean, string, or numeric literal; an index term evaluated to
        its extent.

    Raises
    ------
    UnsupportedConstruct
        If an index option is not determined by the program's extents.
    """
    if isinstance(value, bool):
        return LetExprBool(value=value)
    if isinstance(value, str):
        return LetExprString(value=value)
    if isinstance(value, int):
        return LetExprLiteral(value=value, integral=True)
    if isinstance(value, float):
        return LetExprLiteral(value=value)

    def extent(size: IndexTerm) -> int:
        if isinstance(size, IndexLiteral) and isinstance(size.value, int):
            return size.value
        if isinstance(size, IndexVariable) and size.name in cards:
            return cards[size.name]
        if isinstance(size, IndexSum):
            return size.constant + sum(extent(term) for term in size.terms)
        if isinstance(size, IndexProduct):
            return prod(extent(factor) for factor in size.factors)
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"qiec:kernel-option:{render_static(size)}:{program}"]
        )

    return LetExprLiteral(value=extent(value), integral=True)


#: The targets whose renderers spell a fold or scan as the host library's
#: own loop primitive (``jax.lax.scan``, ``pytensor.scan``, ``tf.scan``, a
#: Python loop over PyTorch tensors), so a plan keeps the loop whole rather
#: than unrolling it.
NATIVE_LOOP_TARGETS: frozenset[str] = frozenset({"edward2", "numpyro", "pymc", "pyro"})


def _host_binders(value: IndexFold | IndexScan) -> IndexFold | IndexScan:
    """A loop whose binders are renamed to identifiers of a host language.

    Parameters
    ----------
    value : IndexFold | IndexScan
        The loop.

    Returns
    -------
    IndexFold | IndexScan
        The same loop with each binder's name made a host identifier
        (every character outside letters, digits and ``_`` replaced by
        ``_``), its reads in the step renamed with it.
    """
    renamed = tuple(
        binder.with_(name=re.sub(r"\W", "_", binder.name)) for binder in value.binders
    )
    if renamed == value.binders:
        return value
    body = replace_locals(
        value.body,
        {
            binder: Var(local=new)
            for binder, new in zip(value.binders, renamed, strict=True)
        },
    )
    return value.with_(binders=renamed, body=body)


def _index_fold_call(
    value: IndexFold | IndexScan,
    cards: dict[str, int],
    target: str,
    program: str,
    families: Mapping[str, DistributionFamily],
) -> LetExprCall:
    """A loop as the ``$index_fold`` call a renderer spells as a loop.

    Parameters
    ----------
    value : IndexFold | IndexScan
        The loop, at a literal extent.
    cards : dict[str, int]
        The cardinality of each named axis.
    target : str
        The target the expression is for.
    program : str
        The program, for diagnostics.
    families : Mapping[str, DistributionFamily]
        The distribution families in scope.

    Returns
    -------
    LetExprCall
        ``$index_fold(extent, initial, state -> index -> next, collect)``.

    Raises
    ------
    UnsupportedConstruct
        If the extent is not a literal.
    """
    if not (
        isinstance(value.extent, IndexLiteral) and isinstance(value.extent.value, int)
    ):
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"qiec:expression:{type(value).__name__}:{program}"]
        )
    state, index = value.binders
    return LetExprCall(
        func=INDEX_FOLD_CALL,
        args=(
            LetExprLiteral(value=value.extent.value, integral=True),
            _expression(value.initial, cards, target, program, families=families),
            LetExprLambda(
                param=state.name,
                body=LetExprLambda(
                    param=index.name,
                    body=_expression(
                        value.body, cards, target, program, families=families
                    ),
                ),
            ),
            LetExprLiteral(
                value=1 if isinstance(value, IndexScan) else 0, integral=True
            ),
        ),
    )


def _expression(
    value: Value,
    cards: dict[str, int],
    target: str,
    program: str,
    *,
    families: Mapping[str, DistributionFamily] = FAMILIES,
) -> LetExprNode:
    """A pure value as a let expression.

    Parameters
    ----------
    value : Value
        The value.
    cards : dict[str, int]
        The object cardinalities, which name a comprehension's axis.
    target : str
        The transpile target, for diagnostics.
    program : str
        The program the value belongs to, for diagnostics.

    Returns
    -------
    LetExprNode
        The expression the renderers translate.

    Raises
    ------
    UnsupportedConstruct
        If the value has no expression form.
    """
    if isinstance(value, Var):
        return LetExprVar(name=value.local.name)
    if isinstance(value, LiteralValue):
        if isinstance(value.value, bool):
            if target == RUNTIME_TARGET:
                return LetExprBool(value=value.value)
            return LetExprLiteral(value=int(value.value), integral=True)
        if isinstance(value.value, int | float):
            return LetExprLiteral(
                value=value.value, integral=isinstance(value.value, int)
            )
        if isinstance(value.value, str):
            return LetExprString(value=value.value)
    if isinstance(value, PrimitiveApplication):
        if primitive(value.name).capability == "probability":
            return LetExprCall(
                func=value.name,
                args=tuple(
                    _expression(argument, cards, target, program, families=families)
                    for argument in value.arguments
                ),
            )
        if value.name in {"observation_weight", "scale_weight"}:
            if target == RUNTIME_TARGET:
                return LetExprCall(
                    func=value.name,
                    args=tuple(
                        _expression(argument, cards, target, program, families=families)
                        for argument in value.arguments
                    ),
                )
            # These checked weight operations retain canonical runtime
            # semantics; they are not unchecked target math-library calls.
            return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
        if target == "pymc" and value.name in {"eq_string", "ne_string"}:
            # PyTensor comparisons accept only tensor carriers. The checked
            # string primitive compares the host strings directly.
            return LetExprCall(
                func=value.name,
                args=tuple(
                    _expression(argument, cards, target, program, families=families)
                    for argument in value.arguments
                ),
            )
        if value.name == "int_to_real" and target in _INTEGRAL_ARITHMETIC_TARGETS:
            return LetExprBinOp(
                op="*",
                left=LetExprLiteral(value=1.0),
                right=_expression(
                    value.arguments[0], cards, target, program, families=families
                ),
            )
        if value.name == "int_to_real" and target in _STRICT_DTYPE_TARGETS:
            return LetExprCall(
                func="real",
                args=(
                    _expression(
                        value.arguments[0], cards, target, program, families=families
                    ),
                ),
            )
        if value.name in _TRANSPARENT:
            return _expression(
                value.arguments[0], cards, target, program, families=families
            )
        truncating = _TRUNCATING_CALLS.get(value.name)
        if truncating is not None and target not in _TRUNCATING_OPERATORS:
            return LetExprCall(
                func=truncating,
                args=tuple(
                    _expression(argument, cards, target, program, families=families)
                    for argument in value.arguments
                ),
            )
        operator = PRIMITIVE_OPERATORS.get(value.name)
        if operator is not None and len(value.arguments) == 2:
            left, right = value.arguments
            return LetExprBinOp(
                op=operator,
                left=_expression(left, cards, target, program, families=families),
                right=_expression(right, cards, target, program, families=families),
            )
        unary = _UNARY_OPERATORS.get(value.name)
        if unary is not None and len(value.arguments) == 1:
            return LetExprUnaryOp(
                op=unary,
                operand=_expression(
                    value.arguments[0], cards, target, program, families=families
                ),
            )
        if value.name in _BOOL_CONVERSIONS:
            # A Boolean read as a number is one where it holds and zero
            # elsewhere: the conditional value every target spells.
            one, zero = _BOOL_CONVERSIONS[value.name]
            return spell_builtin(
                target,
                "select",
                (
                    _expression(
                        value.arguments[0], cards, target, program, families=families
                    ),
                    one,
                    zero,
                ),
            )
        if value.name in _TOWER_CONVERSIONS:
            builtin, rest = _TOWER_CONVERSIONS[value.name]
            return spell_builtin(
                target,
                builtin,
                (
                    _expression(
                        value.arguments[0], cards, target, program, families=families
                    ),
                    *rest,
                ),
            )
        builtin = PRIMITIVE_BUILTINS.get(value.name)
        if builtin is not None:
            return spell_builtin(
                target,
                builtin,
                tuple(
                    _expression(argument, cards, target, program, families=families)
                    for argument in value.arguments
                ),
            )
    if isinstance(value, Gather):
        array = _expression(value.value, cards, target, program, families=families)
        index = _expression(value.index, cards, target, program, families=families)
        if isinstance(array, LetExprIndex):
            # Nested gathers read back as one multi-index subscript.
            return LetExprIndex(array=array.array, indices=(*array.indices, index))
        return LetExprIndex(array=array, indices=(index,))
    if isinstance(value, TensorValue):
        return LetExprList(
            items=tuple(
                _expression(item, cards, target, program, families=families)
                for item in value.items
            )
        )
    if isinstance(value, TupleValue) and target == RUNTIME_TARGET:
        return LetExprTuple(
            items=tuple(
                _expression(item, cards, target, program, families=families)
                for item in value.items
            )
        )
    if isinstance(value, Reduction):
        return LetExprCall(
            func=value.operator,
            args=(_expression(value.value, cards, target, program, families=families),),
        )
    if isinstance(value, DirectedTreeLogPartition) and target == RUNTIME_TARGET:
        return LetExprCall(
            func="directed_tree_log_partition",
            args=tuple(
                _expression(argument, cards, target, program, families=families)
                for argument in (value.scores, value.root, value.mask)
            ),
        )
    if isinstance(value, DppLogProb) and target == RUNTIME_TARGET:
        return LetExprCall(
            func="dpp_log_prob",
            args=tuple(
                _expression(argument, cards, target, program, families=families)
                for argument in (value.features, value.membership)
            ),
        )
    rowwise = _row_reduction(value)
    if rowwise is not None:
        operator, reduced = rowwise
        return LetExprCall(
            func=operator,
            args=(_expression(reduced, cards, target, program, families=families),),
        )
    if isinstance(value, Rowwise):
        return LetExprCall(
            func=value.operator,
            args=(_expression(value.value, cards, target, program, families=families),),
        )
    if (
        isinstance(value, TensorKernel)
        and TENSOR_KERNELS[value.kernel].identity
        and target not in (RUNTIME_TARGET, NEUTRAL_TARGET)
    ):
        # A kernel that leaves every entry where it is renders as its
        # operand on every target.
        (operand,) = value.arguments
        return _expression(operand, cards, target, program, families=families)
    if isinstance(value, TensorKernel):
        # The kernel's declaration settles the target before any operand
        # or option is spelled, so a refusal names the kernel.
        builtin_spelling(target, value.kernel, len(value.arguments))
        options = tuple(
            (option.name, _kernel_option(option.value, cards, target, program))
            for option in value.options
        )
        operands = tuple(
            _kernel_function(argument, cards, target, program, families)
            if isinstance(argument, Lambda)
            else _expression(argument, cards, target, program, families=families)
            for argument in value.arguments
        )
        if target not in (RUNTIME_TARGET, NEUTRAL_TARGET):
            return spell_kernel(
                target,
                value.kernel,
                operands,
                dict(options),
                tuple(_tensor_rank(argument) for argument in value.arguments),
                tuple(_holds_complex(argument) for argument in value.arguments),
            )
        return LetExprCall(
            func=value.kernel,
            args=(*operands, *(node for _, node in options)),
            arg_names=(
                ("",) * len(operands) + tuple(name for name, _ in options)
                if options
                else ()
            ),
        )
    if (
        isinstance(value, Comprehension)
        and target == RUNTIME_TARGET
        and compiled_type(value.result_type)
        and _reads_compiled_types(value)
    ):
        return _compiled_call(VALUE_CALL, value)
    if isinstance(value, Comprehension):
        axis = _axis_name_of(value.extent, cards)
        binder = LetFactorBinder(var=value.binder.name, index=TypeName(name=axis))
        body = _expression(value.body, cards, target, program, families=families)
        if isinstance(body, LetExprFactor) and body.body is not None:
            # Nested comprehensions read back as one factor over
            # every binder.
            return LetExprFactor(binders=(binder, *body.binders), body=body.body)
        return LetExprFactor(binders=(binder,), body=body)
    if isinstance(value, WeightSum):
        return LetExprCall(
            func="sum",
            args=(_expression(value.value, cards, target, program, families=families),),
        )
    if isinstance(value, DistributionValue) and target == RUNTIME_TARGET:
        from quivers.qiec.canonical import sampled_element, tensor_shape

        element = sampled_element(value.result_type)
        split = tensor_shape(element) if element is not None else None
        family = families.get(value.name)
        if family is None:
            # A family the module declares is built by its member
            # computations, which a let expression cannot run.
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"qiec:declared-family:{value.name}:{program}"]
            )
        rank = family.event_rank
        dimensions = () if split is None or not rank else split[1][-rank:]

        def extent(size: IndexTerm) -> int:
            if isinstance(size, IndexLiteral) and isinstance(size.value, int):
                return size.value
            if isinstance(size, IndexVariable) and size.name in cards:
                return cards[size.name]
            if isinstance(size, IndexSum):
                return size.constant + sum(extent(term) for term in size.terms)
            if isinstance(size, IndexProduct):
                return prod(extent(factor) for factor in size.factors)
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"qiec:measure-shape:{render_static(size)}:{program}"]
            )

        event = tuple(extent(size) for size in dimensions)
        plate = tuple(
            extent(axis.size) for axis in (*value.plate.batch, *value.plate.event)
        )
        arguments: list[LetExprNode] = [
            LetExprString(value=value.name),
            LetExprList(
                items=tuple(LetExprLiteral(value=size, integral=True) for size in event)
            ),
            LetExprList(
                items=tuple(LetExprLiteral(value=size, integral=True) for size in plate)
            ),
        ]
        for name, argument in value.arguments:
            arguments.extend(
                (
                    LetExprString(value=name),
                    _expression(argument, cards, target, program, families=families),
                )
            )
        return LetExprCall(func=DISTRIBUTION_CALL, args=tuple(arguments))
    if isinstance(value, LetValue):
        if target != RUNTIME_TARGET:
            return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
        result = _expression(value.body, cards, target, program, families=families)
        for binding in reversed(value.bindings):
            result = LetExprCall(
                func=APPLY_CALL,
                args=(
                    LetExprLambda(param=binding.binder.name, body=result),
                    _expression(
                        binding.value, cards, target, program, families=families
                    ),
                ),
            )
        return result
    if isinstance(value, IndexFold | IndexScan):
        if target in NATIVE_LOOP_TARGETS:
            return _index_fold_call(
                _host_binders(value), cards, target, program, families
            )
        if target != RUNTIME_TARGET:
            return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
        if not (
            isinstance(value.extent, IndexLiteral)
            and isinstance(value.extent.value, int)
        ):
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:expression:{type(value).__name__}:{program}"],
            )
        try:
            free = loop_free_names(value)
        except LoopRefused:
            free = None
        if free is not None:
            return LetExprCall(
                func=LOOP_CALL,
                args=(
                    LetExprString(value=serialized(value)),
                    LetExprLiteral(value=value.extent.value, integral=True),
                    *(LetExprVar(name=name) for name in free),
                ),
            )
        return _index_fold_call(value, cards, target, program, families)
    if isinstance(value, ConditionalValue):
        if target == RUNTIME_TARGET:
            return LetExprCall(
                func=CONDITIONAL_CALL,
                args=tuple(
                    _expression(item, cards, target, program, families=families)
                    for item in (value.condition, value.then, value.otherwise)
                ),
            )
        return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
    if isinstance(value, LogMass) and target == RUNTIME_TARGET:
        call = LetExprCall(
            func=LOG_MASS_CALL,
            args=(
                _expression(
                    value.sampleable, cards, target, program, families=families
                ),
                LetExprLiteral(value=len(value.batch), integral=True),
            ),
        )
        return call
    if isinstance(value, LogMass | LogDensity) and target == "stan":
        expression = normal_interval_query(
            value,
            lambda argument: _expression(
                argument, cards, target, program, families=families
            ),
        )
        if expression is not None:
            return expression
    if isinstance(value, LogMass):
        return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
    if isinstance(value, LogDensity) and target == RUNTIME_TARGET:
        return _log_prob_call(value, cards, program, families=families)
    if isinstance(value, LogDensity):
        raise UnsupportedConstruct(
            f"qvr-{target}",
            [f"qiec:expression:log_density:{program}"],
        )
    if isinstance(value, DataValue) and target == RUNTIME_TARGET:
        # The compiled runtime holds a data value as the checked machine
        # does, its operands computed as the model body's values.
        return LetExprCall(
            func=DATA_CALL,
            args=(
                LetExprString(value=serialized(value)),
                *(
                    _expression(operand, cards, target, program, families=families)
                    for operand in data_operands(value)
                ),
            ),
        )
    if isinstance(value, ConstructorValue | TupleValue):
        # A constructor value and a tuple reach a callee through the target's
        # QIEC runtime; their fields are values of the model body.
        return IRQiecValueExpr(value=cast(IRQiecValue, _convert(value)))
    if isinstance(value, Projection):
        # A component of a product, as the source subscripts a tuple.
        return LetExprIndex(
            array=_expression(value.value, cards, target, program, families=families),
            indices=(LetExprLiteral(value=value.position, integral=True),),
        )
    raise UnsupportedConstruct(
        f"qvr-{target}",
        [f"qiec:expression:{type(value).__name__}:{program}"],
    )


class CallNotLowered(Exception):
    """A call the analysis does not lower to bindings, and why.

    Parameters
    ----------
    reason : str
        What in the callee stops the lowering, as a clause completing
        "the call ...".
    effects : bool
        Whether the obstacle is that the callee makes requests, which
        the compiled runtime may still run as steps of the program.
    """

    def __init__(self, reason: str, *, effects: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.effects = effects


class Callees:
    """The computations a program's calls are lowered from.

    Their handlers are discharged, so a call of a computation that handles
    the effects it requests is lowered as a call of any other.

    Parameters
    ----------
    discharged : DischargedModule
        The module holding the computations.
    source : QiecModule
        The original graph, for a bounded inline alternative to shared state calls.
    """

    def __init__(self, discharged: DischargedModule, source: QiecModule) -> None:
        self.discharged = discharged
        self._source = source
        self._computations = {
            item.name: item for item in discharged.module.computations
        }
        companion_owners = {
            row.computation
            for row in discharged.rewrites
            if row.method == "recursive-state"
        }
        self._state_owners = {
            item.id: item for item in source.computations if item.id in companion_owners
        }
        self._inline: dict[ComputationId, NamedComputation | DischargeObstacle] = {}

    @cached_property
    def _source_tables(self) -> _Tables:
        """Index the original checked source for the ordinary discharger."""
        return _Tables(self._source)

    def for_inlining(self, callee: NamedComputation) -> NamedComputation:
        """Use the ordinary bounded stage when a compact graph would be unfolded.

        A backend with a call representation can still use the compact graph.
        This expression route uses the same statement and step caps as the
        source discharger before it constructs any inlined value.

        Parameters
        ----------
        callee : NamedComputation
            The computation selected from the discharge graph.

        Returns
        -------
        NamedComputation
            The checked body to inline.

        Raises
        ------
        CallNotLowered
            If the original shared state installation exceeds ordinary discharge.
        """
        original = self._state_owners.get(callee.id)
        if original is None:
            return callee
        bounded = self._inline.get(callee.id)
        if bounded is None:
            tables = self._source_tables
            bounded = (
                _discharged(original, tables)
                if _has_shared_state_calls(original, tables)
                or _shared_transition_operations(original, tables)
                else callee
            )
            self._inline[callee.id] = bounded
        if isinstance(bounded, DischargeObstacle):
            raise CallNotLowered(_discharge_reason(original, bounded))
        return bounded

    def __contains__(self, name: str) -> bool:
        """Whether the module has a computation of a name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            True when it does.
        """
        return name in self._computations

    def get(self, name: str) -> NamedComputation | None:
        """The computation of a name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        NamedComputation or None
            The computation, its handlers discharged, or ``None`` when the
            module has none of the name.
        """
        return self._computations.get(name)

    def performer(self, request: EffectRequest, owner: NamedComputation) -> str:
        """Where a request a call reaches is written.

        Parameters
        ----------
        request : EffectRequest
            The request.
        owner : NamedComputation
            The computation that makes it.

        Returns
        -------
        str
            The computation, and the handler clause when one makes it.
        """
        clause = self.discharged.requester(request)
        if clause is None:
            return f"`{owner.name}`"
        return f"`{owner.name}`, from {clause}"


def origin_line(term: object) -> str:
    """The source line a term records, as a parenthetical.

    Parameters
    ----------
    term : object
        A checked term, whose fields are searched for a
        [`SourceOrigin`][quivers.qiec.SourceOrigin] in order.

    Returns
    -------
    str
        `` (line N)`` for the first origin with a line, else empty.
    """
    found = _first_origin(term)
    if found is None or not found.line:
        return ""
    return f" (line {found.line})"


def _first_origin(term: object) -> SourceOrigin | None:
    """The first source origin with a line that a term records.

    Parameters
    ----------
    term : object
        A checked term, whose fields are searched breadth first.

    Returns
    -------
    SourceOrigin | None
        The origin, or ``None`` when the term records none with a line.
    """
    pending: list[object] = [term]
    while pending:
        item = pending.pop(0)
        if isinstance(item, SourceOrigin):
            if item.line:
                return item
            continue
        if isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return None


def free_local_names(value: Value) -> set[str]:
    """The names of the locals a value reads.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    set[str]
        The name of every variable in it, binders' own reads included.
    """
    found: set[str] = set()
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Var):
            found.add(item.local.name)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return found


def _bound_names(term: Computation | Value) -> set[str]:
    """The names a term binds: its sequencing, let, loop, function and comprehension binders.

    Parameters
    ----------
    term : Computation | Value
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
        if isinstance(item, Bind | LetBinding | Comprehension):
            found.add(item.binder.name)
        elif isinstance(item, IndexFold | IndexScan | Loop):
            found.update(binder.name for binder in item.binders)
        elif isinstance(item, Lambda):
            found.add(item.parameter.name)
        if isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return found


def settled(value: Value) -> Value:
    """A value, computed where integers and flags known in place fix it.

    An element of a finite type is held as its ordinal, so a branch on an
    element known where it is analyzed is a comparison of known integers.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    Value
        The literal, when the value applies total primitives, or a division
        by a nonzero integer, to literals of ``Int`` and ``Bool``; otherwise
        the value itself.
    """
    if not isinstance(value, PrimitiveApplication) or value.result_type not in (
        INT,
        BOOL,
    ):
        return value
    arguments = tuple(settled(argument) for argument in value.arguments)
    known = [
        argument.value
        for argument in arguments
        if isinstance(argument, LiteralValue)
        and argument.type in (INT, BOOL)
        and isinstance(argument.value, int)
    ]
    if len(known) != len(arguments):
        return value
    divides = value.name in ("div_int", "mod_int") and known[1] != 0
    if not (primitive(value.name).total or divides):
        return value
    computed = IMPLEMENTATIONS[value.name](
        NumberDomain(), *(torch.tensor(item) for item in known)
    )
    if not isinstance(computed, torch.Tensor):
        return value
    number = computed.item()
    return LiteralValue(
        value=bool(number) if value.result_type == BOOL else int(number),
        type=value.result_type,
    )


def _total_value(value: Value) -> bool:
    """Prove eager evaluation safe using the closed primitive domain contracts.

    Parameters
    ----------
    value : Value
        Checked pure expression, including any sequential local bindings.

    Returns
    -------
    bool
        True only when every operation is certified total. Distribution
        construction, queries, indexing and unproved operations remain lazy.
    """
    if isinstance(value, Var | LiteralValue):
        return True
    if isinstance(value, PrimitiveApplication):
        return primitive(value.name).total and all(
            _total_value(argument) for argument in value.arguments
        )
    if isinstance(value, LetValue):
        return all(
            _total_value(binding.value) for binding in value.bindings
        ) and _total_value(value.body)
    if isinstance(value, ConditionalValue):
        return all(
            _total_value(branch)
            for branch in (value.condition, value.then, value.otherwise)
        )
    return False


def _select(
    condition: Value,
    then: Value,
    otherwise: Value,
    result_type: TypeExpr,
    origin: SourceOrigin,
) -> Value:
    """Retain scalar control flow when both computation branches are pure.

    Parameters
    ----------
    condition : Value
        The condition.
    then : Value
        The value where it holds.
    otherwise : Value
        The value where it does not.
    result_type : TypeExpr
        The type both branches return.
    origin : SourceOrigin
        The conditional's source location.

    Returns
    -------
    Value
        A total numeric select when both branches have a domain proof;
        otherwise a lazy conditional at the common checked result type.
    """
    if result_type in (REAL, INT) and _total_value(then) and _total_value(otherwise):
        signature = primitive("select_real" if result_type == REAL else "select_int")
        return PrimitiveApplication(
            primitive=signature.id,
            name=signature.name,
            arguments=(condition, then, otherwise),
            result_type=result_type,
            origin=origin,
        )
    return ConditionalValue(
        condition=condition, then=then, otherwise=otherwise, result_type=result_type
    )


def inline_call(
    callee: NamedComputation,
    arguments: tuple[Value, ...],
    result_type: TypeExpr,
    computations: Callees,
    active: tuple[str, ...] = (),
    static_arguments: tuple[StaticArgument, ...] = (),
) -> Value:
    """A pure computation's call as one value, its calls inlined in turn.

    The body is read at the arguments: a parameter whose argument is a
    variable, a literal, or a function value is read in place, unless a
    binder of the body has a name the argument reads, and any other
    argument is bound first. A pure computation the body calls is
    inlined the same way, its static arguments substituted into its
    body; an application of a function value the body knows is the
    function's body at the argument; a loop whose step is pure is the
    fold or scan of that step's value; and an ``if`` between pure
    branches is ``select`` of its branches.

    Parameters
    ----------
    callee : NamedComputation
        The computation called.
    arguments : tuple[Value, ...]
        The call's arguments, one per parameter.
    result_type : TypeExpr
        The type of the call's result.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose this call, outermost
        first, which the call may not reenter.
    static_arguments : tuple[StaticArgument, ...]
        The call's static arguments, one per binder of the callee's
        telescope.

    Returns
    -------
    Value
        The body's value: a [`LetValue`][quivers.qiec.LetValue] of the
        bound arguments and the body's bindings around the returned
        value, or the returned value alone when nothing is bound.

    Raises
    ------
    CallNotLowered
        If the static arguments do not instantiate the callee's
        telescope, the callee is reentered, makes a request (``effects``
        set), installs a handler that is not discharged, branches with
        ``case``, applies a function value it does not know, or chooses
        with ``if`` between values ``select`` cannot.
    """
    if callee.name in active:
        raise CallNotLowered(recursion_reason((*active, callee.name)))
    if len(arguments) != len(callee.parameters):
        raise CallNotLowered(
            f"passes {len(arguments)} argument(s) to `{callee.name}`, which "
            f"takes {len(callee.parameters)}"
        )
    if callee.type.effects.entries:
        raise CallNotLowered(
            f"calls `{callee.name}`, which makes requests", effects=True
        )
    callee = computations.for_inlining(callee)
    parameters = callee.parameters
    body_term = callee.body
    if callee.telescope or static_arguments:
        try:
            substitution = instantiate_telescope(callee.telescope, static_arguments)
        except (TypeError, ValueError) as error:
            raise CallNotLowered(
                f"passes static arguments to `{callee.name}` that do not "
                f"instantiate its telescope: {error}"
            ) from error
        parameters = tuple(
            substitute_local(parameter, substitution) for parameter in parameters
        )
        body_term = substitute_computation(body_term, substitution)
    captured = _bound_names(body_term) | {parameter.name for parameter in parameters}
    taken = set(captured)
    for argument in arguments:
        taken |= free_local_names(argument)
    replaced: dict[Local, Value] = {}
    fields: list[LetBinding] = []
    bindings: list[LetBinding] = []
    for parameter, argument in zip(parameters, arguments, strict=True):
        if isinstance(argument, Var | LiteralValue) and not (
            free_local_names(argument) & (captured - {parameter.name})
        ):
            replaced[parameter] = argument
        elif _is_closure(argument):
            # A function value, or a closure's constructor, is read where
            # the body applies or analyzes it; the names it reads must not
            # be rebound around it.
            bound = {argument.parameter.name} if isinstance(argument, Lambda) else set()
            if free_local_names(argument) & captured - bound:
                raise CallNotLowered(
                    f"passes `{callee.name}` a function that reads a name "
                    f"`{callee.name}` rebinds"
                )
            replaced[parameter] = argument
        elif (
            held := _held_data(argument, parameter.name, fields, lambda: taken)
        ) is not None:
            # A data value is known by its tag where the body takes it
            # apart; what its fields compute is bound before the parameters.
            replaced[parameter] = held
        else:
            bindings.append(LetBinding(binder=parameter, value=argument))
    bindings = [*fields, *bindings]
    body = computation_value(
        body_term, replaced, result_type, callee, computations, (*active, callee.name)
    )
    if not bindings:
        return body
    return LetValue(bindings=tuple(bindings), body=body, result_type=result_type)


def computation_value(
    term: Computation,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """A pure computation term as one value.

    Parameters
    ----------
    term : Computation
        A chain of binds whose steps return pure values, call pure
        computations, branch with ``if`` between pure computations, or
        take apart with ``case`` a constructor or an injection into a sum
        known where the term is analyzed.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for.
    result_type : TypeExpr
        The type of the term's result.
    owner : NamedComputation
        The computation whose body holds the term, for diagnostics.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the term, the owner last.

    Returns
    -------
    Value
        The term's value, a [`LetValue`][quivers.qiec.LetValue] when it
        binds anything.

    Raises
    ------
    CallNotLowered
        If the term makes a request (``effects`` set), reenters a
        computation, installs a handler that is not discharged, branches
        with ``case`` on a value whose tag is chosen at run time, or
        chooses between computations with unsupported effects.
    """
    bindings: list[LetBinding] = []
    scope = dict(replaced)
    node = term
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
        value = _step_value(first, scope, node.binder.type, owner, computations, active)
        if isinstance(value, LiteralValue) and value.type in (INT, BOOL):
            # A known position or flag decides the branches the rest of the
            # body takes on it, so it is read in place.
            scope[node.binder] = value
            node = node.then
            continue
        known = _known_function(value)
        held = (
            _held_data(
                value,
                node.binder.name,
                bindings,
                lambda rest=node.then: _bound_names(rest) | _read_names(scope),
            )
            if known is None
            else None
        )
        if held is not None:
            # A step whose value is a data value is known by its tag where
            # the rest of the body takes it apart: the binder stands for the
            # value, after the bindings its fields read.
            scope[node.binder] = held
        elif known is None:
            bindings.append(LetBinding(binder=node.binder, value=value))
        else:
            # A step whose value is a function value is known where the
            # rest of the body applies it or passes it on: the binder
            # stands for the function, after the bindings it reads.
            prefix, function = known
            prefix, function = _hoisted(
                prefix, function, node.binder.name, bindings, node.then
            )
            if free_local_names(function) & _bound_names(node.then):
                raise CallNotLowered(
                    f"binds a function value in `{owner.name}` that reads a "
                    f"name the rest of the body rebinds"
                )
            bindings.extend(prefix)
            scope[node.binder] = function
        node = node.then
    result = _step_value(node, scope, result_type, owner, computations, active)
    if not bindings:
        return result
    return LetValue(bindings=tuple(bindings), body=result, result_type=result_type)


def _hoisted(
    prefix: tuple[LetBinding, ...],
    function: Value,
    owner: str,
    bindings: list[LetBinding],
    rest: Computation | Value,
) -> tuple[tuple[LetBinding, ...], Value]:
    """A known function's bindings renamed apart before they are hoisted.

    Two closures made by one computation bind its parameters under the
    same locals; hoisted side by side, the second's bindings would shadow
    the first's, and the first would read the second's captures. Each
    hoisted binder is renamed to a name no binding so far, no binding of
    the rest of the body, and no name the function reads takes.

    Parameters
    ----------
    prefix : tuple[LetBinding, ...]
        The bindings the function reads, outermost first.
    function : Value
        The function.
    owner : str
        The name of the binder the function is bound to, which the fresh
        names carry.
    bindings : list[LetBinding]
        The bindings hoisted so far.
    rest : Computation | Value
        The rest of the body.

    Returns
    -------
    tuple[tuple[LetBinding, ...], Value]
        The renamed bindings and the function reading them.
    """
    taken = {binding.binder.name for binding in bindings} | _bound_names(rest)
    taken |= free_local_names(function)
    for binding in prefix:
        taken |= free_local_names(binding.value)
    renames: dict[Local, Value] = {}
    renamed: list[LetBinding] = []
    for binding in prefix:
        base = f"{binding.binder.name}__{owner}"
        name = base
        serial = 0
        while name in taken:
            serial += 1
            name = f"{base}_{serial}"
        taken.add(name)
        fresh = Local(name=name, type=binding.binder.type)
        renamed.append(
            LetBinding(binder=fresh, value=replace_locals(binding.value, renames))
        )
        renames[binding.binder] = Var(local=fresh)
    return tuple(renamed), replace_locals(function, renames)


def _tensor_rank(value: Value) -> int | None:
    """The number of axes of a value's stated tensor type.

    Parameters
    ----------
    value : Value
        A kernel operand.

    Returns
    -------
    int | None
        The rank: a tensor's number of dimensions, and none for a number
        or another applied type that is not a tensor; ``None`` when the
        value states no type, or a tensor whose shape is not literal.
    """
    stated = annotated_type(value)
    if not isinstance(stated, TypeApplication):
        return None
    if stated.constructor != TENSOR_CONSTRUCTOR:
        return 0
    shape = tensor_shape(stated)
    return None if shape is None else len(shape[1])


def _holds_complex(value: Value) -> bool:
    """Whether a value's stated type holds complex numbers.

    Parameters
    ----------
    value : Value
        A kernel operand.

    Returns
    -------
    bool
        True for a complex number or a tensor of them.
    """
    stated = annotated_type(value)
    if stated == COMPLEX:
        return True
    if isinstance(stated, TypeApplication) and stated.constructor == TENSOR_CONSTRUCTOR:
        # The tensor constructor's first argument is the element type.
        return stated.arguments[0] == COMPLEX
    return False


def _is_static(value: Value) -> bool:
    """Whether a value is known where it is read, so it may be read in place.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        True for a variable, a literal, a function value, and a
        constructor whose fields are such values (as a closure is, its
        fields the locals it captures).
    """
    if isinstance(value, Var | LiteralValue | Lambda):
        return True
    if isinstance(value, ConstructorValue):
        return all(_is_static(field) for field in value.fields)
    return False


def _is_closure(value: Value) -> bool:
    """Whether a value is a function known up to choices made at run time.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        True for a function value, a constructor whose fields are known
        in place (a closure after closure conversion), and bindings or a
        conditional around such values: every function the value may be
        is known, and which one is chosen by the conditionals.
    """
    if isinstance(value, Lambda):
        return True
    if isinstance(value, ConstructorValue):
        return _is_static(value)
    if isinstance(value, LetValue):
        return _is_closure(value.body)
    if isinstance(value, ConditionalValue):
        return _is_closure(value.then) and _is_closure(value.otherwise)
    return False


def _held_data(
    value: Value,
    name: str,
    bindings: list[LetBinding],
    taken: Callable[[], Collection[str]],
) -> Value | None:
    """A data value held by its tag, what its fields compute bound before it.

    A data value is a constructor, an injection into a sum, or a tuple
    holding one. It is read wherever its tag is needed, so each field that
    is not a literal or itself a data value is bound once, to a name the
    scope that reads the value does not use.

    Parameters
    ----------
    value : Value
        The value.
    name : str
        The name it is bound to, which the names made here extend.
    bindings : list[LetBinding]
        The bindings made so far, to which those of the fields are added.
    taken : Callable[[], Collection[str]]
        The names the reading scope uses, asked for only when the value is
        a data value, since finding them reads the whole scope.

    Returns
    -------
    Value | None
        The value reading the bound names, or ``None`` when it is not a
        data value, or a field states no type to bind it at.
    """
    prefix: list[LetBinding] = []
    inner = value
    while not _is_data(inner):
        if isinstance(inner, LetValue):
            prefix.extend(inner.bindings)
            inner = inner.body
            continue
        projected = _projected(inner) if isinstance(inner, Projection) else None
        if projected is None:
            return None
        inner = projected
    if any(annotated_type(field) is None for field in _data_fields(inner)):
        return None
    used = set(taken()) | free_local_names(inner)
    used.update(binding.binder.name for binding in bindings)
    renames: dict[Local, Value] = {}
    for binding in prefix:
        used |= free_local_names(binding.value)
    for binding in prefix:
        fresh = Local(
            name=_fresh_name(f"{binding.binder.name}__{name}", used),
            type=binding.binder.type,
        )
        bindings.append(
            LetBinding(binder=fresh, value=replace_locals(binding.value, renames))
        )
        renames[binding.binder] = Var(local=fresh)

    def read(part: Value, path: str) -> Value:
        if isinstance(part, ConstructorValue):
            return part.with_(
                fields=tuple(
                    read(field, f"{path}_{position}")
                    for position, field in enumerate(part.fields)
                )
            )
        if isinstance(part, SumInjection):
            return part.with_(payload=read(part.payload, f"{path}_{part.position}"))
        if isinstance(part, TupleValue) and _is_data(part):
            return part.with_(
                items=tuple(
                    read(item, f"{path}_{position}")
                    for position, item in enumerate(part.items)
                )
            )
        if isinstance(part, LiteralValue) or (
            isinstance(part, Lambda) and not free_local_names(part)
        ):
            return part
        stated = annotated_type(part)
        assert stated is not None
        binder = Local(name=_fresh_name(path, used), type=stated)
        bindings.append(LetBinding(binder=binder, value=part))
        return Var(local=binder)

    return read(replace_locals(inner, renames), name)


def _is_data(value: Value) -> bool:
    """Whether a value is a constructor, an injection, or a tuple holding one.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        Whether its tag, or an item's, is known where it is read.
    """
    if isinstance(value, ConstructorValue | SumInjection):
        return True
    return isinstance(value, TupleValue) and any(_is_data(item) for item in value.items)


def _data_fields(value: Value) -> Iterator[Value]:
    """The fields of a data value that are not data values themselves.

    Parameters
    ----------
    value : Value
        A data value, or a field of one.

    Yields
    ------
    Value
        Each such field, at any depth.
    """
    if not _is_data(value):
        yield value
    elif isinstance(value, ConstructorValue):
        for field in value.fields:
            yield from _data_fields(field)
    elif isinstance(value, SumInjection):
        yield from _data_fields(value.payload)
    elif isinstance(value, TupleValue):
        for item in value.items:
            yield from _data_fields(item)


def _fresh_name(base: str, used: set[str]) -> str:
    """A name not in use, recorded as used.

    Parameters
    ----------
    base : str
        The name to extend.
    used : set[str]
        The names in use, to which the result is added.

    Returns
    -------
    str
        ``base``, or ``base`` with the first serial that makes it unused.
    """
    name = base
    serial = 0
    while name in used:
        serial += 1
        name = f"{base}_{serial}"
    used.add(name)
    return name


def _read_names(scope: Mapping[Local, Value]) -> set[str]:
    """The names the values of a scope read.

    Parameters
    ----------
    scope : Mapping[Local, Value]
        The value each local stands for.

    Returns
    -------
    set[str]
        Every free local name of a value, and every local's own name.
    """
    names = {local.name for local in scope}
    for value in scope.values():
        names |= free_local_names(value)
    return names


def _known_function(value: Value) -> tuple[tuple[LetBinding, ...], Value] | None:
    """A step's value as the bindings it makes around a known function.

    Parameters
    ----------
    value : Value
        The value of a step.

    Returns
    -------
    tuple[tuple[LetBinding, ...], Value] | None
        The bindings, outermost first, and the closure they surround (see
        `_is_closure`), or a tuple carrying closures whose other items
        are bound among the bindings (see `_carries_function`); ``None``
        when the value is neither.
    """
    prefix: list[LetBinding] = []
    while isinstance(value, LetValue):
        prefix.extend(value.bindings)
        value = value.body
    if _is_closure(value):
        return tuple(prefix), value
    if isinstance(value, TupleValue) and any(
        _carries_function(item) for item in value.items
    ):
        # A tuple that carries a function, as a record of functions does
        # after elimination: its other items are bound first, so the
        # tuple is known item by item where it is projected.
        items: list[Value] = []
        for position, item in enumerate(value.items):
            if _carries_function(item) or _is_static(item):
                items.append(item)
                continue
            stated = annotated_type(item)
            if stated is None:
                return None
            binder = Local(name=f"item{position}", type=stated)
            prefix.append(LetBinding(binder=binder, value=item))
            items.append(Var(local=binder))
        return tuple(prefix), TupleValue(
            items=tuple(items), result_type=value.result_type
        )
    return None


def _carries_function(value: Value) -> bool:
    """Whether a value is a function, or a tuple holding one, known in place.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        True for a closure (see `_is_closure`) and for a tuple whose items
        are closures, such tuples, or values known in place, at least one
        of them carrying a function.
    """
    if _is_closure(value):
        return True
    if isinstance(value, TupleValue):
        return any(_carries_function(item) for item in value.items) and all(
            _carries_function(item) or _is_static(item) for item in value.items
        )
    return False


def _case_value(
    term: Case | SumCase,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """A ``case`` on a value whose tag is known where it is analyzed, reduced.

    The value is a constructor of a family, or an element of a positional
    sum at its position.

    Parameters
    ----------
    term : Case | SumCase
        The case analysis.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for; the
        scrutinee must read as a constructor, or as an injection into a
        sum, through it.
    result_type : TypeExpr
        The type of the case's result.
    owner : NamedComputation
        The computation whose body holds the case.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the case, the owner last.

    Returns
    -------
    Value
        The selected branch's value, its fields read as the constructor's,
        or its binder as the injection's payload.

    Raises
    ------
    CallNotLowered
        If the scrutinee is not a constructor or an injection known where
        it is analyzed (a value whose tag is chosen at run time), or no
        branch matches it, or the selected branch cannot be read as a value.
    """
    return _analyzed(
        replace_locals(term.scrutinee, replaced),
        term,
        replaced,
        result_type,
        owner,
        computations,
        active,
    )


def _analyzed(
    scrutinee: Value,
    term: Case | SumCase,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """A ``case`` on a closure, distributed over the closure's choices.

    A conditional between closures is analyzed in each branch, under the
    same condition, and bindings around a closure stay around its
    analysis; the conditional of the result is lazy, as the one it
    replaces, so only the chosen branch runs.

    Parameters
    ----------
    scrutinee : Value
        The value analyzed, its locals read through ``replaced``.
    term : Case | SumCase
        The case analysis.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for.
    result_type : TypeExpr
        The type of the case's result.
    owner : NamedComputation
        The computation whose body holds the case.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the case, the owner last.

    Returns
    -------
    Value
        The analysis's value.

    Raises
    ------
    CallNotLowered
        As `_case_value` does.
    """
    if isinstance(scrutinee, LetValue):
        return LetValue(
            bindings=scrutinee.bindings,
            body=_analyzed(
                scrutinee.body, term, replaced, result_type, owner, computations, active
            ),
            result_type=result_type,
        )
    if isinstance(scrutinee, ConditionalValue):
        return ConditionalValue(
            condition=scrutinee.condition,
            then=_analyzed(
                scrutinee.then, term, replaced, result_type, owner, computations, active
            ),
            otherwise=_analyzed(
                scrutinee.otherwise,
                term,
                replaced,
                result_type,
                owner,
                computations,
                active,
            ),
            result_type=result_type,
        )
    if isinstance(scrutinee, Projection):
        projected = _projected(scrutinee)
        if projected is not None:
            return _analyzed(
                projected, term, replaced, result_type, owner, computations, active
            )
    if isinstance(term, SumCase):
        return _summand_value(
            scrutinee, term, replaced, result_type, owner, computations, active
        )
    if not isinstance(scrutinee, ConstructorValue):
        raise CallNotLowered(
            f"branches on a family value with `case` in `{owner.name}`"
            f"{origin_line(term)}; the compiled runtime lowers only an `if` "
            f"whose branches are pure, as `select`, and a `case` on a "
            f"constructor known where it is analyzed"
        )
    matching = [
        branch
        for branch in term.branches
        if branch.constructor == scrutinee.constructor
    ]
    if not matching and term.otherwise is not None:
        return computation_value(
            term.otherwise, replaced, result_type, owner, computations, active
        )
    if not matching:
        raise CallNotLowered(
            f"branches with `case` in `{owner.name}`{origin_line(term)} on a "
            f"constructor no branch matches"
        )
    branch = matching[0]
    if branch.static_arguments != scrutinee.static_arguments:
        raise CallNotLowered(
            f"branches with `case` in `{owner.name}`{origin_line(term)} on a "
            f"constructor whose static arguments the branch rebinds"
        )
    scope = dict(replaced)
    bindings: list[LetBinding] = []
    _read_fields(
        tuple(zip(branch.fields, scrutinee.fields, strict=True)),
        branch.body,
        scope,
        bindings,
    )
    body = computation_value(
        branch.body, scope, result_type, owner, computations, active
    )
    if not bindings:
        return body
    return LetValue(bindings=tuple(bindings), body=body, result_type=result_type)


def _summand_value(
    scrutinee: Value,
    term: SumCase,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """A ``case`` on an injection into a sum known where it is analyzed.

    The branch at the injection's position is taken, its binder read as
    the injection's payload.

    Parameters
    ----------
    scrutinee : Value
        The value analyzed, its locals read through ``replaced``.
    term : SumCase
        The case analysis, one branch per summand.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for.
    result_type : TypeExpr
        The type of the case's result.
    owner : NamedComputation
        The computation whose body holds the case.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the case, the owner last.

    Returns
    -------
    Value
        The selected branch's value.

    Raises
    ------
    CallNotLowered
        If the scrutinee is not an injection known where it is analyzed,
        so its summand is chosen at run time, or the selected branch
        cannot be read as a value.
    """
    if not isinstance(scrutinee, SumInjection):
        raise CallNotLowered(
            f"branches on an element of a positional sum with `case` in "
            f"`{owner.name}`{origin_line(term)}, whose summand is chosen at "
            f"run time; the compiled runtime lowers a `case` on a sum only on "
            f"an injection known where it is analyzed, since each branch reads "
            f"its summand's element at that summand's type and the branches "
            f"cannot be chosen between by `select`"
        )
    branch = term.branches[scrutinee.position]
    scope = dict(replaced)
    bindings: list[LetBinding] = []
    _read_fields(((branch.binder, scrutinee.payload),), branch.body, scope, bindings)
    body = computation_value(
        branch.body, scope, result_type, owner, computations, active
    )
    if not bindings:
        return body
    return LetValue(bindings=tuple(bindings), body=body, result_type=result_type)


def _read_fields(
    fields: tuple[tuple[Local, Value], ...],
    body: Computation,
    scope: dict[Local, Value],
    bindings: list[LetBinding],
) -> None:
    """Read the fields a branch binds as the analyzed value's.

    A field known in place is read in place, a data value by its tag, and
    any other field is bound to its local.

    Parameters
    ----------
    fields : tuple[tuple[Local, Value], ...]
        Each local the branch binds and the value it stands for.
    body : Computation
        The branch's body.
    scope : dict[Local, Value]
        The value each local read so far stands for, extended in place.
    bindings : list[LetBinding]
        The bindings around the body, extended in place.
    """
    captured = _bound_names(body)
    taken = captured | _read_names(scope) | {local.name for local, _ in fields}
    for _, field in fields:
        taken |= free_local_names(field)
    stated: list[LetBinding] = []
    for local, field in fields:
        if _is_static(field) and not (free_local_names(field) & captured):
            scope[local] = field
        elif (
            held := _held_data(field, local.name, bindings, lambda: taken)
        ) is not None:
            scope[local] = held
        else:
            stated.append(LetBinding(binder=local, value=field))
    bindings.extend(stated)


def _projected(value: Projection) -> Value | None:
    """A projection of a tuple known in place, reduced to its item.

    Parameters
    ----------
    value : Projection
        The projection.

    Returns
    -------
    Value | None
        The item, through any bindings and conditionals around the tuple,
        or ``None`` when the projected value is not such a tuple.
    """
    inner = value.value
    if isinstance(inner, Projection):
        reduced = _projected(inner)
        if reduced is None:
            return None
        inner = reduced
    if isinstance(inner, TupleValue):
        return inner.items[value.position]
    if isinstance(inner, LetValue):
        body = _projected(
            Projection(
                value=inner.body, position=value.position, result_type=value.result_type
            )
        )
        if body is None:
            return None
        return LetValue(
            bindings=inner.bindings, body=body, result_type=value.result_type
        )
    if isinstance(inner, ConditionalValue):
        then = _projected(
            Projection(
                value=inner.then, position=value.position, result_type=value.result_type
            )
        )
        otherwise = _projected(
            Projection(
                value=inner.otherwise,
                position=value.position,
                result_type=value.result_type,
            )
        )
        if then is None or otherwise is None:
            return None
        return ConditionalValue(
            condition=inner.condition,
            then=then,
            otherwise=otherwise,
            result_type=value.result_type,
        )
    return None


def _step_value(
    term: Computation,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """One pure step of a body as a value.

    Parameters
    ----------
    term : Computation
        The step.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for.
    result_type : TypeExpr
        The type of the step's result.
    owner : NamedComputation
        The computation whose body holds the step.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the step, the owner last.

    Returns
    -------
    Value
        The step's value.

    Raises
    ------
    CallNotLowered
        As `computation_value` does.
    """
    if isinstance(term, WithTraceAddresses):
        return computation_value(
            term.body, replaced, result_type, owner, computations, active
        )
    if isinstance(term, Return):
        return _kernel_bodies(
            settled(replace_locals(term.value, replaced)),
            replaced,
            owner,
            computations,
            active,
        )
    if isinstance(term, Call):
        callee = computations.get(term.name)
        if callee is None:
            raise CallNotLowered(
                f"calls `{term.name}` from `{owner.name}`, which is not a "
                f"computation of the module"
            )
        return inline_call(
            callee,
            tuple(replace_locals(item, replaced) for item in term.arguments),
            result_type,
            computations,
            active,
            term.static_arguments,
        )
    if isinstance(term, Apply):
        return _applied_value(term, replaced, result_type, owner, computations, active)
    if isinstance(term, Loop):
        # A loop whose step is pure is the fold, or the scan, of the
        # step's value: the extent stays an index term, so the value's
        # size does not depend on it.
        state = term.binders[0]
        body = computation_value(
            term.body, replaced, state.type, owner, computations, active
        )
        node = IndexScan if term.collect else IndexFold
        return node(
            binders=term.binders,
            extent=term.extent,
            initial=replace_locals(term.initial, replaced),
            body=body,
            result_type=term.result_type,
        )
    if isinstance(term, If):
        condition = settled(replace_locals(term.condition, replaced))
        if isinstance(condition, LiteralValue):
            return computation_value(
                term.then if condition.value else term.otherwise,
                replaced,
                result_type,
                owner,
                computations,
                active,
            )
        then = computation_value(
            term.then, replaced, result_type, owner, computations, active
        )
        otherwise = computation_value(
            term.otherwise, replaced, result_type, owner, computations, active
        )
        origin = _first_origin(term) or SourceOrigin(
            module=owner.name,
            structural_path=("if",),
            role="primitive",
            source_protocol="qiec-lowering",
        )
        return _select(condition, then, otherwise, result_type, origin)
    if isinstance(term, Perform):
        raise CallNotLowered(
            f"makes a `{term.request.effect.name}` request in "
            f"{computations.performer(term.request, owner)}{origin_line(term)}",
            effects=True,
        )
    if isinstance(term, Case | SumCase):
        return _case_value(term, replaced, result_type, owner, computations, active)
    if isinstance(term, Handle | NewInstance | Resume):
        raise CallNotLowered(handled_reason(owner, computations))
    raise CallNotLowered(
        f"runs a {type(term).__name__} in `{owner.name}`, which the compiled "
        f"runtime has no step for"
    )


def _kernel_bodies(
    value: Value,
    replaced: Mapping[Local, Value],
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """A value whose kernels' function operands are read as values.

    A kernel's function operand is a lambda written in place, whose body
    is a computation: the body is read as one value under the lambda's
    binder, as a loop's step is, the locals it captures read through
    ``replaced``.

    Parameters
    ----------
    value : Value
        The value, its own locals already read through ``replaced``.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for.
    owner : NamedComputation
        The computation whose body holds the value.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the value, the owner last.

    Returns
    -------
    Value
        The value, each kernel function operand's body a ``Return`` of
        the body's value.

    Raises
    ------
    CallNotLowered
        If a function operand's body cannot be read as a value.
    """
    if not any(isinstance(node, TensorKernel) for node in nodes(value)):
        return value

    def rewrite(term: _ValueTerm) -> _ValueTerm:
        """Read the bodies of the function operands in one term.

        Parameters
        ----------
        term : _ValueTerm
            The term.

        Returns
        -------
        _ValueTerm
            The rewritten term.
        """
        if isinstance(term, tuple):
            return tuple(rewrite(item) for item in term)
        if isinstance(term, TensorKernel):
            arguments = []
            for argument in term.arguments:
                # Only a function slot holds a lambda, by the kernel's
                # typing rule.
                if isinstance(argument, Lambda):
                    function_type = cast(FunctionType, argument.result_type)
                    scope = {
                        local: item
                        for local, item in replaced.items()
                        if local != argument.parameter
                    }
                    body = computation_value(
                        argument.body,
                        scope,
                        function_type.result,
                        owner,
                        computations,
                        active,
                    )
                    arguments.append(argument.with_(body=Return(value=body)))
                else:
                    arguments.append(cast(Value, rewrite(argument)))
            return term.with_(arguments=tuple(arguments))
        if isinstance(term, _VALUE_RECORDS):
            record = cast("Value | LetBinding", term)
            changes: dict[str, _ValueTerm] = {}
            for name in type(record).__field_specs__:
                current = getattr(record, name)
                if isinstance(current, (tuple, *_VALUE_RECORDS)):
                    changes[name] = rewrite(current)
            return record.with_(**changes) if changes else record
        return term

    return cast(Value, rewrite(value))


def _kernel_function(
    function: Lambda,
    cards: dict[str, int],
    target: str,
    program: str,
    families: Mapping[str, DistributionFamily],
) -> LetExprNode:
    """A kernel's function operand as the compiled runtime builds it.

    The runtime builds a lambda as a function that names the tensors it
    captures, which the kernel reads as its explicit parameters.

    Parameters
    ----------
    function : Lambda
        The operand, its body a ``Return`` of a value (see
        `_kernel_bodies`).
    cards : dict[str, int]
        The cardinality of each finite object.
    target : str
        The target, which must be the compiled runtime.
    program : str
        The program's name, for diagnostics.
    families : Mapping[str, DistributionFamily]
        The distribution families.

    Returns
    -------
    LetExprNode
        The lambda.

    Raises
    ------
    UnsupportedConstruct
        If the target is not the compiled runtime, or the body was not
        read as a value.
    """
    if target != RUNTIME_TARGET or not isinstance(function.body, Return):
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"qiec:expression:Lambda:{program}"]
        )
    if (
        compiled_type(function.parameter.type)
        and compiled_type(_value_type(function.body.value))
        and _reads_compiled_types(function)
    ):
        return _compiled_call(FUNCTION_CALL, function)
    return LetExprLambda(
        param=function.parameter.name,
        body=_expression(
            function.body.value, cards, target, program, families=families
        ),
    )


def compiles_tables(value: Value) -> bool:
    """Whether the compiled runtime compiles every comprehension of a value.

    A comprehension is compiled when it maps to tensors of numbers and
    reads only numbers, tensors of numbers and products of them from
    outside (`quivers.qiec.loops.compiled_type`); one over records, laws
    or text is built an entry at a time.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        Whether it has a comprehension and each is compiled.
    """
    tables = [item for item in nodes(value) if isinstance(item, Comprehension)]
    return bool(tables) and all(
        compiled_type(table.result_type) and _reads_compiled_types(table)
        for table in tables
    )


def _reads_compiled_types(term: Value) -> bool:
    """Whether every local a term reads from outside holds a compiled type.

    Parameters
    ----------
    term : Value
        The term.

    Returns
    -------
    bool
        Whether each is a number, a tensor of numbers, or a product of them
        (`quivers.qiec.loops.compiled_type`).
    """
    return all(compiled_type(local.type) for local in reads(term))


def _compiled_call(call: str, term: Value) -> LetExprCall:
    """A value or function the compiled runtime computes as compiled torch code.

    The compiled runtime compiles the term once, when it compiles the
    program, after resolving its extents to the sizes of the objects they
    name (`quivers.qiec.loops.compile_value`).

    Parameters
    ----------
    call : str
        `VALUE_CALL` for a value, `FUNCTION_CALL` for a function value.
    term : Value
        The value, or the ``Lambda`` whose body returns one.

    Returns
    -------
    LetExprCall
        The call of the serialized term on the locals it reads, by name.
    """
    return LetExprCall(
        func=call,
        args=(
            LetExprString(value=serialized(term)),
            *(
                LetExprVar(name=name)
                for name in sorted(local.name for local in reads(term))
            ),
        ),
    )


def _value_type(value: Value) -> TypeExpr:
    """The type of a value term.

    Parameters
    ----------
    value : Value
        The term.

    Returns
    -------
    TypeExpr
        Its type.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    return value.result_type


def _applied_value(
    term: Apply,
    replaced: Mapping[Local, Value],
    result_type: TypeExpr,
    owner: NamedComputation,
    computations: Callees,
    active: tuple[str, ...],
) -> Value:
    """An application of a known pure function value as one value.

    Parameters
    ----------
    term : Apply
        The application.
    replaced : Mapping[Local, Value]
        The value each of the owner's locals read so far stands for; the
        function must read as a [`Lambda`][quivers.qiec.Lambda] through it.
    result_type : TypeExpr
        The type of the application's result.
    owner : NamedComputation
        The computation whose body holds the application.
    computations : Callees
        The module's computations.
    active : tuple[str, ...]
        The computations whose bodies enclose the application.

    Returns
    -------
    Value
        The function's body at the argument.

    Raises
    ------
    CallNotLowered
        If the application performs a request, its function is not a
        function value known where it is applied, or the function is
        reentered, or its body cannot be read as a value.
    """
    if term.effects.entries:
        raise CallNotLowered(
            f"applies a function that makes requests in `{owner.name}`"
            f"{origin_line(term)}",
            effects=True,
        )
    function = replace_locals(term.function, replaced)
    if not isinstance(function, Lambda):
        raise CallNotLowered(
            f"applies a function value in `{owner.name}`{origin_line(term)} "
            f"that is not known where it is applied, so the compiled runtime "
            f"cannot read the application as steps"
        )
    if function.name in active:
        raise CallNotLowered(recursion_reason((*active, function.name)))
    argument = replace_locals(term.argument, replaced)
    captured = _bound_names(function.body)
    parameter = function.parameter
    inner: dict[Local, Value] = {}
    bindings: list[LetBinding] = []
    if isinstance(argument, Var | LiteralValue | Lambda) and not (
        free_local_names(argument) & captured
    ):
        inner[parameter] = argument
    else:
        bindings.append(LetBinding(binder=parameter, value=argument))
    body = computation_value(
        function.body,
        inner,
        result_type,
        owner,
        computations,
        (*active, function.name),
    )
    if not bindings:
        return body
    return LetValue(bindings=tuple(bindings), body=body, result_type=result_type)


def recursion_reason(chain: tuple[str, ...]) -> str:
    """Why a recursive call is refused, and what to write instead.

    Parameters
    ----------
    chain : tuple[str, ...]
        The computations entered, ending with the one reentered.

    Returns
    -------
    str
        The reason clause.
    """
    start = chain.index(chain[-1])
    cycle = " -> ".join(f"`{name}`" for name in chain[start:])
    return (
        f"reaches a recursive call ({cycle}), so how many steps the call runs "
        f"depends on the values it is given, while the compiled runtime runs a "
        f"fixed chain of steps; write the repetition without recursion: a "
        f"reduction such as `sum` or `fold`, or `map`, over a tensor of fixed "
        f"length, or `scan` over a sequence for a recurrence"
    )


def handled_reason(owner: NamedComputation, computations: Callees) -> str:
    """Why a callee whose handlers are not discharged is refused.

    Parameters
    ----------
    owner : NamedComputation
        The callee.
    computations : Callees
        The module's computations.

    Returns
    -------
    str
        The reason clause, naming the handler and the clause.
    """
    obstacle = computations.discharged.obstacle(owner.name)
    assert obstacle is not None
    return _discharge_reason(owner, obstacle)


def _discharge_reason(owner: NamedComputation, obstacle: DischargeObstacle) -> str:
    """Describe the source obstacle that prevents expression inlining."""
    line = obstacle.origin.line if obstacle.origin is not None else None
    return (
        f"calls `{owner.name}`, which {obstacle.reason}"
        f"{f' (line {line})' if line else ''}, so its handlers cannot be "
        f"discharged and the compiled runtime has no steps for it"
    )


def pure_call_bindings(
    callee: NamedComputation,
    arguments: tuple[Value, ...],
    result_type: TypeExpr,
    floater: _LetFloater,
    computations: Callees,
) -> tuple[tuple[LetBinding, ...], Value] | None:
    """A pure computation's call as hoisted bindings and a result.

    The analysis both the planner and the runtime compiler inline a
    pure call with: the callee's body at the arguments, with every pure
    computation it calls inlined in turn and every ``if`` between pure
    branches read as lazy conditional values (`inline_call`). Bindings are
    hoisted to fresh names within their original evaluation scope by ``floater``.

    Parameters
    ----------
    callee : NamedComputation
        The computation called.
    arguments : tuple[Value, ...]
        The call's arguments, one per parameter.
    result_type : TypeExpr
        The type of the call's result.
    floater : _LetFloater
        The floater that names the hoisted bindings.
    computations : Callees
        The module's computations.

    Returns
    -------
    tuple[tuple[LetBinding, ...], Value] | None
        The bindings in evaluation order and the result reading them,
        or ``None`` when `inline_call` does not lower the call.
    """
    try:
        shared = inline_call(callee, arguments, result_type, computations)
    except CallNotLowered:
        return None
    bindings, result = floater.value(shared, {})
    return bindings, expanded(result, result_type)


__all__: list[str] = []
