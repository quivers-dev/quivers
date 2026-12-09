"""Reference-machine attachment for the generated queries of source-declared relations.

Every primitive or derived relation whose tapes have enumerated symbol
alphabets generates checked queries over observations, a weights record,
and limits. Each query is one foreign `Compute` request served here. The
authored recipe is bound once per state and work limit to placeholder
weights, and every call evaluates the recipe's slot weights at the live
record values with `torch.func.functional_call`, so derivatives reach the
record fields through any construction of the recipe.
"""

from __future__ import annotations

import math
import struct
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property, lru_cache
from hashlib import blake2b
from math import inf, isfinite

import didactic.api as dx
import numpy as np
import torch

from quivers._values import OPAQUE_BY_VALUE, ValueModel, opaque_by_value
from quivers.core.algebras import LOG_PROB, MARKOV, Semiring
from quivers.core.exact import RationalTensor
from quivers.core.relations import (
    ProductiveEpsilonCycleError,
    RelationLimitError,
    RelationTopology,
)
from quivers.core.relations._cyclic import _components
from quivers.core.relations.engine import leaf_arrays
from quivers.core.relations.engine.options import (
    recipe_backend,
    EngineOptions,
    current_options,
    engine_options,
)
from quivers.core.relations.engine.backend import Leaf, Operation, Recipe
from quivers.core.relations.engine.batch import BatchItem, ObservedKernel, batch_totals
from quivers.core.relations.engine.constants import optimize_constant_leaf
from quivers.core.relations.engine.evaluate import LOG as LOG_SEMIRING
from quivers.core.relations.engine.evaluate import REAL as REAL_SEMIRING
from quivers.core.relations.engine.evaluate import PlanEvaluator
from quivers.core.relations.engine.interchange import (
    LeafTables,
    MachineArrays,
    frozen_array,
)
from quivers.core.relations.engine.lazy import lazy_supported
from quivers.core.relations.engine.paths import (
    PathRanking,
    PathSampler,
    Units,
    path_slots,
    path_words,
)
from quivers.core.relations.engine.queries import ObservationQuery, RecipeQuery
from quivers.core.relations.paths import (
    _PathWalks,
    _conditional_log_ratio,
    _markov_log_weights,
)
from quivers.qiec._relation_operations import _RelationInterface
from quivers.qiec._symbol_codes import decode
from quivers.qiec.builtins import COMPUTE, COMPUTE_APPLY, compute_handler
from quivers.qiec.canonical import LOG_WEIGHT, tensor_type
from quivers.qiec.kinds import NAT
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.contracts import ParameterId
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import (
    ClauseContext,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeRecord,
)
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.numbers import host_index
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relation_composition import ComposedRelationSpec
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    UNIT,
    IndexLiteral,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    product_type,
)

LIMITS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            RowField(label="states", type=INT),
            RowField(label="work", type=INT),
            RowField(label="closure", type=INT),
        )
    )
)
"""The record of query limits that `std.strings.Limits` names."""

_LIMIT_FIELDS = ("states", "work", "closure")
_SOLVE_FIELDS = ("iterations", "tolerance")
"""The optional fields of a limits record, bounding the iterative closure."""


def _limit_fields(record: object) -> dict[str, object]:
    """Read a limits record with or without its iterative-solve fields.

    Parameters
    ----------
    record : object
        A runtime record, or its first-order encoding (a tuple in label
        order: three fields, or five with ``iterations`` and ``tolerance``).

    Returns
    -------
    dict
        Each present field's value by label.
    """
    if isinstance(record, RuntimeRecord):
        present = set(record.labels)
        labels = tuple(
            sorted(
                label for label in (*_LIMIT_FIELDS, *_SOLVE_FIELDS) if label in present
            )
        )
    elif isinstance(record, tuple) and len(record) == 5:
        labels = tuple(sorted((*_LIMIT_FIELDS, *_SOLVE_FIELDS)))
    else:
        labels = tuple(sorted(_LIMIT_FIELDS))
    return _read_record(record, labels)


@contextmanager
def _solve_settings(record: object) -> Iterator[None]:
    """Run a query under the iterative-solve settings its limits record gives.

    A record without ``tolerance`` and ``iterations`` leaves the engine's
    settings as they are, so a three-field record answers as it always has.

    Parameters
    ----------
    record : object
        The query's limits record.

    Yields
    ------
    None
        Within the block, the closure options carry the record's settings.

    Raises
    ------
    ValueError
        If the tolerance is not positive and finite or the iteration bound
        is not positive, naming the field.
    """
    fields = _limit_fields(record)
    if not any(label in fields for label in _SOLVE_FIELDS):
        yield
        return
    closure = current_options().closure
    tolerance, iterations = closure.tolerance, closure.iterations
    if "tolerance" in fields:
        tolerance = float(torch.as_tensor(fields["tolerance"]).detach())
        if not (math.isfinite(tolerance) and tolerance > 0):
            raise ValueError(
                f"limit 'tolerance' must be positive and finite, got {tolerance}"
            )
    if "iterations" in fields:
        iterations = host_index(fields["iterations"], "limit 'iterations'")
        if iterations <= 0:
            raise ValueError(f"limit 'iterations' must be positive, got {iterations}")
    with engine_options(
        closure=closure.with_(tolerance=tolerance, iterations=iterations)
    ):
        yield


_RELATIONAL = frozenset({"weight", "log_prob", "expected_counts"})
"""The members whose answer is a function of the weighted relation alone."""

_BATCHED = frozenset(
    {"weight", "log_prob", "expected_counts", "expected_arc_counts", "entropy"}
)
"""The members a batched request may carry."""


def _item_prefix(index: int, batched: bool, name: str) -> str:
    """The prefix naming an item in a refusal of a batch; empty for a single call."""
    return f"item {index} of a batched query of {name!r}: " if batched else ""


_ENCODED: TypeExpr = LOG_WEIGHT
"""A result type that is not a record: the single path encodes records first order."""


def relation_layout(relation: object) -> _RelationInterface:
    """Return the typed tape layout of an authored relation.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    _RelationInterface
        The result tapes, the input arity, and the scalar algebra.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RationalRelationSpec):
        return _RelationInterface.of(relation)
    if isinstance(relation, RelationCascadeSpec):
        return relation._layout
    if isinstance(
        relation,
        UnaryRelationTransformSpec | BinaryRelationTransformSpec,
    ):
        return relation._layout()
    if isinstance(relation, ComposedRelationSpec):
        return as_cascade(relation)._layout
    raise TypeError("a text relation query requires an authored relation")


def as_cascade(relation: object) -> RelationCascadeSpec:
    """Express any authored relation as a cascade whose last step is the result.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    RelationCascadeSpec
        The same relation as one acyclic step table.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RelationCascadeSpec):
        return relation
    if isinstance(relation, RationalRelationSpec):
        return RelationCascadeSpec(
            steps=(RelationCascadeStep(name="relation", primitive=relation),)
        )
    if isinstance(relation, ComposedRelationSpec):
        operands = (relation.left, relation.right)
        operation = "compose"
        extra: dict[str, object] = {}
    elif isinstance(relation, BinaryRelationTransformSpec):
        operands = (relation.left, relation.right)
        operation = relation.operation
        extra = {
            "positions": relation.shared_tapes or (),
            "keep_shared": relation.keep_shared,
        }
    elif isinstance(relation, UnaryRelationTransformSpec):
        operands = (relation.source,)
        operation = relation.operation
        extra = {"positions": relation.positions, "word": relation.word}
    else:
        raise TypeError("a text relation query requires an authored relation")
    steps = tuple(
        RelationCascadeStep(name=f"operand{index}", primitive=operand)
        for index, operand in enumerate(operands)
    )
    return RelationCascadeSpec(
        steps=(
            *steps,
            RelationCascadeStep(
                name="result",
                operation=operation,  # type: ignore[arg-type]
                operands=tuple(range(len(steps))),
                **extra,  # type: ignore[arg-type]
            ),
        )
    )


def _frozen_tables(
    tables: tuple[tuple[LeafTables, np.ndarray], ...],
) -> tuple[tuple[LeafTables, np.ndarray], ...]:
    """Hold each leaf's slot mapping as a read-only int64 array.

    Parameters
    ----------
    tables : tuple
        Per leaf, its side tables and the field index of each local slot.

    Returns
    -------
    tuple
        The same pairs, each mapping read-only.
    """
    return tuple((table, frozen_array(mapping, np.int64)) for table, mapping in tables)


class _RecipeLeaves(ValueModel):
    """A derived relation as a recipe over its primitives, slots being its fields.

    Parameters
    ----------
    leaves : tuple of MachineArrays
        One leaf machine per primitive occurrence, in recipe order.
    tables : tuple
        Per leaf, its side tables and the field index of each local slot.
    recipe : Recipe
        The relation over the leaves.
    constants : tuple of float
        The values, in the relation's carrier, of the slots that follow the
        fields: the weights of the optimized constant leaves.
    """

    leaves: tuple[MachineArrays, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tables: tuple[tuple[LeafTables, np.ndarray], ...] = dx.field(
        opaque=True, extras=opaque_by_value(_frozen_tables)
    )
    recipe: Recipe = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constants: tuple[float, ...] = ()


def recipe_leaves(
    relation: object,
    owners: tuple[ParameterId, ...],
    constant_leaves: bool = False,
    determinize: bool = False,
) -> _RecipeLeaves:
    """Express an authored relation as an engine recipe over primitive leaves.

    Shared cascade steps become separate occurrences. Each leaf slot maps
    to the weights field of its parameter identity. With `constant_leaves`,
    a primitive whose every slot is a constant is replaced by a machine
    with the same weighted relation
    ([`optimize_constant_leaf`][quivers.core.relations.engine.optimize_constant_leaf]),
    whose slots follow the fields and are valued by the result's
    `constants`; such a recipe answers path sums and their derivatives with
    respect to the fields, not the path law.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.
    owners : tuple of ParameterId
        The parameter identity of each weights field, in field order.
    constant_leaves : bool
        Whether constant primitives are optimized.
    determinize : bool
        Whether an acyclic constant primitive is also determinized and
        minimized (through ArcWeight), rather than only trimmed.

    Returns
    -------
    _RecipeLeaves
        The leaves, their slot maps, the recipe, and the values of the
        optimized leaves' slots.
    """
    field_of = {owner: index for index, owner in enumerate(owners)}
    leaves: list[MachineArrays] = []
    tables: list[tuple[LeafTables, np.ndarray]] = []
    extra: list[float] = []

    def primitive(spec: RationalRelationSpec) -> Recipe:
        machine, table = leaf_arrays(spec.topology)
        if constant_leaves and spec.constants and None not in spec.constants:
            logprob = relation_layout(spec).algebra is LOG_PROB
            values = np.array(spec.constants, dtype=np.float64)
            with np.errstate(divide="ignore"):
                logs = values if logprob else np.log(values)
            machine, table, slot_logs = optimize_constant_leaf(
                machine, table, logs, determinize
            )
            first = len(owners) + len(extra)
            extra.extend((slot_logs if logprob else np.exp(slot_logs)).tolist())
            leaves.append(machine)
            tables.append(
                (table, np.arange(first, first + len(slot_logs), dtype=np.int64))
            )
            return Leaf(index=len(leaves) - 1, inputs=spec.input_tapes)
        mapping = np.array(
            [field_of[identity] for identity in spec.weight_parameters],
            dtype=np.int64,
        )
        leaves.append(machine)
        tables.append((table, mapping))
        return Leaf(index=len(leaves) - 1, inputs=spec.input_tapes)

    def operation(
        name: str,
        operands: tuple[object, ...],
        tapes: tuple[int, ...] = (),
        word: tuple[int, ...] | None = None,
        keep_shared: bool = False,
    ) -> Recipe:
        return Operation(
            name=name,
            operands=tuple(walk(operand) for operand in operands),
            tapes=tapes,
            word=word,
            keep_shared=keep_shared,
        )

    def step(cascade: RelationCascadeSpec, index: int) -> Recipe:
        item = cascade.steps[index]
        if item.primitive is not None:
            return walk(item.primitive)
        assert item.operation is not None
        return Operation(
            name=item.operation,
            operands=tuple(step(cascade, operand) for operand in item.operands),
            tapes=item.positions,
            word=item.word,
            keep_shared=item.keep_shared,
        )

    def walk(node: object) -> Recipe:
        if isinstance(node, RationalRelationSpec):
            return primitive(node)
        if isinstance(node, RelationCascadeSpec):
            return step(node, len(node.steps) - 1)
        if isinstance(node, ComposedRelationSpec):
            return operation("compose", (node.left, node.right))
        if isinstance(node, BinaryRelationTransformSpec):
            return operation(
                node.operation,
                (node.left, node.right),
                node.shared_tapes or (),
                None,
                node.keep_shared,
            )
        if isinstance(node, UnaryRelationTransformSpec):
            return operation(node.operation, (node.source,), node.positions, node.word)
        raise TypeError("a text relation query requires an authored relation")

    recipe = walk(relation)
    return _RecipeLeaves(
        leaves=tuple(leaves),
        tables=tuple(tables),
        recipe=recipe,
        constants=tuple(float(value) for value in extra),
    )


def weight_fields(
    relation: object, *, constants: bool = False
) -> tuple[tuple[str, ParameterId], ...]:
    """Return the weights record of an authored relation.

    A derived relation has the weights of every primitive it reaches.
    A name used by several primitives denotes one identity and one field.
    A constant slot is held by its specification and is not a field.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.
    constants : bool
        Whether to include the constant slots too, which is the slot
        layout the evaluator binds.

    Returns
    -------
    tuple of pairs
        Each field label with its original identity, in label order.

    Raises
    ------
    ValueError
        If one name denotes two identities.
    """
    owners: dict[str, ParameterId] = {}
    fixed = slot_constants(relation)
    for step in as_cascade(relation).steps:
        if step.primitive is None:
            continue
        for name, identity in zip(
            step.primitive.weight_names, step.primitive.weight_parameters, strict=True
        ):
            if owners.setdefault(name, identity) != identity:
                raise ValueError(f"weight {name!r} names two weight identities")
    if not constants:
        for name in fixed:
            del owners[name]
    return tuple(sorted(owners.items()))


def slot_constants(relation: object) -> dict[str, float]:
    """Return the constant slots of an authored relation and their values.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    dict
        Each constant slot's name and its value in the relation's carrier
        (a probability for Markov, a log probability for LogProb).

    Raises
    ------
    ValueError
        If one name is a constant in one primitive and live or another
        constant in another.
    """
    values: dict[str, float | None] = {}
    for step in as_cascade(relation).steps:
        if step.primitive is None:
            continue
        for name, value in zip(
            step.primitive.weight_names, step.primitive.slot_constants, strict=True
        ):
            if values.setdefault(name, value) != value:
                raise ValueError(f"weight {name!r} is constant in one relation only")
    return {name: value for name, value in values.items() if value is not None}


def carrier_type(relation: object) -> TypeExpr:
    """Return the scalar carrier of an authored relation's weights.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    TypeExpr
        `LogWeight` for LogProb and `Real` for Markov.
    """
    return LOG_WEIGHT if relation_layout(relation).algebra is LOG_PROB else REAL


def record_types(
    adapter: TextRelationQuery, words: tuple[TypeExpr, ...]
) -> tuple[RecordType, RecordType, RecordType]:
    """Return the weights, counts, and path record types of a relation.

    Parameters
    ----------
    adapter : TextRelationQuery
        The descriptor of the relation.
    words : tuple[TypeExpr, ...]
        The nominal observation type of each tape.

    Returns
    -------
    tuple of RecordType
        The weights, counts, and path records.
    """
    carrier = carrier_type(adapter.relation)
    weights = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=carrier) for name in adapter.fields)
        )
    )
    counts = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=REAL) for name in adapter.fields)
        )
    )
    path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                *(
                    RowField(label=f"tape{index}", type=word)
                    for index, word in enumerate(words)
                ),
            )
        )
    )
    return weights, counts, path


def query_types(
    adapter: TextRelationQuery, words: tuple[TypeExpr, ...]
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return the request's argument types and result type.

    Parameters
    ----------
    adapter : TextRelationQuery
        The descriptor of the relation and operation.
    words : tuple[TypeExpr, ...]
        The nominal observation type of each tape.

    Returns
    -------
    tuple
        The argument types in order and the result type.
    """
    if adapter.operation == "text":
        assert adapter.tape is not None
        return (words[adapter.tape],), STRING
    weights, counts, path = record_types(adapter, words)
    inputs = (*words, weights, LIMITS_TYPE)
    if adapter.operation == "sample":
        return (*inputs, REAL), path
    results: dict[str, TypeExpr] = {
        "weight": carrier_type(adapter.relation),
        "log_prob": LOG_WEIGHT,
        "expected_counts": counts,
        "expected_arc_counts": tensor_type(
            REAL,
            (IndexLiteral(value=len(getattr(adapter.relation, "arcs", ())), sort=NAT),),
        ),
        "best": path,
        "entropy": REAL,
    }
    return inputs, results[adapter.operation]


def first_order_type(type_: TypeExpr) -> TypeExpr:
    """Return the first-order encoding of a query type.

    The first-order translation of a module encodes a record as the tuple
    of its fields in label order: no field is `Unit`, one field is the
    field itself.

    Parameters
    ----------
    type_ : TypeExpr
        A query's argument or result type.

    Returns
    -------
    TypeExpr
        The type with every record encoded.
    """
    if isinstance(type_, RecordType):
        fields = tuple(first_order_type(field.type) for field in type_.row.fields)
        if not fields:
            return UNIT
        return fields[0] if len(fields) == 1 else product_type(*fields)
    if isinstance(type_, TypeApplication) and type_.arguments:
        return type_.with_(
            arguments=tuple(
                first_order_type(argument)  # type: ignore[arg-type]
                if isinstance(argument, RecordType | TypeApplication)
                else argument
                for argument in type_.arguments
            )
        )
    return type_


def _read_record(value: object, labels: tuple[str, ...]) -> dict[str, object]:
    """Read a record value, or its first-order encoding, by label.

    Parameters
    ----------
    value : object
        A runtime record, or the tuple, single field, or unit value that
        encodes it.
    labels : tuple of str
        The record's labels in canonical order.

    Returns
    -------
    dict
        Each field's value by label.
    """
    if isinstance(value, RuntimeRecord):
        return {label: value.field(label) for label in labels}
    if len(labels) == 1:
        return {labels[0]: value}
    if not labels:
        return {}
    assert isinstance(value, tuple) and len(value) == len(labels)
    return dict(zip(labels, value, strict=True))


def _build_record(entries: dict[str, object], encoded: bool) -> object:
    """Build a record value, or its first-order encoding.

    Parameters
    ----------
    entries : dict
        Each field's value by label.
    encoded : bool
        Whether the module encodes records first order.

    Returns
    -------
    object
        The runtime record or its encoding.
    """
    labels = tuple(sorted(entries))
    values = tuple(entries[label] for label in labels)
    if not encoded:
        return RuntimeRecord(labels=labels, values=values)
    if len(values) == 1:
        return values[0]
    return values


def validate_text_relation(
    definition: HandlerDef, adapter: TextRelationQuery, registry: KernelRegistry
) -> None:
    """Recheck that the portable handler has the exact declared relation contract.

    Parameters
    ----------
    definition : HandlerDef
        The enclosing module's checked handler.
    adapter : TextRelationQuery
        The handler's portable relation semantics.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The declared handler does not preserve its nominal tape and Compute
        types.
    """
    words: list[TypeExpr] = []
    for text, split, unobserved in adapter.words:
        constructors = [registry.constructors.get(item) for item in (text, split)]
        absent = registry.constructors.get(unobserved)
        family = (
            None
            if constructors[0] is None
            else registry.families.get(constructors[0].family)
        )
        if (
            family is None
            or absent is None
            or not family.closed
            or set(family.constructors) != {text, split, unobserved}
            or family.parameters
            or family.indices
            or any(
                constructor is None
                or constructor.family != family.id
                or constructor.telescope
                or constructor.result_indices
                or tuple(field.type for field in constructor.fields) != (STRING,)
                for constructor in constructors
            )
            or absent.family != family.id
            or absent.fields
            or absent.telescope
        ):
            raise KernelError(
                "a text relation tape requires a nominal observation family"
            )
        words.append(TypeApplication(constructor=family.type_constructor))
    inputs, result = query_types(adapter, tuple(words))
    if definition.effect != COMPUTE.with_(arguments=(product_type(*inputs), result)):
        # a first-order module encodes every record of the contract
        inputs = tuple(first_order_type(item) for item in inputs)
        result = first_order_type(result)
    argument = product_type(*inputs)
    if (
        definition.implementation != "foreign"
        or definition.effect != COMPUTE.with_(arguments=(argument, result))
        or definition.input_type != result
        or definition.output_type != result
        or len(definition.clauses) != 1
        or definition.clauses[0].operation != COMPUTE_APPLY
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
        or tuple(local.type for local in definition.clauses[0].parameters)
        != (argument,)
        or definition.parameters
        or definition.telescope
        or definition.introduced != EMPTY_ROW
        or not definition.total
        or definition.forwards_unknown
        or definition.return_clause is not None
    ):
        raise KernelError(
            "text relation query requires its once-resuming Compute signature"
        )


@contextmanager
def _limits(relation: str) -> Iterator[None]:
    """Name the limit to raise when a construction or query exceeds one.

    Parameters
    ----------
    relation : str
        The relation named in diagnostics.

    Yields
    ------
    None
        Control, inside which a limit error is renamed.

    Raises
    ------
    ValueError
        Naming the `std.strings.Limits` field that was exceeded.
    """
    try:
        yield
    except ProductiveEpsilonCycleError as error:
        raise ValueError(
            f"a query of {relation!r} has a productive epsilon cycle, which needs "
            "closure: raise `closure` in the limits above 0"
        ) from error
    except RelationLimitError as error:
        message = str(error)
        field = (
            "closure"
            if "closure" in message
            else "states"
            if "states" in message
            else "work"
        )
        raise ValueError(
            f"a query of {relation!r} exceeds its limits ({message}): raise "
            f"`{field}` in the limits"
        ) from error


@contextmanager
def _limits_except_size(relation: str) -> Iterator[None]:
    """Name the limit of a refusal, letting a size refusal through to the caller.

    Parameters
    ----------
    relation : str
        The relation named in diagnostics.

    Yields
    ------
    None
        Control.
    """
    try:
        yield
    except ProductiveEpsilonCycleError as error:
        raise ValueError(
            f"a query of {relation!r} has a productive epsilon cycle, which needs "
            "closure: raise `closure` in the limits above 0"
        ) from error


class _Path(ValueModel):
    """An accepting path of the result topology.

    Parameters
    ----------
    initial : int
        The original initial state.
    arcs : tuple of int
        The arc occurrences of the result topology, in order.
    final : int
        The original final state.
    """

    initial: int
    arcs: tuple[int, ...]
    final: int


class _Machine:
    """The bound recipe of one relation at one state and work limit.

    Parameters
    ----------
    adapter : TextRelationQuery
        The relation and its weights record.
    states, work : int
        The construction limits.
    name : str
        The relation named in diagnostics.
    """

    def __init__(
        self, adapter: TextRelationQuery, states: int, work: int, name: str
    ) -> None:
        layout = relation_layout(adapter.relation)
        self.algebra: Semiring = layout.algebra
        self.input_tapes = layout.input_tapes
        self.name = name
        placeholder = 0.0 if self.algebra is LOG_PROB else 1.0
        values = {
            owner: torch.tensor(placeholder, dtype=torch.float64)
            for owner in adapter.owners
        }
        with _limits(name):
            relation = as_cascade(adapter.relation).bind(
                values, max_states=states, max_work=work
            )
        self.topology: RelationTopology = relation.topology
        self.module = relation.module()
        fields = {
            id(values[owner]): index for index, owner in enumerate(adapter.owners)
        }
        # a recipe over a recipe registers one primitive's weights under
        # several module paths; every path is bound to its field by the
        # identity of the placeholder it holds, and each is swapped on its
        # own, so two fields whose live values are one tensor object stay
        # two fields
        self.bindings = tuple(
            (name, fields[id(tensor)])
            for name, tensor in (
                *self.module.named_buffers(remove_duplicate=False),
                *self.module.named_parameters(remove_duplicate=False),
            )
            if id(tensor) in fields
        )
        bound = {index for _, index in self.bindings}
        if bound != set(range(len(adapter.owners))):
            raise ValueError(f"the recipe of {name!r} does not register every weight")
        self.fields = len(adapter.owners)
        self.states = states
        self.work = work

    def slots(self, values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Evaluate the result topology's slot weights at the given field values.

        Parameters
        ----------
        values : tuple of torch.Tensor
            One scalar per weights field, in field order.

        Returns
        -------
        torch.Tensor
            The differentiable slot weights in the relation's algebra.
        """
        return torch.func.functional_call(
            self.module,
            {name: values[index] for name, index in self.bindings},
            (),
            tie_weights=False,
        )

    def log_slots(self, values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Evaluate the slot weights in log space.

        Parameters
        ----------
        values : tuple of torch.Tensor
            One scalar per weights field, in the relation's algebra.

        Returns
        -------
        torch.Tensor
            The log slot weights, with minus infinity at zero.
        """
        slots = self.slots(values)
        return slots if self.algebra is LOG_PROB else _markov_log_weights(slots)

    def log_slots_at(self, theta: torch.Tensor) -> torch.Tensor:
        """Evaluate log slot weights from log field values.

        Parameters
        ----------
        theta : torch.Tensor
            The log value of each field.

        Returns
        -------
        torch.Tensor
            The log slot weights, differentiable in `theta`.
        """
        if self.algebra is LOG_PROB:
            return self.slots(tuple(theta.unbind()))
        return _markov_log_weights(self.slots(tuple(theta.exp().unbind())))

    @cached_property
    def slot_units(self) -> tuple[Units, ...]:
        """The fields each slot uses, with their exponents.

        Each slot is a product of fields raised to integer exponents, so
        its log is linear in the log field values and the exponents are
        its derivatives, read where every field is one.

        Returns
        -------
        tuple
            One ``(field, exponent)`` tuple per slot, zero exponents left out.

        Raises
        ------
        ValueError
            If a slot is not a product of fields, which a weight that is
            not one where every field is one shows.
        """
        theta = torch.zeros(self.fields, dtype=torch.float64)
        if bool((self.log_slots_at(theta) != 0).any()):
            raise ValueError(
                f"a slot weight of {self.name!r} is not a product of its weights"
            )
        exponents = torch.func.jacfwd(self.log_slots_at)(theta)
        rows = exponents.round().to(torch.int64).tolist()
        return tuple(
            tuple((field, exponent) for field, exponent in enumerate(row) if exponent)
            for row in rows
        )

    @cached_property
    def arrays(self):
        """The result topology as an engine leaf with its weight-slot tables."""
        return leaf_arrays(self.topology)

    @lru_cache(maxsize=1024)  # noqa: B019
    def observation(
        self,
        words: tuple[tuple[int, ...] | None, ...],
        closure: int | None,
        options: EngineOptions,
    ) -> ObservationQuery:
        """Compile one observation for the engine.

        Parameters
        ----------
        words : tuple
            The symbols of each observed tape, or None for an unobserved one.
        closure : int or None
            The productive closure bound; zero requires an acyclic graph,
            None bounds nothing, for a query that closes no cycle.
        options : EngineOptions
            The engine switches the compilation follows.

        Returns
        -------
        ObservationQuery
            The compiled observation.
        """
        leaf, tables = self.arrays
        with _limits(self.name):
            return ObservationQuery(
                leaf,
                tables,
                tuple(tape.alphabet.cardinality for tape in self.topology.tapes),
                words,
                self.states,
                self.work,
                closure,
                options,
            )

    @lru_cache(maxsize=64)  # noqa: B019
    def walks(
        self, words: tuple[tuple[int, ...] | None, ...], closure: int
    ) -> _PathWalks:
        """Compile the observation graph with unobserved tapes erased.

        Parameters
        ----------
        words : tuple
            The symbols of each observed tape, or None for an unobserved one.
        closure : int
            The productive closure bound; zero requires an acyclic graph.

        Returns
        -------
        _PathWalks
            The bounded observation graph keeping the arc occurrences.
        """
        erased = tuple(word is None for word in words)
        topology = self.topology
        if any(erased):
            topology = replace(
                topology,
                arcs=tuple(
                    replace(
                        arc,
                        labels=tuple(
                            None if erased[tape] else label
                            for tape, label in enumerate(arc.labels)
                        ),
                    )
                    for arc in topology.arcs
                ),
            )
        with _limits(self.name):
            return _PathWalks(
                topology,
                tuple(() if word is None else word for word in words),
                self.states,
                self.work,
                closure or None,
            )

    def log_total(self, walks: _PathWalks, log_slots: torch.Tensor) -> torch.Tensor:
        """Sum the accepting paths of an observation in log space.

        Parameters
        ----------
        walks : _PathWalks
            The observation graph.
        log_slots : torch.Tensor
            The log slot weights.

        Returns
        -------
        torch.Tensor
            The log path sum.
        """
        with _limits(self.name):
            return walks._forward.evaluate(log_slots, LOG_PROB)[0]


def _theta(values: tuple[torch.Tensor, ...], algebra: Semiring) -> torch.Tensor:
    """Return the log field values, as a tensor that can be differentiated.

    Parameters
    ----------
    values : tuple of torch.Tensor
        The live field values in the relation's algebra.
    algebra : Semiring
        Markov or LogProb.

    Returns
    -------
    torch.Tensor
        One log value per field, tracking the live values when they track
        derivatives, and a fresh leaf otherwise.
    """
    stacked = torch.stack(values) if values else torch.zeros(0, dtype=torch.float64)
    theta = stacked if algebra is LOG_PROB else _markov_log_weights(stacked)
    if not theta.requires_grad:
        theta = theta.detach().requires_grad_(True)
    return theta


def _uses(total: torch.Tensor, theta: torch.Tensor, tracked: bool) -> torch.Tensor:
    """Differentiate a log weight by the log field values.

    Parameters
    ----------
    total : torch.Tensor
        A log path weight or log path sum, as a function of `theta`.
    theta : torch.Tensor
        The log field values.
    tracked : bool
        Whether the result must itself carry derivatives of the fields.

    Returns
    -------
    torch.Tensor
        The number of uses of each field along a path, or its expectation.
    """
    if not theta.numel():
        return theta.detach()
    (gradient,) = torch.autograd.grad(
        total, theta, create_graph=tracked, allow_unused=True
    )
    if gradient is None:
        return torch.zeros_like(theta.detach())
    return gradient if tracked else gradient.detach()


def _seeded(seed: torch.Tensor) -> torch.Generator:
    """A generator seeded by every bit of a drawn uniform.

    The generator keeps only some bits of its seed, so the uniform is
    mixed into the seed by a digest.

    Parameters
    ----------
    seed : torch.Tensor
        The uniform drawn at the query's site.

    Returns
    -------
    torch.Generator
        A CPU generator.
    """
    digest = blake2b(struct.pack("<d", float(seed)), digest_size=8).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest, "little") >> 1)


def _best(walks: _PathWalks, log_slots: list[float]) -> _Path:
    """Select a maximum-weight accepting path of an observation graph.

    Paths rank by log weight, then by fewer arcs; among equal paths the
    earlier choice wins at every state, stopping before any arc and arcs
    in occurrence order. Components are solved from the sinks, each by
    Bellman-Ford over its internal arcs.

    Parameters
    ----------
    walks : _PathWalks
        The observation graph.
    log_slots : list of float
        The log slot weights.

    Returns
    -------
    _Path
        The selected path.

    Raises
    ------
    ValueError
        If no accepting path has positive weight, or a cycle has positive
        gain so that no path is maximal.
    """
    topology = walks._topology
    arcs = walks._arcs
    options: dict[int, list[tuple[int | None, int, int]]] = {}
    states = set(walks._order)
    for state in states:
        choices: list[tuple[int | None, int, int]] = []
        if (slot := walks._final.get(state)) is not None:
            choices.append((None, state, slot))
        for target, arc_id in sorted(arcs[state], key=lambda edge: edge[1]):
            choices.append((arc_id, target, topology.arcs[arc_id].weight))
        options[state] = choices
    reverse: list[list[int]] = [[] for _ in arcs]
    for source in states:
        for target, _ in arcs[source]:
            reverse[target].append(source)
    value: dict[int, tuple[float, int]] = {}
    choice: dict[int, int] = {}

    def candidate(state: int, index: int) -> tuple[float, int] | None:
        arc_id, target, slot = options[state][index]
        weight = log_slots[slot]
        if weight == -inf:
            return None
        if arc_id is None:
            return weight, 0
        if target not in value:
            return None
        rest, length = value[target]
        return weight + rest, length + 1

    def relax(state: int) -> bool:
        best: tuple[float, int] | None = None
        selected = -1
        for index in range(len(options[state])):
            found = candidate(state, index)
            if found is None:
                continue
            if best is None or (found[0], -found[1]) > (best[0], -best[1]):
                best, selected = found, index
        if best is None or value.get(state) == best:
            return False
        if best[0] == inf:
            raise ValueError("a path weight is outside the evaluation precision")
        value[state] = best
        choice[state] = selected
        return True

    components = list(_components([tuple(row) for row in arcs], reverse, states))
    for members in reversed(components):
        for _ in range(len(members) + 1):
            if not any([relax(state) for state in members]):
                break
        else:
            raise ValueError(
                "a cycle of the observation has weight above one, so no path "
                "has maximum weight"
            )
    start: tuple[tuple[float, int], int, int] | None = None
    for state, slot in walks._initial:
        if state not in value or log_slots[slot] == -inf:
            continue
        rest, length = value[state]
        key = (log_slots[slot] + rest, length)
        if start is None or (key[0], -key[1]) > (start[0][0], -start[0][1]):
            start = (key, state, slot)
    if start is None:
        raise ValueError("no accepting path of the observation has positive weight")
    state = start[1]
    first = state
    path: list[int] = []
    while True:
        arc_id, target, _ = options[state][choice[state]]
        if arc_id is None:
            return _Path(
                initial=walks._original[first],
                arcs=tuple(path),
                final=walks._original[state],
            )
        path.append(arc_id)
        state = target


class _Query:
    """Decode observations and evaluate the selected query.

    Parameters
    ----------
    adapter : TextRelationQuery
        The relation, its tapes, and the operation.
    name : str
        The relation named in diagnostics.
    """

    def __init__(self, adapter: TextRelationQuery, name: str) -> None:
        constants = slot_constants(adapter.relation)
        # the record the caller passes and the counts it reads back hold
        # the live fields only; the evaluator binds every slot, so its
        # descriptor also lists the constants, valued from the specification
        self.public_fields = adapter.fields
        if constants:
            every = weight_fields(adapter.relation, constants=True)
            adapter = adapter.with_(
                fields=tuple(label for label, _ in every),
                owners=tuple(owner for _, owner in every),
            )
        self.adapter = adapter
        self.constants = {
            label: torch.tensor(constants[label], dtype=torch.float64)
            for label in adapter.fields
            if label in constants
        }
        self.name = name
        self.symbols = tuple(
            {symbol: index for index, symbol in enumerate(alphabet)}
            for alphabet in adapter.alphabets
        )
        self.lengths = tuple(
            sorted({len(symbol) for symbol in alphabet}, reverse=True)
            for alphabet in adapter.alphabets
        )

    @cached_property
    def layout(self) -> _RelationInterface:
        """The relation's tapes and algebra.

        Returns
        -------
        _RelationInterface
            The result layout.
        """
        return relation_layout(self.adapter.relation)

    @lru_cache(maxsize=8)  # noqa: B019
    def machine(self, states: int, work: int) -> _Machine:
        """Bind the recipe at one pair of construction limits.

        Parameters
        ----------
        states, work : int
            The construction limits.

        Returns
        -------
        _Machine
            The bound recipe.
        """
        return _Machine(self.adapter, states, work, self.name)

    def decode(self, tape: int, value: object) -> tuple[int, ...] | None:
        """Read one observation as symbol indices.

        Parameters
        ----------
        tape : int
            The tape position.
        value : object
            The runtime observation.

        Returns
        -------
        tuple of int or None
            The symbols, or None for an unobserved tape.

        Raises
        ------
        TypeError
            If the value is not an observation of this tape.
        ValueError
            If the text holds a symbol outside the tape's alphabet.
        """
        text_id, split_id, any_id = self.adapter.words[tape]
        if not isinstance(value, RuntimeConstructor) or value.constructor not in (
            text_id,
            split_id,
            any_id,
        ):
            raise TypeError(
                f"received a value that is not an observation of tape {tape}"
            )
        if value.constructor == any_id:
            return None
        (text,) = value.fields
        assert isinstance(text, str)
        table = self.symbols[tape]
        alphabet = self.layout.tapes[tape].alphabet.name
        if value.constructor == split_id:
            pieces = text.split()
            for piece in pieces:
                if piece not in table:
                    raise ValueError(
                        f"tape {tape} of {self.name!r} has a symbol outside "
                        f"{alphabet!r}: {piece!r}"
                    )
            return tuple(table[piece] for piece in pieces)
        # a parse, not the longest symbol first: over a uniquely decodable
        # alphabet such as {a, ab, bb}, "abb" is "a bb"
        symbols = decode(text, table)
        if isinstance(symbols, int):
            raise ValueError(
                f"tape {tape} of {self.name!r} has a symbol outside "
                f"{alphabet!r}: {text[symbols]!r} at position {symbols}"
            )
        return symbols

    def fields(self, record: object) -> tuple[torch.Tensor, ...]:
        """Read and check the weights record.

        Parameters
        ----------
        record : object
            The runtime weights record.

        Returns
        -------
        tuple of torch.Tensor
            One scalar per field, in field order.

        Raises
        ------
        ValueError
            If a field is outside the relation's algebra.
        """
        fields = _read_record(record, self.public_fields)
        values: list[torch.Tensor] = []
        for label in self.adapter.fields:
            constant = self.constants.get(label)
            if constant is not None:
                values.append(constant)
                continue
            value = fields[label]
            assert isinstance(value, torch.Tensor)
            if isinstance(value, RationalTensor):
                raise ValueError(
                    f"a query of {self.name!r} computes in floating point, which "
                    "exact numbers refuse: run it with float64 numbers"
                )
            value = value.to(dtype=torch.float64)
            number = float(value.detach())
            if self.layout.algebra is MARKOV and not (isfinite(number) and number >= 0):
                raise ValueError(
                    f"weight {label!r} of {self.name!r} must be a finite "
                    f"nonnegative real, got {number}"
                )
            if self.layout.algebra is LOG_PROB and not (
                number == -inf or isfinite(number)
            ):
                raise ValueError(
                    f"weight {label!r} of {self.name!r} must be a finite log "
                    f"weight or minus infinity, got {number}"
                )
            values.append(value)
        return tuple(values)

    @staticmethod
    def limits(record: object) -> tuple[int, int, int]:
        """Read and check the limits record.

        Parameters
        ----------
        record : object
            The runtime limits record.

        Returns
        -------
        tuple of int
            The state, work, and closure limits.

        Raises
        ------
        ValueError
            If a limit is negative.
        """
        fields = _limit_fields(record)
        result = []
        for label in _LIMIT_FIELDS:
            limit = host_index(fields[label], f"limit {label!r}")
            if limit < 0:
                raise ValueError(f"limit {label!r} must be nonnegative, got {limit}")
            result.append(limit)
        return result[0], result[1], result[2]

    def text(self, value: object) -> str:
        """Render one observed word as the concatenation of its symbol names.

        Parameters
        ----------
        value : object
            The runtime observation.

        Returns
        -------
        str
            The text.

        Raises
        ------
        ValueError
            If the tape is unobserved.
        """
        tape = self.adapter.tape
        assert tape is not None
        symbols = self.decode(tape, value)
        if symbols is None:
            raise ValueError(
                f"tape {tape} of {self.name!r} is unobserved and has no text"
            )
        alphabet = self.adapter.alphabets[tape]
        return "".join(alphabet[symbol] for symbol in symbols)

    def walk_path(
        self,
        machine: _Machine,
        walks: _PathWalks,
        path: _Path,
        values: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, ...], ...]]:
        """The weight, uses, and words of a path of the observation graph.

        Parameters
        ----------
        machine : _Machine
            The bound recipe.
        walks : _PathWalks
            The observation graph the path was selected in.
        path : _Path
            The path.
        values : tuple of torch.Tensor
            The live field values.

        Returns
        -------
        tuple
            The differentiable weight in the relation's algebra, the uses
            of each field, and the symbols the path writes on every tape.
        """
        topology = machine.topology
        slots = (
            walks._initial_by_state[path.initial],
            *(topology.arcs[arc].weight for arc in path.arcs),
            topology._final_slots[path.final],
        )
        index = torch.tensor(slots, dtype=torch.long)
        live = machine.slots(values).index_select(0, index)
        weight = live.sum() if machine.algebra is LOG_PROB else live.prod()
        with torch.enable_grad():
            theta = _theta(values, machine.algebra)
            used = machine.log_slots_at(theta).index_select(0, index).sum()
            # each slot is a monomial in the fields, so a path's uses are
            # integers, and constant in the weights
            counts = _uses(used, theta, False).round()
        symbols = tuple(
            tuple(
                label
                for arc in path.arcs
                if (label := topology.arcs[arc].labels[tape]) is not None
            )
            for tape in range(len(self.adapter.words))
        )
        return weight, counts, symbols

    def plan_path(
        self,
        evaluator: PlanEvaluator,
        slots: torch.Tensor,
        log_slots: torch.Tensor,
        weights: torch.Tensor,
        units: tuple[Units, ...],
        words: tuple[tuple[int, ...] | None, ...],
        generator: torch.Generator | None,
        work: int,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, ...], ...]]:
        """The best or a sampled path of a compiled plan, with its weight.

        Parameters
        ----------
        evaluator : PlanEvaluator
            The plan bound to its slots.
        slots : torch.Tensor
            The live slot weights in the relation's algebra.
        log_slots : torch.Tensor
            The log slot weights.
        weights : torch.Tensor
            The weight of each field in the relation's algebra, then of
            each constant of an optimized leaf.
        units : tuple
            The fields and constants each slot is the product of, with
            their exponents.
        words : tuple
            The observed symbols per tape, None where unobserved.
        generator : torch.Generator or None
            The source of a sampled path; None selects the best path.
        work : int
            The most arcs a sampled path may have when the plan is cyclic.

        Returns
        -------
        tuple
            The differentiable weight in the relation's algebra, the uses
            of each field, and the symbols the path writes on every tape.

        Raises
        ------
        ValueError
            If no accepting path has positive weight, or a cycle of weight
            above one leaves no path of maximum weight.
        RelationLimitError
            If a sampled path exceeds `work` arcs.
        """
        algebra = self.layout.algebra
        if generator is None:
            free = tuple(tape for tape, word in enumerate(words) if word is None)
            ranking = PathRanking(
                evaluator,
                weights.detach().tolist(),
                LOG_SEMIRING if algebra is LOG_PROB else REAL_SEMIRING,
                free,
                units,
            )
            path = ranking.best()
        else:
            sampler = PathSampler(evaluator, log_slots)
            path = sampler.draw(generator, work if evaluator.cyclic else None)
        used = path_slots(evaluator, path)
        live = slots.index_select(0, torch.tensor(used, dtype=torch.long))
        weight = live.sum() if algebra is LOG_PROB else live.prod()
        fields = len(self.adapter.fields)
        uses = [0] * fields
        for slot in used:
            for unit, exponent in units[slot]:
                if unit < fields:
                    uses[unit] += exponent
        counts = torch.tensor(uses, dtype=slots.dtype)
        written = path_words(evaluator, path)
        symbols = tuple(
            written[tape] if word is None else word for tape, word in enumerate(words)
        )
        return weight, counts, symbols

    def path_record(
        self,
        weight: torch.Tensor,
        counts: torch.Tensor,
        symbols: tuple[tuple[int, ...], ...],
        result_type: TypeExpr,
    ) -> object:
        """Assemble the weight, counts, and words of one path.

        Parameters
        ----------
        weight : torch.Tensor
            The path's weight in the relation's algebra.
        counts : torch.Tensor
            The uses of each field.
        symbols : tuple of tuple of int
            The symbols the path writes on every tape.
        result_type : TypeExpr
            The path record type.

        Returns
        -------
        object
            The path record, or its first-order encoding.
        """
        encoded = not isinstance(result_type, RecordType)
        labels = tuple(
            sorted(
                (
                    "weight",
                    "counts",
                    *(f"tape{k}" for k in range(len(self.adapter.words))),
                )
            )
        )
        words: list[RuntimeConstructor] = []
        for tape, (_, split_id, _) in enumerate(self.adapter.words):
            names = self.adapter.alphabets[tape]
            text = " ".join(names[symbol] for symbol in symbols[tape])
            if isinstance(result_type, RecordType):
                word_type = result_type.row.lookup(f"tape{tape}")
            else:
                assert isinstance(result_type, TypeApplication)
                word_type = result_type.arguments[labels.index(f"tape{tape}")]
            assert isinstance(word_type, TypeApplication)
            words.append(
                RuntimeConstructor(
                    constructor=split_id,
                    static_arguments=(),
                    fields=(text,),
                    result_type=word_type,
                )
            )
        entries = {
            "weight": weight,
            "counts": self.counts_record(counts, encoded),
            **{f"tape{tape}": word for tape, word in enumerate(words)},
        }
        return _build_record(entries, encoded)

    def counts_record(self, counts: torch.Tensor, encoded: bool) -> object:
        """Wrap one count per weights field as a record.

        Parameters
        ----------
        counts : torch.Tensor
            The counts in field order.
        encoded : bool
            Whether the module encodes records first order.

        Returns
        -------
        object
            The counts record or its encoding.
        """
        return _build_record(self._live(counts, 0), encoded)

    def _live(self, counts: torch.Tensor, axis: int) -> dict[str, object]:
        """Each live field's counts, from counts over every slot.

        Parameters
        ----------
        counts : torch.Tensor
            Counts with one entry per slot (field order, constants
            included) along ``axis``.
        axis : int
            The slot axis.

        Returns
        -------
        dict
            The counts of each live field by label.
        """
        return {
            label: value
            for label, value in zip(
                self.adapter.fields, counts.unbind(axis), strict=True
            )
            if label not in self.constants
        }

    @cached_property
    def recipe(self) -> _RecipeLeaves | None:
        """The derived relation as a recipe of primitive leaves, or None.

        None for a primitive relation (served by its own leaf and the
        wavefront) and for a recipe with an auto-intersection, whose delay
        certificate needs the materialized operand.
        """
        relation = self.adapter.relation
        if isinstance(relation, RationalRelationSpec):
            return None
        leaves = recipe_leaves(relation, self.adapter.owners)
        if isinstance(leaves.recipe, Leaf) or not lazy_supported(leaves.recipe):
            return None
        return leaves

    def recipe_in(self, options: EngineOptions) -> _RecipeLeaves | None:
        """The recipe this query evaluates under the engine switches, or None.

        A query whose answer is a function of the weighted relation (a path
        sum, a conditional, expected counts of the fields) reads the recipe
        with its constant leaves optimized when the `constants` switch is
        on; a query of the path law reads the authored recipe.

        Parameters
        ----------
        options : EngineOptions
            The engine switches.

        Returns
        -------
        _RecipeLeaves or None
            The recipe, or None where `recipe` is None.
        """
        if (
            self.recipe is None
            or not options.constants
            or self.adapter.operation not in _RELATIONAL
        ):
            return self.recipe
        return self._optimized(recipe_backend(options) == "arcweight")

    @lru_cache(maxsize=2)  # noqa: B019
    def _optimized(self, determinize: bool) -> _RecipeLeaves:
        """The recipe with its constant leaves optimized."""
        return recipe_leaves(
            self.adapter.relation, self.adapter.owners, True, determinize
        )

    @staticmethod
    @lru_cache(maxsize=64)
    def _extra(recipe: _RecipeLeaves) -> tuple[torch.Tensor, ...]:
        """The values of a recipe's slots after the fields, as tensors."""
        return tuple(
            torch.tensor(value, dtype=torch.float64) for value in recipe.constants
        )

    @lru_cache(maxsize=1024)  # noqa: B019
    def recipe_query(
        self,
        words: tuple[tuple[int, ...] | None, ...],
        states: int,
        work: int,
        closure: int | None,
        options: EngineOptions,
    ) -> RecipeQuery:
        """Compile one observation of the derived relation, observation first.

        Parameters
        ----------
        words : tuple
            The symbols of each observed tape, or None for an unobserved one.
        states, work : int
            The construction limits.
        closure : int or None
            The productive closure bound; zero refuses a cycle, None bounds
            nothing, for a query that closes no cycle.
        options : EngineOptions
            The engine switches.

        Returns
        -------
        RecipeQuery
            The compiled observation, cached across calls.
        """
        recipe = self.recipe_in(options)
        assert recipe is not None
        with _limits_except_size(self.name):
            return RecipeQuery(
                recipe.leaves,
                recipe.tables,
                recipe.recipe,
                len(self.adapter.fields) + len(recipe.constants),
                words,
                states,
                work,
                closure,
                options,
            )

    def _lazy(
        self,
        words: tuple[tuple[int, ...] | None, ...],
        values: tuple[torch.Tensor, ...],
        states: int,
        work: int,
        closure: int,
        result_type: TypeExpr,
        generator: torch.Generator | None,
    ) -> object:
        """Evaluate a query of a derived relation on its lazy plan.

        The slots of the plan are the weights fields, then the constant
        weights of optimized leaves, so the log slots are the log field
        values and expected counts are their derivatives.

        Parameters
        ----------
        words : tuple
            The observed symbols per tape, None where unobserved.
        values : tuple of torch.Tensor
            The live field values.
        states, work, closure : int
            The limits.
        result_type : TypeExpr
            The checked result type.
        generator : torch.Generator or None
            The source of randomness of a `sample` query.

        Returns
        -------
        object
            The query's value.

        Raises
        ------
        RelationLimitError
            If the lazy plan exceeds a limit (the caller then tries the
            materialized cascade).
        """
        options = current_options()
        operation = self.adapter.operation
        algebra = self.layout.algebra
        tracked = torch.is_grad_enabled() and any(v.requires_grad for v in values)
        recipe = self.recipe_in(options)
        assert recipe is not None
        values = (*values, *self._extra(recipe))
        stacked = torch.stack(values) if values else torch.zeros(0, dtype=torch.float64)
        log_slots = stacked if algebra is LOG_PROB else _markov_log_weights(stacked)
        # the best path closes no cycle, so the closure limit does not bound it
        bound = None if operation == "best" else closure
        query = self.recipe_query(words, states, work, bound, options)
        with _limits_except_size(self.name):
            if operation in ("best", "sample"):
                units = tuple(((slot, 1),) for slot in range(len(values)))
                weight, counts, symbols = self.plan_path(
                    query.evaluator,
                    stacked,
                    log_slots,
                    stacked,
                    units,
                    words,
                    generator,
                    work,
                )
                return self.path_record(weight, counts, symbols, result_type)
            if operation == "weight":
                if algebra is LOG_PROB:
                    return query.log_total(stacked)
                return query.real_total(stacked)
            if operation == "log_prob":
                inputs = self.layout.input_tapes
                marginal = self.recipe_query(
                    (*words[:inputs], *(None,) * (len(words) - inputs)),
                    states,
                    work,
                    closure,
                    options,
                )
                numerator = query.log_total(log_slots)
                denominator = marginal.log_total(log_slots)
                if not bool(torch.isfinite(denominator)):
                    raise ValueError(
                        f"the input observation of {self.name!r} has no accepting "
                        "path of positive weight, so it has no conditional law"
                    )
                return _conditional_log_ratio(numerator, denominator, LOG_PROB)
            if operation == "entropy":
                if not bool(torch.isfinite(query.log_total(log_slots.detach()))):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
                return query.entropy(log_slots, tracked)
            assert operation == "expected_counts"
            with torch.enable_grad():
                theta = _theta(values, algebra)
                total = query.log_total(theta)
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
                counts = _uses(total, theta, tracked)[: len(self.adapter.fields)]
            return self.counts_record(counts, not isinstance(result_type, RecordType))

    def _engine(
        self,
        machine: _Machine,
        words: tuple[tuple[int, ...] | None, ...],
        values: tuple[torch.Tensor, ...],
        closure: int,
        options: EngineOptions,
        result_type: TypeExpr,
        generator: torch.Generator | None,
    ) -> object:
        """Evaluate a query with the relation engine.

        Parameters
        ----------
        machine : _Machine
            The bound recipe.
        words : tuple
            The observed symbols per tape, None where unobserved.
        values : tuple of torch.Tensor
            The live field values.
        closure : int
            The closure limit.
        options : EngineOptions
            The engine switches.
        result_type : TypeExpr
            The checked result type.
        generator : torch.Generator or None
            The source of randomness of a `sample` query.

        Returns
        -------
        object
            The query's value.
        """
        operation = self.adapter.operation
        tracked = torch.is_grad_enabled() and any(v.requires_grad for v in values)
        with _limits(self.name):
            if operation in ("best", "sample"):
                # the best path closes no cycle, so the closure limit does
                # not bound it
                bound = None if operation == "best" else closure
                query = machine.observation(words, bound, options)
                weight, counts, symbols = self.plan_path(
                    query.evaluator,
                    machine.slots(values),
                    machine.log_slots(values),
                    torch.stack(values)
                    if values
                    else torch.zeros(0, dtype=torch.float64),
                    machine.slot_units,
                    words,
                    generator,
                    machine.work,
                )
                return self.path_record(weight, counts, symbols, result_type)
            query = machine.observation(words, closure, options)
            if operation == "weight":
                if machine.algebra is LOG_PROB:
                    return query.log_total(machine.slots(values))
                return query.real_total(machine.slots(values))
            if operation == "log_prob":
                inputs = machine.input_tapes
                marginal = machine.observation(
                    (*words[:inputs], *(None,) * (len(words) - inputs)),
                    closure,
                    options,
                )
                log_slots = machine.log_slots(values)
                numerator = query.log_total(log_slots)
                denominator = marginal.log_total(log_slots)
                if not bool(torch.isfinite(denominator)):
                    raise ValueError(
                        f"the input observation of {self.name!r} has no accepting "
                        "path of positive weight, so it has no conditional law"
                    )
                return _conditional_log_ratio(numerator, denominator, LOG_PROB)
            log_slots = machine.log_slots(values)
            if operation in ("expected_arc_counts", "entropy"):
                if not bool(torch.isfinite(query.log_total(log_slots.detach()))):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
            if operation == "expected_arc_counts":
                return query.arc_traversals(
                    log_slots, len(machine.topology.arcs), tracked
                )
            if operation == "entropy":
                return query.entropy(log_slots, tracked)
            assert operation == "expected_counts"
            with torch.enable_grad():
                theta = _theta(values, machine.algebra)
                total = query.log_total(machine.log_slots_at(theta))
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
                counts = _uses(total, theta, tracked)
            return self.counts_record(counts, not isinstance(result_type, RecordType))

    def evaluate(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate the selected query at the checked runtime arguments.

        A path-sum member (`weight`, `log_prob`, `expected_counts`,
        `entropy`) is evaluated as a batch of one, so a single call takes
        the batch kernels (ArcWeight's direct evaluation of fully observed
        words, cached plans for free tapes) and its path sums are one
        autograd node; the `batch` switch set to False, or any other member,
        takes the single-query path.

        Parameters
        ----------
        argument : object
            The observations, weights record, limits, and a sampling draw.
        result_type : TypeExpr
            The checked result type.

        Returns
        -------
        object
            The query's value.
        """
        adapter = self.adapter
        if adapter.operation != "text":
            assert isinstance(argument, tuple)
            with _solve_settings(argument[len(adapter.words) + 1]):
                return self._evaluate_in_scope(argument, result_type)
        return self._evaluate_in_scope(argument, result_type)

    def _evaluate_in_scope(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate the selected query under the settings already in force."""
        adapter = self.adapter
        options = current_options()
        if (
            options.enabled
            and options.batch is not False
            and adapter.operation in _BATCHED
            and adapter.operation != "expected_arc_counts"
        ):
            assert isinstance(argument, tuple)
            arity = len(adapter.words)
            (answer,) = self._answers(
                (tuple(argument[:arity]),),
                argument[arity],
                argument[arity + 1],
                batched=False,
            )
            if adapter.operation == "expected_counts":
                return self.counts_record(
                    answer, not isinstance(result_type, RecordType)
                )
            return answer
        return self._evaluate_single(argument, result_type)

    def _evaluate_single(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate the selected query on the single-query path.

        Parameters
        ----------
        argument : object
            The observations, weights record, limits, and a sampling draw.
        result_type : TypeExpr
            The checked result type.

        Returns
        -------
        object
            The query's value.
        """
        adapter = self.adapter
        assert isinstance(argument, tuple)
        if adapter.operation == "text":
            (word,) = argument
            return self.text(word)
        arity = len(adapter.words)
        words = tuple(
            self.decode(tape, value) for tape, value in enumerate(argument[:arity])
        )
        values = self.fields(argument[arity])
        states, work, closure = self.limits(argument[arity + 1])
        operation = adapter.operation
        options = current_options()
        generator = None
        if operation == "sample":
            seed = argument[arity + 2]
            assert isinstance(seed, torch.Tensor)
            generator = _seeded(seed)
        if (
            options.enabled
            and options.compile.lazy
            and operation != "expected_arc_counts"
            and self.recipe is not None
        ):
            try:
                return self._lazy(
                    words, values, states, work, closure, result_type, generator
                )
            except RelationLimitError:
                # the materialized cascade may fit where the lazy plan does
                # not; the query is refused only when both exceed the limits
                pass
        machine = self.machine(states, work)
        if options.enabled:
            return self._engine(
                machine, words, values, closure, options, result_type, generator
            )
        walks = machine.walks(words, closure)
        if operation == "weight":
            slots = machine.slots(values)
            with _limits(self.name):
                return walks._forward.evaluate(slots, machine.algebra)[0]
        if operation == "log_prob":
            log_slots = machine.log_slots(values)
            inputs = machine.input_tapes
            marginal = machine.walks(
                (*words[:inputs], *(None,) * (len(words) - inputs)), closure
            )
            numerator = machine.log_total(walks, log_slots)
            denominator = machine.log_total(marginal, log_slots)
            if not bool(torch.isfinite(denominator)):
                raise ValueError(
                    f"the input observation of {self.name!r} has no accepting "
                    "path of positive weight, so it has no conditional law"
                )
            return _conditional_log_ratio(numerator, denominator, LOG_PROB)
        if operation == "expected_arc_counts":
            log_slots = machine.log_slots(values)
            with _limits(self.name):
                total = machine.log_total(walks, log_slots)
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
                counts = walks.counts(log_slots, LOG_PROB)
            result = counts.counts.new_zeros((len(machine.topology.arcs),))
            if counts.arc_ids:
                index = torch.tensor(counts.arc_ids, dtype=torch.long)
                result = result.index_add(0, index, counts.counts)
            return result
        if operation == "entropy":
            log_slots = machine.log_slots(values)
            with _limits(self.name):
                return walks.statistics(log_slots, LOG_PROB, None, None, None).entropy
        if operation == "expected_counts":
            tracked = torch.is_grad_enabled() and any(v.requires_grad for v in values)
            with torch.enable_grad():
                theta = _theta(values, machine.algebra)
                total = machine.log_total(walks, machine.log_slots_at(theta))
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"the observation of {self.name!r} has no accepting path "
                        "of positive weight, so it has no path law"
                    )
                counts = _uses(total, theta, tracked)
            return self.counts_record(counts, not isinstance(result_type, RecordType))
        log_slots = machine.log_slots(values).detach()
        if operation == "best":
            with _limits(self.name):
                path = _best(walks, log_slots.tolist())
        else:
            assert generator is not None
            with _limits(self.name):
                drawn = walks._draw(
                    log_slots,
                    LOG_PROB,
                    generator,
                    work if walks._cyclic else None,
                )
            assert drawn is not None
            path = _Path(
                initial=drawn.initial_state,
                arcs=drawn.arc_ids,
                final=drawn.final_state,
            )
        weight, counts, symbols = self.walk_path(machine, walks, path, values)
        return self.path_record(weight, counts, symbols, result_type)

    def recipe_kernel(self, options: EngineOptions) -> ObservedKernel | None:
        """ArcWeight's direct evaluation of fully observed words of the recipe.

        Parameters
        ----------
        options : EngineOptions
            The engine switches, which choose the recipe (`recipe_in`).

        Returns
        -------
        ObservedKernel or None
            The kernel, or None for a query with no recipe.
        """
        recipe = self.recipe_in(options)
        if recipe is None:
            return None
        return self._recipe_kernel(recipe)

    @lru_cache(maxsize=4)  # noqa: B019
    def _recipe_kernel(self, recipe: _RecipeLeaves) -> ObservedKernel:
        """The observed kernel of one recipe, built once."""
        return ObservedKernel(
            recipe.leaves,
            recipe.tables,
            recipe.recipe,
            len(self.adapter.fields) + len(recipe.constants),
        )

    @lru_cache(maxsize=8)  # noqa: B019
    def machine_kernel(self, states: int, work: int) -> ObservedKernel:
        """ArcWeight's direct evaluation of fully observed words of the machine."""
        leaf, tables = self.machine(states, work).arrays
        count = int(
            max(tables.arc_slot.max(initial=-1), tables.final_slot.max(initial=-1))
        )
        return ObservedKernel(
            (leaf,), ((tables, np.arange(count + 1)),), Leaf(index=0), count + 1
        )

    def _single_item(
        self,
        index: int,
        observation: object,
        record: object,
        limits: object,
        batched: bool = True,
    ) -> torch.Tensor:
        """One item of a batch through the single-query path, as a tensor."""
        assert isinstance(observation, tuple)
        try:
            value = self._evaluate_single((*observation, record, limits), _ENCODED)
        except (ValueError, ArithmeticError, RelationLimitError) as error:
            if not batched:
                raise
            raise type(error)(
                f"{_item_prefix(index, batched, self.name)}{error}"
            ) from error
        if self.adapter.operation != "expected_counts":
            assert isinstance(value, torch.Tensor)
            return value
        entries = _read_record(value, self.public_fields)
        zero = torch.zeros((), dtype=torch.float64)
        # a constant has no count field; its entry is never read back
        return torch.stack(
            [
                zero if label in self.constants else torch.as_tensor(entries[label])
                for label in self.adapter.fields
            ]
        )

    def evaluate_batch(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate one query over a batch of observations as one engine call.

        Item ``i`` of the result equals the single query on item ``i``;
        a failure of item ``i`` names ``i``. The items share the weights
        and limits; their path sums are one autograd node
        (`quivers.core.relations.engine.batch.batch_totals`).

        Parameters
        ----------
        argument : object
            ``(observations, weights, limits)``, observations a tuple over
            items of one word (or the unobserved value) per tape.
        result_type : TypeExpr
            The checked result type: a tensor over items, or a counts record
            whose fields have a leading item axis (or its first-order
            encoding).

        Returns
        -------
        object
            The answers, in item order.
        """
        assert isinstance(argument, tuple) and len(argument) == 3
        observations, record, limits = argument
        assert isinstance(observations, tuple)
        operation = self.adapter.operation
        if operation not in _BATCHED:
            raise ValueError(f"{self.name}.{operation} has no batched form")
        with _solve_settings(limits):
            answers = self._answers(observations, record, limits)
        if not answers:
            stacked = torch.zeros(
                (0, len(self.adapter.fields))
                if operation == "expected_counts"
                else (0,),
                dtype=torch.float64,
            )
        else:
            stacked = torch.stack(answers)
        if operation != "expected_counts":
            return stacked
        return _build_record(
            self._live(stacked, 1), not isinstance(result_type, RecordType)
        )

    def _answers(
        self,
        observations: tuple[object, ...],
        record: object,
        limits: object,
        batched: bool = True,
    ) -> list[torch.Tensor]:
        """The answers of a batch, one tensor per item (counts in field order)."""
        operation = self.adapter.operation
        arity = len(self.adapter.words)
        words: list[tuple[tuple[int, ...] | None, ...]] = []
        for index, observation in enumerate(observations):
            assert isinstance(observation, tuple) and len(observation) == arity
            try:
                words.append(
                    tuple(
                        self.decode(tape, value)
                        for tape, value in enumerate(observation)
                    )
                )
            except ValueError as error:
                raise ValueError(
                    f"{_item_prefix(index, batched, self.name)}{error}"
                ) from error
        values = self.fields(record)
        states, work, closure = self.limits(limits)
        options = current_options()
        tracked = torch.is_grad_enabled() and any(v.requires_grad for v in values)
        singly = (
            not options.enabled
            or options.batch is False
            or operation == "expected_arc_counts"
            or (tracked and operation in ("entropy", "expected_counts"))
        )
        if singly:
            answers = [
                self._single_item(index, observation, record, limits, batched)
                for index, observation in enumerate(observations)
            ]
        else:
            answers = self._batched(
                words,
                observations,
                values,
                record,
                limits,
                states,
                work,
                closure,
                options,
                batched,
            )
        return answers

    def _batched(
        self,
        words: list[tuple[tuple[int, ...] | None, ...]],
        observations: tuple[object, ...],
        values: tuple[torch.Tensor, ...],
        record: object,
        limits: object,
        states: int,
        work: int,
        closure: int,
        options: EngineOptions,
        batched: bool = True,
    ) -> list[torch.Tensor]:
        """The answers of a batch on the batch kernels, one per item."""
        operation = self.adapter.operation
        algebra = self.layout.algebra
        lazy = options.compile.lazy and self.recipe is not None
        machine: _Machine | None = None
        if lazy:
            recipe = self.recipe_in(options)
            assert recipe is not None
            values = (*values, *self._extra(recipe))
        stacked = torch.stack(values) if values else torch.zeros(0, dtype=torch.float64)
        if lazy:
            kernel = self.recipe_kernel(options)

            def slots_of(theta: torch.Tensor) -> torch.Tensor:
                return theta

            real_slots = stacked
            log_slots = stacked if algebra is LOG_PROB else _markov_log_weights(stacked)
        else:
            try:
                machine = self.machine(states, work)
            except ValueError, RelationLimitError:
                return [
                    self._single_item(index, observation, record, limits, batched)
                    for index, observation in enumerate(observations)
                ]
            kernel = self.machine_kernel(states, work)
            slots_of = machine.log_slots_at
            real_slots = machine.slots(values)
            log_slots = machine.log_slots(values)

        def compile_item(
            observation: tuple[tuple[int, ...] | None, ...], slots: torch.Tensor
        ) -> BatchItem | None:
            assert kernel is not None
            if kernel.admits(observation, states, work, closure, options, slots):
                observed = tuple(w for w in observation if w is not None)
                return BatchItem(query=None, words=observed, observed=True)
            try:
                if lazy:
                    query = self.recipe_query(
                        observation, states, work, closure, options
                    )
                else:
                    assert machine is not None
                    query = machine.observation(observation, closure, options)
            except ValueError, ArithmeticError, RelationLimitError:
                return None
            return BatchItem(query=query, words=query.words)

        def single(observation: tuple[tuple[int, ...] | None, ...], semiring: str):
            def evaluate(inputs: torch.Tensor) -> torch.Tensor:
                if lazy:
                    query = self.recipe_query(
                        observation, states, work, closure, options
                    )
                else:
                    assert machine is not None
                    query = machine.observation(observation, closure, options)
                if semiring == "log":
                    return query._log_total(inputs)
                return query.evaluator.forward(inputs, REAL_SEMIRING)

            return evaluate

        def totals(
            batch: list[tuple[tuple[int, ...] | None, ...]],
            slots: torch.Tensor,
            semiring: str,
        ) -> tuple[list[torch.Tensor | None], torch.Tensor]:
            """Path sums of the items that compile; None for the others."""
            items = [compile_item(observation, slots) for observation in batch]
            kept = [i for i, item in enumerate(items) if item is not None]
            result: list[torch.Tensor | None] = [None] * len(batch)
            try:
                found, rows = batch_totals(
                    [items[i] for i in kept],  # type: ignore[misc]
                    slots,
                    semiring,
                    kernel,
                    lambda j: single(batch[kept[j]], semiring),
                )
            except ValueError, ArithmeticError, RelationLimitError:
                # a refusal: every item takes the single path, which names it
                return result, slots.new_zeros((len(batch), len(slots)))
            full = rows.new_zeros((len(batch), rows.shape[1] if rows.ndim == 2 else 0))
            for position, i in enumerate(kept):
                result[i] = found[position]
                if rows.ndim == 2 and len(kept):
                    full[i] = rows[position]
            return result, full

        def fill(
            answers: list[torch.Tensor | None],
        ) -> list[torch.Tensor]:
            return [
                answer
                if answer is not None
                else self._single_item(
                    index, observations[index], record, limits, batched
                )
                for index, answer in enumerate(answers)
            ]

        if operation == "weight":
            if algebra is LOG_PROB:
                return fill(totals(words, log_slots, "log")[0])
            return fill(totals(words, real_slots, "real")[0])
        if operation == "log_prob":
            inputs = self.layout.input_tapes
            marginals = [(*w[:inputs], *(None,) * (len(w) - inputs)) for w in words]
            distinct = list(dict.fromkeys(marginals))
            numerators, _ = totals(words, log_slots, "log")
            denominators, _ = totals(distinct, log_slots, "log")
            position = {marginal: i for i, marginal in enumerate(distinct)}
            answers: list[torch.Tensor | None] = []
            for index, (numerator, marginal) in enumerate(
                zip(numerators, marginals, strict=True)
            ):
                denominator = denominators[position[marginal]]
                if numerator is None or denominator is None:
                    answers.append(None)
                    continue
                if not bool(torch.isfinite(denominator)):
                    raise ValueError(
                        f"{_item_prefix(index, batched, self.name)}the input "
                        f"observation of {self.name!r} has no accepting path of "
                        "positive weight, so it has no conditional law"
                    )
                try:
                    answers.append(
                        _conditional_log_ratio(numerator, denominator, LOG_PROB)
                    )
                except (ValueError, ArithmeticError) as error:
                    if not batched:
                        raise
                    raise type(error)(
                        f"{_item_prefix(index, batched, self.name)}{error}"
                    ) from error
            return fill(answers)
        if operation == "entropy":
            found, rows = totals(words, log_slots.detach(), "log")
            answers = []
            for index, total in enumerate(found):
                if total is None:
                    answers.append(None)
                    continue
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"{_item_prefix(index, batched, self.name)}the "
                        f"observation of {self.name!r} has no accepting path of "
                        "positive weight, so it has no path law"
                    )
                uses = rows[index]
                used = torch.where(
                    uses != 0, uses * log_slots.detach(), torch.zeros_like(uses)
                )
                answers.append(total - used.sum())
            return fill(answers)
        assert operation == "expected_counts"
        with torch.enable_grad():
            theta = _theta(values, algebra)
            slots = slots_of(theta)
            found, _ = totals(words, slots, "log")
            answers = []
            for index, total in enumerate(found):
                if total is None:
                    answers.append(None)
                    continue
                if not bool(torch.isfinite(total)):
                    raise ValueError(
                        f"{_item_prefix(index, batched, self.name)}the "
                        f"observation of {self.name!r} has no accepting path of "
                        "positive weight, so it has no path law"
                    )
                if not theta.numel():
                    answers.append(theta.detach())
                    continue
                (gradient,) = torch.autograd.grad(
                    total, theta, retain_graph=True, allow_unused=True
                )
                fields = len(self.adapter.fields)
                answers.append(
                    torch.zeros_like(theta.detach()[:fields])
                    if gradient is None
                    else gradient.detach()[:fields]
                )
        return fill(answers)


_QUERIES: OrderedDict[tuple[TextRelationQuery, str], _Query] = OrderedDict()
"""Query runtimes by relation and name, so every run of a module shares its plans."""

_QUERY_CACHE_SIZE = 256
"""The most query runtimes kept; each holds its own bounded plan caches."""


def _query_for(adapter: TextRelationQuery, name: str) -> _Query:
    """The shared query runtime of a relation query, created on first use.

    A handler is attached afresh for every run of a module (each step of a
    fit, each draw), but the relation, its tapes and its operation are the
    same, so the runtime and its compiled plans are kept across runs, keyed
    by the query descriptor's content.

    Parameters
    ----------
    adapter : TextRelationQuery
        The query descriptor.
    name : str
        The relation named in diagnostics.

    Returns
    -------
    _Query
        The runtime.
    """
    key = (adapter, name)
    query = _QUERIES.get(key)
    if query is None:
        query = _Query(adapter, name)
        _QUERIES[key] = query
        if len(_QUERIES) > _QUERY_CACHE_SIZE:
            _QUERIES.popitem(last=False)
    else:
        _QUERIES.move_to_end(key)
    return query


def text_relation_handler(
    definition: HandlerDef, adapter: TextRelationQuery
) -> RuntimeHandler:
    """Serve a generated relation query on the reference machine.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : TextRelationQuery
        The descriptor attached to the checked handler.

    Returns
    -------
    RuntimeHandler
        A linear sparse relation query attachment.
    """
    name = definition.name.rsplit(".", 2)[0]
    query = _query_for(adapter, name)
    result = definition.output_type
    operation = adapter.operation

    def evaluate(argument: object, _context: ClauseContext) -> object:
        """Evaluate the query at the checked runtime arguments.

        Parameters
        ----------
        argument : object
            The request's argument.
        _context : ClauseContext
            The current handler context, unused by the query.

        Returns
        -------
        object
            The query's value.
        """
        return query.evaluate(argument, result)

    def valid(value: object) -> bool:
        """Check the result's runtime representation against its type.

        Parameters
        ----------
        value : object
            The candidate result.

        Returns
        -------
        bool
            Whether the candidate has the shape of the result type.
        """
        if isinstance(result, RecordType):
            return isinstance(value, RuntimeRecord) and value.labels == (
                result.row.labels
            )
        if result == STRING:
            return isinstance(value, str)
        if operation == "expected_arc_counts":
            return (
                isinstance(value, torch.Tensor)
                and value.ndim == 1
                and value.is_floating_point()
            )
        if isinstance(result, TypeApplication) and result.arguments:
            # a first-order encoding of a counts or path record
            return isinstance(value, tuple) and len(value) == len(result.arguments)
        return (
            isinstance(value, torch.Tensor)
            and value.shape == ()
            and value.is_floating_point()
        )

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=result,
        key=definition.name,
    )
    return runtime.with_(definition=definition)


def text_relation_batch_handler(
    definition: HandlerDef, adapter: TextRelationQuery
) -> RuntimeHandler:
    """Serve a batched relation query (``R.<member>.batch``) on the reference machine.

    The request's argument is ``(observations, weights, limits)``, with one
    tuple of words per item; the answer is a tensor over the items, or a
    counts record whose fields have a leading item axis. The descriptor is
    the single member's: its operation names the member.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : TextRelationQuery
        The descriptor of the member the batch applies.

    Returns
    -------
    RuntimeHandler
        The batched query attachment.
    """
    name = definition.name.split(".", 1)[0]
    query = _query_for(adapter, name)
    result = definition.output_type

    def evaluate(argument: object, _context: ClauseContext) -> object:
        """Evaluate the batch at the checked runtime arguments."""
        return query.evaluate_batch(argument, result)

    def valid(value: object) -> bool:
        """Check the result's runtime representation against its type."""
        if isinstance(result, RecordType):
            return isinstance(value, RuntimeRecord)
        if isinstance(value, tuple):
            return all(isinstance(item, torch.Tensor) for item in value)
        return isinstance(value, torch.Tensor) and value.ndim >= 1

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=result,
        key=definition.name,
    )
    return runtime.with_(definition=definition)


__all__ = [
    "LIMITS_TYPE",
    "as_cascade",
    "carrier_type",
    "query_types",
    "record_types",
    "relation_layout",
    "text_relation_batch_handler",
    "text_relation_handler",
    "validate_text_relation",
    "slot_constants",
    "weight_fields",
]
