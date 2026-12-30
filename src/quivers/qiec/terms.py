"""Stable value and computation terms for QIEC.

Terms contain no Python callables.  Runtime values and handler bodies cross
the boundary only through stable attachment and handler identifiers.
"""

from __future__ import annotations

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
import didactic.api as dx

from collections.abc import Callable
from typing import Literal

from quivers.qiec.evidence import EqualityEvidence
from quivers.qiec.identifiers import (
    AttachmentId,
    ComputationId,
    ConstructorId,
    DistributionId,
    DynamicAddressFrame,
    EffectInstanceId,
    HandlerId,
    PrimitiveId,
    SiteId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.kinds import Telescope
from quivers.qiec.types import (
    EffectRef,
    IndexTerm,
    StaticArgument,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
)


class Local(QiecModel):
    """A typed binder for a runtime value.

    Locals are compared by identity of name and type together, so two
    binders of the same name at different types are distinct.

    Parameters
    ----------
    name
        The binder's display name.
    type
        The type of every value bound to it.
    """

    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class Var(QiecModel):
    """Reference to a bound local.

    Parameters
    ----------
    local
        The binder being referenced.
    tag
        The serialization discriminator; always ``"var"``.
    """

    local: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["var"] = "var"


type LiteralData = None | bool | int | float | str | bytes | tuple[LiteralData, ...]
"""The host data a literal carries: a scalar, bytes, or a tuple of literal data."""


class LiteralValue(QiecModel):
    """A literal host value at a primitive or tuple type.

    Parameters
    ----------
    value
        The literal's data: ``None``, a bool, int, float, str, bytes, or a
        tuple of literal data.
    type
        The literal's type.
    tag
        The serialization discriminator; always ``"literal"``.
    """

    value: LiteralData = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["literal"] = "literal"


class ConstructorValue(QiecModel):
    """Application of a declared constructor to static and value arguments.

    Parameters
    ----------
    constructor
        The stable identity of the constructor applied.
    static_arguments
        The constructor's telescope instantiation, in binder order.
    fields
        The field values, in declaration order.
    result_type
        The indexed family type the application inhabits.
    tag
        The serialization discriminator; always ``"constructor"``.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["constructor"] = "constructor"


class EvidenceValue(QiecModel):
    """Kernel-checked equality evidence used as a value.

    Parameters
    ----------
    evidence
        The evidence term.
    tag
        The serialization discriminator; always ``"evidence"``.
    """

    evidence: EqualityEvidence = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["evidence"] = "evidence"


class AttachmentRef(QiecModel):
    """A stable reference to a runtime-owned host value.

    Parameters
    ----------
    attachment
        The identity under which a runtime provider binds the host value.
    type
        The type the bound value must inhabit.
    tag
        The serialization discriminator; always ``"attachment"``.
    """

    attachment: AttachmentId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["attachment"] = "attachment"


class TransportValue(QiecModel):
    """Transport a value along kernel-checked equality evidence.

    Parameters
    ----------
    evidence
        The equality the value is carried across.
    value
        The value at the equality's left type.
    target_type
        The type the transported value inhabits, which the equality's right
        side determines.
    tag
        The serialization discriminator; always ``"transport"``.
    """

    evidence: EqualityEvidence = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    target_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["transport"] = "transport"


class PrimitiveApplication(QiecModel):
    """Application of a pure primitive from the closed registry.

    The primitive is named nominally and its signature is fixed, so the
    checker validates the arguments against the registry and a backend
    renders the name it knows or refuses the capability; nothing is
    resolved by inspecting a runtime value.

    Parameters
    ----------
    primitive
        The stable identity of the primitive applied.
    name
        The primitive's nominal name, as the registry spells it.
    arguments
        The value arguments, one per parameter.
    result_type
        The primitive's result type.
    origin
        The application's source location.
    tag
        The serialization discriminator; always ``"primitive"``.
    """

    primitive: PrimitiveId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["primitive"] = "primitive"


class TupleValue(QiecModel):
    """Construction of a finite product from its components.

    Parameters
    ----------
    items
        The component values, in order.
    result_type
        The product type of the components.
    tag
        The serialization discriminator; always ``"tuple"``.
    """

    items: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["tuple"] = "tuple"


class TensorValue(QiecModel):
    """Construction of a tensor from its entries along the outermost axis.

    A rank-one tensor lists its elements; a tensor of higher rank lists
    the tensors one rank lower that are its slices, all of one shape, so
    a matrix literal is a tensor of row tensors.

    Parameters
    ----------
    items
        The entries along the outermost axis, in order.
    result_type
        The ``Tensor`` type constructed, whose leading dimension is the
        number of entries.
    tag
        The serialization discriminator; always ``"tensor"``.
    """

    items: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["tensor"] = "tensor"


class Projection(QiecModel):
    """Select a component of a product or an admitted nominal record local.

    The latter is a direct variable of an exact, closed, unindexed singleton
    layout over ordinary scalars and products. Its index is a declared field
    ordinal and is checked against the actual nominal constructor.

    Parameters
    ----------
    value
        The product value projected from.
    position
        The zero-based component selected.
    result_type
        The selected component's type.
    tag
        The serialization discriminator; always ``"projection"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    position: int
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["projection"] = "projection"


class PlateAxis(QiecModel):
    """One axis of a plated distribution.

    Parameters
    ----------
    name
        The axis's source name, the object it ranges over.
    size
        The axis's extent, an index term of the nat sort.
    tag
        The serialization discriminator; always ``"plate_axis"``.
    """

    name: str
    size: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["plate_axis"] = "plate_axis"


class PlateShape(QiecModel):
    """The plate a distribution is constructed over.

    Batch axes replicate the distribution independently, one draw per
    position, each scored on its own; event axes join the draws along
    them into one event, scored together. The trailing event axes are
    the family's own event dimensions when it has any; any leading ones
    extend a scalar family's event.

    Parameters
    ----------
    batch
        The independent replication axes, outermost first.
    event
        The joint axes, outermost first.
    tag
        The serialization discriminator; always ``"plate_shape"``.
    """

    batch: tuple[PlateAxis, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    event: tuple[PlateAxis, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["plate_shape"] = "plate_shape"

    @property
    def empty(self) -> bool:
        """Whether the plate has no axes at all.

        Returns
        -------
        bool
            ``True`` when neither batch nor event axes are declared.
        """
        return not self.batch and not self.event


class DistributionValue(QiecModel):
    """Construction of a distribution from a family of the semantic registry.

    The family is named nominally and its parameters are supplied by name,
    so the term records which parameterization the source used and a
    backend renders the spelling it knows without inspecting values. A
    plate replicates the family over batch axes and joins draws along
    event axes; a parameter may then be a tensor whose leading dimensions
    are the plate's axes, all of them in order. One that varies along some of
    them alone is laid out over them all, by the term that forms it.

    Parameters
    ----------
    family
        The stable identity of the family applied.
    name
        The family's source name, as the registry spells it.
    arguments
        The parameters supplied, each named, in source order.
    result_type
        The ``Sampleable`` type of the constructed distribution.
    origin
        The construction's source location.
    plate
        The plate the distribution is constructed over; empty for one
        draw of the family.
    static_arguments
        The sizes written for the static binders of a declared family, in
        the order of its telescope; empty when the shapes of the
        parameters and of the value fix every binder.
    tag
        The serialization discriminator; always ``"distribution"``.
    """

    family: DistributionId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    arguments: tuple[tuple[str, Value], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    plate: PlateShape = dx.field(
        default=PlateShape(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    static_arguments: tuple[IndexTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["distribution"] = "distribution"


class BijectorValue(QiecModel):
    """Construction of a bijection from a registered bijector.

    The bijector is named nominally, as its contract
    ([`BijectorContract`][quivers.qiec.bijectors.BijectorContract]) names
    it, and its parameters are supplied by name. A pushforward takes the
    bijection, or a tuple of them applied in order, as its ``transforms``.

    Parameters
    ----------
    bijector
        The bijector's registered name.
    arguments
        The parameters supplied, each named, in the contract's order.
    inverted
        Whether the construction is the bijector's inverse: its domain is
        the bijector's codomain and its forward map the bijector's
        inverse.
    result_type
        ``Bijection[A](domain, codomain)``: the shapes of the values the
        construction takes and returns.
    tag
        The serialization discriminator; always ``"bijector"``.
    """

    bijector: str
    arguments: tuple[tuple[str, Value], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    inverted: bool = False
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["bijector"] = "bijector"


class Gather(QiecModel):
    """Selection along the outermost axis of a tensor.

    Parameters
    ----------
    value
        The tensor selected from.
    index
        An ``Int`` selecting one slice, or an ``Int`` tensor selecting a
        slice per entry.
    result_type
        The selection's type: the slice type for an integer index, or
        a tensor of slices shaped like the index tensor.
    tag
        The serialization discriminator; always ``"gather"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    index: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["gather"] = "gather"


class WeightSum(QiecModel):
    """The total of a tensor of log weights.

    Parameters
    ----------
    value
        A ``LogWeight`` tensor of any shape, or a ``LogWeight``.
    tag
        The serialization discriminator; always ``"weight_sum"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["weight_sum"] = "weight_sum"


class SegmentSum(QiecModel):
    """Per-group totals of a vector of log weights.

    Parameters
    ----------
    value
        A ``LogWeight[Fin n]``.
    index
        A ``Int[Fin n]`` naming each entry's group.
    groups
        The number of groups, an index term of the nat sort.
    result_type
        ``LogWeight[Fin groups]``.
    tag
        The serialization discriminator; always ``"segment_sum"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    index: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    groups: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["segment_sum"] = "segment_sum"


class KernelMatrix(QiecModel):
    """A positive-definite covariance over input locations.

    The ``rbf`` matrix has entries
    ``amplitude^2 exp(-(x_i - x_j)^2 / (2 length_scale^2))``, with
    ``jitter`` added on the diagonal.

    Parameters
    ----------
    inputs
        A ``Real[Fin n]`` of locations.
    kernel
        The kernel's name; ``"rbf"`` is the squared-exponential kernel.
    length_scale
        The kernel's length scale, a positive ``Real``.
    amplitude
        The kernel's amplitude, a positive ``Real`` whose square scales
        the matrix.
    jitter
        The diagonal added for numerical positive definiteness.
    result_type
        ``Real[Fin n, Fin n]``.
    tag
        The serialization discriminator; always ``"kernel_matrix"``.
    """

    inputs: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    kernel: str
    length_scale: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    amplitude: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    jitter: float
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["kernel_matrix"] = "kernel_matrix"


type ReductionOperator = Literal[
    "sum", "mean", "max", "min", "logsumexp", "prod", "projective_tree_partition"
]
"""The reductions of a whole tensor to one number."""

type RowwiseOperator = Literal["softmax", "log_softmax", "cumsum", "sort", "normalize"]
"""The operations along a tensor's last axis that keep its shape."""


class Reduction(QiecModel):
    """A number summarizing every entry of a tensor.

    Parameters
    ----------
    operator
        The reduction.
    value
        A tensor of reals, or of integers for ``sum``, ``max``, ``min``,
        and ``prod``. ``projective_tree_partition`` takes a nonempty square
        score matrix in head-by-dependent order with a final artificial root.
    result_type
        The element type.
    tag
        The serialization discriminator; always ``"reduction"``.
    """

    operator: ReductionOperator = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["reduction"] = "reduction"


class DppLogProb(QiecModel):
    """A finite Gram determinantal point process's subset log probability.

    Parameters
    ----------
    features
        A rank-two real tensor with one row per ground item.
    membership
        A rank-one Boolean tensor with the same ground-item extent.
    origin
        The application's source location.
    tag
        The serialization discriminator; always ``"dpp_log_prob"``.
    """

    features: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    membership: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["dpp_log_prob"] = "dpp_log_prob"


class DirectedTreeLogPartition(QiecModel):
    """The log total mass of directed spanning trees rooted at one node.

    Parameters
    ----------
    scores
        The square real edge-score tensor in parent-by-child order.
    root
        The integer node index.
    mask
        The equally shaped Boolean tensor of permitted edges.
    origin
        The application's source location.
    tag
        The serialization discriminator.
    """

    scores: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    root: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    mask: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["directed_tree_log_partition"] = "directed_tree_log_partition"


class Rowwise(QiecModel):
    """An operation along a tensor's last axis keeping its shape.

    Parameters
    ----------
    operator
        The operation.
    value
        A tensor of reals.
    result_type
        The tensor's own type.
    tag
        The serialization discriminator; always ``"rowwise"``.
    """

    operator: RowwiseOperator = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["rowwise"] = "rowwise"


type KernelOptionValue = bool | int | float | str | IndexTerm
"""A static option of a tensor kernel: a literal, or an index term for an extent."""


class KernelOption(QiecModel):
    """One named static option of a tensor-kernel application.

    Parameters
    ----------
    name
        The option's name, as the kernel's registry entry declares it.
    value
        Its value: a Boolean, integer, real or string literal, or an index
        term of the ``Nat`` sort when the option states an extent.
    tag
        The serialization discriminator; always ``"kernel_option"``.
    """

    name: str
    value: KernelOptionValue = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["kernel_option"] = "kernel_option"


class TensorKernel(QiecModel):
    """The application of a registered tensor kernel to its operands.

    A tensor kernel is a builtin whose value is a whole-tensor computation
    with no finite expression in selections and sums: a factorization, a
    solve, a decomposition, a transform. Its meaning, shape and sort rule,
    and implementation are declared once in the kernel registry
    (``quivers.qiec.kernels.TENSOR_KERNELS``); this term only names the
    kernel, so every kernel shares one checker, evaluator, substitution,
    serialization, content hash and transpile path.

    Parameters
    ----------
    kernel
        The registry name of the kernel, which is the QVR builtin's name.
    arguments
        The runtime operands, in the kernel's declared order. An omitted
        optional operand is absent from the tail.
    options
        The static options, sorted by name, with every default filled in.
    result_type
        The type the kernel's rule assigns: a tensor, a product, or a
        record whose fields are the kernel's declared outputs.
    tag
        The serialization discriminator; always ``"tensor_kernel"``.
    """

    kernel: str
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    options: tuple[KernelOption, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["tensor_kernel"] = "tensor_kernel"


class Comprehension(QiecModel):
    """A tensor built by evaluating a body at every index of an axis.

    Parameters
    ----------
    binder
        The ``Int`` local the body reads the index through.
    extent
        The axis's extent, an index term of the nat sort.
    body
        The entry at each index.
    result_type
        ``T[Fin extent]`` for the body's type ``T``, or, when the
        body is itself a tensor, the tensor with ``extent`` prepended.
    tag
        The serialization discriminator; always ``"comprehension"``.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["comprehension"] = "comprehension"


class IndexFold(QiecModel):
    """A value folded over every index of an axis, in order.

    The accumulator starts at ``initial``; at each index ``0, 1, ...,
    extent - 1`` the body is evaluated with the accumulator and the index
    bound, and its value is the next accumulator. The extent is an index
    term, so the term's size does not depend on it.

    Parameters
    ----------
    binders
        The accumulator local and the ``Int`` index local, in that order.
    extent
        The axis's extent, an index term of the nat sort.
    initial
        The first accumulator, outside the binders' scope.
    body
        The next accumulator, read with both binders in scope.
    result_type
        The accumulator's type, which ``initial`` and ``body`` share.
    tag
        The serialization discriminator; always ``"index_fold"``.
    """

    binders: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    initial: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_fold"] = "index_fold"


class IndexScan(QiecModel):
    """Every accumulator of a fold over the indices of an axis, in order.

    The accumulator starts at ``initial``; at each index ``0, 1, ...,
    extent - 1`` the body is evaluated with the accumulator and the index
    bound, and its value is the next accumulator. The result stacks the
    accumulators after each step along a new leading axis, so its entry
    ``k`` is the :class:`IndexFold` of the same body over the first
    ``k + 1`` indices; ``initial`` itself is not an entry. The extent is
    an index term, so the term's size does not depend on it.

    Parameters
    ----------
    binders
        The accumulator local and the ``Int`` index local, in that order.
    extent
        The axis's extent, an index term of the nat sort.
    initial
        The first accumulator, outside the binders' scope.
    body
        The next accumulator, read with both binders in scope.
    result_type
        ``T[Fin extent]`` for the accumulator's type ``T``, or, when that
        is itself a tensor, the tensor with ``extent`` prepended.
    tag
        The serialization discriminator; always ``"index_scan"``.
    """

    binders: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    initial: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_scan"] = "index_scan"


class ConditionalValue(QiecModel):
    """Evaluate exactly one pure branch selected by a scalar Boolean.

    Parameters
    ----------
    condition
        Scalar Boolean deciding which branch is evaluated.
    then, otherwise
        Equally typed branches; the inactive branch is not evaluated.
    result_type
        The common branch type, including its tensor or sampleable indices.
    tag
        Serialization discriminator, always ``conditional_value``.
    """

    condition: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    otherwise: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["conditional_value"] = "conditional_value"


class LetBinding(QiecModel):
    """One binding of a :class:`LetValue`.

    Parameters
    ----------
    binder
        The local the bound value is read through.
    value
        The value bound, evaluated once.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class LetValue(QiecModel):
    """A pure value shared by name through sequential bindings.

    Each binding's value is evaluated once, in order, and is in scope in
    every later binding and in the body, so a term that reads one
    intermediate value several times holds it once. The bindings bind
    sequentially, as ``let*`` does: binding ``k`` may read binders
    ``0`` through ``k - 1``.

    Parameters
    ----------
    bindings
        The bindings, in evaluation order; at least one.
    body
        The value the term denotes, read with every binder in scope.
    result_type
        The body's type.
    tag
        The serialization discriminator; always ``"let"``.
    """

    bindings: tuple[LetBinding, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["let"] = "let"


SCALE_FLOOR = 1e-7
"""The floor an exponentiated scale head of an :class:`AffineMap` or
:class:`TableMap` is clamped at, which every backend applies alike.
"""


class AffineMap(QiecModel):
    """One head of an affine parameter map, ``W x + b`` on a row block.

    For ``i`` below ``rows`` the head's coordinate ``i`` is the sum over
    ``j`` of ``weight[row_offset + i, j] * x[j]`` plus
    ``bias[row_offset + i]``, where ``x`` concatenates the sources in
    order; ``exp`` exponentiates every coordinate afterwards, and
    ``exp_floor`` exponentiates and clamps each at the scale floor.

    Parameters
    ----------
    weight
        A ``Real[Fin total_rows, Fin columns]``.
    bias
        A ``Real[Fin total_rows]``.
    sources
        The conditioning row's factors in order, each a ``Real`` or a
        ``Real[Fin width]``.
    row_offset
        The first row of the head's block.
    rows
        The block's height.
    transform
        ``"identity"``, ``"exp"``, or ``"exp_floor"``.
    result_type
        ``Real[Fin rows]``, or ``Real`` for a one-row head.
    tag
        The serialization discriminator; always ``"affine_map"``.
    """

    weight: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bias: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sources: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    row_offset: int
    rows: int
    transform: Literal["identity", "exp", "exp_floor"]
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["affine_map"] = "affine_map"


class TableMap(QiecModel):
    """One head of a table-indexed parameter map, a row block of ``T[i]``.

    A kernel over a finite domain reads its parameters from a table
    with one row per element of the domain: for ``i`` below ``rows``
    the head's coordinate ``i`` is ``table[index, row_offset + i]``,
    with ``exp`` exponentiating every coordinate afterwards and
    ``exp_floor`` exponentiating and clamping each at the scale floor.

    Parameters
    ----------
    table
        A ``Real[Fin entries, Fin total_rows]``.
    index
        An ``Int`` naming the row, the element of the domain.
    row_offset
        The first column of the head's block.
    rows
        The block's width.
    transform
        ``"identity"``, ``"exp"``, or ``"exp_floor"``.
    result_type
        ``Real[Fin rows]``, or ``Real`` for a one-column head.
    tag
        The serialization discriminator; always ``"table_map"``.
    """

    table: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    index: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    row_offset: int
    rows: int
    transform: Literal["identity", "exp", "exp_floor"]
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["table_map"] = "table_map"


class SiteValue(QiecModel):
    """A named sample site.

    A site is the address a probabilistic step is observed and traced
    under. Its label is the source name of the step, which is stable data;
    the dynamic address a run adds comes from the request that carries it.

    Parameters
    ----------
    label
        The site's source name.
    result_type
        The ``Site`` type of the value the site produces.
    tag
        The serialization discriminator; always ``"site"``.
    """

    label: str
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["site"] = "site"


class ParameterName(QiecModel):
    """The name of a learned parameter that a declaration owns.

    A declaration with learned parameters (a deduction's weighted lexicon
    and rules) reads each one through ``Param.get`` by a ``String`` name.
    The name is the owner's name followed by the parameter's member path
    below it. Both are names the core resolves by spelling, so content
    identity treats them as names, not as data: renaming the owner or the
    production a member path names leaves every declaration that reads the
    parameter with the same hash, while a run reads the spelled name.

    Parameters
    ----------
    owner
        The owning declaration's name.
    member
        The parameter's path below the owner, such as ``lex.0``.
    tag
        The serialization discriminator; always ``"parameter_name"``.
    """

    owner: str
    member: str
    tag: Literal["parameter_name"] = "parameter_name"

    def spelled(self) -> str:
        """The name a run reads the parameter under.

        Returns
        -------
        str
            ``owner.member``.
        """
        return f"{self.owner}.{self.member}"


class LogMass(QiecModel):
    """Total mass of a sampleable, preserving declared batch axes.

    Parameters
    ----------
    sampleable
        The measure, of type ``Sampleable[A]``.
    origin
        Source location of the query.
    batch
        Independent batch axes retained in the result; empty for one total
        ``LogWeight``. Event axes are always reduced.
    tag
        Serialization discriminator, always ``"log_mass"``.
    """

    sampleable: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    batch: tuple[PlateAxis, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["log_mass"] = "log_mass"


class LogDensity(QiecModel):
    """Evaluation of a distribution's log density at a value.

    Parameters
    ----------
    sampleable
        The distribution, of type ``Sampleable[A]``.
    value
        The point evaluated, of type ``A``.
    origin
        The evaluation's source location.
    batch
        The batch axes the density is kept apart over: empty for one
        ``LogWeight`` totalling every draw, else the batch axes of the
        plated construction ``sampleable`` must be, for one weight per
        position.
    tag
        The serialization discriminator; always ``"log_density"``.
    """

    sampleable: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    batch: tuple[PlateAxis, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["log_density"] = "log_density"


class RecordFieldValue(QiecModel):
    """One labelled field of a record value.

    Parameters
    ----------
    label
        The field's label.
    value
        The field's value.
    """

    label: str
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class RecordValue(QiecModel):
    """A record built from one value per label.

    Parameters
    ----------
    fields
        The fields, in any order; normalized to canonical label order,
        which is also their evaluation order.
    result_type
        The closed record type of the fields.
    tag
        The serialization discriminator; always ``"record_value"``.
    """

    fields: tuple[RecordFieldValue, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["record_value"] = "record_value"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Sort the fields by label and reject a repeated label.

        Raises
        ------
        ValueError
            If a label repeats.
        """
        ordered = tuple(sorted(self.fields, key=lambda field: field.label))
        labels = [field.label for field in ordered]
        if len(set(labels)) != len(labels):
            raise ValueError("a record value repeats a label")
        self._normalize_field("fields", ordered)


class FieldProjection(QiecModel):
    """The value of one field of a record.

    Parameters
    ----------
    record
        The record.
    label
        The field read.
    result_type
        The field's type.
    tag
        The serialization discriminator; always ``"field_projection"``.
    """

    record: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    label: str
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["field_projection"] = "field_projection"


class RecordRestriction(QiecModel):
    """A record cut down to the fields of a contained row.

    Parameters
    ----------
    record
        The record.
    result_type
        The record type of the fields kept; its row must be contained in
        the record's row.
    tag
        The serialization discriminator; always ``"record_restriction"``.
    """

    record: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["record_restriction"] = "record_restriction"


class RecordConcat(QiecModel):
    """The record of all fields of two records with disjoint rows.

    Parameters
    ----------
    left, right
        The two records; their rows must combine into the result's row.
    result_type
        The record type of the combined row.
    tag
        The serialization discriminator; always ``"record_concat"``.
    """

    left: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["record_concat"] = "record_concat"


class RecordDefaults(QiecModel):
    """A record completed with defaults for the fields it lacks.

    Parameters
    ----------
    record
        The record. Its row must contain every label of the result that
        ``defaults`` does not give, and may have each label ``defaults``
        gives, at the default's type.
    defaults
        A record of the fields that may be absent, each with the value it
        takes when ``record`` lacks it.
    result_type
        The closed record type of the result: the fields ``record`` must
        have, and those of ``defaults``, each read from ``record`` when it
        has the label and from ``defaults`` otherwise.
    tag
        The serialization discriminator; always ``"record_defaults"``.
    """

    record: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    defaults: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["record_defaults"] = "record_defaults"


class VariantInjection(QiecModel):
    """A variant value: one label with its payload.

    Parameters
    ----------
    label
        The alternative chosen.
    payload
        The value the alternative carries; ``unit`` for an alternative
        without one.
    result_type
        The variant type, whose row must contain the label at the
        payload's type.
    tag
        The serialization discriminator; always ``"variant_injection"``.
    """

    label: str
    payload: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["variant_injection"] = "variant_injection"


class SumInjection(QiecModel):
    """An element of a positional sum: one summand's element, at its position.

    Parameters
    ----------
    position
        The summand chosen, counted from zero in the written order.
    payload
        The element of that summand.
    result_type
        The sum ``A_0 + ... + A_m``, whose summand at ``position`` is the
        payload's type.
    tag
        The serialization discriminator; always ``"sum_injection"``.
    """

    position: int
    payload: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["sum_injection"] = "sum_injection"


class VariantEmbed(QiecModel):
    """A variant seen at a variant type of a containing row.

    Parameters
    ----------
    variant
        The variant.
    result_type
        The wider variant type; the variant's row must be contained in
        its row.
    tag
        The serialization discriminator; always ``"variant_embed"``.
    """

    variant: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["variant_embed"] = "variant_embed"


class Ordinal(QiecModel):
    """The position of an element of a finite type, in the type's order.

    An element of ``Fin e`` is its own position. An element of any other
    finite type has the position its type's canonical order gives it: an
    index sort's constructors in declaration order, a family's
    constructors with their fields varying lexicographically, products and
    records lexicographically, variants label by label, and a sum summand
    by summand. An element of a type that reaches an abstract family of a
    functor's parameter has the position the module realizing the family
    fixes, which the checking program does not know; there the ordinal is
    typed and never run. Applied to a tensor of elements, the ordinal is
    taken entrywise.

    Parameters
    ----------
    value
        The element, or a tensor of elements.
    axis
        The element type.
    result_type
        ``Int``, or the tensor of ``Int`` shaped like a tensor operand.
    tag
        The serialization discriminator; always ``"ordinal"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    axis: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["ordinal"] = "ordinal"


class FromOrdinal(QiecModel):
    """The element of a finite type at a position, checked.

    The inverse of [`Ordinal`][quivers.qiec.terms.Ordinal]. A position given
    as an ``Int`` is checked: one outside ``0`` to ``|T| - 1`` fails the
    evaluation, as an out-of-range selection does. A position given as an
    element of ``Fin |T|`` is in range by its type. Applied to a tensor of
    positions, the projection is taken entrywise.

    Parameters
    ----------
    value
        The position, or a tensor of positions: an ``Int`` or an element of
        ``Fin |T|``.
    result_type
        The finite type ``T``, or the tensor of ``T`` shaped like the
        positions.
    tag
        The serialization discriminator; always ``"from_ordinal"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["from_ordinal"] = "from_ordinal"


class StaticElement(QiecModel):
    """The element of a finite index sort that a static term denotes.

    A finite index sort, one whose constructors take no arguments, is
    also the type of its elements, the closed family of its constructors
    in declared order. A static term of the sort, written in a static
    position, and the element of that type with the same constructor are
    one element in two phases: this term reads the first as the second.
    It is the reflection of an open term, such as a computation's static
    binder; a closed term is its constructor, and substitution reduces the
    reflection of a term it closes to that constructor (`static_element`).

    Parameters
    ----------
    index
        The static term, of a finite index sort.
    result_type
        The type of the sort's elements (`index_sort_family`).
    tag
        The serialization discriminator; always ``"static_element"``.
    """

    index: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["static_element"] = "static_element"


class Lambda(QiecModel):
    """A function value: a closure over the locals in scope.

    Building a closure performs nothing. Applying it runs ``body`` with
    the captured locals and the argument bound, as a call of the closure's
    code: the application has a call address under ``name``, like a call
    of a named computation, so specialization and defunctionalization can
    replace it by a call of a generated computation with the same address.

    Parameters
    ----------
    code
        The stable identity of the closure's code, from its source site.
    name
        The code's display name: a local definition's name, or a name
        derived from the source position of an anonymous function.
    parameter
        The local the argument is bound to.
    body
        The computation an application runs.
    result_type
        The function type: the parameter's type, the body's result type,
        and the row the body may perform.
    origin
        Where the function was written.
    tag
        The serialization discriminator; always ``"lambda"``.
    """

    code: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    parameter: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["lambda"] = "lambda"


class HoleValue(QiecModel):
    """A typed hole: a value the author has not written yet.

    A hole is well typed at its type and at no other, so a body that
    mentions it checks exactly as it would with any value of that type in
    its place. Nothing reduces it: the reference machine holds it as a
    hole closure, the hole paired with the values of the locals in scope,
    and a step that must inspect the value stops there with an
    indeterminate result. No compiled or exported form exists, so every
    export path refuses a module that contains one.

    Parameters
    ----------
    name
        The hole's name as written, without the ``?``. Holes are filled by
        name; two occurrences of one name are two holes filled together.
    type
        The hole's goal: the type every filling must have.
    origin
        Where the hole was written.
    tag
        The serialization discriminator; always ``"hole"``.
    """

    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["hole"] = "hole"


type Value = (
    Var
    | LiteralValue
    | ConstructorValue
    | EvidenceValue
    | AttachmentRef
    | TransportValue
    | PrimitiveApplication
    | TupleValue
    | TensorValue
    | Projection
    | DistributionValue
    | BijectorValue
    | LogMass
    | LogDensity
    | SiteValue
    | ParameterName
    | Gather
    | WeightSum
    | SegmentSum
    | KernelMatrix
    | AffineMap
    | TableMap
    | Reduction
    | DppLogProb
    | DirectedTreeLogPartition
    | Rowwise
    | TensorKernel
    | Comprehension
    | IndexFold
    | IndexScan
    | ConditionalValue
    | LetValue
    | RecordValue
    | FieldProjection
    | RecordRestriction
    | RecordConcat
    | RecordDefaults
    | VariantInjection
    | VariantEmbed
    | SumInjection
    | Ordinal
    | FromOrdinal
    | StaticElement
    | Lambda
    | HoleValue
)
"""A value term: every pure, effect-free term a computation may mention."""


class Return(QiecModel):
    """Return a value with no effects.

    Parameters
    ----------
    value
        The value produced.
    tag
        The serialization discriminator; always ``"return"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["return"] = "return"


class Bind(QiecModel):
    """Sequence two computations, binding the first's result in the second.

    Parameters
    ----------
    binder
        The local the first computation's result is bound to.
    first
        The computation run first.
    then
        The computation run second, with ``binder`` in scope.
    tag
        The serialization discriminator; always ``"bind"``.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    first: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["bind"] = "bind"


class Perform(QiecModel):
    """Perform one effect operation.

    Parameters
    ----------
    request
        The operation, its instance, static arguments, value arguments, and
        result type.
    tag
        The serialization discriminator; always ``"perform"``.
    """

    request: EffectRequest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["perform"] = "perform"


class Handle(QiecModel):
    """Run a computation under a handler installed for one effect instance.

    Parameters
    ----------
    instance
        The effect instance whose operations the handler intercepts.
    handler
        The stable identity of the handler installed.
    computation
        The handled computation.
    static_arguments
        The handler's telescope instantiation, in binder order.
    arguments
        The initial values of the handler's parameters, one per
        parameter, in declaration order; empty for a handler without
        parameters.
    tag
        The serialization discriminator; always ``"handle"``.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computation: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    arguments: tuple[Value, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["handle"] = "handle"


class CaseMotive(QiecModel):
    """The result family of an indexed case expression.

    Parameters
    ----------
    indices
        The binders abstracting the scrutinee's indices in ``result_type``.
    result_type
        The type every branch must produce, over ``indices``.
    """

    indices: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class CaseBranch(QiecModel):
    """One stable GADT branch with no host-language closure.

    Parameters
    ----------
    constructor
        The constructor this branch matches.
    static_arguments
        The constructor's static arguments as bound by the pattern, in
        binder order.
    fields
        The locals binding the constructor's fields, in declaration order.
    body
        The computation run when the branch is selected.
    scope
        The static scope identity under which the branch's skolems and
        equality evidence are minted.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    scope: StaticScopeId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class Case(QiecModel):
    """Case analysis over an indexed family value.

    Parameters
    ----------
    scrutinee
        The value analyzed.
    motive
        The result family, over the scrutinee's indices.
    branches
        One branch per constructor named; coverage is checked against the
        exact applied family.
    tag
        The serialization discriminator; always ``"case"``.
    otherwise
        The computation run for every constructor no branch names, or None
        when the branches cover the family. It binds nothing and is given no
        equation of a constructor's indices, so its type is the motive at the
        scrutinee's own indices.
    """

    scrutinee: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    motive: CaseMotive = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    branches: tuple[CaseBranch, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["case"] = "case"
    otherwise: Computation | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def bodies(self) -> tuple[Computation, ...]:
        """Every computation the case can run, the default last.

        Returns
        -------
        tuple[Computation, ...]
            The branch bodies in order, then the default when there is one.
        """
        bodies = tuple(branch.body for branch in self.branches)
        return bodies if self.otherwise is None else (*bodies, self.otherwise)

    def with_bodies(self, rewrite: Callable[[Computation], Computation]) -> Case:
        """Rewrite every computation the case can run.

        Parameters
        ----------
        rewrite : Callable[[Computation], Computation]
            The rewriting, applied to each branch's body and to the default.

        Returns
        -------
        Case
            The case with the rewritten bodies.
        """
        return self.with_(
            branches=tuple(
                branch.with_(body=rewrite(branch.body)) for branch in self.branches
            ),
            otherwise=None if self.otherwise is None else rewrite(self.otherwise),
        )

    def branch(self, constructor: ConstructorId) -> CaseBranch | None:
        """The branch that names a constructor.

        Parameters
        ----------
        constructor : ConstructorId
            The constructor.

        Returns
        -------
        CaseBranch or None
            The branch, or None when no branch names the constructor and the
            default, if there is one, is what runs.
        """
        return next(
            (item for item in self.branches if item.constructor == constructor), None
        )


class Call(QiecModel):
    """Application of a named computation.

    The callee is a stable identifier rather than an inlined body, which
    is what lets a recursive or mutually recursive call graph serialize
    as a finite tree.

    Parameters
    ----------
    callee
        The stable identity of the computation called.
    name
        The callee's display name, for diagnostics and traces.
    static_arguments
        The callee's telescope instantiation, in binder order.
    arguments
        The value arguments, one per callee parameter.
    result_type
        The callee's result type under the instantiation.
    effects
        The callee's effect row under the instantiation.
    origin
        The call site's source location.
    tag
        The serialization discriminator; always ``"call"``.
    """

    callee: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["call"] = "call"


class ApplyPure(QiecModel):
    """Apply a closed address-inert definition to explicit strict operands.

    The kernel checks the actual callee body. Application introduces
    only a lexical scope and does not allocate a call address.

    Parameters
    ----------
    callee : ComputationId
        The nominal monomorphic definition.
    arguments : tuple of Value
        The operands, in declaration and evaluation order.
    result_type : TypeExpr
        The exact declared result.
    origin : SourceOrigin
        The original application site for diagnostics.
    tag : str
        The serialization discriminator, always ``apply_pure``.
    """

    callee: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["apply_pure"] = "apply_pure"


class Resume(QiecModel):
    """Invocation of the enclosing handler clause's continuation.

    The resumption is not a value and cannot be stored, so it is a term
    of its own rather than a call to a bound name. That is what makes a
    clause's grade checkable by counting invocations along the paths
    through its body.

    Parameters
    ----------
    value
        The value returned to the suspended computation as the operation's
        result.
    origin
        The resumption's source location.
    arguments
        The values the handler's parameters have while the resumed
        computation runs, one per parameter, in declaration order. A
        source ``resume`` that names none carries the clause's own
        parameters.
    tag
        The serialization discriminator; always ``"resume"``.
    """

    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[Value, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["resume"] = "resume"


_CALL_ADDRESS = TypeApplication(constructor=TypeConstructorRef.builtin("CallAddress"))
_INSTANCE_ADDRESS = TypeApplication(
    constructor=TypeConstructorRef.builtin("InstanceAddress")
)
_RETURN_ADDRESS = TypeApplication(
    constructor=TypeConstructorRef.builtin("HandlerReturnAddress")
)


class CallAddress(QiecModel):
    """Allocate the address of a call that discharge has inlined.

    Allocation takes place at the original call entry. The address can
    be restored around several parts of the rewritten continuation.

    Parameters
    ----------
    callee
        The called computation's identity.
    origin
        The original call site.
    previous
        The replaced call's allocation when this was a tail call.
    tag
        The serialization discriminator.
    """

    callee: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    previous: Var | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["call_address"] = "call_address"


class InstanceAddress(QiecModel):
    """Allocate the address of a local instance removed during discharge.

    Parameters
    ----------
    origin
        The site of the original allocation.
    tag
        The serialization discriminator.
    """

    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["instance_address"] = "instance_address"


class HandlerReturnAddress(QiecModel):
    """Allocate the return address of a discharged handler installation.

    Parameters
    ----------
    handler
        The installed declaration whose return clause can make requests.
    tag
        The serialization discriminator.
    """

    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["handler_return_address"] = "handler_return_address"


class HandlerClauseAddress(QiecModel):
    """A relative operation-clause address that reads captured scopes.

    Parameters
    ----------
    site
        The static site of the request that entered the clause.
    captured
        The ordered call sites and bindings for captured instance or return addresses.
    """

    site: SiteId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    captured: tuple[SiteId | Var, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class WithTraceAddresses(QiecModel):
    """Run a residual computation under previously allocated trace addresses.

    Parameters
    ----------
    addresses
        The live calls, local instances and handler returns, in outer-to-inner order.
    body
        The computation that observes the restored addresses.
    previous
        A replaced inlined caller whose lexical path a residual tail
        call inherits.
    resumptions
        The discharged shots enclosing a residual call, in order.
    clauses
        The discharged clause activations enclosing a residual call.
    tag
        The serialization discriminator.
    """

    addresses: tuple[Var, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    previous: Var | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)
    resumptions: tuple[int, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    clauses: tuple[DynamicAddressFrame | HandlerClauseAddress, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["with_trace_addresses"] = "with_trace_addresses"


class NewInstance(QiecModel):
    """Lexically scoped allocation of an effect instance.

    The identity is derived from the module, the enclosing computation,
    the lexical path, and the applied interface, so the same allocation
    site yields the same instance on every run while two sites of the
    same interface stay distinct.

    Parameters
    ----------
    instance
        The scope-derived stable identity of the allocated instance.
    effect
        The applied interface the instance provides.
    body
        The computation within which the instance is in scope.
    origin
        The allocation's source location.
    tag
        The serialization discriminator; always ``"new_instance"``.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effect: EffectRef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["new_instance"] = "new_instance"


class If(QiecModel):
    """Branch on a Boolean value.

    Both branches must produce the same type; the row of the whole is
    the union of the branches' rows. This is what lets a recursive
    computation stop, since a value-level select would evaluate both
    branches and never terminate.

    Parameters
    ----------
    condition
        The Boolean value branched on.
    then
        The computation run when the condition holds.
    otherwise
        The computation run when it does not.
    tag
        The serialization discriminator; always ``"if"``.
    """

    condition: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    otherwise: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["if"] = "if"


class Apply(QiecModel):
    """Application of a function value.

    Parameters
    ----------
    function
        The function value.
    argument
        The argument, at the function's parameter type.
    result_type
        The function's result type.
    effects
        The function's effect row, which the application performs.
    origin
        The application's source location.
    tag
        The serialization discriminator; always ``"apply"``.
    """

    function: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    argument: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["apply"] = "apply"


class VariantBranch(QiecModel):
    """One alternative of a variant case.

    Parameters
    ----------
    label
        The alternative matched.
    binder
        The local its payload is bound to.
    body
        The computation run when the alternative is selected.
    """

    label: str
    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class SumBranch(QiecModel):
    """One summand of a case on a positional sum.

    Parameters
    ----------
    binder
        The local the summand's element is bound to.
    body
        The computation run when the element is of this summand.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class SumCase(QiecModel):
    """Case analysis on the summand of an element of a positional sum.

    Parameters
    ----------
    scrutinee
        The element analyzed.
    branches
        One branch per summand, in the summands' order.
    result_type
        The type every branch returns.
    tag
        The serialization discriminator; always ``"sum_case"``.
    """

    scrutinee: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    branches: tuple[SumBranch, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["sum_case"] = "sum_case"


class VariantRest(QiecModel):
    """A branch of a variant split, which receives the variant at a part's type.

    Parameters
    ----------
    binder
        The local the variant is bound to, at the variant type of the
        part.
    body
        The computation run when the alternative is in the part.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class VariantCase(QiecModel):
    """Case analysis on the alternative of a variant.

    Parameters
    ----------
    scrutinee
        The variant analyzed, whose row is closed.
    branches
        One branch per alternative of its row.
    result_type
        The type every branch returns.
    tag
        The serialization discriminator; always ``"variant_case"``.
    """

    scrutinee: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    branches: tuple[VariantBranch, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["variant_case"] = "variant_case"


class VariantSplit(QiecModel):
    """Branching on which of two disjoint parts a variant's alternative is in.

    Parameters
    ----------
    scrutinee
        The variant, whose row is the combination of the two parts.
    left
        The branch for an alternative of the left part, which receives the
        variant at the left part's variant type.
    right
        The same for the right part.
    result_type
        The type both branches return.
    tag
        The serialization discriminator; always ``"variant_split"``.
    """

    scrutinee: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left: VariantRest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: VariantRest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["variant_split"] = "variant_split"


class RecursiveBinding(QiecModel):
    """One function of a group of local, mutually recursive definitions.

    Parameters
    ----------
    binder
        The local the function is bound to, at its function type.
    function
        The function, which may refer to every binder of its group.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    function: Lambda = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class LetRec(QiecModel):
    """Local, mutually recursive function definitions scoped to a body.

    Parameters
    ----------
    bindings
        The definitions; each function's body has every binder in scope.
    body
        The computation the definitions are visible in.
    tag
        The serialization discriminator; always ``"let_rec"``.
    """

    bindings: tuple[RecursiveBinding, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["let_rec"] = "let_rec"


class Traverse(QiecModel):
    """Run a computation at every index of an axis and collect the results.

    The effectful counterpart of :class:`Comprehension`: ``body`` runs
    once per index ``0, 1, ..., extent - 1``, in order, each run's effects
    performed before the next starts, and the results form a tensor along
    a new leading axis. The extent is an index term, so the term's size
    does not depend on it: a traversal of a data set whose length is a
    static binder or an open finite object is one term, checked once.

    Parameters
    ----------
    binder
        The ``Int`` local the body reads the index through.
    extent
        The axis's extent, an index term of the nat sort.
    body
        The computation run at each index.
    result_type
        ``T[Fin extent]`` for the body's result type ``T``, or, when that
        is itself a tensor, the tensor with ``extent`` prepended.
    tag
        The serialization discriminator; always ``"traverse"``.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["traverse"] = "traverse"


class Loop(QiecModel):
    """Run a computation at every index of an axis, threading a state.

    The effectful counterpart of :class:`IndexFold` and
    :class:`IndexScan`, as :class:`Traverse` is of
    :class:`Comprehension`. The state starts at ``initial``; at each index
    ``0, 1, ..., extent - 1`` the body runs with the state and the index
    bound, each run's effects performed before the next starts, and its
    result is the next state. The loop returns the final state, or, when
    ``collect`` holds, the states after each step along a new leading
    axis. The extent is an index term, so the term's size does not
    depend on it. A loop over an axis whose extent is known only when
    the loop runs, as a sequence's length is, gives its trip count as an
    ``Int`` value in ``count`` instead, and returns its final state.

    Parameters
    ----------
    binders
        The state local and the ``Int`` index local, in that order.
    extent
        The axis's extent, an index term of the nat sort, or ``None``
        when ``count`` gives the trip count.
    initial
        The first state, outside the binders' scope.
    body
        The computation giving the next state, run with both binders in
        scope.
    collect
        Whether the loop returns every state after a step rather than
        the last one; only a loop of index-term extent collects.
    result_type
        The state's type, or, when ``collect`` holds, ``T[Fin extent]``
        for the state's type ``T`` (the tensor with ``extent`` prepended
        when ``T`` is itself a tensor).
    count
        The trip count, an ``Int`` value computed when the loop runs,
        outside the binders' scope, or ``None`` when ``extent`` gives it;
        exactly one of the two is set.
    tag
        The serialization discriminator; always ``"loop"``.
    """

    binders: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: IndexTerm | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    initial: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    collect: bool
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    count: Value | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["loop"] = "loop"


class Mask(QiecModel):
    """Route one instance's requests past the innermost handler of it.

    A request to ``instance`` made while ``body`` runs skips the innermost
    handler of that instance installed outside the mask, and is answered
    by the next one out. This is how a request that reaches generic code
    through an abstract effect row tunnels past a handler the generic code
    installed for its own requests: the generic code was never given the
    instance, so its handler does not see the request. Masks of one
    instance nest, each skipping one more handler.

    Parameters
    ----------
    instance
        The instance whose requests tunnel.
    body
        The computation whose requests to ``instance`` tunnel. Its row
        names ``instance`` only through an open tail, never explicitly:
        an explicit entry is a request the enclosing code was given.
    tag
        The serialization discriminator; always ``"mask"``.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["mask"] = "mask"


type Computation = (
    Return
    | Bind
    | Perform
    | Handle
    | Case
    | If
    | Call
    | ApplyPure
    | CallAddress
    | HandlerReturnAddress
    | InstanceAddress
    | WithTraceAddresses
    | Resume
    | NewInstance
    | Apply
    | VariantCase
    | VariantSplit
    | SumCase
    | LetRec
    | Traverse
    | Loop
    | Mask
)
"""A computation term: every term that may perform effects or control flow."""


__all__ = [
    "AffineMap",
    "Apply",
    "ApplyPure",
    "AttachmentRef",
    "Bind",
    "BijectorValue",
    "Call",
    "CallAddress",
    "Case",
    "CaseBranch",
    "CaseMotive",
    "Comprehension",
    "Computation",
    "ConstructorValue",
    "DistributionValue",
    "DirectedTreeLogPartition",
    "DppLogProb",
    "EvidenceValue",
    "FieldProjection",
    "IndexFold",
    "IndexScan",
    "Gather",
    "Handle",
    "HandlerClauseAddress",
    "HandlerReturnAddress",
    "HoleValue",
    "If",
    "InstanceAddress",
    "KernelMatrix",
    "KernelOption",
    "KernelOptionValue",
    "Lambda",
    "LetBinding",
    "LetRec",
    "LetValue",
    "LiteralData",
    "LiteralValue",
    "Local",
    "LogDensity",
    "Loop",
    "Mask",
    "NewInstance",
    "Perform",
    "PlateAxis",
    "PlateShape",
    "PrimitiveApplication",
    "Projection",
    "RecordConcat",
    "RecordDefaults",
    "RecordFieldValue",
    "RecordRestriction",
    "RecordValue",
    "RecursiveBinding",
    "Reduction",
    "ReductionOperator",
    "Resume",
    "Return",
    "Rowwise",
    "RowwiseOperator",
    "SCALE_FLOOR",
    "SegmentSum",
    "ParameterName",
    "SiteValue",
    "TableMap",
    "TensorKernel",
    "TensorValue",
    "TransportValue",
    "Traverse",
    "TupleValue",
    "Value",
    "Var",
    "SumBranch",
    "SumCase",
    "SumInjection",
    "VariantBranch",
    "VariantCase",
    "VariantEmbed",
    "Ordinal",
    "FromOrdinal",
    "StaticElement",
    "VariantInjection",
    "VariantRest",
    "VariantSplit",
    "WeightSum",
    "WithTraceAddresses",
]

# A request term carries an effect request, and the request's arguments are
# values defined above, so `effects` and this module refer to each other.
# Both import the other's records at their foot, after their own records
# are defined, so either may be imported first: the annotations naming the
# other module's records are read when a record is serialized, by which
# time both modules are complete.
from quivers.qiec.effects import EffectRequest, EffectRow  # noqa: E402
