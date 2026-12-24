"""The registry interface of opaque tensor kernels.

A *tensor kernel* is a builtin whose value is a whole-tensor computation:
a factorization, a solve, a decomposition, a transform. Each kernel is
declared once, as a [`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec],
and applied in the core by the one term
[`TensorKernel`][quivers.qiec.terms.TensorKernel]. The declaration carries
everything every layer needs:

* the operands and static options a call may give;
* the *rule*, a function from the operand types and options to the result
  type, which states exactly how the axes of the result relate to the axes
  of the operands, and which refuses a call with a
  [`KernelTypeError`][quivers.qiec.tensor_kernels.KernelTypeError];
* the *implementation*, one batched PyTorch function that the reference
  machine and the compiled runtime both call, so the two agree by
  construction, and whose reverse-mode derivative is Torch's;
* the outputs of a record-valued result;
* each transpile target's spelling, or its refusal.

A kernel that fails on its input (a singular system, a matrix that is not
positive definite) raises a [`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort]
with a stable code. No kernel signals failure with a NaN.

Catalogues of kernels live in [`quivers.qiec.kernels`][quivers.qiec.kernels],
which merges them into one mapping.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel
from quivers.qiec.axes import dimension_size, named_extent
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.kernel_functions import KernelFunction, StructureValue
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.phrases import Phrase, mention_static, phrase
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import (
    COMPLEX,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    REAL,
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
    fin_type,
    multiply_indices,
    product_type,
    render_static,
)

type OptionKind = Literal["bool", "int", "float", "str", "index"]
"""What an option's value is: a literal of one sort, or an index term."""

type HostOption = bool | int | float | str
"""An option as an implementation reads it: index options are evaluated to ints."""

type KernelOutput = torch.Tensor | tuple[torch.Tensor, ...] | StructureValue
"""What an implementation returns: one tensor, one per declared output, or
for a kernel whose result has a structure operand's type, a value as the
runtime holds that type."""

type OperandKind = Literal["tensor", "function", "structure"]
"""What an operand is: a tensor, a function value, or a first-order value."""

type KernelOperand = torch.Tensor | KernelFunction | StructureValue
"""An operand as an implementation receives it."""


class KernelTypeError(Exception):
    """A kernel's rule refuses a call.

    Parameters
    ----------
    code : str
        A stable diagnostic code, ``kernel:<name>:<reason>``.
    message : str | Phrase
        The refusal, naming the operand and the property it lacks: text,
        or a phrase that keeps the types and sizes it mentions so that the
        reporter writes them as its user spells them.
    expected : TypeExpr or None
        For a rule that requires one type and is given another, the type
        it requires.
    actual : TypeExpr or None
        For such a rule, the type it is given.
    operand : TypeExpr or None
        For a rule that admits some types only, the operand's type it
        refuses.
    """

    def __init__(
        self,
        code: str,
        message: str | Phrase,
        *,
        expected: TypeExpr | None = None,
        actual: TypeExpr | None = None,
        operand: TypeExpr | None = None,
    ) -> None:
        self.phrase = message if isinstance(message, Phrase) else None
        self.message = message if isinstance(message, str) else message.render()
        super().__init__(self.message)
        self.code = code
        self.expected = expected
        self.actual = actual
        self.operand = operand


class KernelAbort(ValueError):
    """A kernel cannot produce a value for its input.

    The reference machine reports it as a run failure with the same code,
    and the compiled runtime raises it unchanged.

    Parameters
    ----------
    code : str
        A stable code, such as ``linalg:singular-system``.
    message : str
        What failed and on which input.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SingularSystem(KernelAbort):
    """A linear system or factorization has no unique solution at its input.

    Parameters
    ----------
    kernel : str
        The kernel that failed.
    detail : str
        Which property the input lacks, such as positive definiteness.
    """

    def __init__(self, kernel: str, detail: str) -> None:
        super().__init__("linalg:singular-system", f"{kernel}: {detail}")
        self.kernel = kernel


class OperandSpec(QiecModel):
    """One runtime operand of a kernel.

    Parameters
    ----------
    name
        The operand's name, used in diagnostics and documentation.
    optional
        Whether a call may omit it. Optional operands follow the required
        ones.
    kind
        What the implementation receives: a tensor (``"tensor"``); a
        function value (``"function"``), as a
        [`KernelFunction`][quivers.qiec.kernel_functions.KernelFunction];
        or a value of any first-order type, a tensor or a record or
        product of them (``"structure"``), as the runtime holds it.
    capture_all_tensors
        Whether the callback names nonfloating captures as replay inputs too.
    expects
        For a function operand, the function type the call needs, given
        the call's typing: the types of the other operands in declared
        order (``None`` for a function operand or an omitted optional one)
        and the options with their defaults. Lowering elaborates
        the operand at this type, which fixes the parameter types of an
        anonymous function and the static arguments of a polymorphic
        computation named as the operand; the rule still checks the
        operand's type.
    """

    name: str
    optional: bool = False
    kind: OperandKind = "tensor"
    capture_all_tensors: bool = False
    expects: Callable[[KernelTyping], TypeExpr] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class OptionSpec(QiecModel):
    """One static option of a kernel.

    Parameters
    ----------
    name
        The option's name, written as a named argument in source.
    kind
        The sort of its value.
    choices
        The admissible strings of a ``"str"`` option; empty for any string.
    default
        The value an omitted option takes, or ``None`` when the option is
        required.
    """

    name: str
    kind: OptionKind
    choices: tuple[str, ...] = ()
    default: KernelOptionValue | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class KernelTyping(QiecModel):
    """What a kernel's rule reads: the operand types and the options.

    Parameters
    ----------
    operands
        The operand types in declared order, ``None`` for an omitted
        optional operand.
    options
        Every option by name, defaults filled in.
    """

    operands: tuple[TypeExpr | None, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    options: Mapping[str, KernelOptionValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class KernelCall(QiecModel):
    """What a kernel's implementation reads: operands and host options.

    Parameters
    ----------
    operands
        The operands in declared order, ``None`` for an omitted optional
        operand: a tensor for a tensor operand, a
        [`KernelFunction`][quivers.qiec.kernel_functions.KernelFunction]
        for a function operand, and the runtime's value for a structure
        operand.
    options
        Every option by name with index options evaluated to integers.
    """

    operands: tuple[KernelOperand | None, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    options: Mapping[str, HostOption] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class KernelSpelling(dx.TaggedUnion, ValueModel, discriminator="kind"):
    """How one transpile target spells one kernel."""


class KernelNative(KernelSpelling):
    """A call of a function the target provides.

    Parameters
    ----------
    path
        The function's dotted path, outermost name first.
    import_path
        A module the call needs imported, or ``()``.
    import_alias
        The alias ``import_path`` is imported under.
    keywords
        For each operand or option the call passes by keyword, the
        target's keyword for it; an option absent here is not passed (the
        target's function has the same behavior without it), and an
        operand absent here is passed by position, in declared order.
    sequences
        The options the target reads as a sequence of one item, such as
        the ``dims`` of ``torch.flip``.
    constants
        Keyword arguments the call always passes, such as
        ``stable=True``, which make the target's function compute the
        kernel's declared meaning.
    outputs
        For a record result, the positions of the declared outputs in the
        tuple the target's function returns, in declared output order.
    ranks
        For a function that takes no leading batch axes, the ranks each
        operand may have, in declared order (empty for an operand of any
        rank the kernel accepts); a call whose operands have other ranks
        is refused for the target. Empty when the function batches as the
        kernel does.
    positional
        Options passed by position after the operands, in this order, for
        a target whose calls take no keywords.
    codes
        For a named option passed by position, the integer the target's
        function reads for each of its values, as a target with no string
        values reads a choice.
    numeric
        Options passed by position as numbers, for a target whose function
        reads them so: a string as the number it names (``"inf"`` as
        infinity), a Boolean as one or zero.
    fields
        For a record result on a target whose calls have one result, the
        function computing each declared output, in declared output
        order; each takes the call's operands and positional options.
    real_operands
        Whether the function takes real operands only, so a call passing a
        complex one is refused.
    kind
        The discriminator; always ``"native"``.
    """

    path: tuple[str, ...]
    import_path: tuple[str, ...] = ()
    import_alias: str = ""
    keywords: tuple[tuple[str, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    sequences: tuple[str, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    constants: tuple[tuple[str, HostOption], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    outputs: tuple[int, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    ranks: tuple[tuple[int, ...], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    positional: tuple[str, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    codes: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    numeric: tuple[str, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    fields: tuple[tuple[str, ...], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    real_operands: bool = False
    kind: Literal["native"] = "native"


class KernelRefused(KernelSpelling):
    """The target cannot express the kernel.

    Parameters
    ----------
    reason
        The property of the target that rules it out, quoted in the
        refusal.
    kind
        The discriminator; always ``"refused"``.
    """

    reason: str
    kind: Literal["refused"] = "refused"


class KernelExample(QiecModel):
    """A call a kernel computes, on host values.

    Parameters
    ----------
    operands
        The operands, in declared order.
    options
        The options the call passes, by name; an option not listed takes
        its default.
    """

    operands: tuple[torch.Tensor, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    options: tuple[tuple[str, KernelOptionValue], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class TensorKernelSpec(QiecModel):
    """The declaration of one tensor kernel.

    Parameters
    ----------
    name
        The QVR builtin name, which is also the registry key.
    family
        The catalogue it belongs to, such as ``"linalg"``.
    summary
        One sentence stating the result, for completion and documentation.
    operands
        The runtime operands, required ones first.
    options
        The static options.
    rule
        The shape and sort rule.
    implementation
        The batched PyTorch implementation.
    outputs
        The labels of a record result, in the order the implementation
        returns its tensors; empty when the result is one tensor.
    spellings
        Each transpile target's spelling. A target absent here refuses the
        kernel.
    gradient
        Where the reverse-mode derivative is undefined or not provided, or
        the empty string when it is defined wherever the value is.
    surface
        Whether the kernel is a source builtin of its own name. A kernel
        that only an elaboration of another form builds (an existing
        builtin called with extra options) is registered with ``False``:
        it has a term, a checker rule, an implementation and spellings,
        but no builtin entry.
    canonical
        Rewrites a checked call's options to the one spelling the core
        stores, given the operand types, or ``None`` when every spelling
        is already canonical. An axis counted from the outermost axis is
        stored counted from the innermost, so the stored options do not
        depend on how the source spelled them and stay valid when a
        runtime adds leading axes.
    host
        Whether the implementation reads operand values on the host (as
        NumPy arrays, such as a sparse matrix's index pattern) outside an
        autograd function. The compiled runtime applies such a kernel as
        one opaque call of a traced graph, which replays the
        implementation, instead of recording the torch calls it makes.
    example
        A call the kernel computes, or ``None`` when one tensor of any
        shape, with every option at its default, is such a call. A kernel
        whose operands must satisfy a requirement (a square or
        positive-definite matrix, integer labels) or that has a required
        option declares one, so a check of every kernel calls each on its
        domain.
    exact
        Whether the implementation accepts exact rational operands.
    linear
        Whether the kernel has one operand and, for fixed options, its
        value is a real-linear map of that operand along the axis the
        kernel acts on, the same map at every position of the other
        axes. A target without complex numbers computes such a kernel as
        real matrices, built from the declared extents, applied to the
        real and imaginary parts.
    positions
        For a kernel whose result holds positions along an axis of an
        operand, maps each output that holds them (the empty label for a
        tensor result) to that axis, given the checked call; ``None`` for
        every other kernel. The rule types such an output's entries as
        ``Fin s``, for ``s`` the axis's size, which is held as an ``Int``
        whatever the axis's kind. A source call of the kernel denotes the
        element of the axis's type at each position.
    statics
        The options a call's static arguments fill, in order, as in
        ``reindex_axis[U](x)``. Each is written as an axis is written in a
        tensor type, a finite type or ``Fin e``, and holds that axis's
        dimension, so every option named here has kind ``"index"``.
    identity
        Whether the kernel has one operand and leaves every entry of it
        where it is, at the same shape, changing only the types its axes
        range over, so its result is the operand's entries unchanged.
        Every transpile target renders a call of such a kernel as its
        operand, needing no spelling of its own.
    """

    name: str
    family: str
    summary: str
    # Held opaquely, so an operand's function-valued `expects` is kept.
    operands: tuple[OperandSpec, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    options: tuple[OptionSpec, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    rule: Callable[[KernelTyping], TypeExpr] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    implementation: Callable[[KernelCall], KernelOutput] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    outputs: tuple[str, ...] = ()
    spellings: Mapping[str, KernelSpelling] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    gradient: str = ""
    surface: bool = True
    canonical: Callable[[KernelTyping], Mapping[str, KernelOptionValue]] | None = (
        dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    host: bool = False
    example: KernelExample | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    linear: bool = False
    exact: bool = False
    positions: Callable[[KernelTyping], Mapping[str, IndexTerm]] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    statics: tuple[str, ...] = ()
    identity: bool = False

    @property
    def arities(self) -> frozenset[int]:
        """The operand counts a call may give.

        Returns
        -------
        frozenset[int]
            From the number of required operands to the number of all.
        """
        required = sum(not operand.optional for operand in self.operands)
        return frozenset(range(required, len(self.operands) + 1))

    def option(self, name: str) -> OptionSpec | None:
        """The declared option of a name.

        Parameters
        ----------
        name : str
            The option's name.

        Returns
        -------
        OptionSpec | None
            Its declaration, or ``None`` when the kernel has no such option.
        """
        return next((item for item in self.options if item.name == name), None)

    def spelling(self, target: str) -> KernelSpelling:
        """The target's spelling, or the refusal its absence declares.

        Parameters
        ----------
        target : str
            The transpile target.

        Returns
        -------
        KernelSpelling
            The declared spelling, or a refusal stating that the target
            declares none.
        """
        found = self.spellings.get(target)
        if found is not None:
            return found
        return KernelRefused(
            reason=f"{target} declares no spelling of the {self.family} kernel "
            f"{self.name!r}"
        )


# ---------------------------------------------------------------------------
# Helpers for rules
# ---------------------------------------------------------------------------

SCALAR_FIELDS: frozenset[TypeExpr] = frozenset({REAL, COMPLEX})
"""The element types of numeric kernels generic over the scalar field.

Kernels with real results, such as singular values and norms, declare
``Real`` for those results explicitly.
"""


def split_tensor(
    kernel: str, operand: str, type_: TypeExpr | None, *, rank: int = 0
) -> tuple[TypeExpr, tuple[IndexTerm, ...]]:
    """Split an operand type into its element and axes, requiring a rank.

    Parameters
    ----------
    kernel : str
        The kernel, for the diagnostic.
    operand : str
        The operand's name, for the diagnostic.
    type_ : TypeExpr | None
        The operand's type.
    rank : int
        The least number of axes the operand must have.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...]]
        The element type and the axes, outermost first.

    Raises
    ------
    KernelTypeError
        If the operand is absent, not a tensor, or of lower rank.
    """
    split = None if type_ is None else tensor_shape(type_)
    if split is None:
        raise KernelTypeError(
            f"kernel:{kernel}:operand",
            phrase(
                f"{kernel} takes a tensor as {operand}, not ",
                *("nothing",) if type_ is None else (mention_static(type_),),
            ),
            operand=type_,
        )
    element, axes = split
    if len(axes) < rank:
        raise KernelTypeError(
            f"kernel:{kernel}:rank",
            phrase(
                f"{kernel} takes {operand} with at least {rank} axes, not ",
                mention_static(element),
                f" over {len(axes)}",
            ),
        )
    return element, tuple(axes)


def field_of(kernel: str, operand: str, element: TypeExpr) -> TypeExpr:
    """Require an element type to be one of the scalar fields.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    element : TypeExpr
        The element type.

    Returns
    -------
    TypeExpr
        The element type.

    Raises
    ------
    KernelTypeError
        If the element is not a scalar field.
    """
    if element not in SCALAR_FIELDS:
        admitted = ", ".join(sorted(render_static(field) for field in SCALAR_FIELDS))
        raise KernelTypeError(
            f"kernel:{kernel}:field",
            phrase(
                f"{kernel} takes {operand} with entries in a scalar field "
                f"({admitted}), not ",
                mention_static(element),
            ),
            operand=element,
        )
    return element


def same_field(kernel: str, *elements: TypeExpr) -> TypeExpr:
    """Require operands to share one scalar field.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    *elements : TypeExpr
        The operands' element types.

    Returns
    -------
    TypeExpr
        The shared field.

    Raises
    ------
    KernelTypeError
        If the elements differ or one is not a scalar field.
    """
    first = field_of(kernel, "its operands", elements[0])
    for element in elements[1:]:
        if field_of(kernel, "its operands", element) != first:
            raise KernelTypeError(
                f"kernel:{kernel}:field",
                phrase(
                    f"{kernel} takes operands of one scalar field, not ",
                    mention_static(first),
                    " and ",
                    mention_static(element),
                ),
                expected=first,
                actual=element,
            )
    return first


def require_axis(
    kernel: str, what: str, actual: IndexTerm, expected: IndexTerm
) -> None:
    """Require one axis to be another.

    Parameters
    ----------
    kernel, what : str
        For the diagnostic: the kernel and the relation the axes must meet.
    actual, expected : IndexTerm
        The axes.

    Raises
    ------
    KernelTypeError
        If they differ.
    """
    if actual != expected:
        raise KernelTypeError(
            f"kernel:{kernel}:axis",
            phrase(
                f"{kernel} requires {what}: ",
                mention_static(actual),
                " is not ",
                mention_static(expected),
            ),
        )


def broadcast_batch(
    kernel: str, *batches: tuple[IndexTerm, ...]
) -> tuple[IndexTerm, ...]:
    """Join the batch axes of several operands, aligned from the right.

    Named axes broadcast by identity: at each position counted from the
    innermost batch axis, every operand that has an axis there has the
    same one, and an operand with fewer batch axes is repeated over the
    missing outer ones.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    *batches : tuple[IndexTerm, ...]
        Each operand's batch axes, outermost first.

    Returns
    -------
    tuple[IndexTerm, ...]
        The joined batch axes.

    Raises
    ------
    KernelTypeError
        If two operands have different axes at one position.
    """
    width = max((len(batch) for batch in batches), default=0)
    joined: list[IndexTerm] = []
    for offset in range(width, 0, -1):
        present = [batch[-offset] for batch in batches if len(batch) >= offset]
        for axis in present[1:]:
            require_axis(kernel, "equal batch axes", axis, present[0])
        joined.append(present[0])
    return tuple(joined)


def record(**fields: TypeExpr) -> RecordType:
    """The closed record type of the given fields.

    Parameters
    ----------
    **fields : TypeExpr
        Each field's type by label.

    Returns
    -------
    RecordType
        The record type, labels sorted.
    """
    return RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=label, type=fields[label]) for label in sorted(fields)
            )
        )
    )


def product(*components: TypeExpr) -> TypeExpr:
    """The finite product of the components.

    Parameters
    ----------
    *components : TypeExpr
        The component types, in order.

    Returns
    -------
    TypeExpr
        Their product type.
    """
    return product_type(*components)


def tensor(element: TypeExpr, axes: tuple[IndexTerm, ...]) -> TypeExpr:
    """The tensor type of an element over axes, a scalar when there are none.

    Parameters
    ----------
    element : TypeExpr
        The element type.
    axes : tuple[IndexTerm, ...]
        The axes, outermost first.

    Returns
    -------
    TypeExpr
        ``element`` itself when ``axes`` is empty, otherwise the tensor.
    """
    return tensor_type(element, axes) if axes else element


def literal_extent(axis: IndexTerm) -> int | None:
    """The cardinality of an axis when it is known statically.

    Parameters
    ----------
    axis : IndexTerm
        The axis.

    Returns
    -------
    int | None
        The cardinality of a literal or named finite axis, or ``None``.
    """
    if isinstance(axis, IndexLiteral) and isinstance(axis.value, int):
        return axis.value
    return None


def smaller_axis(kernel: str, first: IndexTerm, second: IndexTerm) -> IndexTerm:
    """The axis of the two that is decidably no longer than the other.

    Equal axes give that axis; axes of known cardinality give the shorter,
    and the first on a tie.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    first, second : IndexTerm
        The axes.

    Returns
    -------
    IndexTerm
        The shorter axis.

    Raises
    ------
    KernelTypeError
        If neither axis is decidably the shorter, as for two distinct
        abstract extents.
    """
    if first == second:
        return first
    left, right = literal_extent(first), literal_extent(second)
    if left is None or right is None:
        raise KernelTypeError(
            f"kernel:{kernel}:rank-axis",
            phrase(
                f"{kernel} needs the shorter of the axes ",
                mention_static(first),
                " and ",
                mention_static(second),
                ", and their order is not known statically",
            ),
        )
    return first if left <= right else second


def _positional(axis: IndexTerm) -> bool:
    """Whether an axis is a positional extent, a Nat size.

    Parameters
    ----------
    axis : IndexTerm
        The axis.

    Returns
    -------
    bool
        True for a Nat literal, variable, sum, or product.
    """
    if type(axis) is IndexLiteral:
        return isinstance(axis.value, int) and not isinstance(axis.value, bool)
    return isinstance(axis, IndexVariable | IndexSum | IndexProduct) and (
        axis.sort == NAT
    )


def dimension_type(
    kernel: str,
    dimension: IndexTerm,
    use: str = "forms the type of its axes",
    reason: str = "axis-product",
) -> TypeExpr:
    """The finite type a tensor dimension ranges over.

    A dimension named by a finite type ranges over that type, and a
    positional extent ``e`` over ``Fin e``.

    Parameters
    ----------
    kernel : str
        The kernel that forms a type from the dimension, for the diagnostic.
    dimension : IndexTerm
        The dimension.
    use : str
        What the kernel does with the type, for the diagnostic.
    reason : str
        The last part of the diagnostic's code.

    Returns
    -------
    TypeExpr
        The type.

    Raises
    ------
    KernelTypeError
        If the dimension ranges over an index sort, whose terms are the
        elements of no type, or is a positional extent that is not a size.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        axis = dimension.axis
        if isinstance(axis, UserIndexSort):
            raise KernelTypeError(
                f"kernel:{kernel}:{reason}",
                phrase(
                    f"{kernel} {use}, and ",
                    mention_static(dimension),
                    " ranges over the "
                    f"index sort {axis.name}: no type has the terms of an index sort "
                    "as its elements",
                ),
            )
        return axis
    if not _positional(dimension):
        raise KernelTypeError(
            f"kernel:{kernel}:{reason}",
            phrase(
                f"{kernel} {use}, and ",
                mention_static(dimension),
                " is not a size: write "
                "a literal, a static Nat binder, or a sum or product of them",
            ),
        )
    return fin_type(dimension)


def position_type(kernel: str, dimension: IndexTerm) -> TypeExpr:
    """The type of a kernel's positions along a dimension.

    A position along a dimension of size ``s`` is an element of ``Fin s``,
    held as an ``Int`` whatever the dimension's kind; it denotes the
    element of the dimension's type at that position.

    Parameters
    ----------
    kernel : str
        The kernel, for the diagnostic.
    dimension : IndexTerm
        The dimension.

    Returns
    -------
    TypeExpr
        ``Fin s``.

    Raises
    ------
    KernelTypeError
        If the dimension's elements are not values: it ranges over an index
        sort, or is a positional extent that is not a size.
    """
    dimension_type(
        kernel, dimension, "returns elements of the type of its axis", "positions"
    )
    return fin_type(dimension_size(dimension))


def product_dimension(kernel: str, first: IndexTerm, second: IndexTerm) -> IndexTerm:
    """The axis over the product of two axes' types, first-major.

    Every pair of dimensions has one: the product of the finite types they
    range over (``Fin e`` for a positional extent ``e``), whose canonical
    order varies the first factor slowest, with the product of their sizes.
    That order is the layout of two adjacent axes, so merging them moves no
    entry.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    first, second : IndexTerm
        The dimensions, outer first.

    Returns
    -------
    IndexTerm
        The product axis, abstract when its size is not a number.

    Raises
    ------
    KernelTypeError
        If a dimension ranges over an index sort or is not a size.
    """
    return named_extent(
        product_type(dimension_type(kernel, first), dimension_type(kernel, second)),
        multiply_indices(dimension_size(first), dimension_size(second)),
    )


__all__ = [
    "HostOption",
    "KernelAbort",
    "KernelCall",
    "KernelExample",
    "KernelNative",
    "KernelOutput",
    "KernelRefused",
    "KernelSpelling",
    "KernelTypeError",
    "KernelTyping",
    "OperandSpec",
    "OptionKind",
    "OptionSpec",
    "SCALAR_FIELDS",
    "SingularSystem",
    "TensorKernelSpec",
    "broadcast_batch",
    "dimension_type",
    "position_type",
    "field_of",
    "literal_extent",
    "product",
    "product_dimension",
    "record",
    "require_axis",
    "same_field",
    "smaller_axis",
    "split_tensor",
    "tensor",
]
