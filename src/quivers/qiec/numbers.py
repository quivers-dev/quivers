"""The numbers of the reference machine, as tensors.

Every value of a numeric type that the machine computes is a
`torch.Tensor`: a ``Real`` or a ``LogWeight`` is a zero-dimensional
floating tensor of the run's real dtype, a ``Complex`` a zero-dimensional
complex tensor whose real and imaginary parts have that dtype, an ``Int`` a zero-dimensional
``int64`` tensor, a ``Bool`` a zero-dimensional ``bool`` tensor, and a
``Tensor`` of one of those element types a tensor of its shape. A value of
any other type keeps its host form: a string, a constructor, a product as a
tuple, a tensor of structured elements as nested tuples.

So the machine keeps the gradient of everything it computes, and a number
leaves the tensor representation in exactly three places, each of which
reads a discrete value and none of which needs a derivative:

* a *decision*, the condition of a branch (`decide`), which selects the
  code that runs;
* a *host index*, an ``Int`` that selects an entry of a tuple of
  structured values or keys an item (`host_index`, `discrete_key`), and a
  number a report states (`host_real`);
* the *host boundary*, where values enter from or return to Python
  (`machine_value`, `host_value`).

Over many positions at once (`quivers._positions.map_positions`) a value
may depend on the position. A decision or a host index read from such a
value has one answer per position, which no single evaluation can follow;
reading one raises `PositionDependentControl`, and the caller evaluates the
positions one at a time instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING, Literal, cast

import didactic.api as dx
import torch

from quivers._lazy import lazy_module

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
else:
    # an exact domain builds object arrays of fractions only when it runs
    np = lazy_module("numpy")

from quivers._positions import depends_on_position
from quivers.core.exact import (
    NOMINAL_DTYPE,
    InexactOperation,
    RationalTensor,
    entries_of,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import LOG_WEIGHT, tensor_shape
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    IndexLiteral,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    fin_extent,
)

type NumberKind = Literal["real", "complex", "integer", "truth"]
"""What kind of number a numeric type holds."""

type RealDtype = Literal["float16", "bfloat16", "float32", "float64", "rational"]
"""The representations a run may carry its real numbers in: a floating
dtype, or ``"rational"`` for exact rational numbers
(`quivers.core.exact.RationalTensor`)."""

type Number = torch.Tensor
"""A number of the machine."""

_KINDS: dict[TypeExpr, NumberKind] = {
    REAL: "real",
    LOG_WEIGHT: "real",
    COMPLEX: "complex",
    INT: "integer",
    BOOL: "truth",
}
"""The numeric scalar types and the kind of number each holds."""


class PositionDependentControl(RuntimeError):
    """A discrete value read for control depends on the position.

    Raised over many positions at once when a branch condition, a host
    index, or an item key differs between positions: one evaluation cannot
    take every branch, so the positions must be evaluated one at a time.

    Parameters
    ----------
    what : str
        What read the value.
    """

    def __init__(self, what: str) -> None:
        super().__init__(f"{what} depends on the position")
        self.what = what


class NumberDomain(QiecModel):
    """The dtype and device a run carries its numbers in.

    An exact domain (``real="rational"``) carries ``Real`` and ``LogWeight``
    values as exact rational tensors on the CPU, so a run either computes
    them exactly or refuses the first operation the rationals are not
    closed under (`quivers.core.exact`).

    Parameters
    ----------
    real
        The floating dtype of ``Real`` and ``LogWeight`` values, or
        ``"rational"`` for exact rationals.
    device
        The device of every number. An exact domain is on the CPU.
    fused
        Permit fused PyTorch arithmetic within pure tensor regions. Use
        finite inputs and intermediates. Rounding can affect later control
        decisions. This option is unavailable for exact rationals.
    """

    real: RealDtype = "float64"
    device: str = "cpu"
    fused: bool = False

    @dx.model_validator()
    def _exact_on_host(self) -> None:
        """Keep an exact domain on the CPU, where its entries live.

        Raises
        ------
        ValueError
            If an exact domain names another device or requests floating fusion.
        """
        if self.real == "rational" and self.fused:
            raise ValueError("fused tensor arithmetic requires floating point")
        if self.real == "rational" and self.device != "cpu":
            raise ValueError(
                f"an exact domain holds its rationals on the CPU, not {self.device!r}"
            )

    @classmethod
    def exact(cls) -> NumberDomain:
        """The exact domain of rational numbers.

        Returns
        -------
        NumberDomain
            The domain with ``real="rational"`` on the CPU.
        """
        return cls(real="rational")

    @property
    def is_exact(self) -> bool:
        """Whether reals are exact rationals.

        Returns
        -------
        bool
            ``True`` for ``real="rational"``.
        """
        return self.real == "rational"

    @classmethod
    def of(cls, tensor: torch.Tensor) -> NumberDomain:
        """The domain of a floating tensor.

        Parameters
        ----------
        tensor : torch.Tensor
            A tensor whose dtype and device the run takes.

        Returns
        -------
        NumberDomain
            The domain; a tensor that is not floating gives the default
            floating dtype.
        """
        if isinstance(tensor, RationalTensor):
            return cls.exact()
        dtype = (
            tensor.dtype if tensor.is_floating_point() else torch.get_default_dtype()
        )
        return cls(real=_dtype_name(dtype), device=str(tensor.device))

    @classmethod
    def of_inputs(
        cls, tensor: torch.Tensor, inputs: Sequence[torch.Tensor]
    ) -> NumberDomain:
        """The domain of a run, on a tensor's device, wide enough for its inputs.

        The real dtype is the promotion of the tensor's floating dtype with
        the floating dtypes of the inputs, so a run given ``float64`` data
        computes in ``float64`` whatever its own input's dtype; with no
        floating tensor among them it is torch's default floating dtype.

        Parameters
        ----------
        tensor : torch.Tensor
            The run's own input, whose device the run takes.
        inputs : Sequence[torch.Tensor]
            The tensors the run is given.

        Returns
        -------
        NumberDomain
            The domain; an exact rational input gives the exact domain.
        """
        if isinstance(tensor, RationalTensor):
            return cls.exact()
        floating = [
            item.dtype
            for item in (tensor, *inputs)
            if item.is_floating_point() and not isinstance(item, RationalTensor)
        ]
        if not floating:
            return cls.of(tensor)
        dtype = floating[0]
        for other in floating[1:]:
            dtype = torch.promote_types(dtype, other)
        return cls(real=_dtype_name(dtype), device=str(tensor.device))

    @classmethod
    def default(cls) -> NumberDomain:
        """The domain of torch's default floating dtype on the CPU.

        Returns
        -------
        NumberDomain
            The domain.
        """
        return cls(real=_dtype_name(torch.get_default_dtype()))

    @cached_property
    def real_dtype(self) -> torch.dtype:
        """The floating dtype.

        Returns
        -------
        torch.dtype
            The dtype ``real`` names; ``float64``, the dtype a rational
            tensor reports, for an exact domain.
        """
        if self.is_exact:
            return NOMINAL_DTYPE
        return getattr(torch, self.real)

    @cached_property
    def torch_device(self) -> torch.device:
        """The device.

        Returns
        -------
        torch.device
            The device ``device`` names.
        """
        return torch.device(self.device)

    def dtype(self, kind: NumberKind) -> torch.dtype:
        """The dtype of one kind of number.

        Parameters
        ----------
        kind : NumberKind
            The kind.

        Returns
        -------
        torch.dtype
            The real dtype, its complex counterpart, ``int64`` or ``bool``.

        Raises
        ------
        InexactOperation
            If the kind is complex and the domain is exact: the exact
            domain holds rational numbers, which are not closed under the
            complex operations the machine provides (``abs``, ``exp``,
            ``cis``), so a run carrying complex numbers is refused.
        """
        if kind == "real":
            return self.real_dtype
        if kind == "complex":
            if self.is_exact:
                raise InexactOperation(
                    "complex",
                    "the exact domain holds rational reals; complex numbers "
                    "need a floating domain",
                )
            return complex_dtype(self.real_dtype)
        if kind == "integer":
            return torch.int64
        return torch.bool

    def number(
        self, kind: NumberKind, value: bool | int | float | complex
    ) -> torch.Tensor:
        """A host scalar as a number of the machine.

        Parameters
        ----------
        kind : NumberKind
            The kind of number.
        value : bool | int | float | complex
            The scalar.

        Returns
        -------
        torch.Tensor
            A zero-dimensional tensor of the kind's dtype; an exact
            domain's real is a rational tensor, a float read as its
            shortest decimal.

        Raises
        ------
        InexactOperation
            If the value has no representation as an exact real.
        """
        if kind == "real" and self.is_exact:
            if isinstance(value, complex):
                raise InexactOperation("real", "a complex value is not an exact real")
            return RationalTensor(value)
        return torch.tensor(value, dtype=self.dtype(kind), device=self.torch_device)

    def zeros(self, shape: tuple[int, ...], kind: NumberKind) -> torch.Tensor:
        """A tensor of zeros of one kind of number.

        Parameters
        ----------
        shape : tuple[int, ...]
            The shape.
        kind : NumberKind
            The kind of number.

        Returns
        -------
        torch.Tensor
            The zeros in the kind's dtype, rational for an exact domain's
            reals.
        """
        if kind == "real" and self.is_exact:
            return RationalTensor(np.zeros(shape, dtype=object))
        return torch.zeros(shape, dtype=self.dtype(kind), device=self.torch_device)

    def real_of(self, value: torch.Tensor) -> torch.Tensor:
        """Integers, truth values, or reals as this domain's reals.

        Parameters
        ----------
        value : torch.Tensor
            A tensor of any numeric dtype.

        Returns
        -------
        torch.Tensor
            The same numbers as reals: exactly, as a rational tensor, for
            an exact domain; in the real dtype otherwise.
        """
        if self.is_exact:
            if isinstance(value, RationalTensor):
                return value
            if value.is_floating_point():
                return RationalTensor(_decimal_entries(value))
            return RationalTensor(entries_of(value))
        return value.to(dtype=self.real_dtype, device=self.torch_device)

    def zero(self) -> torch.Tensor:
        """The real zero, which is the log weight of a certain event.

        Returns
        -------
        torch.Tensor
            ``0`` in the real dtype.
        """
        return self.number("real", 0.0)


_COMPLEX_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.float16: torch.complex32,
    torch.float32: torch.complex64,
    torch.float64: torch.complex128,
}
"""The complex dtype whose parts have each floating dtype."""


def complex_dtype(real: torch.dtype) -> torch.dtype:
    """The complex dtype whose real and imaginary parts have a real dtype.

    Parameters
    ----------
    real : torch.dtype
        A floating dtype.

    Returns
    -------
    torch.dtype
        ``complex32``, ``complex64`` or ``complex128`` for ``float16``,
        ``float32`` or ``float64``.

    Raises
    ------
    TypeError
        If the dtype has no complex counterpart (``bfloat16``).
    """
    if real not in _COMPLEX_DTYPES:
        raise TypeError(f"{real} has no complex counterpart")
    return _COMPLEX_DTYPES[real]


_REAL_NAMES: dict[torch.dtype, RealDtype] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}
"""The floating dtypes a run carries reals in, and their names."""


def _dtype_name(dtype: torch.dtype) -> RealDtype:
    """The name of a floating dtype.

    Parameters
    ----------
    dtype : torch.dtype
        The dtype.

    Returns
    -------
    RealDtype
        Its name.

    Raises
    ------
    TypeError
        If the dtype is not one a run carries reals in.
    """
    if dtype not in _REAL_NAMES:
        raise TypeError(f"{dtype} is not a real dtype of the machine")
    return _REAL_NAMES[dtype]


def number_kind(type_: TypeExpr) -> NumberKind | None:
    """The kind of number a type's values are, if they are numbers.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    NumberKind | None
        The kind for a numeric scalar type or a tensor of one, ``integer``
        for ``Fin e`` or a tensor of it, whose elements are held as their
        positions, ``None`` for every other type.
    """
    shape = tensor_shape(type_)
    return _scalar_kind(type_ if shape is None else shape[0])


def _scalar_kind(type_: TypeExpr) -> NumberKind | None:
    """The kind of number a scalar type's values are held as, if any.

    Parameters
    ----------
    type_ : TypeExpr
        A type that is no tensor.

    Returns
    -------
    NumberKind | None
        The kind of a numeric scalar type, ``integer`` for ``Fin e``, and
        ``None`` for every other type.
    """
    kind = _KINDS.get(type_)
    if kind is None and fin_extent(type_) is not None:
        return "integer"
    return kind


def _holds_structured_values(type_: TypeExpr) -> bool:
    """Whether a type's values are held as structured values, not numbers.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    bool
        True for a family, a product, or any other type whose values no
        tensor holds, and for a tensor of one. False for a numeric type,
        and for a type variable, which says neither.
    """
    shape = tensor_shape(type_)
    entry = type_ if shape is None else shape[0]
    return not isinstance(entry, TypeVariable) and _scalar_kind(entry) is None


def static_shape(type_: TypeExpr) -> tuple[int, ...] | None:
    """The literal shape of a tensor type.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[int, ...] | None
        The dimensions when every one is a literal; ``()`` for a scalar
        type; ``None`` otherwise.
    """
    shape = tensor_shape(type_)
    if shape is None:
        return () if _scalar_kind(type_) is not None else None
    dimensions: list[int] = []
    for dimension in shape[1]:
        if not isinstance(dimension, IndexLiteral) or not isinstance(
            dimension.value, int
        ):
            return None
        dimensions.append(dimension.value)
    return tuple(dimensions)


def _kind_admits(kind: NumberKind, dtype: torch.dtype) -> bool:
    """Whether a tensor's dtype holds numbers of a kind exactly.

    Parameters
    ----------
    kind : NumberKind
        The kind.
    dtype : torch.dtype
        The tensor's dtype.

    Returns
    -------
    bool
        Floating or integer dtypes for reals; complex, floating or
        integer dtypes for complex numbers, a real being the complex
        number with zero imaginary part; integer dtypes for integers;
        ``bool`` for truth values.
    """
    if dtype == torch.bool:
        return kind == "truth"
    if dtype.is_complex:
        return kind == "complex"
    if dtype.is_floating_point:
        return kind in ("real", "complex")
    return kind in ("real", "complex", "integer")


def _host_admits(kind: NumberKind, value: object) -> bool:
    """Whether a host scalar is a number of a kind.

    Parameters
    ----------
    kind : NumberKind
        The kind.
    value : object
        The scalar.

    Returns
    -------
    bool
        A ``bool`` for truth values, an ``int`` that is no ``bool`` for
        integers, an ``int`` or ``float`` that is no ``bool`` for reals,
        and any of those or a ``complex`` for complex numbers.
    """
    if isinstance(value, bool):
        return kind == "truth"
    if isinstance(value, int):
        return kind in ("real", "complex", "integer")
    if isinstance(value, float):
        return kind in ("real", "complex")
    if isinstance(value, complex):
        return kind == "complex"
    return False


_HOST_KINDS: dict[type, tuple[NumberKind, ...]] = {
    bool: ("truth",),
    int: ("real", "complex", "integer"),
    float: ("real", "complex"),
    complex: ("complex",),
}
"""The kinds each built-in host number type belongs to, by exact type."""


def host_leaf_types(value: object) -> frozenset[type] | None:
    """The exact types of the leaves of nested host sequences.

    The sequences are read a level at a time, each level by C-level
    iteration, so reading the types of a large array costs a few passes
    rather than a Python step per entry.

    Parameters
    ----------
    value : object
        Nested lists or tuples, or a scalar.

    Returns
    -------
    frozenset[type] | None
        The types of the leaves (empty when there are none), or None when a
        level holds both sequences and other values, whose entries are read
        one at a time instead.
    """
    level: list[object] = [value]
    while True:
        types = set(map(type, level))
        sequences = types & {list, tuple}
        if not sequences:
            return frozenset(types)
        if types != sequences:
            return None
        level = list(chain.from_iterable(cast("Iterable[Iterable[object]]", level)))


def _host_entries(value: object, kind: NumberKind) -> bool:
    """Whether nested host sequences hold only numbers of a kind.

    Parameters
    ----------
    value : object
        Nested tuples or lists, or a scalar.
    kind : NumberKind
        The kind.

    Returns
    -------
    bool
        Whether every leaf is a host number of the kind.
    """
    leaves = host_leaf_types(value)
    if leaves is not None and leaves <= _HOST_KINDS.keys():
        return all(kind in _HOST_KINDS[leaf] for leaf in leaves)
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, tuple | list):
            pending.extend(item)
        elif not _host_admits(kind, item):
            return False
    return True


def machine_value(type_: TypeExpr, value: object, domain: NumberDomain) -> object:
    """A host value as the machine holds it, by its checked type.

    The value is converted where it enters the machine: a run's argument,
    an attachment, the environment of a host evaluation. A tensor keeps its
    gradient; only its dtype and device are made the run's. A compiled
    record can carry Int and Bool fields as host scalars. Restore these
    fields on the run's device when the declared row is closed.

    Parameters
    ----------
    type_ : TypeExpr
        The value's checked type.
    value : object
        The host value: a number, nested tuples or lists of numbers, a
        tensor, or any value of a non-numeric type.
    domain : NumberDomain
        The run's numbers.

    Returns
    -------
    object
        A tensor for a value of a numeric type whose host form is one;
        components converted for a product; the value itself otherwise,
        so a value of the wrong form reaches the type's validator, which
        names it.
    """
    kind = number_kind(type_)
    if kind is not None:
        return _number(type_, kind, value, domain)
    if isinstance(type_, RecordType) and type_.row.tail is None:
        # The evaluator imports the number domain during initialization.
        from quivers.qiec.evaluator import RuntimeRecord

        fields = type_.row.fields
        if (
            not isinstance(value, RuntimeRecord)
            or value.labels != tuple(field.label for field in fields)
            or len(value.values) != len(fields)
        ):
            return value
        # Preserve existing machine fields and leave ill-typed metadata to
        # the argument validator. In particular, bool is a subclass of int.
        items = tuple(
            machine_value(field.type, item, domain)
            if isinstance(field.type, RecordType)
            or (field.type == BOOL and type(item) is bool)
            or (
                field.type == INT and type(item) is int and -(1 << 63) <= item < 1 << 63
            )
            else item
            for field, item in zip(fields, value.values, strict=True)
        )
        if all(a is b for a, b in zip(items, value.values, strict=True)):
            return value
        return value.with_(values=items)
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor.name.startswith("Product")
        and isinstance(value, tuple | list)
        and len(value) == len(type_.arguments)
    ):
        return tuple(
            machine_value(item, component, domain)  # type: ignore[arg-type]
            for item, component in zip(type_.arguments, value, strict=True)
        )
    shape = tensor_shape(type_)
    if shape is not None and isinstance(value, tuple | list):
        element = shape[0]
        rank = len(shape[1])
        return _nested_elements(value, element, rank, domain)
    return value


def _nested_elements(
    value: tuple[object, ...] | list[object],
    element: TypeExpr,
    rank: int,
    domain: NumberDomain,
) -> tuple[object, ...]:
    """A host tensor of structured elements as nested tuples.

    Parameters
    ----------
    value : tuple or list
        The entries along the outermost axis.
    element : TypeExpr
        The element type.
    rank : int
        The axes left, at least one.
    domain : NumberDomain
        The run's numbers.

    Returns
    -------
    tuple[object, ...]
        Nested tuples, each element converted by its type.
    """
    if rank <= 1:
        return tuple(machine_value(element, item, domain) for item in value)
    return tuple(
        _nested_elements(item, element, rank - 1, domain)
        if isinstance(item, tuple | list)
        else item
        for item in value
    )


def _number(
    type_: TypeExpr, kind: NumberKind, value: object, domain: NumberDomain
) -> object:
    """A host number or tensor of numbers as the machine's tensor.

    Parameters
    ----------
    type_ : TypeExpr
        The numeric type.
    kind : NumberKind
        The kind of its numbers.
    value : object
        The host value.
    domain : NumberDomain
        The run's numbers.

    Returns
    -------
    object
        The tensor, or the value unchanged when it is no number of the
        kind.
    """
    dtype = domain.dtype(kind)
    if kind == "real" and domain.is_exact:
        return _exact_number(type_, value)
    if isinstance(value, torch.Tensor):
        if not _kind_admits(kind, value.dtype):
            return value
        if kind == "integer" and value.dtype != torch.int64:
            return value.to(dtype=torch.int64, device=domain.torch_device)
        if value.dtype == dtype and value.device == domain.torch_device:
            return value
        return value.to(dtype=dtype, device=domain.torch_device)
    if not _host_entries(value, kind):
        stacked = _stacked_entries(value, kind, domain)
        return value if stacked is None else stacked
    tensor = torch.tensor(value, dtype=dtype, device=domain.torch_device)
    shape = static_shape(type_)
    if shape is not None and tensor.numel() == 0 and len(shape) > tensor.dim():
        tensor = tensor.reshape(shape)
    return tensor


def _decimal_entries(value: torch.Tensor) -> npt.NDArray[np.object_]:
    """A floating tensor's entries read as their shortest decimals.

    Parameters
    ----------
    value : torch.Tensor
        A floating tensor.

    Returns
    -------
    numpy.ndarray
        Host floats for conversion by the rational tensor constructor.
    """
    host = value.detach().cpu().to(torch.float64)
    return np.asarray(host.reshape(-1).tolist(), dtype=object).reshape(
        tuple(host.shape)
    )


def _exact_number(type_: TypeExpr, value: object) -> object:
    """A host real or tensor of reals as an exact rational tensor.

    Parameters
    ----------
    type_ : TypeExpr
        The numeric type.
    value : object
        The host value: fractions, integers, floats (read as their
        shortest decimals), nested sequences of them, or a tensor.

    Returns
    -------
    object
        The rational tensor, or the value unchanged when it is no real, so
        the type's validator names it.
    """
    if isinstance(value, RationalTensor):
        return value
    if isinstance(value, torch.Tensor):
        if value.dtype.is_complex:
            return value
        if value.is_floating_point():
            return RationalTensor(_decimal_entries(value))
        return RationalTensor(entries_of(value))
    if not _exact_entries(value):
        if isinstance(value, tuple | list) and value:
            parts = [_exact_number(type_, item) for item in value]
            if all(isinstance(part, RationalTensor) for part in parts):
                try:
                    return torch.stack(
                        [part for part in parts if isinstance(part, RationalTensor)]
                    )
                except InexactOperation, ValueError:
                    return value
        return value
    tensor = RationalTensor(np.asarray(value, dtype=object))
    shape = static_shape(type_)
    if shape is not None and tensor.numel() == 0 and len(shape) > tensor.dim():
        tensor = RationalTensor(np.zeros(shape, dtype=object))
    return tensor


def _exact_entries(value: object) -> bool:
    """Whether nested host sequences hold only exact-readable reals.

    Parameters
    ----------
    value : object
        Nested tuples or lists, or a scalar.

    Returns
    -------
    bool
        Whether every leaf is a fraction, an integer that is no ``bool``,
        or a float.
    """
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, tuple | list):
            pending.extend(item)
        elif isinstance(item, bool) or not isinstance(item, Fraction | int | float):
            return False
    return True


def _stacked_entries(
    value: object, kind: NumberKind, domain: NumberDomain
) -> torch.Tensor | None:
    """Nested sequences whose leaves are tensors or numbers, stacked.

    A tensor given as a sequence of tensors (the weights of several
    axioms, each a leaf of its own) keeps every entry's gradient.

    Parameters
    ----------
    value : object
        Nested tuples or lists.
    kind : NumberKind
        The kind of number.
    domain : NumberDomain
        The run's numbers.

    Returns
    -------
    torch.Tensor | None
        The stacked tensor, or ``None`` when an entry is neither a number
        of the kind nor a tensor admitting it, or the entries differ in
        shape.
    """
    if isinstance(value, torch.Tensor):
        if not _kind_admits(kind, value.dtype):
            return None
        return value.to(dtype=domain.dtype(kind), device=domain.torch_device)
    if _host_admits(kind, value):
        return domain.number(kind, value)  # type: ignore[arg-type]
    if not isinstance(value, tuple | list) or not value:
        return None
    entries = [_stacked_entries(item, kind, domain) for item in value]
    if any(entry is None for entry in entries):
        return None
    try:
        return torch.stack([entry for entry in entries if entry is not None])
    except RuntimeError:
        return None


def host_value(value: object) -> object:
    """A machine value as plain Python data, for the host to print or store.

    Parameters
    ----------
    value : object
        A machine value.

    Returns
    -------
    object
        A number for a zero-dimensional tensor, nested tuples of numbers for
        a tensor of higher rank, the components of a tuple converted, and
        any other value itself.
    """
    if isinstance(value, RationalTensor):
        return value.exact()
    if isinstance(value, torch.Tensor):
        return _tuples(value.detach().cpu().tolist())
    if isinstance(value, tuple):
        return tuple(host_value(item) for item in value)
    return value


def _tuples(value: object) -> object:
    """Nested lists as nested tuples.

    Parameters
    ----------
    value : object
        A number or nested lists of numbers.

    Returns
    -------
    object
        The same with every list a tuple.
    """
    if isinstance(value, list):
        return tuple(_tuples(item) for item in value)
    return value


def decide(value: object, what: str) -> bool:
    """Read a truth value that selects the code a run takes.

    Parameters
    ----------
    value : object
        The machine's truth value.
    what : str
        What decides, for the diagnostics.

    Returns
    -------
    bool
        The truth value.

    Raises
    ------
    TypeError
        If the value is not a scalar truth value.
    PositionDependentControl
        If, over many positions, it depends on the position.
    """
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.bool
        or value.dim() != 0
    ):
        raise TypeError(f"{what} did not evaluate to a scalar Boolean")
    if depends_on_position(value):
        raise PositionDependentControl(what)
    return bool(value)


def host_index(value: object, what: str) -> int:
    """Read an integer that selects among host values.

    Parameters
    ----------
    value : object
        The machine's integer.
    what : str
        What reads it, for the diagnostics.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    TypeError
        If the value is not a scalar integer.
    PositionDependentControl
        If, over many positions, it depends on the position.
    """
    if (
        not isinstance(value, torch.Tensor)
        or value.dim() != 0
        or value.dtype.is_floating_point
        or value.dtype == torch.bool
    ):
        raise TypeError(f"{what} did not evaluate to a scalar Int")
    if depends_on_position(value):
        raise PositionDependentControl(what)
    return int(value)


def host_real(value: torch.Tensor, what: str) -> float:
    """Read a real number a report or a diagnostic states.

    Parameters
    ----------
    value : torch.Tensor
        A scalar real of the machine.
    what : str
        What reads it, for the diagnostics.

    Returns
    -------
    float
        The number; the reading keeps no gradient, since a report is not
        part of the computation. An exact rational is rounded to the
        nearest float, since a report states it, not the run.

    Raises
    ------
    PositionDependentControl
        If, over many positions, it depends on the position.
    """
    if depends_on_position(value):
        raise PositionDependentControl(what)
    if isinstance(value, RationalTensor):
        return float(value.entries.item())
    return float(value.detach())


def discrete_key(
    value: torch.Tensor,
) -> tuple[str, tuple[int, ...], tuple[object, ...]]:
    """The value of a tensor of integers or truth values, as a hashable key.

    Parameters
    ----------
    value : torch.Tensor
        A tensor of a dtype that is not floating.

    Returns
    -------
    tuple[str, tuple[int, ...], tuple[object, ...]]
        Its dtype, its shape and its entries in row-major order.

    Raises
    ------
    PositionDependentControl
        If, over many positions, it depends on the position.
    """
    if depends_on_position(value):
        raise PositionDependentControl("an item key")
    return (str(value.dtype), tuple(value.shape), tuple(value.reshape(-1).tolist()))


__all__ = [
    "host_leaf_types",
    "Number",
    "NumberDomain",
    "complex_dtype",
    "NumberKind",
    "PositionDependentControl",
    "RealDtype",
    "decide",
    "discrete_key",
    "host_index",
    "host_real",
    "host_value",
    "machine_value",
    "number_kind",
    "static_shape",
]
