"""Function and structure operands of tensor kernels.

Most kernels read tensors. A kernel that integrates a vector field, or
otherwise calls back into the program, reads a *function operand*: a
function value of the program, which each runtime hands to the
implementation as a [`KernelFunction`][quivers.qiec.kernel_functions.KernelFunction].
A kernel generic over its state reads a *structure operand*: a value of
any first-order type (a tensor, or a record or product of tensors), held
as the runtime holds it, which [`flatten`][quivers.qiec.kernel_functions.flatten]
packs into one axis of numbers and a [`StructureLayout`][quivers.qiec.kernel_functions.StructureLayout]
that unpacks it.

A function value reads the locals it closed over as well as its
argument. Its [`parameters`][quivers.qiec.kernel_functions.KernelFunction.parameters]
are the tensors among them, and a call names the tensors to read in their
place, so an implementation can differentiate with respect to them
explicitly (the adjoint method does) and a traced graph can replay a call
on new values of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Protocol, cast

import didactic.api as dx
import torch

from quivers._lazy import lazy_module
from quivers._traced import GraphCache, tensor_layout
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.continuous.literal_precision import literal_precision, run_literal_dtype
from quivers.qiec._models import QiecModel
from quivers.qiec._scalar_field import ScalarFieldProgram

if TYPE_CHECKING:
    from quivers.ode import solvers
else:
    solvers = lazy_module("quivers.ode.solvers")


class RecordValue(Protocol):
    """A record as a runtime holds it: labels and aligned field values."""

    @property
    def labels(self) -> tuple[str, ...]:
        """The field labels.

        Returns
        -------
        tuple[str, ...]
            In canonical order.
        """
        ...

    @property
    def values(self) -> tuple[StructureValue, ...]:
        """The field values.

        Returns
        -------
        tuple[StructureValue, ...]
            Aligned with the labels.
        """
        ...

    def rebound(self, **changes: tuple[StructureValue, ...]) -> RecordValue:
        """The record with some fields of its model replaced.

        Parameters
        ----------
        **changes : tuple[StructureValue, ...]
            ``values=`` the new field values.

        Returns
        -------
        RecordValue
            The record with the new values.
        """
        ...


type StructureValue = (
    torch.Tensor | float | int | tuple[StructureValue, ...] | RecordValue
)
"""A first-order value as a runtime holds it: numbers, products, records."""


class KernelFunction(Protocol):
    """A function value of the program, as a kernel's implementation calls it."""

    @property
    def parameters(self) -> tuple[torch.Tensor, ...]:
        """The tensors the function reads besides its argument.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The tensors among the locals it closed over, in a fixed order.
        """
        ...

    def __call__(
        self, argument: StructureValue, parameters: tuple[torch.Tensor, ...]
    ) -> StructureValue:
        """Apply the function, reading ``parameters`` in place of its own.

        Parameters
        ----------
        argument : StructureValue
            The argument, as the runtime holds it.
        parameters : tuple[torch.Tensor, ...]
            Tensors aligned with `parameters`, read in their place.

        Returns
        -------
        StructureValue
            The result, as the runtime holds it.
        """
        ...


class StructureLayout(QiecModel):
    """How a first-order value packs into one axis of numbers.

    The leaves are taken depth first, a record's fields in label order and
    a product's components in order; each leaf contributes its entries in
    row-major order.

    Parameters
    ----------
    template
        A value of the layout, whose containers a rebuilt value copies.
    shapes
        Each leaf's shape.
    """

    template: StructureValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    shapes: tuple[tuple[int, ...], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def size(self) -> int:
        """The number of entries.

        Returns
        -------
        int
            The sum of the leaves' entry counts.
        """
        return sum(math.prod(shape) for shape in self.shapes)

    @property
    def is_tensor(self) -> bool:
        """Whether the value is one tensor rather than a record or product.

        Returns
        -------
        bool
            True for a tensor or number.
        """
        return not (isinstance(self.template, tuple) or is_record(self.template))

    def pack(self, value: StructureValue) -> torch.Tensor:
        """The entries of a value of the layout, on one axis.

        Parameters
        ----------
        value : StructureValue
            The value.

        Returns
        -------
        torch.Tensor
            Its entries, of shape ``(size,)``.

        Raises
        ------
        ValueError
            If the value's leaves do not have the layout's shapes.
        """
        leaves = _leaves(value)
        shapes = tuple(tuple(leaf.shape) for leaf in leaves)
        if shapes != self.shapes:
            raise ValueError(
                f"a value of shapes {shapes} does not have the layout {self.shapes}"
            )
        if self.is_tensor and len(shapes[0]) == 1:
            return leaves[0]
        return _joined(leaves)

    def rebuild(self, flat: torch.Tensor) -> StructureValue:
        """The value whose entries are ``flat``.

        Parameters
        ----------
        flat : torch.Tensor
            Entries, of shape ``(size,)``.

        Returns
        -------
        StructureValue
            A value with the template's containers.
        """
        if self.is_tensor:
            shape = self.shapes[0]
            return flat if tuple(flat.shape) == shape else flat.reshape(shape)
        pieces = iter(self._split(flat))
        return _rebuilt(self.template, pieces)

    def rebuild_rows(self, rows: torch.Tensor) -> StructureValue:
        """A tensor of values of the layout along a new outermost axis.

        Parameters
        ----------
        rows : torch.Tensor
            Entries, of shape ``(m, size)``.

        Returns
        -------
        StructureValue
            For a tensor layout, one tensor of shape ``(m, *shape)``;
            otherwise the tuple of the ``m`` values, as the runtimes hold
            a tensor of records or products.
        """
        if self.is_tensor:
            return rows.reshape(rows.shape[0], *self.shapes[0])
        return tuple(self.rebuild(row) for row in rows.unbind(0))

    def _split(self, flat: torch.Tensor) -> list[torch.Tensor]:
        """The leaves of a packed value.

        Parameters
        ----------
        flat : torch.Tensor
            Entries, of shape ``(size,)``.

        Returns
        -------
        list[torch.Tensor]
            Each leaf in its shape.
        """
        sizes = [math.prod(shape) for shape in self.shapes]
        return [
            piece.reshape(shape)
            for piece, shape in zip(flat.split(sizes), self.shapes, strict=True)
        ]


def is_record(value: StructureValue) -> bool:
    """Whether a value is a record as a runtime holds it.

    A record is a model with field labels and aligned values; the check
    reads the attributes themselves, since a model's fields are not class
    attributes a structural ``isinstance`` could see.

    Parameters
    ----------
    value : StructureValue
        The value.

    Returns
    -------
    bool
        True for a record.
    """
    return (
        isinstance(value, QiecModel)
        and hasattr(value, "labels")
        and hasattr(value, "values")
    )


def _leaves(value: StructureValue) -> list[torch.Tensor]:
    """The tensor leaves of a value, depth first.

    Parameters
    ----------
    value : StructureValue
        The value.

    Returns
    -------
    list[torch.Tensor]
        Its leaves, numbers as zero-dimensional double tensors.

    Raises
    ------
    TypeError
        If a leaf is neither a tensor nor a number.
    """
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, bool):
        raise TypeError("a Boolean is not a number a kernel integrates")
    if isinstance(value, int | float):
        return [torch.tensor(float(value), dtype=torch.float64)]
    if isinstance(value, tuple):
        return [leaf for item in value for leaf in _leaves(item)]
    if is_record(value):
        return [
            leaf for item in cast(RecordValue, value).values for leaf in _leaves(item)
        ]
    raise TypeError(f"a {type(value).__name__} is not a first-order value of numbers")


def _joined(leaves: list[torch.Tensor]) -> torch.Tensor:
    """Leaves' entries on one axis, at their common dtype.

    Parameters
    ----------
    leaves : list[torch.Tensor]
        The leaves.

    Returns
    -------
    torch.Tensor
        The concatenated entries.
    """
    if len(leaves) == 1:
        return leaves[0].reshape(-1)
    dtype = leaves[0].dtype
    for leaf in leaves[1:]:
        dtype = torch.promote_types(dtype, leaf.dtype)
    return torch.cat([leaf.reshape(-1).to(dtype) for leaf in leaves])


def _rebuilt(template: StructureValue, pieces: _Pieces) -> StructureValue:
    """A value with a template's containers and the next leaves.

    Parameters
    ----------
    template : StructureValue
        The containers to copy.
    pieces : _Pieces
        The leaves, consumed depth first.

    Returns
    -------
    StructureValue
        The rebuilt value.
    """
    if isinstance(template, tuple):
        return tuple(_rebuilt(item, pieces) for item in template)
    if is_record(template):
        record = cast(RecordValue, template)
        return record.rebound(
            values=tuple(_rebuilt(item, pieces) for item in record.values)
        )
    return next(pieces)


class _Pieces(Protocol):
    """An iterator of leaves."""

    def __next__(self) -> torch.Tensor:
        """The next leaf.

        Returns
        -------
        torch.Tensor
            The leaf.
        """
        ...


def flatten(value: StructureValue) -> tuple[torch.Tensor, StructureLayout]:
    """A first-order value's entries on one axis, and its layout.

    Parameters
    ----------
    value : StructureValue
        The value, as a runtime holds it.

    Returns
    -------
    tuple[torch.Tensor, StructureLayout]
        The entries, of shape ``(n,)``, and the layout that rebuilds the
        value from them.

    Raises
    ------
    TypeError
        If a leaf is neither a tensor nor a number.
    """
    leaves = _leaves(value)
    layout = StructureLayout(
        template=value, shapes=tuple(tuple(leaf.shape) for leaf in leaves)
    )
    return _joined(leaves), layout


_TRACED = GraphCache(capacity=8)


class FlatField(QiecModel):
    """A function of ``(t, x)`` read as a function of a time and packed entries.

    A call evaluates the program's function once per layout of its tensors
    under a recorder (`quivers._traced`), and replays the torch calls of
    that run afterwards, so a function that the reference machine
    interprets costs, after its first call, what the same torch code
    written by hand costs. A run whose replay would read different data
    into the host runs the function itself.

    Parameters
    ----------
    function
        The program's function, of a time and a state.
    layout
        The state's layout.
    output
        The layout of the function's result, which may differ from the
        state's (a diffusion with several noise columns).
    shaped
        Whether a tensor state keeps its shape through the field call.
    """

    function: KernelFunction = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    layout: StructureLayout = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    output: StructureLayout = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    shaped: bool = dx.field(default=False, opaque=True, extras=OPAQUE_BY_VALUE)

    def __call__(
        self,
        time: torch.Tensor,
        state: torch.Tensor,
        parameters: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """The packed or shaped result at a time and state.

        Parameters
        ----------
        time : torch.Tensor
            The time, a scalar.
        state : torch.Tensor
            The state, flat unless the field preserves its shape.
        parameters : tuple[torch.Tensor, ...]
            Read in place of the function's own parameters.

        Returns
        -------
        torch.Tensor
            The result in the same representation as the state.
        """
        key = (
            tensor_layout(time),
            tensor_layout(state),
            tuple(tensor_layout(parameter) for parameter in parameters),
            torch.is_grad_enabled(),
        )
        return _TRACED.call_flat(self, key, self._evaluate, (time, state, *parameters))

    def direct_tensor_field(self) -> solvers.Field | None:
        """Prepare an already-compiled field with compatible tensor layouts.

        Returns
        -------
        Callable or None
            The direct field with the original shape checks. The body
            must be compiled, and the tensors must be flat or retain their
            original shapes through the field call.
        """
        function = self.function
        if not (
            isinstance(function, PythonFunction)
            and function.body_is_compiled
            and self.layout.is_tensor
            and self.output.is_tensor
            and (
                self.shaped
                or len(self.layout.shapes[0]) == len(self.output.shapes[0]) == 1
            )
        ):
            return None
        input_shape = self.layout.shapes[0]
        output_shape = self.output.shapes[0]
        pack = self.output.pack
        preserve_shape = self.shaped
        body = function.body

        def evaluate(
            time: torch.Tensor,
            state: torch.Tensor,
            parameters: tuple[torch.Tensor, ...],
        ) -> torch.Tensor:
            """Call the compiled body on a state and pack the checked result.

            Parameters
            ----------
            time
                The time at which to evaluate the field.
            state
                The packed state.
            parameters
                The captured tensors to pass to the field.

            Returns
            -------
            torch.Tensor
                The field evaluated and packed into the declared output layout.
            """
            shaped = state if state.shape == input_shape else state.reshape(input_shape)
            result = body((time, shaped), parameters)
            if isinstance(result, torch.Tensor) and result.shape == output_shape:
                return result
            packed = pack(result)
            return packed.reshape(output_shape) if preserve_shape else packed

        return evaluate

    def _evaluate(
        self, time: torch.Tensor, state: torch.Tensor, *parameters: torch.Tensor
    ) -> torch.Tensor:
        """Run the program's function on unpacked arguments.

        Parameters
        ----------
        time : torch.Tensor
            The time.
        state : torch.Tensor
            The state, flat unless the field preserves its shape.
        *parameters : torch.Tensor
            The parameters.

        Returns
        -------
        torch.Tensor
            The result in the same representation as the state.
        """
        argument = state if self.shaped else self.layout.rebuild(state)
        result = self.function((time, argument), tuple(parameters))
        if not self.shaped:
            return self.output.pack(result)
        shape = self.output.shapes[0]
        if isinstance(result, torch.Tensor) and result.shape == shape:
            return result
        return self.output.pack(result).reshape(shape)


def output_layout(
    function: KernelFunction,
    time: torch.Tensor,
    layout: StructureLayout,
    state: torch.Tensor,
) -> StructureLayout:
    """The layout of a function's result, from one call.

    Parameters
    ----------
    function : KernelFunction
        The function of a time and state.
    time : torch.Tensor
        A time.
    layout : StructureLayout
        The state's layout.
    state : torch.Tensor
        A packed state.

    Returns
    -------
    StructureLayout
        The result's layout.
    """
    with torch.no_grad():
        result = function((time, layout.rebuild(state)), function.parameters)
    return flatten(result)[1]


def plain_function(
    body: Callable[[StructureValue, tuple[torch.Tensor, ...]], StructureValue],
    parameters: tuple[torch.Tensor, ...],
) -> KernelFunction:
    """A kernel function from a Python function of an argument and parameters.

    Parameters
    ----------
    body : Callable[[StructureValue, tuple[torch.Tensor, ...]], StructureValue]
        The function.
    parameters : tuple[torch.Tensor, ...]
        Its parameters' current values.

    Returns
    -------
    KernelFunction
        The function as an implementation calls it.
    """
    return PythonFunction(body=body, held=parameters)


class PythonFunction(QiecModel):
    """A Python function of an argument and explicit parameters.

    Parameters
    ----------
    body
        The function.
    held
        The parameters' current values.
    affine_parameters
        Optional capture positions of the matrix and offset of a
        checked time-independent affine field.
    scalar_program
        The optional arithmetic program of a checked scalar vector field.
    body_is_compiled
        Whether the runtime compiled the body to Torch operations.
    """

    body: Callable[[StructureValue, tuple[torch.Tensor, ...]], StructureValue] = (
        dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    held: tuple[torch.Tensor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    affine_parameters: tuple[int, int] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    scalar_program: ScalarFieldProgram | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    body_is_compiled: bool = dx.field(
        default=False, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def parameters(self) -> tuple[torch.Tensor, ...]:
        """The parameters' current values.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The held tensors.
        """
        return self.held

    def __call__(
        self, argument: StructureValue, parameters: tuple[torch.Tensor, ...]
    ) -> StructureValue:
        """Apply the function.

        Parameters
        ----------
        argument : StructureValue
            The argument.
        parameters : tuple[torch.Tensor, ...]
            The parameters to read.

        Returns
        -------
        StructureValue
            The result.
        """
        return self.body(argument, parameters)


def _floating(value: object) -> Iterator[torch.dtype]:
    """The floating dtypes a kernel reads an operand in.

    Parameters
    ----------
    value : object
        The operand.

    Yields
    ------
    torch.dtype
        The dtype of each floating tensor in it, and double precision for a
        host number, which `flatten` reads as one. A function has none.
    """
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            yield value.dtype
    elif isinstance(value, float | int):
        yield torch.float64
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _floating(item)
    elif is_record(cast(StructureValue, value)):
        yield from _floating(cast(RecordValue, value).values)


def _at_precision(
    body: Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue],
    precision: torch.dtype,
) -> Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue]:
    """A function whose literals take one working precision at every call.

    Parameters
    ----------
    body : Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue]
        The function of the captured tensors and the argument.
    precision : torch.dtype
        The precision.

    Returns
    -------
    Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue]
        The function at that precision.
    """

    def at(held: tuple[torch.Tensor, ...], argument: StructureValue) -> StructureValue:
        """Apply the function.

        Parameters
        ----------
        held : tuple[torch.Tensor, ...]
            The captured tensors' values.
        argument : StructureValue
            The argument.

        Returns
        -------
        StructureValue
            The result.
        """
        with literal_precision(precision):
            return body(held, argument)

    return at


class CapturingFunction(QiecModel):
    """A function of one argument that names the tensors it captures.

    The compiled runtime builds a lambda as one, so that a kernel taking
    it as a function operand reads the captured tensors as its explicit
    parameters: a gradient reaches them, and a traced graph reads them as
    inputs rather than as constants.

    Parameters
    ----------
    body
        The function of the captured tensors and the argument.
    held
        The captured tensors' current values.
    affine_parameters
        Optional capture positions of the matrix and offset of a
        checked time-independent affine field.
    scalar_program
        The optional arithmetic program of a checked scalar vector field.
    body_is_compiled
        Whether the runtime compiled the body to Torch operations.
    at
        The body at a working precision, and whether every floating tensor
        it reads has that dtype, where the runtime compiled one.
    """

    body: Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue] = (
        dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    at: (
        Callable[
            [torch.dtype, bool],
            Callable[[tuple[torch.Tensor, ...], StructureValue], StructureValue],
        ]
        | None
    ) = dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)
    held: tuple[torch.Tensor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    affine_parameters: tuple[int, int] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    scalar_program: ScalarFieldProgram | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    body_is_compiled: bool = dx.field(
        default=False, opaque=True, extras=OPAQUE_BY_VALUE
    )

    def __call__(self, argument: StructureValue) -> StructureValue:
        """Apply the function at its captured tensors.

        Parameters
        ----------
        argument : StructureValue
            The argument.

        Returns
        -------
        StructureValue
            The result.
        """
        return self.body(self.held, argument)

    def kernel_function(self, operands: Sequence[object] = ()) -> KernelFunction:
        """The function as a kernel calls it, its captured tensors explicit.

        A kernel may apply it outside the run, when a traced graph replays
        the call, so the run's working precision is fixed here.

        Parameters
        ----------
        operands : Sequence[object]
            The operands of the kernel, from which it makes the arguments.

        Returns
        -------
        KernelFunction
            The function of the argument and the captured tensors.
        """
        body = self.body
        precision = run_literal_dtype()
        if precision is not None:
            body = (
                _at_precision(body, precision)
                if self.at is None
                else self.at(
                    precision,
                    all(
                        dtype == precision
                        for value in (*operands, self.held)
                        for dtype in _floating(value)
                    ),
                )
            )

        def applied(
            argument: StructureValue, parameters: tuple[torch.Tensor, ...]
        ) -> StructureValue:
            """Apply the function at given values of its captured tensors.

            Parameters
            ----------
            argument : StructureValue
                The argument.
            parameters : tuple[torch.Tensor, ...]
                The captured tensors' values to read.

            Returns
            -------
            StructureValue
                The result.
            """
            return body(parameters, argument)

        return PythonFunction(
            body=applied,
            held=self.held,
            affine_parameters=self.affine_parameters,
            scalar_program=self.scalar_program,
            body_is_compiled=self.body_is_compiled,
        )


__all__ = [
    "CapturingFunction",
    "FlatField",
    "KernelFunction",
    "PythonFunction",
    "StructureLayout",
    "StructureValue",
    "flatten",
    "is_record",
    "output_layout",
    "plain_function",
    "KernelRecordValue",
]


KernelRecordValue = RecordValue
"""The record protocol for a kernel operand."""
