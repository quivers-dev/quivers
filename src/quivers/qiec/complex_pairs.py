"""Complex values as pairs of reals, for a reader without complex numbers.

A complex number is a pair of reals, its real and imaginary parts, and
every complex primitive is a real formula over the parts. `real_pairs`
rewrites a checked module so no value is complex:

- the type ``Complex`` becomes the product ``(Real, Real)`` and a tensor
  of complex numbers the product of two real tensors of its shape;
- each complex primitive becomes its real formula: products and
  quotients expanded, ``abs`` and ``arg`` through the modulus and a
  half-angle arctangent, ``exp``, ``log``, ``sqrt``, powers and the
  trigonometric functions through their real and imaginary parts;
- a tensor kernel declared linear becomes real matrices, computed from
  the kernel's own implementation at the declared extents, applied to
  the parts;
- a sum or mean of a complex tensor, a selection from one, a tensor
  literal of complex entries and a comprehension of complex entries
  become the pair of the same forms over the parts.

A form with no real lowering, such as a complex family or a kernel that
is not linear in a complex operand, raises `ComplexPairError` with the
reason. The rewritten module computes what the original does, up to the
rounding of the real formulas, and keeps the original's refusals on
concrete values: a quotient by zero, a polar form with a negative
modulus and zero raised to an exponent whose real part is not positive
each reach a real quotient by zero.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.elimination import annotated_type, nodes, rewrite
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.tensor_kernels import HostOption, KernelCall
from quivers.qiec._models import QiecModel
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    DistributionValue,
    Gather,
    KernelOptionValue,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    Reduction,
    TensorKernel,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    COMPLEX,
    INT,
    REAL,
    IndexLiteral,
    IndexTerm,
    TypeApplication,
    TypeExpr,
    product_type,
)

#: The type a complex number becomes.
PAIR = product_type(REAL, REAL)

#: The shape of a value: its dimensions, or ``None`` for a scalar.
type _Shape = tuple[IndexTerm, ...] | None

#: What `mentions_complex` searches: a kernel record, a tuple of them, or
#: nothing.
type _Searched = QiecModel | tuple[_Searched, ...] | None


class ComplexPairError(Exception):
    """A complex form with no lowering to pairs of reals.

    Parameters
    ----------
    kind : str
        The refusal's kind: ``family:<name>`` for a family whose draws are
        complex, else ``complex-pairs:<form>`` for a value form.
    reason : str
        Why it has no real lowering.
    """

    def __init__(self, kind: str, reason: str) -> None:
        super().__init__(f"{kind}: {reason}")
        self.kind = kind
        self.reason = reason


def mentions_complex(root: _Searched) -> bool:
    """Whether a term or type mentions the complex numbers.

    Parameters
    ----------
    root : _Searched
        A kernel record, a tuple of them, or ``None``.

    Returns
    -------
    bool
        ``True`` when ``Complex`` occurs in it.
    """
    return any(node == COMPLEX for node in nodes(root))


def real_pairs(module: QiecModule) -> QiecModule:
    """A module whose complex values are pairs of reals.

    Parameters
    ----------
    module : QiecModule
        A checked, first-order module.

    Returns
    -------
    QiecModule
        The module itself when no computation mentions ``Complex``, else
        the module with every computation rewritten.

    Raises
    ------
    ComplexPairError
        If a complex form has no lowering to pairs of reals.
    """
    if not any(mentions_complex(c) for c in module.computations):
        return module
    taken = {
        node.name
        for c in module.computations
        for node in nodes(c)
        if isinstance(node, Local)
    }
    lowering = _Lowering(taken)
    computations = tuple(
        rewrite(computation, lowering.rule)
        if mentions_complex(computation)
        else computation
        for computation in module.computations
    )
    return module.with_(computations=computations)


def _pair_type(shape: _Shape) -> TypeExpr:
    """The type of the parts of a complex value of a shape.

    Parameters
    ----------
    shape : _Shape
        The value's dimensions, or ``None`` for a scalar.

    Returns
    -------
    TypeExpr
        ``(Real, Real)``, or the product of two real tensors.
    """
    part = _typed(REAL, shape)
    return product_type(part, part)


def _typed(element: TypeExpr, shape: _Shape) -> TypeExpr:
    """A scalar type, or the tensor of it with a shape.

    Parameters
    ----------
    element : TypeExpr
        The scalar type.
    shape : _Shape
        The dimensions, or ``None``.

    Returns
    -------
    TypeExpr
        The element itself or the tensor type.
    """
    return element if shape is None else tensor_type(element, shape)


def _shape_of(type_: TypeExpr | None) -> _Shape:
    """The dimensions of a tensor type, or ``None`` for any other type.

    Parameters
    ----------
    type_ : TypeExpr | None
        The type.

    Returns
    -------
    _Shape
        The dimensions.
    """
    if type_ is None:
        return None
    split = tensor_shape(type_)
    return None if split is None else tuple(split[1])


def _part_shape(value: Value) -> _Shape:
    """The shape of each part of a value that is a pair of parts.

    Parameters
    ----------
    value : Value
        A value of a pair type, or a real value.

    Returns
    -------
    _Shape
        The dimensions of the parts.
    """
    type_ = annotated_type(value)
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor.id == PAIR.constructor.id
    ):
        part = type_.arguments[0]
        assert isinstance(part, TypeApplication)
        return _shape_of(part)
    return _shape_of(type_)


def _broadcast(*shapes: _Shape) -> _Shape:
    """The shape elementwise arithmetic over values of some shapes has.

    Parameters
    ----------
    *shapes : _Shape
        The operands' shapes.

    Returns
    -------
    _Shape
        The longest shape, or ``None`` when every operand is a scalar.
    """
    tensors = [shape for shape in shapes if shape is not None]
    return max(tensors, key=len) if tensors else None


class _Lowering:
    """The rewrite of each node, with fresh names for shared parts.

    Parameters
    ----------
    taken : set[str]
        The names the module's locals already have.
    """

    def __init__(self, taken: set[str]) -> None:
        self._taken = taken
        self._count = 0

    def _fresh(self, role: str, type_: TypeExpr) -> Local:
        """A local of a name no binder of the module has.

        Parameters
        ----------
        role : str
            What the local holds.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Local
            The local.
        """
        while True:
            name = f"complex_{role}{self._count}"
            self._count += 1
            if name not in self._taken:
                self._taken.add(name)
                return Local(name=name, type=type_)

    # ------------------------------------------------------------------
    # The rule
    # ------------------------------------------------------------------

    def rule(self, original: object, rebuilt: object) -> object:
        """The rewrite of one node.

        Parameters
        ----------
        original : object
            The node as the module states it.
        rebuilt : object
            The node over its rewritten children.

        Returns
        -------
        object
            The node's real lowering.

        Raises
        ------
        ComplexPairError
            If the node is complex and has no real lowering.
        """
        if isinstance(original, TypeApplication):
            if original == COMPLEX:
                return PAIR
            split = tensor_shape(original)
            if split is not None and split[0] == COMPLEX:
                return _pair_type(tuple(split[1]))
            return rebuilt
        if isinstance(original, PrimitiveApplication):
            assert isinstance(rebuilt, PrimitiveApplication)
            formula = _FORMULAS.get(original.name)
            if formula is None:
                return rebuilt
            return self._apply_formula(original, rebuilt, formula)
        if isinstance(original, TensorKernel):
            assert isinstance(rebuilt, TensorKernel)
            if not mentions_complex((original.arguments, original.result_type)):
                return rebuilt
            return self._linear_kernel(original, rebuilt)
        if isinstance(original, Reduction):
            assert isinstance(rebuilt, Reduction)
            if not mentions_complex(annotated_type(original.value)):
                return rebuilt
            if original.operator not in ("sum", "mean"):
                raise ComplexPairError(
                    f"complex-pairs:reduction:{original.operator}",
                    f"{original.operator} of complex entries has no real lowering here; "
                    "sum and mean are taken of each part",
                )
            return self._pair(
                tuple(
                    Reduction(
                        operator=rebuilt.operator,
                        value=self._part(rebuilt.value, index),
                        result_type=REAL,
                    )
                    for index in (0, 1)
                ),
                None,
            )
        if isinstance(original, Gather):
            assert isinstance(rebuilt, Gather)
            if not mentions_complex(original.result_type):
                return rebuilt
            shape = _shape_of(original.result_type)
            return self._pair(
                tuple(
                    Gather(
                        value=self._part(rebuilt.value, index),
                        index=rebuilt.index,
                        result_type=_typed(REAL, shape),
                    )
                    for index in (0, 1)
                ),
                shape,
            )
        if isinstance(original, TensorValue):
            assert isinstance(rebuilt, TensorValue)
            if not mentions_complex(original.result_type):
                return rebuilt
            shape = _shape_of(original.result_type)
            return self._pair(
                tuple(
                    TensorValue(
                        items=tuple(self._part(item, index) for item in rebuilt.items),
                        result_type=_typed(REAL, shape),
                    )
                    for index in (0, 1)
                ),
                shape,
            )
        if isinstance(original, Comprehension):
            assert isinstance(rebuilt, Comprehension)
            if not mentions_complex(original.result_type):
                return rebuilt
            shape = _shape_of(original.result_type)
            return self._pair(
                tuple(
                    rebuilt.with_(
                        body=self._part(rebuilt.body, index),
                        result_type=_typed(REAL, shape),
                    )
                    for index in (0, 1)
                ),
                shape,
            )
        if isinstance(original, DistributionValue) and mentions_complex(
            original.result_type
        ):
            raise ComplexPairError(
                f"family:{original.name}",
                "the target has no complex numbers, and no real family draws "
                "the parts of its draws",
            )
        if not isinstance(original, _CARRIERS) and mentions_complex(
            getattr(original, "result_type", None)
        ):
            raise ComplexPairError(
                f"complex-pairs:{type(original).__name__}",
                "this form of complex value has no lowering to pairs of reals",
            )
        return rebuilt

    # ------------------------------------------------------------------
    # Parts and pairs
    # ------------------------------------------------------------------

    def _part(self, value: Value, index: int) -> Value:
        """The real (0) or imaginary (1) part of a pair value.

        Parameters
        ----------
        value : Value
            A value of a pair type.
        index : int
            The part.

        Returns
        -------
        Value
            The component where the pair is built in place, else its
            projection.
        """
        if isinstance(value, TupleValue):
            return value.items[index]
        if isinstance(value, LetValue):
            return value.with_(
                body=self._part(value.body, index),
                result_type=_typed(REAL, _part_shape(value)),
            )
        return Projection(
            value=value, position=index, result_type=_typed(REAL, _part_shape(value))
        )

    def _pair(self, parts: tuple[Value, ...], shape: _Shape) -> TupleValue:
        """The pair of two parts.

        Parameters
        ----------
        parts : tuple[Value, ...]
            The real and imaginary parts.
        shape : _Shape
            Their dimensions.

        Returns
        -------
        TupleValue
            The pair.
        """
        return TupleValue(items=parts, result_type=_pair_type(shape))

    def _broadcast_part(self, part: Value, shape: _Shape, builder: _Builder) -> Value:
        """Give a complex component the broadcast shape of the result.

        Parameters
        ----------
        part : Value
            One real component of the formula.
        shape : _Shape
            The shape of the complex result.
        builder : _Builder
            The formula builder, used to bind a repeated component once.

        Returns
        -------
        Value
            The component at the result's shape.
        """
        dimensions = shape or ()
        part_shape = _shape_of(annotated_type(part)) or ()
        missing = len(dimensions) - len(part_shape)
        if not missing:
            return part
        part = builder.share(part)
        for axis in range(missing - 1, -1, -1):
            part = Comprehension(
                binder=self._fresh("broadcast", INT),
                extent=dimensions[axis],
                body=part,
                result_type=_typed(REAL, dimensions[axis:]),
            )
        return part

    def _shared(
        self, values: tuple[Value, ...], bindings: list[LetBinding]
    ) -> tuple[Value, ...]:
        """Each value as a name read in its place, bound once.

        Parameters
        ----------
        values : tuple[Value, ...]
            The values a formula reads more than once.
        bindings : list[LetBinding]
            The bindings made so far, extended in place.

        Returns
        -------
        tuple[Value, ...]
            A variable or literal standing for each value.
        """
        shared: list[Value] = []
        for value in values:
            if isinstance(value, Var | LiteralValue):
                shared.append(value)
                continue
            type_ = annotated_type(value)
            assert type_ is not None
            local = self._fresh("part", type_)
            bindings.append(LetBinding(binder=local, value=value))
            shared.append(Var(local=local))
        return tuple(shared)

    def _apply_formula(
        self,
        original: PrimitiveApplication,
        rebuilt: PrimitiveApplication,
        formula: _Formula,
    ) -> Value:
        """A complex primitive written as its real formula.

        Parameters
        ----------
        original : PrimitiveApplication
            The application as stated, which gives the argument and
            result types.
        rebuilt : PrimitiveApplication
            The application over rewritten arguments.
        formula : _Formula
            The real formula.

        Returns
        -------
        Value
            The formula over the arguments' parts, with each argument and
            each part bound once.
        """
        bindings: list[LetBinding] = []
        arguments = self._shared(rebuilt.arguments, bindings)
        parts: list[Value] = []
        for argument, source in zip(arguments, original.arguments, strict=True):
            if annotated_type(source) is not None and mentions_complex(
                annotated_type(source)
            ):
                parts.extend(
                    self._shared(
                        (self._part(argument, 0), self._part(argument, 1)), bindings
                    )
                )
            else:
                parts.append(argument)
        builder = _Builder(original.origin, self)
        result = formula(builder, tuple(parts))
        shape = _shape_of(original.result_type)
        if isinstance(result, tuple):
            components = tuple(
                self._broadcast_part(part, shape, builder) for part in result
            )
            value: Value = self._pair(components, shape)
        else:
            value = result
        bindings.extend(builder.bindings)
        if not bindings:
            return value
        result_type = annotated_type(value)
        assert result_type is not None
        return LetValue(bindings=tuple(bindings), body=value, result_type=result_type)

    # ------------------------------------------------------------------
    # Linear kernels
    # ------------------------------------------------------------------

    def _linear_kernel(self, original: TensorKernel, rebuilt: TensorKernel) -> Value:
        """A linear kernel of complex values as real matrices on the parts.

        Parameters
        ----------
        original : TensorKernel
            The application as stated.
        rebuilt : TensorKernel
            The application over rewritten operands.

        Returns
        -------
        Value
            The real result, or the pair of the result's parts.

        Raises
        ------
        ComplexPairError
            If the kernel is not declared linear, acts along an axis other
            than the innermost, or an extent is not a literal.
        """
        spec = TENSOR_KERNELS[original.kernel]
        construct = f"complex-pairs:{original.kernel}"
        if not spec.linear or len(original.arguments) != 1:
            raise ComplexPairError(
                construct,
                "the kernel is not a linear map of one operand, so a target "
                "without complex numbers has no real form of it",
            )
        options = {
            option.name: _host_option(option.value, construct)
            for option in original.options
        }
        if options.get("axis", -1) != -1:
            raise ComplexPairError(
                construct,
                "its real form applies one matrix along the innermost axis, and "
                "the call transforms another axis",
            )
        operand_type = annotated_type(original.arguments[0])
        operand = tensor_shape(operand_type) if operand_type is not None else None
        result = tensor_shape(original.result_type)
        if operand is None or result is None:
            raise ComplexPairError(construct, "its operand or result is no tensor")
        extents = tuple(_extent(term, construct) for term in operand[1])
        width = extents[-1]
        complex_in = operand[0] == COMPLEX
        complex_out = result[0] == COMPLEX
        call = spec.implementation
        identity = torch.eye(width, dtype=torch.float64)
        images = [call(KernelCall(operands=(identity,), options=options))]
        if complex_in:
            images.append(
                call(
                    KernelCall(
                        operands=(identity.to(torch.complex128) * 1j,), options=options
                    )
                )
            )
        blocks: list[list[torch.Tensor]] = []
        for out_part in (0, 1) if complex_out else (0,):
            row: list[torch.Tensor] = []
            for image in images:
                assert isinstance(image, torch.Tensor)
                values = image.real if out_part == 0 else image.imag
                row.append(values.to(torch.float64).transpose(0, 1).contiguous())
            blocks.append(row)
        operand_parts = (
            (self._part(rebuilt.arguments[0], 0), self._part(rebuilt.arguments[0], 1))
            if complex_in
            else (rebuilt.arguments[0],)
        )
        shape = tuple(result[1])
        bindings: list[LetBinding] = []
        operand_parts = self._shared(operand_parts, bindings)
        outputs = tuple(
            self._matrix_product(row, operand_parts, shape, original, bindings)
            for row in blocks
        )
        value: Value = self._pair(outputs, shape) if complex_out else outputs[0]
        result_type = annotated_type(value)
        assert result_type is not None
        return LetValue(bindings=tuple(bindings), body=value, result_type=result_type)

    def _matrix_product(
        self,
        matrices: list[torch.Tensor],
        operands: tuple[Value, ...],
        shape: tuple[IndexTerm, ...],
        original: TensorKernel,
        bindings: list[LetBinding],
    ) -> Value:
        """The sum of matrices applied along the innermost axis of operands.

        Parameters
        ----------
        matrices : list[torch.Tensor]
            One ``(out, in)`` matrix per operand.
        operands : tuple[Value, ...]
            The real operands, of one shape.
        shape : tuple[IndexTerm, ...]
            The result's dimensions, the matrices' rows innermost.
        original : TensorKernel
            The application, for its origin.
        bindings : list[LetBinding]
            The bindings around the result, extended in place with each
            matrix, bound once outside every comprehension.

        Returns
        -------
        Value
            A comprehension per leading axis around a comprehension over
            the rows, each entry a sum of row-by-operand products; a
            matrix that is zero is left out.
        """
        terms = [
            (matrix, operand)
            for matrix, operand in zip(matrices, operands, strict=True)
            if bool(torch.any(matrix != 0))
        ]
        named = [
            (self._shared((_matrix_literal(matrix),), bindings)[0], operand)
            for matrix, operand in terms
        ]
        return self._rows(named, shape, original)

    def _rows(
        self,
        terms: list[tuple[Value, Value]],
        shape: tuple[IndexTerm, ...],
        original: TensorKernel,
    ) -> Value:
        """The matrix products over the leading axes, one comprehension each.

        Parameters
        ----------
        terms : list[tuple[Value, Value]]
            Each matrix, by name, with the operand it multiplies.
        shape : tuple[IndexTerm, ...]
            The result's dimensions.
        original : TensorKernel
            The application, for its origin.

        Returns
        -------
        Value
            The result.
        """
        extent, rest = shape[0], shape[1:]
        if rest:
            axis = self._fresh("axis", INT)
            inner = self._rows(
                [
                    (
                        matrix,
                        Gather(
                            value=operand,
                            index=Var(local=axis),
                            result_type=_typed(REAL, _gathered(operand)),
                        ),
                    )
                    for matrix, operand in terms
                ],
                rest,
                original,
            )
            return Comprehension(
                binder=axis,
                extent=extent,
                body=inner,
                result_type=_typed(REAL, shape),
            )
        row = self._fresh("row", INT)
        builder = _Builder(_origin_of(original), self)
        entry: Value = builder.literal(0.0)
        for position, (matrix, operand) in enumerate(terms):
            width = _part_shape(operand)
            weights = Gather(
                value=matrix, index=Var(local=row), result_type=_typed(REAL, width)
            )
            product = builder.apply("mul_real", weights, operand)
            total = Reduction(operator="sum", value=product, result_type=REAL)
            entry = total if position == 0 else builder.apply("add_real", entry, total)
        return Comprehension(
            binder=row,
            extent=extent,
            body=entry,
            result_type=_typed(REAL, shape),
        )


#: The forms whose complex type the rewrite of their children carries:
#: they read or build values without computing on the numbers.
_CARRIERS = (TupleValue, Projection, ConditionalValue, LetValue, Var, LiteralValue)


def _gathered(operand: Value) -> _Shape:
    """The shape of one slice of an operand along its outermost axis.

    Parameters
    ----------
    operand : Value
        A real tensor.

    Returns
    -------
    _Shape
        The remaining dimensions.
    """
    shape = _part_shape(operand)
    assert shape is not None
    return shape[1:] or None


def _origin_of(kernel: TensorKernel) -> SourceOrigin:
    """The origin the real form of a kernel application states.

    Parameters
    ----------
    kernel : TensorKernel
        The application.

    Returns
    -------
    SourceOrigin
        A structural origin naming the kernel.
    """
    return SourceOrigin(
        module="complex-pairs",
        structural_path=("kernel", kernel.kernel),
        role="primitive",
        source_protocol="qiec-lowering",
    )


def _host_option(value: KernelOptionValue, construct: str) -> HostOption:
    """A stored kernel option as its host value.

    Parameters
    ----------
    value : KernelOptionValue
        The option, a host value or an index term.
    construct : str
        The kernel, for the refusal.

    Returns
    -------
    HostOption
        The value, an index literal as its integer.

    Raises
    ------
    ComplexPairError
        If the option is an index term other than a literal.
    """
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, IndexLiteral) and isinstance(value.value, int):
        return value.value
    raise ComplexPairError(
        construct, "its real matrices are built at its options, and one is open"
    )


def _extent(term: IndexTerm, construct: str) -> int:
    """A dimension's literal extent.

    Parameters
    ----------
    term : IndexTerm
        The dimension.
    construct : str
        The refused form, for the error.

    Returns
    -------
    int
        The extent.

    Raises
    ------
    ComplexPairError
        If the extent is not a literal.
    """
    if isinstance(term, IndexLiteral) and isinstance(term.value, int):
        return term.value
    raise ComplexPairError(
        construct, "its real matrices are built from the extents, and one is open"
    )


def _matrix_literal(matrix: torch.Tensor) -> TensorValue:
    """A real matrix as a tensor literal of rows.

    Parameters
    ----------
    matrix : torch.Tensor
        The ``(rows, columns)`` matrix.

    Returns
    -------
    TensorValue
        The literal.
    """
    rows, columns = matrix.shape
    row_type = tensor_type(REAL, (IndexLiteral(value=columns, sort=NAT),))
    return TensorValue(
        items=tuple(
            TensorValue(
                items=tuple(
                    LiteralValue(value=float(entry), type=REAL)
                    for entry in row.tolist()
                ),
                result_type=row_type,
            )
            for row in matrix
        ),
        result_type=tensor_type(
            REAL,
            (IndexLiteral(value=rows, sort=NAT), IndexLiteral(value=columns, sort=NAT)),
        ),
    )


class _Builder:
    """Real primitive applications, at the broadcast shape of their arguments.

    Parameters
    ----------
    origin : SourceOrigin
        The origin each application states.
    lowering : _Lowering
        The rewrite, for fresh names.
    """

    def __init__(self, origin: SourceOrigin, lowering: _Lowering) -> None:
        self._origin = origin
        self._lowering = lowering
        self.bindings: list[LetBinding] = []

    def literal(self, value: float) -> LiteralValue:
        """A real literal.

        Parameters
        ----------
        value : float
            The number.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=value, type=REAL)

    def apply(self, name: str, *arguments: Value) -> PrimitiveApplication:
        """A primitive application at its arguments' broadcast shape.

        Parameters
        ----------
        name : str
            The primitive.
        *arguments : Value
            Its arguments.

        Returns
        -------
        PrimitiveApplication
            The application.
        """
        signature = primitive(name)
        shape = _broadcast(*(_shape_of(annotated_type(a)) for a in arguments))
        return PrimitiveApplication(
            primitive=signature.id,
            name=name,
            arguments=arguments,
            result_type=_typed(signature.result, shape),
            origin=self._origin,
        )

    def share(self, value: Value) -> Value:
        """A value bound once and read by name.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        Value
            A variable standing for it, or the value itself when it is
            already a variable or a literal.
        """
        if isinstance(value, Var | LiteralValue):
            return value
        type_ = annotated_type(value)
        assert type_ is not None
        local = self._lowering._fresh("term", type_)
        self.bindings.append(LetBinding(binder=local, value=value))
        return Var(local=local)

    # Arithmetic shorthands --------------------------------------------

    def add(self, x: Value, y: Value) -> Value:
        """``x + y``.

        Parameters
        ----------
        x : Value
            The first real operand.
        y : Value
            The second real operand.

        Returns
        -------
        Value
            The real sum.
        """
        return self.apply("add_real", x, y)

    def sub(self, x: Value, y: Value) -> Value:
        """``x - y``.

        Parameters
        ----------
        x : Value
            The first real operand.
        y : Value
            The second real operand.

        Returns
        -------
        Value
            The real difference.
        """
        return self.apply("sub_real", x, y)

    def mul(self, x: Value, y: Value) -> Value:
        """``x * y``.

        Parameters
        ----------
        x : Value
            The first real operand.
        y : Value
            The second real operand.

        Returns
        -------
        Value
            The real product.
        """
        return self.apply("mul_real", x, y)

    def div(self, x: Value, y: Value) -> Value:
        """``x / y``, refused for a zero divisor.

        Parameters
        ----------
        x : Value
            The first real operand.
        y : Value
            The divisor.

        Returns
        -------
        Value
            The real quotient.
        """
        return self.apply("div_real", x, y)

    def neg(self, x: Value) -> Value:
        """``-x``.

        Parameters
        ----------
        x : Value
            The first real operand.

        Returns
        -------
        Value
            The negated real operand.
        """
        return self.apply("neg_real", x)

    def square(self, x: Value) -> Value:
        """``x * x``.

        Parameters
        ----------
        x : Value
            The first real operand.

        Returns
        -------
        Value
            The square of the real operand.
        """
        return self.apply("square", x)

    def select(self, condition: Value, x: Value, y: Value) -> Value:
        """``x`` where ``condition`` holds, else ``y``.

        Parameters
        ----------
        condition : Value
            The Boolean term that chooses the first operand.
        x : Value
            The term selected where the condition holds.
        y : Value
            The other term.

        Returns
        -------
        Value
            The term selecting one of the two real operands.
        """
        return self.apply("select_real", condition, x, y)

    def guard(self, refused: Value) -> Value:
        """One where a condition fails, zero where it holds.

        Dividing by the guard leaves a value unchanged where the
        condition fails and refuses it, as a quotient by zero, where the
        condition holds: the reference refusal of a complex primitive on
        a concrete argument.

        Parameters
        ----------
        refused : Value
            The Boolean condition under which the original refuses.

        Returns
        -------
        Value
            The guard.
        """
        return self.select(refused, self.literal(0.0), self.literal(1.0))

    def modulus(self, a: Value, b: Value) -> Value:
        """The Euclidean norm of the real and imaginary coordinates.

        Guard the square root's input at the origin so eager branch
        differentiation returns the same zero subgradient as complex abs.

        Parameters
        ----------
        a, b : Value
            The real and imaginary coordinates.

        Returns
        -------
        Value
            The norm, bound once.
        """
        squared = self.share(self.add(self.square(a), self.square(b)))
        zero = self.literal(0.0)
        origin = self.share(self.apply("eq_real", squared, zero))
        safe = self.select(origin, self.literal(1.0), squared)
        return self.share(self.select(origin, zero, self.apply("sqrt", safe)))

    def argument(self, a: Value, b: Value, r: Value) -> Value:
        """The principal argument ``atan2(b, a)`` of ``a + i b`` of modulus ``r``.

        Twice the arctangent of the half-angle tangent: ``b / (r + a)``
        for ``a > 0``, ``(r - a) / b`` for ``b != 0`` otherwise (the two
        are equal there and neither cancels), and ``pi`` on the negative
        real axis, ``0`` at zero. Each quotient's divisor is replaced by
        one where its branch is not taken, so no branch divides by zero.

        Parameters
        ----------
        a : Value
            The real part of the first operand.
        b : Value
            The imaginary part of the first operand.
        r : Value
            The modulus.

        Returns
        -------
        Value
            The principal angle in radians.
        """
        one = self.literal(1.0)
        zero = self.literal(0.0)
        right = self.share(self.apply("gt_real", a, zero))
        off_axis = self.share(self.apply("ne_real", b, zero))
        half_right = self.div(b, self.select(right, self.add(r, a), one))
        half_left = self.div(self.sub(r, a), self.select(off_axis, b, one))
        two = self.literal(2.0)
        on_axis = self.select(
            self.apply("lt_real", a, zero), self.literal(math.pi), zero
        )
        return self.select(
            right,
            self.mul(two, self.apply("atan", half_right)),
            self.select(
                off_axis, self.mul(two, self.apply("atan", half_left)), on_axis
            ),
        )


type _Parts = tuple[Value, ...]
type _Result = Value | tuple[Value, Value]
type _Formula = Callable[[_Builder, _Parts], _Result]


def _exp(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``exp(a + i b) = e^a (cos b + i sin b)``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the exponential.
    """
    scale = builder.share(builder.apply("exp", a))
    return (
        builder.mul(scale, builder.apply("cos", b)),
        builder.mul(scale, builder.apply("sin", b)),
    )


def _log(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``log(a + i b) = log|z| + i arg z``; ``log 0`` is ``-inf``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the principal logarithm.
    """
    r = builder.modulus(a, b)
    return builder.apply("log", r), builder.argument(a, b, r)


def _sqrt(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """The principal square root, without cancellation.

    With ``t = sqrt((|z| + |a|) / 2)``, the root is ``t + i b / (2t)``
    for ``a >= 0`` and ``|b| / (2t) + i sign(b) t`` for ``a < 0``, the
    sign of a zero ``b`` taken as positive; zero at zero.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the principal square root.
    """
    zero = builder.literal(0.0)
    r = builder.modulus(a, b)
    left = builder.share(builder.apply("lt_real", a, zero))
    below = builder.share(builder.apply("lt_real", b, zero))
    # The selected component formula determines the derivative at zero.
    magnitude_a = builder.select(left, builder.neg(a), a)
    magnitude_b = builder.select(below, builder.neg(b), b)
    t = builder.share(
        builder.apply(
            "sqrt",
            builder.mul(builder.literal(0.5), builder.add(r, magnitude_a)),
        )
    )
    twice = builder.share(
        builder.mul(
            builder.literal(2.0),
            builder.select(builder.apply("eq_real", t, zero), builder.literal(1.0), t),
        )
    )
    signed = builder.select(below, builder.neg(t), t)
    return (
        builder.select(left, builder.div(magnitude_b, twice), t),
        builder.select(left, signed, builder.div(b, twice)),
    )


def _quotient(
    builder: _Builder, a: Value, b: Value, c: Value, d: Value
) -> tuple[Value, Value]:
    """``(a + i b) / (c + i d)``, refused for a zero divisor.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.
    c : Value
        The real part of the second operand.
    d : Value
        The imaginary part of the second operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the quotient.
    """
    denominator = builder.share(builder.add(builder.square(c), builder.square(d)))
    return (
        builder.div(builder.add(builder.mul(a, c), builder.mul(b, d)), denominator),
        builder.div(builder.sub(builder.mul(b, c), builder.mul(a, d)), denominator),
    )


def _power(
    builder: _Builder, a: Value, b: Value, c: Value, d: Value
) -> tuple[Value, Value]:
    """``(a + i b) ** (c + i d)`` on the principal branch.

    ``exp(w log z)`` for a nonzero base. A zero base gives zero for an
    exponent of positive real part, one for a zero exponent, and is
    refused otherwise, as a quotient by zero.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.
    c : Value
        The real part of the second operand.
    d : Value
        The imaginary part of the second operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the power.
    """
    zero = builder.literal(0.0)
    one = builder.literal(1.0)
    base_zero = builder.share(
        builder.apply(
            "and", builder.apply("eq_real", a, zero), builder.apply("eq_real", b, zero)
        )
    )
    exponent_zero = builder.share(
        builder.apply(
            "and", builder.apply("eq_real", c, zero), builder.apply("eq_real", d, zero)
        )
    )
    positive = builder.share(builder.apply("gt_real", c, zero))
    # log|z| and arg z with a base of one where the base is zero, so the
    # untaken branch is finite.
    safe_a = builder.share(builder.select(base_zero, one, a))
    r = builder.modulus(safe_a, b)
    log_r = builder.share(builder.apply("log", r))
    theta = builder.share(builder.argument(safe_a, b, r))
    real = builder.share(builder.sub(builder.mul(c, log_r), builder.mul(d, theta)))
    imaginary = builder.share(builder.add(builder.mul(c, theta), builder.mul(d, log_r)))
    power = _exp(builder, real, imaginary)
    refused = builder.apply(
        "and",
        base_zero,
        builder.apply("not", builder.apply("or", positive, exponent_zero)),
    )
    at_zero = builder.div(
        builder.select(exponent_zero, one, zero), builder.guard(refused)
    )
    return (
        builder.select(base_zero, at_zero, power[0]),
        builder.select(base_zero, zero, power[1]),
    )


def _product(
    builder: _Builder, a: Value, b: Value, c: Value, d: Value
) -> tuple[Value, Value]:
    """``(a + i b)(c + i d) = (ac - bd) + i (ad + bc)``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.
    c : Value
        The real part of the second operand.
    d : Value
        The imaginary part of the second operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the product.
    """
    return (
        builder.sub(builder.mul(a, c), builder.mul(b, d)),
        builder.add(builder.mul(a, d), builder.mul(b, c)),
    )


def _sin(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``sin(a + i b) = sin a cosh b + i cos a sinh b``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the sine.
    """
    return (
        builder.mul(builder.apply("sin", a), builder.apply("cosh", b)),
        builder.mul(builder.apply("cos", a), builder.apply("sinh", b)),
    )


def _cos(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``cos(a + i b) = cos a cosh b - i sin a sinh b``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the cosine.
    """
    return (
        builder.mul(builder.apply("cos", a), builder.apply("cosh", b)),
        builder.neg(builder.mul(builder.apply("sin", a), builder.apply("sinh", b))),
    )


def _sinh(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``sinh(a + i b) = sinh a cos b + i cosh a sin b``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the hyperbolic sine.
    """
    return (
        builder.mul(builder.apply("sinh", a), builder.apply("cos", b)),
        builder.mul(builder.apply("cosh", a), builder.apply("sin", b)),
    )


def _cosh(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``cosh(a + i b) = cosh a cos b + i sinh a sin b``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the hyperbolic cosine.
    """
    return (
        builder.mul(builder.apply("cosh", a), builder.apply("cos", b)),
        builder.mul(builder.apply("sinh", a), builder.apply("sin", b)),
    )


def _tan(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``tan(a + i b) = (sin 2a + i sinh 2b) / (cos 2a + cosh 2b)``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the tangent.
    """
    two = builder.literal(2.0)
    a2 = builder.share(builder.mul(two, a))
    b2 = builder.share(builder.mul(two, b))
    denominator = builder.share(
        builder.add(builder.apply("cos", a2), builder.apply("cosh", b2))
    )
    return (
        builder.div(builder.apply("sin", a2), denominator),
        builder.div(builder.apply("sinh", b2), denominator),
    )


def _tanh(builder: _Builder, a: Value, b: Value) -> tuple[Value, Value]:
    """``tanh(a + i b) = (sinh 2a + i sin 2b) / (cosh 2a + cos 2b)``.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    a : Value
        The real part of the first operand.
    b : Value
        The imaginary part of the first operand.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the hyperbolic tangent.
    """
    two = builder.literal(2.0)
    a2 = builder.share(builder.mul(two, a))
    b2 = builder.share(builder.mul(two, b))
    denominator = builder.share(
        builder.add(builder.apply("cosh", a2), builder.apply("cos", b2))
    )
    return (
        builder.div(builder.apply("sinh", a2), denominator),
        builder.div(builder.apply("sin", b2), denominator),
    )


def _polar(builder: _Builder, r: Value, angle: Value) -> tuple[Value, Value]:
    """``r (cos angle + i sin angle)``, refused for a negative modulus.

    Parameters
    ----------
    builder : _Builder
        The builder of real QIEC terms.
    r : Value
        The modulus.
    angle : Value
        The angle in radians.

    Returns
    -------
    tuple[Value, Value]
        The real and imaginary terms of the Cartesian representation.
    """
    modulus = builder.share(
        builder.div(r, builder.guard(builder.apply("lt_real", r, builder.literal(0.0))))
    )
    return (
        builder.mul(modulus, builder.apply("cos", angle)),
        builder.mul(modulus, builder.apply("sin", angle)),
    )


#: The real formula of each complex primitive over its arguments' parts:
#: a complex argument contributes its real and imaginary parts, a real
#: or Boolean one itself.
_FORMULAS: dict[str, _Formula] = {
    "real_to_complex": lambda f, p: (p[0], f.literal(0.0)),
    "complex": lambda f, p: (p[0], p[1]),
    "polar": lambda f, p: _polar(f, p[0], p[1]),
    "cis": lambda f, p: (f.apply("cos", p[0]), f.apply("sin", p[0])),
    "re": lambda f, p: p[0],
    "im": lambda f, p: p[1],
    "conj": lambda f, p: (p[0], f.neg(p[1])),
    "abs_complex": lambda f, p: f.modulus(p[0], p[1]),
    "arg": lambda f, p: f.argument(p[0], p[1], f.modulus(p[0], p[1])),
    "add_complex": lambda f, p: (f.add(p[0], p[2]), f.add(p[1], p[3])),
    "sub_complex": lambda f, p: (f.sub(p[0], p[2]), f.sub(p[1], p[3])),
    "mul_complex": lambda f, p: _product(f, *p),
    "div_complex": lambda f, p: _quotient(f, *p),
    "neg_complex": lambda f, p: (f.neg(p[0]), f.neg(p[1])),
    "eq_complex": lambda f, p: f.apply(
        "and", f.apply("eq_real", p[0], p[2]), f.apply("eq_real", p[1], p[3])
    ),
    "ne_complex": lambda f, p: f.apply(
        "or", f.apply("ne_real", p[0], p[2]), f.apply("ne_real", p[1], p[3])
    ),
    "pow_complex": lambda f, p: _power(f, *p),
    "exp_complex": lambda f, p: _exp(f, p[0], p[1]),
    "log_complex": lambda f, p: _log(f, p[0], p[1]),
    "sqrt_complex": lambda f, p: _sqrt(f, p[0], p[1]),
    "square_complex": lambda f, p: (
        f.sub(f.square(p[0]), f.square(p[1])),
        f.mul(f.literal(2.0), f.mul(p[0], p[1])),
    ),
    "reciprocal_complex": lambda f, p: _quotient(
        f, f.literal(1.0), f.literal(0.0), p[0], p[1]
    ),
    "sin_complex": lambda f, p: _sin(f, p[0], p[1]),
    "cos_complex": lambda f, p: _cos(f, p[0], p[1]),
    "tan_complex": lambda f, p: _tan(f, p[0], p[1]),
    "sinh_complex": lambda f, p: _sinh(f, p[0], p[1]),
    "cosh_complex": lambda f, p: _cosh(f, p[0], p[1]),
    "tanh_complex": lambda f, p: _tanh(f, p[0], p[1]),
    "select_complex": lambda f, p: (
        f.select(p[0], p[1], p[3]),
        f.select(p[0], p[2], p[4]),
    ),
}

__all__ = ["PAIR", "ComplexPairError", "mentions_complex", "real_pairs"]
