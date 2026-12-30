"""Checking and running applications of registered tensor kernels.

The one place that reads a
[`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec] on
behalf of every layer: lowering normalizes a call's options and asks for
its result type, the checker asks for the same type again, the reference
machine and the compiled runtime run the implementation through
[`run_kernel`][quivers.qiec.kernel_application.run_kernel], and the
transpilers read the spelling.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from quivers._traced import opaque_call
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.kernel_functions import (
    CapturingFunction,
    KernelFunction,
    StructureValue,
)
from quivers.qiec.tensor_kernels import (
    HostOption,
    KernelCall,
    KernelOperand,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    TensorKernelSpec,
)
from quivers.qiec.terms import KernelOption, KernelOptionValue
from quivers.qiec.types import (
    IndexLiteral,
    IndexTerm,
    RecordType,
    ShapeIndex,
    TypeExpr,
    index_sort,
    render_static,
)
from quivers.qiec.phrases import mention_static, phrase


def _is_nat(term: IndexTerm) -> bool:
    """Whether an index term is of sort ``Nat``.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Returns
    -------
    bool
        True for a term of sort ``Nat``; a shape is not one.
    """
    return not isinstance(term, ShapeIndex) and index_sort(term) == NAT


def kernel_spec(name: str) -> TensorKernelSpec:
    """The registered kernel of a name.

    Parameters
    ----------
    name : str
        The kernel's name.

    Returns
    -------
    TensorKernelSpec
        Its declaration.

    Raises
    ------
    KernelTypeError
        If no kernel has the name.
    """
    spec = TENSOR_KERNELS.get(name)
    if spec is None:
        raise KernelTypeError("kernel:unknown", f"no tensor kernel is named {name!r}")
    return spec


def _option_value(
    spec: TensorKernelSpec, name: str, value: KernelOptionValue
) -> KernelOptionValue:
    """Check one option's value against its declaration.

    Parameters
    ----------
    spec : TensorKernelSpec
        The kernel.
    name : str
        The option's name.
    value : KernelOptionValue
        The value given.

    Returns
    -------
    KernelOptionValue
        The value, an integer literal of an ``index`` option read as an
        index literal.

    Raises
    ------
    KernelTypeError
        If the kernel has no such option, or the value has the wrong sort
        or is not among the declared choices. An ``index`` option is an
        extent, so its value is an index term of sort ``Nat``.
    """
    declared = spec.option(name)
    if declared is None:
        known = ", ".join(option.name for option in spec.options) or "none"
        raise KernelTypeError(
            f"kernel:{spec.name}:option",
            f"{spec.name} has no option {name!r} (its options: {known})",
        )
    kind = declared.kind
    ok = (
        (kind == "bool" and isinstance(value, bool))
        or (kind == "int" and isinstance(value, int) and not isinstance(value, bool))
        or (
            kind == "float"
            and isinstance(value, int | float)
            and not isinstance(value, bool)
        )
        or (kind == "str" and isinstance(value, str))
        or (kind == "index" and not isinstance(value, bool | float | str))
    )
    if not ok:
        raise KernelTypeError(
            f"kernel:{spec.name}:option",
            f"{spec.name}'s option {name!r} takes a {kind} value, not {value!r}",
        )
    if (
        kind == "index"
        and not isinstance(value, bool | int | float | str)
        and not _is_nat(value)
    ):
        raise KernelTypeError(
            f"kernel:{spec.name}:option",
            phrase(
                f"{spec.name}'s option {name!r} is an extent, a term of sort Nat, and ",
                mention_static(value),
                " is not a natural number",
            ),
        )
    if kind == "str" and declared.choices and value not in declared.choices:
        raise KernelTypeError(
            f"kernel:{spec.name}:option",
            f"{spec.name}'s option {name!r} is one of "
            f"{', '.join(repr(choice) for choice in declared.choices)}, not {value!r}",
        )
    if kind == "float" and isinstance(value, int):
        return float(value)
    if kind == "index" and isinstance(value, int):
        if value < 0:
            raise KernelTypeError(
                f"kernel:{spec.name}:option",
                f"{spec.name}'s option {name!r} is an extent, not {value}",
            )
        return IndexLiteral(value=value, sort=NAT)
    return value


def normalize_options(
    spec: TensorKernelSpec, given: Mapping[str, KernelOptionValue]
) -> tuple[KernelOption, ...]:
    """A call's options, checked, sorted by name, with defaults filled in.

    Parameters
    ----------
    spec : TensorKernelSpec
        The kernel.
    given : Mapping[str, KernelOptionValue]
        The options the call wrote.

    Returns
    -------
    tuple[KernelOption, ...]
        Every declared option.

    Raises
    ------
    KernelTypeError
        If an option is unknown, ill-sorted, or required and missing.
    """
    values: dict[str, KernelOptionValue] = {}
    for name, value in given.items():
        values[name] = _option_value(spec, name, value)
    for option in spec.options:
        if option.name in values:
            continue
        if option.default is None:
            raise KernelTypeError(
                f"kernel:{spec.name}:option",
                f"{spec.name} requires the option {option.name!r}; it has no default",
            )
        values[option.name] = _option_value(spec, option.name, option.default)
    return tuple(KernelOption(name=name, value=values[name]) for name in sorted(values))


def _arity_error(
    spec: TensorKernelSpec, arities: frozenset[int], actual: int
) -> KernelTypeError:
    """The diagnostic for an operand count outside the kernel's arities.

    Parameters
    ----------
    spec : TensorKernelSpec
        The kernel's declaration.
    arities : frozenset[int]
        The operand counts the declaration admits.
    actual : int
        The operand count at the call.

    Returns
    -------
    KernelTypeError
        The arity diagnostic naming the kernel and its operand slots.
    """
    counts = " or ".join(str(count) for count in sorted(arities))
    names = ", ".join(operand.name for operand in spec.operands)
    return KernelTypeError(
        f"kernel:{spec.name}:arity",
        f"{spec.name} takes {counts} operands ({names}), not {actual}",
    )


def check_kernel_arity(spec: TensorKernelSpec, count: int) -> None:
    """Check how many operands a call gives before reading their slots.

    Parameters
    ----------
    spec : TensorKernelSpec
        The kernel's declaration.
    count : int
        The number of operands given.

    Raises
    ------
    KernelTypeError
        If the operand count is outside the declared arities.
    """
    arities = spec.arities
    if count not in arities:
        raise _arity_error(spec, arities, count)


def kernel_result_type(
    name: str,
    operands: tuple[TypeExpr, ...],
    options: tuple[KernelOption, ...],
) -> TypeExpr:
    """The type a kernel's rule assigns to an application.

    Parameters
    ----------
    name : str
        The kernel's name.
    operands : tuple[TypeExpr, ...]
        The given operands' types, in order.
    options : tuple[KernelOption, ...]
        The normalized options.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If the kernel is unknown, the operand count is not admitted, the
        options are not the normalized declared ones, or the rule refuses.
    """
    spec = kernel_spec(name)
    check_kernel_arity(spec, len(operands))
    normalized = normalize_options(
        spec, {option.name: option.value for option in options}
    )
    if normalized != options:
        raise KernelTypeError(
            f"kernel:{name}:option",
            f"{name}'s options are not its declared options in name order",
        )
    padded = (*operands, *((None,) * (len(spec.operands) - len(operands))))
    typing = KernelTyping(
        operands=padded,
        options={option.name: option.value for option in options},
    )
    result = spec.rule(typing)
    if spec.canonical is not None and dict(spec.canonical(typing)) != dict(
        typing.options
    ):
        raise KernelTypeError(
            f"kernel:{name}:option",
            f"{name}'s options are not in their canonical spelling",
        )
    if spec.outputs:
        if not isinstance(result, RecordType) or tuple(sorted(spec.outputs)) != tuple(
            field.label for field in result.row.fields
        ):
            raise KernelTypeError(
                f"kernel:{name}:outputs",
                phrase(
                    f"{name}'s rule assigns ",
                    mention_static(result),
                    ", which is not the "
                    f"record of its outputs {', '.join(spec.outputs)}",
                ),
            )
    return result


def checked_options(
    name: str,
    operands: tuple[TypeExpr, ...],
    given: Mapping[str, KernelOptionValue],
) -> tuple[KernelOption, ...]:
    """A call's options as the core stores them.

    The options are checked and completed with their defaults, the rule is
    asked to accept the call, and the kernel's canonical spelling, if it
    declares one, is applied.

    Parameters
    ----------
    name : str
        The kernel's name.
    operands : tuple[TypeExpr, ...]
        The given operands' types, in order.
    given : Mapping[str, KernelOptionValue]
        The options the call wrote.

    Returns
    -------
    tuple[KernelOption, ...]
        Every declared option, sorted by name, canonically spelled.

    Raises
    ------
    KernelTypeError
        If an option is unknown, ill-sorted, or missing, or the rule
        refuses the call.
    """
    spec = kernel_spec(name)
    options = normalize_options(spec, given)
    if spec.canonical is None:
        return options
    padded = (*operands, *((None,) * (len(spec.operands) - len(operands))))
    typing = KernelTyping(
        operands=padded,
        options={option.name: option.value for option in options},
    )
    spec.rule(typing)
    return normalize_options(spec, spec.canonical(typing))


def host_options(
    options: tuple[KernelOption, ...], extent: Callable[[IndexTerm], int]
) -> dict[str, HostOption]:
    """Options as an implementation reads them.

    Parameters
    ----------
    options : tuple[KernelOption, ...]
        The normalized options.
    extent : Callable[[IndexTerm], int]
        Evaluates an index term to its value at the run.

    Returns
    -------
    dict[str, HostOption]
        Each option by name, index terms evaluated.
    """
    return {
        option.name: (
            option.value
            if isinstance(option.value, bool | int | float | str)
            else extent(option.value)
        )
        for option in options
    }


def run_kernel(
    name: str,
    operands: tuple[KernelOperand, ...],
    options: Mapping[str, HostOption],
) -> KernelResult:
    """Run a kernel's implementation, its record outputs in label order.

    Parameters
    ----------
    name : str
        The kernel's name.
    operands : tuple[KernelOperand, ...]
        The given operands: tensors, and for function and structure
        operands the values the kernel's declaration names.
    options : Mapping[str, HostOption]
        Every option by name.

    Returns
    -------
    KernelResult
        One tensor, or for a record result its fields in the record's
        (sorted) label order, or for a product result its components, or
        for a result of a structure operand's type the value as the
        runtime holds it.

    Raises
    ------
    KernelAbort
        As the implementation raises on an input it has no value for.
    ValueError
        If the implementation returns a different number of outputs than
        the kernel declares.
    """
    spec = kernel_spec(name)
    padded = (*operands, *((None,) * (len(spec.operands) - len(operands))))
    output: KernelOutput = spec.implementation(
        KernelCall(operands=padded, options=dict(options))
    )
    # A conjugate or negative view (the adjoint of a complex matrix) is
    # materialized here, so every kernel result is a plain tensor.
    if isinstance(output, tuple):
        output = tuple(_plain(part) for part in output)
    else:
        output = _plain(output)
    if not spec.outputs:
        return output
    if not isinstance(output, tuple) or len(output) != len(spec.outputs):
        raise ValueError(
            f"the implementation of {name} returns a value other than its "
            f"{len(spec.outputs)} declared outputs"
        )
    by_label = dict(zip(spec.outputs, output, strict=True))
    return tuple(by_label[label] for label in sorted(spec.outputs))


def _plain(value: StructureValue) -> StructureValue:
    """An output without a pending conjugation or negation.

    Parameters
    ----------
    value : StructureValue
        A kernel's output, or one part of it: a tensor, or a record or
        product value of a structure operand's type.

    Returns
    -------
    StructureValue
        The same values with the conjugate and negative bits of every
        tensor resolved.
    """
    if isinstance(value, torch.Tensor):
        if value.is_conj() or value.is_neg():
            return value.resolve_conj().resolve_neg()
        return value
    if isinstance(value, tuple):
        return tuple(_plain(part) for part in value)
    return value


type KernelResult = tuple[torch.Tensor, ...] | torch.Tensor | StructureValue
"""A kernel's value as the runtime holds it: one tensor, or the fields of a
record result in label order, or the components of a product result, or a
value of a structure operand's type."""

type HostOperand = torch.Tensor | float | int | bool | KernelFunction | StructureValue
"""An operand as the compiled runtime holds it: a tensor or a host number,
or a function or first-order value for a function or structure operand."""


def bound_kernel(
    name: str, given: Mapping[str, HostOption]
) -> Callable[..., KernelResult]:
    """A kernel applied at fixed options, as the compiled runtime calls it.

    Everything about a call that does not depend on its operands is
    settled here, once: the options are checked, completed with their
    defaults and read as host values, the implementation's call record is
    built and validated, and the order of the record outputs is fixed. The
    returned function checks the operand count, fills the call record, runs
    the implementation, and resolves conjugate and negative views. A traced
    graph records a kernel declared ``host`` as one opaque call.

    Parameters
    ----------
    name : str
        The kernel's name.
    given : Mapping[str, HostOption]
        The options the call writes, by name.

    Returns
    -------
    Callable[..., KernelResult]
        A function of the operands, positionally in declared order, as
        `run_kernel` returns. It raises ``KernelTypeError`` when the
        operand count is outside the declared arities.

    Raises
    ------
    KernelTypeError
        If the kernel is unknown or an option is unknown, ill-sorted, or
        required and missing.
    """
    spec = kernel_spec(name)
    options = host_options(normalize_options(spec, given), _literal_extent)
    arities = spec.arities
    width = len(spec.operands)
    template = KernelCall(operands=(None,) * width, options=options)
    implementation = spec.implementation
    host = spec.host
    declared = spec.outputs
    order = tuple(declared.index(label) for label in sorted(declared))

    def apply(*padded: KernelOperand | None) -> KernelOutput:
        """Run the implementation with the bound options.

        Parameters
        ----------
        *padded : KernelOperand | None
            The operands in declared order, with ``None`` in omitted slots.

        Returns
        -------
        KernelOutput
            The implementation's result in its output order.
        """
        return implementation(template.rebound(operands=padded))

    kinds = tuple(operand.kind for operand in spec.operands)

    def call(*operands: HostOperand) -> KernelResult:
        """Apply the bound kernel to host operands.

        Parameters
        ----------
        *operands : HostOperand
            The operands in declared order, excluding omitted optional slots.

        Returns
        -------
        KernelResult
            The kernel's result, with record fields in label order.

        Raises
        ------
        KernelTypeError
            If the declaration does not admit the operand count.
        ValueError
            If the implementation returns a different number of outputs than
            the kernel declares.
        """
        count = len(operands)
        if count not in arities:
            raise _arity_error(spec, arities, count)
        padded = tuple(
            _as_operand(operand)
            if kind == "tensor"
            else _as_function(operand, operands)
            if kind == "function"
            else operand
            for operand, kind in zip(operands, kinds[:count], strict=True)
        )
        if count < width:
            padded = (*padded, *((None,) * (width - count)))
        # A kernel reading its operands on the host is one call of a traced
        # graph, replayed as a whole on the replayed operands.
        output = opaque_call(apply, *padded) if host else apply(*padded)
        if not isinstance(output, tuple):
            if declared:
                raise ValueError(
                    f"the implementation of {name} returns one tensor, not its "
                    f"{len(declared)} declared outputs"
                )
            return _plain(output)
        if declared and len(output) != len(declared):
            raise ValueError(
                f"the implementation of {name} returns a value other than its "
                f"{len(declared)} declared outputs"
            )
        plain = tuple(_plain(part) for part in output)
        if not declared:
            return plain
        return tuple(plain[position] for position in order)

    call.__name__ = name
    call.__doc__ = spec.summary
    return call


def eager_kernel(name: str) -> Callable[..., KernelResult]:
    """The compiled runtime's callable for a kernel.

    The runtime holds a record as the tuple of its fields in label order,
    which is what [`run_kernel`][quivers.qiec.kernel_application.run_kernel]
    returns. Each distinct set of options is bound once, by
    [`bound_kernel`][quivers.qiec.kernel_application.bound_kernel], and the
    binding is kept for later calls with the same options.

    Parameters
    ----------
    name : str
        The kernel's name.

    Returns
    -------
    Callable[..., KernelResult]
        A function of the operands, positionally or by name, and the
        options, by keyword.
    """
    spec = kernel_spec(name)
    operand_names = tuple(operand.name for operand in spec.operands)
    bindings: dict[tuple[tuple[str, HostOption], ...], Callable[..., KernelResult]] = {}

    def call(*operands: HostOperand, **given: HostOperand | str) -> KernelResult:
        """Apply a kernel with the options written at the call.

        Parameters
        ----------
        *operands : HostOperand
            The operands passed by position.
        **given : HostOperand | str
            The remaining operands in declared order and options by name.

        Returns
        -------
        KernelResult
            The bound kernel's result.

        Raises
        ------
        TypeError
            If a named operand is a string or an option is a tensor.
        KernelTypeError
            If the kernel refuses the option set or operand count.
        """
        positional: list[HostOperand] = list(operands)
        if given:
            for operand_name in operand_names[len(operands) :]:
                if operand_name not in given:
                    break
                operand = given.pop(operand_name)
                if isinstance(operand, str):
                    raise TypeError(
                        f"{name}'s operand {operand_name!r} is a tensor, not a string"
                    )
                positional.append(operand)
        options: dict[str, HostOption] = {}
        for key, value in given.items():
            if not isinstance(value, bool | int | float | str):
                raise TypeError(
                    f"{name}'s option {key!r} is a static host value, not a "
                    f"{type(value).__name__}"
                )
            options[key] = value
        key = tuple(sorted(options.items()))
        bound = bindings.get(key)
        if bound is None:
            bound = bound_kernel(name, options)
            bindings[key] = bound
        return bound(*positional)

    call.__name__ = name
    call.__doc__ = spec.summary
    return call


def _as_function(
    operand: HostOperand, operands: tuple[HostOperand, ...]
) -> KernelOperand:
    """A function operand as a kernel calls it.

    Parameters
    ----------
    operand : HostOperand
        The operand as the runtime holds it, at a function operand: a
        function naming the tensors it captures, or a kernel function.
    operands : tuple[HostOperand, ...]
        The operands of the call.

    Returns
    -------
    KernelOperand
        The kernel function.

    Raises
    ------
    TypeError
        If the operand is a function that does not name what it captures.
    """
    if isinstance(operand, CapturingFunction):
        return operand.kernel_function(operands)
    if isinstance(operand, torch.Tensor | tuple) or not hasattr(operand, "parameters"):
        raise TypeError(
            f"a function operand is a function naming the tensors it captures, "
            f"not a {type(operand).__name__}"
        )
    return operand


def _as_operand(operand: HostOperand) -> torch.Tensor:
    """An operand as a tensor, a host number kept at double precision.

    A host number (a literal in the source) is converted at double
    precision, so that a kernel casting it to its matrices' dtype does not
    first round it to single precision.

    Parameters
    ----------
    operand : HostOperand
        The operand as the runtime holds it, at a tensor operand.

    Returns
    -------
    torch.Tensor
        The operand as a tensor.

    Raises
    ------
    TypeError
        If the operand is neither a tensor nor a number.
    """
    if isinstance(operand, torch.Tensor):
        return operand
    if isinstance(operand, float):
        return torch.tensor(operand, dtype=torch.float64)
    if isinstance(operand, bool | int):
        return torch.as_tensor(operand)
    raise TypeError(
        f"a tensor operand takes a tensor or a number, not a {type(operand).__name__}"
    )


def _literal_extent(term: IndexTerm) -> int:
    """The value of a closed index term in the compiled runtime.

    Parameters
    ----------
    term : IndexTerm
        An index literal.

    Returns
    -------
    int
        Its value.

    Raises
    ------
    ValueError
        If the term is not a literal.
    """
    if isinstance(term, IndexLiteral) and isinstance(term.value, int):
        return term.value
    raise ValueError(f"the extent {render_static(term)} is not specialized")


__all__ = [
    "HostOperand",
    "KernelResult",
    "bound_kernel",
    "check_kernel_arity",
    "checked_options",
    "eager_kernel",
    "host_options",
    "kernel_result_type",
    "kernel_spec",
    "normalize_options",
    "run_kernel",
]
