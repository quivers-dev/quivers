"""Compile a closed tensor computation once, before any tensor data is available.

Inline calls at their checked specialization, eliminate tabulation axes, then
verify the numerical plan and emit Torch FX. Only whole-axis identities can
cancel a gather. An unsupported term fails compilation, including a dead
binding whose evaluation could fail. No sampling, replay of tensor data or
host scalar extraction is involved.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Mapping
from functools import lru_cache

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from quivers.qiec._tensor_contraction import _operands
from quivers.qiec._tensor_lower import lower_region
from quivers.qiec._tensor_plan import Shape, TensorCompileError
from quivers.qiec._tensor_torch import emit as _emit
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.elimination import free_locals
from quivers.qiec.evaluator import RuntimeRecord, _instantiate_computation
from quivers.qiec.execution import (
    ExecutionFailure,
    parse_static_arguments,
    untensored_argument,
)
from quivers.qiec.module import QiecModule, declaration_registry, validate_module
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.terms import (
    Comprehension,
    Computation,
    Local,
    Return,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    RecordType,
    TypeExpr,
)


def compile_tensor(
    module: QiecModule, name: str, static_arguments: tuple[str, ...] = ()
) -> Callable[..., torch.Tensor | RuntimeRecord]:
    """Prepare a specialized tensor entry with native autograd.

    Parameters
    ----------
    module
        Checked source module.
    name
        Computation to specialize.
    static_arguments
        Static telescope assignments.

    Returns
    -------
    Callable
        A positional tensor function.

    Raises
    ------
    TensorCompileError
        The entry is outside the supported tensor fragment.
    ExecutionFailure
        With code ``qiec-run-argument``, at the computation's origin, if a
        parameter holds an element of a sum, which has no tensor form.
    """
    validate_module(module)
    function = next((c for c in module.computations if c.name == name), None)
    if function is None:
        raise TensorCompileError(f"unknown computation {name!r}")
    if function.type.effects.entries or function.type.effects.tail is not None:
        raise TensorCompileError("expected a closed pure computation")
    static = parse_static_arguments(module, name, static_arguments)
    ps, body = _instantiate_computation(function, static)
    registry = declaration_registry(module)
    for parameter in ps:
        refusal = untensored_argument(
            function, parameter.name, parameter.type, registry
        )
        if refusal is not None:
            raise ExecutionFailure(refusal)
    if isinstance(function.type.result, RecordType):
        from quivers.qiec._tensor_records import prepare_record

        return prepare_record(module, ps, body)
    return _prepare(module, ps, body, reference=False)


def _prepare(
    module: QiecModule, ps: tuple[Local, ...], body: Computation, *, reference: bool
) -> Callable[..., torch.Tensor]:
    """Compile an open region with explicit lexical inputs.

    Parameters
    ----------
    module
        Validated definitions available to calls.
    ps
        Free tensor variables in argument order.
    body
        Specialized computation.
    reference
        Preserve source arithmetic for the reference machine.

    Returns
    -------
    Callable
        A checked positional tensor function.

    Raises
    ------
    TensorCompileError
        The region cannot be lowered to dense tensor operations.
    """
    plan = lower_region(module, ps, body)
    real_input = next(
        (
            i
            for i, p in enumerate(ps)
            if (split := tensor_shape(p.type)) and split[0] == REAL
        ),
        None,
    )
    if real_input is None:
        raise TensorCompileError("expected at least one real tensor")
    kernel = _emit(plan, reference=reference, real_input=real_input)
    shapes = tuple(n.shape for n in plan.nodes[: plan.input_count])
    return _guarded(tuple(p.type for p in ps), shapes, kernel)


def _guarded(
    types: tuple[TypeExpr, ...],
    shapes: tuple[Shape, ...],
    kernel: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Validate dense inputs before dispatching a prepared tensor graph.

    Parameters
    ----------
    types, shapes
        Element types and specialized extents in graph order.
    kernel
        A callable accepting the validated tensors.

    Returns
    -------
    Callable
        The same operation with a checked argument boundary.

    Raises
    ------
    TensorCompileError
        A tensor type is unsupported or no floating tensor is present.
    """
    reals = []
    specs = []
    for i, t in enumerate(types):
        split = tensor_shape(t)
        if split is None:
            raise TensorCompileError("expected tensor parameters")
        element, _ = split
        if element == REAL:
            reals.append(i)
            dtype = None
        elif element == INT:
            dtype = torch.int64
        elif element == BOOL:
            dtype = torch.bool
        else:
            raise TensorCompileError("unsupported tensor element type")
        specs.append((shapes[i], dtype))
    if not reals:
        raise TensorCompileError("expected at least one real tensor")
    first = reals[0]
    # A successful native guard checks the full tensor signature, including
    # extents, strides, device, dispatch keys, dtype and gradient mode. A miss
    # still gets the ordinary checks and diagnostics. Never cache tensor data.
    guard_type = getattr(
        getattr(getattr(torch._C, "_dynamo", None), "guards", None),
        "TensorGuards",
        None,
    )
    matches = None

    def checked(*args: torch.Tensor) -> torch.Tensor:
        """Validate the tensor signature before running the graph.

        Parameters
        ----------
        *args
            Tensors in parameter order.

        Returns
        -------
        torch.Tensor
            The computed value.

        Raises
        ------
        TypeError
            Arity or floating kind is invalid.
        ValueError
            Tensor extents or element kinds disagree.
        """
        nonlocal matches
        if len(args) != len(specs):
            raise TypeError("wrong number of tensor arguments")
        check = matches
        if check is not None and check(*args):
            return kernel(*args)
        if not isinstance(args[first], torch.Tensor):
            raise TypeError("expected tensor arguments")
        device = args[first].device
        real = args[first].dtype
        if not real.is_floating_point:
            raise TypeError("expected floating point parameters")
        for arg, (shape, kind) in zip(args, specs):
            if (
                not isinstance(arg, torch.Tensor)
                or arg.layout != torch.strided
                or arg.is_nested
            ):
                raise TypeError("expected dense tensor arguments")
            if arg.device != device:
                raise ValueError("expected all tensors on the same device")
            if arg.shape != shape or arg.dtype != (kind or real):
                raise ValueError(f"expected {kind or real} tensor of shape {shape}")
        if (
            guard_type is not None
            and device.type in ("cpu", "cuda")
            and all(type(arg) is torch.Tensor for arg in args)
            and len(set(map(id, args))) == len(args)
        ):
            try:
                matches = guard_type(
                    *args, dynamic_dims_sizes=None, dynamic_dims_strides=None
                ).check
            except TypeError, RuntimeError:
                # Some PyTorch builds omit or change the optional native guard.
                matches = None
        return kernel(*args)

    return checked


@lru_cache(maxsize=256)
def _region(
    owner: weakref.ReferenceType[QiecModule], body: Computation, fused: bool = False
) -> tuple[tuple[Local, ...], Callable[..., torch.Tensor]] | None:
    """Plan a checked subtree once, including negative decisions.

    Parameters
    ----------
    owner
        Weak reference to the module defining the named computations.
        Caching a region must not keep all declarations and the module's
        validation and evaluation tables alive.
    body
        Specialized subtree, including every extent and effect row.
    fused
        Whether this run permits reassociation in floating point.

    Returns
    -------
    tuple or None
        Ordered free locals and code. No runtime environment is retained.
    """
    module = owner()
    if module is None:
        return None
    # A single contraction already takes the native dense path. Keep
    # its domain and layout checks without preparing another graph.
    if (
        isinstance(body, Return)
        and isinstance(body.value, Comprehension)
        and _operands(body.value) is not None
    ):
        return None
    try:
        parameters = free_locals(body)
        if not parameters:
            return None
        return parameters, _prepare(module, parameters, body, reference=not fused)
    except ValueError, TypeError, KeyError, OverflowError, RecursionError:
        return None


# Retrying a failed graph to produce the machine's diagnostic would call
# a saved-tensor pack hook twice. A successful fusion could also change
# which intermediates it sees. Decline if hook state cannot be observed.
_SAVED_TENSOR_HOOKS = getattr(
    getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None
)


def _eligible(numbers: NumberDomain) -> bool:
    """Check arithmetic and observer state before running native operations.

    Parameters
    ----------
    numbers
        The current run's number domain.

    Returns
    -------
    bool
        Whether region execution preserves the active PyTorch protocols.
    """
    return not (
        numbers.torch_device.type != "cpu"
        or _SAVED_TENSOR_HOOKS is None
        or _SAVED_TENSOR_HOOKS(False) is not None
        or torch.is_autocast_enabled("cpu")
        or (
            numbers.real == "float32"
            and torch.get_float32_matmul_precision() != "highest"
        )
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch.overrides._is_torch_function_mode_enabled()
        or is_in_torch_dispatch_mode()
        or torch.jit.is_tracing()
        or torch.compiler.is_compiling()
    )


def try_region(
    module: QiecModule,
    body: Computation,
    env: Mapping[Local, object],
    numbers: NumberDomain,
) -> torch.Tensor | None:
    """Run a compiled pure region or leave the machine at its original step.

    Parameters
    ----------
    module
        Validated declarations.
    body
        Current computation.
    env
        Current lexical scope, possibly including unrelated handlers.
    numbers
        Number domain of the current run.

    Returns
    -------
    torch.Tensor or None
        Tensor on success. A refusal leaves diagnostics to the evaluator.
    """
    if not _eligible(numbers):
        return None
    plan = _region(weakref.ref(module), body, numbers.fused)
    if plan is None:
        return None
    ps, kernel = plan
    args = tuple(env.get(p) for p in ps)
    for x in args:
        if (
            not isinstance(x, torch.Tensor)
            or type(x) not in (torch.Tensor, torch.nn.Parameter)
            or x.device != numbers.torch_device
            or (x.is_floating_point() and x.dtype != numbers.real_dtype)
        ):
            return None
    try:
        return kernel(*args)
    except ValueError, ArithmeticError, TypeError, RuntimeError, IndexError:
        # Ordinary evaluation locates the first failing term, with the
        # correct call stack. No effect or trace has yet been executed.
        return None
