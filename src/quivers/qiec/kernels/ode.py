"""Integrators of differential equations as tensor kernels.

``odeint(f, x0, ts)`` solves ``x' = f(t, x)`` from ``x(ts[0]) = x0`` and
returns the state at every requested time; ``sdeint(a, b, x0, ts, z)``
integrates ``dx = a(t, x) dt + b(t, x) dW`` driven by the standard normal
innovations ``z``. The vector field, drift and diffusion are function
operands, ``Real * S -> S`` for a state type ``S`` that is a tensor of
reals or a record or product of them; the result is ``S[Fin m]`` for
``m`` requested times. The integrators are those of
[`quivers.ode`][quivers.ode], where the methods, their step control,
dense output, adjoint gradients and stochastic schemes are documented.

The state is usually packed into one axis of numbers for the integrator
and unpacked for each field call. Records follow label order, products
follow component order, and tensors follow row-major order. Direct fixed
RK4 can keep the shape of a tensor state throughout the integration.
The runtime compiles a field to a replay of its torch calls after the
first call. The whole integration is
one opaque call of a traced graph, whose replay integrates again on the
replayed operands and the field's parameters, the tensors its closure
holds.

No transpile target declares a spelling, so every target refuses these
kernels by name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from quivers._traced import opaque_call
from quivers.ode._native import native_modes, ordinary_binary64
from quivers.ode._pointwise_euler import EulerFields, pointwise_euler
from quivers.ode._scalar_rk4 import scalar_rk4
from quivers.ode.adjoint import odeint as integrate_ode
from quivers.ode.delays import DelayedField
from quivers.ode.sde import SCHEMES, StochasticMethod, sdeint as integrate_sde
from quivers.ode.solvers import (
    Field,
    Method,
    StepControl,
    _integrate_rk4,
    check_times,
    tableau_named,
)
from quivers.ode.tableaus import EXPLICIT_TABLEAUS, ROSENBROCK_TABLEAUS
from quivers.qiec.axes import product_components
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.kernel_functions import (
    FlatField,
    KernelFunction,
    PythonFunction,
    StructureValue,
    flatten,
    output_layout,
)
from quivers.qiec.kernels._affine_ode import affine_rk4
from quivers.qiec.recurrences import scan_pays
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.tensor_kernels import (
    KernelCall,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    TensorKernelSpec,
    literal_extent,
    product,
    split_tensor,
    tensor,
)
from quivers.qiec.types import (
    REAL,
    FunctionType,
    IndexTerm,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeVariable,
)
from quivers.qiec.phrases import mention_static, phrase

_FAMILY = "ode"

_METHODS = tuple(sorted({*EXPLICIT_TABLEAUS, *ROSENBROCK_TABLEAUS}))
_SCHEMES = tuple(sorted(SCHEMES))


def _require_state(kernel: str, type_: TypeExpr | None) -> TypeExpr:
    """Require a type to be a state: real tensors, records and products of them.

    Parameters
    ----------
    kernel : str
        The kernel, for the diagnostic.
    type_ : TypeExpr | None
        The initial state's type.

    Returns
    -------
    TypeExpr
        The type.

    Raises
    ------
    KernelTypeError
        If the type has a part that is not a real number.
    """
    if type_ is None:
        raise KernelTypeError(
            f"kernel:{kernel}:state", f"{kernel} needs an initial state"
        )
    if type_ == REAL or isinstance(type_, TypeVariable):
        # A generic state is checked again at each instance.
        return type_
    split = _tensor_parts(type_)
    if split is not None and split[0] == REAL:
        return type_
    if isinstance(type_, RecordType):
        for field in type_.row.fields:
            _require_state(kernel, field.type)
        return type_
    components = product_components(type_)
    if components is not None:
        for component in components:
            _require_state(kernel, component)
        return type_
    raise KernelTypeError(
        f"kernel:{kernel}:state",
        phrase(
            f"{kernel} integrates a state of real numbers (a tensor, record or "
            "product of them), not ",
            mention_static(type_),
        ),
        operand=type_,
    )


def _tensor_parts(type_: TypeExpr) -> tuple[TypeExpr, tuple[IndexTerm, ...]] | None:
    """A tensor type's element and axes, or ``None`` for another type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...]] | None
        The element and axes.
    """
    if not isinstance(type_, TypeApplication) or type_.constructor.name != "Tensor":
        return None
    element, axes = split_tensor("ode", "state", type_)
    return element, axes


def _rows(state: TypeExpr, count: IndexTerm) -> TypeExpr:
    """``S[Fin m]``: a state per row, a tensor's axes merged.

    Parameters
    ----------
    state : TypeExpr
        The state type.
    count : IndexTerm
        The number of rows.

    Returns
    -------
    TypeExpr
        The type of the rows.
    """
    parts = _tensor_parts(state)
    if parts is not None:
        return tensor(parts[0], (count, *parts[1]))
    return tensor(state, (count,))


def _field_type(state: TypeExpr, result: TypeExpr | None = None) -> FunctionType:
    """``Real * S -> R``, pure, with ``R = S`` by default.

    Parameters
    ----------
    state : TypeExpr
        The state type.
    result : TypeExpr | None
        The result type, when it is not the state's.

    Returns
    -------
    FunctionType
        The function type.
    """
    return FunctionType(
        parameter=product(REAL, state),
        result=state if result is None else result,
        effects=EMPTY_ROW,
    )


def _require_function(
    kernel: str, operand: str, actual: TypeExpr | None, expected: FunctionType
) -> None:
    """Require a function operand to have its expected type.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    actual : TypeExpr | None
        The operand's type.
    expected : FunctionType
        The type it must have.

    Raises
    ------
    KernelTypeError
        If the types differ.
    """
    if actual != expected:
        shown_pieces = ("nothing",) if actual is None else (mention_static(actual),)
        raise KernelTypeError(
            f"kernel:{kernel}:{operand}",
            phrase(
                f"{kernel}'s {operand} is a pure function ",
                mention_static(expected),
                ", not ",
                *shown_pieces,
            ),
            expected=expected,
            actual=actual,
        )


def _times(kernel: str, type_: TypeExpr | None) -> IndexTerm:
    """The number of requested times, from the times' type ``Real[Fin m]``.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    type_ : TypeExpr | None
        The times' type.

    Returns
    -------
    IndexTerm
        ``m``.

    Raises
    ------
    KernelTypeError
        If the times are not one axis of reals.
    """
    element, axes = split_tensor(kernel, "times", type_)
    if element != REAL or len(axes) != 1:
        raise KernelTypeError(
            f"kernel:{kernel}:times",
            phrase(
                f"{kernel}'s times are one axis of reals, not ",
                *("nothing",) if type_ is None else (mention_static(type_),),
            ),
            expected=REAL,
            actual=element,
        )
    return axes[0]


def _ode_expects(typing: KernelTyping) -> TypeExpr:
    """The field's type, ``Real * S -> S`` for the initial state's ``S``.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing.

    Returns
    -------
    TypeExpr
        The function type.
    """
    return _field_type(_require_state("odeint", typing.operands[1]))


def _ode_rule(typing: KernelTyping) -> TypeExpr:
    """``odeint(f, x0, ts[, delays]) : S[Fin m]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If the state is not real, the field is not ``Real * S -> S``, the
        times are not one axis, the delays are not a square matrix, or an
        option is out of range.
    """
    field, initial, times, delays = typing.operands
    state = _require_state("odeint", initial)
    _require_function("odeint", "field", field, _field_type(state))
    count = _times("odeint", times)
    if delays is not None:
        element, axes = split_tensor("odeint", "delays", delays)
        if element != REAL or len(axes) != 2 or axes[0] != axes[1]:
            raise KernelTypeError(
                "kernel:odeint:delays",
                phrase(
                    "odeint's delays are a square matrix of reals, not ",
                    mention_static(delays),
                ),
                expected=REAL,
                actual=element,
            )
    _check_ode_options(typing.options)
    return _rows(state, count)


def _check_ode_options(options: Mapping[str, KernelOptionValue]) -> None:
    """Refuse options no integration can run with.

    Parameters
    ----------
    options : Mapping[str, KernelOptionValue]
        The options by name, defaults filled in.

    Raises
    ------
    KernelTypeError
        If a tolerance, count or bound is out of range, or a method
        without an error estimate is asked to adapt its steps.
    """
    problems = []
    if not _number(options["rtol"]) > 0.0:
        problems.append("rtol is positive")
    if not _number(options["atol"]) >= 0.0:
        problems.append("atol is nonnegative")
    if _number(options["max_steps"]) < 1:
        problems.append("max_steps is positive")
    if _number(options["substeps"]) < 1:
        problems.append("substeps is positive")
    if not _number(options["first_step"]) >= 0.0:
        problems.append("first_step is nonnegative")
    method = str(options["method"])
    if (
        options["adaptive"] is True
        and method in EXPLICIT_TABLEAUS
        and not EXPLICIT_TABLEAUS[method].adaptive
    ):
        problems.append(
            f"{method} has no error estimate, so it takes fixed steps (adaptive=false)"
        )
    if problems:
        raise KernelTypeError("kernel:odeint:option", "odeint: " + "; ".join(problems))


def _number(value: KernelOptionValue) -> float:
    """A numeric option's value.

    Parameters
    ----------
    value : KernelOptionValue
        The option.

    Returns
    -------
    float
        Its value.

    Raises
    ------
    KernelTypeError
        If the option is not a number.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise KernelTypeError("kernel:ode:option", f"{value!r} is not a number")
    return float(value)


def _function(operand: object, name: str) -> KernelFunction:
    """A function operand, checked.

    Parameters
    ----------
    operand : object
        The operand.
    name : str
        The operand's name.

    Returns
    -------
    KernelFunction
        The operand.

    Raises
    ------
    TypeError
        If the runtime passed something that is not a function.
    """
    if not callable(operand) or not hasattr(operand, "parameters"):
        raise TypeError(f"the {name} of an integration is a function value")
    return operand  # type: ignore[return-value]


def _tensor(operand: object, name: str) -> torch.Tensor:
    """A tensor operand, checked.

    Parameters
    ----------
    operand : object
        The operand.
    name : str
        The operand's name.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    TypeError
        If the operand is not a tensor.
    """
    if not isinstance(operand, torch.Tensor):
        raise TypeError(f"the {name} of an integration is a tensor")
    return operand


def _ode(call: KernelCall) -> KernelOutput:
    """Run ``odeint``.

    Parameters
    ----------
    call : KernelCall
        The field, initial state, times and optional delays, and the
        options.

    Returns
    -------
    KernelOutput
        The state at every requested time, as the runtime holds ``S[Fin m]``.
    """
    field_operand, initial, times_operand, delays = call.operands
    function = _function(field_operand, "field")
    assert initial is not None
    flat, layout = flatten(initial)  # type: ignore[arg-type]
    times = _tensor(times_operand, "times").to(flat.dtype)
    options = call.options
    direct_rk4 = (
        delays is None
        and options["method"] == "rk4"
        and not options["adaptive"]
        and options["substeps"] == 1
        and options["gradient"] == "direct"
    )
    direct_cpu_rk4 = direct_rk4 and flat.device.type == "cpu"
    shaped = direct_cpu_rk4 and layout.is_tensor and len(layout.shapes[0]) > 1
    flat_field = FlatField(
        function=function, layout=layout, output=layout, shaped=shaped
    )
    field: Field = flat_field
    parameters = tuple(function.parameters)
    if delays is not None:
        field = DelayedField(field=field)
        parameters = (*parameters, _tensor(delays, "delays").to(flat.dtype))
    if direct_cpu_rk4 and not shaped:
        field = flat_field.direct_tensor_field() or flat_field
    scalar_program = (
        function.scalar_program
        if direct_rk4 and isinstance(function, PythonFunction)
        else None
    )
    affine_parameters = (
        function.affine_parameters
        if direct_rk4
        and isinstance(function, PythonFunction)
        and isinstance(initial, torch.Tensor)
        and initial.ndim == 1
        else None
    )
    method = Method(
        tableau=tableau_named(str(options["method"])),
        adaptive=bool(options["adaptive"]),
        substeps=int(options["substeps"]),
        control=StepControl(
            rtol=float(options["rtol"]),
            atol=float(options["atol"]),
            max_steps=int(options["max_steps"]),
            first_step=float(options["first_step"]),
        ),
        gradient="adjoint" if options["gradient"] == "adjoint" else "direct",
    )

    def solve(
        start: torch.Tensor, at: torch.Tensor, *held: torch.Tensor
    ) -> torch.Tensor:
        """Integrate the checked field over the requested times.

        Parameters
        ----------
        start : torch.Tensor
            The initial state in the flattened state space.
        at : torch.Tensor
            The strictly increasing evaluation times.
        held : torch.Tensor
            The field parameters, held fixed over time.

        Returns
        -------
        torch.Tensor
            The state trajectory in the flattened coordinates.
        """
        if scalar_program is not None:
            scalar_rows = scalar_rk4(scalar_program, start, at, tuple(held), field)
            if scalar_rows is not None:
                return scalar_rows
        if affine_parameters is not None:
            matrix = held[affine_parameters[0]]
            offset = held[affine_parameters[1]]
            width = start.numel()
            intervals = at.numel() - 1
            if (
                width > 0
                and matrix.shape == (width, width)
                and offset.shape == (width,)
                and matrix.layout == offset.layout == start.layout == torch.strided
                and matrix.dtype == offset.dtype == start.dtype
                and matrix.device == offset.device == start.device
                # The scan materializes a stack of matrices as well as states.
                and intervals * width * width <= 2**20
                and scan_pays("dense", intervals, width, step_calls=24, collect=True)
            ):
                rows = affine_rk4(start, at, matrix, offset)
                if rows is not None:
                    return rows
        group_weights = (
            direct_cpu_rk4
            and layout.is_tensor
            and 1 < start.numel() <= 32
            and torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in (start, at, *held))
            and all(
                ordinary_binary64(tensor) and tensor.is_contiguous()
                for tensor in (start, at, *held)
            )
            and native_modes()
        )
        if shaped or group_weights:
            check_times(at)
            stepping_field = field
            if (
                shaped
                and start.numel() <= 32
                and not torch.is_grad_enabled()
                and native_modes()
            ):
                stepping_field = flat_field.direct_tensor_field() or field
            return _integrate_rk4(
                stepping_field,
                start,
                at,
                held,
                stack_dim=0 if shaped else -2,
                group_weights=group_weights,
            )
        if (
            method.adaptive
            and method.gradient == "direct"
            and method.tableau.name in EXPLICIT_TABLEAUS
            and field is flat_field
            and start.numel() in (1, 2)
            and not torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and native_modes()
            and all(ordinary_binary64(tensor) for tensor in (start, at, *held))
        ):
            direct = flat_field.direct_tensor_field()
            if direct is not None:
                # A compiled tensor field already checks its result layout.
                # Only the returned trajectory needs a version counter.
                with torch.inference_mode():
                    path = integrate_ode(direct, start, at, held, method)
                return path.clone()
        return integrate_ode(field, start, at, held, method)

    start = flat.reshape(layout.shapes[0]) if shaped else flat
    rows = opaque_call(solve, start, times, *parameters)
    return rows if shaped else _structured(layout.rebuild_rows(rows))


def _structured(value: StructureValue) -> KernelOutput:
    """A rebuilt result as an implementation returns it.

    Parameters
    ----------
    value : StructureValue
        The value.

    Returns
    -------
    KernelOutput
        The same value.
    """
    if isinstance(value, int | float):
        return torch.tensor(float(value))
    return value


def _sde_diffusion_type(typing: KernelTyping, state: TypeExpr) -> TypeExpr:
    """The diffusion's result: ``S`` for diagonal noise, ``S[Fin d]`` for general.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing; ``d`` is the innovations' last axis.
    state : TypeExpr
        The state type.

    Returns
    -------
    TypeExpr
        The diffusion's result type.

    Raises
    ------
    KernelTypeError
        If general noise is asked for without innovations to count the
        Brownian motions.
    """
    if typing.options.get("noise") == "diagonal":
        return state
    innovations = typing.operands[4]
    if innovations is None:
        raise KernelTypeError(
            "kernel:sdeint:innovations",
            "sdeint's innovations count the Brownian motions of general noise",
        )
    _, axes = split_tensor("sdeint", "innovations", innovations)
    return _rows(state, axes[-1])


def _sde_expects(typing: KernelTyping) -> TypeExpr:
    """The drift's type, ``Real * S -> S``.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing.

    Returns
    -------
    TypeExpr
        The function type.
    """
    return _field_type(_require_state("sdeint", typing.operands[2]))


def _sde_diffusion_expects(typing: KernelTyping) -> TypeExpr:
    """The diffusion's type, ``Real * S -> S`` or ``Real * S -> S[Fin d]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing.

    Returns
    -------
    TypeExpr
        The function type.
    """
    state = _require_state("sdeint", typing.operands[2])
    return _field_type(state, _sde_diffusion_type(typing, state))


def _sde_rule(typing: KernelTyping) -> TypeExpr:
    """``sdeint(a, b, x0, ts, z) : S[Fin m]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's typing.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If the state is not real, a coefficient has the wrong type, the
        innovations do not have one row per step and one column per
        Brownian motion (two normals per motion for a scheme of strong
        order 1.5), or the scheme does not apply to the noise.
    """
    drift, diffusion, initial, times, innovations = typing.operands
    state = _require_state("sdeint", initial)
    _require_function("sdeint", "drift", drift, _field_type(state))
    _require_function(
        "sdeint",
        "diffusion",
        diffusion,
        _field_type(state, _sde_diffusion_type(typing, state)),
    )
    count = _times("sdeint", times)
    scheme = SCHEMES[str(typing.options["scheme"])]
    element, axes = split_tensor("sdeint", "innovations", innovations)
    rank = 3 if scheme.normals > 1 else 2
    if element != REAL or len(axes) != rank:
        shape = "steps x 2 x motions" if rank == 3 else "steps x motions"
        raise KernelTypeError(
            "kernel:sdeint:innovations",
            phrase(
                f"{scheme.name}'s innovations are reals of shape {shape}, not ",
                *("nothing",)
                if innovations is None
                else (mention_static(innovations),),
            ),
            expected=REAL,
            actual=element,
        )
    if rank == 3 and literal_extent(axes[1]) not in (2, None):
        raise KernelTypeError(
            "kernel:sdeint:innovations",
            f"{scheme.name} reads two normals per motion per step",
        )
    substeps = int(typing.options["substeps"])
    if substeps < 1:
        raise KernelTypeError("kernel:sdeint:option", "sdeint: substeps is positive")
    times_count = literal_extent(count)
    steps = literal_extent(axes[0])
    if (
        times_count is not None
        and steps is not None
        and steps != (times_count - 1) * substeps
    ):
        raise KernelTypeError(
            "kernel:sdeint:innovations",
            f"{times_count} times at {substeps} substeps take "
            f"{(times_count - 1) * substeps} steps; the innovations have {steps} rows",
        )
    noise = str(typing.options["noise"])
    motions = literal_extent(axes[-1])
    shape = noise if noise == "diagonal" or motions != 1 else "scalar"
    if shape not in scheme.noises and not (
        shape == "scalar" and "general" in scheme.noises
    ):
        raise KernelTypeError(
            "kernel:sdeint:noise",
            phrase(
                f"{scheme.name} applies to {', '.join(sorted(scheme.noises))} noise, not "
                f"{noise} noise with ",
                mention_static(axes[-1]),
                " Brownian motions",
            ),
        )
    if scheme.additive_only and not typing.options["additive"]:
        raise KernelTypeError(
            "kernel:sdeint:noise",
            f"{scheme.name} is for additive noise; declare additive=true",
        )
    return _rows(state, count)


def _sde(call: KernelCall) -> KernelOutput:
    """Run ``sdeint``.

    Parameters
    ----------
    call : KernelCall
        The drift, diffusion, initial state, times and innovations, and
        the options.

    Returns
    -------
    KernelOutput
        The path at every requested time, as the runtime holds ``S[Fin m]``.
    """
    drift_operand, diffusion_operand, initial, times_operand, innovations_operand = (
        call.operands
    )
    drift = _function(drift_operand, "drift")
    diffusion = _function(diffusion_operand, "diffusion")
    assert initial is not None
    flat, layout = flatten(initial)  # type: ignore[arg-type]
    times = _tensor(times_operand, "times").to(flat.dtype)
    innovations = _tensor(innovations_operand, "innovations").to(flat.dtype)
    options = call.options
    noise = "diagonal" if options["noise"] == "diagonal" else "general"
    spread_layout = output_layout(diffusion, times[0], layout, flat)
    drift_field = FlatField(function=drift, layout=layout, output=layout)
    spread_field = FlatField(function=diffusion, layout=layout, output=spread_layout)
    direct_drift = direct_spread = None
    if (
        flat.device.type == "cpu"
        and noise == "diagonal"
        and options["scheme"] == "euler_maruyama"
        and options["calculus"] == "ito"
        and options["substeps"] == 1
    ):
        direct_drift = drift_field.direct_tensor_field()
        direct_spread = spread_field.direct_tensor_field()
    drift_call = direct_drift or drift_field
    spread_call = direct_spread or spread_field
    motions = innovations.shape[-1]
    drift_count = len(drift.parameters)

    def drift_of(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Evaluate the drift with its share of the held parameters.

        Parameters
        ----------
        time : torch.Tensor
            The time at which to evaluate the field.
        state : torch.Tensor
            The current flattened state.
        parameters : torch.Tensor
            ('tuple[torch.Tensor, ...]', 'The drift parameters followed by the diffusion parameters.')

        Returns
        -------
        torch.Tensor
            The instantaneous change of the flattened state.
        """
        return drift_call(time, state, parameters[:drift_count])

    def spread_of(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Evaluate the diffusion in the solver’s noise layout.

        Parameters
        ----------
        time : torch.Tensor
            The time at which to evaluate the field.
        state : torch.Tensor
            The current flattened state.
        parameters : torch.Tensor
            ('tuple[torch.Tensor, ...]', 'The drift parameters followed by the diffusion parameters.')

        Returns
        -------
        torch.Tensor
            The diagonal coefficients or the matrix from noise coordinates to state coordinates.
        """
        value = spread_call(time, state, parameters[drift_count:])
        if noise == "diagonal":
            return value
        return value.reshape(motions, layout.size)

    method = StochasticMethod(
        scheme=SCHEMES[str(options["scheme"])],
        noise=noise,
        calculus="stratonovich" if options["calculus"] == "stratonovich" else "ito",
        additive=bool(options["additive"]),
        substeps=int(options["substeps"]),
    )

    native_fields = None
    if (
        direct_drift is not None
        and direct_spread is not None
        and isinstance(drift, PythonFunction)
        and isinstance(diffusion, PythonFunction)
        and drift.scalar_program is not None
        and diffusion.scalar_program is not None
    ):
        native_fields = EulerFields(
            drift.scalar_program,
            diffusion.scalar_program,
            drift_count,
            len(diffusion.parameters),
        )

    def sequential(
        start: torch.Tensor,
        at: torch.Tensor,
        normals: torch.Tensor,
        held: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Integrate the checked stochastic fields along the supplied noise path.

        Parameters
        ----------
        start : torch.Tensor
            The initial state in the flattened state space.
        at : torch.Tensor
            The strictly increasing evaluation times.
        held : torch.Tensor
            The field parameters, held fixed over time.
        normals : torch.Tensor
            The independent standard-normal increments before time scaling.

        Returns
        -------
        torch.Tensor
            The state trajectory at the requested times.
        """
        return integrate_sde(
            drift_of,
            spread_of,
            start,
            at,
            normals,
            held,
            method,
            _batch_increments=direct_drift is not None and direct_spread is not None,
        )

    def solve(
        start: torch.Tensor,
        at: torch.Tensor,
        normals: torch.Tensor,
        *held: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the fields along the supplied noise path.

        Parameters
        ----------
        start
            The packed initial state.
        at
            The evaluation grid.
        normals
            The given standard normals.
        held
            The captured tensors in the two fields' order.

        Returns
        -------
        torch.Tensor
            The path as one row per evaluation time.
        """
        if native_fields is not None:
            native = pointwise_euler(
                native_fields, start, at, normals, held, sequential
            )
            if native is not None:
                return native
        return sequential(start, at, normals, held)

    rows = opaque_call(
        solve, flat, times, innovations, *drift.parameters, *diffusion.parameters
    )
    return _structured(layout.rebuild_rows(rows))


_ODE_OPTIONS = (
    OptionSpec(name="method", kind="str", choices=_METHODS, default="dopri5"),
    OptionSpec(name="adaptive", kind="bool", default=True),
    OptionSpec(name="substeps", kind="int", default=1),
    OptionSpec(name="rtol", kind="float", default=1e-6),
    OptionSpec(name="atol", kind="float", default=1e-9),
    OptionSpec(name="max_steps", kind="int", default=100_000),
    OptionSpec(name="first_step", kind="float", default=0.0),
    OptionSpec(
        name="gradient", kind="str", choices=("adjoint", "direct"), default="direct"
    ),
)

_SDE_OPTIONS = (
    OptionSpec(name="scheme", kind="str", choices=_SCHEMES, default="euler_maruyama"),
    OptionSpec(
        name="noise", kind="str", choices=("diagonal", "general"), default="diagonal"
    ),
    OptionSpec(
        name="calculus", kind="str", choices=("ito", "stratonovich"), default="ito"
    ),
    OptionSpec(name="additive", kind="bool", default=False),
    OptionSpec(name="substeps", kind="int", default=1),
)


def _spec(
    name: str,
    summary: str,
    operands: tuple[OperandSpec, ...],
    options: tuple[OptionSpec, ...],
    rule: Callable[[KernelTyping], TypeExpr],
    implementation: Callable[[KernelCall], KernelOutput],
) -> TensorKernelSpec:
    """A kernel of this family.

    Parameters
    ----------
    name : str
        The builtin's name.
    summary : str
        Its summary.
    operands : tuple[OperandSpec, ...]
        Its operands.
    options : tuple[OptionSpec, ...]
        Its options.
    rule : Callable[[KernelTyping], TypeExpr]
        Its rule.
    implementation : Callable[[KernelCall], KernelOutput]
        Its implementation.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=operands,
        options=options,
        rule=rule,
        implementation=implementation,
        gradient=(
            "adjoint gradients are first derivatives; differentiating them again "
            "raises ode:adjoint-order"
        ),
    )


#: The integrators.
KERNELS: tuple[TensorKernelSpec, ...] = (
    _spec(
        "odeint",
        "the solution of x' = f(t, x) from x(ts[0]) = x0 at every time of ts",
        (
            OperandSpec(name="field", kind="function", expects=_ode_expects),
            OperandSpec(name="initial", kind="structure"),
            OperandSpec(name="times"),
            OperandSpec(name="delays", optional=True),
        ),
        _ODE_OPTIONS,
        _ode_rule,
        _ode,
    ),
    _spec(
        "sdeint",
        "the path of dx = a(t, x) dt + b(t, x) dW driven by the innovations z, "
        "at every time of ts",
        (
            OperandSpec(name="drift", kind="function", expects=_sde_expects),
            OperandSpec(
                name="diffusion", kind="function", expects=_sde_diffusion_expects
            ),
            OperandSpec(name="initial", kind="structure"),
            OperandSpec(name="times"),
            OperandSpec(name="innovations"),
        ),
        _SDE_OPTIONS,
        _sde_rule,
        _sde,
    ),
)

__all__: list[str] = []
