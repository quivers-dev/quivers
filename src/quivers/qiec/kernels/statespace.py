"""The operations of Gaussian messages as tensor kernels.

A Gaussian message over a state ``x : Real[..., D]`` is a mean and a
covariance (or, in the square-root forms, a lower-triangular factor of the
covariance). The kernels here are the message algebra's operations, the
steps the Kalman filter and the Rauch-Tung-Striebel smoother are folds of:

* ``kalman_predict`` pushes a message through ``x' = F x + c + e`` with
  ``e ~ N(0, Q)``;
* ``kalman_update`` conditions it on ``y = H x + d + n`` with
  ``n ~ N(0, R)``, optionally tempered by a weight (zero for a missing
  observation), and returns the observation's log evidence; the updated
  covariance is in Joseph's form;
* ``kalman_predict_factor`` and ``kalman_update_factor`` are the
  square-root forms, which carry Cholesky factors and form each new
  factor by a QR decomposition;
* ``rts_step`` is one backward step of the smoother;
* ``gaussian_covariance``, which no source spells, is the covariance a
  Gaussian family's spread parameter gives (a covariance, a precision, a
  lower Cholesky factor, or a standard deviation per coordinate), which
  the elaboration of a chain with Gaussian messages reads.

The mathematics, and the derivation of the tempered update, are in
[`quivers.continuous.kalman`][quivers.continuous.kalman], whose batched
functions are the implementations. Every operand is batched over its
leading axes, which broadcast by identity. A covariance a factorization
needs that is not positive definite raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem].
No transpile target declares a spelling, so every target refuses these
kernels by name.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers.continuous.kalman import (
    covariance_of,
    predict,
    predict_factor,
    smooth_step,
    update,
    update_factor,
)
from quivers.qiec.tensor_kernels import (
    KernelCall,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    SCALAR_FIELDS,
    TensorKernelSpec,
    broadcast_batch,
    record,
    require_axis,
    same_field,
    split_tensor,
    tensor,
)
from quivers.qiec.types import IndexTerm, TypeExpr

_FAMILY = "statespace"

type _Rule = Callable[[KernelTyping], TypeExpr]
type _Implementation = Callable[[KernelCall], tuple[torch.Tensor, ...]]


class _Shapes:
    """The element, batch axes, and trailing axes of a call's operands.

    Parameters
    ----------
    kernel : str
        The kernel whose operand shapes are being checked.
    names : tuple[str, ...]
        The operand names in argument order.
    typing : KernelTyping
        The operand types and checked options.
    """

    def __init__(self, kernel: str, names: tuple[str, ...], typing: KernelTyping):
        self.kernel = kernel
        self.names = names
        self.typing = typing
        self.batches: list[tuple[IndexTerm, ...]] = []
        self.elements: list[TypeExpr] = []

    def vector(self, position: int) -> IndexTerm:
        """The axis of a tensor of vectors.

        Parameters
        ----------
        position : int
            The operand's position.

        Returns
        -------
        IndexTerm
            Its last axis.
        """
        element, axes = split_tensor(
            self.kernel, self.names[position], self.typing.operands[position], rank=1
        )
        self.elements.append(element)
        self.batches.append(axes[:-1])
        return axes[-1]

    def matrix(self, position: int) -> tuple[IndexTerm, IndexTerm]:
        """The two axes of a tensor of matrices.

        Parameters
        ----------
        position : int
            The operand's position.

        Returns
        -------
        tuple[IndexTerm, IndexTerm]
            Its row and column axes.
        """
        element, axes = split_tensor(
            self.kernel, self.names[position], self.typing.operands[position], rank=2
        )
        self.elements.append(element)
        self.batches.append(axes[:-2])
        return axes[-2], axes[-1]

    def scalar(self, position: int) -> None:
        """Record an optional tensor of numbers, if given.

        Parameters
        ----------
        position : int
            The operand's position.
        """
        type_ = self.typing.operands[position]
        if type_ is None:
            return
        if type_ in SCALAR_FIELDS:
            self.elements.append(type_)
            self.batches.append(())
            return
        split = split_tensor(self.kernel, self.names[position], type_, rank=0)
        self.elements.append(split[0])
        self.batches.append(split[1])

    def square(self, position: int, axis: IndexTerm) -> None:
        """Require a tensor of square matrices over one axis.

        Parameters
        ----------
        position : int
            The operand's position.
        axis : IndexTerm
            The axis both its axes must be.
        """
        rows, columns = self.matrix(position)
        what = f"{self.names[position]} to be square over the state's axis"
        require_axis(self.kernel, what, rows, axis)
        require_axis(self.kernel, what, columns, axis)

    def joined(self) -> tuple[TypeExpr, tuple[IndexTerm, ...]]:
        """The common field and the broadcast batch axes.

        Returns
        -------
        tuple[TypeExpr, tuple[IndexTerm, ...]]
            The field and the batch axes.
        """
        field = same_field(self.kernel, *self.elements)
        return field, broadcast_batch(self.kernel, *self.batches)


_PREDICT = ("mean", "covariance", "transition", "offset", "noise")
_PREDICT_FACTOR = ("mean", "factor", "transition", "offset", "noise_factor")
_UPDATE = ("mean", "covariance", "observation", "loading", "offset", "noise", "weight")
_UPDATE_FACTOR = (
    "mean",
    "factor",
    "observation",
    "loading",
    "offset",
    "noise_factor",
    "weight",
)
_SMOOTH = (
    "filtered_mean",
    "filtered_covariance",
    "predicted_mean",
    "predicted_covariance",
    "transition",
    "smoothed_mean",
    "smoothed_covariance",
)


def _predict_rule(kernel: str, names: tuple[str, ...], spread: str) -> _Rule:
    """The rule of a prediction: ``D``-messages to ``E``-messages.

    Parameters
    ----------
    kernel : str
        The kernel.
    names : tuple[str, ...]
        Its operands' names.
    spread : str
        The label of the spread in the result.

    Returns
    -------
    _Rule
        ``mean : F[..., D]``, ``spread : F[..., D, D]``,
        ``transition : F[..., E, D]``, ``offset : F[..., E]``,
        ``noise : F[..., E, E]`` to ``{mean : F[..., E], spread : F[..., E, E]}``.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a linear Gaussian state prediction.

        Parameters
        ----------
        typing : KernelTyping
            The state mean and spread, transition, offset and innovation spread.

        Returns
        -------
        TypeExpr
            The predicted mean and spread on the transition’s row axis with a common batch shape.
        """
        shapes = _Shapes(kernel, names, typing)
        state = shapes.vector(0)
        shapes.square(1, state)
        rows, columns = shapes.matrix(2)
        require_axis(
            kernel, "transition's columns over the state's axis", columns, state
        )
        offset = shapes.vector(3)
        require_axis(kernel, "offset over the transition's rows", offset, rows)
        shapes.square(4, rows)
        field, batch = shapes.joined()
        return record(
            mean=tensor(field, (*batch, rows)),
            **{spread: tensor(field, (*batch, rows, rows))},
        )

    return rule


def _update_rule(kernel: str, names: tuple[str, ...], spread: str) -> _Rule:
    """The rule of an update.

    Parameters
    ----------
    kernel : str
        The kernel.
    names : tuple[str, ...]
        Its operands' names.
    spread : str
        The label of the spread in the result.

    Returns
    -------
    _Rule
        ``mean : F[..., D]``, ``spread : F[..., D, D]``,
        ``observation : F[..., K]``, ``loading : F[..., K, D]``,
        ``offset : F[..., K]``, ``noise : F[..., K, K]`` and an optional
        ``weight : F[...]`` to
        ``{log_evidence : F[...], mean : F[..., D], spread : F[..., D, D]}``.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type the Gaussian update and its evidence.

        Parameters
        ----------
        typing : KernelTyping
            The state, observation, loading, offset, observation spread and weight.

        Returns
        -------
        TypeExpr
            The updated mean and spread on the state axis and one log evidence per batch member.
        """
        shapes = _Shapes(kernel, names, typing)
        state = shapes.vector(0)
        shapes.square(1, state)
        observed = shapes.vector(2)
        rows, columns = shapes.matrix(3)
        require_axis(
            kernel, "loading's rows over the observation's axis", rows, observed
        )
        require_axis(kernel, "loading's columns over the state's axis", columns, state)
        offset = shapes.vector(4)
        require_axis(kernel, "offset over the observation's axis", offset, observed)
        shapes.square(5, observed)
        shapes.scalar(6)
        field, batch = shapes.joined()
        return record(
            log_evidence=tensor(field, batch),
            mean=tensor(field, (*batch, state)),
            **{spread: tensor(field, (*batch, state, state))},
        )

    return rule


def _smooth_rule(typing: KernelTyping) -> TypeExpr:
    """The rule of ``rts_step``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        ``{covariance : F[..., D, D], mean : F[..., D]}`` for a filtered
        message over ``D`` and predicted and smoothed messages over ``E``.
    """
    shapes = _Shapes("rts_step", _SMOOTH, typing)
    state = shapes.vector(0)
    shapes.square(1, state)
    following = shapes.vector(2)
    shapes.square(3, following)
    rows, columns = shapes.matrix(4)
    require_axis(
        "rts_step", "transition's rows over the next state's axis", rows, following
    )
    require_axis(
        "rts_step", "transition's columns over the state's axis", columns, state
    )
    smoothed = shapes.vector(5)
    require_axis(
        "rts_step", "smoothed_mean over the next state's axis", smoothed, following
    )
    shapes.square(6, following)
    field, batch = shapes.joined()
    return record(
        covariance=tensor(field, (*batch, state, state)),
        mean=tensor(field, (*batch, state)),
    )


_FORMS = ("covariance", "precision", "scale_tril", "scale")


def _covariance_rule(typing: KernelTyping) -> TypeExpr:
    """The rule of ``gaussian_covariance``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand type and its ``form`` and ``width`` options.

    Returns
    -------
    TypeExpr
        ``F[..., W, W]``: for a matrix form, the operand's own square
        type over ``W``; for ``scale``, a standard deviation per
        coordinate ``F[..., W]`` or a number shared by every coordinate.

    Raises
    ------
    KernelTypeError
        If the operand's axes do not fit the form and the width.
    """
    width = typing.options["width"]
    if isinstance(width, bool | int | float | str):
        raise KernelTypeError(
            "kernel:gaussian_covariance:width",
            "gaussian_covariance's width is an extent",
        )
    shapes = _Shapes("gaussian_covariance", ("spread",), typing)
    if typing.options["form"] != "scale":
        shapes.square(0, width)
        field, batch = shapes.joined()
        return tensor(field, (*batch, width, width))
    spread = typing.operands[0]
    if spread in SCALAR_FIELDS:
        element, axes = spread, ()
    else:
        element, axes = split_tensor("gaussian_covariance", "spread", spread, rank=0)
    field = same_field("gaussian_covariance", element)
    if axes:
        require_axis(
            "gaussian_covariance", "scale over the width's axis", axes[-1], width
        )
        axes = axes[:-1]
    return tensor(field, (*axes, width, width))


def _covariance(call: KernelCall) -> torch.Tensor:
    """``gaussian_covariance``: the covariance a spread gives.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The covariance.

    Raises
    ------
    SingularSystem
        If a precision is not positive definite.
    """
    (spread,) = _tensors(call, 1)
    form = call.options["form"]
    width = call.options["width"]
    assert form in _FORMS and isinstance(width, int)
    if form == "covariance":
        return covariance_of("covariance", spread, width)
    if form == "precision":
        return covariance_of("precision", spread, width)
    if form == "scale_tril":
        return covariance_of("scale_tril", spread, width)
    return covariance_of("scale", spread, width)


def _tensors(call: KernelCall, count: int) -> list[torch.Tensor]:
    """The required operands, promoted to one floating dtype.

    Parameters
    ----------
    call : KernelCall
        The call.
    count : int
        The number of required operands.

    Returns
    -------
    list[torch.Tensor]
        The operands.
    """
    operands = [call.operands[position] for position in range(count)]
    present = [operand for operand in operands if operand is not None]
    dtype = present[0].dtype
    for operand in present[1:]:
        dtype = torch.promote_types(dtype, operand.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    found: list[torch.Tensor] = []
    for operand in operands:
        assert operand is not None
        found.append(operand.to(dtype=dtype))
    return found


def _weight(call: KernelCall, like: torch.Tensor) -> torch.Tensor | None:
    """The optional weight operand, in the call's dtype.

    Parameters
    ----------
    call : KernelCall
        The call.
    like : torch.Tensor
        An operand of the call's dtype.

    Returns
    -------
    torch.Tensor | None
        The weight, or ``None``.
    """
    weight = call.operands[6] if len(call.operands) > 6 else None
    return None if weight is None else weight.to(dtype=like.dtype)


def _predict(call: KernelCall) -> tuple[torch.Tensor, ...]:
    """``kalman_predict``: the predicted mean and covariance.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The outputs, in the kernel's declared order.

    Raises
    ------
    SingularSystem
        If a covariance the operation factors is not positive definite.
    """
    return predict(*_tensors(call, 5))


def _predict_factor(call: KernelCall) -> tuple[torch.Tensor, ...]:
    """``kalman_predict_factor``: the predicted mean and factor.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The outputs, in the kernel's declared order.

    Raises
    ------
    SingularSystem
        If a covariance the operation factors is not positive definite.
    """
    mean, factor, transition, offset, noise = _tensors(call, 5)
    return predict_factor(mean, factor, transition, offset, torch.tril(noise))


def _update(call: KernelCall) -> tuple[torch.Tensor, ...]:
    """``kalman_update``: the log evidence, mean, and covariance.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The outputs, in the kernel's declared order.

    Raises
    ------
    SingularSystem
        If a covariance the operation factors is not positive definite.
    """
    operands = _tensors(call, 6)
    mean, covariance, evidence = update(*operands, _weight(call, operands[0]))
    return evidence, mean, covariance


def _update_factor(call: KernelCall) -> tuple[torch.Tensor, ...]:
    """``kalman_update_factor``: the log evidence, mean, and factor.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The outputs, in the kernel's declared order.

    Raises
    ------
    SingularSystem
        If a covariance the operation factors is not positive definite.
    """
    mean, factor, observation, loading, offset, noise = _tensors(call, 6)
    updated, updated_factor, evidence = update_factor(
        mean,
        torch.tril(factor),
        observation,
        loading,
        offset,
        torch.tril(noise),
        _weight(call, mean),
    )
    return evidence, updated, updated_factor


def _smooth(call: KernelCall) -> tuple[torch.Tensor, ...]:
    """``rts_step``: the smoothed covariance and mean.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The outputs, in the kernel's declared order.

    Raises
    ------
    SingularSystem
        If a covariance the operation factors is not positive definite.
    """
    mean, covariance = smooth_step(*_tensors(call, 7))
    return covariance, mean


def _kernel(
    name: str,
    summary: str,
    names: tuple[str, ...],
    rule: _Rule,
    implementation: _Implementation,
    outputs: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> TensorKernelSpec:
    """Declare one kernel of the catalogue.

    Parameters
    ----------
    name, summary : str
        The builtin's name and one-sentence result.
    names : tuple[str, ...]
        Its operands' names.
    rule : _Rule
        Its shape and sort rule.
    implementation : _Implementation
        Its batched implementation.
    outputs : tuple[str, ...]
        The labels of its record result, in the order the implementation
        returns them.
    optional : tuple[str, ...]
        The operands a call may omit.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=tuple(
            OperandSpec(name=operand, optional=operand in optional) for operand in names
        ),
        rule=rule,
        implementation=implementation,
        outputs=outputs,
    )


#: The Gaussian message kernels.
KERNELS: tuple[TensorKernelSpec, ...] = (
    _kernel(
        "kalman_predict",
        "the Gaussian message of F x + c + e, e ~ N(0, Q), for x of a given mean "
        "and covariance",
        _PREDICT,
        _predict_rule("kalman_predict", _PREDICT, "covariance"),
        _predict,
        ("mean", "covariance"),
    ),
    _kernel(
        "kalman_update",
        "the Gaussian message conditioned on y = H x + d + n, n ~ N(0, R), "
        "and the log evidence of y",
        _UPDATE,
        _update_rule("kalman_update", _UPDATE, "covariance"),
        _update,
        ("log_evidence", "mean", "covariance"),
        optional=("weight",),
    ),
    _kernel(
        "kalman_predict_factor",
        "the square-root prediction: the mean and a lower Cholesky factor of "
        "F S S^T F^T + L L^T",
        _PREDICT_FACTOR,
        _predict_rule("kalman_predict_factor", _PREDICT_FACTOR, "factor"),
        _predict_factor,
        ("mean", "factor"),
    ),
    _kernel(
        "kalman_update_factor",
        "the square-root update by the array algorithm, and the log evidence",
        _UPDATE_FACTOR,
        _update_rule("kalman_update_factor", _UPDATE_FACTOR, "factor"),
        _update_factor,
        ("log_evidence", "mean", "factor"),
        optional=("weight",),
    ),
    _kernel(
        "rts_step",
        "one backward step of the Rauch-Tung-Striebel smoother",
        _SMOOTH,
        _smooth_rule,
        _smooth,
        ("covariance", "mean"),
    ),
    TensorKernelSpec(
        name="gaussian_covariance",
        family=_FAMILY,
        summary="the covariance a Gaussian family's spread parameter gives",
        operands=(OperandSpec(name="spread"),),
        options=(
            OptionSpec(name="form", kind="str", choices=_FORMS),
            OptionSpec(name="width", kind="index"),
        ),
        rule=_covariance_rule,
        implementation=_covariance,
        surface=False,
    ),
)


__all__: list[str] = []
