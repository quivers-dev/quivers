"""The parameters a draw step passes to an inline family, packed or as parts.

A draw step whose family declares one value per parameter reads its
arguments as the family's parameters. The step's input, the tensor a
morphism is applied to, carries them packed: each argument is laid out
as rows of its declared width, broadcast to the widest row count, and
the blocks are concatenated along the feature axis (`stack_parameters`).
The family reads them back by slicing the packed columns.

Packing copies every argument, a matrix parameter twice when it is not
contiguous, only for the family to slice the copy apart again. A caller
that holds the arguments can pass them as `ParameterParts` instead, and
a morphism that declares `PartsDensity` (or, sampling too,
`PartsScoring`) reads its parameters from the parts without the copies.
The two readings hold the same values in the same shape; the reference
machine and the compiled runtime score such a morphism by its parts
alike.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch
from torch._C._functorch import is_functorch_wrapped_tensor

type ParameterParts = tuple[
    tuple[torch.Tensor, ...], tuple[int, ...], tuple[int | None, ...]
]
"""The arguments of a draw step as its family's parameters: the argument
tensors in order, the event rank of each parameter, and the declared
per-row width of each, ``None`` where it is read off the value."""


def parameter_dtype(parts: Sequence[torch.Tensor]) -> torch.dtype:
    """The floating dtype stacked parameters are carried in.

    The widest floating dtype among the parts, with integer parameters
    carried in float64 so packing them beside a floating probability
    does not round trial counts to float32. Boolean parameters use the
    default floating dtype when no floating parameter is present. A
    complex part makes the common dtype complex, so a complex family's
    real parameters travel beside its complex ones with zero imaginary
    part instead of the complex ones losing theirs.

    Parameters
    ----------
    parts : Sequence[torch.Tensor]
        The parameter tensors to stack.

    Returns
    -------
    torch.dtype
        The dtype every part is converted to.
    """
    floating = [t.dtype for t in parts if t.is_floating_point() or t.is_complex()]
    integer = any(
        not part.is_floating_point()
        and not part.is_complex()
        and part.dtype != torch.bool
        for part in parts
    )
    dtype = floating[0] if floating else torch.get_default_dtype()
    for other in floating[1:]:
        dtype = torch.promote_types(dtype, other)
    if integer:
        dtype = torch.promote_types(dtype, torch.float64)
    return dtype


def _parameter_blocks(
    parts: Sequence[torch.Tensor],
    event_ranks: Sequence[int],
    dims: Sequence[int | None],
) -> tuple[torch.dtype, list[torch.Tensor], int]:
    """Lay each parameter out as rows, each row in the parameter's own shape.

    Each block is ``(rows, *entry)``, a view of the parameter wherever
    one exists, with ``prod(entry)`` the parameter's per-row width: a
    shared parameter (no leading batch: a scalar ``()``/``(1,)`` or a
    vector ``(dim,)``) is one row, which broadcasts against per-row
    parameters.

    Parameters
    ----------
    parts : Sequence[torch.Tensor]
        The parameters, in order.
    event_ranks : Sequence[int]
        The event rank of each.
    dims : Sequence[int | None]
        The declared per-row width of each, ``None`` where unknown.

    Returns
    -------
    tuple[torch.dtype, list[torch.Tensor], int]
        The dtype the parameters are carried in, each parameter's block,
        and the row count the blocks broadcast to.

    Raises
    ------
    RuntimeError
        If a parameter of declared width holds no whole number of rows,
        or the blocks have row counts that do not broadcast.
    """
    dtype = parameter_dtype(parts)
    blocks: list[torch.Tensor] = []
    for t, rank, dim in zip(parts, event_ranks, dims, strict=True):
        tf = t.to(dtype)
        if rank >= 1:
            # Vector feature of size ``dim``. A tensor holding exactly
            # one such vector (a ``(dim,)`` vector, or a plate of
            # ``dim`` scalar rows) is shared by every row.
            if (
                rank == 1
                and dim is not None
                and dim > 1
                and type(tf) is torch.Tensor
                and tf.device.type == "cpu"
                and tf.layout == torch.strided
                and tf.shape == (1, dim)
                and tf.stride() == (dim, 1)
                and not torch.is_grad_enabled()
                and not tf.requires_grad
                and not tf.is_inference()
                and not is_functorch_wrapped_tensor(tf)
                and torch.autograd.forward_ad._current_level < 0
            ):
                # A vector drawn with one batch row has its row axis already.
                # Keeping that layout lets replay share its support check
                # when it becomes a parameter of another distribution.
                blocks.append(tf)
            elif tf.dim() <= 1 or (dim is not None and dim > 1 and tf.numel() == dim):
                blocks.append(tf.reshape(1, -1) if tf.dim() == 0 else tf.unsqueeze(0))
            else:
                blocks.append(tf)
        elif dim is not None:
            # A parameter of declared per-row width: its entries are
            # rows of that width, however many leading axes carry them
            # (a value drawn under the program's batch axis arrives as
            # ``(1, N)`` for ``N`` rows of one column).
            if tf.numel() % dim != 0:
                raise RuntimeError(
                    f"_stack_params: a parameter of declared width {dim} "
                    f"holds {tf.numel()} entries, which are no whole "
                    f"number of rows of that width"
                )
            blocks.append(tf.reshape(-1, dim))
        elif tf.dim() == 0:
            # Per-row scalar.
            blocks.append(tf.reshape(1, 1))
        elif tf.dim() == 1:
            blocks.append(tf.unsqueeze(-1))
        else:
            blocks.append(tf)
    batch = max((t.shape[0] for t in blocks), default=1)
    for t in blocks:
        if t.shape[0] not in (1, batch):
            raise RuntimeError(
                "_stack_params: incompatible batch sizes "
                f"{[t.shape[0] for t in blocks]}; expected each to be "
                f"1 (shared) or {batch} (per-row)"
            )
    return dtype, blocks, batch


def parameter_rows(
    parts: Sequence[torch.Tensor],
    event_ranks: Sequence[int],
    dims: Sequence[int | None],
) -> tuple[torch.dtype, list[torch.Tensor], int]:
    """Lay each parameter out as rows of its width, at one dtype.

    Each parameter is reshaped to a per-row ``(rows, width)`` block using
    its declared event rank and width. A shared parameter (no leading
    batch: a scalar ``()``/``(1,)`` or a vector ``(dim,)``) is one row,
    which broadcasts against per-row parameters.

    Parameters
    ----------
    parts : Sequence[torch.Tensor]
        The parameters, in order.
    event_ranks : Sequence[int]
        The event rank of each.
    dims : Sequence[int | None]
        The declared per-row width of each, ``None`` where unknown.

    Returns
    -------
    tuple[torch.dtype, list[torch.Tensor], int]
        The dtype the parameters are carried in, each parameter's block,
        and the row count the blocks broadcast to.

    Raises
    ------
    RuntimeError
        If a parameter of declared width holds no whole number of rows,
        or the blocks have row counts that do not broadcast.
    """
    dtype, blocks, batch = _parameter_blocks(parts, event_ranks, dims)
    return dtype, [block.reshape(block.shape[0], -1) for block in blocks], batch


def stack_parameters(
    parts: Sequence[torch.Tensor],
    event_ranks: Sequence[int],
    dims: Sequence[int | None],
) -> torch.Tensor:
    """Pack a family's parameters into one input.

    The blocks of `parameter_rows` are broadcast to the common row count
    and laid side by side along the feature axis, each written once
    into its columns. When every parameter is shared, the result is a
    single row; the response batch is supplied downstream by the
    observed value.

    Parameters
    ----------
    parts : Sequence[torch.Tensor]
        The parameters, in order.
    event_ranks : Sequence[int]
        The event rank of each.
    dims : Sequence[int | None]
        The declared per-row width of each, ``None`` where unknown.

    Returns
    -------
    torch.Tensor
        The packed input, ``(rows, total width)``.

    Raises
    ------
    RuntimeError
        As `parameter_rows` raises.
    """
    dtype, blocks, batch = _parameter_blocks(parts, event_ranks, dims)
    if any(is_functorch_wrapped_tensor(block) for block in blocks):
        # A run mapped over positions cannot write its batched parameters
        # into an unbatched buffer; it packs them out of place.
        return torch.cat(
            [
                block.expand(batch, *block.shape[1:]).reshape(batch, -1)
                for block in blocks
            ],
            dim=-1,
        )
    widths = [math.prod(block.shape[1:]) for block in blocks]
    device = blocks[0].device if blocks else None
    packed = torch.empty(batch, sum(widths), dtype=dtype, device=device)
    start = 0
    for block, width in zip(blocks, widths, strict=True):
        columns = packed[:, start : start + width]
        columns.unflatten(-1, block.shape[1:]).copy_(block)
        start += width
    return packed


@runtime_checkable
class PartsDensity(Protocol):
    """A morphism that scores values at its parameters given as parts.

    ``log_prob_parts(parts, y)`` holds the values of
    ``log_prob(stack_parameters(*parts), y)`` without packing. The
    reference machine and the compiled runtime both score such a
    morphism through it, so their densities and gradients agree.
    """

    def log_prob_parts(self, parts: ParameterParts, y: torch.Tensor) -> torch.Tensor:
        """Score a value at the parameters given as parts.

        Parameters
        ----------
        parts : ParameterParts
            The parameters.
        y : torch.Tensor
            The value.

        Returns
        -------
        torch.Tensor
            ``log_prob`` at the packed parameters.
        """
        ...


@runtime_checkable
class PartsScoring(PartsDensity, Protocol):
    """A morphism that scores and samples at its parameters given as parts.

    Beyond `PartsDensity`, ``rsample_parts(parts, shape)`` equals
    ``rsample(stack_parameters(*parts), shape)``, value for value and in
    its gradients, without packing.
    """

    def rsample_parts(
        self, parts: ParameterParts, sample_shape: torch.Size
    ) -> torch.Tensor:
        """Draw at the parameters given as parts.

        Parameters
        ----------
        parts : ParameterParts
            The parameters.
        sample_shape : torch.Size
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            ``rsample`` at the packed parameters.
        """
        ...


__all__ = [
    "ParameterParts",
    "PartsDensity",
    "PartsScoring",
]
