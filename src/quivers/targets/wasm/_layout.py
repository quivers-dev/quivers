"""Lay out immutable input trees, committed outputs and per-call work space."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from collections.abc import Iterator

from quivers.qiec._tensor_plan import (
    Element,
    Instruction,
    Shape,
    TensorCompileError,
    TensorPlan,
    _Expr,
)

WIDTH = {"real": 8, "integer": 8, "truth": 1}
PAGE = 65536
MAX_BYTES = 32767 * PAGE
MAX_NODES = 65536


def aligned(size: int) -> int:
    """Round up to the alignment required by a frame.

    Parameters
    ----------
    size
        Bytes before padding.

    Returns
    -------
    int
        Aligned byte count.

    Raises
    ------
    TensorCompileError
        The address would exceed the supported wasm32 profile.
    """
    if not 0 <= size <= MAX_BYTES:
        raise TensorCompileError("frame exceeds the wasm32 address limit")
    return (size + 7) & ~7


@dataclass(frozen=True)
class Leaf:
    """Describe one dense row-major value relative to its frame.

    Parameters
    ----------
    path, kind, shape, offset, size
        Ordered field names, scalar representation, extents and byte interval.
    """

    path: tuple[str, ...]
    kind: Element
    shape: Shape
    offset: int
    size: int


@dataclass(frozen=True)
class Frame:
    """Group the layout and total allocation for one side of a call.

    Parameters
    ----------
    leaves, size
        Values and total aligned byte count.
    """

    leaves: tuple[Leaf, ...]
    size: int

    @classmethod
    def pack(
        cls, items: Iterator[tuple[tuple[str, ...], Instruction | _Expr]]
    ) -> Frame:
        """Pack leaves in compiler order.

        Parameters
        ----------
        items
            Paths paired with their numerical definitions.

        Returns
        -------
        Frame
            Aligned slots relative to the caller's base address.

        Raises
        ------
        TensorCompileError
            The tree exceeds the profile limits.
        """
        offset = 0
        leaves = []
        for path, x in items:
            if len(leaves) >= MAX_NODES or len(x.shape) > 32:
                raise TensorCompileError("excessive number of leaves or axes")
            if x.kind == "record":
                raise TensorCompileError("unflattened frame product")
            size = prod(x.shape) * WIDTH[x.kind]
            leaves.append(Leaf(path, x.kind, x.shape, offset, size))
            offset = aligned(offset + size)
        return cls(tuple(leaves), offset)


def input_frame(roots: dict[str, _Expr], inputs: tuple[_Expr, ...]) -> Frame:
    """Name the flattened formal parameters without changing their order.

    Parameters
    ----------
    roots, inputs
        Parameter expressions and their ordered leaves.

    Returns
    -------
    Frame
        Layout for all exports of this specialization.

    Raises
    ------
    TensorCompileError
        An empty product has no leaf representation.
    """
    paths = {}
    pending: list[tuple[tuple[str, ...], _Expr]] = [
        ((name,), x) for name, x in roots.items()
    ]
    while pending:
        path, x = pending.pop()
        if x.op == "record":
            if not x.labels:
                raise TensorCompileError("empty input record")
            pending.extend(
                ((*path, key), child)
                for key, child in zip(x.labels, x.args, strict=True)
            )
        else:
            paths[x] = path
    return Frame.pack((paths[x], x) for x in inputs)


def outputs(plan: TensorPlan) -> Iterator[tuple[tuple[str, ...], int]]:
    """Visit returned leaves, including repeated uses of a shared result.

    Parameters
    ----------
    plan
        Verified numerical region.

    Yields
    ------
    tuple
        Field path and value number.

    Raises
    ------
    TensorCompileError
        A returned product is empty or too large.
    """
    pending: list[tuple[tuple[str, ...], int]] = [((), plan.result)]
    count = 0
    while pending:
        path, i = pending.pop()
        count += 1
        if count > MAX_NODES:
            raise TensorCompileError("excessive result tree")
        x = plan.nodes[i]
        if x.op == "record":
            if not x.labels:
                raise TensorCompileError("empty result record")
            pending.extend(
                ((*path, k), a)
                for k, a in reversed(sorted(zip(x.labels, x.args, strict=True)))
            )
        else:
            yield path, i


@dataclass(frozen=True)
class Layout:
    """Assign temporary slots using lifetimes in the selected schedule.

    Parameters
    ----------
    slots, work, size
        Temporary offsets, attention row buffer and aligned scratch bound.
    """

    slots: dict[int, int]
    work: int
    size: int

    @classmethod
    def allocate(cls, plan: TensorPlan) -> Layout:
        """Keep outputs live until commit and recycle dead temporaries.

        Parameters
        ----------
        plan
            Verified plan with reference mask expansion.

        Returns
        -------
        Layout
            Scratch addresses relative to this call's arena.

        Raises
        ------
        TensorCompileError
            The region exceeds the target's operation or rank limit.
        """
        if len(plan.nodes) > MAX_NODES:
            raise TensorCompileError("excessive numerical region")
        steps = plan.schedule(reference=True)
        last = {a: i for i, args in steps for a in args}
        last.update({a: len(plan.nodes) for _, a in outputs(plan)})
        slots: dict[int, int] = {}
        free: list[tuple[int, int]] = []
        size = work = 0
        for i, args in steps:
            x = plan.nodes[i]
            if len(x.shape) > 32:
                raise TensorCompileError("rank exceeds 32")
            if x.op == "attention":
                work = max(work, aligned(plan.nodes[args[1]].shape[-2] * 8))
            if x.kind != "record":
                n = aligned(prod(x.shape) * WIDTH[x.kind])
                fit = min((item for item in free if item[0] >= n), default=None)
                if fit is None:
                    slots[i] = size
                    size = aligned(size + n)
                else:
                    space, slots[i] = fit
                    free.remove(fit)
                    if space > n:
                        free.append((space - n, slots[i] + n))
            for a in dict.fromkeys((*args, i)):
                if a in slots and last.get(a, a) == i:
                    v = plan.nodes[a]
                    free.append((aligned(prod(v.shape) * WIDTH[v.kind]), slots[a]))
        return cls(slots, size, aligned(size + work))
