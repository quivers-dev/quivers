"""Julia runtimes, grafted where a rendered program calls one of their helpers.

[`runtime_julia_spectral.jl`][quivers.transpile.runtime_julia_spectral]
defines the helpers the Turing and Gen spellings of the spectral kernels
call, over FFTW. It loads FFTW, so a renderer grafts it only onto a
program that calls one of the helpers it defines: a program without a
transform does not need the package.
[`runtime_julia_arrays.jl`][quivers.transpile.runtime_julia_arrays]
defines `qvr_dense`, which a renderer calls where a family takes a table
the program holds as nested vectors whole.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Callable

import panproto

from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelNative
from quivers.transpile._pipeline import parser_registry
from quivers.transpile.ir import IRProgram
from quivers.transpile.renderers._ranks import tensor_kernels_called
from quivers.transpile.renderers._subtree import subtree_vertices, vertex_kinds

_SPECTRAL_RUNTIME_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "runtime_julia_spectral.jl"
)
_ARRAY_RUNTIME_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "runtime_julia_arrays.jl"
)

#: A top-level definition of a helper the spellings call, in either of
#: Julia's two function forms.
_DEFINITION = re.compile(r"^(?:function\s+)?(qvr_\w+)\(", re.MULTILINE)


def _parse_runtime(path: pathlib.Path) -> tuple[panproto.Schema, tuple[str, ...]]:
    """Parse a Julia runtime file and order its top-level statements.

    Parameters
    ----------
    path : pathlib.Path
        The file.

    Returns
    -------
    tuple[panproto.Schema, tuple[str, ...]]
        The parsed schema and its top-level statements in source order.

    Raises
    ------
    RuntimeError
        If the parse has no ``source_file`` vertex.
    """
    schema = parser_registry().parse_with_protocol(
        "julia", path.read_bytes(), str(path)
    )
    source = next((v.id for v in schema.vertices if v.kind == "source_file"), None)
    if source is None:
        raise RuntimeError(f"`source_file` not found in parse of {path}")
    starts: list[tuple[int, str]] = []
    for edge in schema.edges:
        if edge.src != source:
            continue
        start = next(
            (
                int(c.value)
                for c in schema.constraints_for(edge.tgt)
                if c.sort == "start-byte"
            ),
            0,
        )
        starts.append((start, edge.tgt))
    return schema, tuple(child for _, child in sorted(starts))


class _Runtime:
    """A parsed Julia runtime file, ready to graft.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    """

    def __init__(self, path: pathlib.Path) -> None:
        self.schema, self.top_level = _parse_runtime(path)
        self.subtree = subtree_vertices(self.schema, self.top_level)
        self.helpers: frozenset[str] = frozenset(_DEFINITION.findall(path.read_text()))

    def graft(
        self, sb: panproto.SchemaBuilder, fresh: Callable[[], str], source_vid: str
    ) -> None:
        """Graft the runtime's statements into a render.

        Parameters
        ----------
        sb : panproto.SchemaBuilder
            The render's schema builder.
        fresh : Callable[[], str]
            A source of vertex identifiers distinct within the render.
        source_vid : str
            The render's ``source_file`` vertex, which takes each top-level
            statement as a child, in source order.
        """
        kinds = vertex_kinds(self.schema)
        renamed: dict[str, str] = {}
        for old in self.subtree:
            new = fresh()
            renamed[old] = new
            sb.vertex(new, kinds[old])
            for constraint in self.schema.constraints_for(old):
                sb.constraint(new, constraint.sort, constraint.value)
        for edge in self.schema.edges:
            if edge.src in renamed and edge.tgt in renamed:
                sb.edge(renamed[edge.src], renamed[edge.tgt], edge.kind)
        for child in self.top_level:
            sb.edge(source_vid, renamed[child], "child_of")


_SPECTRAL = _Runtime(_SPECTRAL_RUNTIME_PATH)
_ARRAYS = _Runtime(_ARRAY_RUNTIME_PATH)

#: The helpers the spectral runtime defines.
SPECTRAL_HELPERS: frozenset[str] = _SPECTRAL.helpers

#: The helper that reads nested vectors as a dense array.
DENSE: str = "qvr_dense"
assert DENSE in _ARRAYS.helpers


def spectral_runtime_called(ir: IRProgram, target: str) -> bool:
    """Whether a plan calls a kernel a target spells as a spectral helper.

    Parameters
    ----------
    ir : IRProgram
        The plan.
    target : str
        ``"turing"`` or ``"gen"``.

    Returns
    -------
    bool
        ``True`` when some kernel the plan calls is spelled, on the
        target, as a helper the spectral runtime defines.
    """
    for func in tensor_kernels_called(ir):
        spelling = TENSOR_KERNELS[func].spelling(target)
        if isinstance(spelling, KernelNative) and spelling.path[0] in SPECTRAL_HELPERS:
            return True
    return False


def graft_spectral_runtime(
    sb: panproto.SchemaBuilder, fresh: Callable[[], str], source_vid: str
) -> None:
    """Graft the spectral runtime's statements above a program's model.

    Parameters
    ----------
    sb : panproto.SchemaBuilder
        The render's schema builder.
    fresh : Callable[[], str]
        A source of vertex identifiers distinct within the render.
    source_vid : str
        The render's ``source_file`` vertex.
    """
    _SPECTRAL.graft(sb, fresh, source_vid)


def graft_array_runtime(
    sb: panproto.SchemaBuilder, fresh: Callable[[], str], source_vid: str
) -> None:
    """Graft the definition of `qvr_dense` above a program's model.

    Parameters
    ----------
    sb : panproto.SchemaBuilder
        The render's schema builder.
    fresh : Callable[[], str]
        A source of vertex identifiers distinct within the render.
    source_vid : str
        The render's ``source_file`` vertex.
    """
    _ARRAYS.graft(sb, fresh, source_vid)


__all__ = [
    "DENSE",
    "SPECTRAL_HELPERS",
    "graft_array_runtime",
    "graft_spectral_runtime",
    "spectral_runtime_called",
]
