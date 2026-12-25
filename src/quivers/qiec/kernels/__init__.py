"""Every registered tensor kernel, merged from the catalogues.

Each catalogue module defines ``KERNELS``, a tuple of
[`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]. This
module merges them into [`TENSOR_KERNELS`][quivers.qiec.kernels.TENSOR_KERNELS],
the one mapping the builtin registry, the checker, the reference machine,
the compiled runtime, and the transpilers read. Two kernels of one name
are refused when the package is imported.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from quivers.qiec.kernels import (
    axis,
    clusters,
    linalg,
    ode,
    reshape,
    special,
    spectral,
    statespace,
    structured,
    windows,
)
from quivers.qiec.kernels.axis import AXIS_FORMS, axis_kernel_name
from quivers.qiec.kernels.clusters import label_components
from quivers.qiec.tensor_kernels import TensorKernelSpec

_CATALOGUES: tuple[tuple[TensorKernelSpec, ...], ...] = (
    axis.KERNELS,
    clusters.KERNELS,
    linalg.KERNELS,
    ode.KERNELS,
    reshape.KERNELS,
    special.KERNELS,
    spectral.KERNELS,
    statespace.KERNELS,
    structured.KERNELS,
    windows.KERNELS,
)


def _merge(
    catalogues: tuple[tuple[TensorKernelSpec, ...], ...],
) -> Mapping[str, TensorKernelSpec]:
    """Merge catalogues by kernel name.

    Parameters
    ----------
    catalogues : tuple[tuple[TensorKernelSpec, ...], ...]
        The catalogues' kernels.

    Returns
    -------
    Mapping[str, TensorKernelSpec]
        Every kernel by name.

    Raises
    ------
    ValueError
        If two kernels share a name, or a kernel's static arguments fill
        an option that is not one of its ``index`` options.
    """
    merged: dict[str, TensorKernelSpec] = {}
    for catalogue in catalogues:
        for spec in catalogue:
            kinds = {option.name: option.kind for option in spec.options}
            for name in spec.statics:
                if kinds.get(name) != "index":
                    raise ValueError(
                        f"the tensor kernel {spec.name!r} fills {name!r} from a "
                        "static argument, which is not one of its index options"
                    )
            if spec.name in merged:
                raise ValueError(
                    f"the tensor kernel {spec.name!r} is declared by both the "
                    f"{merged[spec.name].family} and the {spec.family} catalogues"
                )
            merged[spec.name] = spec
    return MappingProxyType(dict(sorted(merged.items())))


TENSOR_KERNELS: Mapping[str, TensorKernelSpec] = _merge(_CATALOGUES)
"""Every tensor kernel of every catalogue, by its builtin name."""


__all__ = ["TENSOR_KERNELS"]

__all__ += [
    "AXIS_FORMS",
    "axis_kernel_name",
    "label_components",
]
