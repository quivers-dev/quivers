"""Load the stable-ABI numerical kernels from one library."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import cast

import torch
from torch._ops import OpOverload

from quivers.special._native_build import native_library

if sys.platform != "win32":
    # Resolve the stable ABI against the process's Torch installation. The
    # native extension has no packaged or repairable LibTorch dependency.
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    torch_cpu = Path(torch.__file__).resolve().parent / "lib" / f"libtorch_cpu{suffix}"
    if sys.platform == "emscripten":
        torch_cpu = Path("/lib/libtorch_cpu.so")
    ctypes.CDLL(str(torch_cpu), mode=ctypes.RTLD_GLOBAL)


# The stable C++ schema API first accepts tags in Torch 2.12. Define this
# schema from Python so a Torch 2.11 recorder can still reject baking in
# the support's data-dependent cardinality.
torch.library.define(
    "quivers_axis::window_indices",
    "(Tensor starts, Tensor stops, Tensor queries, Tensor scale, Tensor low, "
    "Tensor high, bool held) -> (Tensor, Tensor)",
    tags=(torch.Tag.dynamic_output_shape,),
)

torch.ops.load_library(str(native_library()))


def native_operator(namespace: str, name: str) -> OpOverload:
    """Read the default overload of a native operator.

    Parameters
    ----------
    namespace, name
        The names in the Torch operator library.

    Returns
    -------
    OpOverload
        The registered operator.
    """
    return cast(OpOverload, getattr(getattr(torch.ops, namespace), name).default)
