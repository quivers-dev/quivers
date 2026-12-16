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
    ctypes.CDLL(str(torch_cpu), mode=ctypes.RTLD_GLOBAL)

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
