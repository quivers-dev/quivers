"""Bound CPython's recursive destruction on the worker's native stack."""

import ctypes
import sys


def install():
    """Use CPython 3.14's deferred deallocation within the wasm32 data stack."""
    # CPython derives its trashcan threshold from the thread's *data*
    # stack. V8 can run out of call frames long before that stack fills.
    # Restrict the range CPython may use, leaving the Emscripten stack,
    # the JS engine flags and the Python recursion limit unchanged.
    api = ctypes.PyDLL(None)
    try:
        top = api.emscripten_stack_get_base
        bottom = api.emscripten_stack_get_end
        current = api.emscripten_stack_get_current
        protect = api.PyUnstable_ThreadState_SetStackProtection
    except AttributeError:
        # A CPython build that hides its stack bounds must retain its own
        # guard. Never estimate an address from a heap object.
        return None
    for address in top, bottom, current:
        address.argtypes = ()
        address.restype = ctypes.c_size_t
    high, low, here = top(), bottom(), current()
    if not low < here <= high:
        raise RuntimeError("Inconsistent Emscripten stack bounds")
    # Importing torch.serialization alone crosses 48 KiB during compilation.
    # Leave room for that import and nested calls, plus at least six 8 KiB
    # margins for CPython to drain the trash chain when destructors return.
    floor = max(low, min(high - 256 * 1024, here - 48 * 1024))
    if floor > low:
        thread = api.PyThreadState_Get
        thread.argtypes = ()
        thread.restype = ctypes.c_void_p
        protect.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
        protect.restype = ctypes.c_int
        if protect(thread(), floor, high - floor):
            raise RuntimeError("CPython rejected the worker stack bounds")
    return high - low, high - floor


BOUNDS = install() if sys.platform == "emscripten" else None
