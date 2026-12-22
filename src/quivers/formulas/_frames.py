"""Convert formula inputs at the boundary with formulae."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import narwhals as nw

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame
    import pandas as pd


def pandas_frame(data: IntoDataFrame) -> pd.DataFrame:
    """Keep native conversions, including the index of a pandas frame."""
    frame = nw.from_native(data, eager_only=True)
    # On wasm32, Polars 1.33.1 overflows its allocation in DataFrame.to_pandas.
    # Arrow IPC preserves the source schema without passing C data pointers.
    if sys.platform == "emscripten" and frame.implementation.is_polars():
        import pyarrow.ipc as ipc

        with ipc.open_file(frame.to_native().write_ipc(None)) as reader:
            return reader.read_all().to_pandas()
    return frame.to_pandas()
