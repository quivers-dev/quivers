"""Run the special-function tests in binary64."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def binary64() -> Iterator[None]:
    """Make float64 the default dtype for the duration of a test.

    Yields
    ------
    None
        Control, with the default dtype restored afterwards.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)
