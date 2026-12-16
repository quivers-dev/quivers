"""Run each ODE and SDE test with a binary64 default."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def binary64() -> Iterator[None]:
    """Set the default dtype for one test and restore it afterwards.

    Yields
    ------
    None
        Control while the test uses binary64.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
