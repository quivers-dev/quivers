"""The slowdown each parity case may show against its reference.

A case passes when the median time of its QVR program is at most ``factor``
times the median time of its reference. The factor of every case and mode is
:data:`PARITY` unless :data:`ABOVE_PARITY` names it. An entry there is a known
gap between the compiled path and direct PyTorch: it records the ratio that
was measured when the entry was written and why the gap exists, and the work
that closes the gap lowers the entry's factor or removes the entry. An entry
is never added to make a failing case pass without saying why.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

import didactic.api as dx

PARITY = 1.2
"""The factor of every case and mode that :data:`ABOVE_PARITY` does not name."""

MODES = ("forward", "backward")
"""What a case times: the computation alone, or the computation and its gradient."""

KEY = re.compile(r"^(?P<case>[a-z][a-z0-9_]*):(?P<mode>forward|backward)$")
"""How an entry of :data:`ABOVE_PARITY` names a case and a mode."""


class Allowance(dx.Model):
    """A factor above parity for one case and mode.

    Attributes
    ----------
    factor : float
        The largest ratio of the QVR median to the reference median that
        passes: the measured ratio with at most half of it again as room for
        the variation between machines.
    measured : float
        The ratio measured when the entry was written, on the machine its
        reason names.
    reason : str
        Why the compiled path is slower than the reference, and which work
        closes the gap.
    """

    factor: float
    measured: float
    reason: str


_UNROLLED_FOLD = (
    "QIEC elaborates `fold` at its fixed extent, one application of the body "
    "per step, so the compiled program walks a term of 10^4 steps where the "
    "reference runs one Python loop over tensor operations; loop-lowered "
    "iteration replaces the unrolled term with a compiled loop and removes "
    "this entry. Measured on an Apple M-series laptop under load, one thread."
)

_PER_CALL_EVALUATION = (
    "Each call of `log_joint` runs the program's steps through the QIEC "
    "evaluator, which builds and validates thousands of didactic values per "
    "call (`ValueModel.__init__`, `_validate_recursive_fields`, `_dispatch`) "
    "and checks the family's argument constraints, a few milliseconds of "
    "Python around kernels that take about one; a compiled path that "
    "elaborates once and calls the kernels directly removes this entry. "
    "Measured on an Apple M-series laptop under load, one thread."
)

ABOVE_PARITY: Mapping[str, Allowance] = MappingProxyType(
    {
        "mvn_cholesky_density:forward": Allowance(
            factor=7.0, measured=4.7, reason=_PER_CALL_EVALUATION
        ),
        "mvn_cholesky_density:backward": Allowance(
            factor=3.0, measured=2.0, reason=_PER_CALL_EVALUATION
        ),
        "matmul_regression_density:forward": Allowance(
            factor=11.0, measured=7.6, reason=_PER_CALL_EVALUATION
        ),
        "matmul_regression_density:backward": Allowance(
            factor=3.5, measured=2.4, reason=_PER_CALL_EVALUATION
        ),
        "hmm_forward_fold:forward": Allowance(
            factor=15.0, measured=10.4, reason=_UNROLLED_FOLD
        ),
        "hmm_forward_fold:backward": Allowance(
            factor=9.0, measured=6.0, reason=_UNROLLED_FOLD
        ),
    }
)
"""Known gaps, by ``case:mode``."""


def factor_of(case: str, mode: str) -> float:
    """The factor one case and mode may show.

    Parameters
    ----------
    case : str
        The case's name.
    mode : str
        ``forward`` or ``backward``.

    Returns
    -------
    float
        The factor of its entry in :data:`ABOVE_PARITY`, else :data:`PARITY`.

    Raises
    ------
    ValueError
        If ``mode`` is neither ``forward`` nor ``backward``.
    """
    if mode not in MODES:
        raise ValueError(f"a parity mode is one of {MODES}, not {mode!r}")
    allowance = ABOVE_PARITY.get(f"{case}:{mode}")
    return PARITY if allowance is None else allowance.factor
