"""Check that the string solver grid rejects wrong certificates and derivatives."""

import pytest

from quivers.core.relations import FiniteStringBeliefPlan
from quivers.core.relations._alignment_features import _FeatureWork
from quivers.core.relations.alignment_dual import _DualAlignmentRun
from quivers.qiec import ExecutionFailure
from tests.evidence.conformance import run


def test_map_grid_detects_uncharged_independent_witnesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undercharge only independent trace verification, leaving the answer exact."""
    charge = _FeatureWork.charge

    def omit_witness(self, *, windows=0, probes=0, counts=0, witness=0):
        charge(self, windows=windows, probes=probes, counts=counts)

    monkeypatch.setattr(_FeatureWork, "charge", omit_witness)
    with pytest.raises(AssertionError, match="feature budget did not enforce"):
        run("roadmap/checked-string-budgeted-map/Q21")


def test_map_grid_rejects_suboptimal_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give both decoders a feasible common word with a false upper bound."""
    decode = _DualAlignmentRun.decode

    def agree_on_one(self, words, adjustments):
        if words["x"] is None:
            words = words | {"x": (1,)}
        return decode(self, words, adjustments)

    monkeypatch.setattr(_DualAlignmentRun, "decode", agree_on_one)
    with pytest.raises(
        ExecutionFailure, match="does not attain the independent local optimum"
    ):
        run("roadmap/checked-string-budgeted-map/Q21")


def test_finite_ep_grid_detects_a_detached_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the finite marginal and sever the original owner derivative."""
    start = FiniteStringBeliefPlan._start

    def detach(plan):
        tables, messages = start(plan)
        return tuple(table.detach() for table in tables), messages

    monkeypatch.setattr(FiniteStringBeliefPlan, "_start", detach)
    with pytest.raises(AssertionError, match="lost its live owner derivative"):
        run("roadmap/checked-string-finite-ep/Q22")
