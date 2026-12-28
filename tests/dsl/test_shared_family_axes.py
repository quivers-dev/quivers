"""Parameters that index one axis must agree on its extent.

A family's shape signature names the axes its parameters share: a
mixture's weights, locations and scales range over one set of
components, and a sparse matrix's coordinate triple ``rows``, ``cols``,
``values`` lists one set of entries. The checker refuses parameters that
give such an axis two extents, and accepts them when the extents agree.
"""

from __future__ import annotations

import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import validate_module

MESSAGE = "incompatible or underdetermined parameter/event extents"

GMRF = """object Entry : FinSet {entries}
object Other : FinSet {other}
object One : FinSet 1

family Measurement : Type = Real

program density(rows : Int[Fin Entry], cols : Int[Fin {cols}], vals : Real[Fin Entry], m : Real[Fin 3]) : One -> Measurement
    observe w <- GaussianMarkov(loc=m, rows=rows, cols=cols, values=vals)
    return w

export density
"""

SAR = """object Entry : FinSet {entries}
object Other : FinSet {other}
object One : FinSet 1

family Measurement : Type = Real

program density(rows : Int[Fin Entry], cols : Int[Fin Entry], vals : Real[Fin {cols}], m : Real[Fin 3], seen : Bool[Fin 3]) : One -> Measurement
    observe w <- SarSeries(loc=m, rho=0.3, scale=1.0, rows=rows, cols=cols, values=vals, observed=seen, df=4.0)
    return w

export density
"""


def _lower(source: str) -> None:
    """Check a module, raising its diagnostic."""
    module = lower_flat_to_qiec(
        interpret_source(source), module_name="axes", file_path="axes.qvr"
    )
    validate_module(module)


@pytest.mark.parametrize("template", [GMRF, SAR], ids=["GaussianMarkov", "SarSeries"])
def test_matched_coordinate_triples_are_accepted(template: str) -> None:
    """A triple whose three vectors list the same entries checks."""
    _lower(template.format(entries=5, other=4, cols="Entry"))


@pytest.mark.parametrize("template", [GMRF, SAR], ids=["GaussianMarkov", "SarSeries"])
def test_coordinate_triples_of_different_lengths_are_refused(template: str) -> None:
    """A triple whose vectors list different numbers of entries is refused."""
    with pytest.raises(QiecDiagnosticError) as raised:
        _lower(template.format(entries=5, other=4, cols="Other"))
    assert raised.value.code == "qiec-program"
    assert MESSAGE in raised.value.message
