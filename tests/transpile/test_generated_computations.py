"""Transpilation recognizes generated computations by origin and exact name.

A deduction's search entry is its generated ``run`` member and a
``marginalize`` step's helper is the member its program generates for it.
Neither is recognized by how a name ends, so a computation whose name
merely ends like one is not taken for it.
"""

from __future__ import annotations

import pytest

from quivers.qiec.names import deduction_of, is_generated_by
from quivers.transpile.plan import _is_marginal_helper
from quivers.transpile.qiec_ir import host_runtime_capability_diagnostics
from tests.test_qiec_fixture_corpus import _module


@pytest.mark.parametrize(
    ("name", "parent", "members", "generated"),
    [
        ("D.run", "D", ("run",), True),
        ("lib:D.run", "D", ("run",), True),
        ("lib:D.run", "lib:D", ("run",), True),
        ("other:D.run", "lib:D", ("run",), False),
        ("D.goal.run", "D", ("run",), False),
        ("E.run", "D", ("run",), False),
        ("foo:run", "foo", ("run",), False),
        ("D.read.Outcomes", "D", ("read", "Outcomes"), True),
    ],
)
def test_a_generated_name_is_matched_exactly(
    name: str, parent: str, members: tuple[str, ...], generated: bool
) -> None:
    assert is_generated_by(name, parent, *members) is generated


def test_only_a_deduction_origin_names_its_deduction() -> None:
    assert deduction_of(("deductions", "Ambiguous")) == "Ambiguous"
    assert deduction_of(("deductions", "Ambiguous", "calls", "goal")) == "Ambiguous"
    assert deduction_of(("programs", "attach")) is None
    assert deduction_of(("deductions",)) is None


def test_only_the_generated_run_member_is_the_search_entry() -> None:
    module = _module("E")
    searched = [
        diagnostic.computation
        for diagnostic in host_runtime_capability_diagnostics(module, "pyro")
        if diagnostic.feature == "search"
    ]
    assert searched == ["Ambiguous.run"]
    # A deduction member whose last segment is ``run`` is not the entry.
    renamed = module.with_(
        computations=tuple(
            item.with_(name="Ambiguous.derive.run")
            if item.name == "Ambiguous.$derive"
            else item
            for item in module.computations
        )
    )
    searched = [
        diagnostic.computation
        for diagnostic in host_runtime_capability_diagnostics(renamed, "pyro")
        if diagnostic.feature == "search"
    ]
    assert searched == ["Ambiguous.run"]


def test_a_marginal_helper_is_recognized_by_its_origin_and_name() -> None:
    module = _module("D")
    helpers = [item for item in module.computations if _is_marginal_helper(item)]
    assert [item.name for item in helpers] == ["mixture.z_marginal"]
    helper = helpers[0]
    # The same name at another origin, or another name at its origin, is
    # not the helper.
    program = next(item for item in module.computations if item.name == "mixture")
    assert not _is_marginal_helper(helper.with_(origin=program.origin))
    assert not _is_marginal_helper(helper.with_(name="mixture.y_marginal"))
    assert not _is_marginal_helper(program.with_(name="mixture.z_marginal"))
