"""Tensor axes over records and nullary families wherever they are declared.

A family constructor's field may index a tensor by a record or by a closed
family with nullary constructors declared anywhere in the source: a record
is lowered when a type first names it, a family's constructors when an
axis first ranges over the family, and the kernel registers a family's
constructors after those of every family its fields' axes enumerate. The
lowered module and its content hashes do not depend on that order.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.dsl import _axis_elaboration
from quivers.dsl._axis_elaboration import _AxisElaboration
from quivers.dsl._row_elaboration import _RowElaboration
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import axes as axes_module
from quivers.qiec import module as module_module
from quivers.qiec import run_named
from quivers.qiec.axes import ElementTree, element_ordinal, registration_order
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.kinds import Telescope
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import AxisType, RecordType

WORLD = "record World {linguist : Bool, knows : Bool}\n"

PRIOR = """family Prior : Type
    constructor Table : Real[World] -> Prior
"""

PRIOR_USES = """define make(t : Real[World]) : Prior !{} =
    return Table(t)

define weight(p : Prior, w : World) : Real !{} =
    case p
        Table(t) =>
            return t[w]

define at(t : Real[World]) : Real !{} =
    let p <- make(t)
    let v <- weight(p, {knows = true, linguist = false})
    return v

define pick(t : Real[World]) : Real !{} =
    let p <- make(t)
    case p
        Table(u) =>
            return u[{knows = true, linguist = false}]

define total(t : Real[World]) : Real !{} =
    let p <- make(t)
    case p
        Table(u) =>
            return sum over w : World. u[w]

define table() : Real[World] !{} =
    return for w : World. select(w.knows, 1.0, 0.0) + select(w.linguist, 10.0, 0.0)
"""

R1 = PRIOR + "\n" + WORLD + "\n" + PRIOR_USES
"""A family whose constructor names a record declared after it."""

PLACE = """family Place : Type
    constructor Here : Place
    constructor There : Place
    constructor Elsewhere : Place
"""

BOX = """family Box : Type
    constructor Table : Real[Place] -> Box
"""

BOX_USES = """define unbox(t : Real[Place]) : Real !{} =
    let b = (Table(t) : Box)
    case b
        Table(u) =>
            return u[Elsewhere]

define total(t : Real[Place]) : Real !{} =
    return sum over p : Place. t[p]

define doubled(t : Real[Place]) : Real[Place] !{} =
    return for p : Place. t[p] * 2.0
"""

R2 = BOX + "\n" + PLACE + "\n" + BOX_USES
"""A family whose constructor ranges over a nullary family declared after it."""

FOUR = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
THREE = torch.tensor([5.0, 6.0, 7.0], dtype=torch.float64)


def _module(source: str) -> QiecModule:
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    return module


def _run(module: QiecModule, name: str, *arguments: torch.Tensor) -> torch.Tensor:
    value = run_named(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    return value


def test_a_family_field_indexes_a_tensor_by_a_record_declared_after_it() -> None:
    module = _module(R1)
    assert _run(module, "at", FOUR).item() == 2.0
    assert _run(module, "pick", FOUR).item() == 2.0
    assert _run(module, "total", FOUR).item() == 6.0
    assert _run(module, "table").tolist() == [0.0, 10.0, 1.0, 11.0]


def test_a_family_field_indexes_a_tensor_by_a_nullary_family_declared_after_it() -> (
    None
):
    module = _module(R2)
    assert _run(module, "unbox", THREE).item() == 7.0
    assert _run(module, "total", THREE).item() == 18.0
    assert _run(module, "doubled", THREE).tolist() == [10.0, 12.0, 14.0]


@pytest.mark.parametrize("source", [R1, R2], ids=["record", "nullary"])
def test_the_module_decodes_and_registers_in_axis_order(source: str) -> None:
    module = _module(source)
    assert loads(dumps(module)) == module
    declaration_registry(module)


@pytest.mark.parametrize(
    "source",
    [
        "family Loop : Type\n    constructor Wrap : Real[Loop] -> Loop\n",
        "family A : Type\n    constructor MkA : Real[B] -> A\n\n"
        "family B : Type\n    constructor MkB : Real[A] -> B\n",
    ],
    ids=["itself", "mutual"],
)
def test_a_family_whose_fields_index_tensors_by_itself_is_refused(source: str) -> None:
    with pytest.raises(
        QiecDiagnosticError, match=r"\[qiec-axis\].*indexes a tensor by"
    ):
        _module(source)


def test_a_record_that_names_itself_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="unknown or unsaturated type 'Loop'"):
        _module("record Loop {next : Loop}\n")


def test_registration_follows_the_axes_and_refuses_a_cycle() -> None:
    module = _module(R2)
    assert [item.name for item in module.constructors] == [
        "Table",
        "Here",
        "There",
        "Elsewhere",
    ]
    ordered = registration_order(module.families, module.constructors)
    assert [item.name for item in ordered] == ["Here", "There", "Elsewhere", "Table"]
    table, here, *rest = module.constructors
    # Here given Table's field, a tensor over Place: Place's constructors
    # would have to be registered before themselves.
    looping = table.with_(id=here.id, family=here.family, name="Here")
    with pytest.raises(axes_module.FiniteAxisError, match="Place cannot index"):
        registration_order(module.families, (table, looping, *rest))


def test_reverting_to_declaration_order_breaks_both_repros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order fix is what makes R1 and R2 elaborate and register."""

    def stored_only(
        self: _RowElaboration, name: str
    ) -> tuple[Telescope, RecordType] | None:
        return self.record_types.get(name)

    def no_walk(
        self: _AxisElaboration, axis: AxisType, visiting: frozenset[str]
    ) -> None:
        return None

    def given_order(
        families: tuple[FamilyDecl, ...], constructors: tuple[ConstructorDecl, ...]
    ) -> tuple[ConstructorDecl, ...]:
        return tuple(constructors)

    with monkeypatch.context() as patch:
        patch.setattr(_RowElaboration, "_record_named", stored_only)
        with pytest.raises(
            QiecDiagnosticError, match="unknown or unsaturated type 'World'"
        ):
            _module(R1)
    with monkeypatch.context() as patch:
        patch.setattr(_AxisElaboration, "_declare_enumerated_families", no_walk)
        with pytest.raises(KeyError):
            _module(R2)
    module = _module(R2)
    with monkeypatch.context() as patch:
        patch.setattr(module_module, "registration_order", given_order)
        with pytest.raises(KeyError):
            declaration_registry(module)


def test_permuting_a_record_axis_enumeration_changes_a_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selection reads the canonical layout: knows varies slowest."""
    assert _run(_module(R1), "pick", FOUR).item() == 2.0

    def reversed_ordinal(
        axis: AxisType, tree: ElementTree, registry: KernelRegistry
    ) -> int:
        count = axes_module.axis_cardinality(axis, registry)
        return count - 1 - element_ordinal(axis, tree, registry)

    monkeypatch.setattr(_axis_elaboration, "element_ordinal", reversed_ordinal)
    assert _run(_module(R1), "pick", FOUR).item() == 1.0


def _hashes(source: str) -> dict[tuple[str, str], str]:
    return {
        (item.kind, item.name): item.hash
        for item in module_hashes(_module(source)).declarations
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (WORLD + "\n" + PRIOR + "\n" + PRIOR_USES, R1),
        (PLACE + "\n" + BOX + "\n" + BOX_USES, R2),
    ],
    ids=["record", "nullary"],
)
def test_source_order_does_not_change_any_hash(before: str, after: str) -> None:
    assert _hashes(before) == _hashes(after)
    assert module_hashes(_module(before)).module == module_hashes(_module(after)).module


def test_an_unrelated_declaration_naming_the_record_first_changes_no_hash() -> None:
    peek = "define peek(w : World) : Bool !{} =\n    return w.knows\n\n"
    plain = _hashes(R1)
    named_first = _hashes(peek + R1)
    assert named_first[("family", "Prior")] == plain[("family", "Prior")]
    assert {key: named_first[key] for key in plain} == plain
    lead = "define lead(t : Real[Place]) : Real !{} =\n    return t[Here]\n\n"
    boxes = _hashes(R2)
    assert {key: _hashes(lead + R2)[key] for key in boxes} == boxes
