"""The meta phase returns the module it was given, with what it changes replaced.

Every field of a module is filled, and the expansion holds each of them. The
fields are read off the model, so one added later has to be filled here too.
"""

from __future__ import annotations

import pytest

import quivers.dsl.meta.phase as phase
from quivers.dsl import parse
from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.declarations import DeductionDecl
from quivers.dsl.ast_nodes.module import (
    DeductionBound,
    ImportedCode,
    LineSpan,
    ScopeSpelling,
    Spellings,
)
from quivers.dsl.meta import expand_meta
from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import DeclaredFamilies, declared_families

from tests.dsl.deductions.test_bound_interpretations import CALCULI, SIZES

SOURCE = """family Letter : Type deriving (Eq)
    constructor P : Letter
    constructor Q : Letter

define kept() : Letter !{} =
    return P

test "a letter" =
    expect kept() == P

experiment once
    program kept
    infer sample
    seed 1
"""

DEDUCTION = """object Token : FinSet 1

deduction G : Token -> Token [start=S]
    atoms span, S, x
    rule join : span(I, K, S), span(K, J, S) |- span(I, J, S)
    lexicon
        "x" : S = x
"""


def _full_module() -> Module:
    """A module that derives an instance, with a value in every field."""
    (bound,) = (
        item for item in parse(DEDUCTION).statements if isinstance(item, DeductionDecl)
    )
    module = parse(SOURCE).with_(
        imported=ImportedCode(lines=LineSpan(first=900, last=901)),
        checking=True,
        abstract=("held",),
        specialized=("special",),
        spellings=Spellings(scopes=(ScopeSpelling(first_line=1, last_line=99),)),
        deduction_families=("K",),
        bounds=(
            DeductionBound(name="K", declaration=bound, algebra="W", carrier_name="C"),
        ),
    )
    default = Module()
    for name in Module.__field_specs__:
        assert getattr(module, name) != getattr(default, name), name
    return module


@pytest.mark.parametrize("name", Module.__field_specs__)
def test_the_expansion_holds_every_field_of_the_module(name: str) -> None:
    module = _full_module()
    expanded = expand_meta(module, module_name="m", file_path="m.qvr").module
    given, held = getattr(module, name), getattr(expanded, name)
    if name == "statements":
        names = {getattr(item, "name", "") for item in held}
        assert {"Letter", "kept"} < names
    elif isinstance(given, tuple):
        assert held[: len(given)] == given
    else:
        assert held == given


def test_a_derivation_reads_the_families_of_the_whole_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[Module] = []

    def reading(
        module: Module,
        *,
        module_name: str | None = None,
        file_path: str = "<source>",
        derived_instances: frozenset[str] = frozenset(),
        members: tuple[str, ...] = (),
    ) -> DeclaredFamilies:
        read.append(module)
        return declared_families(
            module,
            module_name=module_name,
            file_path=file_path,
            derived_instances=derived_instances,
            members=members,
        )

    monkeypatch.setattr(phase.lowering, "declared_families", reading)
    module = _full_module()
    expand_meta(module, module_name="m", file_path="m.qvr")
    assert read
    for name in Module.__field_specs__:
        if name != "statements":
            assert all(getattr(item, name) == getattr(module, name) for item in read)


def test_an_interpretation_is_refused_the_same_beside_a_deriving_clause() -> None:
    """The reason is the options, whether or not a family derives a class."""
    folding = CALCULI + SIZES.replace("size : K", "size [mapped=grown] : K")
    deriving = "\nfamily Letter : Type deriving (Eq)\n    constructor P : Letter\n"
    for source in (folding, folding + deriving):
        with pytest.raises(QiecDiagnosticError, match="takes no options") as refusal:
            check_module_language(
                interpret_source(source, loader=MappingLoader({})),
                module_name="main",
                file_path="main.qvr",
            )
        assert refusal.value.code == "qiec-interpretation"
