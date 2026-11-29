"""Preserve model operations and their authorities through the syntax cutover."""

from __future__ import annotations

import math

import pytest
import torch

from quivers.cli.migrations import MigrationError, compose_migration
from quivers.cli.migrations.named_law_values_to_model_binds import migrate
from quivers.dsl import CompileError, ParseError, parse
from quivers.dsl.compiler import Compiler
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.family_catalog import FamilyCatalog
from quivers.qiec import RANDOM_SAMPLE, SCORE_ADD, run_program
from quivers.qiec.families import FAMILIES
from quivers.qiec.program_runtime import program_entry


_SCORING_FORMAL = b"""\
# Before the declarations: \xce\xbb, sample and apply stay in this comment.
object Subj : FinSet 1
object Out : Real 1
program scored : Subj -> Out
    sample z <- Normal(loc=0.0, scale=1.0)
    score lp = -(z * z)
    return z
program prior[formal : Mor[Subj, Out]] : Subj -> Out
    sample z <- formal
    return z
program p : Subj -> Out
    sample z <- prior[scored]()
    return z
export p
"""

_PURE_RECIPE = b"""\
object A : Real 1
morphism f : A -> A [role=function]
morphism g : A -> A [role=function]
define pair = (f >> g)
define alias = pair
program pure : A -> A
    sample y <- alias(x)
    return y
export pure
"""

_LAW_COLLISION = b"""\
object A : Real 1
morphism Special : A -> A [role=kernel] ~ Normal(loc=0.0, scale=1.0)
program p : A -> A
    sample y <- Special(loc=0.0, scale=1.0)
    return y
export p
"""


def test_morphism_formal_migration_preserves_a_scored_actual_program() -> None:
    source = _SCORING_FORMAL.replace(b"\n", b"\r\n")
    expected = (
        source.replace(b"sample z <- Normal", b"let z <- sample Normal")
        .replace(b"sample z <- formal", b"let z <- apply formal")
        .replace(b"sample z <- prior", b"let z <- program prior")
    )
    assert compose_migration("v0.71.0", "HEAD")(source) == expected
    with pytest.raises(ParseError):
        parse(source)
    ast = parse(expected)
    assert "let z <- apply formal" in module_to_source(ast)
    checked = lower_qvr_to_qiec(ast)
    (site,) = program_entry(checked, "p").sites
    assert (site.name, site.kind, site.family) == ("z", "sample", "Normal")
    assert program_entry(checked, "p").parameters == ()
    result = run_program(checked, "p", data={}, sites={"z": 0.25})
    assert float(result.value) == 0.25
    assert float(result.log_joint) == pytest.approx(
        -1.5 * 0.25**2 - 0.5 * math.log(2.0 * math.pi)
    )
    requests = [
        (event.detail["operation"], event.detail["address"])
        for event in result.result.trace
        if event.event == "operation.requested"
    ]
    (draw_address,) = tuple(
        address for operation, address in requests if operation == str(RANDOM_SAMPLE)
    )
    latent_density, factor = (
        address for operation, address in requests if operation == str(SCORE_ADD)
    )
    assert len({draw_address[0], latent_density[0], factor[0]}) == 3
    assert draw_address[1] == latent_density[1] == factor[1] == (("call", "p#1"),)
    classic = Compiler(ast).compile().morphism
    reference = torch.zeros((1, 1), dtype=torch.float64)
    native_joint = classic.log_joint(reference, {"z": torch.tensor(0.25)})
    assert float(native_joint.sum()) == pytest.approx(float(result.log_joint))


def test_static_recipe_apply_has_no_sample_or_score_sites() -> None:
    revised = migrate(_PURE_RECIPE)
    assert b"let y <- apply alias(x)" in revised
    checked = lower_qvr_to_qiec(parse(revised))
    entry = program_entry(checked, "pure")
    assert entry.sites == ()
    computation = next(item for item in checked.computations if item.name == "pure")
    assert computation.type.effects.entries == ()
    result = run_program(
        checked, "pure", data={"a": (2.0,), "f": 3.0, "g": 4.0}, sites={}
    )
    assert float(result.value) == 7.0
    assert float(result.log_joint) == 0.0
    assert all(event.event != "operation.requested" for event in result.result.trace)


@pytest.mark.parametrize("operation", ["sample", "program"])
def test_static_recipe_rejects_the_wrong_operation_in_both_compilers(
    operation: str,
) -> None:
    ast = parse(
        migrate(_PURE_RECIPE).replace(b"apply alias", f"{operation} alias".encode())
    )
    with pytest.raises(QiecDiagnosticError, match="requires `<- apply`"):
        lower_qvr_to_qiec(ast)
    with pytest.raises(CompileError, match="requires `<- apply`"):
        Compiler(ast).compile()


def test_catalog_lookup_is_preserved_and_unknown_external_laws_are_located() -> None:
    catalog = FamilyCatalog().with_family(
        FAMILIES["Normal"].with_(name="Special", targets={}),
        lambda p: torch.distributions.Normal(p["loc"], p["scale"]),
    )
    source = parse(migrate(_LAW_COLLISION))
    default = program_entry(lower_qvr_to_qiec(source), "p").sites
    custom = program_entry(lower_qvr_to_qiec(source, families=catalog), "p").sites
    assert [(site.name, site.family) for site in default] == [("y", "Normal")]
    assert [(site.name, site.family) for site in custom] == [("y", "Special")]

    external = _LAW_COLLISION.replace(
        b"morphism Special : A -> A [role=kernel] ~ Normal(loc=0.0, scale=1.0)\n", b""
    )
    with pytest.raises(MigrationError, match=r"3:17: .*'Special'.*catalog"):
        migrate(external)
    revised = migrate(external, external_families=frozenset(catalog))
    assert b"let y <- sample Special(" in revised
    entry = program_entry(lower_qvr_to_qiec(parse(revised), families=catalog), "p")
    assert [(site.name, site.family) for site in entry.sites] == [("y", "Special")]
