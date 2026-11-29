"""Migration follows the resolved family identity and retains source trivia."""

import math

import pytest
import torch

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.family_catalog import FamilyCatalog
from quivers.qiec import EvaluationError, Evaluator, RuntimeDistribution, run_named
from quivers.qiec.families import FAMILIES, FamilyParameter


def test_migrate_nested_law_values_preserves_crlf_comments_and_ordinary_calls():
    source = b"""\
define Normal(x : Real) : Real !{} =
    return x + 1.0
define caller() : Real !{} =
    Normal(0.25)
define law() : Sampleable[Tensor[Real]([2])] !{} =
    return Independent(#{ keep }# Normal([0.0, 0.3], 0.8), 1)
""".replace(b"\n", b"\r\n")
    replacement = (
        b"Independent(#{ keep }# base=Normal(loc=[0.0, 0.3], scale=0.8), "
        b"reinterpreted_batch_ndims=1)"
    )
    expected = source.replace(
        b"Independent(#{ keep }# Normal([0.0, 0.3], 0.8), 1)", replacement
    )
    migrate = compose_migration("v0.71.0", "HEAD")
    assert migrate(source) == expected
    assert migrate(expected) == expected
    assert lower_qvr_to_qiec(parse(expected)).computations[1].body.name == "Normal"
    with pytest.raises(QiecDiagnosticError, match="schema of named arguments"):
        lower_qvr_to_qiec(parse(source))


def test_migrate_a_mixed_file_keeps_the_first_partial_error():
    source = b"""\
define named() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)
define partial() : Sampleable[Real] !{} =
    return Normal(log(-1.0), sqrt(-2.0))
"""
    migrate = compose_migration("v0.71.0", "HEAD")
    expected = source.replace(
        b"Normal(log(-1.0), sqrt(-2.0))", b"Normal(loc=log(-1.0), scale=sqrt(-2.0))"
    )
    assert migrate(source) == expected
    module = lower_qvr_to_qiec(parse(expected))
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(module.computations[1].body)


def test_migrate_an_unresolved_custom_family_reports_the_source_position():
    source = b"""\
define law() : Sampleable[Real] !{} =
    return UserNormal(0.0, 1.0)
"""
    migrate = compose_migration("v0.71.0", "HEAD")
    with pytest.raises(MigrationError, match=r"2:11: .*'UserNormal'.*catalog"):
        migrate(source)


def test_migration_does_not_elaborate_unrelated_native_only_programs():
    source = """\
object Out : Real 1
program native : Out -> Out
    let a = [1.0, 2.0]
    let radius = a.norm()
    let y = exp(radius)
    return y
export native
"""
    with pytest.raises(QiecDiagnosticError, match="let:chart"):
        lower_qvr_to_qiec(parse(source))
    native = loads(source)
    result = native.morphism.rsample(torch.zeros(1, 1))
    assert float(result) == pytest.approx(math.exp(math.sqrt(5.0)))
    migrate = compose_migration("v0.71.0", "HEAD")
    assert migrate(source.encode()) == source.encode()


def test_checked_family_precedes_a_same_name_macro_inside_one_law():
    source = b"""\
define law() : Sampleable[Real] !{} =
    let Normal = z -> z + 1.0
    return Normalize(Restrict(Normal(0.0, 1.0), -1.0, 1.0))
"""
    expected = source.replace(
        b"Normalize(Restrict(Normal(0.0, 1.0), -1.0, 1.0))",
        b"Normalize(base=Restrict(base=Normal(loc=0.0, scale=1.0), low=-1.0, high=1.0))",
    )
    assert compose_migration("v0.71.0", "HEAD")(source) == expected
    module = lower_qvr_to_qiec(parse(expected))
    assert Evaluator().evaluate(module.computations[0].body).log_mass() == 0.0


def test_migration_refuses_ambiguous_program_shadowing():
    source = b"""\
object Out : Real 1
program native : Out -> Out
    let Normal = z -> z + 1.0
    let y = Normal(1.0)
    return y
export native
"""
    with pytest.raises(MigrationError, match=r"4:12: .*'Normal'.*ambiguous"):
        compose_migration("v0.71.0", "HEAD")(source)


def test_migration_leaves_a_learned_morphism_call_in_its_program_namespace():
    source = b"""\
object Features : Real 2
object Out : Real 1
morphism Normal : Features -> Out [role=function]
program p : Features -> Out
    let y = Normal(x)
    return y
export p
"""
    assert compose_migration("v0.71.0", "HEAD")(source) == source
    assert lower_qvr_to_qiec(parse(source)).entries[0].name == "p"


def test_custom_truncate_value_cannot_be_migrated_as_a_model_step_alias():
    family = FAMILIES["Normal"].with_(
        name="Truncate",
        parameters=(
            FamilyParameter(name="base", constraint="real", rank=0),
            FamilyParameter(name="low", constraint="positive", rank=0),
        ),
        targets={},
    )
    catalog = FamilyCatalog().with_family(
        family, lambda args: torch.distributions.Normal(args["base"], args["low"])
    )
    source = b"""\
define law() : Sampleable[Real] !{} =
    return Truncate(0.0, 1.0)
"""
    with pytest.raises(MigrationError, match=r"2:11: .*'Truncate'.*catalog"):
        compose_migration("v0.71.0", "HEAD")(source)
    named = source.replace(b"Truncate(0.0, 1.0)", b"Truncate(base=0.0, low=1.0)")
    module = lower_qvr_to_qiec(parse(named), families=catalog)
    assert module.computations[0].body.value.name == "Truncate"


def test_migration_keeps_the_law_value_in_a_handler_installation():
    source = b"""\
effect Reader
    read_law : Unit -> Sampleable[Real]
instance reader : Reader
handler selected for Reader : Sampleable[Real] -> Sampleable[Real] with (law : Sampleable[Real]) [coverage=total, forwards=none, implementation=authored]
    read_law resumes 1 =>
        resume(law)
define supplied() : Sampleable[Real] !{} =
    handle reader with selected(Normal(0.0, 1.0)) in
        perform reader.read_law()
"""
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    assert migrated == source.replace(
        b"Normal(0.0, 1.0)", b"Normal(loc=0.0, scale=1.0)"
    )
    result = run_named(lower_qvr_to_qiec(parse(migrated)), "supplied")
    assert isinstance(result.value, RuntimeDistribution)
    assert float(result.value.log_prob(0.0)) == pytest.approx(
        -0.5 * math.log(2.0 * math.pi)
    )
