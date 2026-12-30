"""Migration follows the resolved family identity and retains source trivia."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.family_catalog import FamilyCatalog
from quivers.qiec import (
    EvaluationError,
    Evaluator,
    RuntimeDistribution,
    dumps,
    run_named,
)
from quivers.qiec.elimination import nodes
from quivers.qiec.families import FAMILIES, FamilyParameter
from quivers.qiec.serialization import FINGERPRINT_FORMAT, QIEC_WIRE_FORMAT
from quivers.qiec.terms import DistributionValue, Ordinal, SiteValue
from quivers.qiec.types import render_static


_PREDECESSOR_CASES = json.loads(
    (Path(__file__).parents[1] / "fixtures/v0_71_0_checked_laws.json").read_text()
)["cases"]


def _at_head(source: bytes) -> bytes:
    """Released source as the release hop respells its tensor types.

    Parameters
    ----------
    source : bytes
        Source whose only tensor type is ``Tensor[Real]([2])``.

    Returns
    -------
    bytes
        The source with that type written ``Real[Fin 2]``.
    """
    return source.replace(b"Tensor[Real]([2])", b"Real[Fin 2]")


def _without_source_positions(node):
    if isinstance(node, list):
        return [_without_source_positions(child) for child in node]
    if isinstance(node, dict):
        if node.get("$type") == "identifiers.SourceOrigin":
            node = dict(
                node,
                fields=[
                    field
                    for field in node["fields"]
                    if field["name"] not in {"line", "column"}
                ],
            )
        return {key: _without_source_positions(child) for key, child in node.items()}
    return node


@pytest.mark.parametrize("name", sorted(_PREDECESSOR_CASES))
def test_migrated_law_values_have_the_verified_v3_encoding(name):
    """Preserve the v3 encodings audited against the frozen v2 corpus.

    The cross-version comparison accounted for the ABI change, nominal ID
    derivation, effect-row order, generated member names, the added source
    structures, and empty computation predicates; for the identity of a
    generated handler, which its declaring module gives; for an index of a
    draw argument, held as the expression a `let` holds; and for an
    observed mixture, a measure whose mass the step divides out.
    The codomain of the Gaussian formula is the space of its response, which
    its declaration's structure alone records. The cell of the HMM divides
    the rows it reads from its caller by their sums, as its release did.
    It also accounted for the finite classes of the HMM and LDA with the
    explicit integers that index their rows, and for the observation site in
    the structural path of the Gaussian mixture's law, all of which
    `test_migrated_laws_have_the_classes_their_sources_declare` states. The
    v2 digests still identify the original outputs of the pinned predecessor
    checker.
    """
    case = _PREDECESSOR_CASES[name]
    migrated = compose_migration("v0.71.0", "HEAD")(case["source"].encode())
    checked = lower_qvr_to_qiec(parse(migrated), module_name=name)
    wire = _without_source_positions(json.loads(dumps(checked)))
    assert wire["$schema"] == QIEC_WIRE_FORMAT
    wire["$schema"] = FINGERPRINT_FORMAT
    encoded = json.dumps(wire, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == case["migrated_v3_sha256"]


@pytest.mark.parametrize(
    ("name", "drawn", "read"),
    [
        (
            "hmm",
            {
                "z": "Fin 2",
                "initial_row": "Real[Fin 2]",
                "transition_rows": "Real[Fin 2, Fin 2]",
                "emission_rows": "Real[Fin 2, Fin 4]",
            },
            {"Fin 2"},
        ),
        (
            "lda",
            {
                "z": "(Fin 3)[Fin 1000]",
                "theta": "Real[Fin 20, Fin 3]",
                "phi": "Real[Fin 3, Fin 50]",
            },
            {"Fin 3"},
        ),
        (
            "mixture_model",
            {"probs": "Real[Fin 3]", "mu": "Real[Fin 3]", "sigma": "Real[Fin 3]"},
            set(),
        ),
    ],
)
def test_migrated_laws_have_the_classes_their_sources_declare(name, drawn, read):
    """Read each site's type off the sizes that the source's objects have.

    A class is an element of its finite object, and only an ordinal turns it
    into the integer that selects a row.
    """
    source = _PREDECESSOR_CASES[name]["source"].encode()
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    module = lower_qvr_to_qiec(parse(migrated), module_name=name)
    found = list(nodes(module.computations))
    assert {
        item.label: render_static(item.result_type)
        for item in found
        if isinstance(item, SiteValue)
    } == {site: f"Site[{type_}]" for site, type_ in drawn.items()}
    assert {
        render_static(item.axis) for item in found if isinstance(item, Ordinal)
    } == read
    observed = {
        parameter.name: render_static(parameter.type)
        for entry in module.entries
        for parameter in entry.parameters
        if parameter.role == "observation" or parameter.name == "symbol"
    }
    assert (
        observed
        == {
            "hmm": {"symbol": "(Fin 4)[Fin symbol_extent]"},
            "lda": {"w": "(Fin 50)[Fin 1000]"},
            "mixture_model": {"r": "Real[Fin 200]"},
        }[name]
    )
    paths = [
        item.origin.structural_path
        for item in found
        if isinstance(item, DistributionValue) and item.name == "MixtureNormal"
    ]
    assert paths == (
        [("programs", "gmm", "sites", "r", "nested", "MixtureNormal")]
        if name == "mixture_model"
        else []
    )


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
    expected = _at_head(
        source.replace(
            b"Independent(#{ keep }# Normal([0.0, 0.3], 0.8), 1)", replacement
        )
    )
    migrate = compose_migration("v0.71.0", "HEAD")
    assert migrate(source) == expected
    assert lower_qvr_to_qiec(parse(expected)).computations[1].body.name == "Normal"
    with pytest.raises(QiecDiagnosticError, match="schema of named arguments"):
        lower_qvr_to_qiec(parse(_at_head(source)))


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


def test_a_scalar_program_binding_does_not_shadow_a_law_callee():
    source = b"""\
object Row : FinSet 1
program main : Row -> Real 1
    let Normal = 3.0
    let density = log_prob(Normal(0.0, 1.0), 0.0)
    return Normal
export main
"""
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    assert migrated == source.replace(
        b"Normal(0.0, 1.0)", b"Normal(loc=0.0, scale=1.0)"
    )
    assert float(loads(migrated).morphism.rsample(torch.zeros(1, 1))) == 3.0


@pytest.mark.parametrize("stored", [False, True])
def test_traverse_calls_a_same_name_computation_and_still_migrates_its_operand(stored):
    source = b"""\
define Normal(x : Real, law : Sampleable[Real]) : Real !{} =
    return x + 3.0
define mapped() : Tensor[Real]([2]) !{} =
    let values <- traverse([1.0, 2.0], (x -> (Normal(x, Normal(0.0, 1.0)))))
    return values
"""
    if stored:
        source = source.replace(
            b"    let values <- traverse([1.0, 2.0], (x -> (Normal(x, Normal(0.0, 1.0)))))",
            b"    let callback = (x -> (Normal(x, Normal(0.0, 1.0))))\n"
            b"    let values <- traverse([1.0, 2.0], callback)",
        )
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    assert migrated == _at_head(
        source.replace(b"Normal(0.0, 1.0)", b"Normal(loc=0.0, scale=1.0)")
    )
    assert run_named(lower_qvr_to_qiec(parse(migrated)), "mapped").value.tolist() == [
        4.0,
        5.0,
    ]


def test_traverse_refuses_to_relabel_a_callback_shared_with_a_value_call():
    source = b"""\
define Normal(x : Real, y : Real) : Real !{} =
    return x + y
define mixed() : LogWeight !{} =
    let callback = x -> Normal(x, 3.0)
    let values <- traverse([1.0, 2.0], callback)
    return log_prob(callback(1.0), 0.0)
"""
    with pytest.raises(
        MigrationError, match=r"4:24: .*'Normal'.*shared traverse callback"
    ):
        compose_migration("v0.71.0", "HEAD")(source)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            b"    let values = map([1.0, 2.0], callback -> callback + 1.0)\n"
            b"    return walked + values\n",
            [6.0, 8.0],
        ),
        (
            b"    let values = factor callback : Axis in real(callback)\n"
            b"    return walked + values\n",
            [4.0, 6.0],
        ),
        (
            b"    let callback = 2.0\n    return walked + [callback, callback]\n",
            [6.0, 7.0],
        ),
        (
            b"    let callback <- constant()\n    return walked + [callback, callback]\n",
            [6.0, 7.0],
        ),
    ],
)
def test_traverse_macro_and_same_spelled_values_have_separate_meanings(body, expected):
    source = (
        b"""\
object Axis : FinSet 2
define Normal(x : Real, y : Real) : Real !{} =
    return x + y
define constant() : Real !{} =
    return 2.0
define reviewed() : Tensor[Real]([2]) !{} =
    let callback = x -> Normal(x, 3.0)
    let walked <- traverse([1.0, 2.0], callback)
"""
        + body
    )
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    assert migrated == _at_head(source)
    module = lower_qvr_to_qiec(parse(migrated))
    assert run_named(module, "reviewed").value.tolist() == expected


@pytest.mark.parametrize(
    "value_use",
    [
        b"map([1.0, 2.0], (callback))",
        b"map([1.0, 2.0], callback -> weight_value(log_prob(callback(callback), 0.0)))",
    ],
)
def test_traverse_still_refuses_callable_uses_in_value_positions(value_use):
    source = (
        b"""\
define Normal(x : Real, y : Real) : Real !{} =
    return x + y
define shared() : Tensor[Real]([2]) !{} =
    let callback = x -> Normal(x, 3.0)
    let walked <- traverse([1.0, 2.0], callback)
    let values = """
        + value_use
        + b"\n    return walked\n"
    )
    with pytest.raises(
        MigrationError, match=r"4:24: .*'Normal'.*shared traverse callback"
    ):
        compose_migration("v0.71.0", "HEAD")(source)


def test_a_checked_family_call_does_not_use_a_same_spelled_traverse_macro():
    source = b"""\
define Normal(x : Real, y : Real) : Real !{} =
    return x + y
define separate() : Tensor[Real]([2]) !{} =
    let Normal = x -> Normal(x, 3.0)
    let walked <- traverse([1.0, 2.0], Normal)
    let log_density = weight_value(log_prob(Normal(0.0, 1.0), 0.0))
    return walked + log_density
"""
    migrated = compose_migration("v0.71.0", "HEAD")(source)
    assert migrated == _at_head(
        source.replace(b"Normal(0.0, 1.0)", b"Normal(loc=0.0, scale=1.0)")
    )
    module = lower_qvr_to_qiec(parse(migrated))
    log_density = -0.5 * math.log(2.0 * math.pi)
    assert run_named(module, "separate").value.tolist() == pytest.approx(
        [4.0 + log_density, 5.0 + log_density]
    )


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
    ).replace(b"read_law : Unit -> Sampleable[Real]", b"read_law : Sampleable[Real]")
    result = run_named(lower_qvr_to_qiec(parse(migrated)), "supplied")
    assert isinstance(result.value, RuntimeDistribution)
    assert float(result.value.log_prob(0.0)) == pytest.approx(
        -0.5 * math.log(2.0 * math.pi)
    )
