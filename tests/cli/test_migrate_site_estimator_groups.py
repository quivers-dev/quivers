"""Keep lexical ownership and ordered policies across the estimator cutover."""

import json
from pathlib import Path

import pytest

from tests.qiec._encoding_digest import encoding_digest
from quivers.cli.migrations import compose_migration
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import QiecSiteEstimatorsDecl
from quivers.dsl.emit import module_to_source
from quivers.qiec import QIEC_WIRE_FORMAT, dumps


def _migrate(source: bytes) -> bytes:
    return compose_migration("explicit-model-bindings", "HEAD")(source)


def _regroup(source: bytes) -> bytes:
    """Migrate a source past the estimator cutover to the last release.

    The laws of these sources name computations the sources do not declare.
    A later hop reads whether each law holds from the checked program, which
    such a source has none of, so they stop at the release before it.
    """
    return compose_migration("explicit-model-bindings", "v0.97.0")(source)


def test_migrated_policies_keep_the_verified_v3_module_and_order():
    """Check the v3 wire audited against the frozen predecessor output."""
    fixture = (
        Path(__file__).parents[1]
        / "fixtures/explicit_model_bindings_site_policies.json"
    )
    corpus = json.loads(fixture.read_text())
    migrated = _migrate(corpus["source"].encode())
    module = parse(migrated)
    compiler = Compiler(module, module_name=corpus["module_name"])
    checked = compiler.qiec_module
    assert checked is not None
    wire = dumps(checked)
    assert json.loads(wire)["$schema"] == QIEC_WIRE_FORMAT
    assert encoding_digest(checked) == corpus["migrated_v3_wire_sha256"]
    policies = compiler.authored_site_estimators("objective")
    assert [encoding_digest(policy) for policy in policies] == corpus[
        "ordered_policy_v3_wire_sha256"
    ]
    (owner,) = [
        row for row in module.statements if isinstance(row, QiecSiteEstimatorsDecl)
    ]
    assert owner.computation == "objective"
    assert [row.name for row in owner.estimators] == [
        "gaussian",
        "sum_a",
        "score_b",
        "weak_c",
    ]
    emitted = module_to_source(module)
    assert module_to_source(parse(emitted)) == emitted
    assert _migrate(migrated) == migrated


def test_released_source_crosses_the_three_syntax_hops():
    source = b"""\
object Out : Real 1
instance random : Random

define toss(p : Real) : Bool !{random} =
    perform random.sample[Bool](site("coin"), Bernoulli(p))

effect_law coin_gradient [computation=toss, site="coin", estimator=score]

program normal : Out -> Out
    sample value <- Normal(loc=0.0, scale=1.0)
    return value
export normal
"""
    target = compose_migration("v0.71.0", "HEAD")(source)
    assert target == (
        source.replace(b"Bernoulli(p)", b"Bernoulli(probs=p)")
        .replace(
            b'effect_law coin_gradient [computation=toss, site="coin", estimator=score]',
            b'effect_law for toss\n    estimator coin_gradient at "coin" = score',
        )
        .replace(b"sample value <- Normal", b"let value <- sample Normal")
    )
    compiler = Compiler(parse(target), module_name="three-syntax-hops")
    (policy,) = compiler.authored_site_estimators("toss")
    assert policy.estimator == "score"
    assert compiler.qiec_module.entries[0].name == "normal"


def test_other_effect_laws_and_contextual_names_are_preserved():
    source = b"""\
effect_law for [instance=reader, operations=[get], left=read1, right=read2, handlers=[handler1], method=rational]
effect_law witness [interchange=[left, right]]
effect_law checkpoint [primal=iterate, checkpoint=advance]
effect_law implicit [primal=solution, residual=residual]
effect_law derivative [primal=solution, jvp=advance, vjp=[pull, pull]]
effect_law completion [completion=trial, sites=["left", "right"], probabilities=[0.5, 0.5]]
"""
    target = _regroup(source)
    assert target == source.replace(b"effect_law for [", b"effect_law for_ [")
    assert [(type(item).__name__, item.name) for item in parse(target).statements] == [
        ("QiecEffectLawDecl", "for_"),
        ("QiecHandlerInterchangeDecl", "witness"),
        ("QiecCheckpointDerivativeDecl", "checkpoint"),
        ("QiecImplicitDerivativeDecl", "implicit"),
        ("QiecRationalDerivativeDecl", "derivative"),
        ("QiecBernoulliCompletionDecl", "completion"),
    ]
    grouped_source = b'effect_law for for\n    estimator at at "coin" = score\n'
    grouped = parse(_regroup(grouped_source))
    assert grouped.statements[0].computation == "for_"
    assert grouped.statements[0].estimators[0].name == "at"
    assert module_to_source(parse(module_to_source(grouped))) == module_to_source(
        grouped
    )


def test_comments_docs_mixed_source_escapes_and_unterminated_crlf():
    source = (
        b"#! First policy.\r\n"
        b'effect_law first [site="coin", #{ inline }# estimator=score, computation=objective]\r\n'
        b'effect_law second [computation=objective, site="other", estimator=enumerate]\r\n'
        b"effect_law for [primal=f, jvp=g]\r\n"
        b"#! Separate documented policy.\r\n"
        b'effect_law third [computation=objective, site="quoted \\" label", estimator=measure]\r\n'
        b'effect_law for sibling\r\n    estimator policy at "seen" = score\r\n'
        b'effect_law final [computation=objective, site="final", estimator=reparam]'
    )
    target = _regroup(source)
    assert not target.endswith(b"\n")
    assert target.count(b"\n") == target.count(b"\r\n")
    assert b"    #{ inline }#\r\n" in target
    assert b"#! First policy.\r\neffect_law for objective\r\n" in target
    assert b"#! Separate documented policy.\r\neffect_law for objective\r\n" in target
    assert b"effect_law for_ [primal=f, jvp=g]\r\n" in target
    assert b'    estimator third at "quoted \\" label" = measure' in target
    groups = [
        item
        for item in parse(target).statements
        if isinstance(item, QiecSiteEstimatorsDecl)
    ]
    assert [len(group.estimators) for group in groups] == [2, 1, 1, 1]
    assert _regroup(target) == target


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("inside_options", [False, True])
def test_line_comments_keep_their_exact_source_line_endings(newline, inside_options):
    if inside_options:
        source = newline.join(
            (
                b"effect_law policy [",
                b"    computation=f, # retain this",
                b'    site="x",',
                b"    estimator=score,",
                b"]",
                b"",
            )
        )
    else:
        source = (
            b'effect_law policy [computation=f, site="x", estimator=score] # retain this'
            + newline
        )
    expected = newline.join(
        (
            b"effect_law for f",
            b"    # retain this",
            b'    estimator policy at "x" = score',
            b"",
        )
    )
    assert _migrate(source) == expected


def test_crlf_doc_and_block_comments_keep_their_exact_bytes():
    source = (
        b"#! A documented policy.\r\n"
        b'effect_law policy [site="x", #{ A block comment. }# computation=f, estimator=score]\r\n'
    )
    expected = (
        b"#! A documented policy.\r\n"
        b"effect_law for f\r\n"
        b"    #{ A block comment. }#\r\n"
        b'    estimator policy at "x" = score\r\n'
    )
    assert _migrate(source) == expected


@pytest.mark.parametrize(
    "options",
    [
        'computation=f, site="x"',
        'computation=f, site="x", estimator=score, estimator=measure',
        "computation=f, site=x, estimator=score",
    ],
)
def test_migration_refuses_malformed_predecessor_estimator_options(options):
    with pytest.raises(MigrationError, match="line 1: .*estimator"):
        _migrate(f"effect_law bad [{options}]\n".encode())


def test_a_law_naming_no_computation_is_refused_at_the_law() -> None:
    """A law of an absent computation is not one whose truth can be read."""
    source = b"effect_law policy [primal=f, jvp=g]\n"
    assert _regroup(source) == source
    with pytest.raises(MigrationError, match="line 1, column 1: .*unknown primal"):
        _migrate(source)
