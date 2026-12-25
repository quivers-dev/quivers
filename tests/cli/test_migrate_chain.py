from __future__ import annotations

import argparse
import functools
from concurrent.futures import ThreadPoolExecutor
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import panproto
import pytest

from quivers.cli import migrate as migrate_cli
from quivers.cli.migrations import (
    CHAIN,
    COVERAGE,
    IDENTITY_PAIRS,
    MIGRATORS,
    MigrationError,
    commit_id,
    compose_migration,
    lift_file_migrator,
    vcs_coverage_report,
)
from quivers import _grammar_manifest as _manifest
from quivers.cli.migrations import _assets, _grammar, _identity
from quivers.cli.migrations._common import parse_validated_source
from quivers.cli.migrations import v0_14_0_to_v0_15_0 as hop_14_15
from quivers.cli.migrations import v0_18_0_to_v0_19_0 as hop_18_19
from quivers.cli.migrations import v0_19_0_to_v0_62_0 as hop_19_62
from quivers.cli.migrations import v0_96_0_to_v0_97_0 as hop_96_97


REPO_ROOT = Path(__file__).resolve().parents[2]
_WEIGHTED_TOTAL = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "released-v0.97.0"
    / "bounded-weighted-total.qvr"
)
"""The weighted-total example as v0.97.0 shipped it, the template of the
legacy sources below."""


def test_effect_law_keyword_preserves_old_identifier_in_v070_migration() -> None:
    source = b"define effect_law(x : Bool) : Bool !{} =\r\n    return x\r\n"
    assert compose_migration("v0.70.0", "HEAD")(source) == source
    authored = (
        b"effect_law audit [instance=cell, operations=[read], left=lhs, "
        b"right=rhs, handlers=[handler_name]]\n"
    )
    with pytest.raises(MigrationError, match=r"v0\.70\.0"):
        compose_migration("v0.70.0", "HEAD")(authored)


def test_published_weighted_total_migration_keeps_comments_and_crlf() -> None:
    from quivers.dsl import Compiler, parse
    from quivers.qiec import dumps

    source = _WEIGHTED_TOTAL.read_bytes()
    compact = b"resume [false, true, true] using (plus, act)"
    long = (
        b"total i : 3 of #{coefficient [brackets]}# [w0, w1, w2][i] * "
        b"resume([false, #{response}# true, true][i]) "
        b"using (#{operator}# plus, act) # tail"
    )
    assert source.count(compact) == 1
    legacy = source.replace(compact, long).replace(b"\n", b"\r\n")
    migrate = compose_migration("weighted-total-long", "HEAD")
    rewritten = migrate(legacy)
    assert rewritten.count(b"\r\n") == legacy.count(b"\r\n")
    assert b"\n" not in rewritten.replace(b"\r\n", b"")
    comments = (
        b"#{coefficient [brackets]}#",
        b"#{response}#",
        b"#{operator}#",
        b"# tail",
    )
    assert all(rewritten.count(comment) == 1 for comment in comments)
    positions = tuple(rewritten.index(comment) for comment in comments)
    assert positions == tuple(sorted(positions))
    current = compose_migration("v0.97.0", "HEAD")(source)
    expected = Compiler(parse(current), module_name="weighted").qiec_module
    actual = Compiler(parse(rewritten), module_name="weighted").qiec_module
    assert expected is not None and actual is not None
    assert dumps(actual) == dumps(expected)

    for before, after in (
        (b"[w0, w1, w2]", b"[w0, w2, w1]"),
        (b"i : 3", b"i : 2"),
        (b"w2][i]", b"w2][j]"),
    ):
        with pytest.raises(
            MigrationError, match="coefficient order or occurrence index"
        ):
            migrate(legacy.replace(before, after))


def test_weighted_total_migration_accepts_later_interval_and_scope_forms() -> None:
    source = _WEIGHTED_TOTAL.read_bytes()
    later = b"""\

effect OtherChoice
    choose : Unit -> Bool

handler bounded for OtherChoice : Bool -> Bool [coverage=total]
    choose resumes [2, 2] =>
        let first <- resume(false)
        resume(true)

effect Reader
    get : Unit -> Real

instance reader : Reader

handler fixed for Reader : Real -> Real [coverage=total]
    get resumes 1 =>
        resume(1.0)

scoped_operation fixed_scope [instance=reader, elaborator=fixed, body_effects=[reader]]
"""
    compact = b"resume [false, true, true] using (plus, act)"
    long = b"total i : 3 of [w0, w1, w2][i] * resume([false, true, true][i]) using (plus, act)"
    legacy = source.replace(compact, long) + later
    migrate = compose_migration("weighted-total-long", "HEAD")
    assert migrate(legacy) == compose_migration("v0.97.0", "HEAD")(source + later)


def test_weighted_total_preserves_legacy_computation_name_in_handler_body() -> None:
    source = """effect Choice
    pick : Bool

define total(x : Bool) : Bool !{} =
    return x

handler fold for Choice : Bool -> Bool [coverage=total]
    pick resumes 0 =>
        total(true)
""".replace("\n", "\r\n").encode()
    assert compose_migration("v0.70.0", "HEAD")(source) == source


def test_interval_grammar_migrates_legacy_grades_byte_for_byte() -> None:
    template = """effect Choice
    pick : Bool

handler policy for Choice : Bool -> Bool [coverage=total, implementation=foreign]
    pick resumes GRADE
"""
    migrate = compose_migration("v0.70.0", "HEAD")
    for grade in ("0", "aff", "1", "omega"):
        source = template.replace("GRADE", grade).replace("\n", "\r\n").encode()
        assert migrate(source) == source
    new_interval = template.replace("GRADE", "[1, 2]").encode()
    with pytest.raises(MigrationError, match=r"v0\.70\.0"):
        migrate(new_interval)


def test_chain_has_every_release_and_explicit_head_terminus() -> None:
    recent_revisions = (
        "v0.15.0",
        "v0.16.0",
        "v0.17.0",
        "v0.18.0",
        "v0.19.0",
        "v0.62.0",
        "v0.64.2",
        "v0.65.0",
        "v0.66.0",
        "v0.67.0",
        "v0.68.0",
        "v0.69.0",
        "v0.70.0",
        "weighted-total-long",
        "legacy-score-heads",
        "v0.71.0",
        "named-law-values",
        "explicit-model-bindings",
        "v0.72.0",
        "v0.73.0",
        "v0.74.0",
        "v0.75.0",
        "v0.76.0",
        "v0.77.0",
        "v0.78.0",
        "v0.79.0",
        "v0.80.0",
        "v0.81.0",
        "v0.82.0",
        "v0.83.0",
        "v0.84.0",
        "v0.85.0",
        "v0.86.0",
        "v0.87.0",
        "v0.88.0",
        "v0.89.0",
        "v0.90.0",
        "v0.91.0",
        "v0.92.0",
        "v0.93.0",
        "v0.94.0",
        "v0.95.0",
        "v0.96.0",
        "v0.97.0",
        "v0.98.0",
        "HEAD",
    )
    assert CHAIN[-len(recent_revisions) :] == recent_revisions
    pairs = set(zip(CHAIN, CHAIN[1:]))
    assert set(MIGRATORS) == pairs
    assert set(COVERAGE) == pairs


def test_released_identity_segment_shares_one_grammar_commit() -> None:
    commits = {commit_id(ref) for ref in ("v0.15.0", "v0.16.0", "v0.17.0", "v0.18.0")}
    assert len(commits) == 1
    assert "" not in commits


def test_release_hop_checks_and_preserves_untouched_released_source() -> None:
    source = b"object Axis : FinSet 2\r\n# comment\r\nobject B : FinSet 3\r\n"
    release = ("v0.72.0", "v0.73.0")
    migrate = compose_migration(*release)
    assert release not in IDENTITY_PAIRS
    assert migrate(source) == compose_migration("v0.72.0", "HEAD")(source) == source
    with pytest.raises(MigrationError, match="does not parse under v0.72.0"):
        migrate(b"\x00\x00\x00")


def test_v075_additive_grammar_migration_uses_frozen_release_assets() -> None:
    source = b"import std.semiring\r\ndeduction signature Core\r\n    atoms S\r\n"
    assert _manifest.snapshot_for("v0.73.0") == "v0.73.0"
    assert _manifest.snapshot_for("v0.74.0") == "v0.73.0"
    assert commit_id("v0.73.0") == commit_id("v0.74.0")
    assert commit_id("v0.74.0") != commit_id("v0.75.0") != commit_id("HEAD")
    assert _manifest.snapshot_for("v0.75.0") == "v0.75.0"
    assert _grammar.grammar_identity("v0.75.0") != _grammar.grammar_identity("HEAD")
    assert ("v0.73.0", "v0.74.0") in IDENTITY_PAIRS
    assert ("v0.75.0", "HEAD") not in IDENTITY_PAIRS
    assert ("v0.74.0", "v0.75.0") not in IDENTITY_PAIRS
    assert compose_migration("v0.74.0", "v0.75.0")(source) == source
    assert compose_migration("v0.73.0", "v0.74.0")(source) == source
    migrate = compose_migration("v0.73.0", "HEAD")
    assert migrate(source) == source
    with pytest.raises(MigrationError, match="does not parse under identity target"):
        migrate(b"\x00\x00\x00")


def test_v014_hop_uses_pinned_v015_parser() -> None:
    assert hop_14_15._TARGET_REV == "v0.15.0"
    snapshot = REPO_ROOT / "grammars/qvr/vcs/parsers/v0.15.0/source/src"
    assert (snapshot / "parser.c").is_file()
    assert (snapshot / "grammar.json").is_file()
    assert (snapshot / "node-types.json").is_file()


def test_v015_to_v018_aliases_use_one_canonical_regenerated_snapshot() -> None:
    aliases = ("v0.15.0", "v0.16.0", "v0.17.0", "v0.18.0")
    assert {_manifest.snapshot_for(revision) for revision in aliases} == {"v0.15.0"}

    assert {_grammar.grammar_identity(revision) for revision in aliases} == {
        _manifest.GRAMMAR_ASSETS["v0.15.0"]
    }
    assert _grammar.grammar_identity("HEAD") != _manifest.GRAMMAR_ASSETS["v0.15.0"]


def test_v019_has_the_parser_that_was_head_at_release() -> None:
    assert _manifest.snapshot_for("v0.19.0") == "v0.19.0"
    assert _grammar.grammar_identity("v0.19.0") != _grammar.grammar_identity("HEAD")


def test_recent_releases_share_only_their_original_grammar_snapshots() -> None:
    telescopes = ("v0.65.0", "v0.66.0", "v0.67.0")
    parameterized_handlers = ("v0.68.0", "v0.69.0", "v0.70.0")
    assert {_manifest.snapshot_for(rev) for rev in telescopes} == {"v0.65.0"}
    assert {_manifest.snapshot_for(rev) for rev in parameterized_handlers} == {
        "v0.68.0"
    }
    assert len({commit_id(rev) for rev in telescopes}) == 1
    assert len({commit_id(rev) for rev in parameterized_handlers}) == 1
    assert len({commit_id(rev) for rev in ("v0.65.0", "v0.70.0", "HEAD")}) == 3
    assert (
        len({_grammar.grammar_identity(rev) for rev in ("v0.65.0", "v0.70.0", "HEAD")})
        == 3
    )


def test_v070_source_uses_its_released_parser_before_the_additive_hop() -> None:
    source = """\
# Keep this comment and the blank line.

effect Read
    ask : Unit -> Real
instance read_value : Read

handler answer for Read : Real -> Real with (state : Real) [coverage=total, implementation=authored]
    return value =>
        return value
    ask() resumes 1 =>
        resume(state)

define run(x : Real) : Real !{} =
    handle read_value with answer(x) in
        perform read_value.ask()
""".encode()
    with pytest.raises(MigrationError, match="v0.67.0"):
        compose_migration("v0.67.0", "HEAD")(source)
    migrated = source.replace(b"ask : Unit -> Real", b"ask : Real")
    assert compose_migration("v0.70.0", "HEAD")(source) == migrated
    assert compose_migration("v0.68.0", "HEAD")(source) == migrated


def test_v070_additive_hop_rejects_a_declaration_added_at_head() -> None:
    source = b"define score : Real = pair_weight()\n"
    assert compose_migration("HEAD", "HEAD")(source) == source
    with pytest.raises(MigrationError, match="v0.70.0"):
        compose_migration("v0.70.0", "HEAD")(source)


def test_hop_composition_is_coherent_across_identity_releases() -> None:
    source = b"bundle demo = [first, second]\n"
    direct = compose_migration("v0.14.0", "v0.18.0")(source)
    one_hop = compose_migration("v0.14.0", "v0.15.0")(source)
    composed = compose_migration("v0.15.0", "v0.18.0")(one_hop)
    assert direct == composed == b"bundle demo : [first, second]\n"
    assert compose_migration("v0.18.0", "HEAD")(direct) == direct


def test_authored_interpretation_keywords_are_contextual_for_old_source() -> None:
    source = b"object interpret : FinSet 2\nobject axiom : FinSet 2\n"
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_relation_score_keywords_are_contextual_for_old_source() -> None:
    source = (
        b"object relation_score : FinSet 2\n"
        b"object operation : FinSet 2\n"
        b"object pair_weight : FinSet 2\n"
        b"object conditional_log_prob : FinSet 2\n"
    )
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_authored_transform_keywords_are_contextual_for_old_source() -> None:
    source = (
        b"object invert, trim, closure, project, condition : FinSet 2\n"
        b"object union, concatenate, intersect, join, keep_shared : FinSet 2\n"
    )
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_authored_graph_keywords_are_contextual_for_old_source() -> None:
    source = b"object string_graph, variable, observed, graph : FinSet 2\n"
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_string_graph_score_keywords_are_contextual_for_old_source() -> None:
    source = (
        b"object string_graph_score : FinSet 2\n"
        b"object tree_partition : FinSet 2\n"
        b"object tree_log_prob : FinSet 2\n"
    )
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_authored_relation_compose_remains_an_old_identifier() -> None:
    source = b"object compose, relation : FinSet 2\n"
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_authored_relation_keywords_are_contextual_for_old_source() -> None:
    source = (
        b"object relation, algebra, states, input, output : FinSet 2\n"
        b"object initial, final, arc, labels, weight, eps : FinSet 2\n"
        b"object markov, logprob, path_entropy, expected_path_cost : FinSet 2\n"
    )
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_scoped_interpretation_options_remain_old_identifiers() -> None:
    source = b"object structure, cartesian : FinSet 2\n"
    assert compose_migration("v0.64.2", "HEAD")(source) == source


def test_zero_hop_rejects_missing_recovery_vertices() -> None:
    with pytest.raises(MigrationError, match="missing .* token"):
        compose_migration("HEAD", "HEAD")(b"object A :\n")


def test_vcs_coverage_spans_every_chain_edge() -> None:
    reports = vcs_coverage_report()
    assert [(report.from_ref, report.to_ref) for report in reports] == list(
        zip(CHAIN, CHAIN[1:]),
    )
    assert all(not report.uncovered_removed for report in reports)
    identity_reports = [
        report
        for report in reports
        if (report.from_ref, report.to_ref) in IDENTITY_PAIRS
    ]
    assert all(not report.added_rules for report in identity_reports)
    assert all(not report.removed_rules for report in identity_reports)

    by_edge = {(report.from_ref, report.to_ref): report for report in reports}
    telescopes = by_edge["v0.64.2", "v0.65.0"]
    assert telescopes.removed_rules == ("_program_param",)
    for edge in (("v0.67.0", "v0.68.0"), ("v0.70.0", "weighted-total-long")):
        assert edge not in IDENTITY_PAIRS
        assert by_edge[edge].added_rules
        assert not by_edge[edge].removed_rules
    weighted = by_edge["weighted-total-long", "legacy-score-heads"]
    assert weighted.removed_rules == ("qiec_weighted_total_head",)
    scores = by_edge["legacy-score-heads", "v0.71.0"]
    assert scores.removed_rules == ("relation_score_decl", "string_graph_score_decl")
    assert not scores.uncovered_removed
    law_values = by_edge["v0.71.0", "named-law-values"]
    assert "let_named_argument" in law_values.added_rules
    assert not law_values.removed_rules
    site_estimators = by_edge["explicit-model-bindings", "v0.72.0"]
    assert "effect_law_owner_decl" in site_estimators.added_rules
    assert "effect_site_estimator" in site_estimators.added_rules
    assert not site_estimators.removed_rules


def test_the_release_hop_covers_the_rules_its_grammar_adds() -> None:
    """The release edge adds exactly the scope and offset arguments and
    removes no rule, and the chain runs the hop's own migrator and coverage
    on it."""
    by_edge = {
        (report.from_ref, report.to_ref): report for report in vcs_coverage_report()
    }
    edge = (hop_96_97.SOURCE_REVISION, hop_96_97.TARGET_REVISION)
    assert edge == ("v0.96.0", "v0.97.0")
    assert by_edge[edge].added_rules == ("object_offset", "object_scope")
    assert by_edge[edge].removed_rules == ()
    assert not by_edge[edge].uncovered_removed
    assert MIGRATORS[edge] is hop_96_97.migrate
    assert COVERAGE[edge] == hop_96_97.SOURCE_RULE_COVERAGE


def test_v018_to_v019_additive_hop_is_byte_preserving_and_validated() -> None:
    source = b"bundle demo : [first, second]\n"
    assert hop_18_19.migrate(source) == source
    with pytest.raises(MigrationError, match="does not parse"):
        hop_18_19.migrate(b"\x00\x00\x00")


def test_v019_to_v062_layout_hop_preserves_unaffected_source_and_validates() -> None:
    source = b"define f(x : Real) : Real !{} =\n    return exp(x)\n"
    assert hop_19_62.migrate(source) == source
    with pytest.raises(MigrationError, match="does not parse"):
        hop_19_62.migrate(b"\x00\x00\x00")


def test_v019_to_v062_names_categorical_probability_arguments() -> None:
    source = b"""\
object K : FinSet 3
morphism prior : K -> K ~ Categorical(weights)
program p : K -> K
    observe y <- Categorical(weights)
    return y
"""
    expected = source.replace(b"Categorical(weights)", b"Categorical(probs=weights)")
    assert hop_19_62.migrate(source) == expected


def test_v019_to_v062_bundles_categorical_spread_probabilities() -> None:
    source = b"""\
object K : FinSet 3
program p : K -> K
    sample y <- Categorical(0.2, 0.3, 0.5)
    return y
"""
    expected = source.replace(
        b"Categorical(0.2, 0.3, 0.5)",
        b"Categorical(probs=[0.2, 0.3, 0.5])",
    )
    assert hop_19_62.migrate(source) == expected


def test_v019_to_v062_names_all_family_construction_levels() -> None:
    source = b"""\
object K : FinSet 3
morphism prior : K -> K ~ Normal(0.0, 1.0)
program p : K -> K
    sample weights <- Dirichlet(1.0, 2.0, 3.0)
    observe y <- Restrict(Normal(0.0, 1.0), 0.0, 2.0)
    return y
"""
    expected = b"""\
object K : FinSet 3
morphism prior : K -> K ~ Normal(loc=0.0, scale=1.0)
program p : K -> K
    sample weights <- Dirichlet(concentration=[1.0, 2.0, 3.0])
    observe y <- Restrict(base=Normal(loc=0.0, scale=1.0), low=0.0, high=2.0)
    return y
"""
    assert hop_19_62.migrate(source) == expected


def test_manifest_identity_drift_is_checked_for_v09_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ("v0.9.0", "v0.10.0") in IDENTITY_PAIRS
    original = _identity.grammar_identity
    changed = _manifest.GrammarAsset(
        grammar_json_sha256="0" * 64,
        node_types_sha256="1" * 64,
        parser_c_sha256="2" * 64,
        compiled_inputs_sha256="3" * 64,
    )
    monkeypatch.setattr(
        _identity,
        "grammar_identity",
        lambda revision: changed if revision == "v0.10.0" else original(revision),
    )

    with pytest.raises(MigrationError, match="parser/grammar delta"):
        vcs_coverage_report()


def test_coverage_gate_rejects_missing_executable_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(MIGRATORS, ("v0.11.0", "v0.14.0"))
    with pytest.raises(MigrationError, match="migration registry"):
        vcs_coverage_report()


def test_coverage_gate_rejects_identity_migrator_on_additive_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        MIGRATORS,
        ("v0.11.0", "v0.14.0"),
        _identity.migrator("v0.11.0", "v0.14.0", resolve_commit=commit_id),
    )
    with pytest.raises(MigrationError, match="identity migrators do not match"):
        vcs_coverage_report()


def test_v02_category_patterns_migrate_as_v03_type_expressions() -> None:
    source = b"rule app(X, Y) : (X/Y) * Y => X\n"
    assert compose_migration("v0.2.0", "v0.3.0")(source) == source


def test_v03_draw_forms_and_output_migrate_to_v04_surface() -> None:
    source = b"program P : A -> B\n  draw x ~ F(y)\n  z <- G(x)\nreturn z\noutput z\n"
    migrated = compose_migration("v0.3.0", "v0.4.0")(source)
    assert migrated == (
        b"program P : A -> B\n  x <- F(y)\n  z <- G(x)\nreturn z\nexport z\n"
    )


def test_v04_continuous_and_stochastic_decls_migrate_to_kernels() -> None:
    source = b"continuous c : A -> B ~ Normal\nstochastic s : A -> B\n"
    migrated = compose_migration("v0.4.0", "v0.5.0")(source)
    assert migrated == b"kernel c : A -> B ~ Normal\nkernel s : A -> B\n"


def test_v06_quantale_decl_migrates_to_algebra_decl() -> None:
    source = b"quantale ProductFuzzy\nsemigroupoid Path\n"
    migrated = compose_migration("v0.6.0", "v0.7.0")(source)
    assert migrated == b"algebra ProductFuzzy\nsemigroupoid Path\n"


def test_v02_historical_fixture_composes_through_head() -> None:
    source = (
        b"quantale ProductFuzzy\n"
        b"category Cat\n"
        b"rule app(X, Y) : (X/Y) * Y => X\n"
        b"object A : 2\n"
        b"object B : 3\n"
        b"continuous c : A -> B ~ Normal\n"
        b"stochastic s : A -> B\n"
        b"program P : A -> B\n"
        b"  draw x ~ c\n"
        b"  y <- s(x)\n"
        b"return y\n"
        b"output y\n"
    )
    migrated = compose_migration("v0.2.0", "v0.97.0")(source)
    assert b"composition ProductFuzzy [level=algebra]\n" in migrated
    assert b"rule app[X, Y] : (X/Y) * Y |- X\n" in migrated
    assert b"morphism c : A -> B [role=kernel] ~ Normal\n" in migrated
    assert b"morphism s : A -> B [role=kernel]\n" in migrated
    assert b"    let x <- sample c\n" in migrated
    assert migrated.endswith(b"export y\n")
    # The fixture names a program's local as an export, which no release
    # resolves; the 0.98 hop reads what the source's names denote, so it
    # refuses the program rather than rewrite it blind.
    with pytest.raises(
        MigrationError,
        match=r"does not resolve: <source>:12:7: error\[export-unknown\]: `export y`",
    ):
        compose_migration("v0.2.0", "HEAD")(source)


def test_package_assets_take_precedence_over_repository_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_root = tmp_path / "installed/quivers/cli/migrations/_grammar_vcs"
    repository_root = tmp_path / "checkout/grammars/qvr/vcs"
    (package_root / ".panproto").mkdir(parents=True)
    (repository_root / ".panproto").mkdir(parents=True)
    monkeypatch.setattr(_assets, "_PACKAGED_VCS_ROOT", package_root)
    monkeypatch.setattr(_assets, "_REPOSITORY_VCS_ROOT", repository_root)
    assert _assets.vcs_root() == package_root


@pytest.fixture
def parser_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the runner's Emscripten compiler for the source-only install."""
    if sys.platform != "emscripten":
        return
    import base64
    import json
    from types import SimpleNamespace

    import js
    from pyjs import run_sync

    from quivers._grammar_build import _grammar_source_digest
    from tests._comparison import record_comparison

    def compile_snapshot(command, **kwargs):
        # The runner selects its own paths and flags. Only the digest of
        # the browser's immutable snapshot crosses the worker boundary.
        root = Path(command[command.index("-I") + 1]).parent
        request = {"image": "emcc", "digest": _grammar_source_digest(root)}
        record_comparison("emcc")
        data = run_sync(js.measureTarget(json.dumps(request)))
        Path(command[-1]).write_bytes(base64.b64decode(json.loads(data), validate=True))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_grammar, "_compiler_for_platform", lambda: "emcc")
    monkeypatch.setattr(
        _grammar,
        "subprocess",
        SimpleNamespace(
            run=compile_snapshot, CalledProcessError=subprocess.CalledProcessError
        ),
    )


@pytest.mark.usefixtures("parser_compiler")
def test_packaged_source_snapshot_compiles_without_prebuilt_library(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = REPO_ROOT / "grammars/qvr/vcs/parsers/v0.15.0/source/src"
    package_root = tmp_path / "installed/_grammar_vcs"
    target = package_root / "parsers/v0.15.0/source/src"
    shutil.copytree(source, target)
    monkeypatch.setattr(_grammar, "candidate_vcs_roots", lambda: (package_root,))
    monkeypatch.setattr(
        _grammar.tempfile, "gettempdir", lambda: str(tmp_path / "cache")
    )
    monkeypatch.setattr(_grammar, "_LIBRARIES", {})

    schema = _grammar.parse("v0.18.0", b"bundle demo : [first]\n")
    assert not [vertex for vertex in schema.vertices if vertex.kind == "ERROR"]


def test_every_revision_shares_one_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[panproto.AstParserRegistry] = []
    registry = panproto.AstParserRegistry

    def counted() -> panproto.AstParserRegistry:
        built.append(registry())
        return built[-1]

    monkeypatch.setattr(_grammar.panproto, "AstParserRegistry", counted)
    monkeypatch.setattr(_grammar, "_LIBRARIES", {})
    monkeypatch.setattr(
        _grammar, "_registry", functools.cache(_grammar._registry.__wrapped__)
    )
    source = b"object A : FinSet 3\n"
    for revision in ("v0.15.0", "v0.18.0", "v0.71.0", "HEAD"):
        first = _grammar.parse(revision, source)
        assert _grammar.parse(revision, source).vertex_count == first.vertex_count
    assert len(built) == 1
    # v0.18.0 has the parser snapshot of v0.15.0
    assert set(_grammar._LIBRARIES) == {"v0.15.0", "v0.71.0", "HEAD"}


#: Programs one of two adjacent parser snapshots refuses: the older, the
#: newer, whether the older is the one that accepts it, and the program.
_TOLD_APART = (
    ("v0.3.0", "v0.4.0", True, "program p : A -> B\n    draw x ~ f\n    return x"),
    (
        "v0.5.0",
        "v0.6.0",
        False,
        "program p : A -> B\n    let t = factor i : I in i\n    return t",
    ),
    ("v0.6.0", "v0.7.0", False, "algebra product_fuzzy\ncategory S, NP, N, VP"),
    ("v0.7.0", "v0.9.0", False, "contraction c (f : A -> B) : A -> B rule r"),
    ("v0.9.0", "v0.11.0", False, "loss neg\n    -x + 1.0"),
    (
        "v0.11.0",
        "v0.14.0",
        False,
        "program p : A -> B\n    sample x <- F([0.5])\n    return x",
    ),
    ("v0.14.0", "v0.15.0", True, "let h = f >> g @ k"),
    ("v0.14.0", "v0.15.0", True, "bundle demo = [first]"),
    ("v0.15.0", "v0.19.0", False, "define one() : Int !{} =\n    return -1"),
    ("v0.62.0", "v0.65.0", True, "rule lift (A, B) : A \u22a2 B / (A \\ B)"),
    (
        "legacy-score-heads",
        "v0.71.0",
        True,
        "relation_score s : Real [operation=pair_weight, relation=r]",
    ),
    (
        "named-law-values",
        "explicit-model-bindings",
        True,
        "program p : A -> B\n    sample x <- f\n    return x",
    ),
    ("v0.72.0", "v0.73.0", False, "syntax Sig\n    sorts\n        E : object"),
    (
        "v0.84.0",
        "v0.86.0",
        False,
        "signature Study\n    alphabet Sigma\n\nobject alphabet : FinSet 1",
    ),
    ("v0.97.0", "v0.98.0", False, "schema pairup [x y : A, z : B] : A -> A * B"),
    ("v0.98.0", "HEAD", True, "object Level : FinSet 3"),
)


def _accepts(revision: str, source: str) -> bool:
    try:
        parse_validated_source(revision, source.encode() + b"\n")
    except MigrationError:
        return False
    return True


def test_each_release_is_parsed_by_its_own_grammar() -> None:
    # every grammar is held at once, so any of them could answer
    for revision in _grammar.available_revisions():
        _grammar.load(revision)
    for older, newer, older_accepts, source in _TOLD_APART:
        assert _accepts(older, source) is older_accepts, (older, source)
        assert _accepts(newer, source) is not older_accepts, (newer, source)


def test_source_fallback_reports_missing_compiler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "snapshot/source/src"
    snapshot.mkdir(parents=True)
    (snapshot / "parser.c").write_text("", encoding="utf-8")
    monkeypatch.setattr(_grammar.shutil, "which", lambda _name: None)
    with pytest.raises(
        _grammar.HistoricalGrammarUnavailable, match="supported C compiler"
    ):
        _grammar._compile_parser(tmp_path / "snapshot", "v0.test")


def test_cli_reports_unavailable_historical_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "model.qvr"
    source.write_bytes(b"bundle demo = [first]\n")

    def unavailable(_source: bytes) -> bytes:
        raise _grammar.HistoricalGrammarUnavailable("install a C compiler")

    monkeypatch.setattr(
        migrate_cli,
        "compose_unit_migration",
        lambda _from_ref, _to_ref: lift_file_migrator(unavailable),
    )
    args = _args(source, tmp_path / "out")
    args.from_ref = "v0.14.0"

    assert migrate_cli.main(args) == 2
    assert "install a C compiler" in capsys.readouterr().err


def _args(source: Path, output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        check=False,
        roots=None,
        from_ref="v0.18.0",
        to_ref=["HEAD"],
        paths=[str(source)],
        output=str(output),
        dry_run=False,
    )


def test_recursive_output_preserves_relative_topology(tmp_path: Path) -> None:
    source = tmp_path / "models"
    nested = source / "family/variant/model.qvr"
    nested.parent.mkdir(parents=True)
    nested.write_text("bundle demo : [first]\n", encoding="utf-8")
    output = tmp_path / "migrated"

    assert migrate_cli.main(_args(source, output)) == 0
    assert (output / "family/variant/model.qvr").read_bytes() == nested.read_bytes()
    assert not (output / "model.qvr").exists()


def test_unchanged_in_place_source_is_not_rewritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "model.qvr"
    original = b"bundle demo : [first]\n"
    source.write_bytes(original)
    args = _args(source, tmp_path / "unused")
    args.output = None

    def fail_write(
        _target: Path,
        _data: bytes,
        *,
        source_mode: int | None = None,
    ) -> None:
        del source_mode
        raise AssertionError("unchanged source should not be rewritten")

    monkeypatch.setattr(migrate_cli, "_atomic_write", fail_write)
    assert migrate_cli.main(args) == 0
    assert source.read_bytes() == original


def test_output_collision_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    left = tmp_path / "left/model.qvr"
    right = tmp_path / "right/model.qvr"
    left.parent.mkdir()
    right.parent.mkdir()
    left.write_text("bundle left : [first]\n", encoding="utf-8")
    right.write_text("bundle right : [first]\n", encoding="utf-8")
    args = _args(left, tmp_path / "out")
    args.paths = [str(left), str(right)]

    assert migrate_cli.main(args) == 2
    assert "output collision" in capsys.readouterr().err


def test_output_directory_cannot_alias_an_explicit_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "model.qvr"
    original = b"bundle demo = [first]\n"
    source.write_bytes(original)

    assert migrate_cli.main(_args(source, tmp_path)) == 2
    assert source.read_bytes() == original
    assert "aliases input" in capsys.readouterr().err


def test_atomic_write_failure_preserves_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "model.qvr"
    target.write_bytes(b"original\n")

    def fail_replace(_source: Path, _target: Path) -> None:
        raise OSError("injected replacement failure")

    monkeypatch.setattr(migrate_cli.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replacement failure"):
        migrate_cli._atomic_write(target, b"replacement\n")

    assert target.read_bytes() == b"original\n"
    assert list(tmp_path.glob(".model.qvr.*.tmp")) == []


def test_cli_requires_explicit_source_revision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "model.qvr"
    source.write_text("bundle demo : [first]\n", encoding="utf-8")
    args = _args(source, tmp_path / "out")
    args.from_ref = None

    assert migrate_cli.main(args) == 2
    assert "--from is required" in capsys.readouterr().err
    assert not (tmp_path / "out/model.qvr").exists()


def test_identity_hop_rejects_schema_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_identity, "schemas_identical", lambda _src, _dst: False)

    with pytest.raises(MigrationError, match="panproto schema delta"):
        _identity.migrate(
            b"bundle demo : [first]\n", "v0.17.0", "v0.18.0", resolve_commit=commit_id
        )


def test_identity_hop_rejects_parser_hash_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _identity.grammar_identity
    changed = _manifest.GrammarAsset(
        grammar_json_sha256="0" * 64,
        node_types_sha256="1" * 64,
        parser_c_sha256="2" * 64,
        compiled_inputs_sha256="3" * 64,
    )
    monkeypatch.setattr(
        _identity,
        "grammar_identity",
        lambda revision: changed if revision == "v0.18.0" else original(revision),
    )

    with pytest.raises(MigrationError, match="parser/grammar delta"):
        _identity.migrate(
            b"bundle demo : [first]\n", "v0.17.0", "v0.18.0", resolve_commit=commit_id
        )


def test_identity_hop_validates_target_parse() -> None:
    with pytest.raises(MigrationError, match="does not parse under identity target"):
        _identity.migrate(
            b"\x00\x00\x00", "v0.17.0", "v0.18.0", resolve_commit=commit_id
        )


@pytest.mark.parametrize(
    ("source_revision", "target_revision"),
    [
        ("v0.18.0", "v0.18.0"),
        ("v0.9.0", "v0.10.0"),
        ("v0.11.0", "v0.14.0"),
        ("v0.10.0", "v0.11.0"),
    ],
)
def test_no_op_additive_and_structural_hops_reject_invalid_source(
    source_revision: str,
    target_revision: str,
) -> None:
    migrate = compose_migration(source_revision, target_revision)
    with pytest.raises(MigrationError, match="does not parse"):
        migrate(b"\x00\x00\x00")


def test_manifest_pins_all_chain_revisions_and_snapshot_bytes() -> None:
    assert set(_manifest.REVISION_SNAPSHOTS) == set(CHAIN)
    assert set(_manifest.SCHEMA_COMMITS) == set(CHAIN)
    for revision in CHAIN:
        assert commit_id(revision) == _manifest.SCHEMA_COMMITS[revision]
        snapshot = _manifest.snapshot_for(revision)
        assert _grammar.grammar_identity(revision) == _manifest.GRAMMAR_ASSETS[snapshot]


def test_tampered_snapshot_is_rejected_by_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = REPO_ROOT / "grammars/qvr/vcs/parsers/v0.15.0/source/src"
    package_root = tmp_path / "assets"
    target = package_root / "parsers/v0.15.0/source/src"
    shutil.copytree(source, target)
    (target / "grammar.json").write_bytes(
        (target / "grammar.json").read_bytes() + b"\n"
    )
    monkeypatch.setattr(_grammar, "candidate_vcs_roots", lambda: (package_root,))

    with pytest.raises(
        _grammar.HistoricalGrammarUnavailable,
        match="does not match its hash manifest",
    ):
        _grammar._snapshot_dir("v0.18.0")


@pytest.mark.parametrize(
    "relative_path",
    [
        "scanner.c",
        "tree_sitter/alloc.h",
        "tree_sitter/array.h",
        "tree_sitter/parser.h",
    ],
)
def test_manifest_and_cache_fingerprint_cover_every_compiled_support_file(
    relative_path: str,
    tmp_path: Path,
) -> None:
    source = REPO_ROOT / "grammars/qvr/vcs/parsers/v0.15.0/source/src"
    target = tmp_path / "source/src"
    shutil.copytree(source, target)
    original_fingerprint = _grammar._source_fingerprint(target)

    changed = target / relative_path
    changed.write_bytes(changed.read_bytes() + b"\n/* drift */\n")

    assert _grammar._source_fingerprint(target) != original_fingerprint
    with pytest.raises(ValueError, match="does not match its hash manifest"):
        _manifest.verify_snapshot("v0.15.0", target)


def test_new_output_preserves_source_mode(tmp_path: Path) -> None:
    source = tmp_path / "model.qvr"
    source.write_text("bundle demo : [first]\n", encoding="utf-8")
    source.chmod(0o751)
    output = tmp_path / "out"

    assert migrate_cli.main(_args(source, output)) == 0
    assert stat.S_IMODE((output / "model.qvr").stat().st_mode) == 0o751


def test_recursive_migration_excludes_nested_output_on_repeated_runs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "models"
    source.mkdir()
    (source / "model.qvr").write_text(
        "bundle demo : [first]\n",
        encoding="utf-8",
    )
    output = source / "migrated"
    args = _args(source, output)

    assert migrate_cli.main(args) == 0
    assert migrate_cli.main(args) == 0
    assert (output / "model.qvr").is_file()
    assert not (output / "migrated").exists()


def test_concurrent_parser_compilation_uses_one_locked_unique_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "snapshot"
    src = snapshot / "source/src"
    src.mkdir(parents=True)
    (src / "parser.c").write_text("/* parser */", encoding="utf-8")
    (src / "grammar.json").write_text("{}", encoding="utf-8")
    (src / "node-types.json").write_text("[]", encoding="utf-8")
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(_grammar.tempfile, "gettempdir", lambda: str(cache_root))
    monkeypatch.setattr(_grammar, "_compiler_for_platform", lambda: "/usr/bin/cc")

    calls: list[Path] = []
    calls_lock = threading.Lock()

    def compile_once(
        command: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = Path(command[-1])
        with calls_lock:
            calls.append(output)
        if sys.platform == "emscripten":
            from tests._concurrent import suspend

            suspend(0.05)
        else:
            time.sleep(0.05)
        output.write_bytes(b"shared-library")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_grammar.subprocess, "run", compile_once)
    checked: list[Path] = []
    monkeypatch.setattr(_grammar, "_require_target_architectures", checked.append)

    def build(_index: int) -> Path:
        return _grammar._compile_parser(snapshot, "v0.test")

    if sys.platform == "emscripten":
        from tests._concurrent import overlapping

        results = tuple(overlapping(build, 2, 2))
    else:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(executor.map(build, range(2)))

    assert results[0] == results[1]
    assert results[0].read_bytes() == b"shared-library"
    assert len(calls) == 1
    assert calls[0].parent.name.startswith("build-")
    assert checked[0] == calls[0]
    assert checked[1:] == [results[0]]


def test_windows_compile_commands_emit_dlls_without_posix_flags() -> None:
    src = Path("C:/qvr/src")
    sources = (src / "parser.c", src / "scanner.c")
    output = Path("C:/cache/build/qvr.dll")

    msvc = _grammar._compile_command(
        "cl.exe",
        src,
        sources,
        output,
        platform_name="win32",
    )
    assert "/LD" in msvc
    assert f"/OUT:{output}" in msvc
    assert "-fPIC" not in msvc

    mingw = _grammar._compile_command(
        "gcc.exe",
        src,
        sources,
        output,
        platform_name="win32",
    )
    assert "-shared" in mingw
    assert "-fPIC" not in mingw
    assert mingw[-1].endswith("qvr.dll")


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_macos_compile_command_builds_for_the_loading_architecture(
    machine: str,
) -> None:
    src = Path("/qvr/src")
    command = _grammar._compile_command(
        "cc",
        src,
        (src / "parser.c",),
        Path("/cache/build/qvr.dylib"),
        platform_name="darwin",
        machine=machine,
    )
    position = command.index("-arch")
    assert command[position + 1] == machine


def test_linux_compile_command_names_no_architecture() -> None:
    src = Path("/qvr/src")
    command = _grammar._compile_command(
        "cc",
        src,
        (src / "parser.c",),
        Path("/cache/build/qvr.so"),
        platform_name="linux",
        machine="x86_64",
    )
    assert "-arch" not in command


def test_compiled_parsers_are_cached_per_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot"
    src = snapshot / "source/src"
    src.mkdir(parents=True)
    (src / "parser.c").write_text("/* parser */", encoding="utf-8")
    (src / "grammar.json").write_text("{}", encoding="utf-8")
    (src / "node-types.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(
        _grammar.tempfile, "gettempdir", lambda: str(tmp_path / "cache")
    )
    monkeypatch.setattr(_grammar, "_compiler_for_platform", lambda: "/usr/bin/cc")
    built: list[list[str]] = []

    def fake_run(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        built.append(command)
        Path(command[-1]).write_bytes(b"shared-library")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_grammar.subprocess, "run", fake_run)
    checked: list[Path] = []
    monkeypatch.setattr(_grammar, "_require_target_architectures", checked.append)
    paths = []
    for machine in ("arm64", "x86_64"):
        monkeypatch.setattr(_grammar.platform, "machine", lambda m=machine: m)
        paths.append(_grammar._compile_parser(snapshot, "v0.test"))
    assert paths[0] != paths[1]
    assert paths[0].parent.name.endswith("-arm64")
    assert paths[1].parent.name.endswith("-x86_64")
    assert len(built) == 2
    assert [Path(command[-1]) for command in built] == checked


def test_experiment_let_migration_preserves_released_source() -> None:
    from quivers.cli.migrations.v0_75_0_to_v0_76_0 import FEATURES

    for feature in FEATURES:
        for probe in feature.probes:
            assert compose_migration("v0.75.0", "v0.76.0")(probe.source) == probe.source


def test_v077_frozen_grammar_keeps_local_arrow_composition() -> None:
    source = (
        b"program product : A -> C\n    let composite = f >> g\n    return composite\n"
    )
    assert _manifest.snapshot_for("v0.77.0") == "v0.77.0"
    assert (
        len({commit_id(revision) for revision in ("v0.76.0", "v0.77.0", "HEAD")}) == 3
    )
    assert ("v0.76.0", "v0.77.0") not in IDENTITY_PAIRS
    assert compose_migration("v0.77.0", "HEAD")(source) == source


def test_v078_frozen_grammar_keeps_local_tensor_and_postfix_at_head() -> None:
    source = b"""program pair : A -> C
    let closed = (f @ g).trace(A).dagger
    return closed
"""
    assert _manifest.snapshot_for("v0.78.0") == "v0.78.0"
    assert _manifest.snapshot_for("v0.79.0") == "v0.78.0"
    # The v0.86.0 grammar extends the schema used since v0.78.0.
    assert commit_id("v0.77.0") != commit_id("v0.78.0") != commit_id("HEAD")
    assert commit_id("v0.84.0") == commit_id("v0.78.0")
    assert commit_id("v0.79.0") == commit_id("v0.78.0")
    assert ("v0.77.0", "v0.78.0") not in IDENTITY_PAIRS
    assert ("v0.78.0", "v0.79.0") in IDENTITY_PAIRS
    assert ("v0.79.0", "v0.80.0") in IDENTITY_PAIRS
    assert ("v0.80.0", "v0.81.0") in IDENTITY_PAIRS
    assert ("v0.81.0", "v0.82.0") in IDENTITY_PAIRS
    assert ("v0.82.0", "v0.83.0") in IDENTITY_PAIRS
    assert ("v0.83.0", "v0.84.0") not in IDENTITY_PAIRS
    assert ("v0.84.0", "v0.85.0") in IDENTITY_PAIRS
    assert _manifest.snapshot_for("v0.85.0") == "v0.84.0"
    assert commit_id("v0.85.0") == commit_id("v0.84.0")
    assert compose_migration("v0.84.0", "v0.85.0")(source) == source
    assert ("v0.85.0", "v0.86.0") not in IDENTITY_PAIRS
    assert ("v0.86.0", "v0.87.0") in IDENTITY_PAIRS
    assert ("v0.87.0", "v0.88.0") in IDENTITY_PAIRS
    assert ("v0.88.0", "v0.89.0") in IDENTITY_PAIRS
    assert ("v0.89.0", "v0.90.0") not in IDENTITY_PAIRS
    assert ("v0.90.0", "v0.91.0") in IDENTITY_PAIRS
    assert ("v0.91.0", "v0.92.0") in IDENTITY_PAIRS
    assert ("v0.92.0", "v0.93.0") in IDENTITY_PAIRS
    assert ("v0.93.0", "v0.94.0") in IDENTITY_PAIRS
    assert ("v0.94.0", "v0.95.0") in IDENTITY_PAIRS
    assert ("v0.95.0", "v0.96.0") in IDENTITY_PAIRS
    # the release hop carries the release's feature rewrites and refusals
    assert ("v0.96.0", "v0.97.0") not in IDENTITY_PAIRS
    assert ("v0.97.0", "v0.98.0") not in IDENTITY_PAIRS
    assert ("v0.98.0", "HEAD") in IDENTITY_PAIRS
    assert _manifest.snapshot_for("v0.98.0") == "v0.98.0"
    assert commit_id("v0.97.0") != commit_id("v0.98.0") == commit_id("HEAD")
    assert _manifest.snapshot_for("v0.97.0") == "v0.97.0"
    assert commit_id("v0.97.0") != commit_id("HEAD")
    assert compose_migration("v0.97.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.95.0") == _manifest.snapshot_for("v0.94.0")
    assert commit_id("v0.95.0") == commit_id("v0.94.0")
    assert compose_migration("v0.94.0", "v0.95.0")(source) == source
    assert _manifest.snapshot_for("v0.96.0") == _manifest.snapshot_for("v0.95.0")
    assert commit_id("v0.96.0") == commit_id("v0.95.0")
    assert compose_migration("v0.95.0", "v0.96.0")(source) == source
    assert _manifest.snapshot_for("v0.94.0") == _manifest.snapshot_for("v0.93.0")
    assert commit_id("v0.94.0") == commit_id("v0.93.0")
    assert compose_migration("v0.93.0", "v0.94.0")(source) == source
    assert _manifest.snapshot_for("v0.91.0") == "v0.90.0"
    assert commit_id("v0.91.0") == commit_id("v0.90.0")
    assert compose_migration("v0.90.0", "v0.91.0")(source) == source
    assert _manifest.snapshot_for("v0.92.0") == "v0.90.0"
    assert commit_id("v0.92.0") == commit_id("v0.91.0")
    assert compose_migration("v0.91.0", "v0.92.0")(source) == source
    assert _manifest.snapshot_for("v0.93.0") == "v0.90.0"
    assert commit_id("v0.93.0") == commit_id("v0.92.0")
    assert compose_migration("v0.92.0", "v0.93.0")(source) == source
    assert _manifest.snapshot_for("v0.90.0") == "v0.90.0"
    assert compose_migration("v0.90.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.89.0") == "v0.86.0"
    assert commit_id("v0.89.0") == commit_id("v0.88.0")
    assert compose_migration("v0.88.0", "v0.89.0")(source) == source
    assert _manifest.snapshot_for("v0.88.0") == "v0.86.0"
    assert commit_id("v0.88.0") == commit_id("v0.87.0")
    assert compose_migration("v0.87.0", "v0.88.0")(source) == source
    assert _manifest.snapshot_for("v0.87.0") == "v0.86.0"
    assert commit_id("v0.87.0") == commit_id("v0.86.0")
    assert compose_migration("v0.86.0", "v0.87.0")(source) == source
    assert _manifest.snapshot_for("v0.86.0") == "v0.86.0"
    # the working grammar extends the v0.86.0 schema through the open hop
    assert commit_id("v0.86.0") != commit_id("HEAD")
    assert compose_migration("v0.78.0", "HEAD")(source) == source
    assert compose_migration("v0.79.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.80.0") == "v0.78.0"
    assert commit_id("v0.80.0") == commit_id("v0.79.0")
    assert compose_migration("v0.80.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.81.0") == "v0.78.0"
    assert commit_id("v0.81.0") == commit_id("v0.80.0")
    assert compose_migration("v0.81.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.82.0") == "v0.78.0"
    assert commit_id("v0.82.0") == commit_id("v0.81.0")
    assert compose_migration("v0.82.0", "HEAD")(source) == source
    assert _manifest.snapshot_for("v0.83.0") == "v0.78.0"
    assert commit_id("v0.83.0") == commit_id("v0.82.0")
    assert compose_migration("v0.83.0", "HEAD")(source) == source
    assert compose_migration("v0.84.0", "HEAD")(source) == source
    assert compose_migration("v0.85.0", "HEAD")(source) == source
    assert compose_migration("v0.86.0", "HEAD")(source) == source


def test_macos_compile_command_takes_archflags_when_no_machine_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARCHFLAGS", "-arch x86_64 -arch arm64")
    src = Path("/qvr/src")
    command = _grammar._compile_command(
        "cc",
        src,
        (src / "parser.c",),
        Path("/cache/build/qvr.dylib"),
        platform_name="darwin",
    )
    flags = command[: command.index("-I")]
    assert flags[-4:] == ["-arch", "x86_64", "-arch", "arm64"]


def test_a_cached_parser_for_another_architecture_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    library = tmp_path / "qvr.dylib"
    library.write_bytes(b"")

    def refuse(path: Path) -> None:
        raise OSError(f"{path} was built for x86_64, but this process needs arm64")

    monkeypatch.setattr(_grammar, "_require_target_architectures", refuse)
    with pytest.raises(
        _grammar.HistoricalGrammarUnavailable,
        match=r"cached QVR parser v0\.97\.0 cannot load here: .* built for x86_64",
    ):
        _grammar._loadable(library, "v0.97.0")
