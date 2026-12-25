"""The ``semiring`` option becomes a header parameter naming a std.semiring instance."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli._markdown_migration import migrate_markdown
from quivers.dsl import loads
from quivers.qiec import QiecModule
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.foreign import SemiringSum
from tests.cli._migration_support import (
    assert_migrates,
    assert_refused,
    migrate_feature,
    migrate_release,
)


def _no_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """A page here has no ``compile: file`` blocks to migrate together."""
    raise AssertionError(f"unexpected package files {files!r}")


FEATURE = "semiring_parameters"

GRAMMAR = """\
object Term : FinSet 8

deduction Attach : Term -> Term [semiring=SEMIRING, start=S, depth=6]
    atoms S, NP, VP, PP, V, P, span, saw, man, telescope, with, a
    rule s_np_vp : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    rule vp_v_np : span(I, K, V), span(K, J, NP) |- span(I, J, VP) #[learnable]
    rule vp_vp_pp : span(I, K, VP), span(K, J, PP) |- span(I, J, VP) #[learnable]
    rule np_np_pp : span(I, K, NP), span(K, J, PP) |- span(I, J, NP) #[learnable]
    rule pp_p_np : span(I, K, P), span(K, J, NP) |- span(I, J, PP) #[learnable]
    lexicon
        "I"         : NP = a
        "saw"       : V  = saw
        "man"       : NP = man
        "telescope" : NP = telescope
        "with"      : P  = with
"""

SENTENCE = "I saw man with telescope".split()

#: The answer of the attachment grammar in each semiring at v0.72.0: two
#: derivations, every weight the unit.
EXPECTED = {
    "LogProb": 0.6931471805599453,
    "Viterbi": 0.0,
    "Boolean": 1.0,
    "Counting": 2.0,
}


@pytest.mark.parametrize("instance", sorted(EXPECTED))
def test_each_option_becomes_the_instance_with_the_same_answer(instance: str) -> None:
    source = GRAMMAR.replace("SEMIRING", instance)
    migrated = migrate_release(source).decode()
    assert f"deduction Attach[S = std.semiring.{instance}] :" in migrated
    assert "semiring=" not in migrated
    assert migrated.startswith("import std.semiring\n\nobject Term : FinSet 8\n")
    program = loads(migrated)
    weight = program.deductions["Attach"](SENTENCE).goal_weight()
    assert float(weight) == pytest.approx(EXPECTED[instance], abs=1e-6)


def test_the_instance_carries_the_kernel_semiring_the_option_chose() -> None:
    """The handlers of an explicit LogProb deduction are those of the default."""
    migrated = migrate_release(GRAMMAR.replace("SEMIRING", "LogProb")).decode()
    default = GRAMMAR.replace("semiring=SEMIRING, ", "")
    explicit = loads(migrated).qiec
    implicit = loads(default).qiec
    assert explicit is not None and implicit is not None

    def sums(module: QiecModule) -> list[SemiringSum]:
        return [
            handler.foreign
            for handler in module.handlers
            if isinstance(handler.foreign, SemiringSum)
        ]

    assert sums(explicit) == sums(implicit)
    explicit_hashes = module_hashes(explicit)
    implicit_hashes = module_hashes(implicit)
    names = [computation.name for computation in implicit.computations]
    assert [computation.name for computation in explicit.computations] == names
    for name in names:
        assert (
            explicit_hashes.declaration("computation", name).hash
            == implicit_hashes.declaration("computation", name).hash
        )


def test_only_the_first_deduction_brings_the_import() -> None:
    source = (
        GRAMMAR.replace("SEMIRING", "Viterbi")
        + "\n"
        + GRAMMAR.split("\n", 2)[2]
        .replace("Attach", "Second")
        .replace("SEMIRING", "Counting")
    )
    migrated = migrate_feature(FEATURE, source).decode()
    assert migrated.count("import std.semiring") == 1
    assert "deduction Second[S = std.semiring.Counting] :" in migrated


def test_crlf_and_comments_are_kept() -> None:
    source = (
        b"# a grammar\r\nobject Term : FinSet 4\r\n\r\n"
        b"deduction G : Term -> Term [start=B, semiring=Boolean] # recognize\r\n"
        b"    atoms A, B\r\n    rule ab : A |- B\r\n"
    )
    expected = (
        b"import std.semiring\r\n\r\n# a grammar\r\nobject Term : FinSet 4\r\n\r\n"
        b"deduction G[S = std.semiring.Boolean] : Term -> Term [start=B] # recognize\r\n"
        b"    atoms A, B\r\n    rule ab : A |- B\r\n"
    )
    assert_migrates(source, expected, feature=FEATURE)


def test_an_unknown_semiring_is_refused_at_its_value_with_the_instances() -> None:
    source = "deduction G : Term -> Term [start=S, semiring=Inside]\n    atoms S\n"
    assert_refused(
        source,
        line=1,
        column=47,
        contains="the instances are LogProb, Viterbi, Boolean, Counting, Tropical, Godel",
        feature=FEATURE,
    )


def test_a_cumulative_markdown_page_migrates_prefix_stably(tmp_path: Path) -> None:
    text = (
        "Text.\n\n<!-- compile: cumulative -->\n```qvr\nobject Term : FinSet 4\n\n"
        "deduction G : Term -> Term [semiring=Counting, start=B]\n"
        "    atoms A, B\n    rule ab : A |- B\n```\n\n"
        "More.\n\n<!-- compile: cumulative -->\n```qvr\n"
        "deduction H : Term -> Term [semiring=Boolean, start=B]\n"
        "    atoms A, B\n    rule ab : A |- B\n```\n"
    )
    result = migrate_markdown(
        text,
        lambda source: migrate_feature(FEATURE, source),
        path=tmp_path / "page.md",
        literate=False,
        migrate_package=_no_package,
    )
    assert result.text.count("import std.semiring") == 1
    assert (
        "```qvr\nimport std.semiring\n\nobject Term : FinSet 4\n\n"
        "deduction G[S = std.semiring.Counting] : Term -> Term [start=B]\n"
    ) in result.text
    assert (
        "```qvr\ndeduction H[S = std.semiring.Boolean] : Term -> Term [start=B]\n"
        in (result.text)
    )
