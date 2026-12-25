"""Test typed score migration through both published parser snapshots."""

from pathlib import Path

import pytest

from quivers.cli.migrations import MigrationError, compose_migration
from quivers.dsl import parse
from quivers.dsl.parser import ParseError


def test_score_binding_migration_preserves_released_spellings_and_source_bytes():
    released = (
        b"# Keep this comment and the CRLF line endings.\r\n"
        b"define pair_weight(x : Real) : Real !{} =\r\n"
        b"    return x\r\n"
        b"\r\n"
        b"define run(x : Real) : Real !{} =\r\n"
        b"    pair_weight(x)\r\n"
    )
    migrate = compose_migration("v0.70.0", "HEAD")
    assert migrate(released) == released
    with pytest.raises(MigrationError, match=r"v0\.70\.0"):
        migrate(b"define pair : Real = pair_weight()\n")


@pytest.mark.parametrize("revision", ("weighted-total-long", "legacy-score-heads"))
def test_scores_migrate_from_both_old_parser_snapshots(revision):
    old = (
        b"#! Query documentation.\r\n"
        b"relation_score pair : Real [operation=pair_weight, relation=channel] # End.\r\n"
        b"string_graph_score tree : LogWeight [operation=tree_log_prob, graph=chain]\r\n"
        b"relation_score odds : LogWeight [operation=conditional_log_prob]\r\n"
        b"string_graph_score mass : Real [operation=tree_partition]\r\n"
        b"\r\n"
        b"define relation_score(x : Real) : Real !{} =\r\n"
        b"    return x\r\n"
        b"\r\n"
        b"define string_graph_score(x : Real) : Real !{} =\r\n"
        b"    relation_score(x)\r\n"
    )
    expected = (
        b"#! Query documentation.\r\n"
        b"define pair : Real = pair_weight(channel) # End.\r\n"
        b"define tree : LogWeight = tree_log_prob(chain)\r\n"
        b"define odds : LogWeight = conditional_log_prob()\r\n"
        b"define mass : Real = tree_partition()\r\n"
    )
    expected += old[old.index(b"\r\n\r\n") + 2 :]
    revised = compose_migration(revision, "HEAD")(old)
    assert revised == expected
    assert compose_migration("HEAD", "HEAD")(revised) == revised
    with pytest.raises(ParseError):
        parse(old)


def test_interior_score_comments_survive_in_order_and_outside_bytes_are_preserved():
    old = (
        "#! Scores with comments.\r\n"
        "relation_score #{open}# pair : Real #{type}# [#{[operation=}# operation "
        "#{equals}# = #{recipe}# pair_weight #{comma}# , #{relation}# relation "
        "#{name = }# = #{alphabet é}# channel #{]}# ] #{tail}# # trailing\r\n"
        "string_graph_score mass : Real [operation=tree_partition #{empty operand}#]\r\n"
        "# Outside.\r\n"
    ).encode()
    revised = compose_migration("legacy-score-heads", "HEAD")(old)
    assert revised.startswith(
        b"#! Scores with comments.\r\ndefine #{open}# pair : Real"
    )
    assert revised.endswith(b"# Outside.\r\n")
    assert revised.count(b"\r\n") == old.count(b"\r\n")
    assert b"\n" not in revised.replace(b"\r\n", b"")
    ordered = tuple(
        revised.index(comment.encode())
        for comment in (
            "#{open}#",
            "#{type}#",
            "#{[operation=}#",
            "#{equals}#",
            "#{recipe}#",
            "#{comma}#",
            "#{relation}#",
            "#{name = }#",
            "#{alphabet é}#",
            "#{]}#",
            "#{tail}#",
            "# trailing",
            "#{empty operand}#",
        )
    )
    assert ordered == tuple(sorted(set(ordered)))
    pair, mass = parse(revised).statements
    assert pair.relation == "channel"
    assert mass.graph is None


@pytest.mark.parametrize(
    "old",
    (
        b"relation_score invalid : Real [operation=pair_weight, graph=chain]\n",
        b"string_graph_score invalid : Real [operation=tree_partition, graph=]\n",
        b"relation_score invalid : Real [operation=tree_partition]\n",
        b"relation_score invalid : Real [operation=pair_weight, operation=pair_weight]\n",
    ),
)
def test_malformed_legacy_scores_are_refused(old):
    with pytest.raises(MigrationError, match="legacy-score-heads"):
        compose_migration("legacy-score-heads", "HEAD")(old)


def test_compact_predecessor_migrates_legacy_scores_beside_short_resumptions():
    fixture = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "released-v0.97.0"
        / "bounded-weighted-total.qvr"
    ).read_bytes()
    existing = b"\ndefine typed : Real = path_entropy()\n"
    old = (
        b"string_graph_score bound : LogWeight [operation=tree_log_prob, graph=chain]\n"
    )
    expected = b"define bound : LogWeight = tree_log_prob(chain)\n"
    source = fixture + existing + old
    assert compose_migration("legacy-score-heads", "HEAD")(source) == (
        compose_migration("v0.97.0", "HEAD")(fixture + existing + expected)
    )
    with pytest.raises(MigrationError, match="weighted-total-long"):
        compose_migration("weighted-total-long", "HEAD")(source)
