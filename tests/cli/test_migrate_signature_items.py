"""The signature items of the open release hop keep released source unchanged.

Program and module specifications and ``include`` are new constructs, so
every released file migrates byte for byte with an unchanged tree, words
spelled ``include`` and ``returns`` stay identifiers, and the new forms
parse only in the working grammar.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import MigrationError
from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "signature_items"
)

_NEW_FORMS = {
    "program-spec": b"""object Row : FinSet 4
signature Drawing
    program draw(scale : Real) : Row -> Row returns Real
""",
    "module-spec": b"""signature Carrier
    family T : Type
signature Outer
    module Inner : Carrier
""",
    "include": b"""signature Carrier
    family T : Type
signature Monoid
    include Carrier
""",
}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    """A released source parses to the same tree and migrates unchanged.

    Parameters
    ----------
    probe : IdentityProbe
        The probe.
    """
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


@pytest.mark.parametrize("source", _NEW_FORMS.values(), ids=list(_NEW_FORMS))
def test_each_new_form_needs_the_working_grammar(source: bytes) -> None:
    """A specification or inclusion does not parse in the released grammar.

    Parameters
    ----------
    source : bytes
        A source using one new form.
    """
    with pytest.raises(MigrationError, match="v0.89.0"):
        parse_at(release.SOURCE_REVISION, source)
    parse_at(release.TARGET_REVISION, source)


def test_the_feature_declares_both_contextual_keywords() -> None:
    assert {(item.word, item.policy) for item in _FEATURE.keywords} == {
        ("include", "contextual"),
        ("returns", "contextual"),
    }
