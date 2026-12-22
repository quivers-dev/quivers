"""The parse-tree kinds that declare tests, by the kind of test each declares."""

from __future__ import annotations

from quivers.dsl.ast_nodes.testing import TestKind

TEST_KINDS: dict[str, TestKind] = {
    "test_decl": "test",
    "property_decl": "property",
    "example_decl": "example",
}
"""The declaration vertices that declare test bodies, by the kind each
declares."""

__all__: list[str] = []
