"""Top-level Module model: the root of every parsed .qvr file."""

import didactic.api as dx

from quivers.dsl.ast_nodes.declarations import Statement
from quivers.dsl.ast_nodes.testing import TestDecl


class Module(dx.Model):
    """A complete .qvr program (sequence of statements).

    Parameters
    ----------
    statements
        The module's code, in source order.
    tests
        Its ``test``, ``property`` and ``example`` declarations, and the
        examples written in its doc comments, in source order. They check
        the code and are not part of it: the compiler and the content of
        the code never include them.
    """

    statements: tuple[Statement, ...] = dx.field(default_factory=tuple)
    tests: tuple[TestDecl, ...] = dx.field(default_factory=tuple)


__all__ = ["Module"]
