"""Top-level Module model: the root of every parsed .qvr file."""

import didactic.api as dx

from quivers.dsl.ast_nodes.declarations import Statement
from quivers.dsl.ast_nodes.experiments import ExperimentDecl
from quivers.dsl.ast_nodes.testing import TestDecl


class LineSpan(dx.Model):
    """A run of consecutive source lines, both ends included.

    Parameters
    ----------
    first
        The first line.
    last
        The last line.
    """

    first: int
    last: int

    def holds(self, line: int) -> bool:
        """Whether a line lies in the span.

        Parameters
        ----------
        line : int
            A source line.

        Returns
        -------
        bool
            Whether ``first <= line <= last``.
        """
        return self.first <= line <= self.last


class ImportedCode(dx.Model):
    """Where a flat program's imported modules are, and what builtins they name.

    Parameters
    ----------
    lines
        The flat lines of the imported modules' sources, which follow the
        root module's own lines.
    builtins
        The names their code writes that no module declares and no import
        brings in, sorted: the builtins it names, such as ``exp`` or
        ``Normal``.
    """

    lines: LineSpan
    builtins: tuple[str, ...] = ()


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
    experiments
        Its ``experiment`` declarations, in source order. An experiment
        runs the code and is not part of it, so, like a test, it is kept
        out of the statements the compiler and the content hashes read.
    imported
        In the flat program of a module graph, the imported modules' code.
        A builtin it names is read as the builtin, never as a declaration
        of the root module of the same name. ``None`` for a module that
        imports nothing.
    """

    statements: tuple[Statement, ...] = dx.field(default_factory=tuple)
    tests: tuple[TestDecl, ...] = dx.field(default_factory=tuple)
    experiments: tuple[ExperimentDecl, ...] = dx.field(default_factory=tuple)
    imported: ImportedCode | None = None


__all__ = ["ImportedCode", "LineSpan", "Module"]
