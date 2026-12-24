"""Top-level Module model: the root of every parsed .qvr file."""

import didactic.api as dx

from quivers._values import ValueModel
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


class ImportedModule(dx.Model):
    """One source module of a flat program.

    Parameters
    ----------
    name
        The prefix of its declarations' flat names, its module path.
    lines
        Its lines in the flat program.
    imports
        The modules and holes its code can reach, directly or through the
        modules it imports, sorted.
    """

    name: str
    lines: LineSpan
    imports: tuple[str, ...] = ()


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
    sources
        The flat-name prefixes of the source modules of the program, the
        root's first: the boundaries of lexical scope, so that a
        declaration of an enclosing source module is never read for a
        module it merely shares a path prefix with.
    modules
        Each source module with its lines and what it can reach, the root
        first.
    """

    lines: LineSpan
    builtins: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    modules: tuple[ImportedModule, ...] = ()


class Module(ValueModel):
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
    checking
        Whether the module is a flat program's checking program, which
        checks generic code at its parameters' signatures and is never
        run.
    abstract
        The computations a checking program states and does not define,
        by name: the members of functor parameters and sealed modules,
        each declared at its specified type with a body that is never run.
        Code that needs a property of one, such as a guard that must
        terminate, is checked relative to it, and each instance discharges
        the property on the member it supplies.
    specialized
        The computations of a run program that specialize generic code (a
        functor's body, a computation with module parameters) at an
        instance, by name. The checking program judged their case analyses
        once, against the parameters' signatures, where a deduction bound
        admits constructors an instance may lack, so lowering does not
        judge their coverage or redundancy again.
    """

    statements: tuple[Statement, ...] = dx.field(default_factory=tuple)
    tests: tuple[TestDecl, ...] = dx.field(default_factory=tuple)
    experiments: tuple[ExperimentDecl, ...] = dx.field(default_factory=tuple)
    imported: ImportedCode | None = None
    checking: bool = False
    abstract: tuple[str, ...] = dx.field(default_factory=tuple)
    specialized: tuple[str, ...] = dx.field(default_factory=tuple)

    @dx.model_validator()
    def _validate_abstract(self) -> None:
        """Refuse what a module may not hold, given whether it is run.

        Raises
        ------
        ValueError
            If a module that is not a checking program states an abstract
            computation (a module that runs defines every computation it
            calls), or a checking program names a specialized computation.
        """
        if self.abstract and not self.checking:
            raise ValueError(
                "only a checking program states abstract computations, and "
                f"this module is run: it must define {self.abstract[0]!r}"
            )
        if self.specialized and self.checking:
            raise ValueError(
                "a checking program judges generic code itself, so it has no "
                f"specialized computations, and it names {self.specialized[0]!r}"
            )


__all__ = ["ImportedCode", "LineSpan", "Module"]
