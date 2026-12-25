"""Top-level Module model: the root of every parsed .qvr file."""

import didactic.api as dx

from quivers._values import ValueModel
from quivers.dsl.ast_nodes.declarations import DeductionDecl, Statement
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


# How each scope of a program writes the items and modules it reaches.
#
# A flat program names every declaration by its module's display and its
# name, ``syntax.lambda:Term``, a name no source writes. A refusal is read
# where its line is, and the source there writes an item through that
# region's scope. Module elaboration records, for each region a flat line
# can belong to, the spelling its scope gives every item and module it can
# reach, and the reporters write the names a refusal mentions through the
# record of the refused line (`quivers.dsl.modules.elaborate.written_item`).


class WrittenName(dx.Model):
    """One name of a flat program and how a scope writes it.

    Attributes
    ----------
    flat : str
        A flat item name, ``display:name``, or a module display.
    written : str
        Its spelling in the scope. For a module it is the prefix its items
        are written with, empty for the module the scope declares the
        items of, whose items it writes bare.
    """

    flat: str
    written: str


class ScopeSpelling(dx.Model):
    """How one region's scope writes the items and modules it reaches.

    Attributes
    ----------
    first_line, last_line : int
        The flat lines the region spans, both included.
    items : tuple[WrittenName, ...]
        Each item the scope writes bare, by its flat name: its own
        declarations and those of the regions around it that no inner
        declaration shadows, and the items its imports list or its opens
        bring in under one origin.
    modules : tuple[WrittenName, ...]
        Each module the scope reaches by a name, by its display: its own
        module (written empty), its module declarations and bindings, the
        modules its imports name by alias or path, and its module
        parameters, innermost first.
    instances : tuple[str, ...]
        For a region of generic code, the display of its own module at
        each application the run-time program holds. Every one is written
        empty, so a refusal at one of them says which it is.
    """

    first_line: int
    last_line: int
    items: tuple[WrittenName, ...] = ()
    modules: tuple[WrittenName, ...] = ()
    instances: tuple[str, ...] = ()

    def item(self, flat: str) -> str | None:
        """How the scope writes an item bare.

        Parameters
        ----------
        flat : str
            The item's flat name.

        Returns
        -------
        str | None
            The bare name, or None when the scope reaches the item only
            through its module, if at all.
        """
        for entry in self.items:
            if entry.flat == flat:
                return entry.written
        return None

    def module(self, display: str) -> str | None:
        """How the scope writes a module.

        Parameters
        ----------
        display : str
            The module's display.

        Returns
        -------
        str | None
            The prefix its items are written with, empty for the scope's
            own module, or None when the scope names the module nowhere.
        """
        for entry in self.modules:
            if entry.flat == display:
                return entry.written
        return None


class Spellings(dx.Model):
    """The scope spellings of every region of a flat program.

    Attributes
    ----------
    scopes : tuple[ScopeSpelling, ...]
        One record per region, files included.
    """

    scopes: tuple[ScopeSpelling, ...] = ()

    def at(self, line: int) -> ScopeSpelling | None:
        """The record of the innermost region a flat line belongs to.

        Parameters
        ----------
        line : int
            A flat line.

        Returns
        -------
        ScopeSpelling | None
            The record of the smallest region spanning the line, or None
            for a line no region spans (a generated witness, or no line).
        """
        spanning = [
            scope
            for scope in self.scopes
            if scope.first_line <= line <= scope.last_line
        ]
        if not spanning:
            return None
        return min(spanning, key=lambda scope: scope.last_line - scope.first_line)

    def qualified_names(self) -> frozenset[str]:
        """The flat names no source writes: those qualified by a module.

        Returns
        -------
        frozenset[str]
            The flat name of every item some region reaches bare that is
            not a root item, whose flat name is its own. A module's own
            region reaches each of its items bare, so every item of an
            emitted module but the root's is among them.
        """
        return frozenset(
            entry.flat
            for scope in self.scopes
            for entry in scope.items
            if ":" in entry.flat
        )

    def parameters(self) -> frozenset[str]:
        """The displays of the module parameters the scopes name, ``F#K``.

        Returns
        -------
        frozenset[str]
            The displays. The items of a parameter are its signature's, so
            no region declares them and no record lists them; a name is one
            of them when a parameter's display qualifies it.
        """
        return frozenset(
            entry.flat
            for scope in self.scopes
            for entry in scope.modules
            if "#" in entry.flat
        )


class DeductionBound(dx.Model):
    """What generic code knows of the deduction of a module parameter.

    Parameters
    ----------
    name
        The parameter's flat name, which an interpretation over the
        parameter names as its deduction and which qualifies the
        parameter's families.
    declaration
        The bound's signature as a deduction extending it alone, composed:
        the rules and structural laws every argument has.
    algebra
        The shipped algebra realizing the bound's semiring.
    carrier_name
        The kernel type holding its elements.
    """

    name: str
    declaration: DeductionDecl
    algebra: str
    carrier_name: str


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
    spellings
        In the flat program of a module graph, how each region's scope
        writes the items and modules it reaches, which a refusal's names
        are written through; ``None`` for a module read alone, whose
        refusals name its items as it declares them.
    deduction_families
        The families of a checking program that stand for the ones the
        deduction of a module parameter generates, by name: its items, the
        slots its bound leaves open, and the families of its queries. A
        deduction generates the instances of a class at its families where
        they are called, and so does its stand-in; the abstract type of a
        module signature has the instances the signature states.
    bounds
        For a checking program, the bound of each deduction parameter an
        interpretation folds the certificates of.
    """

    statements: tuple[Statement, ...] = dx.field(default_factory=tuple)
    tests: tuple[TestDecl, ...] = dx.field(default_factory=tuple)
    experiments: tuple[ExperimentDecl, ...] = dx.field(default_factory=tuple)
    imported: ImportedCode | None = None
    checking: bool = False
    abstract: tuple[str, ...] = dx.field(default_factory=tuple)
    specialized: tuple[str, ...] = dx.field(default_factory=tuple)
    spellings: Spellings | None = None
    deduction_families: tuple[str, ...] = dx.field(default_factory=tuple)
    bounds: tuple[DeductionBound, ...] = dx.field(default_factory=tuple)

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


__all__ = ["DeductionBound", "ImportedCode", "LineSpan", "Module"]
