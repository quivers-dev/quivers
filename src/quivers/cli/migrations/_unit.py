"""The files a migration rewrites together, and what their source means.

Most rewrites of a release hop read one file's parse: a renamed keyword, a
moved token, a cut construct. Some cannot, because what the source means
at the source revision depends on declarations elsewhere: the type an axis
name denotes, the module a functor is applied to, the instances a generic
declaration has. A `MigrationUnit` is the set of files migrated together
(the modules of a workspace, the files named on one command line, or one
fenced documentation block), and a `FileContext` gives a feature's
collector the unit, the file it is migrating, and the meaning of its
source, resolved by the compiler's own front end over the unit as it
stands before the hop: every file of the unit is read from the unit, never
from disk, so a hop later in a chain sees what the earlier hops wrote.

A unit is migrated whole. Every file's edits are computed before any file
is written, and a refusal in any file refuses the unit, so a partly
migrated workspace never exists. A feature may also attach a `MigrationNote`
to a position: a site the hop leaves unchanged that the author should
review, such as a generic declaration no instance in the unit fixes.

Resolution is lazy: a unit whose files need no meaning is never resolved.
A file is resolved as the root of its own module graph. A module of a
package is read in its package's build, resolved from its manifest, with
every module of the unit read from the unit; a loose file resolves its
imports among the unit's files and then beside itself.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable
from quivers.cli.migrations._readings import (
    accepts_codomain,
    read_searches,
    reads_as_compiler,
    reads_single_number_lengths,
    refusal_at,
    release_reads,
    release_searches,
)
from quivers.dsl._axis_elaboration import (
    AXIS_OBSERVER,
    TABULATION_OBSERVER,
    KernelCallObservation,
    SelectionObservation,
)
from quivers.dsl.ast_nodes import ProgramDecl, QiecFamilyDecl, QiecTypeBinder
from quivers.dsl.ast_nodes.module import ScopeSpelling
from quivers.dsl.compiler import CompileError
from quivers.dsl.compiler._checked_verdicts import (
    DirectVerdicts,
    using_checked_verdicts,
)
from quivers.dsl.deduction_data import ConstructorPlaceError
from quivers.dsl.deduction_schemata import IndexValueNameError
from quivers.dsl.loading import check_past_codomains
from quivers.dsl.modules import (
    ChainLoader,
    MappingLoader,
    ModuleGraph,
    load_source_graph,
)
from quivers.dsl.modules.elaborate import ModuleSystem, RegionRef
from quivers.dsl.modules.errors import ModuleError, SourceLocation
from quivers.dsl.modules.identity import HoleModule, parse_module_path
from quivers.dsl.program_elaboration import (
    CODOMAIN_DRAW_OBSERVER,
    DRAW_BUNDLE_OBSERVER,
    ELEMENT_PARAMETER_OBSERVER,
    CODOMAIN_OBSERVER,
    DRAW_OBSERVER,
    CodomainDraw,
    DrawBundle,
    ElementParameter,
    CodomainElement,
    CodomainFactor,
    CodomainRefusal,
    ReportedDraw,
    single_number_lengths,
)
from quivers.dsl.modules.interpret import FlatProgram, interpret, symbol_flat_name
from quivers.dsl.modules.resolve import Resolution
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import PreparedSources, keeping_prepared_sources
from quivers.dsl.source_files import sources_loaded
from quivers.dsl.step_resolution import StepResolutionError
from quivers.dsl.tensor_sites import TensorSite, tensor_sites
from quivers.qiec.abstract_families import representative_name
from quivers.qiec.axes import FAMILY_ITEM_AXIS_OBSERVER
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.checking import KernelError
from quivers.qiec.types import INT, IndexTerm, TypeExpr, render_static
from quivers.packages.lockfile import LockfileError
from quivers.packages.manifest import ManifestError, find_package_root
from quivers.packages.projects import sibling_directories
from quivers.packages.resolve import ResolutionError
from quivers.packages.workspace import (
    PackageError,
    Workspace,
    package_build,
    package_module_of,
)
from quivers.packages.workspace import Resolution as WorkspaceResolution


COMPILER_REFUSALS: tuple[type[Exception], ...] = (
    CompileError,
    ModuleError,
    PackageError,
    ParseError,
    QiecDiagnosticError,
    StepResolutionError,
)
"""The errors by which the target compiler refuses a program it loads,
interprets, elaborates or checks: a program that raises one does not
check, and the hop reports the compiler's message."""


def _position_argument(error: BaseException) -> tuple[int | None, TypeExpr] | None:
    """Read the position and required type of a rejected integer argument."""
    current: BaseException | None = error
    while current is not None:
        if (
            isinstance(current, QiecDiagnosticError)
            and current.code == "qiec-type"
            and current.actual is not None
            and current.expected is not None
        ):
            given = tensor_shape(current.actual)
            wanted = tensor_shape(current.expected)
            if (
                given is not None
                and given[0] == INT
                and wanted is not None
                and len(given[1]) == len(wanted[1]) == 1
            ):
                return None, wanted[0]
        if isinstance(current, KernelError):
            if (
                current.code == "qiec-call"
                and current.argument is not None
                and current.actual is not None
                and current.expected is not None
            ):
                given = tensor_shape(current.actual) or (current.actual, ())
                wanted = tensor_shape(current.expected) or (current.expected, ())
                if given[0] == INT and len(given[1]) == len(wanted[1]):
                    return current.argument[1], wanted[0]
            return None
        current = current.__cause__ or current.__context__
    return None


def _misplaced_constructor(error: BaseException) -> MisplacedConstructor | None:
    """The constructor a refusal places in a slot that cannot hold it.

    Parameters
    ----------
    error : BaseException
        The compiler's refusal.

    Returns
    -------
    MisplacedConstructor or None
        The constructor and its slot, or None when the refusal is another.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, ConstructorPlaceError):
            return MisplacedConstructor(name=current.constructor, slot=current.slot)
        current = current.__cause__
    return None


def _shared_index_value(error: BaseException) -> str | None:
    """The index value a refusal finds also named as a schema's variable.

    Parameters
    ----------
    error : BaseException
        The compiler's refusal.

    Returns
    -------
    str or None
        The name, or None when the refusal is another.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, IndexValueNameError):
            return current.name
        current = current.__cause__
    return None


def _placed(
    at: tuple[int, int] | None, flat: FlatProgram | None
) -> tuple[str | None, int, int]:
    """Where a place of a flat program is in its files.

    Parameters
    ----------
    at : tuple[int, int] or None
        The flat 1-based line and 0-based column, or None.
    flat : FlatProgram or None
        The program, or None when it was not built.

    Returns
    -------
    tuple[str | None, int, int]
        The file, 1-based line and 0-based column; ``(None, 0, 0)`` when
        there is no place in a file.
    """
    place = None if at is None or flat is None else flat.source_map.locate(*at)
    if place is None:
        return None, 0, 0
    return place.file, place.line, place.column


def _diagnostic(
    error: BaseException, flat: FlatProgram | None = None
) -> tuple[str | None, str | None, int, int]:
    """The code and place of the first coded diagnostic along an error's causes.

    Parameters
    ----------
    error : BaseException
        The error a check raised; an entry point may wrap the compiler's
        diagnostic in an error of its own.
    flat : FlatProgram | None
        The flat program the check read, whose lines a `CompileError` gives;
        None when the error came before there was one.

    Returns
    -------
    tuple[str | None, str | None, int, int]
        The code, file, 1-based line and 0-based column of the first
        `ModuleError`, `QiecDiagnosticError`, or `CompileError` with a code
        of its own, in the chain of ``error`` and its causes. When there is
        none the code is None and the place is that of the innermost
        `CompileError` or `StepResolutionError` with a line: an error moved to
        an imported file is raised from the one at the flat line. The file is
        None, with line 0, when the diagnostic is not located.
    """
    place: tuple[int, int] | None = None
    code: str | None = None
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, QiecDiagnosticError):
            return str(current.code), current.file or None, current.line, current.column
        if isinstance(current, ModuleError):
            location = current.diagnostic.location
            return str(current.code), location.file, location.line, location.column
        if isinstance(current, CompileError):
            place = current.line, current.col
            if code is None and current.code != "compile":
                code = current.code
        elif isinstance(current, StepResolutionError) and current.line:
            place = current.line, current.col
        current = current.__cause__
    return code, *_placed(place, flat)


def _distinct_directories(directories: Iterable[Path]) -> tuple[Path, ...]:
    """Each directory once, in the order given, however it is spelled.

    A file's own directory may also be named as an import root, relatively
    in one place and absolutely in the other; it is one provider of its
    modules, not two.

    Parameters
    ----------
    directories : Iterable[Path]
        The directories, possibly repeated.

    Returns
    -------
    tuple[Path, ...]
        The first spelling of each directory, by resolved path.
    """
    seen: set[Path] = set()
    distinct: list[Path] = []
    for directory in directories:
        resolved = directory.resolve(strict=False)
        if resolved not in seen:
            seen.add(resolved)
            distinct.append(directory)
    return tuple(distinct)


def _same_file(label: str, path: str) -> bool:
    """Whether a compiler's file label names a unit's file."""
    if label in (path, _read_from(path)):
        return True
    left, right = Path(label), Path(path)
    return left.exists() and right.exists() and left.resolve() == right.resolve()


_FLAT_NAME = re.compile(r"([\w.#]+):(\w+)((?:\.\w+)*)")
"""A name of the flat program: its module, its item and a member of that."""


class FileMigrationError(MigrationError):
    """A refusal of a unit's migration, located in one of its files.

    Parameters
    ----------
    path : str
        The file whose source the hop refused.
    message : str
        The refusal, as the hop gave it.
    others : tuple[FileMigrationError, ...]
        The refusals of the other files of the run, in the order they were
        read.
    """

    def __init__(
        self,
        path: str,
        message: str,
        others: tuple[FileMigrationError, ...] = (),
    ) -> None:
        super().__init__(message)
        self.path = path
        self.others = others

    def each(self) -> tuple[FileMigrationError, ...]:
        """This refusal and the ones it carries, once each.

        Returns
        -------
        tuple[FileMigrationError, ...]
            The refusals, the first with this file and message first.
        """
        found: dict[tuple[str, str], FileMigrationError] = {
            (self.path, str(self)): self
        }
        for other in self.others:
            for error in other.each():
                found.setdefault((error.path, str(error)), error)
        return tuple(found.values())

    @classmethod
    def joined(cls, errors: Sequence[FileMigrationError]) -> FileMigrationError:
        """One refusal carrying every refusal of a run.

        Parameters
        ----------
        errors : Sequence[FileMigrationError]
            The refusals, in the order they were read; at least one.

        Returns
        -------
        FileMigrationError
            The first refusal, the rest in its ``others``.
        """
        if len(errors) == 1:
            return errors[0]
        first = errors[0]
        joined = cls(first.path, str(first), (*first.others, *errors[1:]))
        joined.__cause__ = first
        return joined

    @classmethod
    def located(cls, path: str, error: MigrationError) -> FileMigrationError:
        """Locate a refusal in a file, keeping a location it already has.

        Parameters
        ----------
        path : str
            The file being migrated when the refusal was raised.
        error : MigrationError
            The refusal.

        Returns
        -------
        FileMigrationError
            ``error`` itself when it already names a file, else the same
            message located in ``path``.
        """
        if isinstance(error, FileMigrationError):
            return error
        located = cls(path, str(error))
        located.__cause__ = error
        return located


def compiler_fault(path: str, error: Exception, reached: int = 0) -> str:
    """The refusal of a file the target compiler fails on.

    A fault is an error the compiler does not raise to refuse a program, so
    it says nothing about the source, and the hop cannot read there what
    the file's sites mean.

    Parameters
    ----------
    path : str
        The file read.
    error : Exception
        What the compiler raised.
    reached : int
        The last 1-based line of the file at which the compiler reported a
        site before it failed, or 0 when it reported none.

    Returns
    -------
    str
        The refusal, opening with the place a located diagnostic among the
        error's causes gives in the file, else with the line reached.
    """
    _code, file, line, column = _diagnostic(error)
    place = ""
    if line and file is not None and _same_file(file, path):
        place = f"line {line}, column {column + 1}: "
    elif reached:
        place = f"after line {reached}: "
    return (
        f"{place}the target compiler fails on this file, so the hop cannot read "
        f"what its sites mean: {type(error).__name__}: {error}"
    )


class UnitFile(dx.Model):
    """One file of a migration unit.

    Parameters
    ----------
    path : str
        The file's path, as the unit names it; a documentation block is
        named by its page and line.
    source : bytes
        The file's source at the hop's source revision.
    """

    path: str
    source: bytes


class MigrationNote(dx.Model):
    """A site a hop leaves unchanged that the author should review.

    Parameters
    ----------
    path : str
        The file.
    line : int
        The 1-based line.
    column : int
        The 1-based character column.
    message : str
        What the site is, and why the hop left it.
    refuses : str or None
        The migrated file the target refuses for what is at the site, which
        may be in a file that one imports; None for any other note.
    """

    path: str
    line: int
    column: int
    message: str
    refuses: str | None = None

    def format(self) -> str:
        """The note as one line of command output.

        Returns
        -------
        str
            ``path:line:column: note: message``, or ``error`` in place of
            ``note`` for a file the target refuses.
        """
        kind = "note" if self.refuses is None else "error"
        return f"{self.path}:{self.line}:{self.column}: {kind}: {self.message}"


class Referent(dx.Model):
    """The module-level declaration a name token resolves to.

    Parameters
    ----------
    file : str
        The file of the declaring module: its path, or for a module
        given as text, the label the unit names it by.
    name : str
        The declared name.
    """

    file: str
    name: str


class LocatedObservation(ValueModel):
    """A reshaping call or a selection the compiler elaborated in a file.

    Parameters
    ----------
    line : int
        The 1-based line in the file.
    column : int
        The 0-based character column: a call's function name, or the
        first character of the selected value.
    observation : KernelCallObservation | SelectionObservation
        What the compiler was told: the operands' dimensions and written
        options of a call, or the dimensions and chosen axes of a
        selection.
    """

    line: int
    column: int
    observation: KernelCallObservation | SelectionObservation = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class LocatedTabulation(ValueModel):
    """A tabulation the compiler elaborated in a file, and its value's axes.

    Parameters
    ----------
    line : int
        The 1-based line in the file.
    column : int
        The 0-based character column of its ``for``.
    binders : int
        Its number of binders, whose axes lead its value's.
    dimensions : tuple[IndexTerm, ...]
        The axes of its value in layout order: the binders' in written
        order, then the body's.
    """

    line: int
    column: int
    binders: int
    dimensions: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class LocatedCodomain(ValueModel):
    """A program codomain factor the compiler compared with the program's return.

    Parameters
    ----------
    program_line : int
        The 1-based line of the program declaration in the file.
    position : int
        The factor's 0-based position in the codomain.
    factor_line : int
        The 1-based line of the factor as written.
    factor_column : int
        The 0-based character column of the factor as written.
    object_name : str or None
        The factor's written name, or None for a space written in the
        arrow itself.
    elements : tuple[CodomainElement, ...]
        The element type of each component of the returned value, in order
        and in pre-order: a builtin's node, a declared type's node with the
        path the file writes for it, or a product's node followed by its
        components' subtrees.
    coordinate : bool
        Whether the factor is a coordinate space (``Real N``, ``Complex N``)
        rather than an object of a declared type.
    fits : bool
        Whether the comparison accepts the return at the factor.
    returned : str
        The returned name the factor receives its value from; several, joined
        by ``", "``, when their count is not the factors'.
    counted : bool
        Whether the return's elements are the positions of a finite set
        whose size is known and is not the factor's.
    finite : bool
        Whether the factor is a finite set.
    unpaired : bool
        Whether the program returns another number of values than its
        codomain has factors, and ``elements`` are those of all of them.
    program : str
        The program's name in the flat program.
    returned_type : str
        The type of the returned value.
    open_axes : tuple[str, ...]
        At a space of single numbers, the extent of the returned vector or
        square matrix, when only the input data fix it.
    """

    program_line: int
    position: int
    factor_line: int
    factor_column: int
    object_name: str | None
    elements: tuple[CodomainElement, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    coordinate: bool
    fits: bool
    returned: str = ""
    counted: bool = False
    finite: bool = False
    unpaired: bool = False
    program: str = ""
    returned_type: str = ""
    open_axes: tuple[str, ...] = ()


class LocatedElementParameter(ValueModel):
    """A program's domain parameter that is an element of a finite object.

    Parameters
    ----------
    program : str
        The program's name in the flat program.
    name : str
        The parameter.
    type : TypeExpr
        The type of the element.
    line : int
        The 1-based line of the program declaration in the file, or 0 for a
        program of another file.
    """

    program: str
    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    line: int


class LocatedCodomainDraw(ValueModel):
    """A draw the compiler binds at another type than its family's samples.

    A step that draws, observes or marginalizes a class binds an element of
    the finite type that names the classes. A kernel whose family's samples
    are values of another type than its codomain's binds the codomain's: an
    element of ``Fin 2`` for a truth value at a set of two elements, and a
    ``Real`` or ``Complex`` number for a count at a coordinate space.

    Parameters
    ----------
    program : str
        The name of the program the check elaborated the draw in: the
        drawing program, for a step of a program drawn in place.
    line : int
        The 1-based line of the drawing step in the file, or 0 for a step
        of another file, as a program drawn in place has.
    column : int
        The step's 0-based character column.
    binder : str
        The name the draw has in that program. A program drawn as ``z``
        has its ``x`` named ``z$x``, and the name it returns named ``z``.
    element : TypeExpr
        The family's own element type, which the binder's values had at
        v0.97.0.
    read : TypeExpr
        The element type the binder's values have now.
    kind : str
        Whether the step samples, observes or marginalizes.
    extent : int or None
        The number of elements of ``read`` when it is finite and the number
        static, else None.
    """

    program: str
    line: int
    column: int
    binder: str
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    read: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    kind: Literal["sample", "observe", "marginalize"]
    extent: int | None


class LocatedInput(dx.Model):
    """A name a program reads from its input data and does not declare.

    Parameters
    ----------
    name : str
        The name.
    element : str
        The element type of its value.
    extents : tuple[str, ...]
        The axes of its value, outermost first.
    open_axes : tuple[str, ...]
        Those of them only the data fix.
    """

    name: str
    element: str
    extents: tuple[str, ...]
    open_axes: tuple[str, ...]


class LocatedDraw(dx.Model):
    """One draw of a program, at the type the compiler gives it.

    Parameters
    ----------
    program : str
        The program's name in the flat program.
    site : str
        The site's label.
    kind : str
        Whether the step samples, observes, or marginalizes.
    family : str
        The distribution family.
    element : str
        The element type of the value.
    extents : tuple[str, ...]
        The value's axes, outermost first, plates before the event.
    event_rank : int
        How many of the axes, from the last, are one event's.
    codomain_length : int or None
        The length the program's codomain gave the draw's event, where the
        step states none, else None.
    length_fixed : bool
        Whether that codomain is one the program returns the draw at.
    line : int
        The step's 1-based line in the checked file, or 0 for a step of
        another file, as a program drawn in place has.
    column : int
        Its 0-based character column.
    fixed_event : bool
        Whether the compiled runtime builds the law only at an event of known
        length.
    inputs : tuple[LocatedInput, ...]
        The program's undeclared inputs that share an open axis with the
        draw's event.
    """

    program: str
    site: str
    kind: str
    family: str
    element: str
    extents: tuple[str, ...]
    event_rank: int
    codomain_length: int | None
    line: int
    column: int
    length_fixed: bool = True
    fixed_event: bool = False
    inputs: tuple[LocatedInput, ...] = ()

    @property
    def law(self) -> tuple[str, str, str, tuple[str, ...], int]:
        """What a rewrite of the program must keep of the draw.

        Returns
        -------
        tuple[str, str, str, tuple[str, ...], int]
            Its kind, family, element type, axes and event rank.
        """
        return self.kind, self.family, self.element, self.extents, self.event_rank

    def written(self) -> str:
        """The draw's law as a diagnostic names it.

        Returns
        -------
        str
            ``Dirichlet over [3]``, say, with its element type.
        """
        plates = len(self.extents) - self.event_rank
        shape = ", ".join(self.extents[:plates])
        event = ", ".join(self.extents[plates:])
        return (
            f"{self.kind} {self.family} of {self.element} with plate [{shape}] "
            f"and event [{event}]"
        )


class FamilyItem(dx.Model):
    """A signature's abstract ``family`` item, as one parameter provides it.

    Parameters
    ----------
    name : str
        The family's name in the flat program: the functor and parameter,
        or the sealed module, then the item (``main.F#S:Rows``).
    finite : bool
        Whether the item states that the family is finite.
    axis : bool
        Whether generic code uses the family as a tensor axis, including
        an application that needs it to be one.
    file : str or None
        The file that declares the item, or ``None`` when the family has no
        declaration in the program's sources.
    line : int
        The item's 1-based line in it, or 0.
    """

    name: str
    finite: bool
    axis: bool
    file: str | None = None
    line: int = 0


class MemberRead(dx.Model):
    """A name that reads a member a declaration generates.

    Parameters
    ----------
    start, end : int
        The name's byte span.
    name : str
        The member's name in the flat program, as ``terms:FO.Term.fold``.
    """

    start: int
    end: int
    name: str


class MisplacedConstructor(dx.Model):
    """A constructor's name the compiler refused in a slot of a deduction.

    Parameters
    ----------
    name : str
        The constructor, as written.
    slot : str
        What the slot holds, as the compiler spells it.
    """

    name: str
    slot: str


class CheckedFile(ValueModel):
    """What the target compiler finds when it checks one file of a unit.

    Parameters
    ----------
    observations : tuple[LocatedObservation, ...]
        Every reshaping call and selection of the file, as each program
        that elaborates it (the checking program, the run-time program,
        each instance of a functor) observed it; a site may occur more
        than once.
    tabulations : tuple[LocatedTabulation, ...]
        Every tabulation of the file, as each program that elaborates it
        observed it; a site may occur more than once.
    codomains : tuple[LocatedCodomain, ...]
        Every program codomain factor of the file the compiler compared
        with its program's return, accepted or not.
    instances : tuple[LocatedCodomain, ...]
        Every such factor that does not hold what an instance of its program,
        drawn in another program, returns there; ``program_line`` is the
        draw's.
    codomain_draws : tuple[LocatedCodomainDraw, ...]
        Every draw the compiler binds at another type than its family's
        own, in the programs the check elaborated.
    element_parameters : tuple[LocatedElementParameter, ...]
        Every domain parameter those programs read as an element of a
        finite object.
    draws : tuple[LocatedDraw, ...]
        Every draw of every program the check elaborated, each site at its
        final type.
    family_items : tuple[FamilyItem, ...]
        Every abstract ``family`` item of the program's functor parameters
        and sealed modules, in whichever file declares it. The check reads
        an axis over one as an abstract alphabet, as v0.97.0 did, whether
        or not the item states that it is finite.
    failure : str or None
        The compiler's diagnostic when the file's program does not check;
        the observations then cover what was elaborated before it.
    failure_code : str or None
        The diagnostic's code when it carries one (``qiec-effect-interchange``,
        for instance); None when the program checks or the error has no code.
    failure_file : str or None
        The file the coded diagnostic is located in, when it is located.
    failure_line : int
        Its 1-based line, or 0 when it is not located.
    failure_column : int
        Its 0-based character column, or 0 when it is not located.
    position_argument : tuple[int | None, TypeExpr] or None
        The zero-based argument and required element type of a call rejected
        for passing an integer or a table of them. A missing position indicates a vector of
        integers rejected during static inference, before kernel checking.
    misplaced : MisplacedConstructor or None
        The constructor written where its value cannot stand, when that is
        why the program does not check; `failure_line` and
        `failure_column` place it.
    shared_index_value : str or None
        The index value a constraint names that is also a variable of the
        schema, when that is why the program does not check.
    fault : str or None
        The refusal of a file the compiler failed on with an error that is
        no refusal of a program (`compiler_fault`); such a check is never
        handed to a feature.
    at_every_release : bool
        Whether a check of the same sources at any release finds the same:
        the program checks, and nothing the check compared is read otherwise
        by a release (`quivers.cli.migrations._readings`).
    """

    observations: tuple[LocatedObservation, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    tabulations: tuple[LocatedTabulation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    codomains: tuple[LocatedCodomain, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    instances: tuple[LocatedCodomain, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    codomain_draws: tuple[LocatedCodomainDraw, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    element_parameters: tuple[LocatedElementParameter, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    draws: tuple[LocatedDraw, ...] = ()
    family_items: tuple[FamilyItem, ...] = ()
    failure: str | None = None
    failure_code: str | None = None
    failure_file: str | None = None
    failure_line: int = 0
    failure_column: int = 0
    position_argument: tuple[int | None, TypeExpr] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    misplaced: MisplacedConstructor | None = None
    shared_index_value: str | None = None
    fault: str | None = None
    at_every_release: bool = False


type CheckKey = tuple[
    str,
    tuple[tuple[str, bytes], ...],
    tuple[tuple[str, bytes], ...],
    tuple[str, ...],
    str | None,
    str | None,
]
"""What decides a check within a run: the file, the sources of its unit and of
the unit's context, the import roots, the build, and the release the sources
are read at, or None when every release reads them alike."""


class UnitReading(ValueModel):
    """What one hop feature reads from a whole unit, once per unit.

    A feature subclasses it with the fields it needs
    (`MigrationUnit.reading`).
    """


class MigrationUnit(ValueModel):
    """The files a hop migrates together, and their resolved meaning.

    Parameters
    ----------
    files : tuple[UnitFile, ...]
        The unit's files, in the order given.
    memo : dict[str, tuple[TensorSite, ...]]
        The resolved sites of each file already asked for, by path; filled
        on demand.
    builds : dict[Path, WorkspaceResolution]
        The build of each workspace a file was resolved in, by root;
        filled on demand.
    graphs : dict[str, ModuleGraph]
        The loaded module graph rooted at each file already asked for, by
        path; filled on demand.
    reads : dict[str, CheckedFile]
        How the compiler reads each file's axes, by path; filled on demand.
    kept : dict[CheckKey, CheckedFile]
        The checks made of any unit of the same migration, by what decides
        them. The units a migration makes from one another share it, and
        what lies outside them, a file on disk or a package of the build,
        is the same for all.
    flats : dict[str, FlatProgram]
        The flat program rooted at each file already asked for, by path;
        filled on demand, so every reading of a file is of one program.
    prepared : PreparedSources
        The sources the unit's checks prepared, which the reading of a
        file's tensor sites takes; filled by each check.
    readings : dict[type[UnitReading], UnitReading]
        What each feature read from the unit as a whole, by the class it
        reads it into; filled on demand.
    roots : tuple[str, ...]
        Further import roots of the unit's loose files, searched after a
        file's own directory, as ``qvr check --root`` searches them.
    context : tuple[UnitFile, ...]
        Files of the unit already written at the target surface: their
        modules are read with the unit's, and they are not migrated.
    build : str | None
        The root of the package workspace whose build reads the unit's
        files, in place of the package each file lies in: a dependency's
        files are read in the build of the package that depends on it.
    revision : str | None
        The release whose language the unit's sources are in, when it is
        not the compiler's own: a check takes a program the release
        accepts as checked (`quivers.cli.migrations._readings`).
    fragment : bool
        Whether the files are pieces of source nothing claims checks, as a
        document's ``compile: false`` block is. What their migration writes
        is then not checked (`quivers.cli.migrations._finished`).
    """

    files: tuple[UnitFile, ...]
    roots: tuple[str, ...] = ()
    context: tuple[UnitFile, ...] = ()
    build: str | None = None
    revision: str | None = None
    fragment: bool = False
    memo: dict[str, tuple[TensorSite, ...]] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    builds: dict[Path, WorkspaceResolution] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    graphs: dict[str, ModuleGraph] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    reads: dict[str, CheckedFile] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    kept: dict[CheckKey, CheckedFile] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    flats: dict[str, FlatProgram] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    prepared: PreparedSources = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    readings: dict[type[UnitReading], UnitReading] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_unit(self) -> None:
        """Require distinct paths.

        Raises
        ------
        ValueError
            If two files share a path.
        """
        paths = [item.path for item in (*self.files, *self.context)]
        repeated = sorted({path for path in paths if paths.count(path) > 1})
        if repeated:
            raise ValueError(f"a migration unit names {repeated!r} more than once")

    @classmethod
    def of(
        cls,
        files: Iterable[tuple[str, bytes]],
        *,
        roots: tuple[str, ...] = (),
        context: Iterable[tuple[str, bytes]] = (),
        build: str | None = None,
        revision: str | None = None,
        fragment: bool = False,
        kept: dict[CheckKey, CheckedFile] | None = None,
    ) -> MigrationUnit:
        """Build a unit from paths and sources.

        Parameters
        ----------
        files : Iterable[tuple[str, bytes]]
            Each file's path and source.
        roots : tuple[str, ...]
            Further import roots of its loose files.
        context : Iterable[tuple[str, bytes]]
            Each path and source of a file already at the target surface,
            read with the unit and not migrated.
        build : str | None
            The root of the workspace whose build reads its files, when not
            each file's own package.
        revision : str | None
            The release whose language its sources are in, when not the
            compiler's own.
        fragment : bool
            Whether nothing claims that the files check.
        kept : dict[CheckKey, CheckedFile] | None
            The checks of the migration the unit belongs to, when not its
            first.

        Returns
        -------
        MigrationUnit
            The unit, with nothing resolved yet.
        """
        return cls(
            files=tuple(UnitFile(path=path, source=source) for path, source in files),
            roots=roots,
            context=tuple(
                UnitFile(path=path, source=source) for path, source in context
            ),
            build=build,
            revision=revision,
            fragment=fragment,
            memo={},
            builds={},
            graphs={},
            reads={},
            kept={} if kept is None else kept,
            flats={},
            prepared={},
            readings={},
        )

    def reading[R: UnitReading](self, kind: type[R], read: Callable[[], R]) -> R:
        """What a feature reads from the whole unit, read once.

        Parameters
        ----------
        kind : type[R]
            The feature's reading.
        read : Callable[[], R]
            Reads it, when the unit has not been read into ``kind`` yet.

        Returns
        -------
        R
            The reading.
        """
        found = self.readings.get(kind)
        if isinstance(found, kind):
            return found
        reading = read()
        self.readings[kind] = reading
        return reading

    def with_sources(self, files: Iterable[tuple[str, bytes]]) -> MigrationUnit:
        """A unit of new sources under this unit's import roots and context.

        Parameters
        ----------
        files : Iterable[tuple[str, bytes]]
            Each file's path and source.

        Returns
        -------
        MigrationUnit
            The unit, with nothing resolved yet.
        """
        return MigrationUnit.of(
            files,
            roots=self.roots,
            context=((item.path, item.source) for item in self.context),
            build=self.build,
            revision=self.revision,
            kept=self.kept,
        )

    def at(self, revision: str) -> MigrationUnit:
        """The unit's sources read as sources of one release.

        Parameters
        ----------
        revision : str
            The release, as the migration chain names it.

        Returns
        -------
        MigrationUnit
            The unit, with nothing resolved yet.
        """
        return MigrationUnit.of(
            ((item.path, item.source) for item in self.files),
            roots=self.roots,
            context=((item.path, item.source) for item in self.context),
            build=self.build,
            revision=revision,
            kept=self.kept,
        )

    def source(self, path: str) -> bytes:
        """The source of one file of the unit.

        Parameters
        ----------
        path : str
            The file.

        Returns
        -------
        bytes
            Its source.

        Raises
        ------
        MigrationError
            If the unit has no such file.
        """
        for item in (*self.files, *self.context):
            if item.path == path:
                return item.source
        raise MigrationError(f"{path} is not a file of the migration unit")

    def tensor_sites(self, path: str) -> tuple[TensorSite, ...]:
        """The tensor sites the program rooted at one file writes.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        tuple[TensorSite, ...]
            Every written tensor type and tabulation of the file's module
            graph with two or more axes
            (`quivers.dsl.tensor_sites.tensor_sites`): a functor body's
            sites once at its parameters' abstract types (the checking
            program) and once per instance (the run-time program); a
            program without functor parameters is read once.

        Raises
        ------
        MigrationError
            If the file's module graph does not load, or its data layer or
            an axis does not elaborate; the message names the file and the
            compiler's diagnostic.
        """
        found = self.memo.get(path)
        if found is None:
            try:
                flat = self.flat_program(path)
                programs = (True, False) if flat.checking is not None else (False,)
                with keeping_prepared_sources(self.prepared):
                    found = tuple(
                        site
                        for checking in programs
                        for site in tensor_sites(
                            flat,
                            module_name=flat.root_name,
                            file_path=_read_from(path),
                            checking=checking,
                        )
                    )
            except COMPILER_REFUSALS as error:
                raise MigrationError(
                    f"{path}: the hop reads what the source's types denote, and the "
                    f"source does not resolve: {_labelled(str(error), path)}"
                ) from error
            self.memo[path] = found
        return found

    def _overlay(self, workspace: Workspace) -> tuple[dict[str, str], dict[str, str]]:
        """The unit's modules read in one workspace's build, by module path.

        Without a `build`, those are the modules of the workspace's own
        package; with one, every package module of the unit is read there.

        Parameters
        ----------
        workspace : Workspace
            The workspace.

        Returns
        -------
        tuple[dict[str, str], dict[str, str]]
            Each module's source, and its file's path in the unit, which
            labels it, so that a declaration, an observation or a diagnostic
            of it is placed in that file.
        """
        overlay: dict[str, str] = {}
        labels: dict[str, str] = {}
        for item in (*self.files, *self.context):
            found = _package_module(item.path)
            if found is not None and (
                self.build is not None or found[0].root == workspace.root
            ):
                overlay[found[1]] = item.source.decode("utf-8")
                labels[found[1]] = item.path
        return overlay, labels

    def _loose_loader(self, directories: tuple[Path, ...]) -> MappingLoader:
        """The unit's loose files below each directory, by module path.

        A module path is taken from the first directory a file lies below,
        in the order given; a file whose relative path is not a module
        path, such as ``lexical-uncertainty.qvr``, is a root that no module
        imports, so it is not listed. Each module is labelled with its file's path in
        the unit, so that a declaration read from it is placed in that file.
        """
        modules: dict[str, str] = {}
        labels: dict[str, str] = {}
        for directory in directories:
            for item in (*self.files, *self.context):
                candidate = Path(item.path)
                if candidate.suffix != ".qvr" or not candidate.is_relative_to(
                    directory
                ):
                    continue
                relative = ".".join(
                    candidate.relative_to(directory).with_suffix("").parts
                )
                if relative in modules:
                    continue
                try:
                    parse_module_path(relative)
                except ValueError:
                    # A file named by no module path is a root no module
                    # imports, as the file system's loader lists it.
                    continue
                modules[relative] = item.source.decode("utf-8")
                labels[relative] = item.path
        return MappingLoader(modules, label="<migration unit>", labels=labels)

    def graph(self, path: str) -> ModuleGraph:
        """The loaded module graph rooted at one file of the unit.

        The first load of each graph is announced to the run
        (`quivers.dsl.source_files.sources_loaded`), which may abandon the
        unit there to migrate a file the graph loads first.

        A unit given no import roots reads a file of a package in its
        package's build, every module of the unit read from the unit; any
        other file, and every file of a unit given roots, resolves its
        imports among the unit's files, then beside itself and below the
        roots.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        ModuleGraph
            The graph, its names resolved.

        Raises
        ------
        MigrationError
            If the graph does not load, a package's build does not resolve,
            or a name does not resolve; the message names the file and the
            diagnostic.
        """
        found = self.graphs.get(path)
        if found is None:
            try:
                found = self._load_graph(path)
            except (
                LockfileError,
                ManifestError,
                ModuleError,
                PackageError,
                ParseError,
                ResolutionError,
            ) as error:
                raise MigrationError(
                    f"{path}: the hop reads what the source's names refer to, and "
                    f"the source does not resolve: {error}"
                ) from error
            self.graphs[path] = found
            sources_loaded()
        return found

    def _build(self, workspace: Workspace) -> WorkspaceResolution:
        """The build a package's files are read in, once per unit.

        It is the build every command reads (`package_build`), except that
        without a lockfile the other members of the package's workspace
        supply the dependencies they satisfy. A migration rewrites sources,
        so it reads the members' sources beside the package, which need no
        release yet.

        Parameters
        ----------
        workspace : Workspace
            The package's workspace.

        Returns
        -------
        WorkspaceResolution
            The build.
        """
        resolution = self.builds.get(workspace.root)
        if resolution is None:
            resolution = package_build(
                workspace, members=sibling_directories(workspace.root)
            )
            self.builds[workspace.root] = resolution
        return resolution

    def _load_graph(self, path: str) -> ModuleGraph:
        """Load the module graph rooted at one file of the unit.

        As every command reads a file, a unit given import roots reads each
        file loosely below them, and a unit given none reads a file of a
        package in its package's build (`package_build`). There a module of
        the package is loaded as that module. Any other file, or a block of
        a Markdown file, is a root: its imports resolve among the unit's
        loose files, then, when it lies in a package's directory, among the
        modules of that package's build (with the build's links to the holes
        the graph imports), and then beside it. A source that is no file on
        disk lies beside nothing, so its imports resolve among the unit's
        files and import roots alone, whatever directory the process runs in.
        """
        text = self.source(path).decode("utf-8")
        found = None if self.roots else _package_module(path)
        if found is not None:
            workspace, module = found
            if self.build is not None:
                workspace = Workspace(Path(self.build))
            overlay, labels = self._overlay(workspace)
            overlay[module] = text
            labels[module] = path
            return workspace.load(
                module,
                self._build(workspace),
                overlay=overlay,
                overlay_labels=labels,
            )
        directories = _distinct_directories(
            (Path(path).parent, *(Path(root) for root in self.roots))
        )
        loose = self._loose_loader(directories)
        if not _file_of(path).is_file():
            directories = tuple(Path(root) for root in self.roots)
        host = None if self.roots else _host_workspace(path)
        if host is not None and self.build is not None:
            host = Workspace(Path(self.build))
        if host is None:
            return load_source_graph(text, label=path, loader=loose, roots=directories)
        resolution = self._build(host)
        overlay, labels = self._overlay(host)
        loader = ChainLoader(
            (
                loose,
                MappingLoader(overlay, label="<migration unit>", labels=labels),
                host.loader(resolution),
            )
        )
        graph = load_source_graph(text, label=path, loader=loader, roots=directories)
        imported = {
            ".".join(resolved.module.path)
            for checked in graph.checked.values()
            for resolved in checked.imports
            if isinstance(resolved.module, HoleModule)
        }
        links = {
            hole: filler
            for hole, filler in host.links(resolution).items()
            if hole in imported
        }
        if not links:
            return graph
        return load_source_graph(
            text, label=path, loader=loader, roots=directories, links=links
        )

    def flat_program(self, path: str) -> FlatProgram:
        """The flat program rooted at one file of the unit, interpreted once.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        FlatProgram
            The program of the file's module graph (`graph`).

        Raises
        ------
        MigrationError
            If the graph does not load or a name does not resolve.
        """
        found = self.flats.get(path)
        if found is None:
            found = interpret(self.graph(path))
            self.flats[path] = found
        return found

    def checked(self, path: str) -> CheckedFile:
        """Check one file of the unit with the target compiler.

        The program rooted at the file is checked as every entry point
        checks it (`quivers.dsl.loading.check_flat_program`, each verdict
        made afresh), with the axis, tabulation, codomain, draw and
        class-draw observers set; each reshaping call, selection, tabulation, compared
        codomain factor and class draw elaborated in the file is kept with
        its place in it, and a refusal is kept with its code. A hop reads from this what only
        the compiler decides: how an axis is selected, whether a claim
        holds. A check another unit of the migration made of the same
        sources is taken when it was made at this unit's release or finds
        the same at every release.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        CheckedFile
            The file's observations, and the check's diagnostic and its
            code when the program does not check; a module graph that does
            not load or resolve is a program that does not check, with no
            observations.

        Raises
        ------
        FileMigrationError
            If the compiler fails on the file with an error that is no
            refusal of a program, on every read of the file.
        """
        found = self.reads.get(path)
        if found is None:
            release = None if reads_as_compiler(self.revision) else self.revision
            found = self.kept.get(self._check_key(path, release))
            if found is None:
                found = self.kept.get(self._check_key(path, None))
                if found is not None and not found.at_every_release:
                    found = None
            if found is None:
                found = self._check(path)
                self.kept[self._check_key(path, release)] = found
                if found.at_every_release:
                    self.kept[self._check_key(path, None)] = found
            self.reads[path] = found
        if found.fault is not None:
            raise FileMigrationError(path, found.fault)
        return found

    def _check_key(self, path: str, revision: str | None) -> CheckKey:
        """What decides the check of a file of the unit at a release.

        Parameters
        ----------
        path : str
            The file.
        revision : str | None
            The release, or None for the compiler's own reading.

        Returns
        -------
        CheckKey
            The key.
        """
        return (
            path,
            tuple((item.path, item.source) for item in self.files),
            tuple((item.path, item.source) for item in self.context),
            self.roots,
            self.build,
            revision,
        )

    def _check(self, path: str) -> CheckedFile:
        """Check one file afresh, as `checked` describes.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        CheckedFile
            What the check found, a compiler fault included.
        """
        try:
            flat = read_searches(self.revision, self.flat_program(path))
        except COMPILER_REFUSALS as error:
            code, failed_in, failed_at, failed_column = _diagnostic(error)
            return CheckedFile(
                observations=(),
                failure=str(error),
                failure_code=code,
                failure_file=failed_in,
                failure_line=failed_at,
                failure_column=failed_column,
            )
        except MigrationError, HistoricalGrammarUnavailable:
            raise
        except Exception as error:
            return CheckedFile(observations=(), fault=compiler_fault(path, error))
        seen: list[KernelCallObservation | SelectionObservation] = []
        failure: str | None = None
        code: str | None = None
        failed_in: str | None = None
        failed_at = 0
        failed_column = 0
        position_argument: tuple[int | None, TypeExpr] | None = None
        misplaced: MisplacedConstructor | None = None
        shared_index_value: str | None = None
        tabulated: list[tuple[int, int, int, tuple[IndexTerm, ...]]] = []
        compared: list[CodomainFactor] = []
        refusals: list[CodomainRefusal] = []
        drawn: list[CodomainDraw] = []

        def bundled(bundle: DrawBundle) -> None:
            """Read a list of draws bound at one type as such a draw."""
            entries = [
                [
                    draw
                    for draw in drawn
                    if draw.program == bundle.program and draw.binder == item
                ]
                for item in bundle.items
            ]
            if not all(entries):
                return
            for draw in itertools.chain.from_iterable(entries):
                bound = draw.with_(
                    binder=bundle.binder,
                    step_line=bundle.step_line,
                    step_col=bundle.step_col,
                )
                if bound not in drawn:
                    drawn.append(bound)

        reported: list[ReportedDraw] = []
        entered: list[ElementParameter] = []
        ranged: set[str] = set()
        accepted = False
        item_token = FAMILY_ITEM_AXIS_OBSERVER.set(
            lambda family: ranged.add(family.name)
        )
        token = AXIS_OBSERVER.set(seen.append)
        codomain_token = CODOMAIN_OBSERVER.set(compared.append)
        draw_token = CODOMAIN_DRAW_OBSERVER.set(drawn.append)
        bundle_token = DRAW_BUNDLE_OBSERVER.set(bundled)
        entry_token = ELEMENT_PARAMETER_OBSERVER.set(entered.append)
        site_token = DRAW_OBSERVER.set(reported.append)
        tabulation_token = TABULATION_OBSERVER.set(
            lambda line, col, binders, dimensions: tabulated.append(
                (line, col, binders, dimensions)
            )
        )
        try:
            with (
                using_checked_verdicts(DirectVerdicts()),
                keeping_prepared_sources(self.prepared),
                single_number_lengths()
                if reads_single_number_lengths(self.revision)
                else nullcontext(),
            ):
                check_past_codomains(
                    flat,
                    refusals,
                    module_name=flat.root_name,
                    file_path=_read_from(path),
                )
            accepted = True
        except COMPILER_REFUSALS as error:
            refused = refusal_at(self.revision, error, refusals)
            if refused is not None:
                failure = _labelled(str(refused), path)
                code, failed_in, failed_at, failed_column = _diagnostic(refused, flat)
                if failed_in == _read_from(path):
                    failed_in = path
                misplaced = _misplaced_constructor(refused)
                shared_index_value = _shared_index_value(refused)
            if (
                refused is error
                and code in ("qiec-call", "qiec-type")
                and failed_in
                and _same_file(failed_in, path)
            ):
                position_argument = _position_argument(error)
        except MigrationError, HistoricalGrammarUnavailable:
            raise
        except Exception as error:
            places = [
                flat.source_map.locate(line, col)
                for line, col in (
                    *((item.line, item.col) for item in seen),
                    *((draw.step_line, draw.step_col) for draw in drawn),
                    *((line, col) for line, col, _binders, _dimensions in tabulated),
                )
            ]
            reached = max(
                (
                    place.line
                    for place in places
                    if place is not None and _same_file(place.file, path)
                ),
                default=0,
            )
            return CheckedFile(
                observations=(), fault=compiler_fault(path, error, reached)
            )
        finally:
            DRAW_OBSERVER.reset(site_token)
            ELEMENT_PARAMETER_OBSERVER.reset(entry_token)
            DRAW_BUNDLE_OBSERVER.reset(bundle_token)
            CODOMAIN_DRAW_OBSERVER.reset(draw_token)
            CODOMAIN_OBSERVER.reset(codomain_token)
            TABULATION_OBSERVER.reset(tabulation_token)
            AXIS_OBSERVER.reset(token)
            FAMILY_ITEM_AXIS_OBSERVER.reset(item_token)
        codomains = self._located_codomains(
            flat,
            path,
            (
                (item, place.file, place.line)
                for item in compared
                if (
                    place := flat.source_map.locate(item.program_line, item.program_col)
                )
                is not None
            ),
        )
        instances = self._located_codomains(
            flat,
            path,
            (
                (item, file, line)
                for kept in refusals
                for _, file, line, _ in [_diagnostic(kept.error)]
                if file is not None
                for item in kept.factors
                if item not in compared
            ),
        )
        codomain_draws: list[LocatedCodomainDraw] = []
        for draw in drawn:
            place = flat.source_map.locate(draw.step_line, draw.step_col)
            here = place is not None and _same_file(place.file, path)
            codomain_draws.append(
                LocatedCodomainDraw(
                    program=draw.program,
                    line=place.line if place is not None and here else 0,
                    column=draw.step_col,
                    binder=draw.binder,
                    element=draw.element,
                    read=draw.read,
                    kind=draw.kind,
                    extent=draw.extent,
                )
            )
        element_parameters: list[LocatedElementParameter] = []
        for parameter in entered:
            place = flat.source_map.locate(parameter.line, parameter.col)
            here = place is not None and _same_file(place.file, path)
            element_parameters.append(
                LocatedElementParameter(
                    program=parameter.program,
                    name=parameter.name,
                    type=parameter.type,
                    line=place.line if place is not None and here else 0,
                )
            )
        tabulations: list[LocatedTabulation] = []
        for line, col, binders, dimensions in tabulated:
            place = flat.source_map.locate(line, col)
            if place is None or not _same_file(place.file, path):
                continue
            tabulations.append(
                LocatedTabulation(
                    line=place.line, column=col, binders=binders, dimensions=dimensions
                )
            )
        located: list[LocatedObservation] = []
        for item in seen:
            place = flat.source_map.locate(item.line, item.col)
            if place is None or not _same_file(place.file, path):
                continue
            located.append(
                LocatedObservation(line=place.line, column=item.col, observation=item)
            )
        return CheckedFile(
            observations=tuple(located),
            tabulations=tuple(tabulations),
            codomains=codomains,
            instances=instances,
            codomain_draws=tuple(codomain_draws),
            element_parameters=tuple(element_parameters),
            draws=_located_draws(flat, path, reported),
            family_items=_family_items(flat, ranged),
            failure=failure,
            failure_code=code,
            failure_file=failed_in,
            failure_line=failed_at,
            failure_column=failed_column,
            position_argument=position_argument,
            misplaced=misplaced,
            shared_index_value=shared_index_value,
            # A draw of a program with a type parameter compares the codomain
            # again and reports it only when it misfits, so such a program is
            # never taken to be read alike.
            at_every_release=accepted
            and not any(release_reads(factor) for factor in compared)
            and not release_searches(self.flat_program(path))
            and not any(
                isinstance(item, ProgramDecl)
                and any(isinstance(binder, QiecTypeBinder) for binder in item.binders)
                for item in flat.module.statements
            ),
        )

    def referent(self, path: str, offset: int) -> Referent | None:
        """The module-level declaration the name token at an offset names.

        Parameters
        ----------
        path : str
            A file of the unit.
        offset : int
            A byte offset in the file's source, inside the token.

        Returns
        -------
        Referent | None
            The declaration, or ``None`` when the module system resolves no
            module-level name at the offset: a local value, or a name of
            the meta-phase library, which no module declares.

        Raises
        ------
        MigrationError
            If the file's graph does not resolve, or a module body
            declared in the file does not.
        """
        graph = self.graph(path)
        for resolution in self._file_resolutions(path, graph):
            if resolution.symbol is None:
                continue
            if not resolution.start <= offset < resolution.end:
                continue
            checked = graph.checked.get(resolution.symbol.module)
            if checked is None:
                raise MigrationError(
                    f"{path}: the name at byte {offset} refers to "
                    f"{resolution.symbol.name!r} of a module the hop cannot "
                    "place in a file"
                )
            source = checked.source
            return Referent(
                file=source.file if source.file is not None else source.label,
                name=resolution.symbol.name,
            )
        return None

    def deduction_members(
        self, path: str, names: Collection[str]
    ) -> tuple[tuple[int, str], ...]:
        """The names of a file that read a member every deduction provides.

        The module system follows each written path, through nested, aliased
        and applied modules, to what it names. A member counts when that is
        a declared deduction's own, or an item of a module known by a
        ``Deduction`` bound. A declaration a module or a signature gives the
        same name does not.

        Parameters
        ----------
        path : str
            A file of the unit.
        names : Collection[str]
            The members asked for, as ``closure``, or as
            ``Certificate.check`` for one below a family.

        Returns
        -------
        tuple[tuple[int, str], ...]
            For each such name, its byte offset and the member, in source
            order.

        Raises
        ------
        MigrationError
            If the file's graph or a module body in it does not resolve, or
            a path names nothing.
        """
        graph = self.graph(path)
        system = ModuleSystem(graph, {})
        found: set[tuple[int, str]] = set()
        for item in self._file_resolutions(path, graph):
            if item.symbol is None or item.role != "reference":
                continue
            written = ".".join((item.symbol.name, *item.path))
            if not any(
                written == name or written.endswith(f".{name}") for name in names
            ):
                continue
            location = SourceLocation(file=path, line=item.line, column=item.column)
            try:
                symbol, rest = system.dereference(item.symbol, item.path, location)
                known = None if rest else system.known_signature(symbol.module)
            except COMPILER_REFUSALS as error:
                raise MigrationError(
                    f"{path}: line {item.line}, column {item.column + 1}: the name "
                    f"does not resolve: {error}"
                ) from error
            member = ".".join(rest)
            if member in names and "deduction" in symbol.kinds:
                found.add((item.start, member))
            elif known is not None and known.deduction is not None:
                found.add((item.start, symbol.name))
        return tuple(sorted(found))

    def member_reads(self, path: str, member: str) -> tuple[MemberRead, ...]:
        """The names of a file that read a member a declaration generates.

        Parameters
        ----------
        path : str
            A file of the unit.
        member : str
            The member, as ``fold``.

        Returns
        -------
        tuple[MemberRead, ...]
            Each such name, in source order.

        Raises
        ------
        MigrationError
            If the file's graph or a module body in it does not resolve, or
            a path names nothing.
        """
        found = {
            item.start: MemberRead(start=item.start, end=item.end, name=name)
            for item, name in self._dereferenced(path)
            if item.path and item.path[-1] == member
        }
        return tuple(found[start] for start in sorted(found))

    def spelling(self, path: str, line: int) -> ScopeSpelling:
        """How the scope at a line of a file writes the names it reaches.

        Parameters
        ----------
        path : str
            A file of the unit.
        line : int
            A 1-based line of it.

        Returns
        -------
        ScopeSpelling
            The flat program's names and modules, with what the innermost
            module body at the line writes for each.

        Raises
        ------
        MigrationError
            If the file's graph does not resolve, or its program has no
            such line.
        """
        location = SourceLocation(file=path, line=line, column=0)
        try:
            found = ModuleSystem(self.graph(path), {}).spelling_at(location)
        except COMPILER_REFUSALS as error:
            raise MigrationError(f"{path}: line {line}: {error}") from error
        if found is None:
            raise MigrationError(f"{path}: line {line} is in no module of the program")
        return found

    def spelled(self, path: str, line: int, text: str) -> str | None:
        """Source text over the flat program's names, as a scope writes it.

        Parameters
        ----------
        path : str
            A file of the unit.
        line : int
            A 1-based line of it, in the scope.
        text : str
            The text, each name as the flat program has it.

        Returns
        -------
        str | None
            The text, or ``None`` if the scope reaches neither a name's item
            nor its module.

        Raises
        ------
        MigrationError
            If the file's graph does not resolve, or its program has no
            such line.
        """
        scope = self.spelling(path, line)
        items = {item.flat: item.written for item in scope.items}
        modules = {item.flat: item.written for item in scope.modules}
        unreached: list[str] = []

        def written(match: re.Match[str]) -> str:
            module, item, rest = match.groups()
            found = items.get(f"{module}:{item}")
            if found is None:
                within = modules.get(module)
                if within is None:
                    unreached.append(match.group())
                    return match.group()
                found = f"{within}.{item}" if within else item
            return found + rest

        result = _FLAT_NAME.sub(written, text)
        return None if unreached else result

    def referents(self, path: str) -> dict[int, str]:
        """The flat program's name for each name a file refers to.

        Parameters
        ----------
        path : str
            A file of the unit.

        Returns
        -------
        dict[int, str]
            The flat name by the byte at which the reference starts, a
            member of the item included, as ``FO.Term.fold``.

        Raises
        ------
        MigrationError
            If the file's graph or a module body in it does not resolve, or
            a path names nothing.
        """
        return {item.start: name for item, name in self._dereferenced(path)}

    def _dereferenced(self, path: str) -> list[tuple[Resolution, str]]:
        """Each reference of a file, with the flat program's name for it."""
        graph = self.graph(path)
        system = ModuleSystem(graph, {})
        found: list[tuple[Resolution, str]] = []
        for item in self._file_resolutions(path, graph):
            if item.symbol is None or item.role != "reference":
                continue
            location = SourceLocation(file=path, line=item.line, column=item.column)
            try:
                symbol, rest = system.dereference(item.symbol, item.path, location)
            except COMPILER_REFUSALS as error:
                raise MigrationError(
                    f"{path}: line {item.line}, column {item.column + 1}: the name "
                    f"does not resolve: {error}"
                ) from error
            if symbol is not None:
                named = symbol_flat_name(symbol, graph.root)
                found.append((item, ".".join((named, *rest))))
        return found

    def _file_resolutions(
        self, path: str, graph: ModuleGraph
    ) -> tuple[Resolution, ...]:
        """Every resolution of a file's names, its module bodies included."""
        found = list(graph.checked[graph.root].resolutions)
        names = graph.loaded[graph.root].names
        if names.regions:
            system = ModuleSystem(graph, {})
            for region in names.regions:
                try:
                    checked = system.checked(RegionRef(file=graph.root, vid=region.vid))
                except COMPILER_REFUSALS as error:
                    raise MigrationError(
                        f"{path}: a module body does not resolve: {error}"
                    ) from error
                found.extend(checked.resolutions)
        return tuple(found)

    def _located_codomains(
        self,
        flat: FlatProgram,
        path: str,
        compared: Iterable[tuple[CodomainFactor, str, int]],
    ) -> tuple[LocatedCodomain, ...]:
        """The compared factors a file writes and compares, at their places.

        Parameters
        ----------
        flat : FlatProgram
            The checked program.
        path : str
            The checked file.
        compared : Iterable[tuple[CodomainFactor, str, int]]
            Each factor, with the file and line at which it was compared.

        Returns
        -------
        tuple[LocatedCodomain, ...]
            The factors the unit's revision compared too, in order. One
            written or compared in another file is left to that file.
        """
        found: list[LocatedCodomain] = []
        for factor, file, line in compared:
            if accepts_codomain(self.revision, factor):
                continue
            written = flat.source_map.locate(factor.factor_line, factor.factor_col)
            if (
                written is None
                or not _same_file(file, path)
                or not _same_file(written.file, path)
            ):
                continue
            found.append(
                LocatedCodomain(
                    program_line=line,
                    position=factor.position,
                    factor_line=written.line,
                    factor_column=factor.factor_col,
                    object_name=factor.object_name,
                    elements=factor.element_tree,
                    coordinate=factor.coordinate is not None,
                    fits=factor.fits,
                    returned=factor.returned,
                    counted=factor.counted,
                    finite=factor.finite,
                    unpaired=factor.unpaired,
                    program=factor.program,
                    returned_type=factor.returned_type,
                    open_axes=factor.open_axes,
                )
            )
        return tuple(found)

    def holds(self, file: str) -> bool:
        """Whether a file, as a referent names it, is a file of the unit.

        Parameters
        ----------
        file : str
            A path or a label.

        Returns
        -------
        bool
            Whether the unit names the same file.
        """
        target = Path(file).resolve(strict=False)
        return any(
            item.path == file or Path(item.path).resolve(strict=False) == target
            for item in self.files
        )


def _located_draws(
    flat: FlatProgram, path: str, reported: Iterable[ReportedDraw]
) -> tuple[LocatedDraw, ...]:
    """Each site's last report, with its place in the checked file.

    Parameters
    ----------
    flat : FlatProgram
        The checked program.
    path : str
        The checked file.
    reported : Iterable[ReportedDraw]
        The elaborator's reports, in order.

    Returns
    -------
    tuple[LocatedDraw, ...]
        One draw per program and site label and occurrence. A program
        reports its sites once before its codomain is compared and once at
        their final types, so a report replaces the one it repeats.
    """
    latest: dict[tuple[str, str, int, int], ReportedDraw] = {}
    for draw in reported:
        latest[draw.program, draw.site, draw.step_line, draw.step_col] = draw
    found: list[LocatedDraw] = []
    for draw in latest.values():
        place = flat.source_map.locate(draw.step_line, draw.step_col)
        here = place is not None and _same_file(place.file, path)
        found.append(
            LocatedDraw(
                program=draw.program,
                site=draw.site,
                kind=draw.kind,
                family=draw.family,
                element=render_static(draw.element),
                extents=tuple(render_static(extent) for extent in draw.extents),
                event_rank=draw.event_rank,
                codomain_length=draw.codomain_length,
                length_fixed=draw.length_fixed,
                fixed_event=draw.fixed_event,
                inputs=tuple(
                    LocatedInput(
                        name=item.name,
                        element=render_static(item.element),
                        extents=tuple(render_static(extent) for extent in item.extents),
                        open_axes=item.open_axes,
                    )
                    for item in draw.inputs
                ),
                line=place.line if place is not None and here else 0,
                column=draw.step_col,
            )
        )
    return tuple(found)


def changed_draws(
    before: CheckedFile, after: CheckedFile
) -> tuple[tuple[LocatedDraw, LocatedDraw | None], ...]:
    """The draws of a file that a rewrite of it did not keep.

    Parameters
    ----------
    before : CheckedFile
        The check of the file as it was.
    after : CheckedFile
        The check of the rewritten file.

    Returns
    -------
    tuple[tuple[LocatedDraw, LocatedDraw | None], ...]
        Each draw whose law differs, with the rewritten draw, or None for a
        site the rewritten program no longer has. Only a program both checks
        elaborated is compared, and a site is missing only from a program
        that checks.
    """

    def by_site(checked: CheckedFile) -> dict[tuple[str, str], list[LocatedDraw]]:
        sites: dict[tuple[str, str], list[LocatedDraw]] = {}
        for draw in checked.draws:
            sites.setdefault((draw.program, draw.site), []).append(draw)
        return sites

    old, new = by_site(before), by_site(after)
    programs = {program for program, _ in new}
    found: list[tuple[LocatedDraw, LocatedDraw | None]] = []
    for key, draws in old.items():
        if key[0] not in programs:
            continue
        kept = new.get(key, [])
        for position, draw in enumerate(draws):
            if position < len(kept):
                if kept[position].law != draw.law:
                    found.append((draw, kept[position]))
            elif after.failure is None:
                found.append((draw, None))
    return tuple(found)


def _family_items(flat: FlatProgram, ranged: Collection[str]) -> tuple[FamilyItem, ...]:
    """The abstract ``family`` items a program's generic code is checked at.

    Parameters
    ----------
    flat : FlatProgram
        The program.
    ranged : Collection[str]
        The names of the families its check used as axes.

    Returns
    -------
    tuple[FamilyItem, ...]
        One per family item of a functor parameter or a sealed module, at
        the line of the signature item it comes from.
    """
    if flat.checking is None:
        return ()
    found: list[FamilyItem] = []
    for statement in flat.checking.statements:
        if not isinstance(statement, QiecFamilyDecl):
            continue
        finite = representative_name(statement.name, finite=True)
        written = [constructor.name for constructor in statement.constructors]
        if written not in ([finite], [representative_name(statement.name)]):
            continue
        place = flat.source_map.locate(statement.line)
        found.append(
            FamilyItem(
                name=statement.name,
                finite=written == [finite],
                axis=statement.name in ranged,
                file=None if place is None else place.file,
                line=0 if place is None else place.line,
            )
        )
    return tuple(found)


def _package_module(path: str) -> tuple[Workspace, str] | None:
    """The package and module path of a file, if it lies in a package."""
    candidate = Path(path)
    if not candidate.is_file():
        return None
    return package_module_of(candidate)


def _file_of(path: str) -> Path:
    """The file a unit's path names, or the Markdown file a block is of.

    Parameters
    ----------
    path : str
        A path of the unit; a block is labelled ``FILE#block``.

    Returns
    -------
    Path
        The file, which need not exist.
    """
    return Path(path.split("#", 1)[0])


_BLOCK = "#block"
"""What follows a document's path in the label of one of its blocks."""


def _read_from(path: str) -> str:
    """The file the compiler is told a file of a unit is read from.

    A document's check reads each of its blocks as source of the document
    (`quivers.literate.documents.compile_unit`), so a path a block writes is
    relative to the document's directory. A block that is a file of a package
    the document spells (``compile: file``) is read under a label of its own
    there, and stands under its own path here.

    Parameters
    ----------
    path : str
        A path of the unit.

    Returns
    -------
    str
        The document, for a block of one; else the path itself.
    """
    return path.removesuffix(_BLOCK)


def _labelled(message: str, path: str) -> str:
    """A diagnostic of a block with its places given in the block.

    The lines of a block's source are its own, not the document's, so a place
    the compiler gives in the document is written under the block's label.

    Parameters
    ----------
    message : str
        The compiler's diagnostic of the program rooted at the path.
    path : str
        The path of the unit.

    Returns
    -------
    str
        The diagnostic.
    """
    read = _read_from(path)
    if read == path:
        return message
    return re.sub(rf"{re.escape(read)}(?=:\d)", lambda _: path, message)


def _host_workspace(path: str) -> Workspace | None:
    """The package whose directory holds a file, or the file a block is of.

    A block of a Markdown file is labelled ``FILE#block`` (or below
    ``FILE#files``); it lies where its file does.
    """
    candidate = _file_of(path)
    if not candidate.is_file():
        return None
    directory = find_package_root(candidate.resolve())
    return Workspace(directory) if directory is not None else None


class FileContext(ValueModel):
    """What a feature's unit collector knows about the file it migrates.

    Parameters
    ----------
    unit : MigrationUnit
        The unit the file belongs to.
    path : str
        The file.
    notes : list[MigrationNote]
        The notes the hop's features attach to the file, in the order
        attached.
    """

    unit: MigrationUnit = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    path: str
    notes: list[MigrationNote] = dx.field(
        default=[], opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def tensor_sites(self) -> tuple[TensorSite, ...]:
        """The tensor sites of the file's module graph that the file writes.

        Returns
        -------
        tuple[TensorSite, ...]
            The sites located in this file; a site of an imported module
            is left to that module's own file.

        Raises
        ------
        MigrationError
            If the file's module graph does not resolve.
        """
        here = Path(self.path).resolve(strict=False)
        return tuple(
            site
            for site in self.unit.tensor_sites(self.path)
            if site.file == self.path or Path(site.file).resolve(strict=False) == here
        )

    def note(self, line: int, column: int, message: str) -> None:
        """Attach a note to a position of the file.

        Parameters
        ----------
        line : int
            The 1-based line.
        column : int
            The 1-based character column.
        message : str
            What the site is, and why the hop left it.
        """
        self.notes.append(
            MigrationNote(path=self.path, line=line, column=column, message=message)
        )


def single_file_context(source: bytes, *, path: str = "<source>") -> FileContext:
    """The context of a file migrated alone, as its own unit.

    Parameters
    ----------
    source : bytes
        The file's source.
    path : str
        The name its notes and diagnostics carry.

    Returns
    -------
    FileContext
        A context whose unit holds only this file.
    """
    return FileContext(unit=MigrationUnit.of(((path, source),)), path=path, notes=[])


class UnitMigration(ValueModel):
    """The result of migrating a unit through one or more hops.

    Parameters
    ----------
    files : tuple[UnitFile, ...]
        Every file of the unit at the target revision, in the unit's
        order.
    notes : tuple[MigrationNote, ...]
        Every note the hops attached, in hop order and then file order.
    finished : MigrationUnit or None
        The files as the last hop read them, holding each check of their
        final text it made, or None when it read none.
    left : tuple[str, ...]
        The files no hop read, since they parse only at the target.
    """

    files: tuple[UnitFile, ...]
    notes: tuple[MigrationNote, ...] = ()
    finished: MigrationUnit | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    left: tuple[str, ...] = ()


UnitMigrator = Callable[[MigrationUnit], UnitMigration]
"""A hop, or a chain of hops, over a whole unit."""


__all__ = [
    "CheckedFile",
    "LocatedObservation",
    "LocatedCodomain",
    "LocatedTabulation",
    "FileContext",
    "FileMigrationError",
    "Referent",
    "MigrationNote",
    "MigrationUnit",
    "UnitFile",
    "UnitMigration",
    "UnitMigrator",
    "single_file_context",
]
