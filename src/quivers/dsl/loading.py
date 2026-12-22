"""Load, compile, and check QVR source as the package's entry points.

`quivers.dsl` re-exports these: `load` and `loads` compile a file or text into a
trainable `Program`, `load_deduction` loads one standalone deduction,
`check_module_language` checks a module's language without compiling it, and
`check_signature_laws` reports the laws of a signature.
"""

from collections.abc import Iterable, Mapping, Sequence

from pathlib import Path
from typing import Literal

import didactic.api as dx


from quivers.dsl.compiler import Compiler, CompileError
from quivers.dsl.literate.tangle import module_stem

from quivers.qiec.holes import HoleError, refuse_holes

from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.types import TypeExpr, render_static


from quivers.dsl.modules import (
    FlatProgram,
    MappingLoader,
    ModuleDiagnostic,
    ModuleError,
    SourceLocation,
    interpret,
    interpret_file,
    interpret_source,
    module_error,
)

from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.modules.elaborate import (
    LawObligation,
    LawOperation,
    mentions_abstract_item,
)

from quivers.dsl.theories import (
    TheoryError,
    TheoryValue,
    check_instance,
    finite_values,
    law_name,
    law_terms,
    named_type,
    signature_theory,
    term_operations,
)

from quivers.dsl.theories.carriers import CarrierError

from quivers.testing.laws import Json, LawFailure, LawUntestable, law_at_instance


from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


from quivers.dsl.qiec_lowering import (
    lower_qvr_to_qiec,
)

from quivers.family_catalog import FamilyCatalog

from quivers.program import Program

from quivers.stochastic.agenda import DeductionSystem


def _refuse_unfilled(flat: FlatProgram, file_path: str) -> None:
    """Refuse a flat program that needs a hole no link fills.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    file_path : str
        The root module's file.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` naming every unfilled hole.
    """
    if flat.unfilled:
        raise module_error(
            "hole-unfilled",
            "the program needs holes no link fills: "
            + ", ".join(".".join(hole.path) for hole in flat.unfilled)
            + "; fill each with `link <hole> = <module>`",
            SourceLocation(file=file_path),
        )


def _compile_flat(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    data: dict | None,
    members: Iterable[str] = (),
) -> Program:
    """Compile a flat program, locating errors in imported modules.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The compiled module's name.
    file_path : str
        The root module's file.
    data : dict | None
        Bindings for ``from_data("KEY")`` initializers.
    members : Iterable[str]
        Generated relation and string-graph members to declare beyond those
        the source names.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    CompileError
        If the flat program does not compile; an error in an imported
        module names that module's file and line.
    ModuleError
        With code ``hole-unfilled`` if the program needs a hole that no
        link fills (the package itself still checks).
    """
    checking = check_module_language(
        flat, module_name=module_name, file_path=file_path, data=data
    )
    if checking is not None:
        # A functor body is in the checking program even when no
        # application puts it in the run-time program; its holes are holes
        # of the module all the same.
        try:
            refuse_holes(checking, action="compilation to PyTorch")
        except HoleError as error:
            raise CompileError(str(error), 0, 0) from error
    _refuse_unfilled(flat, file_path)
    compiler = Compiler(
        flat.module, module_name=module_name, file_path=file_path, members=members
    )
    if data is not None:
        compiler.bind_data(data)
    try:
        program = compiler.compile()
    except CompileError as error:
        located = flat.source_map.locate(error.line, error.col)
        if located is None or flat.source_map.module_at(error.line) == flat.root:
            raise
        message = str(error).removeprefix(f"line {error.line}, col {error.col}: ")
        raise CompileError(
            f"{located.file}: {message}", located.line, located.column
        ) from error
    if flat.laws and program.qiec is not None:
        check_signature_laws(flat, program.qiec)
    return program


def check_module_language(
    flat: FlatProgram,
    *,
    module_name: str = "source",
    file_path: str = "<source>",
    data: dict | None = None,
) -> QiecModule | None:
    """Check a flat program's module layer through its checking program.

    The checking program keeps the abstract families of functor parameters
    and sealed modules abstract, includes every functor's body once at its
    parameters' signatures, and witnesses every signature match with
    generated code (see `FlatProgram.checking`). Compiling it checks
    generic code against signatures alone, client code against sealed
    signatures alone, and every match. A program without signatures,
    functors, sealing, or module parameters has no checking program.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The compiled module's name.
    file_path : str
        The root module's file.
    data : dict | None
        Bindings for ``from_data("KEY")`` initializers.

    Returns
    -------
    QiecModule | None
        The checked core of the checking program, which holds every
        functor body once (typed holes included), or None when the program
        has no checking program.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` when a witnessed match fails, or
        ``module-abstraction`` when code uses an abstract family of a
        functor parameter or a sealed module as a concrete type.
    CompileError
        If the checking program fails to compile for another reason.
    QiecDiagnosticError
        If QIEC elaboration of the checking program fails for another
        reason.
    """
    if flat.checking is None:
        return None
    compiler = Compiler(flat.checking, module_name=module_name, file_path=file_path)
    if data is not None:
        compiler.bind_data(data)
    try:
        # Checking, not compiling for use: generic code with typed holes is
        # checked around them, and the run-time program is what refuses them.
        compiler.check()
    except (CompileError, QiecDiagnosticError) as error:
        if isinstance(error, QiecDiagnosticError):
            line, column = error.line, error.column
            message = f"[{error.code}] {error.message}"
        else:
            line, column = error.line, error.col
            message = str(error).removeprefix(f"line {line}, col {column}: ")
        for site in flat.checks:
            if site.line == line:
                raise ModuleError(
                    ModuleDiagnostic(
                        code="signature-mismatch",
                        message=f"{site.message}: {message}",
                        location=site.location,
                    )
                ) from error
        located = flat.source_map.locate(line, column)
        location = located or SourceLocation(file=file_path, line=line, column=column)
        if mentions_abstract_item(message):
            raise ModuleError(
                ModuleDiagnostic(
                    code="module-abstraction",
                    message="an abstract family of a functor parameter or a sealed "
                    "module is used as a concrete type (abstract items are "
                    f"spelled `module#item`): {message}",
                    location=location,
                )
            ) from error
        if (
            isinstance(error, QiecDiagnosticError)
            or located is None
            or flat.source_map.module_at(line) == flat.root
        ):
            raise
        raise CompileError(
            f"{located.file}: {message}", located.line, located.column
        ) from error
    return compiler.qiec_module


class LawReport(dx.Model):
    """A law of a signature that one module was checked or tested to satisfy.

    A ``checked`` law held at every assignment of the module's finite
    carriers. A ``tested`` law held at every assignment it was evaluated
    at: generated values of its variables, at each instantiation of its
    free static binders (see `quivers.testing.laws.law_at_instance`).

    Attributes
    ----------
    signature : str
        The signature.
    instance : str
        The module.
    law : str
        The law, as the signature names it.
    status : {"checked", "tested"}
        Whether the law was decided at every assignment of finite carriers
        or tested at generated values.
    cases : int
        The assignments a tested law was evaluated at; 0 for a checked law.
    exhaustive : bool
        Whether a tested law was evaluated at every assignment of every
        instantiation; true for a checked law.
    seed : int | None
        The seed of a tested law's drawn values; None for a checked law.
    instantiations : tuple[str, ...]
        Each instantiation of a tested law's free static binders, such as
        ``State=1, Input=2``.
    """

    signature: str
    instance: str
    law: str
    status: Literal["checked", "tested"] = "checked"
    cases: int = 0
    exhaustive: bool = True
    seed: int | None = None
    instantiations: tuple[str, ...] = ()


class _Untabulated(ValueError):
    """A law whose carriers cannot all be listed, with the reason.

    Parameters
    ----------
    reason : str
        Why the law cannot be decided at every assignment.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def check_signature_laws(
    flat: FlatProgram, module: QiecModule
) -> tuple[LawReport, ...]:
    """Check each module that matches a signature with laws as a model of them.

    A signature's ``equations`` form a theory over its families and the
    other types its computations take and return (sorts) and its
    computations (operations), composed and checked like a ``theory``
    declaration (see `quivers.dsl.modules.elaborate.LawOperation`). Each
    law is checked in each matching module as a finite model of the law's
    own operations and sorts, by `quivers.dsl.theories.check_instance`,
    when every carrier it quantifies over is a closed type whose values can
    be listed and no operation it applies is generic over static binders.
    Any other law is tested at the module by
    `quivers.testing.laws.law_at_instance`: typed at the module, its free
    ``Nat`` binders instantiated at small sizes, and both sides evaluated
    in exact numbers at generated values of its variables.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    tuple[LawReport, ...]
        One report per law of each obligation, in match order and then in
        the order the signature states its laws, each ``checked`` or
        ``tested``.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` when a law fails (naming the law,
        the instantiation and assignment, and both sides' values), is
        ill-formed, or can be neither checked nor tested (naming the law,
        the module, the reason, and the remedy).
    """
    reports: list[LawReport] = []
    theories: dict[str, TheoryValue] = {}
    for obligation in flat.laws:
        location = obligation.location
        try:
            theory = theories.get(obligation.signature)
            if theory is None:
                theory = _obligation_theory(
                    obligation,
                    (*obligation.sorts, *obligation.types),
                    obligation.operations,
                    obligation.equations,
                )
                theories[obligation.signature] = theory
            reports.extend(
                _law_report(obligation, theory, equation, module)
                for equation in obligation.equations
            )
        except TheoryError as error:
            raise ModuleError(
                ModuleDiagnostic(
                    code="signature-mismatch",
                    message=f"module {obligation.instance} does not satisfy the laws "
                    f"of signature {obligation.signature}: {error.message}",
                    location=location,
                )
            ) from error
    return tuple(reports)


def _obligation_theory(
    obligation: LawObligation,
    sorts: Sequence[str],
    operations: Sequence[LawOperation],
    equations: Sequence[EquationDecl],
) -> TheoryValue:
    """The theory of some of a signature's sorts, operations, and laws.

    Parameters
    ----------
    obligation : LawObligation
        The obligation, which names the signature and where it is owed.
    sorts : Sequence[str]
        The sorts.
    operations : Sequence[LawOperation]
        The operations, over those sorts.
    equations : Sequence[EquationDecl]
        The laws.

    Returns
    -------
    TheoryValue
        The theory.

    Raises
    ------
    TheoryError
        If a law is ill-sorted, or panproto refuses the composition.
    """
    return signature_theory(
        obligation.signature,
        sorts,
        [(item.name, item.inputs, item.output) for item in operations],
        equations,
        {},
        line=obligation.location.line,
        col=obligation.location.column,
    )


def _law_report(
    obligation: LawObligation,
    theory: TheoryValue,
    equation: EquationDecl,
    module: QiecModule,
) -> LawReport:
    """Check or test one law of a signature in one matching module.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    theory : TheoryValue
        The signature's theory, whose laws are sort-checked.
    equation : EquationDecl
        The law.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    LawReport
        The law, ``checked`` at every assignment of its finite carriers or
        ``tested`` at generated values.

    Raises
    ------
    TheoryError
        If the law fails at an assignment of finite carriers (naming it and
        both sides' values), or an operation's realization is not a
        computation of the module.
    ModuleError
        With code ``signature-mismatch`` if the law fails at a tested
        assignment, or can be neither checked nor tested.
    """
    lhs, rhs = law_terms(theory, law_name(obligation.signature, equation.name))
    applied = term_operations(lhs) | term_operations(rhs)
    operations = [item for item in obligation.operations if item.name in applied]
    realized = {item.symbol: item.value for item in obligation.interpretations}
    try:
        carriers = _law_carriers(obligation, operations, realized, module)
    except _Untabulated:
        return _tested_report(obligation, equation.name, (lhs, rhs), operations, module)
    check_instance(
        _obligation_theory(
            obligation,
            [s for s in (*obligation.sorts, *obligation.types) if s in carriers],
            operations,
            (equation,),
        ),
        obligation.instance,
        carriers,
        {item.name: realized[item.name] for item in operations},
        module,
        line=obligation.location.line,
        col=obligation.location.column,
    )
    return LawReport(
        signature=obligation.signature,
        instance=obligation.instance,
        law=equation.name,
    )


def _tested_report(
    obligation: LawObligation,
    law: str,
    sides: tuple[Json, Json],
    operations: Sequence[LawOperation],
    module: QiecModule,
) -> LawReport:
    """Test a law whose carriers cannot all be listed at one module.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    law : str
        The law, as the signature names it.
    sides : tuple[Json, Json]
        Its left and right sides.
    operations : Sequence[LawOperation]
        The operations it applies.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    LawReport
        The law, ``tested``.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` if the law fails at an assignment,
        or cannot be tested.
    TheoryError
        If an operation's realization is not a computation of the module.
    """
    realized = {item.symbol: item.value for item in obligation.interpretations}
    computations = {
        item.name: _realizing_computation(
            module, item.name, realized[item.name], obligation.location
        )
        for item in operations
    }
    try:
        tested = law_at_instance(module, sides, computations)
    except LawUntestable as error:
        raise _unverifiable_law(obligation, law, error.reason) from error
    except LawFailure as failure:
        raise ModuleError(
            ModuleDiagnostic(
                code="signature-mismatch",
                message=f"module {obligation.instance} does not satisfy the laws of "
                f"signature {obligation.signature}: law {law!r} {failure.message}",
                location=obligation.location,
            )
        ) from failure
    return LawReport(
        signature=obligation.signature,
        instance=obligation.instance,
        law=law,
        status="tested",
        cases=tested.cases,
        exhaustive=tested.exhaustive,
        seed=tested.seed,
        instantiations=tested.instantiations,
    )


def _law_carriers(
    obligation: LawObligation,
    operations: Sequence[LawOperation],
    realized: Mapping[str, str],
    module: QiecModule,
) -> dict[str, TypeExpr]:
    """The finite carrier of each sort a law quantifies over.

    A law quantifies over the carriers of the sorts its operations take and
    return. A family's carrier is its realization; any other sort's carrier
    is the type the realizing computations take or return there. The law
    can be decided at every assignment only when every carrier is one
    closed type whose values can be listed, and when no operation it
    applies is generic over static binders, whose carriers are families of
    types over them.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    operations : Sequence[LawOperation]
        The operations the law applies.
    realized : Mapping[str, str]
        What realizes each family sort and operation in the run-time program.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    dict[str, TypeExpr]
        Each sort's carrier type, every one finite.

    Raises
    ------
    _Untabulated
        If an operation is generic over static binders, a sort is carried
        by more than one type, or a carrier's values cannot be listed.
    TheoryError
        If an operation's realization is not a computation of the module.
    """
    for operation in operations:
        if operation.binders:
            raise _Untabulated(
                f"it applies {operation.name!r}, which is generic over the static "
                f"binders {', '.join(operation.binders)}"
            )
    carriers: dict[str, TypeExpr] = {}
    for operation in operations:
        computation = _realizing_computation(
            module, operation.name, realized[operation.name], obligation.location
        )
        types = (
            *(parameter.type for parameter in computation.parameters),
            computation.type.result,
        )
        for sort, type_ in zip(
            (*operation.inputs, operation.output), types, strict=True
        ):
            if sort in obligation.sorts:
                try:
                    carrier = named_type(realized[sort], module)
                except CarrierError as error:
                    raise _Untabulated(
                        f"its sort {sort!r} is carried by {realized[sort]} ({error})"
                    ) from error
            else:
                carrier = type_
            known = carriers.setdefault(sort, carrier)
            if known != carrier:
                raise _Untabulated(
                    f"its sort {sort!r} is carried by both {render_static(known)} "
                    f"and {render_static(carrier)}"
                )
    for sort, carrier in carriers.items():
        try:
            finite_values(carrier, module)
        except CarrierError as error:
            raise _Untabulated(
                f"its sort {sort!r} is carried by {render_static(carrier)} ({error})"
            ) from error
    return carriers


def _unverifiable_law(obligation: LawObligation, law: str, reason: str) -> ModuleError:
    """The refusal of a law the check cannot establish.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation, which locates the refusal.
    law : str
        The law, as the signature names it.
    reason : str
        Why it can be neither checked nor tested.

    Returns
    -------
    ModuleError
        A ``signature-mismatch`` naming the law, the signature, the module,
        the reason, and the remedy.
    """
    return ModuleError(
        ModuleDiagnostic(
            code="signature-mismatch",
            message=f"law {law!r} of signature {obligation.signature} cannot be "
            f"checked in module {obligation.instance}: {reason}. A law is checked "
            "at every assignment of carriers whose values can be listed, and "
            "tested at generated values otherwise; state this one as a "
            "`property` over the module's computations, which `qvr test` runs "
            "at the values and numbers it declares",
            location=obligation.location,
        )
    )


def _realizing_computation(
    module: QiecModule, operation: str, name: str, location: SourceLocation
) -> NamedComputation:
    """The computation of the run-time program that realizes an operation.

    Parameters
    ----------
    module : QiecModule
        The compiled run-time program's checked module.
    operation : str
        The operation, for the refusal.
    name : str
        The computation's name.
    location : SourceLocation
        Where the match is required.

    Returns
    -------
    NamedComputation
        The computation.

    Raises
    ------
    TheoryError
        If the module has no computation of that name.
    """
    for computation in module.computations:
        if computation.name == name:
            return computation
    raise TheoryError(
        f"operation {operation!r} is realized by {name!r}, which is not a "
        "computation of the checked module",
        location.line,
        location.column,
    )


def loads(
    source: str | bytes,
    *,
    data: dict | None = None,
    modules: Mapping[str, str] | None = None,
    roots: tuple[str | Path, ...] = (),
    file_path: str | Path | None = None,
    members: Iterable[str] = (),
) -> Program:
    """Compile .qvr source text into a trainable Program.

    The source is the root module. Its imports are found in ``modules``
    first and then below ``roots``; the module graph is interpreted into
    one flat program, which is compiled.

    Parameters
    ----------
    source : str or bytes
        The ``.qvr`` source as text or UTF-8 bytes.
    data : dict, optional
        Maps string keys to tensors (or tensor-like objects) for
        any ``from_data("KEY")`` initializers in the source. The
        compiler looks each key up at compile time; an unknown key
        raises `CompileError`.
    modules : Mapping[str, str], optional
        Module sources by dotted module path, for imports.
    roots : tuple[str | Path, ...]
        Directories imported module paths are relative to.
    file_path : str, Path, or None
        The file the source was read from, which the module's relative
        file references (the table of a table-backed relation) are read
        against, and which diagnostics name; None for text with no file.
    members : Iterable[str]
        Generated members to declare and check beyond those the source
        names, such as ``("R.best",)``: a text relation or string graph
        declares only the queries and renderings that are used.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    ParseError
        If ``source`` or a module it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    CompileError
        If the flat program does not compile.
    """
    flat = interpret_source(
        source.decode("utf-8") if isinstance(source, bytes) else source,
        loader=MappingLoader(modules) if modules else None,
        roots=roots,
    )
    return _compile_flat(
        flat,
        module_name="source",
        file_path="<source>" if file_path is None else str(file_path),
        data=data,
        members=members,
    )


def _file_program(
    path: str | Path, roots: tuple[str | Path, ...] | None
) -> FlatProgram:
    if roots is None:
        # The package builder itself uses the DSL compiler.
        from quivers.packages.workspace import load_package_file

        graph = load_package_file(path)
        if graph is not None:
            return interpret(graph)
    return interpret_file(path, roots=roots)


def load(
    path: str | Path,
    *,
    data: dict | None = None,
    roots: tuple[str | Path, ...] | None = None,
    members: Iterable[str] = (),
) -> Program:
    """Load and compile a .qvr or .qvr.md file into a trainable Program.

    A package module resolves imports in its package's build. A loose file
    resolves them relative to its own directory. Explicit ``roots`` override
    both defaults.

    Parameters
    ----------
    path : str | Path
        The source file. Its name without the source suffix names the module.
    data : dict, optional
        Maps string keys to tensors for any ``from_data("KEY")``
        initializers in the file, as in `loads`.
    roots : tuple[str | Path, ...], optional
        Directories module paths are relative to.
    members : Iterable[str]
        Generated members to declare beyond those the file names, as in
        `loads`.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    OSError
        If the file cannot be read.
    ParseError
        If the file or a module it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    CompileError
        If the flat program does not compile.
    """
    flat = _file_program(path, roots)
    return _compile_flat(
        flat,
        module_name=module_stem(path),
        file_path=str(path),
        data=data,
        members=members,
    )


def load_deduction(
    path: str | Path, name: str, *, roots: tuple[str | Path, ...] | None = None
) -> DeductionSystem:
    """Load one standalone deduction on the agenda backend.

    Resolve imports as in `load` and expand grammar parts before compiling the deduction.
    This is useful for grammars run directly on input tokens and chart axioms.
    Use `load` for models that also need their checked QIEC programs.
    """
    flat = _file_program(path, roots)
    compiler = Compiler(
        flat.module,
        module_name=module_stem(path),
        file_path=str(path),
        lower_qiec=False,
    )
    return compiler.compile_deduction(name)


def lower_flat_to_qiec(
    flat: FlatProgram,
    *,
    module_name: str = "source",
    file_path: str = "<source>",
    elaborate_programs: bool = True,
    families: FamilyCatalog | None = None,
) -> QiecModule:
    """Check and lower an interpreted module graph to one QIEC module.

    This is the QIEC route of `loads` and `load`: the module layer is
    checked through the checking program, the flat program is lowered by
    `lower_qvr_to_qiec`, and the laws of every matched signature are
    checked against the lowered module.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph (`quivers.dsl.modules.interpret_source`
        or `quivers.dsl.modules.interpret_file`).
    module_name : str
        Name the stable identities derive from.
    file_path : str
        The root module's file, recorded on diagnostics.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    families : FamilyCatalog | None
        Compilation-local custom distribution contracts and native bindings.

    Returns
    -------
    QiecModule
        The checked, lowered module.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` if the program needs a hole no link
        fills, or a module-layer code from `check_module_language` and
        `check_signature_laws`.
    QiecDiagnosticError
        If lowering rejects the flat program; a diagnostic in an imported
        module names that module's file and line.
    CompileError
        If the checking program fails to compile.
    """
    check_module_language(flat, module_name=module_name, file_path=file_path)
    _refuse_unfilled(flat, file_path)
    try:
        module = lower_qvr_to_qiec(
            flat.module,
            module_name=module_name,
            file_path=file_path,
            elaborate_programs=elaborate_programs,
            families=families,
        )
    except QiecDiagnosticError as error:
        located = flat.source_map.locate(error.line, error.column)
        if located is None or flat.source_map.module_at(error.line) == flat.root:
            raise
        raise QiecDiagnosticError(
            error.message,
            code=error.code,
            file=located.file,
            line=located.line,
            column=located.column,
            program=error.program,
        ) from error
    check_signature_laws(flat, module)
    return module


__all__ = [
    "check_module_language",
    "LawReport",
    "check_signature_laws",
    "loads",
    "load",
    "load_deduction",
    "lower_flat_to_qiec",
]
