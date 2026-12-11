"""Load, compile, and check QVR source as the package's entry points.

`quivers.dsl` re-exports these: `load` and `loads` compile a file or text into a
trainable `Program`, `load_deduction` loads one standalone deduction,
`check_module_language` checks a module's language without compiling it, and
`check_signature_laws` reports the laws of a signature.
"""

from collections.abc import Iterable, Mapping

from pathlib import Path

from typing import Literal

import didactic.api as dx


from quivers.dsl.compiler import Compiler, CompileError
from quivers.dsl.literate.tangle import module_stem

from quivers.qiec.holes import HoleError, refuse_holes

from quivers.qiec.module import QiecModule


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

from quivers.dsl.modules.elaborate import mentions_abstract_item

from quivers.dsl.theories import (
    TheoryError,
    TheoryValue,
    check_instance,
    finite_values,
    named_type,
    signature_theory,
)

from quivers.dsl.theories.carriers import CarrierError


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
    """How one module met its obligation to a signature's laws.

    Attributes
    ----------
    signature : str
        The signature.
    instance : str
        The module.
    status : Literal["checked", "assumed"]
        ``checked`` when every law held at every assignment of the
        module's finite carriers; ``assumed`` when a carrier is not finite,
        so the laws are recorded as assumed rather than passed.
    reason : str
        For an assumed obligation, why it could not be checked.
    """

    signature: str
    instance: str
    status: Literal["checked", "assumed"]
    reason: str = ""


def check_signature_laws(
    flat: FlatProgram, module: QiecModule
) -> tuple[LawReport, ...]:
    """Check each module that matches a signature with laws as a model of them.

    A signature's ``equations`` form a theory over its abstract families
    (sorts) and its computations over them (operations), composed and
    checked like a ``theory`` declaration; each matching module is checked
    as a finite model of it by `quivers.dsl.theories.check_instance` when
    its families are finite, and its obligation is recorded as assumed
    otherwise.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    tuple[LawReport, ...]
        One report per obligation, in match order.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` when a law fails (naming the law,
        the assignment, and both sides' values) or is ill-formed.
    """
    reports: list[LawReport] = []
    theories: dict[str, TheoryValue] = {}
    for obligation in flat.laws:
        location = obligation.location
        try:
            theory = theories.get(obligation.signature)
            if theory is None:
                theory = signature_theory(
                    obligation.signature,
                    obligation.sorts,
                    [
                        (item.name, item.inputs, item.output)
                        for item in obligation.operations
                    ],
                    obligation.equations,
                    {},
                    line=location.line,
                    col=location.column,
                )
                theories[obligation.signature] = theory
            carriers = [
                item.value
                for item in obligation.interpretations
                if item.symbol in obligation.sorts
            ]
            try:
                for carrier in carriers:
                    finite_values(named_type(carrier, module), module)
            except CarrierError as error:
                reports.append(
                    LawReport(
                        signature=obligation.signature,
                        instance=obligation.instance,
                        status="assumed",
                        reason=str(error),
                    )
                )
                continue
            check_instance(
                theory,
                obligation.instance,
                {item.symbol: item.value for item in obligation.interpretations},
                module,
                line=location.line,
                col=location.column,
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
        reports.append(
            LawReport(
                signature=obligation.signature,
                instance=obligation.instance,
                status="checked",
            )
        )
    return tuple(reports)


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
