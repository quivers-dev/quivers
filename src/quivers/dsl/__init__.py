"""quivers DSL: parse .qvr files into trainable PyTorch models.

The DSL provides a declarative syntax for specifying V-enriched
categorical morphism networks that compile to ``quivers.Program``
instances (``nn.Module`` subclasses). Parsing is delegated to panproto
via the ``qvr`` tree-sitter grammar; the AST is a tree of
[`quivers.dsl.ast_nodes`][quivers.dsl.ast_nodes] didactic Models.

Morphism roles need not be declared: a morphism drawn with ``sample``
compiles as latent, one drawn with ``observe`` as observed, and any
other morphism as a kernel. An explicit ``[role=...]`` option always
wins over inference.

Quick start
-----------
::

    from quivers.dsl import load, loads

    program = loads('''
        object Resp : FinSet 8
        morphism bias : Resp -> Real 1 ~ Normal(0.0, 5.0)
        program m : Resp -> Resp
            let b <- sample bias
            observe y : Resp <- Normal(b, 1.0)
            return y
        export m
    ''')

    program = load("model.qvr")

    optimizer = torch.optim.Adam(program.parameters())
"""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import Module
from quivers.dsl.compiler import Compiler, CompileError
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.module import QiecModule
from quivers.dsl.constraints import Violation, check_constraints
from quivers.dsl.emit import EmitError, module_to_source, static_argument_to_source
from quivers.dsl.family_schemas import (
    DISTRIBUTION_FAMILIES,
    FAMILY_ALIASES,
    PARAMETER_ALIASES,
    family_parameter_names,
    family_parameterizations,
)
from quivers.dsl.let_expr_traversal import (
    LetExprExtension,
    free_let_callees,
    free_let_names,
    let_expr_children,
    map_let_expr,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.dsl.structure_terms import (
    NOMINAL_KINDS,
    STRUCTURE_STATEMENT_TYPES,
    StructureEncodingError,
    StructureLayer,
    StructureStatement,
    decode_structures,
    module_structure_layer,
    split_statement,
    structure_layer,
    structured_module,
)
from quivers.dsl.modules import (
    FlatProgram,
    MappingLoader,
    ModuleDiagnostic,
    ModuleError,
    SourceLocation,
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
from quivers.dsl.parser import ParseError, parse, parse_file
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.deduction_conservativity import (
    MAX_LENGTH,
    MAX_SENTENCES,
    ExtensionVerdict,
    classify_extension,
    classify_extensions,
    extension_notes,
)
from quivers.dsl.deduction_reification import (
    ReificationError,
    reify_cores,
    slot_sorts,
    open_atoms,
    slot_classes,
)
from quivers.dsl.deduction_schemata import (
    SHARED_OPTION,
    SchemaError,
    SchemaValue,
    assignments,
    canonical_rule,
    constraint_location,
    constraint_names,
    evaluate_condition,
    family_parameter_key,
    index_values,
    instantiate,
    render_value,
    schema_parameters,
    shared_weight_key,
)
from quivers.dsl.program_theory import (
    QVR_DEDUCTION_PROTOCOL,
    QVR_PROGRAM_PROTOCOL,
    extract_deduction_schema,
    extract_program_schema,
)
from quivers.dsl.pygments_lexer import QvrLexer
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.row_inference import (
    InferenceError,
    TypeScheme,
    expression_of,
    principal_type,
)
from quivers.dsl.qiec_lowering import (
    QIEC_STATEMENT_TYPES,
    QVR_SOURCE_VERSION,
    CheckedQvrQiec,
    LoweringGap,
    PlaceholderLowering,
    QvrQiecLowerer,
    QvrQiecSource,
    has_qiec_surface,
    lower_qvr_to_qiec,
    non_qiec_projection,
    placeholder_name,
    qiec_projection,
    written_names,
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


def load(
    path: str | Path,
    *,
    data: dict | None = None,
    roots: tuple[str | Path, ...] | None = None,
    members: Iterable[str] = (),
) -> Program:
    """Load and compile a .qvr file into a trainable Program.

    The file is the root module. Its imports are found below ``roots``
    (the file's own directory by default); the module graph is
    interpreted into one flat program, which is compiled.

    Parameters
    ----------
    path : str | Path
        The ``.qvr`` file. Its stem names the compiled module.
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
    flat = interpret_file(path, roots=roots)
    return _compile_flat(
        flat,
        module_name=Path(path).stem,
        file_path=str(path),
        data=data,
        members=members,
    )


def load_deduction(
    path: str | Path, name: str, *, roots: tuple[str | Path, ...] | None = None
) -> DeductionSystem:
    """Load one standalone deduction on the agenda backend.

    Resolve imports and expand grammar parts before compiling the deduction.
    This is useful for grammars run directly on input tokens and chart axioms.
    Use `load` for models that also need their checked QIEC programs.
    """
    flat = interpret_file(path, roots=roots)
    compiler = Compiler(
        flat.module, module_name=Path(path).stem, file_path=str(path), lower_qiec=False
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
    "LetExprExtension",
    "DISTRIBUTION_FAMILIES",
    "FAMILY_ALIASES",
    "PARAMETER_ALIASES",
    "QIEC_STATEMENT_TYPES",
    "QVR_DEDUCTION_PROTOCOL",
    "QVR_PROGRAM_PROTOCOL",
    "QVR_SOURCE_VERSION",
    "CheckedQvrQiec",
    "LoweringGap",
    "PlaceholderLowering",
    "CompileError",
    "LawReport",
    "check_module_language",
    "check_signature_laws",
    "lower_flat_to_qiec",
    "Compiler",
    "EmitError",
    "Module",
    "ModuleError",
    "ParseError",
    "QiecDiagnosticError",
    "QvrLexer",
    "QvrQiecLowerer",
    "QvrQiecSource",
    "Violation",
    "check_constraints",
    "extract_deduction_schema",
    "extract_program_schema",
    "family_parameter_names",
    "family_parameterizations",
    "free_let_callees",
    "free_let_names",
    "has_qiec_surface",
    "let_expr_children",
    "load",
    "load_deduction",
    "loads",
    "lower_qvr_to_qiec",
    "map_let_expr",
    "module_to_source",
    "non_qiec_projection",
    "parse",
    "placeholder_name",
    "parse_file",
    "qiec_projection",
    "static_argument_to_source",
    "substitute_let_expr",
    "walk_let_expr",
    "written_names",
    "open_atoms",
    "slot_classes",
]
__all__ += [
    "InferenceError",
    "TypeScheme",
    "expression_of",
    "principal_type",
]
__all__ += [
    "NOMINAL_KINDS",
    "STRUCTURE_STATEMENT_TYPES",
    "StructureEncodingError",
    "StructureLayer",
    "StructureStatement",
    "decode_structures",
    "module_structure_layer",
    "split_statement",
    "structure_layer",
    "structured_module",
]
__all__ += [
    "CompositionError",
    "ExtensionVerdict",
    "MAX_LENGTH",
    "MAX_SENTENCES",
    "ReificationError",
    "SHARED_OPTION",
    "SchemaError",
    "SchemaValue",
    "assignments",
    "canonical_rule",
    "classify_extension",
    "classify_extensions",
    "compose_deductions",
    "constraint_location",
    "constraint_names",
    "evaluate_condition",
    "extension_notes",
    "family_parameter_key",
    "index_values",
    "instantiate",
    "reify_cores",
    "render_value",
    "schema_parameters",
    "shared_weight_key",
    "slot_sorts",
]
