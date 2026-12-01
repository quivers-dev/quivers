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

from collections.abc import Mapping
from pathlib import Path

from quivers.dsl.ast_nodes import Module
from quivers.dsl.compiler import Compiler, CompileError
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
    ModuleError,
    interpret_file,
    interpret_source,
)
from quivers.dsl.parser import ParseError, parse, parse_file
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
    QvrQiecLowerer,
    QvrQiecSource,
    has_qiec_surface,
    lower_qvr_to_qiec,
    non_qiec_projection,
    qiec_projection,
)
from quivers.program import Program


def _compile_flat(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    data: dict | None,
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

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    CompileError
        If the flat program does not compile; an error in an imported
        module names that module's file and line.
    """
    compiler = Compiler(flat.module, module_name=module_name, file_path=file_path)
    if data is not None:
        compiler.bind_data(data)
    try:
        return compiler.compile()
    except CompileError as error:
        located = flat.source_map.locate(error.line, error.col)
        if located is None or flat.source_map.module_at(error.line) == flat.root:
            raise
        message = str(error).removeprefix(f"line {error.line}, col {error.col}: ")
        raise CompileError(
            f"{located.file}: {message}", located.line, located.column
        ) from error


def loads(
    source: str,
    *,
    data: dict | None = None,
    modules: Mapping[str, str] | None = None,
    roots: tuple[str | Path, ...] = (),
) -> Program:
    """Compile .qvr source text into a trainable Program.

    The source is the root module. Its imports are found in ``modules``
    first and then below ``roots``; the module graph is interpreted into
    one flat program, which is compiled.

    Parameters
    ----------
    source : str
        The ``.qvr`` source.
    data : dict, optional
        Maps string keys to tensors (or tensor-like objects) for
        any ``from_data("KEY")`` initializers in the source. The
        compiler looks each key up at compile time; an unknown key
        raises `CompileError`.
    modules : Mapping[str, str], optional
        Module sources by dotted module path, for imports.
    roots : tuple[str | Path, ...]
        Directories imported module paths are relative to.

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
        source,
        loader=MappingLoader(modules) if modules else None,
        roots=roots,
    )
    return _compile_flat(flat, module_name="source", file_path="<source>", data=data)


def load(
    path: str | Path,
    *,
    data: dict | None = None,
    roots: tuple[str | Path, ...] | None = None,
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
        flat, module_name=Path(path).stem, file_path=str(path), data=data
    )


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
    "CompileError",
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
    "loads",
    "lower_qvr_to_qiec",
    "map_let_expr",
    "module_to_source",
    "non_qiec_projection",
    "parse",
    "parse_file",
    "qiec_projection",
    "static_argument_to_source",
    "substitute_let_expr",
    "walk_let_expr",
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
