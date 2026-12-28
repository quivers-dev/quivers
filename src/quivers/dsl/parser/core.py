"""Top-level parse entry points and whole-tree syntax validation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import panproto

from quivers.dsl.ast_nodes import (
    ExportDecl,
    ExprIdent,
    Module,
    Statement,
)
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.dsl._source_text import SourceText, record_source
from quivers.dsl.parser._registry import ParseError, _Tree, _registry
from quivers.dsl.ast_nodes.experiments import ExperimentDecl
from quivers.dsl.parser.axes import (
    walk_fin_type,
    walk_reduction,
    walk_tabulation,
    walk_tensor_type,
)
from quivers.dsl.parser.experiments import EXPERIMENT_KIND, walk_experiment_decl
from quivers.dsl.parser.expressions import _QIEC_VALUE_WALKERS
from quivers.dsl.parser.imports import walk_import, walk_open
from quivers.dsl.parser.linking import LINKING_WALKERS
from quivers.dsl.parser.names import local_name_view
from quivers.dsl.parser.notation import walk_quotation
from quivers.dsl.parser.qiec import _QIEC_TYPE_WALKERS
from quivers.dsl.parser.scopes import (
    FileNames,
    ImportedName,
    analyze_names,
    top_level_statements,
)
from quivers.dsl.parser.statements import _walk_statement
from quivers.dsl.parser._test_kinds import TEST_KINDS
from quivers.dsl.parser.testing import doc_examples, walk_test_decl

# The walkers of finite axes and quotations are defined in modules that
# import the type and expression walkers, so the tables those walkers
# dispatch through are completed here, by the module every parse enters.
_QIEC_TYPE_WALKERS["qiec_fin_type"] = walk_fin_type
_QIEC_TYPE_WALKERS["qiec_tensor_type"] = walk_tensor_type
_QIEC_VALUE_WALKERS["let_tabulation"] = walk_tabulation
_QIEC_VALUE_WALKERS["let_reduction"] = walk_reduction
_QIEC_VALUE_WALKERS["quotation"] = walk_quotation


_SNIPPET_MAX = 60

RESERVED_LET_WORDS: dict[str, str] = {
    "unit": "the unit value",
    "true": "the Boolean literal true",
    "false": "the Boolean literal false",
    "not": "Boolean negation",
    "factor": "the factor comprehension",
    "case": "a case function",
    "for": "a tabulation",
}
"""The words a let expression reads as something other than a name.

They are the unit value ``unit``, the Booleans ``true`` and ``false``,
the negation ``not``, and the expression keywords ``factor``, ``case`` and
``for``, each mapped to what it denotes. A binder spelled as one of them could never
be referred to, since every later occurrence parses as the literal or
the keyword, so a binder may not use them.
"""

#: A reserved word in a lambda parameter's place: after a binding's
#: ``=``, an argument list's opening parenthesis or comma, or another
#: parameter's arrow. Such a lambda does not parse as one, so the source
#: text, not the tree, shows where it is bound.
_RESERVED_LAMBDA = re.compile(
    rb"(?:[(,=]|->)\s*\b(" + "|".join(RESERVED_LET_WORDS).encode() + rb")\s*->"
)

#: A line comment, blanked before the lambda scan reads the source.
_LINE_COMMENT = re.compile(rb"#[^\n]*")

#: Each binder position, as the CST node kind holding it and the field
#: naming the bound identifier.
_BINDER_FIELDS: dict[str, tuple[str, str]] = {
    "sample_step": ("vars", "sample site"),
    "observe_step": ("vars", "observed site"),
    "marginalize_step": ("var", "marginalized variable"),
    "let_step": ("name", "let binding"),
    "call_step": ("vars", "call binding"),
    "score_step": ("name", "score"),
    "report_step": ("name", "report"),
    "let_factor_binder": ("var", "factor binder"),
    "let_lambda": ("param", "lambda parameter"),
    "program_decl": ("params", "program parameter"),
    "typed_program_param": ("name", "program parameter"),
}

#: Each binder position whose name is read where ``not``, ``factor``,
#: ``case`` and ``for`` may still be names, so that only a word that is
#: itself a value could never be read there.
_VALUE_BINDER_FIELDS: dict[str, tuple[str, str]] = {
    "qiec_value_parameter": ("name", "parameter"),
    "qiec_local_binding": ("name", "local binding"),
    "let_axis_binder": ("name", "tabulation index"),
    "let_case_branch": ("binder", "case function variable"),
    "qiec_as_pattern": ("name", "pattern variable"),
    "test_binder": ("name", "test variable"),
    "test_let": ("name", "test binding"),
}

_LITERAL_WORDS = frozenset({"unit", "true", "false"})
"""The reserved words that are values on their own."""

_PROGRAM_LINE = re.compile(rb"^[ \t]*program\b", re.MULTILINE)
_RETURN_WORD = re.compile(rb"\breturn\b")


def parse(source: str | bytes, file_path: str = "<source>") -> Module:
    """Parse `.qvr` source into a `Module`.

    Parameters
    ----------
    source : str | bytes
        The source text, or its UTF-8 bytes.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    Module
        The module's statements in source order.

    Raises
    ------
    ParseError
        If the source has a syntax error or a node the AST cannot
        represent.
    """
    tree = parse_tree(source, file_path)
    names = file_names(tree, file_path)
    tree.set_view(local_name_view(names))
    module = walk_tree(tree, names, file_path)
    record_source(module, SourceText(text=tree.source.decode("utf-8"), label=file_path))
    return module


def parse_tree(source: str | bytes, file_path: str = "<source>") -> _Tree:
    """Parse `.qvr` source into its validated concrete syntax tree.

    Parameters
    ----------
    source : str | bytes
        The source text, or its UTF-8 bytes.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    _Tree
        The tree, free of syntax damage and of reserved binder names.

    Raises
    ------
    ParseError
        If the source has a syntax error.
    """
    if isinstance(source, str):
        source_bytes = source.encode("utf-8")
    else:
        source_bytes = source

    try:
        schema = _registry().parse_with_protocol("qvr", source_bytes, file_path)
    except panproto.PanprotoError as exc:
        raise ParseError(f"{file_path}: panproto failed to parse: {exc}") from exc
    tree = _Tree(schema, source_bytes)

    # A reserved binder name breaks every later reference to it, so it is
    # reported where it is bound, ahead of the syntax damage it causes.
    _reject_reserved_binders(tree, file_path)
    _reject_malformed(tree, file_path)

    if not any(tree.kind(vid) == "source_file" for vid in tree.vertices):
        raise ParseError(
            f"{file_path}: source failed to parse (the tree has no source_file "
            "root); check that every program body ends with a return step"
        )
    return tree


def file_names(
    tree: _Tree,
    file_path: str = "<source>",
    *,
    constructors: frozenset[str] | Mapping[str, frozenset[str]] | None = None,
) -> FileNames:
    """Collect the name occurrences of a parsed file.

    Parameters
    ----------
    tree : _Tree
        The parsed tree.
    file_path : str
        The path recorded on diagnostics.
    constructors : frozenset[str] | Mapping[str, frozenset[str]] | None
        The constructor names in unqualified scope, either for the whole
        file or by region node (using the empty string for the file).
        Defaults to the constructor names the file declares.

    Returns
    -------
    FileNames
        The occurrences, declarations, imports, opens, and exports.

    Raises
    ------
    ParseError
        If a declaration or binder is qualified, an import alias is
        qualified, or an import or open follows a declaration.
    """
    try:
        names = analyze_names(tree, constructors=constructors)
    except ParseError as error:
        raise ParseError(f"{file_path}: {error}") from error
    statements = top_level_statements(tree)
    for index, vid in enumerate(statements):
        if index < names.first_declaration:
            continue
        kind = tree.kind(vid)
        if kind == "exported_decl":
            inner = tree.field(vid, "declaration")
            kind = tree.kind(inner) if inner is not None else kind
        if kind in ("import_decl", "open_decl"):
            line, col = tree.line_col(vid)
            word = "import" if kind == "import_decl" else "open"
            raise ParseError(
                f"{file_path}: `{word}` at line {line}, col {col} follows a "
                "declaration; a module's imports and opens come before its "
                "declarations"
            )
    return names


def walk_tree(tree: _Tree, names: FileNames, file_path: str = "<source>") -> Module:
    """Walk a parsed tree into a `Module`, reading names through its view.

    Parameters
    ----------
    tree : _Tree
        The parsed tree, with the name view to read it through.
    names : FileNames
        The file's name occurrences, from `file_names`.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    Module
        The module's statements in source order. ``export`` before a
        declaration contributes the declaration and an `ExportDecl` for
        each name it declares.

    Raises
    ------
    ParseError
        If a node does not walk, or ``export`` precedes something that
        declares no name.
    """
    return walk_statements(
        tree, names, tuple(enumerate(top_level_statements(tree))), file_path
    )


def walk_statements(
    tree: _Tree,
    names: FileNames,
    statements: tuple[tuple[int, str], ...],
    file_path: str = "<source>",
) -> Module:
    """Walk some statements of a module or region, reading names through the view.

    Parameters
    ----------
    tree : _Tree
        The parsed tree, with the name view to read it through.
    names : FileNames
        The names of the module or region the statements belong to.
    statements : tuple[tuple[int, str], ...]
        Each statement vertex with its index in the module or region.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    Module
        The statements in order, and the tests and experiments among them.

    Raises
    ------
    ParseError
        If a node does not walk, or ``export`` precedes something that
        declares no name.
    """
    statements_out: list[Statement] = []
    tests: list[TestDecl] = []
    experiments: list[ExperimentDecl] = []
    for index, child in statements:
        ckind = tree.kind(child)
        if ckind in TEST_KINDS:
            tests.append(walk_test_decl(tree, child))
            continue
        if ckind == EXPERIMENT_KIND:
            experiments.append(walk_experiment_decl(tree, child))
            continue
        # An exported declaration's doc comment rides the `export` wrapper;
        # the examples it carries document the declaration inside.
        documented = (
            tree.field(child, "declaration") if ckind == "exported_decl" else child
        )
        name = tree.field(documented, "name") if documented is not None else None
        if documented is not None and name is not None:
            tests.extend(
                doc_examples(
                    tree,
                    documented,
                    tree.text(name),
                    lambda example, line: _parse_doc_example(example, line, file_path),
                )
            )
        statements_out.extend(_walk_top_level(tree, child, names, index, file_path))
    return Module(
        statements=tuple(statements_out),
        tests=tuple(tests),
        experiments=tuple(experiments),
    )


def _walk_top_level(
    tree: _Tree, vid: str, names: FileNames, index: int, file_path: str
) -> list[Statement]:
    """Walk one top-level statement, module statements included."""
    kind = tree.kind(vid)
    if kind == "import_decl":
        return [walk_import(tree, vid, reexport=False)]
    if kind == "open_decl":
        return [walk_open(tree, vid)]
    if kind in LINKING_WALKERS:
        return [LINKING_WALKERS[kind](tree, vid)]
    if kind == "exported_decl":
        inner = tree.field(vid, "declaration")
        if inner is None:
            raise ParseError(f"{file_path}: exported_decl without a declaration")
        if tree.kind(inner) == "import_decl":
            return [walk_import(tree, inner, reexport=True)]
        declared = [item for item in names.declarations if item.statement == index]
        line, col = tree.line_col(vid)
        if not declared:
            raise ParseError(
                f"{file_path}: `export` at line {line}, col {col} precedes "
                f"{tree.kind(inner)!r}, which declares no name; `export` "
                "applies to declarations and imports"
            )
        walked = _walk_top_level(tree, inner, names, index, file_path)
        exports: list[Statement] = [
            ExportDecl(
                expr=ExprIdent(name=item.name, line=line, col=col),
                line=line,
                col=col,
            )
            for item in declared
        ]
        return [*walked, *exports]

    def walk_body(region: str) -> Module:
        body = names.region_info(region).statements
        return walk_statements(
            tree, names.region(region), tuple(enumerate(body)), file_path
        )

    result = _walk_statement(tree, vid, walk_body)
    return list(result) if isinstance(result, list) else [result]


def _imported_names(items: tuple[ImportedName, ...]) -> tuple[str, ...]:
    return tuple(item.name for item in items)


def _parse_doc_example(source: bytes, line: int, file_path: str) -> TestDecl:
    """Parse the ``example`` declaration a doc-comment example spells.

    Parameters
    ----------
    source : bytes
        The example as an ``example`` declaration.
    line : int
        The source line of the doc comment's ``example`` line.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    TestDecl
        The example.

    Raises
    ------
    ParseError
        If the example does not parse, located at its doc comment.
    """
    origin = f"{file_path}:{line} (doc-comment example)"
    parsed = parse(source, origin)
    if len(parsed.tests) != 1 or parsed.statements:
        raise ParseError(f"{origin}: an example's body is a sequence of steps")
    return parsed.tests[0]


def parse_file(path: str | Path) -> Module:
    """Parse a `.qvr` file at `path`.

    Parameters
    ----------
    path : str | Path
        The file to read.

    Returns
    -------
    Module
        The file's statements in source order.

    Raises
    ------
    OSError
        If the file cannot be read.
    ParseError
        If the file does not parse.
    """
    p = Path(path)
    return parse(p.read_bytes(), str(p))


# ---------------------------------------------------------------------------
# whole-tree syntax validation
# ---------------------------------------------------------------------------


def _reject_malformed(tree: _Tree, file_path: str) -> None:
    """Raise `ParseError` if the tree contains any syntax damage.

    tree-sitter recovers from syntax errors by inserting ``ERROR``
    nodes (for unparseable spans) and zero-width MISSING tokens (for
    required named tokens). panproto surfaces the former as vertices
    of kind ``ERROR`` and the latter as zero-width vertices, wherever
    they sit in the tree. Both mean the source does not conform to the
    grammar, so the walk is refused outright rather than letting a
    corrupt fragment produce a silently wrong AST.

    A missing anonymous token (a dropped ``}`` or ``)``) does not
    surface at panproto's schema level: anonymous tokens never emit
    vertices, so a zero-width one leaves no trace. Those recoveries
    pass this check and parse as if the closer were present.

    When several damaged vertices exist, the report goes to the earliest
    innermost one: among the damaged vertices that enclose no other
    damage, the one that starts first, preferring the smaller span and
    then a leaf at one position. Recovery from the first error tends to
    leave damage further on, such as a missing name at a later
    declaration, so the earliest innermost damage is where the source
    stopped conforming.
    """
    findings: list[tuple[int, int, int, str, bool]] = []
    for vid in tree.vertices:
        kind = tree.kind(vid)
        consts = tree.consts(vid)
        sb_raw = consts.get("start-byte")
        eb_raw = consts.get("end-byte")
        if sb_raw is None or eb_raw is None:
            continue
        sb, eb = int(sb_raw), int(eb_raw)
        if kind == "ERROR":
            findings.append((eb - sb, sb, _leaf_rank(tree, vid), vid, False))
        elif sb == eb and kind != "source_file":
            findings.append((0, sb, _leaf_rank(tree, vid), vid, True))
    if not findings:
        return
    innermost = [
        finding
        for finding in findings
        if not any(
            other[3] != finding[3]
            and finding[1] <= other[1]
            and other[1] + other[0] <= finding[1] + finding[0]
            and (other[0], other[1]) != (finding[0], finding[1])
            for other in findings
        )
    ]
    innermost.sort(key=lambda f: (f[1], f[0], f[2]))
    _, _, _, vid, is_missing = innermost[0]
    raise ParseError(_syntax_error_message(tree, vid, is_missing, file_path))


def _reject_reserved_binders(tree: _Tree, file_path: str) -> None:
    """Raise `ParseError` at a binder spelled as a reserved let word.

    The grammar admits any identifier in a binder position, while a let
    expression reads ``unit``, ``true``, ``false``, ``not``, and
    ``factor`` as a literal or a keyword. A binder with one of those
    names would be bound but never readable, and the mismatch would
    surface later as a type error about the literal far from its cause,
    so the binder itself is refused, at its own line and column. Every
    route through the compiler, checked lowering, and transpilation
    parses first, so all of them refuse it alike.

    Parameters
    ----------
    tree : _Tree
        The parsed tree.
    file_path : str
        The path recorded on the diagnostic.

    Raises
    ------
    ParseError
        At the first such binder in source order.
    """
    found: list[tuple[int, str, str]] = []
    for vid in tree.vertices:
        kind = tree.kind(vid)
        words = _LITERAL_WORDS if kind in _VALUE_BINDER_FIELDS else RESERVED_LET_WORDS
        binder = _VALUE_BINDER_FIELDS.get(kind, _BINDER_FIELDS.get(kind))
        if binder is None:
            continue
        field_name, role = binder
        for target in tree.fields(vid, field_name):
            names = (
                tree.positional(target)
                if tree.kind(target) == "var_tuple"
                else [target]
            )
            for name_vid in names:
                if tree.kind(name_vid) != "identifier":
                    continue
                word = tree.text(name_vid)
                if word in words:
                    start = int(tree.consts(name_vid).get("start-byte", "0"))
                    found.append((start, word, role))
    # A lambda parameter spelled as a reserved word does not parse as a
    # lambda, so it is found in the source text rather than in the tree.
    code = _LINE_COMMENT.sub(lambda match: b" " * len(match.group()), tree.source)
    for match in _RESERVED_LAMBDA.finditer(code):
        found.append((match.start(1), match.group(1).decode(), "lambda parameter"))
    if not found:
        return
    start, word, role = min(found)
    line, col = tree.line_col_at(start)
    raise ParseError(
        f"{file_path}: reserved word at line {line}, col {col}: {word!r} names "
        f"{RESERVED_LET_WORDS[word]} in expressions, so it cannot name a {role}; "
        "choose another name"
    )


def _leaf_rank(tree: _Tree, vid: str) -> int:
    """0 for a leaf vertex, 1 otherwise (leaves report more precisely)."""
    return 0 if not tree.children.get(vid) else 1


def _syntax_error_message(
    tree: _Tree, vid: str, is_missing: bool, file_path: str
) -> str:
    consts = tree.consts(vid)
    start = int(consts["start-byte"])
    end = int(consts["end-byte"])
    src = tree.source
    # Skip the span's leading whitespace so the reported position and
    # snippet land on the first offending token, not on the newline or
    # indentation that tree-sitter folded into the ERROR span.
    pos = start
    while pos < end and src[pos] in b" \t\r\n":
        pos += 1
    line, col = tree.line_col_at(pos)
    if is_missing:
        detail = f"missing {tree.kind(vid)} in {_source_line(src, pos)!r}"
    else:
        span_lines = src[pos:end].decode("utf-8", errors="replace").splitlines()
        snippet = span_lines[0].strip() if span_lines else ""
        if len(snippet) > _SNIPPET_MAX:
            snippet = snippet[: _SNIPPET_MAX - 3] + "..."
        detail = repr(snippet)
    message = f"{file_path}: syntax error at line {line}, col {col}: {detail}"
    if src[pos:end].strip() == b"where" and any(
        tree.kind(node) == "handler_decl"
        and int(tree.consts(node)["start-byte"])
        <= pos
        < int(tree.consts(node)["end-byte"])
        for node in tree.vertices
    ):
        message += ". Handler clauses take no local definitions. Move the helper outside the handler."
    if _PROGRAM_LINE.search(src) and not _RETURN_WORD.search(src):
        message += "; every program body must end with a return step"
    return message


def _source_line(source: bytes, pos: int) -> str:
    """The full source line containing byte offset `pos`, stripped."""
    start = source.rfind(b"\n", 0, pos) + 1
    end = source.find(b"\n", pos)
    if end < 0:
        end = len(source)
    return source[start:end].decode("utf-8", errors="replace").strip()


__all__ = [
    "RESERVED_LET_WORDS",
    "file_names",
    "parse",
    "parse_file",
    "parse_tree",
    "walk_statements",
    "walk_tree",
]
