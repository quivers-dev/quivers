"""Pygments lexer for the QVR domain-specific language.

The lexer drives on the in-tree tree-sitter parser (compiled via
`quivers._grammar_build`) so it always reflects
the authoritative grammar; there is no regex approximation. When the
shared library cannot be loaded, lexer construction raises with a
typed diagnostic so the failure is visible at the rendering site
rather than silently producing a degraded highlight.

Registers the ``qvr`` language alias so that code blocks tagged
``qvr`` in MkDocs, Sphinx, or any Pygments-based renderer get
proper syntax highlighting.

Registration via the ``[project.entry-points]`` table in
``pyproject.toml``::

    [project.entry-points."pygments.lexers"]
    qvr = "quivers.dsl.pygments_lexer:QvrLexer"
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator

import tree_sitter
from pygments.lexer import Lexer
from pygments.token import (
    Comment,
    Keyword,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
    Text,
    _TokenType,
)

from quivers._grammar_build import _parser_artifacts
from quivers.dsl._grammar_introspection import (
    BUILTIN_FUNCTIONS as _GRAMMAR_BUILTIN_FUNCTIONS,
    BUILTIN_TYPES as _GRAMMAR_BUILTIN_TYPES,
    KEYWORDS as _GRAMMAR_KEYWORDS,
    OPERATORS as _GRAMMAR_OPERATORS,
)
from quivers.dsl.ast_nodes.program_steps import MODEL_BIND_OPERATIONS
from quivers.dsl.family_schemas import DISTRIBUTION_FAMILIES
from quivers.dsl.pure_builtins import PURE_BUILTINS


# ---------------------------------------------------------------------------
# tree-sitter node-kind => Pygments token mapping
# ---------------------------------------------------------------------------
#
# The keyword / operator / builtin sets below are derived from the
# authoritative grammar JSON (see ``_grammar_introspection``) so a grammar
# edit propagates here automatically. Static index operations and effect
# names ride as identifiers rather than grammar literals. Effects occur inside
# ``[effects=[...]]`` option blocks rather than as grammar literals, so
# the grammar walker has no way to surface them.

_EFFECT_TOKENS = frozenset({"Pure", "Sample", "Score", "Marginal"})

# Algebra and semiring identifiers carried by option-block values and by
# ``semiring`` declarations (``algebra LogProb on LogWeight``). They are
# identifiers, so they don't surface as grammar literals; the registry
# below mirrors the runtime registry.
_ALGEBRA_NAMES = frozenset(
    {
        "product_fuzzy",
        "boolean",
        "lukasiewicz",
        "godel",
        "tropical",
        "LogProb",
        "Boolean",
        "Viterbi",
        "Counting",
        "ProductFuzzy",
    }
)

# Composition levels ride in ``[level=...]`` option values (e.g.
# ``composition prod [level=algebra]``), so they are likewise
# invisible to the grammar walker; the compiler validates membership.
_COMPOSITION_LEVEL_NAMES = frozenset({"algebra", "semigroupoid", "magmoid", "rule"})

_KEYWORD_TOKENS = _GRAMMAR_KEYWORDS
_STATIC_INDEX_FUNCTION_TOKENS = frozenset({"nat_add", "nat_mul"})
_BUILTIN_FUNCTION_TOKENS = frozenset(
    (
        *_GRAMMAR_BUILTIN_FUNCTIONS,
        *PURE_BUILTINS,
        *_STATIC_INDEX_FUNCTION_TOKENS,
        "traverse",
    )
)
_BUILTIN_TYPE_TOKENS = frozenset((*_GRAMMAR_BUILTIN_TYPES, *DISTRIBUTION_FAMILIES))
_OPERATOR_TOKENS = _GRAMMAR_OPERATORS


# The package reader exports these ordered rules at documentation build time.
# A missing constraint matches every spelling, parent or field. Keep identifiers
# separate because their spelling can have a different role in each production.
type _Names = frozenset[str] | tuple[str, ...]
type _Rule = tuple[_TokenType, _Names, _Names, _Names]


def _rule(
    token: _TokenType, names: _Names = (), *, parents: _Names = (), fields: _Names = ()
) -> _Rule:
    """A Pygments class and the conditions on the leaf that select it."""
    return token, names, parents, fields


_IDENTIFIER_RULES = (
    _rule(Name.Function, parents=("experiment_program",), fields=("entry",)),
    _rule(
        Keyword, MODEL_BIND_OPERATIONS, parents=("sample_step",), fields=("operation",)
    ),
    _rule(Name.Function, parents=("qiec_effect_request",), fields=("target",)),
    _rule(
        Name.Namespace,
        parents=("import_decl", "open_decl"),
        fields=("path", "alias", "module"),
    ),
    _rule(
        Name.Function, parents=("qiec_handler_operation_clause",), fields=("operation",)
    ),
    _rule(
        Name.Builtin,
        ("traverse",),
        parents=("qiec_call_computation",),
        fields=("callee",),
    ),
    _rule(Name.Function, parents=("qiec_call_computation",), fields=("callee",)),
    _rule(Name.Function, parents=("qiec_index_map_clause",), fields=("constructor",)),
    _rule(Name.Function, parents=("interpretation_decl",), fields=("name",)),
    _rule(
        Name.Function,
        parents=("interpretation_clause",),
        fields=("constructor", "operation"),
    ),
    _rule(Name.Variable, parents=("let_step", "qiec_local_binding"), fields=("name",)),
    _rule(Name.Builtin, PURE_BUILTINS, parents=("let_call",), fields=("func",)),
    _rule(Name.Function, parents=("let_call",), fields=("func",)),
    _rule(
        Name.Builtin, _STATIC_INDEX_FUNCTION_TOKENS, parents=("qiec_index_application",)
    ),
    _rule(Name.Builtin, _BUILTIN_FUNCTION_TOKENS - _STATIC_INDEX_FUNCTION_TOKENS),
    _rule(Name.Class, _BUILTIN_TYPE_TOKENS),
    _rule(Keyword, _EFFECT_TOKENS),
    _rule(String.Symbol, _ALGEBRA_NAMES),
    _rule(Keyword, _COMPOSITION_LEVEL_NAMES, parents=("option_entry",)),
    _rule(
        Name.Class,
        parents=(
            "object_atom",
            "object_effect_apply",
            "discrete_constructor",
            "continuous_constructor",
            "sort_decl",
            "constructor_decl",
            "binder_decl",
            "binder_var_decl",
            "binder_arg_decl",
            "vertex_kind_decl",
            "edge_kind_decl",
            "morphism_init_family",
            "index_decl",
            "indexed_family_decl",
            "qiec_type_name",
            "qiec_type_application",
            "qiec_type_binder",
            "qiec_effect_ref",
            "qiec_user_index_sort",
            "effect_decl",
        ),
    ),
    _rule(
        Name.Function,
        parents=(
            "index_map_decl",
            "qiec_index_constructor",
            "qiec_index_application",
            "qiec_constructor_decl",
            "deduction_item_constructor",
            "qiec_constructor_value",
            "qiec_constructor_pattern",
            "pattern_synonym_decl",
            "qiec_operation_decl",
            "qiec_handler_application",
            "effect_law_decl",
            "handler_decl",
            "computation_decl",
        ),
    ),
    _rule(Name.Decorator, parents=("pragma_entry", "pragma_outer", "pragma_inner")),
    _rule(Name.Constant, parents=("enum_set_literal",)),
    _rule(Name.Variable),
)

_LEAF_RULES = (
    _rule(Comment.Doc, ("doc_comment",)),
    _rule(Comment.Single, ("line_comment",)),
    _rule(Comment.Multiline, ("block_comment",)),
    _rule(Name.Decorator, ("pragma_outer", "pragma_inner")),
    _rule(Name.Decorator, ("#[",), parents=("lexicon_pragma",)),
    _rule(Number.Integer, ("integer",)),
    _rule(Number.Float, ("float",)),
    _rule(Number, ("signed_number",)),
    _rule(Name.Constant, ("symbol_name",)),
    _rule(String, ("string",)),
    _rule(Operator, _OPERATOR_TOKENS),
    _rule(
        Name.Class,
        (
            "qiec_type_kind",
            "qiec_effect_kind",
            "qiec_nat_sort",
            "qiec_shape_sort",
            "qiec_context_sort",
            "qiec_user_index_sort",
        ),
    ),
    _rule(Number, ("qiec_resumption_grade",)),
    _rule(Number, parents=("qiec_resumption_grade",)),
    # The opening bracket and the first option key form one lexical token.
    _rule(
        Keyword,
        (
            "qiec_handler_coverage_key",
            "qiec_handler_forwards_key",
            "qiec_handler_introduces_key",
            "qiec_handler_implementation_key",
        ),
    ),
    _rule(Name.Class, parents=("deduction_item_slot",)),
    _rule(Name.Class, ("Item",), parents=("deduction_item_constructor",)),
    _rule(Keyword.Constant, ("qiec_bool_literal", "qiec_unit_literal")),
    _rule(Keyword, ("test_exact",)),
    _rule(Punctuation, ("(", ")", "[", "]", "{", "}", ",", ":", ".")),
    _rule(Keyword, _KEYWORD_TOKENS),
    _rule(Name.Class, _BUILTIN_TYPE_TOKENS),
    _rule(Name.Builtin, _BUILTIN_FUNCTION_TOKENS),
    _rule(Text),
)


def _node_kind_to_pygments_token(
    kind: str,
    text: str,
    parent_kind: str | None,
    field_name: str | None = None,
) -> _TokenType:
    """Map a tree-sitter node kind to a Pygments token type."""
    identifier = kind == "identifier"
    name = text if identifier else kind
    for token, names, parents, fields in (
        _IDENTIFIER_RULES if identifier else _LEAF_RULES
    ):
        if names and name not in names:
            continue
        if parents and parent_kind not in parents:
            continue
        if fields and field_name not in fields:
            continue
        return token
    raise AssertionError("Missing default token class")


def _contextual_token_parts(
    node: tree_sitter.Node, text: str, parent_kind: str | None, field_name: str | None
) -> tuple[tuple[_TokenType, str], ...]:
    """Style identifiers whose role depends on their enclosing syntax.

    Parameters
    ----------
    node
        The leaf to classify.
    text
        Its spelling in the source.
    parent_kind, field_name
        Its enclosing production and the field it fills.

    Returns
    -------
    tuple
        Styled parts, or an empty tuple to use the ordinary leaf classifier.
    """
    if node.type != "identifier":
        return ()
    if (parent_kind, field_name) == ("qiec_effect_request", "target"):
        instance, dot, operation = text.rpartition(".")
        if dot:
            return (
                (Name.Variable, instance),
                (Punctuation, dot),
                (Name.Function, operation),
            )
    if (parent_kind, field_name) == ("let_postfix", "member"):
        parts: list[tuple[_TokenType, str]] = []
        qualifiers, dot, member = text.rpartition(".")
        if dot:
            for qualifier in qualifiers.split("."):
                parts.extend(((Name.Attribute, qualifier), (Punctuation, dot)))
        next_node = node.next_sibling
        while next_node is not None and next_node.is_extra:
            next_node = next_node.next_sibling
        kind = (
            Name.Function
            if next_node is not None and next_node.type == "("
            else Name.Attribute
        )
        parts.append((kind, member))
        return tuple(parts)
    if parent_kind in {"qiec_index_name", "qiec_type_name"} and _mapped_carrier_index(
        node
    ):
        return ((Name.Variable.Parameter, text),)
    if parent_kind not in {"option_entry", "pragma_entry"}:
        return ()
    entry = node.parent
    assert entry is not None
    group = entry.parent
    key = entry.child_by_field_name("key")
    if group is None or key is None:
        return ()
    owner = group.parent
    if key.text == b"entry" and group.type == "lexicon_pragma":
        return ((Name.Decorator if field_name == "key" else Name.Function, text),)
    if (
        group.type == "option_block"
        and owner is not None
        and owner.type == "interpretation_decl"
    ):
        if key.text == b"reindex":
            return ((Name.Decorator if field_name == "key" else Name.Function, text),)
        if key.text == b"mapped":
            return (
                (
                    Name.Decorator if field_name == "key" else Name.Variable.Parameter,
                    text,
                ),
            )
    return ()


def _mapped_carrier_index(node: tree_sitter.Node) -> bool:
    """Recognize uses of the named mapped index in an interpretation carrier.

    Parameters
    ----------
    node
        An identifier in an index or type expression.

    Returns
    -------
    bool
        Whether the identifier spells the binder declared by the enclosing
        interpretation's ``mapped`` option and occurs inside its carrier.
    """
    owner = node.parent
    while owner is not None and owner.type != "interpretation_decl":
        owner = owner.parent
    if owner is None:
        return False
    carrier = owner.child_by_field_name("carrier")
    options = owner.child_by_field_name("options")
    if (
        carrier is None
        or options is None
        or not carrier.start_byte <= node.start_byte < carrier.end_byte
    ):
        return False
    for entry in options.named_children:
        key = entry.child_by_field_name("key")
        value = entry.child_by_field_name("value")
        if key is not None and key.text == b"mapped" and value is not None:
            return value.text == node.text
    return False


# ---------------------------------------------------------------------------
# tree-sitter parser singleton
# ---------------------------------------------------------------------------


_TS_PARSER: tuple[tree_sitter.Parser, tree_sitter.Language, ctypes.CDLL] | None = None


def _load_parser() -> tuple[tree_sitter.Parser, tree_sitter.Language, ctypes.CDLL]:
    """Load the in-tree tree-sitter parser. Raises on failure.

    The returned tuple keeps the ``CDLL`` handle alive alongside the
    parser so the language pointer stays valid for the parser's
    lifetime.
    """
    global _TS_PARSER
    if _TS_PARSER is not None:
        return _TS_PARSER

    _grammar_dir, lib_path = _parser_artifacts()
    lib = ctypes.CDLL(str(lib_path))
    lib.tree_sitter_qvr.restype = ctypes.c_void_p
    language_ptr = lib.tree_sitter_qvr()
    # tree-sitter 0.24+ prefers a PyCapsule over a raw integer.
    # Wrap the void* in a capsule so the language handle uses the
    # modern API and we don't emit a DeprecationWarning.
    PyCapsule_New = ctypes.pythonapi.PyCapsule_New
    PyCapsule_New.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
    PyCapsule_New.restype = ctypes.py_object
    capsule = PyCapsule_New(language_ptr, b"tree_sitter.Language", None)
    language = tree_sitter.Language(capsule)
    parser = tree_sitter.Parser(language)
    _TS_PARSER = (parser, language, lib)
    return _TS_PARSER


# ---------------------------------------------------------------------------
# public Pygments lexer
# ---------------------------------------------------------------------------


class QvrLexer(Lexer):
    """Pygments lexer for ``.qvr`` (quivers DSL) files.

    The lexer is a thin walker over the in-tree tree-sitter parse;
    the grammar is the single source of truth. There is no regex
    approximation: when the shared library can't be loaded, the
    lexer raises a typed exception so the failure is visible at
    the rendering site rather than silently emitting a degraded
    highlight.
    """

    name = "QVR"
    aliases = ["qvr"]
    filenames = ["*.qvr"]
    mimetypes = ["text/x-qvr"]

    def get_tokens_unprocessed(
        self, text: str
    ) -> Iterator[tuple[int, _TokenType, str]]:
        """Yield ``(index, token_type, text)`` tuples for ``text``.

        Parameters
        ----------
        text : str
            The ``.qvr`` source to tokenize.

        Yields
        ------
        tuple[int, _TokenType, str]
            The character offset, Pygments token type, and text of each
            leaf of the parse and of the whitespace between leaves.

        Raises
        ------
        OSError
            If the in-tree tree-sitter parser library cannot be loaded.
        """
        parser, _, _ = _load_parser()
        src_bytes = text.encode("utf-8")
        tree = parser.parse(src_bytes)

        # Walk leaf-first in source order, emitting tokens for
        # each leaf and reproducing inter-leaf whitespace as Text.
        leaves: list[tuple[tree_sitter.Node, str | None, str | None]] = []

        def walk(
            node: tree_sitter.Node,
            parent_kind: str | None,
            field_name: str | None,
        ) -> None:
            if not node.children:
                leaves.append((node, parent_kind, field_name))
                return
            for index, child in enumerate(node.children):
                walk(child, node.type, node.field_name_for_child(index))

        walk(tree.root_node, None, None)

        cursor = 0
        for node, parent_kind, field_name in leaves:
            start = node.start_byte
            end = node.end_byte
            if start > cursor:
                gap = src_bytes[cursor:start].decode("utf-8")
                if gap:
                    yield (_byte_to_char_offset(src_bytes, cursor), Text, gap)
            node_text = src_bytes[start:end].decode("utf-8")
            parts = _contextual_token_parts(node, node_text, parent_kind, field_name)
            offset = _byte_to_char_offset(src_bytes, start)
            if parts:
                for token, part in parts:
                    yield (offset, token, part)
                    offset += len(part)
            else:
                token = _node_kind_to_pygments_token(
                    node.type, node_text, parent_kind, field_name
                )
                yield (offset, token, node_text)
            cursor = end
        if cursor < len(src_bytes):
            tail = src_bytes[cursor:].decode("utf-8")
            if tail:
                yield (_byte_to_char_offset(src_bytes, cursor), Text, tail)


def _byte_to_char_offset(source: bytes, byte_offset: int) -> int:
    """Translate a tree-sitter UTF-8 byte offset to a Python string offset."""
    return len(source[:byte_offset].decode("utf-8"))


__all__ = ["QvrLexer"]
