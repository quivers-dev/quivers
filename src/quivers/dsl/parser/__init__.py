"""Parser for the quivers DSL.

The lexer/parser pipeline is delegated to panproto after overriding its `qvr`
protocol with Quivers' packaged current grammar. The public `parse` entry
point consumes `.qvr` source bytes and returns a `Module` of didactic models.

This package's submodules group the walker logic by topic:

* `._registry` for the panproto registry singleton, ``ParseError``,
  and the ``_Tree`` view that every walker reads from.
* `._helpers` for the low-level helpers ``_required_text``,
  ``_required_field``, ``_field_text``, and ``_walk_draw_arg``.
* `.options` for the ``[k=v, ...]`` option-block walkers.
* `.expressions` for type / space / morphism-expression / let-arith walkers.
* `.program_steps` for program-block step walkers.
* `.statements` for the top-level ``_walk_statement`` dispatcher and
  every per-declaration walker (object, morphism, deduction,
  contraction, signature, encoder, decoder, loss, ...).
* `.core` for the public `parse` / `parse_file` entry points, the
  whole-tree syntax validation that rejects ERROR and missing nodes, and
  the refusal of binders spelled as the reserved let words
  ``RESERVED_LET_WORDS``.

Every public name is re-exported here so ``from quivers.dsl.parser
import X`` keeps working unchanged.
"""

from quivers.dsl.parser.core import (
    RESERVED_LET_WORDS,
    file_names,
    parse,
    parse_file,
    parse_tree,
    walk_tree,
)
from quivers.dsl.parser._registry import NameUse, NameView, ParseError, ParseTree
from quivers.dsl.parser.names import (
    local_name_view,
    split_member_path,
    split_request_target,
)
from quivers.dsl.parser.scopes import (
    BINDER_POSITIONS,
    CLOSED_KINDS,
    DECLARATION_POSITIONS,
    Declared,
    ExportedName,
    FileNames,
    ImportedName,
    LABEL_POSITIONS,
    MODULE_POSITIONS,
    ModuleImport,
    ModuleOpen,
    OTHER_REFERENCE_POSITIONS,
    Occurrence,
    Position,
    REFERENCE_POSITIONS,
    Role,
    SEQUENTIAL_SCOPES,
    TREE_SCOPES,
    VALUE_DECLARATION_KINDS,
    WHOLE_SCOPES,
    WRAPPER_KINDS,
    analyze_names,
    declared_constructors,
    top_level_statements,
)

__all__ = [
    "BINDER_POSITIONS",
    "CLOSED_KINDS",
    "DECLARATION_POSITIONS",
    "Declared",
    "ExportedName",
    "FileNames",
    "ImportedName",
    "LABEL_POSITIONS",
    "MODULE_POSITIONS",
    "ModuleImport",
    "ModuleOpen",
    "NameUse",
    "NameView",
    "OTHER_REFERENCE_POSITIONS",
    "Occurrence",
    "ParseError",
    "ParseTree",
    "Position",
    "REFERENCE_POSITIONS",
    "RESERVED_LET_WORDS",
    "Role",
    "SEQUENTIAL_SCOPES",
    "TREE_SCOPES",
    "VALUE_DECLARATION_KINDS",
    "WHOLE_SCOPES",
    "WRAPPER_KINDS",
    "analyze_names",
    "declared_constructors",
    "file_names",
    "local_name_view",
    "parse",
    "parse_file",
    "parse_tree",
    "split_member_path",
    "split_request_target",
    "top_level_statements",
    "walk_tree",
]
