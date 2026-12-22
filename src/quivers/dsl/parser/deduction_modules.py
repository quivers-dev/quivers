"""Walk deduction bodies, deduction signatures, and lexicon modules.

A deduction and a deduction signature share one body language (atoms,
binders, rules and rule schemata, ``rules`` instantiations, ``extends``
lines, lexicon blocks and lexicon references), so one walker reads it
into a `DeductionBody`; each declaration then keeps the parts it admits.
Rule patterns are walked by `walk_rule_pattern`, which is the only place
a slash spine (``Y |e Z ... n``) is read: a spine anywhere else is not a
pattern of a rule schema and `quivers.dsl.parser.expressions` refuses it.
"""

from __future__ import annotations

from collections.abc import Callable
import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionExtension,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    LexiconDecl,
    LexiconEntry,
    LexiconReference,
    ObjectEffectApply,
    ObjectExpr,
    ObjectSequence,
    ObjectSpine,
    OptionEntry,
    QiecBinder,
    RuleInstantiation,
    SchemaCondition,
    SchemaConstraint,
    SchemaMembership,
    SequentRule,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    DataSlot,
    IntSlot,
    ItemSlot,
    SubItemSlot,
    WeightMode,
)
from quivers.dsl.parser._helpers import _required_text, opened_names
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith, _walk_type
from quivers.dsl.parser.options import _walk_option_block
from quivers.dsl.parser.qiec import _walk_telescope_field, walk_deriving_field
from quivers.dsl.parser.qiec import _walk_type as _walk_qiec_type

type EntryWalker = Callable[[_Tree, str], LexiconEntry]
"""Walks one ``lexicon_entry`` vertex."""

type PragmaWalker = Callable[[_Tree, str | None], tuple[OptionEntry, ...]]
"""Walks a ``lexicon_pragma`` vertex (or its absence) into options."""


class DeductionBody(dx.Model):
    """The parts of one deduction or deduction-signature body.

    Parameters
    ----------
    atoms
        The declared atoms.
    binders
        The declared binder constructors.
    rules
        The rules and rule schemata.
    lexicon
        The entries of inline lexicon blocks.
    lexicon_from_file
        The path of a ``lexicon from`` line, if any.
    lexicon_from_file_options
        That line's options.
    extends
        The ``extends`` entries.
    lexicons
        The lexicon modules named on ``lexicon`` lines.
    instantiations
        The ``rules`` entries.
    lexicon_line, lexicon_col
        Where the first inline lexicon block or ``lexicon from`` line
        starts (line 0 when there is none), for refusing one in a
        signature.
    """

    atoms: tuple[str, ...] = ()
    item_constructors: tuple[DeductionItemConstructor, ...] = ()
    binders: tuple[str, ...] = ()
    rules: tuple[SequentRule, ...] = ()
    lexicon: tuple[LexiconEntry, ...] = ()
    lexicon_from_file: str | None = None
    lexicon_from_file_options: tuple[OptionEntry, ...] = ()
    extends: tuple[DeductionExtension, ...] = ()
    lexicons: tuple[LexiconReference, ...] = ()
    instantiations: tuple[RuleInstantiation, ...] = ()
    lexicon_line: int = 0
    lexicon_col: int = 0


def walk_rule_pattern(t: _Tree, vid: str) -> ObjectExpr:
    """Walk a premise or conclusion of a rule, reading slash spines.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        An object-expression vertex.

    Returns
    -------
    ObjectExpr
        The pattern; a spine becomes an `ObjectSpine`, and a name sequence
        an `ObjectSequence`.

    Raises
    ------
    ParseError
        If a spine is malformed.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "object_paren":
        return walk_rule_pattern(t, t.positional(vid)[0])
    if kind == "object_spine":
        head = t.field(vid, "head")
        if head is None:
            raise ParseError(f"object_spine missing head at {vid}")
        return ObjectSpine(
            head=walk_rule_pattern(t, head),
            slash=_required_text(t, t.field(vid, "slash"), vid, "slash"),
            argument=_required_text(t, t.field(vid, "argument"), vid, "argument"),
            length=_required_text(t, t.field(vid, "length"), vid, "length"),
            line=line,
            col=col,
        )
    if kind == "object_sequence":
        return ObjectSequence(
            argument=_required_text(t, t.field(vid, "argument"), vid, "argument"),
            length=_required_text(t, t.field(vid, "length"), vid, "length"),
            line=line,
            col=col,
        )
    if kind == "object_effect_apply":
        effect = _required_text(t, t.field(vid, "effect"), vid, "effect")
        return ObjectEffectApply(
            effect=effect,
            args=tuple(walk_rule_pattern(t, arg) for arg in t.fields(vid, "args")),
            line=line,
            col=col,
        )
    return _walk_type(t, vid)


def _weight_mode(t: _Tree, vid: str) -> WeightMode:
    """An ``extends`` or ``lexicon`` entry's weight mode.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_extension`` or ``lexicon_reference`` node.

    Returns
    -------
    WeightMode
        ``shared``, ``per instance``, or ``unweighted`` when the entry
        gives none.
    """
    node = t.field(vid, "weights")
    if node is None:
        return "unweighted"
    return "shared" if t.text(node).strip() == "shared" else "per instance"


def _walk_constraints(t: _Tree, vid: str) -> tuple[SchemaConstraint, ...]:
    """Walk the bracketed constraints of an extension or an instantiation."""
    constraints: list[SchemaConstraint] = []
    for item in t.fields(vid, "constraints"):
        line, col = t.line_col(item)
        condition = t.field(item, "condition")
        if condition is not None:
            constraints.append(
                SchemaCondition(
                    condition=_walk_let_arith(t, condition), line=line, col=col
                )
            )
            continue
        parameter = _required_text(t, t.field(item, "parameter"), item, "parameter")
        domain = t.field(item, "domain")
        if domain is None:
            raise ParseError(f"schema_constraint missing domain at {item}")
        if t.kind(domain) == "enum_set_literal":
            constraints.append(
                SchemaMembership(
                    parameter=parameter,
                    elements=tuple(
                        t.text(element) for element in t.fields(domain, "elements")
                    ),
                    line=line,
                    col=col,
                )
            )
        else:
            constraints.append(
                SchemaMembership(
                    parameter=parameter, domain=t.text(domain), line=line, col=col
                )
            )
    return tuple(constraints)


def _walk_item_slot(t: _Tree, vid: str) -> ItemSlot:
    """Read one slot of an item constructor declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_item_slot`` vertex.

    Returns
    -------
    ItemSlot
        An `IntSlot` or a `SubItemSlot` for the two keywords, and otherwise
        a `DataSlot` holding the slot's type.
    """
    written = t.field(vid, "type")
    if written is not None:
        return DataSlot(type=_walk_qiec_type(t, written))
    return IntSlot() if t.text(vid) == "Int" else SubItemSlot()


def _walk_rule(t: _Tree, vid: str, pragma: PragmaWalker) -> SequentRule:
    """Walk one ``deduction_rule`` vertex."""
    name = _required_text(t, t.field(vid, "name"), vid, "name")
    conclusion = t.field(vid, "conclusion")
    guard = t.field(vid, "guard")
    if conclusion is None:
        raise ParseError(f"deduction_rule missing conclusion at {vid}")
    line, col = t.line_col(vid)
    parameters: tuple[QiecBinder, ...] = (
        _walk_telescope_field(t, vid, "parameters")
        if t.field(vid, "parameters") is not None
        else ()
    )
    return SequentRule(
        name=name,
        premises=tuple(walk_rule_pattern(t, p) for p in t.fields(vid, "premises")),
        conclusion=walk_rule_pattern(t, conclusion),
        guard=_walk_let_arith(t, guard) if guard is not None else None,
        options=pragma(t, t.field(vid, "pragma")),
        line=line,
        col=col,
        parameters=parameters,
    )


def walk_deduction_body(
    t: _Tree, vid: str, *, entry: EntryWalker, pragma: PragmaWalker
) -> DeductionBody:
    """Walk the body entries of a deduction or a deduction signature.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_decl`` or ``deduction_signature_decl`` vertex.
    entry : EntryWalker
        Walks a lexicon entry.
    pragma : PragmaWalker
        Walks a rule's pragma.

    Returns
    -------
    DeductionBody
        Its parts, in source order.

    Raises
    ------
    ParseError
        If an entry is malformed.
    """
    atoms: list[str] = []
    item_constructors: list[DeductionItemConstructor] = []
    binders: list[str] = []
    rules: list[SequentRule] = []
    lexicon: list[LexiconEntry] = []
    from_file: str | None = None
    from_file_options: tuple[OptionEntry, ...] = ()
    extends: list[DeductionExtension] = []
    lexicons: list[LexiconReference] = []
    instantiations: list[RuleInstantiation] = []
    lexicon_at: list[tuple[int, int]] = []
    for child in t.positional(vid):
        kind = t.kind(child)
        if kind == "deduction_atoms":
            atoms.extend(t.text(atom) for atom in t.fields(child, "atoms"))
        elif kind == "deduction_item_constructor":
            line, col = t.line_col(child)
            item_constructors.append(
                DeductionItemConstructor(
                    name=_required_text(t, t.field(child, "name"), child, "name"),
                    slots=tuple(
                        _walk_item_slot(t, slot) for slot in t.fields(child, "slots")
                    ),
                    line=line,
                    col=col,
                )
            )
        elif kind == "deduction_binders":
            binders.extend(t.text(binder) for binder in t.fields(child, "binders"))
        elif kind == "deduction_rule":
            rules.append(_walk_rule(t, child, pragma))
        elif kind == "deduction_lexicon":
            lexicon_at.append(t.line_col(child))
            lexicon.extend(
                entry(t, item)
                for item in t.positional(child)
                if t.kind(item) == "lexicon_entry"
            )
        elif kind == "deduction_lexicon_from_file":
            lexicon_at.append(t.line_col(child))
            path = _required_text(t, t.field(child, "path"), child, "path")
            if path.startswith('"') and path.endswith('"'):
                path = path[1:-1]
            from_file = path
            options = t.field(child, "options")
            from_file_options = _walk_option_block(t, options) if options else ()
        elif kind == "deduction_extends":
            for item in t.fields(child, "signatures"):
                line, col = t.line_col(item)
                extends.append(
                    DeductionExtension(
                        name=_required_text(t, t.field(item, "name"), item, "name"),
                        constraints=_walk_constraints(t, item),
                        weights=_weight_mode(t, item),
                        line=line,
                        col=col,
                    )
                )
        elif kind == "deduction_lexicon_modules":
            for item in t.fields(child, "lexicons"):
                line, col = t.line_col(item)
                lexicons.append(
                    LexiconReference(
                        name=_required_text(t, t.field(item, "name"), item, "name"),
                        weights=_weight_mode(t, item),
                        line=line,
                        col=col,
                    )
                )
        elif kind == "rule_instantiations":
            for item in t.fields(child, "instantiations"):
                line, col = t.line_col(item)
                condition = t.field(item, "condition")
                instantiations.append(
                    RuleInstantiation(
                        schema=_required_text(
                            t, t.field(item, "schema"), item, "schema"
                        ),
                        constraints=_walk_constraints(t, item),
                        condition=(
                            _walk_let_arith(t, condition)
                            if condition is not None
                            else None
                        ),
                        line=line,
                        col=col,
                    )
                )
    return DeductionBody(
        atoms=tuple(atoms),
        item_constructors=tuple(item_constructors),
        binders=tuple(binders),
        rules=tuple(rules),
        lexicon=tuple(lexicon),
        lexicon_from_file=from_file,
        lexicon_from_file_options=from_file_options,
        extends=tuple(extends),
        lexicons=tuple(lexicons),
        instantiations=tuple(instantiations),
        lexicon_line=lexicon_at[0][0] if lexicon_at else 0,
        lexicon_col=lexicon_at[0][1] if lexicon_at else 0,
    )


def walk_deduction_signature_decl(
    t: _Tree,
    vid: str,
    *,
    docs: tuple[str, ...],
    entry: EntryWalker,
    pragma: PragmaWalker,
) -> DeductionSignatureDecl:
    """Walk a ``deduction signature`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_signature_decl`` vertex.
    docs : tuple[str, ...]
        Its doc comment.
    entry : EntryWalker
        Walks a lexicon entry.
    pragma : PragmaWalker
        Walks a rule's pragma.

    Returns
    -------
    DeductionSignatureDecl
        The signature.

    Raises
    ------
    ParseError
        If the body holds a lexicon block or a ``lexicon`` line: a
        signature has no lexicon, and lexical entries typed against it
        are a ``lexicon NAME for S`` module.
    """
    line, col = t.line_col(vid)
    name = _required_text(t, t.field(vid, "name"), vid, "name")
    body = walk_deduction_body(t, vid, entry=entry, pragma=pragma)
    if body.lexicon_line or body.lexicons:
        where = (
            (body.lexicon_line, body.lexicon_col)
            if body.lexicon_line
            else (body.lexicons[0].line, body.lexicons[0].col)
        )
        raise ParseError(
            f"line {where[0]}, col {where[1]}: deduction signature {name!r} declares "
            "no lexicon; write its entries in a lexicon module "
            f"`lexicon NAME for {name}` and take it with a `lexicon NAME` line of "
            "the deduction that extends the signature"
        )
    return DeductionSignatureDecl(
        name=name,
        extends=body.extends,
        atoms=body.atoms,
        item_constructors=body.item_constructors,
        binders=body.binders,
        rules=body.rules,
        instantiations=body.instantiations,
        docs=docs,
        line=line,
        col=col,
        deriving=walk_deriving_field(t, vid),
        opened=opened_names(t, vid, name),
    )


def walk_lexicon_decl(
    t: _Tree, vid: str, *, docs: tuple[str, ...], entry: EntryWalker
) -> LexiconDecl:
    """Walk a ``lexicon NAME for S`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``lexicon_decl`` vertex.
    docs : tuple[str, ...]
        Its doc comment.
    entry : EntryWalker
        Walks a lexicon entry.

    Returns
    -------
    LexiconDecl
        The lexicon module.

    Raises
    ------
    ParseError
        If its name or signature is missing.
    """
    line, col = t.line_col(vid)
    return LexiconDecl(
        name=_required_text(t, t.field(vid, "name"), vid, "name"),
        signature=_required_text(t, t.field(vid, "signature"), vid, "signature"),
        atoms=tuple(
            t.text(atom)
            for atoms in t.fields(vid, "atoms")
            for atom in t.fields(atoms, "atoms")
        ),
        entries=tuple(entry(t, item) for item in t.fields(vid, "entries")),
        docs=docs,
        line=line,
        col=col,
    )


__all__ = [
    "DeductionBody",
    "walk_deduction_body",
    "walk_deduction_signature_decl",
    "walk_lexicon_decl",
    "walk_rule_pattern",
]
