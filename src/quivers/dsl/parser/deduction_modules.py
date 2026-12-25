"""Walk deduction bodies, deduction signatures, and lexicon modules.

A deduction and a deduction signature share one body language (atoms,
binders, rules and rule schemata, ``rules`` instantiations, ``extends``
lines, lexicon blocks and lexicon references), so one walker reads it
into a `DeductionBody`; each declaration then keeps the parts it admits.
Rule patterns are walked by `quivers.dsl.parser.rule_patterns`. A
signature's lexical declarations are read by the walker of a deduction's
(`quivers.dsl.parser.lexical`).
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
    OptionEntry,
    QiecBinder,
    QiecTypeName,
    RuleAssertion,
    RuleInstantiation,
    SchemaCondition,
    SchemaConstraint,
    SchemaMembership,
    SequentRule,
    SortDecl,
    DeductionFormers,
    FormerClause,
    SortedAtom,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    INT_FIELD,
    NAT_FIELD,
    BareTypeName,
    DataSlot,
    ItemSlot,
    NatSlot,
    SubItemSlot,
    WeightMode,
)
from quivers.dsl.parser._helpers import _required_field, _required_text, opened_names
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith
from quivers.dsl.parser.lexical import walk_lexical_body
from quivers.dsl.parser.options import _walk_option_block, _walk_sort_decl
from quivers.dsl.parser.qiec import (
    _docs,
    _walk_telescope_field,
    _walk_value,
    walk_deriving_field,
)
from quivers.dsl.parser.qiec import _walk_type as _walk_qiec_type
from quivers.dsl.parser.rule_patterns import walk_rule_pattern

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
    sorts
        The additional sorts the body declares.
    sorted_atoms
        The atoms the body declares at one of those sorts.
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
    assertions
        The static assertions about the rules.
    """

    atoms: tuple[str, ...] = ()
    formers: tuple[DeductionFormers, ...] = ()
    sorts: tuple[SortDecl, ...] = ()
    sorted_atoms: tuple[SortedAtom, ...] = ()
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
    assertions: tuple[RuleAssertion, ...] = ()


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
        A `NatSlot` for ``Nat``, a `SubItemSlot` for ``Item``, and otherwise
        a `DataSlot` holding the slot's type.
    """
    text = t.text(vid)
    if text == NAT_FIELD:
        return NatSlot()
    if text == "Item":
        return SubItemSlot()
    written = t.field(vid, "type")
    pending = [written] if written is not None else []
    bare: list[BareTypeName] = []
    while pending:
        node = pending.pop()
        if t.kind(node) == "qiec_type_name":
            name = t.written(node)
            if "." not in name and t.text(node) != name:
                line, col = t.line_col(node)
                bare.append(BareTypeName(line=line, col=col, name=name))
        else:
            pending.extend(edge.tgt for edge in t.children.get(node, ()))
    return DataSlot(
        bare_names=tuple(bare),
        type=QiecTypeName(name=INT_FIELD)
        if written is None
        else _walk_qiec_type(t, written),
    )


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


def _sorted_atoms(t: _Tree, declaration: str) -> tuple[SortedAtom, ...]:
    """Read constants whose sort the declaration states explicitly."""
    sort = t.field(declaration, "sort")
    if sort is None or t.text(sort) == "Item":
        return ()
    line, col = t.line_col(declaration)
    names = t.fields(declaration, "atoms")
    if any(t.kind(vid) == "atom_features" for vid in names):
        raise ParseError(
            f"line {line}, col {col}: only atoms of Item can carry features"
        )
    return tuple(
        SortedAtom(atom=t.text(vid), sort=t.text(sort), line=line, col=col)
        for vid in names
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
    formers: list[DeductionFormers] = []
    sorts: list[SortDecl] = []
    sorted_atoms: list[SortedAtom] = []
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
    assertions: list[RuleAssertion] = []
    for child in t.positional(vid):
        kind = t.kind(child)
        if kind == "deduction_atoms":
            declared = _sorted_atoms(t, child)
            if declared:
                sorted_atoms.extend(declared)
            else:
                atoms.extend(t.text(atom) for atom in t.fields(child, "atoms"))
        elif kind == "deduction_formers":
            line, col = t.line_col(child)
            clauses: list[FormerClause] = []
            for clause in t.fields(child, "clauses"):
                start, column = t.line_col(clause)
                clauses.append(
                    FormerClause(
                        constructor=t.text(_required_field(t, clause, "constructor")),
                        parameters=tuple(
                            t.text(arg) for arg in t.fields(clause, "parameters")
                        ),
                        body=walk_rule_pattern(t, _required_field(t, clause, "body")),
                        line=start,
                        col=column,
                    )
                )
            formers.append(
                DeductionFormers(
                    sort=t.text(_required_field(t, child, "sort")),
                    clauses=tuple(clauses),
                    line=line,
                    col=col,
                )
            )
        elif kind == "syntax_sorts":
            sorts.extend(
                _walk_sort_decl(t, node)
                for node in t.positional(child)
                if t.kind(node) == "sort_decl"
            )
        elif kind == "deduction_item_constructor":
            line, col = t.line_col(child)
            options = t.field(child, "options")
            result = t.field(child, "result")
            item_constructors.append(
                DeductionItemConstructor(
                    result=t.text(result) if result else "Item",
                    name=_required_text(t, t.field(child, "name"), child, "name"),
                    slots=tuple(
                        _walk_item_slot(t, slot) for slot in t.fields(child, "slots")
                    ),
                    line=line,
                    col=col,
                    options=_walk_option_block(t, options) if options else (),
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
        elif kind == "static_assert_decl":
            line, col = t.line_col(child)
            asserted = _required_field(t, child, "condition")
            assertions.append(
                RuleAssertion(
                    condition=_walk_value(t, asserted),
                    source=t.text(asserted),
                    docs=_docs(t, child),
                    line=line,
                    col=col,
                )
            )
    return DeductionBody(
        atoms=tuple(atoms),
        formers=tuple(formers),
        sorts=tuple(sorts),
        sorted_atoms=tuple(sorted_atoms),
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
        assertions=tuple(assertions),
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
        If the body holds a lexicon block, a ``lexicon`` line or a lexicon
        read from a file (a signature has no lexicon, and lexical entries
        typed against it are a ``lexicon NAME for S`` module), or a
        ``refines`` line (a refinement takes its base's lexicon).
    """
    line, col = t.line_col(vid)
    name = _required_text(t, t.field(vid, "name"), vid, "name")
    body = walk_deduction_body(t, vid, entry=entry, pragma=pragma)
    lexical = walk_lexical_body(t, vid, pragma=pragma)
    refines = next(
        (child for child in t.positional(vid) if t.kind(child) == "deduction_refines"),
        None,
    )
    if refines is not None:
        where = t.line_col(refines)
        raise ParseError(
            f"line {where[0]}, col {where[1]}: deduction signature {name!r} refines "
            f"{lexical.refines!r}, and a refinement takes every entry of its base; "
            "a signature declares no lexicon, so write `refines` in the deduction "
            "that extends the signature"
        )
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
        atoms=lexical.atoms,
        formers=body.formers,
        sorts=body.sorts,
        sorted_atoms=body.sorted_atoms,
        item_constructors=body.item_constructors,
        binders=body.binders,
        rules=body.rules,
        instantiations=body.instantiations,
        docs=docs,
        line=line,
        col=col,
        deriving=walk_deriving_field(t, vid),
        opened=opened_names(t, vid, name),
        category_sets=lexical.category_sets,
        semantics=lexical.semantics,
        templates=lexical.templates,
        lexical_rules=lexical.lexical_rules,
        features=lexical.features,
        assertions=body.assertions,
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
            if not _sorted_atoms(t, atoms)
            for atom in t.fields(atoms, "atoms")
        ),
        sorted_atoms=tuple(
            atom for atoms in t.fields(vid, "atoms") for atom in _sorted_atoms(t, atoms)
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
