"""Lexicon entries after templates, polymorphism, and synthesis.

An `Instance` is one monomorphic lexical entry: a word, a ground category,
a meaning, and the weights it reads. `instances` turns a deduction's
written lexicon into instances. A template entry takes its template's
category and its template's meaning at the entry's meaning. A polymorphic
entry becomes one instance per assignment of category-set members to its
variables: a variable over a finite set takes every member, and a variable
over an infinite set takes the members the grammar attests up to the bound
(the entry's ``bound``, else the deduction's ``depth``). Every instance of
one entry reads one weight family, so the instances share their weight,
unless the entry is ``per_instance``: then each instance reads the entry's
family at its instantiation (`family_of_instance`), a weight of its own.
A meaning may name a category variable, which stands for its category as
a term, and may call a meta computation on one, ``coord[X]``, which
synthesizes the meaning from the variable's semantic type.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    LetExprCall,
    LetExprIndex,
    LetExprNode,
    LetExprVar,
    LexiconCategoryFixed,
    LexiconEntry,
    OptionEntry,
    OptionFlag,
    OptionName,
    OptionNumber,
)
from quivers.dsl.ast_nodes.declarations import LexiconCategoryPolymorphic
from quivers.dsl.ast_nodes.lexical import CategoryBinder, LexicalTemplate
from quivers.dsl.lexical.categories import CategorySets
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    depth,
    from_object,
    render,
    substitute,
    to_meaning,
    to_object,
    variables_of,
)
from quivers.qiec.content_hash import tagged_digest

ENTRY_OPTIONS = frozenset(
    {"learnable", "shared", "bound", "instantiate", "per_instance", "entry"}
)
"""The options a lexicon entry or a template may carry."""

INSTANTIATIONS = ("bounded", "lazy")
"""How a polymorphic entry is instantiated."""


class Instance(dx.Model):
    """One monomorphic lexicon entry.

    Parameters
    ----------
    word
        The word.
    category
        The ground category.
    meaning
        The meaning.
    learnable
        Whether the instance has a learned weight of its own.
    weights
        The weight families it reads.
    apart
        Whether its entry weighs each instance apart (``per_instance``): its
        weight family is the entry's family at its instantiation.
    source
        The index of the written entry it comes from.
    lazy
        Whether its entry is instantiated lazily.
    line
        The written entry's line.
    col
        The written entry's column.
    """

    word: str
    category: Term
    meaning: LetExprNode | None
    entry_name: str | None = None
    learnable: bool = False
    weights: tuple[str, ...] = ()
    apart: bool = False
    source: int = 0
    lazy: bool = False
    line: int = 0
    col: int = 0

    def entry(self) -> LexiconEntry:
        """The instance as a plain lexicon entry.

        Returns
        -------
        LexiconEntry
            The entry with its name and learnability options, when present.

        Raises
        ------
        LexicalError
            If the category cannot be written as a category.
        """
        return LexiconEntry(
            words=(self.word,),
            category=LexiconCategoryFixed(
                category=to_object(self.category, self.line, self.col)
            ),
            lf=self.meaning,
            options=(
                *(
                    (OptionEntry(key="learnable", value=OptionFlag()),)
                    if self.learnable
                    else ()
                ),
                *(
                    (OptionEntry(key="entry", value=OptionName(value=self.entry_name)),)
                    if self.entry_name is not None
                    else ()
                ),
            ),
            line=self.line,
            col=self.col,
            weights=self.weights,
        )


class Schema(dx.Model):
    """A written entry read as a schema: binders, category, meaning, options.

    Parameters
    ----------
    words
        Its words.
    binders
        Its category variables and their sets.
    category
        Its category, over the variables.
    meaning
        Its meaning.
    options
        Its options, template options first.
    index
        Its position in the lexicon.
    line
        Its line.
    col
        Its column.
    """

    words: tuple[str, ...]
    binders: tuple[CategoryBinder, ...]
    category: Term
    meaning: LetExprNode | None
    options: tuple[OptionEntry, ...] = ()
    index: int = 0
    line: int = 0
    col: int = 0


def family_of_entry(index: int) -> str:
    """The weight family every instance of a written entry reads.

    Parameters
    ----------
    index : int
        The entry's position in the lexicon.

    Returns
    -------
    str
        ``__lexical_entry_<index>``, a hidden name no written family uses.
    """
    return f"__lexical_entry_{index}"


def family_of_instance(index: int, assignment: Sequence[Term]) -> str:
    """The weight family an instance of a ``per_instance`` entry reads.

    The entry's family is indexed by the instantiation, as a rule schema's
    ``#[shared = F(n)]`` is by its parameters, so each assignment of
    categories to the entry's variables has a weight of its own, read by
    the instance however the entry is instantiated.

    Parameters
    ----------
    index : int
        The entry's position in the lexicon.
    assignment : Sequence[Term]
        The categories its variables take, in binder order.

    Returns
    -------
    str
        ``__lexical_entry_<index>[c1,c2,...]``, the entry's hidden family at
        the rendered categories.
    """
    return f"{family_of_entry(index)}[{','.join(render(c) for c in assignment)}]"


def schemas(
    declaration: DeductionDecl,
    is_atom: Callable[[str], bool],
    templates: Mapping[str, LexicalTemplate],
    owner: str,
) -> tuple[Schema, ...]:
    """Read each written entry as a schema, applying templates.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction.
    is_atom : Callable[[str], bool]
        Whether a name is one of its atoms.
    templates : Mapping[str, LexicalTemplate]
        Its templates, by name.
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    tuple[Schema, ...]
        One schema per written entry, in order.

    Raises
    ------
    LexicalError
        If an entry has an unknown option, or a latent (``*`` or set of
        atoms) category with category variables or a template.
    """
    read: list[Schema] = []
    for index, entry in enumerate(declaration.lexicon):
        where = f"{owner}: lexicon entry {', '.join(repr(w) for w in entry.words)}"
        _check_options(entry.options, where, entry.line, entry.col)
        category = entry.category
        if isinstance(category, LexiconCategoryPolymorphic):
            binders = category.binders
            written = category.category
        elif isinstance(category, LexiconCategoryFixed):
            binders = ()
            written = category.category
        else:
            raise LexicalError(
                f"{where}: a latent category (`*` or a set of atoms) is not "
                "expanded with templates, category sets, or lexical rules; give "
                "the entry a category",
                entry.line,
                entry.col,
            )
        bound = frozenset(b.name for b in binders)
        template = _template_named(written, templates, is_atom)
        if template is not None:
            if binders:
                raise LexicalError(
                    f"{where}: names the template {template.name!r}, whose "
                    "category variables are its own",
                    entry.line,
                    entry.col,
                )
            _check_options(template.options, where, template.line, template.col)
            if entry.lf is None:
                raise LexicalError(
                    f"{where}: a lexical template requires a form",
                    entry.line,
                    entry.col,
                )
            meaning = _apply_template(template, entry.lf)
            read.append(
                Schema(
                    words=entry.words,
                    binders=template.binders,
                    category=from_object(
                        template.category,
                        lambda name, b=frozenset(x.name for x in template.binders): (
                            name not in b and is_atom(name)
                        ),
                        owner=where,
                    ),
                    meaning=meaning,
                    options=(*template.options, *entry.options),
                    index=index,
                    line=entry.line,
                    col=entry.col,
                )
            )
            continue
        read.append(
            Schema(
                words=entry.words,
                binders=binders,
                category=from_object(
                    written,
                    lambda name, b=bound: name not in b and is_atom(name),
                    owner=where,
                ),
                meaning=entry.lf,
                options=entry.options,
                index=index,
                line=entry.line,
                col=entry.col,
            )
        )
    return tuple(read)


def instances(
    schema: Schema,
    sets: CategorySets,
    attested: Callable[[int], frozenset[Term]],
    synthesize: Callable[[str, Term, str, int, int], LetExprNode],
    *,
    depth_bound: int | None,
    owner: str,
) -> tuple[Instance, ...]:
    """The instances of one schema.

    Parameters
    ----------
    schema : Schema
        The entry.
    sets : CategorySets
        The deduction's category sets.
    attested : Callable[[int], frozenset[Term]]
        The categories the grammar attests up to a depth bound.
    synthesize : Callable[[str, Term, str, int, int], LetExprNode]
        Synthesizes a meaning: ``synthesize(generator, category, owner,
        line, col)`` runs the meta computation ``generator`` at the semantic
        type of ``category``.
    depth_bound : int | None
        The deduction's ``depth``, if declared.
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    tuple[Instance, ...]
        One instance per word and assignment, in order.

    Raises
    ------
    LexicalError
        If a variable ranges over an undeclared set, over an infinite set
        with no bound, the category mentions a name that is neither an atom
        nor a variable, or the meaning uses a variable in a way no category
        spells.
    """
    where = f"{owner}: lexicon entry {', '.join(repr(w) for w in schema.words)}"
    names = [b.name for b in schema.binders]
    if len(set(names)) != len(names):
        raise LexicalError(
            f"{where}: binds a category variable twice", schema.line, schema.col
        )
    free = [v for v in variables_of(schema.category) if v not in names]
    if free:
        raise LexicalError(
            f"{where}: its category names {free[0]!r}, which is neither an atom nor "
            "a variable its ∀ binds",
            schema.line,
            schema.col,
        )
    learnable = _flag(schema.options, "learnable")
    apart = _flag(schema.options, "per_instance")
    shared = _name(schema.options, "shared", where, schema.line, schema.col)
    if apart and shared:
        raise LexicalError(
            f"{where}: per_instance gives each instance a weight of its own, and "
            "shared one family for all; drop one of the two",
            schema.line,
            schema.col,
        )
    mode = _name(schema.options, "instantiate", where, schema.line, schema.col)
    entry_name = _name(schema.options, "entry", where, schema.line, schema.col) or None
    if entry_name and mode == "lazy":
        raise LexicalError(
            f"{where}: named proof entries use bounded instantiation",
            schema.line,
            schema.col,
        )
    if mode and mode not in INSTANTIATIONS:
        raise LexicalError(
            f"{where}: instantiate is {' or '.join(INSTANTIATIONS)}, not {mode!r}",
            schema.line,
            schema.col,
        )
    if mode and not schema.binders:
        raise LexicalError(
            f"{where}: instantiate applies to an entry with category variables",
            schema.line,
            schema.col,
        )
    bound = _number(schema.options, "bound", where, schema.line, schema.col)
    choices: list[tuple[Term, ...]] = []
    for binder in schema.binders:
        sets.require(binder.set_name, binder.line, binder.col)
        if binder.set_name in sets.finite:
            choices.append(sets.enumerate(binder.set_name))
            continue
        limit = bound if bound is not None else depth_bound
        if limit is None:
            raise LexicalError(
                f"{where}: {binder.name} ranges over {binder.set_name}, an infinite "
                "set, so its instances need a bound: give the entry #[bound=n] or "
                "the deduction a depth",
                binder.line,
                binder.col,
            )
        choices.append(
            tuple(
                sorted(
                    (
                        category
                        for category in attested(limit)
                        if depth(category) <= limit
                        and sets.contains(binder.set_name, category)
                    ),
                    key=render,
                )
            )
        )
    weights: tuple[str, ...] = ()
    own = learnable
    apart = apart and learnable
    if apart:
        own = False
    elif shared:
        weights = (shared,)
        own = False
    elif schema.binders and learnable:
        weights = (family_of_entry(schema.index),)
        own = False
    found: list[Instance] = []
    for assignment in product(*choices):
        mapping = dict(zip(names, assignment, strict=True))
        category = substitute(schema.category, mapping)
        meaning = (
            None
            if schema.meaning is None
            else _instantiate_meaning(schema.meaning, mapping, synthesize, where)
        )
        for word in schema.words:
            instance_name = entry_name
            if entry_name and (schema.binders or len(schema.words) > 1):
                digest = tagged_digest(
                    "lexical-entry", [word, *map(render, assignment)]
                )
                instance_name = f"{entry_name}${digest}"
            found.append(
                Instance(
                    word=word,
                    category=category,
                    meaning=meaning,
                    entry_name=instance_name,
                    learnable=own,
                    weights=(
                        (family_of_instance(schema.index, assignment),)
                        if apart
                        else weights
                    ),
                    apart=apart,
                    source=schema.index,
                    lazy=mode == "lazy",
                    line=schema.line,
                    col=schema.col,
                )
            )
    return tuple(found)


def synthesis_calls(meaning: LetExprNode, variables: frozenset[str]) -> bool:
    """Whether a meaning calls a meta computation on a category variable.

    Parameters
    ----------
    meaning : LetExprNode
        The meaning.
    variables : frozenset[str]
        The category variables.

    Returns
    -------
    bool
        Whether some ``g[X]`` with ``X`` a variable occurs.
    """
    if isinstance(meaning, LetExprIndex):
        return _synthesis(meaning, variables) is not None or any(
            synthesis_calls(i, variables) for i in meaning.indices
        )
    if isinstance(meaning, LetExprCall):
        return any(synthesis_calls(a, variables) for a in meaning.args)
    return False


def _instantiate_meaning(
    meaning: LetExprNode,
    mapping: Mapping[str, Term],
    synthesize: Callable[[str, Term, str, int, int], LetExprNode],
    where: str,
) -> LetExprNode:
    """A meaning at one assignment of the category variables.

    Parameters
    ----------
    meaning : LetExprNode
        The written meaning.
    mapping : Mapping[str, Term]
        Each variable's category.
    synthesize : Callable[[str, Term, str, int, int], LetExprNode]
        Runs a synthesis call.
    where : str
        The entry, for diagnostics.

    Returns
    -------
    LetExprNode
        The meaning.

    Raises
    ------
    LexicalError
        If a variable's category holds a slash or features, which no
        meaning spells.
    """
    variables = frozenset(mapping)

    def visit(node: LetExprNode) -> LetExprNode:
        if isinstance(node, LetExprIndex):
            call = _synthesis(node, variables)
            if call is not None:
                generator, variable = call
                return synthesize(
                    generator, mapping[variable], where, node.line, node.col
                )
            return node.with_(
                array=visit(node.array),
                indices=tuple(visit(i) for i in node.indices),
            )
        if isinstance(node, LetExprVar) and node.name in mapping:
            value = mapping[node.name]
            _require_spellable(value, where, node.line, node.col)
            return to_meaning(value, node.line, node.col)
        if isinstance(node, LetExprCall):
            return node.with_(args=tuple(visit(a) for a in node.args))
        return node

    return visit(meaning)


def _synthesis(node: LetExprIndex, variables: frozenset[str]) -> tuple[str, str] | None:
    """The generator and variable of a ``g[X]`` synthesis call.

    Parameters
    ----------
    node : LetExprIndex
        An indexing expression.
    variables : frozenset[str]
        The category variables.

    Returns
    -------
    tuple[str, str] | None
        ``(g, X)``, or None when the expression is no synthesis call.
    """
    if (
        isinstance(node.array, LetExprVar)
        and len(node.indices) == 1
        and isinstance(node.indices[0], LetExprVar)
        and node.indices[0].name in variables
    ):
        return node.array.name, node.indices[0].name
    return None


def _require_spellable(term: Term, where: str, line: int, col: int) -> None:
    """Refuse a category no meaning can spell.

    Parameters
    ----------
    term : Term
        The category.
    where : str
        The entry, for diagnostics.
    line : int
        Where it is used.
    col : int
        Where it is used.

    Raises
    ------
    LexicalError
        If it holds a slash or an atom at features.
    """
    if isinstance(term, Node):
        if term.form in ("slash", "features"):
            raise LexicalError(
                f"{where}: its meaning names a category variable at "
                f"{render(term)}, which a meaning cannot spell (a slash or "
                "features); write categories with applied atoms to name them in "
                "meanings",
                line,
                col,
            )
        for a in term.args:
            _require_spellable(a, where, line, col)


def _template_named(
    written: object,
    templates: Mapping[str, LexicalTemplate],
    is_atom: Callable[[str], bool],
) -> LexicalTemplate | None:
    """The template an entry's category names, if any.

    Parameters
    ----------
    written : object
        The entry's category as written.
    templates : Mapping[str, LexicalTemplate]
        The templates.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.

    Returns
    -------
    LexicalTemplate | None
        The template.
    """
    name = getattr(written, "name", None)
    kind = getattr(written, "kind", None)
    if kind == "type_name" and isinstance(name, str) and name in templates:
        assert not is_atom(name)
        return templates[name]
    return None


def _apply_template(template: LexicalTemplate, meaning: LetExprNode) -> LetExprNode:
    """A template's meaning at an entry's meaning.

    Parameters
    ----------
    template : LexicalTemplate
        The template.
    meaning : LetExprNode
        The entry's meaning, a closed term.

    Returns
    -------
    LetExprNode
        The template's meaning with its parameter replaced.
    """

    def visit(node: LetExprNode) -> LetExprNode:
        if isinstance(node, LetExprVar) and node.name == template.parameter:
            return meaning
        if isinstance(node, LetExprCall):
            return node.with_(args=tuple(visit(a) for a in node.args))
        if isinstance(node, LetExprIndex):
            return node.with_(
                array=visit(node.array), indices=tuple(visit(i) for i in node.indices)
            )
        return node

    return visit(template.lf)


def _check_options(
    options: Sequence[OptionEntry], where: str, line: int, col: int
) -> None:
    """Refuse an unknown entry option.

    Parameters
    ----------
    options : Sequence[OptionEntry]
        The options.
    where : str
        The entry, for diagnostics.
    line : int
        Where they are written.
    col : int
        Where they are written.

    Raises
    ------
    LexicalError
        Naming the option.
    """
    for option in options:
        if option.key not in ENTRY_OPTIONS:
            raise LexicalError(
                f"{where}: unknown option {option.key!r} (an entry takes "
                f"{', '.join(sorted(ENTRY_OPTIONS))})",
                option.line or line,
                option.col or col,
            )


def _flag(options: Sequence[OptionEntry], key: str) -> bool:
    """Whether a flag option is set.

    Parameters
    ----------
    options : Sequence[OptionEntry]
        The options.
    key : str
        The flag.

    Returns
    -------
    bool
        Whether it is present.
    """
    return any(option.key == key for option in options)


def _name(
    options: Sequence[OptionEntry], key: str, where: str, line: int, col: int
) -> str:
    """A name-valued option, the last one written.

    Parameters
    ----------
    options : Sequence[OptionEntry]
        The options.
    key : str
        The option.
    where : str
        The owner, for diagnostics.
    line : int
        Where the options are written.
    col : int
        Where the options are written.

    Returns
    -------
    str
        Its value, or empty when absent.

    Raises
    ------
    LexicalError
        If its value is not a name.
    """
    value = ""
    for option in options:
        if option.key != key:
            continue
        if not isinstance(option.value, OptionName):
            raise LexicalError(
                f"{where}: {key} takes a name", option.line or line, option.col or col
            )
        value = option.value.value
    return value


def _number(
    options: Sequence[OptionEntry], key: str, where: str, line: int, col: int
) -> int | None:
    """A non-negative integer option, the last one written.

    Parameters
    ----------
    options : Sequence[OptionEntry]
        The options.
    key : str
        The option.
    where : str
        The owner, for diagnostics.
    line : int
        Where the options are written.
    col : int
        Where the options are written.

    Returns
    -------
    int | None
        Its value, or None when absent.

    Raises
    ------
    LexicalError
        If its value is not a non-negative integer.
    """
    value: int | None = None
    for option in options:
        if option.key != key:
            continue
        number = option.value
        if (
            not isinstance(number, OptionNumber)
            or not float(number.value).is_integer()
            or number.value < 0
        ):
            raise LexicalError(
                f"{where}: {key} takes a non-negative integer",
                option.line or line,
                option.col or col,
            )
        value = int(number.value)
    return value


__all__ = [
    "ENTRY_OPTIONS",
    "Instance",
    "Schema",
    "family_of_entry",
    "family_of_instance",
    "instances",
    "schemas",
    "synthesis_calls",
]
