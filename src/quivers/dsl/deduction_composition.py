"""Compose deductions from signatures, lexicon modules, and rule schemata.

A deduction may extend deduction signatures and take lexicon modules:

    deduction signature CCGCore
        atoms S, NP, N, Fwd, Bwd, span
        rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)

    lexicon Nouns for CCGCore
        atoms dog
        "dog" : N = dog

    deduction Grammar : Word -> Word [start=S]
        extends CCGCore, Composition[n <= 1]
        lexicon Nouns

`compose_deductions` interprets every such deduction statically as one
monolithic deduction whose atoms, rules, and lexicon are the union of
its parts, so every engine (the checked elaboration, the compiled agenda,
each transpile target) sees exactly the deduction a user could have
written by hand. The union is a colimit over the shared parts, by origin:

* an atom (and every rule) belongs to the declaration that introduces it.
  A signature reached along two paths (``Grammar`` extends ``A`` and ``B``,
  both extending ``Base``) contributes its atoms once; two different
  declarations introducing one name are two atoms and are refused, never
  merged because their spellings coincide;
* a lexicon module is typed against a signature: every atom its entries'
  categories use is an atom of that signature or of a signature it
  extends, and the deduction taking it must extend that signature;
* a signature's rules apply only atoms it declares or includes, and a
  rule's identifiers are resolved where the rule is written: an atom
  declared downstream, by an extension or a lexicon, never captures one
  of its pattern variables or bound names, which are renamed apart from
  every atom of the composed deduction (`_hygienic`).

Rule schemata (`quivers.dsl.deduction_schemata`) are instantiated over the
composed rule set: a ``rules`` line in a signature or in the deduction
names any schema in scope, and ``extends S[c]`` keeps, of the instances of
the schemata declared in ``S`` (and the signatures ``S`` extends), those
whose parameters satisfy ``c``.

The composed deduction records where each symbol was declared
(``origins``) and the signatures it extends (``cores``), whose atoms are
the constructors of the signature's own item family ``S.Item``: the core a
generic reader of any extension observes, and the domain of the inclusion
``S.Item -> Grammar.Item`` along which reification is natural.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from typing import TypeGuard


from quivers.dsl.ast_nodes import (
    OpenedName,
    RuleAssertion,
    DeductionCore,
    DeductionDecl,
    DeductionExtension,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    DeductionStructure,
    DeductionView,
    ExportDecl,
    ExprIdent,
    LexiconCategoryFixed,
    LexiconCategoryRestricted,
    LexiconDecl,
    LexiconEntry,
    LetExprBinOp,
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprVar,
    LexiconReference,
    Module,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectFeatures,
    ObjectInstantiation,
    ObjectNegated,
    ObjectOffset,
    ObjectScope,
    ObjectProduct,
    ObjectSlash,
    ObjectSpine,
    ObjectText,
    OptionEntry,
    OptionFlag,
    OptionName,
    QiecBinder,
    QiecBindComputation,
    QiecCallComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecEffectRow,
    QiecIndexBinder,
    QiecIndexDecl,
    QiecLocalBinding,
    QiecReturnComputation,
    QiecTypeExpr,
    QiecTypeName,
    QiecUserIndexSort,
    QiecValueParameter,
    RuleInstantiation,
    SchemaCondition,
    SchemaConstraint,
    RuleView,
    SequentRule,
    Statement,
    SymbolOrigin,
    SCALAR_FIELDS,
    TypeName,
    ViewDecl,
    DeductionSort,
    ITEM_SORT,
    NatSlot,
    DataSlot,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecTypeKind,
    SortDecl,
    FormerClause,
    DeductionFormers,
    SortedAtom,
)
from quivers.dsl.ast_nodes.deduction_parts import WeightMode
from quivers.dsl.ast_nodes.lexical import (
    AtomFeatures,
    CategorySetDecl,
    LexicalRuleDecl,
    LexicalTemplate,
    SemanticClause,
    SemanticsDecl,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler._deduction_positions import (
    is_pattern_variable,
    pattern_arguments,
    position_slots,
    rule_position_variables,
)
from quivers.dsl.compiler.structural import syntax_refusal
from quivers.dsl.deduction_data import (
    DataFamilies,
    DataTypeError,
    called_members,
    constructor_spellings,
    data_constructors,
    data_families,
    rule_variable_keys,
    substituted_type,
)
from quivers.dsl.bound_folds import (
    fold_cases,
    fold_definition,
    signature_folds,
    signature_probe,
    written_folds,
)
from quivers.dsl.deduction_reification import ReificationError, reify_cores
from quivers.dsl.let_expr_traversal import (
    free_let_callees,
    free_let_names,
    map_let_expr,
    substitute_let_expr,
)
from quivers.dsl.deduction_structure import (
    StructureError,
    read_structural_view,
    merge_structures,
    structural_theories,
    structural_views,
)
from quivers.dsl.deduction_interface import PROGRAM_MEMBERS, vocabulary_refusal
from quivers.dsl.emit import _emit_object_expr
from quivers.dsl.theories import TheoryValue
from quivers.dsl.deduction_schemata import (
    SchemaError,
    SchemaValue,
    assignments,
    canonical_rule,
    constraint_names,
    index_values,
    instantiate,
    constraint_location,
    is_schema,
    schema_parameters,
    shared_weight_key,
    spines,
)
from quivers.dsl.schema_restrictions import (
    Alternative,
    FixedVariable,
    SequenceLength,
    TermScope,
    compares_terms,
    conjuncts,
    restricted,
    restriction_name,
    solve,
    substituted,
)
from quivers.dsl.lexical.lazy import OPERATION_OPTIONS
from quivers.dsl.step_resolution import located
from quivers.dsl.syntax_extension import SyntaxExtensionError, compose_syntaxes
from quivers.qiec.names import member_name, split_module


class CompositionError(ValueError):
    """A deduction whose parts do not compose.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


class _Declared:
    """Where one atom or rule of a composition was declared."""

    def __init__(self, origin: str, description: str, line: int, col: int) -> None:
        self.origin = origin
        self.description = description
        self.line = line
        self.col = col


class _Composition:
    """The parts of one deduction (or signature) gathered by origin."""

    def __init__(
        self,
        owner: str,
        description: str,
        signatures: Mapping[str, DeductionSignatureDecl],
        lexicons: Mapping[str, LexiconDecl],
        deductions: frozenset[str],
        sorts: Mapping[str, QiecIndexDecl],
        views: Mapping[str, ViewDecl],
        domains: Callable[[ViewDecl], TheoryValue],
        families: DataFamilies,
        computations: frozenset[str],
    ) -> None:
        self.owner = owner
        self.computations = computations
        self.views = views
        self.families = families
        self.domains = domains
        # each view taken, the entry naming it, and the signature whose
        # ``extends`` line names it (None for the deduction composed)
        self.structural: list[tuple[ViewDecl, DeductionExtension, str | None]] = []
        # the bare labels an open reads as constructors, of every signature
        # and view taken, each read in the module of its origin
        self.opened: list[OpenedName] = []
        self.assertions: list[RuleAssertion] = []
        self.description = description
        self.signatures = signatures
        self.lexicons = lexicons
        self.deductions = deductions
        self.index_sorts = sorts
        self.formers: dict[str, dict[str, FormerClause]] = {}
        self.atoms: dict[str, _Declared] = {}
        self.item_constructors: dict[
            str, tuple[DeductionItemConstructor, _Declared]
        ] = {}
        self.binders: dict[str, _Declared] = {}
        # the declared sorts, and the atoms and constructors of each: an atom
        # is a constructor with no slots
        self.sorts: dict[str, _Declared] = {}
        self.sorted: dict[str, tuple[DeductionItemConstructor, _Declared]] = {}
        self.rules: dict[str, tuple[SequentRule, _Declared]] = {}
        self.instantiations: list[tuple[RuleInstantiation, str]] = []
        self.entries: list[LexiconEntry] = []
        self.included: list[str] = []
        self.closures: dict[str, frozenset[str]] = {}
        self.restrictions: dict[str, list[tuple[SchemaConstraint, str]]] = {}
        self.weights: dict[str, list[DeductionExtension]] = {}
        self.lexical_rules: dict[str, tuple[LexicalRuleDecl, _Declared]] = {}
        self.category_sets: dict[str, tuple[CategorySetDecl, _Declared]] = {}
        self.templates: dict[str, tuple[LexicalTemplate, _Declared]] = {}
        self.semantics: tuple[SemanticsDecl, _Declared] | None = None
        self.features: dict[str, AtomFeatures] = {}

    # -- atoms and constructors -------------------------------------------

    def check_vocabulary(self, symbol: str, declared: _Declared) -> None:
        """Refuse a vocabulary symbol named as a reserved generated member.

        Parameters
        ----------
        symbol : str
            An atom, binder or item constructor.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If `vocabulary_refusal` refuses the name.
        """
        reason = vocabulary_refusal(f"{declared.description} declares", symbol)
        if reason is not None:
            raise CompositionError(reason, declared.line, declared.col)

    def add_atom(self, atom: str, declared: _Declared) -> None:
        """Add an atom, refusing a second declaration of its name."""
        self.check_vocabulary(atom, declared)
        self.check_constructor_name(atom, declared)
        self.check_sorted_name(atom, declared)
        existing = self.atoms.get(atom) or self.binders.get(atom)
        if existing is None:
            self.atoms[atom] = declared
            return
        if existing.origin == declared.origin:
            return
        raise CompositionError(
            f"{self.description}: atom {atom!r} is declared by "
            f"{existing.description} (line {existing.line}) and by "
            f"{declared.description} (line {declared.line}); an atom is identified "
            "by the declaration that introduces it, so these are two atoms with "
            f"one name. Declare {atom!r} once, in a deduction signature both "
            "extend",
            declared.line,
            declared.col,
        )

    def add_binder(self, binder: str, declared: _Declared) -> None:
        """Add a binder constructor, refusing a second declaration."""
        self.check_vocabulary(binder, declared)
        self.check_constructor_name(binder, declared)
        self.check_sorted_name(binder, declared)
        existing = self.binders.get(binder) or self.atoms.get(binder)
        if existing is not None and existing.origin != declared.origin:
            raise CompositionError(
                f"{self.description}: binder {binder!r} is declared by "
                f"{existing.description} and by {declared.description}",
                declared.line,
                declared.col,
            )
        self.binders.setdefault(binder, declared)

    def check_constructor_name(self, name: str, declared: _Declared) -> None:
        """Require explicit constructors to have a distinct symbol name."""
        existing = self.item_constructors.get(name)
        if existing is not None:
            self.constructor_conflict(name, existing[1], declared)

    def constructor_conflict(
        self, name: str, existing: _Declared, declared: _Declared
    ) -> None:
        """Report both origins of an explicit constructor collision."""
        raise CompositionError(
            f"{self.description}: item constructor {name!r} has declarations in "
            f"{existing.description} (line {existing.line}) and "
            f"{declared.description} (line {declared.line})",
            declared.line,
            declared.col,
        )

    def add_layout(self, part: DeductionSignatureDecl | DeductionDecl) -> None:
        """Declare a base's sorts and constructors in the refining family.

        A refinement can repeat a declaration from its base verbatim.
        Resolve slot types in the new family before comparing them, and
        compare spellings independently of source positions.
        """
        from quivers.dsl.emit import _emit_item_slot, _emit_options

        refining = isinstance(part, DeductionDecl) and bool(part.refines)
        kind = "deduction" if isinstance(part, DeductionDecl) else "deduction signature"
        description = f"{kind} {part.name}"
        for sort in part.sorts:
            old = self.sorts.get(sort.name)
            if (
                refining
                and old
                and old.origin != part.name
                and sort.kind == "object"
                and sort.extends is None
                and not sort.options
            ):
                continue
            self.add_sort(sort, _Declared(part.name, description, sort.line, sort.col))
        for atom in part.sorted_atoms:
            existing = self.sorted.get(atom.atom)
            if (
                refining
                and existing
                and existing[1].origin != part.name
                and not existing[0].slots
                and existing[0].result == atom.sort
            ):
                continue
            self.add_sorted_atom(
                atom, _Declared(part.name, description, atom.line, atom.col)
            )
        for constructor in part.item_constructors:
            declared = _Declared(
                part.name, description, constructor.line, constructor.col
            )
            existing = self.item_constructors.get(constructor.name) or self.sorted.get(
                constructor.name
            )
            if refining and existing and existing[1].origin != part.name:
                prior = existing[0]
                resolved = self.sorted_slots(constructor, declared)
                if (
                    prior.result == resolved.result
                    and _emit_options(prior.options) == _emit_options(resolved.options)
                    and tuple(map(_emit_item_slot, prior.slots))
                    == tuple(map(_emit_item_slot, resolved.slots))
                ):
                    continue
            self.add_item_constructor(constructor, declared)

    def add_item_constructor(
        self, constructor: DeductionItemConstructor, declared: _Declared
    ) -> None:
        """Include a constructor from this deduction or an extended signature."""
        name = constructor.name
        self.check_vocabulary(name, declared)
        self.check_constructor_name(name, declared)
        self.check_sorted_name(name, declared)
        other = self.atoms.get(name) or self.binders.get(name)
        if other is not None:
            self.constructor_conflict(name, other, declared)
        constructor = self.sorted_slots(constructor, declared)
        if constructor.result == ITEM_SORT:
            self.item_constructors[name] = constructor, declared
            return
        self.check_sort(name, constructor.result, declared)
        for position, slot in enumerate(constructor.slots, 1):
            if isinstance(slot, NatSlot):
                raise CompositionError(
                    f"{self.description}: slot {position} of constructor {name!r} "
                    f"of sort {constructor.result!r} is written `Nat`; a position "
                    "is held by an item, so write `Int` for a number a term of "
                    "another sort holds",
                    declared.line,
                    declared.col,
                )
        if constructor.options:
            raise CompositionError(
                f"{self.description}: constructor {name!r} of sort "
                f"{constructor.result!r} takes no options; an item constructor "
                "states how its slots tell terms apart",
                declared.line,
                declared.col,
            )
        self.sorted[name] = constructor, declared

    # -- sorts ------------------------------------------------------------

    def add_sort(self, sort: SortDecl, declared: _Declared) -> None:
        """Add a declared sort, refusing a second declaration of its name.

        Parameters
        ----------
        sort : SortDecl
            The line of a ``sorts`` block.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If the sort is not of kind ``object`` or has options, or its name
            is taken by a type the deduction provides or by another sort.
        """
        if sort.kind != "object":
            raise CompositionError(
                f"{self.description}: sort {sort.name!r} is of kind {sort.kind!r}; "
                "a deduction declares sorts of terms, of kind 'object'",
                declared.line,
                declared.col,
            )
        if sort.extends is not None:
            raise CompositionError(
                f"{self.description}: deduction sort {sort.name!r} cannot extend a "
                "syntax sort",
                declared.line,
                declared.col,
            )
        if sort.options:
            raise CompositionError(
                f"{self.description}: sort {sort.name!r} takes no options",
                declared.line,
                declared.col,
            )
        member = PROGRAM_MEMBERS.get(sort.name)
        if member is not None and member.namespace == "type":
            raise CompositionError(
                f"{declared.description} declares the sort {sort.name!r}, which is "
                f"the name of the {member.description} `{sort.name}` a deduction "
                "provides; rename the sort",
                declared.line,
                declared.col,
            )
        existing = self.sorts.get(sort.name)
        if existing is not None:
            raise CompositionError(
                f"{self.description}: sort {sort.name!r} is declared by "
                f"{existing.description} (line {existing.line}) and by "
                f"{declared.description} (line {declared.line}); declare it once, "
                "in a deduction signature both extend",
                declared.line,
                declared.col,
            )
        self.sorts[sort.name] = declared

    def add_sorted_atom(self, atom: SortedAtom, declared: _Declared) -> None:
        """Add an atom of a declared sort, refusing a second of its name.

        Parameters
        ----------
        atom : SortedAtom
            The atom.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If the sort is not in scope or the name is taken.
        """
        if atom.sort == ITEM_SORT:
            self.add_atom(atom.atom, declared)
            return
        plain = self.atoms.get(atom.atom) or self.binders.get(atom.atom)
        if plain is not None:
            raise CompositionError(
                f"{self.description}: {atom.atom!r} is declared at sort "
                f"{ITEM_SORT!r} by {plain.description} (line {plain.line}) and at "
                f"sort {atom.sort!r} by {declared.description} (line "
                f"{declared.line}); a symbol has one declaration and one sort",
                declared.line,
                declared.col,
            )
        self.add_item_constructor(
            DeductionItemConstructor(
                name=atom.atom,
                slots=(),
                line=declared.line,
                col=declared.col,
                result=atom.sort,
            ),
            declared,
        )

    def check_sorted_name(self, name: str, declared: _Declared) -> None:
        """Refuse a symbol named like an atom or constructor of a sort.

        Parameters
        ----------
        name : str
            The symbol.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If a declared sort has a symbol of that name.
        """
        found = self.sorted.get(name)
        if found is None:
            return
        constructor, existing = found
        raise CompositionError(
            f"{self.description}: {name!r} is declared at sort "
            f"{constructor.result!r} by {existing.description} (line "
            f"{existing.line}) and again by {declared.description} (line "
            f"{declared.line}); a symbol has one declaration and one sort",
            declared.line,
            declared.col,
        )

    def visible_sorts(self, origin: str) -> tuple[str, ...]:
        """The declared sorts in scope in one part, in declaration order.

        Parameters
        ----------
        origin : str
            The signature or deduction.

        Returns
        -------
        tuple[str, ...]
            A signature's own and included sorts; for the deduction being
            composed, every sort of the composition.
        """
        closure = self.closures.get(origin)
        return tuple(
            sort
            for sort, declared in self.sorts.items()
            if closure is None or declared.origin in closure
        )

    def check_sort(self, name: str, sort: str, declared: _Declared) -> None:
        """Refuse a symbol of a sort that is not in scope where it is declared.

        Parameters
        ----------
        name : str
            The symbol.
        sort : str
            The sort written.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If the part and those it extends declare no such sort.
        """
        visible = self.visible_sorts(declared.origin)
        if sort not in visible:
            raise CompositionError(
                f"{self.description}: {name!r} is declared at sort {sort!r}, and "
                f"the sorts of {declared.description} are "
                + ", ".join((ITEM_SORT, *visible)),
                declared.line,
                declared.col,
            )

    def sorted_slots(
        self, constructor: DeductionItemConstructor, declared: _Declared
    ) -> DeductionItemConstructor:
        """A constructor whose slots of a declared sort hold its family's terms.

        Parameters
        ----------
        constructor : DeductionItemConstructor
            The constructor as written.
        declared : _Declared
            Where it is declared, which fixes the sorts its slots may name.

        Returns
        -------
        DeductionItemConstructor
            The constructor, each slot that names a declared sort typed by the
            sort's family.
        """
        families = {
            sort: QiecTypeName(name=member_name(self.owner, sort))
            for sort in self.visible_sorts(declared.origin)
        }
        if not families:
            return constructor
        return constructor.with_(
            slots=tuple(
                slot.with_(
                    type=substituted_type(
                        slot.type,
                        families,
                        {(bare.line, bare.col): bare.name for bare in slot.bare_names},
                    ),
                    bare_names=(),
                )
                if isinstance(slot, DataSlot)
                else slot
                for slot in constructor.slots
            )
        )

    def sort_families(self) -> tuple[QiecFamilyDecl, ...]:
        """The family of each declared sort, as the deduction declares it.

        Returns
        -------
        tuple[QiecFamilyDecl, ...]
            One family ``G.Mode`` per sort in declaration order. Its
            constructors are the sort's atoms and declared constructors,
            ``G.Star``, and a slot written ``Item`` is a field of the
            deduction's own item family.
        """
        families: list[QiecFamilyDecl] = []
        for sort, declared in self.sorts.items():
            family = member_name(self.owner, sort)
            families.append(
                QiecFamilyDecl(
                    name=family,
                    result_kind=QiecTypeKind(),
                    constructors=tuple(
                        QiecFamilyConstructor(
                            name=member_name(self.owner, name),
                            arguments=tuple(
                                slot.type
                                if isinstance(slot, DataSlot)
                                else QiecTypeName(
                                    name=member_name(self.owner, ITEM_SORT)
                                )
                                for slot in constructor.slots
                            ),
                            result=QiecTypeName(name=family),
                            line=placed.line,
                            col=placed.col,
                        )
                        for name, (constructor, placed) in self.sorted.items()
                        if constructor.result == sort
                    ),
                    line=declared.line,
                    col=declared.col,
                )
            )
        return tuple(families)

    def data(self) -> DataFamilies:
        """The families a data slot of the composition may name.

        Returns
        -------
        DataFamilies
            The program's families and those of the declared sorts, whose
            fields may hold the deduction's items.
        """
        return self.families.with_(
            families=(*self.families.families, *self.sort_families()),
            item=member_name(self.owner, ITEM_SORT),
        )

    # -- rules ------------------------------------------------------------

    def add_rule(self, rule: SequentRule, declared: _Declared) -> None:
        """Add a rule or schema, refusing a second rule of its name."""
        existing = self.rules.get(rule.name)
        if existing is not None:
            if existing[1].origin == declared.origin:
                return
            raise CompositionError(
                f"{self.description}: rule {rule.name!r} is declared by "
                f"{existing[1].description} (line {existing[0].line}) and by "
                f"{declared.description} (line {rule.line}); rename one of them",
                rule.line,
                rule.col,
            )
        self.rules[rule.name] = (rule, declared)

    def add_part[P: (LexicalRuleDecl, CategorySetDecl, LexicalTemplate)](
        self,
        table: dict[str, tuple[P, _Declared]],
        what: str,
        name: str,
        part: P,
        declared: _Declared,
    ) -> None:
        """Add a lexical rule, category set or template, refusing a second of its name.

        A signature reached along two paths is included once (`extend`), so
        a second part of one name is a second declaration, of the same
        origin or another.

        Parameters
        ----------
        table : dict
            The parts of its kind gathered so far, by name.
        what : str
            The kind, for the refusal.
        name : str
            The part's name.
        part : LexicalRuleDecl or CategorySetDecl or LexicalTemplate
            The part.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If a part of its kind and name is already declared.
        """
        existing = table.get(name)
        if existing is not None:
            raise CompositionError(
                f"{self.description}: {what} {name!r} is declared by "
                f"{existing[1].description} (line {existing[1].line}) and by "
                f"{declared.description} (line {declared.line}); rename one of them",
                declared.line,
                declared.col,
            )
        table[name] = (part, declared)

    def add_semantics(self, semantics: SemanticsDecl, declared: _Declared) -> None:
        """Add a ``semantics`` block, refusing a second of another origin.

        Parameters
        ----------
        semantics : SemanticsDecl
            The block.
        declared : _Declared
            Where it is declared.

        Raises
        ------
        CompositionError
            If another declaration already gives the semantic types, since
            a deduction's categories have one semantic type each.
        """
        if self.semantics is not None:
            raise CompositionError(
                f"{self.description}: the semantic types of its categories are "
                f"declared by {self.semantics[1].description} (line "
                f"{self.semantics[1].line}) and by {declared.description} (line "
                f"{declared.line}); a deduction has one semantics block",
                declared.line,
                declared.col,
            )
        self.semantics = (semantics, declared)

    def add_lexical_parts(
        self,
        part: DeductionDecl | DeductionSignatureDecl,
        origin: str,
        description: str,
    ) -> None:
        """Add the lexical declarations of a signature or of the deduction composed.

        Parameters
        ----------
        part : DeductionDecl or DeductionSignatureDecl
            The declaration.
        origin : str
            Its name.
        description : str
            Its description, for refusals.

        Raises
        ------
        CompositionError
            If a lexical rule, category set or template is named like one
            of another origin, or two origins give semantics.
        """
        for lexical_rule in part.lexical_rules:
            self.add_part(
                self.lexical_rules,
                "lexical rule",
                lexical_rule.name,
                lexical_rule,
                _Declared(origin, description, lexical_rule.line, lexical_rule.col),
            )
        for category_set in part.category_sets:
            self.add_part(
                self.category_sets,
                "category set",
                category_set.name,
                category_set,
                _Declared(origin, description, category_set.line, category_set.col),
            )
        for template in part.templates:
            self.add_part(
                self.templates,
                "template",
                template.name,
                template,
                _Declared(origin, description, template.line, template.col),
            )
        if part.semantics is not None:
            self.add_semantics(
                part.semantics,
                _Declared(origin, description, part.semantics.line, part.semantics.col),
            )
        for featured in part.features:
            self.features.setdefault(featured.atom, featured)

    def composed_lexical_rules(self) -> tuple[LexicalRuleDecl, ...]:
        """The lexical rules of the composition, hygienic and weighed.

        Returns
        -------
        tuple of LexicalRuleDecl
            Each lexical rule, its variables renamed apart from the
            composed deduction's symbols (`_hygienic_lexical_rule`), and
            ``learnable`` when an ``extends`` entry weighs its signature.

        Raises
        ------
        CompositionError
            If two ``extends`` entries weigh a lexical rule differently,
            or its signature already weighs it.
        """
        composed = self.symbols()
        found: list[LexicalRuleDecl] = []
        for rule, declared in self.lexical_rules.values():
            rule = _hygienic_lexical_rule(rule, self.visible(declared.origin), composed)
            if self.weight_mode(
                "lexical rule", rule.name, declared.origin, rule.options
            ):
                rule = rule.with_(
                    options=(
                        *rule.options,
                        OptionEntry(key="learnable", value=OptionFlag()),
                    )
                )
            found.append(rule)
        return tuple(found)

    def composed_semantics(self) -> SemanticsDecl | None:
        """The semantics block of the composition, its clauses hygienic.

        Returns
        -------
        SemanticsDecl or None
            The block, each clause's pattern variables renamed apart from
            the composed deduction's symbols, or None when no part gives
            one.
        """
        if self.semantics is None:
            return None
        semantics, declared = self.semantics
        visible = self.visible(declared.origin)
        composed = self.symbols()
        return semantics.with_(
            clauses=tuple(
                _hygienic_clause(clause, visible, composed)
                for clause in semantics.clauses
            )
        )

    def symbols(self) -> frozenset[str]:
        """The atoms, binders and constructors of the composition, of every sort.

        Returns
        -------
        frozenset of str
            Every symbol.
        """
        return (
            frozenset(self.atoms)
            | frozenset(self.binders)
            | frozenset(self.item_constructors)
            | frozenset(self.sorted)
        )

    # -- signatures -------------------------------------------------------

    def extend(self, extension: DeductionExtension, path: tuple[str, ...]) -> None:
        """Include a signature and every signature it extends.

        Parameters
        ----------
        extension : DeductionExtension
            The ``extends`` entry.
        path : tuple[str, ...]
            The signatures being included, to refuse a cycle.

        Raises
        ------
        CompositionError
            If the name is no deduction signature or the signatures extend
            one another in a cycle.
        """
        name = extension.name
        view = self.views.get(name)
        if view is not None:
            self.extend_view(view, extension, path[-1] if path else None)
            return
        if name in path:
            cycle = " -> ".join((*path[path.index(name) :], name))
            raise CompositionError(
                f"deduction signatures extend one another in a cycle: {cycle}",
                extension.line,
                extension.col,
            )
        signature = self.signatures.get(name)
        if signature is None:
            what = (
                "is a deduction; only a deduction signature can be extended, so "
                "declare the shared atoms and rules in a `deduction signature`"
                if name in self.deductions
                else "names no deduction signature in scope"
            )
            raise CompositionError(
                f"{self.description}: `extends {name}` {what}",
                extension.line,
                extension.col,
            )
        if extension.constraints:
            writer = path[-1] if path else self.owner
            self.restrictions.setdefault(name, []).extend(
                (constraint, writer) for constraint in extension.constraints
            )
        if extension.weights != "unweighted":
            if path:
                raise CompositionError(
                    f"deduction signature {path[-1]}: `extends {name} "
                    f"{extension.weights}` weighs a library's rules; a weight mode "
                    "belongs to a deduction extending the signature, which owns "
                    "the weights",
                    extension.line,
                    extension.col,
                )
            self.weights.setdefault(name, []).append(extension)
        if name in self.included:
            return
        for inner in signature.extends:
            self.extend(inner, (*path, name))
        self.closures[name] = frozenset({name}).union(
            *(
                self.closures[inner.name]
                for inner in signature.extends
                if inner.name not in self.views
            )
        )
        description = f"deduction signature {name}"
        for sort in signature.sorts:
            self.add_sort(sort, _Declared(name, description, sort.line, sort.col))
        for atom in signature.atoms:
            self.add_atom(
                atom, _Declared(name, description, signature.line, signature.col)
            )
        for sorted_atom in signature.sorted_atoms:
            self.add_sorted_atom(
                sorted_atom,
                _Declared(name, description, sorted_atom.line, sorted_atom.col),
            )
        for binder in signature.binders:
            self.add_binder(
                binder, _Declared(name, description, signature.line, signature.col)
            )
        for constructor in signature.item_constructors:
            self.add_item_constructor(
                constructor,
                _Declared(name, description, constructor.line, constructor.col),
            )
        for rule in signature.rules:
            self.add_rule(rule, _Declared(name, description, rule.line, rule.col))
        self.add_lexical_parts(signature, name, description)
        self.opened.extend(signature.opened)
        self.assertions.extend(item.with_(origin=name) for item in signature.assertions)
        self.instantiations.extend((item, name) for item in signature.instantiations)
        self.included.append(name)
        self.add_formers(signature.formers, name)
        self._check_heads(signature, name)

    def extend_view(
        self, view: ViewDecl, extension: DeductionExtension, owner: str | None
    ) -> None:
        """Take the equations of a view's domain as structural laws.

        A view is one part of the deduction or signature whose ``extends``
        line names it: every deduction including that signature is taken
        modulo its laws. A view reached along several paths is taken once,
        since its laws are identified by the view that states them.

        Parameters
        ----------
        view : ViewDecl
            A view whose codomain is a deduction signature.
        extension : DeductionExtension
            The ``extends`` entry naming it.
        owner : str or None
            The signature whose ``extends`` line names it, or None for the
            deduction being composed.

        Raises
        ------
        CompositionError
            If the entry restricts or weighs the view, which has no rules.
        """
        if extension.constraints or extension.weights != "unweighted":
            raise CompositionError(
                f"{self.description}: `extends {view.name}` names a view, whose "
                "equations become structural laws; a law has no rule schema to "
                "restrict and no weight",
                extension.line,
                extension.col,
            )
        if all(item.name != view.name for item, _, _ in self.structural):
            self.structural.append((view, extension, owner))
            self.opened.extend(view.opened)

    def structure(self) -> tuple[DeductionStructure, ...]:
        """The structural laws of every view the composition extends.

        Returns
        -------
        tuple of DeductionStructure
            One per view, in the order the views are first extended.

        Raises
        ------
        CompositionError
            If a view's codomain is not extended, the view is refused
            (`quivers.dsl.deduction_structure.read_structural_view`), or a rule
            and a selected law share a name.
        """
        structures: list[DeductionStructure] = []
        symbols = (*self.atoms, *self.binders, *self.item_constructors, *self.sorted)
        for view, extension, owner in self.structural:
            # A signature is composed on its own first (`_check_signature`),
            # so its views' codomains are checked against its own closure.
            if view.codomain not in self.closures:
                taker = (
                    f"deduction signature {owner}"
                    if owner is not None
                    else self.description
                )
                raise CompositionError(
                    f"{taker}: `extends {view.name}` takes laws on the "
                    f"items of {view.codomain!r}, which it does not extend; add "
                    f"`extends {view.codomain}`",
                    extension.line,
                    extension.col,
                )
            try:
                structures.append(
                    read_structural_view(
                        view,
                        self.domains(view),
                        self.atoms_of(view.codomain),
                        symbols,
                    )
                )
            except StructureError as error:
                raise CompositionError(error.message, error.line, error.col) from error
        try:
            merge_structures(structures)
        except StructureError as error:
            raise CompositionError(error.message, error.line, error.col) from error
        for structure, (_, extension, _) in zip(
            structures, self.structural, strict=True
        ):
            for law in structure.laws:
                if law.local in self.rules:
                    rule = self.rules[law.local][1]
                    raise CompositionError(
                        f"{self.description}: rule {law.local!r}, declared by "
                        f"{rule.description} (line {rule.line}), and the structural "
                        f"law {law.name!r} of view {structure.view!r} share a name; "
                        "an interpretation's `rule` clauses name both the rules "
                        "and the structural laws, so rename the rule",
                        extension.line,
                        extension.col,
                    )
        return tuple(structures)

    def visible(self, origin: str) -> frozenset[str]:
        """The atoms and binders in scope where a rule of one part is written.

        Parameters
        ----------
        origin : str
            The signature or deduction declaring the rule.

        Returns
        -------
        frozenset[str]
            A signature's own and included symbols; for the deduction
            being composed, every symbol of the composition.
        """
        if origin in self.closures:
            return self.atoms_of(origin)
        return (
            frozenset(self.atoms)
            | frozenset(self.binders)
            | frozenset(self.item_constructors)
            | frozenset(self.sorted)
        )

    def add_formers(self, blocks: tuple[DeductionFormers, ...], origin: str) -> None:
        """Check totality and the names of clauses, including unused ones.

        Parameters
        ----------
        blocks : tuple[DeductionFormers, ...]
            The interpretations this part declares.
        origin : str
            The module-qualified part that gives the clauses their scope.

        Raises
        ------
        CompositionError
            If an index value has no unique interpretation, a term has
            unbound names, or two parts give a value different images.
        """
        for block in blocks:
            index = self.index_sorts.get(block.sort)
            if index is None or any(ctor.arguments for ctor in index.constructors):
                raise CompositionError(
                    f"`formers {block.sort}` requires a finite index sort",
                    block.line,
                    block.col,
                )
            constants = self.constants(
                origin, _Declared(origin, self.description, block.line, block.col), None
            )
            values = {split_module(ctor.name)[1] for ctor in index.constructors}
            clauses: dict[str, FormerClause] = {}
            for clause in block.clauses:
                value = clause.constructor
                if value not in values or value in clauses:
                    problem = "repeats" if value in clauses else "has no value"
                    raise CompositionError(
                        f"`formers {block.sort}` {problem} {value!r}",
                        clause.line,
                        clause.col,
                    )
                holes = frozenset(clause.parameters)
                if len(holes) != len(clause.parameters):
                    raise CompositionError(
                        f"former {value!r} repeats a parameter", clause.line, clause.col
                    )
                pending = [clause.body]
                while pending:
                    term = pending.pop()
                    if isinstance(term, TypeName):
                        label = term.name
                        if label in holes or label.isdigit():
                            continue
                    elif isinstance(term, ObjectText):
                        continue
                    elif isinstance(term, ObjectEffectApply):
                        label = term.effect
                        pending.extend(term.args)
                    else:
                        raise CompositionError(
                            f"former {value!r} requires a constructor term with named holes",
                            clause.line,
                            clause.col,
                        )
                    if label not in constants:
                        raise CompositionError(
                            f"former {value!r} names {label!r}, which is neither a parameter "
                            "nor a constructor in scope",
                            clause.line,
                            clause.col,
                        )
                clauses[value] = clause
            if missing := values - clauses.keys():
                raise CompositionError(
                    f"`formers {block.sort}` has no clause for {', '.join(sorted(missing))}",
                    block.line,
                    block.col,
                )
            earlier = self.formers.setdefault(block.sort, clauses)
            for value, clause in clauses.items():
                previous = earlier[value]
                if previous.parameters != clause.parameters or (
                    _emit_object_expr(previous.body) != _emit_object_expr(clause.body)
                ):
                    raise CompositionError(
                        f"former {value!r} differs from its clause on line {previous.line}",
                        clause.line,
                        clause.col,
                    )

    def constants(
        self, origin: str, declared: _Declared, schema: SequentRule | None
    ) -> dict[str, tuple[str, ...]]:
        """The names a constraint on a schema reads as constants.

        Parameters
        ----------
        origin : str
            The signature or deduction whose text writes the constraint.
        declared : _Declared
            Where the schema is written.
        schema : SequentRule or None
            A schema may read data through views. A former has no views.

        Returns
        -------
        dict[str, tuple[str, ...]]
            Each name with the spelling that names the same symbol where the
            schema is written: a symbol in scope at the constraint
            (`visible`), and each constructor of the data the item
            constructors in scope there hold. A name several types give a
            constructor has a spelling for each.

        Raises
        ------
        CompositionError
            If a slot's data type is not first-order data.
        """
        visible = self.visible(origin)
        module = split_module(origin)[0]
        try:
            data = data_constructors(
                self.data(),
                tuple(
                    constructor
                    for name, (constructor, _) in self.item_constructors.items()
                    if name in visible
                ),
                module,
                tuple(dict.fromkeys(schema.readable)) if schema is not None else (),
                (schema.line, schema.col)
                if schema is not None
                else (declared.line, declared.col),
                reader=split_module(declared.origin)[0],
            )
        except DataTypeError as error:
            raise CompositionError(str(error), error.line, error.col) from error
        opened = {
            item.name: data[item.reference]
            for item in self.opened
            if split_module(item.origin)[0] == module and item.reference in data
        }
        return {**data, **opened, **{name: (name,) for name in visible}}

    def atoms_of(self, signature: str) -> frozenset[str]:
        """The atoms and binders a signature declares or includes."""
        closure = self.closures.get(signature, frozenset({signature}))
        return frozenset(
            symbol
            for symbol, declared in (
                *self.atoms.items(),
                *self.binders.items(),
                *((name, item[1]) for name, item in self.item_constructors.items()),
                *((name, item[1]) for name, item in self.sorted.items()),
            )
            if declared.origin in closure
        )

    def _check_heads(self, signature: DeductionSignatureDecl, name: str) -> None:
        """Refuse a signature rule applying a symbol the signature lacks.

        A rule may apply the atoms, binders and item constructors of the
        signature and of those it extends, the constructors of the data
        their item constructors' slots hold, and those of the codomains of
        the views the rule reads such data through; a deduction that
        extends the signature types each data pattern by its slot. A
        conclusion's arguments may also call the program's computations, and
        such a call may apply every constructor of the program's families,
        since what it reads is no slot's.

        Parameters
        ----------
        signature : DeductionSignatureDecl
            The signature.
        name : str
            Its name.

        Raises
        ------
        CompositionError
            If a rule applies any other symbol, or a slot's data type is not
            first-order data.
        """
        closure = self.closures.get(name, frozenset({name}))
        try:
            data = data_constructors(
                self.data(),
                tuple(
                    constructor
                    for constructor, declared in self.item_constructors.values()
                    if declared.origin in closure
                ),
                split_module(name)[0],
                tuple(
                    dict.fromkeys(
                        view for rule in signature.rules for view in rule.readable
                    )
                ),
                (signature.line, signature.col),
            )
        except DataTypeError as error:
            raise CompositionError(str(error), error.line, error.col) from error
        atoms = self.atoms_of(name) | data.keys()
        # a bare label an open reads as one of the data constructors
        opened = {item.name for item in signature.opened if item.reference in data}
        called = self.computations | {
            item.name
            for item in signature.opened
            if item.reference in self.computations
        }
        module = split_module(name)[0]
        # what the signature's module declares is written bare there
        called |= {
            local
            for owner, local in map(split_module, self.computations)
            if owner == module
        }
        constructed = {
            spelling
            for family in self.data().families
            for constructor in family.constructors
            for spelling in constructor_spellings(constructor.name, family.name, module)
        }
        constructed |= {
            item.name for item in signature.opened if item.reference in constructed
        }
        for rule in signature.rules:
            parameters = {binder.name for binder in schema_parameters(rule)}
            for pattern, computes in (
                *((premise, False) for premise in rule.premises),
                (rule.conclusion, True),
            ):
                for place, (head, line, col, read) in enumerate(
                    _heads(pattern, called if computes else frozenset())
                ):
                    if head in atoms or head in opened or head in parameters:
                        continue
                    if computes and place and head in called:
                        continue
                    if read and head in constructed:
                        continue
                    raise CompositionError(
                        f"deduction signature {name}: rule {rule.name!r} applies "
                        f"{head!r}, which is no atom of {name} or of a signature "
                        "it extends",
                        line or rule.line,
                        col or rule.col,
                    )

    # -- lexicon modules --------------------------------------------------

    def take_lexicon(self, reference: LexiconReference) -> None:
        """Take a lexicon module's atoms and entries.

        An entry of a module the deduction weighs (``lexicon L shared`` or
        ``lexicon L per instance``) learns a weight owned by the deduction:
        a polymorphic entry one across its instances when shared, one per
        instance otherwise.

        Parameters
        ----------
        reference : LexiconReference
            The ``lexicon`` entry.

        Raises
        ------
        CompositionError
            If the module is unknown, typed against a signature the
            deduction does not extend, an entry's category uses an atom
            its signature lacks, or a weighed module's entry already
            declares a weight.
        """
        name, line, col = reference.name, reference.line, reference.col
        lexicon = self.lexicons.get(name)
        if lexicon is None:
            raise CompositionError(
                f"{self.description}: `lexicon {name}` names no lexicon module in "
                "scope",
                line,
                col,
            )
        if lexicon.signature not in self.signatures:
            raise CompositionError(
                f"lexicon {name} is typed against {lexicon.signature!r}, which is "
                "no deduction signature in scope",
                lexicon.line,
                lexicon.col,
            )
        if lexicon.signature not in self.included:
            raise CompositionError(
                f"{self.description}: lexicon {name} is typed against deduction "
                f"signature {lexicon.signature}, which it does not extend; add "
                f"`extends {lexicon.signature}`",
                line,
                col,
            )
        allowed = self.atoms_of(lexicon.signature)
        description = f"lexicon module {name}"
        for atom in lexicon.atoms:
            self.add_atom(atom, _Declared(name, description, lexicon.line, lexicon.col))
        self.closures[name] = self.closures[lexicon.signature] | {name}
        for sorted_atom in lexicon.sorted_atoms:
            self.add_sorted_atom(
                sorted_atom,
                _Declared(name, description, sorted_atom.line, sorted_atom.col),
            )
        for entry in lexicon.entries:
            for atom in _category_atoms(entry):
                if atom in allowed:
                    continue
                words = ", ".join(repr(word) for word in entry.words)
                raise CompositionError(
                    f"lexicon {name}: the entry for {words} uses {atom!r} in its "
                    f"category, which is no atom of deduction signature "
                    f"{lexicon.signature} (the signature the lexicon is typed "
                    "against)",
                    entry.line,
                    entry.col,
                )
            self.entries.append(_weighed_entry(entry, reference))

    # -- schemata ---------------------------------------------------------

    def instantiated(
        self, own: Iterable[tuple[RuleInstantiation, str]]
    ) -> list[tuple[SequentRule, str]]:
        """Every rule of the composition with its schemata instantiated.

        Parameters
        ----------
        own : Iterable[tuple[RuleInstantiation, str]]
            The owner's own ``rules`` entries and their origin.

        Returns
        -------
        list[tuple[SequentRule, str]]
            Each rule with no parameters and its origin, in declaration
            order; a schema's instances follow the plain rules declared
            before it.

        Raises
        ------
        CompositionError
            If an instantiation names no schema, an instance repeats
            another instance or the name of a rule, or a schema is
            ill-formed.
        """
        schemata = {
            name: (rule, declared)
            for name, (rule, declared) in self.rules.items()
            if is_schema(rule)
        }
        produced: dict[str, list[SequentRule]] = {}
        # The symbols a constraint writes into an instance, which need not be
        # in scope where the schema is written.
        named: dict[str, frozenset[str]] = {}
        for instantiation, writer in (*self.instantiations, *own):
            entry = schemata.get(instantiation.schema)
            if entry is None:
                what = (
                    "is a rule with no parameters"
                    if instantiation.schema in self.rules
                    else "names no rule schema in scope"
                )
                raise CompositionError(
                    f"{self.description}: `rules {instantiation.schema}` {what}",
                    instantiation.line,
                    instantiation.col,
                )
            schema, declared = entry
            restrictions = tuple(
                (constraint, self.constants(restricting, declared, schema))
                for signature, constraints in self.restrictions.items()
                if declared.origin in self.closures.get(signature, frozenset())
                for constraint, restricting in constraints
            )
            try:
                for instance, symbols in _instances(
                    schema,
                    instantiation,
                    self.constants(writer, declared, schema),
                    restrictions,
                    frozenset(self.constants(declared.origin, declared, schema)),
                    self.index_sorts,
                    self.formers,
                ):
                    produced.setdefault(schema.name, []).append(instance)
                    named[instance.name] = (
                        named.get(instance.name, frozenset()) | symbols
                    )
            except SchemaError as error:
                raise CompositionError(str(error), error.line, error.col) from error
        rules: list[tuple[SequentRule, str, frozenset[str]]] = []
        names: dict[str, str] = {}
        for name, (rule, declared) in self.rules.items():
            instances = produced.get(name, []) if is_schema(rule) else [rule]
            seen: dict[str, SequentRule] = {}
            for instance in instances:
                if instance.name in names:
                    raise CompositionError(
                        f"{self.description}: the instance {instance.name!r} of "
                        f"schema {name!r} has the name of another rule; rename the "
                        "schema or that rule",
                        instance.line,
                        instance.col,
                    )
                visible = self.visible(declared.origin) | named.get(
                    instance.name, frozenset()
                )
                if is_schema(rule):
                    shape = canonical_rule(instance, visible)
                    twin = seen.get(shape)
                    if twin is not None:
                        raise CompositionError(
                            f"{self.description}: instances {twin.name!r} and "
                            f"{instance.name!r} of schema {name!r} are the same rule "
                            f"({shape}), which would count every derivation by it "
                            "twice; exclude one with a constraint",
                            instance.line,
                            instance.col,
                        )
                    seen[shape] = instance
                names[instance.name] = declared.origin
                instance = self._weighed(instance, rule, declared.origin)
                self._check_shared(instance)
                rules.append((instance, declared.origin, visible))
        composed = self.symbols()
        return [
            (_hygienic(rule, visible, composed), origin)
            for rule, origin, visible in rules
        ]

    def _weighed(
        self, instance: SequentRule, rule: SequentRule, origin: str
    ) -> SequentRule:
        """A rule or schema instance weighed as the deduction's ``extends`` says.

        ``shared`` gives a rule one learned weight, the family
        ``[origin,rule]`` (a key no written family spells), which every
        binding and every instance of a schema reads; ``per instance``
        makes each instance ``learnable``, with weights of its own. Either is owned by the composed deduction, so two
        deductions extending one signature learn apart.

        Parameters
        ----------
        instance : SequentRule
            The rule, or one instance of the schema.
        rule : SequentRule
            The rule or schema as its signature declares it.
        origin : str
            The declaring signature or deduction.

        Returns
        -------
        SequentRule
            The instance with its weight options.

        Raises
        ------
        CompositionError
            If two ``extends`` entries reaching the rule weigh it
            differently, or the signature already gives it a weight.
        """
        mode = self.weight_mode("rule", rule.name, origin, rule.options)
        if mode is None:
            return instance
        options = [OptionEntry(key="learnable", value=OptionFlag())]
        if mode == "shared":
            options.append(
                OptionEntry(
                    key="shared", value=OptionName(value=f"[{origin},{rule.name}]")
                )
            )
        return instance.with_(options=(*instance.options, *options))

    def weight_mode(
        self,
        what: str,
        name: str,
        origin: str,
        options: tuple[OptionEntry, ...],
    ) -> WeightMode | None:
        """The weight mode the deduction's ``extends`` entries give a part.

        Parameters
        ----------
        what : str
            The part's kind, for the refusals.
        name : str
            The part's name.
        origin : str
            The declaring signature or deduction.
        options : tuple of OptionEntry
            The options its declaration writes.

        Returns
        -------
        WeightMode or None
            ``shared`` or ``per instance``, or None when no entry
            reaching its origin weighs it.

        Raises
        ------
        CompositionError
            If two ``extends`` entries reaching the part weigh it
            differently, or its declaration already gives it a weight.
        """
        modes: dict[WeightMode, DeductionExtension] = {
            extension.weights: extension
            for signature, extensions in self.weights.items()
            if origin in self.closures.get(signature, frozenset())
            for extension in extensions
        }
        if not modes:
            return None
        if len(modes) > 1:
            shared, apart = modes["shared"], modes["per instance"]
            raise CompositionError(
                f"{self.description}: {what} {name!r} of {origin} is weighed "
                f"shared by `extends {shared.name} shared` and per instance by "
                f"`extends {apart.name} per instance`; give it one weight mode",
                apart.line,
                apart.col,
            )
        ((mode, extension),) = modes.items()
        if any(entry.key in _WEIGHT_OPTIONS for entry in options):
            raise CompositionError(
                f"{self.description}: `extends {extension.name} {mode}` weighs {what} "
                f"{name!r}, which {origin} already weighs; a library's rules "
                "are unweighted and the deduction extending it chooses",
                extension.line,
                extension.col,
            )
        return mode

    def _check_shared(self, rule: SequentRule) -> None:
        """Refuse a malformed ``shared`` pragma, or one with a parent."""
        try:
            key = shared_weight_key(rule)
        except SchemaError as error:
            raise CompositionError(str(error), error.line, error.col) from error
        if key is not None and any(entry.key == "parent" for entry in rule.options):
            raise CompositionError(
                f"{self.description}: rule {rule.name!r} reads the shared weight "
                f"{key} and names a parent rule; a shared weight is the rule's "
                "whole learned weight, so drop one of the two",
                rule.line,
                rule.col,
            )


_WEIGHT_OPTIONS = frozenset({"learnable", "shared", "parent", "per_instance"})
"""The options by which a rule or an entry declares its own weight."""


def _weighed_entry(entry: LexiconEntry, reference: LexiconReference) -> LexiconEntry:
    """A lexicon module's entry weighed as the deduction's ``lexicon`` entry says.

    Parameters
    ----------
    entry : LexiconEntry
        The entry as the module declares it.
    reference : LexiconReference
        The deduction's ``lexicon`` entry for the module.

    Returns
    -------
    LexiconEntry
        The entry, ``learnable`` when weighed and also ``per_instance``
        when each instance of a polymorphic entry learns apart.

    Raises
    ------
    CompositionError
        If the module already weighs the entry.
    """
    if reference.weights == "unweighted":
        return entry
    if any(option.key in _WEIGHT_OPTIONS for option in entry.options):
        words = ", ".join(repr(word) for word in entry.words)
        raise CompositionError(
            f"`lexicon {reference.name} {reference.weights}` weighs the entry for "
            f"{words}, which lexicon {reference.name} already weighs; a library's "
            "entries are unweighted and the deduction taking them chooses",
            reference.line,
            reference.col,
        )
    options = [OptionEntry(key="learnable", value=OptionFlag())]
    if reference.weights == "per instance":
        options.append(OptionEntry(key="per_instance", value=OptionFlag()))
    return entry.with_(options=(*entry.options, *options))


def _schema_variables(
    rule: SequentRule, visible: frozenset[str]
) -> Callable[[str], bool]:
    """Which names are pattern variables of some instance of a schema.

    Parameters
    ----------
    rule : SequentRule
        The schema.
    visible : frozenset[str]
        The symbols in scope where it is written.

    Returns
    -------
    Callable[[str], bool]
        Whether a name is one: an identifier of the patterns that is no
        symbol, parameter or bound name, or a name ``Z_1`` of a sequence.
    """
    parameters = {binder.name for binder in schema_parameters(rule)}
    plain = frozenset(_pattern_variables(rule, visible)) - parameters
    sequences = {
        spine.argument
        for pattern in (*rule.premises, rule.conclusion)
        for spine in spines(pattern)
    }

    def known(name: str) -> bool:
        sequence, _, position = name.rpartition("_")
        return name in plain or position.isdigit() and sequence in sequences

    return known


def _schema_names(rule: SequentRule, visible: frozenset[str]) -> Callable[[str], bool]:
    """Which names a constraint may restrict a schema by.

    Parameters
    ----------
    rule : SequentRule
        The schema.
    visible : frozenset[str]
        The symbols in scope where it is written.

    Returns
    -------
    Callable[[str], bool]
        Whether a name is a parameter or a pattern variable of the schema.
    """
    parameters = {binder.name for binder in schema_parameters(rule)}
    variable = _schema_variables(rule, visible)
    return lambda name: name in parameters or variable(name)


def _pattern_variables(rule: SequentRule, visible: frozenset[str]) -> tuple[str, ...]:
    """The variables a rule's patterns match, in the order they bind.

    Parameters
    ----------
    rule : SequentRule
        The rule.
    visible : frozenset[str]
        The symbols in scope where it is written.

    Returns
    -------
    tuple[str, ...]
        Each variable once; a name a scope binds is none.
    """
    found: dict[str, None] = {}
    bound: set[str] = set()

    def visit(pattern: ObjectExpr) -> None:
        if isinstance(pattern, TypeName):
            found.setdefault(pattern.name)
        elif isinstance(pattern, ObjectOffset):
            found.setdefault(pattern.variable)
        elif isinstance(pattern, ObjectFeatures):
            found.setdefault(pattern.atom)
        elif isinstance(pattern, ObjectScope):
            bound.update(pattern.names)
        for part in _parts(pattern):
            visit(part)

    for pattern in (*rule.premises, rule.conclusion):
        visit(pattern)
    return tuple(
        name
        for name in found
        if name not in visible and name not in bound and not name.isdigit()
    )


def _instances(
    schema: SequentRule,
    instantiation: RuleInstantiation,
    constants: Mapping[str, tuple[str, ...]],
    restrictions: tuple[tuple[SchemaConstraint, Mapping[str, tuple[str, ...]]], ...],
    visible: frozenset[str],
    sorts: Mapping[str, QiecIndexDecl],
    formers: Mapping[str, Mapping[str, FormerClause]],
) -> Iterator[tuple[SequentRule, frozenset[str]]]:
    """The instances of a schema that a ``rules`` line admits.

    An assignment of the parameters that the constraints on parameters
    admit gives one instance for each way to satisfy the constraints on
    terms (`quivers.dsl.schema_restrictions`), with the most general terms
    that do so substituted for the variables.

    Parameters
    ----------
    schema : SequentRule
        The schema.
    instantiation : RuleInstantiation
        The ``rules`` line.
    constants : Mapping[str, tuple[str, ...]]
        The names it reads as constants, with their spellings in an instance.
    restrictions : tuple of SchemaConstraint and Mapping[str, tuple[str, ...]]
        The constraints an ``extends S[...]`` puts on the schema's
        signature, each with the names it reads as constants. One
        applies only when the schema has every parameter and variable it
        mentions.
    visible : frozenset[str]
        The symbols in scope where the schema is written.
    sorts : Mapping[str, QiecIndexDecl]
        The module's index sorts.
    formers : Mapping[str, Mapping[str, FormerClause]]
        The term each interpreted index value denotes in a pattern.

    Yields
    ------
    tuple of SequentRule and frozenset[str]
        An instance, and the symbols the constraints write into it.

    Raises
    ------
    SchemaError
        If a constraint is ill-formed, a constraint replaces a variable no
        term can, or two ways to satisfy the constraints have a common
        instance.
    """
    values = index_values(sorts)
    parameters = schema_parameters(schema)
    names = frozenset(binder.name for binder in parameters)
    known = _schema_variables(schema, visible)
    where = (instantiation.schema, instantiation.line, instantiation.col)
    written = [(constraint, constants) for constraint in instantiation.constraints]
    if instantiation.condition is not None:
        written.append(
            (
                SchemaCondition(
                    condition=instantiation.condition,
                    line=getattr(instantiation.condition, "line", 0),
                    col=getattr(instantiation.condition, "col", 0),
                ),
                constants,
            )
        )
    on_parameters: list[SchemaConstraint] = []
    on_terms: list[tuple[SchemaCondition, Mapping[str, tuple[str, ...]]]] = []
    for constraint, scope in (
        *written,
        *(
            (constraint, scope)
            for constraint, scope in restrictions
            if all(
                name in names or name in values or name in scope or known(name)
                for name in constraint_names(constraint)
            )
            and any(
                name in names or known(name) for name in constraint_names(constraint)
            )
        ),
    ):
        if not isinstance(constraint, SchemaCondition):
            on_parameters.append(constraint)
            continue
        for conjunct in conjuncts(constraint.condition):
            part = constraint.with_(condition=conjunct)
            if compares_terms(conjunct, known):
                on_terms.append((part, scope))
            else:
                on_parameters.append(part)
    admitted = instantiation.with_(constraints=tuple(on_parameters), condition=None)
    for assignment in assignments(schema, admitted, sorts):
        instance = instantiate(schema, assignment, formers)
        if not on_terms:
            yield instance, frozenset()
            continue
        environment = {
            binder.name: value
            for binder, value in zip(parameters, assignment, strict=True)
        }
        variables = _pattern_variables(instance, visible)
        base = TermScope(
            variables=variables,
            sequences=_sequence_lengths(schema, environment),
            fixed=_fixed_variables(instance, variables),
        )
        alternatives: tuple[Alternative, ...] = ((),)
        for constraint, scope in on_terms:
            location = (where[0], *constraint_location(constraint, *where[1:]))
            branches = restricted(
                constraint.condition,
                environment,
                values,
                base.with_(constants=dict(scope)),
                location,
            )
            alternatives = tuple(
                (*one, *other) for one in alternatives for other in branches
            )
        solved: list[tuple[Alternative, dict[str, ObjectExpr]]] = []
        for alternative in alternatives:
            solution = solve(alternative, variables)
            if solution is None:
                continue
            distinct = []
            for other, earlier in solved:
                common = solve((*other, *alternative), variables)
                if common is not None and _same_terms(common, solution):
                    # every instance of this one is an instance of an earlier one
                    break
                if common is not None and not _same_terms(common, earlier):
                    raise SchemaError(
                        f"rules {instantiation.schema}: the constraints admit "
                        f"{_restriction(earlier)} and {_restriction(solution)}, "
                        "which have a common instance, and a derivation by it would "
                        "count twice; make the alternatives exclude each other",
                        *where[1:],
                    )
                if common is None:
                    distinct.append((other, earlier))
            else:
                solved = [*distinct, (alternative, solution)]
        for _, solution in solved:
            if not solution:
                yield instance, frozenset()
                continue
            symbols = frozenset(
                name
                for term in solution.values()
                for name in _identifiers(term)
                if name not in variables
            )
            # a scope of the schema binds no symbol of a term put under it
            apart = _hygienic(instance, visible, symbols)
            yield _restricted_rule(apart, solution), symbols


def _same_terms(one: Mapping[str, ObjectExpr], other: Mapping[str, ObjectExpr]) -> bool:
    """Whether two solutions give the same variables the same terms."""
    return _restriction(one) == _restriction(other)


def _restriction(solution: Mapping[str, ObjectExpr]) -> str:
    """A solution as a reader writes it, for a refusal."""
    return (
        " && ".join(
            f"`{name} == {_emit_object_expr(term)}`" for name, term in solution.items()
        )
        or "every instance"
    )


def _sequence_lengths(
    schema: SequentRule, environment: Mapping[str, SchemaValue]
) -> tuple[SequenceLength, ...]:
    """The length each variable sequence of a schema has at one assignment."""
    lengths: dict[str, int] = {}
    for pattern in (*schema.premises, schema.conclusion):
        for spine in spines(pattern):
            length = environment.get(spine.length, spine.length)
            lengths[spine.argument] = int(length)
    return tuple(
        SequenceLength(name=name, length=length) for name, length in lengths.items()
    )


def _fixed_variables(
    rule: SequentRule, variables: tuple[str, ...]
) -> tuple[FixedVariable, ...]:
    """The variables of a rule that no term can replace, each with the reason.

    Parameters
    ----------
    rule : SequentRule
        An instance of a schema.
    variables : tuple[str, ...]
        Its variables.

    Returns
    -------
    tuple[FixedVariable, ...]
        A variable instantiated at terms, whose values are the bodies of
        scopes; a variable with a bounded sort, which bounds the variables
        of a matched term, and the variable that states the bound; and every
        variable of a rule whose guard or
        weight is a computation applied to them all.
    """
    found: dict[str, str] = {}
    pending = [*rule.premises, rule.conclusion]
    while pending:
        pattern = pending.pop()
        if isinstance(pattern, ObjectFeatures):
            found[pattern.atom] = "which the schema instantiates at terms"
        pending.extend(_parts(pattern))
    for binder in rule.parameters:
        if isinstance(binder, QiecIndexBinder):
            found[binder.name] = "whose sort bounds the variables of what it matches"
            if isinstance(binder.sort, QiecUserIndexSort):
                for name in binder.sort.scopes:
                    found[name] = f"which bounds the sort of {binder.name!r}"
    for option in rule.options:
        if option.key in OPERATION_OPTIONS:
            for name in variables:
                found.setdefault(
                    name,
                    f"and the schema's `{option.key}` option names a computation of "
                    "all its variables; write the condition in the rule",
                )
    return tuple(
        FixedVariable(name=name, reason=reason)
        for name, reason in found.items()
        if name in variables
    )


def _restricted_rule(
    rule: SequentRule, solution: Mapping[str, ObjectExpr]
) -> SequentRule:
    """An instance at the terms some constraints give its variables.

    Parameters
    ----------
    rule : SequentRule
        The instance.
    solution : Mapping[str, ObjectExpr]
        The term of each replaced variable.

    Returns
    -------
    SequentRule
        The rule, named after the instance and the terms, with the terms
        in its patterns and its condition.
    """
    return rule.with_(
        name=f"{rule.name}_{restriction_name(solution)}",
        premises=tuple(substituted(premise, solution) for premise in rule.premises),
        conclusion=substituted(rule.conclusion, solution),
        guard=(
            None
            if rule.guard is None
            else substitute_let_expr(
                rule.guard,
                {name: _expression_value(term) for name, term in solution.items()},
            )
        ),
    )


def _hygienic(
    rule: SequentRule, visible: frozenset[str], composed: frozenset[str]
) -> SequentRule:
    """A rule whose variables no atom of the composed deduction captures.

    A rule's identifiers are resolved in the scope where it is written:
    those naming a symbol visible there are constants, and every other one
    is a pattern variable or a bound name, which the rule binds. Composing
    the rule into a deduction that declares more symbols must not turn a
    variable into a constant, so a variable spelled like a symbol of the
    composed deduction is renamed to a fresh name, in its patterns and in
    its guard alike, so the rule is the same rule.

    Parameters
    ----------
    rule : SequentRule
        The rule, with its schema parameters instantiated.
    visible : frozenset[str]
        The symbols in scope where the rule is written.
    composed : frozenset[str]
        The symbols of the composed deduction.

    Returns
    -------
    SequentRule
        The rule, its captured variables renamed apart.
    """
    variables = {
        name
        for pattern in (*rule.premises, rule.conclusion)
        for name in _identifiers(pattern)
        if name not in visible and not name.isdigit()
    }
    renaming = _renaming_apart(variables, composed)
    if not renaming:
        return rule
    return rule.with_(
        premises=tuple(_renamed(premise, renaming) for premise in rule.premises),
        conclusion=_renamed(rule.conclusion, renaming),
        parameters=tuple(
            _renamed_binder(binder, renaming) for binder in rule.parameters
        ),
        guard=(
            substitute_let_expr(
                rule.guard,
                {old: LetExprVar(name=new) for old, new in renaming.items()},
            )
            if rule.guard is not None
            else None
        ),
    )


def _renamed_binder(binder: QiecBinder, renaming: Mapping[str, str]) -> QiecBinder:
    """A scoped variable's binder under a renaming of the rule's variables.

    Parameters
    ----------
    binder : QiecBinder
        A binder of an instantiated rule's telescope, which declares a
        scoped variable (`scoped_binders`).
    renaming : Mapping[str, str]
        The new name of each renamed variable.

    Returns
    -------
    QiecBinder
        The binder with its variable and its scope's bound renamed.
    """
    if not (
        isinstance(binder, QiecIndexBinder)
        and isinstance(binder.sort, QiecUserIndexSort)
        and binder.sort.scopes
    ):
        return binder
    return binder.with_(
        name=renaming.get(binder.name, binder.name),
        sort=binder.sort.with_(
            scopes=tuple(renaming.get(bound, bound) for bound in binder.sort.scopes)
        ),
    )


def _parts(pattern: ObjectExpr) -> tuple[ObjectExpr, ...]:
    """The immediate subpatterns of a pattern.

    Parameters
    ----------
    pattern : ObjectExpr
        The pattern.

    Returns
    -------
    tuple[ObjectExpr, ...]
        Its arguments, components, or features.
    """
    if isinstance(pattern, ObjectEffectApply):
        return pattern.args
    if isinstance(pattern, ObjectProduct | ObjectCoproduct):
        return pattern.components
    if isinstance(pattern, ObjectSlash):
        return (pattern.result, pattern.argument)
    if isinstance(pattern, ObjectSpine):
        return (pattern.head,)
    if isinstance(pattern, ObjectFeatures):
        return pattern.features
    if isinstance(pattern, ObjectScope):
        return (pattern.body,)
    if isinstance(pattern, ObjectNegated):
        return (pattern.value,)
    if isinstance(pattern, ObjectInstantiation):
        return pattern.values
    return ()


def _renaming_apart(
    variables: Iterable[str], composed: frozenset[str]
) -> dict[str, str]:
    """Fresh names for the variables a composed deduction's symbols capture.

    Parameters
    ----------
    variables : Iterable[str]
        The variables of one declaration, as written where it is declared.
    composed : frozenset[str]
        The symbols of the composed deduction.

    Returns
    -------
    dict of str to str
        A fresh name for each variable spelled like a symbol, suffixed so
        it is neither a symbol nor another variable.
    """
    variables = set(variables)
    taken = set(composed | variables)
    renaming: dict[str, str] = {}
    for name in sorted(variables & composed):
        suffix = 1
        while f"{name}{suffix}" in taken:
            suffix += 1
        renaming[name] = f"{name}{suffix}"
        taken.add(renaming[name])
    return renaming


def _hygienic_lexical_rule(
    rule: LexicalRuleDecl, visible: frozenset[str], composed: frozenset[str]
) -> LexicalRuleDecl:
    """A lexical rule whose variables no atom of the composed deduction captures.

    As `_hygienic` does for a rule: an identifier of the premise or the
    conclusion naming no symbol visible where the lexical rule is written
    is a variable, and one spelled like a symbol of the composed deduction
    is renamed apart, so the lexical rule is the same rule.

    Parameters
    ----------
    rule : LexicalRuleDecl
        The lexical rule.
    visible : frozenset[str]
        The symbols in scope where it is written.
    composed : frozenset[str]
        The symbols of the composed deduction.

    Returns
    -------
    LexicalRuleDecl
        The lexical rule, its captured variables renamed apart.
    """
    renaming = _renaming_apart(
        (
            name
            for pattern in (rule.premise, rule.conclusion)
            for name in _identifiers(pattern)
            if name not in visible and not name.isdigit()
        ),
        composed,
    )
    if not renaming:
        return rule
    return rule.with_(
        premise=_renamed(rule.premise, renaming),
        conclusion=_renamed(rule.conclusion, renaming),
    )


def _hygienic_clause(
    clause: SemanticClause, visible: frozenset[str], composed: frozenset[str]
) -> SemanticClause:
    """A semantics clause whose pattern variables no atom of the deduction captures.

    An identifier of the clause's category naming no symbol visible where
    the clause is written is a pattern variable, standing in the type for
    the semantic type of the category it matches; one spelled like a
    symbol of the composed deduction is renamed apart in the category and
    in the type alike.

    Parameters
    ----------
    clause : SemanticClause
        The clause.
    visible : frozenset[str]
        The symbols in scope where it is written.
    composed : frozenset[str]
        The symbols of the composed deduction.

    Returns
    -------
    SemanticClause
        The clause, its captured variables renamed apart.
    """
    renaming = _renaming_apart(
        (name for name in _identifiers(clause.category) if name not in visible),
        composed,
    )
    if not renaming:
        return clause
    return clause.with_(
        category=_renamed(clause.category, renaming),
        type_expr=_renamed(clause.type_expr, renaming),
    )


def _identifiers(pattern: ObjectExpr) -> Iterable[str]:
    """Every identifier a pattern writes as a term or binds, applied heads excluded.

    Parameters
    ----------
    pattern : ObjectExpr
        The pattern.

    Yields
    ------
    str
        The name of each `TypeName` in it, and each name a scope binds.
    """
    pending = [pattern]
    while pending:
        value = pending.pop()
        if isinstance(value, TypeName):
            yield value.name
        if isinstance(value, ObjectOffset):
            yield value.variable
        if isinstance(value, ObjectScope):
            yield from value.names
        pending.extend(_parts(value))


def _renamed(pattern: ObjectExpr, renaming: Mapping[str, str]) -> ObjectExpr:
    """A pattern with some of its identifiers renamed.

    Parameters
    ----------
    pattern : ObjectExpr
        The pattern.
    renaming : Mapping[str, str]
        New names by old.

    Returns
    -------
    ObjectExpr
        The pattern, each `TypeName` in ``renaming`` respelled.
    """
    if isinstance(pattern, TypeName):
        return pattern.with_(name=renaming.get(pattern.name, pattern.name))
    if isinstance(pattern, ObjectOffset):
        return pattern.with_(variable=renaming.get(pattern.variable, pattern.variable))
    parts = tuple(_renamed(part, renaming) for part in _parts(pattern))
    if isinstance(pattern, ObjectEffectApply):
        return pattern.with_(args=parts)
    if isinstance(pattern, ObjectProduct | ObjectCoproduct):
        return pattern.with_(components=parts)
    if isinstance(pattern, ObjectSlash):
        return pattern.with_(result=parts[0], argument=parts[1])
    if isinstance(pattern, ObjectSpine):
        return pattern.with_(head=parts[0])
    if isinstance(pattern, ObjectNegated):
        return pattern.with_(value=parts[0])
    if isinstance(pattern, ObjectFeatures):
        return pattern.with_(features=parts)
    if isinstance(pattern, ObjectScope):
        return pattern.with_(
            names=tuple(renaming.get(name, name) for name in pattern.names),
            body=parts[0],
        )
    if isinstance(pattern, ObjectInstantiation):
        return pattern.with_(
            variable=renaming.get(pattern.variable, pattern.variable), values=parts
        )
    return pattern


def _heads(
    pattern: ObjectExpr, called: Set[str], read: bool = False
) -> Iterator[tuple[str, int, int, bool]]:
    """Every applied head of a pattern, and the slash of each spine.

    Parameters
    ----------
    pattern : ObjectExpr
        The pattern.
    called : Set[str]
        The names of the computations the pattern may call.
    read : bool
        Whether a computation reads the pattern's value.

    Yields
    ------
    tuple[str, int, int, bool]
        Each head with its line and column, and whether it stands in an
        argument of a call, at any depth.
    """
    if isinstance(pattern, ObjectEffectApply):
        yield pattern.effect, pattern.line, pattern.col, read
        for argument in pattern.args:
            yield from _heads(argument, called, read or pattern.effect in called)
    elif isinstance(pattern, ObjectSpine):
        yield pattern.slash, pattern.line, pattern.col, read
        yield from _heads(pattern.head, called, read)
    elif isinstance(pattern, ObjectCoproduct | ObjectNegated):
        for part in _parts(pattern):
            yield from _heads(part, called, read)


def _category_atoms(entry: LexiconEntry) -> tuple[str, ...]:
    """The atoms a lexicon entry's category uses."""
    category = entry.category
    if isinstance(category, LexiconCategoryRestricted):
        return category.atoms
    if isinstance(category, LexiconCategoryFixed):
        found: list[str] = []

        def visit(expr: ObjectExpr) -> None:
            if isinstance(expr, TypeName):
                if not expr.name.isdigit():
                    found.append(expr.name)
            elif isinstance(expr, ObjectEffectApply):
                found.append(expr.effect)
                for argument in expr.args:
                    visit(argument)

        visit(category.category)
        return tuple(found)
    return ()


def _computation_names(module: Module, families: DataFamilies) -> frozenset[str]:
    """The flat names of the computations a module's rules may call.

    Parameters
    ----------
    module : Module
        A flat module.
    families : DataFamilies
        Its families.

    Returns
    -------
    frozenset[str]
        The name of each computation it declares, and of each member of a
        family that a rule calls (`called_members`).
    """
    return frozenset(
        statement.name
        for statement in module.statements
        if isinstance(statement, QiecComputationDecl)
    ) | called_members(
        (
            statement
            for statement in module.statements
            if isinstance(statement, DeductionDecl | DeductionSignatureDecl)
        ),
        families,
    )


def _needs_composition(statement: Statement) -> bool:
    """Whether a statement is composed rather than passed through.

    Parameters
    ----------
    statement : Statement
        The statement.

    Returns
    -------
    bool
        Whether it declares a part of a deduction, or a deduction that has
        parts, sorts, a schema, a condition, or a view its rules read.
    """
    if isinstance(statement, DeductionSignatureDecl | LexiconDecl):
        return True
    if isinstance(statement, DeductionDecl):
        return bool(
            statement.extends
            or statement.lexicons
            or statement.instantiations
            or statement.sorts
            or statement.formers
            or (statement.refines and not statement.declared_sorts)
            or any(
                is_schema(rule) or rule.guard is not None or rule.readable
                for rule in statement.rules
            )
        )
    return False


def compose_deductions(module: Module, *, file_path: str = "<source>") -> Module:
    """Interpret every composed deduction as one monolithic deduction.

    Parameters
    ----------
    module : Module
        A flat module.
    file_path : str
        The path recorded on the refusal of a syntax.

    Returns
    -------
    Module
        The module itself when no statement is composed; otherwise the
        module with every deduction composed, and its deduction signatures,
        lexicon modules, and exports of them removed (they denote no code
        of their own).

    Raises
    ------
    CompositionError
        If a part is unknown, atoms or rules of different origins share a
        name, a lexicon entry's category uses an atom its signature lacks,
        a signature rule applies an atom the signature lacks, or a schema
        or its instantiation is ill-formed.
    QiecDiagnosticError
        If a syntax whose terms a deduction may hold does not build, with
        the code its declaration is refused by.
    """
    try:
        module = compose_syntaxes(module)
    except SyntaxExtensionError as error:
        raise CompositionError(str(error), error.line, error.col) from error
    try:
        if not any(_needs_composition(statement) for statement in module.statements):
            return _described(module)
        written = written_folds(module)
        if not written:
            return reify_cores(_described(assemble_deductions(module)))
        # The cases of a signature's fold are those its own rules and
        # declarations fix, so each is composed alone beside the deductions.
        probes = {
            statement.name: signature_probe(statement.name)
            for statement in module.statements
            if isinstance(statement, DeductionSignatureDecl)
        }
        composed = _described(
            assemble_deductions(
                module.with_(statements=(*module.statements, *probes.values()))
            )
        )
        return reify_cores(_with_signature_folds(composed, probes, written))
    except ReificationError as error:
        raise CompositionError(str(error), error.line, error.col) from error
    except CompileError as error:
        raise syntax_refusal(error, file_path) from error


def _with_signature_folds(
    module: Module, probes: Mapping[str, DeductionDecl], written: frozenset[str]
) -> Module:
    """Define each fold a module writes of a deduction with a signature's cases.

    Parameters
    ----------
    module : Module
        The composed module, its signatures composed alone among its
        deductions.
    probes : Mapping[str, DeductionDecl]
        Each signature as the deduction that composes it, by name.
    written : frozenset[str]
        The names the module writes that may name such a fold.

    Returns
    -------
    Module
        The module without the signatures' own deductions, each written
        fold defined after its deduction.

    Raises
    ------
    ReificationError
        If a written fold names two signatures.
    """
    names = {probe.name: signature for signature, probe in probes.items()}
    alone = {
        names[statement.name]: statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl) and statement.name in names
    }
    statements: list[Statement] = []
    for statement in module.statements:
        if isinstance(statement, DeductionDecl) and statement.name in names:
            continue
        statements.append(statement)
        if isinstance(statement, DeductionDecl):
            for name, core in signature_folds(statement, written).items():
                signature = alone[core.name]
                statements.append(
                    fold_definition(
                        name,
                        statement,
                        fold_cases(signature),
                        {data.key: data.type for data in signature.data},
                    )
                )
    return module.with_(statements=tuple(statements))


def assemble_deductions(module: Module) -> Module:
    """Compose every deduction from its parts, before its slots are typed.

    Each deduction holds its own atoms, item constructors, rules and lexicon
    and those of every part it extends or includes, with the declaration
    each came from. Only a deduction whose rules have guards is typed, since
    a guard's parameters take the types of the variables it reads.

    Parameters
    ----------
    module : Module
        A flat module.

    Returns
    -------
    Module
        The module with every deduction composed, and its deduction
        signatures, lexicon modules, and exports of them removed.

    Raises
    ------
    CompositionError
        If a part is unknown, atoms or rules of different origins share a
        name, a lexicon entry's category uses an atom its signature lacks,
        a signature rule applies an atom the signature lacks, or a schema
        or its instantiation is ill-formed.
    CompileError
        If a term syntax of the module does not build.
    """
    signatures = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, DeductionSignatureDecl)
    }
    lexicons = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, LexiconDecl)
    }
    written = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    }
    deductions = frozenset(written)
    sorts = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, QiecIndexDecl)
    }
    views = structural_views(module)
    domains = structural_theories(module)
    try:
        families = data_families(module.statements)
    except DataTypeError as error:
        raise CompositionError(str(error), error.line, error.col) from error
    computations = _computation_names(module, families)
    for signature in signatures.values():
        _check_signature(
            signature,
            signatures,
            lexicons,
            deductions,
            sorts,
            views,
            domains,
            families,
            computations,
        )
    removed = frozenset((*signatures, *lexicons, *views))
    statements: list[Statement] = []
    for statement in module.statements:
        if isinstance(statement, DeductionSignatureDecl | LexiconDecl):
            continue
        if isinstance(statement, ViewDecl) and statement.name in views:
            continue
        if (
            isinstance(statement, ExportDecl)
            and isinstance(statement.expr, ExprIdent)
            and statement.expr.name in removed
        ):
            continue
        if isinstance(statement, DeductionDecl) and _needs_composition(statement):
            statement, sort_families = _compose(
                statement,
                written,
                signatures,
                lexicons,
                deductions,
                sorts,
                views,
                domains,
                families,
                computations,
            )
            statements.extend(sort_families)
            if any(rule.guard is not None or rule.readable for rule in statement.rules):
                try:
                    statement, kinds = rule_variable_keys(
                        (*module.statements, *sort_families), statement
                    )
                except DataTypeError as error:
                    raise CompositionError(str(error), error.line, error.col) from error
                statement, guards = _lower_inline_guards(statement, kinds, computations)
                statement, applied = _apply_views(statement, kinds, computations)
                statements.extend((*guards, *applied))
        statements.append(statement)
    return module.with_(statements=tuple(statements))


def _undescribed(statement: Statement) -> TypeGuard[DeductionDecl]:
    """Whether a statement is a deduction whose data types are not recorded.

    Parameters
    ----------
    statement : Statement
        A statement of a flat module.

    Returns
    -------
    TypeGuard[DeductionDecl]
        Whether `_described` types it.
    """
    return (
        isinstance(statement, DeductionDecl)
        and not statement.data
        and not statement.data_slots
    )


def _described(module: Module) -> Module:
    """Type each deduction's slots and give its computed values computations.

    Parameters
    ----------
    module : Module
        A flat module whose deductions are composed.

    Returns
    -------
    Module
        The module with the data types of every deduction not yet typed
        recorded and its patterns typed (`rule_variable_keys`), and with a computation for
        each expression a conclusion writes (`_apply_views`); the module
        itself when that changes nothing, so composing a composed module
        returns it.

    Raises
    ------
    CompositionError
        If a data slot's type is not first-order data, or an expression has
        no value in the slot it fills.
    CompileError
        If a deduction is typed and a syntax of the module does not build.
    """
    if not any(map(_undescribed, module.statements)):
        return module
    try:
        families = data_families(module.statements)
    except DataTypeError as error:
        raise CompositionError(str(error), error.line, error.col) from error
    computations = _computation_names(module, families)
    statements: list[Statement] = []
    for statement in module.statements:
        if _undescribed(statement):
            try:
                statement, kinds = rule_variable_keys(module.statements, statement)
            except DataTypeError as error:
                raise CompositionError(str(error), error.line, error.col) from error
            if any(
                not view.computation for rule in statement.rules for view in rule.views
            ):
                statement, applied = _apply_views(statement, kinds, computations)
                statements.extend(applied)
        statements.append(statement)
    described = tuple(statements)
    if described == module.statements:
        return module
    return module.with_(statements=described)


def _slot_type(
    deduction: str,
    data_types: Mapping[str, QiecTypeExpr],
    position: bool,
    kind: str | None,
) -> QiecTypeExpr:
    """The type of the slots a rule variable fills, as a guard parameter.

    Parameters
    ----------
    deduction : str
        The deduction's name.
    data_types : Mapping[str, QiecTypeExpr]
        Its data types by key.
    position : bool
        Whether the variable fills a position.
    kind : str or None
        The variable's kind from `rule_variable_keys`.

    Returns
    -------
    QiecTypeExpr
        ``Int`` for a position or an integer, ``String`` for a string,
        the data type for a value of one, and the deduction's
        ``Item`` type for an item.
    """
    if position:
        return QiecTypeName(name="Int")
    if kind is not None:
        return QiecTypeName(name=kind) if kind in SCALAR_FIELDS else data_types[kind]
    return QiecTypeName(name=member_name(deduction, "Item"))


def _resolved_condition(
    deduction: DeductionDecl, condition: LetExprNode, variables: frozenset[str]
) -> LetExprNode:
    """A rule's condition with each symbol of its deduction resolved.

    A condition's identifiers are the rule's pattern variables and the
    deduction's symbols (atoms and item constructors), as in its patterns.
    The computation the condition becomes is declared beside the
    deduction, where a symbol is a member of it, so each symbol the
    condition names, as a value or applied, is spelled as that member.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction.
    condition : LetExprNode
        The rule's condition as written.
    variables : frozenset[str]
        The rule's pattern variables.

    Returns
    -------
    LetExprNode
        The condition with its symbols spelled as members of the deduction.
    """
    symbols = frozenset(
        (
            *deduction.atoms,
            *(item.name for item in deduction.item_constructors),
            *(symbol for sort in deduction.declared_sorts for symbol in sort.symbols),
        )
    )
    values = {
        name: LetExprVar(name=member_name(deduction.name, name))
        for name in free_let_names(condition)
        if name in symbols and name not in variables
    }
    callees = {
        name: member_name(deduction.name, name)
        for name in free_let_callees(condition)
        if name in symbols
    }
    if not values and not callees:
        return condition
    return substitute_let_expr(condition, values, callees=callees)


def _matched_variables(rule: SequentRule, atoms: frozenset[str]) -> dict[str, None]:
    """The variables a rule's patterns bind, in the order its telescope binds them.

    A variable is bound where it first occurs, reading the premises, the
    patterns read through views and then the conclusion left to right: a
    variable written alone, the
    variable of an offset ``K + 1``, and the variable of an instantiation
    ``M[x]`` before its values. A guard's parameters take this order,
    which is the order of the rule's telescope. The variable that holds
    a value read through a view, or one the conclusion computes, has no
    name in the rule, so no condition reads it and it is left out.

    Parameters
    ----------
    rule : SequentRule
        The rule.
    atoms : frozenset[str]
        The deduction's atoms and binders, which are no variables.

    Returns
    -------
    dict of str to None
        The variables, in order, each once.
    """
    variables: dict[str, None] = {}
    hidden = {view.hidden for view in rule.views}
    pending: list[ObjectExpr] = list(reversed(rule.patterns))
    while pending:
        pattern = pending.pop()
        if isinstance(pattern, TypeName) and is_pattern_variable(pattern, atoms):
            if pattern.name not in hidden:
                variables.setdefault(pattern.name)
        elif isinstance(pattern, ObjectOffset):
            variables.setdefault(pattern.variable)
        elif isinstance(pattern, ObjectInstantiation):
            variables.setdefault(pattern.variable)
            pending.extend(reversed(pattern.values))
        else:
            pending.extend(reversed(pattern_arguments(pattern)))
    return variables


def _lower_inline_guards(
    deduction: DeductionDecl,
    kinds: Mapping[str, Mapping[str, str | None]],
    computations: frozenset[str],
) -> tuple[DeductionDecl, tuple[QiecComputationDecl, ...]]:
    """Give each inline condition the same checked ABI as a named guard.

    Each rule's condition becomes a computation of the variables its
    patterns bind, each at the type of the slots it fills: ``Int`` for a
    position or an integer field, ``String`` for a string, the declared
    data type for a value of one, and the deduction's ``Item`` type for an
    item. Each call of a computation in the condition is bound before the
    value that reads it (`_sequenced_condition`).

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction, composed and with its data described.
    kinds : Mapping[str, Mapping[str, str | None]]
        For each rule by name, the kind of each pattern variable, as
        `rule_variable_keys` reads it.
    computations : frozenset[str]
        The flat names of the module's computations.

    Returns
    -------
    tuple of DeductionDecl and tuple of QiecComputationDecl
        The deduction with each condition replaced by a ``guard`` option
        naming its computation, and those computations.

    Raises
    ------
    CompositionError
        If a rule gives both an inline condition and a named guard.
    """
    if all(rule.guard is None for rule in deduction.rules):
        return deduction, ()
    data_types = {data.key: data.type for data in deduction.data}
    atoms = frozenset((*deduction.atoms, *deduction.binders))
    slots = position_slots(deduction)
    guards: list[QiecComputationDecl] = []
    rules: list[SequentRule] = []
    for rule in deduction.rules:
        if rule.guard is None:
            rules.append(rule)
            continue
        if any(option.key == "guard" for option in rule.options):
            raise CompositionError(
                "a rule may give either when or #[guard=...], one condition per rule",
                rule.line,
                rule.col,
            )
        positions = rule_position_variables(deduction, slots, rule)
        variables = _matched_variables(rule, atoms)
        condition = _resolved_condition(deduction, rule.guard, frozenset(variables))
        guard = member_name(deduction.name, f"when_{rule.name}")
        parameters = tuple(
            QiecValueParameter(
                name=name,
                type_expr=_slot_type(
                    deduction.name,
                    data_types,
                    name in positions,
                    kinds.get(rule.name, {}).get(name),
                ),
            )
            for name in variables
        )
        guards.append(
            QiecComputationDecl(
                name=guard,
                parameters=parameters,
                result_type=QiecTypeName(name="Bool"),
                effects=QiecEffectRow(),
                body=_sequenced_condition(
                    condition, computations, frozenset(variables), rule
                ),
                line=rule.line,
                col=rule.col,
            )
        )
        options = (
            *rule.options,
            OptionEntry(key="guard", value=OptionName(value=guard)),
        )
        rules.append(rule.with_(guard=None, options=options))
    return deduction.with_(rules=tuple(rules)), tuple(guards)


def _expression_value(expr: ObjectExpr) -> LetExprNode:
    """An expression of a conclusion as a value expression.

    Parameters
    ----------
    expr : ObjectExpr
        The expression, in the syntax of patterns.

    Returns
    -------
    LetExprNode
        The value it denotes: a sum of its terms, a call or a construction
        of its arguments, a numeral, a string or a name.

    Raises
    ------
    CompositionError
        If a part of it is no value, such as a slash category.
    """
    at = located(expr)
    line, col = at.line, at.col
    if isinstance(expr, TypeName):
        if expr.name.isdigit():
            return LetExprLiteral(
                value=int(expr.name), integral=True, line=line, col=col
            )
        return LetExprVar(name=expr.name, line=line, col=col)
    if isinstance(expr, ObjectText):
        return LetExprString(value=expr.value, line=line, col=col)
    if isinstance(expr, ObjectOffset):
        return LetExprBinOp(
            op="+",
            left=LetExprVar(name=expr.variable, line=line, col=col),
            right=LetExprLiteral(value=expr.offset, integral=True, line=line, col=col),
            line=line,
            col=col,
        )
    if isinstance(expr, ObjectCoproduct):
        head, *rest = expr.components
        value = _expression_value(head)
        for item in rest:
            taken = isinstance(item, ObjectNegated)
            value = LetExprBinOp(
                op="-" if taken else "+",
                left=value,
                right=_expression_value(item.value if taken else item),
                line=line,
                col=col,
            )
        return value
    if isinstance(expr, ObjectNegated):
        return LetExprBinOp(
            op="-",
            left=LetExprLiteral(value=0, integral=True, line=line, col=col),
            right=_expression_value(expr.value),
            line=line,
            col=col,
        )
    if isinstance(expr, ObjectEffectApply):
        return LetExprCall(
            func=expr.effect,
            args=tuple(map(_expression_value, expr.args)),
            line=line,
            col=col,
        )
    raise CompositionError(
        f"`{_emit_object_expr(expr)}` is written in an expression a conclusion "
        "computes, and it is no value: an expression is built of variables, "
        "literals, sums, differences, constructors and calls",
        line,
        col,
    )


def _apply_views(
    deduction: DeductionDecl,
    kinds: Mapping[str, Mapping[str, str | None]],
    computations: frozenset[str],
) -> tuple[DeductionDecl, tuple[QiecComputationDecl, ...]]:
    """Give each value a deduction's rules compute a computation of its own.

    The computation of a pattern read through a view applies the view's
    operation to the value a rule matched. The computation of an expression
    a conclusion writes takes the expression's variables, each at the type
    of the slots it fills, as a condition takes them (`_slot_type`). The
    deduction carries each with the declarations it reads, as it carries a
    condition, whether what it calls has a body to inline, is recursive, or
    is abstract in the program being checked.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction, its data described.
    kinds : Mapping[str, Mapping[str, str | None]]
        For each rule by name, the kind of each pattern variable, as
        `rule_variable_keys` reads it.
    computations : frozenset[str]
        The flat names of the module's computations.

    Returns
    -------
    tuple of DeductionDecl and tuple of QiecComputationDecl
        The deduction with each `RuleView` naming its computation, its
        rules' patterns typed and so no longer reading a view in scope,
        and those computations: one per view some rule matches through, and
        one per expression of a rule.

    Raises
    ------
    CompositionError
        If an expression is no value, or a sum fills a slot that holds
        neither a position nor an integer.
    """
    names: dict[str, str] = {}
    applied: list[QiecComputationDecl] = []
    rules: list[SequentRule] = []
    data_types = {data.key: data.type for data in deduction.data}
    slots = (
        position_slots(deduction)
        if any(
            view.expression is not None
            for rule in deduction.rules
            for view in rule.views
        )
        else {}
    )

    def view_computation(view: DeductionView, rule: SequentRule) -> str:
        """The computation applying a view's operation, declared once."""
        if view.operation not in names:
            names[view.operation] = member_name(deduction.name, f"view_{len(names)}")
            applied.append(
                QiecComputationDecl(
                    name=names[view.operation],
                    parameters=(QiecValueParameter(name="value", type_expr=view.type),),
                    result_type=view.codomain,
                    effects=QiecEffectRow(),
                    body=QiecCallComputation(
                        callee=view.operation,
                        arguments=(
                            LetExprVar(name="value", line=rule.line, col=rule.col),
                        ),
                        line=rule.line,
                        col=rule.col,
                    ),
                    line=rule.line,
                    col=rule.col,
                )
            )
        return names[view.operation]

    def expression_computation(
        item: RuleView, expression: ObjectExpr, rule: SequentRule, position: int
    ) -> str:
        """The computation of an expression's variables that gives its value."""
        at = located(expression)
        positions = rule_position_variables(deduction, slots, rule)
        rule_kinds = kinds.get(rule.name, {})
        if (
            isinstance(expression, ObjectCoproduct | ObjectOffset | ObjectNegated)
            and item.hidden not in positions
            and rule_kinds.get(item.hidden) is None
        ):
            raise CompositionError(
                f"rule {rule.name!r} writes `{_emit_object_expr(expression)}`, a "
                "sum, in a slot that is not declared to hold a number or a string; "
                "declare the item's constructor with `Nat` there for a position, "
                "`Int` for an integer or `String` for a string",
                at.line or rule.line,
                at.col or rule.col,
            )

        def slot_type(name: str) -> QiecTypeExpr:
            """The type of the slots one variable of the rule fills."""
            return _slot_type(
                deduction.name, data_types, name in positions, rule_kinds.get(name)
            )

        name = member_name(deduction.name, f"value_{rule.name}_{position}")
        variables = frozenset(item.arguments)
        applied.append(
            QiecComputationDecl(
                name=name,
                parameters=tuple(
                    QiecValueParameter(name=argument, type_expr=slot_type(argument))
                    for argument in item.arguments
                ),
                result_type=slot_type(item.hidden),
                effects=QiecEffectRow(),
                body=_sequenced_condition(
                    _resolved_condition(
                        deduction, _expression_value(expression), variables
                    ),
                    computations,
                    variables,
                    rule,
                ),
                line=at.line or rule.line,
                col=at.col or rule.col,
            )
        )
        return name

    for rule in deduction.rules:
        views: list[RuleView] = []
        for position, item in enumerate(rule.views):
            if item.view is not None:
                computation = view_computation(item.view, rule)
            else:
                assert item.expression is not None
                computation = expression_computation(
                    item, item.expression, rule, position
                )
            views.append(item.with_(computation=computation))
        rules.append(rule.with_(readable=(), views=tuple(views)))
    return deduction.with_(rules=tuple(rules)), tuple(applied)


def _sequenced_condition(
    condition: LetExprNode,
    computations: frozenset[str],
    variables: frozenset[str],
    rule: SequentRule,
) -> QiecComputation:
    """A condition's body, each call of a computation bound before its use.

    A value does not call a computation: a call is a step whose result a
    later step reads. A guard is pure and total, which the guard check
    establishes for the condition and every computation it reaches, so a
    call may run before the value that reads it without changing what the
    condition decides. Calls are bound innermost first, in the order the
    condition writes them, and each is read in its place by a fresh local.

    Parameters
    ----------
    condition : LetExprNode
        The condition, its symbols resolved.
    computations : frozenset[str]
        The flat names of the module's computations.
    variables : frozenset[str]
        The variables the rule's patterns bind, which a fresh local avoids.
    rule : SequentRule
        The rule, blamed for a call that reads a name the condition binds.

    Returns
    -------
    QiecComputation
        The binds of the calls, ending in the return of the condition
        with each call replaced by its result.

    Raises
    ------
    CompositionError
        If a call's arguments read a name the condition itself binds, so
        the call cannot run before the value that binds it.
    """
    calls: list[tuple[str, LetExprCall]] = []
    free = frozenset(free_let_names(condition))
    taken = set(variables) | free

    def sequenced(expr: LetExprNode) -> LetExprNode:
        if not isinstance(expr, LetExprCall) or expr.func not in computations:
            return expr
        hoisted = {name for name, _ in calls}
        bound = {
            name
            for argument in expr.args
            for name in free_let_names(argument)
            if name not in free and name not in hoisted
        }
        if bound:
            raise CompositionError(
                f"rule {rule.name!r}: its guard calls {expr.func!r} on "
                f"{', '.join(sorted(bound))}, which the guard binds; a guard "
                "calls a computation on the values its rule matched",
                expr.line or rule.line,
                expr.col or rule.col,
            )
        index = len(calls)
        while f"__call{index}" in taken:
            index += 1
        name = f"__call{index}"
        taken.add(name)
        calls.append((name, expr))
        return LetExprVar(name=name, line=expr.line, col=expr.col)

    value = map_let_expr(condition, sequenced)
    body: QiecComputation = QiecReturnComputation(
        value=value, line=rule.line, col=rule.col
    )
    for name, call in reversed(calls):
        body = QiecBindComputation(
            binder=QiecLocalBinding(name=name, line=call.line, col=call.col),
            first=QiecCallComputation(
                callee=call.func, arguments=call.args, line=call.line, col=call.col
            ),
            then=body,
            line=call.line,
            col=call.col,
        )
    return body


def _check_signature(
    signature: DeductionSignatureDecl,
    signatures: Mapping[str, DeductionSignatureDecl],
    lexicons: Mapping[str, LexiconDecl],
    deductions: frozenset[str],
    sorts: Mapping[str, QiecIndexDecl],
    views: Mapping[str, ViewDecl],
    domains: Callable[[ViewDecl], TheoryValue],
    families: DataFamilies,
    computations: frozenset[str],
) -> None:
    """Compose a signature on its own, so its errors surface even unused."""
    composition = _Composition(
        signature.name,
        f"deduction signature {signature.name}",
        signatures,
        lexicons,
        deductions,
        sorts,
        views,
        domains,
        families,
        computations,
    )
    composition.extend(
        DeductionExtension(name=signature.name, line=signature.line, col=signature.col),
        (),
    )
    composition.instantiated(())
    composition.structure()


def _layout_parts(
    deduction: DeductionDecl,
    written: Mapping[str, DeductionDecl],
    signatures: Mapping[str, DeductionSignatureDecl],
    included: Iterable[str],
) -> Iterator[DeductionDecl | DeductionSignatureDecl]:
    """Read the declarations of a refinement's base before resolving slots.

    Only the sorts and explicit constructors are inherited at this point.
    The lexical phase determines which rules and entries the additional
    features allow the refinement to retain. It also diagnoses cycles.
    """
    seen = set(included)

    def signature_parts(name: str) -> Iterator[DeductionSignatureDecl]:
        if name in seen or name not in signatures:
            return
        seen.add(name)
        signature = signatures[name]
        for inner in signature.extends:
            yield from signature_parts(inner.name)
        yield signature

    ancestors: dict[str, DeductionDecl] = {}
    current = deduction
    while current.refines and current.refines in written:
        if current.refines == deduction.name or current.refines in ancestors:
            break
        current = written[current.refines]
        ancestors[current.name] = current
    for parent in reversed(ancestors.values()):
        for extension in parent.extends:
            yield from signature_parts(extension.name)
        yield parent
    yield deduction


def _compose(
    deduction: DeductionDecl,
    written: Mapping[str, DeductionDecl],
    signatures: Mapping[str, DeductionSignatureDecl],
    lexicons: Mapping[str, LexiconDecl],
    deductions: frozenset[str],
    sorts: Mapping[str, QiecIndexDecl],
    views: Mapping[str, ViewDecl],
    domains: Callable[[ViewDecl], TheoryValue],
    families: DataFamilies,
    computations: frozenset[str],
) -> tuple[DeductionDecl, tuple[QiecFamilyDecl, ...]]:
    """Compose one deduction and declare the families of its sorts.

    See `compose_deductions`.
    """
    composition = _Composition(
        deduction.name,
        f"deduction {deduction.name}",
        signatures,
        lexicons,
        deductions,
        sorts,
        views,
        domains,
        families,
        computations,
    )
    composition.opened.extend(deduction.opened)
    for extension in deduction.extends:
        composition.extend(extension, ())
    for reference in deduction.lexicons:
        composition.take_lexicon(reference)
    own = _Declared(
        deduction.name, f"deduction {deduction.name}", deduction.line, deduction.col
    )
    for part in _layout_parts(deduction, written, signatures, composition.included):
        composition.add_layout(part)
    for atom in deduction.atoms:
        composition.add_atom(atom, own)
    for binder in deduction.binders:
        composition.add_binder(binder, own)
    composition.add_formers(deduction.formers, deduction.name)
    for rule in deduction.rules:
        composition.add_rule(
            rule, _Declared(deduction.name, own.description, rule.line, rule.col)
        )
    for constrained, constraints in composition.restrictions.items():
        restricted_rules = [
            (rule, origin)
            for rule, origin in composition.rules.values()
            if origin.origin in composition.closures.get(constrained, frozenset())
            and is_schema(rule)
        ]
        meanings = [
            _schema_names(
                rule, frozenset(composition.constants(origin.origin, origin, rule))
            )
            for rule, origin in restricted_rules
        ]
        for constraint, writer in constraints:
            mentioned = constraint_names(constraint) - index_values(sorts)
            if not any(known(name) for known in meanings for name in mentioned):
                raise CompositionError(
                    f"deduction {deduction.name}: `extends {constrained}[...]` "
                    f"constrains {', '.join(sorted(mentioned))}, which no rule schema "
                    f"of {constrained} has as a parameter or a variable",
                    *constraint_location(constraint, deduction.line, deduction.col),
                )
            unknown = sorted(
                name
                for name in mentioned
                if not any(known(name) for known in meanings)
                and not any(
                    name in composition.constants(writer, origin, rule)
                    for rule, origin in restricted_rules
                )
            )
            if unknown:
                raise CompositionError(
                    f"deduction {deduction.name}: `extends {constrained}[...]` names "
                    f"{unknown[0]!r}, which is no parameter or variable of a rule "
                    f"schema of {constrained} and no symbol in scope",
                    *constraint_location(constraint, deduction.line, deduction.col),
                )
    composition.add_lexical_parts(deduction, deduction.name, own.description)
    rules = composition.instantiated(
        (item, deduction.name) for item in deduction.instantiations
    )
    origins = tuple(
        SymbolOrigin(symbol=symbol, origin=declared.origin)
        for symbol, declared in (
            *composition.atoms.items(),
            *composition.binders.items(),
            *((name, item[1]) for name, item in composition.item_constructors.items()),
            *((name, item[1]) for name, item in composition.sorted.items()),
        )
    )
    rule_origins = tuple(
        SymbolOrigin(symbol=rule.name, origin=origin) for rule, origin in rules
    )
    cores = tuple(
        DeductionCore(
            name=name,
            symbols=tuple(
                symbol
                for symbol, declared in (
                    *composition.atoms.items(),
                    *composition.binders.items(),
                    *(
                        (name, item[1])
                        for name, item in composition.item_constructors.items()
                    ),
                )
                if declared.origin in composition.closures[name]
            ),
            deriving=signatures[name].deriving,
            includes=tuple(
                item
                for item in composition.included
                if item in composition.closures[name]
            ),
            sorts=composition.visible_sorts(name),
        )
        for name in composition.included
    )
    composed = deduction.with_(
        atoms=tuple(composition.atoms),
        item_constructors=tuple(
            item[0] for item in composition.item_constructors.values()
        ),
        binders=tuple(composition.binders),
        rules=tuple(rule for rule, _ in rules),
        lexical_rules=composition.composed_lexical_rules(),
        category_sets=tuple(part for part, _ in composition.category_sets.values()),
        templates=tuple(part for part, _ in composition.templates.values()),
        semantics=composition.composed_semantics(),
        features=tuple(composition.features.values()),
        lexicon=(*composition.entries, *deduction.lexicon),
        extends=(),
        lexicons=(),
        instantiations=(),
        origins=origins,
        rule_origins=rule_origins,
        cores=cores,
        structure=composition.structure(),
        opened=tuple(dict.fromkeys((*deduction.opened, *composition.opened))),
        assertions=(*composition.assertions, *deduction.assertions),
        sorts=(),
        sorted_atoms=(),
        formers=(),
        declared_sorts=tuple(
            DeductionSort(
                name=sort,
                family=member_name(deduction.name, sort),
                symbols=tuple(
                    name
                    for name, (constructor, _) in composition.sorted.items()
                    if constructor.result == sort
                ),
                origin=declared.origin,
            )
            for sort, declared in composition.sorts.items()
        ),
    )
    return composed, composition.sort_families()


def structural_summary(module: Module, name: str) -> tuple[str, ...]:
    """Explain the structural laws a declaration states or is taken modulo.

    Parameters
    ----------
    module : Module
        A flat module.
    name : str
        A deduction, a deduction signature, or a view into one.

    Returns
    -------
    tuple of str
        One line per law, ``exchange of 'NLP': lhs = rhs``, after a line
        saying what the laws apply to; the refusal, when composing the
        module refuses a structural view; and nothing when the name has no
        structural laws.
    """
    views = structural_views(module)
    if not views:
        return ()
    try:
        composed = compose_deductions(module)
    except CompositionError as error:
        return (f"structural laws refused: {error}",)
    lines: list[str] = []
    for statement in composed.statements:
        if not isinstance(statement, DeductionDecl) or not statement.structure:
            continue
        if name != statement.name and all(
            structure.view != name for structure in statement.structure
        ):
            continue
        if lines:
            lines.append("")
        lines.append(
            f"deduction {statement.name!r} is taken modulo the laws of "
            + ", ".join(
                f"{structure.view!r} ({structure.theory} -> {structure.codomain})"
                for structure in statement.structure
            )
        )
        laws = {
            law.name: law for structure in statement.structure for law in structure.laws
        }
        lines.extend(
            f"{law.local} of {law.origin!r}: {_emit_object_expr(law.lhs)} = "
            f"{_emit_object_expr(law.rhs)}"
            for law in laws.values()
        )
    if not lines and name in views:
        view = views[name]
        lines.append(
            f"view {name!r} states structural laws on the items of "
            f"{view.codomain!r}; no deduction extends it"
        )
    return tuple(lines)


__all__ = [
    "CompositionError",
    "compose_deductions",
    "structural_summary",
]
