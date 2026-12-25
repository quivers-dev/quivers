"""The rule presentation of a ``deduction`` declaration.

A deduction is read once into a `RulePresentation`: judgment forms for
its items, one rule per sequent, and an axiom slot per kind of input. A
deduction ``T -> T`` derives terms of ``T``, so every item whose head holds
no chart position, such as ``X/Y`` or an atom, is an instance of one form,
`TERM_ITEM`, whose argument is the term; a variable that is an item is
then the same variable as anywhere inside a term. An item whose head holds
positions, such as a lexicon's ``span(i, j, c)``, is a form of its own, and
a bare variable item ranges over the term form and those forms.
Everything else reads the presentation: the agenda compiler derives its
`InferenceRule` patterns from the rules' judgments, and the QIEC
elaboration derives its pattern records from them, so a pattern is
converted from the source in exactly one place.

Items and their arguments are index terms. A slot that holds a chart
position (`position_slots`) is a natural number, and one that holds an
integer or a string is an index of the integer or the string sort; every
other argument is a term of one closed sort, ``Term``, whose constructors
are the atoms and applied symbols the declaration mentions. Each head symbol, of a
judgment form or of a ``Term`` constructor, keeps the `TermForm` it was
written in, which says how the chart representation of
`quivers.dsl.compiler._deduction_terms` spells it: an atom, a numeral, a
slash, a product, or an application.

A deduction's ``binders`` bind a name in their first argument, scoped
over their other arguments, in a premise or a conclusion alike. A bound
name is no pattern variable: its occurrences are the de Bruijn terms
``bound(k)``, ``k`` the number of binders between an occurrence and its
own, and a binder's first slot is ``bound(0)``. A conclusion may thus
introduce a binder no premise matches, as composition's
``Lam(z, App(F, App(G, Var(z))))`` does, and alpha-equivalent rules are
one rule. A pattern variable matched under binders refers to them by
number, so it is used under as many binders as it is matched under, or
outside every binder, where those references are free (a contraction
``App(Lam(V, B), A) |- B`` drops the abstraction and leaves ``B``'s
references to it free in both engines); one matched outside every binder
holds a closed term and may go anywhere.

Reading costs time linear in the size of the declaration, after the
fixed point of `position_slots`, and the presentation is then validated
once by `RulePresentation`; spelling a judgment costs the size of its
arguments.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Literal

import itertools

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    NatSlot,
    SubItemSlot,
    LetExprCall,
    LetExprNode,
    LetExprVar,
    LexiconCategoryFixed,
    ObjectEffectApply,
    OptionName,
    ObjectExpr,
    ObjectInstantiation,
    ObjectProduct,
    ObjectScope,
    ObjectSlash,
    ObjectOffset,
    ObjectText,
    QiecUserIndexSort,
    SequentRule,
    INT_FIELD,
    SCALAR_FIELDS,
    TEXT_FIELD,
    TypeName,
)
from quivers.dsl.ast_nodes import RuleView as WrittenView
from quivers.dsl.compiler._deduction_positions import (
    BOUND_SYMBOL,
    SPAN_SYMBOL,
    PositionSlots,
    has_lexicon,
    is_pattern_variable,
    misplaced_positions,
    pattern_arguments,
    pattern_symbol,
    position_slots,
)
from quivers.dsl.compiler._deduction_productions import render_pattern
from quivers.dsl.compiler._deduction_terms import (
    atom_term,
    chart_of_ground,
    ground_of_chart,
    variable_term,
)
from quivers.dsl.compiler._lexicon_files import load_lexicon_tsv
from quivers.dsl.compiler._options import find_option, get_option_flag
from quivers.dsl.deduction_data import occurring_variable_sorts, variable_sorts
from quivers.dsl.deduction_structure import merge_structures
from quivers.dsl.deduction_schemata import (
    SHARED_OPTION,
    USES_OPTION,
    SchemaError,
    scoped_binders,
    shared_weight_key,
)
from quivers.qiec._deduction_guards import (
    GuardScope,
    _matched_arguments,
    abstract_callees,
    total_callees,
    matched_type,
    scoped_guard,
)
from quivers._values import HeldValue
from quivers.qiec._models import QiecModel
from quivers.qiec.contracts import ParameterId, PresentationId
from quivers.qiec.declarations import FieldDef
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId
from quivers.qiec.kinds import (
    INT_SORT,
    NAT,
    TEXT,
    IndexBinder,
    IndexSort,
    IntSort,
    TextSort,
    BinderDepths,
    UserIndexSort,
)
from quivers.qiec.module import NamedComputation
from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralLaw,
    StructuralLaws,
    StructuralOperation,
    StructuralQuotient,
    TermPattern,
)
from quivers.qiec.rules import (
    AxiomSlot,
    Binding,
    ComputedRuleWeight,
    Judgment,
    JudgmentDecl,
    Premise,
    Rule,
    RuleError,
    RulePresentation,
    RuleScope,
    RuleView,
    Ground,
    SideCondition,
    evaluate_index,
    abstraction_body,
    abstraction_indices,
    abstraction_parameters,
    match_index,
    text_ground,
)
from quivers.qiec.types import (
    BOOL,
    STRING,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    instantiate_indices,
    render_static,
    scalar_sort_type,
)
from quivers.stochastic.agenda import Bindings, Computed, Pattern, Wildcard
from quivers.stochastic.indexed import index_variables
from quivers.structural.binding import level_name

TERM_SORT = "Term"
"""The name of the closed sort of a deduction's non-position arguments."""

BARE = ""
"""The head of an item that is a bare variable or numeral as read, before
its rule is expanded over the forms it ranges over."""

TERM_ITEM = "_term"
"""The judgment form of the items that are terms: an item whose head holds
no position is the term itself, as the deduction's signature declares."""

FORM_VARIABLE = "_form"
"""The prefix of the variables a span pattern gains for its logical form."""

_SCALAR_SORTS: Mapping[str, IntSort | TextSort] = MappingProxyType(
    {INT_FIELD: INT_SORT, TEXT_FIELD: TEXT}
)
"""The index sort of the data without constructors, by its key."""

_SCALAR_NAMES: Mapping[str, str] = MappingProxyType(
    {INT_FIELD: "an integer", TEXT_FIELD: "a string"}
)
"""The data without constructors as a diagnostic names a value, by its key."""

type FormKind = Literal["atom", "numeral", "slash", "product", "application"]
"""How a head symbol is written."""


class DeductionPresentationError(ValueError):
    """A deduction has no rule presentation.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        The source line.
    col : int
        The source column.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


class TermForm(QiecModel):
    """How one head symbol is written in the source.

    Parameters
    ----------
    kind : FormKind
        An atom, a numeral, a slash, a product, or an application.
    text : str
        The atom's name, the numeral's digits, the slash (``"/"`` or
        ``"\\\\"``), or the applied symbol; empty for a product.
    """

    kind: FormKind
    text: str = ""


class DeductionRule(QiecModel):
    """One sequent of a deduction, or one instance of it: its rule and options.

    A sequent whose premise or conclusion is a bare variable ranges over
    every judgment form, so it is the family of its instances, one per
    choice of a form for each such variable; each instance is a rule of
    the presentation with the sequent's weight parameter.

    Parameters
    ----------
    rule : Rule
        The rule of the presentation.
    source : SequentRule
        The declaration.
    index : int
        The declaration's position among the deduction's rules; the
        instances of a rule whose item is a bare variable share it.
    learnable : bool
        Whether the rule reads a learned weight: keyed by its bindings, or
        the weight family ``shared`` names.
    bounded : bool
        Whether that weight is bounded below one per firing.
    parent : str or None
        The rule whose weight on the same bindings is added, if any.
    shared : str or None
        The weight family and index the rule's ``shared`` pragma reads
        (`quivers.dsl.deduction_schemata.shared_weight_key`), whose one
        weight every rule naming it reads, whatever its bindings.
    budgets : tuple of str
        The budgets the rule's ``uses`` pragmas name: each application of
        the rule spends one unit of each, counted per derivation branch,
        and a query supplies each budget's value (`rule_budgets`).
    """

    rule: Rule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    source: SequentRule = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    index: int
    learnable: bool
    bounded: bool
    parent: str | None
    shared: str | None = None
    budgets: tuple[str, ...] = ()

    @property
    def weighted(self) -> bool:
        """Whether the rule reads a learned weight, its own or a parent's.

        Returns
        -------
        bool
            ``learnable`` or a parent.
        """
        return self.learnable or self.parent is not None


class DeductionPresentation(QiecModel):
    """A deduction read into its rule presentation.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    rules : tuple of DeductionRule
        Its rules with their options, in source order.
    forms : Mapping of str to TermForm
        How each head symbol, of a judgment form or a ``Term``
        constructor, is written.
    slots : PositionSlots
        Which slot of each applied symbol holds a position.
    uses_forms : bool
        Whether span items carry a logical form slot.
    atoms : frozenset of str
        The declared atoms; every other identifier is a variable.
    lexical_arities : Mapping of str to int
        The checked arities supplied by closed lexical forms.
    binders : frozenset of str
        The constructors whose first argument binds a name.
    """

    presentation: RulePresentation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rules: tuple[DeductionRule, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    forms: Mapping[str, TermForm] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    slots: PositionSlots = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    uses_forms: bool
    atoms: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lexical_arities: Mapping[str, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    binders: frozenset[str] = dx.field(
        default=frozenset(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def budgets(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """The presentation rules that count toward budgets, with the budgets.

        Returns
        -------
        tuple of tuple of str and tuple of str
            Each rule whose declaration has a ``uses`` pragma, by its
            presentation name, with the budgets it names, in rule order.
        """
        return tuple(
            (item.rule.name, item.budgets) for item in self.rules if item.budgets
        )

    def budget_reason(self) -> str | None:
        """Why the deduction runs only through queries that take budgets.

        Returns
        -------
        str or None
            None when no rule counts toward a budget; otherwise the first
            such rule and its budgets, in words.
        """
        bounded = next((item for item in self.rules if item.budgets), None)
        if bounded is None:
            return None
        names = ", ".join(map(repr, bounded.budgets))
        return (
            f"rule {bounded.source.name!r} bounds its uses per derivation branch "
            f"by the budget {names}, whose value a query supplies"
        )

    @property
    def families(self) -> Mapping[FamilyId, JudgmentDecl]:
        """The judgment forms by identity.

        Returns
        -------
        Mapping of FamilyId to JudgmentDecl
            The presentation's table.
        """
        return self.presentation.judgments_by_id

    def chart_pattern(self, judgment: Judgment) -> Pattern:
        """The agenda pattern of a judgment.

        Parameters
        ----------
        judgment : Judgment
            A judgment of the presentation.

        Returns
        -------
        Pattern
            The item in the chart representation, with a `Wildcard` per
            variable: a term item is its term.
        """
        head = self.families[judgment.family].name
        if head == TERM_ITEM:
            (term,) = judgment.arguments
            spelled = self.chart_term(term)
            assert isinstance(spelled, tuple | Wildcard)
            return spelled
        return self._spelled(
            head, tuple(self.chart_term(term) for term in judgment.arguments)
        )

    def chart_quotient(self) -> StructuralQuotient | None:
        """The structural quotient of the chart representation.

        Returns
        -------
        StructuralQuotient or None
            The quotient by the presentation's laws, its patterns spelled
            as `chart_pattern` spells terms, or ``None`` when the
            presentation has no laws.
        """
        laws = self.presentation.laws
        if not laws.operations:
            return None
        return StructuralQuotient(
            tuple(
                (
                    operation.name,
                    _hole_pattern(self.chart_term(operation.template)),
                    operation.holes,
                )
                for operation in laws.operations
            ),
            tuple(
                (
                    law.name,
                    _hole_pattern(self.chart_term(law.lhs)),
                    _hole_pattern(self.chart_term(law.rhs)),
                )
                for law in laws.laws
            ),
            laws.class_limit,
        )

    def chart_term(
        self, term: IndexTerm, depth: int = 0
    ) -> Pattern | Computed | Ground:
        """The chart representation of an index term.

        The chart names a bound variable by its level
        (`quivers.structural.binding.level_name`), the number of binders
        outside its own, so a binder's slot is named by the binders
        around it and a ``bound(k)`` occurrence by the level ``k``
        binders out.

        Parameters
        ----------
        term : IndexTerm
            A rule's argument.
        depth : int
            The number of binders around the term within its item.

        Returns
        -------
        Pattern or Computed or Ground
            A position, a `Wildcard`, a string, a spelled term, or the
            computed position of an instantiation.

        Raises
        ------
        TypeError
            If the term is not of a form a deduction writes.
        """
        if isinstance(term, IndexVariable):
            return Wildcard(name=term.name)
        if isinstance(term, IndexLiteral):
            if isinstance(term.value, int):
                return term.value
            if term.sort == TEXT:
                return text_ground(term.value)
            return self._spelled(term.value, ())
        if isinstance(term, IndexConstructor):
            if term.name == BOUND_SYMBOL:
                (index,) = term.arguments
                assert isinstance(index, IndexLiteral)
                return variable_term(level_name(depth - 1 - int(index.value)))
            if term.name in self.binders:
                _slot, *body = term.arguments
                return self._spelled(
                    term.name,
                    (
                        variable_term(level_name(depth)),
                        *(self.chart_term(item, depth + 1) for item in body),
                    ),
                )
            return self._spelled(
                term.name,
                tuple(self.chart_term(item, depth) for item in term.arguments),
            )
        if isinstance(term, IndexInstantiation):
            return _computed(term)
        if isinstance(term, IndexSum):
            return _offset(term)
        raise TypeError(f"a deduction writes no index term {term!r}")

    def _spelled(
        self, head: str, arguments: tuple[Pattern | Computed | Ground, ...]
    ) -> Pattern:
        """Spell a head symbol applied to arguments as it was written.

        Parameters
        ----------
        head : str
            The head symbol.
        arguments : tuple of Pattern, Computed or Ground
            Its spelled arguments.

        Returns
        -------
        Pattern
            The spelling the chart representation uses for its form.
        """
        form = self.forms[head]
        if form.kind == "atom":
            return atom_term(form.text)
        if form.kind == "numeral":
            return ("literal", int(form.text))
        if form.kind == "slash":
            return (form.text, *arguments)
        if form.kind == "product":
            return ("product", arguments)
        return (form.text, *arguments)


def _computed(term: IndexInstantiation) -> Computed:
    """The chart position of an instantiation of a term of a syntax.

    Parameters
    ----------
    term : IndexInstantiation
        The instantiation.

    Returns
    -------
    Computed
        The position: substitution computes it from the body and the
        values, and an abstraction solves for its body, with no free
        occurrence of the variables it names, once their indices are
        bound.
    """
    names = tuple(sorted(index_variables(term)))
    key = (
        f"#{render_static(term.body)}"
        f"[{', '.join(render_static(value) for value in term.values)}]"
        f"^{term.depth}"
    )

    def compute(bindings: Bindings) -> HeldValue:
        """The instantiation's value under bindings.

        Parameters
        ----------
        bindings : Bindings
            Values of its variables, as the chart holds them.

        Returns
        -------
        HeldValue
            The instantiated term, as the chart holds it.
        """
        return chart_of_ground(
            evaluate_index(
                term, {name: ground_of_chart(bindings[name]) for name in names}
            )
        )

    indices = abstraction_indices(term)
    if indices is None or not isinstance(term.body, IndexVariable):
        return Computed(key=key, names=names, compute=compute)
    body = term.body.name
    reads = tuple(
        sorted({name for index in indices for name in index_variables(index)})
    )

    def solve(value: HeldValue, bindings: Bindings) -> dict[str, HeldValue] | None:
        """The body a value instantiates, with no free occurrence of the variables.

        Parameters
        ----------
        value : HeldValue
            The matched value, as the chart holds it.
        bindings : Bindings
            The wildcards bound so far, which fix the indices of the
            abstracted variables.

        Returns
        -------
        dict of str to HeldValue or None
            The body bound to its variable, or ``None`` when the indices
            name no distinct variables or another variable bound around
            the occurrence occurs in the value.
        """
        binding = {name: ground_of_chart(bindings[name]) for name in reads}
        parameters = abstraction_parameters(term, binding)
        assert parameters is not None
        found = abstraction_body(term, ground_of_chart(value), parameters)
        return None if found is None else {body: chart_of_ground(found)}

    return Computed(
        key=key,
        names=names,
        compute=compute,
        binds=(body,),
        solve=solve,
        reads=reads,
    )


def _offset(term: IndexSum) -> Computed:
    """The chart position of a number written ``N + k``.

    Parameters
    ----------
    term : IndexSum
        The sum, a variable plus a numeral.

    Returns
    -------
    Computed
        The position: in a conclusion the variable's number plus ``k``; in
        a premise it matches a number of at least ``k`` and binds the
        variable to the number less ``k``.
    """
    (name,) = tuple(index_variables(term))

    def compute(bindings: Bindings) -> HeldValue:
        """The sum under bindings.

        Parameters
        ----------
        bindings : Bindings
            The variable's value, as the chart holds it.

        Returns
        -------
        HeldValue
            The number.
        """
        return chart_of_ground(
            evaluate_index(term, {name: ground_of_chart(bindings[name])})
        )

    def solve(value: HeldValue, bindings: Bindings) -> dict[str, HeldValue] | None:
        """The variable's number, when the value is a large enough number.

        Parameters
        ----------
        value : HeldValue
            The matched value, as the chart holds it.
        bindings : Bindings
            The wildcards bound so far, which the sum does not read.

        Returns
        -------
        dict of str to HeldValue or None
            The variable bound to the value less ``k``, or ``None`` when
            the value is below ``k``.
        """
        del bindings
        binding: Binding = {}
        if not match_index(term, ground_of_chart(value), binding, premise=True):
            return None
        return {name: chart_of_ground(binding[name])}

    return Computed(
        key=f"#{render_static(term)}",
        names=(name,),
        compute=compute,
        binds=(name,),
        solve=solve,
    )


def _hole_pattern(pattern: Pattern | Computed | Ground) -> TermPattern:
    """A chart pattern with its wildcards as the quotient's variables.

    Parameters
    ----------
    pattern : Pattern or Computed or Ground
        A chart pattern or a part of one.

    Returns
    -------
    TermPattern
        The same pattern with each `Wildcard` a `PatternHole`, and each computed
        position a `PatternHole` of its own.
    """
    if isinstance(pattern, Wildcard):
        return PatternHole(name=pattern.name)
    if isinstance(pattern, Computed):
        return PatternHole(name=pattern.key)
    if isinstance(pattern, tuple):
        return tuple(_hole_pattern(item) for item in pattern)
    return pattern


class _Reader:
    """Reads one declaration's patterns into index terms.

    Parameters
    ----------
    decl : DeductionDecl
        The declaration.
    """

    def __init__(self, decl: DeductionDecl) -> None:
        self.decl = decl
        self.atoms = frozenset(
            (*decl.atoms, *(item.name for item in decl.item_constructors))
        )
        self.slots = position_slots(decl)
        # A numeral inside an undeclared term, as in Comp(1,F,G), is
        # schema data. Preserve its Term spelling and reject using the
        # same slot for a position. Declaring Int removes that ambiguity.
        self.term_positions = {
            (symbol, index)
            for symbol, flags in self.slots.items()
            for index, positional in enumerate(flags)
            if positional
        }
        labels = {
            data.label(constructor.name): constructor
            for data in decl.data
            for constructor in data.constructors
        }
        # The slots that hold an integer or a string, with its key: an item
        # slot the data inference typed so, and such a field of a data
        # constructor.
        self.scalar_slots: dict[tuple[str, int], str] = {
            (slot.symbol, slot.slot): slot.key
            for slot in decl.data_slots
            if slot.key in SCALAR_FIELDS
        } | {
            (label, index): field
            for label, constructor in labels.items()
            for index, field in enumerate(constructor.fields)
            if field in SCALAR_FIELDS
        }
        declared = {item.name for item in decl.item_constructors} | set(labels)
        pending = [
            argument
            for rule in decl.rules
            for expr in rule.patterns
            for argument in pattern_arguments(expr)
        ]
        while pending:
            expr = pending.pop()
            symbol = pattern_symbol(expr)
            if symbol is None:
                continue
            for index, argument in enumerate(pattern_arguments(expr)):
                if (
                    symbol not in declared
                    and isinstance(argument, TypeName)
                    and argument.name.isdigit()
                ):
                    self.term_positions.discard((symbol, index))
                pending.append(argument)
        self.forms = {
            item.name: TermForm(kind="application", text=item.name)
            for item in decl.item_constructors
        }
        self.term_arities = {
            item.name: len(item.slots) for item in decl.item_constructors
        }
        for label, constructor in labels.items():
            self.forms[label] = TermForm(
                kind="application" if constructor.fields else "atom", text=label
            )
            self.term_arities[label] = len(constructor.fields)
        self.lexical_arities: dict[str, int] = {}
        self.families: dict[str, list[bool]] = {}
        self.uses_forms = bool(decl.binders) or any(
            isinstance(pattern, ObjectEffectApply)
            and pattern.effect == SPAN_SYMBOL
            and len(pattern.args) >= 4
            for rule in decl.rules
            for pattern in rule.patterns
        )
        self.fresh = 0
        self.binders = frozenset(decl.binders)
        self.bound_names: set[str] = set()
        self.depths: dict[str, list[tuple[bool, int]]] = {}
        self.concluding = False
        # The variables the scopes of a syntax bind around the argument being
        # read, each with its sort, innermost last.
        self.scoped: list[tuple[str, str]] = []
        # The variable spaces of the ``Term`` sort: every sort a syntax the
        # deduction holds binds a variable of, each numbered on its own.
        self.variable_sorts = variable_sorts(decl.data)
        self.variable_labels = {
            data.label(constructor.name): self.variable_sorts.index(data.key)
            for data in decl.data
            for constructor in data.constructors
            if constructor.variable
        }
        self.binding_labels = {
            data.label(constructor.name): tuple(
                self.scope_of(scope) for scope in constructor.binds
            )
            for data in decl.data
            for constructor in data.constructors
            if constructor.binds
        }
        # The fields of a syntax constructor that name a variable by its
        # index, which shifting and substitution renumber.
        self.reference_positions = {
            (data.label(constructor.name), position): sort
            for data in decl.data
            for constructor in data.constructors
            for position, sort in enumerate(constructor.references)
            if sort
        }

    def scope_of(self, sorts: Iterable[str]) -> BinderDepths:
        """The number of variables of each space among some variables.

        Parameters
        ----------
        sorts : Iterable of str
            The variables' sorts.

        Returns
        -------
        BinderDepths
            One count per space.
        """
        counts = Counter(sorts)
        return tuple(counts[sort] for sort in self.variable_sorts)

    def scoped_variable(self, name: str) -> tuple[str, int] | None:
        """The variable a name stands for under the scopes being read.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        tuple of str and int, or None
            The variable's sort and its de Bruijn index, the number of
            variables of that sort bound inside its own binder, or ``None``
            for a name no scope binds.
        """
        inner: Counter[str] = Counter()
        for bound, sort in reversed(self.scoped):
            if bound == name:
                return sort, inner[sort]
            inner[sort] += 1
        return None

    def start_rule(self) -> None:
        """Forget the bound names and binder depths of the previous rule."""
        self.bound_names = set()
        self.depths = {}
        self.concluding = False
        self.scoped = []

    def bound(self, index: int, node: SequentRule | DeductionDecl) -> _Read:
        """The occurrence of a bound name, by de Bruijn index.

        Parameters
        ----------
        index : int
            The number of binders between the occurrence and its own.
        node : SequentRule or DeductionDecl
            The rule.

        Returns
        -------
        _Read
            ``bound(index)``.
        """
        numeral = str(index)
        self.form(BOUND_SYMBOL, TermForm(kind="application", text=BOUND_SYMBOL), node)
        self._arity(BOUND_SYMBOL, 1, node)
        self.form(numeral, TermForm(kind="numeral", text=numeral), node)
        self._arity(numeral, 0, node)
        return _Read(
            kind="application",
            name=BOUND_SYMBOL,
            arguments=(_Read(kind="constant", name=numeral),),
        )

    def check_binding(self, rule: SequentRule, variables: dict[str, bool]) -> None:
        """Refuse a rule whose bound names and binder depths do not agree.

        Parameters
        ----------
        rule : SequentRule
            The rule just read.
        variables : dict of str to bool
            Its pattern variables.

        Raises
        ------
        DeductionPresentationError
            If a name is both bound and a pattern variable, a pattern
            variable is matched under two numbers of binders, or one
            matched under binders is used under a different nonzero
            number.
        """
        both = sorted(self.bound_names & set(variables))
        if both:
            self.fail(
                f"rule {rule.name!r} binds {', '.join(both)!r} and also uses it "
                "as a pattern variable outside its binder",
                rule,
            )
        for name, occurrences in self.depths.items():
            matched = sorted(
                {depth for concluding, depth in occurrences if not concluding}
            )
            if len(matched) > 1:
                self.fail(
                    f"rule {rule.name!r} matches {name!r} under {matched[0]} and "
                    f"under {matched[-1]} binders; a matched term refers to the "
                    "binders around it by number, so it is matched under one",
                    rule,
                )
            if not matched or not matched[0]:
                continue
            moved = sorted(
                {
                    depth
                    for concluding, depth in occurrences
                    if concluding and depth not in (0, matched[0])
                }
            )
            if moved:
                self.fail(
                    f"rule {rule.name!r} matches {name!r} under {matched[0]} "
                    f"binders and uses it under {moved[0]}; a matched term "
                    "refers to the binders around it by number, so it is used "
                    "under as many or outside every binder",
                    rule,
                )

    def fail(self, message: str, node: SequentRule | DeductionDecl) -> None:
        """Refuse the declaration.

        Parameters
        ----------
        message : str
            What is wrong.
        node : SequentRule or DeductionDecl
            Where.

        Raises
        ------
        DeductionPresentationError
            Always.
        """
        raise DeductionPresentationError(
            f"deduction {self.decl.name!r}: {message}", node.line, node.col
        )

    def form(
        self, head: str, form: TermForm, node: SequentRule | DeductionDecl
    ) -> None:
        """Record how a head symbol is written.

        Parameters
        ----------
        head : str
            The symbol.
        form : TermForm
            Its form.
        node : SequentRule
            The rule that writes it.

        Raises
        ------
        DeductionPresentationError
            If the symbol is written in two forms.
        """
        known = self.forms.setdefault(head, form)
        if known != form:
            self.fail(f"{head!r} is written both as {known.kind} and {form.kind}", node)

    def _arity(
        self, symbol: str, arity: int, node: SequentRule | DeductionDecl
    ) -> None:
        """Register the exact rank of one actually used term constructor."""
        known = self.term_arities.setdefault(symbol, arity)
        if known != arity:
            self.fail(
                f"term constructor {symbol!r} has conflicting arities {known} and {arity}",
                node,
            )

    def lexical_form(self, form: LetExprNode | None) -> None:
        """Include the constructor ranks of one entirely closed lexical form."""
        if not self.uses_forms or form is None:
            return
        ranks: list[tuple[str, int]] = []
        pending = [form]
        while pending:
            node = pending.pop()
            if isinstance(node, LetExprVar) and node.name in self.atoms:
                ranks.append((node.name, 0))
            elif (
                isinstance(node, LetExprCall)
                and not node.arg_names
                and node.func not in self.decl.binders
            ):
                ranks.append((node.func, len(node.args)))
                pending.extend(reversed(node.args))
            else:
                # Explicit binders and integer fields use their existing value
                # representation. They do not inhabit the homogeneous Term sort.
                return
        for symbol, arity in ranks:
            self._arity(symbol, arity, self.decl)
            self.lexical_arities[symbol] = arity
            self.forms.setdefault(
                symbol,
                TermForm(kind="application" if arity else "atom", text=symbol),
            )

    def term(
        self,
        expr: ObjectExpr,
        position: bool,
        variables: dict[str, bool],
        node: SequentRule | DeductionDecl,
        scope: tuple[str, ...] = (),
        scalar: str = "",
    ) -> _Read:
        """The argument as read.

        Parameters
        ----------
        expr : ObjectExpr
            The argument as written.
        position : bool
            Whether its slot holds a position.
        variables : dict of str to bool
            Whether each of the rule's variables is a position, extended in place.
        node : SequentRule or DeductionDecl
            The rule, or the declaration for a lexicon category.
        scope : tuple of str
            The names the binders around the argument bind, innermost last.
        scalar : str
            The key of the integers or the strings its slot holds, empty
            for any other slot.

        Returns
        -------
        _Read
            The argument.

        Raises
        ------
        DeductionPresentationError
            If a variable is both a position and a term, a string or an
            integer slot holds something other than such a literal or a
            variable, a string is written in a slot that holds none, or the
            argument has a form the pattern language does not cover.
        """
        if scalar:
            return self.scalar(expr, scalar, variables, node, scope)
        if isinstance(expr, ObjectScope):
            self.scoped.extend(zip(expr.names, expr.variables, strict=True))
            try:
                return self.term(expr.body, False, variables, node, scope)
            finally:
                del self.scoped[len(self.scoped) - len(expr.names) :]
        if isinstance(expr, TypeName):
            found = self.scoped_variable(expr.name)
            if found is not None:
                if position:
                    self.fail(
                        f"rule {node.name!r} uses the bound variable "
                        f"{expr.name!r} as a chart position",
                        node,
                    )
                sort, index = found
                label = next(
                    label
                    for label, space in self.variable_labels.items()
                    if self.variable_sorts[space] == sort
                )
                return _Read(
                    kind="bound",
                    name=label,
                    arguments=(_Read(kind="numeral", name=str(index)),),
                )
        if isinstance(expr, ObjectInstantiation):
            known = variables.setdefault(expr.variable, False)
            if known:
                self.fail(
                    f"rule {node.name!r} uses {expr.variable!r} both as a position "
                    "and as a term",
                    node,
                )
            return _Read(
                kind="instantiation",
                name=expr.variable,
                depth=self.scope_of(sort for _, sort in self.scoped),
                arguments=tuple(
                    self.term(value, False, variables, node, scope)
                    for value in expr.values
                ),
                parameters=expr.parameters,
            )
        if isinstance(expr, ObjectOffset):
            if not position:
                self.fail(
                    f"{self.owner(node)} puts the number {render_pattern(expr)} in a "
                    "slot that holds no number",
                    node,
                )
            known = variables.setdefault(expr.variable, True)
            if not known:
                self.fail(
                    f"rule {node.name!r} uses {expr.variable!r} both as a position "
                    "and as a term",
                    node,
                )
            return _Read(
                kind="offset",
                name=expr.variable,
                position=True,
                arguments=(_Read(kind="numeral", name=str(expr.offset)),),
            )
        if isinstance(expr, ObjectText):
            self.fail(
                f"{self.owner(node)} puts the string {render_pattern(expr)} in a "
                "slot that holds no string",
                node,
            )
        if is_pattern_variable(expr, self.atoms):
            assert isinstance(expr, TypeName)
            if expr.name in scope:
                if position:
                    self.fail(
                        f"rule {node.name!r} uses a bound name as a chart position",
                        node,
                    )
                return self.bound(scope[::-1].index(expr.name), node)
            self.depths.setdefault(expr.name, []).append((self.concluding, len(scope)))
            known = variables.setdefault(expr.name, position)
            if known != position:
                self.fail(
                    f"rule {node.name!r} uses {expr.name!r} both as a position and "
                    "as a term",
                    node,
                )
            return _Read(kind="variable", name=expr.name, position=position)
        if position and not (isinstance(expr, TypeName) and expr.name.isdigit()):
            self.fail(
                f"{self.owner(node)} puts {render_pattern(expr)!r} in a chart "
                "position slot, which takes a position variable or a natural number",
                node,
            )
        if isinstance(expr, TypeName):
            if expr.name.isdigit() and position:
                return _Read(kind="numeral", name=expr.name, position=True)
            kind: FormKind = "numeral" if expr.name.isdigit() else "atom"
            self.form(expr.name, TermForm(kind=kind, text=expr.name), node)
            self._arity(expr.name, 0, node)
            return _Read(kind="constant", name=expr.name)
        symbol = pattern_symbol(expr)
        if symbol is None:
            self.fail(
                f"rule {node.name!r} has a pattern of kind {expr.kind!r}, which the "
                "pattern language does not cover",
                node,
            )
        assert symbol is not None
        self.form(symbol, _form_of(expr), node)
        written = pattern_arguments(expr)
        if symbol in self.binders:
            name = written[0] if written else None
            if name is None or not is_pattern_variable(name, self.atoms):
                self.fail(
                    f"rule {node.name!r}: binder {symbol!r} binds a name in its "
                    "first argument",
                    node,
                )
            assert isinstance(name, TypeName)
            self.bound_names.add(name.name)
            arguments = (
                self.bound(0, node),
                *(
                    self.term(
                        argument,
                        (symbol, index) in self.term_positions,
                        variables,
                        node,
                        (*scope, name.name),
                        self.scalar_slots.get((symbol, index), ""),
                    )
                    for index, argument in enumerate(written[1:], 1)
                ),
            )
        else:
            arguments = tuple(
                self.reference(argument, sort, variables, node)
                if (sort := self.reference_positions.get((symbol, index))) is not None
                else self.term(
                    argument,
                    (symbol, index) in self.term_positions,
                    variables,
                    node,
                    scope,
                    self.scalar_slots.get((symbol, index), ""),
                )
                for index, argument in enumerate(written)
            )
        self._arity(symbol, len(arguments), node)
        return _Read(kind="application", name=symbol, arguments=arguments)

    def reference(
        self,
        expr: ObjectExpr,
        sort: str,
        variables: dict[str, bool],
        node: SequentRule | DeductionDecl,
    ) -> _Read:
        """An argument of an index sort, which names a variable, as read.

        Parameters
        ----------
        expr : ObjectExpr
            The argument as written: a name a scope binds, or a number.
        sort : str
            The index sort.
        variables : dict of str to bool
            Whether each of the rule's variables is a position, extended in
            place.
        node : SequentRule or DeductionDecl
            The rule, or the declaration for a lexicon category.

        Returns
        -------
        _Read
            The variable's index.

        Raises
        ------
        DeductionPresentationError
            If a scope binds a variable of the sort around a pattern
            variable or a sum: its value would be the index inside that
            scope, which means another variable outside it.
        """
        found = self.scoped_variable(expr.name) if isinstance(expr, TypeName) else None
        if found is not None:
            return _Read(kind="numeral", name=str(found[1]), position=True)
        around = next((name for name, bound in self.scoped if bound == sort), None)
        if around is not None and (
            isinstance(expr, ObjectOffset) or is_pattern_variable(expr, self.atoms)
        ):
            self.fail(
                f"{self.owner(node)} writes {render_pattern(expr)!r} for a variable "
                f"of {sort} inside the scope of {around!r}, where the number of a "
                "variable differs from its number outside; name the variable, or "
                "bind the whole body with an instantiation",
                node,
            )
        return self.term(expr, True, variables, node)

    @staticmethod
    def owner(node: SequentRule | DeductionDecl) -> str:
        """Name the rule or lexicon category a diagnostic blames.

        Parameters
        ----------
        node : SequentRule or DeductionDecl
            The rule, or the declaration for a lexicon category.

        Returns
        -------
        str
            ``rule 'NAME'`` or ``a lexicon category``.
        """
        return (
            f"rule {node.name!r}"
            if isinstance(node, SequentRule)
            else ("a lexicon category")
        )

    def scalar(
        self,
        expr: ObjectExpr,
        key: str,
        variables: dict[str, bool],
        node: SequentRule | DeductionDecl,
        scope: tuple[str, ...],
    ) -> _Read:
        """An argument in a slot that holds an integer or a string, as read.

        Parameters
        ----------
        expr : ObjectExpr
            The argument as written.
        key : str
            What the slot holds, ``"Int"`` or ``"String"``.
        variables : dict of str to bool
            Whether each of the rule's variables is a position, extended in
            place.
        node : SequentRule or DeductionDecl
            The rule, or the declaration for a lexicon category.
        scope : tuple of str
            The names the binders around the argument bind.

        Returns
        -------
        _Read
            The literal, or a variable over the slot's values.

        Raises
        ------
        DeductionPresentationError
            If the argument is neither a literal of the slot's type nor a
            pattern variable, or names a bound name or a position.
        """
        held = _SCALAR_NAMES[key]
        if key == TEXT_FIELD and isinstance(expr, ObjectText):
            return _Read(kind="literal", name=expr.value, scalar=key)
        if key == INT_FIELD and isinstance(expr, TypeName) and expr.name.isdigit():
            return _Read(kind="literal", name=expr.name, scalar=key)
        if not is_pattern_variable(expr, self.atoms) or (
            isinstance(expr, TypeName) and expr.name in scope
        ):
            self.fail(
                f"{self.owner(node)} puts {render_pattern(expr)!r} in a slot that "
                f"holds {held}, which takes {held} or a variable",
                node,
            )
        assert isinstance(expr, TypeName)
        if variables.setdefault(expr.name, False):
            self.fail(
                f"{self.owner(node)} uses {expr.name!r} both as a position and "
                f"as {held}",
                node,
            )
        return _Read(kind="variable", name=expr.name, scalar=key)

    def arguments(
        self,
        symbol: str,
        expr: ObjectExpr,
        variables: dict[str, bool],
        node: SequentRule | DeductionDecl,
    ) -> tuple[_Read, ...]:
        """The arguments of an applied symbol, as read.

        Parameters
        ----------
        symbol : str
            The symbol.
        expr : ObjectExpr
            The application.
        variables : dict of str to bool
            Whether each of the rule's variables is a position.
        node : SequentRule or DeductionDecl
            The rule.

        Returns
        -------
        tuple of _Read
            One per slot.
        """
        flags = self.slots.get(symbol, [])
        return tuple(
            self.term(
                argument,
                index < len(flags) and flags[index],
                variables,
                node,
                scalar=self.scalar_slots.get((symbol, index), ""),
            )
            for index, argument in enumerate(pattern_arguments(expr))
        )

    def judgment(
        self, expr: ObjectExpr, variables: dict[str, bool], node: SequentRule
    ) -> tuple[str, tuple[_Read, ...]]:
        """The head and arguments of an item pattern.

        A span pattern without its logical form slot gains a fresh
        variable there when the deduction's spans carry one.

        Parameters
        ----------
        expr : ObjectExpr
            The item as written.
        variables : dict of str to bool
            Whether each of the rule's variables is a position.
        node : SequentRule
            The rule.

        Returns
        -------
        tuple of str and tuple of _Read
            The judgment form's head and the arguments: `TERM_ITEM` and the
            term for an item whose head holds no position; the head and
            its arguments for one that holds positions; `BARE` and the
            variable or numeral for a bare one, which ranges over the
            forms.

        Raises
        ------
        DeductionPresentationError
            If a head is applied at two arities.
        """
        if isinstance(expr, TypeName):
            if is_pattern_variable(expr, self.atoms):
                self.families.setdefault(TERM_ITEM, [False])
                return BARE, (_Read(kind="variable", name=expr.name),)
            if expr.name.isdigit():
                self.families.setdefault(TERM_ITEM, [False])
                self.form(expr.name, TermForm(kind="numeral", text=expr.name), node)
                self._arity(expr.name, 0, node)
                return BARE, (_Read(kind="numeral", name=expr.name, position=True),)
        symbol = expr.name if isinstance(expr, TypeName) else pattern_symbol(expr)
        if symbol is not None and not any(self.slots.get(symbol, [])):
            self.families.setdefault(TERM_ITEM, [False])
            return TERM_ITEM, (self.term(expr, False, variables, node),)
        if isinstance(expr, TypeName):
            self.form(expr.name, TermForm(kind="atom", text=expr.name), node)
            head, arguments = expr.name, ()
        else:
            head = pattern_symbol(expr) or ""
            if not head:
                self.fail(
                    f"rule {node.name!r} has an item of kind {expr.kind!r}, which "
                    "the pattern language does not cover",
                    node,
                )
            self.form(head, _form_of(expr), node)
            arguments = self.arguments(head, expr, variables, node)
        if head == SPAN_SYMBOL and self.uses_forms and len(arguments) == 3:
            self.fresh += 1
            name = f"{FORM_VARIABLE}{self.fresh}"
            variables[name] = False
            arguments = (*arguments, _Read(kind="variable", name=name))
        flags = self.slots.get(head, [])
        positions = [
            index < len(flags) and flags[index] for index in range(len(arguments))
        ]
        known = self.families.setdefault(head, positions)
        if len(known) != len(positions):
            self.fail(
                f"{head!r} is applied to both {len(known)} and {len(positions)} "
                "arguments",
                node,
            )
        return head, arguments


class _Read(QiecModel):
    """An argument as read, before the ``Term`` sort is known.

    Parameters
    ----------
    kind : str
        ``"variable"``, ``"numeral"`` (a position), ``"offset"`` (a
        position variable plus the numeral its one argument is), ``"constant"``,
        ``"literal"`` (an integer or a string in a slot that holds one),
        ``"application"``, ``"bound"`` (a variable a scope of a syntax
        binds) or ``"instantiation"``.
    name : str
        The variable, the digits, the constant, the literal's text, the
        applied symbol, a bound variable's constructor label, or the
        instantiated variable.
    position : bool
        Whether a variable is a position.
    scalar : str
        For a literal, or a variable over integers or strings, the key of
        its type, ``"Int"`` or ``"String"``; empty otherwise.
    arguments : tuple of _Read
        An application's arguments, a bound variable's index as a numeral,
        or an instantiation's values.
    depth : BinderDepths
        The number of variables of each space bound around an instantiation.
    parameters : tuple of str
        The label of the variable constructor of each of an
        instantiation's values' types.
    """

    kind: Literal[
        "variable",
        "numeral",
        "offset",
        "constant",
        "literal",
        "application",
        "bound",
        "instantiation",
    ]
    name: str
    position: bool = False
    scalar: str = ""
    arguments: tuple[_Read, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    depth: BinderDepths = ()
    parameters: tuple[str, ...] = ()


def _form_of(expr: ObjectExpr) -> TermForm:
    """The form of an applied pattern.

    Parameters
    ----------
    expr : ObjectExpr
        A slash, a product, or an application.

    Returns
    -------
    TermForm
        Its form.
    """
    if isinstance(expr, ObjectSlash):
        return TermForm(kind="slash", text=expr.direction)
    if isinstance(expr, ObjectProduct):
        return TermForm(kind="product")
    assert isinstance(expr, ObjectEffectApply)
    return TermForm(kind="application", text=expr.effect)


def _index_term(read: _Read, sort: UserIndexSort | None) -> IndexTerm:
    """The index term of an argument as read.

    Parameters
    ----------
    read : _Read
        The argument.
    sort : UserIndexSort or None
        The ``Term`` sort, ``None`` when the deduction has no terms.

    Returns
    -------
    IndexTerm
        The term: a position is a natural number, an integer, a string or a
        variable over them is at their sort, and anything else is a
        ``Term``.
    """
    if read.kind == "numeral":
        return IndexLiteral(value=int(read.name), sort=NAT)
    if read.kind == "offset":
        return IndexSum(
            terms=(IndexVariable(name=read.name, sort=NAT),),
            constant=int(read.arguments[0].name),
        )
    if read.kind == "variable" and read.position:
        return IndexVariable(name=read.name, sort=NAT)
    if read.kind == "literal":
        return IndexLiteral(
            value=int(read.name) if read.scalar == INT_FIELD else read.name,
            sort=_SCALAR_SORTS[read.scalar],
        )
    if read.kind == "variable" and read.scalar:
        return IndexVariable(name=read.name, sort=_SCALAR_SORTS[read.scalar])
    assert sort is not None
    if read.kind == "bound":
        return IndexConstructor(
            name=read.name,
            arguments=(IndexLiteral(value=int(read.arguments[0].name), sort=NAT),),
            sort=sort,
        )
    if read.kind == "instantiation":
        return instantiate_indices(
            IndexVariable(name=read.name, sort=sort),
            tuple(_index_term(item, sort) for item in read.arguments),
            read.parameters,
            read.depth,
            sort,
        )
    if read.kind == "variable":
        return IndexVariable(name=read.name, sort=sort)
    if read.kind == "constant":
        return IndexLiteral(value=read.name, sort=sort)
    return IndexConstructor(
        name=read.name,
        arguments=tuple(_index_term(item, sort) for item in read.arguments),
        sort=sort,
    )


def _scalar_names(items: list[tuple[str, tuple[_Read, ...]]]) -> dict[str, str]:
    """The variables over integers and strings among items.

    Parameters
    ----------
    items : list of tuple of str and tuple of _Read
        A rule's premises and conclusion as read.

    Returns
    -------
    dict of str to str
        The key of the type of each variable that fills an integer or a
        string slot, by its name.
    """
    found: dict[str, str] = {}
    pending = [argument for _head, arguments in items for argument in arguments]
    while pending:
        read = pending.pop()
        if read.kind == "variable" and read.scalar:
            found[read.name] = read.scalar
        pending.extend(read.arguments)
    return found


def _bare_names(items: list[tuple[str, tuple[_Read, ...]]]) -> set[str]:
    """The bare variables among items.

    Parameters
    ----------
    items : list of tuple of str and tuple of _Read
        Items as read.

    Returns
    -------
    set of str
        The names of the items that are bare variables.
    """
    return {
        arguments[0].name
        for head, arguments in items
        if head == BARE and arguments[0].kind == "variable"
    }


def _instances(
    reader: _Reader,
    items: list[tuple[str, tuple[_Read, ...]]],
    forms: list[str],
    variables: dict[str, bool],
) -> list[dict[str, str]]:
    """Every choice of a judgment form for the bare items of a rule.

    A bare variable names one item, so its occurrences take one form. It
    is the term itself (`TERM_ITEM`) when it also occurs inside a term of
    the rule; otherwise it ranges over every form, the term form and the
    forms that hold positions. A bare numeral is the numeral as a term, or
    the position of a form of one position slot.

    Parameters
    ----------
    reader : _Reader
        The declaration's reader, whose families are complete.
    items : list of tuple of str and tuple of _Read
        The rule's premises and conclusion as read.
    forms : list of str
        The judgment forms in declaration order.
    variables : dict of str to bool
        The variables the rule's terms bind.

    Returns
    -------
    list of dict of str to str
        One assignment of a form to each bare variable or numeral, keyed
        by its text; a single empty assignment when there is none.
    """
    positioned = [form for form in forms if form != TERM_ITEM]
    choices: dict[str, list[str]] = {}
    for head, arguments in items:
        if head != BARE:
            continue
        (bare,) = arguments
        if bare.kind == "variable":
            choices[bare.name] = (
                [TERM_ITEM] if bare.name in variables else [TERM_ITEM, *positioned]
            )
            continue
        choices[bare.name] = [
            TERM_ITEM,
            *(form for form in positioned if reader.families[form] == [True]),
        ]
    names = sorted(choices)
    return [
        dict(zip(names, picked, strict=True))
        for picked in itertools.product(*(choices[name] for name in names))
    ]


def _instantiated(
    reader: _Reader,
    item: tuple[str, tuple[_Read, ...]],
    choice: dict[str, str],
    telescope: dict[str, bool],
) -> tuple[str, tuple[_Read, ...]]:
    """An item with its bare variable or numeral given a judgment form.

    A bare variable of the term form is the term variable itself. Of a
    form ``f`` that holds positions it becomes ``f`` applied to fresh
    variables, one per slot, a position where ``f`` has one; the same
    variable gets the same fresh variables wherever it occurs.

    Parameters
    ----------
    reader : _Reader
        The declaration's reader.
    item : tuple of str and tuple of _Read
        The item as read.
    choice : dict of str to str
        The form of each bare variable or numeral.
    telescope : dict of str to bool
        The instance's variables, extended in place with the fresh ones.

    Returns
    -------
    tuple of str and tuple of _Read
        The item's head and arguments.
    """
    head, arguments = item
    if head != BARE:
        return item
    (bare,) = arguments
    form = choice[bare.name]
    if form == TERM_ITEM:
        if bare.kind == "numeral":
            return form, (_Read(kind="constant", name=bare.name),)
        telescope[bare.name] = False
        return form, (_Read(kind="variable", name=bare.name),)
    if bare.kind == "numeral":
        return form, (bare,)
    fresh: list[_Read] = []
    for slot, position in enumerate(reader.families[form]):
        name = f"{bare.name}.{slot}"
        telescope[name] = position
        fresh.append(
            _Read(
                kind="variable",
                name=name,
                position=position,
                scalar=reader.scalar_slots.get((form, slot), ""),
            )
        )
    return form, tuple(fresh)


def rule_budgets(rule: SequentRule) -> tuple[str, ...]:
    """The budgets a rule's ``uses`` pragmas name.

    ``#[uses = budget]`` bounds the number of applications of the rule on
    each branch of a derivation by the value a query supplies for
    ``budget``; a rule may count toward several budgets, each named once.

    Parameters
    ----------
    rule : SequentRule
        The declaration.

    Returns
    -------
    tuple of str
        The budget names, in pragma order.

    Raises
    ------
    DeductionPresentationError
        If a ``uses`` entry does not name a budget, or names one twice.
    """
    names: list[str] = []
    for option in rule.options:
        if option.key != USES_OPTION:
            continue
        line, col = (option.line, option.col) if option.line else (rule.line, rule.col)
        if not isinstance(option.value, OptionName):
            raise DeductionPresentationError(
                f"rule {rule.name!r}: `uses` names the budget that bounds the "
                "rule's uses per derivation branch, as `#[uses = budget]`, and a "
                "query supplies its value",
                line,
                col,
            )
        if option.value.value in names:
            raise DeductionPresentationError(
                f"rule {rule.name!r} counts toward the budget "
                f"{option.value.value!r} twice; one application spends one unit "
                "of each budget it names",
                line,
                col,
            )
        names.append(option.value.value)
    return tuple(names)


def deduction_guard_names(decl: DeductionDecl) -> frozenset[str]:
    """Read the names used by a deduction's authored rule guards."""
    return frozenset(
        option.value.value
        for rule in decl.rules
        for option in rule.options
        if option.key == "guard" and isinstance(option.value, OptionName)
    )


def deduction_view_names(decl: DeductionDecl) -> frozenset[str]:
    """The computations whose values a deduction's rules match or conclude.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction, composed.

    Returns
    -------
    frozenset of str
        The computation of each `quivers.dsl.ast_nodes.RuleView`.
    """
    return frozenset(
        view.computation
        for rule in decl.rules
        for view in rule.views
        if view.computation
    )


def deduction_presentation(
    decl: DeductionDecl,
    guards: Mapping[str, NamedComputation] | None = None,
    *,
    guard_scope: GuardScope | None = None,
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    callees: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    defer_guards: bool = False,
) -> DeductionPresentation:
    """Read a deduction into its rule presentation.

    Parameters
    ----------
    decl : DeductionDecl
        The declaration.
    guards : Mapping of str to NamedComputation or None
        The module's checked rule guards, if any.
    guard_scope
        What the deduction's guards may read, when its item family is
        visible.
    abstract
        The abstract computations of the checking program the deduction is
        read in, by identity; empty for every program that is run.
    callees
        The checked computations of the owning module, by identity, from
        which the recursive computations the guards call are carried.
    defer_guards
        Read the matched patterns while their item declarations are being prepared.

    Returns
    -------
    DeductionPresentation
        The presentation, its rules' options, and the forms of its
        symbols.

    Raises
    ------
    DeductionPresentationError
        If a pattern names no judgment, a symbol is written in two forms
        or at two arities, a variable is both a position and a term, or a
        rule's parent is not declared.
    """
    reader = _Reader(decl)
    for item in decl.item_constructors:
        flags = reader.slots[item.name]
        if len(flags) != len(item.slots):
            raise DeductionPresentationError(
                f"constructor {item.name!r} declares {len(item.slots)} arguments and is used at arity {len(flags)}",
                item.line,
                item.col,
            )
        for position, (positional, sort) in enumerate(
            zip(flags, item.slots, strict=True), 1
        ):
            if positional and not isinstance(sort, NatSlot):
                held = "Item" if isinstance(sort, SubItemSlot) else "data"
                raise DeductionPresentationError(
                    f"argument {position} of {item.name!r} is declared {held} "
                    "and is used as a position, which a slot written `Nat` holds",
                    item.line,
                    item.col,
                )
    for misplaced in misplaced_positions(decl, reader.slots):
        raise DeductionPresentationError(
            misplaced.message(decl.name), misplaced.line, misplaced.col
        )
    types = {data.key: data for data in decl.data}
    read: list[
        tuple[
            SequentRule,
            list[tuple[str, tuple[_Read, ...]]],
            tuple[_Read | None, ...],
            tuple[str, tuple[_Read, ...]],
            dict[str, bool],
        ]
    ] = []
    for rule in decl.rules:
        variables: dict[str, bool] = {}
        reader.start_rule()
        premises = [reader.judgment(item, variables, rule) for item in rule.premises]
        # An expression's variable is read in the conclusion, where its slot
        # gives its sort.
        views = tuple(
            None
            if view.expression is not None
            else reader.term(view.pattern, False, variables, rule)
            for view in rule.views
        )
        reader.concluding = True
        conclusion = reader.judgment(rule.conclusion, variables, rule)
        reader.check_binding(rule, variables)
        bare = _bare_names([*premises, conclusion])
        positions = sorted(name for name in bare if variables.get(name, False))
        if positions:
            reader.fail(
                f"rule {rule.name!r} uses {', '.join(positions)!r} both as an item "
                "and as a position; a position is not an item",
                rule,
            )
        read.append((rule, premises, views, conclusion, variables))
    names = {rule.name for rule in decl.rules}
    for rule in decl.rules:
        parent = find_option(rule.options, "parent")
        if parent is not None and (
            not isinstance(parent.value, OptionName) or parent.value.value not in names
        ):
            reader.fail(
                f"rule {rule.name!r} names a parent the deduction does not declare",
                rule,
            )
    for entry in decl.lexicon:
        if isinstance(entry.category, LexiconCategoryFixed):
            reader.term(entry.category.category, False, {}, decl)
        reader.lexical_form(entry.lf)
    if decl.lexicon_from_file is not None:
        for _word, category, form in load_lexicon_tsv(decl.lexicon_from_file, decl):
            reader.term(category, False, {}, decl)
            reader.lexical_form(form)
    structural_operations, structural_laws = merge_structures(decl.structure)
    read_operations = [
        reader.term(operation.template, False, {}, decl)
        for operation in structural_operations
    ]
    read_laws = [
        (reader.term(law.lhs, False, {}, decl), reader.term(law.rhs, False, {}, decl))
        for law in structural_laws
    ]
    for atom in decl.atoms:
        reader.forms.setdefault(atom, TermForm(kind="atom", text=atom))
        reader.term_arities.setdefault(atom, 0)
    if has_lexicon(decl):
        reader.families.setdefault(
            SPAN_SYMBOL, [True, True, False, False][: 4 if reader.uses_forms else 3]
        )
        reader.forms.setdefault(
            SPAN_SYMBOL, TermForm(kind="application", text=SPAN_SYMBOL)
        )
    constructors = tuple(sorted(reader.term_arities))
    term_sort = (
        UserIndexSort(
            name=TERM_SORT,
            constructors=constructors,
            arities=tuple(reader.term_arities[name] for name in constructors),
            nat_fields=tuple(
                (constructor, index)
                for constructor, name in enumerate(constructors)
                for index in range(reader.term_arities[name])
                if (name, index) in reader.term_positions
            ),
            text_fields=tuple(
                (constructor, index)
                for constructor, name in enumerate(constructors)
                for index in range(reader.term_arities[name])
                if reader.scalar_slots.get((name, index)) == TEXT_FIELD
            ),
            int_fields=tuple(
                (constructor, index)
                for constructor, name in enumerate(constructors)
                for index in range(reader.term_arities[name])
                if reader.scalar_slots.get((name, index)) == INT_FIELD
            ),
            variable_sorts=reader.variable_sorts,
            binding_fields=tuple(
                (constructor, index, space, count)
                for constructor, name in enumerate(constructors)
                for index, scope in enumerate(reader.binding_labels.get(name, ()))
                for space, count in enumerate(scope)
                if count
            ),
            variable_constructors=tuple(
                (constructor, reader.variable_labels[name])
                for constructor, name in enumerate(constructors)
                if name in reader.variable_labels
            ),
            reference_fields=tuple(
                (constructor, index, reader.variable_sorts.index(sort))
                for constructor, name in enumerate(constructors)
                for index in range(reader.term_arities[name])
                if (sort := reader.reference_positions.get((name, index))) is not None
                and sort in reader.variable_sorts
            ),
        )
        if constructors
        else None
    )

    def sort_of(position: bool) -> IndexSort:
        """The sort of a slot.

        Parameters
        ----------
        position : bool
            Whether it holds a position.

        Returns
        -------
        IndexSort
            ``Nat`` or ``Term``.
        """
        if position:
            return NAT
        assert term_sort is not None
        return term_sort

    family_ids = {
        head: FamilyId.derive(decl.name, "judgment", head) for head in reader.families
    }
    judgments = tuple(
        JudgmentDecl(
            id=family_ids[head],
            name=head,
            indices=tuple(
                IndexBinder(
                    name=f"x{index}",
                    sort=_SCALAR_SORTS[reader.scalar_slots[head, index]]
                    if (head, index) in reader.scalar_slots
                    else sort_of(flag),
                    refinable=True,
                )
                for index, flag in enumerate(flags)
            ),
        )
        for head, flags in reader.families.items()
    )

    def judgment(head: str, arguments: tuple[_Read, ...]) -> Judgment:
        """A judgment over the final sorts.

        Parameters
        ----------
        head : str
            The judgment form's head.
        arguments : tuple of _Read
            Its arguments.

        Returns
        -------
        Judgment
            The judgment.
        """
        return Judgment(
            family=family_ids[head],
            arguments=tuple(_index_term(item, term_sort) for item in arguments),
        )

    rules: list[DeductionRule] = []
    forms = list(reader.families)
    computed_names = {
        rule.name
        for rule in decl.rules
        if find_option(rule.options, "weight") is not None
    }
    normalize = find_option(decl.options, "normalize")
    normalizes = (
        normalize is not None
        and isinstance(normalize.value, OptionName)
        and normalize.value.value == "lhs"
    )
    for index, (rule, premises, views, conclusion, variables) in enumerate(read):
        try:
            shared = shared_weight_key(rule)
        except SchemaError as error:
            raise DeductionPresentationError(
                str(error), error.line, error.col
            ) from error
        learnable = get_option_flag(rule.options, "learnable") or shared is not None
        budgets = rule_budgets(rule)
        parent = find_option(rule.options, "parent")
        parent_name = (
            parent.value.value
            if parent is not None and isinstance(parent.value, OptionName)
            else None
        )
        weights = tuple(option for option in rule.options if option.key == "weight")
        weight: ParameterId | ComputedRuleWeight | None = None
        if weights:
            if len(weights) != 1 or not isinstance(weights[0].value, OptionName):
                raise DeductionPresentationError(
                    f"rule {rule.name!r} weight must name one checked computation",
                    rule.line,
                    rule.col,
                )
            if (
                any(
                    option.key in {"learnable", "bounded", "parent", SHARED_OPTION}
                    for option in rule.options
                )
                or normalizes
            ):
                raise DeductionPresentationError(
                    f"rule {rule.name!r} computed weight cannot be combined with "
                    "learnable, bounded, parent, shared, or normalize=lhs",
                    rule.line,
                    rule.col,
                )
            weight = ComputedRuleWeight(operation=weights[0].value.value)
        elif parent_name in computed_names:
            raise DeductionPresentationError(
                f"rule {rule.name!r} cannot inherit a computed weight from {parent_name!r}",
                rule.line,
                rule.col,
            )
        elif shared is not None:
            weight = ParameterId.derive(decl.name, "family", shared)
        elif learnable or parent_name is not None:
            weight = ParameterId.derive(decl.name, "rule", rule.name)
        choices = _instances(reader, [*premises, conclusion], forms, variables)
        for choice in choices:
            telescope = dict(variables)
            items = [
                _instantiated(reader, item, choice, telescope)
                for item in (*premises, conclusion)
            ]
            matched = tuple(item for item in views if item is not None)
            scalars = _scalar_names([*items, (TERM_ITEM, matched)])
            suffix = (
                tuple(choice[key] for key in sorted(choice)) if len(choices) > 1 else ()
            )
            binders = tuple(
                IndexBinder(
                    name=name,
                    sort=_SCALAR_SORTS[scalars[name]]
                    if name in scalars
                    else sort_of(position),
                )
                for name, position in telescope.items()
            )
            sorts = {binder.name: binder.sort for binder in binders}
            presented = Rule(
                id=ConstructorId.derive(decl.name, "rule", rule.name, *suffix),
                name="@".join((rule.name, *suffix)),
                telescope=binders,
                premises=tuple(
                    Premise(judgment=judgment(head, arguments))
                    for head, arguments in items[:-1]
                ),
                views=tuple(
                    RuleView(
                        arguments=view.arguments,
                        hidden=view.hidden,
                        pattern=IndexVariable(name=view.hidden, sort=sorts[view.hidden])
                        if pattern is None
                        else _index_term(pattern, term_sort),
                    )
                    for view, pattern in zip(rule.views, views, strict=True)
                ),
                conclusion=judgment(*items[-1]),
                weight=weight,
                scopes=tuple(
                    RuleScope(
                        variable=binder.name,
                        bound=bound,
                        space=reader.variable_sorts.index(sort),
                    )
                    for binder in scoped_binders(rule)
                    if isinstance(binder.sort, QiecUserIndexSort)
                    for bound, sort in zip(
                        binder.sort.scopes,
                        occurring_variable_sorts(types, binder.sort.name),
                        strict=True,
                    )
                ),
            )
            rules.append(
                DeductionRule(
                    rule=presented,
                    source=rule,
                    index=index,
                    learnable=learnable,
                    bounded=get_option_flag(rule.options, "bounded"),
                    parent=parent_name,
                    shared=shared,
                    budgets=budgets,
                )
            )
    axioms: list[AxiomSlot] = []
    for decl_judgment in judgments:
        binders = tuple(
            IndexBinder(name=binder.name, sort=binder.sort)
            for binder in decl_judgment.indices
            if isinstance(binder, IndexBinder)
        )
        lexical = has_lexicon(decl) and decl_judgment.name == SPAN_SYMBOL
        axioms.append(
            AxiomSlot(
                id=ConstructorId.derive(decl.name, "axiom", decl_judgment.name),
                name=f"axiom_{decl_judgment.name}",
                telescope=binders,
                judgment=Judgment(
                    family=decl_judgment.id,
                    arguments=tuple(
                        IndexVariable(name=binder.name, sort=binder.sort)
                        for binder in binders
                    ),
                ),
                values=(FieldDef(name="word", type=STRING),) if lexical else (),
            )
        )
    laws = StructuralLaws(
        views=tuple(item.view for item in decl.structure),
        theories=tuple(item.theory for item in decl.structure),
        operations=tuple(
            StructuralOperation(
                name=operation.name,
                origin=operation.origin,
                template=_index_term(read, term_sort),
                holes=operation.holes,
            )
            for operation, read in zip(
                structural_operations, read_operations, strict=True
            )
        ),
        laws=tuple(
            StructuralLaw(
                name=law.name,
                origin=law.origin,
                local=law.local,
                variables=law.variables,
                lhs=_index_term(lhs, term_sort),
                rhs=_index_term(rhs, term_sort),
            )
            for law, (lhs, rhs) in zip(structural_laws, read_laws, strict=True)
        ),
    )
    try:
        presentation = RulePresentation(
            id=PresentationId.derive(decl.name),
            name=decl.name,
            index_sorts=(term_sort,) if term_sort is not None else (),
            judgments=judgments,
            rules=tuple(item.rule for item in rules),
            axioms=tuple(axioms),
            laws=laws,
        )
    except RuleError as error:
        raise DeductionPresentationError(str(error), decl.line, decl.col) from error
    except dx.ValidationError as error:
        # The presentation's own validator states why it is not a rule
        # set; each entry is one such reason.
        raise DeductionPresentationError(
            "; ".join(entry.msg for entry in error.entries), decl.line, decl.col
        ) from error
    prepared = DeductionPresentation(
        presentation=presentation,
        rules=tuple(rules),
        forms=dict(reader.forms),
        slots=reader.slots,
        uses_forms=reader.uses_forms,
        atoms=reader.atoms,
        lexical_arities=reader.lexical_arities,
        binders=reader.binders,
    )

    return (
        prepared
        if defer_guards
        else bind_deduction_guards(
            prepared, guards or {}, guard_scope, abstract, callees
        )
    )


def bind_deduction_guards(
    prepared: DeductionPresentation,
    guards: Mapping[str, NamedComputation],
    scope: GuardScope | None,
    abstract: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
    callees: Mapping[ComputationId, NamedComputation] = MappingProxyType({}),
) -> DeductionPresentation:
    """Attach checked guards and views to the rules whose fields they read.

    Parameters
    ----------
    prepared
        The rule presentation and patterns read once from the deduction.
    guards
        Named QIEC operations checked in the owning source module.
    scope
        What the deduction's guards may read: its terms and the module's
        declarations, or ``None`` when the module declares no item family
        for the deduction.
    abstract
        The abstract computations of the checking program the deduction is
        checked in, by identity; empty for every program that is run.
    callees
        The checked computations of the owning module, by identity, from
        which the recursive computations the guards call are carried.

    Returns
    -------
    DeductionPresentation
        The same rule patterns and identities carrying their checked guards,
        with the abstract computations the guards call and the recursive
        computations they carry.

    Raises
    ------
    DeductionPresentationError
        If a guard name, ordered signature, or portable body fails checking,
        a view's operation is not one the kernel evaluates, or the rule set
        with its guards is not a valid presentation.
    """
    used: dict[str, NamedComputation] = {}
    rules: list[DeductionRule] = []
    owner = prepared.presentation.name

    def attached(
        body: NamedComputation, source: SequentRule, result: TypeExpr | None
    ) -> NamedComputation:
        """A computation the rules name, checked in the presentation's module.

        Parameters
        ----------
        body : NamedComputation
            The computation of the owning module.
        source : SequentRule
            The rule that names it, which a refusal blames.
        result : TypeExpr or None
            The type it must return: ``Bool`` for a guard, or ``None`` for a
            view, whose pattern reads the value.

        Returns
        -------
        NamedComputation
            The computation with the declarations it reads.

        Raises
        ------
        DeductionPresentationError
            If it is not a pure, total and portable computation.
        """
        checked = used.get(body.name)
        if checked is None:
            try:
                checked = scoped_guard(body, owner, scope, abstract, callees, result)
            except (RuleError, dx.ValidationError) as error:
                raise DeductionPresentationError(
                    str(error), source.line, source.col
                ) from error
            used[body.name] = checked
        return checked

    def completed(rules: Sequence[DeductionRule]) -> DeductionPresentation:
        """The presentation of rules with every computation attached so far.

        Parameters
        ----------
        rules : Sequence of DeductionRule
            The rules, each naming only attached computations.

        Returns
        -------
        DeductionPresentation
            The presentation, carrying the attached computations with the
            recursive and the abstract ones they call.

        Raises
        ------
        DeductionPresentationError
            If the rule set with them is not a valid presentation.
        """
        carried = {
            callee.id: callee
            for guard in used.values()
            for callee in total_callees(guard, callees, abstract, owner)
        }
        called = {
            callee.id: callee
            for guard in used.values()
            for callee in abstract_callees(
                guard, abstract, owner, tuple(carried.values())
            )
        }
        try:
            presentation = prepared.presentation.with_(
                rules=tuple(item.rule for item in rules),
                conditions=tuple(used.values()),
                abstract=tuple(
                    called[identity] for identity in sorted(called, key=str)
                ),
                total=tuple(carried[identity] for identity in sorted(carried, key=str)),
            )
        except dx.ValidationError as error:
            # A guard or view the rule set cannot decide, such as one reading
            # a term a schematic rule leaves open, is blamed on the first
            # rule with one.
            source = next(
                item.source
                for item in rules
                if item.rule.side_condition is not None or item.rule.views
            )
            raise DeductionPresentationError(
                "; ".join(entry.msg for entry in error.entries), source.line, source.col
            ) from error
        return prepared.with_(presentation=presentation, rules=tuple(rules))

    def viewed(view: RuleView, written: WrittenView, source: SequentRule) -> RuleView:
        """A view with its computation attached, when its rule states one.

        Parameters
        ----------
        view : RuleView
            The view of the presented rule.
        written : quivers.dsl.ast_nodes.RuleView
            The view the source rule states.
        source : SequentRule
            The source rule.

        Returns
        -------
        RuleView
            The view. One of a rule specialized to a lexical entry has no
            computation, as its source rule's is run.
        """
        if not written.computation:
            return view
        computation = attached(guards[written.computation], source, None)
        return view.with_(computation=computation.id)

    # A condition may read what a view binds, at the type the view's
    # computation gives it, so the views are attached first.
    if any(item.source.views for item in prepared.rules):
        prepared = completed(
            [
                item.with_(
                    rule=item.rule.with_(
                        views=tuple(
                            viewed(view, written, item.source)
                            for view, written in zip(
                                item.rule.views, item.source.views, strict=True
                            )
                        )
                    )
                )
                if item.source.views
                else item
                for item in prepared.rules
            ]
        )
    for item in prepared.rules:
        source = item.source
        options = tuple(entry for entry in source.options if entry.key == "guard")
        if not options:
            rules.append(item)
            continue
        option = options[0].value
        if len(options) != 1 or not isinstance(option, OptionName):
            raise DeductionPresentationError(
                f"rule {source.name!r} guard must name one checked Bool computation",
                source.line,
                source.col,
            )
        body = guards.get(option.value)
        if body is None:
            raise DeductionPresentationError(
                f"rule {source.name!r} guard names no checked computation {option.value!r}",
                source.line,
                source.col,
            )
        checked = attached(body, source, BOOL)
        arguments = _matched_arguments(item.rule, checked)
        if prepared.presentation.laws:
            read = [
                binder.name
                for binder in item.rule.telescope
                if binder.name in arguments
                and not (
                    isinstance(binder, IndexBinder)
                    and scalar_sort_type(binder.sort) is not None
                )
            ]
            if read:
                raise DeductionPresentationError(
                    f"rule {source.name!r} guard {body.name!r} reads the term "
                    f"{read[0]!r}, but under structural laws a term stands for its "
                    "class and a guard would read one member's written shape; a "
                    "guard of such a deduction reads numbers and strings only",
                    source.line,
                    source.col,
                )
        if len(body.parameters) != len(arguments):
            raise DeductionPresentationError(
                f"rule {source.name!r} guard {body.name!r} takes "
                f"{len(body.parameters)} values, and the rule matches "
                f"{len(arguments)} in telescope order {arguments!r}",
                source.line,
                source.col,
            )
        for parameter, name in zip(body.parameters, arguments, strict=True):
            try:
                expected = matched_type(checked, prepared.presentation, item.rule, name)
            except RuleError as error:
                raise DeductionPresentationError(
                    str(error), source.line, source.col
                ) from error
            if expected is None:
                raise DeductionPresentationError(
                    f"rule {source.name!r} guard {body.name!r} reads {name!r}, "
                    "which fills no position of a type a guard reads",
                    source.line,
                    source.col,
                )
            if parameter.type != expected:
                raise DeductionPresentationError(
                    f"rule {source.name!r} guard {body.name!r} takes "
                    f"{parameter.name!r} at {render_static(parameter.type)}, and the "
                    f"rule matches {name!r} at {render_static(expected)}",
                    source.line,
                    source.col,
                )
        rules.append(
            item.with_(
                rule=item.rule.with_(
                    side_condition=SideCondition(
                        computation=checked.id, arguments=arguments
                    )
                )
            )
        )
    return completed(rules) if used else prepared


def category_term(presentation: DeductionPresentation, expr: ObjectExpr) -> IndexTerm:
    """The ``Term`` of a category the lexicon names.

    Parameters
    ----------
    presentation : DeductionPresentation
        The deduction's presentation, whose ``Term`` sort holds every
        category the lexicon names.
    expr : ObjectExpr
        The category as written.

    Returns
    -------
    IndexTerm
        The category; an identifier that is not a declared atom is a
        variable over categories.
    """
    (sort,) = presentation.presentation.index_sorts
    if is_pattern_variable(expr, presentation.atoms):
        assert isinstance(expr, TypeName)
        return IndexVariable(name=expr.name, sort=sort)
    if isinstance(expr, TypeName):
        return IndexLiteral(value=expr.name, sort=sort)
    symbol = pattern_symbol(expr)
    assert symbol is not None
    arguments = pattern_arguments(expr)
    return IndexConstructor(
        name=symbol,
        arguments=tuple(
            IndexLiteral(value=int(item.name), sort=field)
            if field in (NAT, INT_SORT)
            and isinstance(item, TypeName)
            and item.name.isdigit()
            else category_term(presentation, item)
            for item, field in zip(
                arguments, sort.argument_sorts(symbol, len(arguments)), strict=True
            )
        ),
        sort=sort,
    )


def chart_category(presentation: DeductionPresentation, expr: ObjectExpr) -> Pattern:
    """The chart representation of a category the lexicon names.

    Parameters
    ----------
    presentation : DeductionPresentation
        The deduction's presentation, whose forms spell the category.
    expr : ObjectExpr
        The category as written.

    Returns
    -------
    Pattern
        The category in the chart representation; a ``Term`` is never a
        position.
    """
    spelled = presentation.chart_term(category_term(presentation, expr))
    assert isinstance(spelled, tuple | Wildcard)
    return spelled


__all__: list[str] = []
